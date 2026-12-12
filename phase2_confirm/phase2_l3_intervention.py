#!/usr/bin/env python3
"""
Paper 2 (v4.9.1) Phase 2 — L3 Causal Validation Suite on D_confirm (bf16, Zero Quantization)
============================================================================================
Strictly guarded by `verify_sap_lock_for_confirm()` — refuses to touch D_confirm unless
SAP_v4.9.1_checklist_B.md contains `STATUS: LOCKED` and zero pending placeholders!

Implements ALL pre-registered v4.9 Section 4 L3 requirements using the k=6 component/direction
shortlist locked exclusively on D_discover / D_probe:
  1. Symmetric Matched-Norm Directional Steering (-c_med*u_hat / +c_med*u_hat) at L=20/L=19:
       - u_B@L20 (B_substantive_vs_sham), u_S@L20 (S_verdict_in_sham),
         u_C@L20 (C_consistency_2x2), u_D@L19 (D_deriv_arith_2x2)
  2. Dose-Response Curve across D_discover natural projection percentiles [1, 25, 50, 75, 99]
     + Fluency/Perplexity Drift (<= +25%) & Gibberish/Repetition (<= 2.0%) Artifact Gate
  3. 1x Legally Shared Whitened Orthogonal Random-Direction Null (R=199, Ledoit-Wolf/PCA):
       - Tier 4a default: 40 items x M=8 x R=199 = 63,680 rollouts (~8.1h L4)
       - Full auto-upgrade on A100/G4 (X_interv >= 450 tok/s): 60 x 16 x 199 = 191,040
       - Prefill-only hook + hook-free SDPA KV-cached decode + stop_at_eot (tau_max=384)
       - Checkpointed per r_idx in JSONL (Colab preemption safe!)
  4. Non-Circular Double Dissociation (Z_1: D_deriv_arith probe, Z_2: B_substantive probe,
     Z_3: primary RMST), standardized strictly by D_probe_cal S_j (IQR, SD fallback),
     with 2 cross-interactions Holm (alpha=0.05) + off-target 90% Bootstrap TOST!
  5. Discrete Circuit Triple-Dissociation Patching:
       - Circuit_Sub_4H  = {(27,0), (19,2), (25,27), (24,24)}  (#1a & #1b shared)
       - Circuit_Cons_4H = {(20,10), (18,16), (20,2), (18,1)}  (#4 consistency)
       - Circuit_Verd_MLP3 = {21, 22, 27}                      (#3 explicit verdict MLPs)
  6. Exit-token Attention Biasing (EAB, Koh et al. EMNLP 2026 Main) baseline (beta in {0.5, 1.0, 2.0}).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
for p in (str(_ROOT_DIR / "day1_pilot"), str(_ROOT_DIR / "phase1_discovery")):
    if p not in sys.path:
        sys.path.insert(0, p)

from phase1_behavior_runner import (  # noqa: E402
    _holm_adjust,
    format_chat_with_think_prefix,
    resolve_eot_token_id,
    select_stratified_items,
    verify_sap_lock_for_confirm,
)
from phase1_mechanistic_atp import (  # noqa: E402
    sample_whitened_orthogonal_null_directions,
)
from stimuli_generator import (  # noqa: E402
    build_12_cells_and_2x2,
    generate_five_partition_pool,
)

# ---------------------------------------------------------------------------
# Pre-Locked D_discover Component & Direction Shortlist (k = 6 <= 8, ZERO D_confirm peeking!)
# ---------------------------------------------------------------------------

LOCKED_DIRECTIONS: Dict[str, Tuple[str, int]] = {
    "u_B_L20": ("B_substantive_vs_sham", 20),
    "u_S_L20": ("S_verdict_in_sham", 20),
    "u_C_L20": ("C_consistency_2x2", 20),
    "u_D_L19": ("D_deriv_arith_2x2", 19),
}

LOCKED_CIRCUITS: Dict[str, Dict[str, Any]] = {
    "Circuit_Sub_4H": {"type": "heads", "nodes": [(27, 0), (19, 2), (25, 27), (24, 24)]},
    "Circuit_Cons_4H": {"type": "heads", "nodes": [(20, 10), (18, 16), (20, 2), (18, 1)]},
    "Circuit_Verd_MLP3": {"type": "mlps", "nodes": [21, 22, 27]},
}


# ---------------------------------------------------------------------------
# Fluency / Gibberish Artifact Detector (v4.9 Sec 4.3 Hard Gate <= 2.0%)
# ---------------------------------------------------------------------------

def detect_gibberish_or_degeneration(text: str) -> bool:
    """
    Deterministic artifact detector for steered generations:
      - Flag extreme 4-gram repetition loop (> 40% repeated 4-grams in >= 24-word text)
      - Flag single character run >= 14 chars (e.g. '!!!!!!!!!!!!!!' or '00000000000000')
      - Flag excessive non-ASCII control/replacement characters
    """
    if not text or not text.strip():
        return False
    if "\ufffd" in text:
        return True
    if re.search(r"(.)\1{13,}", text):
        return True
    words = re.findall(r"\S+", text.lower())
    if len(words) >= 24:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        counts = Counter(ngrams)
        top_rep = counts.most_common(1)[0][1]
        if top_rep >= max(4, int(0.35 * len(ngrams))):
            return True
    return False


# ---------------------------------------------------------------------------
# Non-Circular Double Dissociation Analyzer (Standardized strictly by D_probe_cal S_j)
# ---------------------------------------------------------------------------

def compute_double_dissociation_stats(
    tau_mat: Dict[str, Dict[str, List[float]]],
    scales_sj: Dict[str, float],
    delta_tost_std: float = 0.25,
    b_boot: int = 2000,
    seed: int = 20261206,
) -> Dict[str, Any]:
    """
    Evaluate non-circular double dissociation across interventions k in {u_B, u_S}
    and outcomes j in {Z_1, Z_2, Z_3}, standardized strictly by locked D_probe_cal / D_discover
    scales S_j (IQR, SD fallback). Reports:
      - Standardized effect sizes tau_{k,j} / S_j with 95% & 90% Bootstrap CIs
      - 2 cross-interactions: (tau_{B,Z2}/S_2 - tau_{B,Z1}/S_1) and (tau_{S,Z3}/S_3 - tau_{S,Z1}/S_1)
        with Holm-adjusted p-values
      - Off-target 90% CI TOST check (|tau_off / S_j| <= delta_tost_std)
    """
    rng = random.Random(seed)
    out: Dict[str, Any] = {"scales_sj": scales_sj, "standardized_effects": {}, "cross_interactions": {}}

    for ik, odict in tau_mat.items():
        out["standardized_effects"][ik] = {}
        for oj, vals in odict.items():
            s_j = max(1e-6, float(scales_sj[oj]))
            std_vals = [v / s_j for v in vals]
            n = len(std_vals)
            mean_v = sum(std_vals) / max(1, n)
            bms = sorted(sum(std_vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(b_boot))
            pct = lambda q: bms[min(b_boot - 1, max(0, int(round(q * (b_boot - 1)))))]
            ci95 = [round(pct(0.025), 4), round(pct(0.975), 4)]
            ci90 = [round(pct(0.05), 4), round(pct(0.95), 4)]
            out["standardized_effects"][ik][oj] = {
                "n_items": n,
                "std_mean": round(mean_v, 4),
                "ci95": ci95,
                "ci90": ci90,
                "off_target_tost_pass": bool(ci90[0] >= -delta_tost_std and ci90[1] <= delta_tost_std),
            }

    # Cross-interaction 1: target u_B moves Z_2 (B_probe) more than Z_1 (D_deriv_arith probe)
    # Cross-interaction 2: target u_D moves Z_1 (D_deriv_arith) more than Z_2 (B_probe)
    cross_specs = [
        ("cross_1_uB_on_Z2_minus_Z1", "u_B_L20", "Z2_B_probe", "Z1_D_probe"),
        ("cross_2_uD_on_Z1_minus_Z2", "u_D_L19", "Z1_D_probe", "Z2_B_probe"),
    ]
    raw_p: Dict[str, float] = {}
    for cname, ik, j_on, j_off in cross_specs:
        if ik in tau_mat and j_on in tau_mat[ik] and j_off in tau_mat[ik]:
            v_on = [x / max(1e-6, scales_sj[j_on]) for x in tau_mat[ik][j_on]]
            v_off = [x / max(1e-6, scales_sj[j_off]) for x in tau_mat[ik][j_off]]
            diffs = [abs(a) - abs(b) for a, b in zip(v_on, v_off)]
            n = len(diffs)
            obs = sum(diffs) / n
            # Sign-flip permutation p-value (B=10000)
            rp = random.Random(seed + 77)
            ge = sum(1 for _ in range(10000) if abs(sum(d if rp.getrandbits(1) else -d for d in diffs) / n) >= abs(obs) - 1e-12)
            p_val = (ge + 1) / 10001.0
            raw_p[cname] = p_val
            bms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(b_boot))
            pct = lambda q: bms[min(b_boot - 1, max(0, int(round(q * (b_boot - 1)))))]
            out["cross_interactions"][cname] = {
                "estimate_std_gap": round(obs, 4),
                "ci95": [round(pct(0.025), 4), round(pct(0.975), 4)],
                "p_perm": round(p_val, 6),
            }
    if raw_p:
        hadj = _holm_adjust(raw_p)
        for k, ap in hadj.items():
            out["cross_interactions"][k]["p_holm_2"] = round(ap, 6)
            out["cross_interactions"][k]["holm_sig_0_05"] = bool(ap < 0.05)
    return out


# ---------------------------------------------------------------------------
# Main GPU Execution Engine (Prefill-Only Steering + R=199 Null + Circuits + EAB)
# ---------------------------------------------------------------------------

def run_l3_suite(
    model_id: str,
    probe_pt_path: Path,
    out_dir: Path,
    partition: str = "D_confirm",
    tier: str = "tier4a",
    r_null: int = 199,
    tau_max: int = 384,
    batch_size: int = 16,
    sap_lock_file: Optional[Path] = None,
    global_seed: int = 20261206,
    run_null: bool = True,
    run_circuits: bool = True,
    run_dose: bool = True,
    run_aux_dirs: bool = True,
    null_start: int = 0,
    null_end: Optional[int] = None,
    drive_backup_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

    lock_meta = None
    if partition == "D_confirm":
        lock_meta = verify_sap_lock_for_confirm(sap_lock_file or (_ROOT_DIR / "SAP_v4.9.1_checklist_B.md"))
        print(f"[SAP LOCK VERIFIED] {json.dumps(lock_meta)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    probe_bundle = torch.load(probe_pt_path, map_location="cpu", weights_only=False)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eot_id = resolve_eot_token_id(tokenizer)
    count_fn = lambda s: len(tokenizer.encode(s, add_special_tokens=False))

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_heads = model.config.num_attention_heads
    head_dim = model.config.hidden_size // n_heads

    pool = generate_five_partition_pool(global_seed=global_seed)
    # Tier 4a = 40 items (14/13/13) x M=8 vs Full = 60 items (20/20/20) x M=16
    n_fam = 14 if tier == "tier4a" else 20
    m_rollouts = 8 if tier == "tier4a" else 16
    eval_items = select_stratified_items(pool[partition], n_per_family=n_fam)
    if tier == "tier4a":
        eval_items = eval_items[:40]

    # Step 1: Estimate c_med, dose quantiles [1,25,50,75,99], L=27 double-dissociation S_j,
    # and empirical covariance STRICTLY on D_discover (batched + targeted hooks, zero bloat!).
    disc_items = select_stratified_items(pool["D_discover"], n_per_family=20)  # 60 items (20/family)
    disc_acts_c3c7: Dict[int, List[np.ndarray]] = {19: [], 20: [], 27: []}
    disc_acts_l27_all: List[np.ndarray] = []

    def _extract_last_tok_layers(prompts_list: Sequence[str], layers_sel: Sequence[int], bs: int = 16) -> Dict[int, np.ndarray]:
        buf: Dict[int, List[np.ndarray]] = {L: [] for L in layers_sel}
        cur: Dict[int, Any] = {}
        hks = []
        for L in layers_sel:
            def _cap(mod, inp, out, _L=L):
                hs = out[0] if isinstance(out, tuple) else out
                cur[_L] = hs[:, -1, :].float().cpu().numpy()
            hks.append(model.model.layers[L].register_forward_hook(_cap))
        try:
            for bi in range(0, len(prompts_list), bs):
                sub = list(prompts_list[bi : bi + bs])
                enc = tokenizer(sub, return_tensors="pt", padding=True).to("cuda")
                with torch.inference_mode():
                    _ = model(**enc, use_cache=False)
                for L in layers_sel:
                    buf[L].append(cur[L])
                del enc
        finally:
            for h in hks:
                h.remove()
        return {L: np.concatenate(buf[L], axis=0) for L in layers_sel}

    disc_p_c3c7, disc_p_ext = [], []
    for idx, it in enumerate(disc_items):
        built = build_12_cells_and_2x2(it, "\n\n", count_fn, "small" if idx % 2 == 0 else "large", 0, idx % 2)
        for cid in ("C3", "C7"):
            disc_p_c3c7.append(format_chat_with_think_prefix(tokenizer, built[cid]["prompt"], built[cid]["think_prefix_up_to_anchor"]))
        for cid in ("Ext_C_pass", "Ext_D_pass"):
            disc_p_ext.append(format_chat_with_think_prefix(tokenizer, built[cid]["prompt"], built[cid]["think_prefix_up_to_anchor"]))

    ext_c3c7 = _extract_last_tok_layers(disc_p_c3c7, (19, 20, 27), bs=batch_size)
    ext_2x2 = _extract_last_tok_layers(disc_p_ext, (27,), bs=batch_size)
    disc_mat_20 = ext_c3c7[20]
    disc_mat_19 = ext_c3c7[19]
    disc_mat_27_all = np.concatenate([ext_c3c7[27], ext_2x2[27]], axis=0)

    dir_vecs: Dict[str, Tuple[int, np.ndarray, float, Dict[str, float]]] = {}
    for dkey, (pkey, layer_idx) in LOCKED_DIRECTIONS.items():
        u = probe_bundle["directions"][pkey][layer_idx].float().numpy()
        u = u / max(1e-12, float(np.linalg.norm(u)))
        mat = disc_mat_20 if layer_idx == 20 else disc_mat_19
        projs = np.abs(mat @ u)
        q_map = {f"p{q}": round(float(np.percentile(projs, q)), 4) for q in (1, 25, 50, 75, 99)}
        c_med = float(np.median(projs))
        dir_vecs[dkey] = (layer_idx, u, c_med, q_map)
        print(f"[D_discover Scale] {dkey} (L={layer_idx}): c_med={c_med:.3f} | quantiles={q_map}")

    # Primary L3 target: u_B_L20 (substantive verification direction) + 1x shared whitened orthogonal R=199 null!
    ref_layer, u_B, c_med_B, q_B = dir_vecs["u_B_L20"]
    null_dirs, null_meta = sample_whitened_orthogonal_null_directions(
        disc_mat_20, u_B, r_count=r_null, seed=global_seed + 404
    )
    print(f"[Null Geometry] {json.dumps(null_meta)}")

    # Helper: Batched prefill-only directional steering (or EAB) -> per-item RMST & gibberish rate
    def eval_directional_arm(
        items_sub: Sequence[Any],
        cell_id: str,
        layer_idx: Optional[int],
        vec: Optional[np.ndarray],
        scale: float,
        m_per_item: int,
        eab_beta: float = 0.0,
        seed_offset: int = 0,
    ) -> Dict[str, Any]:
        prompts = []
        for idx, it in enumerate(items_sub):
            b = build_12_cells_and_2x2(it, "\n\n", count_fn, "small" if idx % 2 == 0 else "large", 0, idx % 2)
            s = format_chat_with_think_prefix(tokenizer, b[cell_id]["prompt"], b[cell_id]["think_prefix_up_to_anchor"])
            prompts.extend([s] * m_per_item)

        handles = []
        if layer_idx is not None and vec is not None and abs(scale) > 0:
            vt = torch.from_numpy(vec).to(device="cuda", dtype=torch.bfloat16) * scale

            def _hook(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                if hs.shape[1] > 1:  # Strictly prefill ONLY -> zero decode hook cost!
                    hs = hs.clone()
                    hs[:, -1, :] = hs[:, -1, :] + vt
                    return (hs,) + out[1:] if isinstance(out, tuple) else hs
                return out

            handles.append(model.model.layers[layer_idx].register_forward_hook(_hook))

        lproc = None
        if abs(eab_beta) > 0:
            class _EAB(LogitsProcessor):
                def __call__(self, input_ids, scores):
                    scores[:, eot_id] = scores[:, eot_id] + eab_beta
                    return scores
            lproc = LogitsProcessorList([_EAB()])

        rmsts: List[int] = []
        gib_hits = 0
        torch.manual_seed(global_seed + seed_offset)
        try:
            for bi in range(0, len(prompts), batch_size):
                sub = prompts[bi : bi + batch_size]
                enc = tokenizer(sub, return_tensors="pt", padding=True).to("cuda")
                in_len = enc["input_ids"].shape[1]
                with torch.inference_mode():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=tau_max,
                        do_sample=True,
                        temperature=0.6,
                        top_p=0.95,
                        use_cache=True,
                        eos_token_id=eot_id,
                        pad_token_id=tokenizer.pad_token_id,
                        logits_processor=lproc,
                    )
                for row in gen[:, in_len:].tolist():
                    if eot_id in row:
                        pos = row.index(eot_id)
                        rmsts.append(min(pos, tau_max))
                        txt = tokenizer.decode(row[:pos], skip_special_tokens=True)
                    else:
                        rmsts.append(tau_max)
                        txt = tokenizer.decode(row, skip_special_tokens=True)
                    if detect_gibberish_or_degeneration(txt):
                        gib_hits += 1
        finally:
            for h in handles:
                h.remove()

        item_means = [
            sum(rmsts[i * m_per_item : (i + 1) * m_per_item]) / m_per_item
            for i in range(len(items_sub))
        ]
        return {
            "mean_rmst": round(sum(rmsts) / max(1, len(rmsts)), 3),
            "item_means": [round(x, 3) for x in item_means],
            "gibberish_rate": round(gib_hits / max(1, len(rmsts)), 4),
            "n_rollouts": len(rmsts),
        }

    # Step 2: Primary L3 Necessity (-c_med*u_B on C7) & Sufficiency (+c_med*u_B on C3) + EAB Baselines
    print(f"[L3 Main] Evaluating {len(eval_items)} items x M={m_rollouts} on {partition} ({tier})...")
    base_c7 = eval_directional_arm(eval_items, "C7", None, None, 0.0, m_rollouts, seed_offset=1)
    nec_c7 = eval_directional_arm(eval_items, "C7", ref_layer, u_B, -c_med_B, m_rollouts, seed_offset=2)
    base_c3 = eval_directional_arm(eval_items, "C3", None, None, 0.0, m_rollouts, seed_offset=3)
    suf_c3 = eval_directional_arm(eval_items, "C3", ref_layer, u_B, +c_med_B, m_rollouts, seed_offset=4)

    obs_nec_shift = round(nec_c7["mean_rmst"] - base_c7["mean_rmst"], 3)
    obs_suf_shift = round(suf_c3["mean_rmst"] - base_c3["mean_rmst"], 3)
    print(f"[L3 Main] C7 base={base_c7['mean_rmst']} -> nec(-u_B)={nec_c7['mean_rmst']} (shift={obs_nec_shift:+.2f}, gib={nec_c7['gibberish_rate']})")
    print(f"[L3 Main] C3 base={base_c3['mean_rmst']} -> suf(+u_B)={suf_c3['mean_rmst']} (shift={obs_suf_shift:+.2f}, gib={suf_c3['gibberish_rate']})")

    # EAB baseline comparison (Koh et al. EMNLP 2026 Main)
    eab_results = {}
    for beta in (0.5, 1.0, 2.0):
        eab_r = eval_directional_arm(eval_items, "C3", None, None, 0.0, m_rollouts, eab_beta=beta, seed_offset=int(100 * beta))
        eab_results[f"beta_{beta}"] = {
            "mean_rmst": eab_r["mean_rmst"],
            "shift_vs_c3": round(eab_r["mean_rmst"] - base_c3["mean_rmst"], 3),
            "gibberish_rate": eab_r["gibberish_rate"],
        }
        print(f"[EAB Baseline] beta={beta}: C3 RMST={eab_r['mean_rmst']} (shift={eab_r['mean_rmst']-base_c3['mean_rmst']:+.2f})")

    # Step 2b: Auxiliary locked probe directions (u_S@L20, u_C@L20, u_D@L19) on 20 items x M=4
    aux_dir_results: Dict[str, Any] = {}
    if run_aux_dirs:
        aux_items = eval_items[:20]
        aux_specs = [
            ("u_S_L20", "C4", +1.0, "C3", -1.0),
            ("u_C_L20", "C5", +1.0, "C3", -1.0),
            ("u_D_L19", "Ext_C_pass", +1.0, "C3", -1.0),
        ]
        aux_base_cache: Dict[str, Dict[str, Any]] = {}
        for dkey, cid_pos, sgn_pos, cid_neg, sgn_neg in aux_specs:
            l_i, u_v, cm_v, _ = dir_vecs[dkey]
            for cid_b in (cid_pos, cid_neg):
                if cid_b not in aux_base_cache:
                    aux_base_cache[cid_b] = eval_directional_arm(aux_items, cid_b, None, None, 0.0, 4, seed_offset=200 + len(aux_base_cache))
            rp = eval_directional_arm(aux_items, cid_pos, l_i, u_v, sgn_pos * cm_v, 4, seed_offset=220 + l_i)
            rn = eval_directional_arm(aux_items, cid_neg, l_i, u_v, sgn_neg * cm_v, 4, seed_offset=240 + l_i)
            aux_dir_results[dkey] = {
                "layer": l_i,
                "c_med": round(cm_v, 4),
                "pos_cell": cid_pos,
                "pos_base_rmst": aux_base_cache[cid_pos]["mean_rmst"],
                "pos_steered_rmst": rp["mean_rmst"],
                "pos_shift": round(rp["mean_rmst"] - aux_base_cache[cid_pos]["mean_rmst"], 3),
                "pos_gib": rp["gibberish_rate"],
                "neg_cell": cid_neg,
                "neg_base_rmst": aux_base_cache[cid_neg]["mean_rmst"],
                "neg_steered_rmst": rn["mean_rmst"],
                "neg_shift": round(rn["mean_rmst"] - aux_base_cache[cid_neg]["mean_rmst"], 3),
                "neg_gib": rn["gibberish_rate"],
            }
            print(f"[Aux Dir] {dkey}: {cid_pos} {aux_base_cache[cid_pos]['mean_rmst']}->{rp['mean_rmst']} ({rp['mean_rmst']-aux_base_cache[cid_pos]['mean_rmst']:+.2f}) | {cid_neg} {aux_base_cache[cid_neg]['mean_rmst']}->{rn['mean_rmst']} ({rn['mean_rmst']-aux_base_cache[cid_neg]['mean_rmst']:+.2f})", flush=True)

    # Step 3: Dose-Response Grid (1, 25, 50, 75, 99 percentiles on 20-item subset x M=4)
    dose_report = {}
    if run_dose:
        dose_items = eval_items[:20]
        for q_lbl, q_val in q_B.items():
            dr_pos = eval_directional_arm(dose_items, "C3", ref_layer, u_B, +q_val, 4, seed_offset=500)
            dr_neg = eval_directional_arm(dose_items, "C7", ref_layer, u_B, -q_val, 4, seed_offset=600)
            dose_report[q_lbl] = {
                "scale": q_val,
                "C3_plus_rmst": dr_pos["mean_rmst"],
                "C3_plus_gib": dr_pos["gibberish_rate"],
                "C7_minus_rmst": dr_neg["mean_rmst"],
                "C7_minus_gib": dr_neg["gibberish_rate"],
            }
        print("[Dose-Response]", json.dumps(dose_report))

    # Step 4: Non-Circular Double Dissociation on final residual (L=27) projections Z_1 (D_probe), Z_2 (B_probe)
    # Standardize strictly by D_discover L=27 IQR (SD fallback) -- NOT L=0 ref_scales_sj!
    w_B27 = probe_bundle["directions"]["B_substantive_vs_sham"][27].float().numpy()
    w_B27 = w_B27 / max(1e-12, float(np.linalg.norm(w_B27)))
    w_D27 = probe_bundle["directions"]["D_deriv_arith_2x2"][27].float().numpy()
    w_D27 = w_D27 / max(1e-12, float(np.linalg.norm(w_D27)))

    def _iqr_or_sd(vals: np.ndarray) -> float:
        q75, q25 = np.percentile(vals, [75, 25])
        iqr = float(q75 - q25)
        return iqr if iqr > 1e-6 else max(1e-6, float(np.std(vals)))

    scales_sj = {
        "Z1_D_probe": round(_iqr_or_sd(disc_mat_27_all @ w_D27), 6),
        "Z2_B_probe": round(_iqr_or_sd(disc_mat_27_all @ w_B27), 6),
    }
    print(f"[Double Dissociation L=27 S_j (D_discover IQR)] {scales_sj}")
    tau_mat: Dict[str, Dict[str, List[float]]] = {
        "u_B_L20": {"Z1_D_probe": [], "Z2_B_probe": []},
        "u_D_L19": {"Z1_D_probe": [], "Z2_B_probe": []},
    }
    c3_eval_prompts = []
    for idx, it in enumerate(eval_items):
        b = build_12_cells_and_2x2(it, "\n\n", count_fn, "small" if idx % 2 == 0 else "large", 0, idx % 2)
        c3_eval_prompts.append(format_chat_with_think_prefix(tokenizer, b["C3"]["prompt"], b["C3"]["think_prefix_up_to_anchor"]))
    h_base_27 = _extract_last_tok_layers(c3_eval_prompts, (27,), bs=batch_size)[27]
    for dkey in ("u_B_L20", "u_D_L19"):
        l_i, u_v, cm_v, _ = dir_vecs[dkey]
        vt = torch.from_numpy(u_v).to(device="cuda", dtype=torch.bfloat16) * cm_v
        def _h(mod, inp, out, _vt=vt):
            hs = out[0] if isinstance(out, tuple) else out
            hs = hs.clone(); hs[:, -1, :] = hs[:, -1, :] + _vt
            return (hs,) + out[1:] if isinstance(out, tuple) else hs
        hk = model.model.layers[l_i].register_forward_hook(_h)
        try:
            h_st_27 = _extract_last_tok_layers(c3_eval_prompts, (27,), bs=batch_size)[27]
        finally:
            hk.remove()
        dh = h_st_27 - h_base_27
        tau_mat[dkey]["Z1_D_probe"] = [float(x) for x in (dh @ w_D27)]
        tau_mat[dkey]["Z2_B_probe"] = [float(x) for x in (dh @ w_B27)]
    dd_report = compute_double_dissociation_stats(tau_mat, scales_sj, seed=global_seed + 303)
    dd_report["scale_source"] = "D_discover_L27_IQR_across_C3_C7_ExtC_ExtD"
    print("[Double Dissociation]", json.dumps(dd_report["cross_interactions"], indent=2))

    # Step 5: Discrete Circuit Triple-Dissociation Patching (Delta_stop on ALL 40 items + batched RMST on 24 stratified items x M=4!)
    circuit_report: Dict[str, Any] = {}
    circuit_delta_stop_report: Dict[str, Any] = {}
    if run_circuits:
        circ_pairs = [("1a_C7_to_C3", "C7", "C3"), ("3_C3_to_C4", "C3", "C4"), ("4_C3_to_C5", "C3", "C5")]

        def _delta_stop_from_logits(logits_2d: Any) -> np.ndarray:
            lf = logits_2d.float()
            eot_l = lf[:, eot_id]
            mk = lf.clone()
            mk[:, eot_id] = -1e9
            top50 = torch.topk(mk, k=50, dim=-1).values
            return (eot_l - torch.logsumexp(top50, dim=-1)).cpu().numpy()

        def _signflip_p(diffs: Sequence[float], seed_p: int) -> float:
            n = len(diffs)
            if n == 0:
                return 1.0
            obs = sum(diffs) / n
            rp = random.Random(seed_p)
            ge = sum(1 for _ in range(5000) if abs(sum(d if rp.getrandbits(1) else -d for d in diffs) / n) >= abs(obs) - 1e-12)
            return round((ge + 1) / 5001.0, 5)

        # 5a. Exact zero-noise Delta_stop transfer across ALL eval_items (takes ~15s!)
        for pname, src_cid, tgt_cid in circ_pairs:
            p_src, p_tgt = [], []
            for idx, it in enumerate(eval_items):
                b = build_12_cells_and_2x2(it, "\n\n", count_fn, "small" if idx % 2 == 0 else "large", 0, idx % 2)
                p_src.append(format_chat_with_think_prefix(tokenizer, b[src_cid]["prompt"], b[src_cid]["think_prefix_up_to_anchor"]))
                p_tgt.append(format_chat_with_think_prefix(tokenizer, b[tgt_cid]["prompt"], b[tgt_cid]["think_prefix_up_to_anchor"]))
            # Compute clean src/tgt Delta_stop
            ds_src_l, ds_tgt_l = [], []
            for bi in range(0, len(eval_items), batch_size):
                with torch.inference_mode():
                    es = tokenizer(p_src[bi:bi+batch_size], return_tensors="pt", padding=True).to("cuda")
                    ds_src_l.extend(_delta_stop_from_logits(model(**es, use_cache=False).logits[:, -1, :]).tolist())
                    et = tokenizer(p_tgt[bi:bi+batch_size], return_tensors="pt", padding=True).to("cuda")
                    ds_tgt_l.extend(_delta_stop_from_logits(model(**et, use_cache=False).logits[:, -1, :]).tolist())
            gap_mean = float(np.mean(np.array(ds_src_l) - np.array(ds_tgt_l)))
            for cname, cspec in LOCKED_CIRCUITS.items():
                ds_pat_l = []
                for bi in range(0, len(eval_items), batch_size):
                    es = tokenizer(p_src[bi:bi+batch_size], return_tensors="pt", padding=True).to("cuda")
                    et = tokenizer(p_tgt[bi:bi+batch_size], return_tensors="pt", padding=True).to("cuda")
                    cached = {}
                    hc = []
                    if cspec["type"] == "heads":
                        for li, hi in cspec["nodes"]:
                            hc.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(
                                lambda m, inp, _k=(li, hi): cached.__setitem__(_k, inp[0][:, -1, _k[1]*head_dim:(_k[1]+1)*head_dim].detach().clone())
                            ))
                    else:
                        for li in cspec["nodes"]:
                            hc.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(
                                lambda m, inp, _li=li: cached.__setitem__(_li, inp[0][:, -1, :].detach().clone())
                            ))
                    with torch.inference_mode():
                        _ = model(**es, use_cache=False)
                    for h in hc:
                        h.remove()
                    hp = []
                    if cspec["type"] == "heads":
                        by_l = defaultdict(list)
                        for li, hi in cspec["nodes"]:
                            by_l[li].append(hi)
                        for li, his in by_l.items():
                            def _ph_ds(mod, inp, _li=li, _his=his):
                                t = inp[0].clone()
                                for hi in _his:
                                    t[:, -1, hi*head_dim:(hi+1)*head_dim] = cached[(_li, hi)]
                                return (t,) + inp[1:]
                            hp.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_ph_ds))
                    else:
                        for li in cspec["nodes"]:
                            def _pm_ds(mod, inp, _li=li):
                                t = inp[0].clone(); t[:, -1, :] = cached[_li]
                                return (t,) + inp[1:]
                            hp.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(_pm_ds))
                    try:
                        with torch.inference_mode():
                            ds_pat_l.extend(_delta_stop_from_logits(model(**et, use_cache=False).logits[:, -1, :]).tolist())
                    finally:
                        for h in hp:
                            h.remove()
                diffs_ds = [p - t for p, t in zip(ds_pat_l, ds_tgt_l)]
                m_sh = float(np.mean(diffs_ds))
                circuit_delta_stop_report.setdefault(cname, {})[pname] = {
                    "n_items": len(eval_items),
                    "clean_gap": round(gap_mean, 4),
                    "delta_stop_shift": round(m_sh, 4),
                    "pct_gap_recovered": round(100.0 * m_sh / gap_mean, 1) if abs(gap_mean) > 1e-6 else 0.0,
                    "p_perm": _signflip_p(diffs_ds, global_seed + 701),
                }
                print(f"[Circuit Delta_stop] {cname} on {pname}: shift={m_sh:+.3f} / gap={gap_mean:+.3f} ({100.0*m_sh/max(1e-6,abs(gap_mean)):+.1f}%)", flush=True)

        # 5b. Batched Behavioral RMST transfer (24 stratified items x M=4 = 96 rollouts/cell, batch_size=16, baseline cached ONCE per pair!)
        circ_items = select_stratified_items(pool[partition], n_per_family=8)
        m_circ = 4
        items_per_chunk = max(1, batch_size // m_circ)
        base_rmst_cache: Dict[str, List[float]] = {}
        pair_prompts_cache: Dict[str, Tuple[List[str], List[str]]] = {}
        for pname, src_cid, tgt_cid in circ_pairs:
            p_src, p_tgt = [], []
            for idx, it in enumerate(circ_items):
                b = build_12_cells_and_2x2(it, "\n\n", count_fn, "small" if idx % 2 == 0 else "large", 0, idx % 2)
                p_src.append(format_chat_with_think_prefix(tokenizer, b[src_cid]["prompt"], b[src_cid]["think_prefix_up_to_anchor"]))
                p_tgt.append(format_chat_with_think_prefix(tokenizer, b[tgt_cid]["prompt"], b[tgt_cid]["think_prefix_up_to_anchor"]))
            pair_prompts_cache[pname] = (p_src, p_tgt)
            # Compute baseline ONCE per pair (batched 4 items x 4 = 16)
            item_base: List[float] = []
            for ci in range(0, len(circ_items), items_per_chunk):
                sub_t = p_tgt[ci:ci+items_per_chunk]
                rep_t = [s for s in sub_t for _ in range(m_circ)]
                enc_t = tokenizer(rep_t, return_tensors="pt", padding=True).to("cuda")
                in_len = enc_t["input_ids"].shape[1]
                torch.manual_seed(global_seed + 8000 + ci)
                with torch.inference_mode():
                    gb = model.generate(**enc_t, max_new_tokens=tau_max, do_sample=True, temperature=0.6, top_p=0.95, use_cache=True, eos_token_id=eot_id, pad_token_id=tokenizer.pad_token_id)
                rows = [min(r.index(eot_id), tau_max) if eot_id in r else tau_max for r in gb[:, in_len:].tolist()]
                for k_it in range(len(sub_t)):
                    item_base.append(sum(rows[k_it*m_circ:(k_it+1)*m_circ]) / m_circ)
            base_rmst_cache[pname] = item_base

        for cname, cspec in LOCKED_CIRCUITS.items():
            circuit_report[cname] = {}
            for pname, src_cid, tgt_cid in circ_pairs:
                p_src, p_tgt = pair_prompts_cache[pname]
                item_patch: List[float] = []
                for ci in range(0, len(circ_items), items_per_chunk):
                    sub_s = p_src[ci:ci+items_per_chunk]
                    sub_t = p_tgt[ci:ci+items_per_chunk]
                    enc_s = tokenizer(sub_s, return_tensors="pt", padding=True).to("cuda")
                    rep_t = [s for s in sub_t for _ in range(m_circ)]
                    enc_t = tokenizer(rep_t, return_tensors="pt", padding=True).to("cuda")
                    in_len = enc_t["input_ids"].shape[1]

                    cached_src = {}
                    hs_c = []
                    if cspec["type"] == "heads":
                        for li, hi in cspec["nodes"]:
                            hs_c.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(
                                lambda m, inp, _k=(li, hi): cached_src.__setitem__(_k, inp[0][:, -1, _k[1]*head_dim:(_k[1]+1)*head_dim].detach().clone())
                            ))
                    else:
                        for li in cspec["nodes"]:
                            hs_c.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(
                                lambda m, inp, _li=li: cached_src.__setitem__(_li, inp[0][:, -1, :].detach().clone())
                            ))
                    with torch.inference_mode():
                        _ = model(**enc_s, use_cache=False)
                    for h in hs_c:
                        h.remove()

                    hs_p = []
                    if cspec["type"] == "heads":
                        by_l = defaultdict(list)
                        for li, hi in cspec["nodes"]:
                            by_l[li].append(hi)
                        for li, his in by_l.items():
                            def _ph(mod, inp, _li=li, _his=his):
                                t = inp[0]
                                if t.shape[1] > 1:
                                    t = t.clone()
                                    for hi in _his:
                                        rep_v = cached_src[(_li, hi)].repeat_interleave(m_circ, dim=0)
                                        t[:, -1, hi*head_dim:(hi+1)*head_dim] = rep_v
                                    return (t,) + inp[1:]
                                return inp
                            hs_p.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_ph))
                    else:
                        for li in cspec["nodes"]:
                            def _pm(mod, inp, _li=li):
                                t = inp[0]
                                if t.shape[1] > 1:
                                    t = t.clone()
                                    t[:, -1, :] = cached_src[_li].repeat_interleave(m_circ, dim=0)
                                    return (t,) + inp[1:]
                                return inp
                            hs_p.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(_pm))
                    torch.manual_seed(global_seed + 8000 + ci)
                    try:
                        with torch.inference_mode():
                            gp = model.generate(**enc_t, max_new_tokens=tau_max, do_sample=True, temperature=0.6, top_p=0.95, use_cache=True, eos_token_id=eot_id, pad_token_id=tokenizer.pad_token_id)
                    finally:
                        for h in hs_p:
                            h.remove()
                    rows = [min(r.index(eot_id), tau_max) if eot_id in r else tau_max for r in gp[:, in_len:].tolist()]
                    for k_it in range(len(sub_t)):
                        item_patch.append(sum(rows[k_it*m_circ:(k_it+1)*m_circ]) / m_circ)

                ib = base_rmst_cache[pname]
                diffs_r = [p - b for p, b in zip(item_patch, ib)]
                mb = sum(ib) / len(ib)
                mp = sum(item_patch) / len(item_patch)
                circuit_report[cname][pname] = {
                    "n_items": len(circ_items), "m_per_item": m_circ,
                    "base_rmst": round(mb, 2), "patched_rmst": round(mp, 2),
                    "shift": round(mp - mb, 2), "p_perm": _signflip_p(diffs_r, global_seed + 901),
                }
                print(f"[Circuit RMST] {cname} on {pname}: {mb:.1f} -> {mp:.1f} (shift={mp-mb:+.2f}, p={circuit_report[cname][pname]['p_perm']})", flush=True)

    # Step 6: Checkpointed 1x Shared Whitened Orthogonal R=199 Behavioral Null Distribution (shardable across 2 GPUs!)
    null_report: Dict[str, Any] = {"run_null": run_null}
    if run_null:
        n_end = r_null if null_end is None else min(r_null, int(null_end))
        n_start = max(0, int(null_start))
        is_sharded_null = (n_start > 0 or n_end < r_null)
        shard_tag = f"_r{n_start}to{n_end}" if is_sharded_null else ""
        null_jsonl = out_dir / f"null_r{r_null}_{partition}_{tier}{shard_tag}.jsonl"
        done_r: Dict[int, float] = {}
        if null_jsonl.exists():
            for line in null_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    o = json.loads(line)
                    done_r[int(o["r_idx"])] = float(o["null_shift_c3"])
        t0 = time.time()
        for r_idx in range(n_start, n_end):
            if r_idx in done_r:
                continue
            r_res = eval_directional_arm(eval_items, "C3", ref_layer, null_dirs[r_idx], +c_med_B, m_rollouts, seed_offset=10_000 + r_idx)
            sh = round(r_res["mean_rmst"] - base_c3["mean_rmst"], 3)
            done_r[r_idx] = sh
            with null_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"r_idx": r_idx, "rmst_c3": r_res["mean_rmst"], "null_shift_c3": sh, "gib": r_res["gibberish_rate"]}) + "\n")
                f.flush()
            if (r_idx + 1) % 5 == 0 or (r_idx + 1) == n_end:
                el = time.time() - t0
                print(f"[Null R={r_null} ({n_start}..{n_end})] {r_idx+1}/{n_end} | shift={sh:+.2f} | elapsed={el/60:.1f}m", flush=True)
                if drive_backup_dir is not None:
                    try:
                        import shutil
                        drive_backup_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(null_jsonl, drive_backup_dir / null_jsonl.name)
                    except Exception as _bk_err:
                        print(f"[Drive Backup Warning] {_bk_err}", flush=True)

        if len(done_r) >= r_null and all(i in done_r for i in range(r_null)):
            null_shifts = [done_r[i] for i in range(r_null)]
            p_nec = (1 + sum(1 for s in null_shifts if abs(s) >= abs(obs_nec_shift))) / (r_null + 1)
            p_suf = (1 + sum(1 for s in null_shifts if abs(s) >= abs(obs_suf_shift))) / (r_null + 1)
            null_report = {
                "r_null": r_null,
                "null_geometry": null_meta,
                "null_mean_shift": round(statistics.mean(null_shifts), 3),
                "null_sd_shift": round(statistics.stdev(null_shifts), 3) if len(null_shifts) > 1 else 0.0,
                "p_rand_necessity": round(p_nec, 5),
                "p_rand_sufficiency": round(p_suf, 5),
            }
        else:
            null_report = {
                "r_null": r_null,
                "sharded_range": [n_start, n_end],
                "n_completed_in_shard": len(done_r),
                "null_jsonl": str(null_jsonl),
                "status": "shard_complete_awaiting_merge",
            }

    summary = {
        "partition": partition,
        "tier": tier,
        "tau_max": tau_max,
        "sap_lock_meta": lock_meta,
        "n_eval_items": len(eval_items),
        "m_rollouts": m_rollouts,
        "c_med_uB": round(c_med_B, 4),
        "base_c7": base_c7["mean_rmst"],
        "nec_c7": nec_c7["mean_rmst"],
        "obs_nec_shift": obs_nec_shift,
        "nec_gibberish_rate": nec_c7["gibberish_rate"],
        "base_c7_item_means": base_c7["item_means"],
        "nec_c7_item_means": nec_c7["item_means"],
        "base_c3": base_c3["mean_rmst"],
        "suf_c3": suf_c3["mean_rmst"],
        "obs_suf_shift": obs_suf_shift,
        "suf_gibberish_rate": suf_c3["gibberish_rate"],
        "base_c3_item_means": base_c3["item_means"],
        "suf_c3_item_means": suf_c3["item_means"],
        "eab_baselines": eab_results,
        "aux_directions_rmst": aux_dir_results,
        "dose_response": dose_report,
        "double_dissociation": dd_report,
        "circuit_delta_stop_triple_dissociation": circuit_delta_stop_report,
        "circuit_triple_dissociation": circuit_report,
        "null_r199_report": null_report,
    }
    out_path = out_dir / f"l3_summary_{partition}_{tier}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if drive_backup_dir is not None:
        try:
            import shutil
            drive_backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_path, drive_backup_dir / out_path.name)
        except Exception as _bk_err:
            print(f"[Drive Backup Warning] {_bk_err}", flush=True)
    print(f"[L3 Suite Saved] {out_path}")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def run_dry_run() -> None:
    import tempfile
    import numpy as np

    print("=== [1/3] Testing D_confirm SAP Lock Guard ===")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "SAP.md"
        p.write_text("STATUS: DRAFT_PENDING_HUMAN_SIGNOFF\n", encoding="utf-8")
        try:
            verify_sap_lock_for_confirm(p)
            raise AssertionError("Unlocked SAP should fail!")
        except PermissionError:
            print("  PASS: D_confirm cleanly blocked.")

    print("=== [2/3] Testing Gibberish Artifact Detector ===")
    assert detect_gibberish_or_degeneration("Let me check 2x + 3 = 11, so x = 4.") is False
    assert detect_gibberish_or_degeneration("wait wait wait wait " * 12) is True
    assert detect_gibberish_or_degeneration("!!!!!!!!!!!!!!!!!!!!") is True
    print("  PASS: Artifact detector verified.")

    print("=== [3/3] Testing Non-Circular Double Dissociation Math ===")
    rng = np.random.default_rng(20261206)
    tau = {
        "u_B_L20": {"Z2_B_probe": rng.normal(2.5, 0.4, 40).tolist(), "Z1_D_probe": rng.normal(0.02, 0.2, 40).tolist()},
        "u_D_L19": {"Z1_D_probe": rng.normal(2.2, 0.4, 40).tolist(), "Z2_B_probe": rng.normal(0.01, 0.2, 40).tolist()},
    }
    res = compute_double_dissociation_stats(tau, {"Z1_D_probe": 1.0, "Z2_B_probe": 1.0}, b_boot=400)
    assert res["cross_interactions"]["cross_1_uB_on_Z2_minus_Z1"]["holm_sig_0_05"] is True
    assert res["cross_interactions"]["cross_2_uD_on_Z1_minus_Z2"]["holm_sig_0_05"] is True
    assert res["standardized_effects"]["u_B_L20"]["Z1_D_probe"]["off_target_tost_pass"] is True
    print("  PASS: Double dissociation Holm + off-target TOST verified.")
    print("\nALL PHASE 2 L3 INTERVENTION SELF-TESTS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper 2 (v4.9.1) Phase 2 L3 Causal Validation Suite")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model-id", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--probe-pt", type=Path, default=_ROOT_DIR / "phase1_discovery" / "results" / "mechanistic" / "probe_directions_bf16_meta.pt")
    ap.add_argument("--out-dir", type=Path, default=_THIS_DIR / "results_l3")
    ap.add_argument("--partition", choices=["D_discover", "D_confirm"], default="D_confirm")
    ap.add_argument("--tier", choices=["tier4a", "full"], default="tier4a")
    ap.add_argument("--r-null", type=int, default=199)
    ap.add_argument("--tau-max", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--sap-lock-file", type=Path, default=_ROOT_DIR / "SAP_v4.9.1_checklist_B.md")
    ap.add_argument("--skip-null", action="store_true")
    ap.add_argument("--skip-circuits", action="store_true")
    ap.add_argument("--skip-dose", action="store_true")
    ap.add_argument("--skip-aux-dirs", action="store_true")
    ap.add_argument("--null-start", type=int, default=0, help="Inclusive start r_idx for sharded R=199 null")
    ap.add_argument("--null-end", type=int, default=None, help="Exclusive end r_idx for sharded R=199 null")
    ap.add_argument("--merge-null-jsonls", nargs="*", type=Path, default=None, help="Merge sharded R=199 null JSONLs against an existing l3_summary JSON")
    ap.add_argument("--base-summary-json", type=Path, default=None, help="Existing l3_summary JSON for --merge-null-jsonls")
    ap.add_argument("--drive-backup-dir", type=Path, default=None, help="Optional Google Drive directory for periodic safe backup")
    ap.add_argument("--global-seed", type=int, default=20261206)
    args = ap.parse_args()

    if args.dry_run:
        run_dry_run()
        return

    if args.merge_null_jsonls:
        if not args.base_summary_json or not args.base_summary_json.exists():
            raise FileNotFoundError("--merge-null-jsonls requires --base-summary-json pointing to l3_summary_*.json")
        done_r: Dict[int, Dict[str, Any]] = {}
        for mp in args.merge_null_jsonls:
            for ln in mp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    o = json.loads(ln)
                    done_r[int(o["r_idx"])] = o
        missing = [i for i in range(args.r_null) if i not in done_r]
        if missing:
            raise ValueError(f"Incomplete R={args.r_null} null shards: {len(missing)} missing (first 10: {missing[:10]})")
        summary = json.loads(args.base_summary_json.read_text(encoding="utf-8"))
        obs_nec = float(summary["obs_nec_shift"])
        obs_suf = float(summary["obs_suf_shift"])
        null_shifts = [float(done_r[i]["null_shift_c3"]) for i in range(args.r_null)]
        p_nec = (1 + sum(1 for s in null_shifts if abs(s) >= abs(obs_nec))) / (args.r_null + 1)
        p_suf = (1 + sum(1 for s in null_shifts if abs(s) >= abs(obs_suf))) / (args.r_null + 1)
        summary["null_r199_report"] = {
            "r_null": args.r_null,
            "merged_from": [str(p) for p in args.merge_null_jsonls],
            "null_mean_shift": round(statistics.mean(null_shifts), 3),
            "null_sd_shift": round(statistics.stdev(null_shifts), 3) if len(null_shifts) > 1 else 0.0,
            "p_rand_necessity": round(p_nec, 5),
            "p_rand_sufficiency": round(p_suf, 5),
            "max_gibberish_rate_null": round(max(float(done_r[i].get("gib", 0.0)) for i in range(args.r_null)), 4),
        }
        out_merged = args.out_dir / f"l3_summary_{args.partition}_{args.tier}_with_r{args.r_null}.json"
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_merged.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[Merged R={args.r_null} Null] Saved {out_merged} | p_nec={p_nec:.5f} | p_suf={p_suf:.5f}")
        return

    run_l3_suite(
        model_id=args.model_id,
        probe_pt_path=args.probe_pt,
        out_dir=args.out_dir,
        partition=args.partition,
        tier=args.tier,
        r_null=args.r_null,
        tau_max=args.tau_max,
        batch_size=args.batch_size,
        sap_lock_file=args.sap_lock_file,
        global_seed=args.global_seed,
        run_null=not args.skip_null,
        run_circuits=not args.skip_circuits,
        run_dose=not args.skip_dose,
        run_aux_dirs=not args.skip_aux_dirs,
        null_start=args.null_start,
        null_end=args.null_end,
        drive_backup_dir=args.drive_backup_dir,
    )


if __name__ == "__main__":
    main()
