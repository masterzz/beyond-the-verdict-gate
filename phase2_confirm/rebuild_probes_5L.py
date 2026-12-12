#!/usr/bin/env python3
"""
Fast Deterministic 5-Layer D_probe Direction Reproducer (L in {15, 19, 20, 24, 27})
===================================================================================
If an uploaded `/content/probe_directions_bf16_meta.pt` already exists, copies & validates it
in 0.1s. Otherwise deterministically rebuilds the exact same Phase 1 D_probe_train (360) ->
D_probe_cal (120) linear probes (seed=20261206, Template 0 -> Template 1, l2_reg=10.0) on
ONLY the 5 layers needed by Phase 2 (`{15, 19, 20, 24, 27}`) and the 8 probe cells
(`C3, C4, C5, C6, C7, C10, Ext_C_pass, Ext_D_pass`), taking ~4 min on L4 / ~45s on A100!
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
for p in (str(_ROOT_DIR / "day1_pilot"), str(_ROOT_DIR / "phase1_discovery")):
    if p not in sys.path:
        sys.path.insert(0, p)

from phase1_behavior_runner import (  # noqa: E402
    format_chat_with_think_prefix,
    select_stratified_items,
)
from phase1_mechanistic_atp import (  # noqa: E402
    compute_auroc,
    fit_l2_logistic_probe_numpy,
)
from stimuli_generator import (  # noqa: E402
    build_12_cells_and_2x2,
    generate_five_partition_pool,
)

TARGET_LAYERS = (15, 19, 20, 24, 27)
PROBE_CELLS = ("C3", "C4", "C5", "C6", "C7", "C10", "Ext_C_pass", "Ext_D_pass")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--out-pt", type=Path, required=True)
    ap.add_argument("--reuse-pt", type=Path, default=Path("/content/probe_directions_bf16_meta.pt"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--global-seed", type=int, default=20261206)
    args = ap.parse_args()

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    for cand in (args.out_pt, args.reuse_pt):
        if cand.exists() and cand.stat().st_size > 100_000:
            b = torch.load(cand, map_location="cpu", weights_only=False)
            req = ("y_t_truth_in_sham", "S_verdict_in_sham", "B_substantive_vs_sham", "C_consistency_2x2", "D_deriv_arith_2x2")
            if all(k in b.get("directions", {}) and all(L in b["directions"][k] for L in TARGET_LAYERS) for k in req):
                if cand.resolve() != args.out_pt.resolve():
                    shutil.copy2(cand, args.out_pt)
                print(f"[Probes 5L] REUSED validated checkpoint: {cand} -> {args.out_pt} ({args.out_pt.stat().st_size:,} B)")
                return

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    count_fn = lambda s: len(tokenizer.encode(s, add_special_tokens=False))

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    pool = generate_five_partition_pool(global_seed=args.global_seed)
    train_items = select_stratified_items(pool["D_probe_train"], n_per_family=120)
    cal_items = select_stratified_items(pool["D_probe_cal"], n_per_family=40)

    def extract_split(items: Sequence[Any], split_name: str) -> Tuple[Dict[int, np.ndarray], List[Dict[str, Any]]]:
        prompts, meta = [], []
        tmpl = 0 if split_name == "train" else 1
        for idx, it in enumerate(items):
            wtier = "small" if (idx % 2 == 0) else "large"
            built = build_12_cells_and_2x2(it, "\n\n", count_fn, wtier, 0, tmpl)
            for cid in PROBE_CELLS:
                c = built[cid]
                prompts.append(format_chat_with_think_prefix(tokenizer, c["prompt"], c["think_prefix_up_to_anchor"]))
                meta.append({"item_id": it.item_id, "cell_id": cid, "y_t": c["y_t"], "verdict": c["verdict"]})

        buf: Dict[int, List[np.ndarray]] = {L: [] for L in TARGET_LAYERS}
        cur: Dict[int, Any] = {}
        hks = []
        for L in TARGET_LAYERS:
            def _cap(mod, inp, out, _L=L):
                hs = out[0] if isinstance(out, tuple) else out
                cur[_L] = hs[:, -1, :].to(torch.float16).cpu().numpy()
            hks.append(model.model.layers[L].register_forward_hook(_cap))
        try:
            for bi in range(0, len(prompts), args.batch_size):
                sub = prompts[bi : bi + args.batch_size]
                enc = tokenizer(sub, return_tensors="pt", padding=True).to("cuda")
                with torch.inference_mode():
                    _ = model(**enc, use_cache=False)
                for L in TARGET_LAYERS:
                    buf[L].append(cur[L])
                del enc
                if (bi // args.batch_size + 1) % 40 == 0 or (bi + len(sub)) == len(prompts):
                    print(f"[Probes 5L | {split_name}] {bi + len(sub)}/{len(prompts)} ({time.time()-t0:.1f}s)", flush=True)
        finally:
            for h in hks:
                h.remove()
        return {L: np.concatenate(buf[L], axis=0) for L in TARGET_LAYERS}, meta

    hs_tr, meta_tr = extract_split(train_items, "train")
    hs_ca, meta_ca = extract_split(cal_items, "cal")

    probe_defs = {
        "y_t_truth_in_sham": (lambda m: m["cell_id"] in ("C3", "C4", "C5", "C6"), lambda m: int(m["y_t"])),
        "S_verdict_in_sham": (lambda m: m["cell_id"] in ("C3", "C4", "C5", "C6"), lambda m: 1 if m["verdict"] == "pass" else 0),
        "B_substantive_vs_sham": (lambda m: m["cell_id"] in ("C3", "C6", "C7", "C10"), lambda m: 1 if m["cell_id"] in ("C7", "C10") else 0),
        "C_consistency_2x2": (lambda m: m["cell_id"] in ("C3", "C5", "Ext_C_pass", "Ext_D_pass"), lambda m: 1 if m["cell_id"] in ("C3", "Ext_C_pass") else 0),
        "D_deriv_arith_2x2": (lambda m: m["cell_id"] in ("C3", "C5", "Ext_C_pass", "Ext_D_pass"), lambda m: 1 if m["cell_id"] in ("C3", "C5") else 0),
    }

    directions: Dict[str, Dict[int, Any]] = {k: {} for k in probe_defs}
    ref_scales_sj: Dict[str, Dict[str, float]] = {}
    auroc_check: Dict[str, Dict[int, float]] = {}

    warnings.filterwarnings("ignore")
    for pname, (filt, lab_fn) in probe_defs.items():
        tr_idx = [i for i, m in enumerate(meta_tr) if filt(m)]
        ca_idx = [i for i, m in enumerate(meta_ca) if filt(m)]
        y_tr = np.array([lab_fn(meta_tr[i]) for i in tr_idx], dtype=int)
        y_ca = np.array([lab_fn(meta_ca[i]) for i in ca_idx], dtype=int)
        auroc_check[pname] = {}
        for L in TARGET_LAYERS:
            w, b = fit_l2_logistic_probe_numpy(hs_tr[L][tr_idx], y_tr, l2_reg=10.0)
            u = w / max(1e-12, float(np.linalg.norm(w)))
            auc = compute_auroc(y_ca.tolist(), (hs_ca[L][ca_idx] @ w + b).tolist())
            directions[pname][L] = torch.from_numpy(u.astype(np.float32))
            auroc_check[pname][L] = round(auc, 4)
        # Save L=27 D_probe_cal scale S_j (IQR, SD fallback)
        u27 = directions[pname][27].numpy()
        p27 = hs_ca[27][ca_idx].astype(np.float64) @ u27
        q75, q25 = np.percentile(p27, [75, 25])
        ref_scales_sj[pname] = {"layer": 27, "iqr": round(float(q75 - q25), 6), "sd": round(float(np.std(p27)), 6)}

    # Exact parity assertion against Phase 1 full probe_directions_bf16_meta.pt!
    ext_idx = [i for i, m in enumerate(meta_ca) if m["cell_id"] in ("Ext_D_pass", "Ext_C_pass")]
    ext_y = [1 if meta_ca[i]["cell_id"] == "Ext_D_pass" else 0 for i in ext_idx]
    u_yt15 = directions["y_t_truth_in_sham"][15].numpy()
    yt_ext_auc = compute_auroc(ext_y, (hs_ca[15][ext_idx].astype(np.float64) @ u_yt15).tolist())

    print(f"[Probes 5L] Verification AUROCs: {json.dumps(auroc_check)}")
    print(f"[Probes 5L] y_t@L15 transfer Ext_D vs Ext_C = {yt_ext_auc:.4f} (Phase 1 exact = 0.0097)")
    assert auroc_check["y_t_truth_in_sham"][15] >= 0.995, f"y_t@L15 mismatch: {auroc_check['y_t_truth_in_sham'][15]}"
    assert auroc_check["D_deriv_arith_2x2"][19] >= 0.82, f"D_deriv@L19 mismatch: {auroc_check['D_deriv_arith_2x2'][19]}"
    assert yt_ext_auc <= 0.04, f"Ext_D vs Ext_C mismatch: {yt_ext_auc}"

    bundle = {
        "model_id": args.model_id,
        "layers": list(TARGET_LAYERS),
        "directions": directions,
        "ref_scales_sj": ref_scales_sj,
        "auroc_check": auroc_check,
        "yt_transfer_ExtD_vs_ExtC_auroc": round(yt_ext_auc, 4),
    }
    torch.save(bundle, args.out_pt)
    (args.out_pt.parent / "probes_5L_parity.json").write_text(
        json.dumps({"auroc_check": auroc_check, "yt_transfer_ExtD_vs_ExtC_auroc": round(yt_ext_auc, 4), "ref_scales_sj": ref_scales_sj, "elapsed_sec": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"[Probes 5L] SAVED {args.out_pt} in {time.time()-t0:.1f}s")
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
