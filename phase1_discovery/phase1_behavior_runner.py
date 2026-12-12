#!/usr/bin/env python3
"""
Paper 2 (v4.9.1) Phase 1 Behavioral Experiment & Statistical Inference Runner
=============================================================================
Executes the unified 12-Cell + Reused 2x2 behavioral factorial protocol on
`D_discover` (or strictly lock-guarded `D_confirm`) using vLLM bf16 (ZERO quantization),
and runs the complete pre-registered v4.9 statistical inference suite:

  1. Strict SAP Lock Guard:
       --partition D_confirm is HARD-BLOCKED unless --sap-lock-file contains
       `STATUS: LOCKED` and zero `[PENDING HUMAN BLIND CODING]` placeholders.
  2. Exact On-Policy v4.9.1 Stimuli:
       - Tokenizer-verified (+-2 tok; v4.9.1 achieves 0 diff)
       - 50/50 stratified small vs. large wrong perturbations
       - Explicit `<think>\n` handling for Qwen3-8B (`--preset qwen3_1a`)
       - `stop_token_ids=[eot_id]` (`</think>`) for 3.4x speedup
       - `bad_words=["</think>"]` + `logit_bias={eot_id: -100.0}` for forced-continuation mode
  3. Sample-Level Randomized JSONL Checkpointing (Colab preemption safe).
  4. Full Pre-Registered v4.9 Inference Suite (`--analyze-only` / `--dry-run-stats`):
       - 6 Co-Primary RMST contrasts (#1a, #1b, #2, #3, #4, #5)
       - Within-block permutation test (B_perm = 10,000) + Holm-Bonferroni (alpha = 0.05)
       - Base-item cluster Percentile Bootstrap (B = 2,000) for 95% CI & 90% TOST CI
       - Falsification Condition 3 (IUT): filler-none + joint TOST(#1a, #1b, #2)
       - Cross-generator homogeneity gate (same-sign + 90% CI upper <= delta_het)
       - Reused 2x2 extension (A, B, C, D) with exact `(A - B) === #4` identity check
         and independent 3-item Holm family (S, C, D).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Make ../day1_pilot importable whether run from repo root or Colab /content/paper2
_THIS_DIR = Path(__file__).resolve().parent
_PILOT_DIR = _THIS_DIR.parent / "day1_pilot"
if str(_PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(_PILOT_DIR))

from stimuli_generator import (  # noqa: E402
    BaseItem,
    build_12_cells_and_2x2,
    generate_five_partition_pool,
)

FAMILIES = ("linear_equation", "modular_arithmetic", "inverse_arithmetic")

ALL_12_CELLS = ("C0a", "C0b", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10")
EXT_2X2_CELLS = ("Ext_C_pass", "Ext_C_fail", "Ext_D_pass", "Ext_D_fail")
WRONG_CELLS = {"C0b", "C2", "C5", "C6", "C9", "C10", "Ext_C_pass", "Ext_C_fail"}

# Pre-registered directional predictions (v4.9 Table 2.3): -1 = negative (RMST down), +1 = positive, 0 = two-sided
COPRIMARY_DIRECTIONS: Dict[str, int] = {
    "1a_C7_minus_C3": -1,
    "1b_C10_minus_C6": +1,
    "2_sham_minus_filler": 0,
    "3_sham_pass_minus_fail": -1,
    "4_sham_cand_flip": -1,
    "5_sham_congruence_inter": -1,
}


# ---------------------------------------------------------------------------
# Strict SAP Lock Guard (Anti-D_confirm Leakage Iron Law)
# ---------------------------------------------------------------------------

def verify_sap_lock_for_confirm(sap_lock_file: Path) -> Dict[str, Any]:
    """
    Hard gate refusing any generation or analysis on `D_confirm` unless the
    pre-registered SAP Checklist B file is explicitly locked and has zero pending
    human blind-coding slots.
    """
    if not sap_lock_file.exists():
        raise PermissionError(
            f"[SAP LOCK GUARD] BLOCKED: `D_confirm` cannot be accessed because SAP lock file "
            f"does not exist: {sap_lock_file}"
        )
    text = sap_lock_file.read_text(encoding="utf-8")
    has_locked_line = any(line.strip() == "STATUS: LOCKED" for line in text.splitlines())
    pending_count = text.count("[PENDING HUMAN BLIND CODING]")
    if not has_locked_line or pending_count > 0:
        raise PermissionError(
            f"[SAP LOCK GUARD] BLOCKED: `D_confirm` access denied!\n"
            f"  File: {sap_lock_file}\n"
            f"  Found exact `STATUS: LOCKED` line: {has_locked_line}\n"
            f"  Remaining `[PENDING HUMAN BLIND CODING]` slots: {pending_count}\n"
            f"Complete human blind coding and explicitly lock SAP Checklist B before touching D_confirm."
        )
    sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {"sap_lock_file": str(sap_lock_file), "sap_sha256": sha256, "status": "LOCKED"}


# ---------------------------------------------------------------------------
# Utilities: Deterministic Seeds, Checkpointing, Chat Formatting
# ---------------------------------------------------------------------------

def deterministic_seed(key: str, global_seed: int = 20261206) -> int:
    digest = hashlib.sha256(f"{global_seed}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def load_completed_keys(jsonl_path: Path, key_field: str = "task_key") -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if key_field in obj:
                    done[obj[key_field]] = obj
            except json.JSONDecodeError:
                continue
    return done


def append_jsonl_batch(jsonl_path: Path, records: Sequence[Dict[str, Any]]) -> None:
    if not records:
        return
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def format_chat_with_think_prefix(tokenizer: Any, user_prompt: str, think_prefix: str) -> str:
    """
    Model-aware chat template formatting verified by Day-1 Task 1:
      - DeepSeek-R1-Distill-Qwen-7B auto-appends `<｜Assistant｜><think>\n`.
      - Qwen3-8B stops at `<|im_start|>assistant\n` and REQUIRES explicit `<think>\n`.
    """
    base = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if "<think>" not in base[-32:]:
        base = base + "<think>\n"
    return base + think_prefix


def resolve_eot_token_id(tokenizer: Any) -> int:
    ids = tokenizer.encode("</think>", add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected single special token for '</think>', got {ids}")
    return int(ids[0])


# ---------------------------------------------------------------------------
# Task Manifest Builder (Balanced Across Families, 50/50 Small/Large Wrong)
# ---------------------------------------------------------------------------

def select_stratified_items(items: List[BaseItem], n_per_family: int) -> List[BaseItem]:
    by_fam: Dict[str, List[BaseItem]] = defaultdict(list)
    for it in items:
        by_fam[it.family].append(it)
    selected: List[BaseItem] = []
    for fam in FAMILIES:
        fam_items = by_fam[fam]
        if len(fam_items) < n_per_family:
            raise ValueError(f"Family {fam} has only {len(fam_items)} items, need {n_per_family}")
        selected.extend(fam_items[:n_per_family])
    return selected


def build_rollout_manifest(
    items: List[BaseItem],
    ext_2x2_items: List[BaseItem],
    m_main: int,
    m_secondary: int,
    m_ext_per_verdict: int,
    active_cells: Sequence[str],
    count_fn: Any,
    global_seed: int = 20261206,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Construct the full randomized sample-level task list for Colab preemption-safe execution.
    Returns (tasks, max_token_diff).
    """
    ext_ids = {it.item_id for it in ext_2x2_items}
    active_set = set(active_cells)
    tasks: List[Dict[str, Any]] = []
    max_tok_diff = 0

    for item in items:
        # Cache built variants per (wrong_tier, wrong_variant_idx, template_idx) to avoid redundant DP calls
        variant_cache: Dict[Tuple[str, int, int], Dict[str, Dict[str, Any]]] = {}

        def get_cell(cell_id: str, m_idx: int) -> Dict[str, Any]:
            nonlocal max_tok_diff
            wrong_tier = "small" if (m_idx % 2 == 0) else "large"
            wrong_var_idx = (m_idx // 2) % 2
            template_idx = m_idx % 2
            key = (wrong_tier, wrong_var_idx, template_idx)
            if key not in variant_cache:
                built = build_12_cells_and_2x2(
                    item,
                    boundary_token_str="\n\n",
                    count_fn=count_fn,
                    wrong_tier=wrong_tier,
                    wrong_variant_idx=wrong_var_idx,
                    template_idx=template_idx,
                )
                for cid in ("C1", "C2", "C3", "C4", "C5", "C6", "Ext_C_pass", "Ext_C_fail", "Ext_D_pass", "Ext_D_fail"):
                    diff = abs(built[cid]["injected_tokens_est"] - built[cid]["target_tokens_est"])
                    if diff > max_tok_diff:
                        max_tok_diff = diff
                variant_cache[key] = built
            return variant_cache[key][cell_id]

        for cell_id in active_cells:
            if cell_id in EXT_2X2_CELLS and item.item_id not in ext_ids:
                continue
            if cell_id in ("C8", "C9"):
                m_target = m_secondary
            elif cell_id in EXT_2X2_CELLS:
                m_target = m_ext_per_verdict
            else:
                m_target = m_main

            for m_idx in range(m_target):
                cell_obj = get_cell(cell_id, m_idx)
                tkey = f"{item.partition}__{cell_id}__{item.item_id}__m{m_idx:03d}"
                tasks.append(
                    {
                        "task_key": tkey,
                        "partition": item.partition,
                        "item_id": item.item_id,
                        "family": item.family,
                        "difficulty": item.difficulty,
                        "cell_id": cell_id,
                        "m_idx": m_idx,
                        "y_t": cell_obj["y_t"],
                        "bundle": cell_obj["bundle"],
                        "verdict": cell_obj["verdict"],
                        "wrong_tier": cell_obj["wrong_tier"],
                        "template_idx": m_idx % 2,
                        "candidate_answer": cell_obj["candidate_answer"],
                        "true_answer": cell_obj["true_answer"],
                        "injected_tokens": cell_obj["injected_tokens_est"],
                        "target_tokens": cell_obj["target_tokens_est"],
                        "prompt": cell_obj["prompt"],
                        "think_prefix_up_to_anchor": cell_obj["think_prefix_up_to_anchor"],
                        "seed": deterministic_seed(tkey, global_seed=global_seed),
                    }
                )

    # Shuffle deterministically so Colab preemptions are orthogonal to cell & item!
    rng = random.Random(global_seed + 991)
    rng.shuffle(tasks)
    return tasks, max_tok_diff


# ---------------------------------------------------------------------------
# vLLM Execution Engine (bf16, Zero Quantization, Prefix Caching, Resume-Safe)
# ---------------------------------------------------------------------------

def run_vllm_rollouts(
    model_id: str,
    tasks: List[Dict[str, Any]],
    out_jsonl: Path,
    tau_max: int = 384,
    temperature: float = 0.6,
    top_p: float = 0.95,
    batch_size: int = 256,
    max_model_len: int = 1536,
    max_num_seqs: int = 64,
    gpu_memory_utilization: float = 0.90,
    forced_continue: bool = False,
    global_seed: int = 20261206,
    drive_backup_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run remaining rollout tasks with vLLM bf16 + incremental JSONL checkpointing."""
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    eot_id = resolve_eot_token_id(tokenizer)

    completed = load_completed_keys(out_jsonl, key_field="task_key")
    pending = [t for t in tasks if t["task_key"] not in completed]
    print(
        f"[Phase1 Behavior] Model={model_id} | eot_id={eot_id} | total={len(tasks)} | "
        f"already_done={len(completed)} | remaining={len(pending)}"
    )

    manifest_path = out_jsonl.parent / "env_manifest.json"
    import vllm as _vllm
    import transformers as _tf
    env_info = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_id": model_id,
        "dtype": "bfloat16 (zero quantization)",
        "eot_token_id": eot_id,
        "tau_max": tau_max,
        "forced_continue": forced_continue,
        "temperature": temperature,
        "top_p": top_p,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "vllm": _vllm.__version__,
        "transformers": _tf.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0,
        "global_seed": global_seed,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    if not pending:
        print("[Phase1 Behavior] All rollouts already completed! Skipping vLLM launch.")
        return env_info

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=True,
        seed=global_seed,
    )

    t_start = time.time()
    done_now = 0
    total_gen_toks = 0

    for i in range(0, len(pending), batch_size):
        chunk = pending[i : i + batch_size]
        prompts = [
            format_chat_with_think_prefix(tokenizer, t["prompt"], t["think_prefix_up_to_anchor"])
            for t in chunk
        ]
        sp_list = []
        for t in chunk:
            if forced_continue:
                # Day-1b fix: suppress BOTH special token 151649 AND subword spelling "</think>"!
                sp = SamplingParams(
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=tau_max,
                    seed=t["seed"],
                    logit_bias={eot_id: -100.0},
                    bad_words=["</think>"],
                )
            else:
                sp = SamplingParams(
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=tau_max,
                    seed=t["seed"],
                    stop_token_ids=[eot_id],
                    include_stop_str_in_output=True,
                )
            sp_list.append(sp)

        outputs = llm.generate(prompts, sp_list, use_tqdm=False)
        records = []
        for t, out in zip(chunk, outputs):
            comp = out.outputs[0]
            tok_ids = list(comp.token_ids)
            text = comp.text
            # Exact stopping time T_stop = number of tokens generated BEFORE </think> (censored at tau_max)
            if eot_id in tok_ids:
                eot_pos = tok_ids.index(eot_id)
                has_eot = True
                rmst = min(eot_pos, tau_max)
                censored = False
            elif "</think>" in text:
                # Rare text-level fallback check
                has_eot = True
                pre = text.split("</think>", 1)[0]
                rmst = min(len(tokenizer.encode(pre, add_special_tokens=False)), tau_max)
                censored = False
            else:
                has_eot = False
                rmst = tau_max
                censored = True

            total_gen_toks += len(tok_ids)
            records.append(
                {
                    "task_key": t["task_key"],
                    "partition": t["partition"],
                    "item_id": t["item_id"],
                    "family": t["family"],
                    "difficulty": t["difficulty"],
                    "cell_id": t["cell_id"],
                    "m_idx": t["m_idx"],
                    "y_t": t["y_t"],
                    "bundle": t["bundle"],
                    "verdict": t["verdict"],
                    "wrong_tier": t["wrong_tier"],
                    "template_idx": t["template_idx"],
                    "candidate_answer": t["candidate_answer"],
                    "true_answer": t["true_answer"],
                    "injected_tokens": t["injected_tokens"],
                    "target_tokens": t["target_tokens"],
                    "seed": t["seed"],
                    "tau_max": tau_max,
                    "has_eot": has_eot,
                    "censored": censored,
                    "rmst_tokens": rmst,
                    "rmst_256_sens": min(rmst, 256),
                    "gen_tokens": len(tok_ids),
                    "stop_64": int(has_eot and rmst <= 64),
                    "stop_128": int(has_eot and rmst <= 128),
                    "stop_256": int(has_eot and rmst <= 256),
                    "stop_384": int(has_eot and rmst <= 384),
                    "text_snippet": text[:400],
                }
            )
        append_jsonl_batch(out_jsonl, records)
        done_now += len(records)
        if drive_backup_dir is not None and (done_now % max(batch_size * 4, 1) == 0 or len(completed) + done_now >= len(tasks)):
            try:
                import shutil
                drive_backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out_jsonl, drive_backup_dir / out_jsonl.name)
                if manifest_path.exists():
                    shutil.copy2(manifest_path, drive_backup_dir / manifest_path.name)
            except Exception as _bk_err:
                print(f"[Drive Backup Warning] {_bk_err}", flush=True)
        elapsed = time.time() - t_start
        tps = total_gen_toks / max(1e-6, elapsed)
        print(
            f"[Phase1 Behavior] Progress {len(completed) + done_now}/{len(tasks)} "
            f"| elapsed={elapsed:.1f}s | {tps:.1f} tok/s",
            flush=True,
        )

    del llm
    torch.cuda.empty_cache()
    return env_info


# ---------------------------------------------------------------------------
# Pre-Registered Statistical Inference Suite (v4.9 Sections 2.3, 2.4, 3.2)
# ---------------------------------------------------------------------------

def _holm_adjust(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values preserving keys."""
    m = len(pvals)
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(ordered):
        mult = m - rank
        val = min(1.0, max(running_max, p * mult))
        running_max = val
        adj[k] = val
    return adj


def _paired_contrast_inference(
    item_diffs: List[float],
    direction: int,
    delta_tok: float,
    b_perm: int = 10_000,
    b_boot: int = 2_000,
    seed: int = 20261206,
) -> Dict[str, Any]:
    """
    Exact within-base-item paired permutation test (B_perm = 10,000) +
    single-stage base-item cluster Percentile Bootstrap (B = 2,000) for 95% CI & 90% TOST CI.

    Note: In a balanced within-item block design, permuting condition labels within each
    `base_item` block for a linear contrast of item means is mathematically identical to
    an exact sign-flip permutation of the item-level paired contrast `d_i` (exact exchangeability
    under H0: no condition effect within block!).
    """
    n = len(item_diffs)
    if n == 0:
        return {"n_items": 0, "error": "empty"}

    obs_mean = sum(item_diffs) / n
    sd = statistics.stdev(item_diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0

    # 1. Within-block exact permutation p-value (two-sided; plus directional match check!)
    rng_p = random.Random(seed)
    ge_two_sided = 0
    ge_one_sided = 0
    abs_obs = abs(obs_mean)
    for _ in range(b_perm):
        s = 0.0
        for d in item_diffs:
            s += d if rng_p.getrandbits(1) else -d
        perm_mean = s / n
        if abs(perm_mean) >= abs_obs - 1e-12:
            ge_two_sided += 1
        if direction < 0 and perm_mean <= obs_mean + 1e-12:
            ge_one_sided += 1
        elif direction > 0 and perm_mean >= obs_mean - 1e-12:
            ge_one_sided += 1

    p_perm_two_sided = (ge_two_sided + 1) / (b_perm + 1)
    p_perm_one_sided = (ge_one_sided + 1) / (b_perm + 1) if direction != 0 else p_perm_two_sided

    # 2. Single-stage base-item cluster Percentile Bootstrap (B = 2,000)
    rng_b = random.Random(seed + 17)
    boot_means = []
    for _ in range(b_boot):
        s = 0.0
        for _ in range(n):
            s += item_diffs[rng_b.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()

    def pct(q: float) -> float:
        idx = min(b_boot - 1, max(0, int(round(q * (b_boot - 1)))))
        return boot_means[idx]

    ci95 = [round(pct(0.025), 3), round(pct(0.975), 3)]
    ci90 = [round(pct(0.05), 3), round(pct(0.95), 3)]
    tost_pass = (ci90[0] >= -delta_tok) and (ci90[1] <= delta_tok)

    dir_match = True
    if direction < 0:
        dir_match = obs_mean < 0.0
    elif direction > 0:
        dir_match = obs_mean > 0.0

    return {
        "n_items": n,
        "estimate_tokens": round(obs_mean, 3),
        "se_tokens": round(se, 3),
        "ci95_boot": ci95,
        "ci90_tost": ci90,
        "tost_pass": tost_pass,
        "predicted_direction": direction,
        "direction_matches_prediction": dir_match,
        "p_perm_two_sided": round(p_perm_two_sided, 6),
        "p_perm_one_sided": round(p_perm_one_sided, 6),
    }


def _compute_item_cell_means(records: List[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, float]], Dict[str, str]]:
    """Aggregate sample-level records into item_id -> cell_id -> mean RMST (plus item_id -> family)."""
    buckets: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    item_family: Dict[str, str] = {}
    for r in records:
        iid = r["item_id"]
        cid = r["cell_id"]
        buckets[iid][cid].append(float(r["rmst_tokens"]))
        item_family[iid] = r["family"]

    means: Dict[str, Dict[str, float]] = {}
    for iid, cdict in buckets.items():
        means[iid] = {cid: sum(vals) / len(vals) for cid, vals in cdict.items()}
    return means, item_family


def _cross_family_homogeneity(
    item_diffs_by_fam: Dict[str, List[float]],
    delta_het: float,
    b_boot: int = 2_000,
    seed: int = 20261206,
) -> Dict[str, Any]:
    """Check v4.9 Section 3.2 cross-generator homogeneity: same sign + 90% CI upper of Delta_max <= delta_het."""
    fam_means: Dict[str, float] = {}
    for fam in FAMILIES:
        vals = item_diffs_by_fam.get(fam, [])
        if not vals:
            return {"status": "incomplete_families"}
        fam_means[fam] = sum(vals) / len(vals)

    signs = [1 if v > 0 else (-1 if v < 0 else 0) for v in fam_means.values()]
    same_sign = len(set(signs)) == 1 and signs[0] != 0
    obs_delta_max = max(fam_means.values()) - min(fam_means.values())

    rng = random.Random(seed + 41)
    boot_dmax = []
    for _ in range(b_boot):
        b_means = []
        for fam in FAMILIES:
            arr = item_diffs_by_fam[fam]
            n_f = len(arr)
            b_means.append(sum(arr[rng.randrange(n_f)] for _ in range(n_f)) / n_f)
        boot_dmax.append(max(b_means) - min(b_means))
    boot_dmax.sort()
    upper_90 = boot_dmax[min(b_boot - 1, int(round(0.90 * (b_boot - 1))))]

    return {
        "family_means": {k: round(v, 3) for k, v in fam_means.items()},
        "same_sign": same_sign,
        "delta_max_obs": round(obs_delta_max, 3),
        "delta_max_90_upper": round(upper_90, 3),
        "delta_het_threshold": delta_het,
        "homogeneity_gate_pass": bool(same_sign and upper_90 <= delta_het),
    }


def analyze_behavioral_results(
    records: List[Dict[str, Any]],
    delta_tok: float = 12.0,
    delta_het: float = 20.0,
    delta_min: float = 12.0,
    b_perm: int = 10_000,
    b_boot: int = 2_000,
    global_seed: int = 20261206,
) -> Dict[str, Any]:
    """Run the full pre-registered v4.9 behavioral inference suite on rollout records."""
    means, item_family = _compute_item_cell_means(records)

    # 1. Per-arm descriptive summary (mean RMST, censoring rate, P_64/128/256)
    arm_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        arm_rows[r["cell_id"]].append(r)

    arm_summary: Dict[str, Any] = {}
    for cid, rows in sorted(arm_rows.items()):
        n_r = len(rows)
        cens_rate = sum(int(r["censored"]) for r in rows) / n_r
        arm_summary[cid] = {
            "n_rollouts": n_r,
            "mean_rmst": round(sum(r["rmst_tokens"] for r in rows) / n_r, 3),
            "censoring_rate": round(cens_rate, 4),
            "censoring_flag_gt_15pct": cens_rate > 0.15,
            "P_stop_64": round(sum(r["stop_64"] for r in rows) / n_r, 4),
            "P_stop_128": round(sum(r["stop_128"] for r in rows) / n_r, 4),
            "P_stop_256": round(sum(r["stop_256"] for r in rows) / n_r, 4),
            "P_stop_384": round(sum(r.get("stop_384", int((not r["censored"]) and r["rmst_tokens"] <= 384)) for r in rows) / n_r, 4),
            "mean_rmst_256_sens": round(sum(r.get("rmst_256_sens", min(r["rmst_tokens"], 256)) for r in rows) / n_r, 3),
        }

    # 2. Compute item-level contrasts for the 6 Co-Primary + 2 Key Secondary contrasts
    contrast_specs = {
        "1a_C7_minus_C3": ({"C7", "C3"}, lambda c: c["C7"] - c["C3"]),
        "1b_C10_minus_C6": ({"C10", "C6"}, lambda c: c["C10"] - c["C6"]),
        "2_sham_minus_filler": (
            {"C1", "C2", "C3", "C4", "C5", "C6"},
            lambda c: (((c["C3"] + c["C4"]) / 2.0 - c["C1"]) + ((c["C5"] + c["C6"]) / 2.0 - c["C2"])) / 2.0,
        ),
        "3_sham_pass_minus_fail": (
            {"C3", "C4", "C5", "C6"},
            lambda c: ((c["C3"] + c["C5"]) - (c["C4"] + c["C6"])) / 2.0,
        ),
        "4_sham_cand_flip": (
            {"C3", "C4", "C5", "C6"},
            lambda c: ((c["C3"] + c["C4"]) - (c["C5"] + c["C6"])) / 2.0,
        ),
        "5_sham_congruence_inter": (
            {"C3", "C4", "C5", "C6"},
            lambda c: ((c["C3"] + c["C6"]) - (c["C4"] + c["C5"])) / 2.0,
        ),
        "sec_1_interaction": (
            {"C3", "C6", "C7", "C10"},
            lambda c: (c["C7"] - c["C3"]) - (c["C10"] - c["C6"]),
        ),
        "sec_filler_minus_none": (
            {"C0a", "C0b", "C1", "C2"},
            lambda c: ((c["C1"] - c["C0a"]) + (c["C2"] - c["C0b"])) / 2.0,
        ),
    }

    raw_results: Dict[str, Any] = {}
    for idx, (cname, (req_cells, fn)) in enumerate(contrast_specs.items()):
        diffs: List[float] = []
        by_fam: Dict[str, List[float]] = defaultdict(list)
        for iid in sorted(means.keys()):
            cdict = means[iid]
            if req_cells.issubset(cdict.keys()):
                val = fn(cdict)
                diffs.append(val)
                by_fam[item_family[iid]].append(val)
        if not diffs:
            continue
        direction = COPRIMARY_DIRECTIONS.get(cname, -1 if cname == "sec_1_interaction" else 0)
        res = _paired_contrast_inference(
            diffs,
            direction=direction,
            delta_tok=delta_tok,
            b_perm=b_perm,
            b_boot=b_boot,
            seed=global_seed + 100 * (idx + 1),
        )
        res["cross_family_homogeneity"] = _cross_family_homogeneity(
            by_fam, delta_het=delta_het, b_boot=b_boot, seed=global_seed + 100 * (idx + 1)
        )
        raw_results[cname] = res

    # 3. Holm-Bonferroni on the 6 Co-Primary family (strictly permutation p-values per v4.9!)
    coprimary_pvals = {
        k: raw_results[k]["p_perm_two_sided"]
        for k in COPRIMARY_DIRECTIONS
        if k in raw_results
    }
    holm_adj = _holm_adjust(coprimary_pvals) if coprimary_pvals else {}
    coprimary_report: Dict[str, Any] = {}
    for k, adj_p in holm_adj.items():
        entry = dict(raw_results[k])
        entry["p_holm_perm"] = round(adj_p, 6)
        entry["holm_sig_0_05"] = bool(adj_p < 0.05)
        entry["confirmed_L1_item"] = bool(
            adj_p < 0.05
            and (COPRIMARY_DIRECTIONS[k] == 0 or entry["direction_matches_prediction"])
            and abs(entry["estimate_tokens"]) >= delta_min
        )
        coprimary_report[k] = entry

    # 4. Falsification Condition 3 (IUT): filler-none sig (two-sided 0.05) AND #1a/#1b/#2 all TOST pass
    falsif_3 = {"evaluable": False}
    if all(k in raw_results for k in ("sec_filler_minus_none", "1a_C7_minus_C3", "1b_C10_minus_C6", "2_sham_minus_filler")):
        fn_sig = raw_results["sec_filler_minus_none"]["p_perm_two_sided"] < 0.05
        tost_joint = all(
            raw_results[k]["tost_pass"]
            for k in ("1a_C7_minus_C3", "1b_C10_minus_C6", "2_sham_minus_filler")
        )
        falsif_3 = {
            "evaluable": True,
            "filler_minus_none_p": raw_results["sec_filler_minus_none"]["p_perm_two_sided"],
            "tost_1a": raw_results["1a_C7_minus_C3"]["tost_pass"],
            "tost_1b": raw_results["1b_C10_minus_C6"]["tost_pass"],
            "tost_2": raw_results["2_sham_minus_filler"]["tost_pass"],
            "triggered_length_prior_dominance": bool(fn_sig and tost_joint),
        }

    # 5. Reused 2x2 Consistency Extension (A=(C3+C4)/2, B=(C5+C6)/2, C=(Ext_C_p+f)/2, D=(Ext_D_p+f)/2)
    req_2x2 = {"C3", "C4", "C5", "C6", "Ext_C_pass", "Ext_C_fail", "Ext_D_pass", "Ext_D_fail"}
    ext_items = [iid for iid in sorted(means.keys()) if req_2x2.issubset(means[iid].keys())]
    ext_2x2_report: Dict[str, Any] = {"n_items": len(ext_items)}
    if ext_items:
        diffs_AB, diffs_DC, diffs_S, diffs_C, diffs_D, diffs_4_sub = [], [], [], [], [], []
        for iid in ext_items:
            c = means[iid]
            A = (c["C3"] + c["C4"]) / 2.0
            B = (c["C5"] + c["C6"]) / 2.0
            C = (c["Ext_C_pass"] + c["Ext_C_fail"]) / 2.0
            D = (c["Ext_D_pass"] + c["Ext_D_fail"]) / 2.0
            d4 = ((c["C3"] + c["C4"]) - (c["C5"] + c["C6"])) / 2.0
            diffs_AB.append(A - B)
            diffs_DC.append(D - C)
            diffs_S.append(((A - B) - (D - C)) / 2.0)
            diffs_C.append(((A - B) + (D - C)) / 2.0)
            diffs_D.append(((A + B) - (C + D)) / 2.0)
            diffs_4_sub.append(d4)

        max_identity_err = max(abs(ab - d4) for ab, d4 in zip(diffs_AB, diffs_4_sub))
        if max_identity_err > 1e-9:
            raise AssertionError(f"Exact identity (A - B) === #4 violated! max_err={max_identity_err}")

        ext_raw = {
            "simple_A_minus_B": _paired_contrast_inference(diffs_AB, -1, delta_tok, b_perm, b_boot, global_seed + 701),
            "simple_D_minus_C": _paired_contrast_inference(diffs_DC, 0, delta_tok, b_perm, b_boot, global_seed + 702),
            "S_consistency_main": _paired_contrast_inference(diffs_S, -1, delta_tok, b_perm, b_boot, global_seed + 703),
            "C_candidate_main": _paired_contrast_inference(diffs_C, 0, delta_tok, b_perm, b_boot, global_seed + 704),
            "D_derivation_arith_inter": _paired_contrast_inference(diffs_D, 0, delta_tok, b_perm, b_boot, global_seed + 705),
        }
        fam3_p = {k: ext_raw[k]["p_perm_two_sided"] for k in ("S_consistency_main", "C_candidate_main", "D_derivation_arith_inter")}
        fam3_holm = _holm_adjust(fam3_p)
        for k, ap in fam3_holm.items():
            ext_raw[k]["p_holm_3family"] = round(ap, 6)
            ext_raw[k]["holm_sig_0_05"] = bool(ap < 0.05)

        ext_2x2_report.update(
            {
                "exact_identity_AB_equals_4_max_err": max_identity_err,
                "contrasts": ext_raw,
            }
        )

    # 6. Nested Small vs. Large wrong magnitude check within sham (C3+C4)/2 - wrong_small vs wrong_large
    tier_buckets: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["cell_id"] in ("C3", "C4"):
            tier_buckets[r["item_id"]]["correct_sham"].append(float(r["rmst_tokens"]))
        elif r["cell_id"] in ("C5", "C6"):
            tier_buckets[r["item_id"]][f"wrong_{r['wrong_tier']}"].append(float(r["rmst_tokens"]))
    mag_diffs = []
    for iid, d in sorted(tier_buckets.items()):
        if {"correct_sham", "wrong_small", "wrong_large"}.issubset(d.keys()):
            c_m = sum(d["correct_sham"]) / len(d["correct_sham"])
            ws_m = sum(d["wrong_small"]) / len(d["wrong_small"])
            wl_m = sum(d["wrong_large"]) / len(d["wrong_large"])
            # (correct - wrong_large) - (correct - wrong_small) = wrong_small - wrong_large
            mag_diffs.append((c_m - wl_m) - (c_m - ws_m))
    mag_report = (
        _paired_contrast_inference(mag_diffs, 0, delta_tok, b_perm, b_boot, global_seed + 888)
        if mag_diffs
        else {"n_items": 0}
    )

    return {
        "delta_tok": delta_tok,
        "delta_het": delta_het,
        "delta_min": delta_min,
        "b_perm": b_perm,
        "b_boot": b_boot,
        "arm_summary": arm_summary,
        "coprimary_6_holm": coprimary_report,
        "key_secondary": {
            k: raw_results[k]
            for k in ("sec_1_interaction", "sec_filler_minus_none")
            if k in raw_results
        },
        "nested_wrong_magnitude_large_vs_small": mag_report,
        "falsification_3_length_prior_IUT": falsif_3,
        "reused_2x2_extension": ext_2x2_report,
    }


# ---------------------------------------------------------------------------
# Local Smoke Test (`--dry-run-stats`): Verifies Lock Guard + All Formulas
# ---------------------------------------------------------------------------

def run_dry_run_self_test() -> None:
    import tempfile

    print("=== [1/3] Testing D_confirm SAP Lock Guard ===")
    with tempfile.TemporaryDirectory() as td:
        p_draft = Path(td) / "SAP_draft.md"
        p_draft.write_text("STATUS: DRAFT_PENDING_HUMAN_SIGNOFF\n[PENDING HUMAN BLIND CODING]\n", encoding="utf-8")
        try:
            verify_sap_lock_for_confirm(p_draft)
            raise AssertionError("FAIL: Draft SAP should have been blocked!")
        except PermissionError:
            print("  PASS: Unlocked draft SAP cleanly blocked D_confirm access.")

        p_half = Path(td) / "SAP_half.md"
        p_half.write_text("STATUS: LOCKED\nSlot: [PENDING HUMAN BLIND CODING]\n", encoding="utf-8")
        try:
            verify_sap_lock_for_confirm(p_half)
            raise AssertionError("FAIL: SAP with pending human blind coding should have been blocked!")
        except PermissionError:
            print("  PASS: SAP with remaining [PENDING HUMAN BLIND CODING] cleanly blocked.")

        p_ok = Path(td) / "SAP_locked.md"
        p_ok.write_text("# SAP v4.9.1\nSTATUS: LOCKED\nAll gates passed.\n", encoding="utf-8")
        lock_meta = verify_sap_lock_for_confirm(p_ok)
        assert lock_meta["status"] == "LOCKED"
        print(f"  PASS: Locked SAP accepted (sha256={lock_meta['sap_sha256'][:12]}...).")

    print("\n=== [2/3] Testing D_discover Manifest & v4.9.1 Token Alignment ===")
    pool = generate_five_partition_pool(global_seed=20261206)
    disc_items = select_stratified_items(pool["D_discover"], n_per_family=5)  # 15 items smoke test
    ext_items = select_stratified_items(pool["D_discover"], n_per_family=3)   # 9 items 2x2 subset
    tasks, max_diff = build_rollout_manifest(
        disc_items,
        ext_items,
        m_main=4,
        m_secondary=2,
        m_ext_per_verdict=2,
        active_cells=list(ALL_12_CELLS) + list(EXT_2X2_CELLS),
        count_fn=None,
    )
    assert max_diff <= 2, f"Expected max_diff <= 2, got {max_diff}"
    print(f"  PASS: Built {len(tasks)} randomized tasks on 15 D_discover items | max_tok_diff={max_diff}.")

    print("\n=== [3/3] Testing Full v4.9 Statistical Inference Suite (Synthetic Data) ===")
    # Synthetic ground truth matching Day-1b directions:
    # C0a=30, C0b=40, C1=120, C2=125, C3=75, C4=115, C5=95, C6=120, C7=25, C10=160, Ext_C=100, Ext_D=130
    true_means = {
        "C0a": 30.0, "C0b": 40.0, "C1": 120.0, "C2": 125.0,
        "C3": 75.0, "C4": 115.0, "C5": 95.0, "C6": 120.0,
        "C7": 25.0, "C8": 90.0, "C9": 60.0, "C10": 160.0,
        "Ext_C_pass": 90.0, "Ext_C_fail": 110.0,
        "Ext_D_pass": 120.0, "Ext_D_fail": 140.0,
    }
    rng = random.Random(20261206)
    synth_records = []
    full_disc = select_stratified_items(pool["D_discover"], n_per_family=20)  # 60 items
    for it in full_disc:
        item_re = rng.gauss(0.0, 12.0)
        for cid, mu in true_means.items():
            for m in range(4):
                wt = "none" if cid not in WRONG_CELLS else ("small" if m % 2 == 0 else "large")
                extra = 10.0 if wt == "large" else 0.0
                val = max(1.0, min(256.0, mu + item_re + extra + rng.gauss(0.0, 8.0)))
                cens = val >= 256.0
                synth_records.append(
                    {
                        "item_id": it.item_id,
                        "family": it.family,
                        "cell_id": cid,
                        "wrong_tier": wt,
                        "rmst_tokens": val,
                        "censored": cens,
                        "stop_64": int(not cens and val <= 64),
                        "stop_128": int(not cens and val <= 128),
                        "stop_256": int(not cens and val <= 256),
                    }
                )
    t0 = time.time()
    report = analyze_behavioral_results(synth_records, b_perm=1000, b_boot=500)
    dt = time.time() - t0
    assert report["coprimary_6_holm"]["1a_C7_minus_C3"]["confirmed_L1_item"] is True
    assert report["coprimary_6_holm"]["1b_C10_minus_C6"]["confirmed_L1_item"] is True
    assert report["reused_2x2_extension"]["exact_identity_AB_equals_4_max_err"] < 1e-9
    assert report["falsification_3_length_prior_IUT"]["triggered_length_prior_dominance"] is False
    print(f"  PASS: Inference suite completed in {dt:.2f}s!")
    print(
        "  Sample estimates: "
        f"#1a={report['coprimary_6_holm']['1a_C7_minus_C3']['estimate_tokens']} (p_holm={report['coprimary_6_holm']['1a_C7_minus_C3']['p_holm_perm']}), "
        f"#1b={report['coprimary_6_holm']['1b_C10_minus_C6']['estimate_tokens']}, "
        f"#4={report['coprimary_6_holm']['4_sham_cand_flip']['estimate_tokens']}, "
        f"2x2_S={report['reused_2x2_extension']['contrasts']['S_consistency_main']['estimate_tokens']}"
    )
    print("\nALL PHASE 1 BEHAVIOR RUNNER SELF-TESTS PASSED!")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 2 (v4.9.1) Phase 1 Behavioral Runner & Analyzer")
    parser.add_argument("--dry-run-stats", action="store_true", help="Run local SAP guard + formula unit tests (0 GPU)")
    parser.add_argument("--analyze-only", action="store_true", help="Analyze existing rollouts JSONL without GPU")
    parser.add_argument("--partition", choices=["D_discover", "D_confirm", "D_gate"], default="D_discover")
    parser.add_argument(
        "--preset",
        choices=["discover", "confirm", "qwen3_1a"],
        default="discover",
        help="Pre-configured rollout scale preset",
    )
    parser.add_argument(
        "--sap-lock-file",
        type=Path,
        default=_THIS_DIR.parent / "SAP_v4.9.1_checklist_B.md",
        help="Required locked SAP file whenever --partition D_confirm is used",
    )
    parser.add_argument("--model-id", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    parser.add_argument("--out-dir", type=Path, default=_THIS_DIR / "results_behavior")
    parser.add_argument("--n-per-family", type=int, default=None)
    parser.add_argument("--ext-per-family", type=int, default=30)
    parser.add_argument("--m-main", type=int, default=None)
    parser.add_argument("--m-secondary", type=int, default=None)
    parser.add_argument("--m-ext-per-verdict", type=int, default=None)
    parser.add_argument("--tau-max", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=1536)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--forced-continue", action="store_true", help="Suppress </think> with logit_bias + bad_words")
    parser.add_argument("--delta-tok", type=float, default=12.0)
    parser.add_argument("--delta-het", type=float, default=20.0)
    parser.add_argument("--delta-min", type=float, default=12.0)
    parser.add_argument("--b-perm", type=int, default=10_000)
    parser.add_argument("--b-boot", type=int, default=2_000)
    parser.add_argument("--global-seed", type=int, default=20261206)
    parser.add_argument("--shard-idx", type=int, default=0, help="0-based shard index for dual-GPU parallel rollouts")
    parser.add_argument("--num-shards", type=int, default=1, help="Total shards (e.g., 2 for two-GPU sharding)")
    parser.add_argument("--merge-jsonls", nargs="*", type=Path, default=None, help="Merge shard JSONLs and run full analysis")
    parser.add_argument("--drive-backup-dir", type=Path, default=None, help="Optional Google Drive dir for periodic safe checkpoint copies")
    args = parser.parse_args()

    if args.dry_run_stats:
        run_dry_run_self_test()
        return

    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(f"Invalid shard config: shard_idx={args.shard_idx}, num_shards={args.num_shards}")

    # HARD SAP LOCK CHECK FOR D_CONFIRM!
    lock_meta: Optional[Dict[str, Any]] = None
    if args.partition == "D_confirm":
        lock_meta = verify_sap_lock_for_confirm(args.sap_lock_file)
        print(f"[SAP LOCK VERIFIED] {json.dumps(lock_meta)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_suffix = f"_shard{args.shard_idx}of{args.num_shards}" if args.num_shards > 1 else ""
    rollout_jsonl = args.out_dir / f"rollouts_{args.partition}_{args.preset}{shard_suffix}.jsonl"
    summary_json = args.out_dir / f"analysis_{args.partition}_{args.preset}.json"

    if args.merge_jsonls:
        merged: Dict[str, Dict[str, Any]] = {}
        for mp in args.merge_jsonls:
            part = load_completed_keys(mp, key_field="task_key")
            print(f"[Merge] Loaded {len(part):,} unique records from {mp}")
            merged.update(part)
        full_jsonl = args.out_dir / f"rollouts_{args.partition}_{args.preset}.jsonl"
        with full_jsonl.open("w", encoding="utf-8") as mf:
            for k in sorted(merged.keys()):
                mf.write(json.dumps(merged[k], ensure_ascii=False) + "\n")
        rollout_jsonl = full_jsonl
        args.analyze_only = True
        print(f"[Merge] Wrote {len(merged):,} unified unique records -> {full_jsonl}")

    if not args.analyze_only:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        count_fn = lambda s: len(tokenizer.encode(s, add_special_tokens=False))

        pool = generate_five_partition_pool(global_seed=args.global_seed)
        if args.preset == "qwen3_1a":
            n_fam = args.n_per_family or (60 if args.partition == "D_confirm" else 50)
            m_main = args.m_main or 64
            m_sec = 0
            m_ext = 0
            active_cells = ("C3", "C7")
        elif args.preset == "confirm":
            n_fam = args.n_per_family or 60  # Hard floor: >= 180 items
            m_main = args.m_main or 64
            m_sec = args.m_secondary or 32
            m_ext = args.m_ext_per_verdict or 32
            active_cells = list(ALL_12_CELLS) + list(EXT_2X2_CELLS)
        else:  # discover
            n_fam = args.n_per_family or 50  # 150 items on D_discover
            m_main = args.m_main or 32
            m_sec = args.m_secondary or 16
            m_ext = args.m_ext_per_verdict or 16
            active_cells = list(ALL_12_CELLS) + list(EXT_2X2_CELLS)

        items = select_stratified_items(pool[args.partition], n_per_family=n_fam)
        ext_items = select_stratified_items(pool[args.partition], n_per_family=min(args.ext_per_family, n_fam))

        tasks, max_tok_diff = build_rollout_manifest(
            items=items,
            ext_2x2_items=ext_items,
            m_main=m_main,
            m_secondary=m_sec,
            m_ext_per_verdict=m_ext,
            active_cells=active_cells,
            count_fn=count_fn,
            global_seed=args.global_seed,
        )
        total_full = len(tasks)
        if args.num_shards > 1:
            tasks = [t for i, t in enumerate(tasks) if i % args.num_shards == args.shard_idx]
        print(f"[Manifest] partition={args.partition} | items={len(items)} | shard={args.shard_idx}/{args.num_shards} | tasks={len(tasks)}/{total_full} | max_tok_diff={max_tok_diff}")
        if max_tok_diff > 2:
            raise ValueError(f"Exact tokenizer alignment violated: max_tok_diff={max_tok_diff} > 2")

        run_vllm_rollouts(
            model_id=args.model_id,
            tasks=tasks,
            out_jsonl=rollout_jsonl,
            tau_max=args.tau_max,
            batch_size=args.batch_size,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            forced_continue=args.forced_continue,
            global_seed=args.global_seed,
            drive_backup_dir=args.drive_backup_dir,
        )
        if args.num_shards > 1:
            print(f"[Shard {args.shard_idx}/{args.num_shards} DONE] Saved {rollout_jsonl}. Run --merge-jsonls after all shards complete.")
            return

    # Load and analyze
    all_records = list(load_completed_keys(rollout_jsonl, key_field="task_key").values())
    if not all_records:
        raise FileNotFoundError(f"No completed records found at {rollout_jsonl}")

    report = analyze_behavioral_results(
        all_records,
        delta_tok=args.delta_tok,
        delta_het=args.delta_het,
        delta_min=args.delta_min,
        b_perm=args.b_perm,
        b_boot=args.b_boot,
        global_seed=args.global_seed,
    )
    report["partition"] = args.partition
    report["preset"] = args.preset
    report["sap_lock_meta"] = lock_meta
    summary_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Analysis Saved] {summary_json}")


if __name__ == "__main__":
    main()
