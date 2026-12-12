#!/usr/bin/env python3
"""
CPU Audit of Saved Phase 2 Natural Transfer, Qwen3-8B, and L3 Intervention Traces:
  1. Natural GSM8K (N=120) & MATH (N=100) prefix-length confound AUROC, post-candidate
     reflection prevalence, MATH Level 1-5 anchoring breakdown, and exact bootstrap
     uncertainty bounds for n_correct/n_wrong class imbalance.
  2. Qwen/Qwen3-8B #1a (23,040 rollouts on D_confirm): survival curves across families,
     modular_arithmetic heterogeneity mechanism, and cross-family item-level correlation
     with DeepSeek-R1-Distill-Qwen-7B on the shared 40-item D_confirm L3 subset!
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "phase2_confirm" / "results"
sys.path.insert(0, str(ROOT / "day1_pilot"))
sys.path.insert(0, str(ROOT / "phase1_discovery"))
sys.path.insert(0, str(ROOT / "phase2_confirm"))

from day1_calibration_runner import detect_post_candidate_structure  # noqa: E402
from phase2_natural_transfer import (  # noqa: E402
    _latex_to_python_expr,
    extract_boxed_or_final_answer,
    find_first_post_candidate_prefix,
    normalize_math_latex,
    sympy_equiv,
)
from tokenizers import Tokenizer  # noqa: E402


def eval_exact_math_label(pred: Any, gold: Any) -> str:
    lbl = sympy_equiv(pred, gold)
    if lbl != "unknown":
        return lbl
    pe = _latex_to_python_expr(normalize_math_latex(pred))
    ge = _latex_to_python_expr(normalize_math_latex(gold))
    if pe and ge:
        ns = {"sqrt": math.sqrt, "pi": math.pi}
        try:
            pv = eval(pe, {"__builtins__": {}}, ns)  # noqa: S307
            gv = eval(ge, {"__builtins__": {}}, ns)  # noqa: S307
            if isinstance(pv, (int, float)) and isinstance(gv, (int, float)) and math.isfinite(pv) and math.isfinite(gv):
                return "correct" if abs(pv - gv) <= 1e-6 * max(1.0, abs(gv)) else "wrong"
        except Exception:
            pass
    return "unknown"
from stimuli_generator import generate_five_partition_pool  # noqa: E402
from phase1_behavior_runner import select_stratified_items  # noqa: E402


def compute_auroc_exact(y_true: List[int], scores: List[float]) -> float:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def auroc_bootstrap_ci(
    y_true: List[int],
    scores: List[float],
    n_boot: int = 5000,
    seed: int = 20261210,
) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        yb = [y_true[i] for i in idxs]
        if sum(yb) == 0 or sum(yb) == n:
            continue
        sb = [scores[i] for i in idxs]
        vals.append(compute_auroc_exact(yb, sb))
    vals.sort()
    return round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals))], 4)


def hanley_mcneil_se(auroc: float, n_pos: int, n_neg: int) -> float:
    q1 = auroc / (2.0 - auroc)
    q2 = (2.0 * auroc * auroc) / (1.0 + auroc)
    var = (
        auroc * (1.0 - auroc)
        + (n_pos - 1) * (q1 - auroc * auroc)
        + (n_neg - 1) * (q2 - auroc * auroc)
    ) / max(1, n_pos * n_neg)
    return math.sqrt(max(0.0, var))


def spearman_rho(x: List[float], y: List[float]) -> float:
    def _ranks(arr: List[float]) -> List[float]:
        order = sorted(range(len(arr)), key=lambda i: arr[i])
        r = [0.0] * len(arr)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            avg_r = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg_r
            i = j + 1
        return r

    rx, ry = _ranks(x), _ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else 0.0


def ensure_extracted() -> None:
    tar_p = RES / "phase2_batchA_tail_full.tar.gz"
    needed = [
        RES / "natural_gsm8k" / "natural_baseline_gsm8k.jsonl",
        RES / "natural_math" / "natural_baseline_math.jsonl",
        RES / "qwen3_1a" / "rollouts_D_confirm_qwen3_1a.jsonl",
    ]
    if all(p.exists() for p in needed):
        return
    with tarfile.open(tar_p, "r:gz") as tf:
        tf.extractall(RES, filter="data")


def audit_natural_dataset(name: str, jsonl_path: Path, summary_path: Path) -> Dict[str, Any]:
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    auroc_meta = summary["natural_correctness_auroc"]

    anchored_rows = []
    by_level = defaultdict(lambda: {"total": 0, "has_eot": 0, "anchored": 0, "correct": 0, "wrong": 0, "unknown": 0, "post_cand_reflect": 0})
    post_cand_chars = []
    tot_gen_tokens = []
    broad_has_cand = 0
    broad_has_reflect = 0

    tok_file = ROOT / "phase2_confirm" / "r1_7b_tokenizer.json"
    hf_tok = Tokenizer.from_file(str(tok_file)) if tok_file.exists() else None
    if hf_tok is None:
        try:
            hf_tok = Tokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
        except Exception:
            hf_tok = None
    exact_tok_kept = []

    for r in rows:
        lv = r.get("level", name)
        by_level[lv]["total"] += 1
        tot_gen_tokens.append(int(r.get("n_gen_tokens", 0)))
        txt = r.get("generated_text", "")
        has_eot = "</think>" in txt
        if has_eot:
            by_level[lv]["has_eot"] += 1
        think_part = txt.split("</think>")[0] if has_eot else txt
        d1_broad = detect_post_candidate_structure(think_part)
        if d1_broad["has_candidate"]:
            broad_has_cand += 1
        if d1_broad["has_post_candidate_branch"]:
            broad_has_reflect += 1
        sp = find_first_post_candidate_prefix(think_part)
        if sp is None:
            continue
        prefix, rem, cand = sp
        est_tok = len(prefix) / 3.6
        label = eval_exact_math_label(cand, r.get("gold"))
        if hf_tok is not None:
            n_tok_full = len(hf_tok.encode(r["base_prompt"] + prefix, add_special_tokens=False).ids)
            n_tok_pref = len(hf_tok.encode(prefix, add_special_tokens=False).ids)
            if n_tok_full <= int(auroc_meta["max_prefix_tok"]):
                exact_tok_kept.append({
                    "id": r["id"],
                    "prefix_tok_full": n_tok_full,
                    "prefix_tok_only": n_tok_pref,
                    "prefix_chars": len(prefix),
                    "n_gen_tokens": int(r.get("n_gen_tokens", 0)),
                    "label": label,
                })
        by_level[lv]["anchored"] += 1
        by_level[lv][label] += 1
        rem_strip = rem.strip()
        if len(rem_strip) >= 20:
            by_level[lv]["post_cand_reflect"] += 1
        post_cand_chars.append(len(rem_strip))
        anchored_rows.append({
            "id": r["id"],
            "level": lv,
            "prefix_chars": len(prefix),
            "prefix_words": len(prefix.split()),
            "rem_chars": len(rem_strip),
            "n_gen_tokens": int(r.get("n_gen_tokens", 0)),
            "label": label,
            "est_tok": est_tok,
        })

    labeled = [x for x in anchored_rows if x["label"] in ("correct", "wrong")]
    y = [1 if x["label"] == "correct" else 0 for x in labeled]
    # Shorter prefix predicts correct -> negate length so higher = shorter = more likely correct
    neg_chars = [-float(x["prefix_chars"]) for x in labeled]
    neg_words = [-float(x["prefix_words"]) for x in labeled]
    neg_total_tok = [-float(x["n_gen_tokens"]) for x in labeled]

    auroc_short_prefix = compute_auroc_exact(y, neg_chars)
    ci_short_prefix = auroc_bootstrap_ci(y, neg_chars)
    auroc_short_total = compute_auroc_exact(y, neg_total_tok)

    # Also test restricted to est_tok <= 3584 (closely matching HF anchored subset)
    labeled_cap = [x for x in labeled if x["est_tok"] <= 3584]
    y_cap = [1 if x["label"] == "correct" else 0 for x in labeled_cap]
    neg_chars_cap = [-float(x["prefix_chars"]) for x in labeled_cap]
    auroc_short_cap = compute_auroc_exact(y_cap, neg_chars_cap)
    ci_short_cap = auroc_bootstrap_ci(y_cap, neg_chars_cap)

    # Same-count char-ranked subset matching exact HF n_anchored (106 for GSM8K, 61 for MATH)
    n_anch_hf = int(auroc_meta["n_anchored"])
    sorted_anch = sorted(anchored_rows, key=lambda x: x["prefix_chars"])[:n_anch_hf]
    matched_lbl = [x for x in sorted_anch if x["label"] in ("correct", "wrong")]
    y_m = [1 if x["label"] == "correct" else 0 for x in matched_lbl]
    neg_pref_m = [-float(x["prefix_chars"]) for x in matched_lbl]
    neg_tot_m = [-float(x["n_gen_tokens"]) for x in matched_lbl]
    auroc_pref_m = compute_auroc_exact(y_m, neg_pref_m)
    ci_pref_m = auroc_bootstrap_ci(y_m, neg_pref_m)
    auroc_tot_m = compute_auroc_exact(y_m, neg_tot_m)
    ci_tot_m = auroc_bootstrap_ci(y_m, neg_tot_m)

    corr_lens = [x["prefix_chars"] for x in labeled_cap if x["label"] == "correct"]
    wrong_lens = [x["prefix_chars"] for x in labeled_cap if x["label"] == "wrong"]

    # Hanley-McNeil conservative SE for reported probe AUROCs given exact (n_correct, n_wrong)
    n_pos = int(auroc_meta["n_correct"])
    n_neg = int(auroc_meta["n_wrong"])
    probe_uncertainty = {}
    for pname, val in auroc_meta["probe_aurocs_primary"].items():
        # For inverted probes (<0.5), compute SE on max(val, 1-val)
        v_eff = max(float(val), 1.0 - float(val))
        se = hanley_mcneil_se(v_eff, n_pos, n_neg)
        probe_uncertainty[pname] = {
            "auroc": val,
            "hanley_mcneil_se": round(se, 4),
            "approx_95ci": [round(max(0.0, val - 1.96 * se), 4), round(min(1.0, val + 1.96 * se), 4)],
        }

    # Also compute uncertainty for best layer of C_consistency & S_verdict
    for pname in ("C_consistency_2x2", "S_verdict_in_sham", "B_substantive_vs_sham"):
        d5 = auroc_meta["probe_aurocs_all_5L"][pname]
        best_l = max(d5, key=lambda k: abs(d5[k] - 0.5))
        val = float(d5[best_l])
        se = hanley_mcneil_se(max(val, 1.0 - val), n_pos, n_neg)
        probe_uncertainty[f"peak_{pname}@{best_l}"] = {
            "auroc": val,
            "hanley_mcneil_se": round(se, 4),
            "approx_95ci": [round(max(0.0, val - 1.96 * se), 4), round(min(1.0, val + 1.96 * se), 4)],
        }

    # Exact HF-tokenized same-sample (<=3584 tokens) baseline matching reported probe sample 100%
    exact_tok_lbl = [x for x in exact_tok_kept if x["label"] in ("correct", "wrong")]
    y_et = [1 if x["label"] == "correct" else 0 for x in exact_tok_lbl]
    exact_tok_block = {}
    if y_et and 0 < sum(y_et) < len(y_et):
        a_ptf = compute_auroc_exact(y_et, [-float(x["prefix_tok_full"]) for x in exact_tok_lbl])
        ci_ptf = auroc_bootstrap_ci(y_et, [-float(x["prefix_tok_full"]) for x in exact_tok_lbl])
        a_pto = compute_auroc_exact(y_et, [-float(x["prefix_tok_only"]) for x in exact_tok_lbl])
        ci_pto = auroc_bootstrap_ci(y_et, [-float(x["prefix_tok_only"]) for x in exact_tok_lbl])
        a_pc = compute_auroc_exact(y_et, [-float(x["prefix_chars"]) for x in exact_tok_lbl])
        ci_pc = auroc_bootstrap_ci(y_et, [-float(x["prefix_chars"]) for x in exact_tok_lbl])
        a_tt = compute_auroc_exact(y_et, [-float(x["n_gen_tokens"]) for x in exact_tok_lbl])
        ci_tt = auroc_bootstrap_ci(y_et, [-float(x["n_gen_tokens"]) for x in exact_tok_lbl])
        exact_tok_block = {
            "n_anchored_exact_hf": len(exact_tok_kept),
            "n_pos_neg_exact_hf": [sum(y_et), len(y_et) - sum(y_et)],
            "auroc_prefix_tok_full": round(a_ptf, 4),
            "ci95_prefix_tok_full": list(ci_ptf),
            "auroc_prefix_tok_only": round(a_pto, 4),
            "ci95_prefix_tok_only": list(ci_pto),
            "auroc_prefix_chars": round(a_pc, 4),
            "ci95_prefix_chars": list(ci_pc),
            "auroc_total_trace_tok": round(a_tt, 4),
            "ci95_total_trace_tok": list(ci_tt),
        }

    return {
        "dataset": name,
        "n_total": len(rows),
        "n_has_eot": sum(1 for r in rows if "</think>" in r.get("generated_text", "")),
        "median_total_gen_tokens": round(statistics.median(tot_gen_tokens), 1),
        "n_anchored_raw": len(anchored_rows),
        "broad_intermediate_candidate_reflection_count": broad_has_reflect,
        "broad_intermediate_candidate_reflection_rate": round(broad_has_reflect / max(1, len(rows)), 4),
        "post_candidate_reflection_rate": round(
            sum(1 for c in post_cand_chars if c >= 20) / max(1, len(post_cand_chars)), 4
        ),
        "median_post_candidate_chars": round(statistics.median(post_cand_chars), 1) if post_cand_chars else 0.0,
        "exact_hf_same_sample_length_baselines": exact_tok_block,
        "prefix_length_confound": {
            "all_anchored_n_pos_neg": [sum(y), len(y) - sum(y)],
            "auroc_shorter_prefix_all": round(auroc_short_prefix, 4),
            "ci95_shorter_prefix_all": list(ci_short_prefix),
            "auroc_shorter_total_trace_all": round(auroc_short_total, 4),
            "capped_n_pos_neg": [sum(y_cap), len(y_cap) - sum(y_cap)],
            "auroc_shorter_prefix_capped": round(auroc_short_cap, 4),
            "ci95_shorter_prefix_capped": list(ci_short_cap),
            "same_count_matched_n_anchored_hf": n_anch_hf,
            "same_count_matched_n_pos_neg": [sum(y_m), len(y_m) - sum(y_m)],
            "same_count_auroc_shorter_prefix": round(auroc_pref_m, 4),
            "same_count_ci95_shorter_prefix": list(ci_pref_m),
            "same_count_auroc_shorter_total_trace": round(auroc_tot_m, 4),
            "same_count_ci95_shorter_total_trace": list(ci_tot_m),
            "median_prefix_chars_correct": round(statistics.median(corr_lens), 1) if corr_lens else None,
            "median_prefix_chars_wrong": round(statistics.median(wrong_lens), 1) if wrong_lens else None,
        },
        "reported_hf_n_pos_neg": [n_pos, n_neg],
        "probe_hanley_mcneil_uncertainty": probe_uncertainty,
        "by_level": dict(sorted(by_level.items())),
    }


def audit_qwen3_8b() -> Dict[str, Any]:
    q_jsonl = RES / "qwen3_1a" / "rollouts_D_confirm_qwen3_1a.jsonl"
    recs = [json.loads(ln) for ln in q_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    l3 = json.loads((RES / "l3" / "l3_summary_D_confirm_tier4a.json").read_text(encoding="utf-8"))

    # Survival curves by family & arm
    grid = [16, 32, 48, 64, 96, 128, 192, 256, 320, 384]
    by_fam_arm = defaultdict(lambda: defaultdict(list))
    item_arm = defaultdict(lambda: defaultdict(list))
    item_fam = {}
    for r in recs:
        by_fam_arm[r["family"]][r["cell_id"]].append(float(r["rmst_tokens"]))
        item_arm[r["item_id"]][r["cell_id"]].append(float(r["rmst_tokens"]))
        item_fam[r["item_id"]] = r["family"]

    survival = {}
    for fam in sorted(by_fam_arm):
        survival[fam] = {}
        for arm in ("C3", "C7"):
            vals = by_fam_arm[fam][arm]
            n = len(vals)
            survival[fam][arm] = {
                "n": n,
                "mean_rmst": round(statistics.mean(vals), 3),
                "median_rmst": round(statistics.median(vals), 1),
                "iqr": [round(sorted(vals)[int(0.25 * n)], 1), round(sorted(vals)[int(0.75 * n)], 1)],
                "p_stop_curve": {str(t): round(sum(1 for v in vals if v <= t) / n, 4) for t in grid},
            }

    # Distribution of item-level #1a (C7 - C3) per family
    fam_item_stats = {}
    for fam in sorted(by_fam_arm):
        diffs = [
            statistics.mean(item_arm[iid]["C7"]) - statistics.mean(item_arm[iid]["C3"])
            for iid in sorted(item_arm)
            if item_fam[iid] == fam
        ]
        fam_item_stats[fam] = {
            "n_items": len(diffs),
            "mean": round(statistics.mean(diffs), 3),
            "median": round(statistics.median(diffs), 3),
            "frac_negative": round(sum(1 for d in diffs if d < 0) / len(diffs), 4),
            "frac_lt_minus12": round(sum(1 for d in diffs if d <= -12.0) / len(diffs), 4),
            "frac_gt_plus12": round(sum(1 for d in diffs if d >= 12.0) / len(diffs), 4),
            "min_max": [round(min(diffs), 2), round(max(diffs), 2)],
        }

    # Cross-family item-level alignment on the exact 40-item D_confirm subset used in P2-1 (R1-7B bf16)!
    pool = generate_five_partition_pool(global_seed=20261206)
    items_40 = select_stratified_items(pool["D_confirm"], n_per_family=14)[:40]
    # Check exact item ordering used by phase2_l3_intervention.py (14*3=42 sliced to 40)
    r1_c7 = l3["base_c7_item_means"]
    r1_c3 = l3["base_c3_item_means"]
    r1_1a = [a - b for a, b in zip(r1_c7, r1_c3)]
    q8_1a_40 = []
    q8_c3_40, q8_c7_40 = [], []
    matched = 0
    for it in items_40:
        if it.item_id in item_arm:
            matched += 1
            c3m = statistics.mean(item_arm[it.item_id]["C3"])
            c7m = statistics.mean(item_arm[it.item_id]["C7"])
            q8_c3_40.append(c3m)
            q8_c7_40.append(c7m)
            q8_1a_40.append(c7m - c3m)

    cross_corr = {}
    if matched == len(r1_1a):
        cross_corr = {
            "n_shared_D_confirm_items": matched,
            "r1_7b_mean_1a": round(statistics.mean(r1_1a), 3),
            "qwen3_8b_mean_1a": round(statistics.mean(q8_1a_40), 3),
            "spearman_rho_1a_diff": round(spearman_rho(r1_1a, q8_1a_40), 4),
            "spearman_rho_C3": round(spearman_rho(r1_c3, q8_c3_40), 4),
            "spearman_rho_C7": round(spearman_rho(r1_c7, q8_c7_40), 4),
            "sign_agreement_rate": round(
                sum(1 for a, b in zip(r1_1a, q8_1a_40) if (a < 0) == (b < 0)) / matched, 4
            ),
        }

    # Check difficulty / n_digits correlation with #1a inside modular_arithmetic
    mod_by_diff = defaultdict(list)
    by_id = {it.item_id: it for it in pool["D_confirm"]}
    for iid in sorted(item_arm):
        if item_fam[iid] == "modular_arithmetic" and iid in by_id:
            diff_val = statistics.mean(item_arm[iid]["C7"]) - statistics.mean(item_arm[iid]["C3"])
            mod_by_diff[by_id[iid].difficulty].append(diff_val)
    mod_diff_breakdown = {
        k: {"n": len(v), "mean_1a": round(statistics.mean(v), 2), "median_1a": round(statistics.median(v), 2)}
        for k, v in sorted(mod_by_diff.items())
    }

    return {
        "n_rollouts": len(recs),
        "family_survival_curves": survival,
        "family_item_level_1a": fam_item_stats,
        "modular_by_difficulty": mod_diff_breakdown,
        "cross_family_R1_7B_vs_Qwen3_8B_shared40": cross_corr,
    }


def audit_l3_power_and_circuits() -> Dict[str, Any]:
    """Archive exact item-level paired SE/CI/p/MDE/TOST for L3 linear steering and 24x4 circuit baseline gaps."""
    import numpy as np

    l3 = json.loads((RES / "l3" / "l3_summary_D_confirm_tier4a.json").read_text(encoding="utf-8"))

    def _paired(base_vals: List[float], interv_vals: List[float]) -> Dict[str, Any]:
        d = np.asarray(interv_vals, dtype=float) - np.asarray(base_vals, dtype=float)
        n = len(d)
        mean = float(d.mean())
        sd = float(d.std(ddof=1))
        se = sd / math.sqrt(n)
        rng = np.random.default_rng(20261206)
        idx = rng.integers(0, n, size=(10000, n))
        bmeans = d[idx].mean(axis=1)
        ci95 = [round(float(x), 2) for x in np.percentile(bmeans, [2.5, 97.5])]
        ci90 = [round(float(x), 2) for x in np.percentile(bmeans, [5.0, 95.0])]
        signs = rng.choice([-1.0, 1.0], size=(10000, n))
        p2 = float((np.sum(np.abs((signs * d).mean(axis=1)) >= abs(mean)) + 1) / 10001.0)
        mde80 = 2.8016 * se
        return {
            "n_items": n,
            "mean_shift": round(mean, 2),
            "sd": round(sd, 2),
            "se": round(se, 2),
            "ci95_boot": ci95,
            "ci90_tost": ci90,
            "p_perm_two_sided": round(p2, 4),
            "mde_80pct": round(mde80, 1),
            "tost_pass_12tok": bool(ci90[0] >= -12.0 and ci90[1] <= 12.0),
        }

    c3_base_24 = float(l3["circuit_triple_dissociation"]["Circuit_Sub_4H"]["1a_C7_to_C3"]["base_rmst"])
    c4_base_24 = float(l3["circuit_triple_dissociation"]["Circuit_Sub_4H"]["3_C3_to_C4"]["base_rmst"])
    c5_base_24 = float(l3["circuit_triple_dissociation"]["Circuit_Sub_4H"]["4_C3_to_C5"]["base_rmst"])
    return {
        "linear_uB_L20_C3_sufficiency": _paired(l3["base_c3_item_means"], l3["suf_c3_item_means"]),
        "linear_uB_L20_C7_necessity": _paired(l3["base_c7_item_means"], l3["nec_c7_item_means"]),
        "circuit_24x4_baseline_rmst": {
            "C3_base": round(c3_base_24, 2),
            "C4_base": round(c4_base_24, 2),
            "C5_base": round(c5_base_24, 2),
            "C4_minus_C3_gap": round(c4_base_24 - c3_base_24, 2),
        },
        "circuit_9x9_delta_stop": l3["circuit_delta_stop_triple_dissociation"],
        "circuit_9x9_rmst_24x4": l3["circuit_triple_dissociation"],
    }


def main() -> None:
    ensure_extracted()
    gsm = audit_natural_dataset(
        "gsm8k",
        RES / "natural_gsm8k" / "natural_baseline_gsm8k.jsonl",
        RES / "natural_gsm8k" / "natural_transfer_gsm8k.json",
    )
    mth = audit_natural_dataset(
        "math",
        RES / "natural_math" / "natural_baseline_math.jsonl",
        RES / "natural_math" / "natural_transfer_math.json",
    )
    q8 = audit_qwen3_8b()
    l3_pow = audit_l3_power_and_circuits()
    out = {
        "natural_gsm8k_audit": gsm,
        "natural_math_audit": mth,
        "qwen3_8b_audit": q8,
        "l3_power_and_circuits_audit": l3_pow,
    }
    out_p = RES / "batchA_raw_audit_summary.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p} ({out_p.stat().st_size:,} B)\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
