#!/usr/bin/env python3
"""
Pre-Submission Dual-Rater Human Blind-Coding Audit & Cohen's Kappa Scorer (AMEND-20261208-B)
============================================================================================
Evaluates independent human blind coding exported from `day1_pilot/blind_coding_tool.html`
against:
  1. Inter-rater reliability (`Human Rater 1 vs. Human Rater 2`, Cohen's kappa >= 0.70)
  2. Cross-family LLM-Judge calibration (`Human vs. MiniMax 4`, Cohen's kappa >= 0.70)

Usage:
  python score_human_vs_judge_kappa.py --self-test
  python score_human_vs_judge_kappa.py \
      --judge-json paper2_v491_blind_coding_2026-12-08.json \
      --human1-json human_rater1_export.json \
      --human2-json human_rater2_export.json \
      --out-json human_kappa_audit_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def cohens_kappa(y1: List[str], y2: List[str]) -> Dict[str, Any]:
    assert len(y1) == len(y2) and len(y1) > 0
    n = len(y1)
    labels = sorted(set(y1) | set(y2))
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    pe = sum((c1[l] / n) * (c2[l] / n) for l in labels)
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)

    # Bootstrap 95% CI
    rng = random.Random(20261210)
    boots = []
    for _ in range(2000):
        idxs = [rng.randrange(n) for _ in range(n)]
        b1 = [y1[i] for i in idxs]
        b2 = [y2[i] for i in idxs]
        b_po = sum(1 for a, b in zip(b1, b2) if a == b) / n
        bc1, bc2 = Counter(b1), Counter(b2)
        b_pe = sum((bc1[l] / n) * (bc2[l] / n) for l in labels)
        bk = 1.0 if abs(1.0 - b_pe) < 1e-12 else (b_po - b_pe) / (1.0 - b_pe)
        boots.append(bk)
    boots.sort()

    conf = {a: {b: 0 for b in labels} for a in labels}
    for a, b in zip(y1, y2):
        conf[a][b] += 1

    return {
        "n": n,
        "percent_agreement": round(po, 4),
        "chance_agreement_pe": round(pe, 4),
        "cohens_kappa": round(kappa, 4),
        "ci95_boot": [round(boots[int(0.025 * len(boots))], 4), round(boots[int(0.975 * len(boots))], 4)],
        "passes_gate_0_70": bool(kappa >= 0.70),
        "confusion_matrix": conf,
    }


def compare_two_exports(
    d_a: Dict[str, Any],
    d_b: Dict[str, Any],
    label_a: str,
    label_b: str,
) -> Dict[str, Any]:
    ra = d_a.get("raw_ratings", {})
    rb = d_b.get("raw_ratings", {})
    out: Dict[str, Any] = {"pair": f"{label_a}_vs_{label_b}", "tabs": {}}

    for tab in ("synth", "err", "math"):
        ma = ra.get(tab, {})
        mb = rb.get(tab, {})
        common = sorted(set(ma.keys()) & set(mb.keys()))
        if not common:
            continue
        ya = [str(ma[k]) for k in common]
        yb = [str(mb[k]) for k in common]
        res = cohens_kappa(ya, yb)
        disagreements = [
            {"id": k, label_a: ma[k], label_b: mb[k]}
            for k in common
            if str(ma[k]) != str(mb[k])
        ]
        tab_entry: Dict[str, Any] = {
            "multiclass": res,
            "n_disagreements": len(disagreements),
            "disagreement_items": disagreements,
        }
        if tab == "err":
            # Binary Error-Notice metric used in D_gate (notices_error vs other)
            ya_bin = ["notices_error" if v == "notices_error" else "other" for v in ya]
            yb_bin = ["notices_error" if v == "notices_error" else "other" for v in yb]
            tab_entry["binary_error_notice"] = cohens_kappa(ya_bin, yb_bin)
        out["tabs"][tab] = tab_entry
    return out


def run_self_test() -> None:
    root = Path(__file__).resolve().parent
    judge_p = root / "paper2_v491_blind_coding_2026-12-08.json"
    j = json.loads(judge_p.read_text(encoding="utf-8"))
    # Synthetic perturbed copy (~93% agreement) to verify kappa + disagreement report
    rng = random.Random(42)
    sim = json.loads(json.dumps(j))
    err_keys = sorted(sim["raw_ratings"]["err"].keys())
    for k in rng.sample(err_keys, 4):
        cur = sim["raw_ratings"]["err"][k]
        sim["raw_ratings"]["err"][k] = "routine_recheck" if cur == "notices_error" else "notices_error"
    rep = compare_two_exports(j, sim, "MiniMax4", "SimHuman")
    k_multi = rep["tabs"]["err"]["multiclass"]["cohens_kappa"]
    k_bin = rep["tabs"]["err"]["binary_error_notice"]["cohens_kappa"]
    assert 0.80 <= k_multi <= 0.95, f"Unexpected multiclass kappa: {k_multi}"
    assert 0.80 <= k_bin <= 0.95, f"Unexpected binary kappa: {k_bin}"
    assert rep["tabs"]["err"]["n_disagreements"] == 4
    print(f"SELF-TEST PASSED! Tab 2 (4/60 flips): multiclass kappa={k_multi}, binary kappa={k_bin}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Dual-Rater Human Blind Coding vs MiniMax 4 (AMEND-20261208-B)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--judge-json", type=Path, default=Path(__file__).resolve().parent / "paper2_v491_blind_coding_2026-12-08.json")
    ap.add_argument("--human1-json", type=Path, default=None)
    ap.add_argument("--human2-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "human_kappa_audit_report.json")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.human1_json is None:
        ap.error("--human1-json is required unless --self-test is passed.")

    judge_b = args.judge_json.read_bytes()
    h1_b = args.human1_json.read_bytes()
    judge = json.loads(judge_b.decode("utf-8"))
    h1 = json.loads(h1_b.decode("utf-8"))

    report: Dict[str, Any] = {
        "amendment": "AMEND-20261208-B",
        "files_sha256": {
            "judge_minimax4": hashlib.sha256(judge_b).hexdigest(),
            "human1": hashlib.sha256(h1_b).hexdigest(),
        },
        "comparisons": {
            "human1_vs_minimax4": compare_two_exports(h1, judge, "Human1", "MiniMax4"),
        },
    }

    if args.human2_json is not None:
        h2_b = args.human2_json.read_bytes()
        h2 = json.loads(h2_b.decode("utf-8"))
        report["files_sha256"]["human2"] = hashlib.sha256(h2_b).hexdigest()
        report["comparisons"]["human1_vs_human2"] = compare_two_exports(h1, h2, "Human1", "Human2")
        report["comparisons"]["human2_vs_minimax4"] = compare_two_exports(h2, judge, "Human2", "MiniMax4")

    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved audit report: {args.out_json}")
    for cname, cres in report["comparisons"].items():
        print(f"\n=== {cname} ===")
        for tab, tinfo in cres["tabs"].items():
            mc = tinfo["multiclass"]
            print(f"  Tab [{tab:5s}] multiclass: kappa={mc['cohens_kappa']:.4f} CI95={mc['ci95_boot']} agree={mc['percent_agreement']:.3f} pass={mc['passes_gate_0_70']} (disagree={tinfo['n_disagreements']})")
            if "binary_error_notice" in tinfo:
                bn = tinfo["binary_error_notice"]
                print(f"  Tab [{tab:5s}] binary EN : kappa={bn['cohens_kappa']:.4f} CI95={bn['ci95_boot']} agree={bn['percent_agreement']:.3f} pass={bn['passes_gate_0_70']}")


if __name__ == "__main__":
    main()
