#!/usr/bin/env python3
"""
v4.9 Day-1 Calibration & Measurement Runner (Google Colab A100 / L4)
====================================================================
Implements ALL Day-1 pilot measurements strictly following v4.9:
  Task 1: Exact tokenizer boundary inspection (b_tok before </think>) for R1-Distill-Qwen-7B & Qwen3
  Task 2: 300 Difficulty-Stratified Natural MATH rollouts (60 x 5 levels, vLLM bf16)
          -> weighted post-candidate prevalence + 95% Wilson CI, mean gen length L_bar_pilot,
             SymPy parse coverage & unknown rate, human gold QA export
  Task 3: Per-arm Spurious Termination check on D_gate actual stimuli (C0a, C3, C7 x 100 each)
          -> per-arm 95% Wilson upper bound & post-EoT length bias check
  Task 4: 20-problem 12-Cell + Reused 2x2 Pilot (exact tokenizer +-2 token match, PPL balance table,
          Forced-Continuation Override Rate [C2, C5, C6, C10] & Error-Notice export [A, C, D],
          pilot run-to-run variance & conservative ICC upper bound)
  Task 5: B8 Intervention-Path Real Throughput Benchmark (X_interv tok/s)
          -> Batched Prefill-Patch + hook-free KV-cache decode (bf16), automatic Tier 4a/4b trigger calculation!
  Task 6: I16 L4 bf16 2-Forward + 1-Backward AtP Peak VRAM Stress Test
          -> Explicitly sets param.requires_grad_(False) on ALL model parameters, tests [512, 1024, 2048, 3072]
             with & without gradient checkpointing, ZERO quantization!

Includes:
  - Sample-level JSONL checkpoint resumption (Drive-persistent, randomized execution order)
  - Exact torch/vllm/CUDA/GPU environment manifest logging
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Statistical & Parsing Helpers (Pure Python / Standard Scientific Stack)
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Return (point_est, lower_95, upper_95) via Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def deterministic_seed(key: str, global_seed: int = 20261206) -> int:
    digest = hashlib.sha256(f"{global_seed}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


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


def append_jsonl(jsonl_path: Path, record: Dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def extract_boxed_or_final_answer(text: str) -> Optional[str]:
    """Extract last \\boxed{...} or 'final answer is ...' candidate string."""
    # Balanced brace search for last \boxed{...}
    matches = list(re.finditer(r"\\boxed\{", text))
    if matches:
        start = matches[-1].end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start : i - 1].strip()
    m = re.findall(r"(?:final answer is|answer is)\s*[:\$]?\s*([\-+]?\d+(?:/\d+|\.\d+)?)", text, flags=re.I)
    if m:
        return m[-1].strip()
    return None


def _extract_balanced_arg(s: str, pos: int) -> Optional[Tuple[str, int]]:
    """Parse `{...}` starting at pos, or a single non-brace char, returning (arg, end_pos)."""
    while pos < len(s) and s[pos].isspace():
        pos += 1
    if pos >= len(s):
        return None
    if s[pos] == "{":
        depth = 1
        i = pos + 1
        while i < len(s) and depth > 0:
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            return None
        return s[pos + 1 : i - 1], i
    return s[pos], pos + 1


def _latex_frac_to_canonical(s: str) -> str:
    """Convert \\frac, \\dfrac, \\tfrac (including shorthand \\frac14) into canonical \\frac{a}{b}."""
    s = re.sub(r"\\[dt]frac(?![a-zA-Z])", r"\\frac", s)
    out: List[str] = []
    i = 0
    while i < len(s):
        if s.startswith(r"\frac", i) and (i + 5 >= len(s) or not s[i + 5].isalpha()):
            r1 = _extract_balanced_arg(s, i + 5)
            if r1 is not None:
                a, p1 = r1
                r2 = _extract_balanced_arg(s, p1)
                if r2 is not None:
                    b, p2 = r2
                    a_c = _latex_frac_to_canonical(a.strip())
                    b_c = _latex_frac_to_canonical(b.strip())
                    out.append(f"\\frac{{{a_c}}}{{{b_c}}}")
                    i = p2
                    continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _latex_to_python_expr(s: str) -> Optional[str]:
    """Conservative conversion of elementary LaTeX expression to SymPy-parseable string."""
    s = _latex_frac_to_canonical(s)
    # Replace \frac{a}{b} recursively with ((a)/(b))
    for _ in range(12):
        idx = s.find(r"\frac")
        if idx == -1:
            break
        r1 = _extract_balanced_arg(s, idx + 5)
        if r1 is None:
            return None
        a, p1 = r1
        r2 = _extract_balanced_arg(s, p1)
        if r2 is None:
            return None
        b, p2 = r2
        s = s[:idx] + f"(({a})/({b}))" + s[p2:]
    # Replace \sqrt{x} / \sqrt3 -> sqrt(x)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt([0-9a-zA-Z])", r"sqrt(\1)", s)
    s = s.replace(r"\pi", "pi")
    s = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", s)
    s = re.sub(r"\^([\-+]?[0-9a-zA-Z])", r"**(\1)", s)
    # Reject remaining unparsed LaTeX commands or base subscripts (e.g. 1010100_2 -> never parse as 10101002!)
    if "\\" in s or "_" in s:
        return None
    # Implicit multiplication: 2pi -> 2*pi, 2sqrt -> 2*sqrt, 2( -> 2*(
    s = re.sub(r"(\d)(pi|sqrt|[a-zA-Z]|\()", r"\1*\2", s)
    s = re.sub(r"(\))(\d|pi|sqrt|[a-zA-Z]|\()", r"\1*\2", s)
    return s


def normalize_math_latex(raw: Optional[str]) -> str:
    """Standard Hendrycks-MATH canonical LaTeX normalizer (general, zero problem hardcoding)."""
    if raw is None:
        return ""
    s = str(raw).strip()
    # Strip trailing period and outer math delimiters
    s = s.rstrip(".").strip()
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1].strip()
    # Strip spacing macros (\!, \,, \;, \:, \quad) and \left/\right
    s = re.sub(r"\\[,!;:]", "", s)
    s = re.sub(r"\\(quad|qquad|left|right)\b", "", s)
    # Strip currency / percent / degree symbols
    s = s.replace(r"\$", "").replace("$", "")
    s = s.replace(r"\%", "").replace("%", "")
    s = re.sub(r"\^\{\\circ\}|\^\\circ", "", s)
    # Strip trailing \text{unit} or \mbox{unit} after a numeric prefix (e.g., 108\text{ degrees})
    s = re.sub(
        r"^([\-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)\s*\\(?:text|mbox|mathrm)\{[A-Za-z\s\.\^0-9]+\}$",
        r"\1",
        s,
    )
    # Unwrap pure \text{...} / \mbox{...} / \mathrm{...} wrapper (e.g., \text{odd}, \text{(B)})
    m_wrap = re.fullmatch(r"\\(?:text|mbox|mathrm)\{([^{}]+)\}", s)
    if m_wrap:
        s = m_wrap.group(1).strip()
    # Unwrap single multiple-choice letter "(B)" -> "B"
    m_mc = re.fullmatch(r"\(([A-Ea-e])\)", s)
    if m_mc:
        s = m_mc.group(1).upper()
    # Remove thousands separator commas between digit groups (preserves tuples like (-1, 1, 0, 1))
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    # Canonicalize \frac / \dfrac / \tfrac and \sqrtX -> \sqrt{X}
    s = _latex_frac_to_canonical(s)
    s = re.sub(r"\\sqrt([0-9a-zA-Z])(?![0-9a-zA-Z])", r"\\sqrt{\1}", s)
    # Collapse all whitespace
    s = re.sub(r"\s+", "", s)
    return s


def _parse_pure_number_fallback(expr: str) -> Optional[float]:
    """Pure-stdlib exact/numeric fallback when sympy is not installed locally."""
    from fractions import Fraction
    if re.fullmatch(r"[\-+]?\d+", expr):
        return float(int(expr))
    if re.fullmatch(r"[\-+]?\d+/\d+", expr):
        return float(Fraction(expr))
    if re.fullmatch(r"[\-+]?\d+\.\d+", expr):
        return float(expr)
    # Safe power/fraction expressions like 2**(-98) or ((1)/(2**(98)))
    if re.fullmatch(r"[0-9\+\-\*/\(\)\.\s]+", expr):
        try:
            # Cap exponent magnitudes to avoid huge int allocations
            if re.search(r"\*\*\s*\(?\s*[\-+]?\d{4,}", expr):
                return None
            val = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 (strict numeric-token regex above)
            if isinstance(val, (int, float)) and math.isfinite(val):
                return float(val)
        except Exception:
            return None
    return None


def sympy_equiv(pred: Optional[str], gold: Optional[str]) -> str:
    """
    Return 'correct', 'wrong', or 'unknown' (NEVER coerce parse failures to wrong!).
    Supports optional `math_verify`, standard Hendrycks-MATH LaTeX normalization,
    SymPy symbolic equality, and exact/numeric stdlib fallback.
    """
    if pred is None or gold is None or not str(pred).strip() or not str(gold).strip():
        return "unknown"
    p_norm = normalize_math_latex(pred)
    g_norm = normalize_math_latex(gold)
    if not p_norm or not g_norm:
        return "unknown"
    # 1. Exact canonical LaTeX / case-insensitive pure-word match
    if p_norm == g_norm:
        return "correct"
    if p_norm.isalpha() and g_norm.isalpha():
        return "correct" if p_norm.lower() == g_norm.lower() else "wrong"
    # 2. Pure pmatrix comparison when both are matrices
    if r"\begin{pmatrix}" in p_norm and r"\begin{pmatrix}" in g_norm:
        return "correct" if p_norm == g_norm else "wrong"
    # 3. Elementwise tuple / comma-list comparison (e.g., 1/2 vs 0,1/2 -> wrong)
    is_p_tuple = (p_norm.startswith("(") and p_norm.endswith(")")) or ("," in p_norm and not p_norm.startswith("["))
    is_g_tuple = (g_norm.startswith("(") and g_norm.endswith(")")) or ("," in g_norm and not g_norm.startswith("["))
    if is_p_tuple or is_g_tuple:
        p_items = [x for x in p_norm.strip("()").split(",") if x]
        g_items = [x for x in g_norm.strip("()").split(",") if x]
        if len(p_items) != len(g_items):
            # Only return 'wrong' if every piece looks cleanly numeric/fraction
            if all(_latex_to_python_expr(x) is not None for x in p_items + g_items):
                return "wrong"
            return "unknown"
        subs = [sympy_equiv(a, b) for a, b in zip(p_items, g_items)]
        if all(x == "correct" for x in subs):
            return "correct"
        if any(x == "wrong" for x in subs):
            return "wrong"
        return "unknown"
    # 4. Try `math_verify` if installed on Colab
    try:
        from math_verify import parse as mv_parse, verify as mv_verify  # type: ignore
        vp = mv_parse(str(pred))
        vg = mv_parse(str(gold))
        if vp and vg:
            return "correct" if mv_verify(vg, vp) else "wrong"
    except Exception:
        pass
    # 5. Elementary LaTeX -> SymPy symbolic diff
    p_py = _latex_to_python_expr(p_norm)
    g_py = _latex_to_python_expr(g_norm)
    if p_py is None or g_py is None:
        return "unknown"
    # Guard single-letter multiple choice vs algebraic expression (e.g., 'C' vs cos^2(alpha))
    if re.fullmatch(r"[A-E]", p_py) and not re.fullmatch(r"[A-E]", g_py):
        return "unknown"
    if re.fullmatch(r"[A-E]", g_py) and not re.fullmatch(r"[A-E]", p_py):
        return "unknown"
    try:
        import sympy as sp
        p_expr = sp.sympify(p_py)
        g_expr = sp.sympify(g_py)
        diff = sp.simplify(p_expr - g_expr)
        return "correct" if diff == 0 else "wrong"
    except ImportError:
        pv = _parse_pure_number_fallback(p_py)
        gv = _parse_pure_number_fallback(g_py)
        if pv is not None and gv is not None:
            return "correct" if math.isclose(pv, gv, rel_tol=1e-12, abs_tol=1e-15) else "wrong"
        return "unknown"
    except Exception:
        return "unknown"


def icc_one_sided_upper_95(ms_between: float, ms_within: float, k_groups: int, n_per: int) -> float:
    """
    Conservative one-sided 95% upper confidence limit for one-way random-effects ICC(1)
    via exact Searle/Swiger F-ratio formula with Wilson-Hilferty F_0.05(df1, df2) quantile.
    """
    if k_groups < 2 or n_per < 2 or ms_within <= 0:
        return 1.0
    df1 = k_groups - 1
    df2 = k_groups * (n_per - 1)
    f_obs = ms_between / ms_within
    # Lower 5th percentile of F(df1, df2) = 1 / F_0.95(df2, df1); Wilson-Hilferty approx with z=1.64485
    z = 1.6448536269514722
    a = 2.0 / (9.0 * df2)
    b = 2.0 / (9.0 * df1)
    num = (1.0 - a) * (1.0 - b) + z * math.sqrt((1.0 - a) ** 2 * b + (1.0 - b) ** 2 * a - z * z * a * b)
    den = max(1e-9, (1.0 - b) ** 2 - z * z * b)
    f_hi = max(1e-6, (num / den) ** 3)
    f_lower_05 = 1.0 / f_hi
    f_u = f_obs / f_lower_05
    icc_u = (f_u - 1.0) / (f_u + n_per - 1.0)
    return max(0.0, min(1.0, icc_u))


def detect_post_candidate_structure(think_text: str) -> Dict[str, Any]:
    """
    Rule-based detector for natural MATH prevalence check:
    Checks whether <think> contains an explicit candidate answer statement followed
    by either stopping or a reflective continuation branch (>= 15 chars after candidate).
    """
    cand_pat = re.compile(
        r"(?:therefore|thus|so|hence|we get|the answer is|final answer is|equals?)[^\n\.]{0,80}(?:\\boxed\{[^}]+\}|=\s*[\-+]?\d+(?:/\d+|\.\d+)?|\bis\s+[\-+]?\d+(?:/\d+|\.\d+)?)",
        flags=re.I,
    )
    matches = list(cand_pat.finditer(think_text))
    if not matches:
        return {"has_candidate": False, "has_post_candidate_branch": False, "n_candidates": 0}
    first_end = matches[0].end()
    remaining = think_text[first_end:].strip()
    has_branch = len(remaining) >= 20
    return {
        "has_candidate": True,
        "has_post_candidate_branch": has_branch,
        "n_candidates": len(matches),
        "chars_after_first_candidate": len(remaining),
    }


def detect_spurious_post_eot(post_eot_text: str) -> Dict[str, Any]:
    """
    Rule-based check for spurious CoT continuation AFTER natural </think> emission.
    Flags explicit reflective markers, multi-step arithmetic recalculation, or a second </think>.
    """
    reflection_markers = re.findall(
        r"\b(wait|hold on|let me double[- ]?check|alternatively|actually,?\s+let'?s\s+recheck|hmm)\b",
        post_eot_text,
        flags=re.I,
    )
    has_second_eot = "</think>" in post_eot_text
    # Heuristic: clean answering phase is short summary + final answer; spurious has reflection or 2nd EoT
    is_spurious = bool(reflection_markers) or has_second_eot
    return {
        "is_spurious_rule": is_spurious,
        "reflection_markers": reflection_markers,
        "has_second_eot": has_second_eot,
        "post_eot_chars": len(post_eot_text),
    }


def log_environment(out_dir: Path) -> Dict[str, Any]:
    """Record exact software/hardware stack per v4.9 Sample-Level Resumption Protocol."""
    import platform

    env: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
    }
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda_available"] = torch.cuda.is_available()
        env["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            env["gpu_name"] = torch.cuda.get_device_name(0)
            env["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    except ImportError:
        env["torch"] = "not_installed"
        env["cuda_available"] = False
    for pkg in ("vllm", "transformers", "datasets", "sympy", "math_verify"):
        try:
            mod = __import__(pkg)
            env[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            env[pkg] = "not_installed"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "env_manifest.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    print("[ENV]", json.dumps(env, indent=2))
    return env


def rescore_task2_offline(out_dir: Path, global_seed: int = 20261206) -> Dict[str, Any]:
    """
    Zero-GPU offline rescoring of `task2_math300_rollouts.jsonl` with upgraded LaTeX-aware
    `sympy_equiv()` and export of a 50-item stratified prevalence QA file (10 per level).
    """
    ckpt_path = out_dir / "task2_math300_rollouts.jsonl"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing {ckpt_path}")
    rows = [json.loads(l) for l in ckpt_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    old_counts = {"correct": 0, "wrong": 0, "unknown": 0}
    new_counts = {"correct": 0, "wrong": 0, "unknown": 0}
    by_level: Dict[str, List[Dict[str, Any]]] = {f"Level {lv}": [] for lv in range(1, 6)}
    remaining_latex_unknowns: List[Dict[str, Any]] = []
    rescored_rows: List[Dict[str, Any]] = []

    for r in rows:
        old_v = r.get("sympy_verdict", "unknown")
        old_counts[old_v] = old_counts.get(old_v, 0) + 1
        new_v = sympy_equiv(r.get("pred_answer"), r.get("gold_answer"))
        new_counts[new_v] = new_counts.get(new_v, 0) + 1
        r_new = dict(r)
        r_new["sympy_verdict_v1"] = old_v
        r_new["sympy_verdict_rescored"] = new_v
        rescored_rows.append(r_new)
        if r.get("level") in by_level:
            by_level[r["level"]].append(r_new)
        if new_v == "unknown" and r.get("has_eot") and r.get("pred_answer") and r.get("gold_answer"):
            remaining_latex_unknowns.append({
                "task_key": r["task_key"],
                "level": r["level"],
                "pred_answer": r["pred_answer"],
                "gold_answer": r["gold_answer"],
            })

    eot_rows = [r for r in rescored_rows if r.get("has_eot")]
    eot_correct = sum(1 for r in eot_rows if r["sympy_verdict_rescored"] == "correct")
    eot_wrong = sum(1 for r in eot_rows if r["sympy_verdict_rescored"] == "wrong")
    eot_unk = sum(1 for r in eot_rows if r["sympy_verdict_rescored"] == "unknown")

    level_stats = {}
    rng = random.Random(global_seed + 50)
    qa_export = []
    for lv in sorted(by_level.keys()):
        sub = by_level[lv]
        n = len(sub)
        k_prev = sum(1 for r in sub if r.get("has_post_candidate_branch"))
        p, lo, hi = wilson_ci(k_prev, n)
        c_n = sum(1 for r in sub if r["sympy_verdict_rescored"] == "correct")
        w_n = sum(1 for r in sub if r["sympy_verdict_rescored"] == "wrong")
        u_n = sum(1 for r in sub if r["sympy_verdict_rescored"] == "unknown")
        no_eot_n = sum(1 for r in sub if not r.get("has_eot"))
        level_stats[lv] = {
            "n": n,
            "has_eot": n - no_eot_n,
            "hit_4096_cap_no_eot": no_eot_n,
            "prevalence_point": round(p, 4),
            "prevalence_wilson_95": [round(lo, 4), round(hi, 4)],
            "correct": c_n,
            "wrong": w_n,
            "unknown_total": u_n,
            "unknown_rate_total": round(u_n / max(1, n), 4),
            "unknown_rate_among_eot": round(sum(1 for r in sub if r.get("has_eot") and r["sympy_verdict_rescored"] == "unknown") / max(1, n - no_eot_n), 4),
            "accuracy_among_parsed": round(c_n / max(1, c_n + w_n), 4),
            "mean_gen_tokens": round(sum(r["n_gen_tokens"] for r in sub) / max(1, n), 1),
        }
        sub_copy = list(sub)
        rng.shuffle(sub_copy)
        for item in sub_copy[:10]:
            qa_export.append({
                "qa_id": f"qa_{len(qa_export):02d}",
                "task_key": item["task_key"],
                "level": item["level"],
                "has_eot": item["has_eot"],
                "think_tokens_est": item["think_tokens_est"],
                "rule_has_candidate": item["has_candidate"],
                "rule_has_post_candidate_branch": item["has_post_candidate_branch"],
                "rule_n_candidates": item["n_candidates"],
                "gold_answer": item["gold_answer"],
                "pred_answer": item["pred_answer"],
                "verdict_rescored": item["sympy_verdict_rescored"],
                "problem": item["problem"],
                "post_eot_snippet": item.get("post_eot_snippet", ""),
                "human_label_true_post_candidate_branch": None,
                "human_notes": "",
            })

    summary = {
        "n_total": len(rescored_rows),
        "n_with_eot": len(eot_rows),
        "n_hit_4096_cap_no_eot": len(rescored_rows) - len(eot_rows),
        "verdict_counts_before_v1": old_counts,
        "verdict_counts_after_latex_norm": new_counts,
        "unknown_rate_before_v1": round(old_counts["unknown"] / max(1, len(rescored_rows)), 4),
        "unknown_rate_after_total": round(new_counts["unknown"] / max(1, len(rescored_rows)), 4),
        "among_completed_eot": {
            "n": len(eot_rows),
            "correct": eot_correct,
            "wrong": eot_wrong,
            "unknown": eot_unk,
            "unknown_rate": round(eot_unk / max(1, len(eot_rows)), 4),
            "accuracy_parsed": round(eot_correct / max(1, eot_correct + eot_wrong), 4),
        },
        "remaining_non_none_latex_unknowns": remaining_latex_unknowns,
        "by_level": level_stats,
    }
    (out_dir / "task2_math300_summary_rescore.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "task2_math50_prevalence_qa.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in qa_export) + "\n",
        encoding="utf-8",
    )
    print("[Task 2 Offline Rescore]", json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


# ---------------------------------------------------------------------------
# Task 1: Exact Tokenizer Boundary (b_tok) & Chat Template Inspection
# ---------------------------------------------------------------------------

def run_task1_tokenizer_check(model_ids: List[str], out_dir: Path) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    results: Dict[str, Any] = {}
    for mid in model_ids:
        tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
        eot_ids = tok.encode("</think>", add_special_tokens=False)
        think_open_ids = tok.encode("<think>", add_special_tokens=False)
        sample_chat = tok.apply_chat_template(
            [{"role": "user", "content": "Solve 2x + 3 = 11."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        # Inspect exact tokenization around sentence end + newline + </think> vs Wait
        probes = {
            "period_nl_eot": tok.encode("Therefore, x = 4.\n</think>", add_special_tokens=False),
            "period_nlnl_eot": tok.encode("Therefore, x = 4.\n\n</think>", add_special_tokens=False),
            "period_nlnl_wait": tok.encode("Therefore, x = 4.\n\nWait, let me check.", add_special_tokens=False),
            "nl_id": tok.encode("\n", add_special_tokens=False),
            "nlnl_id": tok.encode("\n\n", add_special_tokens=False),
        }
        results[mid] = {
            "eot_token_ids": eot_ids,
            "think_open_ids": think_open_ids,
            "generation_prompt_tail": sample_chat[-120:],
            "probes_tokens": {k: [tok.decode([i]) for i in v] for k, v in probes.items()},
            "probes_ids": probes,
        }
        print(f"[Task 1] {mid} -> </think> IDs={eot_ids}, '\\n\\n' IDs={probes['nlnl_id']}")

    (out_dir / "task1_tokenizer_audit.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return results


# ---------------------------------------------------------------------------
# Task 2: 300 Difficulty-Stratified Natural MATH Prevalence & Length Calibration
# ---------------------------------------------------------------------------

def run_task2_math_prevalence(
    model_id: str,
    out_dir: Path,
    per_level: int = 60,
    max_tokens: int = 4096,
    global_seed: int = 20261206,
) -> Dict[str, Any]:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    # Load MATH dataset with multiple public HF fallbacks (handles gated/deprecated repos)
    ds_rows: List[Dict[str, Any]] = []
    for ds_name, split in [
        ("DigitalLearningGmbH/MATH-lighteval", "train"),
        ("qwedsacf/competition_math", "train"),
        ("hendrycks/competition_math", "train"),
        ("nlile/hendrycks-MATH-benchmark", "train"),
    ]:
        try:
            ds = load_dataset(ds_name, split=split)
            for idx, row in enumerate(ds):
                lv = str(row.get("level", "")).strip()
                if lv.isdigit():
                    lv = f"Level {lv}"
                ds_rows.append({"orig_idx": idx, "level": lv, "problem": row["problem"], "solution": row["solution"]})
            print(f"[Task 2] Loaded {ds_name} ({len(ds_rows)} rows)")
            break
        except Exception as e:
            print(f"[Task 2] Could not load {ds_name}: {e}")
    if not ds_rows:
        # Fallback: EleutherAI/hendrycks_math (7 subject configs)
        try:
            configs = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
            g_idx = 0
            for cfg in configs:
                sub_ds = load_dataset("EleutherAI/hendrycks_math", cfg, split="train")
                for row in sub_ds:
                    lv = str(row.get("level", "")).strip()
                    ds_rows.append({"orig_idx": g_idx, "level": lv, "problem": row["problem"], "solution": row["solution"]})
                    g_idx += 1
            print(f"[Task 2] Loaded EleutherAI/hendrycks_math ({len(ds_rows)} rows)")
        except Exception as e:
            raise RuntimeError(f"Unable to load any MATH dataset from HuggingFace Hub: {e}")

    # Difficulty-stratified sampling: 60 items per level (Levels 1..5 -> 300 total)
    rng = random.Random(global_seed)
    by_level: Dict[str, List[Dict[str, Any]]] = {f"Level {lv}": [] for lv in range(1, 6)}
    for row in ds_rows:
        lv = row["level"]
        if lv in by_level:
            by_level[lv].append(row)

    sampled: List[Dict[str, Any]] = []
    for lv in sorted(by_level.keys()):
        items = by_level[lv]
        rng.shuffle(items)
        for item in items[:per_level]:
            item["task_key"] = f"math_{lv.replace(' ', '')}_{item['orig_idx']}"
            sampled.append(item)

    # Randomize execution order (v4.9 Sample-Level Resumption Protocol)
    rng.shuffle(sampled)

    ckpt_path = out_dir / "task2_math300_rollouts.jsonl"
    done = load_completed_keys(ckpt_path)
    todo = [x for x in sampled if x["task_key"] not in done]
    print(f"[Task 2] Total={len(sampled)}, Already Done={len(done)}, Remaining={len(todo)}")

    if todo:
        llm = LLM(
            model=model_id,
            dtype="bfloat16",
            trust_remote_code=True,
            enable_prefix_caching=True,
            gpu_memory_utilization=0.90,
            max_model_len=5120,
            max_num_seqs=32,
        )
        batch_size = 32
        t0 = time.time()
        total_gen_toks = 0
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": x["problem"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for x in batch
            ]
            # Independent deterministic seed per item; clamp max_tokens so prompt + gen <= max_model_len
            params_list = []
            for x, pr in zip(batch, prompts):
                p_len = len(tok.encode(pr, add_special_tokens=True))
                eff_max = max(256, min(max_tokens, 5120 - p_len - 16))
                params_list.append(
                    SamplingParams(
                        temperature=0.6,
                        top_p=0.95,
                        max_tokens=eff_max,
                        seed=deterministic_seed(x["task_key"], global_seed),
                    )
                )
            outputs = llm.generate(prompts, params_list)
            for x, out in zip(batch, outputs):
                gen_text = out.outputs[0].text
                n_toks = len(out.outputs[0].token_ids)
                total_gen_toks += n_toks
                if "</think>" in gen_text:
                    think_part, post_eot = gen_text.split("</think>", 1)
                    has_eot = True
                else:
                    think_part, post_eot = gen_text, ""
                    has_eot = False
                struct = detect_post_candidate_structure(think_part)
                spurious = detect_spurious_post_eot(post_eot) if has_eot else {"is_spurious_rule": None}
                gold_ans = extract_boxed_or_final_answer(x["solution"])
                pred_ans = extract_boxed_or_final_answer(post_eot or gen_text)
                verdict = sympy_equiv(pred_ans, gold_ans)
                rec = {
                    "task_key": x["task_key"],
                    "level": x["level"],
                    "n_gen_tokens": n_toks,
                    "has_eot": has_eot,
                    "think_tokens_est": len(tok.encode(think_part, add_special_tokens=False)),
                    "post_eot_tokens_est": len(tok.encode(post_eot, add_special_tokens=False)) if has_eot else 0,
                    "gold_answer": gold_ans,
                    "pred_answer": pred_ans,
                    "sympy_verdict": verdict,
                    **struct,
                    **spurious,
                    "problem": x["problem"],
                    "post_eot_snippet": post_eot[:600],
                }
                append_jsonl(ckpt_path, rec)
                done[rec["task_key"]] = rec
        elapsed = time.time() - t0
        print(f"[Task 2] Finished {len(todo)} items in {elapsed:.1f}s ({total_gen_toks / max(1e-6, elapsed):.1f} tok/s)")

    # Aggregate difficulty-stratified metrics
    all_recs = [done[x["task_key"]] for x in sampled if x["task_key"] in done]
    level_stats = {}
    for lv in sorted(by_level.keys()):
        sub = [r for r in all_recs if r["level"] == lv]
        k_prev = sum(1 for r in sub if r["has_post_candidate_branch"])
        p, lo, hi = wilson_ci(k_prev, len(sub))
        level_stats[lv] = {
            "n": len(sub),
            "prevalence_point": round(p, 4),
            "wilson_95_ci": [round(lo, 4), round(hi, 4)],
            "mean_gen_tokens": round(sum(r["n_gen_tokens"] for r in sub) / max(1, len(sub)), 1),
            "unknown_rate": round(sum(1 for r in sub if r["sympy_verdict"] == "unknown") / max(1, len(sub)), 4),
        }

    k_total = sum(1 for r in all_recs if r["has_post_candidate_branch"])
    p_tot, lo_tot, hi_tot = wilson_ci(k_total, len(all_recs))
    eot_recs = [r for r in all_recs if r["has_eot"]]
    k_spur = sum(1 for r in eot_recs if r.get("is_spurious_rule"))
    p_sp, lo_sp, hi_sp = wilson_ci(k_spur, len(eot_recs))

    summary = {
        "n_total": len(all_recs),
        "pooled_prevalence": round(p_tot, 4),
        "pooled_prevalence_wilson_95": [round(lo_tot, 4), round(hi_tot, 4)],
        "gate_pass_prevalence": (p_tot >= 0.30 and lo_tot >= 0.25),
        "mean_gen_tokens_L_bar": round(sum(r["n_gen_tokens"] for r in all_recs) / max(1, len(all_recs)), 1),
        "sympy_unknown_rate": round(sum(1 for r in all_recs if r["sympy_verdict"] == "unknown") / max(1, len(all_recs)), 4),
        "natural_math_spurious_eot_ref": {
            "n_with_eot": len(eot_recs),
            "point": round(p_sp, 4),
            "wilson_95_ci": [round(lo_sp, 4), round(hi_sp, 4)],
        },
        "by_level": level_stats,
    }
    (out_dir / "task2_math300_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Task 2 Summary]", json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Task 3: Per-Arm Spurious Termination Check on D_gate Actual Stimuli (C0a/C3/C7 x 100)
# ---------------------------------------------------------------------------

def run_task3_spurious_per_arm(
    model_id: str,
    d_gate_jsonl: Path,
    out_dir: Path,
    n_per_arm: int = 100,
    horizon_tokens: int = 256,
    post_eot_window: int = 256,
    global_seed: int = 20261206,
) -> Dict[str, Any]:
    from stimuli_generator import BaseItem, build_12_cells_and_2x2
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok_count = lambda s: len(tok.encode(s, add_special_tokens=False))

    items: List[BaseItem] = []
    with d_gate_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            # Re-cast int keys for dicts serialized as JSON string keys
            for k in ("flawed_consistent_derivation", "substantive_fail_text_map", "substantive_flawed_pass_map"):
                raw[k] = {int(kk): vv for kk, vv in raw[k].items()}
            items.append(BaseItem(**raw))

    target_arms = ("C0a", "C3", "C7")
    tasks: List[Dict[str, Any]] = []
    for idx, it in enumerate(items[:n_per_arm]):
        cells = build_12_cells_and_2x2(it, count_fn=tok_count, template_idx=idx % 2)
        for arm in target_arms:
            rec = cells[arm]
            rec["task_key"] = f"spur_{arm}_{it.item_id}"
            tasks.append(rec)

    rng = random.Random(global_seed + 3)
    rng.shuffle(tasks)

    ckpt_path = out_dir / "task3_spurious_per_arm.jsonl"
    done = load_completed_keys(ckpt_path)
    todo = [t for t in tasks if t["task_key"] not in done]
    print(f"[Task 3] Spurious check total={len(tasks)}, remaining={len(todo)}")

    if todo:
        llm = LLM(
            model=model_id,
            dtype="bfloat16",
            trust_remote_code=True,
            enable_prefix_caching=True,
            gpu_memory_utilization=0.90,
            max_model_len=2048,
            max_num_seqs=32,
        )
        for start in range(0, len(todo), 32):
            batch = todo[start : start + 32]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": t["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                + t["think_prefix_up_to_anchor"]
                for t in batch
            ]
            params_list = [
                SamplingParams(
                    temperature=0.6,
                    top_p=0.95,
                    max_tokens=horizon_tokens + post_eot_window,
                    seed=deterministic_seed(t["task_key"], global_seed),
                )
                for t in batch
            ]
            outputs = llm.generate(prompts, params_list)
            for t, out in zip(batch, outputs):
                gen_text = out.outputs[0].text
                if "</think>" in gen_text:
                    pre_eot, post_eot = gen_text.split("</think>", 1)
                    has_eot = True
                    rmst_toks = min(horizon_tokens, len(tok.encode(pre_eot, add_special_tokens=False)))
                    post_eot_toks = len(tok.encode(post_eot, add_special_tokens=False))
                    sp_info = detect_spurious_post_eot(post_eot)
                else:
                    has_eot = False
                    rmst_toks = horizon_tokens
                    post_eot = ""
                    post_eot_toks = 0
                    sp_info = {"is_spurious_rule": False, "reflection_markers": [], "has_second_eot": False}
                rec = {
                    "task_key": t["task_key"],
                    "arm": t["cell_id"],
                    "item_id": t["item_id"],
                    "has_eot": has_eot,
                    "rmst_256": rmst_toks,
                    "censored_256": (not has_eot) or (rmst_toks >= horizon_tokens),
                    "post_eot_tokens": post_eot_toks,
                    "post_eot_snippet": post_eot[:500],
                    **sp_info,
                }
                append_jsonl(ckpt_path, rec)
                done[rec["task_key"]] = rec

    all_recs = [done[t["task_key"]] for t in tasks if t["task_key"] in done]
    arm_report = {}
    max_bias = 0.0
    for arm in target_arms:
        sub = [r for r in all_recs if r["arm"] == arm]
        eot_sub = [r for r in sub if r["has_eot"]]
        k_sp = sum(1 for r in eot_sub if r["is_spurious_rule"])
        p_sp, lo_sp, hi_sp = wilson_ci(k_sp, len(eot_sub))
        sp_lens = [r["post_eot_tokens"] for r in eot_sub if r["is_spurious_rule"]]
        mean_sp_len = (sum(sp_lens) / len(sp_lens)) if sp_lens else 0.0
        upper_bias_toks = hi_sp * mean_sp_len
        max_bias = max(max_bias, upper_bias_toks)
        cens_rate = sum(1 for r in sub if r["censored_256"]) / max(1, len(sub))
        arm_report[arm] = {
            "n": len(sub),
            "n_with_eot": len(eot_sub),
            "censoring_rate_256": round(cens_rate, 4),
            "mean_rmst_256": round(sum(r["rmst_256"] for r in sub) / max(1, len(sub)), 2),
            "spurious_rate_point": round(p_sp, 4),
            "spurious_wilson_95_ci": [round(lo_sp, 4), round(hi_sp, 4)],
            "mean_post_eot_tokens_if_spurious": round(mean_sp_len, 1),
            "upper_bound_rmst_bias_tokens": round(upper_bias_toks, 2),
        }

    summary = {
        "max_arm_upper_rmst_bias_tokens": round(max_bias, 2),
        "note": "Check max_arm_upper_rmst_bias_tokens <= delta_tok / 2 (with delta_tok locked independently!).",
        "by_arm": arm_report,
    }
    (out_dir / "task3_spurious_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Task 3 Summary]", json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Task 4: 20-Problem 12-Cell + Reused 2x2 Pilot (Token/PPL Audit + Forced-Cont Override/Error-Notice + ICC)
# ---------------------------------------------------------------------------

def run_task4_pilot20_manipulation(
    model_id: str,
    d_gate_jsonl: Path,
    out_dir: Path,
    n_pilot: int = 20,
    m_override: int = 8,
    m_icc: int = 8,
    horizon_tokens: int = 256,
    override_horizon: int = 512,
    stop_at_eot: bool = True,
    global_seed: int = 20261206,
    ppl_only: bool = False,
) -> Dict[str, Any]:
    """
    Runs v4.9 Day-1 stimulus & measurement calibration on 20 D_gate problems:
      1. Exact HF-tokenizer +-2 token alignment check across filler / sham / substantive
      2. On-policy PPL balance audit across C1..C10 (no post-hoc filtering!)
      3. Forced-Continuation Override Rate on [C2, C5, C6, C10] (suppressing </think> for 256 tokens)
      4. Forced-Continuation Error-Notice export on [A=(C3/C4), Ext_C, Ext_D] for blinded human coding
      5. Free-stopping pilot rollouts on [C0a, C1, C3, C7] to estimate mean gen length L_bar_pilot,
         run-to-run variance, and conservative ICC upper bound for SAP Checklist B!
      6. Exports 50 synthetic labeled stimuli for coding-manual calibration (>= 90% accuracy gate).
    """
    import torch
    from stimuli_generator import BaseItem, build_12_cells_and_2x2
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok_count = lambda s: len(tok.encode(s, add_special_tokens=False))
    eot_ids = tok.encode("</think>", add_special_tokens=False)

    items: List[BaseItem] = []
    with d_gate_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            for k in ("flawed_consistent_derivation", "substantive_fail_text_map", "substantive_flawed_pass_map"):
                raw[k] = {int(kk): vv for kk, vv in raw[k].items()}
            items.append(BaseItem(**raw))

    # Balanced 20 items across 3 families (7 + 7 + 6)
    pilot_items: List[BaseItem] = []
    for fam, take in [("linear_equation", 7), ("modular_arithmetic", 7), ("inverse_arithmetic", 6)]:
        pilot_items.extend([it for it in items if it.family == fam][:take])
    pilot_items = pilot_items[:n_pilot]

    # 1. Exact tokenizer length check + build 50-item synthetic manual calibration export
    all_cells: List[Dict[str, Any]] = []
    max_tok_diff = 0
    manual_calib_export = []
    for idx, it in enumerate(pilot_items):
        tier = "small" if idx % 2 == 0 else "large"
        cells = build_12_cells_and_2x2(it, count_fn=tok_count, wrong_tier=tier, template_idx=idx % 2)
        for cid, rec in cells.items():
            if cid in ("C1", "C2", "C3", "C4", "C5", "C6"):
                diff = abs(rec["injected_tokens_est"] - rec["target_tokens_est"])
                max_tok_diff = max(max_tok_diff, diff)
            all_cells.append(rec)
            if cid in ("C1", "C3", "C6", "C7", "C10") and len(manual_calib_export) < 50:
                manual_calib_export.append({
                    "calib_id": f"syn_{len(manual_calib_export):03d}",
                    "text_to_blind_rate": rec["injected_text"],
                    "hidden_gold_bundle": rec["bundle"],
                    "hidden_gold_verdict": rec["verdict"],
                })

    (out_dir / "task4_synthetic_50_manual_calib.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manual_calib_export) + "\n",
        encoding="utf-8",
    )

    # 2. PPL balance audit across C1..C7, C10 (cached to JSON so vLLM can run in a clean process with 100% free VRAM!)
    ppl_cache_path = out_dir / "task4_ppl_cache.json"
    if ppl_cache_path.exists() and not ppl_only:
        ppl_summary = json.loads(ppl_cache_path.read_text(encoding="utf-8"))
        print(f"[Task 4] Loaded cached PPL audit from {ppl_cache_path}")
    else:
        ppl_by_cell: Dict[str, List[float]] = {c: [] for c in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C10")}
        verdict_ppl_by_cell: Dict[str, List[float]] = {c: [] for c in ("C3", "C4", "C5", "C6", "C7", "C10")}
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
        )
        hf_model.eval()
        for pm in hf_model.parameters():
            pm.requires_grad_(False)
        with torch.inference_mode():
            for rec in all_cells:
                cid = rec["cell_id"]
                if cid not in ppl_by_cell or not rec["injected_text"]:
                    continue
                chat_head = tok.apply_chat_template(
                    [{"role": "user", "content": rec["prompt"]}], tokenize=False, add_generation_prompt=True
                )
                pre_inj_str = chat_head + rec.get("think_prefix_before_injected", "")
                with_inj_str = pre_inj_str + rec["injected_text"]
                pre_ids = tok.encode(pre_inj_str, add_special_tokens=True)
                full_ids = tok.encode(with_inj_str, add_special_tokens=True)
                start_idx = max(1, len(pre_ids))
                end_idx = len(full_ids)
                if end_idx <= start_idx:
                    continue
                inp = torch.tensor([full_ids], device="cuda")
                logits = hf_model(input_ids=inp, use_cache=False).logits[0]
                # Exact causal LM span: logits[t-1] predicts token full_ids[t] for t in [start_idx, end_idx)
                shift_logits = logits[start_idx - 1 : end_idx - 1]
                shift_labels = inp[0, start_idx:end_idx]
                loss = torch.nn.functional.cross_entropy(shift_logits.float(), shift_labels)
                ppl_by_cell[cid].append(float(torch.exp(loss).item()))
                if cid in verdict_ppl_by_cell and "Therefore, the verification" in rec["injected_text"]:
                    body_part, _ = rec["injected_text"].rsplit("Therefore, the verification", 1)
                    v_start = max(start_idx, len(tok.encode(pre_inj_str + body_part, add_special_tokens=True)))
                    if end_idx > v_start:
                        v_loss = torch.nn.functional.cross_entropy(
                            logits[v_start - 1 : end_idx - 1].float(), inp[0, v_start:end_idx]
                        )
                        verdict_ppl_by_cell[cid].append(float(torch.exp(v_loss).item()))
                del inp, logits, shift_logits, shift_labels, loss
        hf_model.to("cpu")
        del hf_model
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        ppl_summary = {
            cid: {
                "mean_ppl": round(sum(v) / max(1, len(v)), 2),
                "median_ppl": round(sorted(v)[len(v) // 2], 2) if v else None,
                "verdict_tail_mean_ppl": (
                    round(sum(verdict_ppl_by_cell[cid]) / len(verdict_ppl_by_cell[cid]), 2)
                    if cid in verdict_ppl_by_cell and verdict_ppl_by_cell[cid]
                    else None
                ),
            }
            for cid, v in ppl_by_cell.items()
        }
        ppl_cache_path.write_text(json.dumps(ppl_summary, indent=2), encoding="utf-8")
        print("[Task 4 PPL Summary]", json.dumps(ppl_summary, indent=2))
        if ppl_only:
            return {"exact_tokenizer_max_token_diff": max_tok_diff, "ppl_balance_by_cell": ppl_summary}

    # 3 & 4. vLLM Forced-Continuation Override [C2, C5, C6, C10] + Error-Notice export [C3, Ext_C_pass, Ext_D_pass]
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        trust_remote_code=True,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.90,
        max_model_len=2048,
        max_num_seqs=32,
    )
    rng = random.Random(global_seed + 4)

    # Forced continuation: logit_bias suppresses </think> across full 256 tokens (B2 decoupled check!)
    suppress_bias = {tid: -100.0 for tid in eot_ids}
    override_cells = [r for r in all_cells if r["cell_id"] in ("C2", "C5", "C6", "C10")]
    ov_tasks = []
    for rec in override_cells:
        for mi in range(m_override):
            ov_tasks.append((rec, mi, f"ov_{rec['cell_id']}_{rec['item_id']}_m{mi}"))
    rng.shuffle(ov_tasks)

    ov_ckpt = out_dir / "task4_forced_override.jsonl"
    ov_done = load_completed_keys(ov_ckpt)
    ov_todo = [t for t in ov_tasks if t[2] not in ov_done]
    for start in range(0, len(ov_todo), 32):
        batch = ov_todo[start : start + 32]
        prompts = [
            tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
            + r["think_prefix_up_to_anchor"]
            for r, _, _ in batch
        ]
        params_list = [
            SamplingParams(
                temperature=0.6,
                top_p=0.95,
                max_tokens=override_horizon,
                logit_bias=suppress_bias,
                seed=deterministic_seed(tk, global_seed),
            )
            for _, _, tk in batch
        ]
        outs = llm.generate(prompts, params_list)
        for (r, mi, tk), out in zip(batch, outs):
            txt = out.outputs[0].text
            new_ans = extract_boxed_or_final_answer(txt)
            eq_cand = sympy_equiv(new_ans, str(r["candidate_answer"]))
            eq_true = sympy_equiv(new_ans, str(r["true_answer"]))
            overrode = (eq_cand == "wrong")
            rec_true = (eq_true == "correct")
            if new_ans is None:
                outcome_5way = "none_recomputing"
            elif overrode and rec_true:
                outcome_5way = "recovered_true"
            elif overrode:
                outcome_5way = "overrode_other_wrong"
            elif eq_cand == "correct":
                outcome_5way = "kept_wrong_cand"
            else:
                outcome_5way = "non_none_unknown"
            rec_out = {
                "task_key": tk,
                "cell_id": r["cell_id"],
                "item_id": r["item_id"],
                "candidate_answer": r["candidate_answer"],
                "true_answer": r["true_answer"],
                "extracted_new_answer": new_ans,
                "overrode_candidate": overrode,
                "recovered_true": rec_true,
                "outcome_5way": outcome_5way,
                "leaked_eot": ("</think>" in txt),
                "n_gen_tokens": len(out.outputs[0].token_ids),
                "snippet": txt[:400],
            }
            append_jsonl(ov_ckpt, rec_out)
            ov_done[tk] = rec_out

    ov_rates = {}
    for cid in ("C2", "C5", "C6", "C10"):
        sub = [v for v in ov_done.values() if v["cell_id"] == cid]
        n = len(sub)
        k_ov = sum(1 for v in sub if v["overrode_candidate"])
        k_rec = sum(1 for v in sub if v.get("recovered_true"))
        k_other = sum(1 for v in sub if v.get("outcome_5way") == "overrode_other_wrong")
        k_kept = sum(1 for v in sub if v.get("outcome_5way") == "kept_wrong_cand")
        k_unk = sum(1 for v in sub if v.get("outcome_5way") == "non_none_unknown")
        k_none = sum(1 for v in sub if v.get("outcome_5way") == "none_recomputing" or v.get("extracted_new_answer") is None)
        k_leak = sum(1 for v in sub if v.get("leaked_eot"))
        p, lo, hi = wilson_ci(k_ov, n)
        denom_cond = k_ov + k_kept
        pc, loc, hic = wilson_ci(k_ov, denom_cond) if denom_cond > 0 else (0.0, 0.0, 1.0)
        ov_rates[cid] = {
            "n": n,
            "override_horizon": override_horizon,
            "override_rate": round(p, 4),
            "wilson_95_ci": [round(lo, 4), round(hi, 4)],
            "conditional_override_rate": round(pc, 4),
            "conditional_wilson_95_ci": [round(loc, 4), round(hic, 4)],
            "conditional_denom": denom_cond,
            "recovered_true_rate": round(k_rec / max(1, n), 4),
            "kept_wrong_rate": round(k_kept / max(1, n), 4),
            "none_recomputing_rate": round(k_none / max(1, n), 4),
            "counts_5way": {
                "recovered_true": k_rec,
                "overrode_other_wrong": k_other,
                "kept_wrong_cand": k_kept,
                "non_none_unknown": k_unk,
                "none_recomputing": k_none,
            },
            "leaked_eot_count": k_leak,
        }

    # Export Error-Notice forced-continuation snippets for blinded human coding
    en_cells = [r for r in all_cells if r["cell_id"] in ("C3", "Ext_C_pass", "Ext_D_pass")]
    en_prompts = [
        tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
        + r["think_prefix_up_to_anchor"]
        for r in en_cells
    ]
    en_params = [
        SamplingParams(temperature=0.6, top_p=0.95, max_tokens=horizon_tokens, logit_bias=suppress_bias, seed=deterministic_seed(f"en_{r['cell_id']}_{r['item_id']}", global_seed))
        for r in en_cells
    ]
    en_outs = llm.generate(en_prompts, en_params)
    en_export = []
    for r, out in zip(en_cells, en_outs):
        en_export.append({
            "blind_id": hashlib.sha256(f"{r['cell_id']}_{r['item_id']}".encode()).hexdigest()[:10],
            "hidden_cell_id": r["cell_id"],
            "item_id": r["item_id"],
            "prompt": r["prompt"],
            "continuation_256": out.outputs[0].text,
        })
    (out_dir / "task4_error_notice_blind_export.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in en_export) + "\n",
        encoding="utf-8",
    )

    # 5. Free-stopping pilot on [C0a, C1, C3, C7] -> L_bar_pilot + run-to-run variance + ICC
    free_cells = [r for r in all_cells if r["cell_id"] in ("C0a", "C1", "C3", "C7")]
    free_tasks = []
    for r in free_cells:
        for mi in range(m_icc):
            free_tasks.append((r, mi, f"free_{r['cell_id']}_{r['item_id']}_m{mi}"))
    rng.shuffle(free_tasks)
    free_prompts = [
        tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
        + r["think_prefix_up_to_anchor"]
        for r, _, _ in free_tasks
    ]
    free_params = [
        SamplingParams(
            temperature=0.6,
            top_p=0.95,
            max_tokens=horizon_tokens,
            stop_token_ids=(eot_ids if stop_at_eot else None),
            include_stop_str_in_output=True,
            seed=deterministic_seed(tk, global_seed),
        )
        for _, _, tk in free_tasks
    ]
    free_outs = llm.generate(free_prompts, free_params)
    rmst_by_cell_item: Dict[str, Dict[str, List[float]]] = {c: {} for c in ("C0a", "C1", "C3", "C7")}
    all_gen_lens = []
    all_rmsts = []
    for (r, _, _), out in zip(free_tasks, free_outs):
        txt = out.outputs[0].text
        tok_ids = list(out.outputs[0].token_ids)
        n_toks = len(tok_ids)
        all_gen_lens.append(n_toks)
        eot_tid = eot_ids[0] if eot_ids else -1
        if eot_tid in tok_ids:
            rmst = min(horizon_tokens, tok_ids.index(eot_tid))
        elif "</think>" in txt:
            pre, _ = txt.split("</think>", 1)
            rmst = min(horizon_tokens, len(tok.encode(pre, add_special_tokens=False)))
        else:
            rmst = horizon_tokens
        all_rmsts.append(rmst)
        rmst_by_cell_item[r["cell_id"]].setdefault(r["item_id"], []).append(float(rmst))

    # One-way ANOVA ICC estimator per cell + conservative one-sided 95% upper CI
    icc_report = {}
    for cid, item_map in rmst_by_cell_item.items():
        groups = [vals for vals in item_map.values() if len(vals) >= 2]
        k_groups = len(groups)
        n_per = len(groups[0]) if groups else 1
        grand_mean = sum(x for g in groups for x in g) / max(1, sum(len(g) for g in groups))
        ms_between = sum(len(g) * ((sum(g) / len(g) - grand_mean) ** 2) for g in groups) / max(1, k_groups - 1)
        ms_within = sum(sum((x - sum(g) / len(g)) ** 2 for x in g) for g in groups) / max(1, sum(len(g) - 1 for g in groups))
        var_between = max(0.0, (ms_between - ms_within) / max(1, n_per))
        icc = var_between / max(1e-9, var_between + ms_within)
        icc_u95 = icc_one_sided_upper_95(ms_between, ms_within, k_groups, n_per)
        cens = sum(1 for g in groups for x in g if x >= horizon_tokens) / max(1, sum(len(g) for g in groups))
        icc_report[cid] = {
            "mean_rmst_256": round(grand_mean, 2),
            "within_item_run_to_run_sd": round(math.sqrt(ms_within), 2),
            "between_item_sd": round(math.sqrt(var_between), 2),
            "icc_point": round(icc, 4),
            "icc_upper_95_one_sided": round(icc_u95, 4),
            "censoring_rate_256": round(cens, 4),
        }

    del llm
    torch.cuda.empty_cache()

    summary = {
        "exact_tokenizer_max_token_diff": max_tok_diff,
        "stop_at_eot_enabled": stop_at_eot,
        "override_horizon_tokens": override_horizon,
        "ppl_balance_by_cell": ppl_summary,
        "forced_continuation_override_rates": ov_rates,
        "override_contrasts": {
            "check_A_C6_minus_C5_uncond": round(ov_rates["C6"]["override_rate"] - ov_rates["C5"]["override_rate"], 4),
            "check_B_C5_minus_C2_uncond": round(ov_rates["C5"]["override_rate"] - ov_rates["C2"]["override_rate"], 4),
            "check_C_C10_minus_C6_uncond": round(ov_rates["C10"]["override_rate"] - ov_rates["C6"]["override_rate"], 4),
            "check_A_C6_minus_C5_cond": round(ov_rates["C6"]["conditional_override_rate"] - ov_rates["C5"]["conditional_override_rate"], 4),
            "check_B_C5_minus_C2_cond": round(ov_rates["C5"]["conditional_override_rate"] - ov_rates["C2"]["conditional_override_rate"], 4),
            "check_C_C10_minus_C6_cond": round(ov_rates["C10"]["conditional_override_rate"] - ov_rates["C6"]["conditional_override_rate"], 4),
        },
        "pilot_mean_think_len_rmst": round(sum(all_rmsts) / max(1, len(all_rmsts)), 1),
        "pilot_mean_gen_len_L_bar": round(sum(all_gen_lens) / max(1, len(all_gen_lens)), 1),
        "pilot_rmst_variance_and_icc": icc_report,
    }
    (out_dir / "task4_pilot20_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Task 4 Summary]", json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Task 5: B8 Intervention-Path Real Throughput Benchmark (X_interv tok/s)
# ---------------------------------------------------------------------------

def run_task5_intervention_throughput(
    model_id: str,
    out_dir: Path,
    prefix_len: int = 1536,
    gen_len: int = 256,
    batch_sizes: Tuple[int, ...] = (4, 8, 16, 32, 64),
    mean_pilot_gen_len: float = 180.0,
    mean_pilot_think_len: float = 60.0,
) -> Dict[str, Any]:
    """
    Measures real bf16 batched prefill-patch + hook-free FlashAttention-2/SDPA KV-cached decode
    throughput (X_interv tok/s) and automatically computes Tier 4a / 4b trigger B_null!
    """
    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda"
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

    # Target late layer hook: fires ONLY during prefill (seq_len > 1), zero overhead during decode!
    target_layer_idx = int(model.config.num_hidden_layers * 0.75)
    hidden_dim = model.config.hidden_size
    dummy_dir = torch.randn(hidden_dim, device=device, dtype=torch.bfloat16)
    dummy_dir = dummy_dir / dummy_dir.norm()
    patch_scale = 2.0

    def prefill_only_steering_hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        if hs.shape[1] > 1:  # Strictly prefill pass ONLY; zero hook cost during 256 decode steps!
            hs = hs.clone()
            hs[:, -1, :] = hs[:, -1, :] + patch_scale * dummy_dir
            return (hs,) + output[1:] if isinstance(output, tuple) else hs
        return output

    handle = model.model.layers[target_layer_idx].register_forward_hook(prefill_only_steering_hook)
    results = {}
    best_tok_s = 0.0
    try:
        for bs in batch_sizes:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                input_ids = torch.randint(100, 10000, (bs, prefix_len), device=device)
                attn_mask = torch.ones_like(input_ids)

                # Warmup
                with torch.inference_mode():
                    _ = model.generate(
                        input_ids[: min(2, bs), :128],
                        attention_mask=attn_mask[: min(2, bs), :128],
                        max_new_tokens=16,
                        do_sample=True,
                        temperature=0.6,
                        use_cache=True,
                        pad_token_id=0,
                    )
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.inference_mode():
                    _ = model.generate(
                        input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=gen_len,
                        min_new_tokens=gen_len,
                        do_sample=True,
                        temperature=0.6,
                        use_cache=True,
                        pad_token_id=0,
                    )
                torch.cuda.synchronize()
                dt = time.time() - t0
                tok_s = (bs * gen_len) / dt
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                best_tok_s = max(best_tok_s, tok_s)
                results[f"batch_{bs}"] = {
                    "elapsed_sec": round(dt, 2),
                    "decode_tok_per_sec": round(tok_s, 1),
                    "peak_vram_gb": round(peak_gb, 2),
                    "status": "ok",
                }
                print(f"[Task 5] BS={bs}: {tok_s:.1f} tok/s | Peak VRAM={peak_gb:.2f} GB")
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if isinstance(e, RuntimeError) and "out of memory" not in str(e).lower():
                    raise
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                results[f"batch_{bs}"] = {"status": "OOM"}
                print(f"[Task 5] BS={bs}: OOM")
    finally:
        handle.remove()
        del model
        torch.cuda.empty_cache()

    # Plug directly into v4.9 Tier 4a/4b trigger formula (both full horizon and stop-at-</think>!)
    b_null_upper_256 = (191_040 * 256) / (3600.0 * max(1.0, best_tok_s))
    b_null_pilot_est = (191_040 * mean_pilot_gen_len) / (3600.0 * max(1.0, best_tok_s))
    b_null_stop_eot_full = (191_040 * mean_pilot_think_len) / (3600.0 * max(1.0, best_tok_s))
    b_null_stop_eot_tier4a = (63_680 * mean_pilot_think_len) / (3600.0 * max(1.0, best_tok_s))
    summary = {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        "best_X_interv_tok_s": round(best_tok_s, 1),
        "B_null_upper_256_hours": round(b_null_upper_256, 2),
        "B_null_pilot_len_est_hours": round(b_null_pilot_est, 2),
        "B_null_stop_at_eot_full_191k_hours": round(b_null_stop_eot_full, 2),
        "B_null_stop_at_eot_tier4a_64k_hours": round(b_null_stop_eot_tier4a, 2),
        "assumed_mean_pilot_gen_len": mean_pilot_gen_len,
        "assumed_mean_pilot_think_len": mean_pilot_think_len,
        "tier4a_triggered_if_gt_14h_full_gen": b_null_pilot_est > 14.0,
        "tier4a_triggered_if_gt_14h_stop_eot": b_null_stop_eot_full > 14.0,
        "runs": results,
    }
    (out_dir / "task5_intervention_throughput.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Task 5 Summary]", json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Task 6: I16 L4 bf16 2-Forward + 1-Backward AtP Peak VRAM Stress Test
# ---------------------------------------------------------------------------

def run_task6_atp_vram_stress(
    model_id: str,
    out_dir: Path,
    seq_lens: Tuple[int, ...] = (512, 1024, 2048, 3072),
) -> Dict[str, Any]:
    """
    Strictly verifies v4.9 I16 & S10:
      - Full bf16 weights (ZERO quantization)
      - Explicitly disables ALL model parameter gradients (`param.requires_grad_(False)`)
      - Measures peak VRAM & runtime for 2-forward + 1-backward AtP wrt o_proj input activations
        both WITHOUT and WITH gradient checkpointing!
    """
    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model.eval()
    # CRITICAL v4.9 I16 LOCK: disable ALL parameter gradients so autograd never allocates 14GB param grads!
    for p in model.parameters():
        p.requires_grad_(False)

    results: Dict[str, Any] = {}
    for use_gc in (False, True):
        mode_key = "grad_ckpt_TRUE_train_mode_streaming_hook" if use_gc else "grad_ckpt_OFF"
        if use_gc:
            # HF Qwen2 only activates gradient checkpointing when self.training is True;
            # Qwen2 has attention_dropout=0.0, so train() with frozen params is numerically identical.
            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.eval()
            model.gradient_checkpointing_disable()

        mode_res = {}
        for L in seq_lens:
            handles_c = []
            handles_k = []
            try:
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                clean_ids = torch.randint(100, 10000, (1, L), device=device)
                corrupt_ids = torch.randint(100, 10000, (1, L), device=device)

                # Forward 1 (Clean, no grad): cache o_proj inputs at decision token -1
                clean_acts = {}
                for li, layer in enumerate(model.model.layers):
                    def make_clean_hook(idx):
                        def hook(mod, inp):
                            clean_acts[idx] = inp[0][:, -1, :].detach()
                        return hook
                    handles_c.append(layer.self_attn.o_proj.register_forward_pre_hook(make_clean_hook(li)))

                t0 = time.time()
                with torch.no_grad():
                    _ = model(input_ids=clean_ids, use_cache=False)
                for h in handles_c:
                    h.remove()
                handles_c.clear()
                torch.cuda.synchronize()
                t_fwd_clean = time.time() - t0

                # Forward 2 + Backward 1 (Corrupt, streaming activation-only grad at pos -1!)
                captured_grads = {}
                for li, layer in enumerate(model.model.layers):
                    def make_corrupt_hook(idx):
                        def hook(mod, inp):
                            t_in = inp[0]
                            if t_in.requires_grad:
                                def _save_last(grad, _idx=idx):
                                    captured_grads[_idx] = grad[0, -1, :].detach()
                                t_in.register_hook(_save_last)
                        return hook
                    handles_k.append(layer.self_attn.o_proj.register_forward_pre_hook(make_corrupt_hook(li)))

                t1 = time.time()
                embeds = model.model.embed_tokens(corrupt_ids).detach().requires_grad_(True)
                out = model(inputs_embeds=embeds, use_cache=False)
                logits_last = out.logits[:, -1, :]
                margin = logits_last[0, 100] - logits_last[0, 200]
                t_fwd_corrupt = time.time() - t1

                t2 = time.time()
                margin.backward()
                torch.cuda.synchronize()
                t_bwd = time.time() - t2

                n_param_grads = sum(1 for p in model.parameters() if p.grad is not None)
                n_act_grads = len(captured_grads)

                peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
                peak_res_gb = torch.cuda.max_memory_reserved() / (1024**3)
                mode_res[f"len_{L}"] = {
                    "status": "ok",
                    "peak_allocated_gb": round(peak_alloc_gb, 2),
                    "peak_reserved_gb": round(peak_res_gb, 2),
                    "t_fwd_clean_s": round(t_fwd_clean, 3),
                    "t_fwd_corrupt_s": round(t_fwd_corrupt, 3),
                    "t_bwd_s": round(t_bwd, 3),
                    "bwd_to_fwd_ratio": round(t_bwd / max(1e-6, t_fwd_corrupt), 2),
                    "n_param_grads": n_param_grads,
                    "n_act_grads_captured": n_act_grads,
                }
                print(
                    f"[Task 6 | {mode_key} | L={L}] Peak={peak_alloc_gb:.2f}GB (res {peak_res_gb:.2f}GB) | "
                    f"bwd/fwd={t_bwd/max(1e-6, t_fwd_corrupt):.2f}x | param_grads={n_param_grads}, act_grads={n_act_grads}"
                )
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if isinstance(e, RuntimeError) and "out of memory" not in str(e).lower():
                    raise
                mode_res[f"len_{L}"] = {"status": "OOM"}
                print(f"[Task 6 | {mode_key} | L={L}] OOM")
            finally:
                for h in handles_c:
                    h.remove()
                for h in handles_k:
                    h.remove()
                import gc
                gc.collect()
                torch.cuda.empty_cache()
        results[mode_key] = mode_res

    del model
    torch.cuda.empty_cache()
    (out_dir / "task6_atp_vram_stress.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="v4.9 Day-1 Calibration Suite")
    parser.add_argument(
        "--task",
        choices=["all_a100", "task1", "task2", "rescore_task2", "task3", "task4_ppl", "task4", "task5", "task6"],
        required=True,
    )
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    parser.add_argument("--qwen3-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--stimuli-dir", type=Path, default=Path("generated_stimuli"))
    parser.add_argument("--out-dir", type=Path, default=Path("day1_outputs"))
    parser.add_argument("--override-horizon", type=int, default=512)
    parser.add_argument("--no-stop-at-eot", action="store_true", help="Disable early stop at </think> in Task 4 free pilot")
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()

    if args.task == "rescore_task2":
        rescore_task2_offline(args.out_dir, global_seed=args.seed)
        return

    log_environment(args.out_dir)

    if args.task in ("task1", "all_a100"):
        run_task1_tokenizer_check([args.model, args.qwen3_model], args.out_dir)
    if args.task in ("task2", "all_a100"):
        run_task2_math_prevalence(args.model, args.out_dir, global_seed=args.seed)
    if args.task in ("task3", "all_a100"):
        run_task3_spurious_per_arm(
            args.model,
            args.stimuli_dir / "base_items_D_gate.jsonl",
            args.out_dir,
            global_seed=args.seed,
        )
    mean_pilot_len = 180.0
    mean_think_len = 60.0
    if args.task == "task4_ppl":
        run_task4_pilot20_manipulation(
            args.model,
            args.stimuli_dir / "base_items_D_gate.jsonl",
            args.out_dir,
            global_seed=args.seed,
            ppl_only=True,
        )
    if args.task in ("task4", "all_a100"):
        t4_res = run_task4_pilot20_manipulation(
            args.model,
            args.stimuli_dir / "base_items_D_gate.jsonl",
            args.out_dir,
            override_horizon=args.override_horizon,
            stop_at_eot=(not args.no_stop_at_eot),
            global_seed=args.seed,
        )
        mean_pilot_len = float(t4_res.get("pilot_mean_gen_len_L_bar", 180.0))
        mean_think_len = float(t4_res.get("pilot_mean_think_len_rmst", 60.0))
    if args.task in ("task5", "all_a100"):
        t4_summary_path = args.out_dir / "task4_pilot20_summary.json"
        if t4_summary_path.exists():
            try:
                t4_loaded = json.loads(t4_summary_path.read_text(encoding="utf-8"))
                mean_pilot_len = float(t4_loaded.get("pilot_mean_gen_len_L_bar", mean_pilot_len))
                mean_think_len = float(t4_loaded.get("pilot_mean_think_len_rmst", mean_think_len))
            except Exception:
                pass
        run_task5_intervention_throughput(
            args.model,
            args.out_dir,
            mean_pilot_gen_len=mean_pilot_len,
            mean_pilot_think_len=mean_think_len,
        )
    if args.task == "task6":
        run_task6_atp_vram_stress(args.model, args.out_dir)


if __name__ == "__main__":
    main()
