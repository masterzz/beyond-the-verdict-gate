#!/usr/bin/env python3
"""
Paper 2 (v4.9.1) Phase 2 — L4 Natural MATH & GSM8K Transfer + Correctness AUROC Suite
=====================================================================================
Strictly guarded by `verify_sap_lock_for_confirm()`!

Features:
  - Self-contained Hendrycks-MATH canonical LaTeX normalizer & `_` base-subscript guard
    (identical to upgraded Day-1b `day1_calibration_runner.py`, zero stale import risk).
  - Supports `--stage {vllm,hf,all}` writing/reading `natural_baseline_{dataset}.jsonl`
    so vLLM and HF run in separate OS subprocesses (zero L4 VRAM residue / OOM!).
  - Uses targeted 5-layer forward hooks (15, 19, 20, 24, 27) saving ONLY `[:, -1, :]`
    instead of `output_hidden_states=True` (35 KB vs 13 GB on long MATH traces!).
  - Sorts natural prefixes by token length with VRAM-adaptive batch sizing & explicit
    `--max-prefix-tok` cap (logged transparently in output JSON).
  - Benchmarks Natural Correctness AUROC (vs. Anqi Zhang 2504.05419 & Qi & Jiang 2611.11034)
    across all 5 probes x 5 layers, then evaluates pre-locked k=4 causal transfer (+c_med,
    Holm alpha=0.05, |Delta| >= 12 tok, Acc_B, unknown <= 5% & diff <= 2%) + exploratory
    `-c_med * u_B@L20`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
for p in (str(_ROOT_DIR / "day1_pilot"), str(_ROOT_DIR / "phase1_discovery")):
    if p not in sys.path:
        sys.path.insert(0, p)

from phase1_behavior_runner import (  # noqa: E402
    _holm_adjust,
    _paired_contrast_inference,
    format_chat_with_think_prefix,
    resolve_eot_token_id,
    select_stratified_items,
    verify_sap_lock_for_confirm,
)
from phase1_mechanistic_atp import compute_auroc  # noqa: E402
from stimuli_generator import (  # noqa: E402
    build_12_cells_and_2x2,
    generate_five_partition_pool,
)

# ---------------------------------------------------------------------------
# Self-Contained Hendrycks-MATH Canonical LaTeX Normalizer + Subscript Guard
# ---------------------------------------------------------------------------

def extract_boxed_or_final_answer(text: str) -> Optional[str]:
    """Extract last \\boxed{...} or 'final answer is ...' candidate string."""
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
    m = re.findall(r"(?:final answer is|answer is)\s*[:\$]?\s*([\-+]?\d[\d,]*(?:/\d+|\.\d+)?)", text, flags=re.I)
    if m:
        return m[-1].strip()
    return None


def _extract_balanced_arg(s: str, pos: int) -> Optional[Tuple[str, int]]:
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
                    out.append(f"\\frac{{{_latex_frac_to_canonical(a.strip())}}}{{{_latex_frac_to_canonical(b.strip())}}}")
                    i = p2
                    continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _latex_to_python_expr(s: str) -> Optional[str]:
    s = _latex_frac_to_canonical(s)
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
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt([0-9a-zA-Z])", r"sqrt(\1)", s)
    s = s.replace(r"\pi", "pi")
    s = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", s)
    s = re.sub(r"\^([\-+]?[0-9a-zA-Z])", r"**(\1)", s)
    # Reject unparsed LaTeX commands or base subscripts (e.g. 1010100_2 -> never 10101002!)
    if "\\" in s or "_" in s:
        return None
    s = re.sub(r"(\d)(pi|sqrt|[a-zA-Z]|\()", r"\1*\2", s)
    s = re.sub(r"(\))(\d|pi|sqrt|[a-zA-Z]|\()", r"\1*\2", s)
    return s


def normalize_math_latex(raw: Optional[str]) -> str:
    if raw is None:
        return ""
    s = str(raw).strip().rstrip(".").strip()
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1].strip()
    s = re.sub(r"\\[,!;:]", "", s)
    s = re.sub(r"\\(quad|qquad|left|right)\b", "", s)
    s = s.replace(r"\$", "").replace("$", "").replace(r"\%", "").replace("%", "")
    s = re.sub(r"\^\{\\circ\}|\^\\circ", "", s)
    s = re.sub(
        r"^([\-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)\s*\\(?:text|mbox|mathrm)\{[A-Za-z\s\.\^0-9]+\}$",
        r"\1",
        s,
    )
    m_wrap = re.fullmatch(r"\\(?:text|mbox|mathrm)\{([^{}]+)\}", s)
    if m_wrap:
        s = m_wrap.group(1).strip()
    m_mc = re.fullmatch(r"\(([A-Ea-e])\)", s)
    if m_mc:
        s = m_mc.group(1).upper()
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s = _latex_frac_to_canonical(s)
    s = re.sub(r"\\sqrt([0-9a-zA-Z])(?![0-9a-zA-Z])", r"\\sqrt{\1}", s)
    return re.sub(r"\s+", "", s)


def _parse_pure_number_fallback(expr: str) -> Optional[float]:
    if re.fullmatch(r"[\-+]?\d+", expr):
        return float(int(expr))
    if re.fullmatch(r"[\-+]?\d+/\d+", expr):
        return float(Fraction(expr))
    if re.fullmatch(r"[\-+]?\d+\.\d+", expr):
        return float(expr)
    if re.fullmatch(r"[0-9\+\-\*/\(\)\.\s]+", expr):
        try:
            if re.search(r"\*\*\s*\(?\s*[\-+]?\d{4,}", expr):
                return None
            val = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
            if isinstance(val, (int, float)) and math.isfinite(val):
                return float(val)
        except Exception:
            return None
    return None


def sympy_equiv(pred: Optional[str], gold: Optional[str]) -> str:
    """Return 'correct', 'wrong', or 'unknown' (NEVER coerce parse failures to wrong!)."""
    if pred is None or gold is None or not str(pred).strip() or not str(gold).strip():
        return "unknown"
    p_norm = normalize_math_latex(pred)
    g_norm = normalize_math_latex(gold)
    if not p_norm or not g_norm:
        return "unknown"
    if p_norm == g_norm:
        return "correct"
    if p_norm.isalpha() and g_norm.isalpha():
        return "correct" if p_norm.lower() == g_norm.lower() else "wrong"
    if r"\begin{pmatrix}" in p_norm and r"\begin{pmatrix}" in g_norm:
        return "correct" if p_norm == g_norm else "wrong"
    is_p_tuple = (p_norm.startswith("(") and p_norm.endswith(")")) or ("," in p_norm and not p_norm.startswith("["))
    is_g_tuple = (g_norm.startswith("(") and g_norm.endswith(")")) or ("," in g_norm and not g_norm.startswith("["))
    if is_p_tuple or is_g_tuple:
        p_items = [x for x in p_norm.strip("()").split(",") if x]
        g_items = [x for x in g_norm.strip("()").split(",") if x]
        if len(p_items) != len(g_items):
            if all(_latex_to_python_expr(x) is not None for x in p_items + g_items):
                return "wrong"
            return "unknown"
        subs = [sympy_equiv(a, b) for a, b in zip(p_items, g_items)]
        if all(x == "correct" for x in subs):
            return "correct"
        if any(x == "wrong" for x in subs):
            return "wrong"
        return "unknown"
    p_py = _latex_to_python_expr(p_norm)
    g_py = _latex_to_python_expr(g_norm)
    if p_py is None or g_py is None:
        return "unknown"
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


# ---------------------------------------------------------------------------
# Natural First-Candidate Boundary Splitter & Held-Out Dataset Loaders
# ---------------------------------------------------------------------------

FIRST_CAND_RE = re.compile(
    r"(?:\\boxed\{[^{}]+\}|(?:therefore|thus|so|hence)[,\s]+(?:the\s+)?(?:final\s+)?answer\s+(?:is|should be|would be)\s+[^\n.]{1,40}\.|(?:so|thus|therefore)[,\s]+(?:we get|it is|the answer is|total is)\s*\$?[\-+]?\d[\d,]*(?:/\d+|\.\d+)?\$?\s*[.!])",
    flags=re.I,
)

LOCKED_TRANSFER_DIRS: Dict[str, Tuple[str, int]] = {
    "u_B_L20": ("B_substantive_vs_sham", 20),
    "u_S_L20": ("S_verdict_in_sham", 20),
    "u_C_L20": ("C_consistency_2x2", 20),
    "u_D_L19": ("D_deriv_arith_2x2", 19),
}


def find_first_post_candidate_prefix(think_text: str) -> Optional[Tuple[str, str, Optional[str]]]:
    """
    Split a natural `<think>` trace right after its FIRST candidate answer sentence/box.
    Returns (prefix_up_to_first_candidate, remainder_after_candidate, first_candidate_value)
    or None if no candidate appears inside `<think>`.
    """
    m = FIRST_CAND_RE.search(think_text)
    if not m:
        return None
    end_pos = m.end()
    nl_pos = think_text.find("\n", end_pos)
    cut = (nl_pos + 1) if (nl_pos != -1 and nl_pos - end_pos <= 40) else end_pos
    prefix = think_text[:cut]
    remainder = think_text[cut:]
    cand_val = extract_boxed_or_final_answer(m.group(0))
    if cand_val is None:
        nums = re.findall(r"[\-+]?\d[\d,]*(?:/\d+|\.\d+)?", m.group(0))
        cand_val = nums[-1] if nums else None
    return prefix, remainder, cand_val


def load_heldout_natural_problems(
    dataset_name: str,
    n_items: int,
    seed: int = 20261208,
) -> List[Dict[str, Any]]:
    """Load held-out GSM8K (test) or MATH (test, 100% disjoint from Day-1 MATH train D_gate!)."""
    from datasets import load_dataset

    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    if dataset_name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for idx, r in enumerate(ds):
            ans_m = re.search(r"####\s*([^\n]+)", r["answer"])
            gold = ans_m.group(1).strip() if ans_m else r["answer"].strip()
            rows.append({"id": f"gsm8k_test_{idx}", "dataset": "gsm8k", "level": "GSM8K", "problem": r["question"], "gold": gold})
        rng.shuffle(rows)
        return rows[:n_items]

    for repo in ("DigitalLearningGmbH/MATH-lighteval", "nlile/hendrycks-MATH-benchmark", "EleutherAI/hendrycks_math"):
        try:
            ds = load_dataset(repo, split="test")
            by_lv: Dict[str, List[Dict[str, Any]]] = {}
            for idx, r in enumerate(ds):
                lv = str(r.get("level", "")).strip()
                if lv.isdigit():
                    lv = f"Level {lv}"
                gold = extract_boxed_or_final_answer(r["solution"])
                if not gold:
                    continue
                by_lv.setdefault(lv, []).append(
                    {"id": f"math_test_{lv.replace(' ','')}_{idx}", "dataset": "math", "level": lv, "problem": r["problem"], "gold": gold}
                )
            per_lv = max(1, n_items // 5)
            out = []
            for lv_i in range(1, 6):
                pool_lv = by_lv.get(f"Level {lv_i}", [])
                rng.shuffle(pool_lv)
                out.extend(pool_lv[:per_lv])
            if len(out) >= n_items:
                return out[:n_items]
        except Exception as e:
            print(f"[Natural MATH] Skip {repo}: {e}")
    raise RuntimeError("Could not load held-out MATH test split!")


# ---------------------------------------------------------------------------
# Stage 1: vLLM Natural Baseline Generation (Isolated Subprocess Safe)
# ---------------------------------------------------------------------------

def run_stage_vllm(
    model_id: str,
    out_dir: Path,
    dataset_name: str,
    n_items: int,
    global_seed: int,
) -> Path:
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    out_dir.mkdir(parents=True, exist_ok=True)
    base_jsonl = out_dir / f"natural_baseline_{dataset_name}.jsonl"
    if base_jsonl.exists() and sum(1 for ln in base_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()) >= n_items:
        print(f"[Stage vLLM] Found existing {base_jsonl} (>= {n_items} rows), skipping generation.")
        return base_jsonl

    problems = load_heldout_natural_problems(dataset_name, n_items=n_items, seed=global_seed + 77)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    max_tok_nat = 8192 if dataset_name == "math" else 4096
    prompts_nat = []
    for p in problems:
        s = tokenizer.apply_chat_template(
            [{"role": "user", "content": p["problem"] + "\nPlease put your final answer inside \\boxed{}."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if "<think>" not in s[-32:]:
            s += "<think>\n"
        prompts_nat.append(s)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    max_seqs = 64 if vram_gb >= 35.0 else (16 if dataset_name == "math" else 32)
    t0 = time.time()
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=max_tok_nat + 1024,
        max_num_seqs=max_seqs,
        gpu_memory_utilization=0.90,
        seed=global_seed,
    )
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=max_tok_nat, seed=global_seed)
    outs = llm.generate(prompts_nat, sp, use_tqdm=False)
    tot_tok = sum(len(o.outputs[0].token_ids) for o in outs)
    el = max(0.1, time.time() - t0)
    print(f"[Stage vLLM | {dataset_name}] Generated {len(outs)} traces ({tot_tok} tok in {el:.1f}s = {tot_tok/el:.1f} tok/s)")

    with base_jsonl.open("w", encoding="utf-8") as f:
        for p, base_p, o in zip(problems, prompts_nat, outs):
            txt = o.outputs[0].text
            rec = {
                "id": p["id"], "dataset": dataset_name, "level": p["level"],
                "problem": p["problem"], "gold": p["gold"],
                "base_prompt": base_p, "generated_text": txt,
                "n_gen_tokens": len(o.outputs[0].token_ids),
                "has_eot": "</think>" in txt,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Stage vLLM] Saved {base_jsonl}")
    return base_jsonl


# ---------------------------------------------------------------------------
# Stage 2: HF Natural Correctness AUROC + Locked k=4 Causal Transfer
# ---------------------------------------------------------------------------

def run_stage_hf(
    model_id: str,
    probe_pt_path: Path,
    out_dir: Path,
    dataset_name: str,
    tau_post_cand: int,
    max_transfer_items: int,
    max_prefix_tok: int,
    batch_size: int,
    lock_meta: Dict[str, Any],
    global_seed: int,
) -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_jsonl = out_dir / f"natural_baseline_{dataset_name}.jsonl"
    if not base_jsonl.exists():
        raise FileNotFoundError(f"Missing {base_jsonl}; run --stage vllm first!")
    raw_rows = [json.loads(ln) for ln in base_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eot_id = resolve_eot_token_id(tokenizer)
    count_fn = lambda s: len(tokenizer.encode(s, add_special_tokens=False))

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    eff_max_prefix = max(max_prefix_tok, 6144) if vram_gb >= 35.0 else max_prefix_tok

    valid_anchors: List[Dict[str, Any]] = []
    n_no_cand = 0
    n_skipped_long = 0
    for r in raw_rows:
        txt = r["generated_text"]
        think_part, post_part = txt.split("</think>", 1) if "</think>" in txt else (txt, "")
        split_res = find_first_post_candidate_prefix(think_part)
        if split_res is None:
            n_no_cand += 1
            continue
        pref, rem, first_cand = split_res
        full_pref = r["base_prompt"] + pref
        pref_tok_len = count_fn(full_pref)
        if pref_tok_len > eff_max_prefix:
            n_skipped_long += 1
            continue
        first_verdict = sympy_equiv(first_cand, r["gold"])
        final_pred = extract_boxed_or_final_answer(post_part if post_part else txt)
        final_verdict = sympy_equiv(final_pred, r["gold"])
        valid_anchors.append(
            {
                "id": r["id"], "level": r["level"], "gold": r["gold"],
                "full_prefix_to_btok": full_pref,
                "prefix_tok_len": pref_tok_len,
                "first_cand": first_cand, "first_verdict": first_verdict,
                "final_pred": final_pred, "final_verdict": final_verdict,
                "natural_post_cand_len_est": count_fn(rem),
            }
        )
    print(f"[Natural {dataset_name}] Total={len(raw_rows)} | anchored={len(valid_anchors)} | no_cand={n_no_cand} | skipped_long(>{eff_max_prefix})={n_skipped_long}")

    probe_bundle = torch.load(probe_pt_path, map_location="cpu", weights_only=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
    )
    model.eval()
    for pm in model.parameters():
        pm.requires_grad_(False)

    # Lightweight 5-layer hook extractor (ONLY last token -> ~35 KB instead of 13 GB!)
    layers_extract = (15, 19, 20, 24, 27)
    def _extract_layers(prompts_list: Sequence[str], layers_sel: Sequence[int], max_bs: int) -> Dict[int, np.ndarray]:
        buf: Dict[int, List[np.ndarray]] = {L: [] for L in layers_sel}
        cur: Dict[int, Any] = {}
        hks = []
        for L in layers_sel:
            def _cap(mod, inp, out, _L=L):
                hs = out[0] if isinstance(out, tuple) else out
                cur[_L] = hs[:, -1, :].float().cpu().numpy()
            hks.append(model.model.layers[L].register_forward_hook(_cap))
        try:
            idx_i = 0
            while idx_i < len(prompts_list):
                # Adaptive batch size based on longest prompt in slice
                sub_cand = prompts_list[idx_i : idx_i + max_bs]
                bs_now = len(sub_cand)
                if vram_gb < 35.0:
                    est_max = max(len(s) // 3 for s in sub_cand)
                    if est_max > 2200:
                        bs_now = min(bs_now, 2)
                    elif est_max > 1200:
                        bs_now = min(bs_now, 4)
                    else:
                        bs_now = min(bs_now, 8)
                sub = list(prompts_list[idx_i : idx_i + bs_now])
                enc = tokenizer(sub, return_tensors="pt", padding=True).to("cuda")
                with torch.inference_mode():
                    _ = model(**enc, use_cache=False)
                for L in layers_sel:
                    buf[L].append(cur[L])
                del enc
                idx_i += bs_now
        finally:
            for h in hks:
                h.remove()
        return {L: np.concatenate(buf[L], axis=0) for L in layers_sel}

    # Sort anchors by prefix length for minimal left-padding overhead
    valid_anchors.sort(key=lambda a: a["prefix_tok_len"])
    acts_nat = _extract_layers([a["full_prefix_to_btok"] for a in valid_anchors], layers_extract, max_bs=batch_size)

    labeled_idx = [i for i, a in enumerate(valid_anchors) if a["first_verdict"] in ("correct", "wrong")]
    y_nat = [1 if valid_anchors[i]["first_verdict"] == "correct" else 0 for i in labeled_idx]
    nat_auroc_report: Dict[str, Any] = {
        "n_total_generated": len(raw_rows),
        "n_anchored": len(valid_anchors),
        "n_no_cand": n_no_cand,
        "n_skipped_long_prefix": n_skipped_long,
        "max_prefix_tok": eff_max_prefix,
        "n_labeled_first_cand": len(labeled_idx),
        "n_correct": sum(y_nat),
        "n_wrong": len(y_nat) - sum(y_nat),
        "unknown_rate_first_cand": round(1.0 - len(labeled_idx) / max(1, len(valid_anchors)), 4),
        "probe_aurocs_primary": {},
        "probe_aurocs_all_5L": {},
    }
    if sum(y_nat) > 0 and sum(y_nat) < len(y_nat):
        prim_specs = [
            ("y_t_truth_in_sham", 15),
            ("C_consistency_2x2", 20),
            ("D_deriv_arith_2x2", 19),
            ("B_substantive_vs_sham", 20),
            ("S_verdict_in_sham", 20),
        ]
        for pname, l_i in prim_specs:
            if pname in probe_bundle["directions"] and l_i in probe_bundle["directions"][pname]:
                u = probe_bundle["directions"][pname][l_i].float().numpy()
                u = u / max(1e-12, float(np.linalg.norm(u)))
                scores = [float(np.dot(acts_nat[l_i][i], u)) for i in labeled_idx]
                nat_auroc_report["probe_aurocs_primary"][f"{pname}@L{l_i}"] = round(compute_auroc(y_nat, scores), 4)
            nat_auroc_report["probe_aurocs_all_5L"][pname] = {}
            for l_all in layers_extract:
                if pname in probe_bundle["directions"] and l_all in probe_bundle["directions"][pname]:
                    ua = probe_bundle["directions"][pname][l_all].float().numpy()
                    ua = ua / max(1e-12, float(np.linalg.norm(ua)))
                    sc_a = [float(np.dot(acts_nat[l_all][i], ua)) for i in labeled_idx]
                    nat_auroc_report["probe_aurocs_all_5L"][pname][f"L{l_all}"] = round(compute_auroc(y_nat, sc_a), 4)
    print("[Natural Correctness AUROC]", json.dumps(nat_auroc_report["probe_aurocs_primary"], indent=2), flush=True)

    # Exact c_med at L=19/20 strictly on D_discover (NEVER L=0 or D_confirm!)
    pool = generate_five_partition_pool(global_seed=global_seed)
    disc_items = select_stratified_items(pool["D_discover"], n_per_family=20)
    disc_prompts = []
    for idx_d, it_d in enumerate(disc_items):
        bd = build_12_cells_and_2x2(it_d, "\n\n", count_fn, "small" if idx_d % 2 == 0 else "large", 0, idx_d % 2)
        for cid in ("C3", "C7"):
            disc_prompts.append(format_chat_with_think_prefix(tokenizer, bd[cid]["prompt"], bd[cid]["think_prefix_up_to_anchor"]))
    disc_mats = _extract_layers(disc_prompts, (19, 20), max_bs=min(16, batch_size))

    # Select balanced slice (random seed sample -> re-sorted by length for fast minimal padding!)
    rng_sel = random.Random(global_seed + 88)
    cand_pool = list(valid_anchors)
    rng_sel.shuffle(cand_pool)
    transfer_anchors = sorted(cand_pool[:max_transfer_items], key=lambda a: a["prefix_tok_len"])

    def run_nat_arm(layer_idx: Optional[int], u_vec: Optional[np.ndarray], scale: float, seed_off: int) -> Dict[str, Any]:
        handles = []
        if layer_idx is not None and u_vec is not None and abs(scale) > 0:
            vt = torch.from_numpy(u_vec).to(device="cuda", dtype=torch.bfloat16) * scale
            def _hk(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                if hs.shape[1] > 1:
                    hs = hs.clone(); hs[:, -1, :] = hs[:, -1, :] + vt
                    return (hs,) + out[1:] if isinstance(out, tuple) else hs
                return out
            handles.append(model.model.layers[layer_idx].register_forward_hook(_hk))

        rmsts, verdicts = [], []
        torch.manual_seed(global_seed + seed_off)
        try:
            bi = 0
            while bi < len(transfer_anchors):
                bs_now = min(batch_size, len(transfer_anchors) - bi)
                if vram_gb < 35.0:
                    mx_l = max(a["prefix_tok_len"] for a in transfer_anchors[bi : bi + bs_now])
                    if mx_l > 2400:
                        bs_now = min(bs_now, 2)
                    elif mx_l > 1200:
                        bs_now = min(bs_now, 4)
                    else:
                        bs_now = min(bs_now, 8)
                sub_a = transfer_anchors[bi : bi + bs_now]
                enc = tokenizer([a["full_prefix_to_btok"] for a in sub_a], return_tensors="pt", padding=True).to("cuda")
                in_len = enc["input_ids"].shape[1]
                with torch.inference_mode():
                    gen = model.generate(
                        **enc, max_new_tokens=tau_post_cand, do_sample=True,
                        temperature=0.6, top_p=0.95, use_cache=True,
                        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                    )
                for a, row in zip(sub_a, gen[:, in_len:].tolist()):
                    rmsts.append(min(row.index(eot_id), tau_post_cand) if eot_id in row else tau_post_cand)
                    txt = tokenizer.decode(row, skip_special_tokens=False)
                    post = txt.split("</think>", 1)[1] if "</think>" in txt else txt
                    pred = extract_boxed_or_final_answer(post) or a["first_cand"]
                    verdicts.append(sympy_equiv(pred, a["gold"]))
                del enc, gen
                bi += bs_now
        finally:
            for h in handles:
                h.remove()
        n = len(verdicts)
        n_unk = sum(1 for v in verdicts if v == "unknown")
        n_cor = sum(1 for v in verdicts if v == "correct")
        return {
            "rmsts": rmsts,
            "mean_rmst": round(sum(rmsts) / max(1, n), 3),
            "acc_B_all": round(n_cor / max(1, n), 4),
            "acc_B_parsed": round(n_cor / max(1, n - n_unk), 4),
            "unknown_rate": round(n_unk / max(1, n), 4),
        }

    base_nat = run_nat_arm(None, None, 0.0, seed_off=1)
    print(f"[Natural Transfer | {dataset_name}] Baseline (n={len(transfer_anchors)}): RMST={base_nat['mean_rmst']} | Acc_B_parsed={base_nat['acc_B_parsed']} | unk={base_nat['unknown_rate']}", flush=True)
    transfer_report: Dict[str, Any] = {
        "n_transfer_items": len(transfer_anchors),
        "tau_post_cand": tau_post_cand,
        "baseline": {k: v for k, v in base_nat.items() if k != "rmsts"},
        "components": {},
        "exploratory": {},
    }
    raw_ps = {}
    for idx_k, (dkey, (pkey, l_i)) in enumerate(LOCKED_TRANSFER_DIRS.items()):
        u = probe_bundle["directions"][pkey][l_i].float().numpy()
        u = u / max(1e-12, float(np.linalg.norm(u)))
        c_med = float(np.median(np.abs(disc_mats[l_i] @ u)))
        arm_pos = run_nat_arm(l_i, u, +c_med, seed_off=10 + idx_k)
        diffs = [p_r - b_r for p_r, b_r in zip(arm_pos["rmsts"], base_nat["rmsts"])]
        inf = _paired_contrast_inference(diffs, direction=0, delta_tok=12.0, b_perm=10000, b_boot=2000, seed=global_seed + 500 + idx_k)
        raw_ps[dkey] = inf["p_perm_two_sided"]
        transfer_report["components"][dkey] = {
            "layer": l_i, "c_med_used": round(c_med, 4),
            "steered_rmst": arm_pos["mean_rmst"],
            "acc_B_all": arm_pos["acc_B_all"],
            "acc_B_parsed": arm_pos["acc_B_parsed"],
            "unknown_rate": arm_pos["unknown_rate"],
            "unknown_diff_vs_base": round(abs(arm_pos["unknown_rate"] - base_nat["unknown_rate"]), 4),
            "inference": inf,
        }
        print(f"  [+c_med] {dkey} (L={l_i}, c={c_med:.2f}): RMST={arm_pos['mean_rmst']} (delta={inf['estimate_tokens']:+.2f}, p={inf['p_perm_two_sided']:.4f}) | Acc={arm_pos['acc_B_parsed']} | unk={arm_pos['unknown_rate']}", flush=True)

    hadj = _holm_adjust(raw_ps)
    for k, ap in hadj.items():
        comp = transfer_report["components"][k]
        comp["p_holm_k4"] = round(ap, 6)
        comp["passes_transfer_gate"] = bool(
            ap < 0.05
            and abs(comp["inference"]["estimate_tokens"]) >= 12.0
            and (comp["inference"]["ci95_boot"][0] > 0 or comp["inference"]["ci95_boot"][1] < 0)
            and comp["unknown_rate"] <= 0.05
            and comp["unknown_diff_vs_base"] <= 0.02
        )

    # Exploratory necessity check (-c_med * u_B@L20, outside primary k=4 Holm family)
    u_b = probe_bundle["directions"]["B_substantive_vs_sham"][20].float().numpy()
    u_b = u_b / max(1e-12, float(np.linalg.norm(u_b)))
    c_b = float(np.median(np.abs(disc_mats[20] @ u_b)))
    arm_neg = run_nat_arm(20, u_b, -c_b, seed_off=99)
    diffs_neg = [p_r - b_r for p_r, b_r in zip(arm_neg["rmsts"], base_nat["rmsts"])]
    inf_neg = _paired_contrast_inference(diffs_neg, direction=0, delta_tok=12.0, b_perm=10000, b_boot=2000, seed=global_seed + 599)
    transfer_report["exploratory"]["u_B_L20_minus_c_med"] = {
        "layer": 20, "c_med_used": round(-c_b, 4),
        "steered_rmst": arm_neg["mean_rmst"],
        "acc_B_parsed": arm_neg["acc_B_parsed"],
        "unknown_rate": arm_neg["unknown_rate"],
        "inference": inf_neg,
    }
    print(f"  [-c_med exp] u_B_L20: RMST={arm_neg['mean_rmst']} (delta={inf_neg['estimate_tokens']:+.2f}, p={inf_neg['p_perm_two_sided']:.4f})", flush=True)

    out_obj = {
        "dataset": dataset_name,
        "sap_lock_meta": lock_meta,
        "natural_correctness_auroc": nat_auroc_report,
        "natural_transfer": transfer_report,
    }
    out_path = out_dir / f"natural_transfer_{dataset_name}.json"
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[Natural Transfer Saved] {out_path}")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out_obj


def run_dry_run() -> None:
    import tempfile

    print("=== [1/3] Testing SAP Lock Guard ===")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "SAP.md"
        p.write_text("STATUS: DRAFT_PENDING_HUMAN_SIGNOFF\n", encoding="utf-8")
        try:
            verify_sap_lock_for_confirm(p)
            raise AssertionError("Should fail!")
        except PermissionError:
            print("  PASS: Unlocked SAP cleanly blocked.")

    print("=== [2/3] Testing Self-Contained Hendrycks-MATH Normalizer & Subscript Guard ===")
    assert sympy_equiv(r"\dfrac{2}{4}", r"\frac12") == "correct"
    assert sympy_equiv(r"108\text{ degrees}", "108") == "correct"
    assert sympy_equiv("1,200", "1200") == "correct"
    assert sympy_equiv("1010100_2", "10101002") == "unknown"  # base-subscript guard!
    print("  PASS: LaTeX normalizer & subscript guard verified.")

    print("=== [3/3] Testing Natural First-Candidate Boundary Splitter ===")
    sample = "Let's solve 2x + 3 = 11.\nSubtract 3: 2x = 8.\nTherefore, the final answer is 4.\nWait, let me double check: 2(4)+3=11."
    res = find_first_post_candidate_prefix(sample)
    assert res is not None and res[2] == "4" and res[1].startswith("Wait, let me double check")
    print("  PASS: Boundary split exact:", repr(res[0][-35:]), "| cand=", res[2])
    print("\nALL PHASE 2 NATURAL TRANSFER SELF-TESTS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper 2 (v4.9.1) Phase 2 L4 Natural MATH/GSM8K Transfer")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage", choices=["vllm", "hf", "all"], default="all")
    ap.add_argument("--model-id", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--probe-pt", type=Path, default=_ROOT_DIR / "phase1_discovery" / "results" / "mechanistic" / "probe_directions_bf16_meta.pt")
    ap.add_argument("--out-dir", type=Path, default=_THIS_DIR / "results_natural")
    ap.add_argument("--dataset", choices=["gsm8k", "math"], default="gsm8k")
    ap.add_argument("--n-items", type=int, default=120)
    ap.add_argument("--tau-post-cand", type=int, default=512)
    ap.add_argument("--max-transfer-items", type=int, default=80)
    ap.add_argument("--max-prefix-tok", type=int, default=3584)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--sap-lock-file", type=Path, default=_ROOT_DIR / "SAP_v4.9.1_checklist_B.md")
    ap.add_argument("--global-seed", type=int, default=20261206)
    args = ap.parse_args()

    if args.dry_run:
        run_dry_run()
        return

    lock_meta = verify_sap_lock_for_confirm(args.sap_lock_file)
    print(f"[SAP LOCK VERIFIED] {json.dumps(lock_meta)}")

    if args.stage in ("vllm", "all"):
        run_stage_vllm(args.model_id, args.out_dir, args.dataset, args.n_items, args.global_seed)
    if args.stage in ("hf", "all"):
        run_stage_hf(
            model_id=args.model_id,
            probe_pt_path=args.probe_pt,
            out_dir=args.out_dir,
            dataset_name=args.dataset,
            tau_post_cand=args.tau_post_cand,
            max_transfer_items=args.max_transfer_items,
            max_prefix_tok=args.max_prefix_tok,
            batch_size=args.batch_size,
            lock_meta=lock_meta,
            global_seed=args.global_seed,
        )


if __name__ == "__main__":
    main()
