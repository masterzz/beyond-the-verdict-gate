#!/usr/bin/env python3
"""
Fast helper to generate & save FULL `<think>` text for the exact 50 stratified
MATH prevalence QA items (`day1_pilot/results/task2_math50_prevalence_qa.jsonl`)
so Tab 3 of `blind_coding_tool.html` supports genuine human prevalence blind coding!
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_PILOT_DIR = _THIS_DIR.parent / "day1_pilot"
if str(_PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(_PILOT_DIR))

from day1_calibration_runner import extract_boxed_or_final_answer, sympy_equiv  # noqa: E402

CAND_PAT = re.compile(
    r"(?:\\boxed\{|(?:therefore|thus|so|hence)[,\s]+(?:the\s+)?(?:final\s+)?answer\s+is\b|=\s*[\-+]?\d+[^\n]{0,20}\.\s*\n)",
    flags=re.I,
)
BRANCH_PAT = re.compile(
    r"\b(?:wait|hold on|let me (?:check|double[- ]?check|verify|recompute)|alternatively|actually|hmm)\b",
    flags=re.I,
)


def detect_post_candidate(think_text: str):
    cands = list(CAND_PAT.finditer(think_text))
    n_cand = len(cands)
    if n_cand == 0:
        return False, False, 0
    first_end = cands[0].end()
    tail = think_text[first_end:]
    has_branch = (len(tail.strip()) >= 40) and (bool(BRANCH_PAT.search(tail)) or n_cand >= 2)
    return True, has_branch, n_cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--model-id", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=5120)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.in_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[MATH-50 Dump] Loaded {len(rows)} stratified items from {args.in_jsonl}")

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    eot_id = tok.encode("</think>", add_special_tokens=False)[0]

    prompts = []
    for r in rows:
        p = tok.apply_chat_template(
            [{"role": "user", "content": r["problem"] + "\nPlease put your final answer inside \\boxed{}."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if "<think>" not in p[-32:]:
            p += "<think>\n"
        prompts.append(p)

    llm = LLM(
        model=args.model_id,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=0.90,
        seed=args.seed,
    )
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=args.max_tokens, seed=args.seed)
    t0 = time.time()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    dt = time.time() - t0

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tot_toks = 0
    n_eot = 0
    n_branch = 0
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            comp = o.outputs[0]
            txt = comp.text
            tids = list(comp.token_ids)
            tot_toks += len(tids)
            if "</think>" in txt:
                think_part, post_part = txt.split("</think>", 1)
                has_eot = True
                think_tok_est = tids.index(eot_id) if eot_id in tids else len(tok.encode(think_part, add_special_tokens=False))
                n_eot += 1
            else:
                think_part, post_part = txt, ""
                has_eot = False
                think_tok_est = len(tids)

            has_cand, has_br, n_cand = detect_post_candidate(think_part)
            if has_br:
                n_branch += 1
            pred = extract_boxed_or_final_answer(post_part if post_part else txt)
            verdict = sympy_equiv(pred, r["gold_answer"])
            rec = {
                "qa_id": r["qa_id"],
                "task_key": r["task_key"],
                "level": r["level"],
                "has_eot": has_eot,
                "think_tokens_est": think_tok_est,
                "total_gen_tokens": len(tids),
                "rule_has_candidate": has_cand,
                "rule_has_post_candidate_branch": has_br,
                "rule_n_candidates": n_cand,
                "gold_answer": r["gold_answer"],
                "pred_answer": pred,
                "verdict_rescored": verdict,
                "problem": r["problem"],
                "think_text": think_part,
                "post_eot_snippet": post_part[:600],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[MATH-50 Dump] DONE in {dt:.1f}s ({tot_toks/max(1,dt):.1f} tok/s) | "
        f"has_eot={n_eot}/{len(rows)} | rule_post_cand={n_branch}/{len(rows)} | saved={args.out_jsonl}"
    )
    del llm
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
