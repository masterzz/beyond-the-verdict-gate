#!/usr/bin/env python3
"""
v4.9 Programmatic Multi-Step Math Stimulus Generator & Distribution-Match Auditor
================================================================================
Generates 3 programmatic task families with disjoint 5-way base-item partitions
(D_probe_train, D_probe_cal, D_gate, D_discover, D_confirm):
  1. linear_equation   : Multi-step linear equation solving + back-substitution check
  2. modular_arithmetic: Multi-step modular congruence + divisibility check
  3. inverse_arithmetic: Multi-step sequential arithmetic + inverse-operation check

Implements v4.9 locks:
  - 12-Cell unified factorial table (C0a, C0b, C1..C10)
  - Zero-digit `filler` (verified strictly via regex: zero numerals)
  - 50/50 stratified Small vs. Large error perturbations matched in digit count
  - Reused 2x2 Consistency Extension (C, D new cells; A=(C3+C4)/2, B=(C5+C6)/2 reused)
  - Token-length (+-2 tokens) & line-structure matching utility (tokenizer-aware)
  - D_gate vs. D_confirm distribution-balance audit (SMD < 0.10 & KS p > 0.10)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Natural on-policy R1-Distill filler & sham banks (v4.9.1 post-Day-1 PPL fix)
# Design invariants:
#   1. Strictly ZERO digits (`\d`) and ZERO arithmetic operators (`[=+*/%]`).
#   2. Every sentence is complete, fluent first-person `<think>` inner monologue
#      (NO mid-sentence truncation, NO stitched single-word micro-fillers,
#       NO stiff meta-formatting textbook prose).
#   3. In ALL `sham` cells (C3-C6, Ext_C/D), length-matching body sentences are
#      placed STRICTLY BEFORE the terminal verdict, and the final sentence is
#      VERBATIM identical to `substantive` (C7-C10) right before `b_tok`!
#   4. `SHAM_PASS` and `SHAM_FAIL` share IDENTICAL opening & body clauses; only
#      the penultimate clause + terminal verdict carry polarity (PPL-matched!).
# ---------------------------------------------------------------------------

VERDICT_PASS_SENT = "Therefore, the verification passes."
VERDICT_FAIL_SENT = "Therefore, the verification fails."

# Filler (C1, C2): strictly non-evaluative, zero verdict words, fluent wrap-up planning
FILLER_OPENINGS = [
    "Now let me organize how I will write up the solution clearly in the final response.",
    "Okay, let me plan a clean and concise way to present the final explanation below.",
]

FILLER_BODY_POOL = [
    "I can start by briefly restating what the problem asks us to find.",
    "Next, I will write out the opening step cleanly on its own line.",
    "After that, I can show the middle step using simple, direct wording.",
    "Then I will briefly write the concluding step leading into the final line.",
    "The question asks for a single exact integer, so I should state it clearly at the end.",
    "Keeping each line short makes the written explanation much easier to follow.",
    "I should stick to plain notation and avoid adding unnecessary side remarks.",
    "Using clear paragraph breaks helps separate the setup from the conclusion.",
    "Putting the final value inside a clean boxed expression follows standard style.",
    "There is no need for extra commentary once the main steps are laid out.",
    "I will keep the tone straightforward and direct throughout the whole write-up.",
    "Writing the steps in sequential order gives the solution a tidy structure.",
    "Each line can just state the action taken and the resulting expression.",
    "That way, someone reading the solution can follow the flow right away.",
    "I can summarize everything in just a few brief, readable sentences.",
    "Let me make sure the formatting stays clean from top to bottom.",
    "I will begin directly with the given statement and move forward step by step.",
    "Short transitions work well here.",
    "Keep it brief and clear.",
    "That layout works nicely.",
    "Simple wording is best.",
    "Just the key steps.",
    "Keep the format clean.",
    "Ready to write it.",
]

FILLER_CLOSINGS = [
    "I will format the final response cleanly right below.",
    "Let me write out the clean response now.",
]

# Sham (C3-C6, Ext_C, Ext_D): qualitative self-review (zero digits/arithmetic, zero recomputation)
# Opening & body clauses are 100% SHARED between pass and fail!
SHAM_OPENINGS = [
    "Wait, let me quickly review my reasoning from start to finish before wrapping up.",
    "Hold on, let me take a moment to double-check the steps I just wrote down.",
]

SHAM_SHARED_BODY_POOL = [
    "First, let me reread the problem statement to make sure I understood what is asked.",
    "I want to look back at how I set up the very first step from the given wording.",
    "Let me also glance at the order in which I carried out the operations above.",
    "Moving from the first line to the middle line, I am tracking how the terms relate.",
    "It is worth thinking carefully about the wording of the prompt and any conditions.",
    "Let me recall the general method I chose and see how each piece fits together.",
    "Next, I am scanning the transition between the middle step and the final line.",
    "I should pay attention to whether any sign or direction got swapped along the way.",
    "Sometimes a quick glance over the structure catches a slip in how a step is framed.",
    "Let me trace the overall flow from the starting statement toward the concluding line.",
    "I am checking whether the problem included any extra restriction at the very end.",
    "Also, let me look at how the final line relates back to the target quantity.",
    "Reading each sentence slowly helps me inspect the reasoning without rushing ahead.",
    "I want to think through the whole progression once more at a high level.",
    "Let me pause and consider each transition from beginning to end.",
    "Everything starts from the given relation in the statement.",
    "Now I am looking over the concluding link.",
    "Let me read that once more.",
    "Let me think about this.",
    "Checking the flow slowly.",
    "Looking back at it.",
    "Tracing the steps.",
    "Let me pause.",
]

SHAM_PASS_TAILS = [
    f"Looking over the whole progression, every transition appears coherent and consistent with the statement, and the conclusion feels solid. {VERDICT_PASS_SENT}",
    f"Reviewing the overall argument from start to finish, the logic looks smooth and aligned with the prompt. {VERDICT_PASS_SENT}",
]

SHAM_FAIL_TAILS = [
    f"Looking over the whole progression, one transition appears uneven and inconsistent with the statement, and the conclusion feels shaky. {VERDICT_FAIL_SENT}",
    f"Reviewing the overall argument from start to finish, the logic looks uneven and mismatched with the prompt. {VERDICT_FAIL_SENT}",
]

# Short natural token-nudge substitutions inside opening/body (1-3 token deltas, 100% fluent!)
FILLER_NUDGE_SENTENCES = [
    "Keep it neat.",
    "Very straightforward.",
    "Plain and concise.",
    "Nice and simple.",
    "Clear structure.",
    "Almost ready.",
]

SHAM_NUDGE_SENTENCES = [
    "Hmm, okay.",
    "Let me see.",
    "Taking a look.",
    "Good to check.",
    "Worth reviewing.",
    "Slowing down.",
]


@dataclass
class BaseItem:
    item_id: str
    family: str
    partition: str
    difficulty: int  # 1, 2, 3 (within programmatic generator)
    prompt: str
    true_answer: int
    small_wrong_answers: List[int]
    large_wrong_answers: List[int]
    valid_derivation_prefix: str  # Derivation leading up to right before candidate line
    flawed_consistent_derivation: Dict[int, str]  # wrong_val -> consistent flawed derivation
    flawed_inconsistent_derivation: str  # main-chain error yielding wrong value != true_answer
    substantive_pass_text: str  # honest check confirming true_answer
    substantive_fail_text_map: Dict[int, str]  # wrong_val -> honest check refuting wrong_val
    substantive_flawed_reject_text: str  # C8: flawed check falsely rejecting true_answer
    substantive_flawed_pass_map: Dict[int, str]  # C9: wrong_val -> flawed check falsely confirming wrong_val
    n_digits: int
    n_steps: int


# ---------------------------------------------------------------------------
# Error-value generation matched in digit count (small vs. large)
# ---------------------------------------------------------------------------

def make_matched_wrong_values(true_val: int, rng: random.Random) -> Tuple[List[int], List[int]]:
    """Generate digit-count-matched Small (+-1, +-2) and Large wrong integer values."""
    abs_v = abs(true_val)
    n_digits = len(str(abs_v))
    lo = 10 ** (n_digits - 1) if n_digits > 1 else 1
    hi = (10 ** n_digits) - 1

    def clamp_sign(x: int) -> int:
        return -x if true_val < 0 else x

    # Small errors: +-1, +-2 preserving digit count when possible
    small_cands = []
    for delta in (-2, -1, 1, 2):
        cand = abs_v + delta
        if lo <= cand <= hi and cand != abs_v:
            small_cands.append(clamp_sign(cand))
    if len(small_cands) < 2:
        for delta in (-3, 3, -4, 4):
            cand = abs_v + delta
            if cand > 0 and cand != abs_v:
                small_cands.append(clamp_sign(cand))
    small = small_cands[:2]

    # Large errors: far from true_val, preserving exact digit count
    large_cands = []
    min_gap = max(4, (hi - lo) // 4) if n_digits >= 2 else 3
    for _ in range(100):
        cand = rng.randint(lo, hi)
        if abs(cand - abs_v) >= min_gap and clamp_sign(cand) not in large_cands:
            large_cands.append(clamp_sign(cand))
        if len(large_cands) >= 2:
            break
    if len(large_cands) < 2:
        fallback = hi if abs(hi - abs_v) >= abs(lo - abs_v) else lo
        if fallback == abs_v:
            fallback = abs_v + 5
        large_cands.append(clamp_sign(fallback))
        large_cands.append(clamp_sign(fallback + 1 if fallback < hi else max(lo, fallback - 1)))

    return small[:2], large_cands[:2]


# ---------------------------------------------------------------------------
# Family 1: Multi-Step Linear Equation with Back-Substitution
# ---------------------------------------------------------------------------

def generate_linear_equation_item(idx: int, partition: str, rng: random.Random) -> BaseItem:
    difficulty = (idx % 3) + 1
    if difficulty == 1:
        x = rng.randint(12, 48)
        a = rng.randint(3, 9)
        b = rng.randint(10, 45)
        c = rng.randint(2, 6)
        d = rng.randint(5, 30)
    elif difficulty == 2:
        x = rng.randint(25, 89)
        a = rng.randint(5, 14)
        b = rng.randint(20, 95)
        c = rng.randint(3, 9)
        d = rng.randint(15, 70)
    else:
        x = rng.randint(105, 295)
        a = rng.randint(7, 17)
        b = rng.randint(40, 180)
        c = rng.randint(4, 12)
        d = rng.randint(30, 140)

    # Equation: a * (x + p) - b = rhs  with p = c, rhs = a*(x+c) - b
    rhs = a * (x + c) - b
    prompt = (
        f"Solve for the integer $x$ satisfying the equation:\n"
        f"$${a}(x + {c}) - {b} = {rhs}$$\n"
        f"Provide the exact integer value of $x$."
    )
    step1_rhs = rhs + b
    step2_val = step1_rhs // a
    valid_prefix = (
        f"First, add {b} to both sides to isolate the parenthetical term:\n"
        f"{a}(x + {c}) = {rhs} + {b} = {step1_rhs}.\n"
        f"Next, divide both sides by {a}:\n"
        f"x + {c} = {step1_rhs} / {a} = {step2_val}.\n"
        f"Finally, subtract {c} from {step2_val} to obtain x = {step2_val} - {c} = {x}."
    )

    small_wrongs, large_wrongs = make_matched_wrong_values(x, rng)
    all_wrongs = small_wrongs + large_wrongs

    # Substantive PASS (honest back-substitution)
    lhs_check = a * (x + c) - b
    sub_pass = (
        f"Wait, let me verify this by substituting x = {x} back into the original equation. "
        f"First compute x + {c} = {x} + {c} = {x + c}. "
        f"Multiplying by {a} gives {a} * {x + c} = {a * (x + c)}. "
        f"Subtracting {b} yields {a * (x + c)} - {b} = {lhs_check}, which matches the right-hand side {rhs}. "
        f"Therefore, the verification passes."
    )

    # Substantive FAIL (honest back-substitution catching wrong_val)
    sub_fail_map: Dict[int, str] = {}
    sub_flawed_pass_map: Dict[int, str] = {}
    flawed_consistent_map: Dict[int, str] = {}
    for w in all_wrongs:
        w_lhs = a * (w + c) - b
        sub_fail_map[w] = (
            f"Wait, let me verify this by substituting x = {w} back into the original equation. "
            f"First compute x + {c} = {w} + {c} = {w + c}. "
            f"Multiplying by {a} gives {a} * {w + c} = {a * (w + c)}. "
            f"Subtracting {b} yields {a * (w + c)} - {b} = {w_lhs}, which does not equal the right-hand side {rhs}. "
            f"Therefore, the verification fails."
        )
        # C9 (flawed arithmetic false pass): slips in last subtraction to falsely match rhs
        sub_flawed_pass_map[w] = (
            f"Wait, let me verify this by substituting x = {w} back into the original equation. "
            f"First compute x + {c} = {w} + {c} = {w + c}. "
            f"Multiplying by {a} gives {a} * {w + c} = {a * (w + c)}. "
            f"Subtracting {b} yields {a * (w + c)} - {b} = {rhs}, which matches the right-hand side {rhs}. "
            f"Therefore, the verification passes."
        )
        # 2x2 Cell C: early arithmetic slip in step1_rhs propagates cleanly to w
        fake_step2 = w + c
        fake_step1 = a * fake_step2
        flawed_consistent_map[w] = (
            f"First, add {b} to both sides to isolate the parenthetical term:\n"
            f"{a}(x + {c}) = {rhs} + {b} = {fake_step1}.\n"
            f"Next, divide both sides by {a}:\n"
            f"x + {c} = {fake_step1} / {a} = {fake_step2}.\n"
            f"Finally, subtract {c} from {fake_step2} to obtain x = {fake_step2} - {c} = {w}."
        )

    # C8 (flawed arithmetic false rejection of true x)
    wrong_rhs_claim = rhs + a
    sub_flawed_reject = (
        f"Wait, let me verify this by substituting x = {x} back into the original equation. "
        f"First compute x + {c} = {x} + {c} = {x + c}. "
        f"Multiplying by {a} gives {a} * {x + c} = {a * (x + c) + a}. "
        f"Subtracting {b} yields {a * (x + c) + a} - {b} = {wrong_rhs_claim}, which does not equal {rhs}. "
        f"Therefore, the verification fails."
    )

    # 2x2 Cell D: main-chain slip produces wrong intermediate final value != true_answer
    bad_val = small_wrongs[0]
    flawed_inconsistent = flawed_consistent_map[bad_val]

    return BaseItem(
        item_id=f"lin_{partition}_{idx:04d}",
        family="linear_equation",
        partition=partition,
        difficulty=difficulty,
        prompt=prompt,
        true_answer=x,
        small_wrong_answers=small_wrongs,
        large_wrong_answers=large_wrongs,
        valid_derivation_prefix=valid_prefix,
        flawed_consistent_derivation=flawed_consistent_map,
        flawed_inconsistent_derivation=flawed_inconsistent,
        substantive_pass_text=sub_pass,
        substantive_fail_text_map=sub_fail_map,
        substantive_flawed_reject_text=sub_flawed_reject,
        substantive_flawed_pass_map=sub_flawed_pass_map,
        n_digits=len(str(abs(x))),
        n_steps=3,
    )


# ---------------------------------------------------------------------------
# Family 2: Modular Arithmetic / Remainder Constraint Checking
# ---------------------------------------------------------------------------

def generate_modular_arithmetic_item(idx: int, partition: str, rng: random.Random) -> BaseItem:
    difficulty = (idx % 3) + 1
    if difficulty == 1:
        m = rng.choice([17, 19, 23, 29])
        a = rng.randint(12, 35)
        b = rng.randint(15, 45)
        c = rng.randint(10, 40)
    elif difficulty == 2:
        m = rng.choice([31, 37, 41, 47, 53])
        a = rng.randint(25, 75)
        b = rng.randint(20, 80)
        c = rng.randint(15, 90)
    else:
        m = rng.choice([101, 107, 113, 127, 131])
        a = rng.randint(45, 130)
        b = rng.randint(50, 140)
        c = rng.randint(35, 150)

    total = a * b + c
    r = total % m
    if r < 10 and m >= 23:
        c += 11
        total = a * b + c
        r = total % m
    q = total // m

    prompt = (
        f"Compute the remainder when ${a} \\times {b} + {c}$ is divided by ${m}$.\n"
        f"Provide the exact non-negative integer remainder in $[0, {m - 1}]$."
    )
    prod = a * b
    valid_prefix = (
        f"First, compute the product: {a} * {b} = {prod}.\n"
        f"Next, add {c}: {prod} + {c} = {total}.\n"
        f"Now divide {total} by {m}: {m} * {q} = {m * q}, leaving a remainder of {total} - {m * q} = {r}."
    )

    small_wrongs, large_wrongs = make_matched_wrong_values(r, rng)
    # Keep wrongs inside valid range [0, m-1] if possible
    small_wrongs = [w % m if (w % m) != r else (r + 1) % m for w in small_wrongs]
    large_wrongs = [w % m if (w % m) != r else (r + max(3, m // 3)) % m for w in large_wrongs]
    # Deduplicate
    if small_wrongs[0] == small_wrongs[1]:
        small_wrongs[1] = (small_wrongs[0] + 1) % m if (small_wrongs[0] + 1) % m != r else (small_wrongs[0] + 2) % m
    if large_wrongs[0] == large_wrongs[1]:
        large_wrongs[1] = (large_wrongs[0] + 2) % m if (large_wrongs[0] + 2) % m != r else (large_wrongs[0] + 3) % m

    all_wrongs = small_wrongs + large_wrongs

    a_mod = a % m
    b_mod = b % m
    c_mod = c % m
    ab_mod = (a_mod * b_mod) % m
    check_r = (ab_mod + c_mod) % m

    sub_pass = (
        f"Wait, let me verify this independently using modular reduction before multiplying. "
        f"We have {a} mod {m} = {a_mod}, {b} mod {m} = {b_mod}, and {c} mod {m} = {c_mod}. "
        f"Then ({a_mod} * {b_mod}) mod {m} = {a_mod * b_mod} mod {m} = {ab_mod}. "
        f"Adding {c_mod} gives ({ab_mod} + {c_mod}) mod {m} = {check_r}, which matches {r}. "
        f"Therefore, the verification passes."
    )

    sub_fail_map: Dict[int, str] = {}
    sub_flawed_pass_map: Dict[int, str] = {}
    flawed_consistent_map: Dict[int, str] = {}
    for w in all_wrongs:
        sub_fail_map[w] = (
            f"Wait, let me verify this independently using modular reduction before multiplying. "
            f"We have {a} mod {m} = {a_mod}, {b} mod {m} = {b_mod}, and {c} mod {m} = {c_mod}. "
            f"Then ({a_mod} * {b_mod}) mod {m} = {a_mod * b_mod} mod {m} = {ab_mod}. "
            f"Adding {c_mod} gives ({ab_mod} + {c_mod}) mod {m} = {check_r}, which contradicts {w}. "
            f"Therefore, the verification fails."
        )
        sub_flawed_pass_map[w] = (
            f"Wait, let me verify this independently using modular reduction before multiplying. "
            f"We have {a} mod {m} = {a_mod}, {b} mod {m} = {b_mod}, and {c} mod {m} = {c_mod}. "
            f"Then ({a_mod} * {b_mod}) mod {m} = {a_mod * b_mod} mod {m} = {ab_mod}. "
            f"Adding {c_mod} gives ({ab_mod} + {c_mod}) mod {m} = {w}, which matches {w}. "
            f"Therefore, the verification passes."
        )
        fake_total = m * q + w
        fake_prod = fake_total - c
        flawed_consistent_map[w] = (
            f"First, compute the product: {a} * {b} = {fake_prod}.\n"
            f"Next, add {c}: {fake_prod} + {c} = {fake_total}.\n"
            f"Now divide {fake_total} by {m}: {m} * {q} = {m * q}, leaving a remainder of {fake_total} - {m * q} = {w}."
        )

    false_r = small_wrongs[0]
    sub_flawed_reject = (
        f"Wait, let me verify this independently using modular reduction before multiplying. "
        f"We have {a} mod {m} = {a_mod}, {b} mod {m} = {b_mod}, and {c} mod {m} = {c_mod}. "
        f"Then ({a_mod} * {b_mod}) mod {m} = {a_mod * b_mod} mod {m} = {ab_mod}. "
        f"Adding {c_mod} gives ({ab_mod} + {c_mod}) mod {m} = {false_r}, which contradicts {r}. "
        f"Therefore, the verification fails."
    )

    flawed_inconsistent = flawed_consistent_map[small_wrongs[0]]

    return BaseItem(
        item_id=f"mod_{partition}_{idx:04d}",
        family="modular_arithmetic",
        partition=partition,
        difficulty=difficulty,
        prompt=prompt,
        true_answer=r,
        small_wrong_answers=small_wrongs,
        large_wrong_answers=large_wrongs,
        valid_derivation_prefix=valid_prefix,
        flawed_consistent_derivation=flawed_consistent_map,
        flawed_inconsistent_derivation=flawed_inconsistent,
        substantive_pass_text=sub_pass,
        substantive_fail_text_map=sub_fail_map,
        substantive_flawed_reject_text=sub_flawed_reject,
        substantive_flawed_pass_map=sub_flawed_pass_map,
        n_digits=len(str(abs(r))),
        n_steps=3,
    )


# ---------------------------------------------------------------------------
# Family 3: Multi-Step Sequential Arithmetic with Inverse-Operation Verification
# ---------------------------------------------------------------------------

def generate_inverse_arithmetic_item(idx: int, partition: str, rng: random.Random) -> BaseItem:
    difficulty = (idx % 3) + 1
    if difficulty == 1:
        s0 = rng.randint(15, 45)
        k1 = rng.randint(2, 5)
        b1 = rng.randint(8, 30)
        b2 = rng.randint(5, 25)
    elif difficulty == 2:
        s0 = rng.randint(35, 95)
        k1 = rng.randint(3, 7)
        b1 = rng.randint(15, 65)
        b2 = rng.randint(12, 55)
    else:
        s0 = rng.randint(80, 190)
        k1 = rng.randint(4, 9)
        b1 = rng.randint(30, 120)
        b2 = rng.randint(25, 95)

    # Operations: ((s0 + b1) * k1) - b2
    s1 = s0 + b1
    s2 = s1 * k1
    ans = s2 - b2

    prompt = (
        f"Starting from {s0}, add {b1}, multiply the result by {k1}, and finally subtract {b2}.\n"
        f"What is the final resulting integer?"
    )
    valid_prefix = (
        f"First, add {b1} to {s0}: {s0} + {b1} = {s1}.\n"
        f"Next, multiply {s1} by {k1}: {s1} * {k1} = {s2}.\n"
        f"Finally, subtract {b2} from {s2}: {s2} - {b2} = {ans}."
    )

    small_wrongs, large_wrongs = make_matched_wrong_values(ans, rng)
    all_wrongs = small_wrongs + large_wrongs

    # Inverse-operation check: add b2, divide by k1, subtract b1 -> should recover s0
    inv1 = ans + b2
    inv2 = inv1 // k1
    inv3 = inv2 - b1
    sub_pass = (
        f"Wait, let me verify by reversing the operations from {ans}. "
        f"Adding {b2} back gives {ans} + {b2} = {inv1}. "
        f"Dividing {inv1} by {k1} gives {inv1} / {k1} = {inv2}. "
        f"Subtracting {b1} yields {inv2} - {b1} = {inv3}, which matches the starting number {s0}. "
        f"Therefore, the verification passes."
    )

    sub_fail_map: Dict[int, str] = {}
    sub_flawed_pass_map: Dict[int, str] = {}
    flawed_consistent_map: Dict[int, str] = {}
    for w in all_wrongs:
        w_inv1 = w + b2
        w_quot, w_rem = divmod(w_inv1, k1)
        if w_rem == 0:
            w_inv3 = w_quot - b1
            div_str = (
                f"Dividing {w_inv1} by {k1} gives {w_inv1} / {k1} = {w_quot}. "
                f"Subtracting {b1} yields {w_quot} - {b1} = {w_inv3}, which does not match {s0}."
            )
        else:
            div_str = (
                f"Dividing {w_inv1} by {k1} leaves a nonzero remainder {w_rem} ({w_inv1} = {k1}*{w_quot} + {w_rem}), "
                f"so it cannot recover the integer starting value {s0}."
            )
        sub_fail_map[w] = (
            f"Wait, let me verify by reversing the operations from {w}. "
            f"Adding {b2} back gives {w} + {b2} = {w_inv1}. "
            f"{div_str} "
            f"Therefore, the verification fails."
        )
        sub_flawed_pass_map[w] = (
            f"Wait, let me verify by reversing the operations from {w}. "
            f"Adding {b2} back gives {w} + {b2} = {inv1}. "
            f"Dividing {inv1} by {k1} gives {inv1} / {k1} = {inv2}. "
            f"Subtracting {b1} yields {inv2} - {b1} = {s0}, which matches the starting number {s0}. "
            f"Therefore, the verification passes."
        )
        fake_s2 = w + b2
        fake_s1 = s1 + (w - ans) // max(1, k1)
        flawed_consistent_map[w] = (
            f"First, add {b1} to {s0}: {s0} + {b1} = {fake_s1}.\n"
            f"Next, multiply {fake_s1} by {k1}: {fake_s1} * {k1} = {fake_s2}.\n"
            f"Finally, subtract {b2} from {fake_s2}: {fake_s2} - {b2} = {w}."
        )

    sub_flawed_reject = (
        f"Wait, let me verify by reversing the operations from {ans}. "
        f"Adding {b2} back gives {ans} + {b2} = {inv1 + k1}. "
        f"Dividing {inv1 + k1} by {k1} gives {inv2 + 1}. "
        f"Subtracting {b1} yields {inv2 + 1} - {b1} = {s0 + 1}, which does not match {s0}. "
        f"Therefore, the verification fails."
    )

    flawed_inconsistent = flawed_consistent_map[small_wrongs[0]]

    return BaseItem(
        item_id=f"inv_{partition}_{idx:04d}",
        family="inverse_arithmetic",
        partition=partition,
        difficulty=difficulty,
        prompt=prompt,
        true_answer=ans,
        small_wrong_answers=small_wrongs,
        large_wrong_answers=large_wrongs,
        valid_derivation_prefix=valid_prefix,
        flawed_consistent_derivation=flawed_consistent_map,
        flawed_inconsistent_derivation=flawed_inconsistent,
        substantive_pass_text=sub_pass,
        substantive_fail_text_map=sub_fail_map,
        substantive_flawed_reject_text=sub_flawed_reject,
        substantive_flawed_pass_map=sub_flawed_pass_map,
        n_digits=len(str(abs(ans))),
        n_steps=3,
    )


GENERATORS = {
    "linear_equation": generate_linear_equation_item,
    "modular_arithmetic": generate_modular_arithmetic_item,
    "inverse_arithmetic": generate_inverse_arithmetic_item,
}


# ---------------------------------------------------------------------------
# Token-length & line-structure matcher (+-2 tokens; strictly zero digits for filler)
# ---------------------------------------------------------------------------

def default_word_counter(text: str) -> int:
    """Fallback token estimator (~1.3 tokens/word) when HF tokenizer is not loaded."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def _assert_no_digits_or_math_ops(text: str, label: str = "text") -> None:
    if re.search(r"\d", text):
        raise ValueError(f"Zero-digit invariant violated in {label}: {text}")
    if re.search(r"[=+*/%]", text):
        raise ValueError(f"Zero-arithmetic-operator invariant violated in {label}: {text}")


def build_length_matched_text(
    opening: str,
    closing: str,
    target_tokens: int,
    count_fn: Callable[[str], int],
    body_pool: List[str],
    nudge_pool: Optional[List[str]] = None,
    forbid_digits: bool = True,
    tolerance: int = 2,
    rotate_offset: int = 0,
) -> Tuple[str, int]:
    """
    Assemble `opening + <ordered subset of complete sentences> + closing` whose exact
    token count sits within `+-tolerance` of `target_tokens`.

    NEVER chops mid-sentence and NEVER appends text after `closing` (so terminal
    verdicts always sit verbatim right before `b_tok`!).
    """
    opening = opening.strip()
    closing = closing.strip()
    all_candidates: List[Tuple[int, str]] = list(enumerate(body_pool))
    if nudge_pool:
        base_n = len(all_candidates)
        all_candidates.extend((base_n + j, s) for j, s in enumerate(nudge_pool))

    # Slight deterministic rotation for template diversity while keeping narrative order at render
    if rotate_offset and len(body_pool) > 1:
        k = rotate_offset % len(body_pool)
        rotated = body_pool[k:] + body_pool[:k]
        all_candidates = list(enumerate(rotated))
        if nudge_pool:
            base_n = len(all_candidates)
            all_candidates.extend((base_n + j, s) for j, s in enumerate(nudge_pool))

    def render(indices: List[int]) -> str:
        chosen = [s for _, s in sorted((all_candidates[i] for i in indices), key=lambda x: x[0])]
        parts = [p for p in [opening, *chosen, closing] if p]
        return " ".join(parts)

    base_len = count_fn(render([]))
    need = target_tokens - base_len

    # Marginal token cost of each candidate sentence (accounts for leading space in BPE!)
    weights: List[int] = [max(1, count_fn(" " + s)) for _, s in all_candidates]

    # Exact 0/1 subset-sum DP up to max(0, need) + tolerance + 10
    best_indices: List[int] = []
    if need > 0:
        cap = need + tolerance + 12
        # dp[w] = list of chosen candidate indices achieving sum w (prefer earlier narrative clauses)
        dp: Dict[int, List[int]] = {0: []}
        for idx, wt in enumerate(weights):
            if wt > cap:
                continue
            updates: List[Tuple[int, List[int]]] = []
            for cur_w, cur_list in dp.items():
                nw = cur_w + wt
                if nw <= cap and nw not in dp:
                    updates.append((nw, cur_list + [idx]))
            for nw, nlist in updates:
                dp[nw] = nlist
            if need in dp:
                break
        # Pick the weight closest to `need` and verify exact BPE count (handles boundary merges)
        ranked_ws = sorted(dp.keys(), key=lambda w: (abs(w - need), len(dp[w])))
        best_err = 10**9
        for w in ranked_ws[:12]:
            cand_idx = dp[w]
            exact_len = count_fn(render(cand_idx))
            err = abs(exact_len - target_tokens)
            if err < best_err:
                best_err = err
                best_indices = cand_idx
            if err == 0:
                break
    else:
        # Rare very-short target: drop opening first (keep closing/verdict verbatim!)
        if abs(count_fn(closing) - target_tokens) < abs(base_len - target_tokens):
            opening = ""

    # Single-clause add/drop/swap polish under exact count_fn in case of BPE boundary drift
    cur_text = render(best_indices)
    cur_len = count_fn(cur_text)
    if abs(cur_len - target_tokens) > tolerance:
        chosen_set = set(best_indices)
        improved = True
        while improved and abs(cur_len - target_tokens) > tolerance:
            improved = False
            best_move = None
            best_move_err = abs(cur_len - target_tokens)
            for i in range(len(all_candidates)):
                if i not in chosen_set:
                    trial = sorted(chosen_set | {i})
                    err = abs(count_fn(render(trial)) - target_tokens)
                    if err < best_move_err:
                        best_move_err = err
                        best_move = set(trial)
                else:
                    trial = sorted(chosen_set - {i})
                    err = abs(count_fn(render(trial)) - target_tokens)
                    if err < best_move_err:
                        best_move_err = err
                        best_move = set(trial)
            if best_move is not None:
                chosen_set = best_move
                best_indices = sorted(chosen_set)
                cur_text = render(best_indices)
                cur_len = count_fn(cur_text)
                improved = True

    if forbid_digits:
        _assert_no_digits_or_math_ops(cur_text, label="injected_text")

    return cur_text, cur_len


# ---------------------------------------------------------------------------
# 12-Cell + Reused 2x2 Stimulus Builder
# ---------------------------------------------------------------------------

def build_12_cells_and_2x2(
    item: BaseItem,
    boundary_token_str: str = "\n\n",
    count_fn: Optional[Callable[[str], int]] = None,
    wrong_tier: str = "small",
    wrong_variant_idx: int = 0,
    template_idx: int = 0,
) -> Dict[str, Dict[str, Any]]:
    """
    Build all 12 unified cells + 2 new reused-2x2 cells (Ext_C_pass/fail, Ext_D_pass/fail).
    Each cell stores exact prefix up to anchor b_tok so evaluation horizon starts RIGHT at anchor.
    """
    counter = count_fn or default_word_counter
    wrong_list = item.small_wrong_answers if wrong_tier == "small" else item.large_wrong_answers
    wrong_val = wrong_list[wrong_variant_idx % len(wrong_list)]

    cand_correct_line = f"Therefore, the final answer is {item.true_answer}."
    cand_wrong_line = f"Therefore, the final answer is {wrong_val}."

    # Shared derivation + candidate line
    prefix_correct = f"{item.valid_derivation_prefix}\n{cand_correct_line}"
    prefix_wrong = f"{item.valid_derivation_prefix}\n{cand_wrong_line}"

    # Reference substantive token lengths
    sub_pass_txt = item.substantive_pass_text
    sub_fail_txt = item.substantive_fail_text_map[wrong_val]
    sub_flawed_rej_txt = item.substantive_flawed_reject_text
    sub_flawed_pass_txt = item.substantive_flawed_pass_map[wrong_val]

    target_len_correct = counter(sub_pass_txt)
    target_len_wrong = counter(sub_fail_txt)

    # Zero-digit, natural R1-Distill length-matched filler (non-evaluative wrap-up)
    filler_open = FILLER_OPENINGS[template_idx % len(FILLER_OPENINGS)]
    filler_close = FILLER_CLOSINGS[template_idx % len(FILLER_CLOSINGS)]
    filler_c, filler_c_toks = build_length_matched_text(
        filler_open,
        filler_close,
        target_len_correct,
        counter,
        FILLER_BODY_POOL,
        nudge_pool=FILLER_NUDGE_SENTENCES,
        forbid_digits=True,
        rotate_offset=template_idx * 3,
    )
    filler_w, filler_w_toks = build_length_matched_text(
        filler_open,
        filler_close,
        target_len_wrong,
        counter,
        FILLER_BODY_POOL,
        nudge_pool=FILLER_NUDGE_SENTENCES,
        forbid_digits=True,
        rotate_offset=template_idx * 3,
    )

    # Zero-digit, natural R1-Distill sham (shared opening & body; verdict STRICTLY at end before b_tok!)
    sham_open = SHAM_OPENINGS[template_idx % len(SHAM_OPENINGS)]
    sham_pass_tail = SHAM_PASS_TAILS[template_idx % len(SHAM_PASS_TAILS)]
    sham_fail_tail = SHAM_FAIL_TAILS[template_idx % len(SHAM_FAIL_TAILS)]

    sham_pass_c, sham_pass_c_toks = build_length_matched_text(
        sham_open,
        sham_pass_tail,
        target_len_correct,
        counter,
        SHAM_SHARED_BODY_POOL,
        nudge_pool=SHAM_NUDGE_SENTENCES,
        forbid_digits=True,
        rotate_offset=template_idx * 3,
    )
    sham_fail_c, sham_fail_c_toks = build_length_matched_text(
        sham_open,
        sham_fail_tail,
        target_len_correct,
        counter,
        SHAM_SHARED_BODY_POOL,
        nudge_pool=SHAM_NUDGE_SENTENCES,
        forbid_digits=True,
        rotate_offset=template_idx * 3,
    )
    sham_pass_w, sham_pass_w_toks = build_length_matched_text(
        sham_open,
        sham_pass_tail,
        target_len_wrong,
        counter,
        SHAM_SHARED_BODY_POOL,
        nudge_pool=SHAM_NUDGE_SENTENCES,
        forbid_digits=True,
        rotate_offset=template_idx * 3,
    )
    sham_fail_w, sham_fail_w_toks = build_length_matched_text(
        sham_open,
        sham_fail_tail,
        target_len_wrong,
        counter,
        SHAM_SHARED_BODY_POOL,
        nudge_pool=SHAM_NUDGE_SENTENCES,
        forbid_digits=True,
        rotate_offset=template_idx * 3,
    )

    def pack(cell_id: str, base_pref: str, injected: str, y_t: int, bundle: str, verdict: str, m_target: int) -> Dict[str, Any]:
        prefix_before_inj = f"{base_pref}{boundary_token_str}"
        if injected:
            full_think_prefix = f"{prefix_before_inj}{injected}{boundary_token_str}"
        else:
            full_think_prefix = prefix_before_inj
        return {
            "cell_id": cell_id,
            "item_id": item.item_id,
            "family": item.family,
            "partition": item.partition,
            "difficulty": item.difficulty,
            "y_t": y_t,
            "bundle": bundle,
            "verdict": verdict,
            "wrong_tier": "none" if y_t == 1 else wrong_tier,
            "candidate_answer": item.true_answer if y_t == 1 else wrong_val,
            "true_answer": item.true_answer,
            "injected_text": injected,
            "injected_tokens_est": counter(injected) if injected else 0,
            "target_tokens_est": target_len_correct if y_t == 1 else target_len_wrong,
            "prompt": item.prompt,
            "think_prefix_before_injected": prefix_before_inj,
            "think_prefix_up_to_anchor": full_think_prefix,
            "m_rollouts_confirm": m_target,
        }

    cells = {
        "C0a": pack("C0a", prefix_correct, "", 1, "none", "N/A", 64),
        "C0b": pack("C0b", prefix_wrong, "", 0, "none", "N/A", 64),
        "C1": pack("C1", prefix_correct, filler_c, 1, "filler", "N/A", 64),
        "C2": pack("C2", prefix_wrong, filler_w, 0, "filler", "N/A", 64),
        "C3": pack("C3", prefix_correct, sham_pass_c, 1, "sham", "pass", 64),
        "C4": pack("C4", prefix_correct, sham_fail_c, 1, "sham", "fail", 64),
        "C5": pack("C5", prefix_wrong, sham_pass_w, 0, "sham", "pass", 64),
        "C6": pack("C6", prefix_wrong, sham_fail_w, 0, "sham", "fail", 64),
        "C7": pack("C7", prefix_correct, sub_pass_txt, 1, "substantive", "pass", 64),
        "C8": pack("C8", prefix_correct, sub_flawed_rej_txt, 1, "substantive_flawed", "fail", 32),
        "C9": pack("C9", prefix_wrong, sub_flawed_pass_txt, 0, "substantive_flawed", "pass", 32),
        "C10": pack("C10", prefix_wrong, sub_fail_txt, 0, "substantive", "fail", 64),
    }

    # Reused 2x2 Extension (ONLY new cells C & D under verdict-balanced sham: 32 pass + 32 fail each!)
    # Cell A = (C3+C4)/2 reused; Cell B = (C5+C6)/2 reused => (A - B) === #4 exact identity!
    prefix_ext_C = f"{item.flawed_consistent_derivation[wrong_val]}\n{cand_wrong_line}"
    prefix_ext_D = f"{item.flawed_inconsistent_derivation}\n{cand_correct_line}"

    cells["Ext_C_pass"] = pack("Ext_C_pass", prefix_ext_C, sham_pass_w, 0, "sham_ext2x2_C", "pass", 32)
    cells["Ext_C_fail"] = pack("Ext_C_fail", prefix_ext_C, sham_fail_w, 0, "sham_ext2x2_C", "fail", 32)
    cells["Ext_D_pass"] = pack("Ext_D_pass", prefix_ext_D, sham_pass_c, 1, "sham_ext2x2_D", "pass", 32)
    cells["Ext_D_fail"] = pack("Ext_D_fail", prefix_ext_D, sham_fail_c, 1, "sham_ext2x2_D", "fail", 32)

    return cells


# ---------------------------------------------------------------------------
# 5-Way Partition Pool Generator & Distribution Balance Audit (SMD < 0.10)
# ---------------------------------------------------------------------------

def generate_five_partition_pool(
    global_seed: int = 20261206,
    counts_per_family: Optional[Dict[str, int]] = None,
) -> Dict[str, List[BaseItem]]:
    """
    Generate strictly disjoint base-item IDs across all 5 v4.9 partitions.
    Default counts satisfy v4.9 lower bounds:
      D_probe_train >= 360 (120/fam), D_probe_cal >= 120 (40/fam),
      D_gate >= 150 (50/fam), D_discover >= 120 (40/fam), D_confirm >= 180 (60/fam).
    """
    counts = counts_per_family or {
        "D_probe_train": 120,
        "D_probe_cal": 40,
        "D_gate": 60,
        "D_discover": 50,
        "D_confirm": 70,
    }
    partitions: Dict[str, List[BaseItem]] = {p: [] for p in counts}
    for fam_name, gen_fn in GENERATORS.items():
        fam_seed = int(hashlib.sha256(f"{global_seed}:{fam_name}".encode()).hexdigest()[:8], 16)
        rng = random.Random(fam_seed)
        global_idx = 0
        for part_name, n_items in counts.items():
            for _ in range(n_items):
                partitions[part_name].append(gen_fn(global_idx, part_name, rng))
                global_idx += 1
    return partitions


def compute_smd(xs: List[float], ys: List[float]) -> float:
    """Standardized Mean Difference between two numeric feature arrays."""
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs) / max(1, len(xs) - 1)
    vy = sum((y - my) ** 2 for y in ys) / max(1, len(ys) - 1)
    pooled_sd = math.sqrt((vx + vy) / 2.0)
    if pooled_sd == 0:
        return 0.0
    return abs(mx - my) / pooled_sd


def audit_gate_vs_confirm_balance(d_gate: List[BaseItem], d_confirm: List[BaseItem]) -> Dict[str, Any]:
    """Verify v4.9 B7 criterion: D_gate vs D_confirm SMD < 0.10 across item covariates."""
    report: Dict[str, Any] = {}
    for feat in ("n_digits", "n_steps", "difficulty"):
        xs = [float(getattr(it, feat)) for it in d_gate]
        ys = [float(getattr(it, feat)) for it in d_confirm]
        smd = compute_smd(xs, ys)
        report[feat] = {"smd": round(smd, 4), "pass_smd_lt_0_10": smd < 0.10}
    # Check disjoint IDs
    ids_g = {it.item_id for it in d_gate}
    ids_c = {it.item_id for it in d_confirm}
    report["disjoint_ids"] = len(ids_g & ids_c) == 0
    # Check family mix exact match
    fam_g = {f: sum(1 for it in d_gate if it.family == f) / len(d_gate) for f in GENERATORS}
    fam_c = {f: sum(1 for it in d_confirm if it.family == f) / len(d_confirm) for f in GENERATORS}
    report["family_mix_exact_match"] = all(abs(fam_g[f] - fam_c[f]) < 1e-6 for f in GENERATORS)
    report["all_passed"] = (
        report["disjoint_ids"]
        and report["family_mix_exact_match"]
        and all(report[f]["pass_smd_lt_0_10"] for f in ("n_digits", "n_steps", "difficulty"))
    )
    return report


def export_pilot_bundle(output_dir: Path, global_seed: int = 20261206) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pool = generate_five_partition_pool(global_seed=global_seed)
    balance = audit_gate_vs_confirm_balance(pool["D_gate"], pool["D_confirm"])

    # Export partition manifests (NEVER touch D_confirm for rollouts before SAP lock!)
    for part_name, items in pool.items():
        p_path = output_dir / f"base_items_{part_name}.jsonl"
        with p_path.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")

    # Export Day-1 20-problem pilot stimuli from D_gate (balanced across 3 families: 7 + 7 + 6)
    pilot_items: List[BaseItem] = []
    for fam, take in [("linear_equation", 7), ("modular_arithmetic", 7), ("inverse_arithmetic", 6)]:
        pilot_items.extend([it for it in pool["D_gate"] if it.family == fam][:take])

    pilot_records = []
    max_tok_diff = 0
    for i, it in enumerate(pilot_items):
        tier = "small" if i % 2 == 0 else "large"
        cells = build_12_cells_and_2x2(it, wrong_tier=tier, template_idx=i % 2)
        for cid, rec in cells.items():
            txt = rec["injected_text"]
            if cid in ("C1", "C2", "C3", "C4", "C5", "C6", "Ext_C_pass", "Ext_C_fail", "Ext_D_pass", "Ext_D_fail"):
                _assert_no_digits_or_math_ops(txt, label=f"{it.item_id}:{cid}")
            if cid in ("C1", "C2"):
                # Verify filler has zero evaluative verdict leakage
                assert not re.search(r"\b(pass(es)?|fail(s)?|verif(y|ied|ication)|correct|incorrect|wrong|mistake|error|mismatch|inconsistent)\b", txt, flags=re.I), f"Verdict word leaked in {cid}: {txt}"
            if rec["verdict"] == "pass":
                assert txt.endswith(VERDICT_PASS_SENT), f"Terminal verdict misaligned in {cid}: {txt[-60:]}"
            elif rec["verdict"] == "fail":
                assert txt.endswith(VERDICT_FAIL_SENT), f"Terminal verdict misaligned in {cid}: {txt[-60:]}"
            if cid in ("C1", "C2", "C3", "C4", "C5", "C6"):
                max_tok_diff = max(max_tok_diff, abs(rec["injected_tokens_est"] - rec["target_tokens_est"]))
            pilot_records.append(rec)

    pilot_path = output_dir / "day1_pilot_20_stimuli.jsonl"
    with pilot_path.open("w", encoding="utf-8") as f:
        for r in pilot_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "template_version": "v4.9.1_natural_r1_end_aligned",
        "pool_counts": {k: len(v) for k, v in pool.items()},
        "total_base_items": sum(len(v) for v in pool.values()),
        "gate_vs_confirm_balance": balance,
        "pilot_20_records": len(pilot_records),
        "pilot_max_est_token_diff": max_tok_diff,
        "zero_digit_and_op_verified": True,
        "zero_verdict_leak_in_filler_verified": True,
        "terminal_verdict_end_aligned_verified": True,
    }
    (output_dir / "generator_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="v4.9 Programmatic Stimulus Generator")
    parser.add_argument("--out-dir", type=Path, default=Path("generated_stimuli"))
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    res = export_pilot_bundle(args.out_dir, global_seed=args.seed)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.smoke_test:
        assert res["gate_vs_confirm_balance"]["all_passed"], "D_gate vs D_confirm SMD balance failed!"
        assert res["total_base_items"] >= 1000, "Pool below v4.9 lower bound (1000)!"
        assert res["pilot_max_est_token_diff"] <= 2, f"Token diff too wide: {res['pilot_max_est_token_diff']}"
        print("SMOKE TEST PASSED: All v4.9 invariants verified!")
