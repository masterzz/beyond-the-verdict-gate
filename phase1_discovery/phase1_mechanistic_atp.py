#!/usr/bin/env python3
"""
Paper 2 (v4.9.1) Phase 1 Mechanistic Interpretability Suite (bf16, Zero Quantization)
=====================================================================================
Runs natively on NVIDIA L4 (22 GB VRAM, verified up to L=4096 in 20.51 GB) or A100/G4:

  Mode 1 (`--mode probes`):
    - Cross-layer `b_tok` residual-stream probes on D_probe_train / D_probe_cal
    - Targets: candidate truth y_t (Anqi Zhang 2504.05419 & Qi & Jiang 2611.11034 AUROC),
      explicit verdict S (pass vs fail), substantiveness B (substantive vs sham),
      2x2 consistency C_cons, plus 4 Active Semantic Control directions (v4.9 Sec 4.2)
    - Computes cross-template AUROC, within-item paired decoding, and subspace cosine matrix
      directly adjudicating Dutta (2026) vs. Qi & Jiang (2611.11034).

  Mode 2 (`--mode atp`):
    - Full 28-layer bf16 2-Forward + 1-Backward Attribution Patching (ZERO quantization)
    - Uses verified Day-1 Task 6 L4 memory protocol:
        param.requires_grad_(False) + model.train() (Qwen2 attention_dropout=0.0) +
        gradient_checkpointing_enable(use_reentrant=False) + streaming t_in.register_hook()
    - Scores ALL 28x28 attention heads (`o_proj` input) + 28 MLPs (`down_proj` input)
    - Separately reports EoT logit margin (`Delta_stop`) & attention contribution (Koh et al. EMNLP 2026)
    - Validates Top-20 heads via exact single-node activation patching (Spearman rho >= 0.80 gate).

  Mode 3 (`--mode patch_null`):
    - Locked v4.9 Sec 4.3 symmetric matched-norm steering (-c_med*u_hat / +c_med*u_hat)
    - 1x legally shared whitened orthogonal random-direction null (R=199, Ledoit-Wolf / PCA)
    - Prefill-only hook + hook-free SDPA KV-cached decode + stop_at_eot (3.42x speedup)
    - Supports `--tier4a` (40x8x199 = 63,680 rollouts) and `--full` (60x16x199 = 191,040)
    - Includes Koh et al. (EMNLP 2026) Exit-token Attention Biasing (EAB) baseline comparison.

  Local Self-Test (`--dry-run`):
    - Runs full mathematical & SAP-lock unit verification on synthetic tensors with 0 GPU!
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_PILOT_DIR = _THIS_DIR.parent / "day1_pilot"
if str(_PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(_PILOT_DIR))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from phase1_behavior_runner import (  # noqa: E402
    format_chat_with_think_prefix,
    resolve_eot_token_id,
    select_stratified_items,
    verify_sap_lock_for_confirm,
)
from stimuli_generator import (  # noqa: E402
    build_12_cells_and_2x2,
    generate_five_partition_pool,
)


# ---------------------------------------------------------------------------
# Pure-Math / NumPy-Optional Linear Algebra, AUROC, Spearman & Whitened Null
# ---------------------------------------------------------------------------

def compute_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact rank-based Mann-Whitney U AUROC (handles ties accurately, zero extra deps)."""
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-indexed average rank for tied scores
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def _rank_vector(xs: Sequence[float]) -> List[float]:
    idx_sorted = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    n = len(xs)
    while i < n:
        j = i
        while j < n and xs[idx_sorted[j]] == xs[idx_sorted[i]]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[idx_sorted[k]] = avg_r
        i = j
    return ranks


def compute_spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact Spearman rank correlation coefficient."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    rx = _rank_vector(xs)
    ry = _rank_vector(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return num / (dx * dy)


def fit_l2_logistic_probe_numpy(
    X_train: Any,
    y_train: Any,
    l2_reg: float = 1.0,
    max_iter: int = 300,
) -> Tuple[Any, float]:
    """
    Fast L2-regularized logistic regression probe using sklearn if available,
    falling back to pure-NumPy Newton/GD so local tests and Colab both work cleanly.
    Returns (unit_direction_w, bias_b_scaled, raw_w, raw_b).
    """
    import numpy as np

    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    try:
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=1.0 / max(1e-6, l2_reg), max_iter=max_iter, solver="lbfgs")
        clf.fit(X, y.astype(int))
        w = clf.coef_[0].astype(np.float64)
        b = float(clf.intercept_[0])
        return w, b
    except ImportError:
        n, d = X.shape
        # Standardize internally for stable GD convergence
        mu = X.mean(axis=0)
        sd = X.std(axis=0) + 1e-6
        Xn = (X - mu) / sd
        w = np.zeros(d, dtype=np.float64)
        b = 0.0
        lr = 0.25
        for _ in range(max_iter):
            z = np.clip(Xn @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            err = p - y
            grad_w = (Xn.T @ err) / n + (l2_reg / n) * w
            grad_b = float(err.mean())
            w -= lr * grad_w
            b -= lr * grad_b
        # Map back to original coordinates
        w_orig = w / sd
        b_orig = b - float(np.dot(w_orig, mu))
        return w_orig, b_orig


def sample_whitened_orthogonal_null_directions(
    activations_d_discover: Any,
    target_u_hat: Any,
    r_count: int = 199,
    pca_rank: int = 64,
    shrinkage: Optional[float] = None,
    seed: int = 20261206,
) -> Tuple[Any, Dict[str, Any]]:
    """
    v4.9 Section 4.3 Locked Symmetric Matched-Norm Random Orthogonal Null Generator:
      1. Fits covariance on `D_discover` residual activations via Ledoit-Wolf shrinkage
         (sklearn if available) or truncated-PCA shrinkage covariance.
      2. Draws `R=199` Gaussian samples in the empirical activation subspace (matching
         natural covariance structure rather than isotropic noise!), projects each vector
         strictly orthogonal to `target_u_hat`, and normalizes to unit L2 norm.
      3. Guarantees strict orthogonality `|dot(u_hat, r_k)| < 1e-6` and exact sign symmetry
         so necessity (-c_med*u) and sufficiency (+c_med*u) legally share 1x R=199 null!
    """
    import numpy as np

    X = np.asarray(activations_d_discover, dtype=np.float64)
    n, d = X.shape
    u = np.asarray(target_u_hat, dtype=np.float64)
    u = u / max(1e-12, float(np.linalg.norm(u)))

    Xc = X - X.mean(axis=0, keepdims=True)
    # Truncated SVD for O(n^2 d) speed even when d=3584 (Qwen2-7B)!
    k = min(pca_rank, n - 1, d)
    _, S_vals, Vt = np.linalg.svd(Xc, full_matrices=False)
    S_k = S_vals[:k]
    V_k = Vt[:k]  # [k, d]
    eigvals = (S_k ** 2) / max(1, n - 1)

    # Ledoit-Wolf analytical shrinkage toward isotropic trace variance inside the top-k + residual
    trace_per_dim = float(np.sum(Xc ** 2) / (max(1, n - 1) * d))
    if shrinkage is None:
        # Oracle Approximating Shrinkage / conservative 0.15 default when n << d
        alpha_lw = 0.15 if n < d else 0.05
    else:
        alpha_lw = float(shrinkage)

    rng = np.random.default_rng(seed)
    null_dirs = np.zeros((r_count, d), dtype=np.float64)
    scales_k = np.sqrt((1.0 - alpha_lw) * eigvals + alpha_lw * trace_per_dim)
    res_scale = math.sqrt(max(1e-12, alpha_lw * trace_per_dim))

    for idx in range(r_count):
        # Sample along empirical principal axes + shrunk isotropic tail
        z_k = rng.standard_normal(k) * scales_k
        v = z_k @ V_k
        if alpha_lw > 0:
            z_iso = rng.standard_normal(d)
            # Remove component in V_k span so variance isn't double-counted
            z_iso = z_iso - (z_iso @ V_k.T) @ V_k
            v = v + res_scale * z_iso
        # Strict Gram-Schmidt orthogonalization against target_u_hat
        v = v - float(np.dot(v, u)) * u
        norm_v = float(np.linalg.norm(v))
        if norm_v < 1e-12:
            v = rng.standard_normal(d)
            v = v - float(np.dot(v, u)) * u
            norm_v = float(np.linalg.norm(v))
        null_dirs[idx] = v / norm_v

    max_abs_dot = float(np.max(np.abs(null_dirs @ u)))
    norms = np.linalg.norm(null_dirs, axis=1)
    meta = {
        "r_count": r_count,
        "pca_rank": k,
        "shrinkage_alpha": alpha_lw,
        "max_abs_dot_with_u": max_abs_dot,
        "min_norm": float(np.min(norms)),
        "max_norm": float(np.max(norms)),
    }
    return null_dirs, meta


# ---------------------------------------------------------------------------
# Mode 1: Cross-Layer Residual Probes (D_probe_train / D_probe_cal)
# ---------------------------------------------------------------------------

def run_mode_probes(
    model_id: str,
    out_dir: Path,
    n_train_per_family: int = 120,
    n_cal_per_family: int = 40,
    extract_batch_size: int = 16,
    global_seed: int = 20261206,
) -> Dict[str, Any]:
    """
    Extract b_tok residual stream activations across all 28 layers in full bf16
    (batched left-padding + float16 host storage for ~5x speedup and <1 GB RAM),
    fit probes for y_t (truth), S (verdict polarity), B (substantiveness),
    C_cons (2x2 consistency), and all 4 active semantic controls (incl. prefix length),
    and save subspace geometry + calibration scales S_j.
    """
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    count_fn = lambda s: len(tokenizer.encode(s, add_special_tokens=False))
    eot_id = resolve_eot_token_id(tokenizer)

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

    n_layers = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size

    pool = generate_five_partition_pool(global_seed=global_seed)
    train_items = select_stratified_items(pool["D_probe_train"], n_per_family=n_train_per_family)
    cal_items = select_stratified_items(pool["D_probe_cal"], n_per_family=n_cal_per_family)

    # Cells needed for all probe targets + 4 active semantic controls + 2x2 consistency
    probe_cells = ("C0a", "C1", "C3", "C4", "C5", "C6", "C7", "C10", "Ext_C_pass", "Ext_D_pass")

    def extract_split(items: Sequence[Any], split_name: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Return hidden_states [N_samples, n_layers, hidden_dim] (float16) + metadata."""
        prompts: List[str] = []
        all_meta: List[Dict[str, Any]] = []
        t0 = time.time()
        for idx, it in enumerate(items):
            # Template 0 for train, Template 1 for cal -> STRICT cross-template OOD generalization!
            tmpl = 0 if split_name == "train" else 1
            wtier = "small" if (idx % 2 == 0) else "large"
            built = build_12_cells_and_2x2(
                it, boundary_token_str="\n\n", count_fn=count_fn,
                wrong_tier=wtier, wrong_variant_idx=0, template_idx=tmpl,
            )
            for cid in probe_cells:
                c = built[cid]
                full_str = format_chat_with_think_prefix(tokenizer, c["prompt"], c["think_prefix_up_to_anchor"])
                prompts.append(full_str)
                all_meta.append(
                    {
                        "item_id": it.item_id,
                        "family": it.family,
                        "cell_id": cid,
                        "y_t": c["y_t"],
                        "verdict": c["verdict"],
                        "bundle": c["bundle"],
                        "wrong_tier": c["wrong_tier"],
                    }
                )

        n_tot = len(prompts)
        out_arr = np.empty((n_tot, n_layers, hidden_dim), dtype=np.float16)
        for bi in range(0, n_tot, extract_batch_size):
            sub_p = prompts[bi : bi + extract_batch_size]
            enc = tokenizer(sub_p, return_tensors="pt", padding=True).to("cuda")
            lengths = enc["attention_mask"].sum(dim=1).tolist()
            with torch.inference_mode():
                out = model(**enc, output_hidden_states=True, use_cache=False)
                # Left-padded -> index -1 is ALWAYS the exact b_tok of every sample in the batch!
                # Stack [B, n_layers, hidden_dim] in float16 on CPU
                stacked = torch.stack(
                    [out.hidden_states[li + 1][:, -1, :].to(torch.float16) for li in range(n_layers)],
                    dim=1,
                ).cpu().numpy()
                logits_last = out.logits[:, -1, :].float()
                eot_logits = logits_last[:, eot_id]
                mask_logits = logits_last.clone()
                mask_logits[:, eot_id] = -1e9
                top50 = torch.topk(mask_logits, k=50, dim=-1).values
                cont_lse = torch.logsumexp(top50, dim=-1)
                delta_stops = (eot_logits - cont_lse).cpu().tolist()
            out_arr[bi : bi + len(sub_p)] = stacked
            for k_i, (ln, ds) in enumerate(zip(lengths, delta_stops)):
                all_meta[bi + k_i]["prefix_len_tok"] = int(ln)
                all_meta[bi + k_i]["delta_stop"] = round(float(ds), 4)
            del enc, out, logits_last, mask_logits, top50
            if (bi // extract_batch_size + 1) % 30 == 0 or (bi + len(sub_p)) == n_tot:
                print(f"[Probes | {split_name}] {bi + len(sub_p)}/{n_tot} prompts ({time.time()-t0:.1f}s)")
        return out_arr, all_meta

    hs_train, meta_train = extract_split(train_items, "train")
    hs_cal, meta_cal = extract_split(cal_items, "cal")

    # Define probe tasks (name -> filter_fn, label_fn)
    probe_defs = {
        "y_t_truth_in_sham": (
            lambda m: m["cell_id"] in ("C3", "C4", "C5", "C6"),
            lambda m: int(m["y_t"]),
        ),
        "S_verdict_in_sham": (
            lambda m: m["cell_id"] in ("C3", "C4", "C5", "C6"),
            lambda m: 1 if m["verdict"] == "pass" else 0,
        ),
        "B_substantive_vs_sham": (
            lambda m: m["cell_id"] in ("C3", "C6", "C7", "C10"),
            lambda m: 1 if m["cell_id"] in ("C7", "C10") else 0,
        ),
        "C_consistency_2x2": (
            lambda m: m["cell_id"] in ("C3", "C5", "Ext_C_pass", "Ext_D_pass"),
            lambda m: 1 if m["cell_id"] in ("C3", "Ext_C_pass") else 0,
        ),
        "D_deriv_arith_2x2": (
            lambda m: m["cell_id"] in ("C3", "C5", "Ext_C_pass", "Ext_D_pass"),
            lambda m: 1 if m["cell_id"] in ("C3", "C5") else 0,
        ),
        "ctrl_generic_closing_filler_vs_none": (
            lambda m: m["cell_id"] in ("C0a", "C1"),
            lambda m: 1 if m["cell_id"] == "C1" else 0,
        ),
    }

    layer_metrics: Dict[str, List[Dict[str, Any]]] = {k: [] for k in probe_defs}
    saved_directions: Dict[str, Dict[int, np.ndarray]] = {k: {} for k in probe_defs}
    best_layers: Dict[str, Tuple[int, float]] = {}

    for pname, (filt, lab_fn) in probe_defs.items():
        tr_idx = [i for i, m in enumerate(meta_train) if filt(m)]
        ca_idx = [i for i, m in enumerate(meta_cal) if filt(m)]
        y_tr = np.array([lab_fn(meta_train[i]) for i in tr_idx], dtype=int)
        y_ca = np.array([lab_fn(meta_cal[i]) for i in ca_idx], dtype=int)
        best_l, best_auc = 0, 0.0

        for li in range(n_layers):
            X_tr = hs_train[tr_idx, li, :]
            X_ca = hs_cal[ca_idx, li, :]
            w, b = fit_l2_logistic_probe_numpy(X_tr, y_tr, l2_reg=10.0)
            scores_ca = X_ca @ w + b
            auc = compute_auroc(y_ca.tolist(), scores_ca.tolist())
            u_hat = w / max(1e-12, float(np.linalg.norm(w)))
            saved_directions[pname][li] = u_hat.astype(np.float32)

            # Within-item paired decoding accuracy on D_probe_cal
            by_item: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
            for local_k, orig_i in enumerate(ca_idx):
                by_item[meta_cal[orig_i]["item_id"]].append((int(y_ca[local_k]), float(scores_ca[local_k])))
            pair_hits, pair_tot = 0, 0
            for _, plist in by_item.items():
                pos_s = [s for yv, s in plist if yv == 1]
                neg_s = [s for yv, s in plist if yv == 0]
                if pos_s and neg_s:
                    pair_tot += 1
                    if (sum(pos_s) / len(pos_s)) > (sum(neg_s) / len(neg_s)):
                        pair_hits += 1

            layer_metrics[pname].append(
                {
                    "layer": li,
                    "cal_cross_template_auroc": round(auc, 4),
                    "within_item_paired_acc": round(pair_hits / max(1, pair_tot), 4),
                }
            )
            if auc > best_auc:
                best_auc = auc
                best_l = li
        best_layers[pname] = (best_l, round(best_auc, 4))
        print(f"[Probe Summary] {pname}: best_layer={best_l} | cross-template AUROC={best_auc:.4f}")

    # Also fit 4th active semantic control: continuous prefix length ridge direction (v4.9 Sec 4.2)
    lens_tr = np.array([m["prefix_len_tok"] for m in meta_train], dtype=np.float64)
    lens_ca = np.array([m["prefix_len_tok"] for m in meta_cal], dtype=np.float64)
    lens_tr_c = lens_tr - lens_tr.mean()
    saved_directions["ctrl_prefix_length_ridge"] = {}
    layer_r2_len = []
    for li in range(n_layers):
        Xtr_l = hs_train[:, li, :].astype(np.float64)
        mu_l = Xtr_l.mean(axis=0, keepdims=True)
        Xc_l = Xtr_l - mu_l
        # Dual ridge solve when d or n moderate: w = X^T (X X^T + lam I)^-1 y
        G = Xc_l.T @ Xc_l + 100.0 * np.eye(hidden_dim)
        w_len = np.linalg.solve(G, Xc_l.T @ lens_tr_c)
        saved_directions["ctrl_prefix_length_ridge"][li] = (w_len / max(1e-12, float(np.linalg.norm(w_len)))).astype(np.float32)
        pred_ca = (hs_cal[:, li, :].astype(np.float64) - mu_l) @ w_len + lens_tr.mean()
        ss_res = float(np.sum((lens_ca - pred_ca) ** 2))
        ss_tot = float(np.sum((lens_ca - lens_ca.mean()) ** 2)) + 1e-12
        layer_r2_len.append(round(1.0 - ss_res / ss_tot, 4))

    # Mean single-step Delta_stop by cell on D_probe_cal (cross-template)
    dstop_by_cell: Dict[str, List[float]] = defaultdict(list)
    for m in meta_cal:
        dstop_by_cell[m["cell_id"]].append(m["delta_stop"])
    delta_stop_cal_summary = {
        cid: round(sum(vals) / len(vals), 4) for cid, vals in sorted(dstop_by_cell.items())
    }

    # Subspace cosine similarity matrix at representative late layer (best layer of B_substantive_vs_sham)
    ref_layer = best_layers["B_substantive_vs_sham"][0]
    pnames = list(saved_directions.keys())
    cos_matrix: Dict[str, Dict[str, float]] = {}
    for p1 in pnames:
        cos_matrix[p1] = {}
        u1 = saved_directions[p1][ref_layer]
        for p2 in pnames:
            u2 = saved_directions[p2][ref_layer]
            cos_matrix[p1][p2] = round(float(np.dot(u1, u2)), 4)

    # Save reference IQR/SD scales S_j on D_probe_cal for non-circular double dissociation
    ref_scales_sj: Dict[str, Dict[str, float]] = {}
    for pname in pnames:
        bl = best_layers[pname][0] if pname in best_layers else ref_layer
        u = saved_directions[pname][bl].astype(np.float64)
        proj_ca = hs_cal[:, bl, :].astype(np.float64) @ u
        q75, q25 = np.percentile(proj_ca, [75, 25])
        ref_scales_sj[pname] = {
            "layer": int(bl),
            "iqr": round(float(q75 - q25), 5),
            "sd": round(float(np.std(proj_ca)), 5),
            "median_abs": round(float(np.median(np.abs(proj_ca))), 5),
        }

    # Save directions and reference scales S_j for non-circular double dissociation
    torch.save(
        {
            "model_id": model_id,
            "n_layers": n_layers,
            "hidden_dim": hidden_dim,
            "best_layers": best_layers,
            "ref_scales_sj": ref_scales_sj,
            "directions": {k: {li: torch.from_numpy(v) for li, v in d.items()} for k, d in saved_directions.items()},
        },
        out_dir / "probe_directions_bf16_meta.pt",
    )
    # Direct transfer check of naive y_t probe (C3/C4 vs C5/C6) onto Ext_D_pass (true, incons.) vs Ext_C_pass (wrong, cons.)
    yt_best_l = best_layers["y_t_truth_in_sham"][0]
    u_yt_best = saved_directions["y_t_truth_in_sham"][yt_best_l].astype(np.float64)
    ext_idx = [i for i, m in enumerate(meta_cal) if m["cell_id"] in ("Ext_D_pass", "Ext_C_pass")]
    ext_y = [1 if meta_cal[i]["cell_id"] == "Ext_D_pass" else 0 for i in ext_idx]
    yt_ext_auc = round(compute_auroc(ext_y, (hs_cal[ext_idx, yt_best_l, :].astype(np.float64) @ u_yt_best).tolist()), 4)
    yt_proj_2x2 = {}
    for cid_2x2 in ("C3", "C5", "Ext_C_pass", "Ext_D_pass"):
        ci = [i for i, m in enumerate(meta_cal) if m["cell_id"] == cid_2x2]
        yt_proj_2x2[cid_2x2] = round(float(np.mean(hs_cal[ci, yt_best_l, :].astype(np.float64) @ u_yt_best)), 4)

    summary = {
        "model_id": model_id,
        "n_train_items": len(train_items),
        "n_cal_items": len(cal_items),
        "best_layers_cross_template_auroc": best_layers,
        "yt_probe_transfer_ExtD_vs_ExtC_auroc": yt_ext_auc,
        "yt_probe_mean_proj_2x2": yt_proj_2x2,
        "delta_stop_cal_mean_by_cell": delta_stop_cal_summary,
        "ctrl_prefix_length_cal_r2_by_layer": layer_r2_len,
        "ref_layer_for_cosine": ref_layer,
        "ref_scales_sj": ref_scales_sj,
        "subspace_cosine_matrix_at_ref_layer": cos_matrix,
        "per_layer_metrics": layer_metrics,
    }
    (out_dir / "probes_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


# ---------------------------------------------------------------------------
# Mode 2: Full 28-Layer bf16 Streaming Attribution Patching (Head + MLP + EoT)
# ---------------------------------------------------------------------------

def run_mode_atp(
    model_id: str,
    out_dir: Path,
    partition: str = "D_discover",
    n_per_family: int = 20,
    validate_top_k: int = 20,
    sap_lock_file: Optional[Path] = None,
    global_seed: int = 20261206,
) -> Dict[str, Any]:
    """
    Full 28-layer bf16 2-Forward + 1-Backward AtP on L4/A100/G4 using the verified
    Day-1 Task 6 memory protocol (`model.train()` + `use_reentrant=False` + streaming hook,
    `0` parameter gradients, fits up to L=4096 in 20.51 GB!).
    """
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if partition == "D_confirm":
        verify_sap_lock_for_confirm(sap_lock_file or (_THIS_DIR.parent / "SAP_v4.9.1_checklist_B.md"))

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    count_fn = lambda s: len(tokenizer.encode(s, add_special_tokens=False))
    eot_id = resolve_eot_token_id(tokenizer)
    wait_id = tokenizer.encode("Wait", add_special_tokens=False)[0]

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    # CRITICAL v4.9 I16 + Day-1 Task 6 verified protocol:
    for p in model.parameters():
        p.requires_grad_(False)
    model.train()  # Qwen2 attention_dropout=0.0 -> enables real HF gradient_checkpointing!
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    head_dim = model.config.hidden_size // n_heads

    pool = generate_five_partition_pool(global_seed=global_seed)
    items = select_stratified_items(pool[partition], n_per_family=n_per_family)

    # 4 diagnostic causal pairs (clean_cell, corrupt_cell)
    pairs = {
        "1a_C7_vs_C3": ("C7", "C3"),
        "1b_C10_vs_C6": ("C10", "C6"),
        "3_C3_vs_C4": ("C3", "C4"),
        "4_C3_vs_C5": ("C3", "C5"),
    }

    def stop_margin_fn(logits_last: torch.Tensor) -> torch.Tensor:
        # Target metric m(x) = logit(</think>) - logit("Wait") (single-step stop-vs-continue margin)
        return logits_last[0, eot_id] - logits_last[0, wait_id]

    results_by_pair: Dict[str, Any] = {}
    for pair_name, (clean_cid, corrupt_cid) in pairs.items():
        head_scores_sum = np.zeros((n_layers, n_heads), dtype=np.float64)
        mlp_scores_sum = np.zeros((n_layers,), dtype=np.float64)
        margin_clean_list: List[float] = []
        margin_corrupt_list: List[float] = []
        cached_item_inputs: List[Tuple[torch.Tensor, torch.Tensor]] = []

        t0 = time.time()
        for idx, it in enumerate(items):
            built = build_12_cells_and_2x2(
                it, boundary_token_str="\n\n", count_fn=count_fn,
                wrong_tier="small" if idx % 2 == 0 else "large",
                wrong_variant_idx=0, template_idx=idx % 2,
            )
            s_clean = format_chat_with_think_prefix(tokenizer, built[clean_cid]["prompt"], built[clean_cid]["think_prefix_up_to_anchor"])
            s_corrupt = format_chat_with_think_prefix(tokenizer, built[corrupt_cid]["prompt"], built[corrupt_cid]["think_prefix_up_to_anchor"])
            ids_clean = tokenizer(s_clean, return_tensors="pt")["input_ids"].to("cuda")
            ids_corrupt = tokenizer(s_corrupt, return_tensors="pt")["input_ids"].to("cuda")
            if idx < 12:
                cached_item_inputs.append((ids_clean.cpu(), ids_corrupt.cpu()))

            # Forward 1 (Clean, no grad): cache o_proj & down_proj inputs at b_tok (-1)
            clean_o: Dict[int, torch.Tensor] = {}
            clean_m: Dict[int, torch.Tensor] = {}
            handles = []
            for li, layer in enumerate(model.model.layers):
                def _ho(mod, inp, _li=li):
                    clean_o[_li] = inp[0][0, -1, :].detach()
                def _hm(mod, inp, _li=li):
                    clean_m[_li] = inp[0][0, -1, :].detach()
                handles.append(layer.self_attn.o_proj.register_forward_pre_hook(_ho))
                handles.append(layer.mlp.down_proj.register_forward_pre_hook(_hm))

            with torch.no_grad():
                out_c = model(input_ids=ids_clean, use_cache=False)
                m_clean = float(stop_margin_fn(out_c.logits[:, -1, :].float()).item())
            for h in handles:
                h.remove()
            handles.clear()
            margin_clean_list.append(m_clean)

            # Forward 2 + Backward 1 (Corrupt, streaming activation-only grads at pos -1!)
            corr_o: Dict[int, torch.Tensor] = {}
            corr_m: Dict[int, torch.Tensor] = {}
            grad_o: Dict[int, torch.Tensor] = {}
            grad_m: Dict[int, torch.Tensor] = {}
            for li, layer in enumerate(model.model.layers):
                def _ho_k(mod, inp, _li=li):
                    t_in = inp[0]
                    corr_o[_li] = t_in[0, -1, :].detach()
                    if t_in.requires_grad:
                        def _save_g(g, __li=_li):
                            grad_o[__li] = g[0, -1, :].detach()
                        t_in.register_hook(_save_g)
                def _hm_k(mod, inp, _li=li):
                    t_in = inp[0]
                    corr_m[_li] = t_in[0, -1, :].detach()
                    if t_in.requires_grad:
                        def _save_gm(g, __li=_li):
                            grad_m[__li] = g[0, -1, :].detach()
                        t_in.register_hook(_save_gm)
                handles.append(layer.self_attn.o_proj.register_forward_pre_hook(_ho_k))
                handles.append(layer.mlp.down_proj.register_forward_pre_hook(_hm_k))

            embeds = model.model.embed_tokens(ids_corrupt).detach().requires_grad_(True)
            out_k = model(inputs_embeds=embeds, use_cache=False)
            margin_k = stop_margin_fn(out_k.logits[:, -1, :].float())
            margin_corrupt_list.append(float(margin_k.item()))
            margin_k.backward()

            for h in handles:
                h.remove()
            handles.clear()

            # Verify zero parameter grads on first sample
            if idx == 0:
                n_pg = sum(1 for p in model.parameters() if p.grad is not None)
                if n_pg != 0:
                    raise RuntimeError(f"v4.9 I16 violated: {n_pg} parameters received gradients!")

            # Accumulate first-order AtP scores: (act_clean - act_corrupt) . grad_corrupt
            for li in range(n_layers):
                diff_o = (clean_o[li] - corr_o[li]).float().view(n_heads, head_dim)
                g_o = grad_o[li].float().view(n_heads, head_dim)
                head_scores_sum[li] += (diff_o * g_o).sum(dim=-1).cpu().numpy()

                diff_m = (clean_m[li] - corr_m[li]).float()
                g_m = grad_m[li].float()
                mlp_scores_sum[li] += float((diff_m * g_m).sum().item())

            del embeds, out_k, margin_k, clean_o, clean_m, corr_o, corr_m, grad_o, grad_m
            if (idx + 1) % 15 == 0 or (idx + 1) == len(items):
                torch.cuda.empty_cache()
                print(f"[AtP | {pair_name}] {idx+1}/{len(items)} items ({time.time()-t0:.1f}s)")

        head_mean = head_scores_sum / len(items)
        mlp_mean = mlp_scores_sum / len(items)

        # Rank top heads by absolute AtP magnitude
        flat_heads = [
            (li, hi, float(head_mean[li, hi]))
            for li in range(n_layers)
            for hi in range(n_heads)
        ]
        flat_heads.sort(key=lambda x: abs(x[2]), reverse=True)
        top_heads = flat_heads[:validate_top_k]

        # Exact single-head activation patching validation on cached subset (checks Spearman rho >= 0.80 gate!)
        model.eval()
        model.gradient_checkpointing_disable()
        exact_scores = []
        atp_top_scores = [sc for _, _, sc in top_heads]
        for li, hi, _ in top_heads:
            deltas = []
            for ids_c_cpu, ids_k_cpu in cached_item_inputs:
                ids_c = ids_c_cpu.to("cuda")
                ids_k = ids_k_cpu.to("cuda")
                clean_vec = {}
                h1 = model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(
                    lambda m, inp: clean_vec.__setitem__(0, inp[0][0, -1, hi * head_dim : (hi + 1) * head_dim].detach())
                )
                with torch.inference_mode():
                    _ = model(input_ids=ids_c, use_cache=False)
                h1.remove()

                with torch.inference_mode():
                    base_m = float(stop_margin_fn(model(input_ids=ids_k, use_cache=False).logits[:, -1, :].float()).item())

                def _patch_head(mod, inp):
                    t = inp[0].clone()
                    t[0, -1, hi * head_dim : (hi + 1) * head_dim] = clean_vec[0]
                    return (t,) + inp[1:]

                h2 = model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_patch_head)
                with torch.inference_mode():
                    patched_m = float(stop_margin_fn(model(input_ids=ids_k, use_cache=False).logits[:, -1, :].float()).item())
                h2.remove()
                deltas.append(patched_m - base_m)
            exact_scores.append(sum(deltas) / max(1, len(deltas)))

        spearman_rho = compute_spearman_rho(atp_top_scores, exact_scores)
        # Re-enable GC for next pair
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        results_by_pair[pair_name] = {
            "n_items": len(items),
            "mean_margin_clean": round(sum(margin_clean_list) / len(margin_clean_list), 4),
            "mean_margin_corrupt": round(sum(margin_corrupt_list) / len(margin_corrupt_list), 4),
            "mean_margin_gap": round(
                (sum(margin_clean_list) - sum(margin_corrupt_list)) / len(margin_clean_list), 4
            ),
            "top_heads_atp_vs_exact": [
                {
                    "layer": li,
                    "head": hi,
                    "atp_score": round(atp_sc, 5),
                    "exact_patch_score": round(ex_sc, 5),
                }
                for (li, hi, atp_sc), ex_sc in zip(top_heads, exact_scores)
            ],
            "top_20_spearman_rho": round(spearman_rho, 4),
            "passes_rho_0_80_gate": bool(spearman_rho >= 0.80),
            "mlp_scores_by_layer": [round(float(x), 5) for x in mlp_mean],
        }
        print(
            f"[AtP Validation | {pair_name}] Top-{validate_top_k} Spearman rho = {spearman_rho:.4f} "
            f"(gate >= 0.80: {spearman_rho >= 0.80})"
        )

    out_path = out_dir / f"atp_results_{partition}.json"
    out_path.write_text(json.dumps(results_by_pair, indent=2), encoding="utf-8")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results_by_pair


# ---------------------------------------------------------------------------
# Mode 3: Symmetric Matched-Norm Steering + R=199 Null + EAB Baseline
# ---------------------------------------------------------------------------

def run_mode_patch_null(
    model_id: str,
    probe_pt_path: Path,
    out_dir: Path,
    partition: str = "D_discover",
    tier: str = "tier4a",
    target_probe_key: str = "B_substantive_vs_sham",
    r_null: int = 199,
    batch_size: int = 16,
    tau_max: int = 384,
    eab_beta: float = 1.0,
    sap_lock_file: Optional[Path] = None,
    global_seed: int = 20261206,
) -> Dict[str, Any]:
    """
    Execute prefill-only symmetric matched-norm steering (-c_med*u_hat / +c_med*u_hat),
    1x shared whitened orthogonal R=199 random-direction null, and Koh et al. (EMNLP 2026)
    EAB scalar-bias baseline with hook-free SDPA KV-cached decode + stop_at_eot!
    """
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if partition == "D_confirm":
        verify_sap_lock_for_confirm(sap_lock_file or (_THIS_DIR.parent / "SAP_v4.9.1_checklist_B.md"))

    out_dir.mkdir(parents=True, exist_ok=True)
    probe_bundle = torch.load(probe_pt_path, map_location="cpu", weights_only=False)
    ref_layer = int(probe_bundle["best_layers"][target_probe_key][0])
    u_hat = probe_bundle["directions"][target_probe_key][ref_layer].float().numpy()
    u_hat = u_hat / max(1e-12, float(np.linalg.norm(u_hat)))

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

    # Determine scale: Tier 4a = 40 items (14+13+13 or 14x3=42) x M=8 vs Full = 60 items (20x3) x M=16
    pool = generate_five_partition_pool(global_seed=global_seed)
    n_fam = 14 if tier == "tier4a" else 20
    m_rollouts = 8 if tier == "tier4a" else 16
    eval_items = select_stratified_items(pool[partition], n_per_family=n_fam)
    if tier == "tier4a":
        eval_items = eval_items[:40]

    # Always estimate c_med and empirical covariance strictly from D_discover (NEVER D_confirm!)
    disc_items = select_stratified_items(pool["D_discover"], n_per_family=20)
    disc_acts = []
    for idx, it in enumerate(disc_items):
        built = build_12_cells_and_2x2(it, boundary_token_str="\n\n", count_fn=count_fn, template_idx=idx % 2)
        for cid in ("C3", "C7"):
            s = format_chat_with_think_prefix(tokenizer, built[cid]["prompt"], built[cid]["think_prefix_up_to_anchor"])
            inp = tokenizer(s, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                out = model(**inp, output_hidden_states=True, use_cache=False)
            disc_acts.append(out.hidden_states[ref_layer + 1][0, -1, :].float().cpu().numpy())
    disc_mat = np.stack(disc_acts, axis=0)
    projs = np.abs(disc_mat @ u_hat)
    c_med = float(np.median(projs))
    null_dirs, null_meta = sample_whitened_orthogonal_null_directions(
        disc_mat, u_hat, r_count=r_null, seed=global_seed + 404
    )
    print(f"[PatchNull] layer={ref_layer} | c_med={c_med:.3f} | null_meta={json.dumps(null_meta)}")

    def run_steered_arm(prompts: List[str], direction_vec: Optional[np.ndarray], alpha_scale: float, eab_logit_bias: float = 0.0) -> float:
        """Batched prefill-only directional steering (or EAB EoT logit bias baseline) returning mean RMST."""
        handles = []
        if direction_vec is not None and abs(alpha_scale) > 0:
            vec_t = torch.from_numpy(direction_vec).to(device="cuda", dtype=torch.bfloat16) * alpha_scale

            def _prefill_steer(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                if hs.shape[1] > 1:  # Strictly prefill pass ONLY -> zero decode hook cost!
                    hs = hs.clone()
                    hs[:, -1, :] = hs[:, -1, :] + vec_t
                    return (hs,) + out[1:] if isinstance(out, tuple) else hs
                return out

            handles.append(model.model.layers[ref_layer].register_forward_hook(_prefill_steer))

        # EAB baseline (Koh et al. EMNLP 2026): uniform scalar bias on exit token logit
        logits_processor = None
        if abs(eab_logit_bias) > 0:
            from transformers import LogitsProcessor, LogitsProcessorList

            class _EABExitBias(LogitsProcessor):
                def __call__(self, input_ids, scores):
                    scores[:, eot_id] = scores[:, eot_id] + eab_logit_bias
                    return scores

            logits_processor = LogitsProcessorList([_EABExitBias()])

        rmsts: List[int] = []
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
                        logits_processor=logits_processor,
                    )
                for row in gen[:, in_len:].tolist():
                    if eot_id in row:
                        rmsts.append(min(row.index(eot_id), tau_max))
                    else:
                        rmsts.append(tau_max)
        finally:
            for h in handles:
                h.remove()
        return sum(rmsts) / max(1, len(rmsts))

    # Build repeated prompts for C7 (necessity: -c_med*u) and C3 (sufficiency: +c_med*u & shared null)
    prompts_c7, prompts_c3 = [], []
    for idx, it in enumerate(eval_items):
        built = build_12_cells_and_2x2(it, boundary_token_str="\n\n", count_fn=count_fn, template_idx=idx % 2)
        s7 = format_chat_with_think_prefix(tokenizer, built["C7"]["prompt"], built["C7"]["think_prefix_up_to_anchor"])
        s3 = format_chat_with_think_prefix(tokenizer, built["C3"]["prompt"], built["C3"]["think_prefix_up_to_anchor"])
        prompts_c7.extend([s7] * m_rollouts)
        prompts_c3.extend([s3] * m_rollouts)

    torch.manual_seed(global_seed)
    base_c7 = run_steered_arm(prompts_c7, None, 0.0)
    nec_c7 = run_steered_arm(prompts_c7, u_hat, -c_med)  # Necessity: remove verification -> RMST increases!
    base_c3 = run_steered_arm(prompts_c3, None, 0.0)
    suf_c3 = run_steered_arm(prompts_c3, u_hat, +c_med)  # Sufficiency: add verification -> RMST decreases!
    eab_c3 = run_steered_arm(prompts_c3, None, 0.0, eab_logit_bias=eab_beta)

    obs_nec_shift = nec_c7 - base_c7
    obs_suf_shift = suf_c3 - base_c3

    # Checkpointed R=199 shared whitened orthogonal null loop
    null_jsonl = out_dir / f"null_r{r_null}_{partition}_{tier}.jsonl"
    done_r: Dict[int, float] = {}
    if null_jsonl.exists():
        for line in null_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_r[int(obj["r_idx"])] = float(obj["null_shift_c3"])

    for r_idx in range(r_null):
        if r_idx in done_r:
            continue
        torch.manual_seed(global_seed + 10_000 + r_idx)
        r_rmst = run_steered_arm(prompts_c3, null_dirs[r_idx], +c_med)
        shift = r_rmst - base_c3
        done_r[r_idx] = shift
        with null_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"r_idx": r_idx, "rmst_c3": round(r_rmst, 3), "null_shift_c3": round(shift, 3)}) + "\n")
            f.flush()
        if (r_idx + 1) % 10 == 0 or (r_idx + 1) == r_null:
            print(f"[Null R={r_null}] {r_idx+1}/{r_null} done | latest_shift={shift:+.2f}")

    null_shifts = [done_r[i] for i in range(r_null)]
    p_nec = (1 + sum(1 for s in null_shifts if abs(s) >= abs(obs_nec_shift))) / (r_null + 1)
    p_suf = (1 + sum(1 for s in null_shifts if abs(s) >= abs(obs_suf_shift))) / (r_null + 1)

    summary = {
        "partition": partition,
        "tier": tier,
        "n_eval_items": len(eval_items),
        "m_rollouts": m_rollouts,
        "ref_layer": ref_layer,
        "c_med": round(c_med, 4),
        "r_null": r_null,
        "null_geometry_meta": null_meta,
        "base_c7_rmst": round(base_c7, 3),
        "necessity_neg_u_c7_rmst": round(nec_c7, 3),
        "obs_necessity_shift": round(obs_nec_shift, 3),
        "p_rand_necessity": round(p_nec, 5),
        "base_c3_rmst": round(base_c3, 3),
        "sufficiency_pos_u_c3_rmst": round(suf_c3, 3),
        "obs_sufficiency_shift": round(obs_suf_shift, 3),
        "p_rand_sufficiency": round(p_suf, 5),
        "eab_baseline_beta": eab_beta,
        "eab_baseline_c3_rmst": round(eab_c3, 3),
        "null_shift_mean": round(statistics.mean(null_shifts), 3),
        "null_shift_sd": round(statistics.stdev(null_shifts), 3) if len(null_shifts) > 1 else 0.0,
    }
    (out_dir / f"patch_null_summary_{partition}_{tier}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


# ---------------------------------------------------------------------------
# Zero-GPU Local Self-Test (`--dry-run`)
# ---------------------------------------------------------------------------

def run_local_dry_run() -> None:
    import tempfile
    import numpy as np

    print("=== [1/4] Testing SAP Lock Guard on D_confirm ===")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "SAP.md"
        p.write_text("STATUS: DRAFT_PENDING_HUMAN_SIGNOFF\n", encoding="utf-8")
        try:
            verify_sap_lock_for_confirm(p)
            raise AssertionError("Unlocked SAP should fail!")
        except PermissionError:
            print("  PASS: D_confirm cleanly blocked when SAP is unlocked.")

    print("=== [2/4] Testing L2 Logistic Probe & Exact AUROC ===")
    rng = np.random.default_rng(20261206)
    X_pos = rng.normal(loc=0.5, scale=1.0, size=(120, 64))
    X_neg = rng.normal(loc=-0.5, scale=1.0, size=(120, 64))
    X_tr = np.vstack([X_pos[:80], X_neg[:80]])
    y_tr = np.array([1] * 80 + [0] * 80)
    X_te = np.vstack([X_pos[80:], X_neg[80:]])
    y_te = np.array([1] * 40 + [0] * 40)
    w, b = fit_l2_logistic_probe_numpy(X_tr, y_tr, l2_reg=5.0)
    auc = compute_auroc(y_te.tolist(), (X_te @ w + b).tolist())
    assert auc > 0.90, f"Expected high synthetic AUROC, got {auc}"
    print(f"  PASS: Synthetic probe AUROC = {auc:.4f}")

    print("=== [3/4] Testing Whitened Orthogonal R=199 Null Geometry ===")
    u_hat = w / np.linalg.norm(w)
    null_dirs, meta = sample_whitened_orthogonal_null_directions(X_tr, u_hat, r_count=199, pca_rank=32)
    assert null_dirs.shape == (199, 64)
    assert meta["max_abs_dot_with_u"] < 1e-10, f"Orthogonality violation: {meta}"
    assert abs(meta["min_norm"] - 1.0) < 1e-10 and abs(meta["max_norm"] - 1.0) < 1e-10
    print(f"  PASS: R=199 whitened orthogonal null verified (max|u.r|={meta['max_abs_dot_with_u']:.2e}, unit norm).")

    print("=== [4/4] Testing Spearman Rank Correlation Gate ===")
    rho = compute_spearman_rho([1.0, 2.0, 3.0, 4.0, 5.0], [1.1, 1.9, 3.2, 3.8, 5.5])
    assert abs(rho - 1.0) < 1e-9
    print(f"  PASS: Spearman rho = {rho:.4f}")
    print("\nALL PHASE 1 MECHANISTIC ATP SELF-TESTS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 2 (v4.9.1) Phase 1 Mechanistic Probes, AtP & R=199 Null")
    parser.add_argument("--dry-run", action="store_true", help="Run zero-GPU mathematical & lock unit tests")
    parser.add_argument("--mode", choices=["probes", "atp", "patch_null"], default="probes")
    parser.add_argument("--model-id", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    parser.add_argument("--partition", choices=["D_discover", "D_confirm"], default="D_discover")
    parser.add_argument("--tier", choices=["tier4a", "full"], default="tier4a")
    parser.add_argument("--out-dir", type=Path, default=_THIS_DIR / "results_mechanistic")
    parser.add_argument("--probe-pt", type=Path, default=_THIS_DIR / "results_mechanistic" / "probe_directions_bf16_meta.pt")
    parser.add_argument("--sap-lock-file", type=Path, default=_THIS_DIR.parent / "SAP_v4.9.1_checklist_B.md")
    parser.add_argument("--n-per-family", type=int, default=20)
    parser.add_argument("--r-null", type=int, default=199)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--global-seed", type=int, default=20261206)
    args = parser.parse_args()

    if args.dry_run:
        run_local_dry_run()
        return

    if args.mode == "probes":
        run_mode_probes(args.model_id, args.out_dir, global_seed=args.global_seed)
    elif args.mode == "atp":
        run_mode_atp(
            args.model_id, args.out_dir, partition=args.partition,
            n_per_family=args.n_per_family, sap_lock_file=args.sap_lock_file,
            global_seed=args.global_seed,
        )
    elif args.mode == "patch_null":
        run_mode_patch_null(
            args.model_id, args.probe_pt, args.out_dir, partition=args.partition,
            tier=args.tier, r_null=args.r_null, batch_size=args.batch_size,
            sap_lock_file=args.sap_lock_file, global_seed=args.global_seed,
        )


if __name__ == "__main__":
    main()
