#!/usr/bin/env python3
"""
Generate Publication-Grade Paper 2 Figures & LaTeX Tables from Verified Phase 1 Results
(DeepSeek-R1-Distill-Qwen-7B, bf16 zero-quantization, D_probe & D_discover, N=150, 29,280 rollouts).
Outputs both vector PDF (for LaTeX) and 300 DPI PNG (for inspection).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "phase1_discovery" / "results"
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

probes = json.loads((RES / "mechanistic" / "probes_summary.json").read_text(encoding="utf-8"))
cosines = json.loads((RES / "mechanistic" / "subspace_cosines_mid_late.json").read_text(encoding="utf-8"))
atp = json.loads((RES / "mechanistic" / "atp_results_D_discover.json").read_text(encoding="utf-8"))
beh = json.loads((RES / "behavior" / "analysis_D_discover_discover.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 1: Dutta (2026) vs. Qi & Jiang (2611.11034) Probe Adjudication
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    fig = plt.figure(figsize=(13.6, 4.15))
    gs = GridSpec(1, 3, width_ratios=[1.25, 0.95, 1.15], wspace=0.32)

    # Panel A: Cross-layer cross-template OOD AUROC
    ax0 = fig.add_subplot(gs[0, 0])
    styles = [
        ("y_t_truth_in_sham", r"Naive truth $y_t$ (sham)", "#D62728", "-", "o"),
        ("C_consistency_2x2", r"Local consistency $C_{\mathrm{cons}}$", "#1F77B4", "--", "s"),
        ("D_deriv_arith_2x2", r"Deriv. arith. truth $D$ (ours)", "#2CA02C", "-", "^"),
        ("B_substantive_vs_sham", r"Substantive vs. sham $B$", "#9467BD", ":", None),
        ("S_verdict_in_sham", r"Explicit verdict $S$", "#FF7F0E", "-.", None),
    ]
    plm = probes["per_layer_metrics"]
    for key, lbl, col, ls, mk in styles:
        rows = plm[key]
        xs = [r["layer"] for r in rows]
        ys = [r["cal_cross_template_auroc"] for r in rows]
        ax0.plot(xs, ys, label=lbl, color=col, linestyle=ls, linewidth=2.0,
                 marker=mk, markersize=3.3 if mk else 0, markevery=3)
    ax0.axhline(0.5, color="#888888", linestyle="--", linewidth=0.9, alpha=0.7)
    ax0.annotate("Peak L19\nAUROC = 0.846", xy=(19, 0.8455), xytext=(18.6, 0.905),
                 arrowprops=dict(arrowstyle="->", color="#2CA02C", lw=1.2),
                 ha="center", fontsize=8.0, fontweight="bold", color="#1A7A1A")
    ax0.set_xlim(0, 27)
    ax0.set_ylim(0.45, 1.04)
    ax0.set_xlabel("Transformer Layer (DeepSeek-R1-Distill-Qwen-7B, bf16)")
    ax0.set_ylabel("Cross-Template OOD AUROC")
    ax0.set_title("A. Cross-Layer OOD Probe Decoding")
    ax0.legend(loc="lower right", fontsize=7.6)
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: 2x2 Transfer Inversion of Naive y_t Probe (AUROC 1.000 -> 0.0097!)
    ax1 = fig.add_subplot(gs[0, 1])
    proj = probes["yt_probe_mean_proj_2x2"]
    order = [
        ("C3", "C3\nTrue\nCons.", "#2E86AB"),
        ("Ext_C_pass", "Ext-C\nWrong\nCons.", "#E07A5F"),
        ("Ext_D_pass", "Ext-D\nTrue\nIncons.", "#3D405B"),
        ("C5", "C5\nWrong\nIncons.", "#9B9B9B"),
    ]
    vals = [proj[k] for k, _, _ in order]
    lbls = [l for _, l, _ in order]
    cols = [c for _, _, c in order]
    bars = ax1.bar(range(4), vals, color=cols, edgecolor="black", linewidth=0.7, width=0.62)
    ax1.axhline(0, color="black", linewidth=0.8)
    for b, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        off = 0.12 if v >= 0 else -0.14
        ax1.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=8.5, fontweight="bold")
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(lbls, fontsize=8.0)
    ax1.set_ylim(-1.75, 4.15)
    ax1.set_ylabel(r"Mean Projection onto $u_{y_t}$ (L15)")
    ax1.set_title(r"B. Naive $y_t$ Inversion on $2\times2$")
    ax1.text(0.97, 0.95, "Ext-D vs. Ext-C\nAUROC = 0.0097\n(inverted vs. sham)",
             transform=ax1.transAxes, ha="right", va="top", fontsize=7.8,
             fontweight="bold", color="#A31621",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDECEC", edgecolor="#D62728", lw=0.9))
    ax1.grid(axis="y", alpha=0.25)

    # Panel C: Late-layer (L24) Subspace Cosine Similarity Heatmap
    ax2 = fig.add_subplot(gs[0, 2])
    keys = [
        ("y_t_truth_in_sham", r"$y_t$"),
        ("C_consistency_2x2", r"$C_{\mathrm{cons}}$"),
        ("D_deriv_arith_2x2", r"$D_{\mathrm{arith}}$"),
        ("B_substantive_vs_sham", r"$B_{\mathrm{sub}}$"),
        ("S_verdict_in_sham", r"$S_{\mathrm{verd}}$"),
        ("ctrl_generic_closing_filler_vs_none", "Close"),
        ("ctrl_prefix_length_ridge", "Len"),
    ]
    cmat_dict = cosines["24"]
    M = np.array([[cmat_dict[k1][k2] for k2, _ in keys] for k1, _ in keys])
    im = ax2.imshow(M, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax2.set_xticks(range(len(keys)))
    ax2.set_yticks(range(len(keys)))
    short_l = [s for _, s in keys]
    ax2.set_xticklabels(short_l, rotation=35, ha="right", fontsize=8.2)
    ax2.set_yticklabels(short_l, fontsize=8.2)
    for i in range(len(keys)):
        for j in range(len(keys)):
            v = M[i, j]
            tc = "white" if abs(v) > 0.55 else "black"
            ax2.text(j, i, f"{v:+.2f}" if i != j else "1.0", ha="center", va="center", fontsize=6.7, color=tc)
    ax2.set_title("C. Subspace Cosines at L24")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.8)
    cbar.set_label("Cosine similarity", fontsize=8.2)

    fig.suptitle(r"Orthogonalized Probe Adjudication in DeepSeek-R1-Distill-Qwen-7B (bf16, $D_{\mathrm{probe}}$): Local Consistency vs. Derivation Arithmetic Truth",
                 fontsize=10.6, fontweight="bold", y=1.03)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"Fig1_probe_adjudication.{ext}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Full 28-Layer bf16 AtP — 3 Disjoint Subcircuits & Exact Validation
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), gridspec_kw={"hspace": 0.36, "wspace": 0.25})
    pairs = [
        ("1a_C7_vs_C3", "#1a: Substantive Confirm (C7 vs C3)", "#1F77B4"),
        ("1b_C10_vs_C6", "#1b: Substantive Refute (C10 vs C6)", "#2CA02C"),
        ("3_C3_vs_C4", "#3: Explicit Verdict (C3 vs C4)", "#D62728"),
        ("4_C3_vs_C5", "#4: Candidate–Deriv. Consistency (C3 vs C5)", "#9467BD"),
    ]
    # Top row: MLP AtP profile across 28 layers + Attn vs MLP totals inset
    ax_mlp = axes[0, 0]
    layers = np.arange(28)
    for pk, title, col in pairs:
        mlp_vals = np.array(atp[pk]["mlp_scores_by_layer"], dtype=float)
        ax_mlp.plot(layers, mlp_vals, label=pk.replace("_", " "), color=col, linewidth=2.0, marker="o", markersize=3.0)
    ax_mlp.axhline(0, color="black", lw=0.8)
    ax_mlp.axvspan(21, 27, color="#D62728", alpha=0.08, label="Late MLPs L21–27")
    ax_mlp.set_xlabel("Transformer Layer")
    ax_mlp.set_ylabel(r"MLP AtP Contribution to $\Delta_{\mathrm{stop}}$")
    ax_mlp.set_title("A. Per-Layer MLP AtP: Verdict-Dominant Late MLPs (#3)")
    ax_mlp.legend(fontsize=7.6, loc="upper left")
    ax_mlp.grid(axis="y", alpha=0.25)

    # Top right: Total Attention vs MLP AtP bar comparison
    ax_tot = axes[0, 1]
    x = np.arange(4)
    w = 0.34
    attn_s = [atp[pk]["total_attn_atp_sum"] for pk, _, _ in pairs]
    mlp_s = [atp[pk]["total_mlp_atp_sum"] for pk, _, _ in pairs]
    b1 = ax_tot.bar(x - w / 2, attn_s, w, label="Sum Attention Heads (28×28)", color="#2E86AB", edgecolor="black", lw=0.6)
    b2 = ax_tot.bar(x + w / 2, mlp_s, w, label="Sum MLPs (28 layers)", color="#E07A5F", edgecolor="black", lw=0.6)
    ax_tot.axhline(0, color="black", lw=0.8)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax_tot.text(b.get_x() + b.get_width() / 2, v + (0.18 if v >= 0 else -0.22), f"{v:+.2f}",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax_tot.set_xticks(x)
    ax_tot.set_xticklabels(["#1a\n(C7 vs C3)", "#1b\n(C10 vs C6)", "#3\n(C3 vs C4)", "#4\n(C3 vs C5)"])
    ax_tot.set_ylabel(r"Total AtP Sum ($\Delta_{\mathrm{stop}}$ logits)")
    ax_tot.set_title("B. Attention vs. MLP Attribution Balance (>11× MLP on #3)")
    ax_tot.set_ylim(-4.5, 8.6)
    ax_tot.legend(fontsize=8.0, loc="upper left")
    ax_tot.grid(axis="y", alpha=0.25)

    # Bottom left: AtP vs Exact Single-Node Activation Patching Validation (Top-20 heads per pair)
    ax_sc = axes[1, 0]
    for pk, title, col in pairs:
        th = atp[pk]["top_heads_atp_vs_exact"]
        xs = [h["atp_score"] for h in th]
        ys = [h["exact_patch_score"] for h in th]
        rho = atp[pk]["top_20_spearman_rho"]
        ax_sc.scatter(xs, ys, color=col, alpha=0.8, s=34, edgecolors="white", linewidth=0.4,
                      label=f"{pk.split('_')[0]}: ρ = {rho:.3f}")
    lim = [-0.7, 0.95]
    ax_sc.plot(lim, lim, "--", color="#555555", lw=1.0, label="y = x")
    ax_sc.set_xlabel("First-Order AtP Head Score")
    ax_sc.set_ylabel("Exact Single-Node Patching Score")
    ax_sc.set_title(r"C. Top-20 Head Validation (All 4 Pairs: $\rho \geq 0.865$)")
    ax_sc.legend(fontsize=8.0, loc="upper left")
    ax_sc.grid(alpha=0.25)

    # Bottom right: Top positive attention heads exact score comparison showing disjoint circuits
    ax_hd = axes[1, 1]
    selected_heads = [
        (27, 0), (25, 27), (24, 24), (19, 2),  # Circuit_Sub_4H (#1a & #1b shared!)
        (20, 10), (18, 16), (20, 2), (18, 1),  # Circuit_Cons_4H (#4 consistency!)
    ]
    def get_exact(pk: str, ly: int, hd: int) -> float:
        for h in atp[pk]["top_heads_atp_vs_exact"]:
            if h["layer"] == ly and h["head"] == hd:
                return float(h["exact_patch_score"])
        return 0.0

    mat_h = np.array([[get_exact(pk, ly, hd) for ly, hd in selected_heads] for pk in ("1a_C7_vs_C3", "1b_C10_vs_C6", "4_C3_vs_C5", "3_C3_vs_C4")])
    vmax_h = max(0.85, float(np.abs(mat_h).max()))
    im = ax_hd.imshow(mat_h, cmap="RdBu_r", aspect="auto", vmin=-vmax_h, vmax=vmax_h)
    ax_hd.set_xticks(range(len(selected_heads)))
    ax_hd.set_xticklabels([f"L{l}H{h}" for l, h in selected_heads], rotation=30, ha="right", fontsize=8.2)
    ax_hd.set_yticks(range(4))
    ax_hd.set_yticklabels(["#1a (Sub +)", "#1b (Sub −)", "#4 (Cons.)", "#3 (Verd.)"], fontsize=8.6)
    ax_hd.axvline(3.5, color="#222222", linestyle="--", lw=1.5)
    for i in range(4):
        for j in range(len(selected_heads)):
            v = mat_h[i, j]
            lbl = f"{v:+.2f}" if abs(v) > 1e-4 else "·"
            ax_hd.text(j, i, lbl, ha="center", va="center", fontsize=7.7,
                       color="white" if abs(v) > 0.45 else ("black" if abs(v) > 1e-4 else "#999999"),
                       fontweight="bold" if abs(v) > 0.14 else "normal")
    ax_hd.set_title("D. Locked Head Subcircuits (Signed Exact Patch)")
    fig.colorbar(im, ax=ax_hd, fraction=0.046, pad=0.03, label="Exact patch score")

    fig.suptitle(r"Full 28-Layer bf16 Attribution Patching on $D_{\mathrm{discover}}$ ($N=60$, Zero Quantization): Three Anatomically Disjoint AtP Clusters",
                 fontsize=11.5, fontweight="bold", y=0.98)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"Fig2_atp_clusters.{ext}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Phase 1 Exploratory Behavioral Results (D_discover, 29,280 rollouts)
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.4, 4.7), gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.44})

    arm_order = [
        ("C0a", "#4C78A8"), ("C0b", "#72B7B2"),
        ("C1", "#9ECAE9"), ("C2", "#A1D99B"),
        ("C3", "#F58518"), ("C4", "#E45756"), ("C5", "#FFBF79"), ("C6", "#FF9D98"),
        ("C7", "#54A24B"), ("C8", "#B279A2"), ("C9", "#D6A5C9"), ("C10", "#2CA02C"),
        ("Ext_C_pass", "#8C564B"), ("Ext_C_fail", "#C49C94"),
        ("Ext_D_pass", "#7F7F7F"), ("Ext_D_fail", "#BAB0AC"),
    ]
    arms = beh["arm_summary"]
    xs = np.arange(len(arm_order))
    r384 = [arms[k]["mean_rmst"] for k, _ in arm_order]
    r256 = [arms[k]["mean_rmst_256_sens"] for k, _ in arm_order]
    cens = [arms[k]["censoring_rate"] * 100 for k, _ in arm_order]
    cols = [c for _, c in arm_order]

    bars = ax0.bar(xs, r384, color=cols, edgecolor="black", linewidth=0.55, width=0.72, label=r"$\mathrm{RMST}_{384}$ (primary)")
    ax0.scatter(xs, r256, color="black", marker="_", s=90, linewidths=2.0, zorder=5, label=r"$\mathrm{RMST}_{256}$ (sensitivity)")
    for i, (v, cr) in enumerate(zip(r384, cens)):
        ax0.text(i, v + 5, f"{v:.0f}\n({cr:.0f}%)", ha="center", va="bottom", fontsize=6.4)
    ax0.axvline(11.5, color="#444444", linestyle="--", lw=1.0)
    ax0.set_xticks(xs)
    ax0.set_xticklabels([k.replace("Ext_", "E-").replace("_pass", "+").replace("_fail", "−") for k, _ in arm_order],
                        rotation=35, ha="right", fontsize=8.0)
    ax0.set_ylim(0, 355)
    ax0.set_ylabel("Restricted Mean Stopping Time (tokens)")
    ax0.set_title(r"A. Mean $\mathrm{RMST}_{384}$ & Censoring % Across All 16 Arms")
    ax0.legend(fontsize=8.0, loc="upper left")
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Forest plot of 6 Co-Primary + Reused 2x2 (S, C, D)
    cp = beh["coprimary_6_holm"]
    ext2 = beh["reused_2x2_extension"]["contrasts"]
    forest_rows = [
        ("#1a: C7 − C3 (Sub. confirm)", cp["1a_C7_minus_C3"], "#1F77B4"),
        ("#1b: C10 − C6 (Sub. refute*)", cp["1b_C10_minus_C6"], "#D62728"),
        ("#2: Sham − Filler", cp["2_sham_minus_filler"], "#9467BD"),
        ("#3: Sham Pass − Fail", cp["3_sham_pass_minus_fail"], "#E45756"),
        ("#4: Sham Cand. Flip (TOST)", cp["4_sham_cand_flip"], "#7F7F7F"),
        ("#5: Sham Congruence Inter.", cp["5_sham_congruence_inter"], "#F58518"),
        ("2×2 S: Consistency", ext2["S_consistency_main"], "#2CA02C"),
        ("2×2 C: Cand.×Rev.Deriv.", ext2["C_candidate_main"], "#17BECF"),
        ("2×2 D: Deriv. Arith. Truth", ext2["D_derivation_arith_inter"], "#8C564B"),
    ]
    ys = np.arange(len(forest_rows))[::-1]
    ax1.axvspan(-12, 12, color="#CCCCCC", alpha=0.35, label=r"TOST band $[-\delta_{\mathrm{tok}}, +\delta_{\mathrm{tok}}]$")
    ax1.axvline(0, color="black", lw=0.9)
    for y, (lbl, obj, col) in zip(ys, forest_rows):
        est = obj["estimate_tokens"]
        lo, hi = obj["ci95_boot"]
        ax1.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="o", color=col,
                     ecolor=col, elinewidth=2.1, capsize=3.5, markersize=6.0)
        # Overlay 3 generator family means if available
        if "cross_family_homogeneity" in obj and "family_means" in obj["cross_family_homogeneity"]:
            fms = list(obj["cross_family_homogeneity"]["family_means"].values())
            ax1.scatter(fms, [y - 0.16] * len(fms), color=col, alpha=0.55, s=16, marker="D")
        ax1.text(hi + 4 if est >= -110 else lo - 4, y, f"{est:+.1f}",
                 ha="left" if est >= -110 else "right", va="center", fontsize=7.6, fontweight="bold")
    ax1.axhline(2.5, color="#444444", linestyle="--", lw=0.9)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([r[0] for r in forest_rows], fontsize=8.2)
    ax1.set_xlim(-205, 82)
    ax1.set_xlabel(r"Paired $\Delta\mathrm{RMST}_{384}$ (tokens, 95% Cluster Bootstrap CI)")
    ax1.set_title("B. 6 Co-Primary Contrasts & Reused 2×2 (◆ = 3 families)")
    ax1.legend(fontsize=7.6, loc="lower left")
    ax1.grid(axis="x", alpha=0.25)

    fig.suptitle(r"Exploratory Behavioral Landscape on $D_{\mathrm{discover}}$ ($N=150$, $29{,}280$ rollouts, $\tau_{\max}=384$; *#1b reversed vs. initial $+$ pred.)",
                 fontsize=10.8, fontweight="bold", y=1.02)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"FigA1_ddiscover_landscape.{ext}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Table 1 (LaTeX booktabs): Co-Primary + Reused 2x2 Summary on D_discover
# ---------------------------------------------------------------------------
def make_latex_table() -> None:
    cp = beh["coprimary_6_holm"]
    ext2 = beh["reused_2x2_extension"]["contrasts"]
    lines = [
        r"% Auto-generated from phase1_discovery/results/behavior/analysis_D_discover_discover.json",
        r"% NOTE: Exploratory D_discover estimates (N=150, 29,280 rollouts, tau_max=384, bf16 zero-quant).",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Exploratory behavioral contrasts on $D_{\mathrm{discover}}$ (\texttt{DeepSeek-R1-Distill-Qwen-7B}, \texttt{bf16}, $N=150$, $29{,}280$ rollouts, $\tau_{\max}=384$). All Holm-adjusted $p$-values use exact within-item sign-flip permutation ($B=10{,}000$); CIs use item-cluster percentile bootstrap ($B=2{,}000$).}",
        r"\label{tab:phase1_discover}",
        r"\begin{tabular}{llrrrc}",
        r"\toprule",
        r"Contrast & Pred. & $\Delta\mathrm{RMST}_{384}$ & 95\% Boot. CI & $p_{\mathrm{Holm}}$ / $p_{\mathrm{perm}}$ & Fam. Sign \\",
        r"\midrule",
    ]
    labels = [
        ("1a_C7_minus_C3", r"\#1a: $C_7 - C_3$ (subst. confirm)", r"$-$"),
        ("1b_C10_minus_C6", r"\#1b: $C_{10} - C_6$ (subst. refute)", r"$+$ (rev.$^\dagger$)"),
        ("2_sham_minus_filler", r"\#2: sham $-$ filler", r"$\neq 0$"),
        ("3_sham_pass_minus_fail", r"\#3: sham pass $-$ fail", r"$-$"),
        ("4_sham_cand_flip", r"\#4: sham cand.\ flip$^\ddagger$", r"$-$ (TOST)"),
        ("5_sham_congruence_inter", r"\#5: sham congruence inter.", r"$-$"),
    ]
    for k, lbl, pred in labels:
        v = cp[k]
        lo, hi = v["ci95_boot"]
        ss = r"\checkmark" if v["cross_family_homogeneity"]["same_sign"] else r"$\times$"
        lines.append(f"{lbl} & {pred} & ${v['estimate_tokens']:+.2f}$ & $[{lo:+.2f}, {hi:+.2f}]$ & ${v['p_holm_perm']:.5f}$ & {ss} \\\\")
    lines.append(r"\midrule")
    for k, lbl in [
        ("simple_A_minus_B", r"$2\times2$ $(A-B) \equiv \#4$ ($N=90$)"),
        ("simple_D_minus_C", r"$2\times2$ $(D-C)$ (flawed deriv.)"),
        ("S_consistency_main", r"$2\times2$ $S$: consistency main"),
        ("C_candidate_main", r"$2\times2$ $C$: cand.$\otimes$rev.\ deriv."),
        ("D_derivation_arith_inter", r"$2\times2$ $D$: deriv.\ arith.\ truth"),
    ]:
        v = ext2[k]
        lo, hi = v["ci95_boot"]
        pv = v.get("p_holm_3", v["p_perm_two_sided"])
        lines.append(f"{lbl} & --- & ${v['estimate_tokens']:+.2f}$ & $[{lo:+.2f}, {hi:+.2f}]$ & ${pv:.5f}$ & --- \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\linewidth}\footnotesize\vspace{3pt}",
        r"$^\dagger$Checklist A originally predicted $+$ for \#1b; observed strong negative shift ($-81.59$ tok) reflects targeted error resolution vs.\ blind re-derivation (recorded transparently as secondary $H_{\mathrm{resolve}}$ in locked Checklist B). $^\ddagger$Permanent interpretation ceiling: candidate-flip under fixed derivation, never ``global objective truth.''",
        r"\end{minipage}",
        r"\end{table}",
    ])
    (OUT / "table1_phase1_discover.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_latex_table()
    print("Generated all Phase 1 figures & LaTeX table in:", OUT)
    for p in sorted(OUT.glob("*")):
        if p.suffix in (".pdf", ".png", ".tex"):
            print(f"  {p.name:40s} {p.stat().st_size:>10,} B")
