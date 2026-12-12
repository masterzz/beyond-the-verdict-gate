#!/usr/bin/env python3
"""
Generate Publication-Grade Figure 4: Cross-Family & Cross-Scale Mechanistic-Behavioral
Synthesis across DeepSeek-R1-Distill-Qwen (1.5B, 7B) and Qwen3 (1.7B, 4B).
Reads strictly from verified Phase 1 JSONs + t4_cross_family_verified_summary.json.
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
P1 = ROOT / "phase1_discovery" / "results"
T4 = json.loads((ROOT / "phase2_confirm" / "t4_cross_family_verified_summary.json").read_text(encoding="utf-8"))
P1_PROBES = json.loads((P1 / "mechanistic" / "probes_summary.json").read_text(encoding="utf-8"))
P1_ATP = json.loads((P1 / "mechanistic" / "atp_results_D_discover.json").read_text(encoding="utf-8"))
P1_BEH = json.loads((P1 / "behavior" / "analysis_D_discover_discover.json").read_text(encoding="utf-8"))
OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def make_fig4() -> None:
    fig = plt.figure(figsize=(14.4, 4.45))
    gs = GridSpec(1, 3, width_ratios=[1.12, 1.05, 1.18], wspace=0.33)

    # ------------------------------------------------------------------
    # Panel A: Universal y_t Inversion vs. Monotonic D_deriv Scale Curve
    # ------------------------------------------------------------------
    ax0 = fig.add_subplot(gs[0, 0])
    m_r1_15 = T4["models"]["deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"]["probes_D_probe_train360_cal120"]
    m_q3_17 = T4["models"]["Qwen/Qwen3-1.7B"]["probes_D_probe_train360_cal120"]

    models_a = ["R1-1.5B\n(fp16)", "Qwen3-1.7B*\n(fp16)", "R1-7B\n(bf16)"]
    yt_ood = [
        m_r1_15["best_layers_cross_template_auroc"]["y_t_truth_in_sham"][1],
        m_q3_17["best_layers_cross_template_auroc"]["y_t_truth_in_sham"][1],
        P1_PROBES["best_layers_cross_template_auroc"]["y_t_truth_in_sham"][1],
    ]
    yt_inv = [
        m_r1_15["yt_probe_transfer_ExtD_vs_ExtC_auroc"],
        m_q3_17["yt_probe_transfer_ExtD_vs_ExtC_auroc"],
        P1_PROBES["yt_probe_transfer_ExtD_vs_ExtC_auroc"],
    ]
    d_arith = [
        m_r1_15["best_layers_cross_template_auroc"]["D_deriv_arith_2x2"][1],
        m_q3_17["best_layers_cross_template_auroc"]["D_deriv_arith_2x2"][1],
        P1_PROBES["best_layers_cross_template_auroc"]["D_deriv_arith_2x2"][1],
    ]

    x = np.arange(3)
    w = 0.26
    b1 = ax0.bar(x - w, yt_ood, w, label=r"Naive $y_t$ (in-dist. sham)", color="#9ECAE9", edgecolor="black", lw=0.6)
    b2 = ax0.bar(x, d_arith, w, label=r"Orthog. $D_{\mathrm{arith}}$ (ours)", color="#2CA02C", edgecolor="black", lw=0.6)
    b3 = ax0.bar(x + w, yt_inv, w, label=r"Naive $y_t \to$ Ext-D vs. Ext-C", color="#D62728", edgecolor="black", lw=0.6)
    ax0.axhline(0.5, color="#777777", linestyle="--", lw=0.9)
    for bars, fmt in [(b1, "{:.3f}"), (b2, "{:.3f}"), (b3, "{:.4f}")]:
        for b in bars:
            v = b.get_height()
            ax0.text(b.get_x() + b.get_width() / 2, v + 0.018, fmt.format(v),
                     ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(models_a, fontsize=8.5)
    ax0.set_ylim(0.0, 1.34)
    ax0.set_ylabel("Cross-Template OOD AUROC")
    ax0.set_title("A. Consistent $y_t$ Inversion Across 3 Tested Models")
    ax0.legend(loc="upper center", fontsize=7.4, framealpha=0.95, frameon=True)
    ax0.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: 12/12 Full 28-Layer AtP Exact Patching Validation (Spearman rho)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 1])
    a_r1_15 = T4["models"]["deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"]["atp_28L_D_discover_n24"]
    a_q3_17 = T4["models"]["Qwen/Qwen3-1.7B"]["atp_28L_D_discover_n24"]
    pair_keys = ["1a_C7_vs_C3", "1b_C10_vs_C6", "3_C3_vs_C4", "4_C3_vs_C5"]
    pair_lbls = ["#1a\nSub+", "#1b\nSub−", "#3\nVerd", "#4\nCons"]

    xp = np.arange(4)
    wp = 0.25
    r15 = [a_r1_15[k]["top_20_spearman_rho"] for k in pair_keys]
    q17 = [a_q3_17[k]["top_20_spearman_rho"] for k in pair_keys]
    r7 = [P1_ATP[k]["top_20_spearman_rho"] for k in pair_keys]

    ax1.bar(xp - wp, r15, wp, label="R1-1.5B (fp32)", color="#6BAED6", edgecolor="black", lw=0.55)
    ax1.bar(xp, q17, wp, label="Qwen3-1.7B* (fp32)", color="#F58518", edgecolor="black", lw=0.55)
    ax1.bar(xp + wp, r7, wp, label="R1-7B (bf16)", color="#1F4E79", edgecolor="black", lw=0.55)
    ax1.axhline(0.80, color="#D62728", linestyle="--", lw=1.3, label=r"Validation threshold ($\rho \geq 0.80$)")
    for xi, (v1, v2, v3) in enumerate(zip(r15, q17, r7)):
        ax1.text(xi - wp, v1 + 0.01, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.4)
        ax1.text(xi, v2 + 0.01, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.4)
        ax1.text(xi + wp, v3 + 0.01, f"{v3:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(pair_lbls, fontsize=8.4)
    ax1.set_ylim(0.55, 1.07)
    ax1.set_ylabel("Top-20 Head Spearman $\\rho$ (AtP vs. Exact)")
    ax1.set_title("B. 12/12 AtP Pairs Pass Exact-Patching Check")
    ax1.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Mechanistic-Behavioral Cross-Family Divergence on #1a (C7 - C3)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 2])
    q4_1a = T4["models"]["Qwen/Qwen3-4B"]["behavior_D_confirm_1a_180x16"]["contrast_1a_C7_minus_C3"]
    r7_1a = P1_BEH["coprimary_6_holm"]["1a_C7_minus_C3"]

    fam_order = ["linear_equation", "modular_arithmetic", "inverse_arithmetic"]
    fam_short = ["Linear", "Modular", "Inverse", "Pooled"]
    r7_vals = [r7_1a["cross_family_homogeneity"]["family_means"][f] for f in fam_order] + [r7_1a["estimate_tokens"]]
    q4_vals = [q4_1a["cross_family_homogeneity"]["family_means"][f] for f in fam_order] + [q4_1a["estimate_tokens"]]

    xc = np.arange(4)
    wc = 0.34
    br = ax2.bar(xc - wc / 2, r7_vals, wc, label="R1-7B ($D_{\\mathrm{disc}}$, AtP gap $+1.41$)", color="#1F77B4", edgecolor="black", lw=0.6)
    bq = ax2.bar(xc + wc / 2, q4_vals, wc, label="Qwen3-4B ($D_{\\mathrm{conf}}$, 1.7B gap $-1.73$)", color="#E07A5F", edgecolor="black", lw=0.6)
    ax2.axhline(0, color="black", lw=0.85)
    ax2.axvline(2.5, color="#555555", linestyle=":", lw=1.0)
    for bars in (br, bq):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + (3.2 if v >= 0 else -3.8), f"{v:+.1f}",
                     ha="center", va="bottom" if v >= 0 else "top", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(fam_short, fontsize=8.5)
    ax2.set_ylim(-94, 82)
    ax2.set_ylabel(r"$\#1a\; (C_7 - C_3)\;\Delta\mathrm{RMST}_{384}$ (tokens)")
    ax2.set_title(r"C. Cross-Split #1a ($R1\;D_{\mathrm{disc}}$ vs. $Qwen3\text{-}4B\;D_{\mathrm{conf}}$)")
    ax2.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.95)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(r"Cross-Lineage and Cross-Scale Synthesis (Zero Quantization): Consistent Probe Inversion and Cross-Split #1a Comparison (Panel C: R1-7B $D_{\mathrm{disc}}$ vs. Qwen3-4B $D_{\mathrm{conf}}$)",
                 fontsize=9.8, fontweight="bold", y=1.03)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"Fig3_cross_lineage_replication.{ext}")
    plt.close(fig)
    print("Saved Fig3_cross_lineage_replication.{pdf,png}")


if __name__ == "__main__":
    make_fig4()
