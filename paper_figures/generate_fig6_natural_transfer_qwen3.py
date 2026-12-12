#!/usr/bin/env python3
"""
Generate Publication-Grade Figure 6: Phase 2 Batch A-Tail (bf16 Zero Quantization)
  Panel A: Zero-Shot 5-Layer Natural Correctness AUROC on Held-Out GSM8K test (n=106) & MATH test (n=60)
  Panel B: Pre-Locked k=4 + Exploratory -u_B Causal Transfer on Natural GSM8K & MATH (Case 7/8 Ecological Replication)
  Panel C: Scale-Emergent Cross-Family Replication of #1a (C7 - C3): Qwen3-4B (+12.2) -> Qwen3-8B (-27.1, p=0.0001) vs R1-7B (-62.9)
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
RES = ROOT / "phase2_confirm" / "results"
GSM = json.loads((RES / "natural_gsm8k" / "natural_transfer_gsm8k.json").read_text(encoding="utf-8"))
MTH = json.loads((RES / "natural_math" / "natural_transfer_math.json").read_text(encoding="utf-8"))
Q8B = json.loads((RES / "qwen3_1a" / "analysis_D_confirm_qwen3_1a.json").read_text(encoding="utf-8"))
T4 = json.loads((ROOT / "phase2_confirm" / "t4_cross_family_verified_summary.json").read_text(encoding="utf-8"))
B2 = json.loads((RES / "batchB" / "analysis_D_confirm_confirm.json").read_text(encoding="utf-8"))
OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def make_fig6() -> None:
    fig = plt.figure(figsize=(16.5, 4.9))
    gs = GridSpec(1, 3, width_ratios=[1.22, 1.15, 1.15], wspace=0.28)

    # ------------------------------------------------------------------
    # Panel A: Zero-Shot 5-Layer Natural Correctness AUROC (GSM8K & MATH)
    # ------------------------------------------------------------------
    ax0 = fig.add_subplot(gs[0, 0])
    layers = [15, 19, 20, 24, 27]
    x = np.arange(len(layers))
    specs = [
        ("C_consistency_2x2", r"$C_{\mathrm{cons}}$ (consistency)", "#2E86AB", "o"),
        ("S_verdict_in_sham", r"$S_{\mathrm{verd}}$ (verdict)", "#FF7F0E", "s"),
        ("y_t_truth_in_sham", r"$y_t$ (naive truth)", "#D62728", "^"),
        ("D_deriv_arith_2x2", r"$D_{\mathrm{arith}}$ (synthetic)", "#2CA02C", "D"),
        ("B_substantive_vs_sham", r"$B_{\mathrm{sub}}$ (doubt/check)", "#9467BD", "v"),
    ]
    g_all = GSM["natural_correctness_auroc"]["probe_aurocs_all_5L"]
    m_all = MTH["natural_correctness_auroc"]["probe_aurocs_all_5L"]
    ax0.axhline(0.50, color="gray", ls=":", lw=1.0, zorder=1)
    for key, lbl, col, mk in specs:
        gv = [g_all[key][f"L{L}"] for L in layers]
        mv = [m_all[key][f"L{L}"] for L in layers]
        ax0.plot(x, gv, color=col, marker=mk, lw=2.0, ms=5.5, label=lbl, zorder=3)
        ax0.plot(x, mv, color=col, marker=mk, lw=1.35, ms=4.2, ls="--", alpha=0.68, zorder=2)
    ax0.plot([], [], color="black", lw=2.0, ls="-", label="Solid: GSM8K (94/12)")
    ax0.plot([], [], color="black", lw=1.35, ls="--", alpha=0.7, label="Dashed: MATH (56/4*)")
    ax0.set_xticks(x)
    ax0.set_xticklabels([f"L{L}" for L in layers], fontsize=8.8)
    ax0.set_ylim(-0.05, 1.32)
    ax0.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax0.set_ylabel("Zero-Shot First-Candidate AUROC")
    ax0.set_title("A. Zero-Shot Natural Correctness Probes")
    ax0.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2, fontsize=6.7, frameon=True, framealpha=0.94, columnspacing=0.75)
    ax0.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: Natural Causal Transfer (GSM8K n=80 & MATH n=60)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 1])
    arms = [
        ("u_B_L20", r"$+u_B$@L20"),
        ("u_S_L20", r"$+u_S$@L20"),
        ("u_C_L20", r"$+u_C$@L20"),
        ("u_D_L19", r"$+u_D$@L19"),
        ("EXP_neg_uB", r"$-u_B$@L20 (exp.)"),
    ]
    y = np.arange(len(arms))[::-1]
    h = 0.34

    def _arm_stats(doc, key):
        if key == "EXP_neg_uB":
            e = doc["natural_transfer"]["exploratory"]["u_B_L20_minus_c_med"]["inference"]
            return e["estimate_tokens"], e["ci95_boot"], e["p_perm_two_sided"]
        c = doc["natural_transfer"]["components"][key]
        e = c["inference"]
        return e["estimate_tokens"], e["ci95_boot"], c["p_holm_k4"]

    g_est, g_lo, g_hi, g_p = [], [], [], []
    m_est, m_lo, m_hi, m_p = [], [], [], []
    for k, _ in arms:
        est, ci, pv = _arm_stats(GSM, k)
        g_est.append(est); g_lo.append(est - ci[0]); g_hi.append(ci[1] - est); g_p.append(pv)
        est2, ci2, pv2 = _arm_stats(MTH, k)
        m_est.append(est2); m_lo.append(est2 - ci2[0]); m_hi.append(ci2[1] - est2); m_p.append(pv2)

    ax1.axvspan(-12, 12, color="#EEEEEE", alpha=0.75, zorder=0, label=r"$|\Delta| < 12$ gate")
    ax1.axvline(0, color="black", lw=0.85)
    ax1.barh(y + h / 2, g_est, h, xerr=[g_lo, g_hi], capsize=2.5, color="#2E86AB", edgecolor="black", lw=0.55, label="GSM8K test (n=80)")
    ax1.barh(y - h / 2, m_est, h, xerr=[m_lo, m_hi], capsize=2.5, color="#E07A5F", edgecolor="black", lw=0.55, label="MATH test (n=60)")
    for yi, est, pv in zip(y, g_est, g_p):
        tag = f"{est:+.1f}*" if pv < 0.05 else f"{est:+.1f}"
        ax1.text(est, yi + h + 0.05, tag,
                 ha="center", va="bottom", fontsize=6.9,
                 fontweight="bold" if pv < 0.05 else "normal", color="#124E66")
    ax1.text(0.98, 0.97, "0/4 locked arms pass\n(both GSM8K & MATH)\nAccuracy preserved",
             transform=ax1.transAxes, ha="right", va="top", fontsize=7.0, fontweight="bold", color="#7A2E00",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF5EB", edgecolor="#E07A5F", lw=0.8))
    ax1.set_yticks(y)
    ax1.set_yticklabels([a[1] for a in arms], fontsize=8.3)
    ax1.set_xlim(-46, 44)
    ax1.set_ylim(-0.62, len(arms) - 0.15)
    ax1.set_xlabel(r"Post-Candidate $\Delta\mathrm{RMST}_{512}$ (tokens, 95% CI)")
    ax1.set_title("B. Natural Causal Transfer (0/4 Pass)")
    ax1.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.94)
    ax1.grid(axis="x", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Emergent Cross-Family Scaling on #1a (C7 - C3)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 2])
    q4_1a = T4["models"]["Qwen/Qwen3-4B"]["behavior_D_confirm_1a_180x16"]["contrast_1a_C7_minus_C3"]
    q4_agg = q4_1a["estimate_tokens"]
    q4_ci = q4_1a["ci95_boot"]
    q4_fam = q4_1a["cross_family_homogeneity"]["family_means"]

    q8_1a = Q8B["coprimary_6_holm"]["1a_C7_minus_C3"]
    q8_agg = q8_1a["estimate_tokens"]
    q8_ci = q8_1a["ci95_boot"]
    q8_fam = q8_1a["cross_family_homogeneity"]["family_means"]

    r7_1a = B2["coprimary_6_holm"]["1a_C7_minus_C3"]
    r7_agg = r7_1a["estimate_tokens"]
    r7_ci = r7_1a["ci95_boot"]
    r7_fam = r7_1a["cross_family_homogeneity"]["family_means"]

    models = ["Qwen3-4B\n($D_{\\mathrm{conf}}$, fp16)", "Qwen3-8B\n($D_{\\mathrm{conf}}$, bf16)", "R1-7B\n($D_{\\mathrm{conf}}$, bf16)"]
    xm = np.arange(3)
    aggs = [q4_agg, q8_agg, r7_agg]
    errs = [
        [q4_agg - q4_ci[0], q8_agg - q8_ci[0], r7_agg - r7_ci[0]],
        [q4_ci[1] - q4_agg, q8_ci[1] - q8_agg, r7_ci[1] - r7_agg],
    ]
    bar_cols = ["#D62728", "#2E86AB", "#1B4965"]
    ax2.axhline(0, color="black", lw=0.9)
    ax2.bar(xm, aggs, width=0.52, yerr=errs, capsize=4, color=bar_cols, edgecolor="black", lw=0.7, alpha=0.85, zorder=2)

    # Overlay family-level markers (linear, inverse, modular)
    fam_styles = [
        ("linear_equation", "Linear eq.", "#FFD166", "o", -0.14),
        ("inverse_arithmetic", "Inverse arith.", "#06D6A0", "s", 0.0),
        ("modular_arithmetic", "Modular arith.", "#EF476F", "D", +0.14),
    ]
    fam_dicts = [q4_fam, q8_fam, r7_fam]
    for fkey, flbl, fcol, fmk, dx in fam_styles:
        fvals = [fd[fkey] for fd in fam_dicts]
        ax2.scatter(xm + dx, fvals, color=fcol, edgecolor="black", lw=0.6, s=46, marker=fmk, zorder=4, label=flbl)

    notes = [
        ("+12.2\n(p=0.999, FAIL)", +25.0, "#A01010"),
        ("-27.1***\n(3/3 neg.)", -42.5, "#124E66"),
        ("-61.8***\n(3/3 neg.)", -84.0, "#102E40"),
    ]
    for xi, (nt, y_pos, col) in enumerate(notes):
        ax2.text(xi, y_pos, nt, ha="center", va="center", fontsize=7.6, fontweight="bold", color=col)

    ax2.set_xticks(xm)
    ax2.set_xticklabels(models, fontsize=8.2)
    ax2.set_ylim(-94, 58)
    ax2.set_ylabel(r"Contrast #1a: $\Delta\mathrm{RMST}_{384}$ ($C_7 - C_3$, tokens)")
    ax2.set_title("C. Exploratory #1a Sign Reversal (Qwen3 4B vs. 8B)")
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Natural Benchmark Transfer (GSM8K & MATH, R1-7B bf16) and Exploratory Qwen3 #1a Sign Reversal (Zero Quantization; Precision per Model)",
                 fontsize=9.7, fontweight="bold", y=1.02)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"Fig6_natural_transfer_qwen3.{ext}")
    plt.close(fig)
    print("Saved Fig6_natural_transfer_qwen3.{pdf,png}")


if __name__ == "__main__":
    make_fig6()
