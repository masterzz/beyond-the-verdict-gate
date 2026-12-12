#!/usr/bin/env python3
"""
Generate Publication-Grade Figure 5: Held-Out D_confirm L3 Causal Validation
(DeepSeek-R1-Distill-Qwen-7B, bf16 zero-quantization):
  Panel A: Non-circular L=27 Double Dissociation (u_B@L20 vs u_D@L19, Holm p=0.0002, both off-target TOST pass!)
  Panel B: 3x3 Circuit Triple-Dissociation on Single-Step Delta_stop (% gap recovered, 67.6% / 106.3%, p=0.0002)
  Panel C: The Single-Step Proxy Illusion (v4.9 Case 8) — same 3x3 circuits + linear steering + EAB on true RMST_384!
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
L3 = json.loads((ROOT / "phase2_confirm" / "results" / "l3" / "l3_summary_D_confirm_tier4a.json").read_text(encoding="utf-8"))
OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def make_fig5() -> None:
    fig = plt.figure(figsize=(16.6, 4.85))
    gs = GridSpec(1, 5, width_ratios=[1.02, 0.18, 1.02, 0.54, 1.48], wspace=0.14)

    # ------------------------------------------------------------------
    # Panel A: Non-Circular L=27 Double Dissociation (D_confirm, N=40)
    # ------------------------------------------------------------------
    ax0 = fig.add_subplot(gs[0, 0])
    se = L3["double_dissociation"]["standardized_effects"]
    x = np.arange(2)
    w = 0.34
    z2_vals = [se["u_B_L20"]["Z2_B_probe"]["std_mean"], se["u_D_L19"]["Z2_B_probe"]["std_mean"]]
    z2_hi = [se["u_B_L20"]["Z2_B_probe"]["ci95"][1], se["u_D_L19"]["Z2_B_probe"]["ci95"][1]]
    z2_err = [
        [z2_vals[0] - se["u_B_L20"]["Z2_B_probe"]["ci95"][0], z2_vals[1] - se["u_D_L19"]["Z2_B_probe"]["ci95"][0]],
        [z2_hi[0] - z2_vals[0], z2_hi[1] - z2_vals[1]],
    ]
    z1_vals = [se["u_B_L20"]["Z1_D_probe"]["std_mean"], se["u_D_L19"]["Z1_D_probe"]["std_mean"]]
    z1_hi = [se["u_B_L20"]["Z1_D_probe"]["ci95"][1], se["u_D_L19"]["Z1_D_probe"]["ci95"][1]]
    z1_err = [
        [z1_vals[0] - se["u_B_L20"]["Z1_D_probe"]["ci95"][0], z1_vals[1] - se["u_D_L19"]["Z1_D_probe"]["ci95"][0]],
        [z1_hi[0] - z1_vals[0], z1_hi[1] - z1_vals[1]],
    ]

    ax0.axhspan(-0.25, 0.25, color="#DDDDDD", alpha=0.45, label=r"Off-target TOST ($\pm 0.25$)")
    b1 = ax0.bar(x - w / 2, z2_vals, w, yerr=z2_err, capsize=3, color="#2E86AB", edgecolor="black", lw=0.6, label=r"$Z_2$: $B_{\mathrm{sub}}$ probe (L27)")
    b2 = ax0.bar(x + w / 2, z1_vals, w, yerr=z1_err, capsize=3, color="#2CA02C", edgecolor="black", lw=0.6, label=r"$Z_1$: $D_{\mathrm{arith}}$ probe (L27)")
    ax0.axhline(0, color="black", lw=0.8)
    for bars, highs in ((b1, z2_hi), (b2, z1_hi)):
        for b, hi in zip(bars, highs):
            v = b.get_height()
            ax0.text(b.get_x() + b.get_width() / 2, max(v, hi) + 0.032, f"{v:+.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax0.text(0.97, 0.96, "Both cross-interactions:\n$p_{\\mathrm{Holm}} = 0.0002$\nBoth off-target TOST: PASS",
             transform=ax0.transAxes, ha="right", va="top", fontsize=7.4, fontweight="bold", color="#1A5E1A",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#EDF9ED", edgecolor="#2CA02C", lw=0.85))
    ax0.set_xticks(x)
    ax0.set_xticklabels([r"$+c_{\mathrm{med}} u_B$" + "\n(L20)", r"$+c_{\mathrm{med}} u_D$" + "\n(L19)"], fontsize=8.6)
    ax0.set_ylim(-0.08, 1.48)
    ax0.set_ylabel(r"Standardized L27 Shift ($\tau / S_j$, $D_{\mathrm{disc}}$ IQR)")
    ax0.set_title("A. L27 Causal Double Dissociation")
    ax0.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.2, frameon=True, framealpha=0.92)
    ax0.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: 3x3 Discrete Circuit Single-Step Delta_stop Recovery (%)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 2])
    circs = ["Circuit_Sub_4H", "Circuit_Cons_4H", "Circuit_Verd_MLP3"]
    circ_lbls = ["Sub 4H\n(L19–27)", "Cons 4H\n(L18–20)", "Verd MLP3\n(L21,22,27)"]
    pairs = ["1a_C7_to_C3", "3_C3_to_C4", "4_C3_to_C5"]
    pair_lbls = ["#1a\n(C7→C3)", "#3\n(C3→C4)", "#4\n(C3→C5)"]

    ds_mat = np.array([[L3["circuit_delta_stop_triple_dissociation"][c][p]["pct_gap_recovered"] for p in pairs] for c in circs])
    ds_p = np.array([[L3["circuit_delta_stop_triple_dissociation"][c][p]["p_perm"] for p in pairs] for c in circs])
    im = ax1.imshow(ds_mat, cmap="RdBu_r", vmin=-110, vmax=110, aspect="auto")
    ax1.set_xticks(range(3)); ax1.set_xticklabels(pair_lbls, fontsize=8.3)
    ax1.set_yticks(range(3)); ax1.set_yticklabels(circ_lbls, fontsize=8.3)
    for i in range(3):
        for j in range(3):
            v = ds_mat[i, j]
            pv = ds_p[i, j]
            star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
            tc = "white" if abs(v) > 58 else "black"
            ax1.text(j, i, f"{v:+.1f}%\n{star}", ha="center", va="center", fontsize=8.3,
                     fontweight="bold" if star else "normal", color=tc)
    ax1.set_title(r"B. Single-Step $\Delta_{\mathrm{stop}}$ Recovery ($N=40$)")
    pos1 = ax1.get_position()
    cax = fig.add_axes([pos1.x1 + 0.010, pos1.y0, 0.012, pos1.height])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("% of clean gap recovered", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.8)

    # ------------------------------------------------------------------
    # Panel C: True Multi-Step RMST_384 Shifts (Single-Step Proxy Illusion!)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 4])
    rm_rows = [
        ("Verd MLP3: C7→C3", L3["circuit_triple_dissociation"]["Circuit_Verd_MLP3"]["1a_C7_to_C3"]["shift"], "#2E86AB", "p=0.056"),
        ("Verd MLP3: C3→C4*", L3["circuit_triple_dissociation"]["Circuit_Verd_MLP3"]["3_C3_to_C4"]["shift"], "#D62728", "p=0.58 (ns)"),
        ("Sub 4H: C3→C4 (off)", L3["circuit_triple_dissociation"]["Circuit_Sub_4H"]["3_C3_to_C4"]["shift"], "#B56576", "p=0.020*"),
        ("Sub 4H: C7→C3", L3["circuit_triple_dissociation"]["Circuit_Sub_4H"]["1a_C7_to_C3"]["shift"], "#9B9B9B", "p=0.91"),
        ("Cons 4H: C3→C5*", L3["circuit_triple_dissociation"]["Circuit_Cons_4H"]["4_C3_to_C5"]["shift"], "#9B9B9B", "p=0.50 (ns)"),
        (r"Lin. $+u_B$@L20 (C3)", L3["obs_suf_shift"], "#E07A5F", "p=0.14 (wrong sign)"),
        (r"Lin. $-u_B$@L20 (C7)", L3["obs_nec_shift"], "#E07A5F", "p=0.13 (0% gib.)"),
        (r"Lin. $-u_S$@L20 (C3)", L3["aux_directions_rmst"]["u_S_L20"]["neg_shift"], "#FF7F0E", "right sign"),
        (r"Lin. $+u_D$@L19 (Ext-C)", L3["aux_directions_rmst"]["u_D_L19"]["pos_shift"], "#2CA02C", "right sign"),
        (r"Lin. $-u_D$@L19 (C3)", L3["aux_directions_rmst"]["u_D_L19"]["neg_shift"], "#2CA02C", "right sign"),
        (r"EAB $\beta=2.0$ (C3)", L3["eab_baselines"]["beta_2.0"]["shift_vs_c3"], "#9467BD", "Koh et al."),
    ]
    ys = np.arange(len(rm_rows))[::-1]
    vals = [r[1] for r in rm_rows]
    cols = [r[2] for r in rm_rows]
    ax2.barh(ys, vals, color=cols, edgecolor="black", lw=0.55, height=0.66)
    ax2.axvline(0, color="black", lw=0.9)
    for y, (lbl, v, _, note) in zip(ys, rm_rows):
        ha = "left" if v >= 0 else "right"
        off = 1.8 if v >= 0 else -1.8
        ax2.text(v + off, y, f"{v:+.1f} ({note})", ha=ha, va="center", fontsize=6.9,
                 fontweight="bold" if ("ns)" in note or "wrong" in note or "right" in note or "0.056" in note or "0.020" in note) else "normal")
    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in rm_rows], fontsize=7.8)
    ax2.set_xlim(-70, 76)
    ax2.set_xlabel(r"Behavioral $\Delta\mathrm{RMST}_{384}$ Shift (tokens)")
    ax2.set_title(r"C. Multi-Step $\mathrm{RMST}_{384}$: Single-Step Proxy Illusion")
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle(r"Held-Out $D_{\mathrm{confirm}}$ Causal Validation (R1-7B, bf16): L27 Double Dissociation and Single-Step $\Delta_{\mathrm{stop}}$ Recovery Yield No On-Target Multiplicity-Confirmed $\mathrm{RMST}_{384}$ Shifts",
                 fontsize=9.4, fontweight="bold", y=1.02)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"Fig5_causal_proxy_vs_rmst.{ext}")
    plt.close(fig)
    print("Saved Fig5_causal_proxy_vs_rmst.{pdf,png}")


if __name__ == "__main__":
    make_fig5()
