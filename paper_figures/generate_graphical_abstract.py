#!/usr/bin/env python3
"""
Generate a publication-grade Graphical Abstract for Neurocomputing (Elsevier):
  - Aspect ratio matching Elsevier spec (1328 x 531 px minimum @ 300 DPI -> 12.0 x 4.8 in -> 3600 x 1440 px)
  - Clean 4-panel left-to-right visual flow with 100% verified ground-truth numbers
  - Saves both 300-DPI PNG and vector PDF for Elsevier Editorial Manager upload
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent
OUT_PNG = OUT_DIR / "Graphical_Abstract.png"
OUT_PDF = OUT_DIR / "Graphical_Abstract.pdf"

NAVY = "#163A5F"
TEAL = "#1B7A78"
CORAL = "#C0392B"
AMBER = "#C27803"
SLATE = "#334155"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"


def draw_panel(ax, x, y, w, h, title, header_color, step_tag):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor=LIGHT_BG, edgecolor=header_color, linewidth=1.6, zorder=1
    )
    ax.add_patch(box)
    hdr = FancyBboxPatch(
        (x, y + h - 0.145), w, 0.145,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor=header_color, edgecolor=header_color, linewidth=1.0, zorder=2
    )
    ax.add_patch(hdr)
    ax.text(
        x + 0.016, y + h - 0.042, step_tag,
        fontsize=8.3, fontweight="bold", color="#E2E8F0", va="top", ha="left", zorder=3
    )
    ax.text(
        x + 0.016, y + h - 0.088, title,
        fontsize=10.2, fontweight="bold", color="#FFFFFF", va="top", ha="left", zorder=3
    )


def draw_arrow(ax, x1, x2, y):
    arr = FancyArrowPatch(
        (x1, y), (x2, y),
        arrowstyle="-|>,head_length=6.5,head_width=4.0",
        color=NAVY, linewidth=2.0, zorder=4
    )
    ax.add_patch(arr)


def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(12.4, 4.95), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Top Title Banner
    ax.text(
        0.5, 0.955,
        "Beyond the Verdict Gate: Dissecting Large Reasoning Model Termination",
        fontsize=13.5, fontweight="bold", color=NAVY, ha="center", va="top"
    )
    ax.text(
        0.5, 0.900,
        "Prospectively Specified, Zero-Quantization (bf16/fp16/fp32) Study  |  5 Qwen-Family LRMs  |  138,240 Held-Out Rollouts  |  GSM8K & MATH",
        fontsize=8.6, color=SLATE, ha="center", va="top"
    )

    y0, h = 0.085, 0.76
    w = 0.218
    xs = [0.018, 0.266, 0.514, 0.762]

    # Panel 1: Orthogonalized Factorial Design
    draw_panel(ax, xs[0], y0, w, h, "Orthogonalized Design", NAVY, "STEP 1  |  L1 BEHAVIOR")
    p1_x = xs[0] + 0.014
    ax.text(p1_x, y0 + 0.565, "4 Decoupled Factors (0-tok diff):", fontsize=8.4, fontweight="bold", color=NAVY)
    factors = [
        (r"$C_{\mathrm{cons}}$", "Local candidate consistency"),
        (r"$D_{\mathrm{arith}}$", "Derivation arithmetic truth"),
        (r"$S_{\mathrm{verd}}$", "Explicit verdict (pass/fail)"),
        (r"$B_{\mathrm{sub}}$", "Substantive vs. sham check"),
    ]
    for idx, (k, desc) in enumerate(factors):
        yy = y0 + 0.505 - idx * 0.068
        badge = FancyBboxPatch((p1_x, yy - 0.022), 0.055, 0.044, boxstyle="round,pad=0.004,rounding_size=0.008", facecolor="#E0ECFF", edgecolor=NAVY, linewidth=0.8, zorder=3)
        ax.add_patch(badge)
        ax.text(p1_x + 0.0275, yy, k, fontsize=8.0, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)
        ax.text(p1_x + 0.063, yy, desc, fontsize=7.6, color=SLATE, ha="left", va="center", zorder=4)

    ax.plot([p1_x, xs[0] + w - 0.014], [y0 + 0.245, y0 + 0.245], color=BORDER, linewidth=1.0, zorder=3)
    ax.text(p1_x, y0 + 0.215, r"Held-Out $D_{\mathrm{confirm}}$ (R1-7B):", fontsize=8.2, fontweight="bold", color=NAVY)
    ax.text(p1_x, y0 + 0.165, "• Verdict (#3): −164.2 tok***", fontsize=7.8, color=SLATE)
    ax.text(p1_x, y0 + 0.118, "• Subst. (#1a): −61.8 tok***", fontsize=7.8, color=SLATE)
    ax.text(p1_x, y0 + 0.070, r"• $D_{\mathrm{arith}}$ (2×2): ≤ 4.5 tok (TOST)", fontsize=7.8, fontweight="bold", color=TEAL)
    ax.text(p1_x, y0 + 0.024, r"  ($\mathrm{RMST}_{384}$ +1.1; $\mathrm{RMST}_{256}$ +2.5*)", fontsize=7.1, color="#64748B")

    # Panel 2: Probe Adjudication
    draw_panel(ax, xs[1], y0, w, h, "Probe Adjudication", TEAL, "STEP 2  |  L2 REPRESENTATIONS")
    p2_x = xs[1] + 0.014
    ax.text(p2_x, y0 + 0.565, r"Naive Truth Probe ($y_t$) Inverts:", fontsize=8.3, fontweight="bold", color=CORAL)

    # Mini horizontal bar comparison inside Panel 2
    bars2 = [
        ("Fixed deriv. OOD", 1.000, TEAL, "0.997–1.000"),
        ("Conflict transfer", 0.012, CORAL, "0.000–0.012"),
        (r"Orthog. $D_{\mathrm{arith}}$", 0.846, NAVY, "0.769→0.846"),
    ]
    for idx, (lbl, val, col, vtxt) in enumerate(bars2):
        yy = y0 + 0.495 - idx * 0.095
        ax.text(p2_x, yy + 0.025, lbl, fontsize=7.5, color=SLATE, fontweight="bold")
        ax.text(xs[1] + w - 0.014, yy + 0.025, vtxt, fontsize=7.5, color=col, fontweight="bold", ha="right")
        bg_bar = FancyBboxPatch((p2_x, yy - 0.016), w - 0.028, 0.028, boxstyle="round,pad=0.002,rounding_size=0.006", facecolor="#E2E8F0", edgecolor="none", zorder=3)
        ax.add_patch(bg_bar)
        fg_w = max(0.010, (w - 0.028) * val)
        fg_bar = FancyBboxPatch((p2_x, yy - 0.016), fg_w, 0.028, boxstyle="round,pad=0.002,rounding_size=0.006", facecolor=col, edgecolor="none", zorder=4)
        ax.add_patch(fg_bar)

    ax.plot([p2_x, xs[1] + w - 0.014], [y0 + 0.245, y0 + 0.245], color=BORDER, linewidth=1.0, zorder=3)
    ax.text(p2_x, y0 + 0.205, "Consistent Across 3 Models:", fontsize=8.2, fontweight="bold", color=NAVY)
    ax.text(p2_x, y0 + 0.152, r"• $\cos(y_t, C_{\mathrm{cons}}) = +0.79$ (L15–20)", fontsize=7.6, color=SLATE)
    ax.text(p2_x, y0 + 0.102, "• Synthetic sham probes reflect", fontsize=7.6, color=SLATE)
    ax.text(p2_x, y0 + 0.064, "  local consistency, not truth.", fontsize=7.6, fontweight="bold", color=CORAL)
    ax.text(p2_x, y0 + 0.020, r"• $D_{\mathrm{arith}}$ orthogonal ($|\cos| \leq 0.04$)", fontsize=7.4, color="#64748B")

    # Panel 3: AtP Hub & Single-Step Proxy Illusion
    draw_panel(ax, xs[2], y0, w, h, "Single-Step Proxy Illusion", CORAL, "STEP 3  |  L2→L3 CAUSALITY")
    p3_x = xs[2] + 0.014
    ax.text(p3_x, y0 + 0.565, "28-Layer AtP (12/12, ρ ≥ 0.865):", fontsize=8.2, fontweight="bold", color=NAVY)
    ax.text(p3_x, y0 + 0.515, "• R1-7B late MLPs (21,22,27): 11.3× hub", fontsize=7.4, color=SLATE)
    ax.text(p3_x, y0 + 0.472, "• Disjoint heads: Sub 4H / Cons 4H", fontsize=7.6, color=SLATE)

    # Sharp Contrast Box: Single-Step vs Multi-Step
    b_top = FancyBboxPatch((p3_x, y0 + 0.340), w - 0.028, 0.098, boxstyle="round,pad=0.005,rounding_size=0.010", facecolor="#ECFDF5", edgecolor=TEAL, linewidth=1.1, zorder=3)
    ax.add_patch(b_top)
    ax.text(p3_x + 0.008, y0 + 0.412, "Single-Step Proxies Pass:", fontsize=7.7, fontweight="bold", color=TEAL, zorder=4)
    ax.text(p3_x + 0.008, y0 + 0.365, r"L27 DD $p=0.0002$ | $\Delta_{\mathrm{stop}}$ +68–106%", fontsize=7.4, color=SLATE, zorder=4)

    b_bot = FancyBboxPatch((p3_x, y0 + 0.212), w - 0.028, 0.098, boxstyle="round,pad=0.005,rounding_size=0.010", facecolor="#FEF2F2", edgecolor=CORAL, linewidth=1.1, zorder=3)
    ax.add_patch(b_bot)
    ax.text(p3_x + 0.008, y0 + 0.284, "No On-Target Confirmed Shift:", fontsize=7.5, fontweight="bold", color=CORAL, zorder=4)
    ax.text(p3_x + 0.008, y0 + 0.236, "Linear +12.3 (p=0.14) | MLP3 +6.0", fontsize=7.4, color=SLATE, zorder=4)

    ax.text(p3_x, y0 + 0.155, "Proposed Mechanism & Lesson:", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.text(p3_x, y0 + 0.105, "• Consistent with re-reading the", fontsize=7.5, color=SLATE)
    ax.text(p3_x, y0 + 0.068, "  unedited prefix KV cache.", fontsize=7.5, color=SLATE)
    ax.text(p3_x, y0 + 0.024, "• Evaluate multi-step survival.", fontsize=7.5, fontweight="bold", color=CORAL)

    # Panel 4: Natural Transfer & Scaling
    draw_panel(ax, xs[3], y0, w, h, "Transfer & Qwen3 Shift", AMBER, "STEP 4  |  L4 ECOLOGICAL")
    p4_x = xs[3] + 0.014
    ax.text(p4_x, y0 + 0.565, "Zero-Shot Probes (Same Sample):", fontsize=8.1, fontweight="bold", color=NAVY)
    ax.text(p4_x, y0 + 0.515, r"• GSM8K: $S_{\mathrm{verd}}$ 0.866 (pref. 0.793)", fontsize=7.4, color=SLATE)
    ax.text(p4_x, y0 + 0.470, r"• MATH:  $C_{\mathrm{cons}}$ 0.942 (pref. 0.759)", fontsize=7.4, color=SLATE)
    ax.text(p4_x, y0 + 0.425, r"• $D_{\mathrm{arith}}$ near chance (0.40); overlapping CIs", fontsize=7.1, color="#64748B")

    ax.plot([p4_x, xs[3] + w - 0.014], [y0 + 0.388, y0 + 0.388], color=BORDER, linewidth=1.0, zorder=3)
    ax.text(p4_x, y0 + 0.352, "Exploratory Qwen3 #1a Shift:", fontsize=8.2, fontweight="bold", color=NAVY)

    # Mini scaling bars
    scale_rows = [
        ("Qwen3-4B (fp16)", "+12.2 tok", CORAL, 0.25),
        ("Qwen3-8B (bf16)", "−27.1 tok***", AMBER, 0.55),
        ("R1-7B (bf16)", "−61.8 tok***", TEAL, 0.95),
    ]
    for idx, (mname, txt, col, frac) in enumerate(scale_rows):
        yy = y0 + 0.286 - idx * 0.072
        ax.text(p4_x, yy + 0.018, mname, fontsize=7.4, fontweight="bold", color=SLATE)
        ax.text(xs[3] + w - 0.014, yy + 0.018, txt, fontsize=7.4, fontweight="bold", color=col, ha="right")
        bar = FancyBboxPatch((p4_x, yy - 0.018), (w - 0.028) * frac, 0.024, boxstyle="round,pad=0.002,rounding_size=0.006", facecolor=col, edgecolor="none", zorder=4)
        ax.add_patch(bar)

    ax.text(p4_x, y0 + 0.068, "Transparent Confound Audits:", fontsize=7.7, fontweight="bold", color=NAVY)
    ax.text(p4_x, y0 + 0.025, "PPL (2.8 vs 54.0) | 0/6 Homog. | Power", fontsize=7.2, color="#64748B")

    # Connecting arrows
    for i in range(3):
        draw_arrow(ax, xs[i] + w + 0.004, xs[i + 1] - 0.004, y0 + h * 0.45)

    # Bottom footer
    ax.text(
        0.5, 0.032,
        "Zhu & He (Neurocomputing)  •  Code, probes, analysis plan, and raw rollouts: https://github.com/masterzz/beyond-the-verdict-gate",
        fontsize=7.6, color="#64748B", ha="center", va="center", style="italic"
    )

    fig.savefig(OUT_PNG, dpi=300, facecolor="#FFFFFF")
    fig.savefig(OUT_PDF, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Generated Graphical Abstract: {OUT_PNG.name} ({OUT_PNG.stat().st_size:,} B) & {OUT_PDF.name} ({OUT_PDF.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
