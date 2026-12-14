"""Experiment 04: Generate All Separated ESWA Publication-Grade Vector Figures (PDF + SVG).

Cleanly separates pure battery-grade lithium carbonate figures (Sections 3–4)
from the independent GFEX industrial silicon stress-test, attribution, and
boundary-adaptation figures (Section 5).

Outputs (both .pdf and .svg with STIXGeneral typography, 516 pt ESWA width):
  架构图/
    - Fig1_framework_main.{pdf,svg}
    - Fig1b_causal_timeline_alignment.{pdf,svg}
    - Fig5_framework_si_adapter.{pdf,svg}
  主干_碳酸锂/
    - Fig2_lc_frequencies.{pdf,svg}
    - Fig3_lc_tracking.{pdf,svg}
    - Fig4_lc_horizon.{pdf,svg}
    - Fig5_lc_assembly.{pdf,svg}
    - Fig6_lc_compute.{pdf,svg}
    - Fig7_lc_example.{pdf,svg}
  泛化边界_工业硅SI/
    - Fig8_si_boundary_horizon.{pdf,svg}
    - Fig9_si_tracking_compare.{pdf,svg}
    - Fig10_si_attribution_breakdown.{pdf,svg}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_LC = ROOT / "实验结果/主干_碳酸锂"
RES_SI = ROOT / "实验结果/泛化边界_工业硅SI"
FIG_ARCH = ROOT / "矢量图表/架构图"
FIG_LC = ROOT / "矢量图表/主干_碳酸锂"
FIG_SI = ROOT / "矢量图表/泛化边界_工业硅SI"
for d in (FIG_ARCH, FIG_LC, FIG_SI):
    d.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "pdf.fonttype": 42,
    "svg.fonttype": "path",
    "svg.hashsalt": "df_amef_pro_v1",
    "axes.unicode_minus": False,
})

# Cohesive Elsevier publication palette
INK = "#161b21"
NAVY = "#175a80"
TEAL = "#2b7a64"
ORANGE = "#b8561e"
RED = "#a8322d"
SLATE = "#586978"
LIGHT_BG = "#eef5f9"
LIGHT_TEAL = "#edf6f3"
LIGHT_ORG = "#fcf2ec"
LIGHT_GRAY = "#f4f6f8"
GRID = "#dfe5ea"
W_IN = 516.0 / 72.0  # 7.167 in (Elsevier double-column width)


def save_vec(fig: plt.Figure, directory: Path, stem: str) -> None:
    for ext in ("pdf", "svg"):
        fig.savefig(
            directory / f"{stem}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.06,
            metadata={"Creator": "DF-AMEF Pro study"},
        )
    plt.close(fig)
    print(f"  [Saved] {directory.name}/{stem}.{{pdf,svg}}", flush=True)


def draw_box(ax, x, y, w, h, title, body="", *, fc=LIGHT_BG, ec=NAVY, lw=1.0, title_color=NAVY, fontsize=7.3, ls="-"):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
    )
    ax.add_patch(rect)
    if body:
        ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=fontsize - 0.85, color=INK, linespacing=1.18, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, linespacing=1.15, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.0, ls="-"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0),
        zorder=5,
    )


# ---------------------------------------------------------------------------
# Fig 1: Pure Lithium Carbonate Main Architecture (Strict Zero-Leakage Design)
# ---------------------------------------------------------------------------
def plot_fig1_framework_main() -> None:
    fig, ax = plt.subplots(figsize=(W_IN, 4.35))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header banner
    ax.text(0.5, 0.972, "DF-AMEF Core Architecture — Battery-Grade Lithium Carbonate (Strict Causal 17:00 CST Cutoff)",
            ha="center", va="center", fontsize=8.7, fontweight="bold", color=INK)

    # Vertical red causal cutoff barrier separating intraday data freeze from modeling
    ax.plot([0.207, 0.207], [0.115, 0.925], color=RED, lw=1.25, ls=(0, (4, 2)), zorder=6)
    ax.text(0.207, 0.938, "17:00 CST Causal Wall (t)", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=RED,
            bbox=dict(boxstyle="round,pad=0.16", fc="#fff3f2", ec=RED, lw=0.6), zorder=7)

    # Background track bands
    ax.add_patch(patches.FancyBboxPatch((0.435, 0.560), 0.552, 0.355, boxstyle="round,pad=0.01,rounding_size=0.02",
                                        fc="#f7fbfd", ec="#b9d4e3", lw=0.8, ls="--", zorder=1))
    ax.text(0.71, 0.896, "Track 1: Short-Horizon Point Pricing (T+1 to T+3) — Ungated Core",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=NAVY, zorder=2)

    ax.add_patch(patches.FancyBboxPatch((0.435, 0.115), 0.552, 0.415, boxstyle="round,pad=0.01,rounding_size=0.02",
                                        fc="#fdf9f6", ec="#e4c3ae", lw=0.8, ls="--", zorder=1))
    ax.text(0.71, 0.510, "Track 2: Longer-Horizon Probabilistic Assessment (T+4 to T+10)",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=ORANGE, zorder=2)

    # Left column: Intraday Time-Aligned Inputs & Strictly In-Window Preprocessing
    draw_box(ax, 0.012, 0.595, 0.180, 0.305, "Time-Aligned Inputs (<= t)",
             "12:00  Spot & grade quotes\n15:00  GFEX futures & curve\n16:30  Receipts, top-20, FX\nExact-maturity basis $b_{t,h}$\nNo global decomp / look-ahead",
             fc=LIGHT_GRAY, ec=SLATE, title_color=INK, fontsize=6.3)

    draw_box(ax, 0.012, 0.125, 0.180, 0.415, "Causal Dual-View Prep",
             "Expanding refit (every 20d)\nExact maturity: $s+h\\leq t_0$\nIn-window RobustScaling\nLinear: $|r|\\leq 0.99$ + QR rank\nTree: Full causal features\nZero full-sample leakage",
             fc=LIGHT_TEAL, ec=TEAL, title_color=TEAL, fontsize=6.3)

    draw_arrow(ax, 0.102, 0.595, 0.102, 0.540, SLATE)

    # Middle column: Stage 1 Experts (strictly exact-maturity trained)
    draw_box(ax, 0.222, 0.675, 0.184, 0.215, "T+1 Base Experts",
             "QR-pruned RidgeCV + GBDT\nTrain: $s+1\\leq t_0$\nMatured EWMA-MAE $u_{t,1}$",
             fc=LIGHT_BG, ec=NAVY, title_color=NAVY, fontsize=6.4)

    draw_box(ax, 0.222, 0.405, 0.184, 0.215, "Structural Basis Expert",
             "Exact-maturity RidgeCV\nTrain: $s+h\\leq t_0$; blend $\\tilde{b}_{t,h}$\nvia causal vol. rank $g_t$ ($e^{\\mathrm{basis}}_{t,h}$)",
             fc=LIGHT_BG, ec=NAVY, title_color=NAVY, fontsize=6.4)

    draw_box(ax, 0.222, 0.135, 0.184, 0.215, "Horizon-Specific Experts",
             "T+2..3: Direct HistGBDT\n(exact maturity $s+h\\leq t_0$)\nT+4..10: Basis mom. $e^{\\mathrm{mom}}_{t,h}$",
             fc=LIGHT_ORG, ec=ORANGE, title_color=ORANGE, fontsize=6.4)

    draw_arrow(ax, 0.192, 0.39, 0.222, 0.78, TEAL)
    draw_arrow(ax, 0.192, 0.34, 0.222, 0.51, TEAL)
    draw_arrow(ax, 0.192, 0.28, 0.222, 0.24, TEAL)

    # Track 1 boxes (Ungated, matured-error-only fusion)
    draw_box(ax, 0.452, 0.610, 0.222, 0.245, "Stage 2: Short-Track Fusion",
             "3 experts: $[u_{t,1},\\, e^{\\mathrm{basis}}_{t,h},\\, e^{\\mathrm{GBDT}}_{t,h}]$\nMatured errors ONLY ($s+h\\leq t$)\nEWMA-MAE (hl=12, W=50)",
             fc=LIGHT_BG, ec=NAVY, title_color=NAVY, fontsize=6.4)

    draw_box(ax, 0.710, 0.610, 0.260, 0.245, "Smooth Saturation & Spot Price",
             "Causal cap $c_{t,h}=\\max(0.06, 3\\sigma_t\\sqrt{h})$\n$\\widehat{S}_{t+h}=S_t\\exp(C_{c_{t,h}}(u_{t,h}))$\nDaily spot quotes (T+1 to T+3)",
             fc="#dcecf6", ec=NAVY, lw=1.25, title_color=NAVY, fontsize=6.4)

    draw_arrow(ax, 0.406, 0.78, 0.452, 0.76, NAVY)
    draw_arrow(ax, 0.406, 0.54, 0.452, 0.72, NAVY)
    draw_arrow(ax, 0.406, 0.28, 0.452, 0.67, NAVY)
    draw_arrow(ax, 0.674, 0.73, 0.710, 0.73, NAVY, lw=1.2)

    # Track 2 boxes (with explicit maturity tags)
    draw_box(ax, 0.452, 0.295, 0.184, 0.185, "Stage 2–3a/b: Vol-Bounded",
             "Base $B_{t,h}$ + residual Ridge\n(matured $s+h\\leq t_0-1$)\ncapped by $\\min(0.05,\\sigma_{20,t}\\sqrt{h})$",
             fc=LIGHT_ORG, ec=ORANGE, title_color=ORANGE, fontsize=6.0)

    draw_box(ax, 0.654, 0.295, 0.150, 0.185, "Stage 3c: Shock Router",
             "Spot–futures confirmation\nMatured routing weights\n($s+h\\leq t$) $\\rightarrow$ $\\mu_{t,h}$",
             fc=LIGHT_ORG, ec=ORANGE, title_color=ORANGE, fontsize=6.0)

    draw_box(ax, 0.824, 0.295, 0.148, 0.185, "Stage 4: KDE–Gauss",
             "Fast scale $s_{t,h}$ + 65/35\ncausal KDE–Gaussian\n(residuals $s\\leq t-h-1$)",
             fc=LIGHT_TEAL, ec=TEAL, title_color=TEAL, fontsize=6.0)

    draw_box(ax, 0.452, 0.130, 0.520, 0.125, "Coherent Multi-Threshold Outputs (T+4 to T+10)",
             "Six ordered return bands partitioned at 0%, $\\pm 5\\%$, and $\\pm 10\\%$\nCoherent directional and conditional magnitude probabilities",
             fc="#f9e6d8", ec=ORANGE, lw=1.2, title_color=ORANGE, fontsize=6.4)

    draw_arrow(ax, 0.406, 0.71, 0.452, 0.41, ORANGE)
    draw_arrow(ax, 0.406, 0.47, 0.452, 0.39, ORANGE)
    draw_arrow(ax, 0.406, 0.22, 0.452, 0.35, ORANGE)
    draw_arrow(ax, 0.636, 0.39, 0.654, 0.39, ORANGE)
    draw_arrow(ax, 0.804, 0.39, 0.824, 0.39, TEAL)
    draw_arrow(ax, 0.898, 0.295, 0.898, 0.255, ORANGE, lw=1.2)

    # Bottom Zero-Leakage Verification Audit Strip (2 clean lines inside box)
    ax.add_patch(patches.FancyBboxPatch((0.012, 0.012), 0.975, 0.078, boxstyle="round,pad=0.008,rounding_size=0.014",
                                        fc="#fff7f6", ec=RED, lw=0.85, zorder=3))
    ax.text(0.5, 0.051,
            "Executable Zero-Leakage Audit (verify.py, atol = 1e-11):\n"
            "[1] Chronological truncation @ 2025-11-19 (238 origins exact)   |   "
            "[2] Adversarial future shock @ 2026-06-30 (Spot x1.17, Fut x0.86; 385 origins exact)",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color=RED, linespacing=1.22, zorder=4)

    save_vec(fig, FIG_ARCH, "Fig1_framework_main")


# ---------------------------------------------------------------------------
# Fig 1b: Dedicated Causal Temporal Alignment & Exact-Maturity Protocol Diagram
# ---------------------------------------------------------------------------
def plot_fig1b_causal_timeline() -> None:
    fig = plt.figure(figsize=(W_IN, 4.15))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.55], hspace=0.38)

    # --- Panel (a): Intraday Information Cutoff Timeline on Origin Day t ---
    ax0 = fig.add_subplot(gs[0])
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.axis("off")
    ax0.text(0.0, 0.95, "(a) Intraday real-time information alignment on forecast origin day t (China Standard Time)",
             ha="left", va="center", fontsize=8.0, fontweight="bold", color=INK)

    # Timeline axis
    ax0.plot([0.04, 0.96], [0.46, 0.46], color=SLATE, lw=1.6, zorder=2)
    # Forbidden future region
    ax0.add_patch(patches.Rectangle((0.68, 0.14), 0.28, 0.68, facecolor="#fceceb", edgecolor=RED,
                                    lw=0.8, hatch="///", alpha=0.55, zorder=1))
    ax0.plot([0.68, 0.68], [0.08, 0.86], color=RED, lw=1.6, ls="--", zorder=5)
    ax0.text(0.82, 0.67, "Masked Future Zone\n($t+1 \\ldots t+10$)\nStrictly inaccessible",
             ha="center", va="center", fontsize=6.6, fontweight="bold", color=RED,
             bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=RED, lw=0.6), zorder=6)

    milestones = [
        (0.11, "12:00", "Spot & grade\nquotes ($S_t$)", NAVY),
        (0.30, "15:00", "GFEX futures close,\ncurve & matched $F_{t,h}$", NAVY),
        (0.50, "16:30", "Warehouse receipts,\ntop-20 net & USD/CNY", TEAL),
        (0.68, "17:00", "CUTOFF:\nFeature freeze &\nforecast issuance", RED),
    ]
    for mx, tm, desc, col in milestones:
        ax0.scatter(mx, 0.46, s=55, color=col, zorder=6)
        pill = dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88) if tm == "17:00" else None
        ax0.text(mx, 0.60, tm, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col, bbox=pill, zorder=7)
        ax0.text(mx, 0.34, desc, ha="center", va="top", fontsize=6.4, color=INK, linespacing=1.15, bbox=pill, zorder=7)

    # --- Panel (b): Multi-Horizon Exact-Maturity Training, Weighting & KDE Matrix ---
    ax1 = fig.add_subplot(gs[1])
    ax1.set_xlim(-16.5, 11.5)
    ax1.set_ylim(-0.7, 4.7)

    horizons = [
        (3, "h = 1  (T+1)", 1, "Train & score: s <= t-1;  KDE: n/a (Track 1)"),
        (2, "h = 3  (T+3)", 3, "Train & score: s <= t-3;  in-flight [t-2, t-1] masked"),
        (1, "h = 4  (T+4)", 4, "Train/score: s <= t-4;  KDE residuals: s <= t-5"),
        (0, "h = 10 (T+10)", 10, "Train/score: s <= t-10; KDE residuals: s <= t-11"),
    ]

    # Shade future target region (> 0)
    ax1.axvspan(0, 11.5, color="#f6f8fa", zorder=0)
    ax1.axvline(0, color=RED, lw=1.5, ls="--", zorder=5)
    ax1.text(0.25, 4.42, "Origin t\n(17:00 CST)", ha="left", va="top", fontsize=6.6, fontweight="bold", color=RED)

    for y_pos, h_lbl, h_val, note in horizons:
        # Matured & eligible origins: [-16, -h_val]
        ax1.barh(y_pos, width=16.0 - h_val, left=-16.0, height=0.52,
                 color="#d7ece6", edgecolor=TEAL, lw=0.85, zorder=3)
        lbl_m = f"Matured (s+{h_val}≤t)" if h_val >= 10 else f"Matured & eligible (s + {h_val} ≤ t)"
        ax1.text(-15.75, y_pos, lbl_m,
                 ha="left", va="center", fontsize=5.95, color=TEAL, fontweight="bold", zorder=4)

        # In-flight unrealized origins: [-h_val, 0] — STRICTLY MASKED!
        ax1.barh(y_pos, width=h_val, left=-h_val, height=0.52,
                 color="#fceceb", edgecolor=RED, lw=0.8, hatch="////", zorder=3)
        if h_val >= 3:
            ax1.text(-h_val / 2.0, y_pos, "Masked\n(unrealized)", ha="center", va="center",
                     fontsize=5.7, color=RED, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82), zorder=4)

        # Target forecast span from origin t: [0, h_val]
        ax1.barh(y_pos, width=h_val, left=0.0, height=0.34,
                 color="#dcecf6" if h_val <= 3 else "#f9e6d8",
                 edgecolor=NAVY if h_val <= 3 else ORANGE, lw=0.9, zorder=3)
        ax1.text(h_val + 0.25, y_pos, f"Target t+{h_val}", ha="left", va="center",
                 fontsize=6.2, fontweight="bold", color=NAVY if h_val <= 3 else ORANGE, zorder=4)

    ax1.set_yticks([0, 1, 2, 3])
    ax1.set_yticklabels(["h = 10", "h = 4", "h = 3", "h = 1"], fontsize=7.4, fontweight="bold")
    ax1.set_xticks([-15, -10, -5, -3, -1, 0, 1, 3, 4, 10])
    ax1.set_xticklabels(["t-15", "t-10", "t-5", "t-3", "t-1", "t", "t+1", "t+3", "t+4", "t+10"], fontsize=6.8)
    ax1.set_xlabel("Relative trading sessions around forecast origin t", fontsize=7.5)
    ax1.set_title("(b) Horizon-specific exact-maturity protocol preventing multi-step target overlap leakage",
                  loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)
    ax1.grid(axis="x", color=GRID, lw=0.45, zorder=0)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # Compact legend at top-left of panel b
    legend_handles = [
        patches.Patch(fc="#d7ece6", ec=TEAL, lw=0.8, label="Matured origins (training, EWMA-MAE weights & KDE residuals)"),
        patches.Patch(fc="#fceceb", ec=RED, lw=0.8, hatch="////", label="In-flight origins (target > t, strictly masked)"),
    ]
    ax1.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.0, 0.99),
               ncol=1, fontsize=6.3, frameon=True, facecolor="white", edgecolor=GRID)

    save_vec(fig, FIG_ARCH, "Fig1b_causal_timeline_alignment")


# ---------------------------------------------------------------------------
# Fig 5 (Section 5 Architecture): Boundary Discovery -> Attribution -> Adapter
# ---------------------------------------------------------------------------
def plot_fig5_si_adapter_arch() -> None:
    fig, ax = plt.subplots(figsize=(W_IN, 2.35))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "Section 5: Cross-Commodity Boundary Discovery, Diagnostic Attribution & Optional Sticky-Quote Adapter",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)

    draw_box(ax, 0.015, 0.18, 0.205, 0.64, "1. Unadapted Transfer\n(GFEX Sister Contract SI)",
             "Pure LC DF-AMEF Core\n(no retuning, no gate)\n\nLong Track: Robust\n(RPS 0.04251, #1)\nShort Track: Boundary\n(MAPE 0.3329% > RW)",
             fc=LIGHT_BG, ec=NAVY, title_color=NAVY, fontsize=6.9)

    draw_box(ax, 0.265, 0.18, 0.225, 0.64, "2. Mechanism Diagnosis\n(Same-Calendar 224d)",
             "SI flat rate: 78.72%\n(529/672 exact flat)\nvs. LC 0.60%–1.04%\n\n519/529 flat SI pairs:\nsame-contract futures\nstill move (med 0.78%)",
             fc=LIGHT_ORG, ec=ORANGE, title_color=ORANGE, fontsize=6.9)

    draw_box(ax, 0.535, 0.18, 0.225, 0.64, "3. Proof-of-Concept\nSticky-Quote Adapter",
             "L1 50% median breakdown:\n$\\gamma^{\\mathrm{flat}}_{t,h}=\\min(1,2p^{\\mathrm{flat}}_{t,h})$\n$\\alpha_{t,h}=(1-\\gamma)+\\gamma\\hat{\\alpha}_{t,h}$\n\nSI MAPE: 0.3329% $\\rightarrow$\n0.2956% (-11.2%, p=0.0002)",
             fc=LIGHT_TEAL, ec=TEAL, lw=1.25, title_color=TEAL, fontsize=6.9)

    draw_box(ax, 0.805, 0.18, 0.18, 0.64, "4. Research Outlook\n(Future Work)",
             "Jointly model quote-\nrevision probability +\nconditional move size\n\nProspective blind tests\non unseen exchanges\n& multi-PRA quotes",
             fc=LIGHT_GRAY, ec=SLATE, ls="--", title_color=INK, fontsize=6.9)

    draw_arrow(ax, 0.220, 0.50, 0.265, 0.50, ORANGE, lw=1.2)
    draw_arrow(ax, 0.490, 0.50, 0.535, 0.50, TEAL, lw=1.2)
    draw_arrow(ax, 0.760, 0.50, 0.805, 0.50, SLATE, lw=1.1, ls="--")

    ax.text(0.5, 0.06, "Note: The sticky-quote adapter is strictly decoupled from the main lithium carbonate specification and evaluated as a post-diagnostic regime extension.",
            ha="center", va="center", fontsize=6.7, style="italic", color=SLATE)

    save_vec(fig, FIG_ARCH, "Fig5_framework_si_adapter")


# ---------------------------------------------------------------------------
# Fig 2: Pure Lithium Carbonate Return Frequencies (4-10d)
# ---------------------------------------------------------------------------
def plot_fig2_lc_frequencies() -> None:
    cats = ["< -10%", "-10% to -5%", "-5% to 0%", "Unchanged", "0% to +5%", "+5% to +10%", "> +10%"]
    colors = ["#1b4f72", "#2e86c1", "#85c1e9", "#aab7b8", "#f5cba7", "#dc7633", "#a04000"]

    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.35), sharey=True)
    for ax, (m, title) in zip(axs, [("LZ", "Lonzhong battery-grade lithium carbonate"), ("Wind", "Wind battery-grade lithium carbonate")]):
        ckpt = dict(np.load(ROOT / "核验" / f"modelv1.0_{m}.npz"))
        r = ckpt["r"][ckpt["test"]].ravel()
        r = r[np.isfinite(r)].round(12)
        n = len(r)
        counts = [
            np.sum(r < -0.10),
            np.sum((r >= -0.10) & (r < -0.05)),
            np.sum((r >= -0.05) & (r < 0.0)),
            np.sum(r == 0.0),
            np.sum((r > 0.0) & (r <= 0.05)),
            np.sum((r > 0.05) & (r <= 0.10)),
            np.sum(r > 0.10),
        ]
        pcts = [100.0 * c / n for c in counts]
        bars = ax.bar(range(len(cats)), pcts, color=colors, edgecolor=INK, linewidth=0.45, width=0.68)
        for bar, pct, cnt in zip(bars, pcts, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, pct + 0.8, f"{pct:.1f}%", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cats, rotation=24, ha="right", fontsize=6.8)
        ax.set_title(title, fontsize=8.1, fontweight="bold", color=INK, pad=6)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 38)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ext_pct = 100.0 * (counts[0] + counts[-1]) / n
        ax.text(0.98, 0.92, f"n = {n:,} pairs\n|r| > 10%: {ext_pct:.1f}%\nFlat: {counts[3]} ({pcts[3]:.2f}%)",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.7,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=0.6))
    axs[0].set_ylabel("Share of 4–10 day pairs (%)", fontsize=7.8)
    fig.tight_layout(w_pad=1.2)
    save_vec(fig, FIG_LC, "Fig2_lc_frequencies")


# ---------------------------------------------------------------------------
# Fig 3: Pure Lithium Carbonate T+1 Tracking (Lonzhong + Wind ONLY)
# ---------------------------------------------------------------------------
def plot_fig3_lc_tracking() -> None:
    fig, axs = plt.subplots(2, 1, figsize=(W_IN, 3.85), sharex=True)
    for ax, (m, title) in zip(axs, [("LZ", "(a) Lonzhong lithium carbonate — T+1 spot forecast (MAPE = 1.36%)"),
                                    ("Wind", "(b) Wind lithium carbonate — T+1 spot forecast (MAPE = 1.67%)")]):
        ckpt = dict(np.load(ROOT / "核验" / f"modelv1.0_{m}.npz"))
        sel = ckpt["test"]
        dates = pd.to_datetime(ckpt["dates"][sel])
        y = ckpt["actual"][sel, 0]
        yhat = ckpt["short"][sel, 0]
        ax.fill_between(dates, y * 0.97, y * 1.03, color="#d7e8f2", alpha=0.85, label="±3% realized band")
        ax.plot(dates, y, color=INK, lw=1.05, label="Realized T+1 quote")
        ax.plot(dates, yhat, color=ORANGE, lw=0.95, ls="--", label="DF-AMEF (ungated core)")
        out_3 = np.abs(yhat / y - 1.0) > 0.03
        ax.scatter(dates[out_3], yhat[out_3], color=RED, s=11, zorder=5, label=f"|Error| > 3% ({int(out_3.sum())}/224)")
        ax.set_title(title, fontsize=8.0, fontweight="bold", loc="left", color=INK, pad=4)
        ax.set_ylabel("Price (10,000 CNY/t)", fontsize=7.6)
        ax.grid(True, color=GRID, lw=0.45)
        ax.legend(loc="upper left", ncol=4, fontsize=6.6, frameon=True, facecolor="white", edgecolor=GRID)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axs[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axs[-1].set_xlabel("Forecast origin date", fontsize=7.6)
    fig.tight_layout(h_pad=0.8)
    save_vec(fig, FIG_LC, "Fig3_lc_tracking")


# ---------------------------------------------------------------------------
# Fig 4: Pure Lithium Carbonate Horizon-by-Horizon Relative Gain vs Best External
# ---------------------------------------------------------------------------
def plot_fig4_lc_horizon() -> None:
    hdf = pd.read_csv(RES_LC / "lc_external_horizons.csv")
    sdf = pd.read_csv(RES_LC / "lc_external_scores.csv")
    ext_keys = [k for k in sdf["key"].unique() if k not in ("RW", "DF_AMEF")]

    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.55), gridspec_kw={"width_ratios": [1.0, 1.85]})
    # Panel a: Short track T+1..T+3 MAPE relative diff vs best external (NGBoost)
    w = 0.34
    x_s = np.arange(3)
    for idx, (m, lbl, col) in enumerate([("LZ", "Lonzhong (vs NGBoost)", NAVY), ("Wind", "Wind (vs NGBoost)", TEAL)]):
        sub_s = sdf[(sdf["market"] == m) & (sdf["key"].isin(ext_keys))]
        best_k = sub_s.loc[sub_s["MAPE"].idxmin(), "key"]
        h_p = hdf[(hdf["market"] == m) & (hdf["metric"] == "MAPE") & (hdf["key"] == "DF_AMEF")].sort_values("h")["value"].to_numpy()
        h_b = hdf[(hdf["market"] == m) & (hdf["metric"] == "MAPE") & (hdf["key"] == best_k)].sort_values("h")["value"].to_numpy()
        rel = (h_p - h_b) / h_b * 100.0
        bars = axs[0].bar(x_s + (idx - 0.5) * w, rel, width=w, color=col, edgecolor=INK, lw=0.4, label=lbl)
        for b, v in zip(bars, rel):
            axs[0].text(b.get_x() + b.get_width() / 2, v - 0.25, f"{v:.1f}%", ha="center", va="top", fontsize=6.3, color=INK)
    axs[0].axhline(0, color=INK, lw=0.7)
    axs[0].set_xticks(x_s)
    axs[0].set_xticklabels(["T+1", "T+2", "T+3"])
    axs[0].set_ylim(-8.5, 1.2)
    axs[0].set_ylabel("Relative loss difference (%)", fontsize=7.6)
    axs[0].set_title("(a) Short track MAPE vs. best external", fontsize=8.0, fontweight="bold")
    axs[0].grid(axis="y", color=GRID, lw=0.45)
    axs[0].legend(loc="lower left", fontsize=6.6, frameon=True, facecolor="white", edgecolor=GRID)
    for sp in ("top", "right"):
        axs[0].spines[sp].set_visible(False)

    # Panel b: Long track T+4..T+10 RPS relative diff vs best external (PID / CQR-GBDT)
    x_l = np.arange(7)
    for idx, (m, lbl, col) in enumerate([("LZ", "Lonzhong (vs PID)", NAVY), ("Wind", "Wind (vs CQR-GBDT)", TEAL)]):
        sub_l = sdf[(sdf["market"] == m) & (sdf["key"].isin(ext_keys))]
        best_k = sub_l.loc[sub_l["RPS"].idxmin(), "key"]
        h_p = hdf[(hdf["market"] == m) & (hdf["metric"] == "RPS") & (hdf["key"] == "DF_AMEF")].sort_values("h")["value"].to_numpy()
        h_b = hdf[(hdf["market"] == m) & (hdf["metric"] == "RPS") & (hdf["key"] == best_k)].sort_values("h")["value"].to_numpy()
        rel = (h_p - h_b) / h_b * 100.0
        bars = axs[1].bar(x_l + (idx - 0.5) * w, rel, width=w, color=col, edgecolor=INK, lw=0.4, label=lbl)
        for b, v in zip(bars, rel):
            axs[1].text(b.get_x() + b.get_width() / 2, v - 0.35, f"{v:.1f}%", ha="center", va="top", fontsize=6.0, color=INK)
    axs[1].axhline(0, color=INK, lw=0.7)
    axs[1].set_xticks(x_l)
    axs[1].set_xticklabels([f"T+{h}" for h in range(4, 11)])
    axs[1].set_ylim(-16.0, 1.5)
    axs[1].set_title("(b) Long track Joint RPS vs. best external", fontsize=8.0, fontweight="bold")
    axs[1].grid(axis="y", color=GRID, lw=0.45)
    axs[1].legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", edgecolor=GRID)
    for sp in ("top", "right"):
        axs[1].spines[sp].set_visible(False)

    fig.tight_layout(w_pad=1.0)
    save_vec(fig, FIG_LC, "Fig4_lc_horizon")


# ---------------------------------------------------------------------------
# Fig 5: Pure Lithium Carbonate Long-Track Progressive Assembly (Monotone!)
# ---------------------------------------------------------------------------
def plot_fig5_lc_assembly() -> None:
    adf = pd.read_csv(RES_LC / "lc_internal_ablations.csv")
    stages = ["L0_base_gauss", "L1_base_kde", "L2_quiet_kde", "DF_AMEF"]
    s_labels = ["L0: Gaussian\nbase", "L1: + KDE\nmixture", "L2: + Vol-bounded\ncorrections", "Full:\n+ Shock router"]

    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.55))
    x = np.arange(len(stages))
    for ax, (col_m, ylab, ttl) in zip(
        axs,
        [("RPS", "Joint RPS (T+4 to T+10)", "(a) Pooled six-band accuracy (Joint RPS)"),
         ("Event", "Event Brier (|r| > 10%)", "(b) Extreme-event accuracy (Event Brier)")],
    ):
        for m, lbl, col, mk in [("LZ", "Lonzhong", NAVY, "o"), ("Wind", "Wind", ORANGE, "s")]:
            sub = adf[(adf["market"] == m) & (adf["key"].isin(stages))].set_index("key")
            ys = [sub.loc[s, col_m] for s in stages]
            ax.plot(x, ys, color=col, marker=mk, lw=1.6, ms=5.2, label=lbl)
            for xi, yi in zip(x, ys):
                offset = 0.0007 if (col_m == "RPS" and m == "Wind") else (-0.0014 if col_m == "RPS" else (0.0055 if m == "Wind" else -0.011))
                ax.text(xi, yi + offset, f"{yi:.4f}" if col_m == "RPS" else f"{yi:.3f}",
                        ha="center", va="center", fontsize=6.4, color=col, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(s_labels, fontsize=6.9)
        ax.set_ylabel(ylab, fontsize=7.6)
        ax.set_title(ttl, fontsize=8.0, fontweight="bold")
        ax.grid(True, color=GRID, lw=0.45)
        ax.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", edgecolor=GRID)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylim(0.148, 0.171)
    axs[1].set_ylim(0.280, 0.392)
    fig.tight_layout(w_pad=1.2)
    save_vec(fig, FIG_LC, "Fig5_lc_assembly")


# ---------------------------------------------------------------------------
# Fig 6: Lonzhong Compute Efficiency Frontier (All 12 Real External + DF-AMEF Pro)
# ---------------------------------------------------------------------------
def plot_fig6_lc_compute() -> None:
    cdf = pd.read_csv(RES_LC / "lc_compute_cost.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.75))
    offsets_a = {
        "Conformal_PID_Futures": (4, -10),
        "TV_ECM": (5, 5),
        "DLinear": (5, 4),
        "RevIN_MLP": (5, 4),
        "DF_AMEF": (6, -3),
        "AR": (5, 3),
        "Patch": (5, 3),
        "Causal_VMD_GBDT": (-42, -9),
        "Evo_SVR": (5, 4),
        "TFT": (5, -10),
        "NG": (-38, -2),
        "Distributional_GBDT": (-24, -12),
        "CQR_GBDT": (-46, 6),
    }
    offsets_b = {
        "Conformal_PID_Futures": (5, -9),
        "TV_ECM": (5, -2),
        "DLinear": (5, 5),
        "RevIN_MLP": (5, -9),
        "DF_AMEF": (6, -3),
        "AR": (5, 4),
        "Patch": (5, 3),
        "Causal_VMD_GBDT": (-42, -9),
        "Evo_SVR": (-38, 4),
        "TFT": (-20, -10),
        "NG": (-36, 6),
        "Distributional_GBDT": (-24, 7),
        "CQR_GBDT": (-48, 6),
    }
    for ax, (ycol, ylab, ttl, off_map, ylim) in zip(
        axs,
        [("lz_mape", "Lonzhong MAPE (%, T+1 to T+3)", "(a) Short-track accuracy vs. CPU latency", offsets_a, (2.40, 5.55)),
         ("lz_rps", "Lonzhong Joint RPS (T+4 to T+10)", "(b) Long-track calibration vs. CPU latency", offsets_b, (0.143, 0.262))],
    ):
        # Compute Pareto-optimal frontier (lower latency & lower error)
        srt = cdf.sort_values("ms_per_origin")
        pareto_x, pareto_y = [], []
        best_y = np.inf
        for r in srt.itertuples():
            val = getattr(r, ycol)
            if val < best_y:
                pareto_x.append(r.ms_per_origin)
                pareto_y.append(val)
                best_y = val
        ax.plot(pareto_x, pareto_y, ls="--", color=TEAL, lw=0.95, alpha=0.8, zorder=2, label="Pareto frontier")

        for r in cdf.itertuples():
            val = getattr(r, ycol)
            dx, dy = off_map.get(r.key, (4, 3))
            if r.key == "DF_AMEF":
                ax.scatter(r.ms_per_origin, val, s=82, c=NAVY, marker="*", zorder=6)
                ax.annotate("DF-AMEF (core)", (r.ms_per_origin, val), xytext=(dx, dy),
                            textcoords="offset points", fontsize=6.8, fontweight="bold", color=NAVY)
            else:
                ax.scatter(r.ms_per_origin, val, s=24, c=SLATE, alpha=0.85, zorder=4)
                ax.annotate(r.model, (r.ms_per_origin, val), xytext=(dx, dy),
                            textcoords="offset points", fontsize=5.8, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(0.22, 1650)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Median CPU latency per origin (ms, 1-thread, log scale)", fontsize=7.4)
        ax.set_ylabel(ylab, fontsize=7.5)
        ax.set_title(ttl, fontsize=7.9, fontweight="bold")
        ax.grid(True, which="major", color=GRID, lw=0.45)
        ax.legend(loc="upper right", fontsize=6.2, frameon=True, facecolor="white", edgecolor=GRID)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout(w_pad=1.2)
    save_vec(fig, FIG_LC, "Fig6_lc_compute")


# ---------------------------------------------------------------------------
# Fig 7: Real-Time Procurement Case Study (Lonzhong, 28 Sep 2026, Ungated Core)
# ---------------------------------------------------------------------------
def plot_fig7_lc_example() -> None:
    ckpt = dict(np.load(ROOT / "核验/modelv1.0_LZ.npz"))
    dates = pd.to_datetime(ckpt["dates"])
    idx = int(np.where(dates == pd.Timestamp("2026-09-28"))[0][0])
    # Checkpoint prices are in units of 10,000 CNY/t
    act_s = ckpt["actual"][idx]
    pred_s = ckpt["short"][idx]
    p6 = ckpt["p6"][idx]  # (7, 6)
    r_l = ckpt["r"][idx]  # (7,)

    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.70), gridspec_kw={"width_ratios": [1.0, 1.55]})
    fig.subplots_adjust(left=0.085, right=0.92, bottom=0.14, top=0.88, wspace=0.28)
    # Panel a: Short track T+1..T+3
    xs = np.arange(3)
    axs[0].plot(xs, act_s, color=INK, marker="o", lw=1.6, ms=5.5, label="Realized quote")
    axs[0].plot(xs, pred_s, color=NAVY, marker="s", ls="--", lw=1.5, ms=5.2, label="DF-AMEF (core)")
    for xi, (a, p) in enumerate(zip(act_s, pred_s)):
        a_off = -0.025 if xi != 2 else 0.022
        p_off = 0.025 if xi != 2 else -0.025
        va_a = "top" if a_off < 0 else "bottom"
        va_p = "bottom" if p_off > 0 else "top"
        axs[0].text(xi, a + a_off, f"{a*10000:,.0f}", ha="center", va=va_a, fontsize=6.3, color=INK)
        axs[0].text(xi, p + p_off, f"{p*10000:,.0f}", ha="center", va=va_p, fontsize=6.3, color=NAVY, fontweight="bold")
    mape_case = float(np.mean(np.abs(pred_s / act_s - 1.0)) * 100.0)
    axs[0].set_xticks(xs)
    axs[0].set_xticklabels(["T+1", "T+2", "T+3"])
    axs[0].set_xlim(-0.32, 2.32)
    axs[0].set_ylim(11.90, 12.30)
    axs[0].set_ylabel("Spot price (10,000 CNY/t)", fontsize=7.6)
    axs[0].set_title(f"(a) Short-track pricing (3-day MAPE = {mape_case:.2f}%)", fontsize=7.8, fontweight="bold")
    axs[0].grid(True, color=GRID, lw=0.45)
    axs[0].legend(loc="upper left", fontsize=6.4, frameon=True, facecolor="white", edgecolor=GRID)
    for sp in ("top", "right"):
        axs[0].spines[sp].set_visible(False)

    # Panel b: Six-band return probability heatmap for T+4..T+10
    band_labels = ["< -10%", "-10%..-5%", "-5%..0%", "0%..+5%", "+5%..+10%", "> +10%"]
    im = axs[1].imshow(p6.T * 100.0, aspect="auto", cmap="YlGnBu", origin="lower", vmin=0, vmax=45)
    for h_i in range(7):
        rv = r_l[h_i].round(12)
        b_idx = int(np.select([rv < -0.10, rv < -0.05, rv < 0, rv <= 0.05, rv <= 0.10], [0, 1, 2, 3, 4], default=5))
        for b_j in range(6):
            val = p6[h_i, b_j] * 100.0
            txt_c = "white" if val > 26 else INK
            axs[1].text(h_i, b_j, f"{val:.1f}%", ha="center", va="center", fontsize=6.0, color=txt_c)
        rect = patches.Rectangle((h_i - 0.48, b_idx - 0.48), 0.96, 0.96, fill=False, edgecolor=RED, lw=1.6, zorder=5)
        axs[1].add_patch(rect)
    axs[1].set_xticks(range(7))
    axs[1].set_xticklabels([f"T+{h}" for h in range(4, 11)])
    axs[1].set_yticks(range(6))
    axs[1].set_yticklabels(band_labels, fontsize=6.8)
    axs[1].set_title("(b) Six-band probabilities (red box = realized band)", fontsize=7.8, fontweight="bold")
    cax = fig.add_axes([0.935, 0.14, 0.015, 0.74])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Probability (%)", fontsize=6.8)
    cbar.ax.tick_params(labelsize=6.5)

    save_vec(fig, FIG_LC, "Fig7_lc_example")


# ---------------------------------------------------------------------------
# Fig 8 (Section 5): SI Horizon-by-Horizon Boundary Discovery & Adapter Fix
# ---------------------------------------------------------------------------
def plot_fig8_si_boundary_horizon() -> None:
    hdf = pd.read_csv(RES_SI / "si_transfer_horizons.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.65), gridspec_kw={"width_ratios": [1.05, 1.55]})

    # Panel a: Short track MAPE T+1..T+3 (Unadapted vs Adapted vs AR-GARCH-t vs RW)
    x_s = np.arange(3)
    w = 0.20
    specs_s = [
        ("AR", "AR-GARCH-t (best ext.)", SLATE),
        ("RW", "Random Walk (RW)", "#9aa7b2"),
        ("DF_AMEF_unadapted", "DF-AMEF (unadapted)", ORANGE),
        ("DF_AMEF_adapted", "DF-AMEF (+adapter)", TEAL),
    ]
    for idx, (k, lbl, col) in enumerate(specs_s):
        vals = hdf[(hdf["metric"] == "MAPE") & (hdf["key"] == k)].sort_values("h")["value"].to_numpy()
        bars = axs[0].bar(x_s + (idx - 1.5) * w, vals, width=w, color=col, edgecolor=INK, lw=0.4, label=lbl)
        if k in ("DF_AMEF_unadapted", "DF_AMEF_adapted"):
            for b, v in zip(bars, vals):
                axs[0].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom",
                            fontsize=5.8, color=col, fontweight="bold", rotation=90)
    axs[0].set_xticks(x_s)
    axs[0].set_xticklabels(["T+1\n(78.2% flat)", "T+2\n(65.2% flat)", "T+3\n(55.0% flat)"], fontsize=7.0)
    axs[0].set_ylabel("SI 441# MAPE (%)", fontsize=7.6)
    axs[0].set_ylim(0, 0.58)
    axs[0].set_title("(a) Short track: boundary at T+1/T+2 & adapter fix", fontsize=7.8, fontweight="bold")
    axs[0].grid(axis="y", color=GRID, lw=0.45)
    axs[0].legend(loc="upper left", fontsize=6.2, frameon=True, facecolor="white", edgecolor=GRID)
    for sp in ("top", "right"):
        axs[0].spines[sp].set_visible(False)

    # Panel b: Long track Joint RPS T+4..T+10 (DF-AMEF unadapted vs TV-ECM vs RW)
    x_l = np.arange(7)
    for k, lbl, col, mk, ls in [
        ("DF_AMEF_unadapted", "DF-AMEF (unadapted, #1 pooled)", NAVY, "o", "-"),
        ("TV_ECM", "TV-ECM (closest external)", ORANGE, "s", "--"),
        ("RW", "Random Walk (RW)", SLATE, "^", ":"),
    ]:
        vals = hdf[(hdf["metric"] == "RPS") & (hdf["key"] == k)].sort_values("h")["value"].to_numpy()
        axs[1].plot(x_l, vals, color=col, marker=mk, ls=ls, lw=1.5, ms=4.8, label=lbl)
    axs[1].set_xticks(x_l)
    axs[1].set_xticklabels([f"T+{h}" for h in range(4, 11)])
    axs[1].set_ylabel("SI 441# Joint RPS", fontsize=7.6)
    axs[1].set_title("(b) Long track: unadapted stability & horizon crossover", fontsize=7.8, fontweight="bold")
    axs[1].grid(True, color=GRID, lw=0.45)
    axs[1].legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white", edgecolor=GRID)
    for sp in ("top", "right"):
        axs[1].spines[sp].set_visible(False)

    fig.tight_layout(w_pad=1.0)
    save_vec(fig, FIG_SI, "Fig8_si_boundary_horizon")


# ---------------------------------------------------------------------------
# Fig 9 (Section 5): SI T+1 Tracking & Sticky-Plateau Zoom Comparison
# ---------------------------------------------------------------------------
def plot_fig9_si_tracking_compare() -> None:
    un = dict(np.load(ROOT / "核验/modelv1.0_SI_unadapted.npz"))
    ad = dict(np.load(ROOT / "核验/modelv1.0_SI_adapted.npz"))
    sel = un["test"]
    dates = pd.to_datetime(un["dates"][sel])
    y = un["actual"][sel, 0] * 10000.0
    x_un = un["short"][sel, 0] * 10000.0
    x_ad = ad["short"][sel, 0] * 10000.0

    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.55), gridspec_kw={"width_ratios": [1.35, 1.0]})
    # Full 2024-2026 SI trajectory
    axs[0].plot(dates, y, color=INK, lw=1.05, label="Realized SI 441#")
    axs[0].plot(dates, x_un, color=ORANGE, lw=0.75, alpha=0.85, label="DF-AMEF (unadapted, 0.3329%)")
    axs[0].plot(dates, x_ad, color=TEAL, lw=0.95, ls="--", label="DF-AMEF (+adapter, 0.2956%)")
    axs[0].axvspan(pd.Timestamp("2026-03-01"), pd.Timestamp("2026-07-01"), color="#eef5f9", alpha=0.75, zorder=0)
    axs[0].set_title("(a) Full SI 441# T+1 tracking (2024–2026, 707 pairs)", fontsize=7.9, fontweight="bold")
    axs[0].set_ylabel("Spot price (CNY/t)", fontsize=7.6)
    axs[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axs[0].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axs[0].grid(True, color=GRID, lw=0.45)
    axs[0].legend(loc="upper right", fontsize=6.3, frameon=True, facecolor="white", edgecolor=GRID)
    for sp in ("top", "right"):
        axs[0].spines[sp].set_visible(False)

    # Zoom-in on sticky-quote episode (2026-03 to 2026-06)
    zm = (dates >= pd.Timestamp("2026-03-01")) & (dates <= pd.Timestamp("2026-06-30"))
    axs[1].step(dates[zm], y[zm], where="post", color=INK, lw=1.4, label="Realized step quote")
    axs[1].plot(dates[zm], x_un[zm], color=ORANGE, lw=0.95, alpha=0.9, label="Unadapted (futures jitter)")
    axs[1].plot(dates[zm], x_ad[zm], color=TEAL, lw=1.2, ls="--", label="+ Sticky-quote adapter")
    axs[1].set_title("(b) Zoom: sticky-quote plateau (Mar–Jun 2026)", fontsize=7.9, fontweight="bold")
    axs[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    axs[1].xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    axs[1].grid(True, color=GRID, lw=0.45)
    axs[1].legend(loc="upper right", fontsize=6.3, frameon=True, facecolor="white", edgecolor=GRID)
    for sp in ("top", "right"):
        axs[1].spines[sp].set_visible(False)

    fig.tight_layout(w_pad=1.0)
    save_vec(fig, FIG_SI, "Fig9_si_tracking_compare")


# ---------------------------------------------------------------------------
# Fig 10 (Section 5): Diagnostic Attribution & Signed Error Decomposition
# ---------------------------------------------------------------------------
def plot_fig10_si_attribution() -> None:
    attr = pd.read_csv(RES_SI / "短轨平盘门控_机制归因复核.csv")
    cross = pd.read_csv(RES_SI / "SI原始报价与同合约期货_同日历交叉核对.csv").set_index("subset")

    same = attr[(attr["period"] == "matched_lc_test") & (attr["subset"] == "overall")].set_index("market")
    si_full = attr[(attr["period"] == "official") & (attr["subset"] == "overall")].set_index("market").loc["SI"]
    lz_dev_g1 = attr[(attr["market"] == "LZ") & (attr["period"] == "matched_lc_development") & (attr["subset"] == "gamma=1")].iloc[0]
    w_dev_g1 = attr[(attr["market"] == "Wind") & (attr["period"] == "matched_lc_development") & (attr["subset"] == "gamma=1")].iloc[0]

    fig, axs = plt.subplots(1, 3, figsize=(W_IN, 2.55), gridspec_kw={"width_ratios": [1.0, 1.0, 1.35]})

    # Panel a: Same-calendar 224d flat rate vs adapter avg shrinkage
    x = np.arange(3)
    w = 0.34
    flat_rates = [same.loc[m, "p_flat"] * 100.0 for m in ("LZ", "Wind", "SI")]
    shrinks = [same.loc[m, "average_pct_shrink"] for m in ("LZ", "Wind", "SI")]
    b1 = axs[0].bar(x - w / 2, flat_rates, w, color=NAVY, edgecolor=INK, lw=0.4, label="Flat-quote share")
    b2 = axs[0].bar(x + w / 2, shrinks, w, color=TEAL, edgecolor=INK, lw=0.4, label="Adapter avg. shrink")
    for b, v in list(zip(b1, flat_rates)) + list(zip(b2, shrinks)):
        axs[0].text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.0, color=INK)
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(["Lonzhong", "Wind", "SI 441#"], fontsize=7.0)
    axs[0].set_ylim(0, 114)
    axs[0].set_ylabel("Percentage (%)", fontsize=7.4)
    axs[0].set_title("(a) Same-calendar stickiness", fontsize=7.7, fontweight="bold")
    axs[0].grid(axis="y", color=GRID, lw=0.45)
    axs[0].legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor=GRID)
    for sp in ("top", "right"):
        axs[0].spines[sp].set_visible(False)

    # Panel b: SI 529 flat pairs vs same-contract futures activity
    r_flat = cross.loc["same_target_quote"]
    bars_b = [
        ("Exact flat\n(low=high)", 100.0 * r_flat["identical_low_and_high"] / r_flat["pairs"], SLATE),
        ("Futures\nmoved", 100.0 * r_flat["same_contract_any_move"] / r_flat["pairs"], ORANGE),
        ("Futures\n> 0.5%", 100.0 * r_flat["same_contract_gt_0_5pct"] / r_flat["pairs"], RED),
    ]
    xb = np.arange(len(bars_b))
    for i, (lbl, val, col) in enumerate(bars_b):
        axs[1].bar(i, val, width=0.56, color=col, edgecolor=INK, lw=0.4)
        axs[1].text(i, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=INK)
    axs[1].set_xticks(xb)
    axs[1].set_xticklabels([b[0] for b in bars_b], fontsize=6.6)
    axs[1].set_ylim(0, 116)
    axs[1].set_title("(b) 529 flat SI pairs vs. futures", fontsize=7.7, fontweight="bold")
    axs[1].text(0.5, 0.14, f"Median |futures ret|\non flat SI: {r_flat['same_contract_median_abs_return_pct']:.2f}%",
                transform=axs[1].transAxes, ha="center", va="center", fontsize=6.2,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=GRID, lw=0.6))
    axs[1].grid(axis="y", color=GRID, lw=0.45)
    for sp in ("top", "right"):
        axs[1].spines[sp].set_visible(False)

    # Panel c: Signed MAPE error decomposition (Flat gain vs Move cost vs Net)
    groups = [
        ("SI\nsame-cal", same.loc["SI"]["flat_contribution"], same.loc["SI"]["move_contribution"], same.loc["SI"]["delta"]),
        ("SI\nfull 2118", si_full["flat_contribution"], si_full["move_contribution"], si_full["delta"]),
        ("LC calm\n(γ=1 LZ)", lz_dev_g1["flat_contribution"], lz_dev_g1["move_contribution"], lz_dev_g1["delta"]),
        ("LC active\n(LZ)", same.loc["LZ"]["flat_contribution"], same.loc["LZ"]["move_contribution"], same.loc["LZ"]["delta"]),
        ("LC active\n(Wind)", same.loc["Wind"]["flat_contribution"], same.loc["Wind"]["move_contribution"], same.loc["Wind"]["delta"]),
    ]
    xc = np.arange(len(groups))
    axs[2].bar(xc, [g[1] for g in groups], width=0.48, color=TEAL, edgecolor=INK, lw=0.4, label="Flat-pair gain")
    axs[2].bar(xc, [g[2] for g in groups], width=0.48, color=ORANGE, edgecolor=INK, lw=0.4, label="Move-pair cost")
    axs[2].scatter(xc, [g[3] for g in groups], color=INK, marker="D", s=22, zorder=6, label="Net Δ MAPE (pp)")
    axs[2].axhline(0, color=INK, lw=0.7)
    axs[2].set_xticks(xc)
    axs[2].set_xticklabels([g[0] for g in groups], fontsize=6.3)
    axs[2].set_ylim(-0.095, 0.072)
    axs[2].set_ylabel("MAPE change (pp)", fontsize=7.4)
    axs[2].set_title("(c) Adapter error decomposition", fontsize=7.7, fontweight="bold")
    axs[2].grid(axis="y", color=GRID, lw=0.45)
    axs[2].legend(loc="upper right", fontsize=5.8, frameon=True, facecolor="white", edgecolor=GRID)
    for sp in ("top", "right"):
        axs[2].spines[sp].set_visible(False)

    fig.tight_layout(w_pad=0.9)
    save_vec(fig, FIG_SI, "Fig10_si_attribution_breakdown")


def main() -> None:
    print("Rendering all separated ESWA publication-grade vector figures (PDF + SVG)...", flush=True)
    plot_fig1_framework_main()
    plot_fig1b_causal_timeline()
    plot_fig5_si_adapter_arch()
    plot_fig2_lc_frequencies()
    plot_fig3_lc_tracking()
    plot_fig4_lc_horizon()
    plot_fig5_lc_assembly()
    plot_fig6_lc_compute()
    plot_fig7_lc_example()
    plot_fig8_si_boundary_horizon()
    plot_fig9_si_tracking_compare()
    plot_fig10_si_attribution()
    print("ALL 12 VECTOR FIGURES RENDERED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    main()
