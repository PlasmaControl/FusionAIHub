#!/usr/bin/env python3
"""Slide 3 — Main Updates to the IGNITE Architecture (DIII-D → IGNITE-MAST-v1).

Publication-grade 16:9 vector architecture figure (4800 x 2700 px @ 300 DPI PNG + vector PDF).
Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU usage, zero tracked core edits.
Matches the unified Nature/NeurIPS visual design system (`style.py`) with official naming ONLY.

Layout:
  - Left Column (~44%): Clean bottom-to-top signal-flow architecture of IGNITE-MAST-v1 (951M)
    highlighting multi-rate raw inputs (zero EFIT), Register/Device/Modality token assembly,
    factorized spatio-temporal core block (Per-Token Actuator Cross-Attn, Spatial QK-Norm,
    Causal Temporal + Dual-Clock RoPE, Bias-Free SwiGLU), and dual MaskGIT + Multi-Task <EOS> heads.
  - Right Column (~52%): 2x4 grid of color-coded recommended upgrades for future DIII-D IGNITE
    preserving all user recommendations plus 1B stability, causal control, codecs, and WSD training.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from style import (  # noqa: E402
    AMBER,
    BLUE_ACCENT,
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    GOLD_DARK,
    GRID,
    INK,
    LIGHT_SLATE,
    MUTED,
    NAVY,
    SLATE,
    TEAL,
    TINT_AMBER,
    TINT_NAVY,
    TINT_SLATE,
    TINT_TEAL,
    TINT_VERMILION,
    VERMILION,
    WHITE,
    add_footnote,
    add_header,
    apply_style,
    draw_rounded_box,
)


def _draw_up_arrow(ax: plt.Axes, x: float, y0: float, y1: float, color: str = NAVY, lw: float = 1.9) -> None:
    ax.annotate(
        "",
        xy=(x, y1), xytext=(x, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.34",
            color=color, lw=lw, shrinkA=0, shrinkB=0,
        ),
        zorder=8,
    )


def _draw_branch_arrow(
    ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = NAVY, lw: float = 1.8
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.52,head_width=0.32",
            color=color, lw=lw, shrinkA=0, shrinkB=0,
            connectionstyle="arc3,rad=0.0",
        ),
        zorder=8,
    )


def _draw_upgrade_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    num: str,
    title: str,
    body: str,
    accent: str,
    tag: str,
    tag_bg: str,
) -> None:
    """Draw a clean airy rounded upgrade card with left accent bar & top-right tag pill."""
    draw_rounded_box(ax, x, y, w, h, facecolor=WHITE, edgecolor=accent, linewidth=1.15, rounding=0.011, zorder=3)
    # Crisp left vertical color bar
    draw_rounded_box(ax, x, y, 0.0065, h, facecolor=accent, edgecolor=accent, linewidth=0.0, rounding=0.003, zorder=4)

    # Top row: numbered badge + tag pill (zero collision with title placed cleanly below!)
    ax.text(
        x + 0.014, y + h - 0.015, num,
        fontsize=7.3, fontweight="bold", color=WHITE, ha="left", va="top", zorder=6,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=accent, edgecolor="none"),
    )
    ax.text(
        x + w - 0.011, y + h - 0.015, f" {tag} ",
        fontsize=6.9, fontweight="bold", color=accent, ha="right", va="top", zorder=6,
        bbox=dict(boxstyle="round,pad=0.17", facecolor=tag_bg, edgecolor=accent, lw=0.75),
    )

    # Title on its own dedicated line (guarantees zero title/tag overlap!)
    ax.text(
        x + 0.014, y + h - 0.050, title,
        fontsize=9.6, fontweight="bold", color=INK, ha="left", va="top", zorder=5,
    )

    # Crisp 3-line body text (generous projector legibility)
    ax.text(
        x + 0.014, y + h - 0.088, body,
        fontsize=8.35, color=DARK_SLATE, ha="left", va="top", linespacing=1.35, zorder=5,
    )


def build_figure(out_dir: Path = DEFAULT_OUT_DIR) -> tuple[Path, Path]:
    apply_style(base_font=9.5)

    # Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI)
    fig = plt.figure(figsize=(16.0, 9.0), facecolor=WHITE)
    add_header(
        fig,
        title="Main Updates to the IGNITE Architecture",
        subtitle=(
            "Core factorized spatio-temporal backbone preserved from DIII-D IGNITE — "
            "upgraded for 1B-scale stability, 5 ms multi-rate raw sensors & causal actuator control"
        ),
        badge="ARCHITECTURE · DIII-D → MAST-v1",
        badge_color=NAVY,
        badge_bg=TINT_NAVY,
        title_y=0.974,
        subtitle_y=0.931,
        left_x=0.025,
        title_size=15.0,
        subtitle_size=9.7,
    )

    ax = fig.add_axes([0.024, 0.052, 0.952, 0.842])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # =========================================================================
    # LEFT COLUMN (x = 0.002 .. 0.448): IGNITE-MAST-v1 (951M) Signal Flow
    # =========================================================================
    lx, lw = 0.002, 0.446
    col_bot, col_top = 0.008, 0.988
    col_h = col_top - col_bot

    # Outer left pillar enclosure + crisp top header banner
    draw_rounded_box(ax, lx, col_bot, lw, col_h, facecolor=TINT_NAVY, edgecolor=NAVY, linewidth=1.35, rounding=0.014, zorder=1)
    hdr_h = 0.068
    draw_rounded_box(ax, lx, col_top - hdr_h, lw, hdr_h, facecolor=NAVY, edgecolor=NAVY, linewidth=0.0, rounding=0.012, zorder=2)
    ax.add_patch(mpatches.Rectangle((lx, col_top - hdr_h), lw, 0.018, facecolor=NAVY, edgecolor="none", zorder=2))
    ax.text(
        lx + 0.016, col_top - 0.016,
        "IGNITE-MAST-v1 (951M) · Signal-Flow Architecture",
        fontsize=10.3, fontweight="bold", color=WHITE, ha="left", va="top", zorder=4,
    )
    ax.text(
        lx + 0.016, col_top - 0.044,
        "Bottom-to-top dataflow: 19 raw diagnostics → factorized 1B core → dual heads",
        fontsize=7.7, color="#D1D5DB", ha="left", va="top", zorder=4,
    )

    ix = lx + 0.016
    iw = lw - 0.032
    icx = ix + iw * 0.5

    # -------------------------------------------------------------------------
    # STAGE 1 (Bottom): 19 Strictly Raw Diagnostics (5 ms, Zero EFIT)
    # -------------------------------------------------------------------------
    s1_y, s1_h = 0.026, 0.160
    draw_rounded_box(ax, ix, s1_y, iw, s1_h, facecolor=WHITE, edgecolor=GOLD_DARK, linewidth=1.2, rounding=0.010, zorder=3)
    draw_rounded_box(ax, ix, s1_y, 0.006, s1_h, facecolor=GOLD_DARK, edgecolor=GOLD_DARK, linewidth=0.0, rounding=0.003, zorder=4)
    ax.text(ix + 0.014, s1_y + s1_h - 0.014, "1. Raw Multi-Rate Inputs (19 Diagnostics · 5 ms)", fontsize=8.6, fontweight="bold", color=INK, ha="left", va="top", zorder=5)
    ax.text(
        ix + iw - 0.010, s1_y + s1_h - 0.013, " ZERO EFIT ",
        fontsize=6.8, fontweight="bold", color=GOLD_DARK, ha="right", va="top", zorder=6,
        bbox=dict(boxstyle="round,pad=0.16", facecolor=TINT_AMBER, edgecolor=GOLD_DARK, lw=0.75),
    )

    # 3 crisp input-modality sub-pills
    sub_w = (iw - 0.040) / 3.0
    sub_y, sub_h = s1_y + 0.014, 0.100
    lanes = [
        ("500 kHz / 50 kHz Fast", "Mirnov MHD, SXR, D-α\nFSQ + RMS shape/level"),
        ("60 kHz & 200 Hz Video", "RBB edge & Visible RGB\nSpatio-temporal FSQ"),
        ("120-ch Slow & Magnetics", r"Thomson $T_e/n_e$, 103-ch Mag" + "\n256-bin Soft Ordered Emb."),
    ]
    for li, (lt, lb) in enumerate(lanes):
        sx = ix + 0.014 + li * (sub_w + 0.008)
        draw_rounded_box(ax, sx, sub_y, sub_w, sub_h, facecolor=TINT_AMBER, edgecolor=AMBER, linewidth=0.85, rounding=0.007, zorder=4)
        ax.text(sx + sub_w * 0.5, sub_y + sub_h - 0.012, lt, fontsize=7.2, fontweight="bold", color=GOLD_DARK, ha="center", va="top", zorder=5)
        ax.text(sx + sub_w * 0.5, sub_y + sub_h - 0.042, lb, fontsize=6.85, color=DARK_SLATE, ha="center", va="top", linespacing=1.30, zorder=5)

    _draw_up_arrow(ax, icx, s1_y + s1_h + 0.004, s1_y + s1_h + 0.032, color=NAVY)

    # -------------------------------------------------------------------------
    # STAGE 2: Token Assembly Strip (IDs + 4 Register Scratchpad Tokens)
    # -------------------------------------------------------------------------
    s2_y, s2_h = 0.222, 0.106
    draw_rounded_box(ax, ix, s2_y, iw, s2_h, facecolor=WHITE, edgecolor=BLUE_ACCENT, linewidth=1.2, rounding=0.010, zorder=3)
    draw_rounded_box(ax, ix, s2_y, 0.006, s2_h, facecolor=BLUE_ACCENT, edgecolor=BLUE_ACCENT, linewidth=0.0, rounding=0.003, zorder=4)
    ax.text(ix + 0.014, s2_y + s2_h - 0.013, "2. Token Assembly + Metadata & Scratchpad", fontsize=8.6, fontweight="bold", color=INK, ha="left", va="top", zorder=5)
    ax.text(
        ix + iw - 0.010, s2_y + s2_h - 0.012, " MULTI-DEVICE READY ",
        fontsize=6.6, fontweight="bold", color=BLUE_ACCENT, ha="right", va="top", zorder=6,
        bbox=dict(boxstyle="round,pad=0.15", facecolor=TINT_NAVY, edgecolor=BLUE_ACCENT, lw=0.75),
    )

    chip_y, chip_h = s2_y + 0.013, 0.052
    # Symmetrically fill iw - 0.028 (= 0.386) with two 0.016 '+' gaps
    chips = [
        (ix + 0.014, 0.104, "Device / Mode\nID Tokens", TINT_NAVY, NAVY, NAVY),
        (ix + 0.134, 0.126, "Diagnostic +\nModality / Pos IDs", TINT_NAVY, BLUE_ACCENT, INK),
        (ix + 0.276, 0.124, "4 Register Tokens\n(\"Scratchpad\")", BLUE_ACCENT, BLUE_ACCENT, WHITE),
    ]
    for ci, (cx0, cw0, clbl, cbg, cec, ctc) in enumerate(chips):
        draw_rounded_box(ax, cx0, chip_y, cw0, chip_h, facecolor=cbg, edgecolor=cec, linewidth=1.0, rounding=0.007, zorder=4)
        ax.text(cx0 + cw0 * 0.5, chip_y + chip_h * 0.5, clbl, fontsize=7.0, fontweight="bold", color=ctc, ha="center", va="center", linespacing=1.18, zorder=5)
        if ci < 2:
            ax.text(cx0 + cw0 + 0.008, chip_y + chip_h * 0.5, "+", fontsize=10.5, fontweight="bold", color=SLATE, ha="center", va="center", zorder=5)

    _draw_up_arrow(ax, icx, s2_y + s2_h + 0.004, s2_y + s2_h + 0.032, color=NAVY)

    # -------------------------------------------------------------------------
    # STAGE 3: Core Factorized Spatio-Temporal Stack (× L Blocks)
    # -------------------------------------------------------------------------
    s3_y, s3_h = 0.364, 0.362
    draw_rounded_box(ax, ix, s3_y, iw, s3_h, facecolor=WHITE, edgecolor=NAVY, linewidth=1.4, rounding=0.011, zorder=3)
    ax.text(ix + 0.014, s3_y + s3_h - 0.014, "3. Core Spatio-Temporal Stack", fontsize=8.9, fontweight="bold", color=NAVY, ha="left", va="top", zorder=5)
    ax.text(
        ix + iw - 0.010, s3_y + s3_h - 0.013, " × L BLOCKS · 1B-STABLE ",
        fontsize=6.8, fontweight="bold", color=WHITE, ha="right", va="top", zorder=6,
        bbox=dict(boxstyle="round,pad=0.17", facecolor=NAVY, edgecolor="none"),
    )

    # 4 clean stacked sub-blocks inside Core Stack (bottom -> top)
    sub_blocks = [
        (
            "Per-Token Actuator Cross-Attention",
            "QK-Norm + per-channel coil/NBI/gas validity masks → 90.0% controllability",
            TEAL, TINT_TEAL, "CAUSAL CONTROL",
        ),
        (
            "RMSNorm → Spatial QK-Norm Self-Attention",
            "All-to-all cross-diagnostic & register coupling within each 5 ms frame",
            NAVY, TINT_NAVY, "STABLE AT 951M",
        ),
        (
            "RMSNorm → Causal Temporal Self-Attn + Dual-Clock RoPE",
            r"Joint wall-clock ($\Delta t$) & plasma timescale ($\tau_{\mathrm{char}}$) rotary embeddings",
            TEAL, TINT_TEAL, "DUAL-CLOCK",
        ),
        (
            "RMSNorm → Bias-Free SwiGLU FFN",
            "Gated feed-forward · trained with AdamW + Muon Hybrid optimizer",
            NAVY, TINT_NAVY, "MUON HYBRID",
        ),
    ]
    blk_h = 0.064
    blk_gap = 0.017
    blk_y0 = s3_y + 0.017
    blk_x = ix + 0.014
    blk_w = iw - 0.028

    for bi, (btitle, bsub, bacc, bbg, btag) in enumerate(sub_blocks):
        by = blk_y0 + bi * (blk_h + blk_gap)
        draw_rounded_box(ax, blk_x, by, blk_w, blk_h, facecolor=bbg, edgecolor=bacc, linewidth=1.0, rounding=0.008, zorder=4)
        draw_rounded_box(ax, blk_x, by, 0.005, blk_h, facecolor=bacc, edgecolor=bacc, linewidth=0.0, rounding=0.002, zorder=5)
        ax.text(blk_x + 0.012, by + blk_h - 0.010, btitle, fontsize=7.8, fontweight="bold", color=INK, ha="left", va="top", zorder=6)
        ax.text(blk_x + 0.012, by + 0.010, bsub, fontsize=6.95, color=DARK_SLATE, ha="left", va="bottom", zorder=6)
        ax.text(
            blk_x + blk_w - 0.008, by + blk_h - 0.010, f" {btag} ",
            fontsize=6.2, fontweight="bold", color=bacc, ha="right", va="top", zorder=6,
            bbox=dict(boxstyle="round,pad=0.13", facecolor=WHITE, edgecolor=bacc, lw=0.65),
        )
        if bi < len(sub_blocks) - 1:
            _draw_up_arrow(ax, icx, by + blk_h + 0.001, by + blk_h + blk_gap - 0.001, color=SLATE, lw=1.3)

    # Branching upward arrows to Dual Output Heads
    h_y, h_h = 0.764, 0.142
    h_gap = 0.014
    h_w = (iw - h_gap) * 0.5
    h_left_x = ix
    h_right_x = ix + h_w + h_gap
    _draw_branch_arrow(ax, icx - 0.055, s3_y + s3_h + 0.004, h_left_x + h_w * 0.5, h_y - 0.004, color=NAVY)
    _draw_branch_arrow(ax, icx + 0.055, s3_y + s3_h + 0.004, h_right_x + h_w * 0.5, h_y - 0.004, color=VERMILION)

    # -------------------------------------------------------------------------
    # STAGE 4 (Top): Dual Output Heads (MaskGIT Discrete + Multi-Task <EOS>)
    # -------------------------------------------------------------------------
    # Left Head: MaskGIT Discrete Token Heads
    draw_rounded_box(ax, h_left_x, h_y, h_w, h_h, facecolor=WHITE, edgecolor=NAVY, linewidth=1.25, rounding=0.010, zorder=3)
    draw_rounded_box(ax, h_left_x, h_y, 0.006, h_h, facecolor=NAVY, edgecolor=NAVY, linewidth=0.0, rounding=0.003, zorder=4)
    ax.text(h_left_x + 0.013, h_y + h_h - 0.014, "4A. MaskGIT Token Heads", fontsize=8.4, fontweight="bold", color=NAVY, ha="left", va="top", zorder=5)
    ax.text(
        h_left_x + 0.013, h_y + h_h - 0.047,
        "• Logit z-loss (1e-4) stability\n• Split slow / fast Gumbel temps\n• WSD cooldown + sched. samp.",
        fontsize=7.35, color=DARK_SLATE, ha="left", va="top", linespacing=1.38, zorder=5,
    )

    # Right Head: Multi-Task <EOS> & Hazard Head
    draw_rounded_box(ax, h_right_x, h_y, h_w, h_h, facecolor=TINT_VERMILION, edgecolor=VERMILION, linewidth=1.3, rounding=0.010, zorder=3)
    draw_rounded_box(ax, h_right_x, h_y, 0.006, h_h, facecolor=VERMILION, edgecolor=VERMILION, linewidth=0.0, rounding=0.003, zorder=4)
    ax.text(h_right_x + 0.013, h_y + h_h - 0.014, "4B. Multi-Task <EOS> & Hazard", fontsize=8.3, fontweight="bold", color=VERMILION, ha="left", va="top", zorder=5)
    ax.text(
        h_right_x + 0.013, h_y + h_h - 0.047,
        "• 7-cls phase 96.4% · hazard 99.5%\n• 25 ms TTD 0.942 AUROC\n• Autonomous <EOS> MAE 7.1 ms",
        fontsize=7.35, color=INK, ha="left", va="top", linespacing=1.38, zorder=5,
    )

    # =========================================================================
    # RIGHT COLUMN (x = 0.468 .. 0.998): 2×4 Recommended Upgrades for DIII-D
    # =========================================================================
    rx, rw = 0.468, 0.530
    draw_rounded_box(ax, rx, col_bot, rw, col_h, facecolor=TINT_SLATE, edgecolor=LIGHT_SLATE, linewidth=1.25, rounding=0.014, zorder=1)
    draw_rounded_box(ax, rx, col_top - hdr_h, rw, hdr_h, facecolor=DARK_SLATE, edgecolor=DARK_SLATE, linewidth=0.0, rounding=0.012, zorder=2)
    ax.add_patch(mpatches.Rectangle((rx, col_top - hdr_h), rw, 0.018, facecolor=DARK_SLATE, edgecolor="none", zorder=2))
    ax.text(
        rx + 0.016, col_top - 0.016,
        "Recommended Upgrades for Future DIII-D IGNITE",
        fontsize=10.3, fontweight="bold", color=WHITE, ha="left", va="top", zorder=4,
    )
    ax.text(
        rx + 0.016, col_top - 0.044,
        "8 battle-tested architectural, tokenization & training upgrades validated on MAST (951M & 299M)",
        fontsize=7.7, color="#D1D5DB", ha="left", va="top", zorder=4,
    )

    # 2x4 Grid of Color-Coded Upgrade Cards
    upgrade_cards = [
        # Row 0 (Top): Optimization & 1B Stability
        (
            "01", "AdamW → Muon Hybrid Optimizer",
            "Orthogonalized matrix updates deliver faster\nconvergence & implicit regularization at scale;\npairs cleanly with QK-Norm & z-loss (1e-4).",
            NAVY, "OPTIMIZER", TINT_NAVY,
        ),
        (
            "02", "1B-Scale Stability Block",
            "RMSNorm + QK-Norm + bias-free SwiGLU\neliminates attention logit spikes at 951M\n(zero NaN blowups vs. legacy LayerNorm/GELU).",
            NAVY, "CORE UPGRADE", TINT_NAVY,
        ),
        # Row 1: Causal Control & Multi-Rate Horizons
        (
            "03", "Per-Token Actuator Cross-Attn",
            "Every diagnostic token cross-attends directly to\nindividual coil/NBI/gas commands + validity masks\n(90.0% counterfactual controllability, 8.8× SNR).",
            TEAL, "CORE UPGRADE", TINT_TEAL,
        ),
        (
            "04", "Dual-Clock Temporal RoPE",
            r"Joint wall-clock ($\Delta t$) & plasma timescale ($\tau_{\mathrm{char}}$)" + "\nrotary embeddings handle multi-rate (5 ms MAST /\n20 ms DIII-D) & arbitrary long rollout horizons.",
            TEAL, "TEMPORAL", TINT_TEAL,
        ),
        # Row 2: Multi-Tokamak Tokens & Multi-Task Termination
        (
            "05", "Registers + Input / Device IDs",
            "4 global \"scratchpad\" registers absorb attention\nsinks; modality & device ID tokens lay the base\nfor multi-tokamak coordinate conditioning.",
            BLUE_ACCENT, "MULTI-TOKAMAK", TINT_NAVY,
        ),
        (
            "06", "Multi-Task <EOS> & Hazard Head",
            r"Upgrades binary $I_p = 0$ into joint 7-cls phase" + "\n(96.4%), 3-cls hazard (99.5%), 25 ms TTD (0.942\nAUROC) & autonomous <EOS> (7.1 ms MAE).",
            VERMILION, "SAFETY & EOS", TINT_VERMILION,
        ),
        # Row 3 (Bottom): Multi-Rate Raw Codecs & WSD Training
        (
            "07", "Multi-Rate Raw Codecs (Zero EFIT)",
            "256-bin soft ordered embeddings (slow profiles &\nmagnetics) + RMS-decoupled FSQ (fast bursts /\nMHD / cameras) spanning 5 frequency decades.",
            GOLD_DARK, "TOKENIZATION", TINT_AMBER,
        ),
        (
            "08", "WSD Cooldown & Sched. Sampling",
            r"$\mathrm{lr}\to 0$ WSD cooldown wins 21/24 held-out rollouts" + "\n" + r"(+2–9 dB camera PSNR, −30–50% $I_p/T_e/n_e$ error);" + "\nscheduled sampling suppresses rollout drift.",
            GOLD_DARK, "TRAINING", TINT_AMBER,
        ),
    ]

    pad_x = 0.015
    col_gap = 0.016
    card_w = (rw - 2 * pad_x - col_gap) * 0.5
    top_area = col_top - hdr_h - 0.018
    bot_area = col_bot + 0.018
    row_gap = 0.018
    card_h = (top_area - bot_area - 3 * row_gap) / 4.0

    for idx_c, (num, title, body, acc, tag, tbg) in enumerate(upgrade_cards):
        rr, cc = divmod(idx_c, 2)
        cx = rx + pad_x + cc * (card_w + col_gap)
        cy = top_area - (rr + 1) * card_h - rr * row_gap
        _draw_upgrade_card(
            ax, cx, cy, card_w, card_h,
            num=num, title=title, body=body,
            accent=acc, tag=tag, tag_bg=tbg,
        )

    add_footnote(
        fig,
        "All upgrades validated in IGNITE-MAST-v1 (951M, 19 raw diagnostics, zero EFIT) & IGNITE-MAST-v1-Small (299M).",
        x=0.025, y=0.014, fontsize=8.3,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_architecture_updates.png"
    pdf_path = out_dir / "fig_architecture_updates.pdf"
    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    plt.close(fig)
    print(f"[saved] {png_path}\n[saved] {pdf_path}")
    return png_path, pdf_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build Slide 3: Main Updates to the IGNITE Architecture.")
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(args.out_dir)


if __name__ == "__main__":
    main()
