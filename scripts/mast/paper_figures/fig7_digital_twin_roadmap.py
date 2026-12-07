#!/usr/bin/env python3
"""Figure 7 — Roadmap: Physics-Certified Digital Twin (Exact 16:9, Projector-Grade Fonts).

Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI PNG + vector PDF), CPU-only.
Zero subtitles, zero badges, zero footnotes — 1 crisp short line per card in large
back-of-the-room readable typography (13.5-15 pt).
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
    BLUE_ACCENT,
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    GOLD_DARK,
    INK,
    NAVY,
    TEAL,
    TINT_AMBER,
    TINT_NAVY,
    TINT_TEAL,
    VERMILION,
    WHITE,
    apply_style,
    draw_rounded_box,
)


def _draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    accent: str,
    bg: str,
    tag: str,
    tag_bg: str,
) -> None:
    draw_rounded_box(ax, x, y, w, h, facecolor=bg, edgecolor=accent, linewidth=1.35, rounding=0.014, zorder=3)
    draw_rounded_box(ax, x, y, 0.008, h, facecolor=accent, edgecolor=accent, linewidth=0.0, rounding=0.004, zorder=4)

    ax.text(
        x + 0.018, y + h * 0.69, title,
        fontsize=14.4, fontweight="bold", color=INK, ha="left", va="center", zorder=5,
    )
    ax.text(
        x + 0.018, y + h * 0.28, body,
        fontsize=13.0, color=DARK_SLATE, ha="left", va="center", zorder=5,
    )
    ax.text(
        x + w - 0.014, y + h * 0.70, f" {tag} ",
        fontsize=10.2, fontweight="bold", color=accent,
        ha="right", va="center", zorder=6,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=tag_bg, edgecolor=accent, lw=0.95),
    )


def _draw_arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = NAVY) -> None:
    ax.annotate(
        "",
        xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.75,head_width=0.45",
            color=color, lw=3.0, shrinkA=0, shrinkB=0,
        ),
        zorder=6,
    )


def build_figure(out_dir: Path = DEFAULT_OUT_DIR) -> tuple[Path, Path]:
    apply_style(base_font=13.5)

    # Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI)
    fig = plt.figure(figsize=(16.0, 9.0), facecolor=WHITE)

    # Short title ONLY — zero subtitle, zero badge, zero footnote
    fig.text(
        0.028, 0.955,
        "Roadmap: Physics-Certified Digital Twin",
        fontsize=25.0, fontweight="bold", color=INK, ha="left", va="top",
    )

    ax = fig.add_axes([0.025, 0.042, 0.950, 0.858])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Three spacious pillars filling the clean 16:9 canvas
    col_w = 0.298
    c1_x = 0.006
    c2_x = 0.351
    c3_x = 0.696
    col_top = 0.985
    col_bot = 0.020
    col_h = col_top - col_bot
    hdr_h = 0.100

    pillars = [
        (c1_x, "1. World Model", NAVY, TINT_NAVY),
        (c2_x, "2. Tier-1 Physics Gates", TEAL, TINT_TEAL),
        (c3_x, "3. Tier-2 PPPL Codes", GOLD_DARK, TINT_AMBER),
    ]

    for cx, ptitle, pcol, pbg in pillars:
        draw_rounded_box(ax, cx, col_bot, col_w, col_h, facecolor=pbg, edgecolor=pcol, linewidth=1.6, rounding=0.018, zorder=1)
        draw_rounded_box(ax, cx, col_top - hdr_h, col_w, hdr_h, facecolor=pcol, edgecolor=pcol, linewidth=0.0, rounding=0.016, zorder=2)
        ax.add_patch(mpatches.Rectangle((cx, col_top - hdr_h), col_w, 0.025, facecolor=pcol, edgecolor="none", zorder=2))
        ax.text(cx + 0.018, col_top - hdr_h * 0.50, ptitle, fontsize=16.5, fontweight="bold", color=WHITE, ha="left", va="center", zorder=4)

    # =========================================================================
    # COLUMN 1: World Model (4 Spacious Cards)
    # =========================================================================
    c1_cards = [
        ("IGNITE-MAST-v1", "951M · 19 raw sensors · zero EFIT", NAVY, WHITE, "LIVE", TINT_NAVY),
        ("Cross-Phase Mirnov", "Phase-preserving STFT for (n, m) MHD", BLUE_ACCENT, WHITE, "NEXT", TINT_NAVY),
        ("Hybrid Flow & Clocks", r"Flow head + dimensionless ($\tau_E, \tau_A$)", BLUE_ACCENT, WHITE, "NEXT", TINT_NAVY),
        ("Multi-Tokamak Control", "Shared sensor I/O for SPARC / ITER", NAVY, WHITE, "GOAL", TINT_NAVY),
    ]
    inner_top = col_top - hdr_h - 0.028
    inner_bot = col_bot + 0.028
    c4_gap = 0.028
    c4_h = (inner_top - inner_bot - 3 * c4_gap) / 4.0

    y_cur = inner_top
    for title, body, acc, bg, tag, tbg in c1_cards:
        _draw_card(ax, c1_x + 0.014, y_cur - c4_h, col_w - 0.028, c4_h, title, body, acc, bg, tag, tbg)
        y_cur -= (c4_h + c4_gap)

    # =========================================================================
    # COLUMN 2: Tier-1 Physics Gates (5 Spacious Cards)
    # =========================================================================
    c2_cards = [
        ("GSFit + TokaMaker", "Free-boundary 2D Grad-Shafranov", TEAL, WHITE, "LIVE", TINT_TEAL),
        ("TokEye", "Alfvén, tearing & ELM mode tracking", TEAL, WHITE, "LIVE", TINT_TEAL),
        ("DisruptionPy", r"$f_{\mathrm{GW}}, f_{\mathrm{rad}}, \beta_N$ & stability limits", TEAL, WHITE, "LIVE", TINT_TEAL),
        ("profiletools + gptools", r"Kinetic $T_e/n_e$ fits & power balance", TEAL, WHITE, "LIVE", TINT_TEAL),
        ("Tomotok + CHEASE", "Bolometer tomography & MHD checks", TEAL, WHITE, "LIVE", TINT_TEAL),
    ]
    c5_gap = 0.022
    c5_h = (inner_top - inner_bot - 4 * c5_gap) / 5.0

    y_cur = inner_top
    for title, body, acc, bg, tag, tbg in c2_cards:
        _draw_card(ax, c2_x + 0.014, y_cur - c5_h, col_w - 0.028, c5_h, title, body, acc, bg, tag, tbg)
        y_cur -= (c5_h + c5_gap)

    # =========================================================================
    # COLUMN 3: Tier-2 PPPL Codes (4 Spacious Cards)
    # =========================================================================
    c3_cards = [
        ("TRANSP + NUBEAM", "1.5D transport & fast-ion balance", GOLD_DARK, WHITE, "TIER 2", TINT_AMBER),
        ("NOVA / FAR3d", "Alfvén eigenmode stability checks", GOLD_DARK, WHITE, "TIER 2", TINT_AMBER),
        ("GPEC / DCON", "Ideal & 3D perturbed MHD stability", GOLD_DARK, WHITE, "DCON LIVE", TINT_AMBER),
        ("Closed-Loop Twin", "Real-time disruption & control", VERMILION, WHITE, "TARGET", "#FDEEE8"),
    ]
    y_cur = inner_top
    for title, body, acc, bg, tag, tbg in c3_cards:
        _draw_card(ax, c3_x + 0.014, y_cur - c4_h, col_w - 0.028, c4_h, title, body, acc, bg, tag, tbg)
        y_cur -= (c4_h + c4_gap)

    # =========================================================================
    # Clean Connecting Arrows Between Pillars
    # =========================================================================
    mid_y = 0.5 * (inner_top + inner_bot)
    for dy in (0.20, 0.0, -0.20):
        _draw_arrow(ax, c1_x + col_w + 0.008, mid_y + dy, c2_x - 0.008, mid_y + dy, color=NAVY)
        _draw_arrow(ax, c2_x + col_w + 0.008, mid_y + dy, c3_x - 0.008, mid_y + dy, color=TEAL)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig7_digital_twin_roadmap.png"
    pdf_path = out_dir / "fig7_digital_twin_roadmap.pdf"
    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    plt.close(fig)
    print(f"[saved] {png_path}\n[saved] {pdf_path}")
    return png_path, pdf_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build Figure 7: Roadmap Digital Twin.")
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(args.out_dir)


if __name__ == "__main__":
    main()
