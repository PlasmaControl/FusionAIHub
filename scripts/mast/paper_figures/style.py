#!/usr/bin/env python3
"""Unified Nature / NeurIPS / Invited-Talk Visual Design System for IGNITE-MAST."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ---------------------------------------------------------------------------
# Colorblind-safe, restrained Nature / Okabe-Ito-derived palette
# ---------------------------------------------------------------------------
NAVY = "#1B365D"         # Primary flagship (IGNITE Discrete / Main result)
TEAL = "#008080"         # Secondary flagship (IGNITE 951M Raw-Only / Model rollout)
BLUE_ACCENT = "#2B6CB0"  # Clean mid-blue accent
VERMILION = "#D55E00"    # Contrast / Continuous-MSE / Permuted control / Warning
AMBER = "#E69F00"        # Secondary warm accent / TokaMind / Tier 2 highlight
GOLD_DARK = "#B45309"    # High-contrast dark amber for text on white
SLATE = "#6B7280"        # Muted baseline (Persistence, From-Scratch, secondary)
LIGHT_SLATE = "#9CA3AF"  # Subtle bars, borders, ticks
DARK_SLATE = "#374151"   # Strong neutral (Commands-Only Ridge, axis labels)
INK = "#111827"          # Titles, Ground Truth lines, primary dark text
MUTED = "#4B5563"        # Subtitles, footnotes
GRID = "#E5E7EB"         # Faint gridlines
WHITE = "#FFFFFF"

# Soft tint backgrounds for cards / callouts / shaded regions
TINT_NAVY = "#EDF2F7"
TINT_TEAL = "#E6F4F4"
TINT_AMBER = "#FEF6E6"
TINT_VERMILION = "#FDEEE8"
TINT_SLATE = "#F3F4F6"
TINT_COND = "#EFF4FA"    # Conditioning window shading

DEFAULT_OUT_DIR = Path("/models/intermediate/mast/v4_fpp_5ms/eval/presentation_figures")


def apply_style(base_font: float = 10.0) -> None:
    """Apply unified clean Nature/NeurIPS Matplotlib typography & spine defaults."""
    plt.rcParams.update({
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": base_font,
        "axes.titlesize": base_font + 1.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": base_font + 0.5,
        "axes.labelweight": "normal",
        "axes.labelcolor": DARK_SLATE,
        "axes.edgecolor": LIGHT_SLATE,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.75,
        "grid.alpha": 0.95,
        "xtick.color": DARK_SLATE,
        "ytick.color": DARK_SLATE,
        "xtick.labelsize": base_font - 0.5,
        "ytick.labelsize": base_font - 0.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "legend.frameon": True,
        "legend.facecolor": WHITE,
        "legend.edgecolor": GRID,
        "legend.framealpha": 0.95,
        "legend.fontsize": base_font - 0.5,
        "pdf.fonttype": 42,   # TrueType fonts in vector PDF
        "ps.fonttype": 42,
        "mathtext.default": "regular",
    })


def style_axes(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    """Enforce clean axes with hidden top/right spines and subtle gridlines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(LIGHT_SLATE)
    ax.spines["bottom"].set_color(LIGHT_SLATE)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.75, alpha=0.95, zorder=0)
    else:
        ax.grid(False)


def add_panel_title(
    ax: plt.Axes,
    letter: str,
    title: str,
    subtitle: str | None = None,
    pad: float = 10.0,
    fontsize: float = 11.5,
) -> None:
    """Add clean Nature-style bold panel letter + title."""
    full = f"{letter}   {title}"
    if subtitle:
        full += f"\n{subtitle}"
    ax.set_title(
        full,
        loc="left",
        pad=pad,
        fontsize=fontsize,
        fontweight="bold",
        color=INK,
        linespacing=1.25,
    )


def add_header(
    fig: plt.Figure,
    title: str,
    subtitle: str | None = None,
    badge: str | None = None,
    badge_color: str = NAVY,
    badge_bg: str = TINT_NAVY,
    title_y: float = 0.965,
    subtitle_y: float = 0.922,
    left_x: float = 0.025,
    title_size: float = 15.0,
    subtitle_size: float = 10.5,
) -> None:
    """Add crisp left-aligned slide header + optional top-right status pill."""
    fig.text(
        left_x, title_y, title,
        fontsize=title_size, fontweight="bold", color=INK,
        ha="left", va="top",
    )
    if subtitle:
        fig.text(
            left_x, subtitle_y, subtitle,
            fontsize=subtitle_size, color=MUTED,
            ha="left", va="top",
        )
    if badge:
        fig.text(
            1.0 - left_x, title_y - 0.004, f"  {badge}  ",
            fontsize=9.0, fontweight="bold", color=badge_color,
            ha="right", va="top",
            bbox=dict(
                boxstyle="round,pad=0.35,rounding_size=0.35",
                facecolor=badge_bg,
                edgecolor=badge_color,
                linewidth=1.0,
            ),
        )


def add_footnote(fig: plt.Figure, text: str, x: float = 0.025, y: float = 0.015, fontsize: float = 8.5) -> None:
    """Add subtle bottom-left provenance / methodological footnote."""
    fig.text(
        x, y, text,
        fontsize=fontsize, color=SLATE, style="italic",
        ha="left", va="bottom",
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300) -> tuple[Path, Path]:
    """Save figure as both 300-DPI PNG and vector PDF."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=dpi, facecolor=WHITE, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(pdf_path, facecolor=WHITE, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[saved] {png_path}\n[saved] {pdf_path}")
    return png_path, pdf_path


def format_ci(lo: float, hi: float, center: float) -> tuple[float, float]:
    """Convert [lo, hi] CI to non-negative asymmetric yerr lengths."""
    return max(0.0, center - lo), max(0.0, hi - center)


def draw_rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 1.2,
    rounding: float = 0.018,
    zorder: int = 2,
) -> mpatches.FancyBboxPatch:
    """Draw a clean rounded rectangle in axes/figure-normalized coordinates."""
    patch = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch
