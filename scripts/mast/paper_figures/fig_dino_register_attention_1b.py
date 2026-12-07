#!/usr/bin/env python3
"""Supplementary Slide — Inside IGNITE-MAST-v1 (951M): Late-Layer Physics Attention.

Grounded 100% in exact extracted general diagnostic late-layer (L18-L23) spatial self-attention
from IGNITE-MAST-v1 (951M, step 3,500, use_ema=False), with register and device tokens discarded
and attention renormalized purely over the 507 physical diagnostic tokens (DINOv2 protocol):
  /models/intermediate/mast/v4_fpp_5ms/eval/physics_attn_1b.pt

Strictly 2 large, ultra-clean panels (exact 16:9 widescreen, 4800 x 2700 px @ 300 DPI PNG + PDF):
  - Panel A (Left): Held-out Shot #28308 raw 500 kHz Mirnov spectrogram + unweighted general
    late-layer diagnostic attention (L18-L23, all 24 heads, all 507 diagnostics) tracking the
    descending MHD harmonic chirps directly into the 315 ms mode lock.
  - Panel B (Right): Clean 9x9 cross-diagnostic late-layer attention enrichment matrix (L18-L23,
    4 held-out discharges, registers discarded) covering all 19 raw MAST diagnostic families.

Zero subtitles, zero badges, zero bottom footnotes — big projector-ready typography throughout.
Strictly CPU-only.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from style import (  # noqa: E402
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    INK,
    LIGHT_SLATE,
    NAVY,
    TEAL,
    VERMILION,
    WHITE,
    apply_style,
)

DEFAULT_DATA_PT = Path("/models/intermediate/mast/v4_fpp_5ms/eval/physics_attn_1b.pt")

# Exact 100% coverage of all 19 raw MAST diagnostics (507 tokens) — Registers & Device EXCLUDED!
DIAG_FAMILIES: list[tuple[str, list[str]]] = [
    ("Magnetics", ["magnetics_slow", "pf_passive"]),
    ("Actuators", ["actuators_out"]),
    ("Thomson Te/ne", ["thomson_te", "thomson_ne"]),
    ("Mirnov MHD", ["mirnov_omv", "mirnov_cc"]),
    ("SXR / Bolo", ["sxr_upper", "sxr_lower", "sxr_tangential", "sxr_level_stats", "bolometer"]),
    ("D-α / Div. IR", ["dalpha", "divertor_ir"]),
    ("CXRS / HXR", ["cxrs", "hxr_disruption"]),
    ("60 kHz RBB", ["rbb"]),
    ("Visible Cam", ["camera_rgb", "camera_rgb_stats"]),
]


def _in_rect(x_in: float, y_in: float, w_in: float, h_in: float, fw: float = 16.0, fh: float = 9.0) -> list[float]:
    return [x_in / fw, y_in / fh, w_in / fw, h_in / fh]


def _compute_clean_diag_enrichment(data: dict) -> np.ndarray:
    """Compute (9, 9) diagnostic-only late-layer (L18-23) attention enrichment (x uniform 1/507)."""
    diag_mods = data["diag_mods"]
    midx = {m["name"]: i for i, m in enumerate(diag_mods)}
    ntok = {m["name"]: int(m["n_tok"]) for m in diag_mods}
    n_diag = int(data["meta"]["n_diag_tokens"])  # 507
    sids = list(data["shots"].keys())

    # (24, 24, 19, 19) averaged across all 4 held-out shots -> L18..L23 head mean -> (19, 19)
    mass_4s = torch.stack([data["shots"][sid]["diag_mod_attn_mass"] for sid in sids]).mean(dim=0)
    m_late = mass_4s[18:24].mean(dim=(0, 1)).numpy()

    nf = len(DIAG_FAMILIES)
    enrich = np.zeros((nf, nf), dtype=np.float64)
    for qi, (_qn, qms) in enumerate(DIAG_FAMILIES):
        qw = np.array([ntok[m] for m in qms], dtype=np.float64)
        qw /= qw.sum()
        for ki, (_kn, kms) in enumerate(DIAG_FAMILIES):
            k_nt = sum(ntok[m] for m in kms)
            val = sum(w * sum(float(m_late[midx[qm], midx[km]]) for km in kms) for w, qm in zip(qw, qms))
            enrich[qi, ki] = (val / float(k_nt)) * float(n_diag)
    return enrich


def build_figure(
    data_pt: Path = DEFAULT_DATA_PT,
    out_dir: Path = DEFAULT_OUT_DIR,
    stem: str = "fig_dino_register_attention_1b",
) -> tuple[Path, Path]:
    apply_style(base_font=13.5)
    data = torch.load(data_pt, map_location="cpu", weights_only=False)

    # -------------------------------------------------------------------------
    # Panel A Data: Held-Out Shot #28308 (live plasma 60 -> 460 ms, 0 -> 250 kHz)
    # -------------------------------------------------------------------------
    sid = 28308
    s = data["shots"][sid]
    f0, f1 = 12, 92  # 60 ms .. 460 ms (400 ms live plasma window)
    t_lo, t_hi = f0 * 5.0, f1 * 5.0

    spec_2d = s["omv_spec_2d"][:, f0 * 20 : f1 * 20].astype(np.float32)  # (256, 80*20)
    vmin_s, vmax_s = np.percentile(spec_2d, [5.0, 99.5])

    # General late-layer (L18-L23, all 24 heads, all 507 diagnostics, registers excluded!)
    # Express in exact enrichment units (x uniform 1/507)
    n_diag = float(data["meta"]["n_diag_tokens"])
    attn_tf = s["omv_qgrp_tf"].mean(dim=0)[0, f0:f1].numpy().T * n_diag  # (64, 80) in x uniform!
    vmin_a, vmax_a = 0.80, 2.00

    # -------------------------------------------------------------------------
    # Panel B Data: Clean 9x9 Diagnostic-Only Late-Layer Enrichment (L18-23)
    # -------------------------------------------------------------------------
    enrich_b = _compute_clean_diag_enrichment(data)

    # =========================================================================
    # Exact 16:9 Widescreen Canvas (4800 x 2700 px @ 300 DPI) — 2 BIG PANELS!
    # =========================================================================
    FW, FH = 16.0, 9.0
    fig = plt.figure(figsize=(FW, FH), facecolor=WHITE)

    # Title ONLY — ZERO subtitle, ZERO badge, ZERO bottom footnote!
    fig.text(
        0.44 / FW, 8.60 / FH,
        "Inside IGNITE-MAST-v1 (951M): Late-Layer Physics Attention",
        fontsize=23.5, fontweight="bold", color=INK, ha="left", va="top",
    )

    PANEL_TITLE_Y = 7.78 / FH

    # =========================================================================
    # PANEL A (Left): 500 kHz Mirnov Spectrogram + General Late-Layer Attention
    # =========================================================================
    ax_x0 = 0.96
    ax_w = 7.22  # right edge 8.18 in
    row_h = 2.86
    gap_row = 0.22
    y_bot = 1.48
    y_top = y_bot + row_h + gap_row  # 4.56 .. 7.42 in

    fig.text(
        0.44 / FW, PANEL_TITLE_Y,
        "A   500 kHz Mirnov MHD & Late-Layer Attention (#28308)",
        fontsize=16.2, fontweight="bold", color=INK, ha="left", va="bottom",
    )

    ext = [t_lo, t_hi, 0.0, 250.0]
    t_lock = 315.0  # exact mode-lock time where descending chirp reaches 0 kHz

    # --- Top Row: Raw 500 kHz Mirnov Spectrogram ---
    ax_a1 = fig.add_axes(_in_rect(ax_x0, y_top, ax_w, row_h, FW, FH))
    ax_a1.imshow(
        spec_2d, origin="lower", aspect="auto", extent=ext,
        cmap="Blues", vmin=vmin_s, vmax=vmax_s, interpolation="bilinear",
    )
    ax_a1.axvline(t_lock, color=VERMILION, linestyle="--", linewidth=2.0, alpha=0.92, zorder=4)
    ax_a1.text(
        t_lock + 6.0, 232.0, "Mode lock (315 ms)",
        fontsize=12.4, fontweight="bold", color=VERMILION, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=WHITE, edgecolor=VERMILION, linewidth=1.1, alpha=0.94),
        zorder=5,
    )
    ax_a1.text(
        0.018, 0.92, "Raw 500 kHz Mirnov",
        transform=ax_a1.transAxes, fontsize=13.2, fontweight="bold", color=INK,
        ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=WHITE, edgecolor=DARK_SLATE, linewidth=1.2, alpha=0.95),
        zorder=6,
    )
    ax_a1.set_yticks([0, 125, 250])
    ax_a1.set_yticklabels(["0", "125", "250"], fontsize=13.0, color=DARK_SLATE)
    ax_a1.set_xticks([100, 150, 200, 250, 300, 350, 400, 450])
    ax_a1.set_xticklabels([])
    ax_a1.tick_params(axis="x", length=0)
    ax_a1.tick_params(axis="y", length=4.5, width=1.0)
    for sp in ax_a1.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(DARK_SLATE)
        sp.set_linewidth(1.1)

    # --- Bottom Row: General Late-Layer Diagnostic Attention (L18-23, All 24 Heads, Registers Excluded) ---
    ax_a2 = fig.add_axes(_in_rect(ax_x0, y_bot, ax_w, row_h, FW, FH))
    im_a = ax_a2.imshow(
        attn_tf, origin="lower", aspect="auto", extent=ext,
        cmap="inferno", vmin=vmin_a, vmax=vmax_a, interpolation="bilinear",
    )
    ax_a2.axvline(t_lock, color=WHITE, linestyle="--", linewidth=2.0, alpha=0.88, zorder=4)
    ax_a2.text(
        0.018, 0.92, "Late-Layer Attention (L18–23 · All Heads)",
        transform=ax_a2.transAxes, fontsize=13.2, fontweight="bold", color=INK,
        ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=WHITE, edgecolor=VERMILION, linewidth=1.3, alpha=0.95),
        zorder=6,
    )
    ax_a2.annotate(
        "Descending MHD\nharmonic chirps (2.1×)",
        xy=(291.0, 92.0),
        xytext=(324.0, 190.0),
        fontsize=12.0, fontweight="bold", color=WHITE,
        ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#1A1328", edgecolor="#FBBF24", linewidth=1.3, alpha=0.92),
        arrowprops=dict(arrowstyle="-|>", color="#FBBF24", lw=2.0, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )

    ax_a2.set_yticks([0, 125, 250])
    ax_a2.set_yticklabels(["0", "125", "250"], fontsize=13.0, color=DARK_SLATE)
    ax_a2.set_xticks([100, 150, 200, 250, 300, 350, 400, 450])
    ax_a2.set_xticklabels(["100", "150", "200", "250", "300", "350", "400", "450"], fontsize=13.0, color=DARK_SLATE)
    ax_a2.tick_params(axis="both", length=4.5, width=1.0)
    ax_a2.set_xlabel("Time (ms)", fontsize=14.4, fontweight="bold", color=DARK_SLATE, labelpad=8)
    for sp in ax_a2.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(DARK_SLATE)
        sp.set_linewidth(1.1)

    # Shared y-axis label centered across both Panel A spectrograms
    fig.text(
        0.34 / FW, (y_bot + row_h + 0.5 * gap_row) / FH,
        "Frequency (kHz)",
        fontsize=14.4, fontweight="bold", color=DARK_SLATE,
        ha="center", va="center", rotation=90,
    )

    # Clean vertical colorbar beside bottom attention spectrogram (x: 8.30..8.51 in)
    cax_a = fig.add_axes(_in_rect(8.30, y_bot, 0.21, row_h, FW, FH))
    cb_a = fig.colorbar(im_a, cax=cax_a, orientation="vertical")
    cb_a.set_ticks([0.8, 1.2, 1.6, 2.0])
    cb_a.set_ticklabels(["0.8×", "1.2×", "1.6×", "2.0×"])
    cb_a.ax.tick_params(labelsize=12.0, length=3.5, colors=DARK_SLATE)
    cb_a.set_label("Attn (× unif.)", fontsize=12.6, fontweight="bold", color=INK, labelpad=6)
    cb_a.outline.set_edgecolor(LIGHT_SLATE)
    cb_a.outline.set_linewidth(0.9)

    # =========================================================================
    # PANEL B (Right): Clean 9x9 Cross-Diagnostic Late-Layer Attention (L18-23)
    # =========================================================================
    hm_size = 4.66
    hm_x = 10.92  # ends at 15.58 in (generous 1.7+ in gutter after Panel A colorbar!)
    hm_y = 2.76   # top edge 7.42 in, identically aligned with Panel A top!

    fig.text(
        9.86 / FW, PANEL_TITLE_Y,
        "B   Cross-Diagnostic Attention (L18–23)",
        fontsize=16.2, fontweight="bold", color=INK, ha="left", va="bottom",
    )

    ax_b = fig.add_axes(_in_rect(hm_x, hm_y, hm_size, hm_size, FW, FH))

    cmap_b = LinearSegmentedColormap.from_list(
        "ignite_phys_attn",
        ["#F8FAFC", "#D6ECEC", "#5CA9A9", "#21618C", "#1B365D", "#0D1E38"],
        N=256,
    )
    norm_b = PowerNorm(gamma=0.78, vmin=0.35, vmax=3.5)
    im_b = ax_b.imshow(enrich_b, cmap=cmap_b, norm=norm_b, aspect="equal", interpolation="nearest")

    fam_labels = [f[0] for f in DIAG_FAMILIES]
    n_f = len(fam_labels)
    ax_b.set_xticks(np.arange(n_f))
    ax_b.set_yticks(np.arange(n_f))
    ax_b.set_xticklabels(fam_labels, rotation=38, ha="right", rotation_mode="anchor", fontsize=12.8, color=DARK_SLATE)
    ax_b.set_yticklabels(fam_labels, fontsize=13.0, color=DARK_SLATE)

    ax_b.set_xticks(np.arange(-0.5, n_f, 1), minor=True)
    ax_b.set_yticks(np.arange(-0.5, n_f, 1), minor=True)
    ax_b.grid(which="minor", color=WHITE, linestyle="-", linewidth=1.35)
    ax_b.tick_params(which="minor", length=0)
    ax_b.tick_params(which="major", length=4.0, width=1.0, pad=5)

    for sp in ax_b.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(DARK_SLATE)
        sp.set_linewidth(1.1)

    for r_i in range(n_f):
        for c_i in range(n_f):
            val = float(enrich_b[r_i, c_i])
            if val >= 1.35:
                txt_col = WHITE if val >= 1.85 else INK
                ax_b.text(
                    c_i, r_i, f"{val:.1f}",
                    ha="center", va="center",
                    fontsize=11.8,
                    fontweight="bold" if val >= 1.50 else "normal",
                    color=txt_col,
                    zorder=6,
                )

    # Clean horizontal colorbar cleanly below Panel B rotated x-tick labels
    cax_b = fig.add_axes(_in_rect(hm_x, 1.12, hm_size, 0.28, FW, FH))
    cb_b = fig.colorbar(im_b, cax=cax_b, orientation="horizontal")
    cb_b.set_ticks([0.5, 1.0, 2.0, 3.0, 3.5])
    cb_b.ax.set_xticklabels(["0.5×", "1×", "2×", "3×", "3.5×"])
    cb_b.set_label("Attention Enrichment (× uniform)", fontsize=13.2, fontweight="bold", color=INK, labelpad=6)
    cb_b.ax.tick_params(labelsize=12.4, length=3.5, colors=DARK_SLATE)
    cb_b.outline.set_edgecolor(LIGHT_SLATE)
    cb_b.outline.set_linewidth(0.9)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    plt.close(fig)
    print(f"[saved] {png_path}\n[saved] {pdf_path}")
    return png_path, pdf_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build Slide 18: Inside IGNITE-MAST-v1 (951M) Late-Layer Physics Attention.")
    p.add_argument("--data_pt", type=Path, default=DEFAULT_DATA_PT)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--stem", type=str, default="fig_dino_register_attention_1b")
    args = p.parse_args()
    build_figure(args.data_pt, args.out_dir, args.stem)


if __name__ == "__main__":
    main()
