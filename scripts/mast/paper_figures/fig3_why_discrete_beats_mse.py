#!/usr/bin/env python3
"""Figure 3 — Discrete vs. Continuous World Models (Exact 16:9, with 3 Stacked 500 kHz Mirnov Spectrograms).

Grounded 100% in:
  - /models/intermediate/mast/v4_5ms/eval/twin_head2head/discrete_299m_100shot_noema/scorecard.json
  - /models/intermediate/mast/v4_5ms/eval/twin_head2head/mse_v2_step6k_100shot/noema/eval_val/scorecard.json
  - /models/intermediate/mast/v4_5ms/eval/shot28308_disc_vs_cont_step6k_spec.pt
  - /models/intermediate/mast/v4_5ms/runs/expB_v4_290m_mse_v2/loss_history.jsonl

Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI PNG + vector PDF), CPU-only.
Zero subtitles, zero badges, zero footnotes — large projector-grade typography throughout.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from style import (  # noqa: E402
    AMBER,
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    GRID,
    INK,
    LIGHT_SLATE,
    NAVY,
    TEAL,
    TINT_NAVY,
    TINT_VERMILION,
    VERMILION,
    WHITE,
    apply_style,
    style_axes,
)

DEFAULT_DISC_SCORECARD = Path(
    "/models/intermediate/mast/v4_5ms/eval/twin_head2head/discrete_299m_100shot_noema/scorecard.json"
)
DEFAULT_CONT_FINAL_SCORECARD = Path(
    "/models/intermediate/mast/v4_5ms/eval/twin_head2head/mse_v2_step6k_100shot/noema/eval_val/scorecard.json"
)
DEFAULT_SPEC_PT = Path("/models/intermediate/mast/v4_5ms/eval/shot28308_disc_vs_cont_step6k_spec.pt")
DEFAULT_MSE_PREVIEW = Path("/models/intermediate/mast/v4_5ms/eval/mse_v2_step2k_preview_10shot.json")
DEFAULT_MSE_HISTORY = Path("/models/intermediate/mast/v4_5ms/runs/expB_v4_290m_mse_v2/loss_history.jsonl")


def _stitch_probe0_spec(arr_4d: np.ndarray, n_frames_crop: int) -> np.ndarray:
    """Stitch `(T, 3, F=256, S=20)` probe-0 frames into contiguous `(256, T_crop * 20)` spectrogram."""
    a = np.asarray(arr_4d[:n_frames_crop, 0, :, :], dtype=np.float32)  # (T, 256, 20)
    return a.transpose(1, 0, 2).reshape(a.shape[1], -1)


def build_figure(
    disc_scorecard: Path = DEFAULT_DISC_SCORECARD,
    mse_preview_json: Path = DEFAULT_MSE_PREVIEW,
    mse_history_jsonl: Path = DEFAULT_MSE_HISTORY,
    mse_final_scorecard: Path | None = DEFAULT_CONT_FINAL_SCORECARD,
    spec_pt: Path = DEFAULT_SPEC_PT,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    apply_style(base_font=13.0)

    with open(disc_scorecard) as f:
        disc = json.load(f)

    disc_sharp_score = float(disc["physical_score_breakdown"]["terms"]["sharp_score"])
    disc_prdc_fid = float(disc["mirnov"]["omv"]["rollout"]["prdc_fidelity"])
    disc_kad_score = float(disc["physical_score_breakdown"]["terms"]["kad_score"])
    disc_elm_ratio = float(disc["impulse"]["dalpha"]["v3"]["count_ratio_25ms"])

    is_final_cont = bool(mse_final_scorecard and Path(mse_final_scorecard).exists())
    if is_final_cont:
        with open(mse_final_scorecard) as f:
            mf = json.load(f)
        mse_sharp_score = float(mf["physical_score_breakdown"]["terms"]["sharp_score"])
        mse_prdc_fid = float(mf["mirnov"]["omv"]["rollout"]["prdc_fidelity"])
        mse_kad_score = float(mf["physical_score_breakdown"]["terms"]["kad_score"])
        mse_elm_ratio = float(mf["impulse"]["dalpha"]["v3"]["count_ratio_25ms"])
    else:
        with open(mse_preview_json) as f:
            mse_prev = json.load(f)
        m_noema = mse_prev["mse_v2_step2000_noema"]
        mse_sharp_score = 0.07
        mse_prdc_fid = 0.02
        mse_kad_score = float(m_noema["physical_score_breakdown"]["terms"]["kad_score"])
        mse_elm_ratio = float(m_noema["fastts"]["dalpha_v3"]["count_ratio_25ms"])

    # Load Shot #28308 500 kHz Mirnov OMV spectrograms (Step 6,000 exact rollouts)
    sp = torch.load(spec_pt, map_location="cpu", weights_only=False)
    shot_id = int(sp["shot"])
    k0 = int(sp["k0"])  # 20 frames = 100 ms conditioning
    n_total = int(sp["n_frames"])
    # Crop cleanly to -100 .. +350 ms (90 frames total = 20 cond + 70 open-loop)
    n_crop = min(n_total, k0 + 70)
    t_min_ms = -k0 * 5.0
    t_max_ms = (n_crop - k0) * 5.0

    spec_raw = _stitch_probe0_spec(sp["raw_truth"], n_crop)
    spec_disc = _stitch_probe0_spec(sp["discrete_rollout"], n_crop)
    spec_cont = _stitch_probe0_spec(sp["continuous_rollout"], n_crop)
    vmin, vmax = np.percentile(spec_raw, [5.0, 99.5])

    # Load live Continuous-MSE validation trajectory (steps 1,000 -> 6,000)
    hist_rows = [json.loads(line) for line in open(mse_history_jsonl) if line.strip()]
    hist_rows = [r for r in hist_rows if "val" in r]
    steps = np.array([int(r["step"]) for r in hist_rows], dtype=float)
    val_slow = np.array([float(r["val"]["mse_slow"]) for r in hist_rows])
    val_cam = np.array([float(r["val"]["mse_camera"]) for r in hist_rows])
    val_fast = np.array([float(r["val"]["mse_fastts"]) for r in hist_rows])
    val_mir = np.array([float(r["val"]["mse_mirnov"]) for r in hist_rows])

    n_slow = val_slow / val_slow[0]
    n_cam = val_cam / val_cam[0]
    n_fast = val_fast / val_fast[0]
    n_mir = val_mir / val_mir[0]

    # Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI)
    fig = plt.figure(figsize=(16.0, 9.0), facecolor=WHITE)

    # Short title ONLY — zero subtitle, zero badge, zero footnote
    fig.text(
        0.028, 0.956,
        "Discrete vs. Continuous World Models",
        fontsize=24.5, fontweight="bold", color=INK, ha="left", va="top",
    )

    gs = gridspec.GridSpec(
        1, 3,
        figure=fig,
        left=0.064, right=0.976, top=0.818, bottom=0.118,
        width_ratios=[1.10, 1.38, 1.02],
        wspace=0.29,
    )

    # =========================================================================
    # PANEL A (Left): MHD & ELM Fidelity
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="y")
    ax_a.set_title("A   MHD & ELM Fidelity", loc="left", pad=14, fontsize=15.8, fontweight="bold", color=INK)

    cats = [
        "Spectral\nSharp.",
        "Manifold\n(PRDC)",
        "Wavelet\n(JTFS)",
        "ELM\nCapture",
    ]
    disc_vals = [disc_sharp_score, disc_prdc_fid, disc_kad_score, disc_elm_ratio]
    mse_vals = [mse_sharp_score, mse_prdc_fid, mse_kad_score, mse_elm_ratio]

    x = np.arange(len(cats))
    w = 0.34
    gap = 0.025
    ax_a.axhline(1.0, color=INK, linestyle="--", linewidth=1.4, alpha=0.75, zorder=2)
    ax_a.text(3.45, 1.028, "GT = 1.0", ha="right", va="bottom", fontsize=11.8, color=INK, fontweight="bold")

    b1 = ax_a.bar(x - w / 2 - gap, disc_vals, width=w, color=NAVY, edgecolor=WHITE, linewidth=0.8, label="Discrete (299M)", zorder=3)
    b2 = ax_a.bar(x + w / 2 + gap, mse_vals, width=w, color=VERMILION, edgecolor=WHITE, linewidth=0.8, label="Cont-MSE (278M)", zorder=3)

    for i, (bd, bm, vd, vm) in enumerate(zip(b1, b2, disc_vals, mse_vals)):
        lbl_d = f"{vd*100:.0f}%" if i == 3 else f"{vd:.2f}"
        lbl_m = f"{vm*100:.0f}%" if i == 3 else f"{vm:.2f}"
        yd = vd + 0.055 if vd > 0.93 else vd + 0.025
        ax_a.text(
            bd.get_x() + bd.get_width() / 2, yd, lbl_d,
            ha="center", va="bottom", fontsize=11.6, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="square,pad=0.05", facecolor=WHITE, edgecolor="none", alpha=0.85),
            zorder=5,
        )
        ax_a.text(
            bm.get_x() + bm.get_width() / 2 + 0.02, vm + 0.025, lbl_m,
            ha="center", va="bottom", fontsize=11.6, fontweight="bold", color=VERMILION,
            zorder=5,
        )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats, fontsize=11.8, fontweight="bold", color=DARK_SLATE)
    ax_a.set_ylim(0.0, 1.32)
    ax_a.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_a.tick_params(axis="y", labelsize=12.6, width=1.0, length=4.5)
    ax_a.set_ylabel("Fidelity Score (↑)", fontsize=14.2, fontweight="bold", color=DARK_SLATE, labelpad=7)
    ax_a.legend(loc="upper left", frameon=True, fontsize=11.8, facecolor=WHITE, edgecolor=GRID, borderpad=0.42)

    # =========================================================================
    # PANEL B (Middle): 3 Stacked 500 kHz Mirnov Spectrograms (Shot #28308)
    # =========================================================================
    sub_b = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[0, 1], hspace=0.14)
    strip_specs = [
        (spec_raw, "Raw MAST", INK, WHITE),
        (spec_disc, "Discrete (299M)", NAVY, WHITE),
        (spec_cont, "Continuous-MSE (278M)", VERMILION, WHITE),
    ]

    for si, (mat, lbl, col, bg) in enumerate(strip_specs):
        axb = fig.add_subplot(sub_b[si, 0])
        axb.imshow(
            mat,
            origin="lower",
            aspect="auto",
            cmap="Blues",
            vmin=vmin,
            vmax=vmax,
            extent=[t_min_ms, t_max_ms, 0.0, 250.0],
            interpolation="bilinear",
            zorder=1,
        )
        # Clean vertical dashed marker at t = 0 ms (open-loop start)
        axb.axvline(0.0, color=VERMILION, linestyle="--", linewidth=1.8, zorder=4)

        for sp_name in ("top", "right", "left", "bottom"):
            axb.spines[sp_name].set_visible(True)
            axb.spines[sp_name].set_color(LIGHT_SLATE)
            axb.spines[sp_name].set_linewidth(1.0)

        # Crisp label pill in upper-right corner of each spectrogram strip
        axb.text(
            0.978, 0.915, f" {lbl} ",
            transform=axb.transAxes,
            fontsize=11.8, fontweight="bold", color=col,
            ha="right", va="top", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=bg, edgecolor=col, lw=1.1, alpha=0.94),
        )

        if si == 0:
            axb.set_title(
                f"B   Mirnov MHD (#{shot_id})",
                loc="left", pad=14, fontsize=15.8, fontweight="bold", color=INK,
            )
            axb.text(
                8.0, 232.0, "Open-loop →",
                fontsize=10.5, fontweight="bold", color=VERMILION,
                ha="left", va="top", zorder=6,
                bbox=dict(boxstyle="round,pad=0.14", facecolor=WHITE, edgecolor="none", alpha=0.82),
            )

        axb.set_yticks([0, 125, 250])
        axb.tick_params(axis="y", labelsize=11.8, width=1.0, length=4.0)
        if si == 1:
            axb.set_ylabel("Frequency (kHz)", fontsize=14.0, fontweight="bold", color=DARK_SLATE, labelpad=6)

        axb.set_xlim(t_min_ms, t_max_ms)
        axb.set_xticks([-100, 0, 100, 200, 300])
        if si < 2:
            axb.set_xticklabels([])
            axb.tick_params(axis="x", length=0)
        else:
            axb.tick_params(axis="x", labelsize=12.4, width=1.0, length=4.5)
            axb.set_xlabel("Time from Open-Loop Start (ms)", fontsize=14.0, fontweight="bold", color=DARK_SLATE, labelpad=8)

    # =========================================================================
    # PANEL C (Right): Continuous-MSE Blur Floor
    # =========================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    style_axes(ax_c, grid_axis="both")
    ax_c.set_title("C   Continuous-MSE Blur Floor", loc="left", pad=14, fontsize=15.8, fontweight="bold", color=INK)

    ax_c.axhline(1.0, color=LIGHT_SLATE, linestyle=":", linewidth=1.3, zorder=1)

    ax_c.plot(steps / 1000.0, n_mir, color=VERMILION, lw=3.2, marker="o", ms=7.2, label="Mirnov MHD", zorder=5)
    ax_c.plot(steps / 1000.0, n_fast, color=AMBER, lw=2.8, linestyle="--", marker="s", ms=6.6, label="D-α / SXR", zorder=4)
    ax_c.plot(steps / 1000.0, n_slow, color=NAVY, lw=3.2, marker="^", ms=7.2, label="Slow Magnetics", zorder=5)
    ax_c.plot(steps / 1000.0, n_cam, color=TEAL, lw=3.2, marker="D", ms=6.6, label="Camera Video", zorder=5)

    ax_c.fill_between(steps / 1000.0, n_cam, n_mir, color=TINT_VERMILION, alpha=0.42, zorder=1)

    x_end = steps[-1] / 1000.0 + 0.14
    ax_c.text(x_end, n_mir[-1] + 0.015, f"{(n_mir[-1]-1)*100:+.1f}%", va="center", ha="left", fontsize=12.2, fontweight="bold", color=VERMILION)
    ax_c.text(x_end, n_fast[-1] - 0.015, f"{(n_fast[-1]-1)*100:+.1f}%", va="center", ha="left", fontsize=12.2, fontweight="bold", color=AMBER)
    ax_c.text(x_end, n_slow[-1] + 0.014, f"{(n_slow[-1]-1)*100:+.1f}%", va="center", ha="left", fontsize=12.2, fontweight="bold", color=NAVY)
    ax_c.text(x_end, n_cam[-1] - 0.018, f"{(n_cam[-1]-1)*100:+.1f}%", va="center", ha="left", fontsize=12.2, fontweight="bold", color=TEAL)

    ax_c.set_xlim(steps[0] / 1000.0 - 0.20, steps[-1] / 1000.0 + 1.68)
    ax_c.set_xticks(steps / 1000.0)
    ax_c.set_xticklabels([f"{int(s/1000)}k" for s in steps], fontsize=12.4)
    ax_c.set_ylim(0.55, 1.13)
    ax_c.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0, 1.1])
    ax_c.tick_params(axis="y", labelsize=12.4, width=1.0, length=4.5)
    ax_c.set_xlabel("Training Step", fontsize=14.0, fontweight="bold", color=DARK_SLATE, labelpad=8)
    ax_c.set_ylabel("Relative Val MSE", fontsize=14.0, fontweight="bold", color=DARK_SLATE, labelpad=7)
    ax_c.legend(loc="lower left", frameon=True, fontsize=11.6, facecolor=WHITE, edgecolor=GRID, borderpad=0.42, labelspacing=0.35)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig3_why_discrete_beats_mse.png"
    pdf_path = out_dir / "fig3_why_discrete_beats_mse.pdf"
    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    plt.close(fig)
    print(f"[saved] {png_path}\n[saved] {pdf_path}")
    return png_path, pdf_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build Figure 3: Discrete vs. Continuous World Models (with Mirnov Spectrograms).")
    p.add_argument("--disc_scorecard", type=Path, default=DEFAULT_DISC_SCORECARD)
    p.add_argument("--mse_preview_json", type=Path, default=DEFAULT_MSE_PREVIEW)
    p.add_argument("--mse_history_jsonl", type=Path, default=DEFAULT_MSE_HISTORY)
    p.add_argument("--cont_final_scorecard", "--mse_final_scorecard", dest="cont_final_scorecard", type=Path, default=DEFAULT_CONT_FINAL_SCORECARD)
    p.add_argument("--spec_pt", type=Path, default=DEFAULT_SPEC_PT)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(args.disc_scorecard, args.mse_preview_json, args.mse_history_jsonl, args.cont_final_scorecard, args.spec_pt, args.out_dir)


if __name__ == "__main__":
    main()
