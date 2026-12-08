#!/usr/bin/env python3
"""Supplement Slide — Why Pixelwise L2 Breaks on Stochastic MHD (TokaMark 4-5*).

Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI PNG + vector PDF), CPU-only.
Zero subtitle, zero bottom footnote — large projector-grade fonts throughout.

Grounded 100% in:
  - /models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report_17of17/same_split_tokamark_report.json
  - /models/intermediate/mast/v3_5ms/eval/sealed_tokamark_test_official/ignite_v3/task_4-5/score.json
  - /models/intermediate/mast/v4_5ms/eval/shot28308_disc_vs_cont_step6k_spec.pt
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
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    INK,
    LIGHT_SLATE,
    NAVY,
    TEAL,
    TINT_VERMILION,
    VERMILION,
    WHITE,
    apply_style,
    style_axes,
)

DEFAULT_REPORT_JSON = Path(
    "/models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report_17of17/same_split_tokamark_report.json"
)
DEFAULT_SEALED_45 = Path(
    "/models/intermediate/mast/v3_5ms/eval/sealed_tokamark_test_official/ignite_v3/task_4-5/score.json"
)
DEFAULT_SPEC_PT = Path("/models/intermediate/mast/v4_5ms/eval/shot28308_disc_vs_cont_step6k_spec.pt")

TASK_SHORT_LABELS: list[tuple[str, str]] = [
    ("task_1-1", "1-1  Eq. Scalars"),
    ("task_1-2", "1-2  LCFS (R, Z)"),
    ("task_1-3", "1-3  2D Flux ψ"),
    ("task_2-1", "2-1  Fcst. Scalars"),
    ("task_2-2", "2-2  Fcst. LCFS"),
    ("task_2-3", "2-3  Fcst. Flux ψ"),
    ("task_3-1", "3-1  Thomson Te/ne"),
    ("task_3-2", "3-2  SXR & D-α"),
    ("task_3-3", "3-3  Eq. + Thomson"),
    ("task_4-1", "4-1  Fast SXR"),
    ("task_4-2", "4-2  Fast SXR (MM)"),
    ("task_4-3", "4-3  Mag. Axis Z"),
    ("task_4-4", "4-4  Plasma Ip"),
    ("task_4-5", "4-5* Mirnov MHD"),
]


def _stitch_probe0(arr_4d: np.ndarray, n_crop: int) -> np.ndarray:
    a = np.asarray(arr_4d[:n_crop, 0, :, :], dtype=np.float32)
    return a.transpose(1, 0, 2).reshape(a.shape[1], -1)


def _compute_l2_and_sharpness(pred_3d: np.ndarray, gt_3d: np.ndarray) -> tuple[float, float]:
    """Compute exact open-loop pixelwise L2 NRMSE and frequency-axis gradient sharpness ratio."""
    std_gt = float(np.std(gt_3d))
    nrmse = float(np.sqrt(np.mean((pred_3d - gt_3d) ** 2))) / max(std_gt, 1e-12)
    fg_gt = float(np.mean(np.abs(np.diff(gt_3d, axis=1))))
    fg_pr = float(np.mean(np.abs(np.diff(pred_3d, axis=1))))
    return nrmse, fg_pr / max(fg_gt, 1e-12)


def build_figure(
    report_json: Path = DEFAULT_REPORT_JSON,
    sealed_45_json: Path = DEFAULT_SEALED_45,
    spec_pt: Path = DEFAULT_SPEC_PT,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    apply_style(base_font=13.0)

    rep = json.loads(Path(report_json).read_text())
    tasks = rep["tasks"]

    labels: list[str] = []
    ratios_pct: list[float] = []
    for tk, lbl in TASK_SHORT_LABELS:
        tv = tasks[tk]
        m = float(tv["mean"])
        tm = float(tv["tokamind_val_report"]["nrmse"])
        ig = float(tv["ignite_val_select"]["nrmse"])
        best_model = min(tm, ig)
        labels.append(lbl)
        ratios_pct.append(100.0 * best_model / m)

    # Verified Task 4-5* reference numbers
    t45 = tasks["task_4-5"]
    t45_mean = float(t45["mean"])                                   # 0.6852
    t45_tm = float(t45["tokamind_val_report"]["nrmse"])             # 0.6798
    t45_ig_val = float(t45["ignite_val_select"]["nrmse"])           # 0.6878
    t45_gt_pub = float(t45["published_test_reference"]["gentoka_pub"])  # 0.7487
    t45_ig_test = json.loads(Path(sealed_45_json).read_text())["nrmse"] if Path(sealed_45_json).is_file() else None

    # Load Shot #28308 Mirnov spectrograms & compute exact pixelwise L2 vs sharpness
    sp = torch.load(spec_pt, map_location="cpu", weights_only=False)
    shot_id = int(sp["shot"])
    k0 = int(sp["k0"])
    n_crop = min(int(sp["n_frames"]), k0 + 70)  # -100 .. +350 ms
    t_min_ms = -k0 * 5.0
    t_max_ms = (n_crop - k0) * 5.0

    raw_ol = np.asarray(sp["raw_truth"][k0:n_crop, 0], dtype=np.float32)
    disc_ol = np.asarray(sp["discrete_rollout"][k0:n_crop, 0], dtype=np.float32)
    cont_ol = np.asarray(sp["continuous_rollout"][k0:n_crop, 0], dtype=np.float32)

    cont_l2, cont_sharp = _compute_l2_and_sharpness(cont_ol, raw_ol)
    disc_l2, disc_sharp = _compute_l2_and_sharpness(disc_ol, raw_ol)

    spec_raw = _stitch_probe0(sp["raw_truth"], n_crop)
    spec_cont = _stitch_probe0(sp["continuous_rollout"], n_crop)
    spec_disc = _stitch_probe0(sp["discrete_rollout"], n_crop)
    vmin, vmax = np.percentile(spec_raw, [5.0, 99.5])

    # Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI)
    fig = plt.figure(figsize=(16.0, 9.0), facecolor=WHITE)

    # Short title ONLY — zero subtitle, zero badge, zero bottom footnote
    fig.text(
        0.028, 0.958,
        "Supplement: Why Pixelwise L2 Breaks on Stochastic MHD (4-5*)",
        fontsize=23.5, fontweight="bold", color=INK, ha="left", va="top",
    )

    gs = gridspec.GridSpec(
        1, 2,
        figure=fig,
        left=0.145, right=0.974, top=0.828, bottom=0.105,
        width_ratios=[1.02, 1.06],
        wspace=0.22,
    )

    # =========================================================================
    # PANEL A (Left): Best Model / Constant-Mean NRMSE (%) Across All 14 Tasks
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="x")
    ax_a.set_title(
        "A   Best Model / Constant-Mean NRMSE (%)",
        loc="left", pad=14, fontsize=15.8, fontweight="bold", color=INK,
    )

    y_pos = np.arange(len(labels))[::-1]
    colors = [VERMILION if lbl.startswith("4-5*") else NAVY for lbl in labels]

    # Soft highlight band behind 4-5*
    ax_a.axhspan(-0.46, 0.46, color=TINT_VERMILION, alpha=0.75, zorder=0)

    bars = ax_a.barh(y_pos, ratios_pct, height=0.66, color=colors, edgecolor=WHITE, linewidth=0.6, zorder=3)
    ax_a.axvline(100.0, color=VERMILION, linestyle="--", linewidth=1.8, zorder=4)
    ax_a.text(
        98.5, len(labels) - 0.55, "Constant Mean = 100%",
        fontsize=11.6, fontweight="bold", color=VERMILION, ha="right", va="top", zorder=5,
    )

    for b, pct, lbl in zip(bars, ratios_pct, labels):
        is_45 = lbl.startswith("4-5*")
        ax_a.text(
            pct + (2.4 if is_45 else 1.5), b.get_y() + b.get_height() / 2, f"{pct:.1f}%",
            ha="left", va="center",
            fontsize=12.4 if is_45 else 11.4,
            fontweight="bold" if is_45 else "normal",
            color=VERMILION if is_45 else DARK_SLATE,
            zorder=5,
        )

    # Crisp left-aligned callout card in the wide-open upper-right white space (opposite 1-2..2-3, strictly left of 100% line)
    ig_line = f"IGNITE: {t45_ig_val:.3f} (val) · {t45_ig_test:.3f} (test)" if t45_ig_test is not None else f"IGNITE: {t45_ig_val:.3f}"
    ax_a.text(
        0.315, 0.725,
        f"Task 4-5* (500 kHz Mirnov):\n"
        f"• Mean = {t45_mean:.3f} (predict 0)\n"
        f"• TokaMind = {t45_tm:.3f} (99.2%)\n"
        f"• {ig_line}\n"
        f"• GenToka = {t45_gt_pub:.3f} (worse than 0!)",
        transform=ax_a.transAxes,
        fontsize=11.0, fontweight="bold", color=INK,
        ha="left", va="center", linespacing=1.42,
        bbox=dict(boxstyle="round,pad=0.44", facecolor=TINT_VERMILION, edgecolor=VERMILION, lw=1.3),
        zorder=6,
    )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels, fontsize=11.8, fontweight="normal", color=DARK_SLATE)
    # Bold the 4-5* y-tick label in vermilion
    tick_lbls = ax_a.get_yticklabels()
    tick_lbls[-1].set_fontweight("bold")
    tick_lbls[-1].set_color(VERMILION)

    ax_a.set_xlim(0.0, 114.0)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=12.4)
    ax_a.set_xlabel("Best Model / Constant-Mean NRMSE (↓ predictable)", fontsize=13.5, fontweight="bold", color=DARK_SLATE, labelpad=8)

    # =========================================================================
    # PANEL B (Right): Pixelwise L2 Paradox on Shot #28308 (3 Spectrograms)
    # =========================================================================
    sub_b = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[0, 1], hspace=0.14)
    strip_specs = [
        (spec_raw, f"Raw MAST (#{shot_id})", INK),
        (spec_cont, f"Blurry Cont-MSE  ·  L2 = {cont_l2:.2f}  ·  Sharp {cont_sharp:.2f}×", VERMILION),
        (spec_disc, f"Sharp Discrete  ·  L2 = {disc_l2:.2f}  ·  Sharp {disc_sharp:.2f}×", TEAL),
    ]

    for si, (mat, lbl, col) in enumerate(strip_specs):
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
        axb.axvline(0.0, color=VERMILION, linestyle="--", linewidth=1.9, zorder=4)

        for sp_name in ("top", "right", "left", "bottom"):
            axb.spines[sp_name].set_visible(True)
            axb.spines[sp_name].set_color(LIGHT_SLATE)
            axb.spines[sp_name].set_linewidth(1.0)

        axb.text(
            0.980, 0.915, f" {lbl} ",
            transform=axb.transAxes,
            fontsize=11.6, fontweight="bold", color=col,
            ha="right", va="top", zorder=6,
            bbox=dict(boxstyle="round,pad=0.24", facecolor=WHITE, edgecolor=col, lw=1.2, alpha=0.95),
        )

        if si == 0:
            axb.set_title(
                f"B   Lower Pixelwise L2 Rewards Blur (Shot #{shot_id})",
                loc="left", pad=14, fontsize=15.8, fontweight="bold", color=INK,
            )
            axb.text(
                8.0, 232.0, "Open-loop →",
                fontsize=10.8, fontweight="bold", color=VERMILION,
                ha="left", va="top", zorder=6,
                bbox=dict(boxstyle="round,pad=0.14", facecolor=WHITE, edgecolor="none", alpha=0.84),
            )

        axb.set_yticks([0, 125, 250])
        axb.tick_params(axis="y", labelsize=12.0, width=1.0, length=4.0)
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

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_supp_tokamark_4_5_scoring.png"
    pdf_path = out_dir / "fig_supp_tokamark_4_5_scoring.pdf"
    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    plt.close(fig)
    print(f"[saved] {png_path}\n[saved] {pdf_path}")
    return png_path, pdf_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build Supplement Slide: Why Pixelwise L2 Breaks on Stochastic MHD (4-5*).")
    p.add_argument("--report_json", type=Path, default=DEFAULT_REPORT_JSON)
    p.add_argument("--sealed_45_json", type=Path, default=DEFAULT_SEALED_45)
    p.add_argument("--spec_pt", type=Path, default=DEFAULT_SPEC_PT)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(args.report_json, args.sealed_45_json, args.spec_pt, args.out_dir)


if __name__ == "__main__":
    main()
