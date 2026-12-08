#!/usr/bin/env python3
"""Clean, Projector-Legible 3-Act Counterfactual Simulation Video Generator for IGNITE-MAST-v1.

Zero-subtext, big-font, uncluttered 16:9 widescreen design (1920x1080 H.264 MP4 + GIF):
  - Clean single-line title + minimal 3-step bar (NO subtitle, NO bottom footnote).
  - Left column: Single spacious External Actuator plot on top + 1 crisp row of 3 LARGE
    Visible Plasma Cameras (`Real MAST` | `Baseline` | `CF Sim`) below (zero black boxes on Frame 0).
  - Right column: Spacious 2x2 diagnostic grid with large readable fonts & short pills:
      * NBI Cut (#27490): Core Te (eV) + Ohmic floor | Plasma Current Ip (kA) |
                          Core Soft X-Ray (mV)       | 2D Mirnov MHD Spectrogram (0–250 kHz)
      * Early Ramp-Down (#28241): Plasma Current Ip (kA) [EOS -149 ms] | Core Temp. Te (eV) |
                                  Core Soft X-Ray (mV)                 | 2D Mirnov MHD Spectrogram (0–250 kHz)

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU usage, zero tracked core edits.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import math
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from style import (  # noqa: E402
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    GRID,
    INK,
    LIGHT_SLATE,
    NAVY,
    SLATE,
    TEAL,
    TINT_COND,
    TINT_SLATE,
    TINT_TEAL,
    TINT_VERMILION,
    VERMILION,
    WHITE,
    apply_style,
    style_axes,
)

DEFAULT_BUNDLE = Path(
    "/models/intermediate/mast/v4_fpp_5ms/eval/counterfactual_v1_step3500/merged/counterfactual_traces.pt"
)
DEFAULT_GT_REF = Path(
    "/models/intermediate/mast/v4_fpp_5ms/eval/counterfactual_gt_reference_5shots.pt"
)
BUNDLED_FFMPEG_CANDIDATES = (
    Path("/models/envs/faith/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-aarch64-v9.0.2"),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore
        cand = imageio_ffmpeg.get_ffmpeg_exe()
        if cand and Path(cand).is_file():
            return cand
    except Exception:
        pass
    for p in BUNDLED_FFMPEG_CANDIDATES:
        if p.is_file():
            return str(p)
    for p in Path("/models/envs").glob("*/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg*"):
        if p.is_file():
            return str(p)
    return None


def _ease_in_out(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _nan_mean_std(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        return a, np.zeros_like(a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(a, axis=0)
        s = np.nanstd(a, axis=0)
    s = np.where(np.isfinite(m), np.nan_to_num(s, nan=0.0), np.nan)
    return m, s


def _interp_series(t: np.ndarray, y: np.ndarray, t_query: float) -> float:
    if t_query < t[0] or t_query > t[-1]:
        return float("nan")
    idx = int(np.searchsorted(t, t_query, side="right")) - 1
    idx = max(0, min(idx, t.size - 2))
    y0, y1 = float(y[idx]), float(y[idx + 1])
    if not (math.isfinite(y0) and math.isfinite(y1)):
        if abs(t_query - t[idx]) < 1e-6 and math.isfinite(y0):
            return y0
        if abs(t_query - t[idx + 1]) < 1e-6 and math.isfinite(y1):
            return y1
        return float("nan")
    dt = float(t[idx + 1] - t[idx])
    frac = (t_query - float(t[idx])) / dt if dt > 1e-9 else 0.0
    return y0 + frac * (y1 - y0)


def _slice_up_to(t: np.ndarray, y: np.ndarray, t_head: float) -> tuple[np.ndarray, np.ndarray]:
    mask = t <= t_head
    ts, ys = t[mask], y[mask]
    if ts.size == 0:
        return ts, ys
    if ts[-1] < t_head and t_head <= t[-1]:
        ts = np.append(ts, t_head)
        ys = np.append(ys, _interp_series(t, y, t_head))
    return ts, ys


def _slice_range(t: np.ndarray, y: np.ndarray, t_start: float, t_head: float) -> tuple[np.ndarray, np.ndarray]:
    if t_head < t_start:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    mask = (t >= t_start) & (t <= t_head)
    ts, ys = t[mask], y[mask]
    if ts.size == 0 or ts[0] > t_start:
        ts = np.insert(ts, 0, t_start)
        ys = np.insert(ys, 0, _interp_series(t, y, t_start))
    if ts[-1] < t_head and t_head <= t[-1]:
        ts = np.append(ts, t_head)
        ys = np.append(ys, _interp_series(t, y, t_head))
    return ts, ys


def _mask_post_quench_te(
    t_ms: np.ndarray,
    te_mean: np.ndarray,
    te_std: np.ndarray,
    ip_mean_ka: np.ndarray,
    t_eos_mean_ms: float | None = None,
    ip_thresh_ka: float = 35.0,
) -> tuple[np.ndarray, np.ndarray]:
    quenched = (t_ms > 100.0) & np.isfinite(ip_mean_ka) & (np.abs(ip_mean_ka) < ip_thresh_ka)
    if t_eos_mean_ms is not None and math.isfinite(t_eos_mean_ms):
        quenched = quenched | (t_ms >= t_eos_mean_ms)
    quenched_mono = np.maximum.accumulate(quenched.astype(np.int8)).astype(bool)
    return np.where(quenched_mono, np.nan, te_mean), np.where(quenched_mono, np.nan, te_std)


def _morph_time_shifted_actuator(
    t: np.ndarray,
    y_base: np.ndarray,
    y_cf: np.ndarray,
    alpha: float,
    shift_ms: float,
    t_edit_start: float,
) -> np.ndarray:
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0:
        return y_base.copy()
    if a >= 1.0:
        return y_cf.copy()
    shifted = np.interp(t + a * shift_ms, t, y_base, left=y_base[0], right=y_base[-1])
    return np.where(t >= t_edit_start - 1e-6, (1.0 - a * a) * shifted + (a * a) * y_cf, y_base)


def _transform_camera_img(img: np.ndarray, scale: float) -> np.ndarray:
    x = np.clip(np.asarray(img, dtype=np.float64), 0.0, None)
    return np.arcsinh(x / max(scale, 1.0))


def _robust_ylim(
    t: np.ndarray,
    series_list: list[np.ndarray],
    *,
    t_min_stat: float = -55.0,
    pad_frac: float = 0.14,
    floor_zero: bool = False,
) -> tuple[float, float]:
    m = t >= t_min_stat
    chunks = [arr[m] for arr in series_list if arr is not None]
    vals = np.concatenate(chunks) if chunks else np.array([], dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (0.0, 1.0)
    lo, hi = float(np.min(vals)), float(np.max(vals))
    if hi - lo < 1e-6:
        lo, hi = lo - 0.5, hi + 0.5
    span = hi - lo
    ymin = -0.04 * span if (floor_zero and lo >= -0.05 * span) else (lo - pad_frac * span)
    ymax = hi + pad_frac * span
    return (ymin, ymax)


# ---------------------------------------------------------------------------
# Clean 2x2 + Single-Actuator Arm Presets
# ---------------------------------------------------------------------------


def _build_arm_spec(
    shot_id: int,
    arm: str,
    shot_rec: dict[str, Any],
    summary_root: dict[str, Any] | None,
) -> dict[str, Any]:
    k0 = int(shot_rec["k0"])
    nf = int(shot_rec["n_frames"])
    dt_ms = float(shot_rec.get("dt_s", 0.005)) * 1000.0
    t_ms = (np.arange(nf, dtype=np.float64) - k0) * dt_ms

    base = shot_rec["arms"]["baseline"]
    cf = shot_rec["arms"][arm]
    edit_meta = cf.get("edit_meta") or {}
    arm_obs_summary = ((summary_root or {}).get("per_arm") or {}).get(arm, {}).get("observables", {})

    def _get_summary_ps(obs_key: str) -> dict[str, float] | None:
        od = arm_obs_summary.get(obs_key)
        if not od:
            return None
        ps = od.get("per_shot") or {}
        return ps.get(str(shot_id)) or ps.get(int(shot_id))

    def _window_stats(trace_key: str, t_lo: float, t_hi: float, scale: float = 1.0) -> tuple[float, float, float]:
        bm, _ = _nan_mean_std(base["traces"][trace_key])
        cm, _ = _nan_mean_std(cf["traces"][trace_key])
        w = (t_ms >= t_lo) & (t_ms <= t_hi)
        bv = float(np.nanmean(bm[w])) * scale
        cv = float(np.nanmean(cm[w])) * scale
        rel = 100.0 * (cv - bv) / (abs(bv) + 1e-9)
        return bv, cv, rel

    f_edit = int(edit_meta.get("f_edit_start", k0))
    t_edit_ms = (f_edit - k0) * dt_ms

    # ---- PRESET 1: Neutral Beam Cut (#27490) ----
    if arm == "nbi_cut":
        ps_te = _get_summary_ps("te_ev")
        te_r = (ps_te["rel_delta"] * 100.0) if ps_te else _window_stats("te_ev", 0, 380)[2]
        _, te_ohmic_ev, _ = _window_stats("te_ev", 100, 350)
        _, _, ip_r = _window_stats("ip_ka", 100, 350)
        ps_sxr = _get_summary_ps("sxr_core_v")
        sxr_r = (ps_sxr["rel_delta"] * 100.0) if ps_sxr else _window_stats("sxr_core_v", 0, 380)[2]
        b_mir, c_mir, _ = _window_stats("mirnov_omv_power", 0, 380)
        mir_d = c_mir - b_mir

        return {
            "slide_title": f"Counterfactual: Neutral Beam Cut (Shot #{shot_id})",
            "step_labels": ("1. Baseline", "2. Cut NBI", "3. Re-Simulate"),
            "intervention_pill": "Cut NBI 1× → 0×",
            "t_edit_ms": 0.0,
            "t_badge_reveal_ms": 175.0,
            "actuator": {
                "key": "nbi_mw",
                "title": "NBI Power (MW)",
                "ylabel": "MW",
                "morph": "linear",
                "arrow_times": [115.0, 265.0],
                "arrow_mode": "vertical",
                "arrow_text": "0× NBI",
                "ylim": (-0.18, 2.38),
            },
            "panels": [
                {
                    "kind": "trace",
                    "key": "te_ev",
                    "title": r"Core Temp. $T_e$",
                    "ylabel": "eV",
                    "scale": 1.0,
                    "badge": f"{te_r:+.0f}%",
                    "floor_zero": True,
                    "mask_post_quench": True,
                    "ohmic_callout": {
                        "text": "Ohmic floor",
                        "t_xy": 215.0,
                        "y_xy": te_ohmic_ev - 25.0,
                        "t_text": 215.0,
                        "y_text": 215.0,
                    },
                },
                {
                    "kind": "trace",
                    "key": "ip_ka",
                    "title": r"Plasma Current $I_p$",
                    "ylabel": "kA",
                    "scale": 1.0,
                    "badge": f"{ip_r:+.0f}%",
                    "floor_zero": False,
                },
                {
                    "kind": "trace",
                    "key": "sxr_core_v",
                    "title": "Core Soft X-Ray",
                    "ylabel": "mV",
                    "scale": 1000.0,
                    "badge": f"{sxr_r:+.0f}%",
                    "floor_zero": True,
                    "mask_pre_breakdown": True,
                },
                {
                    "kind": "mirnov_spec_or_trace",
                    "key": "mirnov_omv_power",
                    "title": "Mirnov MHD",
                    "ylabel": "kHz",
                    "scale": 1.0,
                    "badge": f"{mir_d:+.1f} dex",
                    "floor_zero": False,
                    "base_strip_label": "1× Baseline",
                    "cf_strip_label": "0× NBI Cut",
                },
            ],
        }

    # ---- PRESET 2: Early Current Ramp-Down (#28241) ----
    if arm == "early_ramp_down":
        shift_ms = float(edit_meta.get("shift_ms", 125.0))
        bt_eos = float(np.nanmean(base["eos"]["t_eos_rel_ms"]))
        ct_eos = float(np.nanmean(cf["eos"]["t_eos_rel_ms"]))
        eos_d = ct_eos - bt_eos
        ps_te = _get_summary_ps("te_ev")
        te_r = (ps_te["rel_delta"] * 100.0) if ps_te else _window_stats("te_ev", 200, 450)[2]
        _, _, eddy_r = _window_stats("pf_passive_rms_ka", 260, 440)
        b_mir, c_mir, _ = _window_stats("mirnov_omv_power", 220, 450)
        mir_d = c_mir - b_mir

        return {
            "slide_title": f"Counterfactual: Early Current Ramp-Down (Shot #{shot_id})",
            "step_labels": ("1. Baseline", "2. Shift Ramp", "3. Re-Simulate"),
            "intervention_pill": f"Shift −{shift_ms:.0f} ms",
            "t_edit_ms": t_edit_ms,
            "t_badge_reveal_ms": max(t_edit_ms + 75.0, 295.0),
            "actuator": {
                "key": "ip_ref_ka",
                "title": "Target Plasma Current (kA)",
                "ylabel": "kA",
                "morph": "linear",
                "arrow_times": [300.0, 380.0],
                "arrow_mode": "vertical",
                "arrow_text": f"−{shift_ms:.0f} ms",
                "ylim": (-40.0, 645.0),
            },
            "panels": [
                {
                    "kind": "trace",
                    "key": "ip_ka",
                    "title": r"Current $I_p$",
                    "ylabel": "kA",
                    "scale": 1.0,
                    "badge": f"EOS {eos_d:+.0f} ms",
                    "floor_zero": False,
                    "eos_vlines": (bt_eos, ct_eos),
                },
                {
                    "kind": "trace",
                    "key": "te_ev",
                    "title": r"Core Temp. $T_e$",
                    "ylabel": "eV",
                    "scale": 1.0,
                    "badge": f"{te_r:+.0f}%",
                    "floor_zero": True,
                    "mask_post_quench": True,
                },
                {
                    "kind": "trace",
                    "key": "pf_passive_rms_ka",
                    "title": "Eddy Currents",
                    "ylabel": "kA",
                    "scale": 1.0,
                    "badge": f"{eddy_r:+.0f}%",
                    "floor_zero": True,
                },
                {
                    "kind": "mirnov_spec_or_trace",
                    "key": "mirnov_omv_power",
                    "title": "Mirnov MHD",
                    "ylabel": "kHz",
                    "scale": 1.0,
                    "badge": f"{mir_d:+.1f} dex",
                    "floor_zero": False,
                    "base_strip_label": "Baseline",
                    "cf_strip_label": "Early Ramp",
                },
            ],
        }

    # ---- GENERIC FALLBACK ----
    pretty_arm = arm.replace("_", " ").title()
    return {
        "slide_title": f"Counterfactual: {pretty_arm} (Shot #{shot_id})",
        "step_labels": ("1. Baseline", "2. Edit Actuator", "3. Re-Simulate"),
        "intervention_pill": pretty_arm,
        "t_edit_ms": t_edit_ms,
        "t_badge_reveal_ms": max(t_edit_ms + 120.0, 180.0),
        "actuator": {
            "key": "nbi_mw",
            "title": "External Actuator",
            "ylabel": "a.u.",
            "morph": "linear",
            "arrow_times": [180.0],
            "arrow_mode": "vertical",
            "arrow_text": pretty_arm,
            "ylim": (-0.2, 2.5),
        },
        "panels": [
            {"kind": "trace", "key": "ip_ka", "title": r"Plasma Current $I_p$ (kA)", "ylabel": "kA", "scale": 1.0, "badge": "Response", "floor_zero": False},
            {"kind": "trace", "key": "te_ev", "title": r"Core Temp. $T_e$ (eV)", "ylabel": "eV", "scale": 1.0, "badge": "Response", "floor_zero": True, "mask_post_quench": True},
            {"kind": "trace", "key": "sxr_core_v", "title": "Core Soft X-Ray (mV)", "ylabel": "mV", "scale": 1000.0, "badge": "Response", "floor_zero": True, "mask_pre_breakdown": True},
            {"kind": "trace", "key": "cam_brightness", "title": "Visible Brightness", "ylabel": "a.u.", "scale": 1.0, "badge": "Response", "floor_zero": True},
        ],
    }


# ---------------------------------------------------------------------------
# Clean Zero-Subtext 3-Act Renderer (1920x1080 MP4 + Compact GIF)
# ---------------------------------------------------------------------------


def render_counterfactual_movie(
    bundle_path: Path,
    *,
    shot_id: int,
    arm: str,
    out_stem: Path,
    gt_ref_path: Path | None = DEFAULT_GT_REF,
    mirnov_pt_path: Path | None = None,
    fps: int = 15,
    gif_width: int = 800,
    keyframe_dir: Path | None = None,
    act1_sweep_frames: int = 66,
    act1_hold_frames: int = 6,
    act2_in_frames: int = 4,
    act2_morph_frames: int = 26,
    act2_hold_frames: int = 6,
    act3_sweep_frames: int = 68,
    act3_hold_frames: int = 24,
) -> dict[str, Path]:
    apply_style(base_font=11.5)
    doc = torch.load(bundle_path, map_location="cpu", weights_only=False)
    shots_map = doc["shots"]
    shot_rec = shots_map.get(int(shot_id)) or shots_map.get(str(shot_id))
    if shot_rec is None:
        raise KeyError(f"Shot {shot_id} not found in {bundle_path}")

    gt_rec: dict[str, Any] | None = None
    if gt_ref_path is not None and Path(gt_ref_path).is_file():
        gt_doc = torch.load(gt_ref_path, map_location="cpu", weights_only=False)
        gt_rec = gt_doc.get(int(shot_id)) or gt_doc.get(str(shot_id))

    # Optional 2D 500 kHz Mirnov OMV spectrogram
    mirnov_2d: dict[str, Any] | None = None
    if mirnov_pt_path is not None and Path(mirnov_pt_path).is_file():
        md = torch.load(mirnov_pt_path, map_location="cpu", weights_only=False)
        if int(md.get("shot", shot_id)) == int(shot_id) and arm in (md.get("arms") or {}):
            def _prep_spec(arr_4d: np.ndarray) -> np.ndarray:
                a = np.asarray(arr_4d, dtype=np.float32)
                s = a.mean(axis=1).transpose(1, 0, 2).reshape(a.shape[2], -1)
                nt = (s.shape[1] // 4) * 4
                return s[:, :nt].reshape(s.shape[0], nt // 4, 4).mean(axis=-1)
            sb_2d = _prep_spec(md["arms"]["baseline"]["mirnov_omv"])
            sc_2d = _prep_spec(md["arms"][arm]["mirnov_omv"])
            sgt_raw = (md.get("gt") or {}).get("mirnov_omv_raw_truth")
            sref = _prep_spec(sgt_raw) if sgt_raw is not None else sb_2d
            ref_cat = np.concatenate([sref, sb_2d], axis=1)
            mirnov_2d = {
                "base": sb_2d,
                "cf": sc_2d,
                "vmin": float(np.nanpercentile(ref_cat, 5.0)),
                "vmax": float(np.nanpercentile(ref_cat, 99.0)),
            }

    k0 = int(shot_rec["k0"])
    nf = int(shot_rec["n_frames"])
    dt_ms = float(shot_rec.get("dt_s", 0.005)) * 1000.0
    t_ms = (np.arange(nf, dtype=np.float64) - k0) * dt_ms
    t_min, t_max = float(t_ms[0]), float(t_ms[-1])

    base_arm = shot_rec["arms"]["baseline"]
    cf_arm = shot_rec["arms"][arm]
    spec = _build_arm_spec(int(shot_id), arm, shot_rec, doc.get("summary"))

    base_ip_m, _ = _nan_mean_std(base_arm["traces"]["ip_ka"])
    cf_ip_m, _ = _nan_mean_std(cf_arm["traces"]["ip_ka"])
    base_t_eos = float(np.nanmean(base_arm["eos"]["t_eos_rel_ms"])) if "eos" in base_arm else float("nan")
    cf_t_eos = float(np.nanmean(cf_arm["eos"]["t_eos_rel_ms"])) if "eos" in cf_arm else float("nan")

    # 3 Visible Camera Snapshots (Real MAST | Baseline | CF Sim) — shared honest scaling
    snap_leads = [float(x) for x in shot_rec.get("snapshot_leads_ms", [125, 250, 350])]
    cam_base = np.asarray(base_arm["snapshots"]["camera"], dtype=np.float64)
    cam_cf = np.asarray(cf_arm["snapshots"]["camera"], dtype=np.float64)
    has_gt = gt_rec is not None and "snapshots" in gt_rec
    cam_gt = np.asarray(
        gt_rec["snapshots"].get("camera_raw_truth", gt_rec["snapshots"].get("camera")), dtype=np.float64
    ) if has_gt else cam_base

    ref_cam_stack = np.concatenate([cam_gt, cam_base], axis=0) if has_gt else cam_base
    cam_scale = max(float(np.nanpercentile(ref_cam_stack, 50)), 25.0)
    cam_gt_disp = _transform_camera_img(cam_gt, cam_scale)
    cam_base_disp = _transform_camera_img(cam_base, cam_scale)
    cam_cf_disp = _transform_camera_img(cam_cf, cam_scale)
    ref_disp = _transform_camera_img(ref_cam_stack, cam_scale)
    cam_vmin = float(np.nanpercentile(ref_disp, 1.5))
    cam_vmax = max(float(np.nanpercentile(ref_disp, 99.4)), cam_vmin + 1.0)
    cam_ratios = [float(cam_cf[i].mean() / (cam_base[i].mean() + 1e-9)) for i in range(len(snap_leads))]

    # Exact 1920x1080 canvas (12.8 x 7.2 in @ 150 dpi)
    dpi = 150
    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor=WHITE)

    # -----------------------------------------------------------------------
    # 1. Clean Single-Line Title + Minimal 3-Step Bar (ZERO subtitle, ZERO footnote!)
    # -----------------------------------------------------------------------
    fig.text(
        0.024, 0.972, spec["slide_title"],
        fontsize=18.0, fontweight="bold", color=INK, ha="left", va="top",
    )

    # Minimal 3-step horizontal bar cleanly aligned full-width below title
    ax_prog = fig.add_axes([0.024, 0.888, 0.952, 0.042])
    ax_prog.set_xlim(0.0, 1.0)
    ax_prog.set_ylim(0.0, 1.0)
    ax_prog.axis("off")
    s1, s2, s3 = spec["step_labels"]
    seg_specs = [
        (0.000, 0.316, s1, TEAL, TINT_TEAL),
        (0.342, 0.316, s2, VERMILION, TINT_VERMILION),
        (0.684, 0.316, s3, VERMILION, TINT_VERMILION),
    ]
    prog_bg, prog_fill, prog_txt = [], [], []
    for idx_s, (sx, sw, slbl, scol, sbg) in enumerate(seg_specs):
        bg = mpatches.Rectangle((sx, 0.10), sw, 0.80, facecolor=TINT_SLATE, edgecolor=GRID, lw=1.1, zorder=1)
        fl = mpatches.Rectangle((sx, 0.10), 0.0, 0.80, facecolor=sbg, edgecolor="none", lw=0.0, zorder=2)
        ax_prog.add_patch(bg)
        ax_prog.add_patch(fl)
        tx = ax_prog.text(sx + sw * 0.5, 0.50, slbl, ha="center", va="center", fontsize=11.5, fontweight="bold", color=SLATE, zorder=3)
        prog_bg.append(bg)
        prog_fill.append((fl, sx, sw, scol, sbg))
        prog_txt.append(tx)
        if idx_s < 2:
            ax_prog.text(sx + sw + 0.013, 0.50, "→", ha="center", va="center", fontsize=13.5, fontweight="bold", color=LIGHT_SLATE)

    # -----------------------------------------------------------------------
    # 2. Left Column: Spacious Actuator Card (top) + 1 Row of 3 LARGE Visible Cameras (bottom)
    # -----------------------------------------------------------------------
    ax_cards = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=-5)
    ax_cards.set_xlim(0.0, 1.0)
    ax_cards.set_ylim(0.0, 1.0)
    ax_cards.axis("off")

    act_card_patch = mpatches.FancyBboxPatch(
        (0.024, 0.425), 0.410, 0.442,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor=WHITE, edgecolor=TEAL, lw=1.5, zorder=0,
    )
    ax_cards.add_patch(act_card_patch)

    cam_card_patch = mpatches.FancyBboxPatch(
        (0.024, 0.042), 0.410, 0.355,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor=WHITE, edgecolor=LIGHT_SLATE, lw=1.2, zorder=0,
    )
    ax_cards.add_patch(cam_card_patch)

    aspec = spec["actuator"]
    act_title_txt = fig.text(
        0.040, 0.852, aspec["title"],
        fontsize=12.8, fontweight="bold", color=INK, ha="left", va="top",
    )
    act_pill = fig.text(
        0.422, 0.852, "  Baseline  ",
        fontsize=10.5, fontweight="bold", color=TEAL, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.26", facecolor=TINT_TEAL, edgecolor=TEAL, lw=1.1),
    )

    axa = fig.add_axes([0.090, 0.502, 0.328, 0.302])
    style_axes(axa, grid_axis="y")
    axa.axvspan(t_min, 0.0, color=TINT_COND, alpha=0.90, zorder=0)
    axa.axvline(0.0, color=SLATE, ls="--", lw=1.1, zorder=1)
    if spec["t_edit_ms"] > 1.0:
        axa.axvline(spec["t_edit_ms"], color=VERMILION, ls=":", lw=1.2, alpha=0.65, zorder=1)

    yb_act = np.asarray(base_arm["actuators_phys"][aspec["key"]], dtype=np.float64)
    yc_act = np.asarray(cf_arm["actuators_phys"][aspec["key"]], dtype=np.float64)

    act_ghost, = axa.plot(t_ms, yb_act, color=TEAL, lw=2.0, ls="--", alpha=0.0, zorder=3)
    act_line, = axa.plot([], [], color=TEAL, lw=3.0, zorder=5)
    act_dot, = axa.plot([], [], marker="o", ms=7.2, color=TEAL, mec=WHITE, mew=1.2, ls="none", zorder=7)
    act_ph = axa.axvline(0.0, color=TEAL, lw=2.2, zorder=6)
    axa.set_xlim(t_min, t_max + 5.0)
    axa.set_ylim(*aspec["ylim"])
    axa.set_ylabel(aspec["ylabel"], fontsize=11.0, labelpad=3)
    axa.set_xlabel("Time (ms)", fontsize=11.0, labelpad=3)
    axa.tick_params(labelsize=10.2)
    act_dyn: list[Any] = []

    # Bottom-Left Card: 1 Crisp Row of 3 LARGE Visible Cameras (Real MAST | Baseline | CF Sim)
    fig.text(0.040, 0.380, "Visible Camera", fontsize=12.6, fontweight="bold", color=INK, ha="left", va="top")
    cam_t_pill = fig.text(
        0.422, 0.380, "  t = +125 ms  ",
        fontsize=10.4, fontweight="bold", color=TEAL, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=TINT_TEAL, edgecolor=TEAL, lw=1.0),
    )

    cam_gs = gridspec.GridSpec(
        1, 3, figure=fig,
        left=0.036, right=0.422, top=0.308, bottom=0.064,
        wspace=0.08,
    )
    cam_axes: dict[str, plt.Axes] = {}
    cam_imgs: dict[str, Any] = {}
    cam_specs = [
        (0, "gt",   cam_gt_disp[0],   "Real MAST", INK),
        (1, "base", cam_base_disp[0], "Baseline",  TEAL),
        (2, "cf",   cam_base_disp[0], "CF Sim",    VERMILION),
    ]
    for cc, ckey, init_im, cttl, ccol in cam_specs:
        axc = fig.add_subplot(cam_gs[0, cc])
        im = axc.imshow(init_im, cmap="inferno", vmin=cam_vmin, vmax=cam_vmax, aspect="equal")
        axc.set_xticks([])
        axc.set_yticks([])
        axc.set_title(cttl, fontsize=11.0, fontweight="bold", color=ccol, pad=6)
        for sp in axc.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(ccol)
            sp.set_linewidth(1.6)
        cam_axes[ckey] = axc
        cam_imgs[ckey] = im

    # Light-slate clean overlay (NEVER black!) over CF camera until Act 3 reveals it
    cf_veil = mpatches.Rectangle((0.0, 0.0), 1.0, 1.0, transform=cam_axes["cf"].transAxes, facecolor=TINT_SLATE, edgecolor="none", zorder=4)
    cam_axes["cf"].add_patch(cf_veil)
    cf_veil_txt = cam_axes["cf"].text(
        0.5, 0.5, "After\nAct 2", transform=cam_axes["cf"].transAxes,
        ha="center", va="center", fontsize=10.8, fontweight="bold", color=SLATE, zorder=5,
    )
    cf_ratio_badge = cam_axes["cf"].text(
        0.95, 0.06, "", transform=cam_axes["cf"].transAxes, ha="right", va="bottom",
        fontsize=9.8, fontweight="bold", color=WHITE,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=VERMILION, edgecolor=WHITE, lw=0.9, alpha=0.95),
        visible=False, zorder=6,
    )

    # -----------------------------------------------------------------------
    # 3. Right Column: Clean Minimal Legend + Spacious 2x2 Big-Font Grid
    # -----------------------------------------------------------------------
    ax_leg = fig.add_axes([0.460, 0.830, 0.520, 0.040])
    ax_leg.axis("off")
    leg_h_gt = Line2D([0], [0], color=INK, lw=2.3, ls="-", label="Real MAST")
    leg_h_base = Line2D([0], [0], color=TEAL, lw=2.8, ls="-", label="Baseline")
    leg_h_cf = Line2D([0], [0], color=VERMILION, lw=2.9, ls="-", label="Counterfactual")
    leg_handles = [leg_h_gt, leg_h_base, leg_h_cf] if gt_rec is not None else [leg_h_base, leg_h_cf]
    leg_obj = ax_leg.legend(
        handles=leg_handles, loc="center", ncol=len(leg_handles), frameon=True,
        facecolor=WHITE, edgecolor=GRID, fontsize=10.8, handlelength=1.8, columnspacing=1.5,
    )

    resp_gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.502, right=0.976, top=0.786, bottom=0.082,
        hspace=0.38, wspace=0.26,
    )

    panel_objs: list[dict[str, Any]] = []
    for pidx, pspec in enumerate(spec["panels"]):
        rr, cc = divmod(pidx, 2)

        # HUGE 2x taller live-sweeping 2D 500 kHz Mirnov Spectrogram in Bottom-Right!
        if pspec["kind"] == "mirnov_spec_or_trace" and mirnov_2d is not None:
            sp_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=resp_gs[rr, cc], hspace=0.24)
            ax_sb = fig.add_subplot(sp_gs[0, 0])
            ax_sc = fig.add_subplot(sp_gs[1, 0])
            t_ext = [t_min, t_max + 5.0, 0.0, 250.0]

            for ax_s, img_s, lbl_s, lcol, is_bot in [
                (ax_sb, mirnov_2d["base"], pspec.get("base_strip_label", "1× Baseline"), TEAL, False),
                (ax_sc, mirnov_2d["cf"], pspec.get("cf_strip_label", "0× NBI Cut"), VERMILION, True),
            ]:
                ax_s.imshow(
                    img_s, aspect="auto", origin="lower", extent=t_ext,
                    cmap="inferno", vmin=mirnov_2d["vmin"], vmax=mirnov_2d["vmax"],
                    interpolation="bilinear", zorder=1,
                )
                ax_s.axvline(0.0, color=WHITE, ls="--", lw=1.1, alpha=0.88, zorder=6)
                ax_s.set_xlim(t_min, t_max + 5.0)
                ax_s.set_ylim(0.0, 250.0)
                ax_s.set_yticks([0, 250])
                ax_s.set_yticklabels(["0", "250"], fontsize=9.8)
                ax_s.tick_params(labelsize=10.0, length=3.2)
                for spn in ax_s.spines.values():
                    spn.set_visible(True)
                    spn.set_edgecolor(lcol)
                    spn.set_linewidth(1.3)
                if not is_bot:
                    ax_s.set_xticklabels([])
                else:
                    ax_s.set_xlabel("Time (ms)", fontsize=11.0, labelpad=3)
                ax_s.text(
                    0.020, 0.90, f" {lbl_s} ", transform=ax_s.transAxes,
                    ha="left", va="top", fontsize=9.4, fontweight="bold", color=WHITE,
                    bbox=dict(boxstyle="round,pad=0.16", facecolor=lcol, edgecolor=WHITE, lw=0.65, alpha=0.92),
                    zorder=8,
                )

            ax_sb.set_ylabel("kHz", fontsize=10.2, labelpad=2)
            ax_sc.set_ylabel("kHz", fontsize=10.2, labelpad=2)
            ax_sb.set_title(pspec["title"], loc="left", fontsize=12.2, fontweight="bold", color=INK, pad=8)
            badge_txt = ax_sb.text(
                1.0, 1.11, f" {pspec['badge']} ", transform=ax_sb.transAxes, ha="right", va="bottom",
                fontsize=9.8, fontweight="bold", color=VERMILION,
                bbox=dict(boxstyle="round,pad=0.18", facecolor=TINT_VERMILION, edgecolor=VERMILION, lw=1.0),
                visible=False, zorder=9,
            )
            curt_b = mpatches.Rectangle((0.0, 0.0), t_max + 6.0, 250.0, facecolor=TINT_SLATE, edgecolor="none", zorder=5)
            curt_c = mpatches.Rectangle((0.0, 0.0), t_max + 6.0, 250.0, facecolor=TINT_SLATE, edgecolor="none", zorder=5)
            ax_sb.add_patch(curt_b)
            ax_sc.add_patch(curt_c)
            ph_b = ax_sb.axvline(0.0, color=TEAL, lw=2.2, zorder=7)
            ph_c = ax_sc.axvline(0.0, color=VERMILION, lw=2.2, visible=False, zorder=7)
            cf_wait_txt = ax_sc.text(
                0.56, 0.50, "After Act 2", transform=ax_sc.transAxes,
                ha="center", va="center", fontsize=10.2, fontweight="bold", color=SLATE, zorder=7.5,
            )

            panel_objs.append({
                "is_spec": True, "spec": pspec,
                "curt_b": curt_b, "curt_c": curt_c,
                "ph_b": ph_b, "ph_c": ph_c,
                "cf_wait_txt": cf_wait_txt, "badge": badge_txt,
            })
            continue

        axp = fig.add_subplot(resp_gs[rr, cc])
        style_axes(axp, grid_axis="y")
        axp.axvspan(t_min, 0.0, color=TINT_COND, alpha=0.90, zorder=0)
        axp.axvline(0.0, color=SLATE, ls="--", lw=1.1, zorder=1)
        if spec["t_edit_ms"] > 1.0:
            axp.axvline(spec["t_edit_ms"], color=VERMILION, ls=":", lw=1.1, alpha=0.55, zorder=1)

        sc = float(pspec.get("scale", 1.0))
        bm, bs = _nan_mean_std(base_arm["traces"][pspec["key"]])
        cm, cs = _nan_mean_std(cf_arm["traces"][pspec["key"]])
        gt_y = (
            np.asarray(gt_rec["traces"][pspec["key"]][:nf], dtype=np.float64) * sc
            if (gt_rec is not None and pspec["key"] in gt_rec.get("traces", {}))
            else None
        )
        bm, bs, cm, cs = bm * sc, bs * sc, cm * sc, cs * sc

        if pspec.get("mask_pre_breakdown"):
            pre_m = t_ms < -65.0
            bm, bs, cm, cs = [np.where(pre_m, np.nan, a) for a in (bm, bs, cm, cs)]
            if gt_y is not None:
                gt_y = np.where(pre_m, np.nan, gt_y)

        if pspec.get("mask_post_quench"):
            bm, bs = _mask_post_quench_te(t_ms, bm, bs, base_ip_m, base_t_eos)
            cm, cs = _mask_post_quench_te(t_ms, cm, cs, cf_ip_m, cf_t_eos)

        ylim = _robust_ylim(
            t_ms, [bm - bs, bm + bs, cm - cs, cm + cs] + ([gt_y] if gt_y is not None else []),
            t_min_stat=-55.0, pad_frac=0.14, floor_zero=bool(pspec.get("floor_zero", False)),
        )
        axp.set_xlim(t_min, t_max + 5.0)
        axp.set_ylim(*ylim)
        axp.set_title(pspec["title"], loc="left", fontsize=12.2, fontweight="bold", color=INK, pad=8)
        axp.set_ylabel(pspec["ylabel"], fontsize=10.8, labelpad=3)
        axp.tick_params(labelsize=10.2)
        if rr == 0:
            axp.set_xticklabels([])
        else:
            axp.set_xlabel("Time (ms)", fontsize=11.0, labelpad=3)

        line_gt, = axp.plot([], [], color=INK, lw=2.1, zorder=3.5)
        line_base, = axp.plot([], [], color=TEAL, lw=2.7, zorder=4.5)
        line_cf, = axp.plot([], [], color=VERMILION, lw=3.0, zorder=6)
        dot_head, = axp.plot([], [], marker="o", ms=6.8, color=TEAL, mec=WHITE, mew=1.1, ls="none", zorder=8)
        ph_line = axp.axvline(0.0, color=TEAL, lw=2.1, zorder=7)

        badge_txt = axp.text(
            1.0, 1.05, f" {pspec['badge']} ", transform=axp.transAxes, ha="right", va="bottom",
            fontsize=10.0, fontweight="bold", color=VERMILION,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=TINT_VERMILION, edgecolor=VERMILION, lw=1.0),
            visible=False, zorder=9,
        )

        ohmic_ann = None
        if pspec.get("ohmic_callout"):
            oc = pspec["ohmic_callout"]
            ohmic_ann = axp.annotate(
                oc["text"],
                xy=(oc["t_xy"], oc["y_xy"]), xytext=(oc["t_text"], oc["y_text"]),
                ha="center", va="center", fontsize=10.4, fontweight="bold", color=VERMILION,
                bbox=dict(boxstyle="round,pad=0.24", facecolor=WHITE, edgecolor=VERMILION, lw=1.0, alpha=0.95),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.34", color=VERMILION, lw=1.6),
                visible=False, zorder=9,
            )

        eos_vlines: dict[str, Any] = {}
        if pspec.get("eos_vlines"):
            tb, tc = pspec["eos_vlines"]
            vl_b = axp.axvline(tb, color=TEAL, ls=":", lw=1.6, visible=False, zorder=3)
            vl_c = axp.axvline(tc, color=VERMILION, ls="--", lw=1.8, visible=False, zorder=5)
            tx_c = axp.text(
                tc + 10.0, ylim[1] * 0.42, f"EOS\n{tc:.0f} ms",
                fontsize=9.8, fontweight="bold", color=VERMILION, ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=WHITE, edgecolor=VERMILION, lw=0.9, alpha=0.94),
                visible=False, zorder=8,
            )
            eos_vlines = {"tb": tb, "tc": tc, "vl_b": vl_b, "vl_c": vl_c, "tx_c": tx_c}

        panel_objs.append({
            "is_spec": False, "ax": axp, "spec": pspec,
            "gt": gt_y, "bm": bm, "bs": bs, "cm": cm, "cs": cs,
            "line_gt": line_gt, "line_base": line_base, "line_cf": line_cf,
            "dot_head": dot_head, "ph": ph_line, "badge": badge_txt,
            "ohmic_ann": ohmic_ann, "eos_vlines": eos_vlines, "fill_artists": [],
        })

    # -----------------------------------------------------------------------
    # 4. 3-Act Schedule (Frame 0 = rich t = 0 ms context + +125 ms camera preview!)
    # -----------------------------------------------------------------------
    schedule: list[dict[str, Any]] = []
    t_act1 = np.linspace(0.0, t_max, act1_sweep_frames)
    for i, tc in enumerate(t_act1):
        schedule.append({"act": 1, "t_head": float(tc), "alpha": 0.0, "prog": (i + 1) / float(act1_sweep_frames + act1_hold_frames)})
    for i in range(act1_hold_frames):
        schedule.append({"act": 1, "t_head": float(t_max), "alpha": 0.0, "prog": (act1_sweep_frames + i + 1) / float(act1_sweep_frames + act1_hold_frames)})

    n_act2 = act2_in_frames + act2_morph_frames + act2_hold_frames
    for i in range(act2_in_frames):
        schedule.append({"act": 2, "t_head": float(t_max), "alpha": 0.0, "glow": (i + 1) / float(max(act2_in_frames, 1)), "prog": (i + 1) / float(n_act2)})
    for i in range(act2_morph_frames):
        schedule.append({"act": 2, "t_head": float(t_max), "alpha": _ease_in_out((i + 1) / float(max(act2_morph_frames, 1))), "glow": 1.0, "prog": (act2_in_frames + i + 1) / float(n_act2)})
    for i in range(act2_hold_frames):
        schedule.append({"act": 2, "t_head": float(t_max), "alpha": 1.0, "glow": 1.0, "prog": (act2_in_frames + act2_morph_frames + i + 1) / float(n_act2)})

    n_act3 = act3_sweep_frames + act3_hold_frames
    t_act3 = np.linspace(0.0, t_max, act3_sweep_frames)
    for i, tc in enumerate(t_act3):
        schedule.append({"act": 3, "t_head": float(tc), "alpha": 1.0, "prog": (i + 1) / float(n_act3)})
    for i in range(act3_hold_frames):
        schedule.append({"act": 3, "t_head": float(t_max), "alpha": 1.0, "prog": (act3_sweep_frames + i + 1) / float(n_act3)})

    kf_frame0_idx = 0
    kf_act1_idx = act1_sweep_frames + act1_hold_frames - 2
    kf_act2_idx = act1_sweep_frames + act1_hold_frames + act2_in_frames + int(round(act2_morph_frames * 0.62))
    kf_act3_idx = len(schedule) - 2

    # -----------------------------------------------------------------------
    # 5. Render Frames to MP4 + GIF
    # -----------------------------------------------------------------------
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    mp4_path = out_stem.with_suffix(".mp4")
    gif_path = out_stem.with_suffix(".gif")

    w_px = int(round(fig.get_figwidth() * dpi)) - (int(round(fig.get_figwidth() * dpi)) % 2)
    h_px = int(round(fig.get_figheight() * dpi)) - (int(round(fig.get_figheight() * dpi)) % 2)

    ffmpeg_exe = _find_ffmpeg()
    ff_proc = None
    if ffmpeg_exe:
        ff_cmd = [
            ffmpeg_exe, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w_px}x{h_px}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "18", "-preset", "medium", "-movflags", "+faststart",
            str(mp4_path),
        ]
        ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    gif_frames: list[Image.Image] = []
    t_rend = time.time()

    def _clear(alist: list[Any]) -> None:
        for a in alist:
            try:
                a.remove()
            except Exception:
                pass
        alist.clear()

    for f_idx, step in enumerate(schedule):
        act = int(step["act"])
        t_head = float(step["t_head"])
        alpha = float(step["alpha"])
        prog = float(step["prog"])

        # Top 3-step bar update
        for idx_s, (fl, sx, sw, scol, sbg) in enumerate(prog_fill):
            seg_act = idx_s + 1
            bg, tx = prog_bg[idx_s], prog_txt[idx_s]
            if seg_act < act:
                fl.set_width(sw)
                bg.set_edgecolor(scol)
                bg.set_linewidth(1.2)
                tx.set_color(scol)
            elif seg_act == act:
                fl.set_width(max(0.005, sw * float(np.clip(prog, 0.0, 1.0))))
                bg.set_edgecolor(scol)
                bg.set_linewidth(1.8)
                tx.set_color(scol)
            else:
                fl.set_width(0.0)
                bg.set_edgecolor(GRID)
                bg.set_linewidth(1.0)
                tx.set_color(SLATE)

        # Actuator Card + Legend state
        _clear(act_dyn)
        if act == 1:
            act_card_patch.set_facecolor(WHITE)
            act_card_patch.set_edgecolor(TEAL)
            act_card_patch.set_linewidth(1.5)
            act_pill.set_text("  Baseline  ")
            act_pill.set_color(TEAL)
            act_pill.get_bbox_patch().set_facecolor(TINT_TEAL)
            act_pill.get_bbox_patch().set_edgecolor(TEAL)
            act_ghost.set_alpha(0.0)
            ts, ys = _slice_up_to(t_ms, yb_act, t_head)
            act_line.set_data(ts, ys)
            act_line.set_color(TEAL)
            act_line.set_linewidth(2.8)
            if ts.size > 0:
                act_dot.set_data([ts[-1]], [ys[-1]])
                act_dot.set_color(TEAL)
                act_dyn.append(axa.fill_between(ts, aspec["ylim"][0], ys, color=TINT_TEAL, alpha=0.55, zorder=2))
            act_ph.set_xdata([t_head, t_head])
            act_ph.set_color(TEAL)
            act_ph.set_alpha(0.90)
        elif act == 2:
            glow = float(step.get("glow", 1.0))
            act_card_patch.set_facecolor(TINT_VERMILION if glow > 0.35 else WHITE)
            act_card_patch.set_edgecolor(VERMILION)
            act_card_patch.set_linewidth(1.8 + 2.0 * glow)
            act_pill.set_text(f"  {spec['intervention_pill']}  ")
            act_pill.set_color(WHITE)
            act_pill.get_bbox_patch().set_facecolor(VERMILION)
            act_pill.get_bbox_patch().set_edgecolor(VERMILION)
            act_ghost.set_alpha(0.45)
            act_ph.set_alpha(0.0)
            act_dot.set_data([], [])
            if aspec.get("morph") == "time_shift":
                ym = _morph_time_shifted_actuator(t_ms, yb_act, yc_act, alpha, float(aspec["shift_ms"]), float(aspec["t_edit_start"]))
            else:
                ym = (1.0 - alpha) * yb_act + alpha * yc_act
            act_line.set_data(t_ms, ym)
            act_line.set_color(VERMILION)
            act_line.set_linewidth(3.1)
            act_dyn.append(axa.fill_between(t_ms, yb_act, ym, color=VERMILION, alpha=0.16, zorder=2))
            if alpha > 0.05:
                if aspec.get("arrow_mode") == "horizontal_shift":
                    ay = float(aspec["arrow_y"])
                    t0_a = float(aspec["arrow_t_base"])
                    t1_a = t0_a + alpha * (float(aspec["arrow_t_cf"]) - t0_a)
                    act_dyn.append(axa.annotate(
                        "", xy=(t1_a, ay), xytext=(t0_a, ay),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.42", color=VERMILION, lw=2.8), zorder=8,
                    ))
                    if alpha > 0.25:
                        dy_txt = float(aspec.get("arrow_text_dy", 0.095 * (aspec["ylim"][1] - aspec["ylim"][0])))
                        act_dyn.append(axa.text(
                            0.5 * (t0_a + t1_a), ay + dy_txt, aspec["arrow_text"],
                            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=VERMILION,
                            bbox=dict(boxstyle="round,pad=0.18", facecolor=WHITE, edgecolor=VERMILION, lw=0.9), zorder=9,
                        ))
                else:
                    for i_at, t_arr in enumerate(aspec.get("arrow_times", [])):
                        y0_a, y1_a = _interp_series(t_ms, yb_act, t_arr), _interp_series(t_ms, ym, t_arr)
                        if math.isfinite(y0_a) and math.isfinite(y1_a) and abs(y1_a - y0_a) > 0.05 * (aspec["ylim"][1] - aspec["ylim"][0]):
                            act_dyn.append(axa.annotate(
                                "", xy=(t_arr, y1_a), xytext=(t_arr, y0_a),
                                arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.40", color=VERMILION, lw=2.6), zorder=8,
                            ))
                            d_a, = axa.plot([t_arr], [y1_a], marker="o", ms=6.8, color=VERMILION, mec=WHITE, mew=1.1, zorder=9)
                            act_dyn.append(d_a)
                            if i_at == len(aspec["arrow_times"]) - 1 and alpha > 0.30:
                                act_dyn.append(axa.text(
                                    t_arr + 12.0, 0.5 * (y0_a + y1_a), aspec["arrow_text"],
                                    ha="left", va="center", fontsize=9.0, fontweight="bold", color=VERMILION,
                                    bbox=dict(boxstyle="round,pad=0.18", facecolor=WHITE, edgecolor=VERMILION, lw=0.9), zorder=9,
                                ))
        else:
            act_card_patch.set_facecolor(WHITE)
            act_card_patch.set_edgecolor(VERMILION)
            act_card_patch.set_linewidth(1.5)
            act_pill.set_text(f"  {spec['intervention_pill']}  ")
            act_pill.set_color(VERMILION)
            act_pill.get_bbox_patch().set_facecolor(TINT_VERMILION)
            act_pill.get_bbox_patch().set_edgecolor(VERMILION)
            act_ghost.set_alpha(0.38)
            act_line.set_data(t_ms, yc_act)
            act_line.set_color(VERMILION)
            act_line.set_linewidth(2.8)
            act_dyn.append(axa.fill_between(t_ms, yb_act, yc_act, color=VERMILION, alpha=0.12, zorder=2))
            yq = _interp_series(t_ms, yc_act, t_head)
            if math.isfinite(yq):
                act_dot.set_data([t_head], [yq])
                act_dot.set_color(VERMILION)
            act_ph.set_xdata([t_head, t_head])
            act_ph.set_color(VERMILION)
            act_ph.set_alpha(0.92)

        # 3 Visible Plasma Cameras (ALWAYS rich real images on Real & Baseline — ZERO black boxes!)
        reached = [i for i, lead in enumerate(snap_leads) if t_head >= lead - 1e-3]
        si_active = reached[-1] if reached else 0
        if act == 1:
            cam_imgs["gt"].set_data(cam_gt_disp[si_active])
            cam_imgs["base"].set_data(cam_base_disp[si_active])
            cf_veil.set_visible(True)
            cf_veil_txt.set_text("After\nAct 2")
            cf_veil_txt.set_visible(True)
            cf_ratio_badge.set_visible(False)
            cam_t_pill.set_text(f"  t = +{snap_leads[si_active]:.0f} ms  ")
            cam_t_pill.set_color(TEAL)
            cam_t_pill.get_bbox_patch().set_facecolor(TINT_TEAL)
            cam_t_pill.get_bbox_patch().set_edgecolor(TEAL)
        elif act == 2:
            si_last = len(snap_leads) - 1
            cam_imgs["gt"].set_data(cam_gt_disp[si_last])
            cam_imgs["base"].set_data(cam_base_disp[si_last])
            cf_veil.set_visible(True)
            cf_veil_txt.set_text("Moving\nactuator")
            cf_veil_txt.set_visible(True)
            cf_ratio_badge.set_visible(False)
            cam_t_pill.set_text(f"  t = +{snap_leads[si_last]:.0f} ms  ")
            cam_t_pill.set_color(SLATE)
            cam_t_pill.get_bbox_patch().set_facecolor(TINT_SLATE)
            cam_t_pill.get_bbox_patch().set_edgecolor(LIGHT_SLATE)
        else:
            cam_imgs["gt"].set_data(cam_gt_disp[si_active])
            cam_imgs["base"].set_data(cam_base_disp[si_active])
            cam_imgs["cf"].set_data(cam_cf_disp[si_active])
            if reached:
                cf_veil.set_visible(False)
                cf_veil_txt.set_visible(False)
                cr = cam_ratios[si_active]
                cf_ratio_badge.set_text("Off!" if cr < 0.15 else (f"{cr:.2f}×" if abs(cr - 1.0) > 0.04 else "1.00×"))
                cf_ratio_badge.get_bbox_patch().set_facecolor(VERMILION if abs(cr - 1.0) > 0.04 else SLATE)
                cf_ratio_badge.set_visible(True)
            else:
                cf_veil.set_visible(True)
                cf_veil_txt.set_text(f"t = {t_head:+.0f} ms")
                cf_veil_txt.set_visible(True)
                cf_ratio_badge.set_visible(False)
            cam_t_pill.set_text(f"  t = +{snap_leads[si_active]:.0f} ms  ")
            cam_t_pill.set_color(VERMILION)
            cam_t_pill.get_bbox_patch().set_facecolor(TINT_VERMILION)
            cam_t_pill.get_bbox_patch().set_edgecolor(VERMILION)

        # Update 2x2 Diagnostic Panels
        for po in panel_objs:
            if po["is_spec"]:
                t_end_ext = t_max + 6.0
                if act == 1:
                    w_b = max(0.0, t_end_ext - t_head)
                    po["curt_b"].set_x(t_head)
                    po["curt_b"].set_width(w_b)
                    po["curt_b"].set_visible(w_b > 0.2)
                    po["ph_b"].set_visible(True)
                    po["ph_b"].set_xdata([t_head, t_head])
                    po["ph_b"].set_color(TEAL)
                    po["curt_c"].set_x(0.0)
                    po["curt_c"].set_width(t_end_ext)
                    po["curt_c"].set_visible(True)
                    po["ph_c"].set_visible(False)
                    po["cf_wait_txt"].set_text("After Act 2")
                    po["cf_wait_txt"].set_visible(True)
                    po["badge"].set_visible(False)
                elif act == 2:
                    po["curt_b"].set_visible(False)
                    po["ph_b"].set_visible(False)
                    po["curt_c"].set_x(0.0)
                    po["curt_c"].set_width(t_end_ext)
                    po["curt_c"].set_visible(True)
                    po["ph_c"].set_visible(False)
                    po["cf_wait_txt"].set_text("Moving actuator...")
                    po["cf_wait_txt"].set_visible(True)
                    po["badge"].set_visible(False)
                else:
                    po["curt_b"].set_visible(False)
                    po["ph_b"].set_visible(True)
                    po["ph_b"].set_xdata([t_head, t_head])
                    po["ph_b"].set_color(VERMILION)
                    po["ph_b"].set_alpha(0.65)
                    w_c = max(0.0, t_end_ext - t_head)
                    po["curt_c"].set_x(t_head)
                    po["curt_c"].set_width(w_c)
                    po["curt_c"].set_visible(w_c > 0.2)
                    po["ph_c"].set_visible(True)
                    po["ph_c"].set_xdata([t_head, t_head])
                    po["ph_c"].set_color(VERMILION)
                    po["cf_wait_txt"].set_visible(False)
                    b_alpha = float(np.clip((t_head - float(spec["t_badge_reveal_ms"])) / 45.0, 0.0, 1.0))
                    if b_alpha > 0.02:
                        po["badge"].set_visible(True)
                        po["badge"].set_alpha(b_alpha)
                        po["badge"].get_bbox_patch().set_alpha(b_alpha)
                    else:
                        po["badge"].set_visible(False)
                continue

            _clear(po["fill_artists"])
            axp, gt_y = po["ax"], po["gt"]
            bm, bs, cm, cs = po["bm"], po["bs"], po["cm"], po["cs"]
            ev = po["eos_vlines"]
            oa = po["ohmic_ann"]

            if act == 1:
                if gt_y is not None:
                    ts_g, yg = _slice_up_to(t_ms, gt_y, t_head)
                    po["line_gt"].set_data(ts_g, yg)
                    po["line_gt"].set_linestyle("-")
                    po["line_gt"].set_alpha(0.88)
                ts, yb = _slice_up_to(t_ms, bm, t_head)
                _, sb = _slice_up_to(t_ms, bs, t_head)
                po["line_base"].set_data(ts, yb)
                po["line_base"].set_linestyle("-")
                po["line_base"].set_linewidth(2.5)
                po["line_base"].set_alpha(1.0)
                po["line_cf"].set_data([], [])
                if ts.size > 1:
                    valid = np.isfinite(yb) & np.isfinite(sb)
                    if np.any(valid):
                        po["fill_artists"].append(axp.fill_between(ts, yb - sb, yb + sb, where=valid, color=TEAL, alpha=0.14, lw=0, zorder=2))
                yq = _interp_series(t_ms, bm, t_head)
                po["dot_head"].set_data([t_head] if math.isfinite(yq) else [], [yq] if math.isfinite(yq) else [])
                po["dot_head"].set_color(TEAL)
                po["ph"].set_xdata([t_head, t_head])
                po["ph"].set_color(TEAL)
                po["ph"].set_alpha(0.88)
                po["badge"].set_visible(False)
                if oa is not None:
                    oa.set_visible(False)
                if ev:
                    ev["vl_b"].set_visible(t_head >= ev["tb"] - 5.0)
                    ev["vl_c"].set_visible(False)
                    ev["tx_c"].set_visible(False)

            elif act == 2:
                glow = float(step.get("glow", 1.0))
                if gt_y is not None:
                    po["line_gt"].set_data(t_ms, gt_y)
                    po["line_gt"].set_linestyle(":" if glow > 0.4 else "-")
                    po["line_gt"].set_alpha(max(0.24, 0.88 - 0.62 * glow))
                po["line_base"].set_data(t_ms, bm)
                po["line_base"].set_linestyle("--" if glow > 0.4 else "-")
                po["line_base"].set_linewidth(1.8)
                po["line_base"].set_alpha(1.0 - 0.64 * glow)
                po["line_cf"].set_data([], [])
                po["dot_head"].set_data([], [])
                po["ph"].set_alpha(0.0)
                po["badge"].set_visible(False)
                if oa is not None:
                    oa.set_visible(False)
                if ev:
                    ev["vl_b"].set_visible(True)
                    ev["vl_c"].set_visible(False)
                    ev["tx_c"].set_visible(False)

            else:
                if gt_y is not None:
                    po["line_gt"].set_data(t_ms, gt_y)
                    po["line_gt"].set_linestyle(":")
                    po["line_gt"].set_alpha(0.30)
                po["line_base"].set_data(t_ms, bm)
                po["line_base"].set_linestyle("--")
                po["line_base"].set_linewidth(1.8)
                po["line_base"].set_alpha(0.38)
                ts_cond, yb_cond = _slice_up_to(t_ms, bm, 0.0)
                if ts_cond.size > 1:
                    l_c, = axp.plot(ts_cond, yb_cond, color=INK, lw=2.0, alpha=0.82, zorder=4.5)
                    po["fill_artists"].append(l_c)

                ts_c, yc_s = _slice_range(t_ms, cm, 0.0, t_head)
                _, sc_s = _slice_range(t_ms, cs, 0.0, t_head)
                _, yb_s = _slice_range(t_ms, bm, 0.0, t_head)
                po["line_cf"].set_data(ts_c, yc_s)
                if ts_c.size > 1:
                    vc = np.isfinite(yc_s) & np.isfinite(sc_s)
                    if np.any(vc):
                        po["fill_artists"].append(axp.fill_between(ts_c, yc_s - sc_s, yc_s + sc_s, where=vc, color=VERMILION, alpha=0.16, lw=0, zorder=3))
                    vd = np.isfinite(yc_s) & np.isfinite(yb_s)
                    if np.any(vd):
                        po["fill_artists"].append(axp.fill_between(ts_c, yb_s, yc_s, where=vd, color=VERMILION, alpha=0.10, lw=0, zorder=2.5))

                yq = _interp_series(t_ms, cm, t_head)
                po["dot_head"].set_data([t_head] if math.isfinite(yq) else [], [yq] if math.isfinite(yq) else [])
                po["dot_head"].set_color(VERMILION)
                po["ph"].set_xdata([t_head, t_head])
                po["ph"].set_color(VERMILION)
                po["ph"].set_alpha(0.90)

                b_alpha = float(np.clip((t_head - float(spec["t_badge_reveal_ms"])) / 45.0, 0.0, 1.0))
                if b_alpha > 0.02:
                    po["badge"].set_visible(True)
                    po["badge"].set_alpha(b_alpha)
                    po["badge"].get_bbox_patch().set_alpha(b_alpha)
                else:
                    po["badge"].set_visible(False)

                if oa is not None:
                    o_alpha = float(np.clip((t_head - (float(spec["t_badge_reveal_ms"]) + 20.0)) / 45.0, 0.0, 1.0))
                    if o_alpha > 0.02:
                        oa.set_visible(True)
                        oa.set_alpha(o_alpha)
                        oa.get_bbox_patch().set_alpha(0.95 * o_alpha)
                    else:
                        oa.set_visible(False)

                if ev:
                    ev["vl_b"].set_visible(True)
                    show_c = t_head >= ev["tc"] - 5.0
                    ev["vl_c"].set_visible(show_c)
                    ev["tx_c"].set_visible(show_c)

        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[:h_px, :w_px, :3].copy()

        if ff_proc is not None and ff_proc.stdin is not None:
            ff_proc.stdin.write(rgb.tobytes())

        if keyframe_dir is not None:
            keyframe_dir.mkdir(parents=True, exist_ok=True)
            for idx_target, tag_k in [
                (kf_frame0_idx, "frame0"),
                (kf_act1_idx, "act1"),
                (kf_act2_idx, "act2"),
                (kf_act3_idx, "act3"),
            ]:
                if f_idx == idx_target:
                    pk = keyframe_dir / f"{out_stem.name}_{tag_k}.png"
                    Image.fromarray(rgb).save(pk)
                    print(f"[saved] QA keyframe {tag_k} -> {pk}")

        im_pil = Image.fromarray(rgb)
        if gif_width and gif_width < w_px:
            gh = int(round(h_px * (gif_width / float(w_px))))
            im_pil = im_pil.resize((gif_width, gh), Image.Resampling.LANCZOS)
        gif_frames.append(im_pil.quantize(colors=256, method=Image.Quantize.MEDIANCUT))

    plt.close(fig)

    out_paths: dict[str, Path] = {}
    if ff_proc is not None:
        if ff_proc.stdin is not None:
            ff_proc.stdin.close()
        stderr_bytes = ff_proc.stderr.read() if ff_proc.stderr else b""
        rc = ff_proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr_bytes.decode('utf-8', errors='replace')[-500:]}")
        out_paths["mp4"] = mp4_path
        print(f"[saved] {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB, {len(schedule)} frames @ {fps} fps)")

    if gif_frames:
        gif_frames[0].save(
            gif_path, save_all=True, append_images=gif_frames[1:],
            duration=int(round(1000.0 / fps)), loop=0, optimize=True,
        )
        out_paths["gif"] = gif_path
        print(f"[saved] {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB, {len(gif_frames)} frames @ {fps} fps)")

    print(f"[DONE] Shot #{shot_id} ({arm}) rendered in {time.time() - t_rend:.2f}s.")
    return out_paths


def main() -> None:
    p = argparse.ArgumentParser(description="Render Clean Zero-Subtext 3-Act Counterfactual Video (MP4 + GIF).")
    p.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    p.add_argument("--gt_ref", type=Path, default=DEFAULT_GT_REF)
    p.add_argument("--mirnov_pt", type=Path, default=None)
    p.add_argument("--shot", type=int, required=True)
    p.add_argument("--arm", type=str, required=True)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--gif_width", type=int, default=800)
    p.add_argument("--out_stem", type=Path, required=True)
    p.add_argument("--keyframe_dir", type=Path, default=None)
    args = p.parse_args()

    render_counterfactual_movie(
        args.bundle,
        shot_id=int(args.shot),
        arm=str(args.arm),
        out_stem=args.out_stem,
        gt_ref_path=args.gt_ref,
        mirnov_pt_path=args.mirnov_pt,
        fps=int(args.fps),
        gif_width=int(args.gif_width),
        keyframe_dir=args.keyframe_dir,
    )


if __name__ == "__main__":
    main()
