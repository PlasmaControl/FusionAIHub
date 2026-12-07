#!/usr/bin/env python3
"""Presentation-Grade 3-Act Counterfactual Simulation Video Generator for IGNITE-MAST-v1.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU usage, zero tracked core edits.
Renders 16:9 widescreen (1920x1080) 15 fps H.264 `.mp4` (PowerPoint/Keynote) and
palette-optimized `.gif` (Google Slides) showing a crystal-clear 3-act qualitative
counterfactual narrative grounded directly against the real held-out MAST discharge:

  Frame 0 (Rich Context Start):
      Pre-draws the known 100 ms conditioning history (t = -100 .. 0 ms) with playhead
      poised at t = 0 ms so static slide thumbnails & PDF exports look immediately rich.

  Act 1 (Baseline Simulation vs. Real MAST):
      Playhead sweeps t = 0 ms -> end, drawing IGNITE-MAST-v1 baseline 6-seed mean +/- 1 sigma
      (teal) directly alongside Real MAST Ground Truth (charcoal), and stepping through
      side-by-side Real MAST vs. Baseline Sim 2D Visible & 60 kHz RBB plasma snapshots
      at +125, +250, and +350 ms.

  Act 2 (Actuator Intervention):
      Completed Real MAST and Baseline trajectories dim into translucent ghost curves;
      the dedicated Actuator Input card lights up with a glowing vermilion border +
      intervention pill, and the actuator waveform smoothly morphs frame-by-frame with
      animated pulling/shifting arrows into the edited counterfactual schedule.

  Act 3 (Counterfactual Re-Simulation):
      Playhead rewinds to t = 0 ms and sweeps forward again under the moved actuator,
      drawing counterfactual diagnostics live in bold vermilion over the ghosted Real MAST
      and Baseline curves with divergence shading, title-bar delta badges, Ohmic-floor
      physics callout (for NBI cut), physically masked post-quench Thomson Te, and
      synchronized 3-column (Real MAST | Baseline Sim | Counterfactual) 2D plasma imaging.

Reusable CLI for any shot / intervention arm in `counterfactual_traces.pt`:
  CUDA_VISIBLE_DEVICES="" /models/envs/faith/bin/python \
      /home/nvidia/FusionAIHub/scripts/mast/paper_figures/render_counterfactual_video.py \
      --bundle /models/intermediate/mast/v4_fpp_5ms/eval/counterfactual_v1_step3000/merged/counterfactual_traces.pt \
      --gt_ref /models/intermediate/mast/v4_fpp_5ms/eval/counterfactual_gt_reference_5shots.pt \
      --shot 27490 --arm nbi_cut \
      --out_stem /models/intermediate/mast/v4_fpp_5ms/eval/presentation_figures/ignite_mast_v1_counterfactual_nbi_video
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
    MUTED,
    NAVY,
    SLATE,
    TEAL,
    TINT_COND,
    TINT_NAVY,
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
# Helpers: FFmpeg discovery, easing, actuator morphing, physical masking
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
    """Compute ensemble mean and std across axis 0 safely with all-NaN slices."""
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
    """Linearly interpolate a possibly-NaN 1D series at `t_query` (respecting interior/tail NaNs)."""
    if t_query < t[0] or t_query > t[-1]:
        return float("nan")
    idx = int(np.searchsorted(t, t_query, side="right")) - 1
    idx = max(0, min(idx, t.size - 2))
    y0, y1 = float(y[idx]), float(y[idx + 1])
    if not (math.isfinite(y0) and math.isfinite(y1)):
        # If exactly on a valid point, return it; otherwise NaN (never bridge across quenched NaNs!)
        if abs(t_query - t[idx]) < 1e-6 and math.isfinite(y0):
            return y0
        if abs(t_query - t[idx + 1]) < 1e-6 and math.isfinite(y1):
            return y1
        return float("nan")
    dt = float(t[idx + 1] - t[idx])
    frac = (t_query - float(t[idx])) / dt if dt > 1e-9 else 0.0
    return y0 + frac * (y1 - y0)


def _slice_up_to(t: np.ndarray, y: np.ndarray, t_head: float) -> tuple[np.ndarray, np.ndarray]:
    """Return `(t_sub, y_sub)` smoothly terminated at exact `t_head`."""
    mask = t <= t_head
    ts = t[mask]
    ys = y[mask]
    if ts.size == 0:
        return ts, ys
    if ts[-1] < t_head and t_head <= t[-1]:
        yq = _interp_series(t, y, t_head)
        ts = np.append(ts, t_head)
        ys = np.append(ys, yq)
    return ts, ys


def _slice_range(t: np.ndarray, y: np.ndarray, t_start: float, t_head: float) -> tuple[np.ndarray, np.ndarray]:
    """Return `(t_sub, y_sub)` over `[t_start, t_head]` with exact endpoints."""
    if t_head < t_start:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    mask = (t >= t_start) & (t <= t_head)
    ts = t[mask]
    ys = y[mask]
    if ts.size == 0 or ts[0] > t_start:
        y0 = _interp_series(t, y, t_start)
        ts = np.insert(ts, 0, t_start)
        ys = np.insert(ys, 0, y0)
    if ts[-1] < t_head and t_head <= t[-1]:
        y1 = _interp_series(t, y, t_head)
        ts = np.append(ts, t_head)
        ys = np.append(ys, y1)
    return ts, ys


def _mask_post_quench_te(
    t_ms: np.ndarray,
    te_mean: np.ndarray,
    te_std: np.ndarray,
    ip_mean_ka: np.ndarray,
    t_eos_mean_ms: float | None = None,
    ip_thresh_ka: float = 35.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask forced non-missing Thomson Te tokens after plasma current quench or <EOS>.

    Matches real MAST Thomson Scattering physical validity: once |Ip| drops below 35 kA
    after t > 100 ms (or past mean <EOS>), Te becomes NaN rather than hanging at a forced token.
    """
    quenched = (t_ms > 100.0) & np.isfinite(ip_mean_ka) & (np.abs(ip_mean_ka) < ip_thresh_ka)
    if t_eos_mean_ms is not None and math.isfinite(t_eos_mean_ms):
        quenched = quenched | (t_ms >= t_eos_mean_ms)
    # Propagate monotonically once quenched so no post-quench rebound appears
    quenched_mono = np.maximum.accumulate(quenched.astype(np.int8)).astype(bool)
    return (
        np.where(quenched_mono, np.nan, te_mean),
        np.where(quenched_mono, np.nan, te_std),
    )


def _morph_time_shifted_actuator(
    t: np.ndarray,
    y_base: np.ndarray,
    y_cf: np.ndarray,
    alpha: float,
    shift_ms: float,
    t_edit_start: float,
) -> np.ndarray:
    """Smoothly slide a time-shifted actuator waveform leftward by `alpha * shift_ms`."""
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0:
        return y_base.copy()
    if a >= 1.0:
        return y_cf.copy()
    shifted = np.interp(t + a * shift_ms, t, y_base, left=y_base[0], right=y_base[-1])
    return np.where(t >= t_edit_start - 1e-6, (1.0 - a * a) * shifted + (a * a) * y_cf, y_base)


def _transform_camera_img(img: np.ndarray, scale: float) -> np.ndarray:
    """Gentle arcsinh display stretch for high-dynamic-range visible plasma camera."""
    x = np.clip(np.asarray(img, dtype=np.float64), 0.0, None)
    return np.arcsinh(x / max(scale, 1.0))


def _robust_ylim(
    t: np.ndarray,
    series_list: list[np.ndarray],
    *,
    t_min_stat: float = -55.0,
    pad_frac: float = 0.14,
    floor_zero: bool = False,
    fixed: tuple[float, float] | None = None,
    clip_spike_pct: float | None = None,
) -> tuple[float, float]:
    if fixed is not None:
        return fixed
    m = t >= t_min_stat
    chunks = [arr[m] for arr in series_list if arr is not None]
    vals = np.concatenate(chunks) if chunks else np.array([], dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (0.0, 1.0)
    lo = float(np.min(vals))
    hi = float(np.max(vals))
    if clip_spike_pct is not None:
        p_hi = float(np.percentile(vals, clip_spike_pct))
        if p_hi > lo + 1e-4 and hi > 2.2 * p_hi:
            hi = p_hi * 1.45
    if hi - lo < 1e-6:
        lo -= 0.5
        hi += 0.5
    span = hi - lo
    ymin = -0.04 * span if (floor_zero and lo >= -0.05 * span) else (lo - pad_frac * span)
    ymax = hi + pad_frac * span
    return (ymin, ymax)


# ---------------------------------------------------------------------------
# Arm-Specific Storytelling Presets (Data-Driven with Generic Fallback)
# ---------------------------------------------------------------------------


def _build_arm_spec(
    shot_id: int,
    arm: str,
    shot_rec: dict[str, Any],
    summary_root: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble titles, actuator config, 6 diagnostic panels, and canonical delta badges."""
    k0 = int(shot_rec["k0"])
    nf = int(shot_rec["n_frames"])
    dt_ms = float(shot_rec.get("dt_s", 0.005)) * 1000.0
    t_ms = (np.arange(nf, dtype=np.float64) - k0) * dt_ms

    base = shot_rec["arms"]["baseline"]
    cf = shot_rec["arms"][arm]
    edit_meta = cf.get("edit_meta") or {}

    arm_obs_summary = (
        ((summary_root or {}).get("per_arm") or {}).get(arm, {}).get("observables", {})
    )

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

    # ---- PRESET 1: Neutral Beam Cut (`nbi_cut`) ----
    if arm == "nbi_cut":
        ps_te = _get_summary_ps("te_ev")
        te_d = ps_te["delta"] if ps_te else (_window_stats("te_ev", 0, 380)[1] - _window_stats("te_ev", 0, 380)[0])
        te_r = (ps_te["rel_delta"] * 100.0) if ps_te else _window_stats("te_ev", 0, 380)[2]

        # Data-driven Ohmic floor values over flattop [100, 350] ms
        _, te_ohmic_ev, _ = _window_stats("te_ev", 100, 350)
        b_ip, c_ip, ip_r = _window_stats("ip_ka", 100, 350)
        ip_d = c_ip - b_ip

        ps_sxr = _get_summary_ps("sxr_core_v")
        sxr_r = (ps_sxr["rel_delta"] * 100.0) if ps_sxr else _window_stats("sxr_core_v", 0, 380)[2]

        b_mir, c_mir, _ = _window_stats("mirnov_omv_power", 0, 380)
        mir_d = c_mir - b_mir

        ps_bolo = _get_summary_ps("bolo_prad_mw")
        bolo_r = (ps_bolo["rel_delta"] * 100.0) if ps_bolo else _window_stats("bolo_prad_mw", 0, 380)[2]

        _, _, cam_r = _window_stats("cam_brightness", 100, 350)

        return {
            "short_name": "Neutral Beam Cut",
            "intervention_pill": "Cut NBI 1× → 0× (t ≥ 0 ms)",
            "t_edit_ms": 0.0,
            "t_badge_reveal_ms": 175.0,
            "actuators": [
                {
                    "key": "nbi_mw",
                    "title": "NBI Heating Power (MW)",
                    "ylabel": "MW",
                    "morph": "linear",
                    "base_label": "Baseline (1× NBI)",
                    "cf_label": "Cut NBI (0×)",
                    "arrow_times": [110.0, 260.0],
                    "arrow_mode": "vertical",
                    "arrow_text": "0× NBI",
                    "ylim": (-0.18, 2.45),
                }
            ],
            "panels": [
                {
                    "kind": "trace",
                    "key": "te_ev",
                    "title": r"Core Temp. $T_e$",
                    "ylabel": "eV",
                    "scale": 1.0,
                    "badge": f"ΔTe = {te_d:+.0f} eV ({te_r:+.0f}%)",
                    "floor_zero": True,
                    "mask_post_quench": True,
                    "ohmic_callout": {
                        "text": f"Ohmic floor (~{round(te_ohmic_ev, -1):.0f} eV, Ip ≈ {round(c_ip, -1):.0f} kA)",
                        "t_xy": 215.0,
                        "y_xy": te_ohmic_ev - 25.0,
                        "t_text": 215.0,
                        "y_text": 175.0,
                    },
                },
                {
                    "kind": "trace",
                    "key": "sxr_core_v",
                    "title": "Core Soft X-Ray",
                    "ylabel": "mV",
                    "scale": 1000.0,
                    "badge": f"SXR {sxr_r:+.0f}%",
                    "floor_zero": True,
                    "mask_pre_breakdown": True,
                },
                {
                    "kind": "trace",
                    "key": "mirnov_omv_power",
                    "title": r"Mirnov MHD ($\log_{10}$)",
                    "ylabel": "log₁₀",
                    "scale": 1.0,
                    "badge": f"MHD {mir_d:+.1f} dex",
                    "floor_zero": False,
                },
                {
                    "kind": "trace",
                    "key": "ip_ka",
                    "title": r"Plasma Current $I_p$",
                    "ylabel": "kA",
                    "scale": 1.0,
                    "badge": f"ΔIp = {ip_d:+.0f} kA ({ip_r:+.0f}%)",
                    "floor_zero": False,
                },
                {
                    "kind": "trace",
                    "key": "bolo_prad_mw",
                    "title": r"Radiated Power $P_{\mathrm{rad}}$",
                    "ylabel": "MW",
                    "scale": 1.0,
                    "badge": f"Prad {bolo_r:+.0f}%",
                    "floor_zero": True,
                    "clip_spike_pct": 97.5,
                },
                {
                    "kind": "trace",
                    "key": "cam_brightness",
                    "title": "Visible Brightness",
                    "ylabel": "a.u.",
                    "scale": 1.0,
                    "badge": f"Visible {cam_r:+.0f}%",
                    "floor_zero": True,
                },
            ],
        }

    # ---- PRESET 2: Early Ramp-Down (`early_ramp_down`) ----
    if arm == "early_ramp_down":
        shift_ms = float(edit_meta.get("shift_ms", 125.0))
        ps_ip = _get_summary_ps("ip_ka")
        ip_d = ps_ip["delta"] if ps_ip else (_window_stats("ip_ka", 200, 450)[1] - _window_stats("ip_ka", 200, 450)[0])
        ip_r = (ps_ip["rel_delta"] * 100.0) if ps_ip else _window_stats("ip_ka", 200, 450)[2]

        bt_eos = float(np.nanmean(base["eos"]["t_eos_rel_ms"]))
        ct_eos = float(np.nanmean(cf["eos"]["t_eos_rel_ms"]))
        eos_d = ct_eos - bt_eos

        _, _, sxr_r = _window_stats("sxr_core_v", 200, 450)
        _, _, eddy_r = _window_stats("pf_passive_rms_ka", 200, 450)

        ps_te = _get_summary_ps("te_ev")
        te_d = ps_te["delta"] if ps_te else (_window_stats("te_ev", 200, 450)[1] - _window_stats("te_ev", 200, 450)[0])
        te_r = (ps_te["rel_delta"] * 100.0) if ps_te else _window_stats("te_ev", 200, 450)[2]

        _, _, rbb_r = _window_stats("rbb_brightness", 200, 450)

        return {
            "short_name": "Early Ramp-Down",
            "intervention_pill": f"Shift Ramp −{shift_ms:.0f} ms (t ≥ +{t_edit_ms:.0f} ms)",
            "t_edit_ms": t_edit_ms,
            "t_badge_reveal_ms": max(t_edit_ms + 75.0, 295.0),
            "actuators": [
                {
                    "key": "p1_v",
                    "title": r"Solenoid Drive $V_{P1}$ (V)",
                    "ylabel": "V",
                    "morph": "time_shift",
                    "shift_ms": shift_ms,
                    "t_edit_start": t_edit_ms,
                    "base_label": "Baseline Ramp",
                    "cf_label": f"Shifted −{shift_ms:.0f} ms",
                    "arrow_mode": "horizontal_shift",
                    "arrow_y": 220.0,
                    "arrow_t_base": 405.0,
                    "arrow_t_cf": 270.0,
                    "arrow_text": f"−{shift_ms:.0f} ms",
                    "ylim": (-1450.0, 2150.0),
                },
                {
                    "key": "ip_ref_ka",
                    "title": r"Target $I_p$ Schedule (kA)",
                    "ylabel": "kA",
                    "morph": "linear",
                    "base_label": "Baseline Ref",
                    "cf_label": "Early Ramp-Down",
                    "arrow_times": [345.0],
                    "arrow_mode": "vertical",
                    "arrow_text": "Ramp down",
                    "ylim": (-45.0, 660.0),
                },
            ],
            "panels": [
                {
                    "kind": "trace",
                    "key": "ip_ka",
                    "title": r"Plasma Current $I_p$",
                    "ylabel": "kA",
                    "scale": 1.0,
                    "badge": f"ΔIp = {ip_d:+.0f} kA ({ip_r:+.0f}%)",
                    "floor_zero": False,
                },
                {
                    "kind": "eos",
                    "key": "p_eos",
                    "title": r"Termination $P(\mathrm{EOS})$",
                    "ylabel": "Prob.",
                    "scale": 1.0,
                    "badge": f"Δt_EOS = {eos_d:+.0f} ms",
                    "t_eos_base": bt_eos,
                    "t_eos_cf": ct_eos,
                    "fixed_ylim": (-0.05, 1.15),
                },
                {
                    "kind": "trace",
                    "key": "sxr_core_v",
                    "title": "Core Soft X-Ray",
                    "ylabel": "mV",
                    "scale": 1000.0,
                    "badge": f"SXR {sxr_r:+.0f}%",
                    "floor_zero": True,
                    "mask_pre_breakdown": True,
                },
                {
                    "kind": "trace",
                    "key": "pf_passive_rms_ka",
                    "title": "Passive Eddy Current",
                    "ylabel": "kA",
                    "scale": 1.0,
                    "badge": f"{eddy_r:+.0f}% (Faraday)",
                    "floor_zero": True,
                },
                {
                    "kind": "trace",
                    "key": "te_ev",
                    "title": r"Core Temp. $T_e$",
                    "ylabel": "eV",
                    "scale": 1.0,
                    "badge": f"ΔTe = {te_d:+.0f} eV ({te_r:+.0f}%)",
                    "floor_zero": True,
                    "mask_post_quench": True,
                },
                {
                    "kind": "trace",
                    "key": "rbb_brightness",
                    "title": "60 kHz RBB Brightness",
                    "ylabel": "a.u.",
                    "scale": 1.0,
                    "badge": f"{rbb_r:+.0f}% (Off)",
                    "floor_zero": True,
                },
            ],
        }

    # ---- GENERIC FALLBACK FOR ANY OTHER ARM ----
    act_key_map = {
        "nbi_boost": ("nbi_mw", "NBI Heating Power (MW)", "MW"),
        "pf_drive_down": ("p1_v", r"Solenoid Drive $V_{P1}$ (V)", "V"),
        "pf_drive_up": ("p1_v", r"Solenoid Drive $V_{P1}$ (V)", "V"),
        "gas_cut": ("gas_tot_e21", r"Gas Fueling ($10^{21}$/s)", "1e21/s"),
        "gas_boost": ("gas_tot_e21", r"Gas Fueling ($10^{21}$/s)", "1e21/s"),
        "extended_flattop": ("p1_v", r"Solenoid Drive $V_{P1}$ (V)", "V"),
    }
    ak, atitle, aunit = act_key_map.get(arm, ("nbi_mw", "External Actuator", "a.u."))
    ba = np.asarray(base["actuators_phys"][ak], dtype=np.float64)
    ca = np.asarray(cf["actuators_phys"][ak], dtype=np.float64)
    alo, ahi = float(min(ba.min(), ca.min())), float(max(ba.max(), ca.max()))
    aspan = max(ahi - alo, 1.0)
    pretty_arm = arm.replace("_", " ").title()

    panels_generic = []
    for tk, ttl, ylbl, sc, fz in [
        ("ip_ka", r"Plasma Current $I_p$", "kA", 1.0, False),
        ("te_ev", r"Core Temp. $T_e$", "eV", 1.0, True),
        ("sxr_core_v", "Core Soft X-Ray", "mV", 1000.0, True),
        ("mirnov_omv_power", r"Mirnov MHD ($\log_{10}$)", "log₁₀", 1.0, False),
        ("bolo_prad_mw", r"Radiated Power $P_{\mathrm{rad}}$", "MW", 1.0, True),
        ("dalpha", r"Divertor D-$\alpha$", "a.u.", 1.0, True),
    ]:
        bv, cv, rel = _window_stats(tk, 50, max(150.0, float(t_ms[-1]) - 30.0), scale=sc)
        btxt = f"Δ = {cv - bv:+.1f} dex" if "mirnov" in tk else f"{rel:+.0f}%"
        panels_generic.append({
            "kind": "trace",
            "key": tk,
            "title": ttl,
            "ylabel": ylbl,
            "scale": sc,
            "badge": btxt,
            "floor_zero": fz,
            "mask_post_quench": (tk == "te_ev"),
            "mask_pre_breakdown": (tk == "sxr_core_v"),
        })

    return {
        "short_name": pretty_arm,
        "intervention_pill": f"{pretty_arm} (t ≥ +{t_edit_ms:.0f} ms)",
        "t_edit_ms": t_edit_ms,
        "t_badge_reveal_ms": max(t_edit_ms + 120.0, 180.0),
        "actuators": [
            {
                "key": ak,
                "title": atitle,
                "ylabel": aunit,
                "morph": "linear",
                "base_label": "Baseline",
                "cf_label": pretty_arm,
                "arrow_times": [float(np.clip(t_edit_ms + 120.0, 50.0, t_ms[-1] - 40.0))],
                "arrow_mode": "vertical",
                "arrow_text": pretty_arm,
                "ylim": (alo - 0.16 * aspan, ahi + 0.22 * aspan),
            }
        ],
        "panels": panels_generic,
    }


# ---------------------------------------------------------------------------
# 3-Act Movie Renderer (1920x1080 H.264 MP4 + 960px GIF + 4 QA Keyframes)
# ---------------------------------------------------------------------------


def render_counterfactual_movie(
    bundle_path: Path,
    *,
    shot_id: int,
    arm: str,
    out_stem: Path,
    gt_ref_path: Path | None = DEFAULT_GT_REF,
    model_name: str = "IGNITE-MAST-v1",
    fps: int = 15,
    gif_width: int = 960,
    keyframe_dir: Path | None = None,
    act1_sweep_frames: int = 66,
    act1_hold_frames: int = 6,
    act2_in_frames: int = 4,
    act2_morph_frames: int = 26,
    act2_hold_frames: int = 6,
    act3_sweep_frames: int = 68,
    act3_hold_frames: int = 24,
) -> dict[str, Path]:
    apply_style(base_font=9.2)
    doc = torch.load(bundle_path, map_location="cpu", weights_only=False)
    shots_map = doc["shots"]
    shot_rec = shots_map.get(int(shot_id)) or shots_map.get(str(shot_id))
    if shot_rec is None:
        raise KeyError(f"Shot {shot_id} not found in {bundle_path}. Available: {list(shots_map.keys())}")
    if arm not in shot_rec["arms"]:
        raise KeyError(f"Arm '{arm}' not found for shot {shot_id}. Available: {list(shot_rec['arms'].keys())}")

    # Load optional Real MAST Ground Truth reference bundle
    gt_rec: dict[str, Any] | None = None
    if gt_ref_path is not None and Path(gt_ref_path).is_file():
        gt_doc = torch.load(gt_ref_path, map_location="cpu", weights_only=False)
        gt_rec = gt_doc.get(int(shot_id)) or gt_doc.get(str(shot_id))

    k0 = int(shot_rec["k0"])
    nf = int(shot_rec["n_frames"])
    dt_ms = float(shot_rec.get("dt_s", 0.005)) * 1000.0
    t_ms = (np.arange(nf, dtype=np.float64) - k0) * dt_ms
    t_min, t_max = float(t_ms[0]), float(t_ms[-1])

    base_arm = shot_rec["arms"]["baseline"]
    cf_arm = shot_rec["arms"][arm]
    spec = _build_arm_spec(int(shot_id), arm, shot_rec, doc.get("summary"))

    # Mean Ip & <EOS> per arm for exact physical post-quench Te masking
    base_ip_m, _ = _nan_mean_std(base_arm["traces"]["ip_ka"])
    cf_ip_m, _ = _nan_mean_std(cf_arm["traces"]["ip_ka"])
    base_t_eos = float(np.nanmean(base_arm["eos"]["t_eos_rel_ms"])) if "eos" in base_arm else float("nan")
    cf_t_eos = float(np.nanmean(cf_arm["eos"]["t_eos_rel_ms"])) if "eos" in cf_arm else float("nan")

    # 2D Snapshot arrays & shared honest luminance scaling (anchored to Real MAST + Baseline)
    snap_leads = [float(x) for x in shot_rec.get("snapshot_leads_ms", [125, 250, 350])]
    cam_base = np.asarray(base_arm["snapshots"]["camera"], dtype=np.float64)
    cam_cf = np.asarray(cf_arm["snapshots"]["camera"], dtype=np.float64)
    rbb_base = np.asarray(base_arm["snapshots"]["rbb"], dtype=np.float64)
    rbb_cf = np.asarray(cf_arm["snapshots"]["rbb"], dtype=np.float64)

    has_gt_snaps = gt_rec is not None and "snapshots" in gt_rec
    if has_gt_snaps:
        cam_gt_raw = gt_rec["snapshots"].get("camera_raw_truth", gt_rec["snapshots"].get("camera"))
        cam_gt = np.asarray(cam_gt_raw, dtype=np.float64)
        rbb_gt = np.asarray(gt_rec["snapshots"]["rbb"], dtype=np.float64)
        ref_cam_stack = np.concatenate([cam_gt, cam_base], axis=0)
        ref_rbb_stack = np.concatenate([rbb_gt, rbb_base], axis=0)
    else:
        cam_gt = cam_base
        rbb_gt = rbb_base
        ref_cam_stack = cam_base
        ref_rbb_stack = rbb_base

    cam_scale = max(float(np.nanpercentile(ref_cam_stack, 50)), 25.0)
    cam_gt_disp = _transform_camera_img(cam_gt, cam_scale)
    cam_base_disp = _transform_camera_img(cam_base, cam_scale)
    cam_cf_disp = _transform_camera_img(cam_cf, cam_scale)
    cam_vmin = float(np.nanpercentile(ref_cam_stack if False else _transform_camera_img(ref_cam_stack, cam_scale), 1.5))
    cam_vmax = float(np.nanpercentile(_transform_camera_img(ref_cam_stack, cam_scale), 99.4))
    if cam_vmax <= cam_vmin + 1e-4:
        cam_vmax = cam_vmin + 1.0

    rbb_vmin = 0.02
    rbb_vmax = max(float(np.nanpercentile(ref_rbb_stack, 99.5)), 0.35)

    cam_ratios = [float(cam_cf[i].mean() / (cam_base[i].mean() + 1e-9)) for i in range(len(snap_leads))]
    rbb_ratios = [float(rbb_cf[i].mean() / (rbb_base[i].mean() + 1e-9)) for i in range(len(snap_leads))]

    # Exact 1920x1080 widescreen canvas (12.8 x 7.2 in @ 150 dpi)
    dpi = 150
    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor=WHITE)

    # -----------------------------------------------------------------------
    # 1. Top Header Bar + Dynamic Act Pill + 3-Segment Act Progress Strip
    # -----------------------------------------------------------------------
    fig.text(
        0.022, 0.974,
        f"{model_name}: Counterfactual Simulation — {spec['short_name']} (MAST Shot #{shot_id})",
        fontsize=12.8, fontweight="bold", color=INK, ha="left", va="top",
    )
    fig.text(
        0.022, 0.937,
        "Zero-EFIT raw-diagnostic world model (6-seed mean ± 1σ) vs. real held-out MAST discharge · Identical 100 ms context, edited future actuators only",
        fontsize=8.5, color=MUTED, ha="left", va="top",
    )
    act_pill = fig.text(
        0.978, 0.970,
        "  ACT 1 / 3 · BASELINE VS. REAL MAST  ",
        fontsize=8.4, fontweight="bold", color=TEAL, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.34", facecolor=TINT_TEAL, edgecolor=TEAL, lw=1.2),
    )

    # Crisp 3-segment timeline progress bar
    ax_prog = fig.add_axes([0.022, 0.885, 0.956, 0.028])
    ax_prog.set_xlim(0.0, 1.0)
    ax_prog.set_ylim(0.0, 1.0)
    ax_prog.axis("off")
    seg_specs = [
        (0.000, 0.345, "1. Baseline Sim vs. Real MAST", TEAL, TINT_TEAL),
        (0.355, 0.280, "2. Move External Actuator", VERMILION, TINT_VERMILION),
        (0.645, 0.355, "3. Counterfactual Re-Simulation", VERMILION, TINT_VERMILION),
    ]
    prog_bg_patches = []
    prog_fill_patches = []
    prog_texts = []
    for sx, sw, slabel, scol, sbg in seg_specs:
        bg = mpatches.Rectangle((sx, 0.12), sw, 0.76, facecolor=TINT_SLATE, edgecolor=GRID, lw=0.9, zorder=1)
        fl = mpatches.Rectangle((sx, 0.12), 0.0, 0.76, facecolor=sbg, edgecolor="none", lw=0.0, zorder=2)
        ax_prog.add_patch(bg)
        ax_prog.add_patch(fl)
        txt = ax_prog.text(
            sx + sw * 0.5, 0.50, slabel,
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=SLATE, zorder=3,
        )
        prog_bg_patches.append(bg)
        prog_fill_patches.append((fl, sx, sw, scol, sbg))
        prog_texts.append(txt)

    # -----------------------------------------------------------------------
    # 2. Left Column: Actuator Input Card + 3-Column 2D Plasma Snapshots Card
    # -----------------------------------------------------------------------
    ax_cards = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=-5)
    ax_cards.set_xlim(0.0, 1.0)
    ax_cards.set_ylim(0.0, 1.0)
    ax_cards.axis("off")

    act_card_patch = mpatches.FancyBboxPatch(
        (0.022, 0.495), 0.402, 0.376,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor=WHITE, edgecolor=TEAL, lw=1.3, zorder=0,
    )
    ax_cards.add_patch(act_card_patch)

    snap_card_patch = mpatches.FancyBboxPatch(
        (0.022, 0.056), 0.402, 0.422,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor=WHITE, edgecolor=LIGHT_SLATE, lw=1.1, zorder=0,
    )
    ax_cards.add_patch(snap_card_patch)

    act_card_header = fig.text(
        0.034, 0.858, "ACTUATOR INPUT",
        fontsize=8.5, fontweight="bold", color=TEAL, ha="left", va="top",
    )
    act_interv_pill = fig.text(
        0.413, 0.858, "  Baseline Schedule  ",
        fontsize=7.2, fontweight="bold", color=TEAL, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.24", facecolor=TINT_TEAL, edgecolor=TEAL, lw=0.9),
    )

    n_act = len(spec["actuators"])
    act_objs: list[dict[str, Any]] = []
    if n_act == 1:
        act_rects = [[0.070, 0.556, 0.340, 0.254]]
    else:
        act_rects = [
            [0.074, 0.706, 0.336, 0.112],
            [0.074, 0.554, 0.336, 0.112],
        ]

    for idx_a, (aspec, rect) in enumerate(zip(spec["actuators"], act_rects)):
        axa = fig.add_axes(rect)
        style_axes(axa, grid_axis="y")
        axa.axvspan(t_min, 0.0, color=TINT_COND, alpha=0.90, zorder=0)
        axa.axvline(0.0, color=SLATE, ls="--", lw=0.9, zorder=1)
        if spec["t_edit_ms"] > 1.0:
            axa.axvline(spec["t_edit_ms"], color=VERMILION, ls=":", lw=1.0, alpha=0.65, zorder=1)

        yb = np.asarray(base_arm["actuators_phys"][aspec["key"]], dtype=np.float64)
        yc = np.asarray(cf_arm["actuators_phys"][aspec["key"]], dtype=np.float64)

        line_ghost, = axa.plot(t_ms, yb, color=TEAL, lw=1.6, ls="--", alpha=0.0, zorder=3)
        line_active, = axa.plot([], [], color=TEAL, lw=2.3, zorder=5)
        dot_head, = axa.plot([], [], marker="o", ms=5.5, color=TEAL, mec=WHITE, mew=1.0, ls="none", zorder=7)
        ph_line = axa.axvline(0.0, color=TEAL, lw=1.7, zorder=6)

        axa.set_xlim(t_min, t_max + 5.0)
        axa.set_ylim(*aspec["ylim"])
        axa.set_title(aspec["title"], loc="left", fontsize=8.4, fontweight="bold", color=INK, pad=3)
        axa.set_ylabel(aspec["ylabel"], fontsize=7.8, labelpad=2)
        axa.tick_params(labelsize=7.5)
        if idx_a < n_act - 1:
            axa.set_xticklabels([])
        else:
            axa.set_xlabel("Time from Open-Loop Start (ms)", fontsize=7.9, labelpad=2)

        if idx_a == 0:
            y0_lo, y0_hi = aspec["ylim"]
            y_mid = 0.5 * (y0_lo + y0_hi)
            cond_mean = float(np.nanmean(yb[: max(1, k0)]))
            if cond_mean > y_mid:
                tag_y, tag_va = y0_lo + 0.08 * (y0_hi - y0_lo), "bottom"
            else:
                tag_y, tag_va = y0_hi - 0.06 * (y0_hi - y0_lo), "top"
            axa.text(
                t_min + 5.0, tag_y,
                "100 ms\ncontext", fontsize=6.5, color=SLATE, va=tag_va, ha="left", style="italic",
            )

        act_objs.append({
            "ax": axa,
            "spec": aspec,
            "yb": yb,
            "yc": yc,
            "line_ghost": line_ghost,
            "line_active": line_active,
            "dot_head": dot_head,
            "ph": ph_line,
            "dyn_artists": [],
        })

    # 3-Column 2D Plasma Snapshots Card: Real MAST | Baseline Sim | Counterfactual
    fig.text(
        0.034, 0.466, "2D PLASMA SNAPSHOTS",
        fontsize=8.5, fontweight="bold", color=INK, ha="left", va="top",
    )
    snap_time_pill = fig.text(
        0.413, 0.466, "  Next snapshot: +125 ms  ",
        fontsize=7.2, fontweight="bold", color=SLATE, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.23", facecolor=TINT_SLATE, edgecolor=LIGHT_SLATE, lw=0.8),
    )

    n_snap_cols = 3 if has_gt_snaps else 2
    snap_gs = gridspec.GridSpec(
        2, n_snap_cols, figure=fig,
        left=0.032, right=0.414, top=0.422, bottom=0.070,
        height_ratios=[1.02, 1.00],
        hspace=0.28, wspace=0.08,
    )
    blank_cam = np.full_like(cam_base_disp[0], cam_vmin)
    blank_rbb = np.full_like(rbb_base[0], rbb_vmin)

    snap_axes: dict[str, plt.Axes] = {}
    snap_imgs: dict[str, Any] = {}
    snap_placeholders: dict[str, Any] = {}
    snap_badges: dict[str, Any] = {}

    if has_gt_snaps:
        snap_layout = [
            (0, 0, "cam_gt",   blank_cam, "inferno", (cam_vmin, cam_vmax), "Visible · Real MAST", INK,       "gt"),
            (0, 1, "cam_base", blank_cam, "inferno", (cam_vmin, cam_vmax), "Visible · Baseline",  TEAL,      "base"),
            (0, 2, "cam_cf",   blank_cam, "inferno", (cam_vmin, cam_vmax), "Visible · CF Sim",    VERMILION, "cf"),
            (1, 0, "rbb_gt",   blank_rbb, "magma",   (rbb_vmin, rbb_vmax), "60 kHz RBB · Real",   INK,       "gt"),
            (1, 1, "rbb_base", blank_rbb, "magma",   (rbb_vmin, rbb_vmax), "60 kHz RBB · Base",   TEAL,      "base"),
            (1, 2, "rbb_cf",   blank_rbb, "magma",   (rbb_vmin, rbb_vmax), "60 kHz RBB · CF",     VERMILION, "cf"),
        ]
    else:
        snap_layout = [
            (0, 0, "cam_base", blank_cam, "inferno", (cam_vmin, cam_vmax), "Visible — Baseline",         TEAL,      "base"),
            (0, 1, "cam_cf",   blank_cam, "inferno", (cam_vmin, cam_vmax), "Visible — Counterfactual",   VERMILION, "cf"),
            (1, 0, "rbb_base", blank_rbb, "magma",   (rbb_vmin, rbb_vmax), "60 kHz RBB — Baseline",      TEAL,      "base"),
            (1, 1, "rbb_cf",   blank_rbb, "magma",   (rbb_vmin, rbb_vmax), "60 kHz RBB — Counterfactual", VERMILION, "cf"),
        ]

    for rr, cc, skey, init_im, cmap_nm, (v0, v1), sttl, scol, role in snap_layout:
        axs = fig.add_subplot(snap_gs[rr, cc])
        im = axs.imshow(init_im, cmap=cmap_nm, vmin=v0, vmax=v1, aspect="equal")
        axs.set_xticks([])
        axs.set_yticks([])
        axs.set_title(sttl, fontsize=7.5 if has_gt_snaps else 8.0, fontweight="bold", color=scol, pad=4)
        for sp in axs.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(LIGHT_SLATE)
            sp.set_linewidth(1.1)
        ph_txt = axs.text(
            0.5, 0.5, "Awaiting\n+125 ms" if role != "cf" else "Pending Act 2\nintervention...",
            transform=axs.transAxes, ha="center", va="center",
            fontsize=6.6 if has_gt_snaps else 7.3, fontweight="bold", color="#D1D5DB",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#111827", edgecolor="none", alpha=0.75),
            zorder=5,
        )
        snap_axes[skey] = axs
        snap_imgs[skey] = im
        snap_placeholders[skey] = ph_txt
        if role == "cf":
            bdg = axs.text(
                0.95, 0.06, "",
                transform=axs.transAxes, ha="right", va="bottom",
                fontsize=6.5 if has_gt_snaps else 7.0, fontweight="bold", color=WHITE,
                bbox=dict(boxstyle="round,pad=0.18", facecolor=VERMILION, edgecolor=WHITE, lw=0.65, alpha=0.92),
                visible=False, zorder=6,
            )
            snap_badges[skey] = bdg

    # -----------------------------------------------------------------------
    # 3. Right Column: Clean 4-Item Legend + 3x2 Synchronized Response Grid
    # -----------------------------------------------------------------------
    ax_leg = fig.add_axes([0.445, 0.842, 0.538, 0.032])
    ax_leg.axis("off")
    leg_handles: list[Any] = []
    leg_h_gt = None
    if gt_rec is not None:
        leg_h_gt = Line2D([0], [0], color=INK, lw=1.7, ls="-", label="Real MAST (GT)")
        leg_handles.append(leg_h_gt)
    leg_h_base = Line2D([0], [0], color=TEAL, lw=2.2, ls="-", label="Baseline Sim (±1σ)")
    leg_h_cf = Line2D([0], [0], color=VERMILION, lw=2.3, ls="-", label="Counterfactual Sim")
    leg_h_cond = mpatches.Patch(facecolor=TINT_COND, edgecolor=LIGHT_SLATE, lw=0.6, label="100 ms context")
    leg_handles.extend([leg_h_base, leg_h_cf, leg_h_cond])
    leg_obj = ax_leg.legend(
        handles=leg_handles,
        loc="center", ncol=len(leg_handles), frameon=True,
        facecolor=WHITE, edgecolor=GRID, fontsize=7.5,
        handlelength=1.45, columnspacing=0.95,
    )

    resp_gs = gridspec.GridSpec(
        3, 2, figure=fig,
        left=0.474, right=0.976, top=0.816, bottom=0.088,
        hspace=0.44, wspace=0.22,
    )

    panel_objs: list[dict[str, Any]] = []
    for pidx, pspec in enumerate(spec["panels"]):
        rr, cc = divmod(pidx, 2)
        axp = fig.add_subplot(resp_gs[rr, cc])
        style_axes(axp, grid_axis="y")
        axp.axvspan(t_min, 0.0, color=TINT_COND, alpha=0.90, zorder=0)
        axp.axvline(0.0, color=SLATE, ls="--", lw=0.9, zorder=1)
        if spec["t_edit_ms"] > 1.0:
            axp.axvline(spec["t_edit_ms"], color=VERMILION, ls=":", lw=0.9, alpha=0.55, zorder=1)

        sc = float(pspec.get("scale", 1.0))
        gt_y: np.ndarray | None = None
        if pspec["kind"] == "eos":
            bm, bs = _nan_mean_std(base_arm["eos"][pspec["key"]])
            cm, cs = _nan_mean_std(cf_arm["eos"][pspec["key"]])
            if gt_rec is not None and "hazard_target" in gt_rec:
                gt_y = np.asarray(gt_rec["hazard_target"][:nf], dtype=np.float64)
        else:
            bm, bs = _nan_mean_std(base_arm["traces"][pspec["key"]])
            cm, cs = _nan_mean_std(cf_arm["traces"][pspec["key"]])
            if gt_rec is not None and pspec["key"] in gt_rec.get("traces", {}):
                gt_y = np.asarray(gt_rec["traces"][pspec["key"]][:nf], dtype=np.float64) * sc

        bm, bs, cm, cs = bm * sc, bs * sc, cm * sc, cs * sc

        if pspec.get("mask_pre_breakdown"):
            pre_m = t_ms < -65.0
            bm = np.where(pre_m, np.nan, bm)
            bs = np.where(pre_m, np.nan, bs)
            cm = np.where(pre_m, np.nan, cm)
            cs = np.where(pre_m, np.nan, cs)
            if gt_y is not None:
                gt_y = np.where(pre_m, np.nan, gt_y)

        if pspec.get("mask_post_quench"):
            bm, bs = _mask_post_quench_te(t_ms, bm, bs, base_ip_m, base_t_eos)
            cm, cs = _mask_post_quench_te(t_ms, cm, cs, cf_ip_m, cf_t_eos)

        ylim = _robust_ylim(
            t_ms,
            [bm - bs, bm + bs, cm - cs, cm + cs] + ([gt_y] if gt_y is not None else []),
            t_min_stat=-55.0,
            pad_frac=0.14,
            floor_zero=bool(pspec.get("floor_zero", False)),
            fixed=pspec.get("fixed_ylim"),
            clip_spike_pct=pspec.get("clip_spike_pct"),
        )
        axp.set_xlim(t_min, t_max + 5.0)
        axp.set_ylim(*ylim)
        axp.set_title(pspec["title"], loc="left", fontsize=8.9, fontweight="bold", color=INK, pad=5)
        axp.set_ylabel(pspec["ylabel"], fontsize=7.9, labelpad=2)
        axp.tick_params(labelsize=7.6)
        if rr < 2:
            axp.set_xticklabels([])
        else:
            axp.set_xlabel("Time from Open-Loop Start (ms)", fontsize=8.0, labelpad=2)

        line_gt, = axp.plot([], [], color=INK, lw=1.65, zorder=3.5)
        line_base, = axp.plot([], [], color=TEAL, lw=2.1, zorder=4.5)
        line_cf, = axp.plot([], [], color=VERMILION, lw=2.3, zorder=6)
        dot_head, = axp.plot([], [], marker="o", ms=5.2, color=TEAL, mec=WHITE, mew=1.0, ls="none", zorder=8)
        ph_line = axp.axvline(0.0, color=TEAL, lw=1.6, zorder=7)

        badge_txt = axp.text(
            1.0, 1.06, f" {pspec['badge']} ",
            transform=axp.transAxes, ha="right", va="bottom",
            fontsize=7.1, fontweight="bold", color=VERMILION,
            bbox=dict(boxstyle="round,pad=0.16", facecolor=TINT_VERMILION, edgecolor=VERMILION, lw=0.85),
            visible=False, zorder=9,
        )

        # Optional Ohmic floor physics annotation (e.g. NBI cut Te panel, revealed cleanly in Act 3!)
        ohmic_ann = None
        if pspec.get("ohmic_callout"):
            oc = pspec["ohmic_callout"]
            ohmic_ann = axp.annotate(
                oc["text"],
                xy=(oc["t_xy"], oc["y_xy"]),
                xytext=(oc["t_text"], oc["y_text"]),
                ha="center", va="center",
                fontsize=6.7, fontweight="bold", color=VERMILION,
                bbox=dict(boxstyle="round,pad=0.20", facecolor=WHITE, edgecolor=VERMILION, lw=0.8, alpha=0.95),
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", color=VERMILION, lw=1.1, shrinkA=2, shrinkB=2),
                visible=False, zorder=9,
            )

        # Optional EOS timing markers (Real MAST + Baseline + Counterfactual)
        eos_markers: dict[str, Any] = {}
        if pspec["kind"] == "eos":
            tb = float(pspec["t_eos_base"])
            tc = float(pspec["t_eos_cf"])
            t_eos_gt = None
            if gt_rec is not None and "termination" in gt_rec and gt_rec["termination"].get("f_eos") is not None:
                t_eos_gt = (float(gt_rec["termination"]["f_eos"]) - k0) * dt_ms
            vl_b = axp.axvline(tb, color=TEAL, ls="--", lw=1.2, visible=False, zorder=3)
            # Combine label neatly if Real GT & Baseline <EOS> coincide within 10 ms (avoids label collision!)
            if t_eos_gt is not None and abs(t_eos_gt - tb) <= 10.0:
                base_eos_lbl = f"Real {t_eos_gt:.0f} ms\nBase {tb:.0f} ms"
            else:
                base_eos_lbl = f"Base {tb:.0f} ms"
            tx_b = axp.text(
                tb - 6.0, 0.96, base_eos_lbl,
                fontsize=6.2, fontweight="bold", color=INK if t_eos_gt is not None else TEAL,
                ha="right", va="top", linespacing=1.18,
                bbox=dict(boxstyle="round,pad=0.12", facecolor=WHITE, edgecolor="none", alpha=0.86),
                visible=False, zorder=8,
            )
            vl_gt = axp.axvline(t_eos_gt, color=INK, ls=":", lw=1.2, visible=False, zorder=3.2) if t_eos_gt is not None else None
            vl_c = axp.axvline(tc, color=VERMILION, ls="--", lw=1.3, visible=False, zorder=5)
            tx_c = axp.text(
                tc - 6.0, 0.96, f"CF {tc:.0f} ms",
                fontsize=6.4, fontweight="bold", color=VERMILION, ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.12", facecolor=WHITE, edgecolor="none", alpha=0.86),
                visible=False, zorder=8,
            )
            eos_markers = {"tb": tb, "tc": tc, "t_gt": t_eos_gt, "vl_b": vl_b, "vl_gt": vl_gt, "tx_b": tx_b, "vl_c": vl_c, "tx_c": tx_c}

        panel_objs.append({
            "ax": axp,
            "spec": pspec,
            "gt": gt_y,
            "bm": bm,
            "bs": bs,
            "cm": cm,
            "cs": cs,
            "line_gt": line_gt,
            "line_base": line_base,
            "line_cf": line_cf,
            "dot_head": dot_head,
            "ph": ph_line,
            "badge": badge_txt,
            "ohmic_ann": ohmic_ann,
            "eos_markers": eos_markers,
            "fill_artists": [],
        })

    fig.text(
        0.022, 0.014,
        f"{model_name} (951M, 19 raw diagnostics, zero EFIT) · Held-out MAST Shot #{shot_id} · 6-seed mean ± 1σ vs. Real MAST GT · Act 1: baseline rollout → Act 2: move future actuators → Act 3: re-simulate.",
        fontsize=7.6, color=SLATE, style="italic", ha="left", va="bottom",
    )

    # -----------------------------------------------------------------------
    # 4. Build Exact 3-Act Frame Schedule (Frame 0 starts at t = 0 ms with rich context!)
    # -----------------------------------------------------------------------
    schedule: list[dict[str, Any]] = []
    # Act 1: Frame 0 starts at t = 0.0 ms (100 ms context ALREADY drawn!), sweeps 0 -> t_max + hold
    t_act1 = np.linspace(0.0, t_max, act1_sweep_frames)
    for i, tc in enumerate(t_act1):
        schedule.append({"act": 1, "t_head": float(tc), "alpha": 0.0, "prog": (i + 1) / float(act1_sweep_frames + act1_hold_frames)})
    for i in range(act1_hold_frames):
        schedule.append({"act": 1, "t_head": float(t_max), "alpha": 0.0, "prog": (act1_sweep_frames + i + 1) / float(act1_sweep_frames + act1_hold_frames)})

    # Act 2: fade-in -> smooth morph -> lock hold
    n_act2 = act2_in_frames + act2_morph_frames + act2_hold_frames
    for i in range(act2_in_frames):
        u_glow = (i + 1) / float(max(act2_in_frames, 1))
        schedule.append({"act": 2, "t_head": float(t_max), "alpha": 0.0, "glow": u_glow, "prog": (i + 1) / float(n_act2)})
    for i in range(act2_morph_frames):
        u = (i + 1) / float(max(act2_morph_frames, 1))
        schedule.append({"act": 2, "t_head": float(t_max), "alpha": _ease_in_out(u), "glow": 1.0, "prog": (act2_in_frames + i + 1) / float(n_act2)})
    for i in range(act2_hold_frames):
        schedule.append({"act": 2, "t_head": float(t_max), "alpha": 1.0, "glow": 1.0, "rewinding": (i >= act2_hold_frames // 2), "prog": (act2_in_frames + act2_morph_frames + i + 1) / float(n_act2)})

    # Act 3: rewind to t = 0 ms -> sweep 0 -> t_max + final hold
    n_act3 = act3_sweep_frames + act3_hold_frames
    t_act3 = np.linspace(0.0, t_max, act3_sweep_frames)
    for i, tc in enumerate(t_act3):
        schedule.append({"act": 3, "t_head": float(tc), "alpha": 1.0, "prog": (i + 1) / float(n_act3)})
    for i in range(act3_hold_frames):
        schedule.append({"act": 3, "t_head": float(t_max), "alpha": 1.0, "prog": (act3_sweep_frames + i + 1) / float(n_act3)})

    # QA Keyframe indices: Frame 0 (rich thumbnail), Act 1 end, Act 2 mid-morph, Act 3 end
    kf_frame0_idx = 0
    kf_act1_idx = act1_sweep_frames + act1_hold_frames - 2
    kf_act2_idx = act1_sweep_frames + act1_hold_frames + act2_in_frames + int(round(act2_morph_frames * 0.62))
    kf_act3_idx = len(schedule) - 2

    # -----------------------------------------------------------------------
    # 5. Open FFmpeg Pipe & Render All Frames
    # -----------------------------------------------------------------------
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    mp4_path = out_stem.with_suffix(".mp4")
    gif_path = out_stem.with_suffix(".gif")

    w_px = int(round(fig.get_figwidth() * dpi))
    h_px = int(round(fig.get_figheight() * dpi))
    w_px -= (w_px % 2)
    h_px -= (h_px % 2)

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

    def _update_progress_bar(act: int, prog: float) -> None:
        for idx_s, (fl, sx, sw, scol, sbg) in enumerate(prog_fill_patches):
            seg_act = idx_s + 1
            bg = prog_bg_patches[idx_s]
            tx = prog_texts[idx_s]
            if seg_act < act:
                fl.set_width(sw)
                fl.set_facecolor(sbg)
                bg.set_edgecolor(scol)
                bg.set_linewidth(1.1)
                tx.set_color(scol)
            elif seg_act == act:
                fl.set_width(max(0.004, sw * float(np.clip(prog, 0.0, 1.0))))
                fl.set_facecolor(sbg)
                bg.set_edgecolor(scol)
                bg.set_linewidth(1.5)
                tx.set_color(scol)
            else:
                fl.set_width(0.0)
                bg.set_edgecolor(GRID)
                bg.set_linewidth(0.9)
                tx.set_color(SLATE)

    for f_idx, step in enumerate(schedule):
        act = int(step["act"])
        t_head = float(step["t_head"])
        alpha = float(step["alpha"])
        prog = float(step["prog"])

        _update_progress_bar(act, prog)

        # --- Update top-right Act Pill, Legend & Actuator Card chrome ---
        if act == 1:
            act_pill.set_text("  ACT 1 / 3 · BASELINE VS. REAL MAST  ")
            act_pill.set_color(TEAL)
            act_pill.get_bbox_patch().set_facecolor(TINT_TEAL)
            act_pill.get_bbox_patch().set_edgecolor(TEAL)
            if leg_h_gt is not None:
                leg_obj.get_texts()[0].set_text("Real MAST (GT)")
                leg_h_gt.set_alpha(0.95)
                leg_obj.get_texts()[1].set_text("Baseline Sim (±1σ)")
            else:
                leg_obj.get_texts()[0].set_text("Baseline Sim (±1σ)")
            leg_h_base.set_linestyle("-")
            leg_h_base.set_alpha(1.0)
            act_card_patch.set_facecolor(WHITE)
            act_card_patch.set_edgecolor(TEAL)
            act_card_patch.set_linewidth(1.3)
            act_card_header.set_color(TEAL)
            act_interv_pill.set_text("  Baseline Schedule  ")
            act_interv_pill.set_color(TEAL)
            act_interv_pill.get_bbox_patch().set_facecolor(TINT_TEAL)
            act_interv_pill.get_bbox_patch().set_edgecolor(TEAL)
        elif act == 2:
            glow = float(step.get("glow", 1.0))
            act_pill.set_text("  ACT 2 / 3 · ACTUATOR INTERVENTION  ")
            act_pill.set_color(VERMILION)
            act_pill.get_bbox_patch().set_facecolor(TINT_VERMILION)
            act_pill.get_bbox_patch().set_edgecolor(VERMILION)
            if leg_h_gt is not None:
                leg_obj.get_texts()[0].set_text("Real MAST (ghost)")
                leg_h_gt.set_alpha(0.35)
                leg_obj.get_texts()[1].set_text("Baseline (ghost)")
            else:
                leg_obj.get_texts()[0].set_text("Baseline (ghost)")
            leg_h_base.set_linestyle("--")
            leg_h_base.set_alpha(0.45)
            act_card_patch.set_facecolor(TINT_VERMILION if glow > 0.35 else WHITE)
            act_card_patch.set_edgecolor(VERMILION)
            act_card_patch.set_linewidth(1.5 + 1.8 * glow)
            act_card_header.set_color(VERMILION)
            pill_lbl = f"  {spec['intervention_pill']}  "
            if step.get("rewinding"):
                pill_lbl = "  Actuator Moved · Re-simulating...  "
            act_interv_pill.set_text(pill_lbl)
            act_interv_pill.set_color(WHITE)
            act_interv_pill.get_bbox_patch().set_facecolor(VERMILION)
            act_interv_pill.get_bbox_patch().set_edgecolor(VERMILION)
        else:
            act_pill.set_text("  ACT 3 / 3 · COUNTERFACTUAL RE-SIMULATION  ")
            act_pill.set_color(WHITE)
            act_pill.get_bbox_patch().set_facecolor(VERMILION)
            act_pill.get_bbox_patch().set_edgecolor(VERMILION)
            if leg_h_gt is not None:
                leg_obj.get_texts()[0].set_text("Real MAST (ghost)")
                leg_h_gt.set_alpha(0.35)
                leg_obj.get_texts()[1].set_text("Baseline (ghost)")
            else:
                leg_obj.get_texts()[0].set_text("Baseline (ghost)")
            leg_h_base.set_linestyle("--")
            leg_h_base.set_alpha(0.45)
            act_card_patch.set_facecolor(WHITE)
            act_card_patch.set_edgecolor(VERMILION)
            act_card_patch.set_linewidth(1.4)
            act_card_header.set_color(VERMILION)
            act_interv_pill.set_text(f"  {spec['intervention_pill']}  ")
            act_interv_pill.set_color(VERMILION)
            act_interv_pill.get_bbox_patch().set_facecolor(TINT_VERMILION)
            act_interv_pill.get_bbox_patch().set_edgecolor(VERMILION)

        # --- Update External Actuator Panel(s) ---
        for ao in act_objs:
            _clear(ao["dyn_artists"])
            axa = ao["ax"]
            aspec = ao["spec"]
            yb = ao["yb"]
            yc = ao["yc"]

            if act == 1:
                ao["line_ghost"].set_alpha(0.0)
                ts, ys = _slice_up_to(t_ms, yb, t_head)
                ao["line_active"].set_data(ts, ys)
                ao["line_active"].set_color(TEAL)
                ao["line_active"].set_linewidth(2.3)
                if ts.size > 0:
                    ao["dot_head"].set_data([ts[-1]], [ys[-1]])
                    ao["dot_head"].set_color(TEAL)
                    ao["dyn_artists"].append(
                        axa.fill_between(ts, aspec["ylim"][0], ys, color=TINT_TEAL, alpha=0.55, zorder=2)
                    )
                ao["ph"].set_xdata([t_head, t_head])
                ao["ph"].set_color(TEAL)
                ao["ph"].set_alpha(0.90)
            elif act == 2:
                ao["line_ghost"].set_alpha(0.45)
                ao["ph"].set_alpha(0.0)
                ao["dot_head"].set_data([], [])
                if aspec.get("morph") == "time_shift":
                    ym = _morph_time_shifted_actuator(
                        t_ms, yb, yc, alpha,
                        shift_ms=float(aspec["shift_ms"]),
                        t_edit_start=float(aspec["t_edit_start"]),
                    )
                else:
                    ym = (1.0 - alpha) * yb + alpha * yc
                ao["line_active"].set_data(t_ms, ym)
                ao["line_active"].set_color(VERMILION)
                ao["line_active"].set_linewidth(2.7)
                ao["dyn_artists"].append(
                    axa.fill_between(t_ms, yb, ym, color=VERMILION, alpha=0.16, zorder=2)
                )
                if alpha > 0.04:
                    amode = aspec.get("arrow_mode", "vertical")
                    if amode == "horizontal_shift":
                        ay = float(aspec["arrow_y"])
                        t0_a = float(aspec["arrow_t_base"])
                        t1_a = t0_a + alpha * (float(aspec["arrow_t_cf"]) - t0_a)
                        arr = axa.annotate(
                            "", xy=(t1_a, ay), xytext=(t0_a, ay),
                            arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.38", color=VERMILION, lw=2.3),
                            zorder=8,
                        )
                        ao["dyn_artists"].append(arr)
                        if alpha > 0.25:
                            tx = axa.text(
                                0.5 * (t0_a + t1_a), ay + 320.0, aspec["arrow_text"],
                                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=VERMILION,
                                bbox=dict(boxstyle="round,pad=0.15", facecolor=WHITE, edgecolor=VERMILION, lw=0.8),
                                zorder=9,
                            )
                            ao["dyn_artists"].append(tx)
                    else:
                        for i_at, t_arr in enumerate(aspec.get("arrow_times", [])):
                            y0_a = _interp_series(t_ms, yb, t_arr)
                            y1_a = _interp_series(t_ms, ym, t_arr)
                            if math.isfinite(y0_a) and math.isfinite(y1_a) and abs(y1_a - y0_a) > 0.05 * (aspec["ylim"][1] - aspec["ylim"][0]):
                                arr = axa.annotate(
                                    "", xy=(t_arr, y1_a), xytext=(t_arr, y0_a),
                                    arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color=VERMILION, lw=2.2),
                                    zorder=8,
                                )
                                dot_a, = axa.plot([t_arr], [y1_a], marker="o", ms=5.8, color=VERMILION, mec=WHITE, mew=1.0, zorder=9)
                                ao["dyn_artists"].extend([arr, dot_a])
                                if i_at == len(aspec["arrow_times"]) - 1 and alpha > 0.30:
                                    tx = axa.text(
                                        t_arr + 12.0, 0.5 * (y0_a + y1_a), aspec["arrow_text"],
                                        ha="left", va="center", fontsize=7.5, fontweight="bold", color=VERMILION,
                                        bbox=dict(boxstyle="round,pad=0.15", facecolor=WHITE, edgecolor=VERMILION, lw=0.8),
                                        zorder=9,
                                    )
                                    ao["dyn_artists"].append(tx)
            else:
                ao["line_ghost"].set_alpha(0.38)
                ao["line_active"].set_data(t_ms, yc)
                ao["line_active"].set_color(VERMILION)
                ao["line_active"].set_linewidth(2.4)
                ao["dyn_artists"].append(
                    axa.fill_between(t_ms, yb, yc, color=VERMILION, alpha=0.11, zorder=2)
                )
                yq = _interp_series(t_ms, yc, t_head)
                if math.isfinite(yq):
                    ao["dot_head"].set_data([t_head], [yq])
                    ao["dot_head"].set_color(VERMILION)
                ao["ph"].set_xdata([t_head, t_head])
                ao["ph"].set_color(VERMILION)
                ao["ph"].set_alpha(0.92)

        # --- Update 3-Column 2D Plasma Snapshots Panel ---
        if act == 1:
            reached = [i for i, lead in enumerate(snap_leads) if t_head >= lead - 1e-3]
            if reached:
                si = reached[-1]
                if has_gt_snaps:
                    snap_imgs["cam_gt"].set_data(cam_gt_disp[si])
                    snap_imgs["rbb_gt"].set_data(rbb_gt[si])
                    snap_placeholders["cam_gt"].set_visible(False)
                    snap_placeholders["rbb_gt"].set_visible(False)
                snap_imgs["cam_base"].set_data(cam_base_disp[si])
                snap_imgs["rbb_base"].set_data(rbb_base[si])
                snap_placeholders["cam_base"].set_visible(False)
                snap_placeholders["rbb_base"].set_visible(False)
                pulse = abs(t_head - snap_leads[si]) < 24.0
                if has_gt_snaps:
                    for sk in ("cam_gt", "rbb_gt"):
                        for sp in snap_axes[sk].spines.values():
                            sp.set_edgecolor(INK)
                            sp.set_linewidth(1.8 if pulse else 1.2)
                for sk in ("cam_base", "rbb_base"):
                    for sp in snap_axes[sk].spines.values():
                        sp.set_edgecolor(TEAL)
                        sp.set_linewidth(2.1 if pulse else 1.3)
                snap_time_pill.set_text(f"  Snapshot: t = +{snap_leads[si]:.0f} ms  ")
                snap_time_pill.set_color(TEAL)
                snap_time_pill.get_bbox_patch().set_facecolor(TINT_TEAL)
                snap_time_pill.get_bbox_patch().set_edgecolor(TEAL)
            else:
                if has_gt_snaps:
                    snap_imgs["cam_gt"].set_data(blank_cam)
                    snap_imgs["rbb_gt"].set_data(blank_rbb)
                    snap_placeholders["cam_gt"].set_visible(True)
                    snap_placeholders["rbb_gt"].set_visible(True)
                    snap_placeholders["cam_gt"].set_text("Next:\n+125 ms")
                    snap_placeholders["rbb_gt"].set_text("Next:\n+125 ms")
                snap_imgs["cam_base"].set_data(blank_cam)
                snap_imgs["rbb_base"].set_data(blank_rbb)
                snap_placeholders["cam_base"].set_visible(True)
                snap_placeholders["rbb_base"].set_visible(True)
                snap_placeholders["cam_base"].set_text("Next:\n+125 ms")
                snap_placeholders["rbb_base"].set_text("Next:\n+125 ms")
                snap_time_pill.set_text(f"  Open-loop: t = {t_head:+.0f} ms  ")
                snap_time_pill.set_color(SLATE)
                snap_time_pill.get_bbox_patch().set_facecolor(TINT_SLATE)
                snap_time_pill.get_bbox_patch().set_edgecolor(LIGHT_SLATE)

            snap_imgs["cam_cf"].set_data(blank_cam)
            snap_imgs["rbb_cf"].set_data(blank_rbb)
            snap_placeholders["cam_cf"].set_visible(True)
            snap_placeholders["rbb_cf"].set_visible(True)
            snap_placeholders["cam_cf"].set_text("Pending\nAct 2...")
            snap_placeholders["rbb_cf"].set_text("Pending\nAct 2...")
            snap_badges["cam_cf"].set_visible(False)
            snap_badges["rbb_cf"].set_visible(False)
            for sk in ("cam_cf", "rbb_cf"):
                for sp in snap_axes[sk].spines.values():
                    sp.set_edgecolor(LIGHT_SLATE)
                    sp.set_linewidth(1.0)

        elif act == 2:
            si = len(snap_leads) - 1
            if has_gt_snaps:
                snap_imgs["cam_gt"].set_data(cam_gt_disp[si])
                snap_imgs["rbb_gt"].set_data(rbb_gt[si])
                snap_placeholders["cam_gt"].set_visible(False)
                snap_placeholders["rbb_gt"].set_visible(False)
            snap_imgs["cam_base"].set_data(cam_base_disp[si])
            snap_imgs["rbb_base"].set_data(rbb_base[si])
            snap_placeholders["cam_base"].set_visible(False)
            snap_placeholders["rbb_base"].set_visible(False)
            snap_imgs["cam_cf"].set_data(blank_cam)
            snap_imgs["rbb_cf"].set_data(blank_rbb)
            snap_placeholders["cam_cf"].set_visible(True)
            snap_placeholders["rbb_cf"].set_visible(True)
            snap_placeholders["cam_cf"].set_text("Moving\nactuator...")
            snap_placeholders["rbb_cf"].set_text("Moving\nactuator...")
            snap_badges["cam_cf"].set_visible(False)
            snap_badges["rbb_cf"].set_visible(False)
            snap_time_pill.set_text(f"  Paused @ +{snap_leads[si]:.0f} ms  ")
            snap_time_pill.set_color(SLATE)
            snap_time_pill.get_bbox_patch().set_facecolor(TINT_SLATE)
            snap_time_pill.get_bbox_patch().set_edgecolor(LIGHT_SLATE)

        else:
            reached = [i for i, lead in enumerate(snap_leads) if t_head >= lead - 1e-3]
            if reached:
                si = reached[-1]
                if has_gt_snaps:
                    snap_imgs["cam_gt"].set_data(cam_gt_disp[si])
                    snap_imgs["rbb_gt"].set_data(rbb_gt[si])
                    snap_placeholders["cam_gt"].set_visible(False)
                    snap_placeholders["rbb_gt"].set_visible(False)
                snap_imgs["cam_base"].set_data(cam_base_disp[si])
                snap_imgs["rbb_base"].set_data(rbb_base[si])
                snap_imgs["cam_cf"].set_data(cam_cf_disp[si])
                snap_imgs["rbb_cf"].set_data(rbb_cf[si])
                for sk in ("cam_base", "rbb_base", "cam_cf", "rbb_cf"):
                    snap_placeholders[sk].set_visible(False)

                cr = cam_ratios[si]
                rr_val = rbb_ratios[si]
                snap_badges["cam_cf"].set_text("0.08× Off!" if cr < 0.15 else (f"{cr:.2f}×" if abs(cr - 1.0) > 0.04 else "1.00×"))
                snap_badges["cam_cf"].get_bbox_patch().set_facecolor(VERMILION if abs(cr - 1.0) > 0.04 else SLATE)
                snap_badges["cam_cf"].set_visible(True)

                snap_badges["rbb_cf"].set_text(f"{rr_val:.2f}× Off!" if rr_val < 0.25 else (f"{rr_val:.2f}×" if abs(rr_val - 1.0) > 0.04 else "1.00×"))
                snap_badges["rbb_cf"].get_bbox_patch().set_facecolor(VERMILION if abs(rr_val - 1.0) > 0.04 else SLATE)
                snap_badges["rbb_cf"].set_visible(True)

                pulse = abs(t_head - snap_leads[si]) < 24.0
                if has_gt_snaps:
                    for sk in ("cam_gt", "rbb_gt"):
                        for sp in snap_axes[sk].spines.values():
                            sp.set_edgecolor(INK)
                            sp.set_linewidth(1.2)
                for sk in ("cam_base", "rbb_base"):
                    for sp in snap_axes[sk].spines.values():
                        sp.set_edgecolor(TEAL)
                        sp.set_linewidth(1.3)
                for sk in ("cam_cf", "rbb_cf"):
                    for sp in snap_axes[sk].spines.values():
                        sp.set_edgecolor(VERMILION)
                        sp.set_linewidth(2.3 if pulse else 1.7)
                snap_time_pill.set_text(f"  Compare: t = +{snap_leads[si]:.0f} ms  ")
                snap_time_pill.set_color(VERMILION)
                snap_time_pill.get_bbox_patch().set_facecolor(TINT_VERMILION)
                snap_time_pill.get_bbox_patch().set_edgecolor(VERMILION)
            else:
                if has_gt_snaps:
                    snap_imgs["cam_gt"].set_data(cam_gt_disp[0])
                    snap_imgs["rbb_gt"].set_data(rbb_gt[0])
                    snap_placeholders["cam_gt"].set_visible(False)
                    snap_placeholders["rbb_gt"].set_visible(False)
                snap_imgs["cam_base"].set_data(cam_base_disp[0])
                snap_imgs["rbb_base"].set_data(rbb_base[0])
                snap_imgs["cam_cf"].set_data(blank_cam)
                snap_imgs["rbb_cf"].set_data(blank_rbb)
                snap_placeholders["cam_base"].set_visible(False)
                snap_placeholders["rbb_base"].set_visible(False)
                snap_placeholders["cam_cf"].set_visible(True)
                snap_placeholders["rbb_cf"].set_visible(True)
                snap_placeholders["cam_cf"].set_text(f"Re-sim:\n{t_head:+.0f} ms")
                snap_placeholders["rbb_cf"].set_text(f"Re-sim:\n{t_head:+.0f} ms")
                snap_badges["cam_cf"].set_visible(False)
                snap_badges["rbb_cf"].set_visible(False)
                snap_time_pill.set_text(f"  Re-sim: t = {t_head:+.0f} ms  ")
                snap_time_pill.set_color(VERMILION)
                snap_time_pill.get_bbox_patch().set_facecolor(TINT_VERMILION)
                snap_time_pill.get_bbox_patch().set_edgecolor(VERMILION)

        # --- Update 6 Synchronized Plasma Response Panels ---
        for po in panel_objs:
            _clear(po["fill_artists"])
            axp = po["ax"]
            gt_y = po["gt"]
            bm, bs, cm, cs = po["bm"], po["bs"], po["cm"], po["cs"]
            em = po["eos_markers"]
            ohmic_ann = po["ohmic_ann"]

            if act == 1:
                # Real MAST GT drawn live up to t_head in crisp charcoal
                if gt_y is not None:
                    ts_g, yg = _slice_up_to(t_ms, gt_y, t_head)
                    po["line_gt"].set_data(ts_g, yg)
                    po["line_gt"].set_color(INK)
                    po["line_gt"].set_linestyle("-")
                    po["line_gt"].set_linewidth(1.65)
                    po["line_gt"].set_alpha(0.88)
                # Baseline Sim drawn live up to t_head in bold teal (+/- 1 sigma)
                ts, yb = _slice_up_to(t_ms, bm, t_head)
                _, sb = _slice_up_to(t_ms, bs, t_head)
                po["line_base"].set_data(ts, yb)
                po["line_base"].set_color(TEAL)
                po["line_base"].set_linestyle("-")
                po["line_base"].set_linewidth(2.1)
                po["line_base"].set_alpha(1.0)
                po["line_cf"].set_data([], [])
                if ts.size > 1:
                    valid = np.isfinite(yb) & np.isfinite(sb)
                    if np.any(valid):
                        po["fill_artists"].append(
                            axp.fill_between(ts, yb - sb, yb + sb, where=valid, color=TEAL, alpha=0.14, lw=0, zorder=2)
                        )
                yq = _interp_series(t_ms, bm, t_head)
                if math.isfinite(yq):
                    po["dot_head"].set_data([t_head], [yq])
                    po["dot_head"].set_color(TEAL)
                else:
                    po["dot_head"].set_data([], [])
                po["ph"].set_xdata([t_head, t_head])
                po["ph"].set_color(TEAL)
                po["ph"].set_alpha(0.88)
                po["badge"].set_visible(False)
                if ohmic_ann is not None:
                    ohmic_ann.set_visible(False)
                if em:
                    show_b = t_head >= em["tb"] - 5.0
                    em["vl_b"].set_visible(show_b)
                    em["vl_b"].set_alpha(0.75)
                    if em["vl_gt"] is not None:
                        em["vl_gt"].set_visible(t_head >= em["t_gt"] - 5.0)
                        em["vl_gt"].set_alpha(0.75)
                    em["tx_b"].set_visible(show_b)
                    em["tx_b"].set_alpha(0.95)
                    em["vl_c"].set_visible(False)
                    em["tx_c"].set_visible(False)

            elif act == 2:
                glow = float(step.get("glow", 1.0))
                ghost_alpha = 1.0 - 0.65 * glow
                if gt_y is not None:
                    po["line_gt"].set_data(t_ms, gt_y)
                    po["line_gt"].set_color(INK)
                    po["line_gt"].set_linestyle(":" if glow > 0.4 else "-")
                    po["line_gt"].set_linewidth(1.25)
                    po["line_gt"].set_alpha(max(0.24, 0.88 - 0.62 * glow))
                po["line_base"].set_data(t_ms, bm)
                po["line_base"].set_color(TEAL)
                po["line_base"].set_linestyle("--" if glow > 0.4 else "-")
                po["line_base"].set_linewidth(1.5)
                po["line_base"].set_alpha(ghost_alpha)
                po["line_cf"].set_data([], [])
                valid = np.isfinite(bm) & np.isfinite(bs)
                if np.any(valid):
                    po["fill_artists"].append(
                        axp.fill_between(t_ms, bm - bs, bm + bs, where=valid, color=TEAL, alpha=0.05, lw=0, zorder=2)
                    )
                po["dot_head"].set_data([], [])
                po["ph"].set_alpha(0.0)
                po["badge"].set_visible(False)
                if ohmic_ann is not None:
                    ohmic_ann.set_visible(False)
                if em:
                    em["vl_b"].set_visible(True)
                    em["vl_b"].set_alpha(0.32)
                    if em["vl_gt"] is not None:
                        em["vl_gt"].set_visible(True)
                        em["vl_gt"].set_alpha(0.28)
                    em["tx_b"].set_visible(True)
                    em["tx_b"].set_alpha(0.45)
                    em["vl_c"].set_visible(False)
                    em["tx_c"].set_visible(False)

            else:
                # Act 3: Real MAST (faint charcoal ghost) + Baseline (dashed teal ghost) + live bold Vermilion CF!
                if gt_y is not None:
                    po["line_gt"].set_data(t_ms, gt_y)
                    po["line_gt"].set_color(INK)
                    po["line_gt"].set_linestyle(":")
                    po["line_gt"].set_linewidth(1.25)
                    po["line_gt"].set_alpha(0.30)
                po["line_base"].set_data(t_ms, bm)
                po["line_base"].set_color(TEAL)
                po["line_base"].set_linestyle("--")
                po["line_base"].set_linewidth(1.5)
                po["line_base"].set_alpha(0.38)
                # Keep shared 100 ms conditioning history (t <= 0) solid & clear
                ts_cond, yb_cond = _slice_up_to(t_ms, bm, 0.0)
                if ts_cond.size > 1:
                    l_cond, = axp.plot(ts_cond, yb_cond, color=INK, lw=1.8, alpha=0.82, zorder=4.5)
                    po["fill_artists"].append(l_cond)

                ts_c, yc_s = _slice_range(t_ms, cm, 0.0, t_head)
                _, sc_s = _slice_range(t_ms, cs, 0.0, t_head)
                _, yb_s = _slice_range(t_ms, bm, 0.0, t_head)
                po["line_cf"].set_data(ts_c, yc_s)
                po["line_cf"].set_color(VERMILION)
                po["line_cf"].set_linewidth(2.35)

                if ts_c.size > 1:
                    vc = np.isfinite(yc_s) & np.isfinite(sc_s)
                    if np.any(vc):
                        po["fill_artists"].append(
                            axp.fill_between(ts_c, yc_s - sc_s, yc_s + sc_s, where=vc, color=VERMILION, alpha=0.16, lw=0, zorder=3)
                        )
                    vd = np.isfinite(yc_s) & np.isfinite(yb_s)
                    if np.any(vd):
                        po["fill_artists"].append(
                            axp.fill_between(ts_c, yb_s, yc_s, where=vd, color=VERMILION, alpha=0.09, lw=0, zorder=2.5)
                        )

                yq = _interp_series(t_ms, cm, t_head)
                if math.isfinite(yq):
                    po["dot_head"].set_data([t_head], [yq])
                    po["dot_head"].set_color(VERMILION)
                else:
                    po["dot_head"].set_data([], [])
                po["ph"].set_xdata([t_head, t_head])
                po["ph"].set_color(VERMILION)
                po["ph"].set_alpha(0.90)

                t_rev = float(spec["t_badge_reveal_ms"])
                b_alpha = float(np.clip((t_head - t_rev) / 45.0, 0.0, 1.0))
                if b_alpha > 0.02:
                    po["badge"].set_visible(True)
                    po["badge"].set_alpha(b_alpha)
                    po["badge"].get_bbox_patch().set_alpha(b_alpha)
                else:
                    po["badge"].set_visible(False)

                if ohmic_ann is not None:
                    o_alpha = float(np.clip((t_head - (t_rev + 20.0)) / 45.0, 0.0, 1.0))
                    if o_alpha > 0.02:
                        ohmic_ann.set_visible(True)
                        ohmic_ann.set_alpha(o_alpha)
                        ohmic_ann.get_bbox_patch().set_alpha(0.95 * o_alpha)
                    else:
                        ohmic_ann.set_visible(False)

                if em:
                    em["vl_b"].set_visible(True)
                    em["vl_b"].set_alpha(0.38)
                    if em["vl_gt"] is not None:
                        em["vl_gt"].set_visible(True)
                        em["vl_gt"].set_alpha(0.32)
                    em["tx_b"].set_visible(True)
                    em["tx_b"].set_alpha(0.62)
                    show_c = t_head >= em["tc"] - 5.0
                    em["vl_c"].set_visible(show_c)
                    em["vl_c"].set_alpha(0.85)
                    em["tx_c"].set_visible(show_c)
                    em["tx_c"].set_alpha(0.96)

        # --- Rasterize frame & stream to FFmpeg + GIF buffer ---
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        rgb = rgba[:h_px, :w_px, :3].copy()

        if ff_proc is not None and ff_proc.stdin is not None:
            ff_proc.stdin.write(rgb.tobytes())

        if keyframe_dir is not None:
            keyframe_dir.mkdir(parents=True, exist_ok=True)
            if f_idx == kf_frame0_idx:
                p0 = keyframe_dir / f"{out_stem.name}_frame0.png"
                Image.fromarray(rgb).save(p0)
                print(f"[saved] QA keyframe Frame 0 -> {p0} (frame={f_idx}, t={t_head:+.0f} ms)")
            elif f_idx == kf_act1_idx:
                p1 = keyframe_dir / f"{out_stem.name}_act1.png"
                Image.fromarray(rgb).save(p1)
                print(f"[saved] QA keyframe Act 1 -> {p1} (frame={f_idx}, t={t_head:+.0f} ms)")
            elif f_idx == kf_act2_idx:
                p2 = keyframe_dir / f"{out_stem.name}_act2.png"
                Image.fromarray(rgb).save(p2)
                print(f"[saved] QA keyframe Act 2 -> {p2} (frame={f_idx}, alpha={alpha:.2f})")
            elif f_idx == kf_act3_idx:
                p3 = keyframe_dir / f"{out_stem.name}_act3.png"
                Image.fromarray(rgb).save(p3)
                print(f"[saved] QA keyframe Act 3 -> {p3} (frame={f_idx}, t={t_head:+.0f} ms)")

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
        print(f"[saved] {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB, {len(schedule)} frames @ {fps} fps = {len(schedule)/fps:.1f}s)")
    else:
        print("[WARN] ffmpeg not found; skipped MP4 encoding (GIF still saved).")

    if gif_frames:
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=int(round(1000.0 / fps)),
            loop=0,
            optimize=True,
        )
        out_paths["gif"] = gif_path
        print(f"[saved] {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB, {len(gif_frames)} frames @ {fps} fps)")

    print(f"[DONE] Shot #{shot_id} ({arm}) rendered {len(schedule)} frames in {time.time() - t_rend:.2f}s.")
    return out_paths


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Render 16:9 3-Act Counterfactual Simulation Video (MP4 + GIF).")
    p.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Path to counterfactual_traces.pt")
    p.add_argument("--gt_ref", type=Path, default=DEFAULT_GT_REF, help="Path to counterfactual_gt_reference_5shots.pt")
    p.add_argument("--shot", type=int, required=True, help="Held-out MAST shot ID (e.g. 27490 or 28241)")
    p.add_argument("--arm", type=str, required=True, help="Counterfactual arm (e.g. nbi_cut, early_ramp_down)")
    p.add_argument("--model_name", type=str, default="IGNITE-MAST-v1", help="Official public model name")
    p.add_argument("--fps", type=int, default=15, help="Playback FPS (default 15)")
    p.add_argument("--gif_width", type=int, default=960, help="GIF pixel width for Google Slides (default 960)")
    p.add_argument("--out_stem", type=Path, required=True, help="Output file stem (writes <stem>.mp4 and <stem>.gif)")
    p.add_argument("--keyframe_dir", type=Path, default=None, help="Optional directory to save Frame 0 & Act 1/2/3 QA keyframes")
    args = p.parse_args()

    render_counterfactual_movie(
        args.bundle,
        shot_id=int(args.shot),
        arm=str(args.arm),
        out_stem=args.out_stem,
        gt_ref_path=args.gt_ref,
        model_name=str(args.model_name),
        fps=int(args.fps),
        gif_width=int(args.gif_width),
        keyframe_dir=args.keyframe_dir,
    )


if __name__ == "__main__":
    main()
