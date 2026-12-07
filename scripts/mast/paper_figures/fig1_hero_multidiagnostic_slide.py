#!/usr/bin/env python3
"""Figure 1 — Widescreen 16:9 Showstopper: IGNITE-MAST-v1 Multi-Diagnostic Open-Loop Forecast.

Primary input: clean per-shot `.npz` cache from `screen_and_render_hero_shots.py`
(`--npz <dir>/rollout_cache/shot_<id>.npz`, optionally `--metrics_json <dir>/screening_leaderboard.json`),
which stores properly axis-aligned physical time-series:
  Plasma Current Ip (kA), Thomson Core Te (eV), Thomson Core ne (10^19 m^-3),
  Core SXR Upper/Lower (V), Bolometer P_rad (MW), PF Passive Currents RMS (kA),
  Divertor D-alpha (10 kHz + 5 ms), HXR (V), Divertor IR (MW), Flux Loop (Wb),
  500 kHz Mirnov OMV & CC spectrograms, Visible & 60 kHz RBB video, and P(EOS).

Also maintains backward compatibility with legacy `--bundle <path.pt> --shot <id>`.
Strictly CPU-only (zero GPU allocation).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

from style import (
    DEFAULT_OUT_DIR,
    DARK_SLATE,
    GRID,
    INK,
    LIGHT_SLATE,
    MUTED,
    NAVY,
    SLATE,
    TEAL,
    TINT_COND,
    TINT_NAVY,
    TINT_TEAL,
    VERMILION,
    WHITE,
    add_footnote,
    add_header,
    apply_style,
    save_figure,
    style_axes,
)

MODEL_NAME = "IGNITE-MAST-v1"


# ---------------------------------------------------------------------------
# Metric & Axis Utilities (Matching screen_and_render_hero_shots.py Exactly)
# ---------------------------------------------------------------------------


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).ravel()
    bb = np.asarray(b, dtype=np.float64).ravel()
    n = min(aa.size, bb.size)
    if n < 4:
        return float("nan")
    aa, bb = aa[:n], bb[:n]
    m = np.isfinite(aa) & np.isfinite(bb)
    if int(m.sum()) < 4:
        return float("nan")
    aa, bb = aa[m], bb[m]
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    den = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
    return float(np.sum(aa * bb) / den) if den > 1e-12 else 0.0


def _nrmse(pred: np.ndarray, gt: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64).ravel()
    g = np.asarray(gt, dtype=np.float64).ravel()
    n = min(p.size, g.size)
    if n < 4:
        return float("nan")
    p, g = p[:n], g[:n]
    m = np.isfinite(p) & np.isfinite(g)
    if int(m.sum()) < 4:
        return float("nan")
    p, g = p[m], g[m]
    std = float(np.std(g))
    if std <= 1e-12:
        return float("nan")
    return float(np.sqrt(np.mean((p - g) ** 2)) / std)


def _psnr_db(pred: np.ndarray, gt: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(g)
    if not m.any():
        return float("nan")
    mse = float(np.mean((p[m] - g[m]) ** 2))
    return float(10.0 * math.log10(1.0 / max(mse, 1e-10)))


def _predict_eos_frame(p_eos: np.ndarray, k0: int, tau: float = 0.50, hysteresis: int = 2) -> int:
    run = 0
    for f in range(int(k0), len(p_eos)):
        if math.isfinite(float(p_eos[f])) and float(p_eos[f]) >= tau:
            run += 1
            if run >= hysteresis:
                return f - hysteresis + 1
        else:
            run = 0
    return -1


def _sensible_ylim(
    gt: np.ndarray,
    pr: np.ndarray,
    k0: int,
    f_eval_end: int,
    *,
    zero_floor: bool = False,
    skip_seed: bool = False,
) -> tuple[float, float]:
    i0 = k0 if skip_seed else 0
    i1 = min(len(gt), f_eval_end)
    g_sub = gt[i0:i1]
    p_sub = pr[max(k0, i0):i1]
    vals = np.concatenate([g_sub[np.isfinite(g_sub)], p_sub[np.isfinite(p_sub)]])
    if vals.size < 2:
        return (0.0, 1.0)
    lo = float(np.percentile(vals, 0.5))
    hi = float(np.percentile(vals, 99.5))
    lo = min(lo, float(np.nanmin(g_sub)))
    hi = max(hi, float(np.nanmax(g_sub)))
    span = max(hi - lo, abs(hi) * 0.1, 1e-4)
    y_lo = 0.0 if (zero_floor and lo >= -0.08 * span) else lo - 0.12 * span
    y_hi = hi + 0.18 * span
    return (y_lo, y_hi)


def _select_filmstrip_indices(
    n_frames: int,
    k0: int,
    f_eos_true: int,
    bolo_gt: np.ndarray | None,
    eos: np.ndarray | None,
) -> list[tuple[int, str]]:
    """Select 5 physically meaningful open-loop frame indices spanning live plasma -> event/quench."""
    t_rel = (np.arange(n_frames) - k0) * 5.0
    live_end = min(n_frames - 1, f_eos_true - 2) if (f_eos_true > k0 + 14) else (n_frames - 1)
    has_disruption_peak = False
    peak_idx = -1
    if bolo_gt is not None and np.isfinite(bolo_gt[k0:]).sum() >= 6:
        b_post = bolo_gt[k0:]
        b_med = float(np.nanmedian(b_post))
        b_max = float(np.nanmax(b_post))
        if b_max > max(2.2 * max(b_med, 0.2), 1.5):
            peak_idx = int(k0 + np.nanargmax(b_post))
            has_disruption_peak = True

    eos_frame = _predict_eos_frame(eos, k0) if eos is not None else -1
    has_quench = (f_eos_true > k0 + 10 and f_eos_true < n_frames - 1) or (eos_frame > k0 + 10)
    quench_idx = f_eos_true if (f_eos_true > k0 + 10 and f_eos_true < n_frames) else (
        min(n_frames - 1, eos_frame + 1) if eos_frame > k0 + 10 else n_frames - 2
    )

    picks: list[tuple[int, str]] = []
    if has_disruption_peak and has_quench and peak_idx > k0 + 20:
        early = np.linspace(k0 + 8, max(k0 + 16, peak_idx - 16), 3).round().astype(int).tolist()
        for fi in early:
            picks.append((int(fi), f"+{int(round(t_rel[fi]))} ms"))
        picks.append((peak_idx, f"+{int(round(t_rel[peak_idx]))} ms (Peak)"))
        q_i = min(n_frames - 1, max(peak_idx + 2, quench_idx))
        picks.append((q_i, f"+{int(round(t_rel[q_i]))} ms (Quench)"))
    elif has_quench and live_end > k0 + 16:
        early = np.linspace(k0 + 6, live_end, 4).round().astype(int).tolist()
        for fi in early:
            picks.append((int(fi), f"+{int(round(t_rel[fi]))} ms"))
        q_i = min(n_frames - 1, max(early[-1] + 2, quench_idx))
        picks.append((q_i, f"+{int(round(t_rel[q_i]))} ms (EOS)"))
    else:
        idxs = np.linspace(k0 + 6, max(k0 + 10, live_end), 5).round().astype(int).tolist()
        for fi in idxs:
            picks.append((int(fi), f"+{int(round(t_rel[fi]))} ms"))
    return picks[:5]


# ---------------------------------------------------------------------------
# Unified Data Loaders: Primary (.npz cache) & Legacy (.pt bundle)
# ---------------------------------------------------------------------------


def _load_from_npz(npz_path: Path, shot_id: int | None, metrics_json: Path | None) -> dict[str, Any]:
    """Load clean physical rollouts from `screen_and_render_hero_shots.py` rollout_cache/shot_<id>.npz."""
    arrs = dict(np.load(npz_path, allow_pickle=False))
    if shot_id is None:
        m = re.search(r"shot_(\d+)", npz_path.stem)
        shot_id = int(m.group(1)) if m else 0

    # Optional leaderboard record lookup
    rec: dict[str, Any] = {}
    if metrics_json is None:
        # Auto-discover sibling screening_leaderboard.json if present
        cand = npz_path.parent.parent / "screening_leaderboard.json"
        if cand.is_file():
            metrics_json = cand
    if metrics_json and Path(metrics_json).is_file():
        lb = json.loads(Path(metrics_json).read_text(encoding="utf-8"))
        entries = lb.get("records") if isinstance(lb, dict) else (lb if isinstance(lb, list) else [])
        for r in entries or []:
            if int(r.get("shot", -1)) == int(shot_id):
                rec = r
                break

    n_f = int(arrs["n_frames"])
    k0 = int(arrs["k0"])
    f_eos_true = int(arrs.get("f_eos_true", -1))
    step = int(arrs.get("step", rec.get("step", 0)))
    f_eval_end = min(n_f, f_eos_true + 2) if (f_eos_true > k0 + 5) else n_f

    # 1. Mirnov spectrograms
    mirnov: dict[str, Any] = {}
    for mkey in ("mirnov_cc", "mirnov_omv"):
        if f"{mkey}_gt" in arrs and f"{mkey}_pr" in arrs:
            gt_m = np.asarray(arrs[f"{mkey}_gt"], dtype=np.float32)
            pr_m = np.asarray(arrs[f"{mkey}_pr"], dtype=np.float32)
            t_sub = max(1, gt_m.shape[1] // n_f)
            s0, s1 = k0 * t_sub, f_eval_end * t_sub
            corr = float(rec.get(f"{mkey}_corr2d", _pearson(pr_m[:, s0:s1], gt_m[:, s0:s1])))
            mirnov[mkey] = {"gt": gt_m, "gen": pr_m, "corr": corr}

    # 2. Cameras
    cam_gt = np.asarray(arrs["camera_gt"], dtype=np.float32)
    cam_pr = np.asarray(arrs["camera_pr"], dtype=np.float32)
    cam_psnr = float(rec.get("camera_rgb_psnr_db", _psnr_db(cam_pr[k0:f_eval_end], cam_gt[k0:f_eval_end])))
    rbb_gt = np.asarray(arrs["rbb_gt"], dtype=np.float32)
    rbb_pr = np.asarray(arrs["rbb_pr"], dtype=np.float32)
    rbb_psnr = float(rec.get("rbb_psnr_db", _psnr_db(rbb_pr[k0:f_eval_end], rbb_gt[k0:f_eval_end])))

    # 3. 7 Hero Physical 1D Traces (+ 8th panel = Autonomous Termination P(EOS))
    t_5ms = (np.arange(n_f) - k0) * 5.0
    trace_panels: list[dict[str, Any]] = []

    def _add_trace(
        key: str,
        title: str,
        unit: str,
        metric_kind: str,
        *,
        rec_key: str | None = None,
        zero_floor: bool = True,
        skip_seed: bool = False,
        special: str | None = None,
    ) -> None:
        if f"{key}_gt" not in arrs or f"{key}_pr" not in arrs:
            return
        g = np.asarray(arrs[f"{key}_gt"], dtype=np.float64)[:n_f]
        p = np.asarray(arrs[f"{key}_pr"], dtype=np.float64)[:n_f]
        if metric_kind == "r":
            val = float(rec[rec_key]) if (rec_key and rec_key in rec and math.isfinite(float(rec[rec_key]))) else _pearson(p[k0:f_eval_end], g[k0:f_eval_end])
            stat = f"r = {val:.2f}" if math.isfinite(val) else "r = n/a"
        else:
            val = float(rec[rec_key]) if (rec_key and rec_key in rec and math.isfinite(float(rec[rec_key]))) else _nrmse(p[k0:f_eval_end], g[k0:f_eval_end])
            stat = f"NRMSE = {val:.2f}" if math.isfinite(val) else "NRMSE = n/a"
        entry: dict[str, Any] = {
            "key": key, "title": title, "unit": unit, "stat": stat,
            "t": t_5ms[: len(g)], "gt": g, "pr": p,
            "zero_floor": zero_floor, "skip_seed": skip_seed, "special": special,
        }
        if key == "dalpha_5ms" and "dalpha_fast_gt" in arrs and "dalpha_fast_pr" in arrs:
            gf = np.asarray(arrs["dalpha_fast_gt"], dtype=np.float64)
            pf = np.asarray(arrs["dalpha_fast_pr"], dtype=np.float64)
            entry["t_fast"] = np.linspace(-k0 * 5.0, (n_f - k0) * 5.0, gf.size, endpoint=False)
            entry["gt_fast"] = gf
            entry["pr_fast"] = pf
        trace_panels.append(entry)

    # Full-physics 7-trace selection spanning Magnetics, Kinetics, MHD/SXR, Vessel, Radiative, Divertor
    _add_trace("ip", r"Plasma Current $I_p$", "kA", "nrmse", rec_key="ip_nrmse", zero_floor=True)
    _add_trace("bolometer", r"Bolometer Radiated Power $P_{\mathrm{rad}}$", "MW", "nrmse", rec_key="bolometer_nrmse", zero_floor=True, special="bolo_peak")
    _add_trace("thomson_te", r"Thomson Core Temp. $T_e$", "eV", "nrmse", rec_key="thomson_te_nrmse", zero_floor=True)
    _add_trace("thomson_ne", r"Thomson Core Density $n_e$", r"$10^{19}\,\mathrm{m}^{-3}$", "nrmse", rec_key="thomson_ne_nrmse", zero_floor=True)
    _add_trace("sxr_upper", "Core Soft X-Ray (Upper)", "V", "r", rec_key="sxr_upper_r", zero_floor=True)
    _add_trace("pf_passive", "Vessel Passive Currents (RMS)", "kA", "nrmse", rec_key="pf_passive_nrmse", zero_floor=True)
    _add_trace("dalpha_5ms", r"Divertor $D_\alpha$ Emission", "V", "r", rec_key="dalpha_r", zero_floor=True, skip_seed=True)

    # Fallback filler if any trace was missing from npz
    if len(trace_panels) < 7:
        for fk, ft, fu, fm, rk in [
            ("sxr_lower", "Core Soft X-Ray (Lower)", "V", "r", "sxr_lower_r"),
            ("divertor_ir", "Divertor IR Heat Load", "MW", "nrmse", "divertor_ir_nrmse"),
            ("flux_loop", "Poloidal Flux Loop", "Wb", "nrmse", "flux_loop_nrmse"),
            ("hxr", "HXR Disruption Monitor", "V", "nrmse", "hxr_nrmse"),
        ]:
            if len(trace_panels) >= 7:
                break
            if all(tp["key"] != fk for tp in trace_panels):
                _add_trace(fk, ft, fu, fm, rec_key=rk, zero_floor=(fk != "flux_loop" and fk != "hxr"))

    eos = np.asarray(arrs["term_p_eos"], dtype=np.float64)[:n_f] if "term_p_eos" in arrs else None
    bolo_gt = np.asarray(arrs["bolometer_gt"], dtype=np.float64)[:n_f] if "bolometer_gt" in arrs else None

    return {
        "shot": int(shot_id),
        "step": step,
        "n_frames": n_f,
        "k0": k0,
        "f_eos_true": f_eos_true,
        "f_eval_end": f_eval_end,
        "mirnov": mirnov,
        "camera": {"gt": cam_gt, "gen": cam_pr, "psnr_db": cam_psnr},
        "rbb": {"gt": rbb_gt, "gen": rbb_pr, "psnr_db": rbb_psnr},
        "trace_panels": trace_panels[:7],
        "bolo_gt": bolo_gt,
        "eos": eos,
    }


def _load_from_bundle(bundle_path: Path, shot_id: int) -> dict[str, Any]:
    """Backward-compatible loader for legacy `.pt` rollout bundles."""
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    matches = [s for s in bundle["shot_data"] if int(s["shot"]) == int(shot_id)]
    if not matches:
        avail = [int(s["shot"]) for s in bundle["shot_data"]]
        raise ValueError(f"Shot {shot_id} not in {bundle_path}. Available: {avail}")
    sd = matches[0]
    n_f = int(sd["n_frames"])
    k0 = int(sd["k0"])
    t_5ms = (np.arange(n_f) - k0) * 5.0
    traces = sd["traces"]

    def _pick(substrings: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, str] | None:
        for k, v in traces.items():
            lk = k.lower()
            if any(s in lk for s in substrings):
                return np.asarray(v[0], dtype=np.float64), np.asarray(v[1], dtype=np.float64), str(v[2])
        return None

    panel_defs = [
        (("sxr upper",), "Core Soft X-Ray (Upper)", "V", True, None),
        (("sxr lower",), "Core Soft X-Ray (Lower)", "V", True, None),
        (("bolometer", "p_rad"), r"Bolometer Radiated Power $P_{\mathrm{rad}}$", "MW", True, "bolo_peak"),
        (("pf passive",), "Vessel Passive Eddy Currents", "a.u.", False, None),
        (("n_e", "density"), r"Thomson Core Density $n_e$", r"$10^{19}\,\mathrm{m}^{-3}$", True, None),
        (("t_e", "temp"), r"Thomson Core Temp. $T_e$", "eV", True, None),
        (("d-α", "dalpha", "divertor d"), r"Divertor $D_\alpha$ Emission", "V (5 ms)", True, None),
    ]
    trace_panels: list[dict[str, Any]] = []
    bolo_gt = None
    for keys, title, unit, zf, spec in panel_defs:
        pair = _pick(keys)
        if pair is None:
            continue
        g, p, st = pair
        if spec == "bolo_peak":
            bolo_gt = g
        trace_panels.append({
            "key": title, "title": title, "unit": unit, "stat": st,
            "t": t_5ms[: len(g)], "gt": g, "pr": p,
            "zero_floor": zf, "skip_seed": False, "special": spec,
        })

    eos = np.asarray(sd["term_p_eos"], dtype=np.float64)[:n_f] if sd.get("term_p_eos") is not None else None
    step = int((bundle.get("metrics") or {}).get("step", 0))
    return {
        "shot": int(shot_id),
        "step": step,
        "n_frames": n_f,
        "k0": k0,
        "f_eos_true": -1,
        "f_eval_end": n_f,
        "mirnov": sd.get("mirnov", {}),
        "camera": sd["camera"],
        "rbb": sd["rbb"],
        "trace_panels": trace_panels[:7],
        "bolo_gt": bolo_gt,
        "eos": eos,
    }


# ---------------------------------------------------------------------------
# Magazine-Grade 16:9 Presentation Slide Renderer
# ---------------------------------------------------------------------------


def build_figure(
    *,
    npz_path: Path | None = None,
    metrics_json: Path | None = None,
    bundle_path: Path | None = None,
    shot_id: int | None = None,
    step_label: str | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    apply_style(base_font=9.5)
    if npz_path is not None:
        data = _load_from_npz(Path(npz_path), shot_id, metrics_json)
    elif bundle_path is not None:
        if shot_id is None:
            shot_id = 28308
        data = _load_from_bundle(Path(bundle_path), shot_id)
    else:
        raise ValueError("Provide either --npz <rollout_cache/shot_<id>.npz> or --bundle <path.pt>.")

    sh = int(data["shot"])
    n_f = int(data["n_frames"])
    k0 = int(data["k0"])
    f_eos_true = int(data["f_eos_true"])
    f_eval_end = int(data["f_eval_end"])
    t_ms = (np.arange(n_f) - k0) * 5.0
    horizon_ms = (n_f - k0) * 5
    cond_ms = k0 * 5

    step_suffix = f" ({step_label})" if step_label else ""

    fig = plt.figure(figsize=(16.5, 9.3), facecolor=WHITE)
    add_header(
        fig,
        title=f"{MODEL_NAME}: Full-Discharge Open-Loop Forecast (Held-Out MAST Shot #{sh})",
        subtitle=(
            f"951M parameters · 19 strictly raw diagnostics · Zero derived equilibrium (EFIT) inputs · "
            f"{cond_ms} ms history conditioning → {horizon_ms} ms free-running rollout{step_suffix}"
        ),
        badge="ZERO-EFIT RAW WORLD MODEL",
        badge_color=TEAL,
        badge_bg=TINT_TEAL,
        title_y=0.975,
        subtitle_y=0.934,
        left_x=0.022,
        title_size=14.6,
        subtitle_size=10.2,
    )

    outer = gridspec.GridSpec(
        1, 2,
        figure=fig,
        left=0.048, right=0.985, top=0.848, bottom=0.068,
        width_ratios=[1.02, 1.12],
        wspace=0.17,
    )

    # =========================================================================
    # LEFT COLUMN: Panel A (Mirnov Spectrograms) + Panel B (Plasma Video Filmstrips)
    # =========================================================================
    left_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=outer[0, 0],
        height_ratios=[1.08, 1.02],
        hspace=0.28,
    )

    spec_gs = gridspec.GridSpecFromSubplotSpec(
        2, 2,
        subplot_spec=left_gs[0, 0],
        hspace=0.14, wspace=0.10,
    )
    mirnov = data["mirnov"]
    mir_specs = [
        ("mirnov_cc", "Center-Column Mirnov (500 kHz)"),
        ("mirnov_omv", "Outboard Midplane Mirnov (500 kHz)"),
    ]

    all_spec = [mirnov[mk]["gt"] for mk, _ in mir_specs if mk in mirnov]
    vmin = float(np.nanpercentile(np.concatenate([a.ravel() for a in all_spec]), 3)) if all_spec else -3.0
    vmax = float(np.nanpercentile(np.concatenate([a.ravel() for a in all_spec]), 99.2)) if all_spec else 2.5

    for col, (mkey, mtitle) in enumerate(mir_specs):
        if mkey not in mirnov:
            continue
        md = mirnov[mkey]
        gt_2d = np.asarray(md["gt"], dtype=np.float32)
        pr_2d = np.asarray(md["gen"], dtype=np.float32)
        corr = float(md["corr"])
        extent = [t_ms[0], t_ms[-1] + 5.0, 0.0, 250.0]

        for row, (arr, rlbl, badge_col) in enumerate([
            (gt_2d, "Ground Truth", INK),
            (pr_2d, f"Forecast (r = {corr:.2f})", TEAL),
        ]):
            ax = fig.add_subplot(spec_gs[row, col])
            ax.imshow(
                arr, aspect="auto", origin="lower", extent=extent,
                cmap="PuBu", vmin=vmin, vmax=vmax, interpolation="nearest",
            )
            ax.axvline(0.0, color=VERMILION, linestyle="--", linewidth=1.25, zorder=4)
            ax.spines["top"].set_visible(True)
            ax.spines["right"].set_visible(True)
            for sp in ax.spines.values():
                sp.set_edgecolor(TEAL if row == 1 else LIGHT_SLATE)
                sp.set_linewidth(1.2 if row == 1 else 0.8)

            ax.text(
                0.025, 0.92, rlbl,
                transform=ax.transAxes, fontsize=8.3, fontweight="bold",
                color=badge_col, ha="left", va="top",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=WHITE, edgecolor="none", alpha=0.88),
            )
            if row == 0:
                prefix = "A   " if col == 0 else ""
                ax.set_title(f"{prefix}{mtitle}", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=6)
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Time from Open-Loop Start (ms)", fontsize=9.0, color=DARK_SLATE)
            if col == 0:
                ax.set_ylabel("Freq. (kHz)", fontsize=8.8, color=DARK_SLATE)
                ax.set_yticks([0, 100, 200])
            else:
                ax.set_yticks([0, 100, 200])
                ax.set_yticklabels([])
            ax.tick_params(labelsize=8.3)

    # --- Panel B: 2D Plasma Video Filmstrips ---
    film_picks = _select_filmstrip_indices(n_f, k0, f_eos_true, data["bolo_gt"], data["eos"])
    cam = data["camera"]
    rbb = data["rbb"]
    cam_psnr = float(cam["psnr_db"])
    rbb_psnr = float(rbb["psnr_db"])

    vid_gs = gridspec.GridSpecFromSubplotSpec(
        4, 5,
        subplot_spec=left_gs[1, 0],
        hspace=0.14, wspace=0.06,
    )
    row_specs = [
        (cam["gt"], "inferno", "Visible\nTruth", INK, False),
        (cam["gen"], "inferno", f"Visible\nForecast\n({cam_psnr:.1f} dB)", TEAL, True),
        (rbb["gt"], "magma", "60 kHz RBB\nTruth", INK, False),
        (rbb["gen"], "magma", f"60 kHz RBB\nForecast\n({rbb_psnr:.1f} dB)", TEAL, True),
    ]

    for r_idx, (frames, cmap_name, rlabel, lcolor, is_model) in enumerate(row_specs):
        ref_arr = cam["gt"] if r_idx < 2 else rbb["gt"]
        c_lo = float(np.nanpercentile(ref_arr, 1.0))
        c_hi = float(np.nanpercentile(ref_arr, 99.5))
        if c_hi <= c_lo + 1e-4:
            c_hi = c_lo + 1.0
        for c_idx, (f_idx, f_tag) in enumerate(film_picks):
            ax = fig.add_subplot(vid_gs[r_idx, c_idx])
            ax.imshow(np.asarray(frames[f_idx], dtype=np.float32), cmap=cmap_name, vmin=c_lo, vmax=c_hi, aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(TEAL if is_model else DARK_SLATE)
                sp.set_linewidth(1.5 if is_model else 0.9)
            if r_idx == 0:
                is_event = ("Peak" in f_tag) or ("Quench" in f_tag) or ("EOS" in f_tag)
                ax.set_title(
                    f_tag, fontsize=8.5,
                    fontweight="bold" if is_event else "normal",
                    color=VERMILION if is_event else INK, pad=4,
                )
            if c_idx == 0:
                ax.set_ylabel(
                    rlabel, fontsize=7.9, fontweight="bold", color=lcolor,
                    rotation=0, ha="right", va="center", labelpad=6,
                )

    pos_b = left_gs[1, 0].get_position(fig)
    fig.text(
        pos_b.x0, pos_b.y1 + 0.024,
        f"B   Open-Loop 2D Plasma Video Filmstrips (Visible {cam_psnr:.1f} dB · 60 kHz Edge RBB {rbb_psnr:.1f} dB)",
        fontsize=10.3, fontweight="bold", color=INK, ha="left", va="bottom",
    )

    # =========================================================================
    # RIGHT COLUMN: Panel C — 8 Core Multi-Diagnostic Physics Traces (4 x 2 Grid)
    # =========================================================================
    trace_gs = gridspec.GridSpecFromSubplotSpec(
        4, 2,
        subplot_spec=outer[0, 1],
        hspace=0.35, wspace=0.18,
    )

    pos_c = outer[0, 1].get_position(fig)
    fig.text(
        pos_c.x0, pos_c.y1 + 0.044,
        "C   1D Physics Forecasts",
        fontsize=10.5, fontweight="bold", color=INK, ha="left", va="bottom",
    )

    legend_handles = [
        Line2D([0], [0], color=INK, lw=1.9, label="Truth"),
        Line2D([0], [0], color=TEAL, lw=1.9, label=MODEL_NAME),
        Line2D([0], [0], color=VERMILION, lw=1.2, ls="--", label="Start (t = 0)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.916),
        ncol=3,
        frameon=True,
        facecolor=WHITE,
        edgecolor=GRID,
        fontsize=8.0,
        handlelength=1.4,
        columnspacing=0.80,
    )

    for idx, tp in enumerate(data["trace_panels"][:7]):
        r, c = divmod(idx, 2)
        ax = fig.add_subplot(trace_gs[r, c])
        style_axes(ax, grid_axis="y")

        t_arr = tp["t"]
        gt = tp["gt"]
        pr = tp["pr"]

        ax.axvspan(t_ms[0], 0.0, color=TINT_COND, alpha=0.85, zorder=0)
        ax.axvline(0.0, color=VERMILION, linestyle="--", linewidth=1.1, zorder=2)

        # Optional 10 kHz ELM background trace for D-alpha when available from .npz
        if "gt_fast" in tp and "pr_fast" in tp:
            ax.plot(tp["t_fast"], tp["gt_fast"], color=INK, linewidth=0.55, alpha=0.28, zorder=2)
            ax.plot(tp["t_fast"], tp["pr_fast"], color=TEAL, linewidth=0.55, alpha=0.30, zorder=2)

        ax.plot(t_arr, gt, color=INK, linewidth=1.65, zorder=3)
        ax.plot(t_arr, pr, color=TEAL, linewidth=1.65, alpha=0.95, zorder=4)

        ylo, yhi = _sensible_ylim(gt, pr, k0, f_eval_end, zero_floor=tp["zero_floor"], skip_seed=tp["skip_seed"])
        ax.set_ylim(ylo, yhi)
        ax.set_xlim(t_ms[0], t_ms[-1] + 8.0)

        ax.set_title(tp["title"], loc="left", fontsize=9.4, fontweight="bold", color=INK, pad=4)
        ax.text(
            0.985, 1.055, tp["stat"],
            transform=ax.transAxes, fontsize=8.4, fontweight="bold",
            color=NAVY, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=TINT_NAVY, edgecolor="none"),
        )
        ax.set_ylabel(tp["unit"], fontsize=8.4, color=DARK_SLATE)
        ax.tick_params(labelsize=8.2)
        if r < 3:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time from Open-Loop Start (ms)", fontsize=9.0, color=DARK_SLATE)

        if tp.get("special") == "bolo_peak" and np.isfinite(gt[k0:]).sum() >= 6:
            b_med = float(np.nanmedian(gt[k0:]))
            b_max = float(np.nanmax(gt[k0:]))
            if b_max > max(2.2 * max(b_med, 0.2), 1.5):
                pk_i = int(k0 + np.nanargmax(gt[k0:]))
                pk_t = float(t_arr[pk_i])
                pk_v = float(gt[pk_i])
                ax.scatter([pk_t], [pk_v], color=VERMILION, s=26, zorder=6)
                ax.annotate(
                    f"Radiation peak\n+{int(round(pk_t))} ms",
                    xy=(pk_t, pk_v),
                    xytext=(max(20.0, pk_t - 210.0), pk_v * 0.76),
                    fontsize=7.8, fontweight="bold", color=VERMILION, ha="left", va="center",
                    arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.0, shrinkA=2, shrinkB=4),
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=WHITE, edgecolor=VERMILION, lw=0.7, alpha=0.95),
                )

        if idx == 0:
            ax.text(
                -50.0, ylo + 0.86 * (yhi - ylo), "100 ms\ncond.",
                fontsize=7.5, color=NAVY, ha="center", va="top", fontweight="normal",
            )

    # 8th Panel: Autonomous Shot Termination P(EOS)
    ax_eos = fig.add_subplot(trace_gs[3, 1])
    style_axes(ax_eos, grid_axis="y")
    ax_eos.axvspan(t_ms[0], 0.0, color=TINT_COND, alpha=0.85, zorder=0)
    ax_eos.axvline(0.0, color=VERMILION, linestyle="--", linewidth=1.1, zorder=2)
    ax_eos.axhline(0.5, color=SLATE, linestyle=":", linewidth=1.0, zorder=2)
    if f_eos_true > k0 and f_eos_true < n_f:
        ax_eos.axvline(float(t_ms[f_eos_true]), color=INK, linestyle="--", linewidth=1.0, alpha=0.7, zorder=2)

    eos = data["eos"]
    if eos is not None:
        ax_eos.fill_between(t_ms, 0.0, eos, color=NAVY, alpha=0.18, zorder=3)
        ax_eos.plot(t_ms, eos, color=NAVY, linewidth=1.8, zorder=4)
        f_pred = _predict_eos_frame(eos, k0)
        if f_pred >= 0:
            t_stop = float(t_ms[f_pred])
            ax_eos.scatter([t_stop], [eos[f_pred]], color=VERMILION, s=28, zorder=6)
            ax_eos.annotate(
                f"Triggers at +{int(round(t_stop))} ms",
                xy=(t_stop, float(eos[f_pred])),
                xytext=(max(15.0, t_stop - 250.0), 0.68),
                fontsize=8.0, fontweight="bold", color=NAVY,
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0, shrinkB=4),
                bbox=dict(boxstyle="round,pad=0.22", facecolor=TINT_NAVY, edgecolor=NAVY, lw=0.7),
            )
            eos_badge = f"Stop +{int(round(t_stop))} ms"
        else:
            eos_badge = "Sustained"
    else:
        eos_badge = "N/A"

    ax_eos.set_ylim(-0.05, 1.12)
    ax_eos.set_xlim(t_ms[0], t_ms[-1] + 8.0)
    ax_eos.set_yticks([0.0, 0.5, 1.0])
    ax_eos.set_title("Autonomous Shot Termination", loc="left", fontsize=9.4, fontweight="bold", color=INK, pad=4)
    ax_eos.text(
        0.985, 1.055, eos_badge,
        transform=ax_eos.transAxes, fontsize=8.4, fontweight="bold",
        color=NAVY, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=TINT_NAVY, edgecolor="none"),
    )
    ax_eos.set_ylabel(r"$P(\mathrm{EOS})$", fontsize=8.6, color=DARK_SLATE)
    ax_eos.set_xlabel("Time from Open-Loop Start (ms)", fontsize=9.0, color=DARK_SLATE)
    ax_eos.tick_params(labelsize=8.2)

    add_footnote(
        fig,
        f"Held-out FAIR-MAST validation discharge #{sh} (never seen during training or selection). "
        f"{MODEL_NAME} generates all 19 raw diagnostics autoregressively at 5 ms cadence with zero derived EFIT inputs; "
        f"{cond_ms} ms shaded history → {horizon_ms} ms free-running forecast.",
        x=0.022, y=0.012, fontsize=8.2,
    )

    return save_figure(fig, out_dir, "fig1_hero_multidiagnostic_slide")


def main() -> None:
    p = argparse.ArgumentParser(description="Build Figure 1: IGNITE-MAST-v1 16:9 Hero Slide.")
    p.add_argument("--npz", type=Path, default=None, help="Primary: rollout_cache/shot_<id>.npz from screen_and_render_hero_shots.py")
    p.add_argument("--metrics_json", type=Path, default=None, help="Optional screening_leaderboard.json matching --npz")
    p.add_argument("--bundle", type=Path, default=None, help="Legacy fallback: pre-decoded .pt bundle")
    p.add_argument("--shot", type=int, default=None, help="Shot ID (inferred from --npz filename if omitted)")
    p.add_argument("--step_label", type=str, default=None, help="Optional step tag e.g. 'Step 3,500'")
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(
        npz_path=args.npz,
        metrics_json=args.metrics_json,
        bundle_path=args.bundle,
        shot_id=args.shot,
        step_label=args.step_label,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
