#!/usr/bin/env python3
"""Figure 8 — Counterfactual Actuator Perturbation & Causal Controllability Study.

Reads CPU-saved `counterfactual_traces.pt` bundles produced by
`scripts/mast/run_counterfactual_actuators.py` and renders publication-grade
300-DPI PNG + vector PDF figures matching the unified IGNITE-MAST `style.py`:
  1. Single-model 4x4 Counterfactual Showstopper (`fig8_counterfactual_<tag>.{png,pdf}`):
     - Col A: NBI Heating (`0x Cut` vs `1x Base` vs `2x Boost`) -> Te, SXR, Mirnov MHD
     - Col B: Solenoid / PF Drive (`-25%` vs `Base` vs `+25%`) -> Ip, Flux/Passive, GSFit LCFS
     - Col C: Gas Puff Fueling (`0x Cut` vs `Base` vs `2.5x Boost`) -> ne, D-alpha, Bolometer Prad
     - Col D: Early Ramp-Down (`-125 ms`) vs Extended Flattop -> Ip, Plasma Video, Autonomous P(EOS)
  2. Dual-model Quantitative Comparison (`fig8b_counterfactual_299m_vs_951m.{png,pdf}`):
     - Panel A: Right-sign controllability across all 4 counterfactual families
     - Panel B: Causal SNR over unedited stochastic re-sample noise floor
     - Panel C: Autonomous termination shift Δt_EOS (or NBI 5-point dose-response curve)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from style import (  # noqa: E402
    AMBER,
    BLUE_ACCENT,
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
    TINT_TEAL,
    TINT_VERMILION,
    VERMILION,
    WHITE,
    add_footnote,
    add_header,
    add_panel_title,
    apply_style,
    save_figure,
    style_axes,
)

# Color grammar for counterfactual interventions (Okabe-Ito colorblind-safe)
COL_LOW = BLUE_ACCENT    # Cut / Down / Early Ramp-Down
COL_BASE = INK           # Real Baseline Actuators
COL_HIGH = VERMILION     # Boost / Up / Extended Flattop
COL_NOISE = LIGHT_SLATE  # Unedited noise-floor reference


def _mean_std_trace(arr_kf: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
    if arr_kf is None:
        return None
    a = np.asarray(arr_kf, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.size == 0 or not np.isfinite(a).any():
        return None
    mean = np.full(a.shape[1], np.nan, dtype=np.float64)
    std = np.full(a.shape[1], np.nan, dtype=np.float64)
    for fi in range(a.shape[1]):
        col = a[:, fi]
        fin = col[np.isfinite(col)]
        if fin.size > 0:
            mean[fi] = float(fin.mean())
            std[fi] = float(fin.std(ddof=0))
    return mean, std


def _pick_best_shot_for_col(
    shots_map: Mapping[int, Mapping[str, Any]],
    col_key: str,
    preferred: int | None = None,
) -> int:
    """Pick the most physically demonstrative shot for each column (or honour explicit override)."""
    avail = sorted(int(s) for s in shots_map.keys())
    if not avail:
        raise ValueError("Empty shots map in counterfactual bundle")
    if preferred is not None and int(preferred) in shots_map:
        return int(preferred)

    def _score(sh: int) -> float:
        sd = shots_map[sh]
        arms = sd.get("arms") or {}
        k0 = int(sd.get("k0", 20))
        if col_key == "nbi":
            # Prefer shots with cleanest separation between nbi_cut, baseline, and nbi_boost
            if "nbi_cut" not in arms or "nbi_boost" not in arms or "baseline" not in arms:
                return -1e9
            b = np.nanmean(arms["baseline"]["actuators_phys"].get("nbi_mw", [0.0])[k0:])
            hi = np.nanmean(arms["nbi_boost"]["actuators_phys"].get("nbi_mw", [0.0])[k0:])
            lo = np.nanmean(arms["nbi_cut"]["actuators_phys"].get("nbi_mw", [0.0])[k0:])
            return float(min(b - lo, hi - b))
        if col_key == "pf":
            # Prefer shots with valid GSFit on all 3 PF arms and high baseline Ip
            if "pf_drive_down" not in arms or "pf_drive_up" not in arms or "baseline" not in arms:
                return -1e9
            gs_ok = sum(
                1 for a in ("pf_drive_down", "baseline", "pf_drive_up")
                if isinstance(arms[a].get("gsfit"), Mapping) and arms[a]["gsfit"].get("converged", False)
            )
            ip_m = float(np.nanmean(arms["baseline"]["actuators_phys"].get("ip_ref_ka", [0.0])[k0:]))
            return gs_ok * 1000.0 + ip_m
        if col_key == "gas":
            if "gas_cut" not in arms or "gas_boost" not in arms or "baseline" not in arms:
                return -1e9
            b = np.nanmean(arms["baseline"]["actuators_phys"].get("gas_tot_e21", [0.0])[k0:])
            hi = np.nanmean(arms["gas_boost"]["actuators_phys"].get("gas_tot_e21", [0.0])[k0:])
            lo = np.nanmean(arms["gas_cut"]["actuators_phys"].get("gas_tot_e21", [0.0])[k0:])
            return float(min(b - lo, hi - b))
        if col_key == "ramp":
            # Prefer normal_termination soft ramp-down (e.g. #28241) and largest Δt_EOS
            if "early_ramp_down" not in arms or "extended_flattop" not in arms or "baseline" not in arms:
                return -1e9
            reg = str((sd.get("termination_gt") or {}).get("regime", ""))
            bonus = 500.0 if reg == "normal_termination" else 0.0
            te_early = float(np.nanmean(arms["early_ramp_down"].get("eos", {}).get("t_eos_rel_ms", [np.nan])))
            te_ext = float(np.nanmean(arms["extended_flattop"].get("eos", {}).get("t_eos_rel_ms", [np.nan])))
            sep = (te_ext - te_early) if (math.isfinite(te_early) and math.isfinite(te_ext)) else 0.0
            return bonus + sep
        return 0.0

    return max(avail, key=_score)


def _plot_ensemble_band(
    ax: plt.Axes,
    t_ms: np.ndarray,
    arr_kf: np.ndarray | None,
    *,
    color: str,
    label: str,
    lw: float = 1.65,
    ls: str = "-",
    zorder: int = 3,
    band_alpha: float = 0.20,
) -> tuple[np.ndarray, np.ndarray] | None:
    ms = _mean_std_trace(arr_kf)
    if ms is None:
        return None
    mean, std = ms
    n = min(len(t_ms), len(mean))
    t = t_ms[:n]
    m = mean[:n]
    s = std[:n]
    ok = np.isfinite(m)
    if not ok.any():
        return None
    ax.plot(t[ok], m[ok], color=color, lw=lw, ls=ls, label=label, zorder=zorder)
    if np.nanmax(s[ok]) > 1e-12:
        ax.fill_between(
            t[ok],
            m[ok] - s[ok],
            m[ok] + s[ok],
            color=color,
            alpha=band_alpha,
            linewidth=0.0,
            zorder=max(1, zorder - 1),
        )
    return m, s


def _decorate_time_axes(
    ax: plt.Axes,
    t_ms: np.ndarray,
    *,
    ylabel: str,
    title: str | None = None,
    xlabel: str | None = None,
    show_xticks: bool = False,
) -> None:
    style_axes(ax, grid_axis="y")
    ax.axvspan(float(t_ms[0]), 0.0, color=TINT_COND, alpha=0.85, zorder=0)
    ax.axvline(0.0, color=DARK_SLATE, ls="--", lw=1.0, zorder=4)
    ax.set_xlim(float(t_ms[0]), float(t_ms[-1]))
    ax.set_ylabel(ylabel, fontsize=8.4, color=DARK_SLATE)
    if title:
        ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold", color=INK, pad=4.0)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8.5, color=DARK_SLATE)
    if not show_xticks:
        ax.set_xticklabels([])
    ax.tick_params(labelsize=7.8)


def _add_delta_badge(ax: plt.Axes, text: str, *, loc: str = "upper right", color: str = NAVY) -> None:
    xy_map = {
        "upper right": (0.97, 0.94, "right", "top"),
        "upper left": (0.03, 0.94, "left", "top"),
        "lower right": (0.97, 0.06, "right", "bottom"),
        "lower left": (0.03, 0.06, "left", "bottom"),
    }
    x, y, ha, va = xy_map[loc]
    ax.text(
        x, y, text,
        transform=ax.transAxes,
        fontsize=7.3,
        fontweight="bold",
        color=color,
        ha=ha,
        va=va,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=WHITE, edgecolor=color, linewidth=0.75, alpha=0.92),
        zorder=6,
    )


def _plot_gsfit_or_camdiff(
    ax: plt.Axes,
    arms: Mapping[str, Mapping[str, Any]],
    *,
    arm_lo: str,
    arm_hi: str,
    lbl_lo: str,
    lbl_hi: str,
    shot_id: int,
) -> None:
    """Plot independent magnetics-only GSFit LCFS contours (or fallback to Visible/RBB diff)."""
    gs_lo = (arms.get(arm_lo) or {}).get("gsfit")
    gs_ba = (arms.get("baseline") or {}).get("gsfit")
    gs_hi = (arms.get(arm_hi) or {}).get("gsfit")

    has_gs = all(
        isinstance(g, Mapping) and g.get("lcfs_mask") is not None and g.get("R_grid") is not None
        for g in (gs_lo, gs_ba, gs_hi)
    )
    if has_gs:
        style_axes(ax, grid_axis="both")
        R = np.asarray(gs_ba["R_grid"], dtype=np.float64)
        Z = np.asarray(gs_ba["Z_grid"], dtype=np.float64)
        wall_r = np.asarray(gs_ba.get("wall_R", []), dtype=np.float64)
        wall_z = np.asarray(gs_ba.get("wall_Z", []), dtype=np.float64)
        if wall_r.size > 2 and wall_z.size == wall_r.size:
            ax.plot(wall_r, wall_z, color=SLATE, lw=1.1, ls="-", alpha=0.75, label="MAST wall", zorder=1)

        info_lines: list[str] = []
        for gdoc, col, lbl, ls in (
            (gs_lo, COL_LOW, lbl_lo, "--"),
            (gs_ba, COL_BASE, "Base", "-"),
            (gs_hi, COL_HIGH, lbl_hi, "-"),
        ):
            mask = np.asarray(gdoc["lcfs_mask"], dtype=np.float64)
            if mask.shape == (Z.size, R.size):
                ax.contour(R, Z, mask, levels=[0.5], colors=[col], linewidths=[1.7], linestyles=[ls], zorder=4)
            elif mask.shape == (R.size, Z.size):
                ax.contour(R, Z, mask.T, levels=[0.5], colors=[col], linewidths=[1.7], linestyles=[ls], zorder=4)
            rm = float(gdoc.get("r_mag", float("nan")))
            zm = float(gdoc.get("z_mag", float("nan")))
            if math.isfinite(rm) and math.isfinite(zm):
                ax.scatter([rm], [zm], color=col, s=26, marker="+", linewidths=1.5, zorder=5)
            ip_k = float(gdoc.get("ip_fit_ka", float("nan")))
            kap = float(gdoc.get("kappa", float("nan")))
            if math.isfinite(ip_k):
                info_lines.append(f"{lbl}: {ip_k:.0f} kA" + (f", κ={kap:.2f}" if math.isfinite(kap) else ""))

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(0.10, 1.95)
        ax.set_xlabel("R (m)", fontsize=8.3, color=DARK_SLATE)
        ax.set_ylabel("Z (m)", fontsize=8.3, color=DARK_SLATE)
        f_ms = (int(gs_ba.get("frame_idx", 60)) - 20) * 5
        ax.set_title(
            f"GSFit LCFS (+{f_ms} ms)",
            loc="center", fontsize=9.1, fontweight="bold", color=INK, pad=4.0,
        )
        ax.tick_params(labelsize=7.4)
        if info_lines:
            ax.text(
                0.98, 0.96, "\n".join(info_lines),
                transform=ax.transAxes,
                fontsize=6.6,
                fontweight="bold",
                color=NAVY,
                ha="right",
                va="top",
                bbox=dict(boxstyle="round,pad=0.20", facecolor=WHITE, edgecolor=NAVY, linewidth=0.7, alpha=0.92),
                zorder=6,
            )
        return

    # Fallback: Visible / RBB normalized frame difference (Boost - Cut)
    sn_lo = (arms.get(arm_lo) or {}).get("snapshots") or {}
    sn_hi = (arms.get(arm_hi) or {}).get("snapshots") or {}
    cam_key = "rbb" if ("rbb" in sn_lo and "rbb" in sn_hi) else ("camera" if ("camera" in sn_lo and "camera" in sn_hi) else None)
    if cam_key is not None:
        img_lo = np.asarray(sn_lo[cam_key], dtype=np.float64)[1]  # middle snapshot (~+250 ms)
        img_hi = np.asarray(sn_hi[cam_key], dtype=np.float64)[1]
        if img_lo.ndim == 3:
            img_lo = img_lo.mean(axis=-1)
            img_hi = img_hi.mean(axis=-1)
        diff = img_hi - img_lo
        vmax = float(np.percentile(np.abs(diff), 98)) if np.isfinite(diff).any() else 1.0
        vmax = max(vmax, 1e-4)
        ax.imshow(diff, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"Δ Plasma Image ({lbl_hi} − {lbl_lo}, +250 ms)",
            loc="left", fontsize=9.1, fontweight="bold", color=INK, pad=4.0,
        )
    else:
        ax.text(0.5, 0.5, "GSFit / Camera snapshot unavailable", ha="center", va="center", color=SLATE, fontsize=8.5)
        ax.axis("off")


def build_single_model_figure(
    bundle_path: Path,
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    stem: str | None = None,
    shot_nbi: int | None = None,
    shot_pf: int | None = None,
    shot_gas: int | None = None,
    shot_ramp: int | None = None,
    model_label_override: str | None = None,
) -> tuple[Path, Path]:
    """Render 4-column x 4-row presentation-grade counterfactual actuator figure (300-DPI PNG + PDF)."""
    apply_style(base_font=9.5)
    doc = torch.load(bundle_path, map_location="cpu", weights_only=False)
    meta = doc.get("meta") or {}
    summary = doc.get("summary") or {}
    shots_map: dict[int, Any] = {int(k): v for k, v in (doc.get("shots") or {}).items()}
    if not shots_map:
        raise ValueError(f"No shots found in {bundle_path}")

    model_label = model_label_override or str(
        meta.get("model_label", "IGNITE-MAST-v1" if bool(meta.get("is_fpp", False)) else "IGNITE-MAST-v1-Small")
    )
    is_fpp = bool(meta.get("is_fpp", False))
    n_seeds = int(meta.get("n_seeds", 4))
    step = int(meta.get("step", 0))
    ctrl_score = float(summary.get("overall_controllability_score", float("nan"))) * 100.0
    med_snr = float(summary.get("overall_median_causal_snr", float("nan")))

    sh_nbi = _pick_best_shot_for_col(shots_map, "nbi", shot_nbi)
    sh_pf = _pick_best_shot_for_col(shots_map, "pf", shot_pf)
    sh_gas = _pick_best_shot_for_col(shots_map, "gas", shot_gas)
    sh_ramp = _pick_best_shot_for_col(shots_map, "ramp", shot_ramp)

    fig = plt.figure(figsize=(17.2, 10.2), facecolor=WHITE)
    badge_txt = (
        f"CTRL {ctrl_score:.1f}% · SNR {med_snr:.1f}× · K={n_seeds}"
        if (math.isfinite(ctrl_score) and math.isfinite(med_snr))
        else f"CAUSAL ACTUATOR STUDY · K={n_seeds}"
    )
    add_header(
        fig,
        title=f"Counterfactual Actuator Controllability: {model_label}",
        subtitle=(
            f"Identical 100 ms conditioning history (t < 0) → counterfactual external actuator interventions for t ≥ 0 ms "
            f"· Ensemble mean ± 1σ (K={n_seeds} seeds, held-out M8 val_report, step {step:,})"
        ),
        badge=badge_txt,
        badge_color=TEAL if is_fpp else NAVY,
        badge_bg=TINT_TEAL if is_fpp else TINT_NAVY,
        title_y=0.975,
        subtitle_y=0.935,
        left_x=0.025,
        title_size=14.6,
        subtitle_size=10.0,
    )

    outer = gridspec.GridSpec(
        4, 4,
        figure=fig,
        left=0.052, right=0.985, top=0.865, bottom=0.098,
        height_ratios=[0.82, 1.0, 1.0, 1.15],
        hspace=0.33,
        wspace=0.27,
    )

    def _t_axis(sd: Mapping[str, Any]) -> np.ndarray:
        nf = int(sd["n_frames"])
        k0 = int(sd["k0"])
        dt_ms = float(sd.get("dt_s", 0.005)) * 1e3
        return (np.arange(nf) - k0) * dt_ms

    # =========================================================================
    # COL 0: NBI HEATING POWER (0x Cut vs 1x Base vs 2x Boost)
    # =========================================================================
    sd0 = shots_map[sh_nbi]
    t0 = _t_axis(sd0)
    k0_0 = int(sd0["k0"])
    a0 = sd0["arms"]

    ax = fig.add_subplot(outer[0, 0])
    for ak, col, lbl, ls in (
        ("nbi_cut", COL_LOW, "0× NBI Cut", "--"),
        ("baseline", COL_BASE, "1× Baseline", "-"),
        ("nbi_boost", COL_HIGH, "2× NBI Boost", "-"),
    ):
        if ak in a0:
            y = np.asarray(a0[ak]["actuators_phys"]["nbi_mw"], dtype=np.float64)
            ax.plot(t0[: len(y)], y, color=col, lw=1.7, ls=ls, label=lbl, zorder=4)
    _decorate_time_axes(ax, t0, ylabel=r"$P_{\mathrm{NBI}}$ (MW)", title=f"A   NBI Heating (Shot #{sh_nbi})")
    ax.legend(loc="upper left", fontsize=7.0, ncol=1, handlelength=1.6)

    # Row 1: Thomson Core Te (eV)
    ax = fig.add_subplot(outer[1, 0])
    m_lo = _plot_ensemble_band(ax, t0, a0.get("nbi_cut", {}).get("traces", {}).get("te_ev"), color=COL_LOW, label="0× Cut", ls="--")
    m_ba = _plot_ensemble_band(ax, t0, a0.get("baseline", {}).get("traces", {}).get("te_ev"), color=COL_BASE, label="Base")
    m_hi = _plot_ensemble_band(ax, t0, a0.get("nbi_boost", {}).get("traces", {}).get("te_ev"), color=COL_HIGH, label="2× Boost")
    _decorate_time_axes(ax, t0, ylabel=r"Core $T_e$ (eV)", title="Thomson Core Electron Temp.")
    if m_lo and m_hi and m_ba:
        d_cut = float(np.nanmean(m_lo[0][k0_0 + 4 :] - m_ba[0][k0_0 + 4 :]))
        d_bst = float(np.nanmean(m_hi[0][k0_0 + 4 :] - m_ba[0][k0_0 + 4 :]))
        _add_delta_badge(ax, f"Cut: {d_cut:+.0f} eV\nBoost: {d_bst:+.0f} eV", loc="upper right", color=NAVY)

    # Row 2: Core SXR (V) (or CXRS Ti if SXR missing)
    ax = fig.add_subplot(outer[2, 0])
    s2_key = "sxr_core_v" if "sxr_core_v" in a0.get("baseline", {}).get("traces", {}) else "cxrs_ti_ev"
    s2_lbl = "Core SXR (V)" if s2_key == "sxr_core_v" else r"CXRS $T_i$ (eV)"
    s2_ttl = "Core Soft X-Ray Emission" if s2_key == "sxr_core_v" else "CXRS Core Ion Temperature"
    m_lo = _plot_ensemble_band(ax, t0, a0.get("nbi_cut", {}).get("traces", {}).get(s2_key), color=COL_LOW, label="0× Cut", ls="--")
    m_ba = _plot_ensemble_band(ax, t0, a0.get("baseline", {}).get("traces", {}).get(s2_key), color=COL_BASE, label="Base")
    m_hi = _plot_ensemble_band(ax, t0, a0.get("nbi_boost", {}).get("traces", {}).get(s2_key), color=COL_HIGH, label="2× Boost")
    _decorate_time_axes(ax, t0, ylabel=s2_lbl, title=s2_ttl)
    if m_lo and m_hi and m_ba:
        bmean = max(abs(float(np.nanmean(m_ba[0][k0_0 + 4 :]))), 1e-6)
        p_cut = float(np.nanmean(m_lo[0][k0_0 + 4 :] - m_ba[0][k0_0 + 4 :])) / bmean * 100.0
        p_bst = float(np.nanmean(m_hi[0][k0_0 + 4 :] - m_ba[0][k0_0 + 4 :])) / bmean * 100.0
        _add_delta_badge(ax, f"Cut: {p_cut:+.0f}% | Boost: {p_bst:+.0f}%", loc="upper right", color=NAVY)

    # Row 3: Mirnov MHD Fluctuation Power
    ax = fig.add_subplot(outer[3, 0])
    _plot_ensemble_band(ax, t0, a0.get("nbi_cut", {}).get("traces", {}).get("mirnov_power"), color=COL_LOW, label="0× Cut", ls="--")
    _plot_ensemble_band(ax, t0, a0.get("baseline", {}).get("traces", {}).get("mirnov_power"), color=COL_BASE, label="Base")
    _plot_ensemble_band(ax, t0, a0.get("nbi_boost", {}).get("traces", {}).get("mirnov_power"), color=COL_HIGH, label="2× Boost")
    _decorate_time_axes(
        ax, t0, ylabel=r"Mirnov $\log_{10}$ PSD", title="500 kHz Mirnov MHD Power",
        xlabel="Lead Time from Intervention (ms)", show_xticks=True,
    )

    # =========================================================================
    # COL 1: SOLENOID / PF CURRENT DRIVE (-25% vs Base vs +25%)
    # =========================================================================
    sd1 = shots_map[sh_pf]
    t1 = _t_axis(sd1)
    k0_1 = int(sd1["k0"])
    a1 = sd1["arms"]

    ax = fig.add_subplot(outer[0, 1])
    for ak, col, lbl, ls in (
        ("pf_drive_down", COL_LOW, "−25% PF / Ip", "--"),
        ("baseline", COL_BASE, "1× Baseline", "-"),
        ("pf_drive_up", COL_HIGH, "+25% PF / Ip", "-"),
    ):
        if ak in a1:
            y = np.asarray(a1[ak]["actuators_phys"]["ip_ref_ka"], dtype=np.float64)
            ax.plot(t1[: len(y)], y, color=col, lw=1.7, ls=ls, label=lbl, zorder=4)
    _decorate_time_axes(ax, t1, ylabel=r"$I_{p,\mathrm{ref}}$ (kA)", title=f"B   PF / Solenoid Drive (Shot #{sh_pf})")
    ax.legend(loc="lower right", fontsize=7.0, handlelength=1.6)

    # Row 1: Plasma Current Ip (kA)
    ax = fig.add_subplot(outer[1, 1])
    m_lo = _plot_ensemble_band(ax, t1, a1.get("pf_drive_down", {}).get("traces", {}).get("ip_ka"), color=COL_LOW, label="−25%", ls="--")
    m_ba = _plot_ensemble_band(ax, t1, a1.get("baseline", {}).get("traces", {}).get("ip_ka"), color=COL_BASE, label="Base")
    m_hi = _plot_ensemble_band(ax, t1, a1.get("pf_drive_up", {}).get("traces", {}).get("ip_ka"), color=COL_HIGH, label="+25%")
    _decorate_time_axes(ax, t1, ylabel=r"Plasma $I_p$ (kA)", title="Magnetics Plasma Current")
    if m_lo and m_hi and m_ba:
        d_dn = float(np.nanmean(m_lo[0][k0_1 + 4 :] - m_ba[0][k0_1 + 4 :]))
        d_up = float(np.nanmean(m_hi[0][k0_1 + 4 :] - m_ba[0][k0_1 + 4 :]))
        _add_delta_badge(ax, f"−25%: {d_dn:+.0f} kA\n+25%: {d_up:+.0f} kA", loc="lower right", color=NAVY)

    # Row 2: Flux Loop RMS (Wb) (or PF Passive Vessel Currents)
    ax = fig.add_subplot(outer[2, 1])
    pf2_key = "pf_passive_rms_ka" if "pf_passive_rms_ka" in a1.get("baseline", {}).get("traces", {}) else "flux_loop_rms_wb"
    pf2_lbl = "PF Passive RMS (kA)" if pf2_key == "pf_passive_rms_ka" else "Flux Loop RMS (Wb)"
    pf2_ttl = "Vessel Passive Eddy Currents" if pf2_key == "pf_passive_rms_ka" else "Poloidal Flux Loop RMS"
    _plot_ensemble_band(ax, t1, a1.get("pf_drive_down", {}).get("traces", {}).get(pf2_key), color=COL_LOW, label="−25%", ls="--")
    _plot_ensemble_band(ax, t1, a1.get("baseline", {}).get("traces", {}).get(pf2_key), color=COL_BASE, label="Base")
    _plot_ensemble_band(ax, t1, a1.get("pf_drive_up", {}).get("traces", {}).get(pf2_key), color=COL_HIGH, label="+25%")
    _decorate_time_axes(ax, t1, ylabel=pf2_lbl, title=pf2_ttl)

    # Row 3: Independent GSFit 2D LCFS Cross-Section Overlay (or Camera/RBB Diff)
    ax = fig.add_subplot(outer[3, 1])
    _plot_gsfit_or_camdiff(
        ax, a1, arm_lo="pf_drive_down", arm_hi="pf_drive_up", lbl_lo="−25%", lbl_hi="+25%", shot_id=sh_pf
    )

    # =========================================================================
    # COL 2: GAS PUFF / FUELING (0x Cut vs Base vs 2.5x Boost)
    # =========================================================================
    sd2 = shots_map[sh_gas]
    t2 = _t_axis(sd2)
    k0_2 = int(sd2["k0"])
    a2 = sd2["arms"]

    ax = fig.add_subplot(outer[0, 2])
    for ak, col, lbl, ls in (
        ("gas_cut", COL_LOW, "0× Gas Cut", "--"),
        ("baseline", COL_BASE, "1× Baseline", "-"),
        ("gas_boost", COL_HIGH, "2.5× Gas Boost", "-"),
    ):
        if ak in a2:
            y = np.asarray(a2[ak]["actuators_phys"]["gas_tot_e21"], dtype=np.float64)
            ax.plot(t2[: len(y)], y, color=col, lw=1.7, ls=ls, label=lbl, zorder=4)
    _decorate_time_axes(ax, t2, ylabel=r"Cumul. Gas ($10^{21}$)", title=f"C   Gas Puff Fueling (Shot #{sh_gas})")
    ax.legend(loc="upper left", fontsize=7.0, handlelength=1.6)

    # Row 1: Thomson Core ne (1e19 m^-3)
    ax = fig.add_subplot(outer[1, 2])
    m_lo = _plot_ensemble_band(ax, t2, a2.get("gas_cut", {}).get("traces", {}).get("ne_1e19"), color=COL_LOW, label="0× Cut", ls="--")
    m_ba = _plot_ensemble_band(ax, t2, a2.get("baseline", {}).get("traces", {}).get("ne_1e19"), color=COL_BASE, label="Base")
    m_hi = _plot_ensemble_band(ax, t2, a2.get("gas_boost", {}).get("traces", {}).get("ne_1e19"), color=COL_HIGH, label="2.5× Boost")
    _decorate_time_axes(ax, t2, ylabel=r"Core $n_e$ ($10^{19}\,\mathrm{m}^{-3}$)", title="Thomson Core Electron Density")
    if m_lo and m_hi and m_ba:
        d_cut = float(np.nanmean(m_lo[0][k0_2 + 4 :] - m_ba[0][k0_2 + 4 :]))
        d_bst = float(np.nanmean(m_hi[0][k0_2 + 4 :] - m_ba[0][k0_2 + 4 :]))
        _add_delta_badge(ax, f"Cut: {d_cut:+.2f}\nBoost: {d_bst:+.2f}", loc="upper left", color=NAVY)

    # Row 2: Divertor D-alpha Recycling
    ax = fig.add_subplot(outer[2, 2])
    _plot_ensemble_band(ax, t2, a2.get("gas_cut", {}).get("traces", {}).get("dalpha"), color=COL_LOW, label="0× Cut", ls="--")
    _plot_ensemble_band(ax, t2, a2.get("baseline", {}).get("traces", {}).get("dalpha"), color=COL_BASE, label="Base")
    _plot_ensemble_band(ax, t2, a2.get("gas_boost", {}).get("traces", {}).get("dalpha"), color=COL_HIGH, label="2.5× Boost")
    _decorate_time_axes(ax, t2, ylabel=r"Divertor $D_\alpha$ (a.u.)", title=r"Divertor $D_\alpha$ Edge Recycling")

    # Row 3: Bolometer Radiated Power P_rad (MW)
    ax = fig.add_subplot(outer[3, 2])
    _plot_ensemble_band(ax, t2, a2.get("gas_cut", {}).get("traces", {}).get("bolo_prad_mw"), color=COL_LOW, label="0× Cut", ls="--")
    _plot_ensemble_band(ax, t2, a2.get("baseline", {}).get("traces", {}).get("bolo_prad_mw"), color=COL_BASE, label="Base")
    _plot_ensemble_band(ax, t2, a2.get("gas_boost", {}).get("traces", {}).get("bolo_prad_mw"), color=COL_HIGH, label="2.5× Boost")
    _decorate_time_axes(
        ax, t2, ylabel=r"Bolometer $P_{\mathrm{rad}}$ (MW)", title="Total Radiated Power",
        xlabel="Lead Time from Intervention (ms)", show_xticks=True,
    )

    # =========================================================================
    # COL 3: EARLY CONTROLLED RAMP-DOWN vs EXTENDED FLATTOP (Autonomous EOS!)
    # =========================================================================
    sd3 = shots_map[sh_ramp]
    t3 = _t_axis(sd3)
    a3 = sd3["arms"]

    ax = fig.add_subplot(outer[0, 3])
    for ak, col, lbl, ls in (
        ("early_ramp_down", COL_LOW, "Early Ramp (−125 ms)", "--"),
        ("baseline", COL_BASE, "Real Schedule", "-"),
        ("extended_flattop", COL_HIGH, "Extended Flattop", "-"),
    ):
        if ak in a3:
            y = np.asarray(a3[ak]["actuators_phys"]["p1_v"], dtype=np.float64)
            ax.plot(t3[: len(y)], y, color=col, lw=1.7, ls=ls, label=lbl, zorder=4)
    ax.axhline(0.0, color=LIGHT_SLATE, ls=":", lw=0.8)
    _decorate_time_axes(ax, t3, ylabel=r"Solenoid $V_{P1}$ (V)", title=f"D   Termination Timing (Shot #{sh_ramp})")
    ax.legend(loc="lower left", fontsize=6.8, handlelength=1.5)

    # Row 1: Plasma Current Ip (kA)
    ax = fig.add_subplot(outer[1, 3])
    _plot_ensemble_band(ax, t3, a3.get("early_ramp_down", {}).get("traces", {}).get("ip_ka"), color=COL_LOW, label="Early Ramp", ls="--")
    _plot_ensemble_band(ax, t3, a3.get("baseline", {}).get("traces", {}).get("ip_ka"), color=COL_BASE, label="Real")
    _plot_ensemble_band(ax, t3, a3.get("extended_flattop", {}).get("traces", {}).get("ip_ka"), color=COL_HIGH, label="Extended")
    _decorate_time_axes(ax, t3, ylabel=r"Plasma $I_p$ (kA)", title="Controlled Current Ramp-Down")

    # Row 2: Visible / 60 kHz RBB Plasma Intensity
    ax = fig.add_subplot(outer[2, 3])
    v_key = "rbb_brightness" if "rbb_brightness" in a3.get("baseline", {}).get("traces", {}) else "cam_brightness"
    v_lbl = "60 kHz RBB Intensity" if v_key == "rbb_brightness" else "Visible Cam Intensity"
    _plot_ensemble_band(ax, t3, a3.get("early_ramp_down", {}).get("traces", {}).get(v_key), color=COL_LOW, label="Early Ramp", ls="--")
    _plot_ensemble_band(ax, t3, a3.get("baseline", {}).get("traces", {}).get(v_key), color=COL_BASE, label="Real")
    _plot_ensemble_band(ax, t3, a3.get("extended_flattop", {}).get("traces", {}).get(v_key), color=COL_HIGH, label="Extended")
    _decorate_time_axes(ax, t3, ylabel="Mean Brightness", title=v_lbl)

    # Row 3: Autonomous Termination Head P(EOS) + Δt_EOS shift markers!
    ax = fig.add_subplot(outer[3, 3])
    _plot_ensemble_band(ax, t3, a3.get("early_ramp_down", {}).get("eos", {}).get("p_eos"), color=COL_LOW, label="Early Ramp", ls="--")
    _plot_ensemble_band(ax, t3, a3.get("baseline", {}).get("eos", {}).get("p_eos"), color=COL_BASE, label="Real")
    _plot_ensemble_band(ax, t3, a3.get("extended_flattop", {}).get("eos", {}).get("p_eos"), color=COL_HIGH, label="Extended")
    ax.axhline(0.5, color=SLATE, ls=":", lw=1.0, zorder=2)

    eos_notes: list[str] = []
    t_base_eos = float(np.nanmean(a3.get("baseline", {}).get("eos", {}).get("t_eos_rel_ms", [np.nan])))
    for ak, col, short in (("early_ramp_down", COL_LOW, "Early"), ("baseline", COL_BASE, "Base"), ("extended_flattop", COL_HIGH, "Ext.")):
        t_ev = float(np.nanmean(a3.get(ak, {}).get("eos", {}).get("t_eos_rel_ms", [np.nan])))
        if math.isfinite(t_ev):
            ax.axvline(t_ev, color=col, ls=":", lw=1.2, alpha=0.85, zorder=4)
            if ak == "baseline":
                eos_notes.append(f"{short}: +{t_ev:.0f} ms")
            elif math.isfinite(t_base_eos):
                eos_notes.append(f"{short}: {t_ev - t_base_eos:+.0f} ms")
    ax.set_ylim(-0.05, 1.08)
    _decorate_time_axes(
        ax, t3, ylabel=r"$P(\mathrm{EOS})$", title="Autonomous Termination Head",
        xlabel="Lead Time from Intervention (ms)", show_xticks=True,
    )
    if eos_notes:
        _add_delta_badge(ax, "\n".join(eos_notes), loc="upper left", color=TEAL if is_fpp else NAVY)

    # Global bottom legend + provenance footnote
    handles = [
        Line2D([0], [0], color=COL_LOW, lw=2.0, ls="--", label="Cut / Down / Early Ramp-Down"),
        Line2D([0], [0], color=COL_BASE, lw=2.0, ls="-", label="Real Baseline Actuators"),
        Line2D([0], [0], color=COL_HIGH, lw=2.0, ls="-", label="Boost / Up / Extended Flattop"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.026),
        ncol=3,
        frameon=True,
        fontsize=8.6,
    )
    add_footnote(
        fig,
        f"Source: {Path(bundle_path).name} | All edits strictly external commands for t ≥ 0 ms clamped inside MAST [p01, p99] training bounds; zero conditioning-window leakage (t < 0).",
        x=0.025,
        y=0.006,
        fontsize=7.8,
    )

    out_stem = stem or f"fig8_counterfactual_{'v1' if is_fpp else 'v1_small'}"
    return save_figure(fig, Path(out_dir), out_stem, dpi=300)


def build_dual_model_comparison_figure(
    bundle_299m: Path,
    bundle_951m: Path,
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    stem: str = "fig8b_counterfactual_v1_small_vs_v1",
) -> tuple[Path, Path]:
    """Render side-by-side IGNITE-MAST-v1-Small vs IGNITE-MAST-v1 causal controllability scorecard."""
    apply_style(base_font=9.8)

    def _load_summary(p: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        if p.suffix == ".json":
            d = json.loads(p.read_text(encoding="utf-8"))
            return d.get("meta") or {}, d.get("summary") or {}, None
        d = torch.load(p, map_location="cpu", weights_only=False)
        return d.get("meta") or {}, d.get("summary") or {}, d.get("nbi_sweep")

    m299, s299, sw299 = _load_summary(bundle_299m)
    m951, s951, sw951 = _load_summary(bundle_951m)

    fig = plt.figure(figsize=(15.8, 5.6), facecolor=WHITE)
    c299 = float(s299.get("overall_controllability_score", float("nan"))) * 100.0
    c951 = float(s951.get("overall_controllability_score", float("nan"))) * 100.0
    add_header(
        fig,
        title="Quantitative Counterfactual Controllability: IGNITE-MAST-v1-Small vs. IGNITE-MAST-v1",
        subtitle=(
            f"Paired right-sign causal agreement and Signal-to-Noise Ratio (SNR) over unedited stochastic re-sample controls "
            f"(N={s951.get('n_shots', s299.get('n_shots', 0))} held-out zero-defect M8 val_report shots)"
        ),
        badge=f"v1-Small: {c299:.1f}%  |  v1: {c951:.1f}%",
        badge_color=TEAL,
        badge_bg=TINT_TEAL,
        title_y=0.968,
        subtitle_y=0.916,
        left_x=0.030,
        title_size=13.5,
        subtitle_size=9.8,
    )

    gs = gridspec.GridSpec(
        1, 3,
        figure=fig,
        left=0.052, right=0.980, top=0.785, bottom=0.165,
        width_ratios=[1.05, 1.18, 1.0],
        wspace=0.30,
    )

    # Panel A: Right-Sign Controllability by Counterfactual Family
    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="y")
    add_panel_title(ax_a, "A", "Physical Sign Agreement", "Expected causal response direction (↑ better)", pad=9, fontsize=10.8)

    exps = [
        ("nbi_heating", "NBI\nHeating"),
        ("pf_shaping", "PF / Sol.\nDrive"),
        ("gas_fueling", "Gas Puff\nFueling"),
        ("ramp_termination", "Ramp-Down\n& <EOS>"),
    ]
    x = np.arange(len(exps))
    w = 0.38
    v299 = [float((s299.get("per_experiment", {}).get(k) or {}).get("mean_right_sign_frac", 0.0)) * 100.0 for k, _ in exps]
    v951 = [float((s951.get("per_experiment", {}).get(k) or {}).get("mean_right_sign_frac", 0.0)) * 100.0 for k, _ in exps]

    b1 = ax_a.bar(x - w / 2, v299, width=w * 0.94, color=NAVY, edgecolor=WHITE, label="IGNITE-MAST-v1-Small", zorder=3)
    b2 = ax_a.bar(x + w / 2, v951, width=w * 0.94, color=TEAL, edgecolor=WHITE, label="IGNITE-MAST-v1", zorder=3)
    ax_a.axhline(50.0, color=SLATE, ls=":", lw=1.0, zorder=2)
    for bars, col in ((b1, NAVY), (b2, TEAL)):
        for b in bars:
            h = float(b.get_height())
            if math.isfinite(h):
                ax_a.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in exps], fontsize=8.5)
    ax_a.set_ylabel("Right-Sign Causal Agreement (%)", fontsize=9.2)
    ax_a.set_ylim(0.0, 114.0)
    ax_a.legend(loc="lower right", fontsize=8.0)

    # Panel B: Causal SNR vs Unedited Re-Sample Noise Floor
    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="x")
    add_panel_title(ax_b, "B", "Causal SNR vs. Stochastic Noise Floor", r"$|\Delta_{\mathrm{CF}}| / \mathrm{RMS}(\Delta_{\mathrm{noise}})$ (↑ stronger)", pad=9, fontsize=10.8)

    snr_specs = [
        ("nbi_cut", "te_ev", r"NBI Cut → Core $T_e$"),
        ("nbi_cut", "sxr_core_v", "NBI Cut → Core SXR"),
        ("pf_drive_down", "ip_ka", r"PF −25% → Plasma $I_p$"),
        ("pf_drive_up", "flux_loop_rms_wb", "PF +25% → Flux Loops"),
        ("gas_boost", "ne_1e19", r"Gas 2.5× → Core $n_e$"),
        ("gas_boost", "dalpha", r"Gas 2.5× → Div. $D_\alpha$"),
        ("early_ramp_down", "t_eos_ms", r"Early Ramp → $t_{\mathrm{EOS}}$"),
    ]

    def _get_snr(sdoc: Mapping[str, Any], arm: str, obs: str) -> float:
        val = float(((sdoc.get("per_arm", {}).get(arm) or {}).get("observables", {}).get(obs) or {}).get("causal_snr", float("nan")))
        return min(val, 50.0) if math.isfinite(val) else 0.0

    y_pos = np.arange(len(snr_specs))[::-1]
    h_bar = 0.36
    snr299 = [_get_snr(s299, a, o) for a, o, _ in snr_specs]
    snr951 = [_get_snr(s951, a, o) for a, o, _ in snr_specs]
    ax_b.barh(y_pos + h_bar / 2, snr299, height=h_bar, color=NAVY, edgecolor=WHITE, label="IGNITE-MAST-v1-Small", zorder=3)
    ax_b.barh(y_pos - h_bar / 2, snr951, height=h_bar, color=TEAL, edgecolor=WHITE, label="IGNITE-MAST-v1", zorder=3)
    ax_b.axvline(1.0, color=VERMILION, ls="--", lw=1.1, label="Noise floor (1×)", zorder=4)
    ax_b.text(1.5, -0.58, "1× noise", color=VERMILION, fontsize=7.2, fontweight="bold", ha="left", va="bottom")
    for yi, v1, v2 in zip(y_pos, snr299, snr951):
        if v1 > 0:
            ax_b.text(v1 + 0.3, yi + h_bar / 2, f"{v1:.1f}×", va="center", ha="left", fontsize=7.5, color=NAVY, fontweight="bold")
        if v2 > 0:
            ax_b.text(v2 + 0.3, yi - h_bar / 2, f"{v2:.1f}×", va="center", ha="left", fontsize=7.5, color=TEAL, fontweight="bold")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for _, _, lbl in snr_specs], fontsize=8.3)
    ax_b.set_xlabel("Causal Signal-to-Noise Ratio (× Noise Floor)", fontsize=9.0)
    ax_b.set_xlim(0.0, max(max(snr299 + snr951, default=5.0) * 1.22, 4.0))

    # Panel C: Autonomous Δt_EOS Shift (Early Ramp-Down vs Extended Flattop)
    ax_c = fig.add_subplot(gs[0, 2])
    style_axes(ax_c, grid_axis="y")
    add_panel_title(ax_c, "C", r"Autonomous Termination Shift $\Delta t_{\mathrm{EOS}}$", "Early (−125 ms) vs. Extended Flattop", pad=9, fontsize=10.8)

    def _eos_shift(sdoc: Mapping[str, Any], arm: str) -> tuple[float, float]:
        o = ((sdoc.get("per_arm", {}).get(arm) or {}).get("observables", {}).get("t_eos_ms") or {})
        m = float(o.get("mean_delta", 0.0))
        ci = o.get("delta_ci") or {}
        sd = float(ci.get("std", 0.0))
        return (m if math.isfinite(m) else 0.0), (sd if math.isfinite(sd) else 0.0)

    e299_lo, sd299_lo = _eos_shift(s299, "early_ramp_down")
    e299_hi, sd299_hi = _eos_shift(s299, "extended_flattop")
    e951_lo, sd951_lo = _eos_shift(s951, "early_ramp_down")
    e951_hi, sd951_hi = _eos_shift(s951, "extended_flattop")

    xc = np.arange(2)
    ax_c.axhline(0.0, color=INK, lw=0.9, zorder=2)
    ax_c.bar(xc - w / 2, [e299_lo, e299_hi], width=w, yerr=[sd299_lo, sd299_hi], capsize=3, color=NAVY, edgecolor=WHITE, label="IGNITE-MAST-v1-Small", zorder=3)
    ax_c.bar(xc + w / 2, [e951_lo, e951_hi], width=w, yerr=[sd951_lo, sd951_hi], capsize=3, color=TEAL, edgecolor=WHITE, label="IGNITE-MAST-v1", zorder=3)
    for xp, val, err, col in (
        (-w / 2, e299_lo, sd299_lo, NAVY), (w / 2, e951_lo, sd951_lo, TEAL),
        (1 - w / 2, e299_hi, sd299_hi, NAVY), (1 + w / 2, e951_hi, sd951_hi, TEAL),
    ):
        va = "top" if val < 0 else "bottom"
        off = -(err + 6.0) if val < 0 else (err + 6.0)
        ax_c.text(xp, val + off, f"{val:+.0f} ms", ha="center", va=va, fontsize=7.8, fontweight="bold", color=col)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["Early Ramp-Down\n(−125 ms shift)", "Extended Flattop\n(Hold flattop)"], fontsize=8.5)
    ax_c.set_ylabel(r"$\Delta t_{\mathrm{EOS}}$ vs. Baseline (ms)", fontsize=9.0)
    lo_y = max(abs(e299_lo) + sd299_lo, abs(e951_lo) + sd951_lo, 95.0) + 28.0
    ax_c.set_ylim(-lo_y, 72.0)

    add_footnote(
        fig,
        "Zero-leakage paired counterfactual evaluation: identical 100 ms conditioning seed (t < 0), Common Random Numbers across arms, and independent unedited re-sample noise-floor control.",
        x=0.030,
        y=0.020,
        fontsize=8.0,
    )
    return save_figure(fig, Path(out_dir), stem, dpi=300)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Render Figure 8 Counterfactual Actuator Perturbation figures")
    p.add_argument("--bundle", default="", help="Single-model counterfactual_traces.pt path")
    p.add_argument("--bundle-299m", default="", help="299M counterfactual_traces.pt or summary.json for dual comparison")
    p.add_argument("--bundle-951m", default="", help="951M counterfactual_traces.pt or summary.json for dual comparison")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--stem", default="", help="Optional output filename stem")
    p.add_argument("--model-label", default="", help="Optional override for model title")
    p.add_argument("--shot-nbi", type=int, default=0)
    p.add_argument("--shot-pf", type=int, default=0)
    p.add_argument("--shot-gas", type=int, default=0)
    p.add_argument("--shot-ramp", type=int, default=0)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    out_dir = Path(args.out_dir)
    did = False
    if args.bundle:
        build_single_model_figure(
            Path(args.bundle),
            out_dir=out_dir,
            stem=args.stem or None,
            shot_nbi=(args.shot_nbi or None),
            shot_pf=(args.shot_pf or None),
            shot_gas=(args.shot_gas or None),
            shot_ramp=(args.shot_ramp or None),
            model_label_override=(args.model_label or None),
        )
        did = True
    if args.bundle_299m and args.bundle_951m:
        build_dual_model_comparison_figure(
            Path(args.bundle_299m),
            Path(args.bundle_951m),
            out_dir=out_dir,
            stem=(args.stem if not args.bundle and args.stem else "fig8b_counterfactual_v1_small_vs_v1"),
        )
        did = True
    if not did:
        raise SystemExit("Provide --bundle <path> and/or both --bundle-299m and --bundle-951m.")


if __name__ == "__main__":
    main()
