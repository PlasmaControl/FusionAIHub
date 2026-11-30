#!/usr/bin/env python3
"""Evaluate IGNITE MAST v2 Phase-B dynamics rollouts, select physical checkpoint, and plot."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tokamak_foundation_model.ignite.mast.v2 import (
    actuators,
    eval_v2,
    fastts_data,
    fixed_codecs,
    frame_cache,
    impulse_metrics,
    mirnov_data,
    spectral_metrics,
    timebase,
    tokeye25,
)


def _select_medoid_rollout_for_plot(
    ckpt_path: Path,
    shot: int,
    bundle: eval_v2.V2EvalBundle,
    *,
    seeds: list[int],
    gumbel: float,
    per_modality_gumbel: dict[str, float] | None,
    allow_test: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run ``M`` discrete seeds and pick the single-seed medoid (never average spectrograms)."""
    roll_list: list[dict[str, Any]] = []
    dec_list: list[dict[str, Any]] = []
    for i, sd in enumerate(seeds):
        r = eval_v2.rollout_val_shot(
            ckpt_path,
            shot,
            k0=timebase.K0_SEED,
            horizon=timebase.N_PREDICT,
            temperature=1.0,
            gumbel=gumbel,
            per_modality_gumbel=per_modality_gumbel,
            gate=0.0,
            consensus_n=1,
            seed=sd,
            allow_test=allow_test,
            bundle=bundle,
        )
        d = eval_v2.decode_rollout_to_physical(
            r, bundle, load_raw_truth=(i == 0), load_camera=False
        )
        roll_list.append(r)
        dec_list.append(d)

    if len(dec_list) > 1:
        # Select medoid on mirnov_omv (or mirnov_cc) predicted frames
        chosen_idx = 0
        for mod in ("mirnov_omv", "mirnov_cc"):
            if mod in dec_list[0]["mirnov"]:
                k0 = int(roll_list[0]["k0"])
                n_f = int(dec_list[0]["n_frames"])
                pok = np.asarray(dec_list[0]["mirnov"][mod]["probe_ok"], dtype=bool)
                if pok.any():
                    stack = np.stack(
                        [d["mirnov"][mod]["rollout"][k0:n_f, pok] for d in dec_list], axis=0
                    )
                    chosen_idx = eval_v2.select_medoid_seed(stack)
                    break
    else:
        chosen_idx = 0

    best_r = roll_list[chosen_idx]
    best_dec = eval_v2.decode_rollout_to_physical(
        best_r, bundle, load_raw_truth=True, load_camera=True
    )
    return best_r, best_dec


def _infer_stage_label(run_dir: Path | str, explicit: str = "") -> str:
    if explicit.strip():
        return explicit.strip()
    name = Path(run_dir).name.lower()
    if "b3" in name:
        return "Stage B3"
    if "b2" in name:
        return "Stage B2"
    return "Stage B1"


def _dashboard_filename(stage_label: str) -> str:
    slug = "_".join(stage_label.strip().lower().split())
    return f"{slug}_dashboard.png" if slug else "stage_dashboard.png"


def _plot_1d_shot(
    shot: int,
    roll_res: dict[str, Any],
    dec: dict[str, Any],
    bundle: eval_v2.V2EvalBundle,
    out_path: Path,
    *,
    show_scores: bool = False,
    stage_label: str = "Stage B1",
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k0 = int(dec["k0"])
    n_f = int(dec["n_frames"])
    t0 = float(dec["t0"])
    dt_f = timebase.DT_FRAME_S
    t0_ms = t0 * 1e3
    t_seed_ms = (t0 + k0 * dt_f) * 1e3
    t_end_ms = (t0 + n_f * dt_f) * 1e3

    fast_t_ms = (t0 + (np.arange(1250 * n_f, dtype=np.float64) + 0.5) * fastts_data.MAST_FASTTS_DT) * 1e3
    mir_t_ms = (t0 + (np.arange(96 * n_f, dtype=np.float64) + 0.5) * (mirnov_data.MIRNOV_HOP / mirnov_data.MIRNOV_FS)) * 1e3
    frame_t_ms = (t0 + (np.arange(n_f, dtype=np.float64) + 0.5) * dt_f) * 1e3

    sl_t = dec["slow"]["truth"]
    sl_c = dec["slow"]["ceiling"]
    sl_r = dec["slow"]["rollout"]
    sl_fi = dec["slow"].get("frame_idx", {})
    sl_ts = dec["slow"].get("times_s", {})

    # Extract physical NBI actuator context (summary/power_nbi is index 3 in Actuators v2)
    act_tensor = roll_res["actuators_edited"][:n_f].float().cpu().numpy()
    act_manifest = bundle.manifest["actuators"]
    nbi_idx = 3
    nbi_mu = float(act_manifest["mu"][nbi_idx])
    nbi_sd = float(act_manifest["sd"][nbi_idx])
    nbi_valid = act_tensor[:, actuators.D_ACT + nbi_idx] > 0.5
    nbi_mw = np.where(nbi_valid, (act_tensor[:, nbi_idx] * nbi_sd + nbi_mu) * 1e-6, np.nan)

    def _sig_times_ms(sig: str, n_pts: int) -> np.ndarray:
        if sig in sl_ts and len(sl_ts[sig]) == n_pts:
            return np.asarray(sl_ts[sig], dtype=np.float64) * 1e3
        return np.linspace(t0_ms, t_end_ms, n_pts, endpoint=False)

    def _aligned_nrmse(
        s_ref: np.ndarray, t_ref: np.ndarray, s_pred: np.ndarray, t_pred: np.ndarray, std: float
    ) -> float:
        if std <= 0 or s_ref.size == 0 or s_pred.size == 0:
            return float("nan")
        if s_pred.shape != s_ref.shape:
            fin_p = np.isfinite(s_pred)
            if fin_p.sum() < 2:
                return float("nan")
            s_pred = np.interp(t_ref, t_pred[fin_p], s_pred[fin_p])
        fin = np.isfinite(s_ref) & np.isfinite(s_pred)
        if not fin.any():
            return float("nan")
        return float(np.sqrt(np.mean((s_pred[fin] - s_ref[fin]) ** 2)) / std)

    def _get_1d_slow(sig: str, scale: float = 1.0, reduce_ch: int | None = None):
        if sig not in sl_t:
            return None, None, None, None, None, None, float("nan"), float("nan")
        gt = np.asarray(sl_t[sig], dtype=np.float64) * scale
        ce = np.asarray(sl_c[sig], dtype=np.float64) * scale
        ro = np.asarray(sl_r[sig], dtype=np.float64) * scale
        if gt.ndim == 2:
            if reduce_ch is not None and reduce_ch < gt.shape[0]:
                gt, ce, ro = gt[reduce_ch], ce[reduce_ch], ro[reduce_ch]
            else:
                gt = np.nanmean(gt, axis=0)
                ce = np.nanmean(ce, axis=0)
                ro = np.nanmean(ro, axis=0)
        t_gt_ms = _sig_times_ms(sig, gt.shape[-1])
        t_ce_ms = _sig_times_ms(sig, ce.shape[-1])
        t_ro_ms = _sig_times_ms(sig, ro.shape[-1])
        std = bundle.signal_stds.get(sig, 1.0) * scale
        fi = sl_fi.get(sig)
        if fi is not None and len(fi) == len(gt) == len(ce) == len(ro):
            m = (np.asarray(fi) >= k0) & (np.asarray(fi) < n_f)
            s_gt, s_ce, s_ro = gt[m], ce[m], ro[m]
            ts_g, ts_c, ts_r = t_gt_ms[m], t_ce_ms[m], t_ro_ms[m]
        else:
            m_g = t_gt_ms >= t_seed_ms
            m_c = t_ce_ms >= t_seed_ms
            m_r = t_ro_ms >= t_seed_ms
            s_gt, s_ce, s_ro = gt[m_g], ce[m_c], ro[m_r]
            ts_g, ts_c, ts_r = t_gt_ms[m_g], t_ce_ms[m_c], t_ro_ms[m_r]
        r_nrmse = _aligned_nrmse(s_gt, ts_g, s_ro, ts_r, std)
        c_nrmse = _aligned_nrmse(s_gt, ts_g, s_ce, ts_c, std)
        return t_gt_ms, gt, t_ce_ms, ce, t_ro_ms, ro, r_nrmse, c_nrmse

    panels: list[tuple[str, Any]] = [
        (r"$I_p$ (kA)", ("slow", "summary-ip", 1e-3, None)),
        (r"$\bar{n}_e L$ ($10^{19}\,\mathrm{m}^{-2}$)", ("slow", "interferometer-n_e_line", 1e-19, None)),
        (r"$D_\alpha$ (V)", ("fastts", "dalpha", 1.0)),
        (r"$\beta_p$", ("slow", "equilibrium-beta_pol", 1.0, None)),
        (r"$q_{95}$", ("slow", "equilibrium-q95", 1.0, None)),
        (r"$T_e$ core (keV)", ("slow", "thomson_scattering-t_e", 1e-3, 60)),
        ("SXR Upper (V)", ("fastts", "sxr_upper", 1.0)),
        ("SXR Lower (V)", ("fastts", "sxr_lower", 1.0)),
        (r"$\kappa$", ("slow", "equilibrium-elongation", 1.0, None)),
        (r"$\Psi_{\mathrm{loop}}$ (Wb)", ("slow", "magnetics-flux_loop_flux", 1.0, None)),
        ("Mirnov OMV\n(mean log10)", ("mirnov", "mirnov_omv")),
        (r"$P_{\mathrm{NBI}}$ (MW, ctx)", ("nbi",)),
    ]

    fig, axes = plt.subplots(len(panels), 1, figsize=(11.0, 1.45 * len(panels) + 1.0), sharex=True)
    for idx, (ax, (ylabel, spec)) in enumerate(zip(axes, panels)):
        ax.axvspan(t0_ms, t_seed_ms, color="#DCE9F5", alpha=0.65, zorder=0)
        ax.axvline(t_seed_ms, color="0.35", ls="--", lw=0.9, zorder=4)
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylabel(ylabel, fontsize=8.5)

        kind = spec[0]
        ann = ""
        if kind == "slow":
            _, sig, scale, ch = spec
            t_gt_ms, gt, t_ce_ms, ce, t_ro_ms, ro, rn, cn = _get_1d_slow(sig, scale, ch)
            if gt is not None and np.isfinite(gt).any():
                ax.plot(t_gt_ms, gt, color="#111111", lw=1.3, label="Truth", zorder=2)
                ax.plot(t_ce_ms, ce, color="0.52", lw=1.0, ls="--", label="Ceiling", zorder=3)
                ax.plot(t_ro_ms, ro, color="#D62728", lw=1.1, alpha=0.9, label="Rollout", zorder=4)
                if show_scores and math.isfinite(rn):
                    ann = f"roll {rn:.3f} | ceil {cn:.3f}"
            else:
                ax.set_facecolor("0.94")
                ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.45", fontsize=8)
        elif kind == "fastts":
            _, mod, scale = spec
            if mod in dec["fastts"]:
                fe = dec["fastts"][mod]
                h_idx = fe["healthy_idx"]
                # Pick highest-variance healthy chord
                gt_h = np.transpose(fe["truth"][:, h_idx, :], (1, 0, 2)).reshape(len(h_idx), -1)
                ce_h = np.transpose(fe["ceiling"][:, h_idx, :], (1, 0, 2)).reshape(len(h_idx), -1)
                ro_h = np.transpose(fe["rollout"][:, h_idx, :], (1, 0, 2)).reshape(len(h_idx), -1)
                vars_ch = np.nanvar(gt_h, axis=1)
                best_i = int(np.nanargmax(vars_ch)) if np.isfinite(vars_ch).any() else 0
                ax.plot(fast_t_ms, gt_h[best_i] * scale, color="#111111", lw=0.8, alpha=0.85, label="Truth")
                ax.plot(fast_t_ms, ce_h[best_i] * scale, color="0.52", lw=0.7, ls="--", alpha=0.8, label="Ceiling")
                ax.plot(fast_t_ms, ro_h[best_i] * scale, color="#D62728", lw=0.75, alpha=0.85, label="Rollout")
                ann = f"ch {int(h_idx[best_i])}"
            else:
                ax.set_facecolor("0.94")
                ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.45", fontsize=8)
        elif kind == "mirnov":
            _, mod = spec
            if mod in dec["mirnov"]:
                me = dec["mirnov"][mod]
                pok = np.flatnonzero(me["probe_ok"])
                p_idx = int(pok[0]) if pok.size > 0 else 0
                gt_m = np.transpose(me["truth"][:, p_idx], (1, 0, 2)).reshape(256, -1).mean(axis=0)
                ce_m = np.transpose(me["ceiling"][:, p_idx], (1, 0, 2)).reshape(256, -1).mean(axis=0)
                ro_m = np.transpose(me["rollout"][:, p_idx], (1, 0, 2)).reshape(256, -1).mean(axis=0)
                ax.plot(mir_t_ms, gt_m, color="#111111", lw=0.9, label="Truth")
                ax.plot(mir_t_ms, ce_m, color="0.52", lw=0.8, ls="--", label="Ceiling")
                ax.plot(mir_t_ms, ro_m, color="#D62728", lw=0.85, alpha=0.9, label="Rollout")
                ann = f"probe {p_idx}"
            else:
                ax.set_facecolor("0.94")
                ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.45", fontsize=8)
        elif kind == "nbi":
            if np.isfinite(nbi_mw).any():
                ax.plot(frame_t_ms, nbi_mw, color="#1F77B4", lw=1.4, label="Actuator (ctx)")
            else:
                ax.set_facecolor("0.94")
                ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.45", fontsize=8)

        if ann:
            ax.text(
                0.995, 0.92, ann, transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, color="0.2",
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8),
            )
        if idx == 0:
            ax.legend(loc="upper left", ncol=3, fontsize=8, frameon=True, framealpha=0.85, edgecolor="none")

    axes[-1].set_xlim(t0_ms, t_end_ms)
    axes[-1].set_xlabel("Time (ms)", fontsize=9.5)
    fig.suptitle(
        f"MAST v2 (25 ms) Shot {shot} — {stage_label} Rollout (t0={dec.get('t0', 0)*1e3:.1f} ms, "
        f"step={roll_res['step']}, k0={k0} [100 ms], F={n_f} [{n_f*25} ms], g=3, T=1.0)",
        fontsize=10.5,
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def _plot_2d_shot(
    shot: int,
    roll_res: dict[str, Any],
    dec: dict[str, Any],
    bundle: eval_v2.V2EvalBundle,
    out_path: Path,
    *,
    show_scores: bool = False,
    stage_label: str = "Stage B1",
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k0 = int(dec["k0"])
    n_f = int(dec["n_frames"])
    t0 = float(dec["t0"])
    t0_ms = t0 * 1e3
    t_seed_ms = (t0 + k0 * timebase.DT_FRAME_S) * 1e3
    t_end_ms = (t0 + n_f * timebase.DT_FRAME_S) * 1e3

    cols = ["truth", "ceiling", "rollout", "persistence"]
    titles = {
        "truth": "Ground Truth",
        "ceiling": "Tokenizer Ceiling",
        "rollout": f"25 ms Rollout (step {roll_res['step']}, medoid, g=3)",
        "persistence": "Persistence",
    }

    row_specs = [
        ("mirnov_omv", "spec", "Mirnov OMV"),
        ("mirnov_cc", "spec", "Mirnov CC"),
        ("dalpha", "trace", "D-alpha (V)"),
        ("sxr_upper", "img", "SXR Upper (V)"),
        ("sxr_lower", "img", "SXR Lower (V)"),
        ("thomson_te", "img", "Thomson Te (keV)"),
        ("thomson_ne", "img", "Thomson ne (1e19)"),
    ]

    fig, axes = plt.subplots(
        len(row_specs), 4, figsize=(18.5, 2.2 * len(row_specs) + 0.8),
        squeeze=False, layout="constrained",
    )

    fast_t_ms = (t0 + (np.arange(1250 * n_f, dtype=np.float64) + 0.5) * fastts_data.MAST_FASTTS_DT) * 1e3
    slow_t_ms = (t0 + (np.arange(5 * n_f, dtype=np.float64) + 0.5) * 0.005) * 1e3

    for r_i, (key_name, kind, label) in enumerate(row_specs):
        if kind == "spec":
            if key_name not in dec["mirnov"]:
                for c_i in range(4):
                    ax = axes[r_i, c_i]
                    ax.set_facecolor("0.92")
                    ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.4")
                    ax.set_xlim(t0_ms, t_end_ms)
                axes[r_i, 0].set_ylabel(label, fontsize=9)
                continue
            me = dec["mirnov"][key_name]
            pok = np.flatnonzero(me["probe_ok"])
            p_idx = int(pok[0]) if pok.size > 0 else 0
            imgs = {
                ck: np.transpose(me[ck][:, p_idx], (1, 0, 2)).reshape(256, -1)
                for ck in cols
            }
            fin = imgs["truth"][np.isfinite(imgs["truth"])]
            vmin, vmax = np.percentile(fin, [1.0, 99.5]) if fin.size else (-10.0, 0.0)
            cmap = matplotlib.colormaps["magma"].with_extremes(bad="0.8")
            extent = (t0_ms, t_end_ms, 0.0, 250.0)
            im = None
            for c_i, ck in enumerate(cols):
                ax = axes[r_i, c_i]
                im = ax.imshow(
                    np.ma.masked_invalid(imgs[ck]), aspect="auto", origin="lower",
                    extent=extent, vmin=vmin, vmax=vmax, cmap=cmap, interpolation="antialiased",
                )
                if ck in ("rollout", "persistence"):
                    ax.axvline(t_seed_ms, color="#00E5FF", ls="--", lw=1.1)
                    if show_scores and bundle.tokeye_model is not None and n_f > k0:
                        agree = tokeye25.mode_agreement_25ms(
                            bundle.tokeye_model,
                            imgs["truth"][:, k0 * 96 :],
                            imgs[ck][:, k0 * 96 :],
                            is_log10=True, has_dc=False, device=str(bundle.device),
                        )
                        f1_v = agree.get("f1", float("nan"))
                        txt = f"TokEye F1 {f1_v:.3f}" if math.isfinite(f1_v) else "TokEye n/a"
                        ax.text(0.98, 0.94, txt, transform=ax.transAxes, ha="right", va="top",
                                fontsize=7.5, color="white", bbox=dict(fc="black", alpha=0.6, ec="none", pad=1.5))
            fig.colorbar(im, ax=axes[r_i, :].tolist(), fraction=0.012, pad=0.004).set_label("log10 P", fontsize=7.5)
            axes[r_i, 0].set_ylabel(f"{label}\nch{p_idx} (kHz)", fontsize=8.5)
        elif kind == "trace":
            if key_name not in dec["fastts"]:
                for c_i in range(4):
                    axes[r_i, c_i].set_facecolor("0.92")
                axes[r_i, 0].set_ylabel(label, fontsize=8.5)
                continue
            fe = dec["fastts"][key_name]
            h_idx = fe["healthy_idx"]
            traces = {
                ck: np.transpose(fe[ck][:, h_idx, :], (1, 0, 2)).reshape(len(h_idx), -1)
                for ck in cols
            }
            best_ch = int(np.nanargmax(np.nanvar(traces["truth"], axis=1)))
            gt_line = traces["truth"][best_ch]
            y0, y1 = np.nanpercentile(gt_line, [0.2, 99.8]) if np.isfinite(gt_line).any() else (-1.0, 1.0)
            pad = 0.1 * max(1e-6, y1 - y0)
            for c_i, ck in enumerate(cols):
                ax = axes[r_i, c_i]
                if ck != "truth":
                    ax.plot(fast_t_ms, gt_line, color="0.75", lw=0.7)
                clr = {"truth": "#111111", "ceiling": "#4C72B0", "rollout": "#D62728", "persistence": "#2CA02C"}[ck]
                ax.plot(fast_t_ms, traces[ck][best_ch], color=clr, lw=0.8)
                ax.set_ylim(y0 - pad, y1 + pad)
                ax.set_xlim(t0_ms, t_end_ms)
                ax.grid(alpha=0.25, lw=0.5)
                if ck in ("rollout", "persistence"):
                    ax.axvline(t_seed_ms, color="#00E5FF", ls="--", lw=1.1)
                    if show_scores:
                        imp = impulse_metrics.evaluate_impulse_suite(
                            traces[ck][:, k0 * 1250 :], traces["truth"][:, k0 * 1250 :]
                        )
                        f1_v = imp.get("burst_timing_f1", float("nan"))
                        ss_v = imp.get("fastts_ssim_contrast", float("nan"))
                        txt = f"ELM F1 {f1_v:.2f} | SSIM {ss_v:.2f}" if math.isfinite(f1_v) else f"SSIM {ss_v:.2f}"
                        ax.text(0.98, 0.94, txt, transform=ax.transAxes, ha="right", va="top",
                                fontsize=7.5, color="white", bbox=dict(fc="black", alpha=0.6, ec="none", pad=1.5))
            axes[r_i, 0].set_ylabel(f"{label}\nch {int(h_idx[best_ch])}", fontsize=8.5)
        else:
            if key_name in dec["fastts"]:
                fe = dec["fastts"][key_name]
                h_idx = fe["healthy_idx"]
                imgs = {
                    ck: np.transpose(fe[ck][:, h_idx, :], (1, 0, 2)).reshape(len(h_idx), -1)
                    for ck in cols
                }
                cmap_name = "inferno"
                unit_lbl = "V"
                y_lbl = f"{label}\nhealthy chords"
            else:
                sig_name = fixed_codecs.THOMSON_TE_SIGNAL if key_name == "thomson_te" else fixed_codecs.THOMSON_NE_SIGNAL
                scale = 1e-3 if key_name == "thomson_te" else 1e-19
                unit_lbl = "keV" if key_name == "thomson_te" else "1e19 m^-3"
                mod_key = key_name
                if not bool(dec["present"].get(mod_key, True)) or sig_name not in dec["slow"]["truth"]:
                    for c_i in range(4):
                        axes[r_i, c_i].set_facecolor("0.92")
                        axes[r_i, c_i].text(0.5, 0.5, "not recorded", transform=axes[r_i, c_i].transAxes, ha="center", va="center", color="0.4")
                        axes[r_i, c_i].set_xlim(t0_ms, t_end_ms)
                    axes[r_i, 0].set_ylabel(label, fontsize=8.5)
                    continue
                imgs = {ck: np.asarray(dec["slow"][ck][sig_name], dtype=np.float64) * scale for ck in cols}
                cmap_name = "viridis"
                y_lbl = f"{label}\nchannel"

            fin = imgs["truth"][np.isfinite(imgs["truth"])]
            vmin, vmax = np.percentile(fin, [1.0, 99.5]) if fin.size else (0.0, 1.0)
            if vmax <= vmin:
                vmax = vmin + 1e-6
            cmap = matplotlib.colormaps[cmap_name].with_extremes(bad="0.8")
            extent = (t0_ms, t_end_ms, -0.5, imgs["truth"].shape[0] - 0.5)
            im = None
            for c_i, ck in enumerate(cols):
                ax = axes[r_i, c_i]
                im = ax.imshow(
                    np.ma.masked_invalid(imgs[ck]), aspect="auto", origin="lower",
                    extent=extent, vmin=vmin, vmax=vmax, cmap=cmap, interpolation="nearest",
                )
                if ck in ("rollout", "persistence"):
                    ax.axvline(t_seed_ms, color="#00E5FF", ls="--", lw=1.1)
            fig.colorbar(im, ax=axes[r_i, :].tolist(), fraction=0.012, pad=0.004).set_label(unit_lbl, fontsize=7.5)
            axes[r_i, 0].set_ylabel(y_lbl, fontsize=8.5)

        for c_i, ck in enumerate(cols):
            if r_i == 0:
                axes[r_i, c_i].set_title(titles[ck], fontsize=10)
            if r_i == len(row_specs) - 1:
                axes[r_i, c_i].set_xlabel("Time (ms)", fontsize=9)

    fig.suptitle(
        f"MAST v2 (25 ms) Shot {shot} — {stage_label} 2D Rollout Comparison (k0={k0} cyan line, F={n_f} [{n_f*25} ms])",
        fontsize=11,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def _plot_camera_shot(
    shot: int,
    roll_res: dict[str, Any],
    dec: dict[str, Any],
    out_png: Path,
    out_gif: Path,
    *,
    stage_label: str = "Stage B1",
) -> tuple[Path | None, Path | None]:
    cam = dec.get("camera")
    if not cam or not cam.get("present"):
        return None, None
    fin_u = cam["truth_u"][np.isfinite(cam["truth_u"])]
    cam["u_std"] = float(np.std(fin_u)) if fin_u.size > 0 else 1.0
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.animation as animation
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    truth = np.asarray(cam["truth"], dtype=np.float32)
    ceil = np.asarray(cam["ceiling"], dtype=np.float32)
    roll = np.asarray(cam["rollout"], dtype=np.float32)
    present_idx = np.flatnonzero(np.asarray(cam["frame_valid"], dtype=bool))
    if present_idx.size == 0:
        return None, None
    times_ms = np.asarray(cam["times_s"], dtype=np.float64) * 1e3

    vals = np.maximum(truth[present_idx], 1.0)
    fin = vals[np.isfinite(vals)]
    vmin, vmax = np.percentile(fin, [1.0, 99.5]) if fin.size else (1.0, 4096.0)
    vmin = max(1.0, float(vmin))
    vmax = max(vmin * 2.0, float(vmax))
    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)
    cmap = matplotlib.colormaps["inferno"].with_extremes(bad="0.25")

    row_keys = ["truth", "ceiling", "rollout"]
    row_labels = {"truth": "Truth", "ceiling": "Ceiling", "rollout": f"Rollout (s{roll_res['step']})"}
    imgs = {"truth": truth, "ceiling": ceil, "rollout": roll}

    k_cols = min(6, int(present_idx.size))
    sel_frames = present_idx[np.linspace(0, present_idx.size - 1, k_cols).round().astype(int)]
    fig, axes = plt.subplots(3, k_cols, figsize=(2.4 * k_cols + 0.8, 6.6), squeeze=False, layout="constrained")
    im = None
    for r_i, rk in enumerate(row_keys):
        for c_i, fi in enumerate(sel_frames):
            ax = axes[r_i, c_i]
            arr = np.where(np.isfinite(imgs[rk][fi]), np.maximum(imgs[rk][fi], 1.0), np.nan)
            im = ax.imshow(np.ma.masked_invalid(arr), cmap=cmap, norm=norm, aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                ax.set_title(f"f={int(fi)} ({times_ms[fi]:.0f} ms)", fontsize=8.5)
            if c_i == 0:
                ax.set_ylabel(row_labels[rk], fontsize=9)
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.01).set_label("counts (log)", fontsize=8)
    fig.suptitle(f"MAST v2 (25 ms) Shot {shot} — {stage_label} Camera Evolution (k0={dec['k0']})", fontsize=10)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)

    # 10 fps GIF
    fig_g, axes_g = plt.subplots(1, 3, figsize=(10.2, 3.1), squeeze=False, layout="constrained")
    ims_g = []
    f0 = int(present_idx[0])
    for c_i, rk in enumerate(row_keys):
        ax = axes_g[0, c_i]
        arr0 = np.where(np.isfinite(imgs[rk][f0]), np.maximum(imgs[rk][f0], 1.0), np.nan)
        imc = ax.imshow(np.ma.masked_invalid(arr0), cmap=cmap, norm=norm, aspect="equal")
        ax.set_title(row_labels[rk], fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ims_g.append(imc)
    title_g = fig_g.suptitle(f"MAST shot {shot} f={f0} ({times_ms[f0]:.0f} ms)", fontsize=10)

    def _update(i: int):
        fi = int(present_idx[i])
        for imc, rk in zip(ims_g, row_keys):
            arr = np.where(np.isfinite(imgs[rk][fi]), np.maximum(imgs[rk][fi], 1.0), np.nan)
            imc.set_data(np.ma.masked_invalid(arr))
        title_g.set_text(f"MAST shot {shot} f={fi} ({times_ms[fi]:.0f} ms)")
        return [*ims_g, title_g]

    anim = animation.FuncAnimation(fig_g, _update, frames=len(present_idx), interval=100, blit=False)
    anim.save(str(out_gif), writer=animation.PillowWriter(fps=10))
    plt.close(fig_g)
    return out_png, out_gif


def _plot_dashboard(
    scorecard: dict[str, Any],
    out_path: Path,
    *,
    stage_label: str = "Stage B1",
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(16.0, 9.0), layout="constrained")
    omv = scorecard["mirnov"]["omv"]
    cc = scorecard["mirnov"]["cc"]

    def _v(sec: dict, key: str, default: float = 0.0) -> float:
        val = sec.get(key)
        return float(val) if val is not None and math.isfinite(float(val)) else default

    # Panel A: JTFS-KAD (log scale)
    ax = axs[0, 0]
    cats = ["Real Floor", "v2 Rollout", "Persistence", "Blurred GT", "Time-Shuf"]
    omv_k = [_v(omv.get("real_split_ab", {}), "jtfs_kad", 1.0), _v(omv["rollout"], "jtfs_kad"), _v(omv["persistence"], "jtfs_kad"), _v(omv.get("blurred_gt", {}), "jtfs_kad"), _v(omv.get("time_shuffled_gt", {}), "jtfs_kad")]
    cc_k = [_v(cc.get("real_split_ab", {}), "jtfs_kad", 1.0), _v(cc["rollout"], "jtfs_kad"), _v(cc["persistence"], "jtfs_kad"), _v(cc.get("blurred_gt", {}), "jtfs_kad"), _v(cc.get("time_shuffled_gt", {}), "jtfs_kad")]
    x = np.arange(len(cats))
    ax.bar(x - 0.18, np.maximum(omv_k, 1e-3), 0.35, label="Mirnov OMV", color="#1F77B4")
    ax.bar(x + 0.18, np.maximum(cc_k, 1e-3), 0.35, label="Mirnov CC", color="#FF7F0E")
    ax.set_yscale("log")
    ax.set_xticks(x, cats, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("JTFS-KAD (lower = better)")
    ax.set_title("(A) Wavelet-Scattering JTFS-KAD")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)

    # Panel B: PRDC Fidelity & Diversity
    ax = axs[0, 1]
    labels_b = ["OMV Fid", "OMV Div", "CC Fid", "CC Div"]
    roll_b = [_v(omv["rollout"], "prdc_fidelity"), _v(omv["rollout"], "prdc_diversity"), _v(cc["rollout"], "prdc_fidelity"), _v(cc["rollout"], "prdc_diversity")]
    pers_b = [_v(omv["persistence"], "prdc_fidelity"), _v(omv["persistence"], "prdc_diversity"), _v(cc["persistence"], "prdc_fidelity"), _v(cc["persistence"], "prdc_diversity")]
    xb = np.arange(len(labels_b))
    ax.bar(xb - 0.18, roll_b, 0.35, label="v2 Rollout", color="#2CA02C")
    ax.bar(xb + 0.18, pers_b, 0.35, label="Persistence", color="0.6")
    ax.set_xticks(xb, labels_b, fontsize=8.5)
    ax.set_ylabel("Score (higher -> 1.0)")
    ax.set_title("(B) PRDC Fidelity & Diversity (k=5)")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)

    # Panel C: 2D Sharpness & Time Variogram VS-0.5
    ax = axs[0, 2]
    labels_c = ["OMV Sharp2D", "CC Sharp2D", "OMV VS-0.5", "CC VS-0.5"]
    roll_c = [_v(omv["rollout"], "sharpness_2d_ratio"), _v(cc["rollout"], "sharpness_2d_ratio"), _v(omv["rollout"], "vs_05"), _v(cc["rollout"], "vs_05")]
    shuf_c = [_v(omv.get("blurred_gt", {}), "sharpness_2d_ratio"), _v(cc.get("blurred_gt", {}), "sharpness_2d_ratio"), _v(omv.get("time_shuffled_gt", {}), "vs_05"), _v(cc.get("time_shuffled_gt", {}), "vs_05")]
    xc = np.arange(len(labels_c))
    ax.bar(xc - 0.18, roll_c, 0.35, label="v2 Rollout", color="#9467BD")
    ax.bar(xc + 0.18, shuf_c, 0.35, label="Blur / Shuf Sanity", color="0.6")
    ax.axhline(1.0, color="#111111", ls="--", lw=0.8)
    ax.set_xticks(xc, labels_c, rotation=15, ha="right", fontsize=8.5)
    ax.set_title("(C) 2D Sharpness (ideal 1.0) & Time VS-0.5")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)

    # Panel D: Lead-time VRMSE across 25..max_lead_ms
    ax = axs[1, 0]
    max_lead_frames = 0
    for sec, name, clr in ((omv, "OMV Rollout", "#1F77B4"), (cc, "CC Rollout", "#FF7F0E")):
        vcurve = sec["rollout"].get("vrmse_vs_lead", [])
        pcurve = sec["persistence"].get("vrmse_vs_lead", [])
        if vcurve:
            max_lead_frames = max(max_lead_frames, len(vcurve))
            t_lead = (np.arange(len(vcurve)) + 1) * 25.0
            ax.plot(t_lead, vcurve, "o-", ms=3, color=clr, label=name)
        if pcurve:
            max_lead_frames = max(max_lead_frames, len(pcurve))
            t_lead = (np.arange(len(pcurve)) + 1) * 25.0
            ax.plot(t_lead, pcurve, "--", lw=1.0, color=clr, alpha=0.6, label=f"{name[:3]} Pers")
    ax.set_xlabel("Lead Time (ms)")
    ax.set_ylabel("VRMSE")
    max_lead_ms = int(max_lead_frames * 25)
    ax.set_title(
        f"(D) Lead-Time VRMSE Drift (25\u2013{max_lead_ms} ms)"
        if max_lead_ms > 0
        else "(D) Lead-Time VRMSE Drift"
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)

    # Panel E: TokEye F1 vs stage2r & Persistence
    ax = axs[1, 1]
    labels_e = ["OMV Pers", "OMV r9", "OMV v2", "CC Pers", "CC r9", "CC v2"]
    vals_e = [
        _v(omv["persistence"], "f1"), eval_v2.STAGE2R_REFERENCE["r9"]["omv_f1"], _v(omv["rollout"], "f1"),
        _v(cc["persistence"], "f1"), eval_v2.STAGE2R_REFERENCE["r9"]["cc_f1"], _v(cc["rollout"], "f1"),
    ]
    clrs_e = ["0.65", "#AEC7E8", "#1F77B4", "0.65", "#FFBB78", "#FF7F0E"]
    ax.bar(np.arange(len(labels_e)), vals_e, color=clrs_e)
    ax.set_xticks(np.arange(len(labels_e)), labels_e, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("TokEye Mode-Mask F1")
    ax.set_title("(E) TokEye Mode F1 vs Persistence & stage2r r9")
    ax.grid(alpha=0.25, axis="y")

    # Panel F: D-alpha & SXR Impulse F1 + 1D SSIM Contrast
    ax = axs[1, 2]
    imp_mods = ["dalpha", "sxr_upper", "sxr_lower"]
    v2_f1 = [_v(scorecard["impulse"].get(m, {}).get("v2", {}), "burst_timing_f1") for m in imp_mods]
    pe_f1 = [_v(scorecard["impulse"].get(m, {}).get("persistence", {}), "burst_timing_f1") for m in imp_mods]
    xf = np.arange(len(imp_mods))
    ax.bar(xf - 0.18, v2_f1, 0.35, label="v2 Rollout F1", color="#D62728")
    ax.bar(xf + 0.18, pe_f1, 0.35, label="Persistence F1", color="0.6")
    ax.set_xticks(xf, imp_mods, fontsize=8.5)
    ax.set_ylabel("Burst Timing F1")
    ax.set_title("(F) FastTS ELM/MHD Burst Timing F1")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)

    fig.suptitle(
        f"IGNITE MAST v2 (25 ms) — {stage_label} Evaluation Dashboard (step {scorecard.get('step')}, "
        f"{len(scorecard.get('shots', []))} val shots, M={len(scorecard.get('seeds', []))} seeds)",
        fontsize=12,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("MAST v2 Phase-B rollout evaluation, physical selection, and plots")
    p.add_argument("--run-dir", default="/models/intermediate/mast/v2_25ms/runs/stage_b1_d512")
    p.add_argument("--stage-label", default="")
    p.add_argument("--ckpt", default="")
    p.add_argument("--select-best", action="store_true")
    p.add_argument("--best-alias", default="")
    p.add_argument("--cache-dir", default=str(eval_v2.DEFAULT_CACHE_DIR))
    p.add_argument("--codecs-dir", default=str(eval_v2.DEFAULT_CODECS_DIR))
    p.add_argument("--out-eval", default="/models/intermediate/mast/v2_25ms/eval/stage_b1_scorecard.json")
    p.add_argument("--out-gumbel", default="/models/intermediate/mast/v2_25ms/eval/gumbel_comparison.json")
    p.add_argument("--also-save-run-gumbel", action="store_true")
    p.add_argument("--out-plots", default="/models/intermediate/mast/v2_25ms/plots/stage_b1")
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--allow-test-final-eval", action="store_true")
    p.add_argument("--n-shots", type=int, default=24)
    p.add_argument("--select-n-shots", type=int, default=12)
    p.add_argument("--seeds", default="0,1,2,3")
    p.add_argument("--gumbel", type=float, default=3.0)
    p.add_argument("--per-modality-gumbel-json", default="")
    p.add_argument("--skip-gumbel-ablation", action="store_true")
    p.add_argument("--skip-plots", action="store_true")
    p.add_argument("--plots-only", action="store_true", help="Re-render plots from an existing checkpoint/scorecard without re-running selection or cohort eval")
    p.add_argument("--show_scores", action="store_true", help="Overlay numeric metric boxes on rollout plot panels (off by default)")
    p.add_argument("--plot-shots", default=",".join(str(s) for s in eval_v2.HERO_VAL_SHOTS))
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    allow_test = args.split == "test"
    if allow_test and not args.allow_test_final_eval:
        raise SystemExit("Refusing --split test without --allow-test-final-eval")

    run_dir = Path(args.run_dir)
    stage_label = _infer_stage_label(run_dir, args.stage_label)
    best_alias = args.best_alias.strip() if args.best_alias.strip() else f"{'_'.join(stage_label.lower().split())}_best.pt"
    cache_dir = Path(args.cache_dir)
    if cache_dir == eval_v2.DEFAULT_CACHE_DIR and (run_dir / "config.json").is_file():
        try:
            run_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            if run_cfg.get("cache_dir"):
                cand_cdir = Path(str(run_cfg["cache_dir"]))
                if (cand_cdir / "_codec_manifest.json").is_file():
                    cache_dir = cand_cdir
        except Exception:
            pass
    codecs_dir = Path(args.codecs_dir)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    pmg_map: dict[str, float] | None = None
    if args.per_modality_gumbel_json.strip():
        s = args.per_modality_gumbel_json.strip()
        pmg_map = json.loads(s) if s.startswith("{") else json.loads(Path(s).read_text(encoding="utf-8"))

    ckpt_path: Path
    if args.select_best and not args.plots_only:
        sel_shots = eval_v2.curate_eval_val_cohort(cache_dir, n_shots=args.select_n_shots)
        sel_doc = eval_v2.select_best_physical_checkpoint(
            run_dir,
            val_shots=sel_shots,
            cache_dir=cache_dir,
            codecs_dir=codecs_dir,
            n_shots=args.select_n_shots,
            best_alias=best_alias or None,
            device=args.device,
        )
        ckpt_path = Path(sel_doc["best_ckpt"])
        print(
            f"[v2_eval_rollout] selected step={sel_doc['selected_step']} "
            f"(val_loss_min_step={sel_doc['val_loss_min_step']}, "
            f"S_phys={sel_doc['best_physical_score']:.4f}) -> {ckpt_path}",
            flush=True,
        )
    elif args.ckpt:
        ckpt_path = Path(args.ckpt)
    else:
        for cand in ("best_physical.pt", "stage_b3_best.pt", "stage_b2_best.pt", "stage_b1_best.pt", "dynamics_latest.pt"):
            if (run_dir / cand).is_file():
                ckpt_path = run_dir / cand
                break
        else:
            raise FileNotFoundError(f"No checkpoint found in {run_dir}")

    bundle = eval_v2.load_v2_model_and_codecs(
        ckpt_path,
        cache_dir=cache_dir,
        codecs_dir=codecs_dir,
        device=args.device,
        load_tokeye=True,
        load_camera=True,
    )

    if allow_test:
        eval_shots = [int(s) for s in bundle.splits["test"] if (cache_dir / f"{s}.pt").is_file()][: args.n_shots]
    else:
        eval_shots = eval_v2.curate_eval_val_cohort(cache_dir, n_shots=args.n_shots)

    out_eval = Path(args.out_eval)
    if args.plots_only:
        if not out_eval.is_file():
            raise FileNotFoundError(f"--plots-only requires existing scorecard at {out_eval}")
        scorecard = json.loads(out_eval.read_text(encoding="utf-8"))
    else:
        if not args.skip_gumbel_ablation and not allow_test:
            cmp_doc = eval_v2.compare_gumbel_configs(
                ckpt_path,
                val_shots=eval_shots[: min(16, len(eval_shots))],
                per_modality_map=pmg_map,
                seeds=seeds,
                out_path=args.out_gumbel,
                bundle=bundle,
            )
            if args.also_save_run_gumbel and Path(args.out_gumbel).resolve() != (run_dir / "gumbel_comparison.json").resolve():
                frame_cache.save_json_atomic(cmp_doc, run_dir / "gumbel_comparison.json", indent=2)
            print(
                f"[v2_eval_rollout] gumbel ablation winner={cmp_doc['winner']} -> {args.out_gumbel}",
                flush=True,
            )

        scorecard = eval_v2.evaluate_rollout_cohort(
            ckpt_path,
            val_shots=eval_shots,
            seeds=seeds,
            gumbel=float(args.gumbel),
            per_modality_gumbel=pmg_map,
            include_onestep=True,
            include_sanity=True,
            allow_test=allow_test,
            bundle=bundle,
        )
        frame_cache.save_json_atomic(scorecard, out_eval, indent=2)
        md_path = out_eval.with_suffix(".md")
        md_path.write_text(eval_v2.format_scorecard_markdown(scorecard), encoding="utf-8")
        print(f"[v2_eval_rollout] scorecard -> {out_eval} & {md_path}", flush=True)

    if not args.skip_plots:
        plots_dir = Path(args.out_plots)
        plots_dir.mkdir(parents=True, exist_ok=True)
        _plot_dashboard(scorecard, plots_dir / _dashboard_filename(stage_label), stage_label=stage_label)

        plot_shots = [int(s.strip()) for s in args.plot_shots.split(",") if s.strip()]
        for sh in plot_shots:
            if not allow_test and sh in set(bundle.splits["test"]):
                raise ValueError(f"Plot shot {sh} is in test split!")
            if not (cache_dir / f"{sh}.pt").is_file():
                continue
            r_med, dec_med = _select_medoid_rollout_for_plot(
                ckpt_path, sh, bundle, seeds=seeds, gumbel=float(args.gumbel),
                per_modality_gumbel=pmg_map, allow_test=allow_test,
            )
            _plot_1d_shot(
                sh, r_med, dec_med, bundle, plots_dir / f"rollout_1d_{sh}.png",
                show_scores=bool(args.show_scores),
                stage_label=stage_label,
            )
            _plot_2d_shot(
                sh, r_med, dec_med, bundle, plots_dir / f"rollout_2d_{sh}.png",
                show_scores=bool(args.show_scores),
                stage_label=stage_label,
            )
            _plot_camera_shot(
                sh, r_med, dec_med,
                plots_dir / f"rollout_camera_{sh}.png",
                plots_dir / f"rollout_camera_{sh}.gif",
                stage_label=stage_label,
            )
            print(f"[v2_eval_rollout] rendered plots for shot {sh} -> {plots_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
