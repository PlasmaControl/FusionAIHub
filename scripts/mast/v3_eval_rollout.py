#!/usr/bin/env python3
"""Evaluate IGNITE MAST v3 (5 ms) rollouts, physical checkpoint selection, plots & counterfactual control."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from tokamak_foundation_model.ignite.mast.v3 import (
    actuators as act_v3,
    dynamics_v3,
    eval_v3,
    mse_critique_metrics,
)


def _plot_v3_dashboard(scorecard: dict[str, Any], out_dir: Path, stem: str = "v3_rollout_dashboard") -> tuple[Path, Path]:
    """Render a 4-panel v3 summary dashboard (Mirnov lead curves, Horizon bins, Slow Single vs Mean, Camera)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    oi = mse_critique_metrics.OKABE_ITO
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.subplots_adjust(hspace=0.35, wspace=0.28)

    # Panel A: Mirnov OMV VRMSE & Spread-Skill vs Lead Time (ms)
    ax = axes[0, 0]
    omv_r = scorecard.get("mirnov", {}).get("omv", {}).get("rollout", {})
    vrmse_l = omv_r.get("vrmse_vs_lead") or []
    ssr_l = omv_r.get("spread_skill_vs_lead") or []
    dt_ms = float(scorecard.get("dt_frame_s", eval_v3.DT_FRAME_S)) * 1e3
    if vrmse_l:
        t_ms = (np.arange(len(vrmse_l)) + 0.5) * dt_ms
        ax.plot(t_ms, vrmse_l, lw=2.0, color=oi["blue"], label="OMV VRMSE")
        if ssr_l and len(ssr_l) == len(vrmse_l) and any(x is not None and math.isfinite(float(x)) and float(x) > 0 for x in ssr_l):
            ax.plot(t_ms, ssr_l, lw=1.8, ls="--", color=oi["bluish_green"], label="Spread-Skill (ideal=1)")
            ax.axhline(1.0, ls=":", lw=1.0, color=oi["grey"])
        ax.legend(fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "No Mirnov OMV frames", transform=ax.transAxes, ha="center", va="center")
    ax.set_xlabel("Lead Time (ms)")
    ax.set_ylabel("VRMSE / Spread-Skill")
    ax.set_title("A. Mirnov OMV Lead-Time Dynamics (No Truncation)", fontweight="bold")
    ax.grid(alpha=0.3)

    # Panel B: Horizon-Binned Slow NRMSE & Mirnov Sharpness
    ax = axes[0, 1]
    bins = [f"{lo}-{hi}ms" for lo, hi in eval_v3.HORIZON_BINS_MS]
    sl_bins = scorecard.get("slow", {}).get("horizon_bins", {})
    omv_bins = omv_r.get("horizon_bins", {})
    x = np.arange(len(bins), dtype=np.float64)
    w = 0.34
    sl_vals = [float((sl_bins.get(b) or {}).get("median_nrmse") or np.nan) for b in bins]
    sh_vals = [float((omv_bins.get(b) or {}).get("sharpness_2d_ratio") or np.nan) for b in bins]
    ax.bar(x - w / 2, np.nan_to_num(sl_vals, nan=0.0), width=w, color=oi["vermillion"], label="Slow Median NRMSE")
    ax.bar(x + w / 2, np.nan_to_num(sh_vals, nan=0.0), width=w, color=oi["blue"], label="OMV 2D Sharpness")
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_title("B. Horizon-Binned Slow NRMSE & OMV Sharpness", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel C: Slow NRMSE Single Sample vs Ensemble Mean vs Persistence
    ax = axes[1, 0]
    sl = scorecard.get("slow", {})
    cats = ["Single Sample", "Ensemble Mean", "Persistence"]
    vals = [
        float(sl.get("median_nrmse") or np.nan),
        float(sl.get("ensemble_mean_median_nrmse") or np.nan),
        float(sl.get("persistence_median_nrmse") or np.nan),
    ]
    colors = [oi["blue"], oi["bluish_green"], oi["grey"]]
    ax.bar(cats, np.nan_to_num(vals, nan=0.0), color=colors, width=0.5)
    ax.set_ylabel("Median NRMSE (29 Slow Signals)")
    ax.set_title("C. Slow Diagnostics: Single Sample vs Physical Mean", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Camera Video Realism Metrics (FWD, STREAM-T, HF Sharpness, SSIM)
    ax = axes[1, 1]
    cam = scorecard.get("camera")
    if isinstance(cam, dict) and isinstance(cam.get("rollout"), dict):
        cr = cam["rollout"]
        c_labels = ["STREAM-T", "HF Sharp", "SSIM", "Cam Score"]
        c_vals = [
            float(cr.get("stream_t_score") or 0.0),
            float(cr.get("hf_sharpness_ratio") or 0.0),
            float(cr.get("ssim") or 0.0),
            float(cr.get("camera_score") or 0.0),
        ]
        ax.bar(c_labels, c_vals, color=[oi["blue"], oi["vermillion"], oi["orange"], oi["bluish_green"]], width=0.52)
        ax.axhline(1.0, ls="--", lw=1.0, color=oi["black"], alpha=0.6)
        fwd_v = cr.get("fwd_haar")
        if fwd_v is not None and math.isfinite(float(fwd_v)):
            ax.set_xlabel(f"FWD (Haar) = {float(fwd_v):.3f} | PSNR = {float(cr.get('psnr_db') or 0.0):.1f} dB")
    else:
        ax.text(0.5, 0.5, "Camera not present in cohort", transform=ax.transAxes, ha="center", va="center")
    ax.set_title("D. Plasma Camera Video Suite (FWD / STREAM-T / PSD)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    s_phys = scorecard.get("physical_score")
    s_str = f"{float(s_phys):.4f}" if s_phys is not None and math.isfinite(float(s_phys)) else "n/a"
    fig.suptitle(
        f"IGNITE MAST v3 (5 ms) Rollout Scorecard — Step {scorecard.get('step')} | S_phys = {s_str}",
        fontsize=12.5,
        fontweight="bold",
    )
    return mse_critique_metrics._save_figure_png_pdf(fig, out_dir, stem)


def _plot_v3_shot_1d(
    rec: dict[str, Any],
    bundle: eval_v3.V3EvalBundle,
    out_path: Path,
) -> Path:
    """Render 10-panel 1D physical trajectory plot (Truth vs Rollout vs Persistence over 500 ms)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    oi = mse_critique_metrics.OKABE_ITO
    shot = int(rec["shot"])
    k0 = int(rec["k0"])
    n_f = int(rec["n_frames"])
    t0 = float(rec.get("t0_s", 0.0))
    dt_f = eval_v3.DT_FRAME_S
    t0_ms = t0 * 1e3
    t_seed_ms = (t0 + k0 * dt_f) * 1e3
    t_end_ms = (t0 + n_f * dt_f) * 1e3

    dec = rec["decoded_seeds"][0]
    sl_t = dec.get("slow", {}).get("truth", {})
    sl_r = dec.get("slow", {}).get("rollout", {})
    sl_p = dec.get("slow", {}).get("persistence", {})

    panels: list[tuple[str, tuple[Any, ...]]] = [
        (r"$I_p$ (kA)", ("slow", "summary-ip", 1e-3, 0)),
        (r"$\bar{n}_e L$ ($10^{19}\,\mathrm{m}^{-2}$)", ("slow", "interferometer-n_e_line", 1e-19, 0)),
        (r"$D_\alpha$ (V)", ("fastts", "dalpha")),
        (r"$\beta_p$", ("slow", "equilibrium-beta_pol", 1.0, 0)),
        (r"$q_{95}$", ("slow", "equilibrium-q95", 1.0, 0)),
        (r"$T_e$ core (keV)", ("slow", "thomson_scattering-t_e", 1e-3, 60)),
        ("SXR Upper (V)", ("fastts", "sxr_upper")),
        ("SXR Lower (V)", ("fastts", "sxr_lower")),
        (r"$\kappa$", ("slow", "equilibrium-elongation", 1.0, 0)),
        (r"$P_{\mathrm{NBI}}$ (MW, ctx)", ("nbi",)),
    ]

    fig, axes = plt.subplots(len(panels), 1, figsize=(11.5, 1.35 * len(panels) + 1.0), sharex=True)
    for idx, (ax, (ylabel, spec)) in enumerate(zip(axes, panels)):
        ax.axvspan(t0_ms, t_seed_ms, color="#DCE9F5", alpha=0.65, zorder=0)
        ax.axvline(t_seed_ms, color="0.35", ls="--", lw=1.0, zorder=4)
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylabel(ylabel, fontsize=8.5)

        kind = spec[0]
        if kind == "slow":
            _, sig, scale, ch = spec
            if sig in sl_t and sig in sl_r:
                gt = np.asarray(sl_t[sig], dtype=np.float64) * scale
                ro = np.asarray(sl_r[sig], dtype=np.float64) * scale
                pe = np.asarray(sl_p.get(sig, sl_t[sig]), dtype=np.float64) * scale
                if gt.ndim >= 2:
                    c_use = ch if ch < gt.shape[0] else 0
                    gt, ro, pe = gt[c_use], ro[c_use], pe[c_use]
                if np.isfinite(gt).any():
                    ts = np.linspace(t0_ms, t_end_ms, gt.shape[-1], endpoint=False)
                    ax.plot(ts, gt, color=oi["black"], lw=1.3, label="Truth")
                    ax.plot(ts, pe, color=oi["grey"], lw=0.9, ls=":", alpha=0.8, label="Persistence")
                    ax.plot(ts, ro, color=oi["vermillion"], lw=1.1, alpha=0.9, label="v3 Rollout")
                else:
                    ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.5", fontsize=8)
            else:
                ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.5", fontsize=8)
        elif kind == "fastts":
            _, mod = spec
            fe = dec.get("fastts", {}).get(mod)
            if isinstance(fe, dict) and "truth" in fe:
                h_idx = np.asarray(fe.get("healthy_idx", [0]), dtype=np.int64)
                gt_h = np.transpose(fe["truth"][:, h_idx, :], (1, 0, 2)).reshape(len(h_idx), -1)
                ro_h = np.transpose(fe["rollout"][:, h_idx, :], (1, 0, 2)).reshape(len(h_idx), -1)
                vars_ch = np.nanvar(gt_h, axis=1)
                best_i = int(np.nanargmax(vars_ch)) if np.isfinite(vars_ch).any() else 0
                ts = np.linspace(t0_ms, t_end_ms, gt_h.shape[-1], endpoint=False)
                ax.plot(ts, gt_h[best_i], color=oi["black"], lw=0.75, alpha=0.85, label="Truth")
                ax.plot(ts, ro_h[best_i], color=oi["vermillion"], lw=0.75, alpha=0.85, label="v3 Rollout")
            else:
                ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.5", fontsize=8)
        elif kind == "nbi":
            act_t = rec.get("actuators_edited")
            if act_t is not None and bundle.act_stats is not None:
                a_np = act_t[:n_f].float().cpu().numpy()
                nbi_i = 3
                nbi_mw = np.where(
                    a_np[:, act_v3.D_ACT + nbi_i] > 0.5,
                    (a_np[:, nbi_i] * float(bundle.act_stats.sd[nbi_i]) + float(bundle.act_stats.mu[nbi_i])) * 1e-6,
                    np.nan,
                )
                ts = t0_ms + (np.arange(n_f, dtype=np.float64) + 0.5) * (dt_f * 1e3)
                ax.plot(ts, nbi_mw, color=oi["blue"], lw=1.4, label=r"$P_{\mathrm{NBI}}$")
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8.0, ncol=3, frameon=True)

    axes[-1].set_xlabel("Shot Time (ms)", fontsize=10)
    fig.suptitle(
        f"IGNITE MAST v3 (5 ms) — Shot {shot} (Step {bundle.step}) | Seed {k0*5} ms -> Rollout {(n_f-k0)*5} ms",
        fontsize=11.5,
        fontweight="bold",
        y=0.995,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_v3_shot_2d_mirnov(
    rec: dict[str, Any],
    bundle: eval_v3.V3EvalBundle,
    out_path: Path,
) -> Path | None:
    """Render 2D Mirnov OMV/CC spectrogram comparison (Truth vs v3 Rollout vs Persistence)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dec = rec["decoded_seeds"][0]
    mir = dec.get("mirnov", {})
    avail = [m for m in ("mirnov_omv", "mirnov_cc") if m in mir]
    if not avail:
        return None

    shot = int(rec["shot"])
    k0 = int(rec["k0"])
    n_f = int(rec["n_frames"])
    t0_ms = float(rec.get("t0_s", 0.0)) * 1e3
    dt_ms = eval_v3.DT_FRAME_S * 1e3
    t_seed_ms = t0_ms + k0 * dt_ms
    t_end_ms = t0_ms + n_f * dt_ms

    n_rows = 3 * len(avail)
    fig, axes = plt.subplots(n_rows, 1, figsize=(12.0, 2.1 * n_rows + 0.8), sharex=True)
    if n_rows == 1:
        axes = [axes]

    row_i = 0
    for mod in avail:
        me = mir[mod]
        pok = np.flatnonzero(np.asarray(me["probe_ok"], dtype=bool))
        p_idx = int(pok[0]) if pok.size > 0 else 0
        t_img = np.transpose(me["truth"][:n_f, p_idx], (1, 0, 2)).reshape(me["truth"].shape[2], -1)
        r_img = np.transpose(me["rollout"][:n_f, p_idx], (1, 0, 2)).reshape(me["rollout"].shape[2], -1)
        p_img = np.transpose(me["persistence"][:n_f, p_idx], (1, 0, 2)).reshape(me["persistence"].shape[2], -1)
        vmin = float(np.nanpercentile(t_img, 2.0))
        vmax = float(np.nanpercentile(t_img, 99.0))
        label_mod = "OMV" if mod == "mirnov_omv" else "CC"

        for title_s, img in (
            (f"{label_mod} (probe {p_idx}) — Truth (codec ceiling, log10 power)", t_img),
            (f"{label_mod} (probe {p_idx}) — IGNITE v3 Rollout (Step {bundle.step})", r_img),
            (f"{label_mod} (probe {p_idx}) — Persistence Baseline", p_img),
        ):
            ax = axes[row_i]
            ax.imshow(
                img,
                aspect="auto",
                origin="lower",
                cmap="magma",
                vmin=vmin,
                vmax=vmax,
                extent=[t0_ms, t_end_ms, 0.0, 250.0],
            )
            ax.axvline(t_seed_ms, color="#56B4E9", ls="--", lw=1.4)
            ax.set_ylabel("Freq (kHz)", fontsize=8.5)
            ax.set_title(title_s, fontsize=9.5, fontweight="bold")
            row_i += 1

    axes[-1].set_xlabel("Shot Time (ms)", fontsize=10)
    fig.suptitle(
        f"IGNITE MAST v3 (5 ms) Mirnov Spectrograms — Shot {shot} (Seed {k0*5} ms | Rollout {(n_f-k0)*5} ms)",
        fontsize=11.5,
        fontweight="bold",
        y=0.995,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_v3_shot_camera(
    rec: dict[str, Any],
    bundle: eval_v3.V3EvalBundle,
    out_path: Path,
    *,
    n_cols: int = 8,
) -> Path | None:
    """Render 2-row camera filmstrip (Truth vs IGNITE v3 Rollout) across the 500 ms rollout."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dec = rec["decoded_seeds"][0]
    cam = dec.get("camera")
    if not isinstance(cam, dict) or not bool(cam.get("present", False)):
        return None
    gt = np.asarray(cam.get("truth_u", cam.get("truth")), dtype=np.float64)
    ro = np.asarray(cam.get("rollout_u", cam.get("rollout")), dtype=np.float64)
    fv = np.asarray(cam.get("frame_valid", np.isfinite(gt).all(axis=(1, 2))), dtype=bool)
    k0 = int(rec["k0"])
    n_f = int(rec["n_frames"])
    valid_pred = np.flatnonzero(fv[k0:n_f]) + k0
    if valid_pred.size < 2:
        return None

    pick = valid_pred[np.linspace(0, valid_pred.size - 1, min(int(n_cols), valid_pred.size)).round().astype(np.int64)]
    vmin = float(np.nanpercentile(gt[pick], 1.0))
    vmax = float(np.nanpercentile(gt[pick], 99.5))

    fig, axes = plt.subplots(2, len(pick), figsize=(2.1 * len(pick), 4.2))
    if len(pick) == 1:
        axes = np.asarray(axes).reshape(2, 1)
    for j, fi in enumerate(pick):
        lead_ms = int((fi - k0) * eval_v3.DT_FRAME_S * 1e3)
        axes[0, j].imshow(gt[fi], cmap="inferno", vmin=vmin, vmax=vmax)
        axes[0, j].set_title(f"+{lead_ms} ms", fontsize=9.0, fontweight="bold")
        axes[0, j].set_xticks([])
        axes[0, j].set_yticks([])
        axes[1, j].imshow(ro[fi], cmap="inferno", vmin=vmin, vmax=vmax)
        axes[1, j].set_xticks([])
        axes[1, j].set_yticks([])
    axes[0, 0].set_ylabel("Truth", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("v3 Rollout", fontsize=10, fontweight="bold")

    fig.suptitle(
        f"IGNITE MAST v3 (5 ms) Plasma Camera — Shot {rec['shot']} (Step {bundle.step})",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("IGNITE MAST v3 (5 ms) rollout evaluation, checkpoint selection & counterfactual control")
    p.add_argument("--run-dir", default=str(eval_v3.DEFAULT_V3_ROOT / "runs" / "phase_b_v3"))
    p.add_argument("--ckpt", default="")
    p.add_argument("--select-best", action="store_true")
    p.add_argument("--best-alias", default="")
    p.add_argument("--cache-dir", default=str(eval_v3.DEFAULT_CACHE_DIR))
    p.add_argument("--codecs-dir", default=str(eval_v3.DEFAULT_CODECS_DIR))
    p.add_argument("--out-eval", default=str(eval_v3.DEFAULT_EVAL_DIR / "v3_rollout_scorecard.json"))
    p.add_argument("--out-counterfactual", default=str(eval_v3.DEFAULT_EVAL_DIR / "v3_counterfactual_scorecard.json"))
    p.add_argument("--out-plots", default=str(eval_v3.DEFAULT_V3_ROOT / "plots" / "v3_rollout"))
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--allow-sealed-test", action="store_true")
    p.add_argument("--sealed-log", default=str(eval_v3.DEFAULT_SEALED_TEST_LOG))
    p.add_argument("--n-shots", type=int, default=24)
    p.add_argument("--n-plot-shots", type=int, default=3)
    p.add_argument("--select-n-shots", type=int, default=12)
    p.add_argument("--k-seeds", type=int, default=eval_v3.DEFAULT_K_EVAL)
    p.add_argument("--select-k-seeds", type=int, default=eval_v3.DEFAULT_K_SELECT)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--k0", type=int, default=eval_v3.K0_SEED_DEFAULT)
    p.add_argument("--horizon", type=int, default=eval_v3.EVAL_ROLLOUT_FRAMES)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--gumbel", type=float, default=3.0)
    p.add_argument("--per-modality-gumbel-json", default="")
    p.add_argument("--cfg-scale", type=float, default=1.0)
    p.add_argument("--run-counterfactual", action="store_true")
    p.add_argument("--cf-n-shots", type=int, default=24)
    p.add_argument("--cf-cfg-scale", type=float, default=1.5)
    p.add_argument("--skip-camera", action="store_true")
    p.add_argument("--skip-sanity", action="store_true")
    p.add_argument("--skip-plots", action="store_true")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    eval_v3.check_sealed_test_guard(
        args.split,
        allow_sealed_test=bool(args.allow_sealed_test),
        eval_key="rollout_v3",
        sealed_log_path=args.sealed_log,
    )

    run_dir = Path(args.run_dir)
    cache_dir = Path(args.cache_dir)
    codecs_dir = Path(args.codecs_dir)

    gumbel_arg: float | dict[str, float] = float(args.gumbel)
    if args.per_modality_gumbel_json.strip():
        raw_g = args.per_modality_gumbel_json.strip()
        gumbel_arg = json.loads(raw_g) if raw_g.startswith("{") else json.loads(Path(raw_g).read_text(encoding="utf-8"))

    if args.select_best:
        if args.split == "test":
            raise SystemExit("Refusing --select-best on split='test'; checkpoint selection must use val.")
        sel_doc = eval_v3.select_best_physical_checkpoint_v3(
            run_dir,
            cache_dir=cache_dir,
            codecs_dir=codecs_dir,
            n_shots=int(args.select_n_shots),
            n_seeds=int(args.select_k_seeds),
            k0=int(args.k0),
            horizon=int(args.horizon),
            best_alias=args.best_alias.strip() or None,
            device=args.device,
        )
        ckpt_path = Path(sel_doc["best_ckpt"])
        print(
            f"[v3_eval_rollout] selected step={sel_doc['selected_step']} "
            f"S_phys={sel_doc['best_physical_score']:.4f} -> {ckpt_path}",
            flush=True,
        )
    elif args.ckpt:
        ckpt_path = Path(args.ckpt)
    else:
        for cand in ("best_physical.pt", "dynamics_latest.pt"):
            if (run_dir / cand).is_file():
                ckpt_path = run_dir / cand
                break
        else:
            raise FileNotFoundError(f"No v3 checkpoint found in {run_dir}")

    bundle = eval_v3.load_v3_model_and_codecs(
        ckpt_path,
        cache_dir=cache_dir,
        codecs_dir=codecs_dir,
        device=args.device,
        load_tokeye=True,
        load_camera=not bool(args.skip_camera),
    )

    res_eval = eval_v3.evaluate_rollout_cohort_v3(
        ckpt_path,
        split=args.split,
        k0=int(args.k0),
        horizon=int(args.horizon),
        n_seeds=int(args.k_seeds),
        seed_base=int(args.seed_base),
        temperature=float(args.temperature),
        gumbel=gumbel_arg,
        cfg_scale=float(args.cfg_scale),
        n_shots=int(args.n_shots),
        include_sanity=not bool(args.skip_sanity),
        load_camera=not bool(args.skip_camera),
        allow_sealed_test=bool(args.allow_sealed_test),
        sealed_log_path=args.sealed_log,
        bundle=bundle,
        return_records=True,
    )
    scorecard, shot_records = res_eval

    # Gracefully support either a .json file path OR a directory path for --out-eval
    out_eval = Path(args.out_eval)
    if out_eval.suffix.lower() != ".json":
        out_eval.mkdir(parents=True, exist_ok=True)
        out_eval = out_eval / "scorecard.json"
    dynamics_v3.save_json_atomic(scorecard, out_eval, indent=2)
    md_path = out_eval.with_suffix(".md")
    md_path.write_text(eval_v3.format_scorecard_markdown_v3(scorecard), encoding="utf-8")
    print(f"[v3_eval_rollout] scorecard -> {out_eval} & {md_path}", flush=True)

    if not args.skip_plots:
        plots_dir = Path(args.out_plots)
        plots_dir.mkdir(parents=True, exist_ok=True)
        png_p, pdf_p = _plot_v3_dashboard(scorecard, plots_dir)
        print(f"[v3_eval_rollout] dashboard -> {png_p} & {pdf_p}", flush=True)

        # Render per-shot visual panels (prioritizing shots with camera + mirnov)
        ranked = sorted(
            shot_records,
            key=lambda r: (
                int(isinstance(r["decoded_seeds"][0].get("camera"), dict)),
                int("mirnov_cc" in r["decoded_seeds"][0].get("mirnov", {})),
                int("mirnov_omv" in r["decoded_seeds"][0].get("mirnov", {})),
                int(r["n_frames"]),
            ),
            reverse=True,
        )
        for rec in ranked[: max(0, int(args.n_plot_shots))]:
            sh = int(rec["shot"])
            p1 = _plot_v3_shot_1d(rec, bundle, plots_dir / f"rollout_1d_{sh}.png")
            p2 = _plot_v3_shot_2d_mirnov(rec, bundle, plots_dir / f"rollout_2d_{sh}.png")
            p3 = _plot_v3_shot_camera(rec, bundle, plots_dir / f"rollout_camera_{sh}.png")
            made = [str(p) for p in (p1, p2, p3) if p is not None]
            print(f"[v3_eval_rollout] shot {sh} plots -> {', '.join(made)}", flush=True)

    if args.run_counterfactual:
        if args.split == "test":
            raise SystemExit("Counterfactual sweep must run on val split, not sealed test.")
        cf_doc = eval_v3.evaluate_counterfactual_control(
            ckpt_path,
            n_shots=int(args.cf_n_shots),
            k0=int(args.k0),
            horizon=int(args.horizon),
            gumbel=gumbel_arg,
            cfg_scale=float(args.cf_cfg_scale),
            bundle=bundle,
        )
        out_cf = Path(args.out_counterfactual)
        if out_cf.suffix.lower() != ".json":
            out_cf.mkdir(parents=True, exist_ok=True)
            out_cf = out_cf / "counterfactual_scorecard.json"
        dynamics_v3.save_json_atomic(cf_doc, out_cf, indent=2)
        print(
            f"[v3_eval_rollout] counterfactual controllability={cf_doc['controllability_score']:.3f} -> {out_cf}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
