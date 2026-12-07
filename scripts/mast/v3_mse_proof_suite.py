#!/usr/bin/env python3
"""Run IGNITE MAST v3 MSE-vs-Generative Proof Suite (Proofs 1-4 + Calibration + Figs 1-4)."""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r".*torch\.jit\.script.*is deprecated.*",
        category=FutureWarning,
    )
    from tokamak_foundation_model.ignite.mast.v2 import impulse_metrics, spectral_metrics
from tokamak_foundation_model.ignite.mast.v3 import (
    camera_metrics,
    dynamics_v3,
    eval_v3,
    mse_critique_metrics,
)


def run_synthetic_mse_proof_suite(
    out_dir: Path | str,
    *,
    k_samples: int = 16,
    n_shots: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Run all 4 Big-ML MSE-vs-Generative proofs + camera metrics on synthetic plasma physics.

    Produces verified numerical proofs and publication-quality PDF + PNG figures
    (Figs 1-4) demonstrating:
      1. GenCast Ensemble Convergence & Physical Blur Collapse
      2. Blau-Michaeli Perception-Distortion Pareto Frontier
      3. Subich Spectral Amplitude vs Coherence & Effective Resolution
      4. Jensen's Inequality Bias & Extremes Audit (+ Fair CRPS / Energy Score / Calibration)
    """
    rng = np.random.default_rng(int(seed))
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    figs_dir = odir / "figures"

    # --- 1. Synthetic 2D stochastic oscillatory Mirnov spectrogram benchmark (Proof 1 & 2) ---
    f_bins, t_cols = 48, 64
    fy = np.linspace(0.0, 1.0, f_bins)[:, None]
    tx = np.linspace(0.0, 1.0, t_cols)[None, :]
    # Deterministic low-frequency envelope (predictable by MSE)
    env = 0.6 * np.exp(-((fy - 0.35) / 0.22) ** 2) * (1.0 + 0.3 * np.cos(2.0 * np.pi * tx))

    def _draw_spec_field(n: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (realizations (n, F, T), conditional_mean (F, T))."""
        out = np.empty((n, f_bins, t_cols), dtype=np.float64)
        for i in range(n):
            phi1 = rng.uniform(0.0, 2.0 * np.pi)
            phi2 = rng.uniform(0.0, 2.0 * np.pi)
            f_mode = rng.uniform(0.45, 0.72)
            ridge = 1.15 * np.exp(-((fy - f_mode) / 0.045) ** 2) * np.cos(2.0 * np.pi * (8.0 * tx + 3.0 * fy) + phi1)
            fine = 0.65 * np.cos(2.0 * np.pi * (14.0 * tx + 11.0 * fy) + phi2)
            burst_t = rng.uniform(0.15, 0.85)
            burst = 1.4 * np.exp(-((tx - burst_t) / 0.03) ** 2) * np.exp(-((fy - 0.55) / 0.15) ** 2)
            out[i] = env + ridge + fine + burst
        # Exact conditional expectation averages out random-phase/random-time structures -> smooth env + weak smear
        cond_mean = env + 0.18 * np.exp(-((fy - 0.55) / 0.18) ** 2)
        return out, cond_mean

    spec_truth_list = []
    spec_samples_list = []
    spec_det_list = []
    for _ in range(int(n_shots)):
        tr, cm = _draw_spec_field(1)
        smp, _ = _draw_spec_field(int(k_samples))
        spec_truth_list.append(tr[0])
        spec_samples_list.append(smp)
        spec_det_list.append(cm)

    spec_truth = np.stack(spec_truth_list, axis=0)      # (N, F, T)
    spec_samples = np.stack(spec_samples_list, axis=0)  # (N, K, F, T)
    spec_det = np.stack(spec_det_list, axis=0)          # (N, F, T)
    spec_blur = spectral_metrics.blur_gt_2d(spec_truth, ksize=9, passes=2)

    proof1 = mse_critique_metrics.compute_ensemble_convergence_and_blur(
        spec_samples,
        spec_truth,
        det_mse_pred=spec_det,
        blurred_gt=spec_blur,
        k_values=(1, 2, 4, 8, 16),
        modality="mirnov",
        is_log10=False,
        n_subsets=24,
        seed=seed,
    )
    hero_panels = {
        "Truth": spec_truth[0],
        "IGNITE v3 Sample 1": spec_samples[0, 0],
        "IGNITE v3 Sample 2": spec_samples[0, 1],
        "IGNITE v3 Sample 3": spec_samples[0, 2],
        f"Ensemble Mean (K={k_samples})": np.mean(spec_samples[0], axis=0),
        "Deterministic MSE": spec_det[0],
    }
    fig1_png, fig1_pdf = mse_critique_metrics.plot_proof1_ensemble_convergence(
        proof1, out_dir=figs_dir, hero_panels=hero_panels
    )

    # --- 2. Proof 2: Blau-Michaeli Perception-Distortion Frontier ---
    # Persistence baseline (repeat first column)
    spec_pers = np.broadcast_to(spec_truth[:, :, :1], spec_truth.shape).copy()
    sd_t = float(np.std(spec_truth))
    pers_nrmse = float(math.sqrt(float(np.mean((spec_pers - spec_truth) ** 2))) / sd_t)
    pers_sharp = float(mse_critique_metrics._psd_high_k_ratio(spec_pers, spec_truth))

    frontier_models = {
        "Persistence": {
            "nrmse": pers_nrmse,
            "perception_error": abs(1.0 - pers_sharp),
            "sharpness_2d_ratio": pers_sharp,
        },
        "Blurred GT": {
            "nrmse": float(proof1["blurred_gt"]["nrmse"]),
            "perception_error": abs(1.0 - float(proof1["blurred_gt"]["realism"]["psd_high_k_ratio"])),
            "sharpness_2d_ratio": float(proof1["blurred_gt"]["realism"]["psd_high_k_ratio"]),
        },
        "Deterministic MSE": {
            "nrmse": float(proof1["det_mse"]["nrmse"]),
            "perception_error": abs(1.0 - float(proof1["det_mse"]["realism"]["psd_high_k_ratio"])),
            "sharpness_2d_ratio": float(proof1["det_mse"]["realism"]["psd_high_k_ratio"]),
        },
        "IGNITE v3 (Single Sample)": {
            "nrmse": float(proof1["single_sample"]["nrmse"]),
            "perception_error": abs(1.0 - float(proof1["single_sample"]["realism"]["psd_high_k_ratio"])),
            "sharpness_2d_ratio": float(proof1["single_sample"]["realism"]["psd_high_k_ratio"]),
        },
        "IGNITE v3 (Ensemble Mean)": {
            "nrmse": float(proof1["ensemble_mean"]["nrmse"]),
            "perception_error": abs(1.0 - float(proof1["ensemble_mean"]["realism"]["psd_high_k_ratio"])),
            "sharpness_2d_ratio": float(proof1["ensemble_mean"]["realism"]["psd_high_k_ratio"]),
        },
    }
    proof2 = mse_critique_metrics.compute_perception_distortion_frontier(
        frontier_models,
        distortion_key="nrmse",
        perception_key="perception_error",
    )
    fig2_png, fig2_pdf = mse_critique_metrics.plot_proof2_perception_distortion(
        proof2,
        out_dir=figs_dir,
        ylabel="Physical Perception Error $|1 - \\mathrm{Sharpness}_{\\mathrm{HF}}|$ (lower = sharper)",
    )

    # --- 3. Proof 3: Subich Spectral Amplitude vs Coherence (1D 50 kHz D-alpha / SXR) ---
    n_seq, n_t = 16, 1024
    fs_1d = 50_000.0
    freqs_r = np.fft.rfftfreq(n_t, d=1.0 / fs_1d)
    f_norm = freqs_r / (0.5 * fs_1d)
    # Frequency-dependent predictability: coherence decays from ~0.95 at low freq to ~0.05 at high freq
    coh_profile = np.exp(-4.5 * f_norm)
    amp_profile = 1.0 / (1.0 + 3.0 * f_norm)

    def _draw_correlated_pair() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z_shared = rng.standard_normal((n_seq, freqs_r.size)) + 1j * rng.standard_normal((n_seq, freqs_r.size))
        z_t_ind = rng.standard_normal((n_seq, freqs_r.size)) + 1j * rng.standard_normal((n_seq, freqs_r.size))
        z_g_ind = rng.standard_normal((n_seq, freqs_r.size)) + 1j * rng.standard_normal((n_seq, freqs_r.size))
        # Ensure DC and Nyquist are real
        for z in (z_shared, z_t_ind, z_g_ind):
            z[:, 0] = np.real(z[:, 0])
            z[:, -1] = np.real(z[:, -1])
        c = coh_profile[None, :]
        s = np.sqrt(np.maximum(1.0 - c * c, 0.0))
        a = amp_profile[None, :]
        x_true_f = a * (c * z_shared + s * z_t_ind)
        # Posterior generative sample has exact true PSD and exact coherence c^2 -> wait: with shared weight sqrt(c):
        # Let's parameterize by rho(f) = sqrt(coh_profile) so E[X Y*]/sqrt(E|X|^2 E|Y|^2) = coh_profile!
        rho = np.sqrt(c)
        rem = np.sqrt(np.maximum(1.0 - c, 0.0))
        x_true_f = a * (rho * z_shared + rem * z_t_ind)
        x_gen_f = a * (rho * z_shared + rem * z_g_ind)
        # Exact Bayes MMSE estimator E[X_true | z_shared] = a * rho * z_shared -> amplitude = sqrt(c) = Coh!
        x_mse_f = a * (rho * z_shared)
        return (
            np.fft.irfft(x_true_f, n=n_t, axis=-1),
            np.fft.irfft(x_gen_f, n=n_t, axis=-1),
            np.fft.irfft(x_mse_f, n=n_t, axis=-1),
        )

    y_1d_true, y_1d_gen, y_1d_mse = _draw_correlated_pair()
    proof3 = mse_critique_metrics.compare_subich_models(
        y_1d_true,
        {
            "IGNITE v3 (Single Sample)": y_1d_gen,
            "Deterministic MSE (Bayes Mean)": y_1d_mse,
        },
        mode="1d",
        fs=fs_1d,
    )
    fig3_png, fig3_pdf = mse_critique_metrics.plot_proof3_subich_coherence(
        proof3, out_dir=figs_dir, freq_unit="Hz"
    )

    # --- 4. Proof 4: Jensen's Inequality & Extremes Audit + Full Probabilistic Calibration ---
    # Generate K independent stochastic ELM waveforms + coupled nonlinear slow channels
    elm_t = np.zeros((1, 2000), dtype=np.float64)
    elm_samples = np.zeros((int(k_samples), 1, 2000), dtype=np.float64)
    t_grid = np.arange(2000, dtype=np.float64)
    base_wave = 0.4 + 0.1 * np.sin(2.0 * np.pi * t_grid / 500.0)

    def _add_elms(base: np.ndarray, n_bursts: int) -> np.ndarray:
        w = base.copy() + 0.04 * rng.standard_normal(base.shape)
        centers = rng.integers(80, 1920, size=n_bursts)
        for c in centers:
            amp = rng.uniform(1.2, 2.4)
            w += amp * np.exp(-0.5 * ((t_grid - c) / 6.0) ** 2)
        return w

    elm_t[0] = _add_elms(base_wave, 14)
    for k in range(int(k_samples)):
        elm_samples[k, 0] = _add_elms(base_wave, 14)
    elm_det = ndimage.gaussian_filter1d(np.mean(elm_samples, axis=0), sigma=8.0, axis=-1)

    # Slow nonlinear channels with positive stochastic co-fluctuations (n_e * T_e, beta_N * I_p)
    n_slow_t = 120
    shared_slow = rng.standard_normal((int(k_samples) + 1, n_slow_t))
    ne_all = 2.5e19 + 0.6e19 * shared_slow + 0.2e19 * rng.standard_normal((int(k_samples) + 1, n_slow_t))
    te_all = 500.0 + 180.0 * shared_slow + 40.0 * rng.standard_normal((int(k_samples) + 1, n_slow_t))
    ip_all = 4.0e5 + 0.4e5 * rng.standard_normal((int(k_samples) + 1, n_slow_t))
    bn_all = 1.4 + 0.45 * shared_slow + 0.1 * rng.standard_normal((int(k_samples) + 1, n_slow_t))

    slow_truth_map = {
        "thomson_scattering-n_e": ne_all[0],
        "thomson_scattering-t_e": te_all[0],
        "interferometer-n_e_line": ne_all[0] * 1.5,
        "summary-ip": ip_all[0],
        "equilibrium-beta_normal": bn_all[0],
    }
    slow_samples_map = {
        "thomson_scattering-n_e": ne_all[1:],
        "thomson_scattering-t_e": te_all[1:],
        "interferometer-n_e_line": ne_all[1:] * 1.5,
        "summary-ip": ip_all[1:],
        "equilibrium-beta_normal": bn_all[1:],
    }
    slow_det_map = {k: np.mean(v, axis=0) for k, v in slow_samples_map.items()}

    proof4 = mse_critique_metrics.compute_jensen_nonlinear_audit(
        mirnov_samples=np.transpose(spec_samples, (1, 0, 2, 3)),
        mirnov_truth=spec_truth,
        mirnov_det_mse=spec_det,
        mirnov_is_log10=False,
        fastts_samples=elm_samples,
        fastts_truth=elm_t,
        fastts_det_mse=elm_det,
        slow_samples=slow_samples_map,
        slow_truth=slow_truth_map,
        slow_det_mse=slow_det_map,
    )
    fig4_png, fig4_pdf = mse_critique_metrics.plot_proof4_jensen_audit(proof4, out_dir=figs_dir)

    # Full probabilistic calibration on Mirnov synthetic ensemble vs deterministic mean
    cal_gen = mse_critique_metrics.evaluate_probabilistic_calibration(
        spec_samples, spec_truth, scales=(1, 4, 8), time_axis=-1, n_boot=200, seed=seed
    )
    cal_det = mse_critique_metrics.evaluate_probabilistic_calibration(
        spec_det[:, None, :, :], spec_truth, scales=(1, 4, 8), time_axis=-1, n_boot=200, seed=seed
    )

    # Synthetic camera sanity check
    cam_t = np.clip(spec_truth[:1, :32, :32], -5.0, 5.0)
    cam_t = np.broadcast_to(cam_t[:, None, :, :], (1, 16, 32, 32)).copy()
    for f_i in range(16):
        cam_t[0, f_i] += 0.35 * np.sin(0.5 * f_i) + 0.1 * rng.standard_normal((32, 32))
    cam_suite = camera_metrics.evaluate_camera_suite(cam_t, cam_t)

    report = spectral_metrics.sanitize_json(
        {
            "mode": "synthetic",
            "k_samples": int(k_samples),
            "n_shots": int(n_shots),
            "proof1_ensemble_convergence": proof1,
            "proof2_perception_distortion": proof2,
            "proof3_subich_spectral": proof3,
            "proof4_jensen_audit": proof4,
            "calibration_generative": cal_gen,
            "calibration_det_mse": cal_det,
            "camera_sanity": cam_suite,
            "figures": {
                "fig1_png": str(fig1_png),
                "fig1_pdf": str(fig1_pdf),
                "fig2_png": str(fig2_png),
                "fig2_pdf": str(fig2_pdf),
                "fig3_png": str(fig3_png),
                "fig3_pdf": str(fig3_pdf),
                "fig4_png": str(fig4_png),
                "fig4_pdf": str(fig4_pdf),
            },
        }
    )

    dynamics_v3.save_json_atomic(report, odir / "mse_proof_suite.json", indent=2)
    md = _format_proof_markdown(report)
    (odir / "mse_proof_suite.md").write_text(md, encoding="utf-8")
    return report


def _format_proof_markdown(report: dict[str, Any]) -> str:
    p1 = report["proof1_ensemble_convergence"]
    p2 = report["proof2_perception_distortion"]
    p3 = report["proof3_subich_spectral"]
    p4 = report["proof4_jensen_audit"]
    lines = [
        "# IGNITE MAST v3: MSE-vs-Generative Proof Package\n",
        f"- **Mode:** `{report.get('mode')}` | **Ensemble K:** `{report.get('k_samples')}`\n",
        "## Proof 1 (MAST GenCast Fig. 2): Ensemble-Mean Convergence vs Blur Collapse\n",
        f"- Single-sample NRMSE: `{p1['single_sample']['nrmse']:.4f}` -> Ensemble-Mean NRMSE: `{p1['ensemble_mean']['nrmse']:.4f}` "
        f"(gain `{p1['nrmse_gain_ratio']:.3f}x`, theory `sqrt(2) = 1.414x`)",
        f"- High-k Sharpness: Single Sample `{p1['single_sample']['realism']['psd_high_k_ratio']:.3f}` -> "
        f"Ensemble Mean `{p1['ensemble_mean']['realism']['psd_high_k_ratio']:.3f}`\n",
        "## Proof 2 (Blau-Michaeli Frontier)\n",
        f"- Pareto Frontier Models: `{', '.join(p2['pareto_frontier_names'])}`\n",
        "## Proof 3 (Subich Spectral Amplitude vs Coherence)\n",
    ]
    for mname, mdoc in p3.get("models", {}).items():
        lines.append(
            f"- **{mname}:** `f_eff_frac = {mdoc.get('f_eff_fraction')}`, "
            f"`subich_law_mae = {mdoc.get('subich_law_mae')}`, `spec_div = {mdoc.get('spec_div')}`"
        )
    lines.append("\n## Proof 4 (Jensen's Inequality & Extremes Audit)\n")
    s4 = p4.get("summary", {})
    lines.append(
        f"- Mean |Rel Bias|: Samples `{s4.get('mean_abs_rel_bias_samples')}` vs "
        f"Ensemble Mean `{s4.get('mean_abs_rel_bias_ens_mean')}`"
    )
    lines.append(
        f"- Mean Brier Skill Score (BSS): Probabilistic Ensemble `{s4.get('mean_bss_ensemble')}` vs "
        f"Deterministic Mean `{s4.get('mean_bss_ens_mean')}`"
    )
    return "\n".join(lines) + "\n"


def _load_per_modality_gumbel(spec: str | None) -> float | dict[str, float]:
    if not spec or not spec.strip():
        return dict(eval_v3.DEFAULT_PER_MODALITY_GUMBEL_V3)
    s = spec.strip()
    p = Path(s)
    raw = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(s)
    return {str(k): float(v) for k, v in raw.items()}


def _assemble_real_cohort_proofs_3_and_4(
    shot_records: list[dict[str, Any]],
    scorecard: dict[str, Any],
    figs_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, str]]:
    """Compute real-MAST Proofs 1-4 (with Hero panels, Subich 1D/2D, and Jensen Audit) from decoded K-seed rollouts."""
    figs: dict[str, str] = {}
    omv = scorecard["mirnov"]["omv"]
    proof1 = omv.get("ensemble_convergence")

    # Build Hero Shot 2D Mirnov panels (prefer 24649 if present, else first shot with OMV)
    hero_panels: dict[str, np.ndarray] | None = None
    hero_rec = next((r for r in shot_records if int(r["shot"]) == 24649 and "mirnov_omv" in r["decoded_seeds"][0].get("mirnov", {})), None)
    if hero_rec is None:
        hero_rec = next((r for r in shot_records if "mirnov_omv" in r["decoded_seeds"][0].get("mirnov", {})), None)
    if hero_rec is not None:
        k0 = int(hero_rec["k0"])
        n_f = int(hero_rec["decoded_seeds"][0]["n_frames"])
        m0 = hero_rec["decoded_seeds"][0]["mirnov"]["mirnov_omv"]
        pok = np.asarray(m0["probe_ok"], dtype=bool)
        p_idx = int(np.flatnonzero(pok)[0]) if pok.any() else 0
        # Stitch frames [k0:n_f] along time axis -> (F_freq, L_frames * T_per_frame)
        def _stitch(arr: np.ndarray) -> np.ndarray:
            sub = np.asarray(arr, dtype=np.float64)[k0:n_f, p_idx]  # (L, F, T)
            return np.transpose(sub, (1, 0, 2)).reshape(sub.shape[1], -1)

        gt_2d = _stitch(m0["truth"])
        all_k = np.stack([_stitch(d["mirnov"]["mirnov_omv"]["rollout"]) for d in hero_rec["decoded_seeds"]], axis=0)
        k_tot = all_k.shape[0]
        ens_2d = np.mean(all_k, axis=0)
        blur_2d = ndimage.gaussian_filter(gt_2d, sigma=(1.8, 3.0))
        hero_panels = {
            "Truth (Shot " + str(hero_rec["shot"]) + ")": gt_2d,
            "IGNITE v3 Sample 1": all_k[0],
            "IGNITE v3 Sample 2": all_k[min(1, k_tot - 1)],
            f"Ens. Mean (K={k_tot})": ens_2d,
            "Blurred GT (MSE Proxy)": blur_2d,
        }

    if isinstance(proof1, dict):
        f1_png, f1_pdf = mse_critique_metrics.plot_proof1_ensemble_convergence(
            proof1, out_dir=figs_dir, hero_panels=hero_panels
        )
        figs["fig1_png"], figs["fig1_pdf"] = str(f1_png), str(f1_pdf)

    # Proof 2: Blau-Michaeli Perception-Distortion Frontier
    frontier_models: dict[str, dict[str, float]] = {}
    for key, label in (
        ("persistence", "Persistence"),
        ("blurred_gt", "Blurred GT"),
        ("rollout", "IGNITE v3 (Single Sample)"),
        ("ensemble_mean", "IGNITE v3 (Ensemble Mean)"),
    ):
        row = omv.get(key)
        if isinstance(row, dict) and row.get("nrmse") is not None:
            frontier_models[label] = {
                "nrmse": float(row["nrmse"]),
                "jtfs_kad": float(row["jtfs_kad"]) if row.get("jtfs_kad") is not None else float("nan"),
                "sharpness_2d_ratio": float(row["sharpness_2d_ratio"]) if row.get("sharpness_2d_ratio") is not None else float("nan"),
            }
    proof2 = mse_critique_metrics.compute_perception_distortion_frontier(
        frontier_models, distortion_key="nrmse", perception_key="jtfs_kad"
    )
    f2_png, f2_pdf = mse_critique_metrics.plot_proof2_perception_distortion(
        proof2, out_dir=figs_dir, ylabel="JTFS-KAD Distributional Error (lower = realistic)"
    )
    figs["fig2_png"], figs["fig2_pdf"] = str(f2_png), str(f2_pdf)

    # Proof 3: Subich Spectral Amplitude vs Coherence (1D 50 kHz D-alpha + 2D Mirnov OMV)
    da_truth_chunks: list[np.ndarray] = []
    da_samp_chunks: list[np.ndarray] = []
    da_ens_chunks: list[np.ndarray] = []
    da_blur_chunks: list[np.ndarray] = []

    # Also collect aligned arrays for Proof 4 (Jensen's Inequality & Extremes Audit)
    mir_k_list: list[np.ndarray] = []   # (K, F, T)
    mir_t_list: list[np.ndarray] = []   # (F, T)
    da_j_k_list: list[np.ndarray] = []  # (K, T_win)
    da_j_t_list: list[np.ndarray] = []  # (T_win,)
    slow_keys = (
        "thomson_scattering-n_e",
        "thomson_scattering-t_e",
        "interferometer-n_e_line",
        "summary-ip",
        "equilibrium-beta_normal",
    )
    slow_t_acc: dict[str, list[np.ndarray]] = {k: [] for k in slow_keys}
    slow_k_acc: dict[str, list[np.ndarray]] = {k: [] for k in slow_keys}

    for rec in shot_records:
        dec_seeds = rec["decoded_seeds"]
        if not dec_seeds:
            continue
        k0 = int(rec["k0"])
        n_f = int(dec_seeds[0]["n_frames"])
        lm = rec.get("live_mask")
        pred_idx = np.flatnonzero(np.asarray(lm, dtype=bool)[k0:n_f]) + k0 if lm is not None else np.arange(k0, n_f)
        if pred_idx.size < 8:
            continue

        # 50 kHz D-alpha chunks (fixed 2000-sample windows = 40 ms for crisp Welch PSD!)
        if "dalpha" in dec_seeds[0].get("fastts", {}):
            e0 = dec_seeds[0]["fastts"]["dalpha"]
            gt_w = np.asarray(e0["truth"], dtype=np.float64)[pred_idx, 0, :].reshape(-1)
            k_w = np.stack([np.asarray(d["fastts"]["dalpha"]["rollout"], dtype=np.float64)[pred_idx, 0, :].reshape(-1) for d in dec_seeds], axis=0)
            if np.isfinite(gt_w).all() and np.isfinite(k_w).all():
                win = 2000
                n_w = gt_w.size // win
                for wi in range(n_w):
                    sl = slice(wi * win, (wi + 1) * win)
                    gt_c = gt_w[sl]
                    k_c = k_w[:, sl]
                    da_truth_chunks.append(gt_c)
                    da_samp_chunks.append(k_c[0])
                    da_ens_chunks.append(np.mean(k_c, axis=0))
                    da_blur_chunks.append(ndimage.gaussian_filter1d(gt_c, sigma=6.0))
                if gt_w.size >= 4000:
                    da_j_t_list.append(gt_w[:4000])
                    da_j_k_list.append(k_w[:, :4000])

        # Mirnov OMV frames for Proof 4 (K, N, F, T)
        if "mirnov_omv" in dec_seeds[0].get("mirnov", {}):
            m0 = dec_seeds[0]["mirnov"]["mirnov_omv"]
            pok = np.asarray(m0["probe_ok"], dtype=bool)
            if pok.any():
                p_idx = int(np.flatnonzero(pok)[0])
                gt_m = np.asarray(m0["truth"], dtype=np.float64)[pred_idx, p_idx]  # (L, F, T)
                k_m = np.stack([np.asarray(d["mirnov"]["mirnov_omv"]["rollout"], dtype=np.float64)[pred_idx, p_idx] for d in dec_seeds], axis=0)
                for li in range(0, gt_m.shape[0], 2):
                    if np.isfinite(gt_m[li]).all() and np.isfinite(k_m[:, li]).all():
                        mir_t_list.append(gt_m[li])
                        mir_k_list.append(k_m[:, li])

        # Slow nonlinear observables for Proof 4
        sl0 = dec_seeds[0].get("slow", {})
        sl_t_map = sl0.get("truth", {})
        sl_fi_map = sl0.get("frame_idx", {})
        for sk in slow_keys:
            if sk not in sl_t_map:
                continue
            gt_s = np.asarray(sl_t_map[sk], dtype=np.float64)
            fi = np.asarray(sl_fi_map.get(sk, np.arange(gt_s.shape[-1])), dtype=np.int64)
            sel = np.isin(fi, pred_idx)
            if not sel.any():
                continue
            # Core channel (midpoint for 120-ch Thomson, ch 0 for scalar)
            ch = 60 if gt_s.ndim >= 2 and gt_s.shape[0] > 60 else 0
            gt_v = (gt_s[ch, sel] if gt_s.ndim >= 2 else gt_s[sel]).reshape(-1)
            k_vs = np.stack(
                [
                    (
                        np.asarray(d["slow"]["rollout"][sk], dtype=np.float64)[ch, sel]
                        if np.asarray(d["slow"]["rollout"][sk]).ndim >= 2
                        else np.asarray(d["slow"]["rollout"][sk], dtype=np.float64)[sel]
                    ).reshape(-1)
                    for d in dec_seeds
                ],
                axis=0,
            )
            # Align to equal sample count per frame (take frame means so Thomson & Ip share exact T!)
            f_u = pred_idx
            gt_f = np.array([np.nanmean(gt_v[fi[sel] == f_i]) if (fi[sel] == f_i).any() else np.nan for f_i in f_u])
            k_f = np.stack(
                [np.array([np.nanmean(k_vs[ki][fi[sel] == f_i]) if (fi[sel] == f_i).any() else np.nan for f_i in f_u]) for ki in range(k_vs.shape[0])],
                axis=0,
            )
            slow_t_acc[sk].append(gt_f)
            slow_k_acc[sk].append(k_f)

    proof3: dict[str, Any] = {}
    if da_truth_chunks:
        y_t = np.stack(da_truth_chunks, axis=0)
        proof3 = mse_critique_metrics.compare_subich_models(
            y_t,
            {
                "IGNITE v3 (Single Sample)": np.stack(da_samp_chunks, axis=0),
                f"IGNITE v3 (Ensemble Mean K={len(shot_records[0]['decoded_seeds'])})": np.stack(da_ens_chunks, axis=0),
                "Blurred GT (MSE Proxy)": np.stack(da_blur_chunks, axis=0),
            },
            mode="1d",
            fs=float(impulse_metrics.MAST_FASTTS_FS),
        )
        f3_png, f3_pdf = mse_critique_metrics.plot_proof3_subich_coherence(
            proof3, out_dir=figs_dir, freq_unit="Hz"
        )
        figs["fig3_png"], figs["fig3_pdf"] = str(f3_png), str(f3_pdf)

    # Proof 4: Jensen's Inequality & Extremes Audit across real Mirnov + 50 kHz D-alpha + Slow nonlinear physics
    mir_samples_arr = np.stack(mir_k_list, axis=1) if mir_k_list else None  # (K, N, F, T)
    mir_truth_arr = np.stack(mir_t_list, axis=0) if mir_t_list else None    # (N, F, T)
    mir_det_arr = np.mean(mir_samples_arr, axis=0) if mir_samples_arr is not None else None

    da_samples_arr = np.stack(da_j_k_list, axis=1) if da_j_k_list else None  # (K, N, T)
    da_truth_arr = np.stack(da_j_t_list, axis=0) if da_j_t_list else None    # (N, T)
    da_det_arr = np.mean(da_samples_arr, axis=0) if da_samples_arr is not None else None

    slow_truth_map: dict[str, np.ndarray] = {}
    slow_samples_map: dict[str, np.ndarray] = {}
    slow_det_map: dict[str, np.ndarray] = {}
    if all(slow_t_acc[k] for k in slow_keys):
        # Ensure identical concatenated length across all 5 slow observables
        min_len = min(sum(len(a) for a in slow_t_acc[k]) for k in slow_keys)
        for sk in slow_keys:
            gt_cat = np.concatenate(slow_t_acc[sk], axis=0)[:min_len]
            k_cat = np.concatenate(slow_k_acc[sk], axis=1)[:, :min_len]
            ok = np.isfinite(gt_cat) & np.isfinite(k_cat).all(axis=0)
            slow_truth_map[sk] = np.where(ok, gt_cat, np.nanmedian(gt_cat[np.isfinite(gt_cat)]) if np.isfinite(gt_cat).any() else 0.0)
            slow_samples_map[sk] = np.where(ok[None, :], k_cat, slow_truth_map[sk][None, :])
            slow_det_map[sk] = np.mean(slow_samples_map[sk], axis=0)

    proof4 = mse_critique_metrics.compute_jensen_nonlinear_audit(
        mirnov_samples=mir_samples_arr,
        mirnov_truth=mir_truth_arr,
        mirnov_det_mse=mir_det_arr,
        mirnov_is_log10=True,
        fastts_samples=da_samples_arr,
        fastts_truth=da_truth_arr,
        fastts_det_mse=da_det_arr,
        slow_samples=slow_samples_map or None,
        slow_truth=slow_truth_map or None,
        slow_det_mse=slow_det_map or None,
    )
    if proof4.get("observables"):
        f4_png, f4_pdf = mse_critique_metrics.plot_proof4_jensen_audit(proof4, out_dir=figs_dir)
        figs["fig4_png"], figs["fig4_pdf"] = str(f4_png), str(f4_pdf)

    return proof2, proof3, proof4, figs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("IGNITE MAST v3 MSE-vs-Generative Proof Suite (Proofs 1-4 + Figs 1-4)")
    p.add_argument("--synthetic", action="store_true", help="Run self-contained synthetic physics proof suite")
    p.add_argument("--ckpt", default="", help="Path to IGNITEv3Model checkpoint for real MAST cohort proofs")
    p.add_argument("--cache-dir", default=str(eval_v3.DEFAULT_CACHE_DIR))
    p.add_argument("--codecs-dir", default=str(eval_v3.DEFAULT_CODECS_DIR))
    p.add_argument("--out-dir", default=str(eval_v3.DEFAULT_EVAL_DIR / "mse_proof_suite"))
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--allow-sealed-test", action="store_true")
    p.add_argument("--sealed-log", default=str(eval_v3.DEFAULT_SEALED_TEST_LOG))
    p.add_argument("--n-shots", type=int, default=24)
    p.add_argument("--k-seeds", type=int, default=eval_v3.DEFAULT_K_EVAL)
    p.add_argument("--per-modality-gumbel-json", default="", help="JSON file or inline dict of per-modality gumbel scales")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    if args.synthetic or not args.ckpt:
        report = run_synthetic_mse_proof_suite(
            args.out_dir, k_samples=int(args.k_seeds), n_shots=min(int(args.n_shots), 12), seed=int(args.seed)
        )
        print(f"[v3_mse_proof_suite] synthetic proofs & figs 1-4 -> {args.out_dir}", flush=True)
        print(f"  NRMSE gain ratio: {report['proof1_ensemble_convergence']['nrmse_gain_ratio']:.3f}x", flush=True)
        return 0

    eval_v3.check_sealed_test_guard(
        args.split,
        allow_sealed_test=bool(args.allow_sealed_test),
        eval_key="mse_proof_suite_v3",
        ckpt_tag=Path(args.ckpt).stem,
        sealed_log_path=args.sealed_log,
    )

    gumbel_arg = _load_per_modality_gumbel(args.per_modality_gumbel_json)
    scorecard, shot_records = eval_v3.evaluate_rollout_cohort_v3(
        args.ckpt,
        split=args.split,
        cache_dir=args.cache_dir,
        codecs_dir=args.codecs_dir,
        n_shots=int(args.n_shots),
        n_seeds=int(args.k_seeds),
        seed_base=int(args.seed),
        gumbel=gumbel_arg,
        include_sanity=True,
        load_camera=False,
        allow_sealed_test=bool(args.allow_sealed_test),
        sealed_log_path=args.sealed_log,
        device=args.device,
        return_records=True,
    )
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    figs_dir = odir / "figures"

    proof1 = scorecard["mirnov"]["omv"].get("ensemble_convergence")
    proof2, proof3, proof4, figs = _assemble_real_cohort_proofs_3_and_4(shot_records, scorecard, figs_dir)

    out_doc = spectral_metrics.sanitize_json(
        {
            "mode": "checkpoint",
            "ckpt": str(args.ckpt),
            "split": str(args.split),
            "k_samples": int(args.k_seeds),
            "n_shots": int(len(shot_records)),
            "gumbel": gumbel_arg,
            "scorecard": scorecard,
            "proof1_ensemble_convergence": proof1,
            "proof2_perception_distortion": proof2,
            "proof3_subich_spectral": proof3,
            "proof4_jensen_audit": proof4,
            "figures": figs,
        }
    )
    dynamics_v3.save_json_atomic(out_doc, odir / "mse_proof_suite.json", indent=2)
    if isinstance(proof1, dict):
        (odir / "mse_proof_suite.md").write_text(_format_proof_markdown(out_doc), encoding="utf-8")
    print(f"[v3_mse_proof_suite] checkpoint proofs 1-4 & figs 1-4 -> {odir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
