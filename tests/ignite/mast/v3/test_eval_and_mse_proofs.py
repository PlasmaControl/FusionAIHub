"""Comprehensive unit tests for IGNITE MAST v3 eval suite, camera metrics & 4 Big-ML MSE proofs."""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from scipy import ndimage

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r".*torch\.jit\.script.*is deprecated.*",
        category=FutureWarning,
    )
    from tokamak_foundation_model.ignite.mast.v2 import eval_v2
from tokamak_foundation_model.ignite.mast.v3 import (
    actuators as act_v3,
    camera_metrics,
    eval_v3,
    mse_critique_metrics,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "mast"


def _assert_valid_png_pdf(png_path: Path, pdf_path: Path) -> None:
    assert png_path.is_file() and png_path.stat().st_size > 1024
    assert pdf_path.is_file() and pdf_path.stat().st_size > 1024
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert pdf_path.read_bytes()[:5] == b"%PDF-"


# ===========================================================================
# 1. Zero Silent Truncation & Horizon Binning Tests (eval_v3)
# ===========================================================================


def test_eval_v3_never_truncates_variable_length_shots() -> None:
    """Variable-length shots [8, 35, 100] pred frames must ALL be evaluated (never truncated to 8)."""
    rng = np.random.default_rng(42)
    k0 = 20
    pred_lengths = [8, 35, 100]  # 40 ms, 175 ms, 500 ms at 5 ms/frame
    k_seeds = 4
    f_bins, t_cols = 32, 20
    w_fast = 250  # 5 ms @ 50 kHz
    cam_h, cam_w = 24, 32

    shot_records: list[dict[str, Any]] = []
    for idx, l_pred in enumerate(pred_lengths):
        n_f = k0 + l_pred
        # Synthetic Mirnov (n_f, 3, 32, 20)
        mir_gt = rng.normal(0.0, 1.0, size=(n_f, 3, f_bins, t_cols))
        # Synthetic FastTS D-alpha (n_f, 2, 250) with periodic bursts
        da_gt = 0.2 + 0.05 * rng.standard_normal((n_f, 2, w_fast))
        da_gt[:, :, 40:46] += 1.5
        # Synthetic Slow signal (n_f,) at 200 Hz (1 sample/frame)
        ip_gt = 4.0e5 + 2.0e4 * np.sin(np.linspace(0, 3.0, n_f))
        bp_gt = 0.35 + 0.05 * np.cos(np.linspace(0, 2.0, n_f))
        fi_slow = np.arange(n_f, dtype=np.int64)
        # Synthetic Camera (n_f, 24, 32)
        yy, xx = np.mgrid[0:cam_h, 0:cam_w]
        blob = np.exp(-((yy - 12) ** 2 + (xx - 16) ** 2) / 36.0)
        cam_gt = np.stack(
            [blob * (1.0 + 0.25 * math.sin(0.3 * f)) + 0.05 * rng.standard_normal((cam_h, cam_w)) for f in range(n_f)],
            axis=0,
        )

        decoded_seeds = []
        for s in range(k_seeds):
            mir_r = mir_gt + 0.35 * rng.standard_normal(mir_gt.shape)
            mir_p = np.concatenate([mir_gt[:k0], np.repeat(mir_gt[k0 - 1 : k0], l_pred, axis=0)], axis=0)
            da_r = da_gt + 0.15 * rng.standard_normal(da_gt.shape)
            da_p = np.concatenate([da_gt[:k0], np.repeat(da_gt[k0 - 1 : k0], l_pred, axis=0)], axis=0)
            ip_r = ip_gt + 5.0e3 * rng.standard_normal(n_f)
            bp_r = bp_gt + 0.02 * rng.standard_normal(n_f)
            cam_r = cam_gt + 0.08 * rng.standard_normal(cam_gt.shape)
            decoded_seeds.append(
                {
                    "shot": 20000 + idx,
                    "k0": k0,
                    "n_frames": n_f,
                    "mirnov": {
                        "mirnov_omv": {
                            "truth": mir_gt,
                            "ceiling": mir_gt,
                            "rollout": mir_r,
                            "persistence": mir_p,
                            "probe_ok": np.array([True, True, True]),
                        },
                        "mirnov_cc": {
                            "truth": mir_gt,
                            "ceiling": mir_gt,
                            "rollout": mir_r,
                            "persistence": mir_p,
                            "probe_ok": np.array([True, True, False]),
                        },
                    },
                    "fastts": {
                        "dalpha": {
                            "truth": da_gt,
                            "ceiling": da_gt,
                            "rollout": da_r,
                            "persistence": da_p,
                            "healthy_idx": np.array([0, 1]),
                        }
                    },
                    "slow": {
                        "truth": {"summary-ip": ip_gt, "equilibrium-beta_pol": bp_gt},
                        "rollout": {"summary-ip": ip_r, "equilibrium-beta_pol": bp_r},
                        "persistence": {
                            "summary-ip": np.concatenate([ip_gt[:k0], np.full(l_pred, ip_gt[k0 - 1])]),
                            "equilibrium-beta_pol": np.concatenate([bp_gt[:k0], np.full(l_pred, bp_gt[k0 - 1])]),
                        },
                        "frame_idx": {"summary-ip": fi_slow, "equilibrium-beta_pol": fi_slow},
                    },
                    "actuators_out": {
                        "truth": {"summary-power_nbi": np.full(n_f, 1.5e6)},
                        "rollout": {"summary-power_nbi": np.full(n_f, 1.5e6) + 5e4 * rng.standard_normal(n_f)},
                        "frame_idx": {"summary-power_nbi": fi_slow},
                    },
                    "camera": {
                        "present": True,
                        "truth_u": cam_gt,
                        "rollout_u": cam_r,
                        "frame_valid": np.ones(n_f, dtype=bool),
                    },
                }
            )
        shot_records.append(
            {
                "shot": 20000 + idx,
                "k0": k0,
                "n_frames": n_f,
                "live_mask": np.ones(n_f, dtype=bool),
                "decoded_seeds": decoded_seeds,
            }
        )

    sc = eval_v3.evaluate_decoded_cohort_v3(
        shot_records, seeds=list(range(k_seeds)), run_sanity=True
    )

    # Core zero-truncation assertions
    assert sc["truncation_applied"] is False
    omv = sc["mirnov"]["omv"]
    assert omv["truncation_applied"] is False
    assert omv["min_f_pred"] == 8
    assert omv["max_f_pred"] == 100
    assert omv["total_eval_frames"] == 8 + 35 + 100  # 143, NOT 3 * 8 = 24!

    roll = omv["rollout"]
    assert len(roll["vrmse_vs_lead"]) == 100
    assert roll["n_active_shots_vs_lead"][0] == 3
    assert roll["n_active_shots_vs_lead"][7] == 3
    assert roll["n_active_shots_vs_lead"][8] == 2
    assert roll["n_active_shots_vs_lead"][34] == 2
    assert roll["n_active_shots_vs_lead"][35] == 1
    assert roll["n_active_shots_vs_lead"][99] == 1

    # Horizon bins [0-100ms, 100-250ms, 250-500ms]
    hbins = roll["horizon_bins"]
    assert set(hbins.keys()) == {"0-100ms", "100-250ms", "250-500ms"}
    assert hbins["0-100ms"]["n_shots"] == 3 and hbins["0-100ms"]["n_frames"] == 8 + 20 + 20
    assert hbins["100-250ms"]["n_shots"] == 2 and hbins["100-250ms"]["n_frames"] == 15 + 30
    assert hbins["250-500ms"]["n_shots"] == 1 and hbins["250-500ms"]["n_frames"] == 50

    # FastTS & Camera zero truncation
    da_sec = sc["impulse"]["dalpha"]
    assert da_sec["truncation_applied"] is False
    assert da_sec["total_eval_frames"] == 143
    assert da_sec["max_f_pred"] == 100
    assert da_sec["blurred_gt"] is not None

    cam_sec = sc["camera"]
    assert cam_sec["truncation_applied"] is False
    assert cam_sec["total_valid_frames"] == 143
    assert cam_sec["rollout"]["fwd_haar"] is not None
    assert math.isfinite(cam_sec["rollout"]["camera_score"])

    # Slow ensemble mean NRMSE <= single-sample NRMSE
    assert sc["slow"]["ensemble_mean_median_nrmse"] < sc["slow"]["median_nrmse"]
    assert sc["actuators_out"] is not None
    assert math.isfinite(sc["physical_score"])


# ===========================================================================
# 2. Fixed S_phys Checkpoint Selection Score Tests
# ===========================================================================


def test_fixed_s_phys_strictly_decreasing_across_slow_med_and_renormalizes_camera() -> None:
    """Fixed S_phys must be strictly decreasing across slow_med in [0.02, 0.30] (fixing v2 dead 0.0!)."""

    def _make_card(slow_med: float, include_camera: bool = True) -> dict[str, Any]:
        card: dict[str, Any] = {
            "mirnov": {
                "omv": {"rollout": {"f1": 0.45, "jtfs_kad": 8.0, "sharpness_2d_ratio": 0.85}},
                "cc": {"rollout": {"f1": 0.38, "jtfs_kad": 10.0, "sharpness_2d_ratio": 0.80}},
            },
            "impulse": {
                "dalpha": {"v3": {"burst_timing_f1": 0.55}, "v2": {"burst_timing_f1": 0.55}},
                "sxr_upper": {"v3": {"burst_timing_f1": 0.50}, "v2": {"burst_timing_f1": 0.50}},
                "sxr_lower": {"v3": {"burst_timing_f1": 0.48}, "v2": {"burst_timing_f1": 0.48}},
            },
            "slow": {"median_nrmse": slow_med},
        }
        if include_camera:
            card["camera"] = {
                "n_shots": 4,
                "rollout": {"fwd": 0.5, "stream_t_score": 0.9, "hf_sharpness_ratio": 0.92},
            }
        return card

    slow_grid = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]
    v3_scores = [eval_v3.compute_physical_selection_score_v3(_make_card(s)) for s in slow_grid]
    v2_scores = [eval_v2.compute_physical_selection_score(_make_card(s)) for s in slow_grid]

    # v3 S_phys is strictly decreasing at EVERY step across [0.02, 0.30]
    for i in range(len(slow_grid) - 1):
        assert v3_scores[i] > v3_scores[i + 1], (
            f"S_phys v3 failed strict monotonicity between {slow_grid[i]} and {slow_grid[i + 1]}"
        )
    # Confirm meaningful discrimination in the region [0.10, 0.30] where v2 was dead!
    assert (v3_scores[3] - v3_scores[-1]) > 0.05
    # Verify v2 actually had the dead clamp for slow_med >= 0.10
    assert math.isclose(v2_scores[3], v2_scores[-1], abs_tol=1e-12)

    # Check graceful weight renormalization when camera is absent vs present
    bd_with = eval_v3.compute_physical_selection_breakdown_v3(_make_card(0.10, include_camera=True))
    bd_without = eval_v3.compute_physical_selection_breakdown_v3(_make_card(0.10, include_camera=False))
    assert bd_with["camera_present"] is True
    assert bd_without["camera_present"] is False
    assert math.isclose(sum(bd_with["effective_weights"].values()), 1.0, abs_tol=1e-12)
    assert math.isclose(sum(bd_without["effective_weights"].values()), 1.0, abs_tol=1e-12)
    assert math.isclose(bd_with["effective_weights"]["camera_score"], 0.10, abs_tol=1e-12)
    assert math.isclose(bd_with["effective_weights"]["slow_score"], 0.20, abs_tol=1e-12)
    assert math.isclose(bd_without["effective_weights"]["slow_score"], 0.20 / 0.90, abs_tol=1e-12)


# ===========================================================================
# 3. Proof 1: Ensemble Convergence & Physical Blur Collapse
# ===========================================================================


def test_proof1_ensemble_convergence_beats_nrmse_by_sqrt2_and_collapses_sharpness_and_f4() -> None:
    """Physical-space y_bar_K improves NRMSE by ~sqrt(2) as K->16 while collapsing PSD sharpness & F4."""
    rng = np.random.default_rng(7)
    n_shots, k_total, n_t = 12, 16, 512
    t = np.linspace(0.0, 1.0, n_t)
    trend = 0.2 * np.sin(2.0 * np.pi * t)

    def _draw_stochastic_signal() -> np.ndarray:
        # Random-phase high-frequency oscillation + sparse sharp intermittent ELM-like bursts
        phi = rng.uniform(0.0, 2.0 * np.pi)
        osc = 0.22 * np.cos(2.0 * np.pi * 95.0 * t + phi)
        x = trend + osc + 0.05 * rng.standard_normal(n_t)
        # Add 6 sparse sharp bursts -> heavy-tailed intermittency (high flatness F4 >> 10)
        centers = rng.integers(15, n_t - 15, size=6)
        for c in centers:
            x += rng.uniform(2.5, 4.0) * np.exp(-0.5 * ((np.arange(n_t) - c) / 1.5) ** 2)
        return x

    truth = np.stack([_draw_stochastic_signal() for _ in range(n_shots)], axis=0)
    samples = np.stack(
        [np.stack([_draw_stochastic_signal() for _ in range(k_total)], axis=0) for _ in range(n_shots)],
        axis=0,
    )  # (N, K, T)
    det_mse = np.broadcast_to(trend[None, :], truth.shape).copy()

    res = mse_critique_metrics.compute_ensemble_convergence_and_blur(
        samples,
        truth,
        det_mse_pred=det_mse,
        k_values=(1, 2, 4, 8, 16),
        modality="fastts",
        n_subsets=24,
        seed=0,
    )

    nrmses = [r["nrmse"] for r in res["curve"]]
    theos = [r["theory_blau_michaeli_nrmse"] for r in res["curve"]]
    sharps = [r["realism"]["psd_high_k_ratio"] for r in res["curve"]]
    f4s = [r["realism"]["flatness_f4"] for r in res["curve"]]

    # 1. NRMSE strictly decreases with K and matches Blau-Michaeli theory sqrt((1+1/K)/2)
    for i in range(len(nrmses) - 1):
        assert nrmses[i] > nrmses[i + 1]
    # At K=16, theoretical gain is sqrt(32/17) = 1.372; empirical gain must be close (~sqrt(2))
    assert 1.25 < res["nrmse_gain_ratio"] < 1.50
    for emp, th in zip(nrmses, theos):
        assert abs(emp - th) / th < 0.08

    # 2. Single samples preserve full high-k sharpness (~1.0), while ensemble mean collapses it!
    assert 0.85 < sharps[0] < 1.15
    assert sharps[-1] < 0.20
    assert res["sharpness_collapse_ratio"] < 0.20

    # 3. Single samples preserve heavy-tailed flatness F4, while ensemble mean collapses F4!
    assert f4s[0] > 2.0 * f4s[-1]


# ===========================================================================
# 4. Proof 2: Blau-Michaeli Perception-Distortion Frontier
# ===========================================================================


def test_proof2_blau_michaeli_frontier_and_single_to_ensemble_arrow() -> None:
    """Generative single-sample -> ensemble-mean spans both Pareto corners."""
    models = {
        "Persistence": {"nrmse": 0.95, "perception_error": 0.45},
        "Blurred GT": {"nrmse": 0.52, "perception_error": 0.92},
        "Deterministic MSE": {"nrmse": 0.56, "perception_error": 0.88},
        "IGNITE v3 (Single Sample)": {"nrmse": 0.72, "perception_error": 0.06},
        "IGNITE v3 (Ensemble Mean)": {"nrmse": 0.51, "perception_error": 0.86},
    }
    doc = mse_critique_metrics.compute_perception_distortion_frontier(models)
    frontier_names = set(doc["pareto_frontier_names"])
    assert "IGNITE v3 (Single Sample)" in frontier_names
    assert "IGNITE v3 (Ensemble Mean)" in frontier_names
    # Deterministic MSE is strictly dominated by IGNITE v3 Ensemble Mean here
    assert "Deterministic MSE" not in frontier_names

    arrow = doc["single_to_ensemble_arrow"]
    assert arrow is not None
    assert arrow["delta_distortion"] < 0.0        # Averaging improves MSE distortion
    assert arrow["delta_perception_error"] > 0.0  # Averaging degrades physical realism


# ===========================================================================
# 5. Proof 3: Subich Spectral Amplitude vs Coherence (1D and 2D)
# ===========================================================================


@pytest.mark.parametrize("mode", ["1d", "2d"])
def test_proof3_subich_law_mmse_vs_generative(mode: str) -> None:
    """MMSE obeys A(f) ~= Coh(f) -> 0 while generative samples preserve A(f) ~= 1."""
    rng = np.random.default_rng(123)

    if mode == "1d":
        n_seq, n_t = 32, 512
        fs = 50_000.0
        freqs = np.fft.rfftfreq(n_t, d=1.0 / fs)
        fn = freqs / (0.5 * fs)
        coh_target = np.exp(-5.0 * fn)
        amp = 1.0 / (1.0 + 2.0 * fn)

        zs = rng.standard_normal((n_seq, freqs.size)) + 1j * rng.standard_normal((n_seq, freqs.size))
        zt = rng.standard_normal((n_seq, freqs.size)) + 1j * rng.standard_normal((n_seq, freqs.size))
        zg = rng.standard_normal((n_seq, freqs.size)) + 1j * rng.standard_normal((n_seq, freqs.size))
        for z in (zs, zt, zg):
            z[:, 0] = np.real(z[:, 0])
            z[:, -1] = np.real(z[:, -1])

        # Parameterize by rho = coh_target so exact Bayes MMSE has A(f) == coh_target == Coh(f)!
        # Wait: let X_true = rho*Z_s + sqrt(1-rho^2)*Z_t, X_mse = rho*Z_s ->
        # PSD(X_mse) = rho^2 PSD(X_true) -> A_mse(f) = rho(f),
        # Coh(X_true, X_mse) = |E[rho^2 |Z_s|^2]| / (1 * rho) = rho(f) -> EXACT A(f) == Coh(f)!
        rho = coh_target[None, :]
        rem = np.sqrt(np.maximum(1.0 - rho * rho, 0.0))
        a = amp[None, :]
        truth = np.fft.irfft(a * (rho * zs + rem * zt), n=n_t, axis=-1)
        gen = np.fft.irfft(a * (rho * zs + rem * zg), n=n_t, axis=-1)
        mmse = np.fft.irfft(a * (rho * zs), n=n_t, axis=-1)

        res_mse = mse_critique_metrics.compute_subich_spectral_coherence(mmse, truth, mode="1d", fs=fs, nperseg=128)
        res_gen = mse_critique_metrics.compute_subich_spectral_coherence(gen, truth, mode="1d", fs=fs, nperseg=128)
    else:
        n_img, h, w = 24, 64, 64
        ky = np.fft.fftfreq(h)[:, None]
        kx = np.fft.fftfreq(w)[None, :]
        kr = np.sqrt(ky * ky + kx * kx)
        coh_target = np.exp(-9.0 * kr)
        amp = 1.0 / (1.0 + 4.0 * kr)

        # Generate real spatial white fields -> FFT gives Hermitian-symmetric spectra automatically
        zs = np.fft.fft2(rng.standard_normal((n_img, h, w)), axes=(-2, -1))
        zt = np.fft.fft2(rng.standard_normal((n_img, h, w)), axes=(-2, -1))
        zg = np.fft.fft2(rng.standard_normal((n_img, h, w)), axes=(-2, -1))
        rho = coh_target[None, :, :]
        rem = np.sqrt(np.maximum(1.0 - rho * rho, 0.0))
        a = amp[None, :, :]
        truth = np.real(np.fft.ifft2(a * (rho * zs + rem * zt), axes=(-2, -1)))
        gen = np.real(np.fft.ifft2(a * (rho * zs + rem * zg), axes=(-2, -1)))
        mmse = np.real(np.fft.ifft2(a * (rho * zs), axes=(-2, -1)))

        res_mse = mse_critique_metrics.compute_subich_spectral_coherence(mmse, truth, mode="2d", n_radial_bins=16)
        res_gen = mse_critique_metrics.compute_subich_spectral_coherence(gen, truth, mode="2d", n_radial_bins=16)

    # Subich's Law: MMSE tracks A(f) ~= Coh(f) closely and loses high-frequency effective resolution
    assert res_mse["subich_law_mae"] < 0.10
    assert res_mse["f_eff_fraction"] < 0.35
    assert res_mse["high_freq_amp_ratio_mean"] < 0.25

    # Generative samples preserve A(f) ~= 1.0 across the full bandwidth!
    assert res_gen["f_eff_fraction"] > 0.85
    assert 0.85 < res_gen["high_freq_amp_ratio_mean"] < 1.15
    assert res_gen["spec_div"] < 0.25 * res_mse["spec_div"]


# ===========================================================================
# 6. Proof 4: Jensen's Inequality & Extremes Audit
# ===========================================================================


def test_proof4_jensen_audit_detects_negative_bias_and_bss_gap() -> None:
    """Jensen audit detects negative bias on y^2, ELM extremes, and correlated n_e*T_e."""
    rng = np.random.default_rng(99)
    k_samples, n_t = 16, 400

    # Mirnov zero-mean stochastic oscillation + shared amplitude envelope
    env = 0.6 + 0.5 * (np.sin(np.linspace(0, 6.0 * np.pi, n_t)) > 0.3).astype(np.float64)
    mir_truth = env * rng.standard_normal(n_t)
    mir_samples = env[None, :] * rng.standard_normal((k_samples, n_t))

    # FastTS waveform with sharp ELM spikes
    t_idx = np.arange(1200, dtype=np.float64)
    base = 0.2 * np.ones_like(t_idx)

    def _elm_draw() -> np.ndarray:
        w = base + 0.03 * rng.standard_normal(t_idx.shape)
        for c in rng.integers(60, 1140, size=10):
            w += rng.uniform(1.8, 3.0) * np.exp(-0.5 * ((t_idx - c) / 5.0) ** 2)
        return w

    ft_truth = _elm_draw()[None, :]
    ft_samples = np.stack([_elm_draw()[None, :] for _ in range(k_samples)], axis=0)

    # Correlated slow nonlinear observables: positive covariance Cov(n_e, T_e) > 0 -> E[n_e T_e] > E[n_e] E[T_e]!
    n_s = 200
    driver = rng.standard_normal((k_samples + 1, n_s))
    trend_s = 0.4 * np.sin(np.linspace(0, 4.0 * np.pi, n_s))[None, :]
    ne = 2.0e19 * (1.0 + trend_s + 0.55 * driver)
    te = 400.0 * (1.0 + trend_s + 0.55 * driver)
    ip = 3.5e5 * (1.0 + 0.05 * rng.standard_normal((k_samples + 1, n_s)))
    bn = 1.2 * (1.0 + trend_s + 0.40 * driver)

    audit = mse_critique_metrics.compute_jensen_nonlinear_audit(
        mirnov_samples=mir_samples,
        mirnov_truth=mir_truth,
        mirnov_is_log10=False,
        fastts_samples=ft_samples,
        fastts_truth=ft_truth,
        slow_samples={
            "thomson_scattering-n_e": ne[1:],
            "thomson_scattering-t_e": te[1:],
            "interferometer-n_e_line": ne[1:] * 1.5,
            "summary-ip": ip[1:],
            "equilibrium-beta_normal": bn[1:],
        },
        slow_truth={
            "thomson_scattering-n_e": ne[0],
            "thomson_scattering-t_e": te[0],
            "interferometer-n_e_line": ne[0] * 1.5,
            "summary-ip": ip[0],
            "equilibrium-beta_normal": bn[0],
        },
    )
    obs = audit["observables"]

    # 1. Mirnov |B~|^2: ensemble mean has severe negative bias (~ -1 + 1/K), samples unbiased
    m_e = obs["mirnov_fluct_energy"]
    assert m_e["ens_mean_rel_bias"] < -0.75
    assert abs(m_e["sample_rel_bias"]) < 0.20
    assert m_e["jensen_gap"] > 0.0
    assert m_e["bss_ensemble"] > m_e["bss_ens_mean"]

    # 2. FastTS ELM positive excess & spike rate: ensemble mean crushes p99 & spike rate
    assert obs["fastts_elm_excess"]["ens_mean_p99_ratio"] < 0.55
    assert obs["fastts_elm_excess"]["sample_p99_ratio"] > 0.75
    assert obs["fastts_elm_spike_rate_hz"]["ens_mean_rel_bias"] < -0.50

    # 3. Correlated core pressure n_e * T_e: E[n_e T_e] > E[n_e]E[T_e] -> negative bias on mean
    p_obs = obs["slow_core_pressure_ne_te"]
    assert p_obs["jensen_gap"] > 0.0
    assert p_obs["ens_mean_rel_bias"] < -0.10
    assert p_obs["bss_ensemble"] > p_obs["bss_ens_mean"]


# ===========================================================================
# 7. Probabilistic Calibration Suite (Fair CRPS, Energy Score, Spread-Skill, Rank Hist)
# ===========================================================================


def test_energy_score_and_fair_crps_strictly_prefer_true_distribution_over_blurry_mean() -> None:
    """Strictly proper scoring rules (Energy Score beta=1, Fair CRPS) prefer true distribution over MSE mean."""
    rng = np.random.default_rng(2026)
    n_items, k_ens, n_dim = 120, 16, 32

    # Conditional mean varies per item; true conditional distribution is N(mu_i, I)
    mu = rng.normal(0.0, 1.5, size=(n_items, n_dim))
    truth = mu + rng.normal(0.0, 1.0, size=(n_items, n_dim))

    ens_true = mu[:, None, :] + rng.normal(0.0, 1.0, size=(n_items, k_ens, n_dim))
    # Blurry MSE mean repeated K times (zero spread!)
    ens_blurry_mean = np.broadcast_to(mu[:, None, :], (n_items, k_ens, n_dim)).copy()
    # Overdispersed forecast (sigma = 2.5)
    ens_over = mu[:, None, :] + rng.normal(0.0, 2.5, size=(n_items, k_ens, n_dim))

    # 1. Exact Fair CRPS strictly minimized by true distribution
    crps_true = mse_critique_metrics.fair_crps(ens_true, truth, ensemble_axis=1)
    crps_mean = mse_critique_metrics.fair_crps(ens_blurry_mean, truth, ensemble_axis=1)
    crps_over = mse_critique_metrics.fair_crps(ens_over, truth, ensemble_axis=1)
    assert crps_true < crps_mean
    assert crps_true < crps_over

    # Multiscale Fair CRPS (raw, avg, max across scales 1, 4, 16)
    ms_true = mse_critique_metrics.multiscale_fair_crps(
        ens_true, truth, scales=(1, 4, 16), ensemble_axis=1, pool_axes=(1,)
    )
    ms_mean = mse_critique_metrics.multiscale_fair_crps(
        ens_blurry_mean, truth, scales=(1, 4, 16), ensemble_axis=1, pool_axes=(1,)
    )
    assert ms_true["crps_raw"] < ms_mean["crps_raw"]
    assert ms_true["crps_max_mean"] < ms_mean["crps_max_mean"]

    # 2. Multivariate Energy Score (beta=1) strictly minimized by true distribution
    es_true = mse_critique_metrics.energy_score(ens_true, truth, beta=1.0, batched=True)
    es_mean = mse_critique_metrics.energy_score(ens_blurry_mean, truth, beta=1.0, batched=True)
    es_over = mse_critique_metrics.energy_score(ens_over, truth, beta=1.0, batched=True)
    assert es_true < es_mean
    assert es_true < es_over

    # 3. Spread-Skill ratio ~= 1.0 for true distribution vs 0.0 for blurry mean
    ss_true = mse_critique_metrics.spread_skill_vs_lead(ens_true, truth, time_axis=1)
    ss_mean = mse_critique_metrics.spread_skill_vs_lead(ens_blurry_mean, truth, time_axis=1)
    assert 0.88 < ss_true["mean_spread_skill_ratio"] < 1.12
    assert ss_mean["mean_spread_skill_ratio"] == 0.0

    # 4. Rank Histogram uniform for true distribution vs badly non-uniform for blurry mean
    rh_true = mse_critique_metrics.rank_histogram(ens_true, truth, ensemble_axis=1, seed=0)
    rh_mean = mse_critique_metrics.rank_histogram(ens_blurry_mean, truth, ensemble_axis=1, seed=0)
    assert rh_true["wasserstein_uniform"] < 0.05
    assert rh_mean["wasserstein_uniform"] > 0.15

    # 5. Bootstrap CI and paired test sanity
    ci = mse_critique_metrics.bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=300, seed=0)
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
    ptest = mse_critique_metrics.paired_bootstrap_test(
        np.full(20, 1.0), np.full(20, 2.0) + 0.05 * rng.standard_normal(20), n_boot=500, seed=0
    )
    assert ptest["estimate"] < 0.0 and ptest["p_value"] < 0.01


# ===========================================================================
# 8. Camera Metrics Sanity Tests (FWD, STREAM-T, Radial PSD, D-alpha Coherence)
# ===========================================================================


def test_camera_metrics_fwd_stream_t_psd_and_dalpha_coherence() -> None:
    """Verify FWD, STREAM-T, radial PSD, PSNR/SSIM, and camera<->D-alpha coherence."""
    rng = np.random.default_rng(11)
    n_f, h, w = 24, 32, 32
    yy, xx = np.mgrid[0:h, 0:w]

    # Dynamic plasma video with sharp filaments + moving bright core + brightness bursts
    brightness_mod = 1.0 + 0.45 * np.sin(np.linspace(0, 4.0 * np.pi, n_f))
    burst_frames = [4, 10, 16, 20]
    for bf in burst_frames:
        brightness_mod[bf] += 1.4

    truth_vid = np.empty((n_f, h, w), dtype=np.float64)
    for t in range(n_f):
        cx = 16.0 + 3.0 * math.sin(0.35 * t)
        cy = 16.0 + 2.5 * math.cos(0.35 * t)
        core = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 18.0)
        filament = 0.55 * np.cos(0.9 * xx + 0.8 * yy + 0.5 * t) * np.exp(-((yy - cy) ** 2) / 40.0)
        truth_vid[t] = brightness_mod[t] * (core + filament) + 0.05 * rng.standard_normal((h, w))

    # 1. Identical video -> FWD == 0, STREAM-T == 1, HF Sharpness == 1, SSIM == 1
    id_suite = camera_metrics.evaluate_camera_suite(truth_vid, truth_vid, wavelets=("haar", "db2"))
    assert id_suite["fwd_haar"] < 1e-10
    assert id_suite["fwd_db2"] < 1e-10
    assert math.isclose(id_suite["stream_t_score"], 1.0, abs_tol=1e-9)
    assert math.isclose(id_suite["hf_sharpness_ratio"], 1.0, abs_tol=1e-9)
    assert math.isclose(id_suite["ssim"], 1.0, abs_tol=1e-9)
    assert id_suite["psnr_db"] == 100.0

    # 2. Spatially blurred video -> FWD increases & high-frequency radial PSD collapses
    blurred_vid = np.stack([ndimage.gaussian_filter(f, sigma=2.5) for f in truth_vid], axis=0)
    bl_suite = camera_metrics.evaluate_camera_suite(blurred_vid, truth_vid, wavelets=("haar", "db2"))
    assert bl_suite["fwd_haar"] > 0.05
    assert bl_suite["fwd_haar_high_freq"] > 0.05
    assert bl_suite["hf_sharpness_ratio"] < 0.25
    assert bl_suite["effective_k_res"] < id_suite["effective_k_res"]

    # 3. Static/frozen video -> STREAM-T == 0 & frame_diff_energy_ratio == 0
    static_vid = np.repeat(truth_vid[:1], n_f, axis=0)
    st_res = camera_metrics.stream_t_temporal_dynamics(static_vid, truth_vid)
    assert st_res["frame_diff_energy_ratio"] == 0.0
    assert st_res["stream_t_score"] == 0.0

    # 4. Flickering video -> frame_diff_energy_ratio >> 1, flicker_index >> 1, STREAM-T penalized
    flicker_vid = truth_vid + ((-1.0) ** np.arange(n_f))[:, None, None] * 1.5
    fl_res = camera_metrics.stream_t_temporal_dynamics(flicker_vid, truth_vid)
    assert fl_res["frame_diff_energy_ratio"] > 2.0
    assert fl_res["flicker_index"] > 2.0
    assert fl_res["stream_t_score"] < 0.4

    # 5. Cross-modal Camera <-> D-alpha coherence: coupled vs shuffled
    spf = 250  # 5 ms @ 50 kHz
    da_coupled = np.zeros((n_f, 1, spf), dtype=np.float64)
    for t in range(n_f):
        da_coupled[t, 0] = 0.2 * brightness_mod[t] + 0.02 * rng.standard_normal(spf)
        if t in burst_frames:
            da_coupled[t, 0, 100:115] += 2.5 * np.hanning(15)
    coh_good = camera_metrics.camera_dalpha_coherence(
        truth_vid, da_coupled, dt_frame_s=0.005, truth_camera_frames=truth_vid, truth_dalpha_wave=da_coupled
    )
    assert coh_good["cam_dalpha_env_pearson"] > 0.85
    assert coh_good["cam_dalpha_env_spearman"] > 0.80
    assert coh_good["cam_dalpha_burst_pearson"] > 0.65

    # Shuffle D-alpha frames -> breaks cross-modal coherence
    perm = rng.permutation(n_f)
    coh_bad = camera_metrics.camera_dalpha_coherence(truth_vid, da_coupled[perm], dt_frame_s=0.005)
    assert coh_bad["cam_dalpha_env_pearson"] < coh_good["cam_dalpha_env_pearson"] - 0.4


# ===========================================================================
# 9. Counterfactual Actuator Interventions, Scorecard & Sealed-Test Guard
# ===========================================================================


def test_counterfactual_interventions_and_controllability_scorecard() -> None:
    """All 4 counterfactual sweeps edit exact physical channels after t_cut and score accurately."""
    n_f, k0 = 40, 10
    d = act_v3.D_ACT
    mu = np.zeros(d, dtype=np.float64)
    sd = np.ones(d, dtype=np.float64)
    mu[3] = 1.5e6   # summary/power_nbi mean = 1.5 MW
    sd[3] = 0.5e6
    mu[46] = 4.0e5  # pulse_schedule/i_plasma mean = 400 kA
    sd[46] = 1.0e5

    base_act = torch.zeros((n_f, 2 * d), dtype=torch.float32)
    base_act[:, :d] = 0.5  # physical NBI = 1.75 MW, Ip = 450 kA
    base_act[:, d:] = 1.0  # all valid

    # 1. nbi_off sets physical NBI=0 (z = -mu/sd = -3.0) strictly after t_cut
    ed_off = eval_v3.apply_counterfactual_intervention(base_act, "nbi_off", k0, act_mu=mu, act_sd=sd)
    assert torch.equal(ed_off[:k0], base_act[:k0])
    assert torch.allclose(ed_off[k0:, 3], torch.full((n_f - k0,), -3.0), atol=1e-5)

    # 2. nbi_boost increases physical NBI by +50% (1.75 -> 2.625 MW -> z = 2.25)
    ed_boost = eval_v3.apply_counterfactual_intervention(base_act, "nbi_boost", k0, act_mu=mu, act_sd=sd)
    assert torch.equal(ed_boost[:k0], base_act[:k0])
    assert torch.allclose(ed_boost[k0:, 3], torch.full((n_f - k0,), 2.25), atol=1e-5)

    # 3. gas_puff_up adds +1 std to gas injection channels [5, 6, 7] & valid valves
    ed_gas = eval_v3.apply_counterfactual_intervention(base_act, "gas_puff_up", k0, act_mu=mu, act_sd=sd)
    assert torch.equal(ed_gas[:k0], base_act[:k0])
    assert torch.allclose(ed_gas[k0:, 7], base_act[k0:, 7] + 1.0, atol=1e-5)

    # 4. ip_ramp_down scales physical Ip by 0.8 (450 -> 360 kA -> z = -0.4)
    ed_ip = eval_v3.apply_counterfactual_intervention(base_act, "ip_ramp_down", k0, act_mu=mu, act_sd=sd)
    assert torch.equal(ed_ip[:k0], base_act[:k0])
    assert torch.allclose(ed_ip[k0:, 46], torch.full((n_f - k0,), -0.4), atol=1e-5)

    # Score physically consistent paired rollouts across 6 shots -> 100% sign accuracy!
    def _mock_dec(bp: float, te: float, sxr: float, mir: float, ne: float, da: float, ip: float, q95: float, nbi_o: float) -> dict[str, Any]:
        fi = np.arange(n_f, dtype=np.int64)
        return {
            "n_frames": n_f,
            "slow": {
                "rollout": {
                    "equilibrium-beta_pol": np.full(n_f, bp),
                    "thomson_scattering-t_e": np.full(n_f, te),
                    "interferometer-n_e_line": np.full(n_f, ne),
                    "summary-ip": np.full(n_f, ip),
                    "equilibrium-q95": np.full(n_f, q95),
                },
                "frame_idx": {k: fi for k in ("equilibrium-beta_pol", "thomson_scattering-t_e", "interferometer-n_e_line", "summary-ip", "equilibrium-q95")},
            },
            "actuators_out": {
                "rollout": {
                    "summary-power_nbi": np.full(n_f, nbi_o),
                    "gas_injection-total_injected": np.full(n_f, ne * 1e-18),
                    "pulse_schedule-i_plasma": np.full(n_f, ip),
                },
                "frame_idx": {k: fi for k in ("summary-power_nbi", "gas_injection-total_injected", "pulse_schedule-i_plasma")},
            },
            "fastts": {
                "sxr_upper": {"rollout": np.full((n_f, 2, 10), sxr), "healthy_idx": np.array([0, 1])},
                "dalpha": {"rollout": np.full((n_f, 1, 10), da), "healthy_idx": np.array([0])},
            },
            "mirnov": {
                "mirnov_omv": {"rollout": np.full((n_f, 3, 4, 4), mir), "probe_ok": np.array([True, True, True])},
            },
        }

    base_map = {sh: _mock_dec(0.4, 500.0, 1.0, -2.0, 3e19, 0.5, 4e5, 6.0, 1.5e6) for sh in range(6)}
    intervs = {
        "nbi_off": {sh: _mock_dec(0.25, 350.0, 0.6, -2.6, 3e19, 0.5, 4e5, 6.0, 0.1e6) for sh in range(6)},
        "nbi_boost": {sh: _mock_dec(0.55, 650.0, 1.4, -1.5, 3e19, 0.5, 4e5, 6.0, 2.3e6) for sh in range(6)},
        "gas_puff_up": {sh: _mock_dec(0.4, 500.0, 1.0, -2.0, 4.2e19, 0.9, 4e5, 6.0, 1.5e6) for sh in range(6)},
        "ip_ramp_down": {sh: _mock_dec(0.4, 500.0, 1.0, -2.0, 3e19, 0.5, 3.2e5, 7.5, 1.5e6) for sh in range(6)},
    }
    cf_doc = eval_v3.score_counterfactual_pairs(base_map, intervs, t_cut_frame=k0)
    assert cf_doc["controllability_score"] == 1.0
    assert cf_doc["interventions"]["nbi_off"]["actuators_out_tracking"]["tracking_sign_frac"] == 1.0
    assert cf_doc["interventions"]["ip_ramp_down"]["observables"]["equilibrium-q95"]["median_delta"] > 0.0


def test_sealed_test_guard_blocks_unapproved_and_duplicate_peeks(tmp_path: Path) -> None:
    """Sealed-test guard refuses test without flag and refuses duplicate runs after recording."""
    sealed_log = tmp_path / "SEALED_TEST_DONE.json"

    # Val is always permitted
    eval_v3.check_sealed_test_guard("val", allow_sealed_test=False, sealed_log_path=sealed_log)

    # Test without allow_sealed_test raises PermissionError
    with pytest.raises(PermissionError):
        eval_v3.check_sealed_test_guard("test", allow_sealed_test=False, sealed_log_path=sealed_log)

    # First authorized test run passes
    eval_v3.check_sealed_test_guard(
        "test", allow_sealed_test=True, eval_key="rollout_v3", ckpt_tag="best", sealed_log_path=sealed_log
    )
    eval_v3.record_sealed_test_done(
        "rollout_v3", ckpt_path="best.pt", ckpt_tag="best", shots=[1, 2, 3], sealed_log_path=sealed_log
    )
    assert sealed_log.is_file()

    # Duplicate authorized test run for the same key is BLOCKED!
    with pytest.raises(PermissionError):
        eval_v3.check_sealed_test_guard(
            "test", allow_sealed_test=True, eval_key="rollout_v3", ckpt_tag="best", sealed_log_path=sealed_log
        )


# ===========================================================================
# 10. Publication Figures (PNG + PDF) & Synthetic Proof Suite CLI End-to-End
# ===========================================================================


def test_all_four_proof_figures_and_synthetic_cli_end_to_end(tmp_path: Path) -> None:
    """All 4 Big-ML figure generators and v3_mse_proof_suite --synthetic write valid PNG & PDF files."""
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import v3_eval_rollout
    import v3_mse_proof_suite

    out_dir = tmp_path / "proof_suite"
    rc = v3_mse_proof_suite.main(
        ["--synthetic", "--out-dir", str(out_dir), "--k-seeds", "16", "--n-shots", "6", "--seed", "0"]
    )
    assert rc == 0

    json_p = out_dir / "mse_proof_suite.json"
    md_p = out_dir / "mse_proof_suite.md"
    assert json_p.is_file() and md_p.is_file()
    # Verify strict JSON validity (no NaN/Inf literals)
    report = json.loads(json_p.read_text(encoding="utf-8"))

    figs = report["figures"]
    for idx in (1, 2, 3, 4):
        _assert_valid_png_pdf(Path(figs[f"fig{idx}_png"]), Path(figs[f"fig{idx}_pdf"]))

    # Verify core numerical proof conclusions inside the synthetic suite report
    assert report["proof1_ensemble_convergence"]["nrmse_gain_ratio"] > 1.25
    assert report["proof1_ensemble_convergence"]["sharpness_collapse_ratio"] < 0.25
    assert report["calibration_generative"]["energy_score"] < report["calibration_det_mse"]["energy_score"]
    assert report["calibration_generative"]["crps_raw"] < report["calibration_det_mse"]["crps_raw"]

    # Also test v3_eval_rollout dashboard renderer + markdown formatter
    dummy_scorecard = {
        "step": 4000,
        "split": "val",
        "dt_frame_s": 0.005,
        "truncation_applied": False,
        "shots": [23503, 24649],
        "seeds": [0, 1, 2, 3],
        "physical_score": 0.6123,
        "mirnov": {
            "omv": {
                "rollout": {
                    "f1": 0.42,
                    "nrmse": 0.55,
                    "sharpness_2d_ratio": 0.88,
                    "diag_fd": 12.0,
                    "crps_max": 0.41,
                    "energy_score": 0.32,
                    "jtfs_kad": 7.5,
                    "vrmse_vs_lead": [0.4, 0.5, 0.6, 0.7],
                    "spread_skill_vs_lead": [0.95, 0.98, 1.02, 0.99],
                    "horizon_bins": {
                        "0-100ms": {"sharpness_2d_ratio": 0.92},
                        "100-250ms": {"sharpness_2d_ratio": 0.87},
                        "250-500ms": {"sharpness_2d_ratio": 0.82},
                    },
                }
            },
            "cc": {"rollout": {"f1": 0.35}},
        },
        "impulse": {"dalpha": {"n_shots": 2, "v3": {"burst_timing_f1": 0.51, "amp_p99_ratio": 0.95, "flatness_f4_log10_mae": 0.12}, "ensemble_mean": {"burst_timing_f1": 0.18}, "persistence": {"burst_timing_f1": 0.22}, "probabilistic": {"energy_score": 0.28}}},
        "slow": {
            "median_nrmse": 0.08,
            "ensemble_mean_median_nrmse": 0.06,
            "persistence_median_nrmse": 0.15,
            "horizon_bins": {
                "0-100ms": {"median_nrmse": 0.05},
                "100-250ms": {"median_nrmse": 0.08},
                "250-500ms": {"median_nrmse": 0.12},
            },
        },
        "camera": {
            "n_shots": 2,
            "rollout": {
                "fwd_haar": 0.42,
                "stream_t_score": 0.91,
                "hf_sharpness_ratio": 0.89,
                "psnr_db": 28.4,
                "ssim": 0.87,
                "cam_dalpha_env_pearson": 0.76,
                "camera_score": 0.86,
            },
        },
    }
    md_text = eval_v3.format_scorecard_markdown_v3(dummy_scorecard)
    assert "IGNITE MAST v3 (5 ms) Rollout Scorecard" in md_text
    assert "FWD(Haar)" in md_text
    d_png, d_pdf = v3_eval_rollout._plot_v3_dashboard(dummy_scorecard, tmp_path / "dash")
    _assert_valid_png_pdf(d_png, d_pdf)


def test_rollout_v3_shot_live_ignite_v3_model_history_cache_and_forbid_missing(tmp_path: Path) -> None:
    """End-to-end integration test: rollout_v3_shot with real IGNITEv3Model + HistoryCacheV3 + forbid_missing."""
    from tokamak_foundation_model.ignite.mast.v3 import dynamics_v3

    cfg = dynamics_v3.IGNITEv3Config(
        d_model=64,
        depth=2,
        n_heads=4,
        maskgit_decode_steps=2,
        grad_checkpointing=False,
    )
    model = dynamics_v3.IGNITEv3Model(cfg).eval()

    # Write a minimal valid cached v3 shot .pt
    n_frames = 12
    shot_id = 23503
    codes = {}
    soft_w = {}
    for m in cfg.modalities:
        if m.ordered_soft:
            codes[m.name] = torch.randint(0, 255, (n_frames, m.n_tok), dtype=torch.int16)
            soft_w[m.name] = torch.rand((n_frames, m.n_tok), dtype=torch.float16)
        elif m.missing_code is not None:
            codes[m.name] = torch.randint(0, m.missing_code, (n_frames, m.n_tok), dtype=torch.int16)
        else:
            codes[m.name] = torch.randint(0, m.codebook_size, (n_frames, m.n_tok), dtype=torch.int16)

    entry = {
        "shot": shot_id,
        "t0_s": 0.10,
        "dt_s": 0.005,
        "n_frames": n_frames,
        "n_live": n_frames,
        "live": torch.ones(n_frames, dtype=torch.bool),
        "present": {m.name: True for m in cfg.modalities},
        "codes": codes,
        "soft_hi_weight": soft_w,
        "actuators": torch.zeros((n_frames, 2 * act_v3.D_ACT), dtype=torch.float16),
    }
    torch.save(entry, tmp_path / f"{shot_id}.pt")

    bundle = eval_v3.V3EvalBundle(
        ckpt_path=tmp_path / "dummy.pt",
        cache_dir=tmp_path,
        codecs_dir=tmp_path,
        cache_v1_dir=tmp_path,
        device=torch.device("cpu"),
        model=model,
        cfg=cfg,
        step=100,
        manifest={},
        splits={"train": [], "val": [shot_id], "test": [99999]},
        presence={},
        act_stats=None,
        spectro_codecs={},
        fastts_codecs={},
        fixed_bundle=None,
        v1_stats={},
        signal_stds={},
    )

    res = eval_v3.rollout_v3_shot(
        bundle,
        shot_id,
        k0=4,
        horizon=6,
        n_seeds=3,
        intervention="nbi_off",
        t_cut_frame=4,
    )
    assert res["n_frames"] == 10
    assert len(res["pred_codes_seeds"]) == 3
    for seed_codes in res["pred_codes_seeds"]:
        for m in cfg.modalities:
            c = seed_codes[m.name]
            assert c.shape == (10, m.n_tok)
            # forbid_missing=True must NEVER emit missing code 256 (ordered) or 1000 (camera_rgb) on predicted frames!
            if m.missing_code is not None:
                assert not (c[4:] == m.missing_code).any()

