"""F5 — ELM / Impulse Evaluation Suite E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from .conftest import require_v2_module


def _make_elm_train(
    *,
    batch: int = 2,
    channels: int = 3,
    n_frames: int = 4,
    fs: float = 50_000.0,
    spike_times_s: tuple[float, ...] = (0.010, 0.032, 0.060, 0.088),
    amp: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_samples = int(round(n_frames * 0.025 * fs))
    t = np.arange(n_samples, dtype=np.float32) / fs
    y = 0.02 * rng.normal(size=(batch, channels, n_samples)).astype(np.float32)
    for t_s in spike_times_s:
        burst = amp * np.exp(-0.5 * ((t - t_s) / 0.0005) ** 2)
        y += burst[None, None, :]
    return y


# ---------------------------------------------------------------------------
# Tier 1: Quantitative Impulse Oracles & 50 kHz 1D SSIM Ordering
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f05_t1_identity_self_evaluation_oracle(request: pytest.FixtureRequest) -> None:
    """F5-T1-1: pred == truth achieves exact 1.0 on rate ratio, burst F1, quantile ratio, and SSIM."""
    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    truth = _make_elm_train()
    pred = truth.copy()

    sr = im.spike_rate_agreement(pred, truth, window_ms=(25, 50, 100))
    bf1 = im.burst_timing_f1(pred, truth, tol_ms=2.0)
    qmatch = im.peak_amplitude_quantile_match(pred, truth, quantiles=(0.95, 0.99))
    ssim = im.ssim_1d_contrast(pred, truth, win=im.SSIM_WIN_50KHZ)

    assert sr["count_ratio_25ms"] == pytest.approx(1.0, abs=1e-4)
    assert sr["count_mae_25ms"] == pytest.approx(0.0, abs=1e-4)
    assert bf1["burst_timing_f1"] == pytest.approx(1.0, abs=1e-4)
    assert qmatch["amp_p99_ratio"] == pytest.approx(1.0, abs=1e-3)
    assert ssim["fastts_ssim_contrast"] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f05_t1_windowed_spike_rate_agreement_sensitivity(request: pytest.FixtureRequest) -> None:
    """F5-T1-2: Matched spike rates score near 1.0 while flat 0-spike predictions score 0.0 ratio."""
    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    truth = _make_elm_train(spike_times_s=(0.010, 0.035, 0.060, 0.085))
    flat = np.zeros_like(truth)

    sr_good = im.spike_rate_agreement(truth.copy(), truth, window_ms=(25, 50, 100))
    sr_flat = im.spike_rate_agreement(flat, truth, window_ms=(25, 50, 100))

    assert sr_good["count_ratio_25ms"] == pytest.approx(1.0, abs=1e-4)
    assert sr_good["count_mae_25ms"] == pytest.approx(0.0, abs=1e-4)
    assert sr_flat["count_ratio_25ms"] == pytest.approx(0.0, abs=1e-4)
    assert sr_flat["count_mae_25ms"] > 0.5


@pytest.mark.e2e
@pytest.mark.tier1
def test_f05_t1_burst_presence_and_timing_f1_under_jitter(request: pytest.FixtureRequest) -> None:
    """F5-T1-3: Bursts within tol_ms achieve high F1; large shifts (>3*tol_ms) drop F1 sharply."""
    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    truth = _make_elm_train(spike_times_s=(0.015, 0.045, 0.075))
    near = _make_elm_train(spike_times_s=(0.0155, 0.0455, 0.0755))
    far = _make_elm_train(spike_times_s=(0.002, 0.030, 0.095))

    f1_near = float(im.burst_timing_f1(near, truth, tol_ms=2.0)["burst_timing_f1"])
    f1_far = float(im.burst_timing_f1(far, truth, tol_ms=2.0)["burst_timing_f1"])
    assert f1_near >= 0.8
    assert f1_far < 0.3


@pytest.mark.e2e
@pytest.mark.tier1
def test_f05_t1_p95_p99_peak_amplitude_shrinkage_detection(request: pytest.FixtureRequest) -> None:
    """F5-T1-4: Quantile match detects 0.4x amplitude collapse vs 1.0x reference."""
    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    truth = _make_elm_train(amp=2.0)
    shrunk = 0.4 * truth

    q_self = im.peak_amplitude_quantile_match(truth, truth, quantiles=(0.95, 0.99))
    q_shrunk = im.peak_amplitude_quantile_match(shrunk, truth, quantiles=(0.95, 0.99))

    assert q_self["amp_p99_ratio"] == pytest.approx(1.0, abs=1e-3)
    assert q_shrunk["amp_p99_ratio"] == pytest.approx(0.4, abs=0.1)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f05_t1_50khz_ssim_1d_contrast_ordering(request: pytest.FixtureRequest) -> None:
    """F5-T1-5: 1D SSIM contrast strictly orders self > noisy > 0.4x shrunk > flat."""
    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    assert hasattr(im, "SSIM_WIN_50KHZ") and int(im.SSIM_WIN_50KHZ) > 17

    truth = _make_elm_train(amp=1.5)
    rng = np.random.default_rng(7)
    noisy = truth + 0.005 * rng.normal(size=truth.shape).astype(np.float32)
    shrunk = 0.4 * truth
    flat = np.zeros_like(truth)

    c_self = float(im.ssim_1d_contrast(truth, truth, win=im.SSIM_WIN_50KHZ)["fastts_ssim_contrast"])
    c_noisy = float(im.ssim_1d_contrast(noisy, truth, win=im.SSIM_WIN_50KHZ)["fastts_ssim_contrast"])
    c_shrunk = float(im.ssim_1d_contrast(shrunk, truth, win=im.SSIM_WIN_50KHZ)["fastts_ssim_contrast"])
    c_flat = float(im.ssim_1d_contrast(flat, truth, win=im.SSIM_WIN_50KHZ)["fastts_ssim_contrast"])
    assert c_self > c_noisy > c_shrunk > c_flat
    assert c_self == pytest.approx(1.0, abs=1e-4)
    assert c_flat < 0.2


# ---------------------------------------------------------------------------
# Tier 2: Flat Signals, Dead Channels, Shape Mismatch, Short Windows, NaNs
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f05_t2_flat_zero_signals_no_zerodivision(request: pytest.FixtureRequest) -> None:
    """F5-T2-1: Constant zero pred & truth never raise ZeroDivisionError or return Inf."""
    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    zeros = np.zeros((2, 3, 2500), dtype=np.float32)
    res_ssim = im.ssim_1d_contrast(zeros, zeros, win=im.SSIM_WIN_50KHZ)
    val = float(res_ssim["fastts_ssim_contrast"])
    assert not math.isinf(val)
    bf1 = im.burst_timing_f1(zeros, zeros, tol_ms=2.0)
    assert not math.isinf(float(bf1["burst_timing_f1"]))


@pytest.mark.e2e
@pytest.mark.tier2
def test_f05_t2_dead_channels_mixed_with_live_sxr_channels(request: pytest.FixtureRequest) -> None:
    """F5-T2-2: Dead/constant SXR channels mixed with live channels do not poison live SSIM."""
    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    truth = _make_elm_train(batch=2, channels=18, n_frames=2, amp=1.0)
    pred = truth.copy()
    truth[:, :3, :] = 0.0
    pred[:, :3, :] = 0.0
    res = im.ssim_1d_contrast(pred, truth, win=im.SSIM_WIN_50KHZ)
    val = float(res["fastts_ssim_contrast"])
    assert np.isfinite(val) and val > 0.9


@pytest.mark.e2e
@pytest.mark.tier2
def test_f05_t2_shape_mismatch_and_wrong_rank_raises(request: pytest.FixtureRequest) -> None:
    """F5-T2-3: Channel/length shape mismatch or wrong rank raises ValueError."""
    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    a = np.zeros((2, 3, 1250), dtype=np.float32)
    b = np.zeros((2, 4, 1250), dtype=np.float32)
    with pytest.raises(ValueError):
        im.ssim_1d_contrast(a, b, win=im.SSIM_WIN_50KHZ)
    with pytest.raises(ValueError):
        im.burst_timing_f1(a[0], b[0], tol_ms=2.0)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f05_t2_window_shorter_than_ssim_win_safe(request: pytest.FixtureRequest) -> None:
    """F5-T2-4: Ultra-short 1 ms window (< SSIM_WIN_50KHZ) raises ValueError or returns NaN cleanly."""
    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    short = np.zeros((1, 3, 10), dtype=np.float32)
    try:
        res = im.ssim_1d_contrast(short, short, win=im.SSIM_WIN_50KHZ)
        val = float(res["fastts_ssim_contrast"])
        assert math.isnan(val) or math.isfinite(val)
    except ValueError:
        pass


@pytest.mark.e2e
@pytest.mark.tier2
def test_f05_t2_nan_inf_contamination_handled(request: pytest.FixtureRequest) -> None:
    """F5-T2-5: Isolated NaN samples do not silently produce uncaught errors."""
    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    truth = _make_elm_train(batch=1, channels=3, n_frames=2)
    pred = truth.copy()
    pred[0, 0, 100:110] = np.nan
    try:
        res = im.ssim_1d_contrast(pred, truth, win=im.SSIM_WIN_50KHZ)
        val = float(res["fastts_ssim_contrast"])
        assert math.isnan(val) or math.isfinite(val)
    except ValueError:
        pass
