"""Unit and integration tests for impulse_metrics.py and tokeye25.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite import gate as ignite_gate
from tokamak_foundation_model.ignite.mast.port import specquality
from tokamak_foundation_model.ignite.mast.v2 import impulse_metrics, tokeye25


def test_impulse_metrics_exact_vs_shrunk_vs_flat():
    rng = np.random.default_rng(5)
    fs = 50_000.0
    t = np.arange(5000) / fs  # 100 ms = 4 x 25 ms frames
    truth = 0.01 * rng.standard_normal((2, 5000))
    # Inject crisp 0.3 ms ELM spikes at 10, 35, 60, 85 ms
    for ts in (0.010, 0.035, 0.060, 0.085):
        truth[:, :] += 1.0 * np.exp(-0.5 * ((t - ts) / 0.00012) ** 2)[None, :]

    exact = impulse_metrics.evaluate_impulse_suite(truth, truth)
    assert exact["burst_timing_f1"] == pytest.approx(1.0)
    assert exact["burst_presence_f1"] == pytest.approx(1.0)
    assert exact["count_ratio_25ms"] == pytest.approx(1.0)
    assert exact["fastts_ssim_contrast"] == pytest.approx(1.0)

    # Shrunk (0.4x) waveform must be caught by contrast & amplitude ratios
    shrunk_signal = truth.mean(axis=-1, keepdims=True) + 0.4 * (
        truth - truth.mean(axis=-1, keepdims=True)
    )
    shrunk = impulse_metrics.evaluate_impulse_suite(shrunk_signal, truth)
    assert shrunk["fastts_ssim_contrast"] < 0.75
    assert shrunk["amp_p99_ratio"] < 0.5

    # Flat prediction has zero spikes and near-zero contrast
    flat_signal = np.broadcast_to(truth.mean(axis=-1, keepdims=True), truth.shape)
    flat = impulse_metrics.evaluate_impulse_suite(flat_signal, truth)
    assert flat["burst_timing_f1"] == 0.0
    assert flat["fastts_ssim_contrast"] < 0.1

    # Verify SSIM_WIN_50KHZ orders fastts_structural_references cleanly
    refs = ignite_gate.fastts_structural_references(
        truth[None, :, :1250], win=impulse_metrics.SSIM_WIN_50KHZ
    )
    assert refs["ref_self_fastts_ssim_contrast"] > refs["ref_noise_fastts_ssim_contrast"] > 0.95
    assert refs["ref_noise_fastts_ssim_contrast"] > refs["ref_shrunk_fastts_ssim_contrast"]
    assert refs["ref_shrunk_fastts_ssim_contrast"] > refs["ref_flat_fastts_ssim_contrast"]


def test_impulse_metrics_1d_array_support():
    rng = np.random.default_rng(7)
    fs = 50_000.0
    t = np.arange(5000) / fs
    truth_1d = 0.01 * rng.standard_normal(5000)
    for ts in (0.010, 0.035, 0.060, 0.085):
        truth_1d += 1.0 * np.exp(-0.5 * ((t - ts) / 0.00012) ** 2)

    ssim_1d = impulse_metrics.ssim_1d_contrast(truth_1d, truth_1d)
    ssim_2d = impulse_metrics.ssim_1d_contrast(truth_1d[None, :], truth_1d[None, :])
    assert ssim_1d["fastts_ssim_contrast"] == pytest.approx(1.0)
    assert ssim_1d == pytest.approx(ssim_2d)

    exact = impulse_metrics.evaluate_impulse_suite(truth_1d, truth_1d)
    assert exact["burst_timing_f1"] == pytest.approx(1.0)
    assert exact["burst_presence_f1"] == pytest.approx(1.0)
    assert exact["count_ratio_25ms"] == pytest.approx(1.0)
    assert exact["fastts_ssim_contrast"] == pytest.approx(1.0)

    shrunk_1d = truth_1d.mean() + 0.4 * (truth_1d - truth_1d.mean())
    shrunk = impulse_metrics.evaluate_impulse_suite(shrunk_1d, truth_1d)
    assert shrunk["fastts_ssim_contrast"] < 0.75
    assert shrunk["amp_p99_ratio"] < 0.5

    flat_1d = np.full_like(truth_1d, truth_1d.mean())
    flat = impulse_metrics.evaluate_impulse_suite(flat_1d, truth_1d)
    assert flat["burst_timing_f1"] == 0.0
    assert flat["fastts_ssim_contrast"] < 0.1

    with pytest.raises(ValueError):
        impulse_metrics.ssim_1d_contrast(truth_1d, np.broadcast_to(truth_1d, (2, 5000)))


class _BrightUNet(torch.nn.Module):
    """Lightweight deterministic TokEye stand-in lighting pixels above threshold."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        coh = (x - 1.5) * 4.0
        tra = torch.full_like(x, -4.0)
        return (torch.cat([coh, tra], dim=1),)


def test_tokeye25_stride4_keeps_white_noise_below_noise_ac1():
    rng = np.random.default_rng(11)
    fs = 500_000.0
    t_len = 125_000  # 250 ms
    raw = np.zeros((2, t_len), dtype=np.float32)
    # Probe 0: pure white noise
    raw[0] = rng.standard_normal(t_len).astype(np.float32)
    # Probe 1: white noise + coherent chirping mode at 40->80 kHz
    tt = np.arange(t_len) / fs
    f_inst = 40_000.0 + 160_000.0 * tt
    phase = 2.0 * np.pi * np.cumsum(f_inst) / fs
    raw[1] = (0.3 * rng.standard_normal(t_len) + 2.0 * np.sin(phase)).astype(np.float32)

    scores = tokeye25.score_shot_25ms(
        _BrightUNet(),
        {"magnetics-b_field_pol_probe_omv_voltage": (raw, 0.0, 1.0 / fs)},
        frame_t0=0.05,
        n_frames=6,
    )
    assert scores["omv_coh"].shape == (2, 6)
    assert scores["omv_probe_classes"][0] == "noise"
    assert scores["omv_probe_classes"][1] == "ok"
    assert bool(scores["omv_verdict"]) is True
    assert float(np.nanmax(scores["omv_band_ac1"][0])) < specquality.NOISE_AC1
    assert float(np.nanmax(scores["omv_band_ac1"][1])) > 0.3

    # Mode agreement on 25 ms STFT frames (DC-dropped)
    power_128, _ = tokeye25.power_stft_hop128(raw[1:2, : 12_500 * 4], drop_dc=True)
    log10_p = np.log10(np.maximum(power_128, 1e-12))
    agree = tokeye25.mode_agreement_25ms(_BrightUNet(), log10_p, log10_p, is_log10=True, has_dc=False)
    assert agree["f1"] == pytest.approx(1.0)
    assert agree["lit_ratio"] == pytest.approx(1.0)
    assert agree["truth_peak_db"] > 0.0


def test_real_tokeye_23403_cc_noise_probe_classification():
    zarr = pytest.importorskip("zarr")
    del zarr
    zroot = Path("/models/mast/tokamark/v1")
    ckpt = Path("/models/tokeye_dl/big_tf_unet/big_tf_unet_251210.pt")
    if not ((zroot / "23403.zarr").is_dir() and ckpt.is_file()):
        pytest.skip("Real TokaMark shot 23403 or TokEye checkpoint not present")
    from labeler.events.unet import load_unet
    from tokamak_foundation_model.ignite.mast.v2 import mirnov_data

    loaded = mirnov_data.load_raw_mirnov_zarr(23403, "mirnov_cc", zarr_root=zroot)
    assert loaded is not None
    raw, t_mir = loaded
    model = load_unet(ckpt, device="cpu").eval()
    scores = tokeye25.score_shot_25ms(
        model,
        {"magnetics-b_field_tor_probe_cc_field": (raw, float(t_mir[0]), 2e-6)},
        frame_t0=0.05,
        n_frames=12,
        device="cpu",
    )
    assert list(scores["cc_probe_classes"]) == ["noise", "ok", "noise"]
