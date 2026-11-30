"""Unit and integration tests for M2 Phase-A codecs, Section 5.3 metrics, and gate CLI."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite.codec import SpectroCodec
from tokamak_foundation_model.ignite.discriminator import MultiScaleSpectroGAN
from tokamak_foundation_model.ignite.fastts_codec import FastTSCodec
from tokamak_foundation_model.ignite.fastts_discriminator import Env1DPatchGAN
from tokamak_foundation_model.ignite.mast.v2 import (
    impulse_metrics,
    phase_a_codecs,
    spectral_metrics,
)


def test_mirnov_v4_config_invariants_and_forward_backward():
    cfg = phase_a_codecs.build_mirnov_v4_config("mirnov_omv")
    assert cfg.channels == 3
    assert cfg.freq_bins == 256
    assert cfg.time_frames == 96
    assert cfg.band_pool == 0
    assert cfg.patch_f == 4 and cfg.patch_t == 32
    assert cfg.n_tok == 192
    assert cfg.codebook_size == 1000
    assert cfg.refine_depth == 6 and cfg.refine_dilated is True
    assert cfg.discriminator == "multiscale"
    assert cfg.adv_warmup_steps == 1500
    assert cfg.disc_update_every == 2
    assert cfg.gain_shape is False
    assert cfg.consistency_weight == pytest.approx(0.0)
    assert cfg.peak_weight == pytest.approx(0.0)
    assert cfg.target_time_smooth == 0
    assert cfg.freq_grad_weight == pytest.approx(0.0)
    assert cfg.input_instance_norm is False
    assert cfg.mask_missing is True

    # Closed negatives must raise ValueError
    for bad_kw in (
        {"gain_shape": True},
        {"consistency_weight": 1.0},
        {"peak_weight": 1.0},
        {"freq_grad_weight": 0.5},
        {"target_time_smooth": 5},
        {"input_instance_norm": True},
        {"discriminator": "patch"},
    ):
        with pytest.raises(ValueError):
            phase_a_codecs.build_mirnov_v4_config("mirnov_cc", **bad_kw)

    codec = SpectroCodec(cfg)
    disc = MultiScaleSpectroGAN(cfg)
    x = torch.randn(2, 3, 256, 96)
    fmask = torch.ones(2, 3, 96, dtype=torch.bool)
    fmask[0, 2, :] = False
    losses = codec.generator_losses(x, x, disc, cfg, step=0, frame_mask=fmask)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    grads = [p.grad for p in codec.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_fastts_mode_a_and_b_builders_and_guards():
    for mod, ch in (("dalpha", 3), ("sxr_upper", 18), ("sxr_lower", 18)):
        cfg_a = phase_a_codecs.build_fastts_mode_a_config(mod)
        assert cfg_a.target == "envelope"
        assert cfg_a.channels == ch
        assert cfg_a.gain_shape is True
        assert cfg_a.pool == 125 and cfg_a.env_bins == 10
        assert cfg_a.n_tok == 10
        assert cfg_a.adv_warmup_steps == 1500
        assert cfg_a.joint_entropy_weight == pytest.approx(1.0)

        cfg_b = phase_a_codecs.build_fastts_mode_b_config(mod)
        assert cfg_b.is_raw is True
        assert cfg_b.channels == ch
        assert cfg_b.gain_shape is False
        assert cfg_b.patch_w == 25
        assert cfg_b.stem_kernel == 7
        assert cfg_b.recon_loss == ("mse" if mod == "dalpha" else "nrmse")
        assert cfg_b.ssim_win == impulse_metrics.SSIM_WIN_50KHZ == 85
        assert cfg_b.adversarial_weight > 0.0 and cfg_b.ssim_weight > 0.0
        assert cfg_b.n_tok == 50
        assert 5 <= cfg_b.n_tok <= 50

    with pytest.raises(ValueError):
        phase_a_codecs.build_fastts_mode_b_config("dalpha", adversarial_weight=0.0)
    with pytest.raises(ValueError):
        phase_a_codecs.build_fastts_mode_b_config("dalpha", ssim_weight=0.0)
    with pytest.raises(ValueError):
        phase_a_codecs.build_fastts_mode_b_config("dalpha", patch_w=40)
    with pytest.raises(ValueError):
        phase_a_codecs.build_fastts_mode_a_config("dalpha", consistency_weight=0.0)


def test_section_5_3_intermittency_diag_fd_and_json_sanitize():
    rng = np.random.default_rng(12)
    # Gaussian reference should yield F_tau^(4) near 3.0
    gauss = rng.standard_normal((2, 4000))
    g_inter = impulse_metrics.multiscale_intermittency(gauss, lags=(1, 4, 16))
    assert g_inter["flatness_f4"]["1"] == pytest.approx(3.0, abs=0.4)

    # Heavy-tailed spiky signal should yield F_tau^(4) >> 3.0 at short lags
    spiky = 0.02 * rng.standard_normal((2, 4000))
    t = np.arange(4000) / 50_000.0
    for ts in (0.01, 0.03, 0.05, 0.07):
        spiky += 2.0 * np.exp(-0.5 * ((t - ts) / 0.0001) ** 2)[None, :]
    s_inter = impulse_metrics.multiscale_intermittency(spiky, lags=(1, 4, 16))
    assert float(s_inter["flatness_f4"]["1"]) > 10.0  # type: ignore[index]

    agree = impulse_metrics.intermittency_agreement(spiky, spiky, lags=(1, 4, 16))
    assert agree["flatness_f4_log10_mae"] == pytest.approx(0.0, abs=1e-9)
    assert agree["s2_log10_mae"] == pytest.approx(0.0, abs=1e-9)

    # Multi-window (N, C, W) intermittency must NOT inflate F_tau^(4) across non-contiguous window jumps
    n_win, n_ch, win_len = 24, 3, 1250
    multi_win = np.stack(
        [
            (i * 100.0) + rng.standard_normal((n_ch, win_len))
            for i in range(n_win)
        ],
        axis=0,
    )
    inter_3d = impulse_metrics.multiscale_intermittency(multi_win, lags=(1, 4, 16))
    assert 2.0 < float(inter_3d["flatness_f4"]["1"]) < 4.5  # Gaussian F4 ~ 3, NOT inflated by 100-unit jumps!
    agree_3d = impulse_metrics.intermittency_agreement(multi_win, multi_win, lags=(1, 4, 16))
    assert agree_3d["flatness_f4_log10_mae"] == pytest.approx(0.0, abs=1e-9)
    assert agree_3d["median_channel_flatness_f4_log10_mae"] == pytest.approx(0.0, abs=1e-9)

    # DiagFD: identical = 0, shifted/blurred > 0
    obs = rng.standard_normal((8, 3, 32, 24)).astype(np.float32)
    train_ref = rng.standard_normal((8, 3, 32, 24)).astype(np.float32)
    blur = obs * 0.25 + 1.0
    fd_zero = spectral_metrics.diag_log_fas_fd(obs, obs)
    assert fd_zero == pytest.approx(0.0, abs=1e-9)
    fd_res = spectral_metrics.compute_diag_fd_with_lower_bound(blur, obs, train_ref)
    assert fd_res["diag_fd"] > fd_res["diag_fd_lower_bound"] >= 0.0

    # Safe MS-SSIM guard + NaN-free JSON sanitizer
    ssim_chk = spectral_metrics.safe_ms_ssim_check(blur, obs)
    assert ssim_chk["signed_input_detected"] is True
    dirty = {"a": float("nan"), "b": [1.0, float("inf")], "c": {"ok": 2.5}}
    clean = spectral_metrics.sanitize_json(dirty)
    assert clean["a"] is None and clean["b"] == [1.0, None] and clean["c"]["ok"] == 2.5


def test_synthetic_2step_train_and_ab_winner_selection(tmp_path: Path):
    torch.manual_seed(0)
    # 1. Mirnov 2-step synthetic train
    cfg_m = phase_a_codecs.build_mirnov_v4_config(
        "mirnov_omv", d_model=64, enc_depth=2, dec_depth=2, heads=4, refine_hidden=16
    )
    specs = torch.randn(4, 3, 256, 96)
    fmasks = torch.ones(4, 3, 96)
    ds_m = phase_a_codecs.Mirnov25msPairDataset(specs, fmasks)
    eval_pairs_m = [(specs[:2], specs[:2], fmasks[:2])]
    seq_m = torch.randn(2, 3, 3, 256, 96)
    summary_m = phase_a_codecs.train_mirnov_spectro_v2(
        cfg_m,
        ds_m,
        eval_pairs_m,
        seq_m,
        modality="mirnov_omv",
        out_dir=tmp_path / "mirnov_omv",
        steps=2,
        batch_size=2,
        eval_every=1,
        num_workers=0,
        device="cpu",
        log_fn=lambda _s: None,
    )
    assert (tmp_path / "mirnov_omv" / "best.pt").is_file()
    assert (tmp_path / "mirnov_omv" / "gate.json").is_file()
    assert math.isfinite(float(summary_m["stability"]))

    # 2. FastTS Arm A vs Arm B 2-step synthetic train + A/B evaluation
    cfg_a = phase_a_codecs.build_fastts_mode_a_config(
        "dalpha", d_model=64, enc_depth=2, dec_depth=2, heads=4, gain_hidden=32
    )
    cfg_b = phase_a_codecs.build_fastts_mode_b_config(
        "dalpha", d_model=64, enc_depth=2, dec_depth=2, heads=4, stem_channels=16, adv_warmup_steps=1
    )
    t = torch.linspace(0, 0.027, 1378)
    spikes = torch.exp(-0.5 * ((t - 0.01) / 0.0002) ** 2) + 0.05 * torch.randn(1378)
    raw_pool = spikes.view(1, 1, -1).repeat(6, 3, 1)
    ds_a = phase_a_codecs.FastTS25msPairDataset(raw_pool, cfg_a)
    ds_b = phase_a_codecs.FastTS25msPairDataset(raw_pool, cfg_b)
    raw_eval = [(raw_pool[:2, :, :1250], raw_pool[:2, :, 10:1260])]
    raw_seq = raw_pool[:2, :, :1250].unsqueeze(1).repeat(1, 3, 1, 1)

    phase_a_codecs.train_fastts_v2(
        cfg_a, ds_a, raw_eval, raw_seq,
        modality="dalpha", arm="A", out_dir=tmp_path / "dalpha" / "arm_a",
        steps=2, batch_size=2, eval_every=1, num_workers=0, device="cpu", log_fn=lambda _s: None,
    )
    phase_a_codecs.train_fastts_v2(
        cfg_b, ds_b, raw_eval, raw_seq,
        modality="dalpha", arm="B", out_dir=tmp_path / "dalpha" / "arm_b",
        steps=2, batch_size=2, eval_every=1, num_workers=0, device="cpu", log_fn=lambda _s: None,
    )

    ca, cfa, _ = phase_a_codecs.load_fastts_checkpoint(tmp_path / "dalpha" / "arm_a" / "best.pt")
    cb, cfb, _ = phase_a_codecs.load_fastts_checkpoint(tmp_path / "dalpha" / "arm_b" / "best.pt")
    comp = phase_a_codecs.evaluate_fastts_ab_comparison(
        ca, cfa, cb, cfb, raw_eval, raw_seq,
        modality="dalpha", physical_units=False, device="cpu",
    )
    assert comp["winner"] in ("A", "B")
    assert "arm_a" in comp and "arm_b" in comp

    # Collapsed arm must be disqualified by select_fastts_winner
    collapsed_a = {"collapsed": True, "n_distinct_codes": 1}
    healthy_b = {
        "collapsed": False,
        "n_distinct_codes": 100,
        "impulse_metrics": {"burst_timing_f1": 0.6, "burst_presence_f1": 0.8, "fastts_ssim_contrast": 0.8},
        "envelope_metrics": {"env_nrmse": 0.5, "env_ac_std_ratio": 0.9},
        "intermittency": {"flatness_f4_log10_mae": 0.2},
        "frac_codes_used": 0.5,
    }
    w, _, _ = phase_a_codecs.select_fastts_winner(collapsed_a, healthy_b)
    assert w == "B"

    # Severe fastts_nrmse + negative env_level_corr must be penalized in _arm_composite_score
    degraded_b = {
        **healthy_b,
        "env_level_corr": -0.4,
        "decode": {"fastts_nrmse": 5.0},
    }
    assert phase_a_codecs._arm_composite_score(degraded_b) < phase_a_codecs._arm_composite_score(healthy_b)


def test_phase_a_report_cli_rejects_missing_arms(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[4]
    script = repo_root / "scripts" / "mast" / "v2_phase_a_report.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--codecs_dir",
            str(tmp_path / "empty_codecs"),
            "--out",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode != 0


def test_sxr_dead_channel_mask_and_ab_eval_finite(tmp_path: Path):
    from tokamak_foundation_model.ignite.mast.v2 import fastts_data

    rng = np.random.default_rng(11)
    # 1. Channel masking contract
    d_arr = rng.standard_normal((2, 3, 1250)).astype(np.float32)
    np.testing.assert_allclose(fastts_data.apply_fastts_channel_mask(d_arr, "dalpha"), d_arr)

    su_arr = rng.standard_normal((2, 18, 1250)).astype(np.float32)
    su_masked = fastts_data.apply_fastts_channel_mask(su_arr, "sxr_upper")
    for ch in (0, 9, 10, 11, 12, 13, 14, 15, 16, 17):
        assert np.all(su_masked[:, ch, :] == 0.0)
    assert np.allclose(su_masked[:, 1:9, :], su_arr[:, 1:9, :])

    sl_arr = rng.standard_normal((2, 18, 1250)).astype(np.float32)
    sl_masked = fastts_data.apply_fastts_channel_mask(sl_arr, "sxr_lower")
    for ch in range(9, 18):
        assert np.all(sl_masked[:, ch, :] == 0.0)
    assert np.allclose(sl_masked[:, :6, :], sl_arr[:, :6, :])

    # 2. Synthetic 18-ch SXR A/B eval with zeroed dead channels must stay finite (no 1e9 blowup)
    cfg_a = phase_a_codecs.build_fastts_mode_a_config(
        "sxr_upper", d_model=64, enc_depth=2, dec_depth=2, heads=4, gain_hidden=32
    )
    cfg_b = phase_a_codecs.build_fastts_mode_b_config(
        "sxr_upper", d_model=64, enc_depth=2, dec_depth=2, heads=4, stem_channels=16, adv_warmup_steps=1
    )
    ca = FastTSCodec(cfg_a)
    cb = FastTSCodec(cfg_b)
    t = torch.linspace(0.0, 0.027, 1378)
    mhd = 0.4 * torch.sin(2.0 * math.pi * 1200.0 * t) + 0.05 * torch.randn(18, 1378)
    raw_pool = fastts_data.apply_fastts_channel_mask(mhd.unsqueeze(0).repeat(4, 1, 1), "sxr_upper")
    raw_eval = [(raw_pool[:, :, :1250], raw_pool[:, :, 10:1260])]
    raw_seq = raw_pool[:2, :, :1250].unsqueeze(1).repeat(1, 3, 1, 1)

    comp = phase_a_codecs.evaluate_fastts_ab_comparison(
        ca, cfg_a, cb, cfg_b, raw_eval, raw_seq,
        modality="sxr_upper", physical_units=False, device="cpu",
    )
    for arm_k in ("arm_a", "arm_b"):
        env_m = comp[arm_k]["envelope_metrics"]
        dec_m = comp[arm_k]["decode"]
        imp_m = comp[arm_k]["impulse_metrics"]
        assert math.isfinite(float(env_m["env_nrmse"])) and float(env_m["env_nrmse"]) < 1e4
        if arm_k == "arm_a":
            assert math.isfinite(float(dec_m["env_nrmse"])) and float(dec_m["env_nrmse"]) < 1e4
        else:
            assert math.isfinite(float(dec_m["fastts_nrmse"])) and float(dec_m["fastts_nrmse"]) < 1e4
        for dk, dv in dec_m.items():
            if isinstance(dv, (int, float)):
                assert math.isfinite(float(dv)) and abs(float(dv)) < 1e4, f"{arm_k}.decode[{dk}]={dv}"
        assert math.isfinite(float(imp_m["fastts_ssim_contrast"]))

    # 3. encode_fastts_frames_25ms applies mask and outputs expected code shape
    codes = fastts_data.encode_fastts_frames_25ms(cb, cfg_b, raw_pool[:2, :, :1250], "sxr_upper")
    assert codes.shape == (2, 50, 4)


def test_fastts_window_scoring_prioritizes_elm_and_mhd():
    from tokamak_foundation_model.ignite.mast.v2 import fastts_data

    rng = np.random.default_rng(5)
    # dalpha: frame 0 low noise, frame 1 narrow ELM spike
    frames_d = 0.02 * rng.standard_normal((2, 3, 1250)).astype(np.float32)
    t = np.arange(1250, dtype=np.float32) / 50_000.0
    frames_d[1, 2, :] += 2.5 * np.exp(-0.5 * ((t - 0.012) / 0.00015) ** 2)
    hm_d = fastts_data.fastts_healthy_channel_mask("dalpha")
    _, proms, comb_d = phase_a_codecs._score_fastts_valid_frames(
        frames_d, [0, 1], "dalpha", hm_d
    )
    assert proms[1] > proms[0] * 5.0
    assert comb_d[1] > comb_d[0]

    # sxr_upper: frame 0 slow ramp, frame 1 1.2 kHz core MHD oscillation
    frames_s = 0.01 * rng.standard_normal((2, 18, 1250)).astype(np.float32)
    frames_s[0, 1:7, :] += 0.3 * np.linspace(0.0, 1.0, 1250, dtype=np.float32)[None, :]
    frames_s[1, 1:7, :] += 0.3 * np.sin(2.0 * np.pi * 1200.0 * t)[None, :]
    frames_s = fastts_data.apply_fastts_channel_mask(frames_s, "sxr_upper")
    hm_s = fastts_data.fastts_healthy_channel_mask("sxr_upper")
    _, osc_s, _ = phase_a_codecs._score_fastts_valid_frames(
        frames_s, [0, 1], "sxr_upper", hm_s
    )
    assert osc_s[1] > osc_s[0] * 3.0
