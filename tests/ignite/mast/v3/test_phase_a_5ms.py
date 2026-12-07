"""Unit tests for 5 ms Mirnov STFT, TokaMark 4-5 converter, FastTS dynamic liveness, Phase-A codecs, cache & curation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite.discriminator import MultiScaleSpectroGAN
from tokamak_foundation_model.ignite.fastts_discriminator import Env1DPatchGAN
from tokamak_foundation_model.ignite.mast.v3 import (
    curate_v3,
    fastts_data_v3,
    frame_cache,
    mirnov_data_v3,
    phase_a_codecs,
    timebase,
)


def test_mirnov_5ms_causal_stft_seam_free_and_strictly_causal():
    fs = mirnov_data_v3.MIRNOV_FS
    n_samp = 20_000  # 40 ms
    t = np.arange(n_samp, dtype=np.float64) / fs
    raw = np.stack(
        [
            np.sin(2.0 * np.pi * 25_000.0 * t),
            np.cos(2.0 * np.pi * 60_000.0 * t),
            0.5 * np.sin(2.0 * np.pi * 110_000.0 * t),
        ],
        axis=0,
    ).astype(np.float32)

    cfg = phase_a_codecs.build_mirnov_v3_config("mirnov_omv")
    assert cfg.n_tok == 64
    assert cfg.time_frames == 20
    assert cfg.codebook_size == 1000

    t0 = 0.005  # 2500 samples in -> full 387-sample left context exists!
    seg_5f, nm_5f = mirnov_data_v3.slice_mirnov_frame_5ms(raw, t, t0, n_frames=5)
    assert seg_5f.shape == (3, 387 + 5 * 2500)
    sp_5f, m_5f = mirnov_data_v3.mirnov_stft_5ms(seg_5f, nm_5f, cfg, n_frames=5)
    assert sp_5f.shape == (3, 256, 100)
    assert m_5f.shape == (3, 100)
    assert bool((m_5f == 1.0).all())

    # Seam-free identity: 5 independent 5 ms causal STFTs match the 25 ms STFT bit-for-bit!
    chunks = []
    for k in range(5):
        seg_k, nm_k = mirnov_data_v3.slice_mirnov_frame_5ms(
            raw, t, t0 + k * timebase.DT_FRAME_S, n_frames=1
        )
        sp_k, m_k = mirnov_data_v3.mirnov_stft_5ms(seg_k, nm_k, cfg, n_frames=1)
        assert sp_k.shape == (3, 256, 20)
        assert bool((m_k == 1.0).all())
        chunks.append(sp_k)
    sp_cat = torch.cat(chunks, dim=-1)
    assert float((sp_cat - sp_5f).abs().max()) < 1e-5

    # Strict causality: corrupting samples strictly AFTER t0 + 0.005 does NOT change frame 0!
    raw_future = raw.copy()
    cut_idx = int(round((t0 + 0.005) * fs))
    raw_future[:, cut_idx:] += 100.0
    seg_orig, nm_orig = mirnov_data_v3.slice_mirnov_frame_5ms(raw, t, t0, n_frames=1)
    seg_fut, nm_fut = mirnov_data_v3.slice_mirnov_frame_5ms(raw_future, t, t0, n_frames=1)
    sp_orig, _ = mirnov_data_v3.mirnov_stft_5ms(seg_orig, nm_orig, cfg, n_frames=1)
    sp_fut, _ = mirnov_data_v3.mirnov_stft_5ms(seg_fut, nm_fut, cfg, n_frames=1)
    assert torch.equal(sp_orig, sp_fut)


def test_mirnov_cc_stricter_pickup_filter():
    audit_noisy = {
        "keep": True,
        "probe_ok": [True, True, True],
        "probe_pickup_frac": [0.02, 0.06, 0.03],  # ch1 is 0.06 (>= 0.05 v3 threshold, < 0.08 v2!)
    }
    keep, p_ok = mirnov_data_v3.select_clean_probe_mask("mirnov_cc", audit_noisy)
    assert keep is True
    assert p_ok == [True, False, True]

    audit_all_bad = {
        "keep": True,
        "probe_ok": [True, True, True],
        "probe_pickup_frac": [0.06, 0.07, 0.055],
    }
    keep2, p_ok2 = mirnov_data_v3.select_clean_probe_mask("mirnov_cc", audit_all_bad)
    assert keep2 is False
    assert p_ok2 == [False, False, False]


def test_bidirectional_v3_stft_tokamark_4_5_converter_with_campaign_gain():
    from tokamark.tools.transforms.stft_transform import STFTTransform

    fs = mirnov_data_v3.MIRNOV_FS
    s0 = mirnov_data_v3.MIRNOV_LEFT_CONTEXT  # 387
    n_tot = s0 + 98 * 512 + 512
    t = np.arange(n_tot, dtype=np.float64) / fs
    raw_phys = np.stack(
        [
            0.02 * np.sin(2 * np.pi * 35_000 * t) + 0.01 * np.sin(2 * np.pi * 120_000 * t),
            0.03 * np.cos(2 * np.pi * 55_000 * t),
            0.015 * np.sin(2 * np.pi * 80_000 * t),
        ],
        axis=0,
    ).astype(np.float32)

    # True TokaMark STFT on [s0 : s0 + 98*512]
    tm_true = STFTTransform(512)(
        {"time": t[s0 : s0 + 98 * 512], "values": raw_phys[:, s0 : s0 + 98 * 512]}
    )["values"]  # (3, 256, 98)

    # Test mirnov_cc on early shot (<20000) WITH campaign_gain=42.12 + raw_std + logpow_standardize!
    shot_id = 15_000
    norm_stats = {
        "raw_mean": [0.0, 0.0, 0.0],
        "raw_std": [0.5, 0.8, 0.4],
        "logpow_freq_mean": np.full((3, 256), -1.5).tolist(),
        "logpow_freq_std": np.full((3, 256), 1.2).tolist(),
        "campaign_gain": 42.12,
        "campaign_gain_shot_lt": 20_000,
    }
    cfg = phase_a_codecs.build_mirnov_v3_config("mirnov_cc", norm_stats=norm_stats)

    # Apply campaign gain & compute 20-frame (100 ms = 400 cols) v3 causal STFT
    raw_g = mirnov_data_v3.apply_mirnov_campaign_gain(
        raw_phys, shot_id, "mirnov_cc", norm_stats=norm_stats
    )
    seg_20f, _ = mirnov_data_v3.slice_mirnov_frame_5ms(raw_g, t, t[s0], n_frames=20)
    spec_v3 = mirnov_data_v3.causal_log_power_stft_5ms(seg_20f, cfg, n_frames=20)
    assert spec_v3.shape == (3, 256, 400)

    # Forward convert v3 -> TokaMark 4-5
    tm_hat = mirnov_data_v3.v3_stft_to_tokamark_4_5(
        spec_v3, cfg, modality="mirnov_cc", shot_id=shot_id, norm_stats=norm_stats, n_tm_frames=98
    )
    assert tm_hat.shape == (3, 256, 98)
    # Check relative RMSE on bins 1..255 across all 3 channels (< 1% error!)
    rel_err = np.sqrt(np.mean((tm_hat[:, 1:] - tm_true[:, 1:]) ** 2)) / np.sqrt(
        np.mean(tm_true[:, 1:] ** 2)
    )
    assert rel_err < 0.01, f"v3 -> TokaMark 4-5 relative error too high: {rel_err}"

    # Reverse convert TokaMark 4-5 -> v3 -> TokaMark 4-5 roundtrip
    v3_rt = mirnov_data_v3.tokamark_4_5_to_v3_stft(
        tm_true, cfg, modality="mirnov_cc", shot_id=shot_id, norm_stats=norm_stats, n_v3_frames=400
    )
    assert v3_rt.shape == (3, 256, 400)
    tm_rt = mirnov_data_v3.v3_stft_to_tokamark_4_5(
        v3_rt, cfg, modality="mirnov_cc", shot_id=shot_id, norm_stats=norm_stats, n_tm_frames=98
    )
    rel_rt = np.sqrt(np.mean((tm_rt[:, 1:] - tm_true[:, 1:]) ** 2)) / np.sqrt(
        np.mean(tm_true[:, 1:] ** 2)
    )
    assert rel_rt < 0.015


def test_fastts_dynamic_per_shot_liveness_keeps_live_sxr_9_to_16():
    rng = np.random.default_rng(3)
    # 5 frames x 18 ch x 250 samples
    t = np.linspace(0.0, 0.025, 5 * 250)
    frames = np.zeros((5, 18, 250), dtype=np.float32)
    vmask = np.ones((5, 18, 250), dtype=bool)
    # Channels 1..15 are live smooth plasma chords (high lag-1 autocorr!), INCLUDING 9..15!
    for ch in range(1, 16):
        sig = np.sin(2.0 * np.pi * (400.0 + 30.0 * ch) * t) + 0.05 * rng.standard_normal(t.size)
        frames[:, ch, :] = sig.reshape(5, 250)
    # Channel 0 is all-NaN, ch 16 is flat zero, ch 17 is uncorrelated white noise (ac1 ~ 0)
    vmask[:, 0, :] = False
    frames[:, 16, :] = 0.0
    frames[:, 17, :] = rng.standard_normal((5, 250)).astype(np.float32)

    live = fastts_data_v3.compute_shot_channel_liveness(frames, vmask, "sxr_upper")
    assert live.shape == (18,)
    assert bool(live[1:16].all())   # channels 9..15 preserved!
    assert not live[0]              # NaN masked
    assert not live[16]             # flat masked
    assert not live[17]             # white noise masked


def test_mirnov_v3_closed_negatives_and_5frame_codec_smoke(tmp_path: Path):
    # Every v4 closed negative must raise ValueError
    for bad_kw in (
        {"gain_shape": True},
        {"consistency_weight": 0.5},
        {"target_time_smooth": 5},
        {"peak_weight": 1.0},
        {"freq_grad_weight": 1.0},
        {"input_instance_norm": True},
        {"discriminator": "patch"},
    ):
        with pytest.raises(ValueError, match="closed negative|discriminator"):
            phase_a_codecs.build_mirnov_v3_config("mirnov_omv", **bad_kw)

    # Small fast smoke config (keeps all v4 invariants, smaller transformer depth for CPU test speed)
    cfg = phase_a_codecs.build_mirnov_v3_config(
        "mirnov_omv", d_model=32, enc_depth=1, dec_depth=1, heads=4, refine_hidden=16, adv_warmup_steps=0
    )
    codec = phase_a_codecs.Mirnov5msSpectroCodec(cfg)
    disc = MultiScaleSpectroGAN(cfg, base=8)

    x_seq = torch.randn(2, 5, 3, 256, 20)
    m_seq = torch.ones(2, 5, 3, 20)
    out = codec.forward_multiframe(x_seq)
    assert out["recon_frames"].shape == (2, 5, 3, 256, 20)
    assert out["recon_cat"].shape == (2, 3, 256, 100)
    assert out["codes"].shape == (2, 5, 64, 4)

    losses = codec.generator_losses_multiframe(x_seq, disc, cfg, step=1, frame_mask_seq=m_seq)
    assert torch.isfinite(losses["total"])
    assert float(losses["ms_ssim"].detach()) >= 0.0
    losses["total"].backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in codec.parameters())

    # 2-step end-to-end trainer smoke test
    ds = phase_a_codecs.Mirnov5msSeqDataset(torch.randn(4, 5, 3, 256, 20), torch.ones(4, 5, 3, 20))
    summary = phase_a_codecs.train_mirnov_spectro_v3(
        cfg,
        ds,
        torch.randn(2, 5, 3, 256, 20),
        torch.ones(2, 5, 3, 20),
        modality="mirnov_omv",
        out_dir=tmp_path / "mirnov_omv",
        steps=2,
        batch_size=2,
        eval_every=1,
        device="cpu",
        log_fn=lambda _: None,
    )
    assert (tmp_path / "mirnov_omv" / "best.pt").is_file()
    assert (tmp_path / "mirnov_omv" / "gate.json").is_file()
    reloaded, _, _ = phase_a_codecs.load_spectro_v3_checkpoint(tmp_path / "mirnov_omv" / "best.pt")
    assert reloaded(torch.randn(1, 3, 256, 20))["codes"].shape == (1, 64, 4)
    assert summary["modality"] == "mirnov_omv"


def test_fastts_v3_5frame_codec_channel_mask_and_smoke(tmp_path: Path):
    cfg = phase_a_codecs.build_fastts_v3_config(
        "sxr_upper", d_model=32, enc_depth=1, dec_depth=1, heads=4, stem_channels=16, adv_warmup_steps=0
    )
    assert cfg.n_tok == 10
    assert cfg.window_samples == 250
    assert cfg.ssim_win == 85

    codec = phase_a_codecs.FastTS5msCodec(cfg)
    disc = Env1DPatchGAN(phase_a_codecs.make_fastts_25ms_disc_config(cfg), base=8)

    x_seq = torch.randn(2, 5, 18, 250)
    ch_mask = torch.ones(2, 18)
    ch_mask[0, 17] = 0.0
    ch_mask[1, 0] = 0.0
    ch_mask[1, 17] = 0.0

    # Verify dead channel values do not alter forward_multiframe output
    x_alt = x_seq.clone()
    x_alt[0, :, 17, :] += 999.0
    out1 = codec.forward_multiframe(x_seq, channel_mask=ch_mask)
    out2 = codec.forward_multiframe(x_alt, channel_mask=ch_mask)
    assert out1["recon_cat"].shape == (2, 18, 1250)
    assert out1["codes"].shape == (2, 5, 10, 4)
    assert torch.allclose(out1["recon_cat"], out2["recon_cat"], atol=1e-6)
    assert bool((out1["recon_cat"][0, 17] == 0.0).all())

    losses = codec.generator_losses_multiframe(x_seq, disc, cfg, step=1, channel_mask=ch_mask)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in codec.parameters())

    # 2-step trainer smoke test
    ds = phase_a_codecs.FastTS5msSeqDataset(torch.randn(4, 5, 18, 250), torch.ones(4, 18))
    summary = phase_a_codecs.train_fastts_v3(
        cfg,
        ds,
        torch.randn(2, 5, 18, 250),
        torch.ones(2, 18),
        modality="sxr_upper",
        out_dir=tmp_path / "sxr_upper",
        steps=2,
        batch_size=2,
        eval_every=1,
        device="cpu",
        log_fn=lambda _: None,
    )
    assert (tmp_path / "sxr_upper" / "best.pt").is_file()
    assert summary["n_tok"] == 10
    reloaded, _, _ = phase_a_codecs.load_fastts_v3_checkpoint(tmp_path / "sxr_upper" / "best.pt")
    assert reloaded(torch.randn(1, 18, 250))["codes"].shape == (1, 10, 4)


def test_frame_cache_v3_contract_validation_and_curate_isolation(tmp_path: Path):
    f_pad, n_live = 80, 30
    live = torch.zeros(f_pad, dtype=torch.bool)
    live[:n_live] = True
    codes = {}
    soft_w = {}
    present = {}
    for spec in timebase.CANONICAL_MODALITIES_V3:
        c = torch.zeros((f_pad, spec.n_tok), dtype=torch.int16)
        if spec.ordered_soft:
            c[:n_live] = 100
            w = torch.zeros((f_pad, spec.n_tok), dtype=torch.float16)
            w[:n_live] = 0.25
            soft_w[spec.name] = w
        else:
            c[:n_live] = 7
        codes[spec.name] = c
        present[spec.name] = True

    entry = {
        "shot": 12345,
        "t0_s": 0.05,
        "dt_s": 0.005,
        "n_frames": f_pad,
        "n_live": n_live,
        "live": live,
        "present": present,
        "codes": codes,
        "soft_hi_weight": soft_w,
        "actuators": torch.zeros((f_pad, 108), dtype=torch.float16),
    }
    frame_cache.validate_cached_shot_v3(entry)
    frame_cache.save_pt_atomic(entry, tmp_path / "12345.pt")
    loaded = frame_cache.load_cached_shot_5ms(tmp_path, 12345)
    assert loaded["shot"] == 12345

    # Catch lo_idx == 255 bug!
    bad = dict(entry)
    bad_codes = dict(codes)
    bad_efit = codes["efit_scalars"].clone()
    bad_efit[0, 0] = 255
    bad_codes["efit_scalars"] = bad_efit
    bad["codes"] = bad_codes
    with pytest.raises(ValueError, match="255"):
        frame_cache.validate_cached_shot_v3(bad)

    # Catch non-zero soft_hi_weight on missing code 256!
    bad2 = dict(entry)
    bad_codes2 = dict(codes)
    bad_efit2 = codes["efit_scalars"].clone()
    bad_efit2[0, 0] = 256
    bad_codes2["efit_scalars"] = bad_efit2
    bad2["codes"] = bad_codes2
    with pytest.raises(ValueError, match="missing code 256"):
        frame_cache.validate_cached_shot_v3(bad2)

    # curate_v3 rejects val/test shot leakage
    splits = {"train": [12345], "val": [99999], "test": [88888]}
    with pytest.raises(ValueError, match="Refusing"):
        curate_v3.build_oversample_index_v3(
            tmp_path, splits=splits, train_shots=[12345, 99999], write_outputs=False
        )
