"""Unit and integration tests for mirnov_data.py and fastts_data.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite.mast.v2 import fastts_data, mirnov_data


def test_mirnov_stft_25ms_and_delta_shift_shapes():
    cfg = mirnov_data.default_mirnov_spectro_config("mirnov_omv")
    assert cfg.channels == 3
    assert cfg.freq_bins == 256
    assert cfg.time_frames == 96
    assert cfg.band_pool == 0
    assert cfg.patch_f == 4
    assert cfg.patch_t == 32
    assert cfg.n_tok == 192
    assert cfg.refine_depth == 6
    assert cfg.refine_hidden == 64
    assert cfg.refine_dilated is True
    assert cfg.logpow_standardize is True
    assert cfg.logpow_std_floor == pytest.approx(0.25)
    assert cfg.input_instance_norm is False
    assert cfg.gain_shape is False
    assert cfg.consistency_weight == pytest.approx(0.0)
    assert cfg.target_time_smooth == 0
    assert cfg.peak_weight == pytest.approx(0.0)
    assert cfg.freq_grad_weight == pytest.approx(0.0)
    assert cfg.pixel_anchor_weight == pytest.approx(5.0)
    assert cfg.multiscale_recon_weight == pytest.approx(2.0)
    assert cfg.ms_ssim_weight == pytest.approx(20.0)
    assert cfg.discriminator == "multiscale"
    assert cfg.adversarial_weight == pytest.approx(0.2)
    assert cfg.fm_weight == pytest.approx(1.0)
    assert cfg.adv_warmup_steps == 1500
    assert cfg.disc_update_every == 2
    assert cfg.entropy_weight == pytest.approx(1.0)
    assert cfg.joint_entropy_weight == pytest.approx(1.0)
    assert cfg.mask_missing is True

    rng = np.random.default_rng(0)
    raw_shot = (0.1 * rng.standard_normal((3, 20_000))).astype(np.float32)
    spec_a, spec_b, delta = mirnov_data.shift_pair_windows_25ms(
        raw_shot, t0=0.002, cfg=cfg, return_delta=True, seed=42
    )
    assert spec_a.shape == (3, 256, 96)
    assert spec_b.shape == (3, 256, 96)
    assert 0.1 <= delta <= 2.0

    # Mask check with NaN / dead channel
    seg = raw_shot[:, :12_500].copy()
    nan_mask = np.zeros_like(seg)
    seg[0, :1000] = np.nan
    nan_mask[0, :1000] = 1.0
    seg[2, :] = 0.0  # completely zero channel -> invalid
    spec, mask = mirnov_data.mirnov_stft_25ms(seg, nan_mask, cfg)
    assert spec.shape == (3, 256, 96)
    assert mask.shape == (3, 96)
    assert float(mask[2].sum()) == 0.0
    assert float(mask[1].mean()) == pytest.approx(1.0)
    assert float(mask[0, 0]) == 0.0
    assert float(mask[0, -1]) == 1.0


def test_mirnov_norm_stats_eliminates_log_floor_clipping(tmp_path: Path):
    zarr = pytest.importorskip("zarr")
    rng = np.random.default_rng(7)
    zroot = tmp_path / "tokamark_v1"
    shots = [1001, 1002]
    t = np.arange(30_000, dtype=np.float64) * 2e-6
    for sh in shots:
        grp = zarr.open_group(str(zroot / f"{sh}.zarr" / "magnetics"), mode="w")
        # Tiny physical scale ~1e-5 like MAST mirnov_cc
        sig = (1.5e-5 * rng.standard_normal((3, 30_000))).astype(np.float32)
        grp.create_array("b_field_tor_probe_cc_field", data=sig)
        grp.create_array("time_mirnov", data=t)

    st = mirnov_data.fit_mirnov_norm_stats(
        shots,
        "mirnov_cc",
        zarr_root=zroot,
        plasma_ranges={1001: (0.0, 2), 1002: (0.0, 2)},
        windows_per_shot=2,
    )
    assert st["clipped_floor_frac"] == 0.0
    cfg = mirnov_data.default_mirnov_spectro_config("mirnov_cc")
    mirnov_data.apply_mirnov_norm_stats(cfg, st)
    assert cfg.input_standardize is True
    assert cfg.logpow_standardize is True

    # Roundtrip save/load
    mirnov_data.save_mirnov_norm_stats({"mirnov_cc": st}, tmp_path / "out")
    reloaded = mirnov_data.load_mirnov_norm_stats(tmp_path / "out")
    np.testing.assert_allclose(reloaded["mirnov_cc"]["raw_std"], st["raw_std"])


def test_fastts_25ms_configs_extraction_and_shift_pairs():
    cfg_a = fastts_data.default_fastts_config_25ms("dalpha", mode="envelope")
    cfg_b = fastts_data.default_fastts_config_25ms("dalpha", mode="raw")
    assert cfg_a.target == "envelope"
    assert cfg_a.gain_shape is True
    assert cfg_a.window == 1250
    assert cfg_b.is_raw is True
    assert cfg_b.ssim_win == 85
    assert cfg_b.n_tok == 25

    rng = np.random.default_rng(3)
    vals = rng.standard_normal((3, 5000)).astype(np.float32)
    vals[1, 100] = np.nan
    frames, valid = fastts_data.extract_fastts_frames(
        vals, sig_t0=0.0, sig_dt=2e-5, window_t0=0.0, n_frames=3
    )
    assert frames.shape == (3, 3, 1250)
    assert valid.shape == (3, 3, 1250)
    assert not valid[0, 1, 100]
    assert frames[0, 1, 100] == 0.0
    assert valid[1, 0, :].all()

    out_a, out_b, delta = fastts_data.fastts_shift_pair_windows_25ms(
        vals, t0=0.01, cfg=cfg_b, return_delta=True, seed=0
    )
    assert out_a.shape == (3, 1250)
    assert out_b.shape == (3, 1250)
    assert delta > 0.0

    env_a, env_b = fastts_data.fastts_shift_pair_windows_25ms(
        vals, t0=0.01, cfg=cfg_a, delta_ms=1.0
    )
    assert env_a.shape == (3, 10)
    assert env_b.shape == (3, 10)


def test_real_mirnov_raw_zarr_shot_24934():
    zarr = pytest.importorskip("zarr")
    del zarr
    zroot = Path("/models/mast/tokamark/v1")
    if not (zroot / "24934.zarr").is_dir():
        pytest.skip("Real TokaMark zarr shot 24934 not present")
    loaded = mirnov_data.load_raw_mirnov_zarr(24934, "mirnov_omv", zarr_root=zroot)
    assert loaded is not None
    raw, t_mir = loaded
    assert raw.shape[0] == 3
    assert t_mir.size == raw.shape[1]


def test_mirnov_cc_campaign_gain_and_healthy_probe_fill(tmp_path: Path):
    zarr = pytest.importorskip("zarr")
    rng = np.random.default_rng(19)

    # 1. Static campaign gain resolution
    st_cc = {"campaign_gain": 42.12, "campaign_gain_shot_lt": 20_000}
    assert mirnov_data.resolve_mirnov_campaign_gain("mirnov_cc", 14_500, st_cc) == pytest.approx(42.12)
    assert mirnov_data.resolve_mirnov_campaign_gain("mirnov_cc", 20_000, st_cc) == pytest.approx(1.0)
    assert mirnov_data.resolve_mirnov_campaign_gain("mirnov_omv", 14_500, st_cc) == pytest.approx(1.0)

    # 2. prepare_mirnov_raw_frame: healthy-probe fill vs true_nan_mask
    seg = np.zeros((3, 12_500), dtype=np.float32)
    seg[1] = (1e-7 * rng.standard_normal(12_500)).astype(np.float32)
    nm = np.zeros_like(seg)
    seg_f, nm_f, true_nm = mirnov_data.prepare_mirnov_raw_frame(
        seg, nm, [False, True, False],
        shot_id=14_500, modality="mirnov_cc", norm_stats=st_cc, fill_unhealthy_with_ok=True,
    )
    np.testing.assert_allclose(seg_f[0], seg_f[1])
    np.testing.assert_allclose(seg_f[2], seg_f[1])
    assert float(nm_f.max()) == 0.0
    assert float(true_nm[0].min()) == 1.0
    assert float(true_nm[2].min()) == 1.0
    assert float(true_nm[1].max()) == 0.0
    assert float(np.std(seg_f[1])) == pytest.approx(42.12 * float(np.std(seg[1])), rel=1e-4)

    seg_nofill, nm_nofill, _ = mirnov_data.prepare_mirnov_raw_frame(
        seg, nm, [False, True, False],
        shot_id=14_500, modality="mirnov_omv", norm_stats=st_cc, fill_unhealthy_with_ok=False,
    )
    assert np.all(seg_nofill[0] == 0.0) and np.all(nm_nofill[0] == 1.0)
    assert float(np.std(seg_nofill[1])) == pytest.approx(float(np.std(seg[1])), rel=1e-5)

    # 3. Causal fit_mirnov_norm_stats with tokeye_audit & campaign gain + save/load roundtrip
    zroot = tmp_path / "tokamark_v1"
    t = np.arange(30_000, dtype=np.float64) * 2e-6
    audit = {}
    for sh in (14_001, 14_002):
        grp = zarr.open_group(str(zroot / f"{sh}.zarr" / "magnetics"), mode="w")
        sig = np.zeros((3, 30_000), dtype=np.float32)
        sig[1] = (1.5e-7 * rng.standard_normal(30_000)).astype(np.float32)
        grp.create_array("b_field_tor_probe_cc_field", data=sig)
        grp.create_array("time_mirnov", data=t)
        audit[sh] = {"keep": True, "probe_ok": [False, True, False]}
    for sh in (26_001, 26_002):
        grp = zarr.open_group(str(zroot / f"{sh}.zarr" / "magnetics"), mode="w")
        sig = (6.0e-6 * rng.standard_normal((3, 30_000))).astype(np.float32)
        grp.create_array("b_field_tor_probe_cc_field", data=sig)
        grp.create_array("time_mirnov", data=t)
        audit[sh] = {"keep": True, "probe_ok": [True, True, True]}

    cc_st = mirnov_data.fit_mirnov_norm_stats(
        [14_001, 14_002, 26_001, 26_002],
        "mirnov_cc",
        zarr_root=zroot,
        plasma_ranges={sh: (0.0, 2) for sh in (14_001, 14_002, 26_001, 26_002)},
        windows_per_shot=2,
        tokeye_audit=audit,
    )
    assert 30.0 <= cc_st["campaign_gain"] <= 50.0
    assert cc_st["campaign_gain_shot_lt"] == 20_000
    assert cc_st["clipped_floor_frac"] == 0.0

    omv_dummy = dict(cc_st)
    omv_dummy.pop("campaign_gain", None)
    omv_dummy.pop("campaign_gain_shot_lt", None)
    omv_dummy["modality"] = "mirnov_omv"
    mirnov_data.save_mirnov_norm_stats({"mirnov_omv": omv_dummy, "mirnov_cc": cc_st}, tmp_path / "stats")
    reloaded = mirnov_data.load_mirnov_norm_stats(tmp_path / "stats")
    assert reloaded["mirnov_cc"]["campaign_gain"] == pytest.approx(cc_st["campaign_gain"])
    assert reloaded["mirnov_cc"]["campaign_gain_shot_lt"] == 20_000
    assert "campaign_gain" not in reloaded["mirnov_omv"]
