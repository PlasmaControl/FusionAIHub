"""Unit tests for MAST v3 Ordered-256 soft two-bin fixed codecs and CameraStatsCodecV3."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite.mast import cache, transform
from tokamak_foundation_model.ignite.mast.port import camera as port_camera
from tokamak_foundation_model.ignite.mast.tokenizers.grid import GridSet
from tokamak_foundation_model.ignite.mast.v3 import fixed_codecs, group5_tasks, timebase


def test_ordered256_soft_two_bin_invariants_and_precision():
    lo = np.array([[-5.0], [0.0], [-100.0]], dtype=np.float64)
    hi = np.array([[5.0], [10.0], [100.0]], dtype=np.float64)
    width = np.array([[1.0], [2.0], [10.0]], dtype=np.float64)
    grids = GridSet(lo, hi, width, n_bins=256)
    c = fixed_codecs.ordered_centres(grids)
    assert c.shape == (3, 256)
    assert bool((np.diff(c, axis=-1) > 0.0).all())  # strictly increasing centres!

    # Test interior points, exact left/right boundaries, out-of-range clamp, and NaN
    rng = np.random.default_rng(42)
    vals = np.vstack(
        [
            c[:, 0],                          # exact left edge -> lo=0, w_hi=0.0
            c[:, -1],                         # exact right edge -> lo=254, w_hi=1.0
            c[:, 0] - 50.0,                   # below left -> clamped lo=0, w_hi=0.0
            c[:, -1] + 50.0,                  # above right -> clamped lo=254, w_hi=1.0
            np.array([np.nan, 3.14159, np.nan]),
            rng.uniform(lo[:, 0], hi[:, 0], size=(20, 3)),
        ]
    )

    # Exact float64 weights -> < 1e-12 roundtrip inside [c[0], c[-1]]
    lo_i16, w_f64 = fixed_codecs.encode_soft_values(grids, vals, weight_dtype=np.float64)
    assert lo_i16.dtype == np.int16
    # Right boundary must yield lo=254, w_hi=1.0 so lo+1 <= 255 ALWAYS
    assert bool((lo_i16[1] == 254).all())
    assert np.allclose(w_f64[1], 1.0)
    assert bool((lo_i16[3] == 254).all())
    assert np.allclose(w_f64[3], 1.0)
    # Left boundary -> lo=0, w_hi=0.0
    assert bool((lo_i16[0] == 0).all())
    assert np.allclose(w_f64[0], 0.0)
    # NaN -> lo=256, w_hi=0.0
    assert lo_i16[4, 0] == 256 and w_f64[4, 0] == 0.0
    assert lo_i16[4, 2] == 256 and w_f64[4, 2] == 0.0
    assert 0 <= lo_i16[4, 1] <= 254

    # No valid position may ever have lo_idx == 255
    valid_mask = np.isfinite(vals)
    assert bool(((lo_i16[valid_mask] >= 0) & (lo_i16[valid_mask] <= 254)).all())
    assert bool(((w_f64[valid_mask] >= 0.0) & (w_f64[valid_mask] <= 1.0)).all())

    # Exact reconstruction: (1 - w_hi)*c[lo] + w_hi*c[lo+1] == clip(x, c[0], c[-1]) to < 1e-12
    rec_f64 = fixed_codecs.decode_soft_pair_values(grids, lo_i16, w_f64)
    expected_clamped = np.clip(vals, c[:, 0], c[:, -1])
    np.testing.assert_allclose(rec_f64[valid_mask], expected_clamped[valid_mask], atol=1e-12, rtol=1e-12)
    assert np.isnan(rec_f64[4, 0]) and np.isnan(rec_f64[4, 2])

    # Default float16 storage dtype check + tight bin-level accuracy
    lo_def, w_f16 = fixed_codecs.encode_soft_values(grids, vals)
    assert lo_def.dtype == np.int16
    assert w_f16.dtype == np.float16
    rec_f16 = fixed_codecs.decode_soft_pair_values(grids, lo_def, w_f16)
    # Tight error on [-5, 5] bin grid: bin width near center ~ 0.015 -> f16 error < 1e-5!
    interior_small = np.linspace(-1.0, 1.0, 100)
    vals_small = np.column_stack([interior_small, interior_small + 5.0, interior_small])
    l_s, w_s = fixed_codecs.encode_soft_values(grids, vals_small)
    r_s = fixed_codecs.decode_soft_pair_values(grids, l_s, w_s)
    assert float(np.max(np.abs(r_s[:, 0] - vals_small[:, 0]))) < 1e-5
    assert np.isfinite(rec_f16[valid_mask]).all()


def test_decode_expected_ignores_missing_bin_256_and_matches_two_hot():
    grids = GridSet(
        np.array([[-2.0], [0.0]]),
        np.array([[2.0], [4.0]]),
        np.array([[0.5], [1.0]]),
        n_bins=256,
    )
    vals = np.array([[-0.73, 1.25], [1.99, 0.01]], dtype=np.float64)
    lo, w = fixed_codecs.encode_soft_values(grids, vals, weight_dtype=np.float64)

    # Build 257-class probabilities placing mass 0.2 on missing bin 256 and 0.8 split across (lo, lo+1)
    probs = np.zeros((2, 2, 257), dtype=np.float64)
    for i in range(2):
        for j in range(2):
            probs[i, j, lo[i, j]] = 0.8 * (1.0 - w[i, j])
            probs[i, j, lo[i, j] + 1] = 0.8 * w[i, j]
            probs[i, j, 256] = 0.2

    exp_vals = fixed_codecs.decode_expected_values(grids, probs)
    np.testing.assert_allclose(exp_vals, vals, atol=1e-12)

    # All mass on missing bin 256 -> NaN
    probs_miss = np.zeros((1, 2, 257), dtype=np.float64)
    probs_miss[0, :, 256] = 1.0
    exp_miss = fixed_codecs.decode_expected_values(grids, probs_miss)
    assert np.isnan(exp_miss).all()

    # Discrete decode_codes
    disc = fixed_codecs.decode_codes_values(grids, np.array([[0, 255], [256, 10]], dtype=np.int16))
    c = fixed_codecs.ordered_centres(grids)
    assert disc[0, 0] == pytest.approx(c[0, 0])
    assert disc[0, 1] == pytest.approx(c[1, 255])
    assert np.isnan(disc[1, 0])
    assert disc[1, 1] == pytest.approx(c[1, 10])


def test_camera_stats_codec_v3_upgrade_from_camera_fit():
    rng = np.random.default_rng(7)
    m = rng.uniform(1.0, 6.0, size=200)
    s = rng.uniform(0.1, 2.0, size=200)
    s_floor, sc_v2, u_std = port_camera.fit_camera_stats(m, s, n_bins=64)
    cam_fit = port_camera.CameraFit(
        s_floor=s_floor, time_convention="end", stats_codec=sc_v2, u_std=u_std, meta={}
    )
    sc_v3 = fixed_codecs.CameraStatsCodecV3.from_camera_fit(cam_fit)
    assert sc_v3.codebook_size == 257
    assert sc_v3.missing_code == 256

    m_probe = np.array([2.5, np.nan, 4.1])
    s_probe = np.array([0.8, np.nan, 1.3])
    lo, w = sc_v3.encode_soft(m_probe, s_probe, weight_dtype=np.float64)
    assert lo.dtype == np.int16
    assert lo[1, 0] == 256 and lo[1, 1] == 256
    m_dec, s_dec = sc_v3.decode_soft_pair(lo, w)
    np.testing.assert_allclose(m_dec[[0, 2]], m_probe[[0, 2]], atol=1e-10)
    np.testing.assert_allclose(s_dec[[0, 2]], s_probe[[0, 2]], atol=1e-10)
    assert np.isnan(m_dec[1]) and np.isnan(s_dec[1])


def test_fixed_codec_bundle_v3_synthetic_fit_roundtrip_and_token_counts(tmp_path: Path):
    v1_dir = tmp_path / "cache_v1"
    (v1_dir / "shots").mkdir(parents=True)
    specs = fixed_codecs._signal_specs_map()

    h5_sigs = [
        s for s in fixed_codecs.ALL_FIXED_V3_SIGNALS if s != group5_tasks.GAS_VALVE_G5_SIGNAL
    ]
    stats = {}
    for sn in h5_sigs:
        sp = specs[sn]
        shape = tuple(sp.values_shape)
        stats[sn] = transform.ChannelStats(
            "none",
            np.ones(shape, dtype=np.float64),
            np.zeros(shape, dtype=np.float64),
            np.ones(shape, dtype=np.float64),
        )
    transform.save_stats(stats, v1_dir / "stats.npz")

    rng = np.random.default_rng(12)
    shots = list(range(100, 145))
    # Create 45 synthetic shots with 10 frames of 5 ms (50 ms total)
    for sh in shots:
        with h5py.File(v1_dir / "shots" / f"{sh}.h5", "w") as f:
            status = {}
            for sn in h5_sigs:
                sp = specs[sn]
                spf = max(1, int(round(0.005 / sp.dt)))
                t_len = spf * 10
                if sn == "summary-ip":
                    arr = np.full((1, t_len), 200_000.0, dtype=np.float32)
                else:
                    t_ax = np.linspace(0, 1, t_len, dtype=np.float32)
                    base = rng.standard_normal((*sp.values_shape, 1)).astype(np.float32)
                    arr = base + 0.25 * np.sin(2 * np.pi * t_ax)
                ds = f.create_dataset(sn, data=arr)
                ds.attrs["t0"] = 0.0
                ds.attrs["dt"] = float(sp.dt)
                ds.attrs["const_channels"] = np.zeros(0, dtype=np.int64)
                status[sn] = "ok"
            f.attrs["status"] = json.dumps(status)

    # Rejects val/test overlap
    with pytest.raises(ValueError, match="overlaps"):
        fixed_codecs.fit_fixed_codec_bundle_v3(shots, val_shots=[144], cache_v1_dir=v1_dir)

    bundle = fixed_codecs.fit_fixed_codec_bundle_v3(
        shots,
        cache_v1_dir=v1_dir,
        zarr_root=tmp_path / "no_zarr",
        level2_dir=tmp_path / "no_l2",
        max_shots=45,
    )
    assert bundle.n_tokens() == {
        "efit_scalars": 17,
        "efit_shape_psi": 80,
        "thomson_te": 32,
        "thomson_ne": 32,
        "magnetics_slow": 140,
        "actuators_out": 18,
    }
    assert sum(bundle.n_tokens().values()) == 319

    # Save & reload
    bundle.save(tmp_path / "saved_v3")
    loaded = fixed_codecs.FixedCodecBundleV3.load(tmp_path / "saved_v3")

    sd = cache.read_shot(v1_dir / "shots" / "100.h5", h5_sigs)
    sd_full = dict(sd)
    # Provide synthetic G5 6-valve signal (6, 200) at 4 kHz for 10 x 5ms = 50ms
    sd_full[group5_tasks.GAS_VALVE_G5_SIGNAL] = cache.CachedSignal(
        values=np.tile(np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0], dtype=np.float32)[:, None], (1, 200)),
        t0=0.0,
        dt=0.00025,
    )

    codes, soft_w, present = loaded.encode_frame_soft(
        sd_full, window_t0=0.0, n_live_frames=10, padded_frames=80
    )
    assert all(present.values())
    assert codes["efit_scalars"].dtype == torch.int16
    assert codes["efit_scalars"].shape == (80, 17)
    assert soft_w["efit_scalars"].dtype == torch.float16
    assert soft_w["efit_scalars"].shape == (80, 17)
    assert codes["actuators_out"].shape == (80, 18)
    assert bool((codes["efit_scalars"][10:] == 0).all())
    assert bool((soft_w["efit_scalars"][10:] == 0.0).all())

    dec_soft = loaded.decode_soft_to_signals(codes, soft_w, n_frames=10)
    assert set(dec_soft.keys()) == set(fixed_codecs.ALL_FIXED_V3_SIGNALS)
    # Exact 5 ms scalar recovery via soft two-bin!
    true_bn = sd_full["equilibrium-beta_normal"].values.astype(np.float64)
    np.testing.assert_allclose(dec_soft["equilibrium-beta_normal"], true_bn, atol=5e-3)
    # Exact 6-valve recovery via soft two-bin!
    np.testing.assert_allclose(
        dec_soft[group5_tasks.GAS_VALVE_G5_SIGNAL][:, 0],
        np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0]),
        atol=0.1,
    )

    # Absent G5 valves -> missing code 256, w_hi = 0.0 on the last 6 tokens of actuators_out
    sd_no_g5 = dict(sd_full)
    sd_no_g5[group5_tasks.GAS_VALVE_G5_SIGNAL] = None
    c_m, w_m, p_m = loaded.encode_frame_soft(sd_no_g5, window_t0=0.0, n_live_frames=10, padded_frames=80)
    assert p_m["actuators_out"] is True
    assert bool((c_m["actuators_out"][:10, 12:] == 256).all())
    assert bool((w_m["actuators_out"][:10, 12:] == 0.0).all())
    assert bool((c_m["actuators_out"][:10, :12] <= 254).all())
