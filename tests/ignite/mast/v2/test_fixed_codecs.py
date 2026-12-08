"""Unit and integration tests for ignite.mast.v2.fixed_codecs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite.mast import cache, registry, transform
from tokamak_foundation_model.ignite.mast.v2 import fixed_codecs


def test_fixed_codecs_signal_partition_excludes_actuators():
    assert len(fixed_codecs.ALL_FIXED_SIGNALS) == 29
    assert not (set(fixed_codecs.ALL_FIXED_SIGNALS) & fixed_codecs.EXCLUDED_ACTUATOR_SIGNALS)
    specs = fixed_codecs._signal_specs_map()
    assert set(fixed_codecs.ALL_FIXED_SIGNALS).issubset(specs.keys())
    try:
        all_39 = {s.name for s in registry.all_signals()}
        high_rate = {
            "magnetics-b_field_pol_probe_omv_voltage",
            "magnetics-b_field_tor_probe_cc_field",
            "spectrometer_visible-filter_spectrometer_dalpha_voltage",
            "soft_x_rays-horizontal_cam_upper",
            "soft_x_rays-horizontal_cam_lower",
        }
        assert (
            set(fixed_codecs.ALL_FIXED_SIGNALS)
            | high_rate
            | fixed_codecs.EXCLUDED_ACTUATOR_SIGNALS
        ) == all_39
    except ImportError:
        pass


def test_partial_nan_interpolation_preserves_intra_frame_slope():
    # 5 samples in 25 ms frame; sample 0 and 4 are NaN, samples 1..3 form a linear ramp
    u = np.array([[np.nan, 1.0, 2.0, 3.0, np.nan]], dtype=np.float64)
    fi = np.array([0, 0, 0, 0, 0], dtype=np.int64)
    dct = fixed_codecs._dct_25ms(u, fi, n_frames=1, k_t=2)
    assert np.isfinite(dct).all()
    assert abs(dct[0, 0, 1]) > 0.1  # AC coeff is NOT collapsed to 0!

    # All-NaN frame stays NaN
    u_all_nan = np.full((1, 5), np.nan, dtype=np.float64)
    dct_nan = fixed_codecs._dct_25ms(u_all_nan, fi, n_frames=1, k_t=2)
    assert np.isnan(dct_nan).all()


def test_fixed_codec_bundle_synthetic_fit_roundtrip_and_save_load(tmp_path: Path):
    # Build 40 synthetic shots in a temp cache_v1 dir
    v1_dir = tmp_path / "cache_v1"
    (v1_dir / "shots").mkdir(parents=True)
    specs = fixed_codecs._signal_specs_map()
    stats = {}
    for sn in (*fixed_codecs.ALL_FIXED_SIGNALS, "summary-ip"):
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
    shots = list(range(100, 140))
    import h5py

    for sh in shots:
        with h5py.File(v1_dir / "shots" / f"{sh}.h5", "w") as f:
            status = {}
            for sn in fixed_codecs.ALL_FIXED_SIGNALS:
                sp = specs[sn]
                t_len = 5 if np.isclose(sp.dt, 0.005) else (100 if np.isclose(sp.dt, 0.00025) else (125 if np.isclose(sp.dt, 0.0002) else 1250))
                t_len *= 3  # 3 frames = 75 ms
                if sn == "summary-ip":
                    arr = np.full((1, t_len), 200_000.0, dtype=np.float32)
                else:
                    t_ax = np.linspace(0, 1, t_len, dtype=np.float32)
                    base = rng.standard_normal((*sp.values_shape, 1)).astype(np.float32)
                    arr = base + 0.2 * np.sin(2 * np.pi * t_ax)
                    if sn == "equilibrium-beta_normal":
                        arr[0, 4] = np.nan  # partial NaN inside first 25 ms frame
                ds = f.create_dataset(sn, data=arr)
                ds.attrs["t0"] = 0.0
                ds.attrs["dt"] = float(sp.dt)
                ds.attrs["const_channels"] = np.zeros(0, dtype=np.int64)
                status[sn] = "ok"
            import json

            f.attrs["status"] = json.dumps(status)

    bundle = fixed_codecs.fit_fixed_codec_bundle(
        shots, cache_v1_dir=v1_dir, max_shots=40
    )
    assert bundle.n_tokens() == {
        "efit_scalars": 34,
        "efit_shape_psi": 96,
        "thomson_te": 96,
        "thomson_ne": 96,
        "magnetics_slow": 202,
    }
    assert sum(bundle.n_tokens().values()) == 524

    bundle.save(tmp_path / "saved_fixed")
    loaded = fixed_codecs.FixedCodecBundle.load(tmp_path / "saved_fixed")

    sd = cache.read_shot(v1_dir / "shots" / "100.h5", list(fixed_codecs.ALL_FIXED_SIGNALS))
    codes, present = loaded.encode_frame(sd, window_t0=0.0, n_live_frames=3, padded_frames=24)
    assert all(present.values())
    assert codes["efit_scalars"].shape == (24, 34)
    assert codes["magnetics_slow"].shape == (24, 202)
    assert (codes["efit_scalars"][3:] == 0).all()

    dec = loaded.decode_to_signals(codes, n_frames=3)
    assert set(dec.keys()) == set(fixed_codecs.ALL_FIXED_SIGNALS)
    assert dec["equilibrium-psi"].shape == (65, 65, 15)
    assert dec["magnetics-b_field_tor_probe_saddle_voltage"].shape == (12, 3750)
    assert np.isfinite(dec["equilibrium-beta_normal"]).all()

    # Absent signal -> missing_code = 64 inside missing sub-block
    sd_missing = dict(sd)
    sd_missing["equilibrium-lcfs_r"] = None
    codes_m, pres_m = loaded.encode_frame(sd_missing, window_t0=0.0, n_live_frames=3, padded_frames=24)
    assert pres_m["efit_shape_psi"] is True
    assert (codes_m["efit_shape_psi"][:3, :32] == fixed_codecs.FIXED_MISSING_CODE).all()
    assert (codes_m["efit_shape_psi"][:3, 32:] < fixed_codecs.FIXED_N_BINS).all()


def test_pca_block_ridge_prevents_edge_nan_ringing():
    from tokamak_foundation_model.ignite.mast import tasks
    from tokamak_foundation_model.ignite.mast.tokenizers import codecs as tok_codecs

    rng = np.random.default_rng(7)
    d_pts = 40
    x_grid = np.linspace(-1.0, 1.0, d_pts)
    # Smooth quadratic + edge modes with missing outer channels in some training rows
    basis_true = np.stack([np.cos(k * np.pi * x_grid) for k in range(1, 6)], axis=0)
    rows = rng.standard_normal((200, 5)) @ basis_true + 0.3 * rng.standard_normal((200, d_pts))
    rows[:40, -6:] = np.nan
    n_comp = 8
    p_mean, basis, eig, total_var = tok_codecs.fit_pca(rows, n_comp)
    ridge_val = max(0.0, float(total_var - float(eig[:n_comp].sum())) / d_pts)
    assert ridge_val > 0.0

    spec = tasks.SignalSpec("thomson_scattering-t_e", 0.005, (d_pts,), 0.0, 1.0)
    st = transform.ChannelStats("none", np.ones(d_pts), np.zeros(d_pts), np.ones(d_pts))
    blk_reg = fixed_codecs.PCABlock(
        spec=spec, stats=st, profile_mean=p_mean, basis=basis, eigenvalues=eig,
        n_comp=n_comp, k_t=3, domain="signal", ridge=ridge_val,
    )
    blk_zero = fixed_codecs.PCABlock(
        spec=spec, stats=st, profile_mean=p_mean, basis=basis, eigenvalues=eig,
        n_comp=n_comp, k_t=3, domain="signal", ridge=0.0,
    )
    probe = np.cos(np.pi * x_grid)[:, None].repeat(5, axis=1)
    probe[-8:, :] = np.nan  # unobserved outer edge channels
    rec_reg = blk_reg.reconstruct_samples(blk_reg.project_samples(probe))
    rec_zero = blk_zero.reconstruct_samples(blk_zero.project_samples(probe))
    assert np.isfinite(rec_reg).all()
    assert np.max(np.abs(rec_reg[-8:])) <= np.max(np.abs(rec_zero[-8:])) + 1e-6
    assert np.max(np.abs(rec_reg[-8:])) < 5.0


def test_pca_block_sparse_7of120_timestamp_does_not_explode():
    from tokamak_foundation_model.ignite.mast import cache, tasks
    from tokamak_foundation_model.ignite.mast.tokenizers import codecs as tok_codecs
    from tokamak_foundation_model.ignite.mast.tokenizers.grid import GridSet, fit_ranges

    rng = np.random.default_rng(19)
    d_pts = 120
    n_comp = 32
    x_grid = np.linspace(0.0, 1.0, d_pts)
    basis_true = np.stack([np.cos(k * np.pi * x_grid) for k in range(1, 7)], axis=0)
    rows = rng.standard_normal((300, 6)) @ basis_true + 0.15 * rng.standard_normal((300, d_pts))
    rows[:60, -15:] = np.nan
    p_mean, basis, eig, total_var = tok_codecs.fit_pca(rows, n_comp)
    ridge_val = max(0.0, float(total_var - float(eig[:n_comp].sum())) / d_pts)

    spec = tasks.SignalSpec(fixed_codecs.THOMSON_TE_SIGNAL, 0.005, (d_pts,), 424.0, 311.0)
    st = transform.ChannelStats("none", np.ones(d_pts), np.zeros(d_pts), np.ones(d_pts))
    blk = fixed_codecs.PCABlock(
        spec=spec,
        stats=st,
        profile_mean=p_mean,
        basis=basis,
        eigenvalues=eig,
        n_comp=n_comp,
        k_t=3,
        domain="signal",
        ridge=ridge_val,
    )
    assert blk.min_valid_points() == 60

    # 5 samples in a 25 ms frame: sample t=2 has only 7/120 finite channels with noisy edge values
    u = np.broadcast_to((1.2 * np.cos(np.pi * x_grid))[:, None], (d_pts, 5)).copy()
    u[:, 2] = np.nan
    u[110:117, 2] = np.array([3.5, -2.5, 4.0, -3.0, 2.0, -1.5, 3.0])
    scores = blk.project_samples(u)
    assert np.isnan(scores[:, 2]).all(), "sparse 7/120 timestamp must be marked NaN/unobserved"
    assert np.isfinite(scores[:, [0, 1, 3, 4]]).all()

    # Full GroupedPCADCTCodec roundtrip must stay bounded (no +/-5000 eV ringing) and >= 0
    dct_sample = fixed_codecs._dct_25ms(scores, np.array([0, 0, 0, 0, 0]), 1, 3).reshape(1, -1)
    lo, hi, width = fit_ranges(np.concatenate([dct_sample, dct_sample * 1.5, -dct_sample], axis=0)[:, :, None], margin=0.2)
    codec = fixed_codecs.GroupedPCADCTCodec(
        name="thomson_te",
        blocks=(blk,),
        grids=GridSet(lo, hi, width, n_bins=fixed_codecs.FIXED_N_BINS),
    )
    phys_in = fixed_codecs._physical_from_domain(u, st, spec, "signal").astype(np.float32)
    codes, present = codec.encode_codes(
        {fixed_codecs.THOMSON_TE_SIGNAL: cache.CachedSignal(values=phys_in, t0=0.0, dt=0.005)},
        window_t0=0.0,
        n_live_frames=1,
        padded_frames=1,
    )
    assert present is True
    dec = codec.decode_to_signals(codes, n_frames=1)[fixed_codecs.THOMSON_TE_SIGNAL]
    assert np.isfinite(dec).all()
    assert float(dec.min()) >= 0.0
    assert float(dec.max()) < 5000.0


def test_absent_group_encodes_live_frames_to_missing_code_and_decodes_to_nan():
    from tokamak_foundation_model.ignite.mast import cache, tasks
    from tokamak_foundation_model.ignite.mast.tokenizers.grid import GridSet

    # 1. GroupedFrameDCTCodec (e.g., efit_scalars)
    spec_efit = tasks.SignalSpec("equilibrium-beta_normal", 0.005, (1,), 1.0, 1.0)
    st_efit = transform.ChannelStats(
        "none", np.ones(1), np.zeros(1), np.ones(1)
    )
    n_tok_efit = 2
    grids_efit = GridSet(
        np.full((n_tok_efit, 1), -2.0),
        np.full((n_tok_efit, 1), 2.0),
        np.full((n_tok_efit, 1), 4.0 / fixed_codecs.FIXED_N_BINS),
        n_bins=fixed_codecs.FIXED_N_BINS,
    )
    frame_codec = fixed_codecs.GroupedFrameDCTCodec(
        name="efit_scalars",
        signals=(spec_efit,),
        stats={spec_efit.name: st_efit},
        k_per_signal={spec_efit.name: 2},
        domains={spec_efit.name: "linear"},
        grids=grids_efit,
    )

    codes_f, pres_f = frame_codec.encode_codes(
        {}, window_t0=0.0, n_live_frames=3, padded_frames=6
    )
    assert pres_f is False
    assert codes_f.shape == (6, n_tok_efit)
    assert (codes_f[:3] == fixed_codecs.FIXED_MISSING_CODE).all()
    assert (codes_f[3:] == fixed_codecs.PLACEHOLDER_CODE).all()
    dec_f = frame_codec.decode_to_signals(codes_f[:3], n_frames=3)
    assert np.isnan(dec_f[spec_efit.name]).all()

    # 2. GroupedPCADCTCodec (e.g., thomson_te): both missing signal and all-sparse (< min_valid_points)
    d_pts = 120
    n_comp = 4
    k_t = 3
    spec_te = tasks.SignalSpec(
        fixed_codecs.THOMSON_TE_SIGNAL, 0.005, (d_pts,), 424.0, 311.0
    )
    st_te = transform.ChannelStats(
        "none", np.ones(d_pts), np.zeros(d_pts), np.ones(d_pts)
    )
    blk = fixed_codecs.PCABlock(
        spec=spec_te,
        stats=st_te,
        profile_mean=np.full(d_pts, 424.0),
        basis=np.eye(n_comp, d_pts),
        eigenvalues=np.ones(n_comp),
        n_comp=n_comp,
        k_t=k_t,
        domain="signal",
        ridge=0.01,
    )
    n_tok_te = blk.n_tok
    grids_te = GridSet(
        np.full((n_tok_te, 1), -2.0),
        np.full((n_tok_te, 1), 2.0),
        np.full((n_tok_te, 1), 4.0 / fixed_codecs.FIXED_N_BINS),
        n_bins=fixed_codecs.FIXED_N_BINS,
    )
    pca_codec = fixed_codecs.GroupedPCADCTCodec(
        name="thomson_te", blocks=(blk,), grids=grids_te
    )

    # Case 2a: completely absent signal
    codes_p, pres_p = pca_codec.encode_codes(
        {}, window_t0=0.0, n_live_frames=3, padded_frames=6
    )
    assert pres_p is False
    assert codes_p.shape == (6, n_tok_te)
    assert (codes_p[:3] == fixed_codecs.FIXED_MISSING_CODE).all()
    assert (codes_p[3:] == fixed_codecs.PLACEHOLDER_CODE).all()
    dec_p = pca_codec.decode_to_signals(codes_p[:3], n_frames=3)
    assert np.isnan(dec_p[fixed_codecs.THOMSON_TE_SIGNAL]).all()

    # Case 2b: signal present in cache, but all timestamps have < min_valid_points() (60) finite channels
    sparse_vals = np.full((d_pts, 15), np.nan, dtype=np.float32)
    sparse_vals[:20, :] = 500.0
    codes_s, pres_s = pca_codec.encode_codes(
        {
            fixed_codecs.THOMSON_TE_SIGNAL: cache.CachedSignal(
                values=sparse_vals, t0=0.0, dt=0.005
            )
        },
        window_t0=0.0,
        n_live_frames=3,
        padded_frames=6,
    )
    assert pres_s is False
    assert (codes_s[:3] == fixed_codecs.FIXED_MISSING_CODE).all()
    assert (codes_s[3:] == fixed_codecs.PLACEHOLDER_CODE).all()
    dec_s = pca_codec.decode_to_signals(codes_s[:3], n_frames=3)
    assert np.isnan(dec_s[fixed_codecs.THOMSON_TE_SIGNAL]).all()
