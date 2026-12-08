"""F4 — Grouped 25 ms Fixed Codecs E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import numpy as np
import pytest

from . import _support
from .conftest import require_packages, require_v2_module


def _fit_tiny_bundle(fc, shots=(_support.SHOT_FULL, _support.SHOT_CC_ONLY)):
    return fc.fit_fixed_codec_bundle(
        train_shots=list(shots),
        cache_v1_dir=_support.CACHE_V1_ROOT,
        max_shots=len(shots),
    )


# ---------------------------------------------------------------------------
# Tier 1: Grouped Codecs Round-Trip & 40-Signal TokaMark Mapping
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f04_t1_efit_scalars_grouped_codec_encode_decode(request: pytest.FixtureRequest) -> None:
    """F4-T1-1: efit_scalars encodes 15 EFIT scalars x 5 samples into vocab 65 and decodes cleanly."""
    fc = require_v2_module("fixed_codecs", milestone="M1", request=request)
    tb = require_v2_module("timebase", milestone="M1", request=request)
    require_packages("h5py")
    from tokamak_foundation_model.ignite.mast import cache, transform

    bundle = _fit_tiny_bundle(fc)
    sd = cache.read_shot(_support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_FULL}.h5", list(fc.ALL_FIXED_SIGNALS) + [tb.PLASMA_IP_SIGNAL])
    ip_stats = transform.load_stats(_support.CACHE_V1_ROOT / "stats.npz")[tb.PLASMA_IP_SIGNAL]
    grid, _ = tb.plasma_frame_range_25ms(sd, ip_stats)
    codes, present = bundle.encode_frame(sd, grid["window_t0"], grid["n_live_frames"])
    c_np = np.asarray(codes["efit_scalars"])
    assert present["efit_scalars"] is True
    assert c_np.min() >= 0 and c_np.max() <= 64
    decoded = bundle.decode_to_signals({"efit_scalars": c_np[:4]}, n_frames=4)
    assert any(k.startswith("equilibrium-") for k in decoded)
    for arr in decoded.values():
        assert np.asarray(arr).shape[-1] == 4 * 5


@pytest.mark.e2e
@pytest.mark.tier1
def test_f04_t1_efit_shape_psi_pca_dct_roundtrip(request: pytest.FixtureRequest) -> None:
    """F4-T1-2: efit_shape_psi (lcfs_r, lcfs_z, 65x65 psi) decodes exact shapes."""
    fc = require_v2_module("fixed_codecs", milestone="M1", request=request)
    tb = require_v2_module("timebase", milestone="M1", request=request)
    require_packages("h5py")
    from tokamak_foundation_model.ignite.mast import cache, transform

    bundle = _fit_tiny_bundle(fc)
    sd = cache.read_shot(_support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_FULL}.h5", list(fc.ALL_FIXED_SIGNALS) + [tb.PLASMA_IP_SIGNAL])
    ip_stats = transform.load_stats(_support.CACHE_V1_ROOT / "stats.npz")[tb.PLASMA_IP_SIGNAL]
    grid, _ = tb.plasma_frame_range_25ms(sd, ip_stats)
    codes, _ = bundle.encode_frame(sd, grid["window_t0"], grid["n_live_frames"])
    c_np = np.asarray(codes["efit_shape_psi"])
    assert c_np.min() >= 0 and c_np.max() <= 64
    decoded = bundle.decode_to_signals({"efit_shape_psi": c_np[:2]}, n_frames=2)
    psi = np.asarray(decoded["equilibrium-psi"])
    lcfs_r = np.asarray(decoded["equilibrium-lcfs_r"])
    lcfs_z = np.asarray(decoded["equilibrium-lcfs_z"])
    assert tuple(psi.shape) == (65, 65, 10)
    assert tuple(lcfs_r.shape) == (170, 10)
    assert tuple(lcfs_z.shape) == (170, 10)
    assert np.isfinite(psi).all() and float(psi.std()) > 0.0
    assert np.isfinite(lcfs_r).all() and float(lcfs_r.std()) > 0.0
    assert np.isfinite(lcfs_z).all() and float(lcfs_z.std()) > 0.0


@pytest.mark.e2e
@pytest.mark.tier1
def test_f04_t1_thomson_te_and_ne_pca_dct_roundtrip(request: pytest.FixtureRequest) -> None:
    """F4-T1-3: thomson_te and thomson_ne decode to (120, 5*F) in physical units."""
    fc = require_v2_module("fixed_codecs", milestone="M1", request=request)
    tb = require_v2_module("timebase", milestone="M1", request=request)
    require_packages("h5py")
    from tokamak_foundation_model.ignite.mast import cache, transform

    bundle = _fit_tiny_bundle(fc)
    sd = cache.read_shot(_support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_FULL}.h5", list(fc.ALL_FIXED_SIGNALS) + [tb.PLASMA_IP_SIGNAL])
    ip_stats = transform.load_stats(_support.CACHE_V1_ROOT / "stats.npz")[tb.PLASMA_IP_SIGNAL]
    grid, _ = tb.plasma_frame_range_25ms(sd, ip_stats)
    codes, _ = bundle.encode_frame(sd, grid["window_t0"], grid["n_live_frames"])
    decoded = bundle.decode_to_signals(
        {"thomson_te": codes["thomson_te"][:2], "thomson_ne": codes["thomson_ne"][:2]}, n_frames=2
    )
    te_arr = np.asarray(decoded["thomson_scattering-t_e"])
    ne_arr = np.asarray(decoded["thomson_scattering-n_e"])
    assert tuple(te_arr.shape) == (120, 10)
    assert tuple(ne_arr.shape) == (120, 10)
    assert np.isfinite(te_arr).all() and float(te_arr.std()) > 0.0
    assert np.isfinite(ne_arr).all() and float(ne_arr.std()) > 0.0


@pytest.mark.e2e
@pytest.mark.tier1
def test_f04_t1_magnetics_slow_excludes_actuators(request: pytest.FixtureRequest) -> None:
    """F4-T1-4: magnetics_slow decodes slow magnetics/currents/Ip/ne_line and excludes actuators."""
    fc = require_v2_module("fixed_codecs", milestone="M1", request=request)
    tb = require_v2_module("timebase", milestone="M1", request=request)
    require_packages("h5py")
    from tokamak_foundation_model.ignite.mast import cache, transform

    bundle = _fit_tiny_bundle(fc)
    sd = cache.read_shot(_support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_FULL}.h5", list(fc.ALL_FIXED_SIGNALS) + [tb.PLASMA_IP_SIGNAL])
    ip_stats = transform.load_stats(_support.CACHE_V1_ROOT / "stats.npz")[tb.PLASMA_IP_SIGNAL]
    grid, _ = tb.plasma_frame_range_25ms(sd, ip_stats)
    codes, _ = bundle.encode_frame(sd, grid["window_t0"], grid["n_live_frames"])
    decoded = bundle.decode_to_signals({"magnetics_slow": codes["magnetics_slow"][:2]}, n_frames=2)
    assert "summary-ip" in decoded
    for bad in fc.EXCLUDED_ACTUATOR_SIGNALS:
        assert bad not in decoded, f"Known actuator {bad!r} leaked into predicted magnetics_slow outputs"


@pytest.mark.e2e
@pytest.mark.tier1
def test_f04_t1_40_signal_tokamark_inverse_mapping_completeness(request: pytest.FixtureRequest) -> None:
    """F4-T1-5: All 5 grouped fixed codecs map cleanly to TokaMark slow output signals."""
    fc = require_v2_module("fixed_codecs", milestone="M1", request=request)
    tb = require_v2_module("timebase", milestone="M1", request=request)
    require_packages("h5py")
    from tokamak_foundation_model.ignite.mast import cache, transform

    bundle = _fit_tiny_bundle(fc)
    sd = cache.read_shot(_support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_FULL}.h5", list(fc.ALL_FIXED_SIGNALS) + [tb.PLASMA_IP_SIGNAL])
    ip_stats = transform.load_stats(_support.CACHE_V1_ROOT / "stats.npz")[tb.PLASMA_IP_SIGNAL]
    grid, _ = tb.plasma_frame_range_25ms(sd, ip_stats)
    codes, _ = bundle.encode_frame(sd, grid["window_t0"], grid["n_live_frames"])
    decoded = bundle.decode_to_signals({k: v[:2] for k, v in codes.items()}, n_frames=2)
    for required_sig in (
        "summary-ip",
        "equilibrium-q95",
        "equilibrium-beta_pol",
        "equilibrium-psi",
        "thomson_scattering-t_e",
        "thomson_scattering-n_e",
    ):
        assert required_sig in decoded, f"Missing TokaMark signal {required_sig!r} in grouped decode"


# ---------------------------------------------------------------------------
# Tier 2: Missing Group, Partial-NaN, Short Slice, Outliers, Mismatched Stats
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f04_t2_absent_group_in_shot_11766_missing_thomson(request: pytest.FixtureRequest) -> None:
    """F4-T2-1: Shot 11766 (no Thomson) returns present=False and decodes missing codes without crash."""
    fc = require_v2_module("fixed_codecs", milestone="M1", request=request)
    tb = require_v2_module("timebase", milestone="M1", request=request)
    require_packages("h5py")
    from tokamak_foundation_model.ignite.mast import cache, transform

    bundle = _fit_tiny_bundle(fc)
    sd = cache.read_shot(
        _support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_NO_ANB_NO_MIRNOV}.h5",
        list(fc.ALL_FIXED_SIGNALS) + [tb.PLASMA_IP_SIGNAL],
    )
    ip_stats = transform.load_stats(_support.CACHE_V1_ROOT / "stats.npz")[tb.PLASMA_IP_SIGNAL]
    grid, _ = tb.plasma_frame_range_25ms(sd, ip_stats)
    codes, present = bundle.encode_frame(sd, grid["window_t0"], grid["n_live_frames"])
    assert present["thomson_te"] is False
    decoded = bundle.decode_to_signals({"thomson_te": codes["thomson_te"][:2]}, n_frames=2)
    assert "thomson_scattering-t_e" in decoded


@pytest.mark.e2e
@pytest.mark.tier2
def test_f04_t2_partial_nan_channel_or_timestep_in_5samp_frame(request: pytest.FixtureRequest) -> None:
    """F4-T2-2: Partial NaNs in 200 Hz frame do not poison valid channels or other signals."""
    fc = require_v2_module("fixed_codecs", milestone="M1", request=request)
    tb = require_v2_module("timebase", milestone="M1", request=request)
    require_packages("h5py")
    from tokamak_foundation_model.ignite.mast import cache, transform

    bundle = _fit_tiny_bundle(fc)
    sd = cache.read_shot(
        _support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_FULL}.h5",
        list(fc.ALL_FIXED_SIGNALS) + [tb.PLASMA_IP_SIGNAL],
    )
    ip_stats = transform.load_stats(_support.CACHE_V1_ROOT / "stats.npz")[tb.PLASMA_IP_SIGNAL]
    grid, _ = tb.plasma_frame_range_25ms(sd, ip_stats)
    t0 = float(grid["window_t0"])

    sd_mod = dict(sd)
    # Signal 1: partial NaNs in frame 0 (first 2 of 5 samples NaN, rest finite)
    part_vals = np.ones((1, 10), dtype=np.float32) * 0.5
    part_vals[0, :2] = np.nan
    sd_mod["equilibrium-beta_normal"] = cache.CachedSignal(values=part_vals, t0=t0, dt=0.005)
    # Signal 2: all-NaN in frame 0, finite in frame 1
    nan_vals = np.ones((1, 10), dtype=np.float32) * 0.25
    nan_vals[0, :5] = np.nan
    sd_mod["equilibrium-beta_pol"] = cache.CachedSignal(values=nan_vals, t0=t0, dt=0.005)

    codes, present = bundle.encode_frame(sd_mod, t0, n_live_frames=2, padded_frames=2)
    assert present["efit_scalars"] is True
    decoded = bundle.decode_to_signals({"efit_scalars": codes["efit_scalars"]}, n_frames=2)
    assert np.isfinite(decoded["equilibrium-beta_normal"][:, :5]).all()
    assert np.isnan(decoded["equilibrium-beta_pol"][:, :5]).all()
    assert np.isfinite(decoded["equilibrium-beta_pol"][:, 5:10]).all()


@pytest.mark.e2e
@pytest.mark.tier2
def test_f04_t2_temporal_dct_short_boundary_slice(request: pytest.FixtureRequest) -> None:
    """F4-T2-3: Boundary slice with <5 samples handles encode/decode without IndexError."""
    fc = require_v2_module("fixed_codecs", milestone="M1", request=request)
    tb = require_v2_module("timebase", milestone="M1", request=request)
    require_packages("h5py")
    from tokamak_foundation_model.ignite.mast import cache, transform

    bundle = _fit_tiny_bundle(fc)
    sd = cache.read_shot(
        _support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_FULL}.h5",
        list(fc.ALL_FIXED_SIGNALS) + [tb.PLASMA_IP_SIGNAL],
    )
    ip_stats = transform.load_stats(_support.CACHE_V1_ROOT / "stats.npz")[tb.PLASMA_IP_SIGNAL]
    grid, _ = tb.plasma_frame_range_25ms(sd, ip_stats)
    t0 = float(grid["window_t0"])

    # Only 2 samples inside frame 0 (instead of 5) and 0 samples in frame 1
    sd_short = {"equilibrium-q95": cache.CachedSignal(values=np.ones((1, 2), dtype=np.float32), t0=t0 + 0.015, dt=0.005)}
    codes, present = bundle.encode_frame(sd_short, t0, n_live_frames=2, padded_frames=2)
    assert present["efit_scalars"] is True
    c_arr = np.asarray(codes["efit_scalars"])
    assert c_arr.shape == (2, bundle.codecs["efit_scalars"].n_tok)
    assert c_arr.min() >= 0 and c_arr.max() <= 64
    decoded = bundle.decode_to_signals({"efit_scalars": c_arr}, n_frames=2)
    assert np.isfinite(decoded["equilibrium-q95"][:, :5]).all()


@pytest.mark.e2e
@pytest.mark.tier2
def test_f04_t2_extreme_physical_outliers_clamped_to_vocab_65(request: pytest.FixtureRequest) -> None:
    """F4-T2-4: Extreme +/-1e9 values clamp into vocab [0, 64] cleanly; invalid tensor shapes raise."""
    fc = require_v2_module("fixed_codecs", milestone="M1", request=request)
    tb = require_v2_module("timebase", milestone="M1", request=request)
    require_packages("h5py")
    from tokamak_foundation_model.ignite.mast import cache, transform

    bundle = _fit_tiny_bundle(fc)
    sd = cache.read_shot(
        _support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_FULL}.h5",
        list(fc.ALL_FIXED_SIGNALS) + [tb.PLASMA_IP_SIGNAL],
    )
    ip_stats = transform.load_stats(_support.CACHE_V1_ROOT / "stats.npz")[tb.PLASMA_IP_SIGNAL]
    grid, _ = tb.plasma_frame_range_25ms(sd, ip_stats)
    t0 = float(grid["window_t0"])

    sd_ext = dict(sd)
    ext_vals = np.zeros((1, 10), dtype=np.float32)
    ext_vals[0, :5] = 1.0e9
    ext_vals[0, 5:] = -1.0e9
    sd_ext["equilibrium-q95"] = cache.CachedSignal(values=ext_vals, t0=t0, dt=0.005)
    codes, present = bundle.encode_frame(sd_ext, t0, n_live_frames=2, padded_frames=2)
    assert present["efit_scalars"] is True
    c_arr = np.asarray(codes["efit_scalars"])
    assert c_arr.min() >= 0 and c_arr.max() <= 64
    dec_ext = bundle.decode_to_signals({"efit_scalars": c_arr}, n_frames=2)
    assert np.isfinite(dec_ext["equilibrium-q95"]).all()

    # Missing code 64 decodes cleanly to NaN without crash
    c_miss = np.full((2, bundle.codecs["efit_scalars"].n_tok), 64, dtype=np.int64)
    dec_miss = bundle.decode_to_signals({"efit_scalars": c_miss}, n_frames=2)
    assert "equilibrium-q95" in dec_miss and np.isnan(dec_miss["equilibrium-q95"]).all()

    # Mismatched token width raises ValueError
    with pytest.raises(ValueError):
        bundle.decode_to_signals({"efit_scalars": np.zeros((2, 1), dtype=np.int64)}, n_frames=2)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f04_t2_mismatched_stats_sha256_or_corrupt_codec_rejected(
    tmp_path,
    request: pytest.FixtureRequest,
) -> None:
    """F4-T2-5: Corrupted fixed-codec artifact raises explicitly on load."""
    fc = require_v2_module("fixed_codecs", milestone="M1", request=request)
    bad_dir = tmp_path / "corrupt_fixed"
    bad_dir.mkdir()
    (bad_dir / "fixed_codecs.json").write_text("{bad json", encoding="utf-8")
    (bad_dir / "fixed_codecs.npz").write_bytes(b"corrupt")
    with pytest.raises(Exception):
        fc.FixedCodecBundle.load(bad_dir)
