"""F2 — 25 ms Signal Geometry & Frozen Splits E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import numpy as np
import pytest

from . import _support
from .conftest import require_packages, require_v2_module


# ---------------------------------------------------------------------------
# Tier 1: Core Geometry & Split Contracts
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f02_t1_frozen_split_counts_and_disjointness(request: pytest.FixtureRequest) -> None:
    """F2-T1-1: Frozen splits have exact 8963/1115/1110 disjoint counts matching TokaMark."""
    require_packages("tokamark")
    from tokamak_foundation_model.ignite.mast import tasks

    baseline_splits = _support.load_frozen_splits()
    for key, expected_n in _support.EXPECTED_SPLIT_COUNTS.items():
        tm_split = tasks.split_shots(key)
        assert len(baseline_splits[key]) == expected_n
        assert set(baseline_splits[key]) == set(int(s) for s in tm_split)

    all_shots = [s for k in ("train", "val", "test") for s in baseline_splits[k]]
    assert len(all_shots) == 11_188
    assert len(set(all_shots)) == 11_188

    # Check cache/v1 manifests & shots directory
    assert (_support.CACHE_V1_ROOT / "shots").is_dir()
    assert _support.sha256_file(_support.CACHE_V1_ROOT / "manifest.json") == _support.CACHE_V1_MANIFEST_SHA256
    assert _support.sha256_file(_support.CACHE_V1_ROOT / "stats.npz") == _support.CACHE_V1_STATS_SHA256

    tb = require_v2_module("timebase", milestone="M1", request=request)
    v2_splits = tb.load_splits(_support.CACHE_V1_ROOT)
    for key in ("train", "val", "test"):
        assert set(int(x) for x in v2_splits[key]) == set(baseline_splits[key])


@pytest.mark.e2e
@pytest.mark.tier1
def test_f02_t1_mirnov_500khz_25ms_stft_geometry(request: pytest.FixtureRequest) -> None:
    """F2-T1-2: 500 kHz raw Mirnov (12500 samp) STFT n_fft=512, hop=128 yields (3, 256, 96)."""
    require_packages("zarr")
    import zarr

    # Day-0 raw Mirnov probe verification on shot 23403
    z_path = _support.TOKAMARK_V1_ROOT / f"{_support.SHOT_FULL}.zarr"
    assert z_path.is_dir()
    grp = zarr.open_group(str(z_path), mode="r")
    omv = np.asarray(grp["magnetics"]["b_field_pol_probe_omv_voltage"][:], dtype=np.float32)
    cc = np.asarray(grp["magnetics"]["b_field_tor_probe_cc_field"][:], dtype=np.float32)
    assert omv.shape[0] == 3 and cc.shape[0] == 3
    assert omv.shape[1] >= 12_500 and cc.shape[1] >= 12_500

    mirnov_data = require_v2_module("mirnov_data", milestone="M1", request=request)
    tb = require_v2_module("timebase", milestone="M1", request=request)
    assert pytest.approx(tb.DT_FRAME_S, abs=1e-9) == 0.025

    cfg = mirnov_data.default_mirnov_spectro_config("mirnov_omv")
    mid = omv.shape[1] // 2
    raw_win = omv[:, mid : mid + 12_500]
    raw_clean = np.where(np.isfinite(raw_win), raw_win, 0.0).astype(np.float32)
    spec, fmask = mirnov_data.mirnov_stft_25ms(raw_clean, None, cfg)
    assert tuple(spec.shape) == (3, 256, 96)
    assert tuple(fmask.shape) == (3, 96)
    assert np.isfinite(spec.numpy()).all()


@pytest.mark.e2e
@pytest.mark.tier1
def test_f02_t1_50khz_dalpha_and_sxr_25ms_geometry(request: pytest.FixtureRequest) -> None:
    """F2-T1-3: 50 kHz D-alpha (3 ch) and SXR (18 ch each) yield 1250 samples per 25 ms frame."""
    require_packages("h5py")
    import h5py

    h5_path = _support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_FULL}.h5"
    assert h5_path.is_file()
    with h5py.File(h5_path, "r") as f:
        for key, n_ch in (
            ("spectrometer_visible-filter_spectrometer_dalpha_voltage", 3),
            ("soft_x_rays-horizontal_cam_upper", 18),
            ("soft_x_rays-horizontal_cam_lower", 18),
        ):
            assert key in f
            assert f[key].shape[0] == n_ch
            assert pytest.approx(float(f[key].attrs["dt"]), rel=1e-6) == 2e-5

    fastts_data = require_v2_module("fastts_data", milestone="M1", request=request)
    tb = require_v2_module("timebase", milestone="M1", request=request)
    assert round(tb.DT_FRAME_S / 2e-5) == 1250
    loaded = fastts_data.load_fastts_shot(
        _support.SHOT_FULL,
        "dalpha",
        cache_v1_root=_support.CACHE_V1_ROOT,
        physical=True,
    )
    assert loaded is not None
    vals, sig_t0, sig_dt = loaded
    frames, vmask = fastts_data.extract_fastts_frames(vals, sig_t0, sig_dt, window_t0=0.05, n_frames=8)
    assert frames.shape == (8, 3, 1250)
    assert vmask.shape == (8, 3, 1250) and vmask.any()


@pytest.mark.e2e
@pytest.mark.tier1
def test_f02_t1_200hz_efit_thomson_and_window_grid(request: pytest.FixtureRequest) -> None:
    """F2-T1-4: 200 Hz EFIT & Thomson have 5 samples/25 ms; window grid is 24 = 4 + 20."""
    require_packages("h5py")
    import h5py

    h5_path = _support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_FULL}.h5"
    with h5py.File(h5_path, "r") as f:
        assert f["equilibrium-psi"].shape[:2] == (65, 65)
        assert f["thomson_scattering-t_e"].shape[0] == 120
        assert pytest.approx(float(f["equilibrium-psi"].attrs["dt"]), rel=1e-6) == 0.005

    tb = require_v2_module("timebase", milestone="M1", request=request)
    assert tb.DT_FRAME_S == pytest.approx(0.025)
    assert tb.MAX_FRAMES == 24
    assert tb.K0_SEED == 4
    assert tb.N_PREDICT == 20

    grid = tb.compute_window_grid(t0=0.05, n_live_frames=16)
    assert grid["n_live_frames"] == 16
    assert grid["padded_frames"] >= 24
    live = np.asarray(grid["live_mask"], dtype=np.float32)
    assert live.shape[0] == grid["padded_frames"]
    assert np.all(live[:16] == 1.0)
    assert np.all(live[16:] == 0.0)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f02_t1_timestamp_to_frame_alignment_across_t0(request: pytest.FixtureRequest) -> None:
    """F2-T1-5: Heterogeneous t0 timestamps map identically to 25 ms frame indices."""
    tb = require_v2_module("timebase", milestone="M1", request=request)
    window_t0 = -0.1038
    ts = np.array([window_t0 + 0.001, window_t0 + 0.0249, window_t0 + 0.0251, window_t0 + 0.1255])
    idx = tb.map_timestamps_to_frames(ts, window_t0)
    np.testing.assert_array_equal(idx, np.array([0, 0, 1, 5], dtype=np.int64))


# ---------------------------------------------------------------------------
# Tier 2: Boundary, Short/Long Shots, No-Plasma, & NaN/Missing Probe Safety
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f02_t2_short_shot_padding_and_live_mask(request: pytest.FixtureRequest) -> None:
    """F2-T2-1: Short plasma shots (<24 frames, e.g. 11806, 12285) pad to 24 with live=0 tail."""
    tb = require_v2_module("timebase", milestone="M1", request=request)
    for n_live in (7, 14):
        grid = tb.compute_window_grid(t0=0.0, n_live_frames=n_live)
        assert grid["n_live_frames"] == n_live
        assert grid["padded_frames"] == 24
        live = np.asarray(grid["live_mask"], dtype=np.float32)
        assert live.shape == (24,)
        assert np.all(live[:n_live] == 1.0)
        assert np.all(live[n_live:] == 0.0)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f02_t2_long_shot_windowing(request: pytest.FixtureRequest) -> None:
    """F2-T2-2: Long shots (>24 frames, e.g. 25 or 26 frames) keep all live frames valid."""
    tb = require_v2_module("timebase", milestone="M1", request=request)
    for n_live in (25, 26):
        grid = tb.compute_window_grid(t0=0.0, n_live_frames=n_live)
        assert grid["n_live_frames"] == n_live
        assert grid["padded_frames"] >= n_live
        live = np.asarray(grid["live_mask"], dtype=np.float32)
        assert np.all(live[:n_live] == 1.0)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f02_t2_no_plasma_shot_handled_gracefully(request: pytest.FixtureRequest) -> None:
    """F2-T2-3: No-plasma shot (13209) is excluded with explicit reason, never crashes."""
    require_packages("h5py")
    import h5py

    h5_13209 = _support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_NO_PLASMA}.h5"
    assert h5_13209.is_file()
    with h5py.File(h5_13209, "r") as f:
        has_ip = "summary-ip" in f and float(np.nanmax(np.abs(f["summary-ip"][:]))) >= 50_000.0
        assert not has_ip

    tb = require_v2_module("timebase", milestone="M1", request=request)
    from tokamak_foundation_model.ignite.mast import cache, transform

    ip_stats = transform.load_stats(_support.CACHE_V1_ROOT / "stats.npz")["summary-ip"]
    sd = cache.read_shot(h5_13209, ["summary-ip"])
    grid, reason = tb.plasma_frame_range_25ms(sd, ip_stats)
    assert grid is None and reason in ("no_summary_ip", "no_plasma_above_ip_threshold")


@pytest.mark.e2e
@pytest.mark.tier2
def test_f02_t2_partial_nan_mirnov_raw_stft_safety(request: pytest.FixtureRequest) -> None:
    """F2-T2-4: Partial-NaN raw Mirnov waveforms (boundary NaNs as in 23403) produce finite STFT."""
    mirnov_data = require_v2_module("mirnov_data", milestone="M1", request=request)
    cfg = mirnov_data.default_mirnov_spectro_config("mirnov_omv")
    rng = np.random.default_rng(0)
    raw = rng.normal(0.0, 1e-6, size=(3, 12_500)).astype(np.float32)
    raw[:, :500] = np.nan
    raw[:, -300:] = np.nan
    time_mirnov = np.arange(12_500, dtype=np.float64) * 2e-6
    seg, nan_mask = mirnov_data.slice_mirnov_frame(raw, time_mirnov, t0=0.0)
    spec, fmask = mirnov_data.mirnov_stft_25ms(seg, nan_mask, cfg)
    assert tuple(spec.shape) == (3, 256, 96)
    assert tuple(fmask.shape) == (3, 96)
    assert np.isfinite(spec.numpy()).all(), "Partial-NaN raw waveform leaked NaN/Inf into STFT output"


@pytest.mark.e2e
@pytest.mark.tier2
def test_f02_t2_missing_mirnov_probe_shot_handling(request: pytest.FixtureRequest) -> None:
    """F2-T2-5: Missing Mirnov probe (11789 no OMV, 11766 no OMV/CC) reports absent cleanly."""
    require_packages("zarr")
    import zarr

    grp_11789 = zarr.open_group(str(_support.TOKAMARK_V1_ROOT / f"{_support.SHOT_CC_ONLY}.zarr"), mode="r")
    mag_11789 = set(grp_11789["magnetics"].keys()) if "magnetics" in grp_11789 else set()
    assert "b_field_tor_probe_cc_field" in mag_11789
    assert "b_field_pol_probe_omv_voltage" not in mag_11789

    grp_11766 = zarr.open_group(str(_support.TOKAMARK_V1_ROOT / f"{_support.SHOT_NO_ANB_NO_MIRNOV}.zarr"), mode="r")
    mag_11766 = set(grp_11766["magnetics"].keys()) if "magnetics" in grp_11766 else set()
    assert "b_field_tor_probe_cc_field" not in mag_11766
    assert "b_field_pol_probe_omv_voltage" not in mag_11766

    mirnov_data = require_v2_module("mirnov_data", milestone="M1", request=request)
    assert mirnov_data.load_raw_mirnov_zarr(_support.SHOT_NO_ANB_NO_MIRNOV, "mirnov_omv") is None
    assert mirnov_data.load_raw_mirnov_zarr(_support.SHOT_CC_ONLY, "mirnov_omv") is None
    assert mirnov_data.load_raw_mirnov_zarr(_support.SHOT_CC_ONLY, "mirnov_cc") is not None
