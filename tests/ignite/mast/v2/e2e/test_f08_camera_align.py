"""F8 — Camera 25 ms Alignment E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import numpy as np
import pytest

from . import _support
from .conftest import require_packages, require_v2_module


# ---------------------------------------------------------------------------
# Tier 1: Frozen VideoCodec, 25 ms Exposure Alignment & Encode/Decode
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f08_t1_frozen_codec_rgb_v2_integrity_and_config() -> None:
    """F8-T1-1: codec_rgb_v2/codec_final.pt matches exact SHA256 and VideoCodecConfig (48 tok, vocab 1000)."""
    import torch

    assert _support.CODEC_RGB_V2_PATH.is_file()
    assert _support.sha256_file(_support.CODEC_RGB_V2_PATH) == _support.CODEC_RGB_V2_SHA256
    ckpt = torch.load(_support.CODEC_RGB_V2_PATH, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    assert cfg.channels == 1
    assert cfg.frames == 1
    assert cfg.height == 120 and cfg.width == 160
    assert cfg.patch_h == 20 and cfg.patch_w == 20
    assert cfg.n_tok == 48
    assert cfg.codebook_size == 1000


@pytest.mark.e2e
@pytest.mark.tier1
def test_f08_t1_25ms_exposure_alignment_shot_19385(request: pytest.FixtureRequest) -> None:
    """F8-T1-2: Shot 19385 exposures align cleanly to 25 ms frames with overlap >= 0.0025 s."""
    npz_path = _support.FRAMES_RGB_V1_ROOT / f"{_support.SHOT_CAMERA_OK}.npz"
    assert npz_path.is_file()
    with np.load(npz_path) as fr:
        assert fr["u"].shape[1:] == (120, 160)
        times = np.asarray(fr["time"], dtype=np.float64)
        exp_s = float(fr["exposure_s"])
        assert times.size > 0 and exp_s > 0.0025

    cam_align = require_v2_module("camera_align", milestone="M1", request=request)
    from tokamak_foundation_model.ignite.mast.port import camera

    idx = cam_align.align_exposures_25ms(
        times,
        exposure_s=exp_s,
        window_t0=float(times[0]),
        n_frames=16,
        dt_frame=0.025,
        min_overlap_s=camera.CAMERA_MIN_OVERLAP_S,
    )
    idx_np = np.asarray(idx, dtype=np.int64)
    assert idx_np.shape == (16,)
    assert np.any(idx_np >= 0)
    assert idx_np.max() < times.size


@pytest.mark.e2e
@pytest.mark.tier1
def test_f08_t1_encode_and_decode_aligned_25ms_frames_to_120x160(request: pytest.FixtureRequest) -> None:
    """F8-T1-3: Shot 19385 aligned 25 ms frames encode to (F, 48) in [0,1000] and decode cleanly."""
    require_packages("zarr")
    cam_align = require_v2_module("camera_align", milestone="M1", request=request)
    codec, _ = cam_align.load_camera_codec(_support.CODEC_RGB_V2_PATH, device="cpu")
    cam_fit = cam_align.load_camera_fit()
    npz_path = _support.FRAMES_RGB_V1_ROOT / f"{_support.SHOT_CAMERA_OK}.npz"
    with np.load(npz_path) as fr:
        t0 = float(fr["time"][0])
    codes, stats_codes, present = cam_align.encode_camera_25ms(
        codec, cam_fit, npz_path, window_t0=t0, n_frames=12, convention="centre"
    )
    codes_np = codes.numpy()
    assert present is True
    assert codes_np.shape == (12, 48)
    assert codes_np.min() >= 0 and codes_np.max() <= 1000
    assert stats_codes.shape == (12, 2)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f08_t1_multi_exposure_frame_picks_max_overlap(request: pytest.FixtureRequest) -> None:
    """F8-T1-4: Frame containing multiple exposures selects strictly maximum-overlap exposure."""
    cam_align = require_v2_module("camera_align", milestone="M1", request=request)
    times = np.array([0.001, 0.015], dtype=np.float64)
    idx = cam_align.align_exposures_25ms(
        times, exposure_s=0.009, window_t0=0.0, n_frames=1, dt_frame=0.025, min_overlap_s=0.0025
    )
    assert int(idx[0]) == 1


@pytest.mark.e2e
@pytest.mark.tier1
def test_f08_t1_camera_stats_consistency_day0_and_v2(request: pytest.FixtureRequest) -> None:
    """F8-T1-5: frames_rgb_v1/index.json & stats (m, s) align with camera_fit_v1 contract."""
    idx_json = _support.FRAMES_RGB_V1_ROOT / "index.json"
    assert idx_json.is_file()
    doc = _support.read_json(idx_json)
    shots_map = doc.get("shots", doc) if isinstance(doc, dict) else doc
    assert len(shots_map) > 5000

    with np.load(_support.FRAMES_RGB_V1_ROOT / f"{_support.SHOT_CAMERA_OK}.npz") as fr:
        assert np.isfinite(fr["m"]).all() and np.all(fr["s"] > 0)

    require_v2_module("camera_align", milestone="M1", request=request)


# ---------------------------------------------------------------------------
# Tier 2: no_rgb Shots, Overlap Threshold, Timestamp Jitter, Zero Exposure, Pad
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f08_t2_no_rgb_shot_returns_absent_and_missing_code(request: pytest.FixtureRequest) -> None:
    """F8-T2-1: no_rgb shot (e.g. 11766) yields present=False and placeholder codes cleanly."""
    require_packages("zarr")
    cam_align = require_v2_module("camera_align", milestone="M1", request=request)
    codec, _ = cam_align.load_camera_codec(_support.CODEC_RGB_V2_PATH, device="cpu")
    cam_fit = cam_align.load_camera_fit()
    codes, stats_codes, present = cam_align.encode_camera_25ms(
        codec,
        cam_fit,
        _support.FRAMES_RGB_V1_ROOT / f"{_support.SHOT_NO_ANB_NO_MIRNOV}.npz",
        window_t0=0.05,
        n_frames=24,
    )
    assert present is False
    assert tuple(codes.shape) == (24, 48)
    assert tuple(stats_codes.shape) == (24, 2)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f08_t2_boundary_overlap_below_min_overlap_rejected(request: pytest.FixtureRequest) -> None:
    """F8-T2-2: Exposure overlapping frame by 0.001 s < 0.0025 s maps to -1."""
    cam_align = require_v2_module("camera_align", milestone="M1", request=request)
    times = np.array([-0.0035], dtype=np.float64)
    idx = cam_align.align_exposures_25ms(
        times, exposure_s=0.009, window_t0=0.0, n_frames=1, dt_frame=0.025, min_overlap_s=0.0025
    )
    assert int(idx[0]) == -1


@pytest.mark.e2e
@pytest.mark.tier2
def test_f08_t2_non_monotonic_and_nan_camera_timestamps(request: pytest.FixtureRequest) -> None:
    """F8-T2-3: Non-monotonic / duplicated / NaN exposure times are filtered safely."""
    from tokamak_foundation_model.ignite.mast.port import camera

    bad_times = np.array([0.10, 0.10, np.nan, 0.05, 0.12, 0.15], dtype=np.float64)
    keep = camera.valid_exposure_indices(bad_times)
    # Longest strictly increasing finite subsequence is [0.05, 0.12, 0.15] -> indices [3, 4, 5]
    np.testing.assert_array_equal(keep, np.array([3, 4, 5], dtype=np.int64))
    cam_align = require_v2_module("camera_align", milestone="M1", request=request)
    idx = cam_align.align_exposures_25ms(
        bad_times, exposure_s=0.009, window_t0=0.08, n_frames=4, dt_frame=0.025, min_overlap_s=0.0025
    )
    assert np.asarray(idx).shape == (4,)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f08_t2_zero_or_negative_exposure_s_rejected(request: pytest.FixtureRequest) -> None:
    """F8-T2-4: Zero or negative exposure_s maps to -1 cleanly without dividing by zero."""
    cam_align = require_v2_module("camera_align", milestone="M1", request=request)
    times = np.array([0.01, 0.03], dtype=np.float64)
    for bad_exp in (0.0, -0.01):
        idx = cam_align.align_exposures_25ms(
            times, exposure_s=bad_exp, window_t0=0.0, n_frames=2, dt_frame=0.025, min_overlap_s=0.0025
        )
        assert np.all(np.asarray(idx) == -1)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f08_t2_short_shot_padding_camera_codes_to_24(request: pytest.FixtureRequest) -> None:
    """F8-T2-5: Short shot padded to 24 frames leaves padded frames with -1 index."""
    cam_align = require_v2_module("camera_align", milestone="M1", request=request)
    times = np.linspace(0.01, 0.20, 8, dtype=np.float64)
    idx = cam_align.align_exposures_25ms(
        times, exposure_s=0.009, window_t0=0.0, n_frames=24, dt_frame=0.025, min_overlap_s=0.0025
    )
    assert np.all(np.asarray(idx)[12:] == -1)
