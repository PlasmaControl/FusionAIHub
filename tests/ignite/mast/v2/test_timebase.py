"""Unit and integration tests for ignite.mast.v2.timebase."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tokamak_foundation_model.ignite.mast import cache, transform
from tokamak_foundation_model.ignite.mast.port import framecache
from tokamak_foundation_model.ignite.mast.v2 import timebase


def test_compute_window_grid_padding_and_live_mask():
    g_short = timebase.compute_window_grid(0.05, 10)
    assert g_short["n_live_frames"] == 10
    assert g_short["padded_frames"] == 24
    assert g_short["live_mask"].shape == (24,)
    assert np.all(g_short["live_mask"][:10] == 1.0)
    assert np.all(g_short["live_mask"][10:] == 0.0)
    assert g_short["live_end_s"] == pytest.approx(9.5 * 0.025)

    g_long = timebase.compute_window_grid(0.05, 30)
    assert g_long["padded_frames"] == 30
    assert g_long["live_mask"].shape == (30,)
    assert np.all(g_long["live_mask"] == 1.0)


def test_sample_frame_index_matches_port_framecache():
    idx_v2 = timebase.sample_frame_index(200, -0.05, 0.00025, 0.0)
    idx_v1 = framecache.sample_frame_index(
        200, -0.05, 0.00025, 0.0, dt_frame=timebase.DT_FRAME_S
    )
    np.testing.assert_array_equal(idx_v2, idx_v1)

    # NaN timestamps map to -1 without RuntimeWarning
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fi = timebase.map_timestamps_to_frames(
            np.array([0.01, np.nan, 0.03]), window_t0=0.0
        )
    np.testing.assert_array_equal(fi, np.array([0, -1, 1], dtype=np.int64))


def test_plasma_frame_range_25ms_synthetic():
    ip_stats = transform.ChannelStats(
        "none", np.array([1.0]), np.array([0.0]), np.array([1.0])
    )
    # 500 samples @ 0.00025s = 125 ms = 5 frames of 25 ms
    ip = np.zeros((1, 500), dtype=np.float32)
    ip[0, 100:300] = 100_000.0  # frames 1 and 2 active
    cs = cache.CachedSignal(ip, t0=-0.025, dt=0.00025)
    grid, reason = timebase.plasma_frame_range_25ms(
        {timebase.PLASMA_IP_SIGNAL: cs}, ip_stats
    )
    assert reason == "ok"
    assert grid is not None
    assert grid["f_start"] == 1
    assert grid["f_end"] == 2
    assert grid["n_live_frames"] == 2
    assert grid["padded_frames"] == 24
    assert grid["window_t0"] == pytest.approx(0.0)
    assert np.all(grid["live_mask"][:2] == 1.0)
    assert np.all(grid["live_mask"][2:] == 0.0)


def test_load_splits_from_json_and_disjoint_check(tmp_path: Path):
    sp = tmp_path / "splits.json"
    sp.write_text(json.dumps({"train": [1, 2], "val": [3], "test": [4]}))
    loaded = timebase.load_splits(tmp_path)
    assert loaded == {"train": [1, 2], "val": [3], "test": [4]}

    sp.write_text(json.dumps({"train": [1, 2], "val": [2], "test": [4]}))
    with pytest.raises(ValueError, match="overlap"):
        timebase.load_splits(tmp_path)


def test_load_splits_real_fallback_counts():
    if not timebase.DEFAULT_SPLITS_FALLBACK.is_file():
        pytest.skip("MAST splits.json fallback not present on disk")
    splits = timebase.load_splits(timebase.CACHE_V1_DEFAULT)
    assert len(splits["train"]) == 8963
    assert len(splits["val"]) == 1115
    assert len(splits["test"]) == 1110
    assert not (set(splits["test"]) & (set(splits["train"]) | set(splits["val"])))
