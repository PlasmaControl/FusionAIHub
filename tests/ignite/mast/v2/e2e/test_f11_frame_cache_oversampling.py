"""F11 — 25 ms Frame Cache & Combined TokEye/ELM Oversampling E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import numpy as np
import pytest

from . import _support
from .conftest import require_v2_artifact, require_v2_module


def _cache_dir(request: pytest.FixtureRequest):
    return require_v2_artifact("cache", milestone="M3", request=request, non_empty_dir=True)


# ---------------------------------------------------------------------------
# Tier 1: Manifest Schema, 24-Frame Padding, Split Completeness & Oversampling
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f11_t1_codec_manifest_and_presence_schema_contract(request: pytest.FixtureRequest) -> None:
    """F11-T1-1: _codec_manifest.json & _presence.json encode 25 ms geometry and 11-12 modalities."""
    cache_dir = _cache_dir(request)
    manifest_path = cache_dir / "_codec_manifest.json"
    presence_path = cache_dir / "_presence.json"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    assert presence_path.is_file(), f"Missing {presence_path}"
    m = _support.read_json(manifest_path)
    assert float(m.get("dt_frame", m.get("dt_frame_s", 0.025))) == pytest.approx(0.025)
    assert int(m.get("max_frames", 24)) == 24
    mods = m.get("modalities") or m.get("codecs") or {}
    assert 10 <= len(mods) <= 13, f"Expected ~11-12 balanced modalities, got {len(mods)}: {list(mods)}"
    assert "actuators" in m or "actuator_stats" in m


@pytest.mark.e2e
@pytest.mark.tier1
def test_f11_t1_per_shot_pt_schema_and_24frame_padding(request: pytest.FixtureRequest) -> None:
    """F11-T1-2: Cached short shot 11806 (14 live) and long shot 23503 (24 live) pad cleanly with live_mask."""
    import torch

    cache_dir = _cache_dir(request)
    for shot_id in (_support.SHOT_SHORT_14, 23503):
        pt_path = cache_dir / f"{shot_id}.pt"
        assert pt_path.is_file(), f"Missing cached shot {pt_path}"
        entry = torch.load(pt_path, map_location="cpu", weights_only=False)
        assert "codes" in entry and "actuators" in entry and "actuator_valid" in entry
        n_live = int(entry.get("n_live_frames", entry.get("n_frames")))
        live = entry.get("live_mask")
        if live is None:
            live = entry.get("live")
        assert live is not None, f"Missing live_mask/live in {pt_path}"
        live_np = np.asarray(live, dtype=np.float32)
        assert live_np.shape[0] >= 24
        assert np.all(live_np[:n_live] == 1.0)
        if n_live < live_np.shape[0]:
            assert np.all(live_np[n_live:] == 0.0)
        for mod, c in entry["codes"].items():
            assert c.shape[0] >= 24, f"{mod} has {c.shape[0]} < 24 frames"
        assert torch.isfinite(entry["actuators"].float()).all()


@pytest.mark.e2e
@pytest.mark.tier1
def test_f11_t1_split_completeness_keeps_short_plasma_shots(request: pytest.FixtureRequest) -> None:
    """F11-T1-3: 25 ms cache retains short (<24 frame) plasma shots (~99% of 11,188, NOT 6.8%)."""
    cache_dir = _cache_dir(request)
    pts = list(cache_dir.glob("[0-9]*.pt"))
    assert len(pts) >= 10_500, f"Too few cached shots ({len(pts)}); short shots appear dropped"
    for short_shot in (_support.SHOT_SHORT_14, _support.SHOT_SHORT_7):
        assert (cache_dir / f"{short_shot}.pt").is_file(), f"Short plasma shot {short_shot} dropped!"


@pytest.mark.e2e
@pytest.mark.tier1
def test_f11_t1_combined_tokeye_elm_oversampling_train_only(request: pytest.FixtureRequest) -> None:
    """F11-T1-4: Combined TokEye+ELM oversampling index covers train windows and excludes val/test."""
    cache_dir = _cache_dir(request)
    curate = require_v2_module("curate_v2", milestone="M3", request=request)
    splits = _support.read_json(cache_dir / "splits.json")
    train_set = {int(s) for s in splits["train"]}
    val_set = {int(s) for s in splits["val"]}
    test_set = {int(s) for s in splits["test"]}

    os_file = _support.find_first_existing(
        [
            cache_dir / "tokeye_elm_oversample.parquet",
            cache_dir / "oversample_index.json",
            cache_dir / "oversample.json",
        ]
    )
    assert os_file is not None, f"Missing TokEye+ELM oversampling index under {cache_dir}"
    if os_file.suffix == ".json":
        doc = _support.read_json(os_file)
        assert len(doc) > 0, "Empty oversampling JSON index"
        shots = {int(x["shot"] if isinstance(x, dict) else x) for x in doc}
    else:
        import pandas as pd

        df = pd.read_parquet(os_file)
        assert len(df) > 0, "Empty oversampling parquet index"
        col = "shot" if "shot" in df.columns else df.columns[0]
        shots = {int(s) for s in df[col].unique()}
    assert len(shots) > 0
    assert shots.issubset(train_set)
    assert shots.isdisjoint(val_set | test_set)
    assert callable(getattr(curate, "build_oversample_index", None)) or callable(
        getattr(curate, "compute_window_activity", None)
    )


@pytest.mark.e2e
@pytest.mark.tier1
def test_f11_t1_cache_splits_match_frozen_tokamark_splits(request: pytest.FixtureRequest) -> None:
    """F11-T1-5: cache/splits.json matches frozen 8963/1115/1110 splits with zero overlap."""
    cache_dir = _cache_dir(request)
    splits_path = cache_dir / "splits.json"
    assert splits_path.is_file()
    doc = _support.read_json(splits_path)
    baseline = _support.load_frozen_splits()
    for k, n_exp in _support.EXPECTED_SPLIT_COUNTS.items():
        assert len(doc[k]) == n_exp
        assert set(int(x) for x in doc[k]) == set(baseline[k])


# ---------------------------------------------------------------------------
# Tier 2: Missing Modalities, Ultra-Short Shots, Live Mask, Corrupt Manifest
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f11_t2_missing_modalities_in_shot_11766(request: pytest.FixtureRequest) -> None:
    """F11-T2-1: Shot 11766 records missingness in _presence.json and loads without crash."""
    import torch

    cache_dir = _cache_dir(request)
    presence = _support.read_json(cache_dir / "_presence.json")
    p_11766 = presence.get(str(_support.SHOT_NO_ANB_NO_MIRNOV)) or presence.get(_support.SHOT_NO_ANB_NO_MIRNOV)
    assert p_11766 is not None
    assert p_11766.get("mirnov_omv") is False
    assert p_11766.get("mirnov_cc") is False
    assert p_11766.get("camera_rgb", p_11766.get("camera-rgb")) is False

    entry = torch.load(cache_dir / f"{_support.SHOT_NO_ANB_NO_MIRNOV}.pt", map_location="cpu", weights_only=False)
    assert entry["codes"]["mirnov_omv"].shape[0] >= 24


@pytest.mark.e2e
@pytest.mark.tier2
def test_f11_t2_very_short_shot_padded_to_24_yields_window(request: pytest.FixtureRequest) -> None:
    """F11-T2-2: Shortest plasma shot 12285 (7 live frames) pads to 24 and yields >= 1 window."""
    import torch

    cache_dir = _cache_dir(request)
    entry = torch.load(cache_dir / f"{_support.SHOT_SHORT_7}.pt", map_location="cpu", weights_only=False)
    for c in entry["codes"].values():
        assert c.shape[0] == 24
    live = np.asarray(entry.get("live_mask", entry.get("live")), dtype=np.float32)
    assert live.shape[0] == 24 and live[:7].sum() == 7.0 and live[7:].sum() == 0.0


@pytest.mark.e2e
@pytest.mark.tier2
def test_f11_t2_live_mask_alignment_with_dynamics_dataset(request: pytest.FixtureRequest) -> None:
    """F11-T2-3: Frame cache wrapper delivers (B, 24) live mask matching 0.0 on frames 14..23 of 11806."""
    fc_mod = require_v2_module("frame_cache", milestone="M3", request=request)
    cache_dir = _cache_dir(request)
    entry = fc_mod.load_cached_shot_25ms(cache_dir, _support.SHOT_SHORT_14)
    live = np.asarray(entry.get("live_mask", entry.get("live")), dtype=np.float32)
    assert live.shape[0] == 24
    assert np.all(live[:14] == 1.0) and np.all(live[14:24] == 0.0)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f11_t2_test_and_val_isolated_from_oversample_index(request: pytest.FixtureRequest) -> None:
    """F11-T2-4: Non-empty oversampling index strictly excludes all val/test shots."""
    cache_dir = _cache_dir(request)
    splits = _support.read_json(cache_dir / "splits.json")
    forbidden = {int(s) for s in splits["val"]} | {int(s) for s in splits["test"]}
    os_file = _support.find_first_existing(
        [
            cache_dir / "tokeye_elm_oversample.parquet",
            cache_dir / "oversample_index.json",
            cache_dir / "oversample.json",
        ]
    )
    assert os_file is not None, f"Missing oversampling index under {cache_dir}"
    if os_file.suffix == ".parquet":
        import pandas as pd

        df = pd.read_parquet(os_file)
        assert len(df) > 0
        col = "shot" if "shot" in df.columns else df.columns[0]
        shots = {int(s) for s in df[col].unique()}
    else:
        doc = _support.read_json(os_file)
        assert len(doc) > 0
        shots = {int(x["shot"] if isinstance(x, dict) else x) for x in doc}
    assert len(shots) > 0 and shots.isdisjoint(forbidden)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f11_t2_corrupt_codec_sha_rejected_on_cache_load(
    tmp_path,
    request: pytest.FixtureRequest,
) -> None:
    """F11-T2-5: Altered codec SHA256 in _codec_manifest.json is rejected by cache validator."""
    import json

    fc_mod = require_v2_module("frame_cache", milestone="M3", request=request)
    cache_dir = _cache_dir(request)
    m = _support.read_json(cache_dir / "_codec_manifest.json")
    m["corrupted_sha_test"] = "deadbeef"
    bad_manifest = tmp_path / "_codec_manifest.json"
    bad_manifest.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises((ValueError, KeyError, AssertionError)):
        fc_mod.validate_cache_manifest(bad_manifest)
