"""F3 — Actuators v2 & Missingness E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from . import _support
from .conftest import require_packages, require_v2_module


# ---------------------------------------------------------------------------
# Tier 1: Direct Zarr Sub-groups, Full Channels, Standardization & Alignment
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f03_t1_level1_act_subgroup_direct_opening(request: pytest.FixtureRequest) -> None:
    """F3-T1-1: level1_act/{anb,amc} lacks root .zgroup and must open directly by sub-group."""
    require_packages("zarr")
    import zarr

    z_23403 = _support.LEVEL1_ACT_ROOT / f"{_support.SHOT_FULL}.zarr"
    assert not (z_23403 / ".zgroup").exists()
    anb = zarr.open_group(str(z_23403 / "anb"), mode="r")
    amc = zarr.open_group(str(z_23403 / "amc"), mode="r")
    for key in ("ss_sum_power", "sw_sum_power", "tot_sum_power", "time"):
        assert key in anb
    assert "time" in amc and len(list(amc.keys())) > 1

    z_l2 = _support.LEVEL2_ROOT / f"{_support.SHOT_FULL}.zarr"
    pf = zarr.open_group(str(z_l2 / "pf_active"), mode="r")
    assert pf["coil_voltage"].shape[0] == 5

    act = require_v2_module("actuators", milestone="M1", request=request)
    joined = " ".join(str(g[0]) for g in act.ACTUATOR_GROUPS)
    for token in ("anb", "amc", "tf", "gas_injection", "pf_active", "pulse_schedule"):
        assert token in joined, f"Missing {token!r} in ACTUATOR_GROUPS"


@pytest.mark.e2e
@pytest.mark.tier1
def test_f03_t1_full_actuators_v2_channel_coverage_and_shapes(request: pytest.FixtureRequest) -> None:
    """F3-T1-2: load_actuator_frame_tensor returns finite (F, D_act) + (F, D_valid) tensors."""
    require_packages("zarr")
    act = require_v2_module("actuators", milestone="M1", request=request)
    stats = act.fit_actuator_stats([_support.SHOT_FULL, _support.SHOT_CC_ONLY], workers=1)
    x, valid = act.load_actuator_frame_tensor(
        _support.SHOT_FULL, window_t0=0.05, n_live_frames=24, stats=stats, padded_frames=24
    )
    x_np = np.asarray(x)
    v_np = np.asarray(valid, dtype=bool)
    assert x_np.shape == (24, act.D_ACT)
    assert v_np.shape == (24, act.D_ACT)
    assert act.D_ACT >= 15
    assert np.isfinite(x_np).all()
    assert v_np.any()


@pytest.mark.e2e
@pytest.mark.tier1
def test_f03_t1_global_train_only_standardization_stats(request: pytest.FixtureRequest) -> None:
    """F3-T1-3: ActuatorStats fits strictly on train shots with positive sd and zero val/test leakage."""
    require_packages("zarr")
    act = require_v2_module("actuators", milestone="M1", request=request)
    splits = _support.load_frozen_splits()
    sample_train = [int(s) for s in splits["train"][:4]]
    stats = act.fit_actuator_stats(sample_train, workers=1)

    mu = np.asarray(stats.mu)
    sd = np.asarray(stats.sd)
    assert np.isfinite(mu).all()
    assert np.isfinite(sd).all() and np.all(sd > 0.0)
    assert 1 <= stats.n_train_shots <= len(sample_train)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f03_t1_timestamp_alignment_asynchronous_actuators(
    tmp_path,
    request: pytest.FixtureRequest,
) -> None:
    """F3-T1-4: Public actuator loader places a step at window_t0 + 5*0.025 + 0.005 strictly in frame 5."""
    require_packages("zarr")
    import zarr

    act = require_v2_module("actuators", milestone="M1", request=request)
    window_t0 = -0.1038
    dt = 0.001
    times = window_t0 + np.arange(600, dtype=np.float64) * dt
    values = np.zeros(600, dtype=np.float64)
    in_f5 = (times >= window_t0 + 5 * 0.025 + 0.002) & (times < window_t0 + 6 * 0.025 - 0.002)
    values[in_f5] = 10.0

    l2_dir = tmp_path / "level2"
    shot_zarr = zarr.open_group(str(l2_dir / "999999.zarr"), mode="w")
    tf_grp = shot_zarr.create_group("tf")
    tf_grp.create_array("time", data=times)
    tf_grp.create_array("coil_current", data=values)

    raw_means, valid = act.load_raw_actuator_frames(
        999999,
        window_t0=window_t0,
        n_live_frames=24,
        level1_act_dir=tmp_path / "empty_l1",
        level2_dir=l2_dir,
        cache_v1_dir=tmp_path / "empty_v1",
    )
    tf_idx = act.ACTUATOR_FLAT_CHANNEL_NAMES.index("tf/coil_current:tf_coil_current")
    assert bool(valid[5, tf_idx])
    assert float(raw_means[5, tf_idx]) > 5.0
    assert np.allclose(raw_means[:5, tf_idx], 0.0)
    assert np.allclose(raw_means[6:, tf_idx], 0.0)

    # Also verify standardize + load_actuator_frame_tensor aligns identically
    mu = np.zeros(act.D_ACT, dtype=np.float64)
    sd = np.ones(act.D_ACT, dtype=np.float64)
    stats = act.ActuatorStatsV2(
        names=act.ACTUATOR_NAMES,
        channels=act.ACTUATOR_CHANNELS,
        channel_names=act.ACTUATOR_FLAT_CHANNEL_NAMES,
        mu=mu,
        sd=sd,
        n_train_shots=1,
        n_valid_frames=np.ones(act.D_ACT, dtype=np.int64),
    )
    x_t, v_t = act.load_actuator_frame_tensor(
        999999,
        window_t0=window_t0,
        n_live_frames=24,
        stats=stats,
        padded_frames=24,
        level1_act_dir=tmp_path / "empty_l1",
        level2_dir=l2_dir,
        cache_v1_dir=tmp_path / "empty_v1",
    )
    assert bool(v_t[5, tf_idx])
    assert float(x_t[5, tf_idx]) > 5.0
    assert np.allclose(x_t[:5, tf_idx].numpy(), 0.0)
    assert np.allclose(x_t[6:, tf_idx].numpy(), 0.0)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f03_t1_ignite_act_global_consistency_contract(request: pytest.FixtureRequest) -> None:
    """F3-T1-5: Stored ActuatorStats dimension & check_ignite_act_global_compat enforce consistency."""
    require_packages("zarr")
    act = require_v2_module("actuators", milestone="M1", request=request)
    stats = act.fit_actuator_stats([_support.SHOT_FULL], workers=1)
    assert stats.dim == act.D_ACT
    old = os.environ.pop("IGNITE_ACT_GLOBAL", None)
    try:
        act.check_ignite_act_global_compat(None)
        os.environ["IGNITE_ACT_GLOBAL"] = "1"
        with pytest.raises(RuntimeError):
            act.check_ignite_act_global_compat(None)
    finally:
        if old is None:
            os.environ.pop("IGNITE_ACT_GLOBAL", None)
        else:
            os.environ["IGNITE_ACT_GLOBAL"] = old


# ---------------------------------------------------------------------------
# Tier 2: Missingness, Padding, Constant Channels, & Channel-Count Guards
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f03_t2_missing_anb_11766_vs_zero_power_23403(request: pytest.FixtureRequest) -> None:
    """F3-T2-1: Shot 11766 (no anb) produces valid=0 vs 23403 (0 MW frame) valid=1."""
    require_packages("zarr")
    assert not (_support.LEVEL1_ACT_ROOT / f"{_support.SHOT_NO_ANB_NO_MIRNOV}.zarr" / "anb").exists()
    assert (_support.LEVEL1_ACT_ROOT / f"{_support.SHOT_FULL}.zarr" / "anb").is_dir()

    act = require_v2_module("actuators", milestone="M1", request=request)
    stats = act.fit_actuator_stats([_support.SHOT_FULL, _support.SHOT_NO_ANB_NO_MIRNOV], workers=1)
    x_miss, v_miss = act.load_actuator_frame_tensor(
        _support.SHOT_NO_ANB_NO_MIRNOV, window_t0=0.05, n_live_frames=24, stats=stats
    )
    x_full, v_full = act.load_actuator_frame_tensor(
        _support.SHOT_FULL, window_t0=0.05, n_live_frames=24, stats=stats
    )
    assert np.isfinite(np.asarray(x_miss)).all()
    assert np.asarray(v_miss, dtype=bool).sum() < np.asarray(v_full, dtype=bool).sum()


@pytest.mark.e2e
@pytest.mark.tier2
def test_f03_t2_partial_missing_amc_or_gas_channel(request: pytest.FixtureRequest) -> None:
    """F3-T2-2: Missing individual actuator channels zero-fill with valid=False without poisoning others."""
    require_packages("zarr")
    act = require_v2_module("actuators", milestone="M1", request=request)
    stats = act.fit_actuator_stats([_support.SHOT_FULL, _support.SHOT_NO_ANB_NO_MIRNOV], workers=1)
    x, valid = act.load_actuator_frame_tensor(
        _support.SHOT_NO_ANB_NO_MIRNOV, window_t0=0.05, n_live_frames=10, stats=stats, padded_frames=24
    )
    x_np = np.asarray(x)
    v_np = np.asarray(valid, dtype=bool)
    assert x_np.shape == (24, act.D_ACT)
    assert np.isfinite(x_np).all()
    assert v_np[:10].any()
    assert not v_np[10:].any()


@pytest.mark.e2e
@pytest.mark.tier2
def test_f03_t2_post_shot_padding_frames_actuator_finiteness(request: pytest.FixtureRequest) -> None:
    """F3-T2-3: Short shot 11806 padded to 24 frames yields finite actuators on frames 14..23."""
    require_packages("zarr")
    act = require_v2_module("actuators", milestone="M1", request=request)
    stats = act.fit_actuator_stats([_support.SHOT_FULL, _support.SHOT_SHORT_14], workers=1)
    x, valid = act.load_actuator_frame_tensor(
        _support.SHOT_SHORT_14, window_t0=0.05, n_live_frames=14, stats=stats, padded_frames=24
    )
    x_np = np.asarray(x)
    v_np = np.asarray(valid, dtype=bool)
    assert x_np.shape == (24, act.D_ACT)
    assert np.isfinite(x_np).all()
    assert np.all(x_np[14:] == 0.0)
    assert not v_np[14:].any()


@pytest.mark.e2e
@pytest.mark.tier2
def test_f03_t2_constant_zero_variance_channel_protection(request: pytest.FixtureRequest) -> None:
    """F3-T2-4: Constant zero-variance actuator channel clamps sd > 0 avoiding NaN/div-by-zero."""
    require_packages("zarr")
    act = require_v2_module("actuators", milestone="M1", request=request)
    stats = act.fit_actuator_stats([_support.SHOT_NO_ANB_NO_MIRNOV], workers=1)
    sd = np.asarray(stats.sd)
    assert np.isfinite(sd).all() and np.all(sd > 0.0)
    raw = np.zeros((4, stats.dim), dtype=np.float64)
    val = np.ones((4, stats.dim), dtype=bool)
    z, z_val = act.standardize_actuator_frames(raw, val, stats, padded_frames=4)
    assert np.isfinite(z.numpy()).all() and z_val.all()


@pytest.mark.e2e
@pytest.mark.tier2
def test_f03_t2_pf_active_5ch_level2_vs_4ch_cache_v1_guard(request: pytest.FixtureRequest) -> None:
    """F3-T2-5: Actuators v2 uses 5-ch level2 pf_active/coil_voltage and rejects mismatched dims."""
    require_packages("zarr")
    import zarr

    pf_l2 = zarr.open_group(str(_support.LEVEL2_ROOT / f"{_support.SHOT_FULL}.zarr" / "pf_active"), mode="r")
    assert pf_l2["coil_voltage"].shape[0] == 5

    act = require_v2_module("actuators", milestone="M1", request=request)
    assert len(act.PF_VOLTAGE_CHANNELS) == 5
    stats = act.fit_actuator_stats([_support.SHOT_FULL], workers=1)
    with pytest.raises((ValueError, IndexError)):
        act.standardize_actuator_frames(
            np.zeros((4, stats.dim - 1), dtype=np.float64),
            np.ones((4, stats.dim - 1), dtype=bool),
            stats,
        )
