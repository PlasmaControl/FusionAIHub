"""Comprehensive CPU-only unit tests for FAIR-MAST v4 data, actuators, codecs, <EOS> labels, and cache."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import zarr

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning
    )
    from tokamak_foundation_model.ignite.fastts_codec import FastTSCodec
from tokamak_foundation_model.ignite.mast.v3 import actuators as actuators_v3
from tokamak_foundation_model.ignite.mast.v3 import timebase as timebase_v3
from tokamak_foundation_model.ignite.mast.v4 import (
    actuators_v4,
    codecs_v4,
    frame_cache_v4,
    timebase_v4,
)


# ---------------------------------------------------------------------------
# Helpers to build synthetic FAIR-MAST L1 / L1_act / L2 / TokaMark Zarr stores
# ---------------------------------------------------------------------------


def _make_synthetic_shot(
    root: Path,
    shot_id: int,
    *,
    t0: float = 0.0,
    n_frames_5ms: int = 90,
    seed: int = 0,
) -> dict[str, Path]:
    rng = np.random.default_rng(seed + shot_id)
    l1_dir = root / "level1"
    l1_act_dir = root / "level1_act"
    l2_dir = root / "level2"
    tm_dir = root / "tokamark_v1"

    t_end = t0 + n_frames_5ms * 0.005

    # --- level2/<shot>.zarr ---
    g_l2 = zarr.open_group(str(l2_dir / f"{shot_id}.zarr"), mode="w")

    # summary (1 kHz)
    t_1k = np.arange(t0, t_end, 0.001, dtype=np.float64)
    ip = np.zeros_like(t_1k)
    mid_lo = int(0.1 * t_1k.size)
    mid_hi = int(0.8 * t_1k.size)
    ip[mid_lo:mid_hi] = 500_000.0
    g_sum = g_l2.create_group("summary")
    g_sum.create_array("time", data=t_1k)
    g_sum.create_array("ip", data=ip)
    g_sum.create_array("power_nbi", data=np.full_like(t_1k, 1.5e6))
    g_sum.create_array("power_radiated", data=np.full_like(t_1k, 1.2e5) + rng.normal(0, 1e4, t_1k.size))
    g_sum.create_array("power_ohm", data=np.full_like(t_1k, 4.5e5) + rng.normal(0, 2e4, t_1k.size))
    g_sum.create_array("neutron_rates_total", data=np.full_like(t_1k, 1.0e12) * (1.0 + 0.1 * rng.random(t_1k.size)))

    # bolometer (2 kHz, 32 ch + total, with deliberate extreme outlier)
    t_2k = np.arange(t0, t_end, 0.0005, dtype=np.float64)
    g_bolo = g_l2.create_group("bolometer")
    g_bolo.create_array("time", data=t_2k)
    bolo_p = rng.normal(1.0e4, 2.0e3, size=(32, t_2k.size))
    bolo_p[0, 5] = 3.9e7   # extreme outlier
    bolo_p[1, 6] = -2.8e7  # extreme negative outlier
    g_bolo.create_array("power", data=bolo_p)
    g_bolo.create_array("power_radiated_total", data=np.full(t_2k.size, 1.1e5))

    # equilibrium (5 ms)
    t_5m = np.arange(t0, t_end, 0.005, dtype=np.float64)
    g_eq = g_l2.create_group("equilibrium")
    g_eq.create_array("time", data=t_5m)
    g_eq.create_array("wmhd", data=np.full(t_5m.size, 7.5e4) + rng.normal(0, 2e3, t_5m.size))
    g_eq.create_array("volume", data=np.full(t_5m.size, 7.2))
    g_eq.create_array("area", data=np.full(t_5m.size, 1.5))
    g_eq.create_array("li", data=np.full(t_5m.size, 0.95))
    g_eq.create_array("q_axis", data=np.full(t_5m.size, 1.15))
    g_eq.create_array("vloop_dynamic", data=np.full(t_5m.size, 1.4))
    g_eq.create_array("vloop_static", data=np.full(t_5m.size, 1.3))
    psi = np.linspace(0.0, 1.0, 65)[:, None]
    g_eq.create_array("q", data=1.1 + 5.0 * (psi ** 2) + 0.05 * rng.normal(size=(65, t_5m.size)))
    g_eq.create_array("pressure", data=1.0e4 * (1.0 - psi) + 100.0 * rng.normal(size=(65, t_5m.size)))
    g_eq.create_array("f", data=-0.42 + 0.05 * psi + 0.005 * rng.normal(size=(65, t_5m.size)))
    g_eq.create_array("dpressure_dpsi", data=6.0e4 * (1.0 - 0.5 * psi) + 500.0 * rng.normal(size=(65, t_5m.size)))
    g_eq.create_array("f_df_dpsi", data=0.35 * (1.0 - psi) + 0.02 * rng.normal(size=(65, t_5m.size)))

    # charge_exchange (5 ms, 161 ch, with speed-of-light 3e8 outlier in v_i and 1e36 outlier in t_i!)
    g_cx = g_l2.create_group("charge_exchange")
    g_cx.create_array("time", data=t_5m)
    ti = rng.uniform(100.0, 800.0, size=(161, t_5m.size))
    ti[10, 2] = 1.7e36  # corrupted outlier -> must be masked to NaN!
    ti[11, 3] = -50.0   # negative -> must be masked to NaN!
    vi = rng.uniform(-5.0e4, 5.0e4, size=(161, t_5m.size))
    vi[20, 4] = 3.0e8   # speed-of-light outlier -> must be masked to NaN!
    vi[21, 5] = -5.0e5  # |v_i| > 3e5 -> must be masked to NaN!
    g_cx.create_array("t_i", data=ti)
    g_cx.create_array("v_i", data=vi)

    # controllers/zip_proxy (20 kHz -> use 2 kHz in test for speed)
    g_ctrl = g_l2.create_group("controllers")
    g_ctrl.create_array("time", data=t_2k)
    g_ctrl.create_array("zip_proxy", data=np.full(t_2k.size, 1.2e4))

    # gas_injection/pressure + totals + valves
    g_gas = g_l2.create_group("gas_injection")
    g_gas.create_array("time", data=t_2k)
    g_gas.create_array("pressure", data=np.concatenate([np.zeros(10), np.full(t_2k.size - 10, 1.0e18)]))
    g_gas.create_array("inboard_total", data=np.full(t_2k.size, 100.0))
    g_gas.create_array("outboard_total", data=np.full(t_2k.size, 50.0))
    g_gas.create_array("total_injected", data=np.full(t_2k.size, 1.0e21))

    # soft_x_rays/tangential_cam (500 kHz, 18 ch — short 20 ms segment for fast test)
    t_500k = np.arange(t0, t0 + 0.020, 2.0e-6, dtype=np.float64)
    g_sxr = g_l2.create_group("soft_x_rays")
    g_sxr.create_array("time", data=t_500k)
    # Smooth correlated signal so autocorrelation liveness > 0.15
    phase = 2.0 * np.pi * 500.0 * t_500k
    sxr_t = np.sin(phase)[None, :] * np.linspace(0.5, 1.5, 18)[:, None] + 0.01 * rng.normal(
        size=(18, t_500k.size)
    )
    g_sxr.create_array("tangential_cam", data=sxr_t.astype(np.float32))

    # --- level1_act/<shot>.zarr (deliberately all-NaN for anb half/third & stale amc!) ---
    g_l1a_anb = zarr.open_group(str(l1_act_dir / f"{shot_id}.zarr" / "anb"), mode="w")
    g_l1a_anb.create_array("time", data=t_2k)
    g_l1a_anb.create_array("ss_sum_power", data=np.full(t_2k.size, 1.5))
    g_l1a_anb.create_array("sw_sum_power", data=np.full(t_2k.size, 1.2))
    g_l1a_anb.create_array("tot_sum_power", data=np.full(t_2k.size, 2.7))
    g_l1a_anb.create_array("ss_half_power", data=np.full(t_2k.size, np.nan))  # all-NaN trap!

    g_l1a_amc = zarr.open_group(str(l1_act_dir / f"{shot_id}.zarr" / "amc"), mode="w")
    g_l1a_amc.create_array("time", data=t_2k)
    g_l1a_amc.create_array("error_field_02", data=np.full(t_2k.size, -999.0))
    g_l1a_amc.create_array("error_field_05", data=np.full(t_2k.size, -999.0))

    # --- level1/<shot>.zarr (direct subgroups, NO root .zgroup!) ---
    g_l1_anb = zarr.open_group(str(l1_dir / f"{shot_id}.zarr" / "anb"), mode="w")
    g_l1_anb.create_array("time", data=t_2k)
    g_l1_anb.create_array("ss_full_power", data=np.full(t_2k.size, 1.1))
    g_l1_anb.create_array("ss_half_power", data=np.full(t_2k.size, 0.3))
    g_l1_anb.create_array("ss_third_power", data=np.full(t_2k.size, 0.1))
    g_l1_anb.create_array("sw_full_power", data=np.full(t_2k.size, 0.9))
    g_l1_anb.create_array("sw_half_power", data=np.full(t_2k.size, 0.2))
    g_l1_anb.create_array("sw_third_power", data=np.full(t_2k.size, 0.05))

    g_l1_amc = zarr.open_group(str(l1_dir / f"{shot_id}.zarr" / "amc"), mode="w")
    g_l1_amc.create_array("time", data=t_2k)
    g_l1_amc.create_array("error_field_02", data=np.full(t_2k.size, 1.25))
    g_l1_amc.create_array("error_field_05", data=np.full(t_2k.size, 2.50))

    # xdc with mismatched `time` (wrong length!) and explicit `time1` (correct!)
    g_l1_xdc = zarr.open_group(str(l1_dir / f"{shot_id}.zarr" / "xdc"), mode="w")
    g_l1_xdc.create_array("time", data=np.linspace(t0, t_end, 17))  # deliberately different length
    t_xdc1 = np.arange(t0, t_end, 0.002, dtype=np.float64)
    g_l1_xdc.create_array("time1", data=t_xdc1)
    ds_dr = g_l1_xdc.create_array("shape_t_drref", data=np.full(t_xdc1.size, -15.0))
    ds_dr.attrs["_ARRAY_DIMENSIONS"] = ["time1"]
    ds_dp = g_l1_xdc.create_array("shape_s_dpsiref", data=np.full(t_xdc1.size, 0.08))
    ds_dp.attrs["_ARRAY_DIMENSIONS"] = ["time1"]

    # --- tokamark/v1/<shot>.zarr (for extra L2 fallback test) ---
    g_tm = zarr.open_group(str(tm_dir / f"{shot_id}.zarr"), mode="w")
    g_tm_sum = g_tm.create_group("summary")
    g_tm_sum.create_array("time", data=t_1k)
    g_tm_sum.create_array("ip", data=ip)

    return {
        "level1": l1_dir,
        "level1_act": l1_act_dir,
        "level2": l2_dir,
        "tokamark_v1": tm_dir,
    }


# ---------------------------------------------------------------------------
# 1. Schema & Split Hygiene Tests
# ---------------------------------------------------------------------------


def test_canonical_modalities_v4_schema() -> None:
    assert len(timebase_v4.CANONICAL_MODALITIES_V4) == 19
    assert timebase_v4.TOTAL_TOKENS_PER_FRAME_V4 == 596
    # First 13 modalities must match v3 100% identically
    assert timebase_v4.CANONICAL_MODALITIES_V4[:13] == timebase_v3.CANONICAL_MODALITIES_V3
    # 6 new Tier-1 modalities add exactly 69 tokens/frame
    new_mods = {m.name: m.n_tok for m in timebase_v4.CANONICAL_MODALITIES_V4[13:]}
    assert new_mods == {
        "sxr_tangential": 10,
        "sxr_level_stats": 4,
        "bolometer": 9,
        "summary_extra": 10,
        "eq_profiles": 20,
        "cxrs": 16,
    }
    assert sum(new_mods.values()) == 69
    assert len(timebase_v4.ORDERED_SOFT_MODALITIES_V4) == 12


def test_load_splits_v4_adds_extra_l2_strictly_to_train(tmp_path: Path) -> None:
    base_splits = {"train": [100, 101, 102], "val": [200, 201], "test": [300, 301]}
    splits_json = tmp_path / "splits.json"
    splits_json.write_text(json.dumps(base_splits), encoding="utf-8")

    l2_dir = tmp_path / "level2"
    for s in [100, 101, 102, 200, 201, 300, 301, 400, 401, 402]:
        (l2_dir / f"{s}.zarr").mkdir(parents=True)

    v4_splits = timebase_v4.load_splits_v4(splits_json, level2_dir=l2_dir, include_extra_l2=True)
    assert v4_splits["val"] == [200, 201]
    assert v4_splits["test"] == [300, 301]
    assert v4_splits["train"] == [100, 101, 102, 400, 401, 402]
    assert set(v4_splits["train"]).isdisjoint(set(v4_splits["val"]) | set(v4_splits["test"]))


# ---------------------------------------------------------------------------
# 2. Shot <EOS> & 7-Class Phase Labeler Tests
# ---------------------------------------------------------------------------


def test_termination_labeler_disruption_cq() -> None:
    # 100 live frames (500 ms): pre-breakdown [0..4], rampup [5..14], flattop [15..69] @ 600 kA,
    # fast disruption CQ at frames 70..72 (~200 kA/5ms = 40 MA/s >= 15 MA/s from 1.0*Ip_peak >= 0.65),
    # zero at frame 73 -> +30 ms (6 frames) buffer [73..78], EOS starts at frame 79..99.
    ip = np.zeros(100, dtype=np.float64)
    ip[5:15] = np.linspace(60_000.0, 550_000.0, 10)
    ip[15:70] = 600_000.0
    ip[70] = 400_000.0
    ip[71] = 200_000.0
    ip[72] = 40_000.0
    ip[73:] = 4_000.0

    res = timebase_v4.label_shot_termination_v4(ip, window_t0=0.0, n_live=100, padded_frames=100)
    assert res.metadata["regime"] == "disruption_cq"
    assert res.metadata["event_type"] == timebase_v4.HAZARD_DISRUPT_EOS
    assert res.metadata["censored"] is False
    assert res.metadata["f_zero"] == 73
    assert res.metadata["f_eos"] == 79  # f_zero + 6 (+30 ms buffer)
    assert res.metadata["f_cq"] == 70

    # Phases
    assert int(res.phase_id[0]) == timebase_v4.PHASE_PRE_BREAKDOWN
    assert int(res.phase_id[7]) == timebase_v4.PHASE_RAMPUP
    assert int(res.phase_id[40]) == timebase_v4.PHASE_FLATTOP
    assert int(res.phase_id[70]) == timebase_v4.PHASE_QUENCH
    assert bool((res.phase_id[73:79] == timebase_v4.PHASE_POST_SHOT_BUFFER).all())
    assert bool((res.phase_id[79:] == timebase_v4.PHASE_EOS).all())

    # Hazard target & mask capped at first 2 absorbing EOS frames (79, 80)
    assert bool((res.hazard_target[:79] == timebase_v4.HAZARD_ALIVE).all())
    assert bool((res.hazard_target[79:] == timebase_v4.HAZARD_DISRUPT_EOS).all())
    assert bool(res.hazard_mask[:81].all())
    assert not bool(res.hazard_mask[81:].any())

    # TTD 3-horizon (25/50/100 ms = 5/10/20 frames before f_cq=70)
    assert int(res.ttd_targets[69, 0]) == 1  # 5 ms before CQ -> within 25 ms
    assert int(res.ttd_targets[60, 0]) == 0  # 50 ms before CQ -> outside 25 ms
    assert int(res.ttd_targets[60, 1]) == 1  # 50 ms before CQ -> within 50 ms
    assert int(res.ttd_targets[50, 2]) == 1  # 100 ms before CQ -> within 100 ms
    assert int(res.ttd_targets[49, 2]) == 0  # 105 ms before CQ -> outside 100 ms


def test_termination_labeler_rampdown_then_cq_is_normal() -> None:
    # Controlled rampdown brings Ip from 600 kA down to 250 kA (0.42 < 0.65 peak), then terminal snap
    ip = np.zeros(100, dtype=np.float64)
    ip[5:15] = np.linspace(60_000.0, 580_000.0, 10)
    ip[15:45] = 600_000.0
    ip[45:75] = np.linspace(550_000.0, 250_000.0, 30)  # ~10 kA/5ms = 2 MA/s
    ip[75] = 100_000.0  # 30 MA/s snap, but pre-CQ frac = 250/600 = 0.42 < 0.65!
    ip[76:] = 3_000.0

    res = timebase_v4.label_shot_termination_v4(ip, window_t0=0.0, n_live=100, padded_frames=100)
    assert res.metadata["regime"] == "normal_termination"
    assert res.metadata["event_type"] == timebase_v4.HAZARD_NORMAL_EOS
    assert res.metadata["censored"] is False
    assert int(res.ttd_targets.sum()) == 0


def test_termination_labeler_truncated_record_right_censored() -> None:
    # Recording stops while plasma is still at 450 kA!
    ip = np.full(85, 450_000.0, dtype=np.float64)
    ip[:5] = 10_000.0
    ip[5:15] = np.linspace(60_000.0, 450_000.0, 10)

    res = timebase_v4.label_shot_termination_v4(ip, window_t0=0.0, n_live=85, padded_frames=90)
    assert res.metadata["regime"] == "truncated_record"
    assert res.metadata["censored"] is True
    assert res.metadata["f_eos"] is None
    assert not bool((res.phase_id[:85] == timebase_v4.PHASE_EOS).any())
    assert bool((res.hazard_target[:85] == timebase_v4.HAZARD_ALIVE).all())
    assert bool(res.hazard_mask[:85].all())
    assert not bool(res.hazard_mask[85:].any())


# ---------------------------------------------------------------------------
# 3. Tier-1 v4 Actuators Tests
# ---------------------------------------------------------------------------


def test_actuators_v4_sources_transforms_and_masks(tmp_path: Path) -> None:
    paths = _make_synthetic_shot(tmp_path, 90001, n_frames_5ms=80)
    assert actuators_v4.D_ACT_V4 == 64
    assert actuators_v4.D_ACT_PACKED_V4 == 128
    assert actuators_v4.ACTUATOR_GROUPS_V4[: len(actuators_v3.ACTUATOR_GROUPS)] == actuators_v3.ACTUATOR_GROUPS

    raw, valid = actuators_v4.load_raw_actuator_frames_v4(
        90001,
        0.0,
        80,
        level1_dir=paths["level1"],
        level1_act_dir=paths["level1_act"],
        level2_dir=paths["level2"],
        cache_v1_dir=tmp_path / "no_v1",
    )
    assert raw.shape == (80, 64)
    assert valid.shape == (80, 64)

    # Check level1 anb energy-fraction powers read from level1 (NOT all-NaN level1_act!)
    sl_half = actuators_v4._GROUP_SLICES_V4["anb/ss_half_power"]
    assert bool(valid[:, sl_half].all())
    assert np.allclose(raw[:, sl_half], 0.3, atol=1e-5)

    # Check level1 amc/error_field_{02,05} read from level1 (1.25 / 2.50), NOT stale -999 in level1_act
    assert np.allclose(raw[:, actuators_v4._GROUP_SLICES_V4["amc/error_field_02"]], 1.25, atol=1e-5)
    assert np.allclose(raw[:, actuators_v4._GROUP_SLICES_V4["amc/error_field_05"]], 2.50, atol=1e-5)

    # Check xdc shape refs resolved via time1 (not mismatched length-17 time!)
    assert np.allclose(raw[:, actuators_v4._GROUP_SLICES_V4["xdc/shape_t_drref"]], -15.0, atol=1e-5)
    assert np.allclose(raw[:, actuators_v4._GROUP_SLICES_V4["xdc/shape_s_dpsiref"]], 0.08, atol=1e-5)

    # Check controllers/zip_proxy and gas_injection/pressure log10(max(x, 1e15))
    assert np.allclose(raw[:, actuators_v4._GROUP_SLICES_V4["controllers/zip_proxy"]], 1.2e4, atol=1e-3)
    sl_gp = actuators_v4._GROUP_SLICES_V4["gas_injection/pressure"]
    assert bool(valid[:, sl_gp].all())
    # Frame 0 has 10 zeros -> floor 1e15 -> log10 = 15.0; later frames have 1e18 -> log10 = 18.0
    assert np.isclose(raw[0, sl_gp][0], 15.0, atol=1e-5)
    assert np.allclose(raw[5:, sl_gp], 18.0, atol=1e-5)

    # Check TokaMark G2 masking zeroes out all extra v4 channels [54..63]
    packed = torch.ones((80, 128), dtype=torch.float32)
    masked_g2 = actuators_v4.mask_actuators_to_indices_v4(
        packed, actuators_v4.TOKAMARK_ACTUATOR_INDICES["G2"]
    )
    assert float(masked_g2[:, 54:64].abs().sum()) == 0.0
    assert float(masked_g2[:, 64 + 54 :].abs().sum()) == 0.0
    assert float(masked_g2[:, 3].min()) == 1.0

    # Fit train-only stats + verify val/test overlap rejection + save/load roundtrip
    with pytest.raises(ValueError, match="overlaps val/test"):
        actuators_v4.fit_actuator_stats_v4([90001], test_shots=[90001], workers=1)

    stats = actuators_v4.fit_actuator_stats_v4(
        [90001],
        val_shots=[99999],
        test_shots=[88888],
        level1_dir=paths["level1"],
        level1_act_dir=paths["level1_act"],
        level2_dir=paths["level2"],
        cache_v1_dir=tmp_path / "no_v1",
        workers=1,
    )
    stats.save(tmp_path / "v4_codecs")
    loaded = actuators_v4.ActuatorStatsV4.load(tmp_path / "v4_codecs")
    assert loaded.dim == 64
    assert np.allclose(loaded.mu, stats.mu)
    assert np.allclose(loaded.sd, stats.sd)


# ---------------------------------------------------------------------------
# 4. Tier-1 v4 Codecs & SXR Tangential Tests
# ---------------------------------------------------------------------------


def test_tier1_codecs_v4_cxrs_clipping_and_roundtrip(tmp_path: Path) -> None:
    paths = _make_synthetic_shot(tmp_path, 90010, n_frames_5ms=80, seed=1)
    _make_synthetic_shot(tmp_path, 90011, n_frames_5ms=80, seed=2)

    # Verify CXRS strict physical clipping masks 3e8 and 1.7e36 outliers to NaN
    ti_c, vi_c = codecs_v4.load_cxrs_frames(90010, 0.0, 80, level2_dir=paths["level2"])
    assert np.nanmax(ti_c) <= codecs_v4.CXRS_TI_MAX_EV
    assert np.nanmin(ti_c) >= codecs_v4.CXRS_TI_MIN_EV
    assert np.nanmax(np.abs(vi_c)) <= codecs_v4.CXRS_VI_MAX_ABS_M_S

    # Verify fit rejects val/test overlap
    with pytest.raises(ValueError, match="overlaps val/test"):
        codecs_v4.fit_tier1_fixed_codecs_v4([90010], test_shots=[90010])

    bundle = codecs_v4.fit_tier1_fixed_codecs_v4(
        [90010, 90011],
        val_shots=[99999],
        test_shots=[88888],
        level2_dir=paths["level2"],
        cache_v1_dir=tmp_path / "no_v1",
        zarr_root=paths["tokamark_v1"],
    )
    bundle.save(tmp_path / "tier1")
    loaded = codecs_v4.Tier1FixedCodecsV4.load(tmp_path / "tier1")

    sls_raw = np.column_stack(
        [
            np.linspace(0.1, 0.5, 80),
            np.linspace(0.05, 0.2, 80),
            np.linspace(0.2, 0.6, 80),
            np.linspace(0.04, 0.15, 80),
        ]
    )
    codes, weights, pres = loaded.encode_shot_soft(
        90010,
        0.0,
        80,
        padded_frames=80,
        level2_dir=paths["level2"],
        sxr_level_stats_raw=sls_raw,
    )
    for mod, expected_tok in (
        ("bolometer", 9),
        ("summary_extra", 10),
        ("eq_profiles", 20),
        ("cxrs", 16),
        ("sxr_level_stats", 4),
    ):
        assert pres[mod] is True
        assert codes[mod].shape == (80, expected_tok)
        assert weights[mod].shape == (80, expected_tok)
        assert codes[mod].dtype == torch.int16
        assert weights[mod].dtype == torch.float16
        assert not bool((codes[mod] == 255).any())

    # Decode roundtrip sanity
    dec_se = loaded.decode_summary_extra_soft(codes["summary_extra"], weights["summary_extra"])
    assert "summary/neutron_rates_total" in dec_se
    assert np.isfinite(dec_se["summary/neutron_rates_total"]).all()
    dec_ti, dec_vi = loaded.decode_cxrs_soft(codes["cxrs"], weights["cxrs"])
    assert dec_ti.shape == (80, 161) and dec_vi.shape == (80, 161)


def test_sxr_tangential_boxcar_decimation_and_fastts_codec(tmp_path: Path) -> None:
    paths = _make_synthetic_shot(tmp_path, 90020, n_frames_5ms=80, seed=5)
    stats = codecs_v4.fit_sxr_tangential_norm_stats(
        [90020],
        val_shots=[99999],
        test_shots=[88888],
        level2_dir=paths["level2"],
        zarr_root=paths["tokamark_v1"],
    )
    stats.save(tmp_path)
    stats2 = codecs_v4.SxrTangentialNormStats.load(tmp_path)
    assert np.allclose(stats.mean, stats2.mean)

    loaded = codecs_v4.load_sxr_tangential_50khz(
        90020, level2_dir=paths["level2"], zarr_root=paths["tokamark_v1"], norm_stats=stats2
    )
    assert loaded is not None
    vals_50k, t0, dt = loaded
    assert vals_50k.shape == (18, 1000)  # 20 ms @ 500 kHz = 10,000 -> 10x boxcar -> 1,000 @ 50 kHz
    assert np.isclose(dt, 2.0e-5, rtol=1e-4)

    cfg = codecs_v4.default_sxr_tangential_config_5ms()
    assert cfg.channels == 18 and cfg.window == 250 and cfg.patch_w == 25 and cfg.n_tok == 10
    codec = FastTSCodec(cfg).eval()
    x = torch.from_numpy(vals_50k[:, :250])[None]  # (1, 18, 250)
    with torch.no_grad():
        _, codes_4d = codec.quantize(codec.encode(x))
    flat = frame_cache_v4.flatten_fsq_codes(codes_4d, codec)
    assert flat.shape == (1, 10)
    assert flat.dtype == torch.int16
    assert int(flat.min()) >= 0 and int(flat.max()) < 1000


def test_load_v3_signals_extra_l2_zarr_fallback(tmp_path: Path) -> None:
    paths = _make_synthetic_shot(tmp_path, 90030, n_frames_5ms=80, seed=7)
    sd = codecs_v4.load_v3_signals_for_shot(
        90030,
        ["summary-ip"],
        cache_v1_dir=tmp_path / "no_v1",
        zarr_root=paths["tokamark_v1"],
        level2_dir=paths["level2"],
        all_stats={},
    )
    cs = sd["summary-ip"]
    assert cs is not None
    assert cs.values.shape[0] == 1 and cs.values.shape[1] > 0
    grid, reason = timebase_v4.shot_window_span_v4(sd, ip_stats=None)
    assert reason == "ok" and grid is not None
    assert int(grid["n_live_frames"]) > 0


# ---------------------------------------------------------------------------
# 5. Frame Cache v4 Contract & Manifest Validation Tests
# ---------------------------------------------------------------------------


def test_validate_cached_shot_v4_and_manifest(tmp_path: Path) -> None:
    n_live, f_pad = 80, 80
    codes: dict[str, torch.Tensor] = {}
    soft_w: dict[str, torch.Tensor] = {}
    present: dict[str, bool] = {}
    for spec in timebase_v4.CANONICAL_MODALITIES_V4:
        codes[spec.name] = torch.zeros((f_pad, spec.n_tok), dtype=torch.int16)
        present[spec.name] = True
        if spec.ordered_soft:
            soft_w[spec.name] = torch.full((f_pad, spec.n_tok), 0.25, dtype=torch.float16)

    entry: dict[str, Any] = {
        "shot": 90050,
        "t0_s": 0.0,
        "dt_s": timebase_v4.DT_FRAME_S,
        "n_frames": f_pad,
        "n_live": n_live,
        "live": torch.ones(f_pad, dtype=torch.bool),
        "present": present,
        "codes": codes,
        "soft_hi_weight": soft_w,
        "actuators": torch.zeros((f_pad, actuators_v4.D_ACT_PACKED_V4), dtype=torch.float16),
        "phase_id": torch.full((f_pad,), timebase_v4.PHASE_FLATTOP, dtype=torch.int8),
        "hazard_target": torch.zeros((f_pad,), dtype=torch.int8),
        "hazard_mask": torch.ones((f_pad,), dtype=torch.bool),
        "ttd_targets": torch.zeros((f_pad, 3), dtype=torch.int8),
        "termination": {"regime": "normal_termination", "censored": False},
    }
    frame_cache_v4.validate_cached_shot_v4(entry)
    frame_cache_v4.save_pt_atomic(entry, tmp_path / "90050.pt")
    reloaded = frame_cache_v4.load_cached_shot_v4_5ms(tmp_path, 90050)
    assert reloaded["shot"] == 90050

    # Invalid lo_idx == 255 must be rejected
    bad = dict(entry)
    bad["codes"] = dict(codes)
    bad["codes"]["bolometer"] = torch.full((f_pad, 9), 255, dtype=torch.int16)
    with pytest.raises(ValueError, match="lo_idx == 255"):
        frame_cache_v4.validate_cached_shot_v4(bad)

    # Manifest build & validate roundtrip
    act_stats = actuators_v4.ActuatorStatsV4(
        names=actuators_v4.ACTUATOR_NAMES_V4,
        channels=actuators_v4.ACTUATOR_CHANNELS_V4,
        channel_names=actuators_v4.ACTUATOR_FLAT_CHANNEL_NAMES_V4,
        mu=np.zeros(actuators_v4.D_ACT_V4, dtype=np.float64),
        sd=np.ones(actuators_v4.D_ACT_V4, dtype=np.float64),
        n_train_shots=10,
        n_valid_frames=np.ones(actuators_v4.D_ACT_V4, dtype=np.int64),
    )
    manifest = frame_cache_v4.build_cache_manifest_v4(
        v3_codecs_dir=tmp_path / "v3_c",
        v4_codecs_dir=tmp_path / "v4_c",
        cache_v1_dir=tmp_path / "v1",
        act_stats_v4=act_stats,
    )
    m_path = frame_cache_v4.save_json_atomic(manifest, tmp_path / "_codec_manifest.json", indent=2)
    validated = frame_cache_v4.validate_cache_manifest_v4(m_path)
    assert validated["total_tokens_per_frame"] == 596
    assert validated["n_modalities"] == 19
    assert validated["actuators"]["total_dim"] == 128
