"""Unit and integration tests for MAST v3 timebase, actuators, and GenToka Group 5 tasks."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite.mast import cache, transform
from tokamak_foundation_model.ignite.mast.v3 import actuators, group5_tasks, timebase


def test_timebase_v3_constants_and_canonical_modalities():
    assert timebase.DT_FRAME_S == pytest.approx(0.005)
    assert timebase.TRAIN_FRAMES == 80
    assert timebase.EVAL_ROLLOUT_FRAMES == 100
    assert timebase.MAX_EVAL_FRAMES == 240
    assert timebase.DEFAULT_V3_ROOT == Path("/models/intermediate/mast/v3_5ms")
    assert timebase.DEFAULT_CACHE_DIR == Path("/models/intermediate/mast/v3_5ms/cache")
    assert timebase.DEFAULT_CODECS_DIR == Path("/models/intermediate/mast/v3_5ms/codecs")

    expected = [
        ("mirnov_omv", "spectro", 64, 1000, None, False),
        ("mirnov_cc", "spectro", 64, 1000, None, False),
        ("dalpha", "fastts", 10, 1000, None, False),
        ("sxr_upper", "fastts", 10, 1000, None, False),
        ("sxr_lower", "fastts", 10, 1000, None, False),
        ("camera_rgb", "video", 48, 1001, 1000, False),
        ("camera_rgb_stats", "slowts", 2, 257, 256, True),
        ("efit_scalars", "slowts", 17, 257, 256, True),
        ("efit_shape_psi", "slowts", 80, 257, 256, True),
        ("thomson_te", "slowts", 32, 257, 256, True),
        ("thomson_ne", "slowts", 32, 257, 256, True),
        ("magnetics_slow", "slowts", 140, 257, 256, True),
        ("actuators_out", "slowts", 18, 257, 256, True),
    ]
    assert len(timebase.CANONICAL_MODALITIES_V3) == 13
    for m, (name, fam, ntok, vocab, miss, soft) in zip(timebase.CANONICAL_MODALITIES_V3, expected):
        assert m.name == name
        assert m.family == fam
        assert m.n_tok == ntok
        assert m.codebook_size == vocab
        assert m.missing_code == miss
        assert m.ordered_soft is soft
    assert sum(m.n_tok for m in timebase.CANONICAL_MODALITIES_V3) == 527
    assert timebase.TOTAL_TOKENS_PER_FRAME_V3 == 527
    assert timebase.ORDERED_SOFT_MODALITIES == (
        "camera_rgb_stats",
        "efit_scalars",
        "efit_shape_psi",
        "thomson_te",
        "thomson_ne",
        "magnetics_slow",
        "actuators_out",
    )
    assert timebase.ORDERED_MISSING_CODE == 256
    assert timebase.ORDERED_N_BINS == 256


def test_benchmark_windows_all_17_tasks_exact_5ms():
    assert len(timebase.BENCHMARK_WINDOWS) == 17
    for g, n in ((1, 3), (2, 3), (3, 3), (4, 5), (5, 3)):
        for i in range(1, n + 1):
            tname = f"task_{g}-{i}"
            assert tname in timebase.BENCHMARK_WINDOWS
            bw = timebase.BENCHMARK_WINDOWS[tname]
            assert bw.group == g
            assert bw.total_frames <= timebase.TRAIN_FRAMES

    # Spot check exact integer frame counts
    assert timebase.BENCHMARK_WINDOWS["task_1-1"].in_frame_only is True
    assert timebase.BENCHMARK_WINDOWS["task_1-1"].total_frames == 1
    assert timebase.BENCHMARK_WINDOWS["task_2-1"].input_frames == 1
    assert timebase.BENCHMARK_WINDOWS["task_2-1"].output_frames == 5
    assert timebase.BENCHMARK_WINDOWS["task_2-1"].total_frames == 6
    assert timebase.BENCHMARK_WINDOWS["task_3-1"].output_frames == 10
    assert timebase.BENCHMARK_WINDOWS["task_4-5"].default_history_frames == 40
    assert timebase.BENCHMARK_WINDOWS["task_4-5"].output_frames == 20
    assert timebase.BENCHMARK_WINDOWS["task_4-5"].total_frames == 60
    assert timebase.BENCHMARK_WINDOWS["task_5-1"].inverse is True
    assert timebase.BENCHMARK_WINDOWS["task_5-1"].output_frames == 5
    assert timebase.BENCHMARK_WINDOWS["task_5-2"].input_frames == 30
    assert timebase.BENCHMARK_WINDOWS["task_5-2"].thomson_history_frames == 1
    assert timebase.BENCHMARK_WINDOWS["task_5-2"].output_frames == 10
    assert timebase.BENCHMARK_WINDOWS["task_5-3"].input_frames == 1
    assert timebase.BENCHMARK_WINDOWS["task_5-3"].output_frames == 10


def test_shot_window_span_includes_pre_and_post_50ka_ramp_and_clamps_finite():
    ip_stats = transform.ChannelStats("none", np.array([1.0]), np.array([0.0]), np.array([1.0]))
    # 4 kHz (20 samples / 5 ms). Total 60 frames = 300 ms, t0 = 0.0
    # Finite on frames [4..55]. Above 50kA on frames [20..35].
    # With 50 ms margin (10 frames): f_start = max(4, 20-10)=10, f_end = min(55, 35+10)=45 -> 36 live frames.
    ip = np.full((1, 60 * 20), np.nan, dtype=np.float32)
    ip[0, 4 * 20 : 56 * 20] = 10_000.0
    ip[0, 20 * 20 : 36 * 20] = 150_000.0
    cs = cache.CachedSignal(ip, t0=0.0, dt=0.00025)

    grid, reason = timebase.shot_window_span({timebase.PLASMA_IP_SIGNAL: cs}, ip_stats)
    assert reason == "ok"
    assert grid is not None
    assert grid["f_ip_start"] == 20
    assert grid["f_ip_end"] == 35
    assert grid["f_start"] == 10
    assert grid["f_end"] == 45
    assert grid["n_live_frames"] == 36
    assert grid["padded_frames"] == timebase.TRAIN_FRAMES  # 80
    assert grid["window_t0"] == pytest.approx(10 * 0.005)
    assert grid["live"].dtype == bool
    assert grid["live"][:36].all()
    assert not grid["live"][36:].any()

    # Clamp test: plasma starts at frame 6 (< 4 + 10) and ends at frame 52 (> 55 - 10)
    ip2 = np.full((1, 60 * 20), np.nan, dtype=np.float32)
    ip2[0, 4 * 20 : 56 * 20] = 10_000.0
    ip2[0, 6 * 20 : 53 * 20] = 120_000.0
    cs2 = cache.CachedSignal(ip2, t0=0.0, dt=0.00025)
    grid2, _ = timebase.shot_window_span({timebase.PLASMA_IP_SIGNAL: cs2}, ip_stats)
    assert grid2 is not None
    assert grid2["f_start"] == 4
    assert grid2["f_end"] == 55
    assert grid2["n_live_frames"] == 52

    # NaN timestamps in map_timestamps_to_frames emit zero warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fi = timebase.map_timestamps_to_frames(np.array([0.002, np.nan, 0.012]), 0.0)
    np.testing.assert_array_equal(fi, np.array([0, -1, 2], dtype=np.int64))


def test_load_splits_disjoint_and_real_counts(tmp_path: Path):
    sp = tmp_path / "splits.json"
    sp.write_text(json.dumps({"train": [1, 2], "val": [3], "test": [4]}))
    assert timebase.load_splits(tmp_path) == {"train": [1, 2], "val": [3], "test": [4]}

    sp.write_text(json.dumps({"train": [1, 2], "val": [2], "test": [4]}))
    with pytest.raises(ValueError, match="overlap"):
        timebase.load_splits(tmp_path)

    if timebase.DEFAULT_SPLITS_FALLBACK.is_file():
        real = timebase.load_splits(timebase.CACHE_V1_DEFAULT)
        assert len(real["train"]) == 8963
        assert len(real["val"]) == 1115
        assert len(real["test"]) == 1110


def test_actuators_v3_indices_masking_and_synthetic_fit(tmp_path: Path):
    assert actuators.D_ACT == 54
    assert actuators.D_ACT_PACKED == 108
    assert actuators.TOKAMARK_ACTUATOR_INDICES == {
        "G1": (),
        "G2": (3, 41, 42, 43, 44),
        "G3_G4": (3, 7, 46, 47),
    }
    # Verify channel names at those exact indices
    names = actuators.ACTUATOR_FLAT_CHANNEL_NAMES
    assert names[3] == "summary/power_nbi:power_nbi"
    assert names[7] == "gas_injection/total_injected:total_injected"
    assert [names[i] for i in (41, 42, 43, 44)] == [
        "pf_active/coil_voltage:P1",
        "pf_active/coil_voltage:P2",
        "pf_active/coil_voltage:P4",
        "pf_active/coil_voltage:P5",
    ]
    assert names[46] == "pulse_schedule/i_plasma:i_plasma"
    assert names[47] == "pulse_schedule/n_e_line:n_e_line"

    # Verify GROUP5_VALVE_INDICES match G1, G2, G3, G4, G11, G12 in exact order
    assert [names[i] for i in actuators.GROUP5_VALVE_INDICES] == [
        f"gas_injection/valve_voltage:{v}" for v in ("G1", "G2", "G3", "G4", "G11", "G12")
    ]
    assert actuators.normalize_valve_channel_name(b"XDC_GAS_F_g12 ") == "G12"
    assert actuators.normalize_valve_channel_name("g1") == "G1"

    # mask_actuators_to_indices zeros BOTH values and validity flags outside allowed_indices
    x = torch.ones((10, 108), dtype=torch.float32)
    masked = actuators.mask_actuators_to_indices(x, actuators.TOKAMARK_ACTUATOR_INDICES["G2"])
    assert int(masked[:, :54].sum()) == 10 * 5
    assert int(masked[:, 54:].sum()) == 10 * 5
    for idx in (3, 41, 42, 43, 44):
        assert bool((masked[:, idx] == 1.0).all())
        assert bool((masked[:, 54 + idx] == 1.0).all())
    assert bool((masked[:, 0] == 0.0).all())
    assert bool((masked[:, 54] == 0.0).all())

    # Fit rejects val/test overlap
    with pytest.raises(ValueError, match="overlaps"):
        actuators.fit_actuator_stats([1, 2, 3], val_shots=[3], workers=1)

    # Save / load roundtrip
    st = actuators.ActuatorStatsV3(
        names=actuators.ACTUATOR_NAMES,
        channels=actuators.ACTUATOR_CHANNELS,
        channel_names=actuators.ACTUATOR_FLAT_CHANNEL_NAMES,
        mu=np.arange(54, dtype=np.float64),
        sd=np.ones(54, dtype=np.float64) * 2.0,
        n_train_shots=12,
        n_valid_frames=np.full(54, 100, dtype=np.int64),
    )
    st.save(tmp_path)
    reloaded = actuators.ActuatorStatsV3.load(tmp_path)
    np.testing.assert_allclose(reloaded.mu, st.mu)
    np.testing.assert_allclose(reloaded.sd, st.sd)
    assert reloaded.dt_frame == pytest.approx(0.005)

    raw_m = np.tile(np.arange(54, dtype=np.float64) + 2.0, (12, 1))
    valid_m = np.ones((12, 54), dtype=bool)
    valid_m[:, 0] = False
    norm_t, val_t = actuators.standardize_actuator_frames(raw_m, valid_m, reloaded, padded_frames=80)
    assert norm_t.shape == (80, 54)
    assert val_t.shape == (80, 54)
    assert torch.allclose(norm_t[:12, 1:], torch.ones((12, 53)))
    assert bool((norm_t[:12, 0] == 0.0).all())
    assert bool((norm_t[12:] == 0.0).all())
    assert not bool(val_t[12:].any())


def test_group5_eq14_shot_weighted_nrmse_and_split_guard(tmp_path: Path):
    # Verify Task 5-1, 5-2, 5-3 schemas match Table 4
    s51 = group5_tasks.get_group5_spec("task_5-1")
    s52 = group5_tasks.get_group5_spec("task_5-2")
    s53 = group5_tasks.get_group5_spec("task_5-3")
    assert (s51.history_frames_5ms, s51.output_frames_5ms, s51.n_target_components) == (1, 5, 4)
    assert (s52.history_frames_5ms, s52.output_frames_5ms, s52.n_target_components) == (30, 10, 6)
    assert (s53.history_frames_5ms, s53.output_frames_5ms, s53.n_target_components) == (1, 10, 6)

    # Rejects val/test overlap
    with pytest.raises(ValueError, match="overlaps"):
        group5_tasks.fit_group5_target_stats([10, 20], test_shots=[20])

    # Verify Eq. 14 exact shot-weighted NRMSE with unequal window counts per shot!
    # Shot 1: 1 window with constant error = 2.0 -> shot MSE = 4.0 -> RMSE = 2.0
    # Shot 2: 3 windows with errors [0.0, 0.0, sqrt(12)] -> shot MSE = (0 + 0 + 12)/3 = 4.0 -> RMSE = 2.0
    # With sigma = 4.0: shot 1 NRMSE = 0.5, shot 2 NRMSE = 0.5 -> task NRMSE = 0.5 EXACT!
    # (A naive mean-of-RMSE across windows would give (0+0+sqrt(12))/3 / 4 != 0.5!)
    acc = group5_tasks.Group5MetricsAccumulator("task_5-3")
    yt = np.zeros((4, 6, 10), dtype=np.float64)
    yp = np.zeros((4, 6, 10), dtype=np.float64)
    yp[0] = 2.0
    yp[1] = 0.0
    yp[2] = 0.0
    yp[3] = np.sqrt(12.0)
    acc.add_batch(
        yt,
        yp,
        shot_ids=np.array([101, 202, 202, 202]),
        window_indices=np.array([0, 0, 1, 2]),
        feature_name=group5_tasks.GAS_VALVE_G5_SIGNAL,
    )
    stats = group5_tasks.Group5TargetStats(
        pf_voltage_mean=0.0,
        pf_voltage_std=10.0,
        pf_voltage_component_std={c: 10.0 for c in group5_tasks.GROUP5_PF_CHANNELS},
        gas_valve_mean=0.0,
        gas_valve_std=4.0,
        gas_valve_component_std={c: 4.0 for c in group5_tasks.GROUP5_VALVE_CHANNELS},
        n_train_shots_pf=10,
        n_train_shots_gas=10,
    )
    res = group5_tasks.compute_group5_metrics("task_5-3", acc, stats, out_dir=tmp_path)
    assert res.task_nrmse == pytest.approx(0.5, rel=1e-12)
    assert res.n_windows == 4
    assert len(res.per_shot) == 2
    assert len(res.per_component) == 6
    assert (tmp_path / "task_5-3" / "task_metrics.csv").is_file()
    assert (tmp_path / "task_5-3" / "component_metrics.csv").is_file()

    # Stats save/load roundtrip
    st_path = stats.save(tmp_path / "g5_stats.json")
    loaded_st = group5_tasks.Group5TargetStats.load(st_path)
    assert loaded_st.gas_valve_std == pytest.approx(4.0)


def test_group5_iter_windows_mixed_optional_keys_and_lengths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Batches spanning shots with different optional history/future signals (e.g. ohmic vs NBI) fill NaNs cleanly."""
    from tokamak_foundation_model.ignite.mast import cache as mast_cache

    shots_dir = tmp_path / "shots"
    shots_dir.mkdir(parents=True)
    for sid in (1001, 1002):
        (shots_dir / f"{sid}.h5").write_bytes(b"")

    t_len_1k = 200  # 0.2 s at 1 kHz
    t_len_200 = 40  # 0.2 s at 200 Hz

    def _cs(vals: np.ndarray, dt: float) -> mast_cache.CachedSignal:
        return mast_cache.CachedSignal(values=vals.astype(np.float32), t0=0.0, dt=dt)

    spec_51 = group5_tasks.get_group5_spec("task_5-1")
    req_base_1001 = {sn: _cs(np.ones((2, t_len_1k)), 0.001) for sn in spec_51.future_response_signals}
    req_base_1002 = {sn: _cs(np.ones((2, t_len_1k)) * 0.8, 0.001) for sn in spec_51.future_response_signals}
    # Give shot 1002 slightly different dt on summary-ip (or first future response) to exercise T resampling
    req_base_1002["summary-ip"] = _cs(np.ones((1, t_len_1k)) * 4e5, 0.00102)
    req_base_1001["summary-ip"] = _cs(np.ones((1, t_len_1k)) * 5e5, 0.001)

    # Pick a second optional history key (different from summary-power_nbi) & optional future key
    hist_extra_1002 = next(
        s for s in spec_51.history_signals
        if s not in spec_51.future_response_signals
        and s not in ("summary-power_nbi", spec_51.target_signal)
    )
    fut_opt_1001 = spec_51.optional_future_signals[0]
    fut_opt_1002 = spec_51.optional_future_signals[-1]

    fake_shots = {
        1001: {
            **req_base_1001,
            "pf_active-coil_voltage": _cs(np.ones((4, t_len_1k)), 0.001),
            "summary-power_nbi": _cs(np.ones((1, t_len_1k)) * 2e6, 0.001),
            fut_opt_1001: _cs(np.ones((147, t_len_200)), 0.005),
        },
        1002: {
            **req_base_1002,
            # Ohmic shot: omits summary-power_nbi & fut_opt_1001; includes hist_extra_1002 & fut_opt_1002
            "pf_active-coil_voltage": _cs(np.ones((4, t_len_1k)) * 2.0, 0.001),
            hist_extra_1002: _cs(np.ones((1, t_len_1k)) * 0.5, 0.001),
            fut_opt_1002: _cs(np.ones((147, t_len_200)) * 0.5, 0.005),
        },
    }

    def _fake_read_shot(h5_path: Path, needed):
        sid = int(h5_path.stem)
        return {k: fake_shots[sid].get(k) for k in needed}

    monkeypatch.setattr(mast_cache, "read_shot", _fake_read_shot)
    batches = list(
        group5_tasks.iter_group5_windows(
            "task_5-1",
            [1001, 1002],
            cache_v1_dir=tmp_path,
            batch_size=8,
            max_windows_per_shot=2,
        )
    )
    assert len(batches) == 1
    b = batches[0]
    assert b.shot_ids.tolist() == [1001, 1001, 1002, 1002]
    # Union of keys present in both history & future_response
    assert "summary-power_nbi" in b.history
    assert hist_extra_1002 in b.history
    assert fut_opt_1001 in b.future_response
    assert fut_opt_1002 in b.future_response
    # Shot 1001 has finite summary-power_nbi & fut_opt_1001; Shot 1002 is NaN-filled for those keys
    assert np.isfinite(b.history["summary-power_nbi"][:2]).all()
    assert np.isnan(b.history["summary-power_nbi"][2:]).all()
    assert np.isnan(b.history[hist_extra_1002][:2]).all()
    assert np.isfinite(b.history[hist_extra_1002][2:]).all()
    assert np.isfinite(b.future_response[fut_opt_1001][:2]).all()
    assert np.isnan(b.future_response[fut_opt_1001][2:]).all()
    assert np.isnan(b.future_response[fut_opt_1002][:2]).all()
    assert np.isfinite(b.future_response[fut_opt_1002][2:]).all()


def test_group5_outlier_filtering_yaml_and_mad_rms(tmp_path: Path, monkeypatch) -> None:
    """fit_group5_target_stats & iter_group5_windows must exclude YAML + MV-spike outliers."""
    from tokamak_foundation_model.ignite.mast import cache as mast_cache

    outlier_yaml = tmp_path / "outliers.yaml"
    outlier_yaml.write_text("2000:\n- pf_active-coil_voltage\n", encoding="utf-8")

    # 24 normal shots (~500 V std), shot 2000 flagged in YAML (200 kV), shot 2025 unflagged 10 MV spike
    rng = np.random.default_rng(7)
    t_arr = np.linspace(0.0, 0.05, 200, dtype=np.float64)
    pf_data: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    gas_data: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for s in range(2000, 2026):
        if s == 2000:
            pf_vals = np.full((4, 200), 200_000.0, dtype=np.float64)
        elif s == 2025:
            pf_vals = rng.normal(0.0, 500.0, size=(4, 200))
            pf_vals[2, 50:100] = 10_000_000.0  # Unflagged 10 MV ADC glitch
        else:
            pf_vals = rng.normal(0.0, 480.0 + (s - 2001) * 2.0, size=(4, 200))
        pf_data[s] = (pf_vals, t_arr)
        gas_data[s] = (rng.normal(5.0, 45.0, size=(6, 200)), t_arr)

    monkeypatch.setattr(
        group5_tasks, "load_pf_voltages_4ch", lambda sid, **_kw: pf_data.get(int(sid))
    )
    monkeypatch.setattr(
        group5_tasks, "load_g5_gas_valves", lambda sid, **_kw: gas_data.get(int(sid))
    )

    clean = group5_tasks.fit_group5_target_stats(
        list(range(2000, 2026)),
        cache_v1_dir=tmp_path,
        remove_outliers=True,
        outlier_metadata_file=outlier_yaml,
    )
    raw = group5_tasks.fit_group5_target_stats(
        list(range(2000, 2026)),
        cache_v1_dir=tmp_path,
        remove_outliers=False,
    )
    # Clean stats drop both YAML-flagged 2000 and 10 MV glitch 2025, keeping all 24 normal shots
    assert clean.n_train_shots_pf == 24
    assert 400.0 < clean.pf_voltage_std < 600.0
    # Unfiltered stats are massively inflated by the corrupt shots
    assert raw.pf_voltage_std > 100_000.0
    # Gas valves (all normal piezo voltages) retain all 26 shots untouched
    assert clean.n_train_shots_gas == 26
    assert 35.0 < clean.gas_valve_std < 55.0

    # iter_group5_windows must also skip YAML-flagged target signal (shot 2000)
    shots_dir = tmp_path / "shots"
    shots_dir.mkdir(exist_ok=True)
    for sid in (2000, 2001):
        (shots_dir / f"{sid}.h5").write_bytes(b"")
    spec = group5_tasks.get_group5_spec("task_5-1")

    def _cs(arr: np.ndarray, dt: float) -> mast_cache.CachedSignal:
        return mast_cache.CachedSignal(values=arr.astype(np.float32), t0=0.0, dt=dt)

    base = {
        s: _cs(np.ones((1, 80)), 0.001)
        for s in (*spec.future_response_signals, "pf_active-coil_voltage")
    }
    base["pf_active-coil_voltage"] = _cs(np.ones((4, 80)), 0.001)
    monkeypatch.setattr(mast_cache, "read_shot", lambda _p, needed: {k: base.get(k) for k in needed})

    batches = list(
        group5_tasks.iter_group5_windows(
            "task_5-1",
            [2000, 2001],
            cache_v1_dir=tmp_path,
            batch_size=8,
            max_windows_per_shot=2,
            remove_outliers=True,
            outlier_metadata_file=outlier_yaml,
        )
    )
    assert len(batches) == 1
    assert set(batches[0].shot_ids.tolist()) == {2001}
