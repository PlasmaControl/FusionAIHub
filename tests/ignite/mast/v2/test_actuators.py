"""Unit and integration tests for ignite.mast.v2.actuators."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite.mast.v2 import actuators, timebase


def test_actuator_channel_counts_and_packing():
    assert actuators.D_ACT == 54
    assert sum(actuators.ACTUATOR_CHANNELS) == 54
    assert len(actuators.VALVE_CHANNELS) == 33
    assert len(actuators.PF_VOLTAGE_CHANNELS) == 5

    norm = torch.ones((24, 54), dtype=torch.float32)
    valid = torch.zeros((24, 54), dtype=torch.bool)
    valid[:10, :5] = True
    packed = actuators.pack_actuator_tensor(norm, valid)
    assert packed.shape == (24, 108)
    assert packed[0, 54] == 1.0
    assert packed[15, 54] == 0.0


def test_actuators_load_zarr_direct_subgroups_and_valve_mapping(tmp_path: Path):
    zarr = pytest.importorskip("zarr")
    shot = 99001
    l1_dir = tmp_path / "level1_act"
    l2_dir = tmp_path / "level2"
    v1_dir = tmp_path / "cache_v1"
    (v1_dir / "shots").mkdir(parents=True)

    # level1_act/<shot>.zarr/anb & amc WITHOUT root .zgroup
    anb = zarr.open_group(str(l1_dir / f"{shot}.zarr" / "anb"), mode="w")
    t_anb = np.linspace(0.0, 0.1, 101)
    anb.create_array("time", data=t_anb)
    anb.create_array("ss_sum_power", data=np.full(101, 1.5, dtype=np.float32))
    anb.create_array("sw_sum_power", data=np.full(101, 2.0, dtype=np.float32))
    anb.create_array("tot_sum_power", data=np.full(101, 3.5, dtype=np.float32))

    amc = zarr.open_group(str(l1_dir / f"{shot}.zarr" / "amc"), mode="w")
    amc.create_array("time", data=t_anb)
    amc.create_array("p6l_current", data=np.full(101, 4.2, dtype=np.float32))
    # Leave error_field_02 absent

    # level2/<shot>.zarr
    l2 = zarr.open_group(str(l2_dir / f"{shot}.zarr"), mode="w")
    tf = l2.create_group("tf")
    tf.create_array("time", data=t_anb)
    tf.create_array("coil_current", data=np.full(101, 50_000.0, dtype=np.float32))

    gas = l2.create_group("gas_injection")
    gas.create_array("time", data=t_anb)
    gas.create_array("inboard_total", data=np.full(101, 1e21, dtype=np.float32))
    gas.create_array("outboard_total", data=np.full(101, 2e21, dtype=np.float32))
    gas.create_array("total_injected", data=np.full(101, 3e21, dtype=np.float32))
    # Campaign-specific 18-channel valve layout including lowercase & unknown name
    gas.create_array("valve_channel", data=np.array(["g1", "tc5a", "UNKNOWN_X"]))
    vv = np.vstack(
        [
            np.full(101, 10.0),
            np.full(101, 20.0),
            np.full(101, 99.0),
        ]
    ).astype(np.float32)
    gas.create_array("valve_voltage", data=vv)

    pf = l2.create_group("pf_active")
    pf.create_array("time", data=t_anb)
    pf.create_array("coil_voltage", data=np.ones((5, 101), dtype=np.float32) * 5.0)

    ps = l2.create_group("pulse_schedule")
    ps.create_array("time", data=t_anb)
    ps.create_array("i_plasma", data=np.full(101, 400_000.0, dtype=np.float32))
    ps.create_array("n_e_line", data=np.full(101, 2e19, dtype=np.float32))
    ps.create_array("z_ref", data=np.full(101, 0.01, dtype=np.float32))

    # Minimal h5 with summary-power_nbi and summary-ip
    from tokamak_foundation_model.ignite.mast import transform

    stats = {
        "summary-power_nbi": transform.ChannelStats("none", np.array([1.0]), np.array([0.0]), np.array([1e6])),
        "summary-ip": transform.ChannelStats("none", np.array([1.0]), np.array([0.0]), np.array([1e5])),
    }
    transform.save_stats(stats, v1_dir / "stats.npz")
    with h5py.File(v1_dir / "shots" / f"{shot}.h5", "w") as f:
        ds_nbi = f.create_dataset("summary-power_nbi", data=np.full((1, 400), 3.5, dtype=np.float32))
        ds_nbi.attrs["t0"] = 0.0
        ds_nbi.attrs["dt"] = 0.00025
        ds_nbi.attrs["const_channels"] = np.zeros(0, dtype=np.int64)
        ds_ip = f.create_dataset("summary-ip", data=np.full((1, 400), 4.0, dtype=np.float32))
        ds_ip.attrs["t0"] = 0.0
        ds_ip.attrs["dt"] = 0.00025
        ds_ip.attrs["const_channels"] = np.zeros(0, dtype=np.int64)
        f.attrs["status"] = '{"summary-power_nbi": "ok", "summary-ip": "ok"}'

    raw, valid = actuators.load_raw_actuator_frames(
        shot,
        window_t0=0.0,
        n_live_frames=4,
        level1_act_dir=l1_dir,
        level2_dir=l2_dir,
        cache_v1_dir=v1_dir,
    )
    assert raw.shape == (4, 54)
    assert valid.shape == (4, 54)
    # Check anb/ss_sum_power == 1.5, summary/power_nbi == 3.5e6 W
    assert raw[0, 0] == pytest.approx(1.5)
    assert raw[0, 3] == pytest.approx(3.5e6)
    # Check G1 & TC5A mapped accurately into valve_voltage slice
    vv_sl = actuators._GROUP_SLICES["gas_injection/valve_voltage"]
    g1_idx = vv_sl.start + actuators._VALVE_INDEX["G1"]
    tc5a_idx = vv_sl.start + actuators._VALVE_INDEX["TC5A"]
    g2_idx = vv_sl.start + actuators._VALVE_INDEX["G2"]
    assert raw[0, g1_idx] == pytest.approx(10.0)
    assert raw[0, tc5a_idx] == pytest.approx(20.0)
    assert valid[0, g1_idx] and valid[0, tc5a_idx]
    assert not valid[0, g2_idx]  # absent valve
    # Check missing error_field_02 is invalid
    ef2_idx = actuators._GROUP_SLICES["amc/error_field_02"].start
    assert not valid[0, ef2_idx]

    # Fit stats and test standardization + padding
    st = actuators.fit_actuator_stats(
        [shot],
        plasma_ranges={shot: (0.0, 4)},
        level1_act_dir=l1_dir,
        level2_dir=l2_dir,
        cache_v1_dir=v1_dir,
        workers=1,
    )
    assert st.n_train_shots == 1
    st.save(tmp_path / "out")
    reloaded = actuators.ActuatorStatsV2.load(tmp_path / "out")
    np.testing.assert_allclose(reloaded.mu, st.mu)

    act_norm, act_valid = actuators.load_actuator_frame_tensor(
        shot,
        0.0,
        4,
        reloaded,
        padded_frames=24,
        level1_act_dir=l1_dir,
        level2_dir=l2_dir,
        cache_v1_dir=v1_dir,
    )
    assert act_norm.shape == (24, 54)
    assert act_valid.shape == (24, 54)
    assert not act_valid[4:].any()
    assert torch.all(act_norm[4:] == 0.0)
    assert torch.all(act_norm[:, ef2_idx] == 0.0)


def test_check_ignite_act_global_compat(monkeypatch):
    monkeypatch.delenv("IGNITE_ACT_GLOBAL", raising=False)
    actuators.check_ignite_act_global_compat(None)
    monkeypatch.setenv("IGNITE_ACT_GLOBAL", "/some/path")
    with pytest.raises(RuntimeError, match="IGNITE_ACT_GLOBAL"):
        actuators.check_ignite_act_global_compat(None)
