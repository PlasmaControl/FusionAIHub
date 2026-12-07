"""CPU-only unit & integration tests for scripts/mast/v3_rigor_eval_suite.py (Q5.3)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite.mast import tasks
from tokamak_foundation_model.ignite.mast.v3 import fixed_codecs as fc_v3, timebase as tb_v3
from tokamak_foundation_model.ignite.mast.v4 import actuators_v4, timebase_v4


def _load_rigor_module():
    script_path = Path(__file__).resolve().parents[4] / "scripts" / "mast" / "v3_rigor_eval_suite.py"
    spec = importlib.util.spec_from_file_location("v3_rigor_eval_suite_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


rig = _load_rigor_module()


def _make_mini_cache_entry(shot_id: int, *, n_frames: int = 40, seed: int = 0, scale: float = 1.0) -> dict[str, Any]:
    rng = np.random.default_rng(seed + shot_id)
    d_act = actuators_v4.D_ACT_V4
    acts = np.zeros((n_frames, 2 * d_act), dtype=np.float32)
    acts[:, :d_act] = (scale + 0.1 * rng.standard_normal((n_frames, d_act))).astype(np.float32)
    acts[:, d_act:] = 1.0
    codes = {
        "efit_scalars": np.full((n_frames, 17), int(np.clip(128 + 30 * scale, 1, 254)), dtype=np.int16),
        "magnetics_slow": np.full((n_frames, 140), int(np.clip(128 + 30 * scale, 1, 254)), dtype=np.int16),
    }
    return {
        "shot": int(shot_id),
        "t0_s": 0.0,
        "dt_s": tb_v3.DT_FRAME_S,
        "n_frames": int(n_frames),
        "n_live": int(n_frames),
        "actuators": torch.from_numpy(acts).to(torch.float16),
        "codes": {k: torch.from_numpy(v) for k, v in codes.items()},
    }


def test_val_report_cohort_zero_overlap_provenance_and_sealed_test_guard(tmp_path: Path) -> None:
    cdir = tmp_path / "cache"
    cdir.mkdir()
    vr = list(range(20000, 20060))
    vs = list(range(10000, 10040))
    te = list(range(30000, 30030))
    for s in vr:
        torch.save({"shot": s, "n_frames": 80, "n_live": 80}, cdir / f"{s}.pt")

    c_a = rig.select_val_report_cohort(cdir, n_shots=25, seed=42, val_report_shots=vr, val_select_shots=vs, test_shots=te)
    c_b = rig.select_val_report_cohort(cdir, n_shots=25, seed=42, val_report_shots=vr, val_select_shots=vs, test_shots=te)
    assert c_a == c_b
    assert len(c_a) == 25
    assert set(c_a).isdisjoint(set(vs))
    assert set(c_a).isdisjoint(set(te))
    assert c_a != vr[:25]

    # Overlap with val_select or test must raise immediately
    with pytest.raises(ValueError, match="overlaps"):
        rig.select_val_report_cohort(cdir, n_shots=10, val_report_shots=vr + [vs[0]], val_select_shots=vs, test_shots=te)
    with pytest.raises(ValueError, match="overlaps"):
        rig.select_val_report_cohort(cdir, n_shots=10, val_report_shots=vr + [te[0]], val_select_shots=vs, test_shots=te)

    # Provenance block contains git SHA & cryptographic hashes
    prov = rig.collect_provenance(split="val_report", shots=c_a, config={"n_shots": 25})
    assert len(prov["script_sha256"]) == 64
    assert len(prov["cohort_sha256"]) == 64
    assert len(prov["config_sha256"]) == 64
    assert prov["n_shots"] == 25

    # Sealed test guard refuses --split test without --allow_sealed_test
    args = rig.build_parser().parse_args(
        ["--mode", "cohort", "--split", "test", "--out_dir", str(tmp_path / "out"), "--sealed_log_path", str(tmp_path / "S.json")]
    )
    with pytest.raises(PermissionError, match="Refusing"):
        rig.run_rigor_suite(args)


def test_shot_level_bootstrap_and_paired_diff_ci() -> None:
    rng = np.random.default_rng(1)
    vals = 0.85 + 0.05 * rng.standard_normal(60)
    ci = rig.bootstrap_shot_ci(vals, n_boot=500, seed=0)
    assert ci["n_shots"] == 60
    assert ci["ci95_lo"] < ci["mean"] < ci["ci95_hi"]

    a_map = {i: float(0.90 + 0.02 * rng.standard_normal()) for i in range(50)}
    b_map = {i: float(a_map[i] - 0.05 + 0.01 * rng.standard_normal()) for i in range(50)}
    diff_sig = rig.paired_bootstrap_diff_ci(a_map, b_map, n_boot=500, seed=0)
    assert diff_sig["n_paired"] == 50
    assert diff_sig["ci95_lo"] > 0.0
    assert diff_sig["p_value_two_sided"] < 0.01

    c_map = {i: float(a_map[i] + 0.02 * rng.standard_normal()) for i in range(50)}
    diff_null = rig.paired_bootstrap_diff_ci(a_map, c_map, n_boot=500, seed=0)
    assert diff_null["p_value_two_sided"] > 0.05


def test_analog_retrieval_index_leakage_guard_and_exact_nearest_match(tmp_path: Path) -> None:
    cdir = tmp_path / "cache"
    cdir.mkdir()
    scales = {101: -2.0, 102: 0.0, 103: 2.0}
    for sh, sc in scales.items():
        torch.save(_make_mini_cache_entry(sh, n_frames=50, seed=10, scale=sc), cdir / f"{sh}.pt")

    with pytest.raises(ValueError, match="overlaps"):
        rig.AnalogRetrievalIndex.fit(cdir, [101, 102], forbidden_shots=[102], k0=10, horizon=30)

    idx = rig.AnalogRetrievalIndex.fit(cdir, [101, 102, 103], forbidden_shots=[999], k0=10, horizon=30)
    q_near_103 = _make_mini_cache_entry(999, n_frames=50, seed=99, scale=1.95)
    nn_shot, dist = idx.query(q_near_103, min_n_live=40, exclude_shot=999)
    assert nn_shot == 103
    assert dist >= 0.0


def test_actuator_only_regression_commands_only_ignores_measured_channels() -> None:
    # Build synthetic deterministic linear system driven purely by PF voltages + Ip_ref + Z*Ip
    rng = np.random.default_rng(7)
    n_f, k0, d_act = 30, 10, actuators_v4.D_ACT_V4
    acts = np.zeros((n_f, 2 * d_act), dtype=np.float64)
    acts[:, :d_act] = rng.standard_normal((n_f, d_act))
    acts[:, d_act:] = 1.0
    seed_y = np.zeros(rig.SIMBENCH_N_MAG, dtype=np.float64)

    x_cmd_a = rig._build_actuator_regression_features(acts, seed_y, k0=k0, n_frames=n_f, mode="commands_only")
    x_full_a = rig._build_actuator_regression_features(acts, seed_y, k0=k0, n_frames=n_f, mode="full_conditioning")

    # Perturb measured plasma-response channels (Z*Ip=54, pressure=55, P6=52..53, TF=4) heavily!
    acts_b = acts.copy()
    for meas_ch in (4, 49, 50, 51, 52, 53, 54, 55):
        acts_b[:, meas_ch] += 100.0
    x_cmd_b = rig._build_actuator_regression_features(acts_b, seed_y, k0=k0, n_frames=n_f, mode="commands_only")
    x_full_b = rig._build_actuator_regression_features(acts_b, seed_y, k0=k0, n_frames=n_f, mode="full_conditioning")

    assert np.array_equal(x_cmd_a, x_cmd_b), "commands_only leaked measured plasma-response channels!"
    assert float(np.max(np.abs(x_full_a - x_full_b))) > 50.0


def test_mirnov_time_order_sensitive_breaks_on_shuffled_truth() -> None:
    rng = np.random.default_rng(3)
    h, c, n_f, n_t = 32, 3, 64, 20
    # Time-varying MHD chirp + amplitude ramp so time order carries real signal
    t_axis = np.linspace(0.0, 1.0, h)[:, None, None, None]
    f_axis = np.linspace(0.0, 1.0, n_f)[None, None, :, None]
    truth = (
        2.0 * np.exp(-((f_axis - 0.15 - 0.5 * t_axis) ** 2) / 0.008)
        + 1.5 * np.sin(2 * np.pi * t_axis)
        + 0.1 * rng.standard_normal((h, c, n_f, n_t))
    )

    m_exact = rig.score_mirnov_time_order_sensitive(truth, truth, seed=0)
    assert m_exact["r_time_aligned"] == pytest.approx(1.0, abs=1e-6)
    assert m_exact["mean_band_envelope_corr"] == pytest.approx(1.0, abs=1e-6)
    assert m_exact["temporal_diff_mae"] == pytest.approx(0.0, abs=1e-6)
    # Time-shuffled truth MUST drop sharply (unlike time-order-blind DiagFD/KAD!)
    assert m_exact["shuffled_truth_r_time_aligned"] < 0.35
    assert m_exact["shuffled_truth_env_corr"] < 0.35


def test_burst_f1_circular_shift_chance_baseline() -> None:
    fs = 50_000.0
    n_t = 25_000  # 500 ms
    rng = np.random.default_rng(11)
    truth = 0.05 * rng.standard_normal((2, n_t))
    # Inject 15 sharp ELM spikes spaced ~30 ms apart
    spike_pos = np.arange(1000, n_t - 1000, 1500)
    for sp in spike_pos:
        truth[:, sp - 5 : sp + 5] += 5.0

    # Slightly jittered synchronized prediction (±0.5 ms -> strong real timing skill)
    pred_good = 0.05 * rng.standard_normal((2, n_t))
    for sp in spike_pos:
        j = int(rng.integers(-20, 21))
        pred_good[:, sp + j - 5 : sp + j + 5] += 5.0

    # Uncorrelated random spike train at the SAME rate -> chance level!
    pred_rand = 0.05 * rng.standard_normal((2, n_t))
    rand_pos = rng.choice(np.arange(1000, n_t - 1000, 100), size=len(spike_pos), replace=False)
    for sp in rand_pos:
        pred_rand[:, sp - 5 : sp + 5] += 5.0

    res_good = rig.score_burst_f1_with_chance_baseline(pred_good, truth, fs=fs, n_shifts=10)
    res_rand = rig.score_burst_f1_with_chance_baseline(pred_rand, truth, fs=fs, n_shifts=10)
    assert res_good["burst_timing_f1"] > 0.90
    assert res_good["burst_timing_f1_delta_over_chance"] > 0.50
    assert res_good["burst_timing_f1_skill_above_chance"] > 0.80
    assert abs(res_rand["burst_timing_f1_delta_over_chance"]) < 0.25


def test_camera_raw_frame_scoring_and_codec_ceiling(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    n_f, h, w = 12, 32, 32
    raw_u = np.clip(2.0 + 0.8 * rng.standard_normal((n_f, h, w)), 0.0, 6.0).astype(np.float32)
    codec_u = raw_u + 0.05 * rng.standard_normal((n_f, h, w)).astype(np.float32)
    rollout_u = codec_u + 0.25 * rng.standard_normal((n_f, h, w)).astype(np.float32)

    # Save raw .npz and verify 5 ms loader alignment
    t_raw = (np.arange(n_f, dtype=np.float64) + 0.5) * 0.005
    np.savez(tmp_path / "24649.npz", u=raw_u.astype(np.float16), time=t_raw)
    loaded = rig.load_raw_camera_frames_5ms(24649, t0_s=0.0, n_frames=n_f, camera_frames_dir=tmp_path)
    assert loaded is not None
    u_ld, v_ld = loaded
    assert u_ld.shape == (n_f, h, w) and bool(v_ld.all())

    sc = rig.score_camera_against_raw_frames(rollout_u, u_ld, codec_recon_u=codec_u, valid_mask=v_ld)
    assert sc["n_valid_frames"] == n_f
    # Codec ceiling vs raw MUST exceed noisy rollout vs raw!
    assert sc["codec_ceiling_vs_raw"]["psnr_db"] > sc["rollout_vs_raw"]["psnr_db"]
    assert sc["codec_ceiling_vs_raw"]["ssim"] > sc["rollout_vs_raw"]["ssim"]
    assert sc["rollout_vs_codec_legacy"] is not None


def test_regimes_untruncated_eos_and_consistent_counterfactuals() -> None:
    # 1. Plasma regime stratification
    ip = np.concatenate(
        [
            np.linspace(50e3, 120e3, 4),      # low_ip
            np.linspace(180e3, 320e3, 6),     # ramp_transient
            np.full(20, 600e3),               # flattop
            np.array([500e3, 350e3, 180e3, 40e3]),  # fast quench (>10 MA/s!)
        ]
    )
    regs = rig.classify_plasma_frame_regimes(ip, dt_s=0.005)
    assert regs[0] == "low_ip"
    assert "ramp_transient" in regs
    assert "flattop" in regs
    assert "fast_transient_disruption" in regs

    # 2. Untruncated EOS lead-time AUROC + oracle truncation detection + missed-stop accounting
    recs_fixed = [
        {
            "shot": 1,
            "k0": 10,
            "n_eval_frames": 100,
            "true_eos_frame": 60,
            "eos_prob": np.concatenate([np.full(50, 0.05), np.linspace(0.2, 0.9, 12), np.full(38, 0.95)]),
        },
        {
            "shot": 2,
            "k0": 10,
            "n_eval_frames": 100,
            "true_eos_frame": 70,
            "eos_prob": np.full(100, 0.05),  # completely missed stop!
        },
        {
            "shot": 3,
            "k0": 10,
            "n_eval_frames": 100,
            "true_eos_frame": None,
            "eos_prob": np.full(100, 0.05),
        },
    ]
    eos_res = rig.score_untruncated_eos_lead_time(recs_fixed, lead_times_ms=(100, 50, 25))
    assert eos_res["oracle_truncation_detected"] is False
    assert eos_res["missed_stop_rate"] == pytest.approx(0.5)
    assert eos_res["detected_rate"] == pytest.approx(0.5)
    assert eos_res["by_lead_time"]["50ms"]["auroc"] > 0.65

    # Varying lengths truncated at true_eos_frame MUST flag oracle_truncation_detected=True!
    recs_trunc = [
        {"shot": 1, "k0": 10, "n_eval_frames": 60, "true_eos_frame": 60, "eos_prob": np.full(60, 0.1)},
        {"shot": 2, "k0": 10, "n_eval_frames": 85, "true_eos_frame": 85, "eos_prob": np.full(85, 0.1)},
    ]
    assert rig.score_untruncated_eos_lead_time(recs_trunc)["oracle_truncation_detected"] is True

    # 3. Physically consistent counterfactuals + noise-floor control
    d_act = actuators_v4.D_ACT_V4
    acts = torch.ones((40, 2 * d_act), dtype=torch.float32)
    edited = rig.build_consistent_counterfactual_actuators(acts, intervention="ip_ramp_down_consistent", start_frame=20, scale=0.8)
    # Seed frames 0..19 untouched
    assert torch.equal(edited[:20], acts[:20])
    # BOTH Ip_ref (46) AND PF voltages (41..44) edited consistently!
    for ch in (41, 42, 43, 44, 46):
        assert float(edited[20:, ch].mean()) == pytest.approx(0.8, abs=1e-5)

    rng = np.random.default_rng(13)
    eff = {i: float(-100.0 + 10.0 * rng.standard_normal()) for i in range(40)}
    noi = {i: float(10.0 * rng.standard_normal()) for i in range(40)}
    cf = rig.score_counterfactuals_with_noise_floor(eff, noi, expected_sign=-1, n_boot=400)
    assert cf["snr"] > 5.0
    assert cf["right_sign_fraction"] == 1.0
    assert cf["abs_effect_minus_noise_floor"]["p_value_two_sided"] < 0.01


@pytest.mark.skipif(
    not (timebase_v4.DEFAULT_V4_CACHE_DIR / "splits.json").is_file()
    or not (rig.DEFAULT_SIMBENCH_PROTO_DIR / "mast_gs_reconstructor.py").is_file(),
    reason="Real v4 cache or SimulatorBench solver not present",
)
def test_real_val_report_3shot_baselines_and_simbench_cpu_smoke(tmp_path: Path) -> None:
    """Fast 3-shot real val_report CPU smoke across Analog Retrieval, Actuator Ridge & GS SimulatorBench."""
    args = rig.build_parser().parse_args(
        [
            "--mode", "baselines",
            "--split", "val_report",
            "--n_shots", "3",
            "--sb_shots", "2",
            "--sb_stride", "10",
            "--train_max_shots", "40",
            "--reg_max_shots", "25",
            "--workers", "1",
            "--out_dir", str(tmp_path / "rigor_smoke"),
        ]
    )
    report = rig.run_rigor_suite(args)
    assert (tmp_path / "rigor_smoke" / "rigor_eval_report.json").is_file()
    # Verify zero overlap with val_select or test
    vs = set(int(x) for x in tasks.split_shots("val_select"))
    te = set(int(x) for x in tasks.split_shots("test"))
    assert set(report["shots_evaluated"]).isdisjoint(vs)
    assert set(report["shots_evaluated"]).isdisjoint(te)
    assert "analog_retrieval" in report["simulatorbench_stratified"]
    assert "actuator_ridge_commands_only" in report["simulatorbench_stratified"]
    assert "actuator_ridge_full_conditioning" in report["simulatorbench_stratified"]
    assert report["simulatorbench_stratified"]["actuator_ridge_commands_only"]["total_frames_evaluated"] > 0


@pytest.mark.skipif(
    not (timebase_v4.DEFAULT_V4_CACHE_DIR / "splits.json").is_file(),
    reason="Real v4 cache not present",
)
def test_audit013_audit014_random_campaign_sampling_and_sealed_test_lock(tmp_path: Path) -> None:
    """AUDIT-013 & AUDIT-014: uniform campaign sampling (no oldest-prefix bias) + sealed test lock write."""
    # AUDIT-014a: --split test cohort must sample randomly across campaigns, not oldest prefix!
    sealed_log = tmp_path / "SEALED_TEST_DONE.json"
    args_cohort = rig.build_parser().parse_args(
        [
            "--mode", "cohort",
            "--split", "test",
            "--allow_sealed_test",
            "--sealed_log_path", str(sealed_log),
            "--n_shots", "20",
            "--seed", "42",
            "--out_dir", str(tmp_path / "test_cohort"),
        ]
    )
    doc = rig.run_rigor_suite(args_cohort)
    shots = doc["shots"]
    assert len(shots) == 20
    # Must span late MAST campaigns (> 25000), proving it is NOT the oldest-20 prefix (< 13000)!
    assert max(shots) > 25000

    # AUDIT-013 + AUDIT-014b: sb_shots random non-prefix subsample & record_sealed_test_done blocks repeat run
    args_run = rig.build_parser().parse_args(
        [
            "--mode", "baselines",
            "--split", "test",
            "--allow_sealed_test",
            "--sealed_log_path", str(sealed_log),
            "--n_shots", "6",
            "--sb_shots", "3",
            "--skip_simbench",
            "--train_max_shots", "15",
            "--reg_max_shots", "10",
            "--seed", "42",
            "--out_dir", str(tmp_path / "test_run"),
        ]
    )
    rep = rig.run_rigor_suite(args_run)
    assert len(rep["simbench_shots"]) == 3
    # Deterministic random sample (seed+17) differs from oldest-3 prefix on 6 shots
    assert rep["simbench_shots"] != rep["shots_evaluated"][:3]
    assert sealed_log.is_file()
    # Second invocation with identical sealed_log_path must now be blocked by check_sealed_test_guard!
    with pytest.raises(PermissionError):
        rig.run_rigor_suite(args_run)
