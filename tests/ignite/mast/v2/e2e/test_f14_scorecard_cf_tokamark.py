"""F14 — Final Scorecard, Counterfactuals, & TokaMark Benchmark Eval E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from . import _support
from .conftest import require_packages, require_v2_artifact, require_v2_module, require_v2_script


def _find_scorecard_path(request: pytest.FixtureRequest):
    p = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "eval" / "final_scorecard.json",
            _support.V2_STORAGE_ROOT / "eval" / "scorecard.json",
            _support.V2_STORAGE_ROOT / "eval" / "val_scorecard.json",
        ]
    )
    if p is None:
        require_v2_artifact("eval/final_scorecard.json", milestone="M6", request=request)
    return p


def _pick_first(mapping: dict, keys: tuple[str, ...]):
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return None


def _assert_finite_series(val, label: str) -> None:
    if isinstance(val, dict):
        items = list(val.values())
    elif isinstance(val, (list, tuple)):
        items = list(val)
    else:
        raise AssertionError(f"Expected sequence/dict for {label!r}, got {type(val).__name__}")
    assert len(items) >= 2, f"Expected >=2 entries for {label!r}, got {len(items)}"
    for item in items:
        if isinstance(item, (dict, list, tuple)):
            _assert_finite_series(item, label)
        else:
            f = float(item)
            assert math.isfinite(f), f"Non-finite entry in {label!r}: {item!r}"


# ---------------------------------------------------------------------------
# Tier 1: Mirnov Scorecard, ELM Impulse Scorecard, 40-Sig NRMSE, CF, TokaMark
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f14_t1_final_scorecard_beats_persistence_and_stage2r_mirnov(
    request: pytest.FixtureRequest,
) -> None:
    """F14-T1-1: Final v2 beats persistence/stage2r on TokEye F1 and reports Section 5.2/5.3 spec metrics."""
    sc_path = _find_scorecard_path(request)
    doc = _support.read_json(sc_path)
    mirnov = doc.get("mirnov") or doc
    omv_f1 = float(mirnov["omv"]["rollout"]["f1"])
    cc_f1 = float(mirnov["cc"]["rollout"]["f1"])
    assert omv_f1 > max(_support.STAGE2R_BASELINE["persist_omv_f1"], _support.STAGE2R_BASELINE["r9_omv_f1"])
    assert cc_f1 > max(_support.STAGE2R_BASELINE["persist_cc_f1"], _support.STAGE2R_BASELINE["r9_cc_f1"])

    # Section 5.3 spectrogram distribution & multiscale metrics
    for probe in ("omv", "cc"):
        sec = mirnov[probe]
        roll = sec.get("rollout", sec)
        diag_fd = _pick_first(roll, ("diag_fd", "diag_log_fas_fd"))
        assert diag_fd is not None and math.isfinite(float(diag_fd)) and float(diag_fd) >= 0.0, (
            f"Missing/invalid DiagFD for mirnov.{probe} in {sc_path}"
        )
        lb = _pick_first(sec, ("diag_fd_lower_bound", "train_test_diag_fd", "lower_bound"))
        if lb is None:
            lb = _pick_first(roll, ("diag_fd_lower_bound", "train_test_diag_fd", "lower_bound"))
        assert lb is not None and math.isfinite(float(lb)) and float(lb) >= 0.0, (
            f"Missing real train-vs-test DiagFD lower bound for mirnov.{probe} in {sc_path}"
        )
        pers_sec = sec.get("persistence")
        if isinstance(pers_sec, dict):
            pers_fd = _pick_first(pers_sec, ("diag_fd", "diag_log_fas_fd"))
            if pers_fd is not None:
                assert float(diag_fd) < float(pers_fd)

        crps_avg = _pick_first(roll, ("crps_avg", "ms_crps_avg", "multiscale_crps_avg"))
        crps_max = _pick_first(roll, ("crps_max", "ms_crps_max", "multiscale_crps_max"))
        assert crps_avg is not None and math.isfinite(float(crps_avg)) and float(crps_avg) >= 0.0
        assert crps_max is not None and math.isfinite(float(crps_max)) and float(crps_max) >= 0.0

        vs_05 = _pick_first(roll, ("vs_05", "variogram_score_05", "standardized_vs_05"))
        assert vs_05 is not None and math.isfinite(float(vs_05)) and float(vs_05) >= 0.0

        psd_lead = _pick_first(roll, ("psd_vs_lead", "psd_error_vs_lead"))
        vrmse_lead = _pick_first(roll, ("vrmse_vs_lead", "vrmse_by_lead"))
        assert psd_lead is not None and vrmse_lead is not None
        _assert_finite_series(psd_lead, f"mirnov.{probe}.psd_vs_lead")
        _assert_finite_series(vrmse_lead, f"mirnov.{probe}.vrmse_vs_lead")

        kad = _pick_first(roll, ("jtfs_kad", "morlet_kad", "scattering_kad"))
        if kad is not None:
            assert math.isfinite(float(kad))

    # Section 5.2 spectrogram inference protocol (gumbel=3 or empirical override, T=1.0, gate=0, discrete codes)
    inf = doc.get("inference") or mirnov.get("inference")
    assert isinstance(inf, dict) and len(inf) > 0, f"Missing inference metadata in {sc_path}"
    assert float(inf.get("temperature", -1.0)) == pytest.approx(1.0)
    assert float(inf.get("gate", -1.0)) == pytest.approx(0.0)
    assert int(inf.get("consensus_n", 0)) == 1
    if "per_modality_gumbel" in inf and inf["per_modality_gumbel"] is not None:
        pmg = inf["per_modality_gumbel"]
        assert isinstance(pmg, dict) and len(pmg) > 0
        assert all(math.isfinite(float(v)) and float(v) >= 0.0 for v in pmg.values())
        assert any(float(v) > 0.0 for v in pmg.values())
    elif isinstance(inf.get("gumbel"), dict):
        pmg = inf["gumbel"]
        assert len(pmg) > 0
        assert all(math.isfinite(float(v)) and float(v) >= 0.0 for v in pmg.values())
        assert any(float(v) > 0.0 for v in pmg.values())
    else:
        assert "gumbel" in inf and float(inf["gumbel"]) == pytest.approx(3.0)
    assert not bool(inf.get("used_mean_coords", False))
    assert not bool(inf.get("averaged_spectrogram_seeds", False))


@pytest.mark.e2e
@pytest.mark.tier1
def test_f14_t1_final_scorecard_beats_persistence_on_dalpha_sxr_impulse_suite(
    request: pytest.FixtureRequest,
) -> None:
    """F14-T1-2: Final v2 beats persistence across 4 impulse dimensions + logs Section 5.3 intermittency."""
    sc_path = _find_scorecard_path(request)
    doc = _support.read_json(sc_path)
    imp = doc["impulse"]
    for mod in ("dalpha", "sxr_upper", "sxr_lower"):
        m = imp[mod]
        v2_score = m.get("v2", m)
        pers = m.get("persistence")
        assert isinstance(pers, dict) and len(pers) > 0, (
            f"Missing required persistence baseline for impulse[{mod!r}] in {sc_path}"
        )
        # 1. Spike rate / count agreement (25 ms)
        assert "count_mae_25ms" in v2_score and "count_mae_25ms" in pers
        assert float(v2_score["count_mae_25ms"]) <= float(pers["count_mae_25ms"])
        # 2. Burst timing F1
        assert "burst_timing_f1" in v2_score and "burst_timing_f1" in pers
        assert float(v2_score["burst_timing_f1"]) >= float(pers["burst_timing_f1"])
        # 3. 95th-99th pct peak-amplitude distribution match
        for tag in ("amp_p95_ratio", "amp_p99_ratio"):
            assert tag in v2_score and tag in pers, f"Missing {tag!r} in {mod!r}"
            assert abs(float(v2_score[tag]) - 1.0) <= abs(float(pers[tag]) - 1.0) + 1e-6
        # 4. 1D SSIM contrast
        ssim_k = "ssim_1d_contrast" if "ssim_1d_contrast" in v2_score else "fastts_ssim_contrast"
        assert ssim_k in v2_score and ssim_k in pers, f"Missing 1D SSIM contrast in {mod!r}"
        assert float(v2_score[ssim_k]) >= float(pers[ssim_k])
        # 5. Section 5.3 multiscale intermittency: structure functions S_tau^(p) & flatness F_tau^(4)
        inter = v2_score.get("intermittency", v2_score)
        sf = _pick_first(inter, ("structure_functions", "s_tau_p", "structure_func"))
        flat = _pick_first(inter, ("flatness", "flatness_f4", "f_tau_4", "kurtosis"))
        assert sf is not None, f"Missing multiscale structure_functions S_tau^(p) for {mod!r}"
        assert flat is not None, f"Missing multiscale flatness/kurtosis F_tau^(4) for {mod!r}"
        _assert_finite_series(sf, f"impulse.{mod}.structure_functions")
        _assert_finite_series(flat, f"impulse.{mod}.flatness")


@pytest.mark.e2e
@pytest.mark.tier1
def test_f14_t1_40_signal_slow_nrmse_and_repeat_rate(request: pytest.FixtureRequest) -> None:
    """F14-T1-3: 40-signal median rollout NRMSE <= 0.061 and repeat_rate matches truth & avoids freeze."""
    sc_path = _find_scorecard_path(request)
    doc = _support.read_json(sc_path)
    slow = doc["slow"]
    assert float(slow["median_nrmse"]) <= _support.STAGE2R_BASELINE["r9_med_nrmse"]
    assert "repeat_rate" in slow, f"Missing required 'repeat_rate' in slow scorecard {sc_path}"
    rr = float(slow["repeat_rate"])
    assert 0.0 <= rr < 0.99
    assert "truth_repeat_rate" in slow, f"Missing required 'truth_repeat_rate' in slow scorecard {sc_path}"
    trr = float(slow["truth_repeat_rate"])
    assert math.isfinite(trr) and abs(rr - trr) < 0.35


@pytest.mark.e2e
@pytest.mark.tier1
def test_f14_t1_multi_shot_counterfactuals_artifact_verified(request: pytest.FixtureRequest) -> None:
    """F14-T1-4: Counterfactuals verify seed 0..3 equality and physical responses across NBI/gas/Ip."""
    cf_path = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "eval" / "counterfactuals.json",
            _support.V2_STORAGE_ROOT / "eval" / "counterfactual_summary.json",
        ]
    )
    if cf_path is None:
        require_v2_artifact("eval/counterfactuals.json", milestone="M6", request=request)
    doc = _support.read_json(cf_path)
    val_shots = set(_support.load_frozen_splits()["val"])

    nbi = doc.get("nbi") or doc.get("nbi_off_ss_sw")
    gas = doc.get("gas") or doc.get("gas_step")
    ip = doc.get("ip") or doc.get("ip_ramp")
    for name, sec in (("nbi", nbi), ("gas", gas), ("ip", ip)):
        assert isinstance(sec, dict), f"Missing counterfactual section {name!r} in {cf_path}"
        shots = sec.get("shots", [])
        assert len(shots) >= 3, f"Expected >=3 shots in counterfactual {name!r}, got {len(shots)}"
        for s_rec in shots:
            assert isinstance(s_rec, dict), f"Shot entry in {name!r} must be a metrics dict"
            assert int(s_rec["shot"]) in val_shots
            assert s_rec.get("seed_identical") is True or float(s_rec["max_seed_diff"]) <= 1e-6

    # Directional physics assertions
    assert any(float(s["ss_vs_sw_diff"]) > 0.0 for s in nbi["shots"])
    assert any(float(s["nbi_off_delta"]) != 0.0 for s in nbi["shots"])
    assert sum(float(s["ne_delta"]) > 0.0 for s in gas["shots"]) >= 2
    assert any(float(s["dalpha_delta"]) != 0.0 for s in gas["shots"])
    assert sum(float(s["ip_ramp_up_delta"]) > 0.0 for s in ip["shots"]) >= 2
    assert sum(float(s["ip_ramp_down_delta"]) < 0.0 for s in ip["shots"]) >= 2
    assert sum(float(s["q95_ramp_up_delta"]) < float(s["q95_ramp_down_delta"]) for s in ip["shots"]) >= 2


@pytest.mark.e2e
@pytest.mark.tier1
def test_f14_t1_secondary_tokamark_groups_2_to_4_vs_published(request: pytest.FixtureRequest) -> None:
    """F14-T1-5: Day-0 PUBLISHED TokaMark oracle valid; M6 TokaMark Groups 2-4 eval enforced at M6."""
    from tokamak_foundation_model.ignite.mast import tasks

    from .conftest import MILESTONE_ORDER, get_required_milestone_level

    # Day-0 verification of authoritative TokaMark task specs & PUBLISHED baselines
    g2_to_4 = [t for t in tasks.ALL_TASKS if t.startswith(("task_2-", "task_3-", "task_4-"))]
    assert len(g2_to_4) == 11
    for t in g2_to_4:
        pub = tasks.PUBLISHED[t]
        assert pub["tokamind_paper"] is not None and math.isfinite(float(pub["tokamind_paper"]))
        assert pub["gentoka"] is not None and math.isfinite(float(pub["gentoka"]))

    tm_path = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "eval" / "tokamark_eval.json",
            _support.V2_STORAGE_ROOT / "eval" / "tokamark_scores.json",
        ]
    )
    if tm_path is None and get_required_milestone_level(request.config) >= MILESTONE_ORDER["M6"]:
        require_v2_artifact("eval/tokamark_eval.json", milestone="M6", request=request)
    if tm_path is not None:
        doc = _support.read_json(tm_path)
        scores = doc.get("tasks", doc)
        for t in g2_to_4:
            assert t in scores, f"Missing TokaMark score for {t}"
            val = float(scores[t]["nrmse"] if isinstance(scores[t], dict) else scores[t])
            assert math.isfinite(val)


# ---------------------------------------------------------------------------
# Tier 2: Test Split Lock, task_4-5 Grid Conversion, CF Units, Seed, Missingness
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f14_t2_test_split_strictly_untouched_until_final_eval(request: pytest.FixtureRequest) -> None:
    """F14-T2-1: Tuning shots in scorecard, Phase-A report, and Phase-B split logs strictly exclude test shots."""
    sc_path = _find_scorecard_path(request)
    doc = _support.read_json(sc_path)
    test_shots = set(_support.load_frozen_splits()["test"])

    tuning_shots = doc.get("tuning_shots")
    assert isinstance(tuning_shots, list) and len(tuning_shots) > 0, (
        f"Scorecard {sc_path} must record non-empty 'tuning_shots' for split audit"
    )
    assert {int(s) for s in tuning_shots}.isdisjoint(test_shots)

    # Also cross-check Phase-A report and Phase-B run split manifests if present
    pa_path = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "eval" / "phase_a_report.json",
            _support.V2_STORAGE_ROOT / "phase_a_report.json",
        ]
    )
    if pa_path is not None:
        pa_doc = _support.read_json(pa_path)
        pa_shots = pa_doc.get("shots_used") or pa_doc.get("val_shots")
        assert isinstance(pa_shots, list) and len(pa_shots) > 0
        assert {int(s) for s in pa_shots}.isdisjoint(test_shots)

    runs_dir = _support.V2_STORAGE_ROOT / "runs"
    if runs_dir.is_dir():
        for sp in list(runs_dir.rglob("split_shots.json")) + list(runs_dir.rglob("splits.json")):
            sp_doc = _support.read_json(sp)
            for k in ("train", "val", "tuning", "shots_used"):
                if k in sp_doc:
                    assert {int(s) for s in sp_doc[k]}.isdisjoint(test_shots), f"Test leak in {sp}:{k}"


@pytest.mark.e2e
@pytest.mark.tier2
def test_f14_t2_task_4_5_0256ms_to_1024ms_linear_power_conversion(
    request: pytest.FixtureRequest,
) -> None:
    """F14-T2-2: 0.256 ms Mirnov spectrogram converts cleanly to (B,3,256,98) >=0 linear |FFT|^2."""
    tm = require_v2_module("tokamark_eval", milestone="M6", request=request)
    logpow = np.zeros((2, 3, 256, 96 * 4), dtype=np.float32)  # 4 frames = 100 ms
    out = np.asarray(tm.mirnov_25ms_to_task_4_5(logpow))
    assert out.shape == (2, 3, 256, 98)
    assert np.all(out >= 0.0) and np.isfinite(out).all()


@pytest.mark.e2e
@pytest.mark.tier2
def test_f14_t2_counterfactual_unknown_actuator_rejected(request: pytest.FixtureRequest) -> None:
    """F14-T2-3: Editing an unknown actuator name raises ValueError."""
    cf = require_v2_module("counterfactuals", milestone="M6", request=request)
    acts = np.zeros((24, 16), dtype=np.float32)
    with pytest.raises(ValueError):
        cf.apply_actuator_edit(acts, channel_names=["anb/ss_sum_power"], edits={"bogus_act": 0.0}, k0=4)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f14_t2_counterfactual_preserves_seed_frames_0_to_3(request: pytest.FixtureRequest) -> None:
    """F14-T2-4: Counterfactual actuator edit leaves seed frames 0..k0-1 identical."""
    cf = require_v2_module("counterfactuals", milestone="M6", request=request)
    acts = np.ones((24, 2), dtype=np.float32)
    edited = np.asarray(
        cf.apply_actuator_edit(
            acts,
            channel_names=["anb/ss_sum_power", "anb/sw_sum_power"],
            edits={"anb/ss_sum_power": 0.0},
            k0=4,
        )
    )
    np.testing.assert_array_equal(edited[:4], acts[:4])
    assert not np.array_equal(edited[4:], acts[4:])


@pytest.mark.e2e
@pytest.mark.tier2
def test_f14_t2_missing_diagnostic_scored_as_nan_not_zero(request: pytest.FixtureRequest) -> None:
    """F14-T2-5: Absent diagnostics in eval yield NaN NRMSE rather than fabricated 0."""
    ev2 = require_v2_module("eval_v2", milestone="M5", request=request)
    require_v2_script("v2_eval.py", milestone="M6", request=request)
    pred = {"thomson_scattering-t_e": np.zeros((120, 20), dtype=np.float32)}
    truth = {"thomson_scattering-t_e": np.full((120, 20), np.nan, dtype=np.float32)}
    res = ev2.score_slow_signals(pred, truth, present={"thomson_scattering-t_e": False})
    val = float(res["thomson_scattering-t_e"] if isinstance(res, dict) else res)
    assert math.isnan(val), f"Expected NaN NRMSE for absent diagnostic, got {val!r}"
