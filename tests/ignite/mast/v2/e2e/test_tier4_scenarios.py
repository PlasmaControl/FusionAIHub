"""Tier 4 — Real-World End-to-End Application Scenarios (T4-S1 .. T4-S7)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from . import _support
from .conftest import require_packages, require_v2_artifact, require_v2_module, require_v2_script


@pytest.mark.e2e
@pytest.mark.tier4
def test_t4_s1_full_shot_25ms_encode_decode_multimodal_and_missingness(
    request: pytest.FixtureRequest,
) -> None:
    """T4-S1: Multi-shot encode->decode across complete (23403), partial (11789/11766), short (11806), RGB (19385)."""
    import torch

    require_packages("zarr", "h5py")
    tb = require_v2_module("timebase", milestone="M1", request=request)
    act = require_v2_module("actuators", milestone="M1", request=request)
    fc = require_v2_module("fixed_codecs", milestone="M1", request=request)
    cache_dir = require_v2_artifact("cache", milestone="M3", request=request, non_empty_dir=True)

    # Load cached multi-modal representations for canonical shots covering all edge regimes
    shots = (_support.SHOT_FULL, _support.SHOT_CC_ONLY, _support.SHOT_NO_ANB_NO_MIRNOV, _support.SHOT_SHORT_14, _support.SHOT_CAMERA_OK)
    bundle = fc.fit_fixed_codec_bundle(
        train_shots=[_support.SHOT_FULL, _support.SHOT_CC_ONLY],
        cache_v1_dir=_support.CACHE_V1_ROOT,
        max_shots=2,
    )
    for shot_id in shots:
        pt = cache_dir / f"{shot_id}.pt"
        assert pt.is_file(), f"Missing cached shot {shot_id}"
        entry = torch.load(pt, map_location="cpu", weights_only=False)
        assert torch.isfinite(entry["actuators"].float()).all()
        live = np.asarray(entry.get("live_mask", entry.get("live")), dtype=np.float32)
        assert live.shape[0] >= 24
        grouped_slice = {
            m: np.asarray(entry["codes"][m][:2])
            for m in ("efit_scalars", "efit_shape_psi", "thomson_te", "thomson_ne", "magnetics_slow")
            if m in entry["codes"]
        }
        decoded = bundle.decode_to_signals(grouped_slice, n_frames=2)
        assert "summary-ip" in decoded
    assert tb.DT_FRAME_S == pytest.approx(0.025) and act is not None


@pytest.mark.e2e
@pytest.mark.tier4
def test_t4_s2_phase_a_codec_gate_and_visual_review_pipeline(
    request: pytest.FixtureRequest,
) -> None:
    """T4-S2: Full Phase-A gate report, plots, Section 5.1 Mirnov v4 config, test-split lock & human pause."""
    import torch

    from tokamak_foundation_model.ignite.config import SpectroCodecConfig

    require_v2_script("v2_phase_a_report.py", milestone="M2", request=request)
    report_path = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "eval" / "phase_a_report.json",
            _support.V2_STORAGE_ROOT / "phase_a_report.json",
            _support.V2_STORAGE_ROOT / "eval" / "phase_a_gate.json",
        ]
    )
    if report_path is None:
        require_v2_artifact("eval/phase_a_report.json", milestone="M2", request=request)
    plots_dir = require_v2_artifact("plots", milestone="M2", request=request, non_empty_dir=True)
    status_path = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "gate_status.json",
            _support.V2_STORAGE_ROOT / "eval" / "gate_status.json",
        ]
    )
    assert status_path is not None
    report = _support.read_json(report_path)
    raw_shots = report.get("shots_used") if "shots_used" in report else report.get("val_shots")
    assert isinstance(raw_shots, list) and len(raw_shots) > 0, (
        f"Phase-A report {report_path} must record non-empty 'shots_used' or 'val_shots'"
    )
    test_shots = set(_support.load_frozen_splits()["test"])
    assert {int(s) for s in raw_shots}.isdisjoint(test_shots)

    codecs_sec = report.get("codecs", {})
    fastts_sec = report.get("fastts_gate", {})
    for mod in ("mirnov_omv", "mirnov_cc", "dalpha", "sxr_upper", "sxr_lower"):
        entry = report.get(mod) or codecs_sec.get(mod) or fastts_sec.get(mod)
        assert isinstance(entry, dict) and len(entry) > 0, f"Missing {mod!r} in {report_path}"
        candidates = [entry] + [
            entry[k] for k in ("winner_metrics", "arm_a", "arm_b", "A", "B") if isinstance(entry.get(k), dict)
        ]
        valid_c = [c for c in candidates if "collapsed" in c and "n_distinct_codes" in c]
        assert valid_c and all(c["collapsed"] is False and int(c["n_distinct_codes"]) >= 8 for c in valid_c)

    for probe in ("omv", "cc"):
        ckpt_path = _support.find_first_existing(
            [
                _support.V2_STORAGE_ROOT / "codecs" / f"mirnov_{probe}" / "best.pt",
                _support.V2_STORAGE_ROOT / "codecs" / f"mirnov_{probe}" / "codec_final.pt",
            ]
        )
        assert ckpt_path is not None, f"Missing trained mirnov_{probe} checkpoint"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("cfg") or ckpt.get("config")
        if isinstance(cfg, dict):
            cfg = SpectroCodecConfig(**{k: v for k, v in cfg.items() if k in SpectroCodecConfig.__dataclass_fields__})
        assert cfg.patch_f == 4 and cfg.patch_t == 32 and cfg.band_pool == 0
        assert cfg.refine_depth == 6 and cfg.refine_dilated is True
        assert cfg.gain_shape is False and cfg.consistency_weight == pytest.approx(0.0)
        assert cfg.discriminator == "multiscale" and cfg.adv_warmup_steps == 1500
        assert cfg.mask_missing is True

    all_plots = list(plots_dir.rglob("*.png")) + list(plots_dir.rglob("*.pdf"))
    assert len(all_plots) >= 4
    assert any("mirnov" in p.name.lower() or "omv" in p.name.lower() or "cc" in p.name.lower() for p in all_plots)
    assert any(k in p.name.lower() for p in all_plots for k in ("dalpha", "sxr", "fastts"))


@pytest.mark.e2e
@pytest.mark.tier4
def test_t4_s3_600ms_live_masked_rollout_and_physical_ckpt_selection(
    request: pytest.FixtureRequest,
) -> None:
    """T4-S3: 24-frame (k0=4, n_predict=20) rollout with Section 5.2 config & physical ckpt selection."""
    runs_dir = require_v2_artifact("runs", milestone="M5", request=request, non_empty_dir=True)
    eval_v2 = require_v2_module("eval_v2", milestone="M5", request=request)
    b3_dirs = [p for p in sorted(runs_dir.iterdir()) if p.is_dir() and "b3" in p.name.lower()]
    if not b3_dirs:
        require_v2_artifact("runs/b3_rollout", milestone="M5", request=request)
    b3_dir = b3_dirs[0]
    cfg = _support.read_json(b3_dir / "config.json")
    assert 8 <= int(cfg["rollout_horizon"]) <= 16
    assert float(cfg["ss_final_frac"]) == pytest.approx(0.75)
    assert int(cfg["snapshot_every"]) == 1000
    cfg_bm = str(cfg.get("best_metric") or "").strip().lower()
    assert cfg_bm and cfg_bm not in ("masked", "masked_val_loss", "val_loss", "gen")
    snap = _support.find_first_existing([b3_dir / "snapshot_eval.json", b3_dir / "physical_selection.json"])
    assert snap is not None
    snap_doc = _support.read_json(snap)
    snap_metric = str(snap_doc.get("selection_metric") or snap_doc.get("best_metric") or "").strip().lower()
    assert snap_metric and snap_metric not in (
        "masked",
        "val_loss",
        "masked_val_loss",
        "gen",
    )
    step_ckpts = sorted(b3_dir.glob("dynamics_step*.pt"))
    assert step_ckpts, f"Expected dynamics_step*.pt snapshots every 1,000 steps in {b3_dir}"
    snapshots = snap_doc.get("snapshots")
    if isinstance(snapshots, list) and snapshots:
        steps = sorted(int(s["step"]) for s in snapshots if isinstance(s, dict) and "step" in s)
        pos_steps = [st for st in steps if st > 0]
        assert pos_steps and any(st > 0 and st % 1000 == 0 for st in pos_steps)
        assert all(st % 1000 == 0 for st in pos_steps)
        if len(pos_steps) >= 2:
            diffs = [b - a for a, b in zip(pos_steps, pos_steps[1:])]
            assert all(d > 0 and d % 1000 == 0 for d in diffs)
    ckpt = _support.find_first_existing(
        [
            b3_dir / "best_physical.pt",
            b3_dir / "dynamics_best.pt",
            b3_dir / "best.pt",
            b3_dir / "dynamics_latest.pt",
            b3_dir / "last.pt",
        ]
    )
    assert ckpt is not None
    for shot_id in (_support.SHOT_SHORT_14, 23503):
        res = eval_v2.rollout_val_shot(ckpt_path=ckpt, shot=shot_id, k0=4, horizon=20)
        assert res["seed_match"] is True
        assert int(res["n_frames"]) == 24
        assert float(res["temperature"]) == pytest.approx(1.0)
        assert float(res["gate"]) == pytest.approx(0.0)
        assert int(res["consensus_n"]) == 1
        if "per_modality_gumbel" in res and res["per_modality_gumbel"] is not None:
            pmg = res["per_modality_gumbel"]
            assert isinstance(pmg, dict) and len(pmg) > 0
            assert all(math.isfinite(float(v)) and float(v) >= 0.0 for v in pmg.values())
            assert any(float(v) > 0.0 for v in pmg.values())
        elif isinstance(res.get("gumbel"), dict):
            pmg = res["gumbel"]
            assert len(pmg) > 0
            assert all(math.isfinite(float(v)) and float(v) >= 0.0 for v in pmg.values())
            assert any(float(v) > 0.0 for v in pmg.values())
        else:
            assert "gumbel" in res and float(res["gumbel"]) == pytest.approx(3.0)
        assert not bool(res.get("used_mean_coords", False))
        assert not bool(res.get("averaged_spectrogram_seeds", False))


def _load_cf_category(request: pytest.FixtureRequest, keys: tuple[str, ...]) -> tuple[dict, set[int]]:
    cf_path = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "eval" / "counterfactuals.json",
            _support.V2_STORAGE_ROOT / "eval" / "counterfactual_summary.json",
        ]
    )
    if cf_path is None:
        require_v2_artifact("eval/counterfactuals.json", milestone="M6", request=request)
    doc = _support.read_json(cf_path)
    sec = None
    for k in keys:
        if k in doc:
            sec = doc[k]
            break
    assert isinstance(sec, dict), f"Missing counterfactual section {keys} in {cf_path}"
    val_shots = set(_support.load_frozen_splits()["val"])
    return sec, val_shots


@pytest.mark.e2e
@pytest.mark.tier4
def test_t4_s4_counterfactual_nbi_off_and_ss_vs_sw_toggle(
    request: pytest.FixtureRequest,
) -> None:
    """T4-S4: Counterfactual NBI-off & SS vs SW beam toggle across >=3 held-out val shots."""
    require_v2_script("v2_counterfactuals.py", milestone="M6", request=request)
    nbi, val_shots = _load_cf_category(request, ("nbi", "nbi_off_ss_sw"))
    shots = nbi.get("shots", [])
    assert len(shots) >= 3
    for s_rec in shots:
        assert isinstance(s_rec, dict)
        assert int(s_rec["shot"]) in val_shots
        assert s_rec.get("seed_identical") is True or float(s_rec["max_seed_diff"]) <= 1e-6
    assert any(float(s["nbi_off_delta"]) != 0.0 for s in shots)
    assert any(float(s["ss_vs_sw_diff"]) > 0.0 for s in shots)


@pytest.mark.e2e
@pytest.mark.tier4
def test_t4_s5_counterfactual_gas_injection_step(request: pytest.FixtureRequest) -> None:
    """T4-S5: Counterfactual gas step across >=3 held-out val shots shifts density & D-alpha response."""
    require_v2_script("v2_counterfactuals.py", milestone="M6", request=request)
    gas, val_shots = _load_cf_category(request, ("gas", "gas_step"))
    shots = gas.get("shots", [])
    assert len(shots) >= 3
    for s_rec in shots:
        assert isinstance(s_rec, dict)
        assert int(s_rec["shot"]) in val_shots
        assert s_rec.get("seed_identical") is True or float(s_rec["max_seed_diff"]) <= 1e-6
    assert sum(float(s["ne_delta"]) > 0.0 for s in shots) >= 2
    assert any(float(s["dalpha_delta"]) != 0.0 for s in shots)


@pytest.mark.e2e
@pytest.mark.tier4
def test_t4_s6_counterfactual_plasma_current_ip_ramp(request: pytest.FixtureRequest) -> None:
    """T4-S6: Counterfactual I_p ramp across >=3 held-out val shots tracks summary-ip & inverse q95."""
    require_v2_script("v2_counterfactuals.py", milestone="M6", request=request)
    ip, val_shots = _load_cf_category(request, ("ip", "ip_ramp"))
    shots = ip.get("shots", [])
    assert len(shots) >= 3
    for s_rec in shots:
        assert isinstance(s_rec, dict)
        assert int(s_rec["shot"]) in val_shots
        assert s_rec.get("seed_identical") is True or float(s_rec["max_seed_diff"]) <= 1e-6
    assert sum(float(s["ip_ramp_up_delta"]) > 0.0 for s in shots) >= 2
    assert sum(float(s["ip_ramp_down_delta"]) < 0.0 for s in shots) >= 2
    assert sum(float(s["q95_ramp_up_delta"]) < float(s["q95_ramp_down_delta"]) for s in shots) >= 2


@pytest.mark.e2e
@pytest.mark.tier4
def test_t4_s7_full_evaluation_scorecard_and_tokamark_benchmark_pipeline(
    request: pytest.FixtureRequest,
) -> None:
    """T4-S7: Final scorecard beats persistence/stage2r (incl. Sec 5.3 metrics), TokaMark Groups 2-4 finite."""
    from tokamak_foundation_model.ignite.mast import baselines, tasks

    require_v2_script("v2_eval.py", milestone="M6", request=request)
    require_v2_script("v2_tokamark_eval.py", milestone="M6", request=request)
    sc_path = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "eval" / "final_scorecard.json",
            _support.V2_STORAGE_ROOT / "eval" / "scorecard.json",
        ]
    )
    tm_path = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "eval" / "tokamark_eval.json",
            _support.V2_STORAGE_ROOT / "eval" / "tokamark_scores.json",
        ]
    )
    if sc_path is None:
        require_v2_artifact("eval/final_scorecard.json", milestone="M6", request=request)
    if tm_path is None:
        require_v2_artifact("eval/tokamark_eval.json", milestone="M6", request=request)

    sc = _support.read_json(sc_path)
    tm = _support.read_json(tm_path)
    mirnov = sc.get("mirnov") or sc
    assert float(mirnov["omv"]["rollout"]["f1"]) > _support.STAGE2R_BASELINE["r9_omv_f1"]
    assert float(mirnov["cc"]["rollout"]["f1"]) > _support.STAGE2R_BASELINE["r9_cc_f1"]
    for probe in ("omv", "cc"):
        sec = mirnov[probe]
        roll = sec.get("rollout", sec)
        diag_fd = roll.get("diag_fd", roll.get("diag_log_fas_fd"))
        assert diag_fd is not None and math.isfinite(float(diag_fd)) and float(diag_fd) >= 0.0
        lb = sec.get("diag_fd_lower_bound", sec.get("train_test_diag_fd", sec.get("lower_bound")))
        if lb is None:
            lb = roll.get("diag_fd_lower_bound", roll.get("train_test_diag_fd", roll.get("lower_bound")))
        assert lb is not None and math.isfinite(float(lb)) and float(lb) >= 0.0
        crps_avg = roll.get("crps_avg", roll.get("ms_crps_avg", roll.get("multiscale_crps_avg")))
        crps_max = roll.get("crps_max", roll.get("ms_crps_max", roll.get("multiscale_crps_max")))
        vs_05 = roll.get("vs_05", roll.get("variogram_score_05", roll.get("standardized_vs_05")))
        assert crps_avg is not None and math.isfinite(float(crps_avg))
        assert crps_max is not None and math.isfinite(float(crps_max))
        assert vs_05 is not None and math.isfinite(float(vs_05))
        kad = roll.get("jtfs_kad", roll.get("morlet_kad", roll.get("scattering_kad")))
        if kad is not None:
            assert math.isfinite(float(kad))

    inf = sc.get("inference") or mirnov.get("inference")
    assert isinstance(inf, dict)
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

    assert "impulse" in sc and isinstance(sc["impulse"], dict)
    for mod in ("dalpha", "sxr_upper", "sxr_lower"):
        m = sc["impulse"][mod]
        v2_score = m.get("v2", m)
        pers = m["persistence"]
        assert float(v2_score["count_mae_25ms"]) <= float(pers["count_mae_25ms"])
        assert float(v2_score["burst_timing_f1"]) >= float(pers["burst_timing_f1"])
        inter = v2_score.get("intermittency", v2_score)
        assert any(k in inter for k in ("structure_functions", "s_tau_p", "structure_func"))
        assert any(k in inter for k in ("flatness", "flatness_f4", "f_tau_4", "kurtosis"))

    assert float(sc["slow"]["median_nrmse"]) <= _support.STAGE2R_BASELINE["r9_med_nrmse"]

    scores = tm.get("tasks", tm)
    for t in [x for x in tasks.ALL_TASKS if x.startswith(("task_2-", "task_3-", "task_4-"))]:
        val = float(scores[t]["nrmse"] if isinstance(scores[t], dict) else scores[t])
        assert math.isfinite(val)

    assert baselines.scoring_code_sha256() == _support.SCORING_CODE_SHA256
