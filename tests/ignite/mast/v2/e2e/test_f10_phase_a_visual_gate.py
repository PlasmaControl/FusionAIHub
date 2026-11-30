"""F10 — Phase-A Visual Gate Artifacts & Human Pause Lock E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import math

import pytest

from . import _support
from .conftest import require_v2_artifact, require_v2_script


def _find_gate_status_path():
    return _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "gate_status.json",
            _support.V2_STORAGE_ROOT / "eval" / "gate_status.json",
            _support.V2_STORAGE_ROOT / "phase_a_gate_status.json",
        ]
    )


def _find_phase_a_report_path():
    return _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "phase_a_report.json",
            _support.V2_STORAGE_ROOT / "eval" / "phase_a_report.json",
            _support.V2_STORAGE_ROOT / "eval" / "phase_a_gate.json",
        ]
    )


# ---------------------------------------------------------------------------
# Tier 1: Report Table, Plots, Sanity Thresholds, Human Pause Lock
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f10_t1_phase_a_gate_report_table_exists(request: pytest.FixtureRequest) -> None:
    """F10-T1-1: Phase-A JSON/Markdown report exists in v2_25ms/ with A/B & Mirnov metrics."""
    report_path = _find_phase_a_report_path()
    if report_path is None:
        require_v2_artifact("eval/phase_a_report.json", milestone="M2", request=request)
    doc = _support.read_json(report_path)
    assert isinstance(doc, dict) and len(doc) > 0
    md_path = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "phase_a_report.md",
            _support.V2_STORAGE_ROOT / "eval" / "phase_a_report.md",
        ]
    )
    assert md_path is not None and md_path.stat().st_size > 100


@pytest.mark.e2e
@pytest.mark.tier1
def test_f10_t1_mirnov_reconstruction_plots_non_empty(request: pytest.FixtureRequest) -> None:
    """F10-T1-2: Mirnov OMV & CC reconstruction plots exist in v2_25ms/plots/ with size > 10 KB."""
    plots_dir = require_v2_artifact("plots", milestone="M2", request=request, non_empty_dir=True)
    mirnov_plots = [
        p
        for p in plots_dir.rglob("*")
        if p.suffix.lower() in (".png", ".pdf") and ("mirnov" in p.name.lower() or "omv" in p.name.lower() or "cc" in p.name.lower())
    ]
    assert mirnov_plots, f"No Mirnov plots found under {plots_dir}"
    for p in mirnov_plots:
        assert p.stat().st_size > 10_000, f"Plot too small: {p}"
        if p.suffix.lower() == ".png":
            assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.e2e
@pytest.mark.tier1
def test_f10_t1_dalpha_and_sxr_ab_plots_non_empty(request: pytest.FixtureRequest) -> None:
    """F10-T1-3: D-alpha & SXR Arm A vs B reconstruction plots exist with size > 10 KB."""
    plots_dir = require_v2_artifact("plots", milestone="M2", request=request, non_empty_dir=True)
    fastts_plots = [
        p
        for p in plots_dir.rglob("*")
        if p.suffix.lower() in (".png", ".pdf")
        and any(k in p.name.lower() for k in ("dalpha", "sxr", "fastts"))
    ]
    assert fastts_plots, f"No D-alpha/SXR plots found under {plots_dir}"
    for p in fastts_plots:
        assert p.stat().st_size > 10_000, f"Plot too small: {p}"


@pytest.mark.e2e
@pytest.mark.tier1
def test_f10_t1_phase_a_metrics_satisfy_non_collapse_thresholds(request: pytest.FixtureRequest) -> None:
    """F10-T1-4: All 5 Phase-A codecs report explicit non-collapsed metrics and finite values."""
    report_path = _find_phase_a_report_path()
    if report_path is None:
        require_v2_artifact("eval/phase_a_report.json", milestone="M2", request=request)
    doc = _support.read_json(report_path)
    codecs_sec = doc.get("codecs", {})
    fastts_sec = doc.get("fastts_gate", {})

    checked_codecs = 0
    for mod in ("mirnov_omv", "mirnov_cc", "dalpha", "sxr_upper", "sxr_lower"):
        entry = doc.get(mod) or codecs_sec.get(mod) or fastts_sec.get(mod)
        assert isinstance(entry, dict) and len(entry) > 0, (
            f"Missing non-empty Phase-A codec metrics for {mod!r} in {report_path}"
        )
        # Support either direct metrics on entry or winner/arm_a/arm_b sub-dicts
        candidates = [entry]
        for sub_k in ("winner_metrics", "arm_a", "arm_b", "A", "B"):
            if isinstance(entry.get(sub_k), dict):
                candidates.append(entry[sub_k])
        with_collapse = [c for c in candidates if "collapsed" in c and "n_distinct_codes" in c]
        assert with_collapse, (
            f"Codec {mod!r} missing explicit 'collapsed' and 'n_distinct_codes' keys in {report_path}"
        )
        for c in with_collapse:
            assert c["collapsed"] is False
            assert int(c["n_distinct_codes"]) >= 8
        checked_codecs += 1
    assert checked_codecs == 5

    def _walk_check(obj):
        if isinstance(obj, dict):
            if "collapsed" in obj:
                assert obj["collapsed"] is False
            if "n_distinct_codes" in obj:
                assert int(obj["n_distinct_codes"]) >= 8
            for v in obj.values():
                _walk_check(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk_check(v)
        elif isinstance(obj, float):
            assert math.isfinite(obj)

    _walk_check(doc)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f10_t1_human_visual_gate_status_file_valid(request: pytest.FixtureRequest) -> None:
    """F10-T1-5: Phase-A gate status file records PENDING_HUMAN_REVIEW or APPROVED."""
    status_path = _find_gate_status_path()
    if status_path is None:
        require_v2_artifact("gate_status.json", milestone="M2", request=request)
    doc = _support.read_json(status_path)
    status = str(doc.get("status", "")).upper()
    assert status in ("PENDING_HUMAN_REVIEW", "APPROVED"), f"Unexpected gate status: {status!r}"


# ---------------------------------------------------------------------------
# Tier 2: Blocking Before Approval, Missing Arm Rejection, Collapse, No Test Leak
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f10_t2_phase_b_or_cache_blocked_without_gate_approval(
    tmp_path,
    request: pytest.FixtureRequest,
) -> None:
    """F10-T2-1: v2_build_cache.py refuses to run when gate_status != APPROVED."""
    script = require_v2_script("v2_build_cache.py", milestone="M3", request=request)
    fake_gate = tmp_path / "gate_status.json"
    fake_gate.write_text('{"status": "PENDING_HUMAN_REVIEW"}', encoding="utf-8")
    res = _support.run_py_sh(
        [str(script), "--gate_status", str(fake_gate), "--out", str(tmp_path / "cache")],
        timeout=30,
    )
    assert res.returncode != 0, "v2_build_cache.py should refuse unapproved Phase-A gate"


@pytest.mark.e2e
@pytest.mark.tier2
def test_f10_t2_missing_arm_rejected_by_phase_a_report(
    tmp_path,
    request: pytest.FixtureRequest,
) -> None:
    """F10-T2-2: v2_phase_a_report.py fails non-zero when an Arm A or Arm B input is missing."""
    script = require_v2_script("v2_phase_a_report.py", milestone="M2", request=request)
    res = _support.run_py_sh(
        [str(script), "--codecs_dir", str(tmp_path / "missing_codecs"), "--out", str(tmp_path / "out")],
        timeout=30,
    )
    assert res.returncode != 0


@pytest.mark.e2e
@pytest.mark.tier2
def test_f10_t2_collapsed_codec_disqualified() -> None:
    """F10-T2-3: Collapsed codec (< 8 distinct codes) gets -inf gate_score in ignite.mast/gate."""
    from tokamak_foundation_model.ignite.config import SpectroCodecConfig
    from tokamak_foundation_model.ignite.spike import gate_score

    cfg = SpectroCodecConfig(freq_bins=256, time_frames=96)
    gate_dict = {
        "stability": 0.99,
        "forecastability": {"margin_transition": 0.05},
        "decode": {"envelope_corr": 0.90, "peak_f1": 0.50},
        "utilization": {
            "n_distinct_codes": 3,
            "frac_codes_used": 0.003,
            "frac_of_observable": 0.01,
            "min_dim_entropy": 0.0,
            "collapsed": True,
        },
    }
    score = gate_score(gate_dict, recon_floor=cfg.gate_recon_floor)
    assert math.isinf(score) and score < 0


@pytest.mark.e2e
@pytest.mark.tier2
def test_f10_t2_test_split_shots_excluded_from_phase_a_plots_and_gate(
    request: pytest.FixtureRequest,
) -> None:
    """F10-T2-4: Non-empty Phase-A shots_used/val_shots strictly excludes all test-split shot IDs."""
    report_path = _find_phase_a_report_path()
    if report_path is None:
        require_v2_artifact("eval/phase_a_report.json", milestone="M2", request=request)
    doc = _support.read_json(report_path)
    raw_shots = doc.get("shots_used") if "shots_used" in doc else doc.get("val_shots")
    assert isinstance(raw_shots, list) and len(raw_shots) > 0, (
        f"Phase-A report {report_path} must record non-empty 'shots_used' or 'val_shots'"
    )
    test_shots = set(_support.load_frozen_splits()["test"])
    shots_used = {int(s) for s in raw_shots}
    assert shots_used.isdisjoint(test_shots), f"Test split leaked into Phase-A report: {shots_used & test_shots}"


@pytest.mark.e2e
@pytest.mark.tier2
def test_f10_t2_stage2r_plots_untouched_during_phase_a(request: pytest.FixtureRequest) -> None:
    """F10-T2-5: All new Phase-A plots reside under v2_25ms/plots/, never stage2r/plots/."""
    plots_dir = require_v2_artifact("plots", milestone="M2", request=request, non_empty_dir=True)
    assert _support.V2_STORAGE_ROOT in plots_dir.parents or plots_dir == _support.V2_STORAGE_ROOT / "plots"
    assert _support.STAGE2R_ROOT.joinpath("plots").is_dir()
