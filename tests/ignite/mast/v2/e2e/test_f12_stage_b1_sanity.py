"""F12 — Phase-B Stage B1 (d512x12) Sanity Run E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import csv
import json
import math

import pytest

from . import _support
from .conftest import gate_or_fail, require_v2_artifact, require_v2_module, require_v2_script


def _find_b1_run_dir(request: pytest.FixtureRequest):
    runs_dir = require_v2_artifact("runs", milestone="M4", request=request, non_empty_dir=True)
    for name in ("b1_d512L12", "stage_b1", "b1"):
        cand = runs_dir / name
        if cand.is_dir():
            return cand
    # Fallback: any run directory containing d512 / b1 in name
    for p in sorted(runs_dir.iterdir()):
        if p.is_dir() and ("b1" in p.name.lower() or "512" in p.name.lower()):
            return p
    require_v2_artifact("runs/b1_d512L12", milestone="M4", request=request)
    return None


_CANONICAL_V2_MODALITIES = (
    "mirnov_omv",
    "mirnov_cc",
    "dalpha",
    "sxr_upper",
    "sxr_lower",
    "camera_rgb",
    "efit_scalars",
    "efit_shape_psi",
    "thomson_te",
    "thomson_ne",
    "magnetics_slow",
)


def _extract_cfg_modality_names(cfg: dict) -> list[str]:
    mods = cfg.get("modalities")
    names: list[str] = []
    if isinstance(mods, (list, tuple)):
        for m in mods:
            if isinstance(m, str) and m.strip():
                names.append(m.strip())
            elif isinstance(m, dict) and str(m.get("name", "")).strip():
                names.append(str(m["name"]).strip())
            elif isinstance(m, (list, tuple)) and len(m) > 0 and str(m[0]).strip():
                names.append(str(m[0]).strip())
    return names if names else list(_CANONICAL_V2_MODALITIES)


def _resolve_cfg_mod_weights(cfg: dict) -> dict[str, float]:
    from pathlib import Path

    parsed: dict | None = None
    raw = cfg.get("mod_weights")
    if isinstance(raw, dict) and raw:
        parsed = raw
    else:
        mw_json = cfg.get("mod_weights_json")
        if isinstance(mw_json, dict) and mw_json:
            parsed = mw_json
        elif isinstance(mw_json, str) and mw_json.strip():
            s = mw_json.strip()
            if s.startswith("{"):
                loaded = json.loads(s)
            else:
                p = Path(s)
                if not p.is_absolute():
                    p = _support.REPO_ROOT / p
                loaded = _support.read_json(p)
            if isinstance(loaded, dict):
                parsed = loaded
    if not isinstance(parsed, dict) or not parsed:
        return {}
    given = {str(k): float(v) for k, v in parsed.items() if not str(k).startswith("_")}
    if not given:
        return {}
    names = _extract_cfg_modality_names(cfg)
    all_names = list(names) + [k for k in given if k not in names]
    return {name: float(given.get(name, 1.0)) for name in all_names}


# ---------------------------------------------------------------------------
# Tier 1: Architecture Flags, FSQ & Camera gen_ce Learnability, Live & Absent Masking, Weights
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f12_t1_stage_b1_architecture_and_flags_contract(request: pytest.FixtureRequest) -> None:
    """F12-T1-1: Stage B1 config enforces d512x12, k0=4, n_predict=20, max_frames=24, Sec 5.2 flags & Mirnov share."""
    b1_dir = _find_b1_run_dir(request)
    cfg_path = b1_dir / "config.json"
    assert cfg_path.is_file(), f"Missing {cfg_path}"
    cfg = _support.read_json(cfg_path)
    assert int(cfg["d_model"]) == 512
    assert int(cfg["depth"]) == 12
    assert int(cfg["k0_seed"]) == 4
    assert int(cfg["n_predict"]) == 20
    assert int(cfg["max_frames"]) == 24
    assert cfg.get("use_live") is True
    assert cfg.get("mask_absent") is True

    weights = _resolve_cfg_mod_weights(cfg)
    assert weights, f"Missing resolved mod_weights / mod_weights_json in {cfg_path}"
    assert "mirnov_omv" in weights and "mirnov_cc" in weights
    total_w = sum(weights.values())
    assert total_w > 0.0
    mirnov_share = (weights["mirnov_omv"] + weights["mirnov_cc"]) / total_w
    assert mirnov_share >= 0.50, f"Expected Mirnov >= 50% training weight share, got {mirnov_share:.3f}"

    assert float(cfg["ss_final_frac"]) == pytest.approx(0.75)
    assert int(cfg["ss_ramp_steps"]) == 2000
    assert not bool(cfg.get("block_forcing", False))
    assert float(cfg.get("gen_mask_p", 0.0) or 0.0) == pytest.approx(0.0)
    assert float(cfg["lr"]) == pytest.approx(1e-3)
    assert int(cfg["warmup_steps"]) == 100
    assert float(cfg["min_lr_ratio"]) == pytest.approx(1.0)
    assert float(cfg["beta2"]) == pytest.approx(0.9)
    assert float(cfg["weight_decay"]) == pytest.approx(0.01)
    assert bool(cfg["wd_exclude_norms"]) is True
    assert float(cfg["dropout"]) == pytest.approx(0.1)
    assert float(cfg["grad_clip"]) == pytest.approx(1.0)
    assert int(cfg["snapshot_every"]) == 1000


@pytest.mark.e2e
@pytest.mark.tier1
def test_f12_t1_fsq_gen_ce_below_30pct_uniform(request: pytest.FixtureRequest) -> None:
    """F12-T1-2: Stage B1 camera_rgb gen_ce < 30% ln(1001) & FSQ modalities improve >=0.20 nats below CE_pos."""
    b1_dir = _find_b1_run_dir(request)
    log_csv = b1_dir / "train_log.csv"
    assert log_csv.is_file(), f"Missing {log_csv} in {b1_dir} (required for step-1000 baseline)"
    with open(log_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) > 0, f"Empty {log_csv}"

    step_1000_row: dict[str, str] | None = None
    for row in rows:
        raw_step = (row.get("step") or "").strip()
        if not raw_step:
            continue
        try:
            if float(raw_step) == 1000.0:
                step_1000_row = row
                break
        except ValueError:
            continue
    assert step_1000_row is not None, f"Missing step == 1000 validation snapshot row in {log_csv}"

    metrics_json = _support.find_first_existing(
        [b1_dir / "val_metrics.json", b1_dir / "final_metrics.json", b1_dir / "summary.json"]
    )
    doc = _support.read_json(metrics_json) if metrics_json is not None else None
    final_row = rows[-1]

    def _gen_ce_from_json(payload: dict, mod: str, src_path) -> float:
        val = payload.get(f"gen_ce/{mod}")
        if val is None:
            gen_ce_sec = payload.get("gen_ce")
            if isinstance(gen_ce_sec, dict):
                val = gen_ce_sec.get(mod)
        assert val is not None, f"Missing gen_ce metric for {mod!r} in {src_path}"
        fval = float(val)
        assert math.isfinite(fval), f"Non-finite gen_ce for {mod!r} in {src_path}: {val!r}"
        return fval

    def _gen_ce_from_csv_row(row: dict[str, str], mod: str, row_label: str) -> float:
        exact_key = f"gen_ce/{mod}"
        col: str | None = exact_key if row.get(exact_key) not in ("", None) else None
        if col is None:
            matched_keys = [
                k
                for k in row
                if "gen_ce" in k
                and (k.endswith(f"/{mod}") or k.endswith(f"_{mod}"))
                and row[k] not in ("", None)
            ]
            assert matched_keys, f"Missing gen_ce column for {mod!r} in {row_label} of {log_csv}"
            col = matched_keys[0]
        fval = float(row[col])
        assert math.isfinite(fval), f"Non-finite {col}={row[col]!r} in {row_label} of {log_csv}"
        return fval

    def _final_gen_ce(mod: str) -> float:
        if doc is not None:
            return _gen_ce_from_json(doc, mod, metrics_json)
        return _gen_ce_from_csv_row(final_row, mod, f"final row (step={final_row.get('step', '?')})")

    # VideoCodec has low per-position baseline CE_pos (~2.67), so < 30% of ln(1001) applies directly.
    cam_threshold = 0.30 * math.log(1001.0)  # 2.0726
    cam_val = _final_gen_ce("camera_rgb")
    assert cam_val < cam_threshold, (
        f"camera_rgb gen_ce={cam_val:.4f} >= {cam_threshold:.4f} (30% of ln(1001))"
    )

    # High-rate FSQ codecs (vocab=1000) have Phase-A CE_pos ~6.71-6.82 nats; verify meaningful
    # reduction below CE_pos, below uniform ln(1000)=6.908, and >=0.20 nat drop vs step 1000.
    uniform_fsq_ce = math.log(1000.0)
    fsq_thresholds: dict[str, float] = {
        "mirnov_omv": 5.85,
        "mirnov_cc": 6.10,
        "dalpha": 6.30,
        "sxr_upper": 6.30,
        "sxr_lower": 6.30,
    }
    min_snapshot_drop = 0.20
    checked_fsq = 0
    for mod, mod_thresh in fsq_thresholds.items():
        final_val = _final_gen_ce(mod)
        assert final_val < uniform_fsq_ce and final_val < 6.30 and final_val < mod_thresh, (
            f"{mod} final gen_ce={final_val:.4f} must be < {mod_thresh:.2f}, "
            f"< 6.30, and < ln(1000)={uniform_fsq_ce:.3f}"
        )
        step1000_val = _gen_ce_from_csv_row(step_1000_row, mod, "step==1000 row")
        drop = step1000_val - final_val
        assert drop >= min_snapshot_drop, (
            f"{mod} gen_ce snapshot improvement step_1000 ({step1000_val:.4f}) - "
            f"final ({final_val:.4f}) = {drop:.4f} < {min_snapshot_drop:.2f} nats"
        )
        checked_fsq += 1
    assert checked_fsq == len(fsq_thresholds)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f12_t1_use_live_masks_padded_frames_loss_invariance(request: pytest.FixtureRequest) -> None:
    """F12-T1-3: MaskGITDynamics.training_loss(..., live=...) is invariant to codes on live=0 tail."""
    import torch

    from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec
    from tokamak_foundation_model.ignite.maskgit import MaskGITDynamics

    require_v2_module("dynamics_v2", milestone="M4", request=request)
    cfg = DynamicsConfig(
        modalities=(
            ModalitySpec("mirnov_omv", "spectro", 16, 1000),
            ModalitySpec("efit_scalars", "slowts", 8, 65),
        ),
        d_model=64,
        depth=2,
        n_heads=4,
        k0_seed=4,
        n_predict=20,
        actuator_dim=4,
    )
    model = MaskGITDynamics(cfg)
    model.eval()
    b = 2
    g_codes = torch.Generator().manual_seed(10)
    codes_a = {
        "mirnov_omv": torch.randint(0, 1000, (b, 24, 16), generator=g_codes),
        "efit_scalars": torch.randint(0, 65, (b, 24, 8), generator=g_codes),
    }
    codes_b = {k: v.clone() for k, v in codes_a.items()}
    codes_b["mirnov_omv"][:, 14:, :] = 999
    codes_b["efit_scalars"][:, 14:, :] = 64
    acts = torch.zeros(b, 24, 4)
    live = torch.zeros(b, 24)
    live[:, :14] = 1.0

    # With mask_ratio=1.0 on padded tail + live mask, loss depends only on live frames 0..13
    la = model.training_loss(
        codes_a, acts, generator=torch.Generator().manual_seed(0), mask_ratio=1.0, live=live
    )
    lb = model.training_loss(
        codes_b, acts, generator=torch.Generator().manual_seed(0), mask_ratio=1.0, live=live
    )
    assert torch.isfinite(la) and torch.isfinite(lb)
    assert torch.allclose(la, lb, atol=1e-6)

    # Without live mask, mutating frames 14..23 changes the loss (proves non-tautological sensitivity)
    la_nolive = model.training_loss(
        codes_a, acts, generator=torch.Generator().manual_seed(0), mask_ratio=1.0, live=None
    )
    lb_nolive = model.training_loss(
        codes_b, acts, generator=torch.Generator().manual_seed(0), mask_ratio=1.0, live=None
    )
    assert not torch.allclose(la_nolive, lb_nolive, atol=1e-6)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f12_t1_mask_absent_ignores_absent_modality_tokens(request: pytest.FixtureRequest) -> None:
    """F12-T1-4: With present=0 on absent modality, MaskGITDynamics.training_loss ignores its target tokens."""
    import torch

    from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec
    from tokamak_foundation_model.ignite.maskgit import MaskGITDynamics

    dyn = require_v2_module("dynamics_v2", milestone="M4", request=request)
    cfg = DynamicsConfig(
        modalities=(
            ModalitySpec("mirnov_omv", "spectro", 8, 1000),
            ModalitySpec("mirnov_cc", "spectro", 8, 1000),
            ModalitySpec("dalpha", "fastts", 4, 1000),
        ),
        d_model=64,
        depth=2,
        n_heads=4,
        k0_seed=4,
        n_predict=20,
        actuator_dim=4,
    )
    model = MaskGITDynamics(cfg)
    model.eval()
    g_codes = torch.Generator().manual_seed(20)
    codes_a = {
        "mirnov_omv": torch.randint(0, 1000, (2, 24, 8), generator=g_codes),
        "mirnov_cc": torch.zeros((2, 24, 8), dtype=torch.long),
        "dalpha": torch.randint(0, 1000, (2, 24, 4), generator=g_codes),
    }
    codes_b = {k: v.clone() for k, v in codes_a.items()}
    codes_b["mirnov_cc"][:] = 999
    acts = torch.zeros(2, 24, 4)
    present_absent = torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    present_all = torch.ones(2, 3)

    per_mod_a: dict[str, float] = {}
    per_mod_b: dict[str, float] = {}
    la = model.training_loss(
        codes_a, acts, generator=torch.Generator().manual_seed(0),
        present=present_absent, per_modality=per_mod_a, mask_ratio=1.0,
    )
    lb = model.training_loss(
        codes_b, acts, generator=torch.Generator().manual_seed(0),
        present=present_absent, per_modality=per_mod_b, mask_ratio=1.0,
    )
    assert torch.isfinite(la) and torch.allclose(la, lb, atol=1e-6)
    assert "mirnov_cc" not in per_mod_a and "mirnov_cc" not in per_mod_b

    # When present=1, mutating mirnov_cc target codes changes the loss
    la_p1 = model.training_loss(
        codes_a, acts, generator=torch.Generator().manual_seed(0),
        present=present_all, mask_ratio=1.0,
    )
    lb_p1 = model.training_loss(
        codes_b, acts, generator=torch.Generator().manual_seed(0),
        present=present_all, mask_ratio=1.0,
    )
    assert not torch.allclose(la_p1, lb_p1, atol=1e-6)
    assert dyn is not None


@pytest.mark.e2e
@pytest.mark.tier1
def test_f12_t1_modality_weights_balanced_over_uniform(request: pytest.FixtureRequest) -> None:
    """F12-T1-5: --mod_weights_json gives mirnov_omv+mirnov_cc >= 50-60% training weight while val stays equal."""
    import torch

    from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec
    from tokamak_foundation_model.ignite.maskgit import MaskGITDynamics
    from tokamak_foundation_model.ignite.train_dynamics import resolve_mod_weights

    dyn = require_v2_module("dynamics_v2", milestone="M4", request=request)
    mods = (
        "mirnov_omv",
        "mirnov_cc",
        "dalpha",
        "sxr_upper",
        "sxr_lower",
        "camera_rgb",
        "efit_scalars",
        "efit_shape_psi",
        "thomson_te",
        "thomson_ne",
        "magnetics_slow",
    )
    raw_weights = json.dumps({"mirnov_omv": 7.5, "mirnov_cc": 7.5, "dalpha": 3.0, "sxr_upper": 2.0, "sxr_lower": 2.0})
    w = resolve_mod_weights(raw_weights, list(mods))
    assert abs(sum(w.values()) / len(mods) - 1.0) < 1e-6
    mirnov_share = (w["mirnov_omv"] + w["mirnov_cc"]) / sum(w.values())
    fast_share = sum(w[m] for m in ("mirnov_omv", "mirnov_cc", "dalpha", "sxr_upper", "sxr_lower")) / sum(w.values())
    assert mirnov_share >= 0.50, f"Expected Mirnov >= 50% share, got {mirnov_share:.3f}"
    assert fast_share > 0.70

    # Verify weighted training loss differs from equal-weighted validation (mod_weights=None)
    cfg = DynamicsConfig(
        modalities=(
            ModalitySpec("mirnov_omv", "spectro", 4, 1000),
            ModalitySpec("mirnov_cc", "spectro", 4, 1000),
            ModalitySpec("efit_scalars", "slowts", 4, 65),
        ),
        d_model=32,
        depth=1,
        n_heads=2,
        k0_seed=4,
        n_predict=20,
        actuator_dim=0,
    )
    model = MaskGITDynamics(cfg)
    model.eval()
    g = torch.Generator().manual_seed(7)
    codes = {
        "mirnov_omv": torch.randint(0, 1000, (1, 24, 4), generator=g),
        "mirnov_cc": torch.randint(0, 1000, (1, 24, 4), generator=g),
        "efit_scalars": torch.randint(0, 65, (1, 24, 4), generator=g),
    }
    acts = torch.zeros(1, 24, 0)
    sub_w = {k: w[k] for k in codes}
    loss_weighted = model.training_loss(codes, acts, generator=torch.Generator().manual_seed(0), mask_ratio=1.0, mod_weights=sub_w)
    loss_equal = model.training_loss(codes, acts, generator=torch.Generator().manual_seed(0), mask_ratio=1.0, mod_weights=None)
    assert torch.isfinite(loss_weighted) and torch.isfinite(loss_equal)
    assert not torch.allclose(loss_weighted, loss_equal, atol=1e-6)
    assert dyn is not None


# ---------------------------------------------------------------------------
# Tier 2: Unknown Modality Weight, use_live=False Guard, Test Isolation, Geometry
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f12_t2_unknown_modality_in_mod_weights_rejected(
    tmp_path,
    request: pytest.FixtureRequest,
) -> None:
    """F12-T2-1: Unknown modality in --mod_weights_json raises ValueError / exits non-zero."""
    from tokamak_foundation_model.ignite.train_dynamics import resolve_mod_weights

    with pytest.raises(ValueError):
        resolve_mod_weights('{"bogus_modality": 3.0}', ["mirnov_omv", "dalpha"])

    script = require_v2_script("v2_train_dynamics.py", milestone="M4", request=request)
    bad_w = tmp_path / "bad_weights.json"
    bad_w.write_text(json.dumps({"bogus_modality": 3.0}), encoding="utf-8")
    res = _support.run_py_sh([str(script), "--mod_weights_json", str(bad_w), "--max_steps", "1"], timeout=30)
    assert res.returncode != 0


@pytest.mark.e2e
@pytest.mark.tier2
def test_f12_t2_use_live_false_rejected_by_v2_trainer(request: pytest.FixtureRequest) -> None:
    """F12-T2-2: v2 dynamics launcher refuses use_live=False on <24-frame padded cache."""
    dyn = require_v2_module("dynamics_v2", milestone="M4", request=request)
    with pytest.raises(ValueError):
        dyn.validate_v2_train_args(use_live=False, k0_seed=4, n_predict=20, max_frames=24)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f12_t2_test_split_excluded_from_b1_split_shots(request: pytest.FixtureRequest) -> None:
    """F12-T2-3: Stage B1 split_shots.json strictly excludes all test-split shots."""
    b1_dir = _find_b1_run_dir(request)
    split_file = _support.find_first_existing([b1_dir / "split_shots.json", b1_dir / "splits.json"])
    if split_file is None:
        gate_or_fail(
            False,
            milestone="M4",
            description=f"split_shots.json or splits.json in {b1_dir}",
            request=request,
        )
    doc = _support.read_json(split_file)
    test_shots = set(_support.load_frozen_splits()["test"])
    train_shots = {int(s) for s in doc["train"]}
    val_shots = {int(s) for s in doc["val"]}
    assert len(train_shots) > 0 and len(val_shots) > 0
    assert train_shots.isdisjoint(test_shots)
    assert val_shots.isdisjoint(test_shots)
    assert len(train_shots) <= 8963


@pytest.mark.e2e
@pytest.mark.tier2
def test_f12_t2_short_shot_only_minicache_trains_cleanly(request: pytest.FixtureRequest) -> None:
    """F12-T2-4: Mini-cache of 100% <24-frame padded shots runs finite masked optimization steps."""
    import torch

    from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec
    from tokamak_foundation_model.ignite.maskgit import MaskGITDynamics

    dyn = require_v2_module("dynamics_v2", milestone="M4", request=request)
    cfg = DynamicsConfig(
        modalities=(
            ModalitySpec("mirnov_omv", "spectro", 8, 1000),
            ModalitySpec("dalpha", "fastts", 4, 1000),
            ModalitySpec("efit_scalars", "slowts", 4, 65),
        ),
        d_model=64,
        depth=2,
        n_heads=4,
        k0_seed=4,
        n_predict=20,
        actuator_dim=4,
    )
    model = MaskGITDynamics(cfg)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Batch of 2 short shots: 7 live frames and 14 live frames padded to 24
    g = torch.Generator().manual_seed(33)
    codes = {
        "mirnov_omv": torch.randint(0, 1000, (2, 24, 8), generator=g),
        "dalpha": torch.randint(0, 1000, (2, 24, 4), generator=g),
        "efit_scalars": torch.randint(0, 65, (2, 24, 4), generator=g),
    }
    acts = torch.zeros(2, 24, 4)
    live = torch.zeros(2, 24)
    live[0, :7] = 1.0
    live[1, :14] = 1.0
    present = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])

    losses = []
    for step in range(2):
        opt.zero_grad()
        loss = model.training_loss(
            codes, acts, generator=torch.Generator().manual_seed(step), live=live, present=present
        )
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(gr).all() for gr in grads)
        opt.step()
        losses.append(float(loss.detach()))
    assert all(math.isfinite(v) for v in losses)
    assert dyn is not None


@pytest.mark.e2e
@pytest.mark.tier2
def test_f12_t2_invalid_k0_seed_n_predict_mismatch_rejected(request: pytest.FixtureRequest) -> None:
    """F12-T2-5: Passing v1 5 ms k0_seed=12, n_predict=20 against max_frames=24 raises ValueError."""
    dyn = require_v2_module("dynamics_v2", milestone="M4", request=request)
    with pytest.raises(ValueError):
        dyn.validate_v2_train_args(use_live=True, k0_seed=12, n_predict=20, max_frames=24)
