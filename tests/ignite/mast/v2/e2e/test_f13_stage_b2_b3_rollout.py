"""F13 — Phase-B Stage B2 (d1024x16) & Stage B3 (Rollout Loss) E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import math
import os

import pytest

from . import _support
from .conftest import require_packages, require_v2_artifact, require_v2_module


def _find_run_dir(keyword: str, fallback: str, request: pytest.FixtureRequest):
    runs_dir = require_v2_artifact("runs", milestone="M5", request=request, non_empty_dir=True)
    for p in sorted(runs_dir.iterdir()):
        if p.is_dir() and keyword in p.name.lower():
            return p
    require_v2_artifact(f"runs/{fallback}", milestone="M5", request=request)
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
    import json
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


def _assert_section_5_2_recipe(cfg: dict, *, require_eff_batch_128: bool = True) -> None:
    assert float(cfg["ss_final_frac"]) == pytest.approx(0.75)
    assert int(cfg["ss_ramp_steps"]) == 2000
    assert not bool(cfg.get("block_forcing", False))
    assert float(cfg.get("gen_mask_p", 0.0) or 0.0) == pytest.approx(0.0)
    assert cfg.get("use_live") is True
    assert cfg.get("mask_absent") is True

    # Shipped DIII-D ss75g_spec3_h16 optimizer recipe
    assert float(cfg["lr"]) == pytest.approx(1e-3)
    assert int(cfg["warmup_steps"]) == 100
    assert float(cfg["min_lr_ratio"]) == pytest.approx(1.0)
    assert float(cfg["beta2"]) == pytest.approx(0.9)
    assert float(cfg["weight_decay"]) == pytest.approx(0.01)
    assert bool(cfg["wd_exclude_norms"]) is True
    assert float(cfg["dropout"]) == pytest.approx(0.1)
    assert float(cfg["grad_clip"]) == pytest.approx(1.0)
    assert int(cfg["snapshot_every"]) == 1000

    weights = _resolve_cfg_mod_weights(cfg)
    assert weights, "Missing mod_weights / mod_weights_json in dynamics config"
    assert "mirnov_omv" in weights and "mirnov_cc" in weights
    total_w = sum(weights.values())
    assert total_w > 0.0
    mirnov_share = (weights["mirnov_omv"] + weights["mirnov_cc"]) / total_w
    assert mirnov_share >= 0.50, f"Expected Mirnov >= 50% training weight share, got {mirnov_share:.3f}"

    if require_eff_batch_128 or "effective_batch" in cfg or "batch_size" in cfg:
        accum = int(cfg.get("accum_steps", cfg.get("grad_accum", 1)))
        eff_batch = int(cfg.get("effective_batch") or (
            int(cfg.get("world_size", 4)) * int(cfg.get("batch_size", 16)) * accum
        ))
        assert eff_batch == 128, f"Expected effective batch 128 per Section 5.2, got {eff_batch}"


# ---------------------------------------------------------------------------
# Tier 1: B2 Production Batch, B3 Rollout Loss, Physical Ckpt Sel, Rollout & Gumbel
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f13_t1_stage_b2_d1024_config_and_effective_batch(request: pytest.FixtureRequest) -> None:
    """F13-T1-1: Stage B2 runs d1024x16 with Section 5.2 recipe (eff_batch=128, ss_final_frac=0.75, optimizer)."""
    b2_dir = _find_run_dir("b2", "b2_d1024L16", request)
    cfg = _support.read_json(b2_dir / "config.json")
    assert int(cfg["d_model"]) == 1024
    assert int(cfg["depth"]) == 16
    _assert_section_5_2_recipe(cfg, require_eff_batch_128=True)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f13_t1_stage_b3_warmstart_and_rollout_loss(request: pytest.FixtureRequest) -> None:
    """F13-T1-2: Stage B3 warm-starts from B2 with rollout_horizon in [8,16], rollout_weight=1.0, T=1.0."""
    b3_dir = _find_run_dir("b3", "b3_rollout", request)
    cfg = _support.read_json(b3_dir / "config.json")
    horizon = int(cfg["rollout_horizon"])
    assert 8 <= horizon <= 16, f"Expected Section 5.2 rollout_horizon in 8..16, got {horizon}"
    assert float(cfg["rollout_weight"]) == pytest.approx(1.0)
    assert float(cfg.get("rollout_temperature", 1.0)) == pytest.approx(1.0)
    assert cfg.get("resume") or cfg.get("warm_start") or cfg.get("init_from")
    _assert_section_5_2_recipe(cfg, require_eff_batch_128=True)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f13_t1_physical_checkpoint_selection_not_val_ce_alone(request: pytest.FixtureRequest) -> None:
    """F13-T1-3: 1,000-step snapshots trained past val_loss turnaround; selected strictly on rollout metrics."""
    b3_dir = _find_run_dir("b3", "b3_rollout", request)
    cfg_path = b3_dir / "config.json"
    assert cfg_path.is_file(), f"Missing {cfg_path}"
    cfg = _support.read_json(cfg_path)
    best_metric = str(cfg.get("best_metric") or "").strip().lower()
    assert best_metric and best_metric not in ("masked", "masked_val_loss", "val_loss", "gen"), (
        f"Stage B3 best_metric must be present and physical, got {cfg.get('best_metric')!r}"
    )
    assert int(cfg["snapshot_every"]) == 1000

    snap_path = _support.find_first_existing(
        [
            b3_dir / "snapshot_eval.json",
            b3_dir / "physical_selection.json",
            b3_dir / "checkpoints.json",
        ]
    )
    assert snap_path is not None, f"Missing physical checkpoint selection log in {b3_dir}"
    doc = _support.read_json(snap_path)
    assert doc.get("best_ckpt") or doc.get("selected_checkpoint")
    assert "best_physical_score" in doc or "snapshots" in doc
    sel_metric = str(doc.get("selection_metric") or doc.get("best_metric") or "").strip().lower()
    assert sel_metric and sel_metric not in ("masked", "masked_val_loss", "val_loss", "gen"), (
        f"Physical selection log must record non-masked selection_metric, got {sel_metric!r}"
    )

    step_ckpts = sorted(b3_dir.glob("dynamics_step*.pt"))
    assert step_ckpts, f"Expected dynamics_step*.pt snapshots every 1,000 steps in {b3_dir}"
    snapshots = doc.get("snapshots")
    if isinstance(snapshots, list) and snapshots:
        steps = sorted(int(s["step"]) for s in snapshots if isinstance(s, dict) and "step" in s)
        pos_steps = [st for st in steps if st > 0]
        assert pos_steps and any(st > 0 and st % 1000 == 0 for st in pos_steps), (
            f"Expected positive 1,000-step snapshot cadence, got {steps}"
        )
        assert all(st % 1000 == 0 for st in pos_steps), (
            f"Expected all positive snapshot steps on 1,000-step cadence, got {pos_steps}"
        )
        if len(pos_steps) >= 2:
            diffs = [b - a for a, b in zip(pos_steps, pos_steps[1:])]
            assert all(d > 0 and d % 1000 == 0 for d in diffs), (
                f"Expected consecutive positive snapshot steps on 1,000-step multiples, got {pos_steps}"
            )

    selected_step = doc.get("selected_step") or doc.get("best_step")
    val_loss_min_step = doc.get("val_loss_min_step")
    if selected_step is not None and val_loss_min_step is not None:
        assert int(selected_step) >= int(val_loss_min_step)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f13_t1_24frame_600ms_rollout_generation_shape_and_finiteness(
    request: pytest.FixtureRequest,
) -> None:
    """F13-T1-4: Final B3 rollout on val shot 23503 preserves seed 0..3 with gumbel=3, T=1.0 discrete codes."""
    eval_v2 = require_v2_module("eval_v2", milestone="M5", request=request)
    b3_dir = _find_run_dir("b3", "b3_rollout", request)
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
    out = eval_v2.rollout_val_shot(ckpt_path=ckpt, shot=23503, k0=4, horizon=20)
    assert out["seed_match"] is True
    assert int(out["n_frames"]) == 24
    assert float(out["temperature"]) == pytest.approx(1.0)
    assert float(out["gate"]) == pytest.approx(0.0)
    assert int(out["consensus_n"]) == 1
    if "per_modality_gumbel" in out and out["per_modality_gumbel"] is not None:
        pmg = out["per_modality_gumbel"]
        assert isinstance(pmg, dict) and len(pmg) > 0
        assert all(math.isfinite(float(v)) and float(v) >= 0.0 for v in pmg.values())
        assert any(float(v) > 0.0 for v in pmg.values())
    elif isinstance(out.get("gumbel"), dict):
        pmg = out["gumbel"]
        assert len(pmg) > 0
        assert all(math.isfinite(float(v)) and float(v) >= 0.0 for v in pmg.values())
        assert any(float(v) > 0.0 for v in pmg.values())
    else:
        assert "gumbel" in out and float(out["gumbel"]) == pytest.approx(3.0)
    assert not bool(out.get("used_mean_coords", False))
    assert not bool(out.get("averaged_spectrogram_seeds", False))


@pytest.mark.e2e
@pytest.mark.tier1
def test_f13_t1_both_uniform_g3_and_per_modality_gumbel_supported(
    request: pytest.FixtureRequest,
) -> None:
    """F13-T1-5: Uniform g=3.0 (T=1.0, gate=0.0, consensus_n=1) & per_modality_gumbel emit discrete codes."""
    import torch

    from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec
    from tokamak_foundation_model.ignite.maskgit import MaskGITDynamics

    gumbel_mod = require_v2_module("gumbel", milestone="M1", request=request)
    b3_dir = _find_run_dir("b3", "b3_rollout", request)
    runs_dir = b3_dir.parent

    torch.manual_seed(0)
    cfg = DynamicsConfig(
        modalities=(
            ModalitySpec("mirnov_omv", "spectro", 8, 1000),
            ModalitySpec("efit_scalars", "slowts", 4, 65),
        ),
        d_model=32,
        depth=1,
        n_heads=2,
        k0_seed=4,
        n_predict=20,
        maskgit_decode_steps=4,
        actuator_dim=0,
    )
    model = MaskGITDynamics(cfg)
    model.eval()
    seed_codes = {
        "mirnov_omv": torch.randint(0, 1000, (1, 4, 8), generator=torch.Generator().manual_seed(1)),
        "efit_scalars": torch.randint(0, 65, (1, 4, 4), generator=torch.Generator().manual_seed(2)),
    }
    acts = torch.zeros(1, 24, 0)
    with torch.no_grad():
        roll_u3 = model.rollout(
            seed_codes,
            acts,
            n_predict=4,
            temperature=1.0,
            gate=0.0,
            consensus_n=1,
            return_mean=False,
            gumbel=3.0,
            generator=torch.Generator().manual_seed(42),
        )
        with gumbel_mod.per_modality_gumbel({"mirnov_omv": 3.0, "efit_scalars": 3.0}, default_g=3.0):
            roll_p3 = model.rollout(
                seed_codes,
                acts,
                n_predict=4,
                temperature=1.0,
                gate=0.0,
                consensus_n=1,
                return_mean=False,
                generator=torch.Generator().manual_seed(42),
            )
        with gumbel_mod.per_modality_gumbel({"mirnov_omv": 0.0, "efit_scalars": 3.0}, default_g=3.0):
            roll_mix = model.rollout(
                seed_codes,
                acts,
                n_predict=20,
                temperature=1.0,
                gate=0.0,
                consensus_n=1,
                return_mean=False,
                generator=torch.Generator().manual_seed(42),
            )
    assert isinstance(roll_u3, dict) and isinstance(roll_p3, dict) and isinstance(roll_mix, dict)
    assert roll_u3["mirnov_omv"].dtype == torch.long
    assert torch.equal(roll_u3["mirnov_omv"], roll_p3["mirnov_omv"])
    assert torch.equal(roll_u3["efit_scalars"], roll_p3["efit_scalars"])
    assert roll_mix["mirnov_omv"].shape == (1, 24, 8)
    assert roll_mix["efit_scalars"].shape == (1, 24, 4)
    assert torch.equal(roll_mix["mirnov_omv"][:, :4], seed_codes["mirnov_omv"])
    assert not torch.equal(roll_mix["mirnov_omv"][:, 4:8], roll_p3["mirnov_omv"][:, 4:8])

    gumbel_cmp = _support.find_first_existing(
        [
            b3_dir / "gumbel_comparison.json",
            _support.V2_STORAGE_ROOT / "eval" / "gumbel_comparison.json",
            runs_dir / "gumbel_comparison.json",
        ]
    )
    if gumbel_cmp is not None:
        cmp_doc = _support.read_json(gumbel_cmp)
        assert "uniform_g3" in cmp_doc and "per_modality" in cmp_doc


# ---------------------------------------------------------------------------
# Tier 2: Rollout Loss w/ live=0 Tail, Horizon Bounds, Dim Mismatch, Act Global
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f13_t2_rollout_loss_with_live_zero_padded_tail_no_nan(request: pytest.FixtureRequest) -> None:
    """F13-T2-1: MaskGITDynamics.rollout_loss with live=0 padded tail computes finite gradients."""
    import torch

    from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec
    from tokamak_foundation_model.ignite.maskgit import MaskGITDynamics

    require_v2_module("dynamics_v2", milestone="M4", request=request)
    cfg = DynamicsConfig(
        modalities=(
            ModalitySpec("mirnov_omv", "spectro", 8, 1000),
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
    g = torch.Generator().manual_seed(5)
    codes = {
        "mirnov_omv": torch.randint(0, 1000, (2, 24, 8), generator=g),
        "efit_scalars": torch.randint(0, 65, (2, 24, 4), generator=g),
    }
    acts = torch.zeros(2, 24, 4)
    live = torch.zeros(2, 24)
    live[:, :10] = 1.0

    # Rollout horizon crosses live->padded boundary (frames 4..15, where 10..15 have live=0)
    loss_mixed = model.rollout_loss(
        codes, acts, horizon=12, start=4, live=live, generator=torch.Generator().manual_seed(6)
    )
    assert torch.isfinite(loss_mixed)
    loss_mixed.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(gr).all() for gr in grads)

    # All-padded tail rollout (frames 14..19 all live=0) also stays finite without 0/0 NaN
    model.zero_grad()
    loss_tail = model.rollout_loss(
        codes, acts, horizon=6, start=14, live=live, generator=torch.Generator().manual_seed(7)
    )
    assert torch.isfinite(loss_tail) and float(loss_tail.detach()) == pytest.approx(0.0)
    loss_tail.backward()
    tail_grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert all(torch.isfinite(gr).all() for gr in tail_grads)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f13_t2_rollout_horizon_exceeding_n_predict_rejected(request: pytest.FixtureRequest) -> None:
    """F13-T2-2: Passing rollout_horizon=25 (> n_predict=20) raises ValueError."""
    dyn = require_v2_module("dynamics_v2", milestone="M4", request=request)
    with pytest.raises(ValueError):
        dyn.validate_v2_train_args(use_live=True, k0_seed=4, n_predict=20, max_frames=24, rollout_horizon=25)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f13_t2_dim_mismatched_warmstart_checkpoint_raises(tmp_path) -> None:
    """F13-T2-3: Loading d512 weights into d1024 MaskGITDynamics raises RuntimeError."""
    import torch

    from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec
    from tokamak_foundation_model.ignite.maskgit import MaskGITDynamics

    cfg_small = DynamicsConfig(
        modalities=(ModalitySpec("efit_scalars", "slowts", 4, 65),),
        d_model=64,
        depth=2,
        n_heads=4,
        k0_seed=4,
        n_predict=20,
    )
    cfg_large = DynamicsConfig(
        modalities=(ModalitySpec("efit_scalars", "slowts", 4, 65),),
        d_model=128,
        depth=2,
        n_heads=4,
        k0_seed=4,
        n_predict=20,
    )
    m_small = MaskGITDynamics(cfg_small)
    m_large = MaskGITDynamics(cfg_large)
    with pytest.raises(RuntimeError):
        m_large.load_state_dict(m_small.state_dict(), strict=True)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f13_t2_rollout_loss_with_latent_head_rejected() -> None:
    """F13-T2-4: MaskGITDynamics.rollout_loss rejects latent_head=True (requires categorical head)."""
    import torch

    from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec
    from tokamak_foundation_model.ignite.maskgit import MaskGITDynamics

    cfg = DynamicsConfig(
        modalities=(ModalitySpec("efit_scalars", "slowts", 4, 65),),
        d_model=64,
        depth=2,
        n_heads=4,
        k0_seed=4,
        n_predict=20,
        latent_head=True,
    )
    model = MaskGITDynamics(cfg)
    codes = {"efit_scalars": torch.randint(0, 65, (1, 24, 4))}
    acts = torch.zeros(1, 24, 0)
    with pytest.raises((ValueError, NotImplementedError, AssertionError)):
        model.rollout_loss(codes, acts, horizon=4)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f13_t2_cfg_act_global_mismatch_rejected(request: pytest.FixtureRequest) -> None:
    """F13-T2-5: Evaluator rejects checkpoint whose cfg_act_global mismatches IGNITE_ACT_GLOBAL."""
    require_packages("zarr")
    act = require_v2_module("actuators", milestone="M1", request=request)
    old = os.environ.pop("IGNITE_ACT_GLOBAL", None)
    try:
        os.environ["IGNITE_ACT_GLOBAL"] = "1"
        with pytest.raises(RuntimeError):
            act.check_ignite_act_global_compat(None)
    finally:
        if old is None:
            os.environ.pop("IGNITE_ACT_GLOBAL", None)
        else:
            os.environ["IGNITE_ACT_GLOBAL"] = old
