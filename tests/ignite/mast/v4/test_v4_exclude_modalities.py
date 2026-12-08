"""CPU unit tests for --exclude_modalities (zero derived modality leakage)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4 as dv4

EXPECTED_RAW_19 = (
    "mirnov_omv",
    "mirnov_cc",
    "dalpha",
    "sxr_upper",
    "sxr_lower",
    "camera_rgb",
    "camera_rgb_stats",
    "thomson_te",
    "thomson_ne",
    "magnetics_slow",
    "actuators_out",
    "sxr_tangential",
    "sxr_level_stats",
    "bolometer",
    "cxrs",
    "rbb",
    "hxr_disruption",
    "divertor_ir",
    "pf_passive",
)


def test_parse_and_filter_errors() -> None:
    assert dv4.parse_exclude_modalities("") == ()
    assert dv4.parse_exclude_modalities(None) == ()
    assert dv4.parse_exclude_modalities("efit_scalars, eq_profiles , efit_scalars") == (
        "efit_scalars",
        "eq_profiles",
    )

    with pytest.raises(ValueError, match="unknown modality"):
        dv4.filter_modality_specs(dv4.CANONICAL_MODALITIES_V4, "nonexistent_diag")

    with pytest.raises(ValueError, match="cannot exclude all"):
        dv4.filter_modality_specs(
            dv4.CANONICAL_MODALITIES_V4,
            [m.name for m in dv4.CANONICAL_MODALITIES_V4],
        )


def test_fpp_manifest_raw_19_exact_count_and_tokens() -> None:
    fpp_cache = Path("/models/intermediate/mast/v4_fpp_5ms/cache")
    if not (fpp_cache / "_codec_manifest.json").is_file():
        pytest.skip("v4_fpp_5ms cache not present on this host")

    all_mods = dv4.modality_specs_from_v4_manifest(fpp_cache)
    assert len(all_mods) == 23
    assert sum(m.n_tok for m in all_mods) == 634

    raw_mods = dv4.filter_modality_specs(all_mods, dv4.DERIVED_MODALITIES_V4)
    names = tuple(m.name for m in raw_mods)
    assert len(raw_mods) == 19
    assert set(names) == set(EXPECTED_RAW_19)
    assert sum(m.n_tok for m in raw_mods) == 507
    for derived in dv4.DERIVED_MODALITIES_V4:
        assert derived not in names


def test_dataset_model_and_checkpoint_zero_derived_leakage(tmp_path: Path) -> None:
    fpp_cache = Path("/models/intermediate/mast/v4_fpp_5ms/cache")
    if not (fpp_cache / "_codec_manifest.json").is_file():
        pytest.skip("v4_fpp_5ms cache not present on this host")

    all_mods = dv4.modality_specs_from_v4_manifest(fpp_cache)
    raw_mods = dv4.filter_modality_specs(all_mods, dv4.DERIVED_MODALITIES_V4)

    # Pick 2 real cached shots
    shot_ids = sorted(p.stem for p in fpp_cache.glob("*.pt"))[:2]
    assert len(shot_ids) == 2

    ds = dv4.V4FrameCodeDataset(
        fpp_cache,
        shot_ids,
        window_frames=8,
        modalities=raw_mods,
        preload_ram=False,
    )
    sample = ds[0]
    assert set(sample["codes"].keys()) == set(EXPECTED_RAW_19)
    assert sample["present"].shape == (19,)
    for derived in dv4.DERIVED_MODALITIES_V4:
        assert derived not in sample["codes"]
        assert derived not in sample["soft_hi_weight"]

    cfg = dv4.IGNITEv4Config(
        modalities=raw_mods,
        excluded_modalities=dv4.DERIVED_MODALITIES_V4,
        d_model=64,
        depth=2,
        n_heads=4,
        ffn_mult=2,
        actuator_dim=int(sample["actuators"].shape[-1]),
        train_frames=8,
    )
    # Verify round-trip config serialization
    cfg_rt = dv4.IGNITEv4Config.from_dict(cfg.to_dict())
    assert tuple(m.name for m in cfg_rt.modalities) == tuple(m.name for m in raw_mods)
    assert cfg_rt.excluded_modalities == dv4.DERIVED_MODALITIES_V4
    assert cfg_rt.tokens_per_frame == 507

    model = dv4.IGNITEv4Model(cfg_rt)
    for derived in dv4.DERIVED_MODALITIES_V4:
        assert derived not in model.tok.code_embed
        assert derived not in model.tok.pos_embed
        assert derived not in model.tok.heads

    # Verify training_loss executes cleanly with zero derived modalities
    batch = {
        "codes": {k: v.unsqueeze(0) for k, v in sample["codes"].items()},
        "soft_hi_weight": {k: v.unsqueeze(0) for k, v in sample["soft_hi_weight"].items()},
        "actuators": sample["actuators"].unsqueeze(0),
        "present": sample["present"].unsqueeze(0),
        "live": sample["live"].unsqueeze(0),
    }
    per_mod: dict[str, float] = {}
    loss = model.training_loss(
        batch["codes"],
        batch["actuators"],
        soft_hi_weight=batch["soft_hi_weight"],
        present=batch["present"],
        live=batch["live"],
        per_modality=per_mod,
    )
    assert torch.isfinite(loss)
    for derived in dv4.DERIVED_MODALITIES_V4:
        assert derived not in per_mod


def test_register_tokens_backward_compat_and_cache_equivalence() -> None:
    """Verify n_reg_tokens=0 backward compat + n_reg_tokens=4 forward/loss/grad/term_head/KV-cache parity."""
    mods = (
        dv4.ModalitySpecV4("mirnov_omv", "spectro", 4, 16, None, False),
        dv4.ModalitySpecV4("magnetics_slow", "slowts", 6, 257, dv4.ORDERED_MISSING_CODE, True),
    )
    # 1. Backward compat: n_reg_tokens=0 (and omitted from legacy dict)
    cfg0 = dv4.IGNITEv4Config(
        modalities=mods, d_model=32, depth=2, n_heads=4, ffn_mult=2, actuator_dim=8, train_frames=6
    )
    legacy_dict = cfg0.to_dict()
    legacy_dict.pop("n_reg_tokens", None)
    cfg0_rt = dv4.IGNITEv4Config.from_dict(legacy_dict)
    assert cfg0_rt.n_reg_tokens == 0
    m0 = dv4.IGNITEv4Model(cfg0_rt)
    assert m0.reg_tokens is None
    assert "reg_tokens" not in m0.state_dict()

    # 2. n_reg_tokens=4: forward, loss, grad flow to reg_tokens, term_head, and KV-cache equivalence
    torch.manual_seed(0)
    cfg4 = dv4.IGNITEv4Config(
        modalities=mods,
        d_model=32,
        depth=2,
        n_heads=4,
        ffn_mult=2,
        actuator_dim=8,
        train_frames=6,
        n_reg_tokens=4,
        use_termination_head=True,
    )
    cfg4_rt = dv4.IGNITEv4Config.from_dict(cfg4.to_dict())
    assert cfg4_rt.n_reg_tokens == 4

    m4 = dv4.IGNITEv4Model(cfg4_rt)
    assert m4.reg_tokens is not None
    assert tuple(m4.reg_tokens.shape) == (1, 1, 4, 32)

    b, f_len = 2, 5
    codes = {
        "mirnov_omv": torch.randint(0, 16, (b, f_len, 4)),
        "magnetics_slow": torch.randint(0, 16, (b, f_len, 6)),
    }
    soft = {"magnetics_slow": torch.rand(b, f_len, 6)}
    acts = torch.randn(b, f_len, 8)
    present = torch.ones(b, 2)
    live = torch.ones(b, f_len, dtype=torch.bool)

    # Full forward + termination head
    h = m4.encode(codes, acts, soft_hi_weight=soft)
    assert tuple(h.shape) == (b, f_len, 1 + 10 + 4, 32)
    logits, term = m4(codes, acts, soft_hi_weight=soft, return_termination=True)
    assert tuple(logits["mirnov_omv"].shape) == (b, f_len, 4, 16)
    assert tuple(logits["magnetics_slow"].shape) == (b, f_len, 6, 257)
    assert term is not None
    assert tuple(term["phase_logits"].shape) == (b, f_len, cfg4.n_phases)

    # Loss + gradient flow to reg_tokens
    loss = m4.training_loss(codes, acts, soft_hi_weight=soft, present=present, live=live)
    assert torch.isfinite(loss)
    loss.backward()
    assert m4.reg_tokens.grad is not None
    assert m4.reg_tokens.grad.abs().max().item() > 0.0

    # Exact KV-cache equivalence vs non-cached forward on last frame
    m4.eval()
    with torch.no_grad():
        ref_logits, ref_term = m4(codes, acts, soft_hi_weight=soft, return_termination=True)
        hist_codes = {k: v[:, :-1] for k, v in codes.items()}
        hist_soft = {k: v[:, :-1] for k, v in soft.items()}
        last_codes = {k: v[:, -1:] for k, v in codes.items()}
        last_soft = {k: v[:, -1:] for k, v in soft.items()}

        cache = m4.start_history_cache(hist_codes, acts[:, :-1], soft_hi_weight=hist_soft)
        h_last = m4._run_cached_frame(
            cache, last_codes, acts[:, -1:], keep=True, frame_soft_hi_weight=last_soft
        )
        cached_logits = m4.tok.logits(h_last)
        cached_term = m4.predict_termination(h_last)
        assert torch.allclose(cached_logits["mirnov_omv"], ref_logits["mirnov_omv"][:, -1:], atol=1e-5)
        assert torch.allclose(cached_logits["magnetics_slow"], ref_logits["magnetics_slow"][:, -1:], atol=1e-5)
        assert cached_term is not None and ref_term is not None
        assert torch.allclose(cached_term["phase_logits"], ref_term["phase_logits"][:, -1:], atol=1e-5)


def test_v4_train_dynamics_validation_pure_ce_no_smoothing() -> None:
    """Verify _run_validation disables label_smoothing and excludes term_loss/z_loss."""
    import sys
    from torch.utils.data import DataLoader

    sys.path.insert(0, "scripts/mast")
    import v4_train_dynamics as v4td

    torch.manual_seed(0)
    mods = (
        dv4.ModalitySpecV4("mirnov_omv", "spectro", 4, 16, None, False),
        dv4.ModalitySpecV4("magnetics_slow", "slowts", 4, 257, dv4.ORDERED_MISSING_CODE, True),
    )
    cfg = dv4.IGNITEv4Config(
        modalities=mods,
        d_model=32,
        depth=1,
        n_heads=4,
        ffn_mult=2,
        actuator_dim=8,
        train_frames=6,
        use_termination_head=True,
        z_loss_weight=1.0,
    )
    model = dv4.IGNITEv4Model(cfg)
    item = {
        "shots": "0",
        "codes": {
            "mirnov_omv": torch.randint(0, 16, (6, 4)),
            "magnetics_slow": torch.randint(0, 256, (6, 4)),
        },
        "soft_hi_weight": {"magnetics_slow": torch.rand(6, 4)},
        "actuators": torch.randn(6, 8),
        "present": torch.ones(2),
        "live": torch.ones(6, dtype=torch.bool),
        "device_id": torch.tensor(0, dtype=torch.long),
        "phase_id": torch.zeros(6, dtype=torch.long),
        "hazard_target": torch.zeros(6, dtype=torch.long),
        "hazard_mask": torch.ones(6, dtype=torch.bool),
        "ttd_targets": torch.zeros(6, 3, dtype=torch.long),
    }
    loader = DataLoader([item, item], batch_size=2)
    ddp = dv4.DDPContextV4(
        rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), backend="none"
    )
    mw = {"mirnov_omv": 0.5, "magnetics_slow": 0.5}

    mcfg_zero = dv4.V4MaskConfig(label_smoothing=0.0, per_mod_label_smoothing={})
    mcfg_smooth = dv4.V4MaskConfig(label_smoothing=0.25, per_mod_label_smoothing={"mirnov_omv": 0.30})

    v0, pm0, g0, gpm0 = v4td._run_validation(
        model, loader, mw, mcfg_zero, ddp, max_windows=2, gen_k0=2, use_bf16=False
    )
    v1, pm1, g1, gpm1 = v4td._run_validation(
        model, loader, mw, mcfg_smooth, ddp, max_windows=2, gen_k0=2, use_bf16=False
    )
    assert abs(v0 - v1) < 1e-6
    assert abs(g0 - g1) < 1e-6
    assert abs(pm0["mirnov_omv"] - pm1["mirnov_omv"]) < 1e-6
    assert abs(gpm0["mirnov_omv"] - gpm1["mirnov_omv"]) < 1e-6


