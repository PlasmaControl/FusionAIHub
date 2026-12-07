"""CPU unit tests for Tier-B zero-shot pretraining upgrades in dynamics_v4.py & v4_train_dynamics.py."""

from __future__ import annotations

import torch

from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4 as dv4


def _tiny_cfg(*, use_mode_embed: bool = False) -> dv4.IGNITEv4Config:
    mods = (
        dv4.ModalitySpecV4("mirnov_omv", "spectro", 4, 16, None, False),
        dv4.ModalitySpecV4("magnetics_slow", "slowts", 6, 257, 256, True),
        dv4.ModalitySpecV4("efit_scalars", "slowts", 4, 257, 256, True),
        dv4.ModalitySpecV4("efit_shape_psi", "slowts", 4, 257, 256, True),
        dv4.ModalitySpecV4("thomson_ne", "slowts", 4, 257, 256, True),
        dv4.ModalitySpecV4("dalpha", "fastts", 4, 16, None, False),
        dv4.ModalitySpecV4("actuators_out", "slowts", 6, 257, 256, True),
    )
    return dv4.IGNITEv4Config(
        modalities=mods,
        d_model=32,
        depth=2,
        n_heads=4,
        ffn_mult=2,
        dropout=0.0,
        grad_ckpt_mode="none",
        actuator_dim=128,
        act_cross_attn=True,
        use_mode_embed=use_mode_embed,
        use_termination_head=True,
        train_frames=16,
    )


def _dummy_inputs(cfg: dv4.IGNITEv4Config, b: int = 8, f: int = 16):
    torch.manual_seed(0)
    codes = {}
    soft = {}
    for m in cfg.modalities:
        if m.ordered_soft:
            codes[m.name] = torch.randint(0, 255, (b, f, m.n_tok), dtype=torch.long)
            soft[m.name] = torch.rand(b, f, m.n_tok, dtype=torch.float32)
        else:
            codes[m.name] = torch.randint(0, m.codebook_size, (b, f, m.n_tok), dtype=torch.long)
    acts = torch.randn(b, f, cfg.actuator_dim, dtype=torch.float32)
    return codes, soft, acts


def test_backwards_compat_legacy_v4_1b_checkpoint_without_mode_embed() -> None:
    cfg = _tiny_cfg(use_mode_embed=False)
    doc = cfg.to_dict()
    doc.pop("use_mode_embed", None)  # Simulate legacy v4_1b checkpoint config dict

    loaded_cfg = dv4.IGNITEv4Config.from_dict(doc)
    assert loaded_cfg.use_mode_embed is False

    m1 = dv4.IGNITEv4Model(cfg)
    m2 = dv4.IGNITEv4Model(loaded_cfg)
    assert m1.mode_embed is None
    assert m2.mode_embed is None
    m2.load_state_dict(m1.state_dict(), strict=True)


def test_zero_temporal_copying_leakage_in_k0_zero_and_group5_inv() -> None:
    cfg = _tiny_cfg()
    codes, soft, acts = _dummy_inputs(cfg, b=24, f=16)

    # 1. Pure k0=0 with p_full_target_mask=0.70 and dirichlet_alpha=0.2
    mcfg_k0 = dv4.V4MaskConfig(
        p_k0_zero=1.0,
        p_k0_one=0.0,
        p_group5_inverse=0.0,
        p_full_target_mask=0.70,
        dirichlet_alpha=0.2,
    )
    gen = torch.Generator().manual_seed(42)
    mb = dv4.sample_v4_training_masks(codes, acts, cfg, soft_hi_weight=soft, mask_cfg=mcfg_k0, generator=gen)
    full_count = 0
    shared_count = 0
    for bi in range(24):
        assert mb.regime[bi] == "k0_0"
        for m in cfg.modalities:
            tm = mb.target_mask[m.name][bi]  # (F, n_tok)
            if not bool(tm.any()):
                continue  # visible source modality
            # Every frame MUST have the exact same token mask -> 0.0% temporal copying leakage!
            assert torch.equal(tm, tm[:1].expand_as(tm)), f"Temporal leakage detected in k0=0 for {m.name}"
            if bool(tm.all()):
                full_count += 1
            else:
                shared_count += 1
    assert full_count > 0 and shared_count > 0

    # 2. Pure group5_inv with p_full_target_mask=0.70
    mcfg_g5 = dv4.V4MaskConfig(
        p_k0_zero=0.0,
        p_k0_one=0.0,
        p_group5_inverse=1.0,
        p_full_target_mask=0.70,
    )
    mb_g5 = dv4.sample_v4_training_masks(codes, acts, cfg, soft_hi_weight=soft, mask_cfg=mcfg_g5, generator=gen)
    for bi in range(24):
        assert mb_g5.regime[bi] == "group5_inv"
        k0 = int(mb_g5.k0_per_sample[bi].item())
        assert k0 >= 1
        # History actuators_out (:k0) must be 100% unmasked
        assert not bool(mb_g5.target_mask["actuators_out"][bi, :k0].any())
        assert not bool((mb_g5.masked_codes["actuators_out"][bi, :k0] == cfg.modality_map()["actuators_out"].mask_id).any())
        # Future actuators_out (k0:) must have identical mask across all future frames -> 0% temporal leakage!
        fut_tm = mb_g5.target_mask["actuators_out"][bi, k0:]
        assert bool(fut_tm.any())
        assert torch.equal(fut_tm, fut_tm[:1].expand_as(fut_tm))


def test_consecutive_block_full_masking_on_causal_rollouts() -> None:
    cfg = _tiny_cfg()
    codes, soft, acts = _dummy_inputs(cfg, b=8, f=16)
    mcfg = dv4.V4MaskConfig(
        p_k0_zero=0.0,
        p_k0_one=1.0,
        p_group5_inverse=0.0,
        p_consec_block_mask=1.0,
        consec_block_horizons=(5,),
    )
    gen = torch.Generator().manual_seed(7)
    mb = dv4.sample_v4_training_masks(codes, acts, cfg, soft_hi_weight=soft, mask_cfg=mcfg, generator=gen)
    for bi in range(8):
        k0 = int(mb.k0_per_sample[bi].item())
        assert k0 == 1
        for m in cfg.modalities:
            # Frames [k0 : k0 + 5] must be 100% masked across all tokens
            assert bool(mb.target_mask[m.name][bi, k0 : k0 + 5].all())


def test_hybrid_causal_bidirectional_mode_embed_and_isolation() -> None:
    cfg = _tiny_cfg(use_mode_embed=True)
    torch.manual_seed(12)
    model = dv4.IGNITEv4Model(cfg).eval()
    assert model.mode_embed is not None
    assert model.mode_embed.weight.shape == (2, cfg.d_model)

    codes, soft, acts = _dummy_inputs(cfg, b=2, f=6)
    codes_pert = {k: v.clone() for k, v in codes.items()}
    # Perturb ONLY future frames f >= 3
    codes_pert["mirnov_omv"][:, 3:] = (codes_pert["mirnov_omv"][:, 3:] + 5) % 16

    with torch.no_grad():
        # 1. Causal mode (mode_id=0, temporal_causal=True): frames 0..2 MUST be 100% invariant to future perturbation
        h_c1 = model.encode(codes, acts, soft_hi_weight=soft, temporal_causal=True, mode_id=0)
        h_c2 = model.encode(codes_pert, acts, soft_hi_weight=soft, temporal_causal=True, mode_id=0)
        assert h_c1.shape == (2, 6, 1 + cfg.tokens_per_frame, cfg.d_model)  # Zero extra prefix tokens!
        assert torch.allclose(h_c1[:, :3], h_c2[:, :3], atol=0.0)

        # 2. Bidirectional mode (mode_id=1, temporal_causal=False): frames 0..2 MUST see future perturbation
        h_b1 = model.encode(codes, acts, soft_hi_weight=soft, temporal_causal=False, mode_id=1)
        h_b2 = model.encode(codes_pert, acts, soft_hi_weight=soft, temporal_causal=False, mode_id=1)
        assert not torch.allclose(h_b1[:, :3], h_b2[:, :3], atol=1e-5)

        # 3. mode_embed itself differentiates mode_id=0 vs mode_id=1 even with identical causal attention
        h_m0 = model.encode(codes, acts, soft_hi_weight=soft, temporal_causal=True, mode_id=0)
        h_m1 = model.encode(codes, acts, soft_hi_weight=soft, temporal_causal=True, mode_id=1)
        assert not torch.allclose(h_m0, h_m1, atol=1e-5)

        # 4. slice_modalities preserves mode_embed
        sub = model.slice_modalities(["mirnov_omv", "efit_scalars"])
        assert sub.mode_embed is not None
        assert torch.equal(sub.mode_embed.weight, model.mode_embed.weight)

    # 5. training_loss runs cleanly in both causal & bidir modes
    model.train()
    l_c = model.training_loss(codes, acts, soft_hi_weight=soft, temporal_causal=True, mode_id=0)
    l_b = model.training_loss(codes, acts, soft_hi_weight=soft, temporal_causal=False, mode_id=1)
    assert torch.isfinite(l_c) and torch.isfinite(l_b)
    (l_c + l_b).backward()
    assert model.mode_embed.weight.grad is not None


def test_fpp_balanced_mod_weights_preset() -> None:
    all_fpp_mods = [m.name for m in dv4.CANONICAL_MODALITIES_V4] + [
        "rbb",
        "hxr_disruption",
        "divertor_ir",
        "pf_passive",
    ]
    w = dv4.resolve_mod_weights_v4("", all_fpp_mods, preset="fpp_balanced")
    assert w["efit_scalars"] == 0.12
    assert w["efit_shape_psi"] == 0.08
    assert w["thomson_te"] == 0.06
    assert w["thomson_ne"] == 0.06
    assert w["magnetics_slow"] == 0.08
    assert w["actuators_out"] == 0.08
    assert abs((w["mirnov_omv"] + w["mirnov_cc"]) - 0.22) < 1e-9
    for new_mod in ("rbb", "hxr_disruption", "divertor_ir", "pf_passive"):
        assert w[new_mod] > 0.0


def test_v4_train_dynamics_bidir_mode_cpu_smoke(tmp_path) -> None:
    """End-to-end 2-step CPU smoke test with --use_mode_embed 1 --p_bidir_mode 1.0 (AUDIT-006 regression guard)."""
    import importlib.util
    import json
    import sys
    import warnings
    from pathlib import Path

    cfg = _tiny_cfg(use_mode_embed=True)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    out_dir = tmp_path / "run"

    # Write minimal synthetic v4 cache
    manifest = {
        "modalities": {
            m.name: {
                "family": m.family,
                "n_tok": m.n_tok,
                "codebook_size": m.codebook_size,
                "vocab_size": m.codebook_size,
                "missing_code": m.missing_code,
                "ordered_soft": m.ordered_soft,
            }
            for m in cfg.modalities
        }
    }
    (cache_dir / "_codec_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (cache_dir / "splits.json").write_text(
        json.dumps({"train": [1001, 1002], "val": [1003], "test": [1004]}), encoding="utf-8"
    )
    f_len = 6
    for s in (1001, 1002, 1003, 1004):
        codes_s, soft_s, acts_s = _dummy_inputs(cfg, b=1, f=f_len)
        entry = {
            "shot": s,
            "t0_s": 0.0,
            "dt_s": 0.005,
            "n_frames": f_len,
            "n_live": f_len,
            "live": torch.ones(f_len, dtype=torch.bool),
            "present": {m.name: True for m in cfg.modalities},
            "codes": {k: v[0].to(torch.int16) for k, v in codes_s.items()},
            "soft_hi_weight": {k: v[0].to(torch.float16) for k, v in soft_s.items()},
            "actuators": acts_s[0].to(torch.float16),
            "phase_id": torch.zeros(f_len, dtype=torch.int8),
            "hazard_target": torch.zeros(f_len, dtype=torch.int8),
            "hazard_mask": torch.ones(f_len, dtype=torch.bool),
            "ttd_targets": torch.zeros((f_len, 3), dtype=torch.int8),
        }
        torch.save(entry, cache_dir / f"{s}.pt")

    script_path = Path(__file__).resolve().parents[4] / "scripts" / "mast" / "v4_train_dynamics.py"
    spec = importlib.util.spec_from_file_location("v4_train_dynamics_bidir_test", script_path)
    assert spec is not None and spec.loader is not None
    trainer = importlib.util.module_from_spec(spec)
    sys.modules["v4_train_dynamics_bidir_test"] = trainer
    spec.loader.exec_module(trainer)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rc = trainer.run(
            [
                "--cache_dir", str(cache_dir),
                "--out_dir", str(out_dir),
                "--preset", "custom",
                "--d_model", "32",
                "--depth", "2",
                "--n_heads", "4",
                "--ffn_mult", "2",
                "--window_frames", "6",
                "--use_mode_embed", "1",
                "--p_bidir_mode", "1.0",
                "--p_full_target_mask", "0.70",
                "--dirichlet_alpha", "0.2",
                "--p_consec_block_mask", "0.30",
                "--mod_weights_preset", "fpp_balanced",
                "--force_cpu", "1",
                "--num_workers", "0",
                "--batch_size", "2",
                "--accum_steps", "1",
                "--steps", "2",
                "--warmup_steps", "1",
                "--log_every", "1",
                "--val_every", "2",
                "--ckpt_every", "2",
                "--snapshot_every", "2",
                "--no_oversample",
            ]
        )
    assert rc == 0
    assert (out_dir / "dynamics_latest.pt").is_file() or (out_dir / "dynamics_best.pt").is_file()


def test_resolve_v4_split_train_cap_spans_early_mid_late_campaigns(tmp_path) -> None:
    """Confirm train_cap=1000 uses deterministic shuffled subsampling across early/mid/late MAST campaigns."""
    import json

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)

    # 3,000 train shots evenly spanning early (11766..17999), mid (18000..24999), late (25000..30471)
    early = list(range(12000, 13000))
    mid = list(range(20000, 21000))
    late = list(range(28000, 29000))
    train_all = early + mid + late
    val_all = [30001, 30002]
    test_all = [30101, 30102]

    (cache_dir / "splits.json").write_text(
        json.dumps({"train": train_all, "val": val_all, "test": test_all}), encoding="utf-8"
    )
    for s in train_all + val_all + test_all:
        (cache_dir / f"{s}.pt").touch()

    tr1, va1, te1 = dv4.resolve_v4_split(cache_dir, train_cap=1000, seed=42, write=False, log=None)
    tr2, _, _ = dv4.resolve_v4_split(cache_dir, train_cap=1000, seed=42, write=False, log=None)
    assert tr1 == tr2  # deterministic
    assert len(tr1) == 1000
    assert not (set(tr1) & (set(va1) | set(te1)))

    ints = [int(s) for s in tr1]
    n_early = sum(1 for s in ints if s < 18000)
    n_mid = sum(1 for s in ints if 18000 <= s < 25000)
    n_late = sum(1 for s in ints if s >= 25000)
    # Each campaign should have ~333 shots (strictly > 250, proving no chronological prefix bias!)
    assert n_early > 250 and n_mid > 250 and n_late > 250


def test_v4_dataset_set_epoch_propagates_to_persistent_workers(tmp_path) -> None:
    """AUDIT-011 regression guard: set_epoch() must change sampled windows under persistent_workers=True."""
    from torch.utils.data import DataLoader

    cfg = _tiny_cfg()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)

    f_len = 60
    # Encode frame index directly into actuators[:, 0] so we can inspect exact window start offset!
    for s in (1001, 1002, 1003, 1004):
        codes_s, soft_s, acts_s = _dummy_inputs(cfg, b=1, f=f_len)
        acts_0 = acts_s[0].clone()
        acts_0[:, 0] = torch.arange(f_len, dtype=torch.float32)
        entry = {
            "shot": s,
            "t0_s": 0.0,
            "dt_s": 0.005,
            "n_frames": f_len,
            "n_live": f_len,
            "live": torch.ones(f_len, dtype=torch.bool),
            "present": {m.name: True for m in cfg.modalities},
            "codes": {k: v[0].to(torch.int16) for k, v in codes_s.items()},
            "soft_hi_weight": {k: v[0].to(torch.float16) for k, v in soft_s.items()},
            "actuators": acts_0.to(torch.float16),
            "phase_id": torch.zeros(f_len, dtype=torch.int8),
            "hazard_target": torch.zeros(f_len, dtype=torch.int8),
            "hazard_mask": torch.ones(f_len, dtype=torch.bool),
            "ttd_targets": torch.zeros((f_len, 3), dtype=torch.int8),
        }
        torch.save(entry, cache_dir / f"{s}.pt")

    ds = dv4.V4FrameCodeDataset(
        cache_dir,
        ["1001", "1002", "1003", "1004"],
        modalities=cfg.modalities,
        window_frames=8,
        window_sample="live",
        preload_ram=True,
        seed=123,
    )
    loader = DataLoader(
        ds,
        batch_size=2,
        shuffle=False,
        num_workers=2,
        persistent_workers=True,
        collate_fn=dv4.V4TrainingCollator(cfg, sample_masks=False),
    )
    try:
        ds.set_epoch(0)
        ep0_starts = [int(round(float(b["actuators"][i, 0, 0]))) for b in loader for i in range(b["actuators"].shape[0])]
        ds.set_epoch(1)
        ep1_starts = [int(round(float(b["actuators"][i, 0, 0]))) for b in loader for i in range(b["actuators"].shape[0])]
        ds.set_epoch(2)
        ep2_starts = [int(round(float(b["actuators"][i, 0, 0]))) for b in loader for i in range(b["actuators"].shape[0])]
    finally:
        del loader

    assert ep0_starts != ep1_starts
    assert ep1_starts != ep2_starts


def test_model_ema_v4_fp32_no_bf16_ulp_freeze() -> None:
    """AUDIT-016 regression guard: ModelEMAV4 defaults to FP32 and converges (<1e-4) over 10k steps at decay=0.999."""
    m = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        m.weight.fill_(1.0)
    ema = dv4.ModelEMAV4(m, decay=0.999, update_every=1)
    assert ema.dtype == torch.float32
    assert ema.shadow["weight"].dtype == torch.float32

    with torch.no_grad():
        m.weight.zero_()
    for step in range(1, 10_001):
        ema.update(m, step)
    max_val = float(ema.shadow["weight"].abs().max().item())
    assert max_val < 1e-4, f"ModelEMAV4 froze / failed to converge: max={max_val}"

