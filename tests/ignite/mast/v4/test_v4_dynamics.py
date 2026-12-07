"""Comprehensive CPU unit tests for IGNITE FAIR-MAST v4 1B dynamics, Muon, and trainer."""

from __future__ import annotations

import importlib.util
import json
import math
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch

from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4 as dv4
from tokamak_foundation_model.ignite.mast.v4.muon import (
    HybridMuonAdamW,
    Muon,
    build_v4_optimizer,
    partition_v4_parameters,
    zeropower_via_newtonschulz5,
)


def _tiny_modalities() -> tuple[dv4.ModalitySpecV4, ...]:
    return (
        dv4.ModalitySpecV4("mirnov_omv", "spectro", 4, 32, None, False),
        dv4.ModalitySpecV4("mirnov_cc", "spectro", 4, 32, None, False),
        dv4.ModalitySpecV4("dalpha", "fastts", 2, 32, None, False),
        dv4.ModalitySpecV4("camera_rgb", "video", 3, 33, 32, False),
        dv4.ModalitySpecV4("magnetics_slow", "slowts", 4, 257, 256, True),
        dv4.ModalitySpecV4("actuators_out", "slowts", 3, 257, 256, True),
    )


def _tiny_cfg(**overrides: Any) -> dv4.IGNITEv4Config:
    base = dict(
        modalities=_tiny_modalities(),
        d_model=64,
        depth=4,
        n_heads=4,
        ffn_mult=4,
        d_ff=128,
        dropout=0.0,
        grad_ckpt_mode="none",
        actuator_dim=16,
        act_cross_attn=True,
        use_termination_head=True,
        train_frames=8,
    )
    base.update(overrides)
    return dv4.IGNITEv4Config(**base)


def _synthetic_batch(
    cfg: dv4.IGNITEv4Config, b: int = 2, f: int = 6, seed: int = 0
) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    codes: dict[str, torch.Tensor] = {}
    soft: dict[str, torch.Tensor] = {}
    for m in cfg.modalities:
        hi = m.missing_code if m.missing_code is not None else m.codebook_size
        codes[m.name] = torch.randint(0, hi, (b, f, m.n_tok), generator=g)
        if m.ordered_soft:
            soft[m.name] = torch.rand((b, f, m.n_tok), generator=g)
    acts = torch.randn((b, f, cfg.actuator_dim), generator=g)
    live = torch.ones((b, f), dtype=torch.bool)
    live[1, -1] = False
    present = torch.ones((b, cfg.n_modalities), dtype=torch.float32)
    phase_id = torch.randint(0, dv4.NUM_PHASES_V4, (b, f), generator=g)
    hazard_target = torch.zeros((b, f), dtype=torch.long)
    hazard_target[0, -1] = 2
    hazard_mask = torch.ones((b, f), dtype=torch.bool)
    hazard_mask[1, -1] = False
    ttd_targets = torch.randint(0, 2, (b, f, 3), generator=g).float()
    return {
        "codes": codes,
        "soft_hi_weight": soft,
        "actuators": acts,
        "live": live,
        "present": present,
        "phase_id": phase_id,
        "hazard_target": hazard_target,
        "hazard_mask": hazard_mask,
        "ttd_targets": ttd_targets,
    }


def _load_script_module(rel_path: str, name: str):
    root = Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location(name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Preset & 1B parameter count verification (instant via meta device)
# ---------------------------------------------------------------------------


def test_presets_and_1b_param_counts() -> None:
    expected_ranges = {
        "smoke_d512": (55e6, 70e6),
        "d1024_L16": (275e6, 315e6),
        "d1024_L24": (410e6, 460e6),
        "v4_1b": (0.93e9, 1.08e9),
    }
    assert dv4.TOKENS_PER_FRAME_V4 == 596
    assert len(dv4.CANONICAL_MODALITIES_V4) == 19

    for preset, (lo, hi) in expected_ranges.items():
        cfg = dv4.IGNITEv4Config.from_preset(preset)
        with torch.device("meta"):
            model = dv4.IGNITEv4Model(cfg)
        n_params = sum(p.numel() for p in model.parameters())
        assert lo <= n_params <= hi, f"{preset}: {n_params / 1e6:.2f}M outside [{lo/1e6:.0f}M, {hi/1e6:.0f}M]"


# ---------------------------------------------------------------------------
# 2. Hoisted Dual-Clock Physical-Time RoPE
# ---------------------------------------------------------------------------


def test_dual_clock_rope_wall_vs_plasma_and_offset() -> None:
    rope = dv4.DualClockTemporalRoPE(head_dim=16, n_heads=8, dt_s=0.005, t_ref_s=0.005, tau_char_s=0.050)
    assert rope.n_wall_heads == 4 and rope.n_plasma_heads == 4

    cos_mast, sin_mast = rope.precompute_cos_sin(6, device=torch.device("cpu"), tau_char_s=0.050)
    cos_d3d, sin_d3d = rope.precompute_cos_sin(6, device=torch.device("cpu"), tau_char_s=0.250)
    assert cos_mast.shape == (1, 8, 6, 16)

    # Wall-clock heads (0..3) are invariant to tau_char_s; plasma heads (4..7) change with tau_char_s
    assert torch.allclose(cos_mast[:, :4], cos_d3d[:, :4])
    assert torch.allclose(sin_mast[:, :4], sin_d3d[:, :4])
    assert not torch.allclose(cos_mast[:, 4:], cos_d3d[:, 4:])

    # Frame offset alignment: frame_offset=3, seq_len=2 matches slice [:, :, 3:5, :]
    cos_off, sin_off = rope.precompute_cos_sin(2, device=torch.device("cpu"), frame_offset=3, tau_char_s=0.050)
    assert torch.allclose(cos_off, cos_mast[:, :, 3:5, :], atol=1e-6)
    assert torch.allclose(sin_off, sin_mast[:, :, 3:5, :], atol=1e-6)

    # 2D t_sec support (packed sequences)
    t_2d = torch.tensor([[0.0, 0.005, 0.010], [0.0, 0.050, 0.100]])
    cos_2d, sin_2d = rope.precompute_cos_sin(3, device=torch.device("cpu"), t_sec=t_2d)
    assert cos_2d.shape == (2, 8, 3, 16)
    assert not torch.allclose(cos_2d[0], cos_2d[1])


# ---------------------------------------------------------------------------
# 3. 1B Stability: QK-Norm, RMSNorm, SwiGLU, Init Scaling, Device Token
# ---------------------------------------------------------------------------


def test_stability_components_init_and_device_token() -> None:
    torch.manual_seed(42)
    cfg = _tiny_cfg(d_model=128, depth=12, n_heads=8, d_ff=256)
    model = dv4.IGNITEv4Model(cfg)

    # Check RMSNorm, QK-Norm, SwiGLU
    blk = model.blocks[0]
    assert isinstance(blk.sn, torch.nn.RMSNorm)
    assert isinstance(blk.tn, torch.nn.RMSNorm)
    assert isinstance(blk.fn, torch.nn.RMSNorm)
    assert isinstance(model.out_norm, torch.nn.RMSNorm)
    assert isinstance(blk.spatial.q_norm, torch.nn.RMSNorm)
    assert isinstance(blk.spatial.k_norm, torch.nn.RMSNorm)
    assert isinstance(blk.temporal.q_norm, torch.nn.RMSNorm)
    assert isinstance(blk.temporal.k_norm, torch.nn.RMSNorm)
    assert isinstance(blk.ffn, dv4.SwiGLUFFN)

    # Check N(0, 0.02) embed init and 1/sqrt(3L) residual out-proj init
    emb_std = float(model.tok.code_embed["mirnov_omv"].weight.detach().std().item())
    assert 0.014 < emb_std < 0.026
    expected_resid = 0.02 / math.sqrt(3.0 * cfg.depth)
    proj_std = float(blk.spatial.proj.weight.detach().std().item())
    w2_std = float(blk.ffn.w2.weight.detach().std().item())
    assert 0.6 * expected_resid < proj_std < 1.4 * expected_resid
    assert 0.6 * expected_resid < w2_std < 1.4 * expected_resid
    assert model.act_cross is not None
    assert float(model.act_cross.o.weight.detach().abs().max().item()) == 0.0

    # Multi-device token changes representations between MAST and DIII-D
    batch = _synthetic_batch(cfg, b=2, f=4)
    model.eval()
    with torch.no_grad():
        h_mast = model.encode(batch["codes"], batch["actuators"], soft_hi_weight=batch["soft_hi_weight"], device_id="mast")
        h_d3d = model.encode(batch["codes"], batch["actuators"], soft_hi_weight=batch["soft_hi_weight"], device_id="diiid")
    assert h_mast.shape == (2, 4, 1 + cfg.tokens_per_frame, cfg.d_model)
    assert not torch.allclose(h_mast, h_d3d)


# ---------------------------------------------------------------------------
# 4. Logit Z-Loss, Per-Modality Label Smoothing & TerminationHeadV4
# ---------------------------------------------------------------------------


def test_z_loss_label_smoothing_and_termination_head() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg(z_loss_weight=1e-4)
    model = dv4.IGNITEv4Model(cfg)
    batch = _synthetic_batch(cfg, b=2, f=5)

    mcfg = dv4.V4MaskConfig()
    assert mcfg.smoothing_for("mirnov_omv") == pytest.approx(0.05)
    assert mcfg.smoothing_for("mirnov_cc") == pytest.approx(0.05)
    assert mcfg.smoothing_for("magnetics_slow") == pytest.approx(0.0)

    metrics_z: dict[str, torch.Tensor] = {}
    loss_z = model.training_loss(
        batch["codes"],
        batch["actuators"],
        soft_hi_weight=batch["soft_hi_weight"],
        present=batch["present"],
        live=batch["live"],
        mask_cfg=mcfg,
        generator=torch.Generator().manual_seed(99),
        ratio_override=0.5,
        phase_id=batch["phase_id"],
        hazard_target=batch["hazard_target"],
        hazard_mask=batch["hazard_mask"],
        ttd_targets=batch["ttd_targets"],
        term_loss_weight=0.1,
        z_loss_weight=1e-4,
        metrics_out=metrics_z,
    )
    assert torch.isfinite(loss_z)
    assert float(metrics_z["z_loss"].item()) > 0.0
    assert float(metrics_z["term_loss"].item()) > 0.0

    # Zero z-loss produces strictly smaller loss on the exact same mask
    metrics_no_z: dict[str, torch.Tensor] = {}
    loss_no_z = model.training_loss(
        batch["codes"],
        batch["actuators"],
        soft_hi_weight=batch["soft_hi_weight"],
        present=batch["present"],
        live=batch["live"],
        mask_cfg=mcfg,
        generator=torch.Generator().manual_seed(99),
        ratio_override=0.5,
        phase_id=batch["phase_id"],
        hazard_target=batch["hazard_target"],
        hazard_mask=batch["hazard_mask"],
        ttd_targets=batch["ttd_targets"],
        term_loss_weight=0.1,
        z_loss_weight=0.0,
        metrics_out=metrics_no_z,
    )
    assert float(metrics_no_z["z_loss"].item()) == 0.0
    assert float(loss_z.detach().item()) > float(loss_no_z.detach().item())

    # Dual-gate hysteresis stopping rule
    haz_probs = torch.tensor(
        [
            [[0.9, 0.05, 0.05], [0.3, 0.5, 0.2], [0.2, 0.6, 0.2]],  # 2 consec p_eos >= 0.5 -> STOP
            [[0.9, 0.05, 0.05], [0.9, 0.05, 0.05], [0.3, 0.5, 0.2]],  # only 1 frame >= 0.5 -> CONTINUE
        ]
    )
    stop = dv4.TerminationHeadV4.should_stop_eos(haz_probs, tau_eos=0.50, hysteresis_frames=2)
    assert stop.tolist() == [True, False]


# ---------------------------------------------------------------------------
# 5. Muon Optimizer & HybridMuonAdamW
# ---------------------------------------------------------------------------


def test_muon_newton_schulz_and_hybrid_optimizer() -> None:
    torch.manual_seed(7)
    g = torch.randn(32, 64)
    u = zeropower_via_newtonschulz5(g, steps=5, use_bf16=False)
    assert u.shape == g.shape
    gram = u @ u.T
    # Newton-Schulz quintic converges singular values near 1 (within ~0.15 in 5 steps)
    off_diag = (gram - torch.diag(gram.diag())).abs().max().item()
    assert off_diag < 0.15
    assert 0.6 < gram.diag().mean().item() < 1.3

    cfg = _tiny_cfg()
    model = dv4.IGNITEv4Model(cfg)
    muon_p, adamw_d, adamw_nd = partition_v4_parameters(model)
    assert len(muon_p) > 0
    assert all(p.ndim == 2 for p in muon_p)
    assert len(muon_p) + len(adamw_d) + len(adamw_nd) == sum(1 for _ in model.parameters())

    opt = build_v4_optimizer(model, optimizer_type="muon", lr=1e-3, weight_decay=0.05)
    assert isinstance(opt, HybridMuonAdamW)
    assert isinstance(opt.muon, Muon)
    assert isinstance(opt.adamw, torch.optim.AdamW)

    batch = _synthetic_batch(cfg, b=2, f=4)
    w_before = model.blocks[0].spatial.qkv.weight.detach().clone()
    opt.zero_grad(set_to_none=True)
    loss = model.training_loss(
        batch["codes"],
        batch["actuators"],
        soft_hi_weight=batch["soft_hi_weight"],
        present=batch["present"],
        live=batch["live"],
        ratio_override=0.5,
        phase_id=batch["phase_id"],
        hazard_target=batch["hazard_target"],
        hazard_mask=batch["hazard_mask"],
        ttd_targets=batch["ttd_targets"],
    )
    loss.backward()
    opt.step()
    assert not torch.allclose(w_before, model.blocks[0].spatial.qkv.weight)

    # State dict round-trip
    sd = opt.state_dict()
    opt2 = build_v4_optimizer(model, optimizer_type="muon", lr=1e-3, weight_decay=0.05)
    opt2.load_state_dict(sd)
    assert len(opt2.param_groups) == len(opt.param_groups)


# ---------------------------------------------------------------------------
# 6. Zero-Sync CPU Collator, RAM-Resident Dataset, Grad Ckpt, WSD & EMA
# ---------------------------------------------------------------------------


def _write_synthetic_cache(cache_dir: Path, cfg: dv4.IGNITEv4Config, n_shots: int = 4) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"modalities": {m.name: m.to_dict() for m in cfg.modalities}}
    (cache_dir / "_codec_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    g = torch.Generator().manual_seed(123)
    shot_ids = [10000 + i for i in range(n_shots)]
    for sid in shot_ids:
        n_fr = 10
        codes = {
            m.name: torch.randint(0, m.missing_code or m.codebook_size, (n_fr, m.n_tok), generator=g, dtype=torch.int16)
            for m in cfg.modalities
        }
        soft = {
            m.name: torch.rand((n_fr, m.n_tok), generator=g, dtype=torch.float16)
            for m in cfg.modalities
            if m.ordered_soft
        }
        entry = {
            "shot": sid,
            "n_frames": n_fr,
            "n_live": n_fr - 1,
            "live": torch.tensor([True] * (n_fr - 1) + [False]),
            "present": {m.name: True for m in cfg.modalities},
            "codes": codes,
            "soft_hi_weight": soft,
            "actuators": torch.randn((n_fr, cfg.actuator_dim), generator=g, dtype=torch.float16),
            "phase_id": torch.tensor([0, 1, 2, 2, 2, 3, 4, 5, 6, -1], dtype=torch.int8),
            "hazard_target": torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1, -1], dtype=torch.int8),
            "hazard_mask": torch.tensor([True] * 9 + [False], dtype=torch.bool),
            "ttd_targets": torch.zeros((n_fr, 3), dtype=torch.int8),
        }
        torch.save(entry, cache_dir / f"{sid}.pt")

    splits = {"train": shot_ids[:2], "val": shot_ids[2:3], "test": shot_ids[3:]}
    (cache_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")


def test_zero_sync_collator_ram_dataset_grad_ckpt_and_ema(tmp_path: Path) -> None:
    cfg = _tiny_cfg(train_frames=6)
    _write_synthetic_cache(tmp_path, cfg, n_shots=4)

    train_shots, val_shots, test_shots = dv4.resolve_v4_split(tmp_path, write=False, log=None)
    assert len(train_shots) == 2 and len(val_shots) == 1 and len(test_shots) == 1

    ds_disk = dv4.V4FrameCodeDataset(tmp_path, train_shots, cfg.modalities, window_frames=6, window_sample="first", preload_ram=False)
    ds_ram = dv4.V4FrameCodeDataset(tmp_path, train_shots, cfg.modalities, window_frames=6, window_sample="first", preload_ram=True)
    assert ds_ram._ram_cache is not None and len(ds_ram._ram_cache) == 2

    item_disk = ds_disk[0]
    item_ram = ds_ram[0]
    assert torch.equal(item_disk["codes"]["mirnov_omv"], item_ram["codes"]["mirnov_omv"])
    assert torch.allclose(item_disk["actuators"], item_ram["actuators"], atol=1e-3)

    collator = dv4.V4TrainingCollator(cfg, sample_masks=True, seed=9)
    batch = collator([ds_ram[0], ds_ram[1]])
    assert "premasked" in batch
    assert set(batch["premasked"]["target_mask"].keys()) == {m.name for m in cfg.modalities}

    # Test all 3 grad_ckpt_modes ("none", "full", "selective") forward + backward
    for mode in ("none", "full", "selective"):
        m_cfg = _tiny_cfg(train_frames=6, grad_ckpt_mode=mode)
        model = dv4.IGNITEv4Model(m_cfg)
        loss = model.training_loss(
            batch["codes"],
            batch["actuators"],
            soft_hi_weight=batch["soft_hi_weight"],
            present=batch["present"],
            live=batch["live"],
            premasked=batch["premasked"],
            device_id=batch["device_id"],
            phase_id=batch["phase_id"],
            hazard_target=batch["hazard_target"],
            hazard_mask=batch["hazard_mask"],
            ttd_targets=batch["ttd_targets"],
        )
        loss.backward()
        assert torch.isfinite(loss)
        # Every parameter received a gradient (critical for DDP static_graph=True!)
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad for {name} in mode={mode}"

    # WSD LR schedule checks
    assert dv4.wsd_lr(0, 100, 1e-3, warmup_steps=10, decay_steps=20) == pytest.approx(1e-4)
    assert dv4.wsd_lr(9, 100, 1e-3, warmup_steps=10, decay_steps=20) == pytest.approx(1e-3)
    assert dv4.wsd_lr(50, 100, 1e-3, warmup_steps=10, decay_steps=20) == pytest.approx(1e-3)
    assert dv4.wsd_lr(99, 100, 1e-3, warmup_steps=10, decay_steps=20, min_lr_ratio=0.0) == pytest.approx(0.0)

    # ModelEMAV4 update & context-manager swap
    model = dv4.IGNITEv4Model(cfg)
    ema = dv4.ModelEMAV4(model, decay=0.9, update_every=1)
    orig_w = model.blocks[0].spatial.qkv.weight.detach().clone()
    with torch.no_grad():
        model.blocks[0].spatial.qkv.weight.add_(1.0)
    ema.update(model, step=1)
    with ema.apply_to(model):
        swapped = model.blocks[0].spatial.qkv.weight.detach().clone()
        assert not torch.allclose(swapped, orig_w + 1.0)
    assert torch.allclose(model.blocks[0].spatial.qkv.weight, orig_w + 1.0)


# ---------------------------------------------------------------------------
# 7. Exact KV-Cache Equivalence (HistoryCacheV4 vs Full encode())
# ---------------------------------------------------------------------------


def test_kv_cache_equivalence() -> None:
    torch.manual_seed(11)
    cfg = _tiny_cfg(d_model=64, depth=3, n_heads=4, d_ff=128)
    model = dv4.IGNITEv4Model(cfg).eval()
    batch = _synthetic_batch(cfg, b=2, f=5, seed=55)

    with torch.no_grad():
        full_logits, full_term = model(
            batch["codes"],
            batch["actuators"],
            soft_hi_weight=batch["soft_hi_weight"],
            device_id="mast",
            return_termination=True,
        )

        # Prefill 3 frames, extend 1 frame, query 5th frame
        seed_codes = {k: v[:, :3] for k, v in batch["codes"].items()}
        seed_soft = {k: v[:, :3] for k, v in batch["soft_hi_weight"].items()}
        cache = model.start_history_cache(
            seed_codes,
            batch["actuators"][:, :3],
            soft_hi_weight=seed_soft,
            device_id="mast",
            max_len=8,
        )
        assert cache.length == 3

        f3_codes = {k: v[:, 3:4] for k, v in batch["codes"].items()}
        f3_soft = {k: v[:, 3:4] for k, v in batch["soft_hi_weight"].items()}
        term_f3 = model.extend_history_cache(
            cache, f3_codes, batch["actuators"][:, 3:4], frame_soft_hi_weight=f3_soft
        )
        assert cache.length == 4
        assert term_f3 is not None and full_term is not None
        assert torch.allclose(term_f3["phase_logits"], full_term["phase_logits"][:, 3:4], atol=1e-5)

        f4_codes = {k: v[:, 4:5] for k, v in batch["codes"].items()}
        f4_soft = {k: v[:, 4:5] for k, v in batch["soft_hi_weight"].items()}
        cached_logits, term_f4 = model.next_frame_logits(
            cache,
            f4_codes,
            batch["actuators"][:, 4:5],
            frame_soft_hi_weight=f4_soft,
            return_termination=True,
        )
        for m in cfg.modalities:
            assert torch.allclose(cached_logits[m.name], full_logits[m.name][:, 4:5], atol=1e-5)
        assert term_f4 is not None
        assert torch.allclose(term_f4["hazard_logits"], full_term["hazard_logits"][:, 4:5], atol=1e-5)


# ---------------------------------------------------------------------------
# 8. CLI Smoke Tests: v4_train_dynamics.py & v4_nccl_probe_16gpu.py (CPU)
# ---------------------------------------------------------------------------


def test_v4_trainer_and_nccl_probe_cpu_smoke(tmp_path: Path) -> None:
    cfg = _tiny_cfg(train_frames=6)
    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "run"
    _write_synthetic_cache(cache_dir, cfg, n_shots=4)

    trainer = _load_script_module("scripts/mast/v4_train_dynamics.py", "v4_train_dynamics_mod")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rc = trainer.run(
            [
                "--cache_dir", str(cache_dir),
                "--out_dir", str(out_dir),
                "--preset", "custom",
                "--d_model", "64",
                "--depth", "2",
                "--n_heads", "4",
                "--ffn_mult", "4",
                "--window_frames", "6",
                "--optimizer", "muon",
                "--lr_schedule", "wsd",
                "--grad_ckpt", "selective",
                "--preload_ram", "1",
                "--fp8", "1",
                "--ema", "1",
                "--ema_every", "1",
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
            ]
        )
    assert rc == 0
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "loss_history.jsonl").is_file()
    assert (out_dir / "train_log.csv").is_file()
    assert (out_dir / "val_metrics.json").is_file()
    assert (out_dir / "dynamics_latest.pt").is_file()
    assert (out_dir / "dynamics_step00002.pt").is_file()

    # Load EMA weights cleanly from saved checkpoint
    loaded, loaded_cfg, ckpt = dv4.load_v4_checkpoint(out_dir / "dynamics_latest.pt", use_ema=True)
    assert loaded_cfg.d_model == 64 and ckpt["step"] == 2
    assert isinstance(loaded, dv4.IGNITEv4Model)

    # NCCL probe CPU smoke test
    probe = _load_script_module("scripts/mast/v4_nccl_probe_16gpu.py", "v4_nccl_probe_mod")
    probe_json = tmp_path / "probe.json"
    summary = probe.run_probe(
        [
            "--force_cpu", "1",
            "--sizes_mb", "0.25",
            "--dtypes", "fp32",
            "--warmup", "1",
            "--iters", "2",
            "--json_out", str(probe_json),
        ]
    )
    assert summary["correctness_ok"] is True
    assert probe_json.is_file()
