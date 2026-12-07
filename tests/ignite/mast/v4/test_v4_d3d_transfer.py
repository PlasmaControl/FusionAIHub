"""CPU unit tests for Exp G (scripts/mast/v4_d3d_transfer_experiment.py)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "mast" / "v4_d3d_transfer_experiment.py"


def _load_exp_module():
    spec = importlib.util.spec_from_file_location("v4_d3d_transfer_experiment", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v4_d3d_transfer_experiment"] = mod
    spec.loader.exec_module(mod)
    return mod


exp = _load_exp_module()
from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4


def _tiny_v4_cfg(depth: int = 2, d_model: int = 32, n_heads: int = 4) -> dynamics_v4.IGNITEv4Config:
    mods = (
        dynamics_v4.ModalitySpecV4("mirnov_omv", "spectro", 4, 16, None, False),
        dynamics_v4.ModalitySpecV4("dalpha", "fastts", 3, 16, None, False),
        dynamics_v4.ModalitySpecV4("efit_scalars", "slowts", 4, 257, 256, True),
        dynamics_v4.ModalitySpecV4("bolometer", "slowts", 3, 257, 256, True),
    )
    return dynamics_v4.IGNITEv4Config(
        modalities=mods,
        d_model=d_model,
        depth=depth,
        n_heads=n_heads,
        ffn_mult=2,
        dropout=0.1,
        grad_ckpt_mode="none",
        actuator_dim=16,
        act_cross_attn=True,
        use_termination_head=True,
        train_frames=6,
    )


def _make_fake_d3d_ckpt(path: Path, cfg: dynamics_v4.IGNITEv4Config) -> dict[str, torch.Tensor]:
    torch.manual_seed(123)
    ref_model = exp.D3DToMASTTransferModel(cfg, arm="scratch_full", ffn_mult=cfg.ffn_mult)
    sd = {}
    for k, v in ref_model.blocks.state_dict().items():
        sd[f"backbone.blocks.{k}"] = v.clone()
    for k, v in ref_model.out_norm.state_dict().items():
        sd[f"backbone.out_norm.{k}"] = v.clone()
    # Add dummy DIII-D tokenizer keys to mirror real checkpoint layout
    sd["backbone.tok.frame_embed.weight"] = torch.randn(100, cfg.d_model)
    sd["backbone.act_embed.weight"] = torch.randn(cfg.d_model, 88)
    torch.save(
        {
            "model": sd,
            "step": 21200,
            "cfg_depth": cfg.depth,
            "cfg_d_model": cfg.d_model,
            "cfg_n_heads": cfg.n_heads,
        },
        path,
    )
    return sd


def _make_synthetic_batch(cfg: dynamics_v4.IGNITEv4Config, b: int = 2, f: int = 6):
    torch.manual_seed(7)
    codes = {}
    soft = {}
    for m in cfg.modalities:
        if m.ordered_soft:
            codes[m.name] = torch.randint(0, 255, (b, f, m.n_tok), dtype=torch.long)
            soft[m.name] = torch.rand(b, f, m.n_tok, dtype=torch.float32)
        else:
            codes[m.name] = torch.randint(0, m.codebook_size, (b, f, m.n_tok), dtype=torch.long)
    acts = torch.randn(b, f, cfg.actuator_dim, dtype=torch.float32)
    present = torch.ones(b, len(cfg.modalities), dtype=torch.bool)
    live = torch.ones(b, f, dtype=torch.bool)
    phase_id = torch.randint(0, cfg.n_phases, (b, f), dtype=torch.long)
    hazard_target = torch.zeros(b, f, dtype=torch.long)
    hazard_mask = torch.ones(b, f, dtype=torch.bool)
    ttd_targets = torch.zeros(b, f, cfg.n_ttd_horizons, dtype=torch.long)
    return {
        "codes": codes,
        "soft_hi_weight": soft,
        "actuators": acts,
        "present": present,
        "live": live,
        "phase_id": phase_id,
        "hazard_target": hazard_target,
        "hazard_mask": hazard_mask,
        "ttd_targets": ttd_targets,
    }


def test_four_arms_param_parity_and_gradient_flow(tmp_path: Path) -> None:
    cfg = _tiny_v4_cfg(depth=2, d_model=32, n_heads=4)
    fake_ckpt = tmp_path / "fake_d3d.pt"
    d3d_sd = _make_fake_d3d_ckpt(fake_ckpt, cfg)
    batch = _make_synthetic_batch(cfg)

    m_d3d_frozen, _ = exp.build_transfer_model(
        cfg, arm="d3d_frozen_trunk", d3d_ckpt=fake_ckpt, ffn_mult=cfg.ffn_mult, seed=1
    )
    m_rand_frozen, _ = exp.build_transfer_model(
        cfg, arm="random_frozen_trunk", d3d_ckpt=None, ffn_mult=cfg.ffn_mult, seed=2
    )
    m_d3d_ft, _ = exp.build_transfer_model(
        cfg, arm="d3d_full_ft", d3d_ckpt=fake_ckpt, ffn_mult=cfg.ffn_mult, seed=3
    )
    m_scratch, _ = exp.build_transfer_model(
        cfg, arm="scratch_full", d3d_ckpt=None, ffn_mult=cfg.ffn_mult, seed=4
    )

    # 1. Exact trainable & total parameter parity between d3d_frozen_trunk and random_frozen_trunk
    pc_d3d = m_d3d_frozen.parameter_counts()
    pc_rand = m_rand_frozen.parameter_counts()
    assert pc_d3d == pc_rand
    assert pc_d3d["trunk_trainable"] == 0
    assert pc_d3d["adapter_trainable"] > 0
    assert pc_d3d["trainable"] == pc_d3d["adapter_trainable"]

    # 2. Bit-for-bit DIII-D trunk weight loading
    assert torch.equal(
        m_d3d_frozen.blocks[0].spatial.qkv.weight,
        d3d_sd["backbone.blocks.0.spatial.qkv.weight"],
    )
    assert torch.equal(
        m_d3d_ft.blocks[1].ffn.net[0].weight,
        d3d_sd["backbone.blocks.1.ffn.net.0.weight"],
    )

    # 3. Frozen trunk stays in eval() mode during train() and has exact zero weight delta
    for frozen_m in (m_d3d_frozen, m_rand_frozen):
        frozen_m.train()
        assert not frozen_m.blocks.training
        assert not frozen_m.out_norm.training
        w_trunk_before = frozen_m.blocks[0].spatial.qkv.weight.detach().clone()
        w_adapter_before = frozen_m.input_proj.weight.detach().clone()

        opt = exp._build_optimizer(frozen_m, adapter_lr=1e-2, trunk_lr=1e-3, weight_decay=0.0)
        loss = frozen_m.training_loss(**batch)
        loss.backward()
        opt.step()

        assert torch.equal(frozen_m.blocks[0].spatial.qkv.weight, w_trunk_before)
        assert not torch.equal(frozen_m.input_proj.weight, w_adapter_before)

    # 4. d3d_full_ft uses two distinct LR groups (trunk_lr < adapter_lr) and updates both
    m_d3d_ft.train()
    opt_ft = exp._build_optimizer(m_d3d_ft, adapter_lr=3e-4, trunk_lr=1e-4, weight_decay=0.05)
    lrs = sorted({g["lr"] for g in opt_ft.param_groups})
    assert lrs == [1e-4, 3e-4]
    w_trunk_before = m_d3d_ft.blocks[0].spatial.qkv.weight.detach().clone()
    w_adapter_before = m_d3d_ft.input_proj.weight.detach().clone()
    loss_ft = m_d3d_ft.training_loss(**batch)
    loss_ft.backward()
    opt_ft.step()
    assert not torch.equal(m_d3d_ft.blocks[0].spatial.qkv.weight, w_trunk_before)
    assert not torch.equal(m_d3d_ft.input_proj.weight, w_adapter_before)

    # 5. scratch_full trains end-to-end
    m_scratch.train()
    opt_sc = exp._build_optimizer(m_scratch, adapter_lr=3e-4, trunk_lr=3e-4, weight_decay=0.05)
    loss_sc = m_scratch.training_loss(**batch)
    assert torch.isfinite(loss_sc)
    loss_sc.backward()
    opt_sc.step()


def test_history_cache_rollout_parity_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    cfg = _tiny_v4_cfg(depth=2, d_model=32, n_heads=4)
    model, _ = exp.build_transfer_model(cfg, arm="random_frozen_trunk", ffn_mult=cfg.ffn_mult, seed=11)
    model.eval()
    batch = _make_synthetic_batch(cfg, b=1, f=5)

    # Full forward pass on all 5 frames
    with torch.no_grad():
        h_full = model.encode(
            batch["codes"], batch["actuators"], soft_hi_weight=batch["soft_hi_weight"]
        )
        logits_full = model.tok.logits(h_full)

        # Cached rollout: seed with first 3 frames, then query frame 3 and extend to frame 4
        seed_c = {k: v[:, :3] for k, v in batch["codes"].items()}
        seed_w = {k: v[:, :3] for k, v in batch["soft_hi_weight"].items()}
        cache = model.start_history_cache(seed_c, batch["actuators"][:, :3], soft_hi_weight=seed_w)

        f3_c = {k: v[:, 3:4] for k, v in batch["codes"].items()}
        f3_w = {k: v[:, 3:4] for k, v in batch["soft_hi_weight"].items()}
        logits_f3 = model.next_frame_logits(cache, f3_c, batch["actuators"][:, 3:4], frame_soft_hi_weight=f3_w)
        term_f3 = model.extend_history_cache(cache, f3_c, batch["actuators"][:, 3:4], frame_soft_hi_weight=f3_w)
        assert cache.length == 4
        assert term_f3 is not None and term_f3["phase_logits"].shape == (1, 1, cfg.n_phases)

        f4_c = {k: v[:, 4:5] for k, v in batch["codes"].items()}
        f4_w = {k: v[:, 4:5] for k, v in batch["soft_hi_weight"].items()}
        logits_f4 = model.next_frame_logits(cache, f4_c, batch["actuators"][:, 4:5], frame_soft_hi_weight=f4_w)

        for m in cfg.modalities:
            assert torch.allclose(logits_f3[m.name][:, 0], logits_full[m.name][:, 3], atol=1e-4)
            assert torch.allclose(logits_f4[m.name][:, 0], logits_full[m.name][:, 4], atol=1e-4)

    # Checkpoint save & load roundtrip
    ckpt_p = tmp_path / "transfer_best.pt"
    torch.save(
        {
            "arm": model.arm,
            "step": 42,
            "cfg": cfg.to_dict(),
            "ffn_mult": cfg.ffn_mult,
            "max_frames": model.max_frames,
            "use_io_proj": model.use_io_proj,
            "model": model.state_dict(),
        },
        ckpt_p,
    )
    loaded, doc = exp.load_transfer_checkpoint(ckpt_p, device="cpu")
    assert doc["step"] == 42
    with torch.no_grad():
        h_loaded = loaded.encode(
            batch["codes"], batch["actuators"], soft_hi_weight=batch["soft_hi_weight"]
        )
    assert torch.allclose(h_full, h_loaded, atol=1e-5)


def test_isometry_metrics_rotation_shear_and_noise() -> None:
    rng = np.random.default_rng(0)
    n, d_x, d_y = 200, 16, 24
    X = rng.normal(size=(n, d_x))

    # 1. Exact semi-orthogonal isometric embedding (16 -> 24, mimicking d=1024 -> d=1536)
    Q, _ = np.linalg.qr(rng.normal(size=(d_y, d_x)))  # (24, 16) with Q^T Q = I_16
    Y_iso = 2.5 * (X @ Q.T) + rng.normal(size=(1, d_y))
    m_iso = exp.compute_isometry_metrics(X, Y_iso, fit_frac=0.5, ridge_alpha=1e-4, knn_ks=(10, 20), seed=0)
    assert m_iso["linear_cka"] > 0.9999
    assert m_iso["procrustes_r2"] > 0.9999
    assert m_iso["ridge_r2"] > 0.9999
    assert abs(m_iso["isometry_gap_r2"]) < 1e-3
    assert m_iso["mutual_knn"]["10"] > 0.999

    # 2. Strong non-isometric linear shear -> Ridge R^2 ~ 1.0, Procrustes R^2 lower -> Isometry Gap > 0
    scales = np.geomspace(0.05, 20.0, d_x)
    Y_shear = (X * scales[None, :]) @ Q.T
    m_shear = exp.compute_isometry_metrics(X, Y_shear, fit_frac=0.5, ridge_alpha=1e-4, knn_ks=(10,), seed=0)
    assert m_shear["ridge_r2"] > 0.99
    assert m_shear["procrustes_r2"] < 0.85
    assert m_shear["isometry_gap_r2"] > 0.15

    # 3. Independent noise -> low CKA and non-positive held-out Procrustes R^2
    Y_noise = rng.normal(size=(n, d_x))
    m_noise = exp.compute_isometry_metrics(X, Y_noise, fit_frac=0.5, ridge_alpha=10.0, knn_ks=(10,), seed=0)
    assert m_noise["linear_cka"] < 0.25
    assert m_noise["procrustes_r2"] < 0.15


def test_subsystem_pooling_and_train_shot_subsampling() -> None:
    cfg = _tiny_v4_cfg(depth=2, d_model=32, n_heads=4)
    h = torch.randn(2, 5, cfg.tokens_per_frame, cfg.d_model)
    live = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, False]],
        dtype=torch.bool,
    )
    pooled = exp.pool_subsystems_from_hidden(h, cfg, live_mask=live)
    assert pooled["core_mhd"].shape == (7, cfg.d_model)
    assert pooled["edge_divertor"].shape == (7, cfg.d_model)
    assert pooled["global"].shape == (7, cfg.d_model)

    # Deterministic train-shot subsampling (100/500/2000/0)
    pool = list(range(1000, 3500))
    s100_a = exp.subsample_train_shots(pool, 100, seed=42)
    s100_b = exp.subsample_train_shots(pool, 100, seed=42)
    assert len(s100_a) == 100 and s100_a == s100_b
    assert len(exp.subsample_train_shots(pool, 500, seed=42)) == 500
    assert len(exp.subsample_train_shots(pool, 2000, seed=42)) == 2000
    assert len(exp.subsample_train_shots(pool, 0, seed=42)) == len(pool)


def test_layer_extraction_parity_for_isometry() -> None:
    cfg = _tiny_v4_cfg(depth=2, d_model=32, n_heads=4)
    batch = _make_synthetic_batch(cfg, b=2, f=4)

    native = dynamics_v4.IGNITEv4Model(cfg).eval()
    transfer, _ = exp.build_transfer_model(cfg, arm="random_frozen_trunk", ffn_mult=cfg.ffn_mult, seed=5)
    transfer.eval()

    with torch.no_grad():
        h_native_full = native.encode(
            batch["codes"], batch["actuators"], soft_hi_weight=batch["soft_hi_weight"]
        )
        layers_native = exp._extract_native_v4_layers(
            native, batch["codes"], batch["actuators"], batch["soft_hi_weight"], [0, 1]
        )
        # Apply out_norm to final block output -> must match encode() diagnostic slice bit-for-bit
        h_last_normed = native.out_norm(layers_native[1])
        assert torch.allclose(h_last_normed, native.tok._strip_prefix(h_native_full), atol=1e-5)

        h_tr_out, layers_tr = transfer.encode(
            batch["codes"],
            batch["actuators"],
            soft_hi_weight=batch["soft_hi_weight"],
            return_layer_indices=[0, 1],
        )
        assert set(layers_tr.keys()) == {0, 1}
        assert layers_tr[1].shape == (2, 4, cfg.tokens_per_frame, cfg.d_model)
        assert torch.allclose(transfer.output_proj(transfer.out_norm(layers_tr[1])), h_tr_out, atol=1e-5)


@pytest.mark.skipif(
    not exp.DEFAULT_D3D_CKPT.is_file(),
    reason="DIII-D nc1/IGNITE-v4 checkpoint not present on disk",
)
def test_real_d3d_checkpoint_trunk_extraction_metadata() -> None:
    trunk_sd, meta = exp.extract_d3d_trunk_state_dict(exp.DEFAULT_D3D_CKPT)
    assert meta["depth"] == 48
    assert meta["d_model"] == 1024
    assert meta["n_heads"] == 16
    assert meta["ffn_mult"] == 4
    assert "blocks.0.spatial.qkv.weight" in trunk_sd
    assert "blocks.47.ffn.net.3.weight" in trunk_sd
    assert "out_norm.weight" in trunk_sd


def test_audit010_new_control_arms_ignite_init_and_permuted_norms(tmp_path: Path) -> None:
    cfg = _tiny_v4_cfg(depth=4, d_model=32, n_heads=4)
    fake_ckpt = tmp_path / "fake_d3d.pt"
    _make_fake_d3d_ckpt(fake_ckpt, cfg)
    batch = _make_synthetic_batch(cfg)

    m_d3d, _ = exp.build_transfer_model(cfg, arm="d3d_frozen_trunk", d3d_ckpt=fake_ckpt, ffn_mult=cfg.ffn_mult, seed=1)
    m_perm_frz, _ = exp.build_transfer_model(
        cfg, arm="d3d_permuted_frozen_trunk", d3d_ckpt=fake_ckpt, ffn_mult=cfg.ffn_mult, seed=1
    )
    m_perm_ft, _ = exp.build_transfer_model(
        cfg, arm="d3d_permuted_ft", d3d_ckpt=fake_ckpt, ffn_mult=cfg.ffn_mult, seed=1
    )
    m_rand, _ = exp.build_transfer_model(cfg, arm="random_frozen_trunk", ffn_mult=cfg.ffn_mult, seed=2)
    m_adp, _ = exp.build_transfer_model(cfg, arm="adapters_only", ffn_mult=cfg.ffn_mult, seed=3)

    # 1. Exact param parity across all 3 frozen-trunk arms
    assert m_d3d.parameter_counts() == m_perm_frz.parameter_counts() == m_rand.parameter_counts()
    assert m_perm_frz.parameter_counts()["trunk_trainable"] == 0

    # 2. Permuted trunk preserves exact per-layer Frobenius norm & sorted elements, but destroys structure
    w_orig = m_d3d.blocks[0].spatial.qkv.weight
    w_perm = m_perm_frz.blocks[0].spatial.qkv.weight
    assert not torch.equal(w_orig, w_perm)
    assert torch.allclose(w_orig.norm(), w_perm.norm(), atol=1e-5)
    assert torch.equal(torch.sort(w_orig.reshape(-1)).values, torch.sort(w_perm.reshape(-1)).values)

    # 3. IGNITE N(0, 0.02) + 1/sqrt(3L) residual-scaled init on random_frozen_trunk
    qkv_std = float(m_rand.blocks[0].spatial.qkv.weight.std())
    proj_std = float(m_rand.blocks[0].spatial.proj.weight.std())
    assert qkv_std < 0.05  # N(0, 0.02), NOT PyTorch default ~1/sqrt(32)=0.177
    assert proj_std < qkv_std  # depth-scaled residual out-proj

    # 4. d3d_permuted_ft updates trunk; adapters_only has 0 blocks and runs loss + KV-cache cleanly
    m_perm_ft.train()
    opt_p = exp._build_optimizer(m_perm_ft, adapter_lr=3e-4, trunk_lr=1e-4, weight_decay=0.01)
    w_before = m_perm_ft.blocks[0].spatial.qkv.weight.detach().clone()
    m_perm_ft.training_loss(**batch).backward()
    opt_p.step()
    assert not torch.equal(m_perm_ft.blocks[0].spatial.qkv.weight, w_before)

    assert len(m_adp.blocks) == 0 and m_adp.parameter_counts()["trunk_total"] == 0
    m_adp.train()
    loss_adp = m_adp.training_loss(**batch)
    assert torch.isfinite(loss_adp)
    loss_adp.backward()
    m_adp.eval()
    with torch.no_grad():
        seed_c = {k: v[:1, :2] for k, v in batch["codes"].items()}
        cache = m_adp.start_history_cache(seed_c, batch["actuators"][:1, :2])
        nxt_c = {k: v[:1, 2:3] for k, v in batch["codes"].items()}
        lg = m_adp.next_frame_logits(cache, nxt_c, batch["actuators"][:1, 2:3])
        assert set(lg.keys()) == {m.name for m in cfg.modalities}


def test_audit010_3way_isometry_split_deterministic_eval_and_rigor_export(tmp_path: Path) -> None:
    # 1. Strict 3-way shot-level split (zero overlap, campaign-balanced)
    shots = list(range(12000, 12100)) + list(range(20000, 20100)) + list(range(28000, 28100))
    f_s, s_s, e_s = exp.split_shots_3way(shots, fit_frac=0.50, select_frac=0.25, seed=42)
    assert len(f_s) == 150 and len(s_s) == 75 and len(e_s) == 75
    assert not (set(f_s) & set(s_s)) and not (set(f_s) & set(e_s)) and not (set(s_s) & set(e_s))

    # 2. Campaign-stratified val permutation
    val_perm = exp.permute_val_shots(shots, seed=42)
    first64 = [int(x) for x in val_perm[:64]]
    assert any(x < 18000 for x in first64) and any(x >= 25000 for x in first64)

    # 3. Deterministic evaluate_validation (zero RNG swing across consecutive calls)
    cfg = _tiny_v4_cfg(depth=2, d_model=32, n_heads=4)
    model, _ = exp.build_transfer_model(cfg, arm="random_frozen_trunk", ffn_mult=cfg.ffn_mult, seed=9)
    batch = _make_synthetic_batch(cfg, b=2, f=6)
    val_loader = [batch, batch]
    mw = {m.name: 1.0 for m in cfg.modalities}
    ev1 = exp.evaluate_validation(model, val_loader, device=torch.device("cpu"), mod_weights=mw, max_batches=2, seed=1234)
    ev2 = exp.evaluate_validation(model, val_loader, device=torch.device("cpu"), mod_weights=mw, max_batches=2, seed=1234)
    assert ev1["gen_loss"] == ev2["gen_loss"]
    assert ev1["val_loss"] == ev2["val_loss"]
    assert ev1["n_val_shots"] == 4

    # 4. Rigor export schema for v3_rigor_eval_suite.py --rollout_pt
    fake_rec = {
        "shot": 21516,
        "n_frames": 10,
        "k0": 4,
        "decoded_seeds": [
            {"slow": {"rollout": {"summary-ip": np.ones(10, dtype=np.float32) * 5e5}}},
            {"slow": {"rollout": {"summary-ip": np.ones(10, dtype=np.float32) * 7e5}}},
        ],
    }
    pt_p = exp.export_records_for_rigor_suite([fake_rec], tmp_path / "rollouts.pt", model_label="d3d_frozen_s0")
    loaded = torch.load(pt_p, map_location="cpu", weights_only=False)
    assert loaded["model_label"] == "d3d_frozen_s0"
    assert 21516 in loaded["shots"]
    assert np.allclose(loaded["shots"][21516]["slow"]["rollout"]["summary-ip"], 6e5)

    # 5. Control checkpoint parser
    parsed = exp._parse_control_ckpts("perm=/a/b.pt,rand=/c/d.pt")
    assert parsed == [("perm", "/a/b.pt"), ("rand", "/c/d.pt")]


def test_audit010_train_mode_epoch_budget_and_best_gen_ckpt(tmp_path: Path) -> None:
    import json

    cfg = _tiny_v4_cfg(depth=2, d_model=32, n_heads=4)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    out_dir = tmp_path / "run"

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
        json.dumps({"train": [1001, 1002, 1003, 1004], "val": [2001, 2002], "test": [3001]}),
        encoding="utf-8",
    )
    for s in (1001, 1002, 1003, 1004, 2001, 2002, 3001):
        b = _make_synthetic_batch(cfg, b=1, f=6)
        torch.save(
            {
                "shot": s,
                "t0_s": 0.0,
                "dt_s": 0.005,
                "n_frames": 6,
                "n_live": 6,
                "live": torch.ones(6, dtype=torch.bool),
                "present": {m.name: True for m in cfg.modalities},
                "codes": {k: v[0].to(torch.int16) for k, v in b["codes"].items()},
                "soft_hi_weight": {k: v[0].to(torch.float16) for k, v in b["soft_hi_weight"].items()},
                "actuators": b["actuators"][0].to(torch.float16),
                "phase_id": torch.zeros(6, dtype=torch.int8),
                "hazard_target": torch.zeros(6, dtype=torch.int8),
                "hazard_mask": torch.ones(6, dtype=torch.bool),
                "ttd_targets": torch.zeros((6, 3), dtype=torch.int8),
            },
            cache_dir / f"{s}.pt",
        )

    args = exp.build_arg_parser().parse_args(
        [
            "--mode", "train",
            "--arm", "adapters_only",
            "--cache_dir", str(cache_dir),
            "--out_dir", str(out_dir),
            "--depth", "2",
            "--d_model", "32",
            "--n_heads", "4",
            "--ffn_mult", "2",
            "--window_frames", "6",
            "--batch_size", "2",
            "--accum_steps", "1",
            "--max_steps", "100",
            "--max_epochs", "2",
            "--eval_every", "2",
            "--log_every", "2",
            "--max_val_batches", "2",
            "--num_workers", "0",
            "--cpu",
            "--seed", "42",
        ]
    )
    # Patch actuator_dim in tiny cache -> 16
    cfg_patch = _tiny_v4_cfg(depth=2, d_model=32, n_heads=4)
    orig_cfg_cls = exp.dynamics_v4.IGNITEv4Config

    def _cfg_with_act16(*a, **kw):
        kw["actuator_dim"] = 16
        return orig_cfg_cls(*a, **kw)

    exp.dynamics_v4.IGNITEv4Config = _cfg_with_act16  # type: ignore[assignment]
    try:
        summary = exp.run_train_mode(args)
    finally:
        exp.dynamics_v4.IGNITEv4Config = orig_cfg_cls  # type: ignore[assignment]

    assert summary["total_steps"] == 4  # 2 epochs * (4 shots / bs=2)
    assert (out_dir / "transfer_best_gen.pt").is_file()
    assert (out_dir / "transfer_best.pt").is_file()
    assert (out_dir / "transfer_last.pt").is_file()
    assert (out_dir / "summary.json").is_file()
    assert math.isfinite(summary["best_gen_loss"])


def test_lpft_two_stage_schedule_and_exact_trunk_freeze(tmp_path: Path) -> None:
    # 1. Exact backward compatibility when adapter_warmup_steps == 0
    for s in (0, 50, 150, 1000, 1999):
        ref = exp._cosine_lr(s, 2000, 3e-4, 150)
        got = exp._compute_group_lr(
            s, total_steps=2000, role="adapter", base_lr=3e-4, warmup_steps=150, adapter_warmup_steps=0
        )
        assert math.isclose(ref, got, rel_tol=1e-12, abs_tol=1e-15)

    # 2. Two-stage LP-FT schedule properties
    assert exp._compute_group_lr(
        0, total_steps=2000, role="trunk", base_lr=4.5e-5, warmup_steps=150, adapter_warmup_steps=400
    ) == 0.0
    assert exp._compute_group_lr(
        399, total_steps=2000, role="trunk", base_lr=4.5e-5, warmup_steps=150, adapter_warmup_steps=400
    ) == 0.0
    lr_a_peak = exp._compute_group_lr(
        49, total_steps=2000, role="adapter", base_lr=3e-4, warmup_steps=150, adapter_warmup_steps=400, adapter_warmup_lr=1e-3
    )
    assert math.isclose(lr_a_peak, 1e-3, rel_tol=1e-6)
    lr_a_s1_end = exp._compute_group_lr(
        399, total_steps=2000, role="adapter", base_lr=3e-4, warmup_steps=150, adapter_warmup_steps=400, adapter_warmup_lr=1e-3
    )
    lr_a_s2_start = exp._compute_group_lr(
        400, total_steps=2000, role="adapter", base_lr=3e-4, warmup_steps=150, adapter_warmup_steps=400, adapter_warmup_lr=1e-3
    )
    assert abs(lr_a_s1_end - lr_a_s2_start) < 1e-5
    lr_t_s2_start = exp._compute_group_lr(
        400, total_steps=2000, role="trunk", base_lr=4.5e-5, warmup_steps=150, adapter_warmup_steps=400
    )
    assert 0.0 < lr_t_s2_start < 4.5e-5

    # 3. Stage 1 bit-for-bit trunk freeze + zero AdamW trunk state, then Stage 2 unfreeze
    cfg = _tiny_v4_cfg(depth=2, d_model=32, n_heads=4)
    fake_ckpt = tmp_path / "fake_d3d.pt"
    _make_fake_d3d_ckpt(fake_ckpt, cfg)
    batch = _make_synthetic_batch(cfg)

    model, _ = exp.build_transfer_model(cfg, arm="d3d_full_ft", d3d_ckpt=fake_ckpt, ffn_mult=cfg.ffn_mult, seed=5)
    opt = exp._build_optimizer(model, adapter_lr=1e-2, trunk_lr=1.5e-3, weight_decay=0.05)
    model.set_trunk_trainable(False)
    model.train()

    w_trunk_0 = model.blocks[0].spatial.qkv.weight.detach().clone()
    w_adapter_0 = model.input_proj.weight.detach().clone()

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = model.training_loss(**batch)
        loss.backward()
        opt.step()

    assert torch.equal(model.blocks[0].spatial.qkv.weight, w_trunk_0)
    assert not torch.equal(model.input_proj.weight, w_adapter_0)
    # AdamW must not have initialized any moment buffers for frozen trunk params
    assert len(opt.state[model.blocks[0].spatial.qkv.weight]) == 0

    # Stage 2 unfreeze: both trunk and adapter update cleanly
    model.set_trunk_trainable(True)
    opt.zero_grad(set_to_none=True)
    loss2 = model.training_loss(**batch)
    loss2.backward()
    opt.step()
    assert not torch.equal(model.blocks[0].spatial.qkv.weight, w_trunk_0)
    assert len(opt.state[model.blocks[0].spatial.qkv.weight]) > 0


def test_trunk_lora_zero_init_frozen_base_and_ckpt_roundtrip(tmp_path: Path) -> None:
    cfg = _tiny_v4_cfg(depth=2, d_model=32, n_heads=4)
    fake_ckpt = tmp_path / "fake_d3d.pt"
    _make_fake_d3d_ckpt(fake_ckpt, cfg)
    batch = _make_synthetic_batch(cfg, b=1, f=5)

    m_base, _ = exp.build_transfer_model(cfg, arm="d3d_full_ft", d3d_ckpt=fake_ckpt, ffn_mult=cfg.ffn_mult, seed=9)
    m_lora, meta = exp.build_transfer_model(
        cfg,
        arm="d3d_full_ft",
        d3d_ckpt=fake_ckpt,
        ffn_mult=cfg.ffn_mult,
        seed=9,
        trunk_lora_rank=4,
        trunk_lora_alpha=8.0,
        trunk_lora_dropout=0.05,
    )
    assert meta["trunk_lora_wrapped_linears"] == 6 * cfg.depth
    assert m_lora.trunk_lora_rank == 4
    assert m_lora.trunk_lora_alpha == 8.0

    # 1. Exact zero-init equivalence (lora_B = 0 => identical hidden states before training)
    m_base.eval()
    m_lora.eval()
    with torch.no_grad():
        h_base = m_base.encode(batch["codes"], batch["actuators"], soft_hi_weight=batch["soft_hi_weight"])
        h_lora = m_lora.encode(batch["codes"], batch["actuators"], soft_hi_weight=batch["soft_hi_weight"])
    assert torch.allclose(h_base, h_lora, atol=1e-6)

    # 2. Base trunk weights permanently frozen; only lora_A / lora_B trainable inside trunk
    for name, p in m_lora.blocks.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            assert p.requires_grad, f"Expected {name} trainable"
        else:
            assert not p.requires_grad, f"Expected base param {name} frozen"
    for p in m_lora.out_norm.parameters():
        assert not p.requires_grad

    # 3. Stage 1 freeze -> Stage 2 LoRA unfreeze preserves base weights bit-for-bit
    opt = exp._build_optimizer(m_lora, adapter_lr=1e-2, trunk_lr=5e-3, weight_decay=0.05)
    qkv_mod = m_lora.blocks[0].spatial.qkv
    assert isinstance(qkv_mod, exp.LoRALinear)
    base_w0 = qkv_mod.base.weight.detach().clone()
    lora_b0 = qkv_mod.lora_B.detach().clone()

    m_lora.set_trunk_trainable(False)
    m_lora.train()
    opt.zero_grad(set_to_none=True)
    m_lora.training_loss(**batch).backward()
    opt.step()
    assert torch.equal(qkv_mod.base.weight, base_w0)
    assert torch.equal(qkv_mod.lora_B, lora_b0)

    m_lora.set_trunk_trainable(True)
    opt.zero_grad(set_to_none=True)
    m_lora.training_loss(**batch).backward()
    opt.step()
    assert torch.equal(qkv_mod.base.weight, base_w0)
    assert not torch.equal(qkv_mod.lora_B, lora_b0)

    # 4. KV-cached rollout parity + strict checkpoint round-trip
    m_lora.eval()
    with torch.no_grad():
        h_full = m_lora.encode(batch["codes"], batch["actuators"], soft_hi_weight=batch["soft_hi_weight"])
        logits_full = m_lora.tok.logits(h_full)
        seed_c = {k: v[:, :3] for k, v in batch["codes"].items()}
        seed_w = {k: v[:, :3] for k, v in batch["soft_hi_weight"].items()}
        cache = m_lora.start_history_cache(seed_c, batch["actuators"][:, :3], soft_hi_weight=seed_w)
        f3_c = {k: v[:, 3:4] for k, v in batch["codes"].items()}
        f3_w = {k: v[:, 3:4] for k, v in batch["soft_hi_weight"].items()}
        logits_f3 = m_lora.next_frame_logits(cache, f3_c, batch["actuators"][:, 3:4], frame_soft_hi_weight=f3_w)
        for m in cfg.modalities:
            assert torch.allclose(logits_f3[m.name][:, 0], logits_full[m.name][:, 3], atol=1e-4)

    ckpt_p = tmp_path / "transfer_lora.pt"
    torch.save(
        {
            "arm": m_lora.arm,
            "step": 10,
            "cfg": cfg.to_dict(),
            "ffn_mult": m_lora.ffn_mult,
            "max_frames": m_lora.max_frames,
            "use_io_proj": m_lora.use_io_proj,
            "trunk_lora_rank": m_lora.trunk_lora_rank,
            "trunk_lora_alpha": m_lora.trunk_lora_alpha,
            "trunk_lora_dropout": m_lora.trunk_lora_dropout,
            "model": m_lora.state_dict(),
        },
        ckpt_p,
    )
    loaded, doc = exp.load_transfer_checkpoint(ckpt_p, device="cpu")
    assert doc["trunk_lora_rank"] == 4
    with torch.no_grad():
        h_loaded = loaded.encode(batch["codes"], batch["actuators"], soft_hi_weight=batch["soft_hi_weight"])
    assert torch.allclose(h_full, h_loaded, atol=1e-5)


