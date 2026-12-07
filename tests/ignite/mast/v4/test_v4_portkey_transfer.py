"""CPU unit tests for PortKey cross-reactor transfer interface (ConformalPlatosKey, REG, subspace init)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCRIPTS_MAST = _REPO_ROOT / "scripts" / "mast"
if str(_SCRIPTS_MAST) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_MAST))

import v4_d3d_transfer_experiment as expg  # noqa: E402
from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4, portkey_transfer  # noqa: E402


def _make_tiny_cfg(d_model: int = 64, depth: int = 2, n_heads: int = 4) -> dynamics_v4.IGNITEv4Config:
    mods = (
        dynamics_v4.ModalitySpecV4(name="mirnov_omv", family="fast", n_tok=8, codebook_size=64, ordered_soft=False),
        dynamics_v4.ModalitySpecV4(name="camera_rgb", family="video", n_tok=6, codebook_size=64, ordered_soft=False),
        dynamics_v4.ModalitySpecV4(name="efit_scalars", family="slow", n_tok=4, codebook_size=256, ordered_soft=True),
        dynamics_v4.ModalitySpecV4(name="thomson_te", family="slow", n_tok=4, codebook_size=256, ordered_soft=True),
    )
    return dynamics_v4.IGNITEv4Config(
        modalities=mods,
        d_model=d_model,
        depth=depth,
        n_heads=n_heads,
        ffn_mult=2,
        dropout=0.0,
        grad_ckpt_mode="none",
        act_cross_attn=True,
        use_termination_head=True,
        actuator_dim=16,
        train_frames=8,
    )


def _make_fake_d3d_ckpt(tmp_path: Path, d_model: int = 64, depth: int = 2, n_heads: int = 4) -> Path:
    gen = torch.Generator(device="cpu").manual_seed(123)
    sd: dict[str, torch.Tensor] = {}
    d3d_mods = portkey_transfer.D3D_CANONICAL_MODALITIES
    sd["backbone.tok.modality_embed.weight"] = torch.randn(len(d3d_mods), d_model, generator=gen) * 0.83
    sd["backbone.tok.frame_embed.weight"] = torch.randn(100, d_model, generator=gen) * 0.78
    sd["backbone.act_embed.weight"] = torch.randn(d_model, 32, generator=gen) * 0.158
    sd["backbone.act_embed.bias"] = torch.randn(d_model, generator=gen) * 0.33
    for m in d3d_mods:
        n_pos = 16 if m in ("mirnov", "mhr", "ece") else 6
        sd[f"backbone.tok.code_embed.{m}.weight"] = torch.randn(129, d_model, generator=gen) * 0.83
        sd[f"backbone.tok.heads.{m}.weight"] = torch.randn(128, d_model, generator=gen) * 0.125
        sd[f"backbone.tok.heads.{m}.bias"] = torch.zeros(128)
        sd[f"backbone.tok.pos_embed.{m}.weight"] = torch.randn(n_pos, d_model, generator=gen) * 0.85

    # Include valid trunk blocks matching tiny cfg
    cfg = _make_tiny_cfg(d_model=d_model, depth=depth, n_heads=n_heads)
    dummy = expg.D3DToMASTTransferModel(cfg, arm="scratch_full", ffn_mult=2, max_frames=128)
    for k, v in dummy.blocks.state_dict().items():
        sd[f"backbone.blocks.{k}"] = v
    for k, v in dummy.out_norm.state_dict().items():
        sd[f"backbone.out_norm.{k}"] = v

    ckpt_p = tmp_path / "fake_d3d.pt"
    torch.save(
        {
            "model": sd,
            "step": 21200,
            "cfg_depth": depth,
            "cfg_d_model": d_model,
            "cfg_n_heads": n_heads,
            "modalities": [(m, "slowts", 4, 128) for m in d3d_mods],
        },
        ckpt_p,
    )
    return ckpt_p


def test_conformal_platos_key_identity_orthogonality_and_grads() -> None:
    key_1024 = portkey_transfer.ConformalPlatosKey(1024, rank_rot=64, rank_shear=32)
    n_params = sum(p.numel() for p in key_1024.parameters())
    assert n_params == 196_609  # ~197K

    key = portkey_transfer.ConformalPlatosKey(64, rank_rot=16, rank_shear=8)
    x = torch.randn(2, 4, 10, 64, requires_grad=True)
    y = key(x)
    # Exact identity at init
    assert torch.allclose(y, x, atol=1e-6)

    # Non-zero gradients at step 0 for B, V, log_s
    loss = (y * torch.randn_like(y)).sum()
    loss.backward()
    assert key.rot_B.grad is not None and key.rot_B.grad.abs().max().item() > 0.0
    assert key.shear_V.grad is not None and key.shear_V.grad.abs().max().item() > 0.0
    assert key.log_s.grad is not None and key.log_s.grad.abs().item() > 0.0

    # Strict orthogonality R^T R = I when shear_V = 0, log_s = 0 and rot_B != 0
    with torch.no_grad():
        key.rot_B.normal_(0.0, 0.25)
        key.shear_V.zero_()
        key.log_s.zero_()
        eye = torch.eye(64)
        r_mat = key(eye)
        gram = r_mat.T @ r_mat
        assert torch.allclose(gram, eye, atol=1e-5)

    # BF16 autocast safety (regression test for matmul downcast before linalg.solve)
    x_amp = torch.randn(2, 4, 10, 64, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_amp = key(x_amp)
        y_amp.sum().backward()
    assert torch.isfinite(y_amp).all()
    assert x_amp.grad is not None and torch.isfinite(x_amp.grad).all()


def test_portkey_step0_norm_and_scale_matched_control() -> None:
    """Verify Step-0 ||x_0||_2 lies in [45, 58] at d=1024 (fixing 41x norm collapse)."""
    cfg = _make_tiny_cfg(d_model=1024, depth=1, n_heads=16)
    d3d_real = expg.DEFAULT_D3D_CKPT

    for init_mode in ("scale_matched_random", "portkey"):
        if init_mode == "portkey" and not d3d_real.is_file():
            pytest.skip("Real DIII-D checkpoint not present on this host")
        model = expg.D3DToMASTTransferModel(
            cfg,
            arm="scratch_full",
            ffn_mult=2,
            max_frames=128,
            use_io_proj=True,
            adapter_init=init_mode,
            n_reg_tokens=4,
        )
        if init_mode == "portkey":
            portkey_transfer.apply_portkey_init(model, d3d_real, seed=0)
        else:
            portkey_transfer.apply_scale_matched_random_init(model, seed=0)

        codes = {
            m.name: torch.randint(0, m.codebook_size, (2, 4, m.n_tok))
            for m in cfg.modalities
        }
        acts = torch.randn(2, 4, cfg.actuator_dim)
        x0 = model._embed_inputs(codes, acts)
        assert x0.shape == (2, 4, 4 + cfg.tokens_per_frame, 1024)
        diag_norms = x0[:, :, 4:, :].norm(dim=-1)
        mean_norm = float(diag_norms.mean().item())
        assert 45.0 <= mean_norm <= 58.0, f"{init_mode}: mean ||x_0||_2={mean_norm:.2f} outside [45, 58]"


def test_portkey_kv_cache_parity_and_ckpt_roundtrip(tmp_path: Path) -> None:
    ckpt_d3d = _make_fake_d3d_ckpt(tmp_path, d_model=64, depth=2, n_heads=4)
    cfg = _make_tiny_cfg(d_model=64, depth=2, n_heads=4)
    model, meta = expg.build_transfer_model(
        cfg,
        arm="d3d_full_ft",
        d3d_ckpt=ckpt_d3d,
        ffn_mult=2,
        max_frames=128,
        use_io_proj=True,
        seed=7,
        adapter_init="portkey",
        n_reg_tokens=4,
        platos_key_rank_rot=16,
        platos_key_rank_shear=8,
    )
    model.eval()
    assert model.n_reg_tokens == 4
    assert isinstance(model.input_proj, portkey_transfer.ConformalPlatosKey)
    assert isinstance(model.output_proj, portkey_transfer.ConformalPlatosKey)

    # Perturb ConformalPlatosKey slightly so non-identity path is exercised
    with torch.no_grad():
        model.input_proj.rot_B.normal_(0.0, 0.1)
        model.input_proj.shear_V.normal_(0.0, 0.05)
        model.output_proj.rot_B.normal_(0.0, 0.1)

    b, f_seed = 2, 3
    codes_all = {
        m.name: torch.randint(0, m.codebook_size, (b, f_seed + 1, m.n_tok))
        for m in cfg.modalities
    }
    acts_all = torch.randn(b, f_seed + 1, cfg.actuator_dim)

    with torch.no_grad():
        h_full = model.encode(codes_all, acts_all)
        logits_full = model.tok.logits_last(h_full)

        seed_codes = {k: v[:, :f_seed] for k, v in codes_all.items()}
        next_codes = {k: v[:, f_seed : f_seed + 1] for k, v in codes_all.items()}
        cache = model.start_history_cache(seed_codes, acts_all[:, :f_seed])
        logits_kv = model.next_frame_logits(cache, next_codes, acts_all[:, f_seed : f_seed + 1])
        term = model.extend_history_cache(cache, next_codes, acts_all[:, f_seed : f_seed + 1])

    assert term is not None and "phase_logits" in term
    for m in cfg.modalities:
        diff = (logits_full[m.name] - logits_kv[m.name][:, 0]).abs().max().item()
        assert diff < 1e-4, f"KV parity mismatch for {m.name}: max_diff={diff}"

    # Lossless checkpoint round-trip
    save_p = tmp_path / "portkey_ckpt.pt"
    torch.save(
        {
            "arm": "d3d_full_ft",
            "step": 10,
            "cfg": cfg.to_dict(),
            "ffn_mult": 2,
            "max_frames": 128,
            "use_io_proj": True,
            "trunk_lora_rank": 0,
            "trunk_lora_alpha": 0.0,
            "trunk_lora_dropout": 0.0,
            "adapter_init": "portkey",
            "n_reg_tokens": 4,
            "platos_key_rank_rot": 16,
            "platos_key_rank_shear": 8,
            "meta": meta,
            "model": model.state_dict(),
        },
        save_p,
    )
    reloaded, _doc = expg.load_transfer_checkpoint(save_p, device="cpu")
    with torch.no_grad():
        h_rel = reloaded.encode(codes_all, acts_all)
    assert torch.allclose(h_full, h_rel, atol=1e-6)


def test_d3d_orth_rot_ft_preserves_sv_and_permutes_1d(tmp_path: Path) -> None:
    """Verify --arm d3d_orth_rot_ft preserves per-matrix SVs (incl. split Q/K/V) and permutes 1D params."""
    ckpt_d3d = _make_fake_d3d_ckpt(tmp_path, d_model=64, depth=2, n_heads=4)
    cfg = _make_tiny_cfg(d_model=64, depth=2, n_heads=4)

    m_ref, _ = expg.build_transfer_model(
        cfg, arm="d3d_full_ft", d3d_ckpt=ckpt_d3d, ffn_mult=2, max_frames=32, seed=0
    )
    m_orth, meta = expg.build_transfer_model(
        cfg, arm="d3d_orth_rot_ft", d3d_ckpt=ckpt_d3d, ffn_mult=2, max_frames=32, seed=0
    )
    assert meta.get("orth_rot_trunk") is True

    # Check every 2D trunk matrix (splitting fused qkv into Q, K, V chunks) preserves SVs to atol=1e-4
    ref_params = dict(m_ref.blocks.named_parameters())
    orth_params = dict(m_orth.blocks.named_parameters())
    for name, p_ref in ref_params.items():
        p_ort = orth_params[name]
        if p_ref.ndim == 2:
            if name.endswith(".qkv.weight") and p_ref.shape[0] == 3 * p_ref.shape[1]:
                for c_ref, c_ort in zip(p_ref.chunk(3, dim=0), p_ort.chunk(3, dim=0)):
                    sv_ref = torch.linalg.svdvals(c_ref.float())
                    sv_ort = torch.linalg.svdvals(c_ort.float())
                    assert torch.allclose(sv_ref, sv_ort, atol=1e-4, rtol=1e-4), (
                        f"SV mismatch on split qkv chunk in {name}"
                    )
                # Ensure weights were actually rotated (not identity)
                assert not torch.allclose(p_ref, p_ort, atol=1e-2)
            else:
                sv_ref = torch.linalg.svdvals(p_ref.float())
                sv_ort = torch.linalg.svdvals(p_ort.float())
                assert torch.allclose(sv_ref, sv_ort, atol=1e-4, rtol=1e-4), (
                    f"SV mismatch on {name}"
                )
                assert not torch.allclose(p_ref, p_ort, atol=1e-2)
        elif p_ref.ndim == 1:
            # 1D biases and LayerNorm scales preserve exact sorted multiset (scale/stats)
            assert torch.allclose(torch.sort(p_ref.float()).values, torch.sort(p_ort.float()).values, atol=1e-6)


def test_transfer_scheduled_sampling_runs_cleanly(tmp_path: Path) -> None:
    """Verify D3DToMASTTransferModel scheduled sampling (ss_frac > 0) with FactorizedFSQ + flat heads."""
    cfg = _make_tiny_cfg(d_model=64, depth=2, n_heads=4)
    cfg = dynamics_v4.IGNITEv4Config.from_dict(cfg.to_dict() | {"fsq_io_mode": "factorized_no_cam"})
    model, _ = expg.build_transfer_model(cfg, arm="scratch_full", ffn_mult=2, max_frames=32, seed=0)
    model.train()

    b, f_len = 2, 6
    codes = {m.name: torch.randint(0, m.codebook_size, (b, f_len, m.n_tok)) for m in cfg.modalities}
    soft = {m.name: torch.rand(b, f_len, m.n_tok) for m in cfg.modalities if m.ordered_soft}
    acts = torch.randn(b, f_len, cfg.actuator_dim)
    present = torch.ones(b, len(cfg.modalities))
    live = torch.ones(b, f_len, dtype=torch.bool)

    gen = torch.Generator(device="cpu").manual_seed(7)
    loss = model.training_loss(
        codes, acts, soft_hi_weight=soft, present=present, live=live, ss_frac=0.5, generator=gen
    )
    assert torch.isfinite(loss)
    loss.backward()



def test_temporal_transfer_upgrades_fourier_orth_early_lr_and_dpot(tmp_path: Path) -> None:
    ckpt_d3d = _make_fake_d3d_ckpt(tmp_path, d_model=64, depth=8, n_heads=4)
    cfg = _make_tiny_cfg(d_model=64, depth=8, n_heads=4)
    model, meta = expg.build_transfer_model(
        cfg,
        arm="d3d_full_ft",
        d3d_ckpt=ckpt_d3d,
        ffn_mult=2,
        max_frames=128,
        seed=5,
        adapter_init="scale_matched_random",
        frame_embed_init="fourier_orth",
    )
    fe_meta = meta["frame_embed_meta"]
    assert fe_meta["orth_to_d3d_v32"] is True
    assert fe_meta["v32_leak_ratio"] < 1e-4
    assert 0.90 <= fe_meta["cos_adj"] <= 0.999
    assert fe_meta["std"] == pytest.approx(portkey_transfer.TARGET_FRAME_EMBED_STD, rel=1e-3)

    # Aurora early-temporal differential LR on blocks.{0..5}.{temporal,tn}.*
    opt = expg._build_optimizer(
        model,
        adapter_lr=3e-4,
        trunk_lr=1e-4,
        weight_decay=0.05,
        temporal_early_lr_mult=3.0,
    )
    lr_by_id = {id(p): float(g["lr"]) for g in opt.param_groups for p in g["params"]}
    assert lr_by_id[id(model.blocks[0].temporal.qkv.weight)] == pytest.approx(3e-4)
    assert lr_by_id[id(model.blocks[5].tn.weight)] == pytest.approx(3e-4)
    assert lr_by_id[id(model.blocks[0].spatial.qkv.weight)] == pytest.approx(1e-4)
    assert lr_by_id[id(model.blocks[6].temporal.qkv.weight)] == pytest.approx(1e-4)

    # DPOT history denoising: perturbs only visible prefix frames (t < k0), leaves future targets untouched
    b, f_len, k0 = 2, 12, 6
    masked_codes = {}
    target_mask = {}
    for m in cfg.modalities:
        c = torch.randint(0, m.codebook_size, (b, f_len, m.n_tok))
        tm = torch.zeros(b, f_len, m.n_tok, dtype=torch.bool)
        tm[:, k0:, :] = True
        c[:, k0:, :] = m.mask_id
        masked_codes[m.name] = c
        target_mask[m.name] = tm

    gen = torch.Generator(device="cpu").manual_seed(42)
    noisy = portkey_transfer.apply_dpot_history_denoising(
        masked_codes,
        target_mask,
        cfg,
        p_hist_denoise=1.0,
        p_hist_denoise_tok=0.5,
        generator=gen,
    )
    any_prefix_changed = False
    for m in cfg.modalities:
        # Future masked targets must be 100% untouched
        assert torch.equal(noisy[m.name][:, k0:, :], masked_codes[m.name][:, k0:, :])
        # Prefix tokens must remain valid codes in [0, V-1]
        assert int(noisy[m.name][:, :k0, :].min().item()) >= 0
        assert int(noisy[m.name][:, :k0, :].max().item()) < m.codebook_size
        if not torch.equal(noisy[m.name][:, :k0, :], masked_codes[m.name][:, :k0, :]):
            any_prefix_changed = True
    assert any_prefix_changed



def test_portkey_optimizer_weight_decay_split(tmp_path: Path) -> None:
    ckpt_d3d = _make_fake_d3d_ckpt(tmp_path, d_model=64, depth=2, n_heads=4)
    cfg = _make_tiny_cfg(d_model=64, depth=2, n_heads=4)
    model, _ = expg.build_transfer_model(
        cfg,
        arm="d3d_full_ft",
        d3d_ckpt=ckpt_d3d,
        ffn_mult=2,
        max_frames=128,
        adapter_init="portkey",
        n_reg_tokens=4,
    )
    opt = expg._build_optimizer(model, adapter_lr=3e-4, trunk_lr=1e-4, weight_decay=0.05)

    wd_by_id: dict[int, float] = {}
    for g in opt.param_groups:
        for p in g["params"]:
            wd_by_id[id(p)] = float(g["weight_decay"])

    # Anchors must have wd = 0.0
    assert wd_by_id[id(model.frame_embed.weight)] == 0.0
    assert wd_by_id[id(model.tok.modality_embed.weight)] == 0.0
    assert model.reg_tokens is not None and wd_by_id[id(model.reg_tokens)] == 0.0
    assert wd_by_id[id(model.input_proj.log_s)] == 0.0
    # Other 2D adapters must have wd = 0.01
    assert wd_by_id[id(model.tok.code_embed["mirnov_omv"].weight)] == pytest.approx(0.01)
    assert wd_by_id[id(model.act_embed.weight)] == pytest.approx(0.01)
    assert wd_by_id[id(model.input_proj.rot_A)] == pytest.approx(0.01)
    # Trunk 2D params must keep wd = 0.05
    assert wd_by_id[id(model.blocks[0].spatial.qkv.weight)] == pytest.approx(0.05)


@pytest.mark.parametrize("variant", ("transolver", "so2_geom", "relrep", "upt_perceiver"))
def test_portkey_geometric_variants_parity_amp_kv_and_roundtrip(tmp_path: Path, variant: str) -> None:
    ckpt_d3d = _make_fake_d3d_ckpt(tmp_path, d_model=64, depth=2, n_heads=4)
    cfg = _make_tiny_cfg(d_model=64, depth=2, n_heads=4)

    base_model, _ = expg.build_transfer_model(
        cfg,
        arm="d3d_full_ft",
        d3d_ckpt=ckpt_d3d,
        ffn_mult=2,
        max_frames=128,
        seed=11,
        adapter_init="portkey",
        n_reg_tokens=4,
        platos_key_rank_rot=16,
        platos_key_rank_shear=8,
        portkey_variant="base",
    )
    var_model, meta = expg.build_transfer_model(
        cfg,
        arm="d3d_full_ft",
        d3d_ckpt=ckpt_d3d,
        ffn_mult=2,
        max_frames=128,
        seed=11,
        adapter_init="portkey",
        n_reg_tokens=4,
        platos_key_rank_rot=16,
        platos_key_rank_shear=8,
        portkey_variant=variant,
    )
    assert var_model.portkey_stem is not None

    b, f_seed = 2, 3
    codes_all = {
        m.name: torch.randint(0, m.codebook_size, (b, f_seed + 1, m.n_tok))
        for m in cfg.modalities
    }
    acts_all = torch.randn(b, f_seed + 1, cfg.actuator_dim)

    # 1. Exact step-0 residual parity with base PortKey (alpha=0)
    with torch.no_grad():
        x_base = base_model._embed_inputs(codes_all, acts_all)
        x_var = var_model._embed_inputs(codes_all, acts_all)
    assert torch.allclose(x_base, x_var, atol=1e-6), f"{variant} broke step-0 residual parity"

    # 2. BF16 autocast forward + backward & non-zero grad on alpha gate (stem + ConformalPlatosKey)
    var_model.zero_grad(set_to_none=True)
    x_in = x_base.detach().clone().requires_grad_(True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_amp = var_model.input_proj(var_model.portkey_stem(x_in))
        loss = (y_amp.float() * torch.randn_like(y_amp.float())).mean()
        loss.backward()
    assert torch.isfinite(y_amp).all()
    assert var_model.portkey_stem.alpha.grad is not None
    assert torch.isfinite(var_model.portkey_stem.alpha.grad).all()
    assert var_model.portkey_stem.alpha.grad.abs().item() > 0.0

    # 3. KV-cache rollout parity with active non-zero gate (alpha = 0.25)
    var_model.eval()
    with torch.no_grad():
        var_model.portkey_stem.alpha.fill_(0.25)
        h_full = var_model.encode(codes_all, acts_all)
        logits_full = var_model.tok.logits_last(h_full)

        seed_codes = {k: v[:, :f_seed] for k, v in codes_all.items()}
        next_codes = {k: v[:, f_seed : f_seed + 1] for k, v in codes_all.items()}
        cache = var_model.start_history_cache(seed_codes, acts_all[:, :f_seed])
        logits_kv = var_model.next_frame_logits(cache, next_codes, acts_all[:, f_seed : f_seed + 1])
        term = var_model.extend_history_cache(cache, next_codes, acts_all[:, f_seed : f_seed + 1])

    assert term is not None and "phase_logits" in term
    for m in cfg.modalities:
        diff = (logits_full[m.name] - logits_kv[m.name][:, 0]).abs().max().item()
        assert diff < 1e-4, f"{variant} KV parity mismatch for {m.name}: max_diff={diff}"

    # 4. Lossless checkpoint round-trip (strict=True)
    save_p = tmp_path / f"portkey_{variant}.pt"
    torch.save(
        {
            "arm": "d3d_full_ft",
            "step": 5,
            "cfg": cfg.to_dict(),
            "ffn_mult": 2,
            "max_frames": 128,
            "use_io_proj": True,
            "trunk_lora_rank": 0,
            "trunk_lora_alpha": 0.0,
            "trunk_lora_dropout": 0.0,
            "adapter_init": "portkey",
            "portkey_variant": variant,
            "n_reg_tokens": 4,
            "platos_key_rank_rot": 16,
            "platos_key_rank_shear": 8,
            "meta": meta,
            "model": var_model.state_dict(),
        },
        save_p,
    )
    reloaded, _doc = expg.load_transfer_checkpoint(save_p, device="cpu")
    with torch.no_grad():
        h_rel = reloaded.encode(codes_all, acts_all)
    assert torch.allclose(h_full, h_rel, atol=1e-6)


def test_d3d_orth_rot_ft_preserves_sv_and_permutes_1d(tmp_path: Path) -> None:
    """Verify --arm d3d_orth_rot_ft preserves per-matrix SVs (incl. split Q/K/V) and permutes 1D params."""
    ckpt_d3d = _make_fake_d3d_ckpt(tmp_path, d_model=64, depth=2, n_heads=4)
    cfg = _make_tiny_cfg(d_model=64, depth=2, n_heads=4)

    m_ref, _ = expg.build_transfer_model(
        cfg, arm="d3d_full_ft", d3d_ckpt=ckpt_d3d, ffn_mult=2, max_frames=32, seed=0
    )
    m_orth, meta = expg.build_transfer_model(
        cfg, arm="d3d_orth_rot_ft", d3d_ckpt=ckpt_d3d, ffn_mult=2, max_frames=32, seed=0
    )
    assert meta.get("orth_rot_trunk") is True

    # Check every 2D trunk matrix (splitting fused qkv into Q, K, V chunks) preserves SVs to atol=1e-4
    ref_params = dict(m_ref.blocks.named_parameters())
    orth_params = dict(m_orth.blocks.named_parameters())
    for name, p_ref in ref_params.items():
        p_ort = orth_params[name]
        if p_ref.ndim == 2:
            if name.endswith(".qkv.weight") and p_ref.shape[0] == 3 * p_ref.shape[1]:
                for c_ref, c_ort in zip(p_ref.chunk(3, dim=0), p_ort.chunk(3, dim=0)):
                    sv_ref = torch.linalg.svdvals(c_ref.float())
                    sv_ort = torch.linalg.svdvals(c_ort.float())
                    assert torch.allclose(sv_ref, sv_ort, atol=1e-4, rtol=1e-4), (
                        f"SV mismatch on split qkv chunk in {name}"
                    )
                # Ensure weights were actually rotated (not identity)
                assert not torch.allclose(p_ref, p_ort, atol=1e-2)
            else:
                sv_ref = torch.linalg.svdvals(p_ref.float())
                sv_ort = torch.linalg.svdvals(p_ort.float())
                assert torch.allclose(sv_ref, sv_ort, atol=1e-4, rtol=1e-4), (
                    f"SV mismatch on {name}"
                )
                assert not torch.allclose(p_ref, p_ort, atol=1e-2)
        elif p_ref.ndim == 1:
            # 1D biases and LayerNorm scales preserve exact sorted multiset (scale/stats)
            assert torch.allclose(torch.sort(p_ref.float()).values, torch.sort(p_ort.float()).values, atol=1e-6)


def test_transfer_scheduled_sampling_runs_cleanly(tmp_path: Path) -> None:
    """Verify D3DToMASTTransferModel scheduled sampling (ss_frac > 0) with FactorizedFSQ + flat heads."""
    cfg = _make_tiny_cfg(d_model=64, depth=2, n_heads=4)
    cfg = dynamics_v4.IGNITEv4Config.from_dict(cfg.to_dict() | {"fsq_io_mode": "factorized_no_cam"})
    model, _ = expg.build_transfer_model(cfg, arm="scratch_full", ffn_mult=2, max_frames=32, seed=0)
    model.train()

    b, f_len = 2, 6
    codes = {m.name: torch.randint(0, m.codebook_size, (b, f_len, m.n_tok)) for m in cfg.modalities}
    soft = {m.name: torch.rand(b, f_len, m.n_tok) for m in cfg.modalities if m.ordered_soft}
    acts = torch.randn(b, f_len, cfg.actuator_dim)
    present = torch.ones(b, len(cfg.modalities))
    live = torch.ones(b, f_len, dtype=torch.bool)

    gen = torch.Generator(device="cpu").manual_seed(7)
    loss = model.training_loss(
        codes, acts, soft_hi_weight=soft, present=present, live=live, ss_frac=0.5, generator=gen
    )
    assert torch.isfinite(loss)
    loss.backward()


