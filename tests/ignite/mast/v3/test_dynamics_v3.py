"""Comprehensive unit tests for IGNITE MAST v3 dynamics, soft two-bin CE, training, and benchmarks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tokamak_foundation_model.ignite import attention as ignite_attn
from tokamak_foundation_model.ignite.mast import tasks
from tokamak_foundation_model.ignite.mast.v3 import benchmark_v3 as bv3
from tokamak_foundation_model.ignite.mast.v3 import dynamics_v3 as dv3
from tokamak_foundation_model.ignite.mast.v3 import group5_tasks as g5


# ---------------------------------------------------------------------------
# Helpers for fast tiny v3 models & synthetic inputs
# ---------------------------------------------------------------------------


def _tiny_modalities() -> tuple[dv3.ModalitySpecV3, ...]:
    """Compact subset exercising every family (spectro, fastts, video+missing, ordered-256 soft)."""
    return (
        dv3.ModalitySpecV3("mirnov_omv", "spectro", 4, 16, None, False),
        dv3.ModalitySpecV3("dalpha", "fastts", 3, 16, None, False),
        dv3.ModalitySpecV3("camera_rgb", "video", 4, 1001, dv3.CAMERA_MISSING_CODE, False),
        dv3.ModalitySpecV3("efit_scalars", "slowts", 4, 257, dv3.ORDERED_MISSING_CODE, True),
        dv3.ModalitySpecV3("thomson_ne", "slowts", 4, 257, dv3.ORDERED_MISSING_CODE, True),
        dv3.ModalitySpecV3("magnetics_slow", "slowts", 6, 257, dv3.ORDERED_MISSING_CODE, True),
        dv3.ModalitySpecV3("actuators_out", "slowts", 4, 257, dv3.ORDERED_MISSING_CODE, True),
    )


def _tiny_cfg(**overrides) -> dv3.IGNITEv3Config:
    base = dict(
        modalities=_tiny_modalities(),
        d_model=32,
        depth=2,
        n_heads=4,
        ffn_mult=2,
        dropout=0.0,
        grad_checkpointing=False,
        act_cross_attn=True,
        maskgit_decode_steps=4,
        train_frames=16,
        eval_rollout_frames=20,
    )
    base.update(overrides)
    return dv3.IGNITEv3Config(**base)


def _random_codes_and_soft(
    cfg: dv3.IGNITEv3Config,
    batch: int,
    n_frames: int,
    *,
    seed: int = 0,
    include_missing: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    codes: dict[str, torch.Tensor] = {}
    soft: dict[str, torch.Tensor] = {}
    for m in cfg.modalities:
        if m.ordered_soft:
            c = torch.randint(0, dv3.ORDERED_N_BINS - 1, (batch, n_frames, m.n_tok), generator=g)
            w = torch.rand((batch, n_frames, m.n_tok), generator=g)
            if include_missing and n_frames > 0:
                c[:, 0, 0] = dv3.ORDERED_MISSING_CODE
                w[:, 0, 0] = 0.0
            codes[m.name] = c
            soft[m.name] = w
        else:
            hi = m.missing_code if (m.missing_code is not None and not include_missing) else m.codebook_size
            codes[m.name] = torch.randint(0, hi, (batch, n_frames, m.n_tok), generator=g)
    acts = torch.randn((batch, n_frames, cfg.actuator_dim), generator=g)
    return codes, soft, acts


# ---------------------------------------------------------------------------
# 1. Canonical contract, configs & parameter counts
# ---------------------------------------------------------------------------


def test_canonical_contract_and_configs() -> None:
    assert dv3.DT_FRAME_S == 0.005
    assert dv3.TRAIN_FRAMES == 80
    assert dv3.EVAL_ROLLOUT_FRAMES == 100
    assert dv3.MAX_EVAL_FRAMES == 240
    assert len(dv3.CANONICAL_MODALITIES_V3) == 13
    assert dv3.TOKENS_PER_FRAME_V3 == 527

    names = [m.name for m in dv3.CANONICAL_MODALITIES_V3]
    assert names == [
        "mirnov_omv",
        "mirnov_cc",
        "dalpha",
        "sxr_upper",
        "sxr_lower",
        "camera_rgb",
        "camera_rgb_stats",
        "efit_scalars",
        "efit_shape_psi",
        "thomson_te",
        "thomson_ne",
        "magnetics_slow",
        "actuators_out",
    ]
    assert set(dv3.ORDERED_SOFT_MODALITIES) == {
        m.name for m in dv3.CANONICAL_MODALITIES_V3 if m.ordered_soft
    }

    # Verify default balanced modality loss weights (Mirnov 40%, FastTS 18%, Slow+ActOut 37%, Camera 5%)
    w = dv3.DEFAULT_V3_MOD_WEIGHTS
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert abs(w["mirnov_omv"] + w["mirnov_cc"] - 0.40) < 1e-9
    assert abs(w["dalpha"] + w["sxr_upper"] + w["sxr_lower"] - 0.18) < 1e-9
    assert abs(w["camera_rgb"] + w["camera_rgb_stats"] - 0.05) < 1e-9
    slow_sum = sum(
        w[k] for k in ("efit_scalars", "efit_shape_psi", "thomson_te", "thomson_ne", "magnetics_slow", "actuators_out")
    )
    assert abs(slow_sum - 0.37) < 1e-9

    # Check parameter counts on meta device (zero RAM cost)
    with torch.device("meta"):
        m_1024 = dv3.IGNITEv3Model(dv3.IGNITEv3Config.default_d1024())
        m_512 = dv3.IGNITEv3Model(dv3.IGNITEv3Config.smoke_d512())
    n_1024 = sum(p.numel() for p in m_1024.parameters())
    n_512 = sum(p.numel() for p in m_512.parameters())
    assert 275_000_000 <= n_1024 <= 310_000_000, f"Unexpected d1024 param count: {n_1024}"
    assert 50_000_000 <= n_512 <= 70_000_000, f"Unexpected d512 param count: {n_512}"

    # Round-trip config serialization
    cfg = dv3.IGNITEv3Config.default_d1024()
    assert dv3.IGNITEv3Config.from_dict(cfg.to_dict()) == cfg


# ---------------------------------------------------------------------------
# 2. TemporalRoPE + HistoryCacheV3 exact equivalence across F = 1, 6, 20, 80, 120
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("total_frames", [1, 6, 20, 80, 120])
def test_temporal_rope_and_history_cache_equivalence(total_frames: int) -> None:
    torch.manual_seed(42)
    cfg = _tiny_cfg(d_model=32, depth=2, n_heads=4, dropout=0.0)
    model = dv3.IGNITEv3Model(cfg).eval()
    codes, soft, acts = _random_codes_and_soft(cfg, batch=2, n_frames=total_frames, seed=7, include_missing=True)

    with torch.no_grad():
        full_logits = model(codes, acts, soft_hi_weight=soft)

        if total_frames == 1:
            cache = model.start_history_cache(
                {k: v[:, :0] for k, v in codes.items()},
                acts[:, :0],
                soft_hi_weight={k: v[:, :0] for k, v in soft.items()},
                max_len=4,
            )
            inc_logits = model.next_frame_logits(
                cache,
                codes,
                acts,
                frame_soft_hi_weight=soft,
            )
        else:
            # Prefill half, then extend frame-by-frame to test both prefill, dynamic growth & RoPE offset!
            p_init = max(1, total_frames // 2)
            cache = model.start_history_cache(
                {k: v[:, :p_init] for k, v in codes.items()},
                acts[:, :p_init],
                soft_hi_weight={k: v[:, :p_init] for k, v in soft.items()},
                max_len=max(2, p_init),  # intentionally force dynamic growth!
            )
            for f in range(p_init, total_frames - 1):
                model.extend_history_cache(
                    cache,
                    {k: v[:, f : f + 1] for k, v in codes.items()},
                    acts[:, f : f + 1],
                    frame_soft_hi_weight={k: v[:, f : f + 1] for k, v in soft.items()},
                )
            inc_logits = model.next_frame_logits(
                cache,
                {k: v[:, -1:] for k, v in codes.items()},
                acts[:, -1:],
                frame_soft_hi_weight={k: v[:, -1:] for k, v in soft.items()},
            )

    for m in cfg.modalities:
        diff = (full_logits[m.name][:, -1:] - inc_logits[m.name]).abs().max().item()
        assert diff < 1e-4, f"F={total_frames}, mod={m.name}: max diff {diff:.2e} >= 1e-4"


def test_temporal_rope_relative_shift_and_unbounded_length() -> None:
    rope = dv3.TemporalRoPE(head_dim=16, dt_s=0.005)
    torch.manual_seed(0)
    q = torch.randn(2, 4, 1, 16)
    k = torch.randn(2, 4, 1, 16)
    # Inner product <RoPE(t1)q, RoPE(t2)k> depends ONLY on (t1 - t2)
    q_a = rope.apply_single(q, frame_offset=10)
    k_a = rope.apply_single(k, frame_offset=3)
    q_b = rope.apply_single(q, frame_offset=110)
    k_b = rope.apply_single(k, frame_offset=103)
    dot_a = (q_a * k_a).sum(dim=-1)
    dot_b = (q_b * k_b).sum(dim=-1)
    assert torch.allclose(dot_a, dot_b, atol=1e-5)

    # Unbounded F=240 runs cleanly (zero frame_embed cap!)
    cfg = _tiny_cfg(d_model=16, depth=1, n_heads=2)
    model = dv3.IGNITEv3Model(cfg).eval()
    codes, soft, acts = _random_codes_and_soft(cfg, batch=1, n_frames=240, seed=3)
    with torch.no_grad():
        out = model(codes, acts, soft_hi_weight=soft)
    assert out["efit_scalars"].shape == (1, 240, 4, 257)


def test_history_cache_bf16_cuda_equivalence() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    dev = torch.device("cuda:0")
    torch.manual_seed(77)
    cfg = _tiny_cfg(d_model=64, depth=2, n_heads=4, dropout=0.0)
    model = dv3.IGNITEv3Model(cfg).to(dev).eval()
    codes, soft, acts = _random_codes_and_soft(cfg, batch=2, n_frames=20, seed=17, include_missing=True)
    codes = {k: v.to(dev) for k, v in codes.items()}
    soft = {k: v.to(dev) for k, v in soft.items()}
    acts = acts.to(dev)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        full_logits = model(codes, acts, soft_hi_weight=soft)
        cache = model.start_history_cache(
            {k: v[:, :10] for k, v in codes.items()},
            acts[:, :10],
            soft_hi_weight={k: v[:, :10] for k, v in soft.items()},
            max_len=24,
        )
        for f in range(10, 19):
            model.extend_history_cache(
                cache,
                {k: v[:, f : f + 1] for k, v in codes.items()},
                acts[:, f : f + 1],
                frame_soft_hi_weight={k: v[:, f : f + 1] for k, v in soft.items()},
            )
        inc_logits = model.next_frame_logits(
            cache,
            {k: v[:, -1:] for k, v in codes.items()},
            acts[:, -1:],
            frame_soft_hi_weight={k: v[:, -1:] for k, v in soft.items()},
        )
    for m in cfg.modalities:
        diff = (full_logits[m.name][:, -1:].float() - inc_logits[m.name].float()).abs().max().item()
        assert diff < 2e-2, f"bf16 cache mismatch on {m.name}: {diff:.4f} >= 2e-2"


def test_history_cache_cfg_equivalence() -> None:
    torch.manual_seed(11)
    cfg = _tiny_cfg(d_model=32, depth=2, n_heads=4, dropout=0.0, maskgit_decode_steps=3)
    model = dv3.IGNITEv3Model(cfg).eval()
    seed_c, seed_w, acts = _random_codes_and_soft(cfg, batch=2, n_frames=6, seed=13)
    s_in = {k: v[:, :3] for k, v in seed_c.items()}
    sw_in = {k: v[:, :3] for k, v in seed_w.items()}

    out_cached = model.expected_value_rollout(
        s_in, acts, n_predict=3, seed_soft_hi_weight=sw_in, cfg_scale=1.75, history_cache=True
    )
    out_full = model.expected_value_rollout(
        s_in, acts, n_predict=3, seed_soft_hi_weight=sw_in, cfg_scale=1.75, history_cache=False
    )
    for m in cfg.modalities:
        if m.ordered_soft:
            diff = (out_cached.ordered_probs[m.name] - out_full.ordered_probs[m.name]).abs().max().item()
            assert diff < 1e-4, f"CFG cache mismatch on {m.name}: {diff}"


# ---------------------------------------------------------------------------
# 3. SafeAttentionDispatch B > 65535 fallback (v2 task_1-2 regression test)
# ---------------------------------------------------------------------------


def test_safe_attention_dispatch_large_batch_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    fa4_calls: list[int] = []
    sdpa_calls: list[int] = []

    orig_sdpa = F.scaled_dot_product_attention

    def _fake_use_fa4(q: torch.Tensor) -> bool:
        return True

    def _fake_fa4_attention(q, k, v, causal: bool = False):
        fa4_calls.append(int(q.shape[0]))
        return orig_sdpa(q, k, v, is_causal=causal)

    def _spy_sdpa(q, k, v, *args, **kwargs):
        sdpa_calls.append(int(q.shape[0]))
        return orig_sdpa(q, k, v, *args, **kwargs)

    monkeypatch.setattr(ignite_attn, "use_fa4", _fake_use_fa4)
    monkeypatch.setattr(ignite_attn, "attention", _fake_fa4_attention)
    monkeypatch.setattr(F, "scaled_dot_product_attention", _spy_sdpa)

    # Case A: B <= 65535 -> routes through FA4
    q_ok = torch.randn(16, 2, 4, 8)
    assert dv3.SafeAttentionDispatch.should_use_fa4(q_ok) is True
    _ = dv3.SafeAttentionDispatch.attention(q_ok, q_ok, q_ok, causal=True)
    assert fa4_calls == [16]
    assert sdpa_calls == []

    # Case B: B = 76288 (exact v2 task_1-2 crash batch: 256 * 298 > 65535) -> routes to SDPA, NOT FA4!
    q_big = torch.randn(76288, 1, 1, 8, requires_grad=True)
    k_big = torch.randn(76288, 1, 1, 8, requires_grad=True)
    v_big = torch.randn(76288, 1, 1, 8, requires_grad=True)
    assert dv3.SafeAttentionDispatch.should_use_fa4(q_big) is False
    y_big = dv3.SafeAttentionDispatch.attention(q_big, k_big, v_big, causal=True)
    y_big.sum().backward()
    assert fa4_calls == [16], "FA4 must NEVER be invoked when B > 65535"
    assert sdpa_calls == [76288]
    assert y_big.shape == (76288, 1, 1, 8)
    assert torch.isfinite(q_big.grad).all()


# ---------------------------------------------------------------------------
# 4. Soft two-bin embedding & soft 2-bin CE exact gradient equivalence
# ---------------------------------------------------------------------------


def test_soft_two_bin_embedding_exactness() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = dv3.IGNITEv3Model(cfg)
    tok = model.tok

    # Construct codes covering valid lo in [0..254], upper boundary lo=254 w=1.0, missing=256, [MASK]=257
    c = torch.tensor([[[10, 254, dv3.ORDERED_MISSING_CODE, dv3.ORDERED_MASK_ID]]])  # (1, 1, 4)
    w = torch.tensor([[[0.35, 1.0, 0.77, 0.42]]])  # non-zero weights on missing/mask must be ignored!
    out = tok.code_vectors("efit_scalars", c, soft_hi_weight=w)

    table = tok.code_embed["efit_scalars"].weight
    assert torch.allclose(out[0, 0, 0], 0.65 * table[10] + 0.35 * table[11], atol=1e-6)
    assert torch.allclose(out[0, 0, 1], table[255], atol=1e-6)
    assert torch.allclose(out[0, 0, 2], table[dv3.ORDERED_MISSING_CODE], atol=1e-6)
    assert torch.allclose(out[0, 0, 3], table[dv3.ORDERED_MASK_ID], atol=1e-6)


def test_soft_two_bin_ce_exact_match_to_dense_and_gradients() -> None:
    torch.manual_seed(5)
    n, v = 32, dv3.ORDERED_VOCAB_SIZE  # 257
    logits_sparse = torch.randn(n, v, requires_grad=True)
    logits_dense = logits_sparse.detach().clone().requires_grad_(True)

    lo = torch.randint(0, 255, (n,))
    w_hi = torch.rand(n)
    # Place exact boundary and missing entries
    lo[0], w_hi[0] = 254, 1.0
    lo[1], w_hi[1] = 0, 0.0
    lo[2], w_hi[2] = dv3.ORDERED_MISSING_CODE, 0.6
    lo[3], w_hi[3] = dv3.ORDERED_MISSING_CODE, 0.0

    # Sparse exact soft 2-bin CE
    ce_sparse, valid = dv3.soft_two_bin_cross_entropy(logits_sparse, lo, w_hi)
    assert bool(valid[0]) and bool(valid[1])
    assert not bool(valid[2]) and not bool(valid[3])
    assert float(ce_sparse[2].detach()) == 0.0 and float(ce_sparse[3].detach()) == 0.0

    # Dense reference soft-label CE
    target_dense = torch.zeros(n, v, dtype=torch.float32)
    for i in range(n):
        if int(lo[i]) < 256:
            target_dense[i, int(lo[i])] = 1.0 - float(w_hi[i])
            target_dense[i, int(lo[i]) + 1] = float(w_hi[i])
    log_p_dense = F.log_softmax(logits_dense, dim=-1)
    ce_dense = -(target_dense * log_p_dense).sum(dim=-1)
    ce_dense = torch.where(valid, ce_dense, torch.zeros_like(ce_dense))

    assert torch.allclose(ce_sparse, ce_dense, atol=1e-6)

    loss_s = ce_sparse[valid].mean()
    loss_d = ce_dense[valid].mean()
    loss_s.backward()
    loss_d.backward()

    assert torch.allclose(logits_sparse.grad, logits_dense.grad, atol=1e-6)
    # Missing positions must carry identically zero gradient
    assert torch.all(logits_sparse.grad[2] == 0.0)
    assert torch.all(logits_sparse.grad[3] == 0.0)


# ---------------------------------------------------------------------------
# 5. Masking regimes (k0=0, k0=1, long history, subset/act dropout, CFG, G5)
# ---------------------------------------------------------------------------


def test_training_mask_regimes_and_dropouts() -> None:
    cfg = _tiny_cfg()
    codes, soft, acts = _random_codes_and_soft(cfg, batch=6, n_frames=64, seed=19)
    # Ensure non-zero actuators & validity flags everywhere so masking is observable
    acts = torch.ones_like(acts)

    # 5a. k0=0 in-frame cross-modal reconstruction
    m_k0 = dv3.sample_v3_training_masks(
        codes,
        acts,
        cfg,
        soft_hi_weight=soft,
        mask_cfg=dv3.V3MaskConfig(
            p_k0_zero=1.0, p_k0_one=0.0, p_mod_subset_drop=0.0, p_act_subset_mask=0.0, act_drop_p=0.0, p_group5_inverse=0.0
        ),
        generator=torch.Generator().manual_seed(1),
    )
    assert (m_k0.k0_per_sample == 0).all()
    assert all(r == "k0_0" for r in m_k0.regime)
    # Each sample keeps at least one modality visible and targets at least one other modality
    for bi in range(6):
        vis = [m.name for m in cfg.modalities if not bool(m_k0.target_mask[m.name][bi].any())]
        tgt = [m.name for m in cfg.modalities if bool(m_k0.target_mask[m.name][bi].any())]
        assert len(vis) >= 1 and len(tgt) >= 1

    # 5b. k0=1 Markovian seed
    m_k1 = dv3.sample_v3_training_masks(
        codes,
        acts,
        cfg,
        soft_hi_weight=soft,
        mask_cfg=dv3.V3MaskConfig(
            p_k0_zero=0.0, p_k0_one=1.0, p_mod_subset_drop=0.0, p_act_subset_mask=0.0, act_drop_p=0.0, p_group5_inverse=0.0
        ),
        generator=torch.Generator().manual_seed(2),
    )
    assert (m_k1.k0_per_sample == 1).all()
    for m in cfg.modalities:
        assert not bool(m_k1.target_mask[m.name][:, 0].any())
        assert bool(m_k1.target_mask[m.name][:, 1:].any())

    # 5c. Long history k0 ~ Uniform[4, 60] + structured modality-subset dropout + TokaMark actuator subset
    m_hist = dv3.sample_v3_training_masks(
        codes,
        acts,
        cfg,
        soft_hi_weight=soft,
        mask_cfg=dv3.V3MaskConfig(
            p_k0_zero=0.0,
            p_k0_one=0.0,
            k0_hist_min=4,
            k0_hist_max=60,
            p_mod_subset_drop=1.0,
            p_act_subset_mask=1.0,
            act_drop_p=0.0,
            p_group5_inverse=0.0,
        ),
        generator=torch.Generator().manual_seed(3),
    )
    assert bool((m_hist.k0_per_sample >= 4).all() and (m_hist.k0_per_sample <= 60).all())
    # Verify non-task actuator channels AND their +54 validity flags were zeroed
    for bi in range(6):
        # Channel 0 (anb/ss_sum_power) is never in any TokaMark subset (G1/G2/G3_G4)
        assert float(m_hist.actuators[bi, :, 0].abs().max()) == 0.0
        assert float(m_hist.actuators[bi, :, dv3.D_ACT + 0].abs().max()) == 0.0
        # At least one seed modality was masked to [MASK]
        k0_b = int(m_hist.k0_per_sample[bi].item())
        seed_masked = [
            m.name for m in cfg.modalities if bool((m_hist.masked_codes[m.name][bi, :k0_b] == m.mask_id).all())
        ]
        assert len(seed_masked) >= 1

    # 5d. Group-5 inverse-control masking
    m_g5 = dv3.sample_v3_training_masks(
        codes,
        acts,
        cfg,
        soft_hi_weight=soft,
        mask_cfg=dv3.V3MaskConfig(p_group5_inverse=1.0, act_drop_p=0.0),
        generator=torch.Generator().manual_seed(4),
    )
    assert all(r == "group5_inv" for r in m_g5.regime)
    for bi in range(6):
        k0_b = int(m_g5.k0_per_sample[bi].item())
        assert k0_b >= 1
        # actuators_out is targeted in future frames
        assert bool(m_g5.target_mask["actuators_out"][bi, k0_b:].any())
        # At least one future diagnostic modality stays visible (unmasked)
        obs_vis = [
            m.name
            for m in cfg.modalities
            if m.name != "actuators_out"
            and bool((m_g5.masked_codes[m.name][bi, k0_b:] == codes[m.name][bi, k0_b:]).all())
        ]
        assert len(obs_vis) >= 1
        # Corresponding future actuator inputs were zeroed so target cannot leak through acts
        assert float(m_g5.actuators[bi, k0_b:, :].min()) == 0.0


def test_cfg_act_null_completely_drops_actuator_influence() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = dv3.IGNITEv3Model(cfg).eval()
    codes, soft, acts_a = _random_codes_and_soft(cfg, batch=2, n_frames=5, seed=1)
    acts_b = acts_a + 10.0
    act_null = torch.tensor([True, True])
    with torch.no_grad():
        out_a = model(codes, acts_a, act_null=act_null, soft_hi_weight=soft)
        out_b = model(codes, acts_b, act_null=act_null, soft_hi_weight=soft)
    for m in cfg.modalities:
        assert torch.allclose(out_a[m.name], out_b[m.name], atol=1e-6)


def test_training_loss_backward_with_scheduled_sampling() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = dv3.IGNITEv3Model(cfg).train()
    codes, soft, acts = _random_codes_and_soft(cfg, batch=4, n_frames=12, seed=9, include_missing=True)
    present = torch.ones((4, len(cfg.modalities)), dtype=torch.float32)
    live = torch.ones((4, 12), dtype=torch.bool)
    live[:, 10:] = False

    per_mod: dict[str, float] = {}
    loss = model.training_loss(
        codes,
        acts,
        soft_hi_weight=soft,
        present=present,
        live=live,
        ss_frac=0.5,
        generator=torch.Generator().manual_seed(123),
        per_modality=per_mod,
    )
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


# ---------------------------------------------------------------------------
# 6. forbid_missing=True never emits missing codes 256 or 1000
# ---------------------------------------------------------------------------


def test_forbid_missing_never_emits_256_or_1000() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg(maskgit_decode_steps=5)
    model = dv3.IGNITEv3Model(cfg).eval()

    # Adversarially force logits on missing codes to +1000.0 so only forbid_missing can stop them!
    with torch.no_grad():
        for m in cfg.modalities:
            if m.missing_code is not None:
                model.tok.heads[m.name].weight.zero_()
                model.tok.heads[m.name].bias.fill_(-10.0)
                model.tok.heads[m.name].bias[m.missing_code] = 1000.0

    seed_c, seed_w, acts = _random_codes_and_soft(cfg, batch=2, n_frames=5, seed=21)
    s_in = {k: v[:, :2] for k, v in seed_c.items()}
    sw_in = {k: v[:, :2] for k, v in seed_w.items()}

    # 6a. rollout (stochastic T=1.0, per-modality gumbel)
    traj = model.rollout(
        s_in,
        acts,
        n_predict=3,
        seed_soft_hi_weight=sw_in,
        temperature=1.0,
        gumbel={"mirnov_omv": 3.0, "efit_scalars": 1.0, "camera_rgb": 3.0},
        forbid_missing=True,
        history_cache=True,
        generator=torch.Generator().manual_seed(99),
    )
    for m in cfg.modalities:
        if m.missing_code is not None:
            pred = traj[m.name][:, 2:]
            assert not bool((pred == m.missing_code).any()), f"{m.name} emitted missing code {m.missing_code}"

    # 6b. rollout_samples (K=4, return_ordered_probs=True)
    samp = model.rollout_samples(
        s_in,
        acts,
        n_predict=2,
        n_seeds=4,
        seed_soft_hi_weight=sw_in,
        forbid_missing=True,
        return_ordered_probs=True,
    )
    assert samp.ordered_probs is not None
    for m in cfg.modalities:
        assert samp.codes[m.name].shape == (4, 2, 4, m.n_tok)
        if m.missing_code is not None:
            assert not bool((samp.codes[m.name][:, :, 2:] == m.missing_code).any())
        if m.ordered_soft:
            probs = samp.ordered_probs[m.name][:, :, 2:]
            assert probs.shape[-1] == 256
            assert torch.allclose(probs.sum(dim=-1), torch.ones_like(probs[..., 0]), atol=1e-5)

    # 6c. expected_value_rollout
    ev = model.expected_value_rollout(s_in, acts, n_predict=3, seed_soft_hi_weight=sw_in, forbid_missing=True)
    for m in cfg.modalities:
        if m.missing_code is not None:
            assert not bool((ev.codes[m.name][:, 2:] == m.missing_code).any())


def test_in_frame_group1_and_group5_inverse_unmasking() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg(maskgit_decode_steps=3)
    model = dv3.IGNITEv3Model(cfg).eval()
    codes, soft, acts = _random_codes_and_soft(cfg, batch=2, n_frames=5, seed=31)

    # In-frame k0=0, F=1 (Group 1): observe magnetics_slow, unmask efit_scalars
    empty_seed = {m.name: torch.empty((2, 0, m.n_tok), dtype=torch.long) for m in cfg.modalities}
    empty_soft = {m.name: torch.empty((2, 0, m.n_tok), dtype=torch.float32) for m in cfg.modalities if m.ordered_soft}
    known_g1 = {"magnetics_slow": codes["magnetics_slow"][:, :1]}
    known_w1 = {"magnetics_slow": soft["magnetics_slow"][:, :1]}
    out_g1, probs_g1 = model.rollout(
        empty_seed,
        acts[:, :1],
        n_predict=1,
        seed_soft_hi_weight=empty_soft,
        known_codes=known_g1,
        known_soft_hi_weight=known_w1,
        forbid_missing=True,
        history_cache=True,
        return_ordered_probs=True,
        generator=torch.Generator().manual_seed(5),
    )
    assert torch.equal(out_g1["magnetics_slow"], known_g1["magnetics_slow"])
    assert not bool((out_g1["efit_scalars"] == dv3.ORDERED_MASK_ID).any())
    assert probs_g1["efit_scalars"].shape == (2, 1, 4, 256)

    # Group 5 inverse-control unmasking: observe future thomson_ne, unmask actuators_out
    seed_g5 = {m.name: codes[m.name][:, :2] for m in cfg.modalities}
    known_g5 = {"thomson_ne": codes["thomson_ne"]}
    out_g5 = model.rollout(
        seed_g5,
        acts,
        n_predict=3,
        known_codes=known_g5,
        forbid_missing=True,
        history_cache=True,
        generator=torch.Generator().manual_seed(6),
    )
    assert torch.equal(out_g5["thomson_ne"], codes["thomson_ne"])
    assert out_g5["actuators_out"].shape == (2, 5, 4)
    assert not bool((out_g5["actuators_out"][:, 2:] == dv3.ORDERED_MISSING_CODE).any())


# ---------------------------------------------------------------------------
# 7. Benchmark Engine: All 17 tasks geometry, Mode 1, Mode 2 & Sealed-Test Guard
# ---------------------------------------------------------------------------


def test_all_17_tasks_exact_5ms_frame_geometry() -> None:
    assert len(bv3.ALL_BENCHMARK_TASKS) == 17
    # Group 1: exact 1-frame in-frame (zero 5x repeat!)
    for t in ("task_1-1", "task_1-2", "task_1-3"):
        g = bv3.compute_task_frame_geometry_v3(t)
        assert (g.f_in, g.f_out, g.f_total, g.in_frame, g.inverse) == (1, 1, 1, True, False)
    # Group 2: 5ms -> 25ms (1 -> 5 frames)
    for t in ("task_2-1", "task_2-2", "task_2-3"):
        g = bv3.compute_task_frame_geometry_v3(t)
        assert (g.f_in, g.f_out, g.f_total, g.in_frame) == (1, 5, 6, False)
    # Group 3: 3-1/3-2 (1->10), 3-3 (40->1 @ 0.20s)
    for t in ("task_3-1", "task_3-2"):
        g = bv3.compute_task_frame_geometry_v3(t)
        assert (g.f_in, g.f_out, g.f_total) == (1, 10, 11)
    g33 = bv3.compute_task_frame_geometry_v3("task_3-3", history_s=0.20)
    assert (g33.f_in, g33.f_out, g33.f_total) == (40, 1, 41)
    # Group 4: full 0.20s (40 frames) -> 0.10s (20 frames) = 60 frames
    for t in ("task_4-1", "task_4-2", "task_4-3", "task_4-4", "task_4-5"):
        g = bv3.compute_task_frame_geometry_v3(t, history_s=0.20)
        assert (g.f_in, g.f_out, g.f_total) == (40, 20, 60)
        g25 = bv3.compute_task_frame_geometry_v3(t, history_s=0.25)
        assert (g25.f_in, g25.f_out, g25.f_total) == (50, 20, 70)
    # Group 5 inverse control
    g51 = bv3.compute_task_frame_geometry_v3("task_5-1")
    g52 = bv3.compute_task_frame_geometry_v3("task_5-2")
    g53 = bv3.compute_task_frame_geometry_v3("task_5-3")
    assert (g51.f_in, g51.f_out, g51.f_total, g51.inverse) == (1, 5, 6, True)
    assert (g52.f_in, g52.f_out, g52.f_total, g52.inverse) == (30, 10, 40, True)
    assert (g53.f_in, g53.f_out, g53.f_total, g53.inverse) == (1, 10, 11, True)


def test_sealed_test_guard_blocks_and_prevents_multi_peeking(tmp_path: Path) -> None:
    log_path = tmp_path / "SEALED_TEST_DONE.json"

    # 1. val_report always allowed without --allow-sealed-test
    bv3.check_sealed_test_guard(
        "val_report", task_name="task_4-4", mode="unified", allow_sealed_test=False, sealed_test_log=log_path
    )

    # 2. test refused when allow_sealed_test=False
    with pytest.raises(bv3.SealedTestGuardError, match="strictly sealed"):
        bv3.check_sealed_test_guard(
            "test", task_name="task_4-4", mode="unified", allow_sealed_test=False, sealed_test_log=log_path
        )

    # 3. CLI also refuses --split test with exit code 2 without --allow-sealed-test
    scripts_dir = Path(__file__).resolve().parents[4] / "scripts" / "mast"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import v3_eval_benchmarks  # type: ignore[import-not-found]

    rc = v3_eval_benchmarks.main(
        [
            "--mode",
            "unified",
            "--task",
            "task_4-4",
            "--split",
            "test",
            "--sealed-test-log",
            str(log_path),
        ]
    )
    assert rc == 2

    # 4. Allowed once when allow_sealed_test=True and not yet recorded
    bv3.check_sealed_test_guard(
        "test", task_name="task_4-4", mode="unified", allow_sealed_test=True, sealed_test_log=log_path
    )
    bv3.record_sealed_test_done(
        "task_4-4", "unified", {"nrmse": 0.25}, sealed_test_log=log_path
    )

    # 5. Blocked permanently on second attempt even WITH allow_sealed_test=True!
    with pytest.raises(bv3.SealedTestGuardError, match="already evaluated"):
        bv3.check_sealed_test_guard(
            "test", task_name="task_4-4", mode="unified", allow_sealed_test=True, sealed_test_log=log_path
        )
    rc2 = v3_eval_benchmarks.main(
        [
            "--mode",
            "unified",
            "--task",
            "task_4-4",
            "--split",
            "test",
            "--allow-sealed-test",
            "--sealed-test-log",
            str(log_path),
        ]
    )
    assert rc2 == 2

    # 6. Different task/mode not yet recorded is still allowed when explicitly authorized
    bv3.check_sealed_test_guard(
        "test", task_name="task_1-2", mode="unified", allow_sealed_test=True, sealed_test_log=log_path
    )


def test_mode2_adapt_models_hybrid_token_ev_lora_and_group5() -> None:
    # Build tiny full pretrained v3 backbone
    full_cfg = dv3.IGNITEv3Config(
        modalities=dv3.CANONICAL_MODALITIES_V3,
        d_model=32,
        depth=2,
        n_heads=4,
        ffn_mult=2,
        dropout=0.0,
        grad_checkpointing=False,
    )
    pretrained = dv3.IGNITEv3Model(full_cfg)

    # Test Group 5 task_5-1 (hybrid) and task_5-3 (token_ev) without requiring external TokaMark zarrs
    g5_stats = g5.Group5TargetStats(
        pf_voltage_mean=0.0,
        pf_voltage_std=100.0,
        pf_voltage_component_std={c: 100.0 for c in g5.GROUP5_PF_CHANNELS},
        gas_valve_mean=0.0,
        gas_valve_std=2.0,
        gas_valve_component_std={c: 2.0 for c in g5.GROUP5_VALVE_CHANNELS},
        n_train_shots_pf=10,
        n_train_shots_gas=10,
    )

    for tname, rmode, fmode in (
        ("task_5-1", "hybrid", "full"),
        ("task_5-3", "token_ev", "lora"),
    ):
        task = bv3.load_benchmark_task_v3(tname, group5_stats=g5_stats)
        cfg = bv3.default_adapt_config_v3(
            tname,
            init="pretrained",
            readout_mode=rmode,
            ft_mode=fmode,
            lora_rank=4,
            lora_alpha=8.0,
            actuator_stats_path="",
            codecs_dir="",
        )
        m = bv3.BenchmarkAdaptModelV3(task, cfg, pretrained_model=pretrained)

        b = 2
        in_phys = {s.name: torch.randn(b, *s.values_shape, task.n_in(s)) for s in task.inputs}
        in_std = {s.name: s.standardize(in_phys[s.name]) for s in task.inputs}
        act_phys = {s.name: torch.randn(b, *s.values_shape, task.steps["actuator"][s.name]) for s in task.actuators}
        g5_spec = g5.get_group5_spec(tname)
        fut_phys, fut_std = {}, {}
        for s in task.inputs:
            if s.name in g5_spec.future_response_signals:
                nf = max(1, int(round(g5_spec.output_s / s.dt)))
                tf = torch.randn(b, *s.values_shape, nf)
                fut_phys[s.name] = tf
                fut_std[s.name] = s.standardize(tf)

        preds = m(in_phys, in_std, act_phys, future_obs_phys=fut_phys, future_obs_std=fut_std)
        tgt_s = task.outputs[0]
        assert preds[tgt_s.name].shape == (b, *tgt_s.values_shape, task.n_out(tgt_s))
        loss = preds[tgt_s.name].pow(2).mean()
        loss.backward()
        assert torch.isfinite(loss)
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)


    # Test TokaMark G1 (task_1-1 token_ev, task_1-2 hybrid), G4 (task_4-4 history_s=0.20 lora + scratch)
    for tname, rmode, fmode, init_m, hist_s in (
        ("task_1-1", "token_ev", "full", "pretrained", None),
        ("task_1-2", "hybrid", "full", "pretrained", None),
        ("task_4-4", "hybrid", "lora", "pretrained", 0.20),
        ("task_4-4", "token_ev", "full", "scratch", 0.20),
    ):
        task = bv3.load_benchmark_task_v3(tname)
        cfg = bv3.default_adapt_config_v3(
            tname,
            init=init_m,
            readout_mode=rmode,
            ft_mode=fmode,
            lora_rank=4,
            lora_alpha=8.0,
            history_s=hist_s,
            actuator_stats_path="",
            codecs_dir="",
            scratch_d_model=32,
            scratch_depth=2,
            scratch_n_heads=4,
        )
        m = bv3.BenchmarkAdaptModelV3(
            task, cfg, pretrained_model=(pretrained if init_m == "pretrained" else None)
        )
        b = 2
        in_phys = {s.name: torch.randn(b, *s.values_shape, task.n_in(s, hist_s)) for s in task.inputs}
        in_std = {s.name: s.standardize(in_phys[s.name]) for s in task.inputs}
        act_phys = {s.name: torch.randn(b, *s.values_shape, task.n_act(s, hist_s)) for s in task.actuators}
        lv_std = {s.name: torch.randn(b, *s.values_shape) for s in task.outputs if s.name in in_std}
        preds = m(in_phys, in_std, act_phys, lv_std)
        loss = sum(preds[s.name].pow(2).mean() for s in task.outputs)
        loss.backward()
        assert torch.isfinite(loss)
        for s in task.outputs:
            assert preds[s.name].shape == (b, *s.values_shape, task.n_out(s))


def test_mode1_unified_eval_group5_synthetic(tmp_path: Path) -> None:
    full_cfg = dv3.IGNITEv3Config(
        modalities=dv3.CANONICAL_MODALITIES_V3,
        d_model=16,
        depth=1,
        n_heads=2,
        ffn_mult=2,
        dropout=0.0,
        grad_checkpointing=False,
        maskgit_decode_steps=2,
    )
    model = dv3.IGNITEv3Model(full_cfg).eval()
    g5_stats = g5.Group5TargetStats(
        pf_voltage_mean=0.0,
        pf_voltage_std=100.0,
        pf_voltage_component_std={c: 100.0 for c in g5.GROUP5_PF_CHANNELS},
        gas_valve_mean=0.0,
        gas_valve_std=2.0,
        gas_valve_component_std={c: 2.0 for c in g5.GROUP5_VALVE_CHANNELS},
        n_train_shots_pf=10,
        n_train_shots_gas=10,
    )
    # Build 2 synthetic Group5WindowBatches for task_5-1
    batches = [
        g5.Group5WindowBatch(
            task="task_5-1",
            shot_ids=np.array([1001, 1002], dtype=np.int64),
            window_indices=np.array([0, 0], dtype=np.int64),
            cut_times_s=np.array([0.1, 0.1], dtype=np.float64),
            history={
                "summary-ip": np.ones((2, 1, 20), dtype=np.float32) * 3e5,
                "pf_active-coil_voltage": np.zeros((2, 4, 20), dtype=np.float32),
            },
            future_response={
                "pf_active-coil_current": np.zeros((2, 10, 100), dtype=np.float32),
                "pf_active-solenoid_current": np.zeros((2, 1, 100), dtype=np.float32),
                "summary-ip": np.ones((2, 1, 100), dtype=np.float32) * 3e5,
            },
            targets={
                "pf_active-coil_voltage": np.random.default_rng(0).normal(0.0, 50.0, (2, 4, 100)).astype(np.float32)
            },
        )
    ]

    rec = bv3.evaluate_unified_v3(
        "task_5-1",
        model,
        tmp_path / "uni_5_1",
        codec_adapter=bv3.V3CodecAdapter(tmp_path / "no_codecs", device="cpu"),
        actuator_stats_path="",
        group5_stats=g5_stats,
        split="val_report",
        k_curve=(1, 2, 4),
        device="cpu",
        batches_override=batches,
    )
    assert rec["task"] == "task_5-1"
    assert rec["mode"] == "unified"
    assert set(rec["nrmse_ensemble_curve"].keys()) == {"1", "2", "4"}
    assert np.isfinite(rec["nrmse_k1"])
    assert np.isfinite(rec["nrmse_kmax"])
    assert np.isfinite(rec["nrmse_expected_value"])
    assert (tmp_path / "uni_5_1" / "score.json").is_file()


# ---------------------------------------------------------------------------
# 8. End-to-end v3_train_dynamics CLI smoke test (train + resume + split hygiene)
# ---------------------------------------------------------------------------


def test_v3_train_dynamics_cli_smoke_and_resume(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    mods = _tiny_modalities()

    manifest = {
        "dt_s": dv3.DT_FRAME_S,
        "modalities": {m.name: m.to_dict() for m in mods},
    }
    (cache_dir / "_codec_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    splits = {"train": [101, 102, 103, 104], "val": [201, 202], "test": [301, 302]}
    (cache_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")

    # Write synthetic 5 ms .pt shot files (including test shots to prove they are NEVER touched)
    cfg = _tiny_cfg()
    for shot in (101, 102, 103, 104, 201, 202, 301, 302):
        c_dict, w_dict, acts = _random_codes_and_soft(cfg, batch=1, n_frames=12, seed=shot, include_missing=True)
        entry = {
            "shot": shot,
            "t0_s": 0.0,
            "dt_s": dv3.DT_FRAME_S,
            "n_frames": 12,
            "n_live": 10,
            "live": torch.tensor([True] * 10 + [False] * 2, dtype=torch.bool),
            "present": {m.name: True for m in mods},
            "codes": {m.name: c_dict[m.name][0].to(torch.int16) for m in mods},
            "soft_hi_weight": {m.name: w_dict[m.name][0].to(torch.float16) for m in mods if m.ordered_soft},
            "actuators": acts[0].to(torch.float16),
        }
        torch.save(entry, cache_dir / f"{shot}.pt")

    scripts_dir = Path(__file__).resolve().parents[4] / "scripts" / "mast"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import v3_train_dynamics  # type: ignore[import-not-found]

    out_dir = tmp_path / "run_smoke"
    rc = v3_train_dynamics.run(
        [
            "--cache_dir",
            str(cache_dir),
            "--out_dir",
            str(out_dir),
            "--d_model",
            "32",
            "--depth",
            "2",
            "--n_heads",
            "4",
            "--window_frames",
            "10",
            "--steps",
            "2",
            "--batch_size",
            "2",
            "--num_workers",
            "0",
            "--grad_ckpt",
            "0",
            "--amp_bf16",
            "0",
            "--log_every",
            "1",
            "--val_every",
            "2",
            "--val_windows",
            "2",
            "--val_gen_k0",
            "3",
            "--ckpt_every",
            "2",
            "--snapshot_every",
            "2",
            "--no_oversample",
        ]
    )
    assert rc == 0
    for fname in (
        "config.json",
        "split_shots.json",
        "loss_history.jsonl",
        "train_log.csv",
        "val_metrics.json",
        "dynamics_latest.pt",
        "dynamics_step2.pt",
        "dynamics_best_val.pt",
    ):
        assert (out_dir / fname).is_file(), f"Missing expected training output {fname}"

    split_doc = json.loads((out_dir / "split_shots.json").read_text(encoding="utf-8"))
    assert split_doc["test_held_out"] is True
    assert set(split_doc["train"]).isdisjoint(set(split_doc["test"]))

    # Resume from step 2 -> step 3
    rc_res = v3_train_dynamics.run(
        [
            "--cache_dir",
            str(cache_dir),
            "--out_dir",
            str(out_dir),
            "--d_model",
            "32",
            "--depth",
            "2",
            "--n_heads",
            "4",
            "--window_frames",
            "10",
            "--steps",
            "3",
            "--batch_size",
            "2",
            "--num_workers",
            "0",
            "--grad_ckpt",
            "0",
            "--amp_bf16",
            "0",
            "--log_every",
            "1",
            "--val_every",
            "3",
            "--val_windows",
            "2",
            "--val_gen_k0",
            "3",
            "--ckpt_every",
            "3",
            "--snapshot_every",
            "3",
            "--no_oversample",
            "--resume",
            str(out_dir / "dynamics_latest.pt"),
        ]
    )
    assert rc_res == 0
    assert (out_dir / "dynamics_step3.pt").is_file()
    ckpt3 = torch.load(out_dir / "dynamics_step3.pt", map_location="cpu", weights_only=False)
    assert ckpt3["step"] == 3


def test_subsample_window_batches_per_shot() -> None:
    from tokamak_foundation_model.ignite.mast import harness

    # Interleaved batches across 3 shots with 10, 3, and 20 windows respectively
    entries: list[tuple[int, int]] = (
        [(100, w) for w in range(10)]
        + [(200, w) for w in range(3)]
        + [(300, w) for w in range(20)]
    )
    # Shuffle order across batches to simulate multi-worker DataLoader interleaving
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(entries))
    shuffled = [entries[int(i)] for i in perm]

    raw_batches = []
    for off in range(0, len(shuffled), 7):
        sl = shuffled[off : off + 7]
        b = len(sl)
        raw_batches.append(
            harness.WindowBatch(
                shot_ids=np.asarray([s for s, _ in sl], dtype=np.int64),
                window_indices=np.asarray([w for _, w in sl], dtype=np.int64),
                inputs={"sig_a": np.ones((b, 2, 4), dtype=np.float32)},
                actuators={},
                targets={"sig_b": np.zeros((b, 1, 2), dtype=np.float32)},
                last_valid={"sig_a": np.ones((b, 2), dtype=np.float32)},
            )
        )

    out_batches = list(
        bv3.subsample_window_batches_per_shot(
            raw_batches, max_windows_per_shot=5, batch_size=4
        )
    )
    pairs = [
        (int(s), int(w))
        for bt in out_batches
        for s, w in zip(bt.shot_ids.tolist(), bt.window_indices.tolist())
    ]
    assert len(pairs) == len(set(pairs)), "Duplicate (shot, window) pairs emitted"
    by_shot: dict[int, list[int]] = {}
    for s, w in pairs:
        by_shot.setdefault(s, []).append(w)
    assert by_shot[100] == [0, 2, 4, 7, 9]
    assert by_shot[200] == [0, 1, 2]
    assert by_shot[300] == [0, 5, 10, 14, 19]
    assert [len(bt.shot_ids) for bt in out_batches] == [4, 4, 4, 1]


def test_group5_bidirectional_temporal_attention_and_history_adapter_and_backcompat() -> None:
    torch.manual_seed(0)
    full_cfg = dv3.IGNITEv3Config(
        modalities=dv3.CANONICAL_MODALITIES_V3,
        d_model=32,
        depth=2,
        n_heads=4,
        ffn_mult=2,
        dropout=0.0,
        grad_checkpointing=False,
    )
    pretrained = dv3.IGNITEv3Model(full_cfg).eval()
    g5_stats = g5.Group5TargetStats(
        pf_voltage_mean=0.0,
        pf_voltage_std=100.0,
        pf_voltage_component_std={c: 100.0 for c in g5.GROUP5_PF_CHANNELS},
        gas_valve_mean=0.0,
        gas_valve_std=2.0,
        gas_valve_component_std={c: 2.0 for c in g5.GROUP5_VALVE_CHANNELS},
        n_train_shots_pf=10,
        n_train_shots_gas=10,
    )

    for tname in ("task_5-1", "task_5-3"):
        task = bv3.load_benchmark_task_v3(tname, group5_stats=g5_stats)
        cfg_bi = bv3.default_adapt_config_v3(
            tname,
            init="pretrained",
            readout_mode="hybrid",
            ft_mode="full",
            dropout=0.0,
            actuator_stats_path="",
            codecs_dir="",
        )
        assert cfg_bi.use_inverse_bidirectional is True
        assert cfg_bi.use_inverse_history_adapter is True
        assert cfg_bi.loss_type == "smooth_nrmse"

        m_bi = bv3.BenchmarkAdaptModelV3(task, cfg_bi, pretrained_model=pretrained).eval()
        assert "actuators_out" in m_bi.input_adapters
        tgt_s = task.outputs[0]
        assert tgt_s.name in m_bi.last_valid_skip

        # Non-zero future input adapter weights so perturbing the last future frame propagates
        for p in m_bi.input_adapters.parameters():
            torch.nn.init.normal_(p, mean=0.0, std=0.1)

        cfg_causal = bv3.default_adapt_config_v3(
            tname,
            init="pretrained",
            readout_mode="hybrid",
            ft_mode="full",
            dropout=0.0,
            actuator_stats_path="",
            codecs_dir="",
            use_inverse_bidirectional=False,
        )
        m_causal = bv3.BenchmarkAdaptModelV3(task, cfg_causal, pretrained_model=pretrained).eval()
        m_causal.load_state_dict(m_bi.state_dict(), strict=True)

        b = 2
        in_phys = {s.name: torch.randn(b, *s.values_shape, task.n_in(s)) for s in task.inputs}
        in_std = {s.name: s.standardize(in_phys[s.name]) for s in task.inputs}
        act_phys = {
            s.name: torch.randn(b, *s.values_shape, task.steps["actuator"][s.name])
            for s in task.actuators
        }
        lv_std = {
            tgt_s.name: tgt_s.standardize(bv3._last_finite_along_time(act_phys[tgt_s.name]))
        }
        g5_spec = g5.get_group5_spec(tname)
        fut_phys, fut_std = {}, {}
        for s in task.inputs:
            if s.name in g5_spec.future_response_signals:
                nf = max(1, int(round(g5_spec.output_s / s.dt)))
                tf = torch.randn(b, *s.values_shape, nf)
                fut_phys[s.name] = tf
                fut_std[s.name] = s.standardize(tf)

        # Perturb ONLY the last 5 ms frame of future_response
        fut_std_p = {k: v.clone() for k, v in fut_std.items()}
        fut_phys_p = {k: v.clone() for k, v in fut_phys.items()}
        first_fut_name = next(iter(fut_std_p))
        n_per_frame = fut_std_p[first_fut_name].shape[-1] // m_bi.geom.f_out
        fut_std_p[first_fut_name][..., -n_per_frame:] += 5.0
        fut_phys_p[first_fut_name][..., -n_per_frame:] += 5.0

        with torch.no_grad():
            y_bi_0 = m_bi(in_phys, in_std, act_phys, lv_std, future_obs_phys=fut_phys, future_obs_std=fut_std)[tgt_s.name]
            y_bi_1 = m_bi(in_phys, in_std, act_phys, lv_std, future_obs_phys=fut_phys_p, future_obs_std=fut_std_p)[tgt_s.name]
            y_c_0 = m_causal(in_phys, in_std, act_phys, lv_std, future_obs_phys=fut_phys, future_obs_std=fut_std)[tgt_s.name]
            y_c_1 = m_causal(in_phys, in_std, act_phys, lv_std, future_obs_phys=fut_phys_p, future_obs_std=fut_std_p)[tgt_s.name]

        t_per_f = y_bi_0.shape[-1] // m_bi.geom.f_out
        # Causal model is 100% blind on frame 0 (0-5 ms) to last-frame future response
        assert float((y_c_1[..., :t_per_f] - y_c_0[..., :t_per_f]).abs().max()) == 0.0
        # Bidirectional Group 5 model sees the entire future response from frame 0!
        assert float((y_bi_1[..., :t_per_f] - y_bi_0[..., :t_per_f]).abs().max()) > 1e-4

        # Verify legacy BenchmarkAdaptConfigV3 (without new fields) still builds & loads with strict=True
        legacy_cfg = bv3.BenchmarkAdaptConfigV3(
            init="pretrained",
            readout_mode="hybrid",
            ft_mode="full",
            dropout=0.0,
            actuator_stats_path="",
            codecs_dir="",
        )
        assert legacy_cfg.use_inverse_bidirectional is False
        assert legacy_cfg.use_inverse_history_adapter is False
        m_leg = bv3.BenchmarkAdaptModelV3(task, legacy_cfg, pretrained_model=pretrained).eval()
        assert "actuators_out" not in m_leg.input_adapters
        assert tgt_s.name not in m_leg.last_valid_skip
        m_leg2 = bv3.BenchmarkAdaptModelV3(task, legacy_cfg, pretrained_model=pretrained).eval()
        m_leg2.load_state_dict(m_leg.state_dict(), strict=True)


def test_last_finite_along_time_and_masked_smooth_nrmse() -> None:
    x = torch.tensor(
        [
            [[1.0, 2.0, float("nan")], [float("nan"), float("nan"), float("nan")]],
            [[3.0, float("nan"), 7.0], [float("nan"), 5.0, float("nan")]],
        ],
        dtype=torch.float32,
    )
    lv = bv3._last_finite_along_time(x)
    assert lv.shape == (2, 2)
    assert float(lv[0, 0]) == pytest.approx(2.0)
    assert torch.isnan(lv[0, 1])
    assert float(lv[1, 0]) == pytest.approx(7.0)
    assert float(lv[1, 1]) == pytest.approx(5.0)

    # Small errors (< huber_delta): exact per-signal RMSE match
    p_a = torch.zeros((4, 1, 5), requires_grad=True)
    p_b = torch.zeros((4, 1, 5), requires_grad=True)
    t_a = torch.full((4, 1, 5), 0.5)
    t_b = torch.full((4, 1, 5), 1.5)
    t_b[0, 0, 0] = float("nan")
    loss_sn = bv3.masked_smooth_nrmse({"a": p_a, "b": p_b}, {"a": t_a, "b": t_b}, huber_delta=4.0, eps=1e-6)
    expected = 0.5 * ((0.25 + 1e-6) ** 0.5 + (2.25 + 1e-6) ** 0.5)
    assert float(loss_sn.detach()) == pytest.approx(expected, rel=1e-5)

    # 43-sigma outlier gradient dampening vs masked_mse
    from tokamak_foundation_model.ignite.mast.headroom import direct as headroom_direct

    p_clean = torch.zeros((64, 1, 1), requires_grad=True)
    p_mse = torch.zeros((64, 1, 1), requires_grad=True)
    tgt_out = torch.zeros((64, 1, 1))
    tgt_out[0, 0, 0] = 43.0
    bv3.masked_smooth_nrmse({"s": p_clean}, {"s": tgt_out}, huber_delta=4.0).backward()
    headroom_direct.masked_mse({"s": p_mse}, {"s": tgt_out}).backward()
    assert p_clean.grad is not None and p_mse.grad is not None
    assert float(p_clean.grad[0].abs()) < 0.25 * float(p_mse.grad[0].abs())


def test_group5_cross_shot_shuffle_pool_mixes_many_shots(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate 60 shots each delivering 40 consecutive windows (some with optional key missing)
    def _fake_iter_g5(task_name, shots, *, stride_s=None, batch_size=8, max_windows_per_shot=0, **_kw):
        buf = []
        for s in shots:
            for w in range(40):
                hist = {"summary-ip": np.full((1, 20), float(s), dtype=np.float32)}
                if int(s) % 2 == 0:
                    hist["thomson_scattering-t_e"] = np.ones((120, 1), dtype=np.float32)
                buf.append((int(s), w, hist))
                if len(buf) >= batch_size:
                    yield _make_batch(task_name, buf)
                    buf.clear()
        if buf:
            yield _make_batch(task_name, buf)

    def _make_batch(task_name, items):
        entries = [
            {
                "shot_id": s,
                "window_index": w,
                "cut_time_s": 0.1 + 0.005 * w,
                "history": h,
                "future_response": {"summary-ip": np.zeros((1, 100), dtype=np.float32)},
                "targets": {"pf_active-coil_voltage": np.zeros((4, 100), dtype=np.float32)},
            }
            for s, w, h in items
        ]
        return bv3._pack_group5_entries(task_name, entries)

    monkeypatch.setattr(g5, "iter_group5_windows", _fake_iter_g5)
    rng = np.random.default_rng(123)
    batches = list(
        bv3._iter_group5_shuffled_epoch(
            "task_5-1",
            list(range(1000, 1060)),
            stride_s=0.005,
            batch_size=128,
            pool_factor=16,
            rng=rng,
            n_streams=48,
            mini_batch=8,
        )
    )
    # First 5 full batches must mix >= 32 unique shots (vs 1-3 without pooling!)
    unique_counts = [len(set(b.shot_ids.tolist())) for b in batches[:5]]
    assert min(unique_counts) >= 32, f"Expected >= 32 unique shots/batch, got {unique_counts}"
    total_windows = sum(len(b.shot_ids) for b in batches)
    assert total_windows == 60 * 40
    # Verify optional key packed cleanly with NaN on odd shots
    assert "thomson_scattering-t_e" in batches[0].history
    assert batches[0].history["thomson_scattering-t_e"].shape == (128, 120, 1)
