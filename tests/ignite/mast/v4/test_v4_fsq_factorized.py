"""CPU unit tests for FactorizedFSQEmbed and FactorizedFSQHead."""

from __future__ import annotations

import torch

from tokamak_foundation_model.ignite.mast.v4.fsq_factorized import (
    FactorizedFSQEmbed,
    FactorizedFSQHead,
    fsq_axes_to_index,
    fsq_index_to_axes,
)


def test_bijection_all_1000_codes() -> None:
    idx = torch.arange(1000, dtype=torch.long)
    axes = fsq_index_to_axes(idx)
    assert axes.shape == (1000, 4)
    rt = fsq_axes_to_index(axes)
    assert torch.equal(rt, idx)


def test_exact_normalization_and_nll_equivalence() -> None:
    torch.manual_seed(0)
    head = FactorizedFSQHead(d_model=64)
    h = torch.randn(3, 7, 64)

    logp = head.all_log_probs(h)
    assert logp.shape == (3, 7, 1000)
    prob_sum = logp.exp().sum(dim=-1)
    assert torch.allclose(prob_sum, torch.ones_like(prob_sum), atol=1e-5)

    # Exact NLL parity against -logp[target]
    targets = torch.randint(0, 1000, (3, 7))
    nll, valid = head.nll(h, targets)
    assert bool(valid.all())
    ref_nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(nll, ref_nll, atol=1e-5)


def test_missing_and_mask_routing_and_grads() -> None:
    torch.manual_seed(1)
    emb = FactorizedFSQEmbed(d_model=48, n_special=2)
    head = FactorizedFSQHead(d_model=48)

    # 1000 = missing, 1001 = mask
    codes = torch.tensor([[0, 42, 999, 1000, 1001]])
    x = emb(codes)
    assert x.shape == (1, 5, 48)
    assert torch.allclose(x[0, 3], emb.special_embed.weight[0])
    assert torch.allclose(x[0, 4], emb.special_embed.weight[1])

    # Missing target is masked out cleanly in NLL
    h = x.detach().requires_grad_(True)
    tgt = torch.tensor([[12, 345, 999, 1000, 1001]])
    nll, valid = head.nll(h, tgt, missing_code=1000)
    assert valid.tolist() == [[True, True, True, False, False]]
    assert nll[0, 3].item() == 0.0
    assert nll[0, 4].item() == 0.0

    loss = nll.sum() / valid.float().sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert h.grad is not None
    assert h.grad[0, :3].abs().max().item() > 0.0
    assert h.grad[0, 3:].abs().max().item() == 0.0


def test_bf16_and_ancestral_sampling() -> None:
    torch.manual_seed(2)
    emb = FactorizedFSQEmbed(d_model=32)
    head = FactorizedFSQHead(d_model=32)
    h = torch.randn(4, 16, 32, requires_grad=True)
    tgt = torch.randint(0, 1000, (4, 16))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        e = emb(tgt)
        nll, valid = head.nll(h + e, tgt)
        loss = nll.mean()
        assert torch.isfinite(loss)
        loss.backward()

    gen = torch.Generator().manual_seed(99)
    samples = head.sample(h.detach(), temperature=1.0, generator=gen)
    assert samples.shape == (4, 16)
    assert int(samples.min().item()) >= 0 and int(samples.max().item()) <= 999


def test_ignite_v4_factorized_no_cam_and_rollout_parity() -> None:
    """Verify IGNITEv4Model + fsq_io_mode='factorized_no_cam' + training_loss + KV-cache rollout parity."""
    from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4 as dv4

    mods = (
        dv4.ModalitySpecV4("mirnov_omv", "spectro", 4, 1000, None, False),
        dv4.ModalitySpecV4("camera_rgb", "video", 4, 1001, 1000, False),
        dv4.ModalitySpecV4("magnetics_slow", "slowts", 4, 257, dv4.ORDERED_MISSING_CODE, True),
    )
    cfg = dv4.IGNITEv4Config(
        modalities=mods,
        d_model=32,
        depth=2,
        n_heads=4,
        ffn_mult=2,
        actuator_dim=8,
        train_frames=5,
        n_reg_tokens=4,
        fsq_io_mode="factorized_no_cam",
    )
    cfg_rt = dv4.IGNITEv4Config.from_dict(cfg.to_dict())
    assert cfg_rt.fsq_io_mode == "factorized_no_cam"

    model = dv4.IGNITEv4Model(cfg_rt)
    assert isinstance(model.tok.code_embed["mirnov_omv"], FactorizedFSQEmbed)
    assert isinstance(model.tok.heads["mirnov_omv"], FactorizedFSQHead)
    assert isinstance(model.tok.code_embed["camera_rgb"], torch.nn.Embedding)
    assert isinstance(model.tok.heads["camera_rgb"], torch.nn.Linear)
    assert isinstance(model.tok.code_embed["magnetics_slow"], torch.nn.Embedding)

    b, f_len = 2, 4
    codes = {
        "mirnov_omv": torch.randint(0, 1000, (b, f_len, 4)),
        "camera_rgb": torch.randint(0, 1001, (b, f_len, 4)),
        "magnetics_slow": torch.randint(0, 256, (b, f_len, 4)),
    }
    soft = {"magnetics_slow": torch.rand(b, f_len, 4)}
    acts = torch.randn(b, f_len, 8)
    present = torch.ones(b, 3)
    live = torch.ones(b, f_len, dtype=torch.bool)

    loss = model.training_loss(codes, acts, soft_hi_weight=soft, present=present, live=live)
    assert torch.isfinite(loss)
    loss.backward()

    # Exact rollout logits & KV-cache parity
    model.eval()
    with torch.no_grad():
        ref_logits = model(codes, acts, soft_hi_weight=soft)
        assert ref_logits["mirnov_omv"].shape == (b, f_len, 4, 1000)
        assert torch.allclose(
            ref_logits["mirnov_omv"].exp().sum(dim=-1),
            torch.ones(b, f_len, 4),
            atol=1e-5,
        )
        cache = model.start_history_cache(
            {k: v[:, :-1] for k, v in codes.items()},
            acts[:, :-1],
            soft_hi_weight={"magnetics_slow": soft["magnetics_slow"][:, :-1]},
        )
        h_last = model._run_cached_frame(
            cache,
            {k: v[:, -1:] for k, v in codes.items()},
            acts[:, -1:],
            keep=True,
            frame_soft_hi_weight={"magnetics_slow": soft["magnetics_slow"][:, -1:]},
        )
        c_logits = model.tok.logits_last(h_last)
        assert torch.allclose(c_logits["mirnov_omv"], ref_logits["mirnov_omv"][:, -1], atol=1e-5)
        assert torch.allclose(c_logits["camera_rgb"], ref_logits["camera_rgb"][:, -1], atol=1e-5)


def test_two_context_bimodal_expressivity_reaches_ln2() -> None:
    """Nonlinear FactorizedFSQHead must solve context-dependent XOR bimodal target (~ln 2 = 0.693).

    Context A: uniform over {(q0=0, q1=0), (q0=1, q1=1)} -> q1 == q0.
    Context B: uniform over {(q0=0, q1=1), (q0=1, q1=0)} -> q1 != q0.
    A purely linear additive head is mathematically stuck at 2*ln(2) = 1.3863 nats;
    the 1-hidden-layer SiLU MLP head must converge close to Bayes-optimal ln(2) = 0.6931.
    """
    import math

    torch.manual_seed(0)
    head = FactorizedFSQHead(d_model=64, d_hidden=64)
    opt = torch.optim.Adam(head.parameters(), lr=5e-3)

    # Two orthogonal context embeddings
    h_a = torch.zeros(1, 64)
    h_a[0, :32] = 1.0
    h_b = torch.zeros(1, 64)
    h_b[0, 32:] = 1.0

    # Exact 4-tuple batch representing the exact uniform mixture over both contexts:
    # A: (0,0,0,0) -> 0, (1,1,0,0) -> 1 + 8 = 9
    # B: (0,1,0,0) -> 8, (1,0,0,0) -> 1
    h_batch = torch.cat([h_a, h_a, h_b, h_b], dim=0)
    tgt_batch = torch.tensor([0, 9, 8, 1], dtype=torch.long)

    for _ in range(350):
        opt.zero_grad()
        nll, _ = head.nll(h_batch, tgt_batch)
        loss = nll.mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        final_nll = float(head.nll(h_batch, tgt_batch)[0].mean().item())
    assert final_nll < 0.72, (
        f"Expected nonlinear FactorizedFSQHead to reach ~ln(2)={math.log(2):.4f}, got {final_nll:.4f}"
    )


