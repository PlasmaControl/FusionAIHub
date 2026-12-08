"""CPU unit tests for MAR/Transfusion RectifiedFlowHead."""

from __future__ import annotations

import pytest
import torch

from tokamak_foundation_model.ignite.mast.v4.flow_head import (
    RectifiedFlowHead,
    fsq_indices_to_codes,
    ordered256_soft_to_continuous,
)


def test_zero_init_velocity() -> None:
    head = RectifiedFlowHead(d_cond=64, d_x=4, d_mlp=128, n_blocks=3, diff_mul=2)
    cond = torch.randn(2, 16, 64)
    x_tau = torch.randn(2, 16, 4)
    tau = torch.rand(2, 16, 1)
    v = head.velocity(x_tau, tau, cond)
    assert v.shape == (2, 16, 4)
    assert torch.allclose(v, torch.zeros_like(v))


def test_loss_mask_and_grad_flow() -> None:
    torch.manual_seed(0)
    head = RectifiedFlowHead(d_cond=32, d_x=1, d_mlp=64, n_blocks=3, diff_mul=4)
    cond = torch.randn(3, 10, 32, requires_grad=True)
    x1 = torch.randn(3, 10, 1)
    mask = torch.ones(3, 10, dtype=torch.bool)
    mask[0, :5] = False

    loss = head.loss(cond, x1, mask=mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert cond.grad is not None
    # Unmasked tokens receive grad; masked-out tokens receive zero grad
    assert cond.grad[0, :5].abs().max().item() == 0.0
    # With AdaLN-Zero + zero-init out_proj: step 1 wakes out_proj, step 2 wakes
    # ada_ln/final_mod, so step 3 delivers non-zero gradient to cond.
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    for _ in range(2):
        opt.step()
        opt.zero_grad()
        cond.grad.zero_()
        head.loss(cond, x1, mask=mask).backward()
    assert cond.grad[1].abs().max().item() > 0.0
    assert cond.grad[0, :5].abs().max().item() == 0.0

    # All-false mask returns finite zero with valid grad
    empty_loss = head.loss(cond, x1, mask=torch.zeros_like(mask))
    assert empty_loss.item() == 0.0
    empty_loss.backward()


def test_bf16_autocast_and_sampling() -> None:
    torch.manual_seed(1)
    head = RectifiedFlowHead(d_cond=64, d_x=4, d_mlp=128, n_blocks=3, diff_mul=2)
    cond = torch.randn(2, 8, 64)
    x1 = torch.randn(2, 8, 4)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss = head.loss(cond, x1)
        assert torch.isfinite(loss)
        loss.backward()
        s1 = head.sample(cond, steps=10, n_draws=1)
        s4 = head.sample(cond, steps=10, n_draws=4)
    assert s1.shape == (2, 8, 4)
    assert s4.shape == (2, 8, 4)
    assert torch.isfinite(s1).all() and torch.isfinite(s4).all()


def test_bimodal_distribution_recovery() -> None:
    """Flow head must recover a 2-mode distribution rather than collapsing to 0."""
    torch.manual_seed(42)
    head = RectifiedFlowHead(d_cond=16, d_x=1, d_mlp=64, n_blocks=2, diff_mul=2)
    opt = torch.optim.Adam(head.parameters(), lr=5e-3)
    cond_const = torch.zeros(128, 16)

    for _ in range(120):
        signs = torch.where(torch.rand(128, 1) > 0.5, 1.0, -1.0)
        x1 = signs * 0.8 + 0.05 * torch.randn(128, 1)
        opt.zero_grad()
        loss = head.loss(cond_const, x1)
        loss.backward()
        opt.step()

    gen = torch.Generator().manual_seed(7)
    samples = head.sample(torch.zeros(512, 16), steps=10, generator=gen).squeeze(-1)
    # Most samples should land near +/-0.8, NOT collapsed near 0 (MSE would give 0.0)
    frac_near_modes = ((samples.abs() > 0.45) & (samples.abs() < 1.15)).float().mean().item()
    frac_pos = (samples > 0.0).float().mean().item()
    assert frac_near_modes > 0.70, f"Expected bimodal samples near +/-0.8, got {frac_near_modes:.3f}"
    assert 0.30 < frac_pos < 0.70, f"Expected balanced modes, got frac_pos={frac_pos:.3f}"


def test_fsq_and_ordered256_helpers() -> None:
    idx = torch.tensor([0, 1, 125, 999])
    codes = fsq_indices_to_codes(idx, levels=(8, 5, 5, 5))
    expected = torch.tensor(
        [
            [-1.0, -1.0, -1.0, -1.0],
            [-0.75, -1.0, -1.0, -1.0],
            [0.25, -1.0, 0.5, -1.0],
            [0.75, 1.0, 1.0, 1.0],
        ]
    )
    assert torch.allclose(codes, expected, atol=1e-6)

    bins = torch.tensor([0, 127, 254, 255], dtype=torch.int16)
    soft = torch.tensor([0.0, 0.5, 1.0, 0.0], dtype=torch.float32)
    u = ordered256_soft_to_continuous(bins, soft, symmetric=False)
    assert torch.allclose(u, torch.tensor([0.0, 127.5 / 255.0, 1.0, 1.0]), atol=1e-6)
    s = ordered256_soft_to_continuous(bins, soft, symmetric=True)
    assert torch.allclose(s, torch.tensor([-1.0, 0.0, 1.0, 1.0]), atol=1e-6)
