"""MAR / Transfusion Per-Token Rectified-Flow Head for continuous & latent modalities.

Implements a lightweight AdaLN-Zero ResMLP velocity head trained with SD3
logit-normal Rectified Flow (OT linear path) and sampled via 2nd-order midpoint
ODE integration (Li et al., NeurIPS 2024; Zhou et al., ICLR 2025; Esser et al.,
ICML 2024).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class _SinusoidalTimeEmbed(nn.Module):
    """Sinusoidal embedding for continuous flow time tau in [0, 1]."""

    def __init__(self, dim: int, freq_scale: float = 1000.0) -> None:
        super().__init__()
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.freq_scale = float(freq_scale)
        self.mlp = nn.Sequential(
            nn.Linear(2 * half, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, tau: Tensor) -> Tensor:
        # tau: (..., 1) or (...)
        t = tau.reshape(-1, 1).float() * self.freq_scale
        args = t * self.freqs.to(device=t.device, dtype=torch.float32)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype)).reshape(*tau.shape[:-1], -1)


class _AdaLNZeroResBlock(nn.Module):
    """Residual MLP block modulated by AdaLN-Zero conditioning."""

    def __init__(self, d_mlp: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_mlp, elementwise_affine=False, eps=1e-6)
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(d_mlp, 3 * d_mlp))
        self.mlp = nn.Sequential(nn.Linear(d_mlp, d_mlp), nn.SiLU(), nn.Linear(d_mlp, d_mlp))
        nn.init.zeros_(self.ada_ln[1].weight)
        nn.init.zeros_(self.ada_ln[1].bias)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift, scale, gate = self.ada_ln(c).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)


class RectifiedFlowHead(nn.Module):
    """Per-token MAR/Transfusion Rectified-Flow velocity head.

    Args:
        d_cond: Conditioning hidden dimension from the causal Transformer.
        d_x: Target continuous token dimension (e.g. 1 for scalars, 4 for FSQ latents).
        d_mlp: Internal ResMLP width (default 512, ~1.6M params for 3 blocks).
        n_blocks: Number of AdaLN-Zero residual MLP blocks (default 3).
        diff_mul: Number of independent (x0, tau) noise draws per token in loss().
    """

    def __init__(
        self,
        d_cond: int,
        d_x: int,
        d_mlp: int = 512,
        n_blocks: int = 3,
        diff_mul: int = 4,
    ) -> None:
        super().__init__()
        self.d_cond = int(d_cond)
        self.d_x = int(d_x)
        self.d_mlp = int(d_mlp)
        self.diff_mul = int(diff_mul)

        self.cond_proj = nn.Linear(d_cond, d_mlp)
        self.time_embed = _SinusoidalTimeEmbed(d_mlp)
        self.in_proj = nn.Linear(d_x, d_mlp)
        self.blocks = nn.ModuleList([_AdaLNZeroResBlock(d_mlp) for _ in range(n_blocks)])
        self.final_norm = nn.LayerNorm(d_mlp, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(d_mlp, 2 * d_mlp))
        self.out_proj = nn.Linear(d_mlp, d_x)

        nn.init.zeros_(self.final_mod[1].weight)
        nn.init.zeros_(self.final_mod[1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def velocity(self, x_tau: Tensor, tau: Tensor, cond: Tensor) -> Tensor:
        """Predict OT velocity v_theta(x_tau, tau | cond).

        Shapes: x_tau (..., d_x), tau (..., 1), cond (..., d_cond) -> (..., d_x).
        """
        c = self.cond_proj(cond) + self.time_embed(tau)
        h = self.in_proj(x_tau)
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.final_mod(c).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h)

    def loss(
        self,
        cond: Tensor,
        x1: Tensor,
        mask: Tensor | None = None,
        diff_mul: int | None = None,
    ) -> Tensor:
        """Rectified Flow velocity-matching loss with SD3 logit-normal tau."""
        mul = self.diff_mul if diff_mul is None else int(diff_mul)
        c_flat = cond.reshape(-1, self.d_cond)
        x1_flat = x1.reshape(-1, self.d_x).to(dtype=c_flat.dtype)
        if mask is not None:
            m = mask.reshape(-1).bool()
            if not bool(m.any()):
                return c_flat.sum() * 0.0
            c_flat = c_flat[m]
            x1_flat = x1_flat[m]

        if mul > 1:
            c_flat = c_flat.repeat(mul, 1)
            x1_flat = x1_flat.repeat(mul, 1)

        n = c_flat.shape[0]
        tau = torch.sigmoid(torch.randn(n, 1, device=c_flat.device, dtype=torch.float32))
        tau = tau.clamp(1e-4, 1.0 - 1e-4).to(dtype=c_flat.dtype)
        x0 = torch.randn_like(x1_flat)
        x_tau = (1.0 - tau) * x0 + tau * x1_flat
        v_target = x1_flat - x0
        v_pred = self.velocity(x_tau, tau, c_flat)
        return F.mse_loss(v_pred.float(), v_target.float())

    @torch.no_grad()
    def sample(
        self,
        cond: Tensor,
        steps: int = 10,
        n_draws: int = 1,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """2nd-order midpoint ODE integration from tau=0 to tau=1."""
        orig_shape = cond.shape[:-1]
        c_flat = cond.reshape(-1, self.d_cond)
        n = c_flat.shape[0]
        if n_draws > 1:
            c_flat = c_flat.repeat(n_draws, 1)
        x = torch.randn(
            (c_flat.shape[0], self.d_x),
            device=c_flat.device,
            dtype=c_flat.dtype,
            generator=generator,
        )
        dt = 1.0 / float(steps)
        tau_buf = torch.empty((c_flat.shape[0], 1), device=c_flat.device, dtype=c_flat.dtype)
        for i in range(steps):
            t0 = i * dt
            tau_buf.fill_(t0)
            v1 = self.velocity(x, tau_buf, c_flat)
            x_mid = x + (0.5 * dt) * v1
            tau_buf.fill_(t0 + 0.5 * dt)
            v2 = self.velocity(x_mid, tau_buf, c_flat)
            x = x + dt * v2

        if n_draws > 1:
            x = x.reshape(n_draws, n, self.d_x).mean(dim=0)
        return x.reshape(*orig_shape, self.d_x)


def fsq_indices_to_codes(
    indices: Tensor,
    levels: Sequence[int] = (8, 5, 5, 5),
) -> Tensor:
    """Convert flat FSQ indices (0..prod(levels)-1) to exact [-1, 1]^D codes."""
    idx = indices.long()
    out = []
    basis = 1
    for L in levels:
        lvl = (idx // basis) % L
        half_w = L // 2
        out.append((lvl.float() - float(half_w)) / float(half_w))
        basis *= L
    return torch.stack(out, dim=-1)


def ordered256_soft_to_continuous(
    codes: Tensor,
    soft_hi_weight: Tensor | None = None,
    symmetric: bool = True,
) -> Tensor:
    """Recover exact continuous value in [-1, 1] (or [0, 1]) from Ordered-256 + soft_hi."""
    val = codes.float()
    if soft_hi_weight is not None:
        val = val + soft_hi_weight.float().clamp(0.0, 1.0)
    u = (val / 255.0).clamp(0.0, 1.0)
    return (2.0 * u - 1.0) if symmetric else u
