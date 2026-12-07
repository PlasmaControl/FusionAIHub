"""Factorized 4-Axis FSQ Input Embedding & Autoregressive Output Head (MAGVIT-v2 / FSQ).

Exploits the exact FSQ[8, 5, 5, 5] hypercube bijection
``c <-> (q0, q1, q2, q3) in {0..7} x {0..4} x {0..4} x {0..4}`` so adjacent
codebook neighbors share axis embeddings and continuous hypercube geometry
while preserving an exact normalized joint NLL ``-log p(c | h)`` in nats.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

FSQ_DEFAULT_LEVELS: tuple[int, ...] = (8, 5, 5, 5)


def fsq_index_to_axes(indices: Tensor, levels: Sequence[int] = FSQ_DEFAULT_LEVELS) -> Tensor:
    """Decompose flat FSQ indices ``(...)`` in ``[0, prod(levels)-1]`` -> ``(..., D)`` long."""
    idx = indices.long().clamp(min=0)
    parts: list[Tensor] = []
    basis = 1
    for L in levels:
        parts.append((idx // basis) % L)
        basis *= L
    return torch.stack(parts, dim=-1)


def fsq_axes_to_index(axes: Tensor, levels: Sequence[int] = FSQ_DEFAULT_LEVELS) -> Tensor:
    """Recombine per-axis level indices ``(..., D)`` -> flat FSQ index ``(...)`` long."""
    out = torch.zeros(axes.shape[:-1], device=axes.device, dtype=torch.long)
    basis = 1
    for i, L in enumerate(levels):
        out = out + axes[..., i].long() * basis
        basis *= L
    return out


def fsq_axes_to_coords(axes: Tensor, levels: Sequence[int] = FSQ_DEFAULT_LEVELS) -> Tensor:
    """Map integer level indices ``(..., D)`` -> continuous ``[-1, 1]^D`` FSQ coordinates."""
    coords = []
    for i, L in enumerate(levels):
        half_w = float(L // 2)
        coords.append((axes[..., i].float() - half_w) / half_w)
    return torch.stack(coords, dim=-1)


class FactorizedFSQEmbed(nn.Module):
    """Factorized 4-axis FSQ input embedding with dedicated special tokens (missing/mask)."""

    def __init__(
        self,
        d_model: int,
        levels: Sequence[int] = FSQ_DEFAULT_LEVELS,
        n_special: int = 2,
    ) -> None:
        super().__init__()
        self.levels = tuple(int(L) for L in levels)
        self.n_codes = 1
        for L in self.levels:
            self.n_codes *= L
        self.d_model = int(d_model)
        self.axis_embeds = nn.ModuleList([nn.Embedding(L, d_model) for L in self.levels])
        self.coord_proj = nn.Linear(len(self.levels), d_model, bias=False)
        self.special_embed = nn.Embedding(max(1, int(n_special)), d_model)
        for ae in self.axis_embeds:
            nn.init.normal_(ae.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.special_embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.coord_proj.weight, mean=0.0, std=0.02)

    def forward(self, codes: Tensor) -> Tensor:
        """Embed flat codes ``(...)`` -> ``(..., d_model)`` (``>= n_codes`` routed to special)."""
        c = codes.long()
        is_special = c >= self.n_codes
        safe_c = c.clamp(0, self.n_codes - 1)
        axes = fsq_index_to_axes(safe_c, self.levels)
        emb = self.coord_proj(fsq_axes_to_coords(axes, self.levels).to(self.coord_proj.weight.dtype))
        for i, ae in enumerate(self.axis_embeds):
            emb = emb + ae(axes[..., i])
        if bool(is_special.any()):
            sp_idx = (c - self.n_codes).clamp(0, self.special_embed.num_embeddings - 1)
            sp_emb = self.special_embed(sp_idx).to(emb.dtype)
            emb = torch.where(is_special.unsqueeze(-1), sp_emb, emb)
        return emb


class FactorizedFSQHead(nn.Module):
    """Exact 4-axis nonlinear autoregressive chain-rule head over FSQ[8, 5, 5, 5] codes.

    Uses a 1-hidden-layer SiLU MLP for conditional axes ``1..D-1`` so conditioning
    on prior axes ``(q_0, ..., q_{i-1})`` interacts nonlinearly with context ``h``
    (avoiding the linear additive rank bottleneck on context-dependent multimodal
    distributions while keeping exact normalized joint NLL).
    """

    def __init__(
        self,
        d_model: int,
        levels: Sequence[int] = FSQ_DEFAULT_LEVELS,
        d_hidden: int | None = None,
    ) -> None:
        super().__init__()
        self.levels = tuple(int(L) for L in levels)
        self.n_codes = 1
        for L in self.levels:
            self.n_codes *= L
        self.d_model = int(d_model)
        self.d_hidden = int(d_hidden) if d_hidden is not None else min(256, int(d_model))

        heads: list[nn.Module] = [nn.Linear(self.d_model, self.levels[0])]
        for L in self.levels[1:]:
            heads.append(
                nn.Sequential(
                    nn.Linear(self.d_model, self.d_hidden),
                    nn.SiLU(),
                    nn.Linear(self.d_hidden, L),
                )
            )
        self.heads = nn.ModuleList(heads)
        # Conditioning embeddings U_0, U_1, U_2 for axes 0..D-2
        self.cond_embeds = nn.ModuleList([nn.Embedding(L, self.d_model) for L in self.levels[:-1]])
        for ce in self.cond_embeds:
            nn.init.normal_(ce.weight, mean=0.0, std=0.02)

    def axis_logits(self, h: Tensor, target_codes: Tensor) -> list[Tensor]:
        """Teacher-forced per-axis logits ``[(..., L_0), ..., (..., L_{D-1})]``."""
        axes = fsq_index_to_axes(target_codes.clamp(0, self.n_codes - 1), self.levels)
        cur = h
        out: list[Tensor] = []
        for i, head in enumerate(self.heads):
            out.append(head(cur))
            if i < len(self.cond_embeds):
                cur = cur + self.cond_embeds[i](axes[..., i]).to(cur.dtype)
        return out

    def nll_with_lse(
        self,
        h: Tensor,
        target_codes: Tensor,
        *,
        missing_code: int | None = None,
        label_smoothing: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Exact joint NLL + valid mask + mean axis logsumexp (for z-loss parity)."""
        t = target_codes.long()
        valid = (t >= 0) & (t < self.n_codes)
        if missing_code is not None:
            valid = valid & (t != int(missing_code))
        safe_t = t.clamp(0, self.n_codes - 1)
        axes = fsq_index_to_axes(safe_t, self.levels)
        logits_list = self.axis_logits(h, safe_t)
        per_tok = torch.zeros(t.shape, device=h.device, dtype=torch.float32)
        lse_acc = torch.zeros(t.shape, device=h.device, dtype=torch.float32)
        for i, (lg, L) in enumerate(zip(logits_list, self.levels)):
            lg_f = lg.float()
            ce = F.cross_entropy(
                lg_f.reshape(-1, L),
                axes[..., i].reshape(-1),
                reduction="none",
                label_smoothing=float(label_smoothing),
            ).reshape(t.shape)
            per_tok = per_tok + ce
            lse_acc = lse_acc + torch.logsumexp(lg_f, dim=-1)
        per_tok = torch.where(valid, per_tok, torch.zeros_like(per_tok))
        lse_mean = torch.where(valid, lse_acc / float(len(self.levels)), torch.zeros_like(lse_acc))
        return per_tok, valid, lse_mean

    def nll(
        self,
        h: Tensor,
        target_codes: Tensor,
        *,
        missing_code: int | None = None,
        label_smoothing: float = 0.0,
    ) -> tuple[Tensor, Tensor]:
        """Exact joint NLL in nats ``-log p(c | h)`` per token + boolean ``valid`` mask."""
        per_tok, valid, _ = self.nll_with_lse(
            h, target_codes, missing_code=missing_code, label_smoothing=label_smoothing
        )
        return per_tok, valid

    @torch.no_grad()
    def sample(
        self,
        h: Tensor,
        *,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Exact ancestral 4-step vectorized sampling -> flat FSQ index ``(...)``."""
        cur = h
        sampled_axes: list[Tensor] = []
        temp = max(float(temperature), 1e-5)
        for i, head in enumerate(self.heads):
            lg = head(cur).float() / temp
            probs = F.softmax(lg, dim=-1)
            q_i = torch.multinomial(probs.reshape(-1, self.levels[i]), 1, generator=generator).reshape(
                h.shape[:-1]
            )
            sampled_axes.append(q_i)
            if i < len(self.cond_embeds):
                cur = cur + self.cond_embeds[i](q_i).to(cur.dtype)
        return fsq_axes_to_index(torch.stack(sampled_axes, dim=-1), self.levels)

    @torch.no_grad()
    def all_log_probs(self, h: Tensor) -> Tensor:
        """Exact joint log-probabilities over all ``prod(levels)`` codes ``(..., 1000)`` (hierarchical)."""
        orig = h.shape[:-1]
        h_flat = h.reshape(-1, self.d_model)
        n = h_flat.shape[0]
        # Hierarchical expansion: (N) -> (N, L0) -> (N, L0, L1) -> ... -> (N, L0, ..., L_{D-1})
        cur = h_flat
        joint_lp = F.log_softmax(self.heads[0](cur).float(), dim=-1)  # (N, L0)
        for i in range(len(self.cond_embeds)):
            u_w = self.cond_embeds[i].weight.to(cur.dtype)  # (L_i, D)
            # Broadcast add: cur (..., D) + u_w (L_i, D) -> (..., L_i, D)
            cur = cur.unsqueeze(-2) + u_w.view(*([1] * (cur.ndim - 1)), self.levels[i], self.d_model)
            lp_next = F.log_softmax(self.heads[i + 1](cur).float(), dim=-1)  # (N, L0, ..., L_{i+1})
            joint_lp = joint_lp.unsqueeze(-1) + lp_next
        # Flat index c = q0 + L0*q1 + L0*L1*q2 + L0*L1*L2*q3 => reverse axis order before flatten!
        perm = [0] + list(range(len(self.levels), 0, -1))
        return joint_lp.permute(*perm).reshape(*orig, self.n_codes)
