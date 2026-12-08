"""Distributed-safe Muon optimizer and Hybrid Muon + Fused AdamW builder for IGNITE v4.

Implements MomentUm Orthogonalized by Newton-Schulz (Muon) with the Moonlight (2025)
consistent-RMS scaling recipe so 2D transformer hidden matrices share a single learning-rate
schedule with Fused AdamW on embeddings, norms, output heads, and actuator cross-attention.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor


def zeropower_via_newtonschulz5(
    grad: Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    use_bf16: bool | None = None,
) -> Tensor:
    """Approximate the orthogonal polar factor ``U @ V^T`` of a 2D matrix via 5-step Newton-Schulz.

    Uses the quintic iteration coefficients ``(a=3.4445, b=-4.7750, c=2.0315)`` from Muon /
    Moonlight. Runs in ``bfloat16`` on CUDA by default (fast Tensor Core matmuls) and ``float32``
    on CPU unless ``use_bf16`` is explicitly overridden.
    """
    if grad.ndim != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 expects a 2D tensor, got shape {tuple(grad.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    run_bf16 = grad.is_cuda if use_bf16 is None else bool(use_bf16)
    work_dtype = torch.bfloat16 if run_bf16 else torch.float32

    x = grad.to(dtype=work_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.transpose(-2, -1)

    norm = x.norm(dim=(-2, -1), keepdim=True)
    x = x / (norm + float(eps))

    for _ in range(int(steps)):
        a_mat = x @ x.transpose(-2, -1)
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = x.transpose(-2, -1)
    return x


class Muon(torch.optim.Optimizer):
    """Muon optimizer (Newton-Schulz orthogonalized momentum + decoupled weight decay).

    Uses Moonlight's consistent RMS update scaling:
    ``update_scale = rms_scale * sqrt(max(n_out, n_in))`` (default ``rms_scale = 0.2``)
    so the per-parameter update RMS matches AdamW (~0.2) and can share the exact same LR schedule.

    Under DDP, every rank receives identical averaged gradients, so deterministic Newton-Schulz
    steps remain bit-synchronized across ranks without extra collective overhead.
    """

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        *,
        lr: float = 5e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.05,
        rms_scale: float = 0.2,
        eps: float = 1e-7,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if ns_steps < 1:
            raise ValueError(f"Invalid ns_steps: {ns_steps}")
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            ns_steps=int(ns_steps),
            weight_decay=float(weight_decay),
            rms_scale=float(rms_scale),
            eps=float(eps),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            wd = float(group["weight_decay"])
            rms_scale = float(group["rms_scale"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients")

                orig_shape = p.shape
                if g.ndim != 2:
                    g_2d = g.reshape(g.shape[0], -1)
                else:
                    g_2d = g

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g_2d)
                buf: Tensor = state["momentum_buffer"]
                buf.mul_(beta).add_(g_2d)

                if nesterov:
                    update_in = g_2d.add(buf, alpha=beta)
                else:
                    update_in = buf

                ortho = zeropower_via_newtonschulz5(
                    update_in, steps=ns_steps, eps=eps
                ).to(dtype=p.dtype)

                # Moonlight consistent RMS scaling: matches AdamW's ~0.2 update RMS
                n_out, n_in = int(g_2d.shape[0]), int(g_2d.shape[1])
                scale = rms_scale * math.sqrt(float(max(n_out, n_in)))

                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho.reshape(orig_shape), alpha=-lr * scale)

        return loss


class HybridMuonAdamW:
    """Unified wrapper combining :class:`Muon` (2D ``blocks.*`` weights) and :class:`torch.optim.AdamW`.

    Exposes the standard PyTorch optimizer surface (``param_groups``, ``zero_grad``, ``step``,
    ``state_dict``, ``load_state_dict``) so training loops and LR schedulers treat it identically
    to a single optimizer.
    """

    def __init__(self, muon: Muon | None, adamw: torch.optim.AdamW | None) -> None:
        if muon is None and adamw is None:
            raise ValueError("HybridMuonAdamW requires at least one non-empty sub-optimizer")
        self.muon = muon
        self.adamw = adamw

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        if self.muon is not None:
            groups.extend(self.muon.param_groups)
        if self.adamw is not None:
            groups.extend(self.adamw.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self.muon is not None:
            self.muon.step()
        if self.adamw is not None:
            self.adamw.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": "hybrid_muon_adamw",
            "muon": None if self.muon is None else self.muon.state_dict(),
            "adamw": None if self.adamw is None else self.adamw.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self.muon is not None and state_dict.get("muon") is not None:
            self.muon.load_state_dict(state_dict["muon"])
        if self.adamw is not None and state_dict.get("adamw") is not None:
            self.adamw.load_state_dict(state_dict["adamw"])


def partition_v4_parameters(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Split model parameters into ``(muon_2d_blocks, adamw_decay, adamw_no_decay)``.

    - ``muon_2d_blocks``: all 2D hidden weight matrices inside ``blocks.*`` (spatial/temporal
      QKV/proj and SwiGLU FFN projections).
    - ``adamw_decay``: remaining 2D+ matrices outside ``blocks.*`` that benefit from weight decay
      (e.g., ``act_embed``, ``act_cross.{q,kv,o}``, ``term_head``, ``geom_proj``).
    - ``adamw_no_decay``: all 1D params (RMSNorm scales, biases), embeddings (``code_embed``,
      ``pos_embed``, ``modality_embed``, ``device_embed``), ``chan_id``, and output ``heads``.
    """
    muon_params: list[nn.Parameter] = []
    adamw_decay: list[nn.Parameter] = []
    adamw_no_decay: list[nn.Parameter] = []

    for raw_name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # Strip optional DDP ("module.") or torch.compile ("_orig_mod.") prefixes
        name = raw_name
        for prefix in ("_orig_mod.", "module."):
            while name.startswith(prefix):
                name = name[len(prefix) :]

        is_block_2d = name.startswith("blocks.") and p.ndim == 2 and ("norm" not in name)
        if is_block_2d:
            muon_params.append(p)
        elif (
            p.ndim < 2
            or "norm" in name
            or "embed" in name
            or name.endswith(".bias")
            or "chan_id" in name
            or "tok.heads." in name
        ):
            adamw_no_decay.append(p)
        else:
            adamw_decay.append(p)

    return muon_params, adamw_decay, adamw_no_decay


def build_v4_optimizer(
    model: nn.Module,
    *,
    optimizer_type: str = "muon",
    lr: float = 5e-4,
    weight_decay: float = 0.05,
    adamw_weight_decay: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.95,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    muon_rms_scale: float = 0.2,
    fused: bool | None = None,
) -> torch.optim.Optimizer | HybridMuonAdamW:
    """Build either ``HybridMuonAdamW`` (default) or fused ``AdamW`` for IGNITE v4."""
    opt_kind = str(optimizer_type).strip().lower()
    if opt_kind not in ("muon", "adamw"):
        raise ValueError(f"Unsupported optimizer_type {optimizer_type!r}; expected 'muon' or 'adamw'")

    params_iter: Iterator[nn.Parameter] = model.parameters()
    first_param = next(params_iter, None)
    is_cuda = first_param is not None and first_param.is_cuda
    use_fused = bool(is_cuda) if fused is None else bool(fused and is_cuda)

    muon_2d, adamw_decay, adamw_no_decay = partition_v4_parameters(model)

    if opt_kind == "adamw":
        all_decay = muon_2d + adamw_decay
        groups: list[dict[str, Any]] = []
        if all_decay:
            groups.append({"params": all_decay, "weight_decay": float(adamw_weight_decay)})
        if adamw_no_decay:
            groups.append({"params": adamw_no_decay, "weight_decay": 0.0})
        return torch.optim.AdamW(
            groups,
            lr=float(lr),
            betas=(float(beta1), float(beta2)),
            fused=use_fused,
        )

    muon_opt: Muon | None = None
    if muon_2d:
        muon_opt = Muon(
            [{"params": muon_2d, "weight_decay": float(weight_decay)}],
            lr=float(lr),
            momentum=float(muon_momentum),
            nesterov=True,
            ns_steps=int(muon_ns_steps),
            weight_decay=float(weight_decay),
            rms_scale=float(muon_rms_scale),
        )

    adamw_groups: list[dict[str, Any]] = []
    if adamw_decay:
        adamw_groups.append({"params": adamw_decay, "weight_decay": float(adamw_weight_decay)})
    if adamw_no_decay:
        adamw_groups.append({"params": adamw_no_decay, "weight_decay": 0.0})
    adamw_opt: torch.optim.AdamW | None = None
    if adamw_groups:
        adamw_opt = torch.optim.AdamW(
            adamw_groups,
            lr=float(lr),
            betas=(float(beta1), float(beta2)),
            fused=use_fused,
        )

    return HybridMuonAdamW(muon_opt, adamw_opt)
