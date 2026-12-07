#!/usr/bin/env python3
"""Exp G — Unconfounded Data-Sovereign Cross-Reactor Transfer (DIII-D -> MAST) & Isometry Audit.

Regime II benchmark under strict data sovereignty (checkpoint-only DIII-D trunk
``nc1/IGNITE-v4``, 48-layer ``FactorizedSTBlock``, ``d=1024, H=16``, ~805.85M trunk
params; ZERO DIII-D shot data on disk), with all ``AUDIT-010`` confounds fixed:

1. **7 Strictly Matched Arms (with exact IGNITE init & permuted-weight controls):**
   - ``d3d_frozen_trunk``: Load DIII-D ``nc1/IGNITE-v4`` 48L trunk bit-for-bit, freeze 100%,
     train only lightweight MAST v4 modality adapters (``28.40M``).
   - ``d3d_permuted_frozen_trunk``: Load DIII-D 48L trunk, element-wise permute every 2D+
     weight tensor (preserving exact per-layer norms/distributions while destroying learned
     DIII-D physics), freeze 100%, train identical ``28.40M`` adapters.
   - ``random_frozen_trunk``: Exact IGNITE ``N(0, 0.02)`` + ``1/sqrt(3L)`` depth-scaled
     residual init (matching ``IGNITEv4Model._init_weights``), freeze 100%, train identical
     ``28.40M`` adapters.
   - ``adapters_only``: Zero-trunk baseline (MAST front/back-end + ``input_proj -> out_norm
     -> output_proj`` skip only) measuring pure adapter capacity.
   - ``d3d_full_ft``: Warm-start 48L trunk from DIII-D, unfreeze all with lower ``--trunk_lr``.
   - ``d3d_permuted_ft``: Warm-start 48L trunk from element-wise permuted DIII-D weights
     (exact norm/distribution match to ``d3d_full_ft``), unfreeze all with ``--trunk_lr``.
   - ``scratch_full``: Exact IGNITE ``N(0, 0.02)`` + ``1/sqrt(3L)`` depth-scaled init,
     unfreeze all.
2. **Unconfounded Training & Validation:**
   - Calls ``train_ds.set_epoch(epoch)`` (leveraging ``AUDIT-011`` shared-memory ``_epoch``)
     with ``window_sample="live"`` so every epoch samples fresh windows under ``persistent_workers``.
   - Supports ``--max_epochs`` (epoch-matched budgets), ``--max_steps``, and ``--early_stop_patience``.
   - Permutes ``val_shots`` deterministically across all MAST campaigns (never oldest-64 prefix!),
     evaluates on ``>=256`` random val shots with deterministic per-batch mask RNG (zero eval swing),
     and tracks forecasting ``gen_loss`` as the primary checkpoint (``transfer_best_gen.pt``)
     alongside masked ``val_loss`` (``transfer_best.pt``).
3. **100-Shot Rigor Export (``--mode eval_sphys``):**
   - Evaluates any checkpoint via ``v4_eval_rollout.py`` and optionally exports
     ``--export_rollouts_pt`` in the exact schema expected by ``v3_rigor_eval_suite.py``.
4. **3-Way Shot-Split Isometry Audit (``--mode isometry``):**
   - Strict disjoint shot-level split (50% ``fit_shots`` targeting ``N_fit=4096 = 4*d_model``,
     25% ``select_shots`` for layer selection ONLY, 25% ``eval_shots`` for final reporting ONLY)
     with ``--control_ckpts`` evaluated on the exact same 3-way split!

Strict Guardrails:
- Never modifies core ``ignite/`` modules (imports ``FactorizedSTBlock`` read-only).
- Never touches or fits on TokaMark ``test`` shots.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import random
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from tokamak_foundation_model.ignite.dynamics import FactorizedSTBlock
from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig
from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4, portkey_transfer

DEFAULT_D3D_CKPT = Path(
    "/models/intermediate/d3d_ignite/ignite_dynamics_v4ft_ss75g_l48_v4ft_fdp_step21200.pt"
)
DEFAULT_V4_CACHE_DIR = dynamics_v4.DEFAULT_CACHE_DIR
DEFAULT_V4_RUNS_DIR = dynamics_v4.DEFAULT_RUNS_DIR / "expG_d3d_transfer"

VALID_ARMS: tuple[str, ...] = (
    "d3d_frozen_trunk",
    "d3d_permuted_frozen_trunk",
    "random_frozen_trunk",
    "adapters_only",
    "d3d_full_ft",
    "d3d_permuted_ft",
    "d3d_orth_rot_ft",
    "scratch_full",
)

FROZEN_TRUNK_ARMS: frozenset[str] = frozenset(
    ("d3d_frozen_trunk", "d3d_permuted_frozen_trunk", "random_frozen_trunk")
)
D3D_LOAD_ARMS: frozenset[str] = frozenset(
    (
        "d3d_frozen_trunk",
        "d3d_permuted_frozen_trunk",
        "d3d_full_ft",
        "d3d_permuted_ft",
        "d3d_orth_rot_ft",
    )
)
PERMUTED_TRUNK_ARMS: frozenset[str] = frozenset(
    ("d3d_permuted_frozen_trunk", "d3d_permuted_ft")
)
ORTH_ROT_TRUNK_ARMS: frozenset[str] = frozenset(("d3d_orth_rot_ft",))

SUBSYSTEM_GROUPS_V4: dict[str, tuple[str, ...]] = {
    "core_mhd": (
        "mirnov_omv",
        "mirnov_cc",
        "efit_scalars",
        "efit_shape_psi",
        "eq_profiles",
        "thomson_te",
        "thomson_ne",
        "sxr_upper",
        "sxr_lower",
        "sxr_tangential",
        "sxr_level_stats",
        "cxrs",
    ),
    "edge_divertor": (
        "dalpha",
        "camera_rgb",
        "camera_rgb_stats",
        "bolometer",
    ),
    "core_thermal": (
        "thomson_te",
        "thomson_ne",
        "efit_scalars",
        "eq_profiles",
    ),
    "core_kinetic": ("cxrs",),
    "mhd": (
        "mirnov_omv",
        "mirnov_cc",
        "sxr_upper",
        "sxr_lower",
        "sxr_tangential",
    ),
    "global": tuple(m.name for m in dynamics_v4.CANONICAL_MODALITIES_V4),
}


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=10", "HEAD"],
            cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# DIII-D Checkpoint Inspection & Trunk Extraction
# ---------------------------------------------------------------------------


def extract_d3d_trunk_state_dict(
    ckpt_path: str | Path,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Extract ``blocks.*`` and ``out_norm.*`` from a DIII-D ``nc1/IGNITE-v4`` checkpoint."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"DIII-D checkpoint not found: {p}")
    raw = torch.load(p, map_location="cpu", weights_only=False)
    sd = raw.get("model", raw)
    if not isinstance(sd, Mapping):
        raise ValueError(f"Unexpected DIII-D checkpoint format at {p}")

    trunk_sd: dict[str, Tensor] = {}
    for k, v in sd.items():
        clean_k = k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k
        if clean_k.startswith("backbone.blocks.") or clean_k.startswith("backbone.out_norm."):
            trunk_sd[clean_k[len("backbone.") :]] = v
        elif clean_k.startswith("blocks.") or clean_k.startswith("out_norm."):
            trunk_sd[clean_k] = v

    if not trunk_sd:
        raise ValueError(f"No trunk keys (blocks.*, out_norm.*) found in {p}")

    block_ids = sorted(
        {int(k.split(".")[1]) for k in trunk_sd if k.startswith("blocks.")}
    )
    depth = int(raw.get("cfg_depth", len(block_ids)))
    d_model = int(raw.get("cfg_d_model", trunk_sd["out_norm.weight"].shape[0]))
    n_heads = int(raw.get("cfg_n_heads", 16))
    ffn_w = trunk_sd.get("blocks.0.ffn.net.0.weight")
    ffn_mult = int(ffn_w.shape[0] // d_model) if ffn_w is not None else 4
    meta = {
        "depth": depth,
        "d_model": d_model,
        "n_heads": n_heads,
        "ffn_mult": ffn_mult,
        "step": int(raw.get("step", 0)),
        "source_ckpt": str(p),
        "n_trunk_tensors": len(trunk_sd),
    }
    return trunk_sd, meta


# ---------------------------------------------------------------------------
# History Cache & Modular DIII-D -> MAST Transfer Model
# ---------------------------------------------------------------------------


@dataclass
class TransferHistoryCache:
    """Temporal KV cache for ``D3DToMASTTransferModel`` rollout compatibility."""

    past_k: list[Tensor]
    past_v: list[Tensor]
    length: int
    max_len: int


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen ``nn.Linear`` layer.

    At initialization ``lora_B = 0`` so ``LoRALinear(x) == base(x)`` identically.
    The wrapped ``base`` weight/bias stay permanently frozen (``requires_grad=False``).
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int,
        alpha: float | None = None,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if int(rank) <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(2.0 * self.rank if (alpha is None or float(alpha) <= 0.0) else alpha)
        self.scaling = self.alpha / float(self.rank)
        self.lora_drop: nn.Module = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(
            torch.empty(
                self.rank,
                base.in_features,
                dtype=base.weight.dtype,
                device=base.weight.device,
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                base.out_features,
                self.rank,
                dtype=base.weight.dtype,
                device=base.weight.device,
            )
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        h = self.lora_drop(x)
        lora_out = F.linear(F.linear(h, self.lora_A), self.lora_B)
        return base_out + self.scaling * lora_out


def inject_trunk_lora(
    model: D3DToMASTTransferModel,
    *,
    rank: int,
    alpha: float | None = None,
    dropout: float = 0.05,
) -> int:
    """Wrap every ``nn.Linear`` in ``model.blocks`` with ``LoRALinear`` and freeze base trunk weights."""
    if int(rank) <= 0:
        return 0
    if model.is_adapters_only or len(model.blocks) == 0:
        raise ValueError("Cannot inject trunk LoRA into a model with no trunk blocks")
    eff_alpha = float(2.0 * int(rank) if (alpha is None or float(alpha) <= 0.0) else alpha)
    n_wrapped = 0
    for blk in model.blocks:
        for parent, attr in (
            (blk.spatial, "qkv"),
            (blk.spatial, "proj"),
            (blk.temporal, "qkv"),
            (blk.temporal, "proj"),
        ):
            mod = getattr(parent, attr)
            if isinstance(mod, nn.Linear):
                setattr(
                    parent,
                    attr,
                    LoRALinear(mod, rank=int(rank), alpha=eff_alpha, dropout=float(dropout)),
                )
                n_wrapped += 1
        for idx in range(len(blk.ffn.net)):
            mod = blk.ffn.net[idx]
            if isinstance(mod, nn.Linear):
                blk.ffn.net[idx] = LoRALinear(
                    mod, rank=int(rank), alpha=eff_alpha, dropout=float(dropout)
                )
                n_wrapped += 1
    model.trunk_lora_rank = int(rank)
    model.trunk_lora_alpha = eff_alpha
    model.trunk_lora_dropout = float(dropout)
    # Freeze all base trunk parameters (including norms); enable only LoRA A/B unless trunk is frozen.
    model.set_trunk_trainable(not model.freeze_trunk)
    return n_wrapped


class D3DToMASTTransferModel(nn.Module):
    """Modular Interface-Operator Factorization model: ``MAST_Head ∘ D3D_Trunk ∘ MAST_FrontEnd``.

    Supports all 7 Exp G arms including ``adapters_only`` (zero-trunk baseline),
    ``d3d_permuted_{frozen_trunk,ft}`` (norm/distribution-matched permuted controls),
    and IGNITE ``N(0, 0.02)`` + ``1/sqrt(3L)`` depth-scaled init for random/scratch arms.
    """

    def __init__(
        self,
        cfg: dynamics_v4.IGNITEv4Config,
        *,
        arm: str = "d3d_frozen_trunk",
        ffn_mult: int = 4,
        max_frames: int = 256,
        use_io_proj: bool = True,
        adapter_init: str = "default",
        n_reg_tokens: int = 0,
        platos_key_rank_rot: int = 64,
        platos_key_rank_shear: int = 32,
        portkey_variant: str = "base",
        seed: int = 0,
    ) -> None:
        super().__init__()
        if arm not in VALID_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {VALID_ARMS}")
        if adapter_init not in ("default", "portkey", "scale_matched_random"):
            raise ValueError(f"Unknown adapter_init {adapter_init!r}")
        if portkey_variant not in portkey_transfer.VALID_PORTKEY_VARIANTS:
            raise ValueError(f"Unknown portkey_variant {portkey_variant!r}")
        self.cfg = cfg
        self.arm = str(arm)
        self.ffn_mult = int(ffn_mult)
        self.max_frames = int(max_frames)
        self.freeze_trunk = self.arm in FROZEN_TRUNK_ARMS
        self.is_adapters_only = self.arm == "adapters_only"
        self.use_io_proj = bool(use_io_proj)
        self.adapter_init = str(adapter_init)
        self.portkey_variant = str(portkey_variant)
        self.use_platos_key = bool(self.use_io_proj and self.adapter_init in ("portkey", "scale_matched_random"))
        self.platos_key_rank_rot = int(platos_key_rank_rot)
        self.platos_key_rank_shear = int(platos_key_rank_shear)
        self.n_reg_tokens = max(0, int(n_reg_tokens))
        self.trunk_lora_rank: int = 0
        self.trunk_lora_alpha: float = 0.0
        self.trunk_lora_dropout: float = 0.0

        d = int(cfg.d_model)

        # ---- MAST v4 Front-End & Back-End Adapters ----
        self.tok = dynamics_v4.FrameTokenizerV4(cfg)
        self.frame_embed = nn.Embedding(self.max_frames, d)
        self.act_embed = nn.Linear(cfg.actuator_dim, d)
        self.act_cross = (
            dynamics_v4.ActuatorCrossAttentionV4(cfg)
            if cfg.act_cross_attn
            else None
        )
        if self.n_reg_tokens > 0:
            self.reg_tokens: nn.Parameter | None = nn.Parameter(torch.empty(self.n_reg_tokens, d))
        else:
            self.reg_tokens = None
        self.portkey_stem: nn.Module | None = portkey_transfer.build_portkey_stem(
            self.portkey_variant,
            d_model=d,
            modalities=cfg.modalities,
            n_reg_tokens=self.n_reg_tokens,
            seed=int(seed),
        )
        if self.use_platos_key:
            self.input_proj: nn.Module = portkey_transfer.ConformalPlatosKey(
                d,
                rank_rot=self.platos_key_rank_rot,
                rank_shear=self.platos_key_rank_shear,
            )
            self.output_proj: nn.Module = portkey_transfer.ConformalPlatosKey(
                d,
                rank_rot=self.platos_key_rank_rot,
                rank_shear=self.platos_key_rank_shear,
            )
        elif self.use_io_proj:
            self.input_proj = nn.Linear(d, d, bias=False)
            self.output_proj = nn.Linear(d, d, bias=False)
        else:
            self.input_proj = nn.Identity()
            self.output_proj = nn.Identity()
        self.term_head = (
            dynamics_v4.TerminationHeadV4(
                d,
                n_phases=cfg.n_phases,
                n_hazard_classes=cfg.n_hazard_classes,
                n_ttd_horizons=cfg.n_ttd_horizons,
            )
            if cfg.use_termination_head
            else None
        )

        # ---- DIII-D FactorizedSTBlock Transformer Trunk (empty for adapters_only) ----
        trunk_depth = 0 if self.is_adapters_only else int(cfg.depth)
        trunk_dropout = 0.0 if self.freeze_trunk else float(cfg.dropout)
        d3d_block_cfg = DynamicsConfig(
            d_model=d,
            depth=max(1, trunk_depth),
            n_heads=int(cfg.n_heads),
            ffn_mult=self.ffn_mult,
            dropout=trunk_dropout,
        )
        self.blocks = nn.ModuleList(
            [FactorizedSTBlock(d3d_block_cfg) for _ in range(trunk_depth)]
        )
        self.out_norm = nn.LayerNorm(d)

        self._init_adapter_weights()
        self._init_ignite_trunk_weights()
        if self.freeze_trunk:
            self.set_trunk_trainable(False)

    @torch.no_grad()
    def orthogonalize_trunk_weights(self, seed: int = 0) -> None:
        """Spectrum-preserving orthogonal control (Claude R2 Addendum rules 1-5).

        - Independent Haar-random orthogonal ``U in O(m)``, ``V in O(n)`` (QR with
          positive-diagonal ``R`` sign correction) for EVERY 2D trunk matrix.
        - Splits fused ``qkv`` projections (3 chunks of ``d_model``) BEFORE rotating
          so Q, K, V each preserve their own exact singular-value spectrum.
        - Randomly permutes all 1D trunk biases and LayerNorm/RMSNorm scales so exact
          1D statistics/scale are preserved while destroying DIII-D channel alignment.
        """
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 19381)

        def _haar_orth(n: int) -> Tensor:
            z = torch.randn((n, n), generator=gen, dtype=torch.float32)
            q, r = torch.linalg.qr(z)
            diag = torch.diagonal(r)
            sign = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
            return q * sign.unsqueeze(0)

        def _rot2d(mat: Tensor) -> Tensor:
            m, n = int(mat.shape[0]), int(mat.shape[1])
            u = _haar_orth(m)
            v = _haar_orth(n)
            return u @ mat.float().cpu() @ v.transpose(0, 1)

        for module in (self.blocks, self.out_norm):
            for name, p in module.named_parameters():
                if p.ndim == 2:
                    if name.endswith(".qkv.weight") and int(p.shape[0]) == 3 * int(p.shape[1]):
                        chunks = p.data.detach().chunk(3, dim=0)
                        rot_chunks = [_rot2d(ch) for ch in chunks]
                        w_rot = torch.cat(rot_chunks, dim=0).to(device=p.device, dtype=p.dtype)
                    else:
                        w_rot = _rot2d(p.data.detach()).to(device=p.device, dtype=p.dtype)
                    p.data.copy_(w_rot)
                elif p.ndim == 1:
                    perm = torch.randperm(p.numel(), generator=gen).to(p.device)
                    p.data.copy_(p.data[perm])
        if self.freeze_trunk:
            self.set_trunk_trainable(False)

    def _init_adapter_weights(self) -> None:
        std = 0.02
        for mod in (self.tok, self.frame_embed, self.act_embed, self.act_cross, self.term_head):
            if mod is None:
                continue
            for m in mod.modules():
                if isinstance(m, nn.Embedding):
                    nn.init.normal_(m.weight, mean=0.0, std=std)
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=std)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        if self.act_cross is not None:
            nn.init.zeros_(self.act_cross.o.weight)
            nn.init.normal_(self.act_cross.chan_id, mean=0.0, std=std)
        if isinstance(self.input_proj, nn.Linear):
            nn.init.eye_(self.input_proj.weight)
        elif isinstance(self.input_proj, portkey_transfer.ConformalPlatosKey):
            self.input_proj.reset_parameters()
        if isinstance(self.output_proj, nn.Linear):
            nn.init.eye_(self.output_proj.weight)
        elif isinstance(self.output_proj, portkey_transfer.ConformalPlatosKey):
            self.output_proj.reset_parameters()
        if self.reg_tokens is not None:
            nn.init.normal_(self.reg_tokens, mean=0.0, std=std)

    def _init_ignite_trunk_weights(self) -> None:
        """Exact IGNITE N(0, 0.02) + 1/sqrt(3*depth) residual-scaled init (fixes AUDIT-010)."""
        std = 0.02
        depth = max(1, len(self.blocks))
        resid_std = std / math.sqrt(3.0 * depth)
        for blk in self.blocks:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=std)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
            # 3 residual output projections per block
            nn.init.normal_(blk.spatial.proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.temporal.proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.ffn.net[3].weight, mean=0.0, std=resid_std)
        nn.init.ones_(self.out_norm.weight)
        nn.init.zeros_(self.out_norm.bias)

    @torch.no_grad()
    def permute_trunk_weights(self, seed: int = 0) -> None:
        """Deterministically permute elements within each 2D+ trunk weight tensor.

        Preserves exact per-layer Frobenius norm, mean, std, and value histogram of
        ``nc1/IGNITE-v4`` while destroying all learned cross-channel/attention physics.
        """
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 9187)
        for name, p in self.blocks.named_parameters():
            if p.ndim >= 2:
                flat = p.data.reshape(-1)
                perm = torch.randperm(flat.numel(), generator=gen).to(flat.device)
                p.data.copy_(flat[perm].reshape_as(p.data))
        if self.freeze_trunk:
            self.set_trunk_trainable(False)

    @torch.no_grad()
    def orthogonalize_trunk_weights(self, seed: int = 0) -> None:
        """Spectrum-preserving orthogonal control (Claude R2 Addendum rules 1-5).

        - Independent Haar-random orthogonal ``U in O(m)``, ``V in O(n)`` (QR with
          positive-diagonal ``R`` sign correction) for EVERY 2D trunk matrix.
        - Splits fused ``qkv`` projections (3 chunks of ``d_model``) BEFORE rotating
          so Q, K, V each preserve their own exact singular-value spectrum.
        - Randomly permutes all 1D trunk biases and LayerNorm/RMSNorm scales so exact
          1D statistics/scale are preserved while destroying DIII-D channel alignment.
        """
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 19381)

        def _haar_orth(n: int) -> Tensor:
            z = torch.randn((n, n), generator=gen, dtype=torch.float32)
            q, r = torch.linalg.qr(z)
            diag = torch.diagonal(r)
            sign = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
            return q * sign.unsqueeze(0)

        def _rot2d(mat: Tensor) -> Tensor:
            m, n = int(mat.shape[0]), int(mat.shape[1])
            u = _haar_orth(m)
            v = _haar_orth(n)
            return u @ mat.float().cpu() @ v.transpose(0, 1)

        for module in (self.blocks, self.out_norm):
            for name, p in module.named_parameters():
                if p.ndim == 2:
                    if name.endswith(".qkv.weight") and int(p.shape[0]) == 3 * int(p.shape[1]):
                        chunks = p.data.detach().chunk(3, dim=0)
                        rot_chunks = [_rot2d(ch) for ch in chunks]
                        w_rot = torch.cat(rot_chunks, dim=0).to(device=p.device, dtype=p.dtype)
                    else:
                        w_rot = _rot2d(p.data.detach()).to(device=p.device, dtype=p.dtype)
                    p.data.copy_(w_rot)
                elif p.ndim == 1:
                    perm = torch.randperm(p.numel(), generator=gen).to(p.device)
                    p.data.copy_(p.data[perm])
        if self.freeze_trunk:
            self.set_trunk_trainable(False)

    def set_trunk_trainable(self, trainable: bool) -> None:
        self.freeze_trunk = not bool(trainable)
        if self.trunk_lora_rank > 0:
            # Base trunk weights & norms stay permanently frozen; only LoRA A/B toggle.
            for p in self.blocks.parameters():
                p.requires_grad_(False)
            if not self.is_adapters_only:
                for p in self.out_norm.parameters():
                    p.requires_grad_(False)
            if trainable:
                for m in self.blocks.modules():
                    if isinstance(m, LoRALinear):
                        m.lora_A.requires_grad_(True)
                        m.lora_B.requires_grad_(True)
                self.blocks.train()
                if not self.is_adapters_only:
                    self.out_norm.eval()
            else:
                self.blocks.eval()
                if not self.is_adapters_only:
                    self.out_norm.eval()
            return

        for p in self.blocks.parameters():
            p.requires_grad_(bool(trainable))
        if not self.is_adapters_only:
            for p in self.out_norm.parameters():
                p.requires_grad_(bool(trainable))
        if not trainable:
            self.blocks.eval()
            if not self.is_adapters_only:
                self.out_norm.eval()
        else:
            self.blocks.train()
            if not self.is_adapters_only:
                self.out_norm.train()

    def train(self, mode: bool = True) -> D3DToMASTTransferModel:
        super().train(mode)
        if self.freeze_trunk:
            self.blocks.eval()
            if not self.is_adapters_only:
                self.out_norm.eval()
        return self

    def load_d3d_trunk(self, ckpt_path: str | Path) -> dict[str, Any]:
        """Load DIII-D ``blocks.*`` + ``out_norm.*`` bit-for-bit into this model."""
        if self.is_adapters_only:
            raise ValueError("adapters_only arm has no trunk to load")
        trunk_sd, meta = extract_d3d_trunk_state_dict(ckpt_path)
        if meta["depth"] != len(self.blocks) or meta["d_model"] != self.cfg.d_model:
            raise ValueError(
                f"DIII-D trunk mismatch: ckpt has depth={meta['depth']}, d_model={meta['d_model']}, "
                f"but model has depth={len(self.blocks)}, d_model={self.cfg.d_model}"
            )
        blk_sd = {
            k[len("blocks.") :]: v
            for k, v in trunk_sd.items()
            if k.startswith("blocks.")
        }
        norm_sd = {
            k[len("out_norm.") :]: v
            for k, v in trunk_sd.items()
            if k.startswith("out_norm.")
        }
        self.blocks.load_state_dict(blk_sd, strict=True)
        self.out_norm.load_state_dict(norm_sd, strict=True)
        if self.freeze_trunk:
            self.set_trunk_trainable(False)
        return meta

    def trunk_parameters(self) -> list[nn.Parameter]:
        if self.is_adapters_only:
            return []
        return list(self.blocks.parameters()) + list(self.out_norm.parameters())

    def adapter_parameters(self) -> list[nn.Parameter]:
        trunk_ids = {id(p) for p in self.trunk_parameters()}
        return [p for p in self.parameters() if id(p) not in trunk_ids]

    def parameter_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        trunk_total = sum(p.numel() for p in self.trunk_parameters())
        trunk_trainable = sum(
            p.numel() for p in self.trunk_parameters() if p.requires_grad
        )
        adapter_total = sum(p.numel() for p in self.adapter_parameters())
        adapter_trainable = sum(
            p.numel() for p in self.adapter_parameters() if p.requires_grad
        )
        return {
            "total": int(total),
            "trainable": int(trainable),
            "trunk_total": int(trunk_total),
            "trunk_trainable": int(trunk_trainable),
            "adapter_total": int(adapter_total),
            "adapter_trainable": int(adapter_trainable),
        }

    def _strip_reg(self, h: Tensor) -> Tensor:
        if self.n_reg_tokens > 0:
            return h[:, :, self.n_reg_tokens :, :]
        return h

    def _embed_inputs(
        self,
        codes: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        frame_offset: int = 0,
    ) -> Tensor:
        x = self.tok.embed_codes(codes, soft_hi_weight=soft_hi_weight)
        b, f_len, _n, _d = x.shape
        device = x.device
        if self.reg_tokens is not None:
            reg = self.reg_tokens.to(device=device, dtype=x.dtype).view(
                1, 1, self.n_reg_tokens, -1
            ).expand(b, f_len, -1, -1)
            x = torch.cat([reg, x], dim=2)
        pos = torch.arange(frame_offset, frame_offset + f_len, device=device).clamp_max(
            self.max_frames - 1
        )
        x = x + self.frame_embed(pos).view(1, f_len, 1, -1)

        act = actuators.to(device=device, dtype=x.dtype)
        if act_null is not None:
            null_mask = act_null.to(device=device, dtype=torch.bool).view(b, 1, 1)
            act = torch.where(null_mask, torch.zeros_like(act), act)
        x = x + self.act_embed(act).unsqueeze(2)
        if self.act_cross is not None:
            x = x + self.act_cross(x, act)
        if self.portkey_stem is not None:
            x = self.portkey_stem(x)
        x = self.input_proj(x)
        return x

    def encode(
        self,
        codes: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        device_id: int | str | Tensor | None = None,
        tau_char_s: float | Tensor | None = None,
        return_layer_indices: Sequence[int] | None = None,
    ) -> Tensor | tuple[Tensor, dict[int, Tensor]]:
        del device_id, tau_char_s
        x = self._embed_inputs(
            codes,
            actuators,
            act_null=act_null,
            soft_hi_weight=soft_hi_weight,
            frame_offset=0,
        )
        want_layers = (
            set(int(i) for i in return_layer_indices)
            if return_layer_indices is not None
            else None
        )
        saved: dict[int, Tensor] = {}
        use_ckpt = (
            self.training
            and self.cfg.grad_ckpt_mode != "none"
            and x.requires_grad
            and len(self.blocks) > 0
        )
        for idx, blk in enumerate(self.blocks):
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
            if want_layers is not None and idx in want_layers:
                saved[idx] = self._strip_reg(x)
        x = self.out_norm(x)
        h_out = self._strip_reg(self.output_proj(x))
        if want_layers is not None:
            if not self.blocks and 0 in want_layers:
                saved[0] = self._strip_reg(x)
            return h_out, saved
        return h_out

    def predict_termination(self, h: Tensor) -> dict[str, Tensor] | None:
        if self.term_head is None:
            return None
        return self.term_head(self.tok._strip_prefix(h))

    # ---- KV-Cached Autoregressive Rollout Interface (v4_eval_rollout.py compatible) ----

    @torch.no_grad()
    def start_history_cache(
        self,
        seed_codes: Mapping[str, Tensor],
        seed_actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        device_id: int | str | Tensor | None = None,
        tau_char_s: float | Tensor | None = None,
        max_len: int | None = None,
    ) -> TransferHistoryCache:
        del device_id, tau_char_s
        x = self._embed_inputs(
            seed_codes,
            seed_actuators,
            act_null=act_null,
            soft_hi_weight=soft_hi_weight,
            frame_offset=0,
        )
        f_len = int(x.shape[1])
        past_k: list[Tensor] = []
        past_v: list[Tensor] = []
        for blk in self.blocks:
            x, k, v = blk.forward_keep_temporal_kv(x)
            past_k.append(k)
            past_v.append(v)
        return TransferHistoryCache(
            past_k=past_k,
            past_v=past_v,
            length=f_len,
            max_len=int(max_len if max_len is not None else self.max_frames),
        )

    @torch.no_grad()
    def next_frame_logits(
        self,
        cache: TransferHistoryCache,
        frame_codes: Mapping[str, Tensor],
        frame_actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        frame_soft_hi_weight: Mapping[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        x = self._embed_inputs(
            frame_codes,
            frame_actuators,
            act_null=act_null,
            soft_hi_weight=frame_soft_hi_weight,
            frame_offset=cache.length,
        )
        for idx, blk in enumerate(self.blocks):
            x, _k, _v = blk.forward_next_frame(x, cache.past_k[idx], cache.past_v[idx])
        h = self._strip_reg(self.output_proj(self.out_norm(x)))
        return self.tok.logits(h)

    @torch.no_grad()
    def extend_history_cache(
        self,
        cache: TransferHistoryCache,
        frame_codes: Mapping[str, Tensor],
        frame_actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        frame_soft_hi_weight: Mapping[str, Tensor] | None = None,
    ) -> dict[str, Tensor] | None:
        x = self._embed_inputs(
            frame_codes,
            frame_actuators,
            act_null=act_null,
            soft_hi_weight=frame_soft_hi_weight,
            frame_offset=cache.length,
        )
        for idx, blk in enumerate(self.blocks):
            x, k, v = blk.forward_next_frame(x, cache.past_k[idx], cache.past_v[idx])
            cache.past_k[idx] = torch.cat([cache.past_k[idx], k], dim=-2)
            cache.past_v[idx] = torch.cat([cache.past_v[idx], v], dim=-2)
        cache.length += int(x.shape[1])
        h = self._strip_reg(self.output_proj(self.out_norm(x)))
        return self.predict_termination(h)

    # ---- Training Loss (100% Parity with IGNITEv4Model.training_loss) ----

    @torch.no_grad()
    def _scheduled_sample_context(
        self,
        codes: Mapping[str, Tensor],
        soft_hi_weight: Mapping[str, Tensor] | None,
        actuators: Tensor,
        ss_frac: float,
        generator: torch.Generator | None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Replace a fraction ``ss_frac`` of frames in context with model's own samples."""
        out_c = {m.name: codes[m.name].long() for m in self.cfg.modalities}
        out_w = {k: v for k, v in soft_hi_weight.items()} if soft_hi_weight is not None else {}
        if ss_frac <= 0.0:
            return out_c, out_w
        ref = out_c[self.cfg.modalities[0].name]
        b, n_frames = int(ref.shape[0]), int(ref.shape[1])
        replaced = torch.rand((b, n_frames), generator=generator, device=ref.device) < float(ss_frac)

        with torch.autocast(
            device_type=ref.device.type,
            dtype=torch.bfloat16,
            enabled=torch.is_autocast_enabled(),
            cache_enabled=False,
        ):
            hidden = self.encode(out_c, actuators, soft_hi_weight=out_w)
            h_diag = self.tok._strip_prefix(hidden)

        new_c: dict[str, Tensor] = {}
        new_w: dict[str, Tensor] = dict(out_w)
        rep_mask = replaced.unsqueeze(-1)
        for (s, e), m in zip(self.cfg.modality_token_slices(), self.cfg.modalities):
            head_mod = self.tok.heads[m.name]
            h_mod = h_diag[:, :, s:e, :]
            if isinstance(head_mod, dynamics_v4.FactorizedFSQHead):
                sampled = head_mod.sample(h_mod, generator=generator)
            else:
                lg = head_mod(h_mod).float()
                if m.missing_code is not None and m.missing_code < lg.shape[-1]:
                    lg = lg.clone()
                    lg[..., m.missing_code] = float("-inf")
                probs = lg.softmax(dim=-1)
                sampled = torch.multinomial(
                    probs.reshape(-1, lg.shape[-1]), 1, generator=generator
                ).reshape(b, n_frames, m.n_tok)
            new_c[m.name] = torch.where(rep_mask, sampled.to(out_c[m.name].dtype), out_c[m.name])
            if m.ordered_soft and m.name in new_w:
                new_w[m.name] = torch.where(rep_mask, torch.zeros_like(new_w[m.name]), new_w[m.name])
        return new_c, new_w

    def training_loss(
        self,
        codes: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        present: Tensor | None = None,
        live: Tensor | None = None,
        mod_weights: Mapping[str, float] | None = None,
        mask_cfg: dynamics_v4.V4MaskConfig | None = None,
        premasked: dynamics_v4.V4MaskedBatch | Mapping[str, Any] | None = None,
        generator: torch.Generator | None = None,
        ratio_override: float | None = None,
        history_frames_override: int | None = None,
        phase_id: Tensor | None = None,
        hazard_target: Tensor | None = None,
        hazard_mask: Tensor | None = None,
        ttd_targets: Tensor | None = None,
        term_loss_weight: float = 0.1,
        z_loss_weight: float | None = None,
        ss_frac: float = 0.0,
        metrics_out: dict[str, Tensor] | None = None,
    ) -> Tensor:
        mcfg = mask_cfg or dynamics_v4.V4MaskConfig()
        z_w = self.cfg.z_loss_weight if z_loss_weight is None else float(z_loss_weight)

        if premasked is not None:
            if isinstance(premasked, dynamics_v4.V4MaskedBatch):
                m_codes = premasked.masked_codes
                m_soft = premasked.masked_soft_hi_weight
                t_mask = premasked.target_mask
                m_acts = premasked.actuators
                act_null = premasked.act_null
            else:
                m_codes = premasked["masked_codes"]
                m_soft = premasked["masked_soft_hi_weight"]
                t_mask = premasked["target_mask"]
                m_acts = premasked["actuators"]
                act_null = premasked["act_null"]
        else:
            mb = dynamics_v4.sample_v4_training_masks(
                codes,
                actuators,
                self.cfg,
                soft_hi_weight=soft_hi_weight,
                mask_cfg=mcfg,
                generator=generator,
                ratio_override=ratio_override,
                history_frames_override=history_frames_override,
            )
            m_codes = mb.masked_codes
            m_soft = mb.masked_soft_hi_weight
            t_mask = mb.target_mask
            m_acts = mb.actuators
            act_null = mb.act_null

        if float(ss_frac) > 0.0 and self.training:
            ss_c, ss_w = self._scheduled_sample_context(
                codes, soft_hi_weight, m_acts, float(ss_frac), generator
            )
            m_codes = {
                m.name: torch.where(t_mask[m.name], m_codes[m.name], ss_c[m.name])
                for m in self.cfg.modalities
            }
            if m_soft is not None:
                m_soft = {
                    k: torch.where(t_mask[k], v, ss_w[k]) if k in ss_w else v
                    for k, v in m_soft.items()
                }

        hidden = self.encode(
            m_codes,
            m_acts,
            act_null=act_null,
            soft_hi_weight=m_soft,
        )
        assert isinstance(hidden, Tensor)
        h_diag = self.tok._strip_prefix(hidden)

        ref = codes[self.cfg.modalities[0].name]
        total = ref.new_zeros((), dtype=torch.float32)
        total_weight = ref.new_zeros((), dtype=torch.float32)
        z_loss_acc = ref.new_zeros((), dtype=torch.float32)
        z_loss_cnt = ref.new_zeros((), dtype=torch.float32)

        slices = self.cfg.modality_token_slices()
        for idx, ((s, e), m) in enumerate(zip(slices, self.cfg.modalities)):
            mm = t_mask[m.name]
            h_mod = h_diag[:, :, s:e, :]
            head_mod = self.tok.heads[m.name]
            target_lo = codes[m.name].long()

            w_tok = mm.float()
            if present is not None:
                w_tok = w_tok * present[:, idx].view(-1, 1, 1).float()
            if live is not None:
                w_tok = w_tok * live.unsqueeze(-1).float()

            ls_m = mcfg.smoothing_for(m.name)
            if isinstance(head_mod, dynamics_v4.FactorizedFSQHead):
                per_tok_loss, valid_bin, lse = head_mod.nll_with_lse(
                    h_mod,
                    target_lo,
                    missing_code=m.missing_code,
                    label_smoothing=ls_m,
                )
                touch_zero = 0.0 * sum(p.sum() for p in head_mod.parameters())
            elif m.ordered_soft:
                logits = head_mod(h_mod)
                t_w_hi = (
                    soft_hi_weight[m.name]
                    if (soft_hi_weight is not None and m.name in soft_hi_weight)
                    else torch.zeros_like(w_tok)
                )
                per_tok_loss, valid_bin, lse = dynamics_v4.soft_two_bin_cross_entropy(
                    logits,
                    target_lo,
                    t_w_hi,
                    missing_code=(
                        m.missing_code
                        if m.missing_code is not None
                        else dynamics_v4.ORDERED_MISSING_CODE
                    ),
                    label_smoothing=ls_m,
                    return_lse=True,
                )
                touch_zero = 0.0 * logits.sum()
            else:
                logits = head_mod(h_mod)
                per_tok_loss, valid_bin, lse = dynamics_v4.discrete_cross_entropy_with_lse(
                    logits,
                    target_lo,
                    missing_code=m.missing_code,
                    label_smoothing=ls_m,
                )
                touch_zero = 0.0 * logits.sum()

            w_tok = w_tok * valid_bin.float()
            w_sum = w_tok.sum()
            has_valid = (w_sum > 0.0).float()
            term = (per_tok_loss * w_tok).sum() / w_sum.clamp_min(1.0)
            weight = 1.0 if mod_weights is None else float(mod_weights.get(m.name, 1.0))

            total = total + weight * has_valid * term + touch_zero
            total_weight = total_weight + weight * has_valid
            z_loss_acc = z_loss_acc + ((lse * lse) * w_tok).sum()
            z_loss_cnt = z_loss_cnt + w_sum

        ce_loss = total / total_weight.clamp_min(1e-6)
        z_loss = z_loss_acc / z_loss_cnt.clamp_min(1.0)
        loss = ce_loss + z_w * z_loss

        term_loss = ref.new_zeros((), dtype=torch.float32)
        if (
            self.term_head is not None
            and term_loss_weight > 0.0
            and phase_id is not None
            and hazard_target is not None
            and hazard_mask is not None
            and ttd_targets is not None
        ):
            term_out = self.term_head(h_diag)
            term_loss = self.term_head.compute_loss(
                term_out,
                phase_id=phase_id,
                hazard_target=hazard_target,
                hazard_mask=hazard_mask,
                ttd_targets=ttd_targets,
                live=live,
            )
            loss = loss + float(term_loss_weight) * term_loss
        elif self.term_head is not None:
            t_out = self.term_head(h_diag[:, :1])
            loss = loss + 0.0 * sum(v.sum() for v in t_out.values())

        if metrics_out is not None:
            metrics_out["ce_loss"] = ce_loss.detach()
            metrics_out["z_loss"] = z_loss.detach()
            metrics_out["term_loss"] = term_loss.detach()
            metrics_out["total_loss"] = loss.detach()
        return loss


def build_transfer_model(
    cfg: dynamics_v4.IGNITEv4Config,
    *,
    arm: str,
    d3d_ckpt: str | Path | None = None,
    ffn_mult: int = 4,
    max_frames: int = 256,
    use_io_proj: bool = True,
    seed: int = 42,
    trunk_lora_rank: int = 0,
    trunk_lora_alpha: float = 0.0,
    trunk_lora_dropout: float = 0.05,
    adapter_init: str = "default",
    n_reg_tokens: int = -1,
    platos_key_rank_rot: int = 64,
    platos_key_rank_shear: int = 32,
    portkey_variant: str = "base",
    frame_embed_init: str = "default",
) -> tuple[D3DToMASTTransferModel, dict[str, Any]]:
    """Construct a ``D3DToMASTTransferModel`` for any of the 7 Exp G arms (+ optional PortKey/LoRA)."""
    if arm not in VALID_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {VALID_ARMS}")
    eff_n_reg = (
        (4 if adapter_init in ("portkey", "scale_matched_random") else 0)
        if int(n_reg_tokens) < 0
        else int(n_reg_tokens)
    )
    torch.manual_seed(int(seed))
    model = D3DToMASTTransferModel(
        cfg,
        arm=arm,
        ffn_mult=ffn_mult,
        max_frames=max_frames,
        use_io_proj=use_io_proj,
        adapter_init=adapter_init,
        n_reg_tokens=eff_n_reg,
        platos_key_rank_rot=platos_key_rank_rot,
        platos_key_rank_shear=platos_key_rank_shear,
        portkey_variant=portkey_variant,
        seed=int(seed),
    )
    meta: dict[str, Any] = {
        "arm": arm,
        "loaded_d3d_trunk": False,
        "permuted_trunk": False,
        "ignite_init": True,
        "seed": int(seed),
        "trunk_lora_rank": int(trunk_lora_rank),
        "trunk_lora_alpha": float(trunk_lora_alpha),
        "trunk_lora_dropout": float(trunk_lora_dropout),
        "adapter_init": str(adapter_init),
        "portkey_variant": str(portkey_variant),
        "n_reg_tokens": int(eff_n_reg),
        "use_platos_key": bool(model.use_platos_key),
        "platos_key_rank_rot": int(platos_key_rank_rot),
        "platos_key_rank_shear": int(platos_key_rank_shear),
    }
    if arm in D3D_LOAD_ARMS:
        if d3d_ckpt is None:
            raise ValueError(f"arm={arm!r} requires d3d_ckpt to be provided")
        d3d_meta = model.load_d3d_trunk(d3d_ckpt)
        meta["loaded_d3d_trunk"] = True
        meta["d3d_meta"] = d3d_meta
        if arm in PERMUTED_TRUNK_ARMS:
            model.permute_trunk_weights(seed=int(seed))
            meta["permuted_trunk"] = True
        elif arm in ORTH_ROT_TRUNK_ARMS:
            model.orthogonalize_trunk_weights(seed=int(seed))
            meta["orth_rot_trunk"] = True
    if adapter_init == "portkey":
        if d3d_ckpt is None:
            raise ValueError("adapter_init='portkey' requires d3d_ckpt to be provided")
        meta["portkey_meta"] = portkey_transfer.apply_portkey_init(
            model, d3d_ckpt, seed=int(seed)
        )
        if isinstance(model.portkey_stem, portkey_transfer.RelativeRepStem):
            model.portkey_stem.set_anchors_from_d3d(d3d_ckpt)
    elif adapter_init == "scale_matched_random":
        meta["portkey_meta"] = portkey_transfer.apply_scale_matched_random_init(
            model, seed=int(seed)
        )
    if str(frame_embed_init) == "fourier_orth":
        meta["frame_embed_meta"] = portkey_transfer.apply_fourier_orth_frame_embed(
            model,
            d3d_ckpt_path=(d3d_ckpt if d3d_ckpt is not None else DEFAULT_D3D_CKPT),
            seed=int(seed),
        )
    meta["frame_embed_init"] = str(frame_embed_init)
    if int(trunk_lora_rank) > 0:
        torch.manual_seed(int(seed) + 4129)
        n_wrapped = inject_trunk_lora(
            model,
            rank=int(trunk_lora_rank),
            alpha=(None if float(trunk_lora_alpha) <= 0.0 else float(trunk_lora_alpha)),
            dropout=float(trunk_lora_dropout),
        )
        meta["trunk_lora_alpha"] = float(model.trunk_lora_alpha)
        meta["trunk_lora_wrapped_linears"] = int(n_wrapped)
    meta["param_counts"] = model.parameter_counts()
    return model, meta


def load_transfer_checkpoint(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dropout: float = 0.0,
    grad_ckpt_mode: str = "none",
) -> tuple[D3DToMASTTransferModel, dict[str, Any]]:
    """Load a saved ``transfer_*.pt`` checkpoint (including optional trunk LoRA)."""
    doc = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dynamics_v4.IGNITEv4Config.from_dict(doc["cfg"])
    cfg = dataclasses.replace(cfg, dropout=float(dropout), grad_ckpt_mode=str(grad_ckpt_mode))
    model = D3DToMASTTransferModel(
        cfg,
        arm=str(doc["arm"]),
        ffn_mult=int(doc.get("ffn_mult", 4)),
        max_frames=int(doc.get("max_frames", 256)),
        use_io_proj=bool(doc.get("use_io_proj", True)),
        adapter_init=str(doc.get("adapter_init", "default")),
        n_reg_tokens=int(doc.get("n_reg_tokens", 0)),
        platos_key_rank_rot=int(doc.get("platos_key_rank_rot", 64)),
        platos_key_rank_shear=int(doc.get("platos_key_rank_shear", 32)),
        portkey_variant=str(doc.get("portkey_variant", "base")),
    )
    lora_rank = int(doc.get("trunk_lora_rank", 0))
    if lora_rank > 0:
        lora_alpha = float(doc.get("trunk_lora_alpha", 0.0))
        inject_trunk_lora(
            model,
            rank=lora_rank,
            alpha=(None if lora_alpha <= 0.0 else lora_alpha),
            dropout=0.0,
        )
    sd = doc["model"]
    clean_sd = {
        (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
        for k, v in sd.items()
    }
    model.load_state_dict(clean_sd, strict=True)
    model.to(torch.device(device))
    model.eval()
    return model, doc


# ---------------------------------------------------------------------------
# Partial Platonic Isometry Gap Math (3-Way Shot-Split, Zero Eval Leakage)
# ---------------------------------------------------------------------------


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Exact centered Linear CKA (Kornblith et al., ICML 2019) in ``[0, 1]``."""
    Xf = np.asarray(X, dtype=np.float64)
    Yf = np.asarray(Y, dtype=np.float64)
    if Xf.ndim != 2 or Yf.ndim != 2 or Xf.shape[0] != Yf.shape[0]:
        raise ValueError(f"Expected 2D arrays with matching N, got {Xf.shape} and {Yf.shape}")
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    Yc = Yf - Yf.mean(axis=0, keepdims=True)
    cross = Xc.T @ Yc
    num = float(np.sum(cross * cross))
    xx = Xc.T @ Xc
    yy = Yc.T @ Yc
    denom = math.sqrt(max(float(np.sum(xx * xx)) * float(np.sum(yy * yy)), 1e-30))
    return float(np.clip(num / denom, 0.0, 1.0))


def fit_orthogonal_procrustes(
    X_fit: np.ndarray, Y_fit: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit conformal orthogonal Procrustes ``(mu_x, mu_y, R*, s*)`` on ``(X_fit, Y_fit)``."""
    Xf = np.asarray(X_fit, dtype=np.float64)
    Yf = np.asarray(Y_fit, dtype=np.float64)
    mu_x = Xf.mean(axis=0, keepdims=True)
    mu_y = Yf.mean(axis=0, keepdims=True)
    Xc = Xf - mu_x
    Yc = Yf - mu_y
    U, S, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R = U @ Vt
    x_norm_sq = float(np.sum(Xc * Xc))
    scale_s = float(np.sum(S) / max(x_norm_sq, 1e-12))
    return mu_x, mu_y, R, scale_s


def fit_ridge_affine(
    X_fit: np.ndarray, Y_fit: np.ndarray, *, alpha: float = 10.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit closed-form Ridge regression ``(mu_x, mu_y, W)`` on ``(X_fit, Y_fit)``."""
    Xf = np.asarray(X_fit, dtype=np.float64)
    Yf = np.asarray(Y_fit, dtype=np.float64)
    mu_x = Xf.mean(axis=0, keepdims=True)
    mu_y = Yf.mean(axis=0, keepdims=True)
    Xc = Xf - mu_x
    Yc = Yf - mu_y
    n_fit, d_x = Xc.shape
    if n_fit >= d_x:
        gram = Xc.T @ Xc + float(alpha) * np.eye(d_x, dtype=np.float64)
        W = np.linalg.solve(gram, Xc.T @ Yc)
    else:
        gram = Xc @ Xc.T + float(alpha) * np.eye(n_fit, dtype=np.float64)
        W = Xc.T @ np.linalg.solve(gram, Yc)
    return mu_x, mu_y, W


def _eval_regression_metrics(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    *,
    extra: dict[str, float] | None = None,
) -> dict[str, float]:
    resid = Y_true - Y_pred
    ss_res = float(np.sum(resid * resid))
    Y_cent = Y_true - Y_true.mean(axis=0, keepdims=True)
    ss_tot = float(np.sum(Y_cent * Y_cent))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    mse = ss_res / max(Y_true.size, 1)

    p_c = Y_pred - Y_true.mean(axis=0, keepdims=True)
    t_norm = np.linalg.norm(Y_cent, axis=1).clip(1e-12)
    p_norm = np.linalg.norm(p_c, axis=1).clip(1e-12)
    cos_sim = float(np.mean(np.sum(Y_cent * p_c, axis=1) / (t_norm * p_norm)))

    out = {"r2": float(r2), "mse": float(mse), "cos_sim": cos_sim}
    if extra:
        out.update(extra)
    return out


def orthogonal_procrustes_eval(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    X_eval: np.ndarray,
    Y_eval: np.ndarray,
) -> dict[str, float]:
    mu_x, mu_y, R, scale_s = fit_orthogonal_procrustes(X_fit, Y_fit)
    Xe = np.asarray(X_eval, dtype=np.float64)
    Ye = np.asarray(Y_eval, dtype=np.float64)
    Y_pred = mu_y + scale_s * ((Xe - mu_x) @ R)
    return _eval_regression_metrics(Ye, Y_pred, extra={"scale_s": scale_s})


def ridge_affine_eval(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    X_eval: np.ndarray,
    Y_eval: np.ndarray,
    *,
    alpha: float = 10.0,
) -> dict[str, float]:
    mu_x, mu_y, W = fit_ridge_affine(X_fit, Y_fit, alpha=alpha)
    Xe = np.asarray(X_eval, dtype=np.float64)
    Ye = np.asarray(Y_eval, dtype=np.float64)
    Y_pred = mu_y + (Xe - mu_x) @ W
    return _eval_regression_metrics(Ye, Y_pred, extra={"ridge_alpha": float(alpha)})


def mutual_knn(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    ks: Sequence[int] = (10, 20),
) -> dict[int, float]:
    """Compute Mutual k-NN overlap (Huh et al., ICML 2024) in centered cosine space."""
    Xf = np.asarray(X, dtype=np.float64)
    Yf = np.asarray(Y, dtype=np.float64)
    n = Xf.shape[0]
    if n < 3:
        return {int(k): 0.0 for k in ks}
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    Yc = Yf - Yf.mean(axis=0, keepdims=True)
    Xn = Xc / np.linalg.norm(Xc, axis=1, keepdims=True).clip(1e-12)
    Yn = Yc / np.linalg.norm(Yc, axis=1, keepdims=True).clip(1e-12)

    sim_x = Xn @ Xn.T
    sim_y = Yn @ Yn.T
    np.fill_diagonal(sim_x, -np.inf)
    np.fill_diagonal(sim_y, -np.inf)

    max_k = min(max(int(k) for k in ks), n - 1)
    top_x = np.argpartition(-sim_x, max_k - 1, axis=1)[:, :max_k]
    top_y = np.argpartition(-sim_y, max_k - 1, axis=1)[:, :max_k]
    rows = np.arange(n)[:, None]
    top_x = top_x[rows, np.argsort(-sim_x[rows, top_x], axis=1)]
    top_y = top_y[rows, np.argsort(-sim_y[rows, top_y], axis=1)]

    out: dict[int, float] = {}
    for k_raw in ks:
        k = min(int(k_raw), n - 1)
        overlaps = 0.0
        for i in range(n):
            sx = set(top_x[i, :k].tolist())
            sy = set(top_y[i, :k].tolist())
            overlaps += len(sx & sy) / float(k)
        out[int(k_raw)] = float(overlaps / float(n))
    return out


def compute_isometry_metrics_disjoint(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    X_eval: np.ndarray,
    Y_eval: np.ndarray,
    *,
    ridge_alpha: float = 10.0,
    knn_ks: Sequence[int] = (10, 20),
) -> dict[str, Any]:
    """Compute Isometry metrics where ``fit`` and ``eval`` come from strictly disjoint shots."""
    Xf = np.asarray(X_fit, dtype=np.float64)
    Yf = np.asarray(Y_fit, dtype=np.float64)
    Xe = np.asarray(X_eval, dtype=np.float64)
    Ye = np.asarray(Y_eval, dtype=np.float64)

    cka = linear_cka(Xe, Ye)
    proc = orthogonal_procrustes_eval(Xf, Yf, Xe, Ye)
    ridge = ridge_affine_eval(Xf, Yf, Xe, Ye, alpha=ridge_alpha)
    mknn = mutual_knn(Xe, Ye, ks=knn_ks)
    iso_gap = float(ridge["r2"] - proc["r2"])
    proc_ratio = float(proc["r2"] / max(ridge["r2"], 1e-8)) if ridge["r2"] > 0 else 0.0
    return {
        "n_fit": int(Xf.shape[0]),
        "n_eval": int(Xe.shape[0]),
        "d_x": int(Xf.shape[1]),
        "d_y": int(Yf.shape[1]),
        "linear_cka": cka,
        "procrustes_r2": proc["r2"],
        "procrustes_cos_sim": proc["cos_sim"],
        "procrustes_scale_s": proc["scale_s"],
        "ridge_r2": ridge["r2"],
        "ridge_cos_sim": ridge["cos_sim"],
        "isometry_gap_r2": iso_gap,
        "procrustes_to_ridge_ratio": proc_ratio,
        "mutual_knn": {str(k): v for k, v in mknn.items()},
    }


def compute_isometry_metrics(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    fit_frac: float = 0.5,
    ridge_alpha: float = 10.0,
    knn_ks: Sequence[int] = (10, 20),
    seed: int = 0,
) -> dict[str, Any]:
    """Convenience wrapper splitting ``(X, Y)`` randomly (for synthetic unit tests)."""
    Xf = np.asarray(X, dtype=np.float64)
    Yf = np.asarray(Y, dtype=np.float64)
    n = Xf.shape[0]
    if n < 6:
        raise ValueError(f"Need at least 6 paired samples, got {n}")
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    n_fit = max(3, min(n - 3, int(round(float(fit_frac) * n))))
    return compute_isometry_metrics_disjoint(
        Xf[perm[:n_fit]],
        Yf[perm[:n_fit]],
        Xf[perm[n_fit:]],
        Yf[perm[n_fit:]],
        ridge_alpha=ridge_alpha,
        knn_ks=knn_ks,
    )


def split_shots_3way(
    shots: Sequence[str | int],
    *,
    fit_frac: float = 0.50,
    select_frac: float = 0.25,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str]]:
    """Deterministically partition shots into 3 strictly disjoint campaign-balanced sets:
    ``(fit_shots, select_shots, eval_shots)`` (fixes AUDIT-010 shot/layer-selection leakage).
    """
    uniq = sorted({str(int(s)) for s in shots}, key=int)
    n = len(uniq)
    if n < 3:
        raise ValueError(f"Need at least 3 shots for 3-way split, got {n}")
    rng = np.random.default_rng(int(seed))
    perm = [uniq[int(i)] for i in rng.permutation(n)]
    n_fit = max(1, min(n - 2, int(round(float(fit_frac) * n))))
    n_sel = max(1, min(n - n_fit - 1, int(round(float(select_frac) * n))))
    fit_s = perm[:n_fit]
    sel_s = perm[n_fit : n_fit + n_sel]
    eval_s = perm[n_fit + n_sel :]
    assert not (set(fit_s) & set(sel_s))
    assert not (set(fit_s) & set(eval_s))
    assert not (set(sel_s) & set(eval_s))
    return fit_s, sel_s, eval_s


# ---------------------------------------------------------------------------
# Subsystem Pooling & 3-Way Paired Hidden-State Extraction (--mode isometry)
# ---------------------------------------------------------------------------


def pool_subsystems_from_hidden(
    h_diag: Tensor,
    cfg: dynamics_v4.IGNITEv4Config,
    *,
    live_mask: Tensor | None = None,
    subsystems: Mapping[str, Sequence[str]] = SUBSYSTEM_GROUPS_V4,
) -> dict[str, np.ndarray]:
    """Pool ``h_diag`` of shape ``(B, F, N_diag, d)`` per subsystem over live frames."""
    b, f_len, _n, d = h_diag.shape
    slices = {
        m.name: slc
        for m, slc in zip(cfg.modalities, cfg.modality_token_slices())
    }
    if live_mask is not None:
        lm = live_mask.to(device=h_diag.device, dtype=torch.bool).reshape(b * f_len)
    else:
        lm = torch.ones(b * f_len, device=h_diag.device, dtype=torch.bool)

    out: dict[str, np.ndarray] = {}
    for sub_name, mod_names in subsystems.items():
        parts = []
        for m_name in mod_names:
            if m_name in slices:
                s, e = slices[m_name]
                parts.append(h_diag[:, :, s:e, :])
        if not parts:
            continue
        cat = torch.cat(parts, dim=2)
        pooled = cat.mean(dim=2).reshape(b * f_len, d)[lm]
        out[sub_name] = pooled.detach().float().cpu().numpy()
    return out


@torch.no_grad()
def _extract_native_v4_layers(
    model: dynamics_v4.IGNITEv4Model,
    codes: Mapping[str, Tensor],
    actuators: Tensor,
    soft_hi_weight: Mapping[str, Tensor] | None,
    layer_indices: Sequence[int],
) -> dict[int, Tensor]:
    """Extract per-layer diagnostic hidden states from a native ``IGNITEv4Model``."""
    want = set(int(i) for i in layer_indices)
    x_diag = model.tok.embed_codes(codes, soft_hi_weight=soft_hi_weight)
    b, f_len = int(x_diag.shape[0]), int(x_diag.shape[1])
    act_in = actuators.to(device=x_diag.device, dtype=x_diag.dtype)
    conditioning = model.act_embed(act_in).unsqueeze(2)
    if model.act_cross is not None:
        conditioning = conditioning + model.act_cross(x_diag, act_in)
    x_diag = x_diag + conditioning
    dev_ids = model._resolve_device_ids(b, x_diag.device, None)
    dev_tok = (
        model.device_embed(dev_ids)
        .to(dtype=x_diag.dtype)
        .view(b, 1, 1, -1)
        .expand(b, f_len, 1, -1)
    )
    x = torch.cat([dev_tok, x_diag], dim=2)
    rope_cos_sin = model.rope.precompute_cos_sin(
        f_len,
        device=x.device,
        dt_s=model.cfg.dt_s,
        tau_char_s=model.cfg.tau_char_s,
    )
    saved: dict[int, Tensor] = {}
    for idx, blk in enumerate(model.blocks):
        x = model._run_block(idx, blk, x, rope_cos_sin)
        if idx in want:
            saved[idx] = model.tok._strip_prefix(x)
    return saved


def _parse_int_list(raw: str, default: Sequence[int]) -> list[int]:
    if not raw or not raw.strip():
        return [int(x) for x in default]
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


@torch.no_grad()
def _collect_paired_representations(
    transfer_model: D3DToMASTTransferModel,
    native_model: dynamics_v4.IGNITEv4Model,
    cache_dir: Path,
    shots: Sequence[str],
    d3d_layers: Sequence[int],
    mast_layers: Sequence[int],
    *,
    window_frames: int,
    batch_size: int,
    max_frames: int,
    device: torch.device,
    preload_ram: bool,
    seed: int,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, dict[str, np.ndarray]], int]:
    ds = dynamics_v4.V4FrameCodeDataset(
        cache_dir=cache_dir,
        shots=shots,
        modalities=transfer_model.cfg.modalities,
        window_frames=int(window_frames),
        window_sample="first",
        preload_ram=bool(preload_ram),
        seed=int(seed),
    )
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=dynamics_v4.V4TrainingCollator(
            transfer_model.cfg, sample_masks=False, seed=int(seed)
        ),
    )
    amp_on = device.type == "cuda"
    d3d_buf: dict[int, dict[str, list[np.ndarray]]] = {
        l: {s: [] for s in SUBSYSTEM_GROUPS_V4} for l in d3d_layers
    }
    mast_buf: dict[int, dict[str, list[np.ndarray]]] = {
        l: {s: [] for s in SUBSYSTEM_GROUPS_V4} for l in mast_layers
    }
    frames_collected = 0
    for batch in loader:
        codes = {k: v.to(device, non_blocking=True) for k, v in batch["codes"].items()}
        soft = {
            k: v.to(device, non_blocking=True)
            for k, v in batch["soft_hi_weight"].items()
        }
        acts = batch["actuators"].to(device, non_blocking=True)
        live = batch["live"].to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            _, d3d_h = transfer_model.encode(
                codes, acts, soft_hi_weight=soft, return_layer_indices=d3d_layers
            )
            mast_h = _extract_native_v4_layers(
                native_model, codes, acts, soft, mast_layers
            )

        for l in d3d_layers:
            pooled = pool_subsystems_from_hidden(
                d3d_h[l], transfer_model.cfg, live_mask=live
            )
            for s, arr in pooled.items():
                d3d_buf[l][s].append(arr)
        for l in mast_layers:
            pooled = pool_subsystems_from_hidden(
                mast_h[l], native_model.cfg, live_mask=live
            )
            for s, arr in pooled.items():
                mast_buf[l][s].append(arr)

        frames_collected += int(live.sum().item())
        if max_frames > 0 and frames_collected >= max_frames:
            break

    cap = max_frames if max_frames > 0 else frames_collected
    d3d_mat = {
        l: {s: np.concatenate(ch, axis=0)[:cap] for s, ch in d3d_buf[l].items() if ch}
        for l in d3d_layers
    }
    mast_mat = {
        l: {s: np.concatenate(ch, axis=0)[:cap] for s, ch in mast_buf[l].items() if ch}
        for l in mast_layers
    }
    return d3d_mat, mast_mat, int(min(frames_collected, cap))


def _evaluate_one_model_isometry_3way(
    label: str,
    ckpt_path: str | Path,
    native_model: dynamics_v4.IGNITEv4Model,
    cache_dir: Path,
    fit_shots: Sequence[str],
    select_shots: Sequence[str],
    eval_shots: Sequence[str],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    transfer_model, transfer_doc = load_transfer_checkpoint(ckpt_path, device=device)
    d3d_depth = max(1, len(transfer_model.blocks))
    mast_depth = native_model.cfg.depth
    default_d3d_layers = (
        [0]
        if d3d_depth == 1
        else sorted({int(round((i + 1) * (d3d_depth - 1) / 6.0)) for i in range(6)})
    )
    default_mast_layers = sorted(
        {int(round((i + 1) * (mast_depth - 1) / 6.0)) for i in range(6)}
    )
    d3d_layers = _parse_int_list(args.d3d_layers, default_d3d_layers)
    mast_layers = _parse_int_list(args.mast_layers, default_mast_layers)

    d3d_fit, mast_fit, n_fit = _collect_paired_representations(
        transfer_model, native_model, cache_dir, fit_shots, d3d_layers, mast_layers,
        window_frames=int(args.window_frames), batch_size=int(args.batch_size),
        max_frames=int(args.max_fit_frames), device=device, preload_ram=bool(args.preload_ram),
        seed=int(args.seed) + 1,
    )
    d3d_sel, mast_sel, n_sel = _collect_paired_representations(
        transfer_model, native_model, cache_dir, select_shots, d3d_layers, mast_layers,
        window_frames=int(args.window_frames), batch_size=int(args.batch_size),
        max_frames=int(args.max_select_frames), device=device, preload_ram=bool(args.preload_ram),
        seed=int(args.seed) + 2,
    )
    d3d_ev, mast_ev, n_ev = _collect_paired_representations(
        transfer_model, native_model, cache_dir, eval_shots, d3d_layers, mast_layers,
        window_frames=int(args.window_frames), batch_size=int(args.batch_size),
        max_frames=int(args.max_eval_frames), device=device, preload_ram=bool(args.preload_ram),
        seed=int(args.seed) + 3,
    )

    # Select best (ld*, lm*) STRICTLY on select_shots, then score ONCE on disjoint eval_shots!
    selected_eval: dict[str, dict[str, Any]] = {}
    select_grid: dict[str, dict[str, float]] = {}
    for sub in SUBSYSTEM_GROUPS_V4:
        best_pair: tuple[int, int] | None = None
        best_sel_r2 = -float("inf")
        sub_sel_r2: dict[str, float] = {}
        for ld in d3d_layers:
            if sub not in d3d_fit[ld] or sub not in d3d_sel[ld]:
                continue
            for lm in mast_layers:
                if sub not in mast_fit[lm] or sub not in mast_sel[lm]:
                    continue
                sel_proc = orthogonal_procrustes_eval(
                    d3d_fit[ld][sub], mast_fit[lm][sub], d3d_sel[ld][sub], mast_sel[lm][sub]
                )
                sub_sel_r2[f"d3d_L{ld}_mast_L{lm}"] = float(sel_proc["r2"])
                if sel_proc["r2"] > best_sel_r2:
                    best_sel_r2 = float(sel_proc["r2"])
                    best_pair = (ld, lm)
        select_grid[sub] = sub_sel_r2
        if best_pair is not None:
            ld_star, lm_star = best_pair
            ev_res = compute_isometry_metrics_disjoint(
                d3d_fit[ld_star][sub],
                mast_fit[lm_star][sub],
                d3d_ev[ld_star][sub],
                mast_ev[lm_star][sub],
                ridge_alpha=float(args.ridge_alpha),
                knn_ks=(10, 20),
            )
            selected_eval[sub] = {
                "d3d_layer": ld_star,
                "mast_layer": lm_star,
                "select_procrustes_r2": best_sel_r2,
                **ev_res,
            }

    del transfer_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    core = selected_eval.get("core_mhd", {})
    edge = selected_eval.get("edge_divertor", {})
    return {
        "label": label,
        "ckpt": str(ckpt_path),
        "arm": transfer_doc.get("arm"),
        "n_fit_frames": n_fit,
        "n_select_frames": n_sel,
        "n_eval_frames": n_ev,
        "d3d_layers": d3d_layers,
        "mast_layers": mast_layers,
        "eval_by_subsystem": selected_eval,
        "core_vs_edge_delta": {
            "cka_core_minus_edge": float(core.get("linear_cka", 0.0) - edge.get("linear_cka", 0.0)),
            "procrustes_r2_core_minus_edge": float(
                core.get("procrustes_r2", 0.0) - edge.get("procrustes_r2", 0.0)
            ),
            "isometry_gap_edge_minus_core": float(
                edge.get("isometry_gap_r2", 0.0) - core.get("isometry_gap_r2", 0.0)
            ),
            "mutual_knn10_core_minus_edge": float(
                core.get("mutual_knn", {}).get("10", 0.0)
                - edge.get("mutual_knn", {}).get("10", 0.0)
            ),
        },
        "select_procrustes_grid": select_grid,
    }


def _parse_control_ckpts(raw: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if not raw or not raw.strip():
        return out
    for idx, item in enumerate(raw.split(",")):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            lbl, path = item.split("=", 1)
            out.append((lbl.strip(), path.strip()))
        else:
            out.append((f"control_{idx}", item))
    return out


@torch.no_grad()
def run_isometry_mode(args: argparse.Namespace) -> dict[str, Any]:
    """Run ``--mode isometry`` with strict 3-way shot-level split + matched control baselines."""
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cache_dir = Path(args.cache_dir)

    native_model, _native_cfg, native_doc = dynamics_v4.load_v4_checkpoint(
        args.native_v4_ckpt, device=device, dropout=0.0, grad_ckpt_mode="none", use_ema=True
    )
    native_model.eval()

    # Strictly MAST validation split (NEVER test!), 3-way shot-level disjoint split!
    _tr, val_shots, _te = dynamics_v4.resolve_v4_split(cache_dir, write=False, log=None)
    if int(args.max_val_shots) > 0 and int(args.max_val_shots) < len(val_shots):
        rng = np.random.default_rng(int(args.seed))
        val_shots = [val_shots[int(i)] for i in rng.permutation(len(val_shots))[: int(args.max_val_shots)]]
    fit_shots, select_shots, eval_shots = split_shots_3way(
        val_shots, fit_frac=0.50, select_frac=0.25, seed=int(args.seed)
    )

    targets: list[tuple[str, str]] = [("primary", str(args.transfer_ckpt))]
    targets.extend(_parse_control_ckpts(args.control_ckpts))

    results_by_model: dict[str, Any] = {}
    for label, ckpt_p in targets:
        results_by_model[label] = _evaluate_one_model_isometry_3way(
            label, ckpt_p, native_model, cache_dir, fit_shots, select_shots, eval_shots, args, device
        )

    summary = {
        "git_sha": _git_sha(),
        "native_v4_ckpt": str(args.native_v4_ckpt),
        "native_v4_step": int(native_doc.get("step", 0)),
        "split_protocol": "3way_disjoint_shots_50fit_25select_25eval",
        "n_fit_shots": len(fit_shots),
        "n_select_shots": len(select_shots),
        "n_eval_shots": len(eval_shots),
        "models": results_by_model,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "isometry_report.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== 3-Way Shot-Split Isometry Audit (Selected on Select-Shots, Scored on Eval-Shots) ===")
    for label, mres in results_by_model.items():
        print(
            f"\n[{label}] arm={mres['arm']} | N_fit={mres['n_fit_frames']} "
            f"N_sel={mres['n_select_frames']} N_eval={mres['n_eval_frames']}"
        )
        print(
            f"  {'Subsystem':<16} {'Layers':<12} {'CKA':>7} {'Proc R2':>9} "
            f"{'Ridge R2':>9} {'IsoGap':>8} {'mKNN@10':>8}"
        )
        for sub, row in mres["eval_by_subsystem"].items():
            pair = f"L{row['d3d_layer']}->L{row['mast_layer']}"
            print(
                f"  {sub:<16} {pair:<12} {row['linear_cka']:>7.4f} {row['procrustes_r2']:>9.4f} "
                f"{row['ridge_r2']:>9.4f} {row['isometry_gap_r2']:>8.4f} "
                f"{row['mutual_knn'].get('10', 0.0):>8.4f}"
            )
    print(f"\nSaved 3-way isometry report -> {out_path}")
    return summary


# ---------------------------------------------------------------------------
# Training & Validation Loop (--mode train)
# ---------------------------------------------------------------------------


def subsample_train_shots(
    train_shots: Sequence[str | int],
    n_shots: int,
    *,
    seed: int = 42,
) -> list[str]:
    """Deterministically subsample ``n_shots`` across all campaigns (``0`` = all)."""
    shots = sorted({str(int(s)) for s in train_shots}, key=int)
    if int(n_shots) <= 0 or int(n_shots) >= len(shots):
        return shots
    rng = random.Random(int(seed))
    return sorted(rng.sample(shots, int(n_shots)), key=int)


def permute_val_shots(val_shots: Sequence[str | int], *, seed: int = 42) -> list[str]:
    """Deterministically permute validation shots across early/mid/late MAST campaigns."""
    shots = sorted({str(int(s)) for s in val_shots}, key=int)
    rng = np.random.default_rng(int(seed) + 777)
    return [shots[int(i)] for i in rng.permutation(len(shots))]


def _cosine_lr(step: int, max_steps: int, base_lr: float, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


def _compute_group_lr(
    step_idx: int,
    *,
    total_steps: int,
    role: str,
    base_lr: float,
    warmup_steps: int,
    adapter_warmup_steps: int = 0,
    adapter_warmup_lr: float = 1e-3,
    min_ratio: float = 0.1,
) -> float:
    """Compute per-group LR supporting both single-stage and 2-stage LP-FT / LP+LoRA schedules.

    When ``adapter_warmup_steps <= 0``, delegates identically to ``_cosine_lr``.
    When ``adapter_warmup_steps > 0``:
    - Stage 1 (``step_idx < adapter_warmup_steps``): adapters linearly warm up to
      ``adapter_warmup_lr`` and smoothly cosine-anneal down to ``base_lr`` at the Stage 2
      boundary; trunk LR is ``0.0`` (and trunk params are frozen).
    - Stage 2 (``step_idx >= adapter_warmup_steps``): adapters cosine-decay smoothly from
      ``base_lr`` to ``min_ratio * base_lr``; newly unfrozen trunk/LoRA params linearly warm up
      over ``min(warmup_steps, max(1, s2_total // 5))`` steps to ``base_lr`` and cosine-decay.
    """
    w = int(adapter_warmup_steps)
    if w <= 0:
        return _cosine_lr(step_idx, total_steps, base_lr, warmup_steps, min_ratio=min_ratio)

    if step_idx < w:
        if role != "adapter":
            return 0.0
        s1_warm = min(50, max(1, w // 4))
        peak = float(adapter_warmup_lr)
        if step_idx < s1_warm:
            return peak * float(step_idx + 1) / float(s1_warm)
        prog = float(step_idx - s1_warm) / float(max(1, w - s1_warm))
        prog = min(max(prog, 0.0), 1.0)
        end_lr = min(peak, float(base_lr))
        return end_lr + 0.5 * (peak - end_lr) * (1.0 + math.cos(math.pi * prog))

    s2_step = step_idx - w
    s2_total = max(1, int(total_steps) - w)
    if role == "adapter":
        prog = min(max(float(s2_step) / float(s2_total), 0.0), 1.0)
        return float(base_lr) * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))

    s2_warm = min(int(warmup_steps), max(1, s2_total // 5))
    return _cosine_lr(s2_step, s2_total, float(base_lr), s2_warm, min_ratio=min_ratio)


@torch.no_grad()
def evaluate_validation(
    model: D3DToMASTTransferModel,
    val_loader: DataLoader,
    *,
    device: torch.device,
    mod_weights: Mapping[str, float],
    max_batches: int = 128,
    seed: int = 1234,
) -> dict[str, float]:
    """Deterministic evaluation of forecasting ``gen_loss`` (primary) and masked ``val_loss``.

    Resets a per-batch deterministic generator (``seed + b_idx * 1009``) so consecutive
    evaluations have exact zero RNG variance across steps.
    """
    was_training = model.training
    model.eval()
    amp_on = device.type == "cuda"

    val_sum = 0.0
    gen_sum = 0.0
    n_batches = 0
    n_shots_eval = 0
    for b_idx, batch in enumerate(val_loader):
        if max_batches > 0 and b_idx >= max_batches:
            break
        codes = {k: v.to(device, non_blocking=True) for k, v in batch["codes"].items()}
        soft = {
            k: v.to(device, non_blocking=True)
            for k, v in batch["soft_hi_weight"].items()
        }
        acts = batch["actuators"].to(device, non_blocking=True)
        present = batch["present"].to(device, non_blocking=True)
        live = batch["live"].to(device, non_blocking=True)
        n_shots_eval += int(acts.shape[0])

        # Compute masked-val masks on CPU with a seeded CPU generator so val_loss is 100% deterministic on CUDA too!
        cpu_gen_val = torch.Generator(device="cpu").manual_seed(int(seed) + b_idx * 1009 + 1)
        mb_val = dynamics_v4.sample_v4_training_masks(
            {k: v.cpu() for k, v in batch["codes"].items()},
            batch["actuators"].cpu(),
            model.cfg,
            soft_hi_weight={k: v.cpu() for k, v in batch["soft_hi_weight"].items()},
            generator=cpu_gen_val,
        )
        pm_val = {
            "masked_codes": {k: v.to(device, non_blocking=True) for k, v in mb_val.masked_codes.items()},
            "masked_soft_hi_weight": {
                k: v.to(device, non_blocking=True) for k, v in mb_val.masked_soft_hi_weight.items()
            },
            "target_mask": {k: v.to(device, non_blocking=True) for k, v in mb_val.target_mask.items()},
            "actuators": mb_val.actuators.to(device, non_blocking=True),
            "act_null": mb_val.act_null.to(device, non_blocking=True),
        }
        gen_fcst = torch.Generator(device=device).manual_seed(int(seed) + b_idx * 1009 + 2)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            m_val: dict[str, Tensor] = {}
            _ = model.training_loss(
                codes,
                acts,
                soft_hi_weight=soft,
                present=present,
                live=live,
                mod_weights=mod_weights,
                premasked=pm_val,
                term_loss_weight=0.0,
                metrics_out=m_val,
            )
            m_gen: dict[str, Tensor] = {}
            _ = model.training_loss(
                codes,
                acts,
                soft_hi_weight=soft,
                present=present,
                live=live,
                mod_weights=mod_weights,
                generator=gen_fcst,
                ratio_override=1.0,
                history_frames_override=min(20, max(1, int(acts.shape[1]) // 4)),
                term_loss_weight=0.0,
                metrics_out=m_gen,
            )
        val_sum += float(m_val["ce_loss"].item())
        gen_sum += float(m_gen["ce_loss"].item())
        n_batches += 1

    if dist.is_available() and dist.is_initialized():
        vec = torch.tensor(
            [val_sum, gen_sum, float(n_batches), float(n_shots_eval)],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        val_sum, gen_sum = float(vec[0].item()), float(vec[1].item())
        n_batches, n_shots_eval = int(vec[2].item()), int(vec[3].item())

    if was_training:
        model.train()
    denom = max(1, n_batches)
    return {
        "gen_loss": gen_sum / denom,
        "val_loss": val_sum / denom,
        "n_val_batches": n_batches,
        "n_val_shots": n_shots_eval,
    }


def _is_early_temporal_param(name: str) -> bool:
    for idx in range(6):
        if name.startswith(f"blocks.{idx}.temporal.") or name.startswith(f"blocks.{idx}.tn."):
            return True
    return False


def _build_optimizer(
    model: D3DToMASTTransferModel,
    *,
    adapter_lr: float,
    trunk_lr: float,
    weight_decay: float,
    temporal_early_lr_mult: float = 1.0,
) -> torch.optim.AdamW:
    groups: list[dict[str, Any]] = []
    trunk_ids = {id(p) for p in model.trunk_parameters()}
    use_portkey_wd = model.adapter_init in ("portkey", "scale_matched_random")
    adapter_wd_val = 0.01 if use_portkey_wd else float(weight_decay)
    split_early_temp = abs(float(temporal_early_lr_mult) - 1.0) > 1e-6

    adapter_decay, adapter_nodecay = [], []
    trunk_decay, trunk_nodecay = [], []
    early_temp_decay, early_temp_nodecay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in trunk_ids:
            if split_early_temp and _is_early_temporal_param(name):
                if p.ndim >= 2:
                    early_temp_decay.append(p)
                else:
                    early_temp_nodecay.append(p)
            elif p.ndim >= 2:
                trunk_decay.append(p)
            else:
                trunk_nodecay.append(p)
        else:
            if p.ndim < 2 or (use_portkey_wd and portkey_transfer.is_portkey_anchor_param(name)):
                adapter_nodecay.append(p)
            else:
                adapter_decay.append(p)

    if adapter_decay:
        groups.append({"params": adapter_decay, "lr": adapter_lr, "base_lr": adapter_lr, "weight_decay": adapter_wd_val, "role": "adapter"})
    if adapter_nodecay:
        groups.append({"params": adapter_nodecay, "lr": adapter_lr, "base_lr": adapter_lr, "weight_decay": 0.0, "role": "adapter"})
    if trunk_decay:
        groups.append({"params": trunk_decay, "lr": trunk_lr, "base_lr": trunk_lr, "weight_decay": weight_decay, "role": "trunk"})
    if trunk_nodecay:
        groups.append({"params": trunk_nodecay, "lr": trunk_lr, "base_lr": trunk_lr, "weight_decay": 0.0, "role": "trunk"})
    early_lr = float(trunk_lr) * float(temporal_early_lr_mult)
    if early_temp_decay:
        groups.append({"params": early_temp_decay, "lr": early_lr, "base_lr": early_lr, "weight_decay": weight_decay, "role": "trunk"})
    if early_temp_nodecay:
        groups.append({"params": early_temp_nodecay, "lr": early_lr, "base_lr": early_lr, "weight_decay": 0.0, "role": "trunk"})

    if not groups:
        raise RuntimeError("No trainable parameters found in D3DToMASTTransferModel")
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)


class _TransferTrainingLossWrapper(nn.Module):
    """Wraps ``D3DToMASTTransferModel.training_loss`` as ``forward()`` for DDP + ``torch.compile``."""

    def __init__(self, inner: D3DToMASTTransferModel) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, **kwargs: Any) -> Tensor:
        return self.inner.training_loss(**kwargs)


def run_train_mode(args: argparse.Namespace) -> dict[str, Any]:
    """Run ``--mode train`` for any of the 7 Exp G arms (unconfounded AUDIT-010 protocol)."""
    ddp = dynamics_v4.init_ddp_v4("auto", force_cpu=bool(args.cpu)) if "RANK" in os.environ else None
    is_main = True if ddp is None else ddp.is_main
    rank = 0 if ddp is None else ddp.rank
    world_size = 1 if ddp is None else ddp.world_size
    device = (
        torch.device("cpu")
        if args.cpu or not torch.cuda.is_available()
        else (ddp.device if ddp is not None else torch.device("cuda"))
    )

    torch.manual_seed(int(args.seed) + rank)
    np.random.seed(int(args.seed) + rank)
    random.seed(int(args.seed) + rank)

    cache_dir = Path(args.cache_dir)
    manifest_mods = dynamics_v4.modality_specs_from_v4_manifest(cache_dir)
    excluded_mods = dynamics_v4.parse_exclude_modalities(args.exclude_modalities)
    if excluded_mods:
        manifest_mods = dynamics_v4.filter_modality_specs(manifest_mods, excluded_mods)
        if is_main:
            print(
                f"[ExpG] Excluded {len(excluded_mods)} modalities: {list(excluded_mods)} -> "
                f"active={len(manifest_mods)} modalities, S={sum(m.n_tok for m in manifest_mods)} tok/f",
                flush=True,
            )
    train_all, val_all, _test_held_out = dynamics_v4.resolve_v4_split(
        cache_dir, write=False, log=None
    )
    train_shots = subsample_train_shots(train_all, int(args.train_shots), seed=int(args.seed))
    val_shots = permute_val_shots(val_all, seed=int(args.seed))

    cfg = dynamics_v4.IGNITEv4Config(
        modalities=manifest_mods,
        excluded_modalities=excluded_mods,
        fsq_io_mode=str(args.fsq_io_mode),
        d_model=int(args.d_model),
        depth=int(args.depth),
        n_heads=int(args.n_heads),
        ffn_mult=int(args.ffn_mult),
        dropout=float(args.dropout),
        grad_ckpt_mode=str(args.grad_ckpt),
        act_cross_attn=bool(args.act_cross_attn),
        use_termination_head=bool(args.use_term_head),
        train_frames=int(args.window_frames),
    )

    model, meta = build_transfer_model(
        cfg,
        arm=str(args.arm),
        d3d_ckpt=args.d3d_ckpt if (args.arm in D3D_LOAD_ARMS or args.adapter_init == "portkey") else None,
        ffn_mult=int(args.ffn_mult),
        max_frames=int(args.max_frames),
        use_io_proj=bool(args.use_io_proj),
        seed=int(args.seed),
        trunk_lora_rank=int(args.trunk_lora_rank),
        trunk_lora_alpha=float(args.trunk_lora_alpha),
        trunk_lora_dropout=float(args.trunk_lora_dropout),
        adapter_init=str(args.adapter_init),
        n_reg_tokens=int(args.n_reg_tokens),
        platos_key_rank_rot=int(args.platos_key_rank_rot),
        platos_key_rank_shear=int(args.platos_key_rank_shear),
        portkey_variant=str(args.portkey_variant),
        frame_embed_init=str(args.frame_embed_init),
    )
    model.to(device)
    raw_model = model
    adapter_warmup_steps = max(0, int(args.adapter_warmup_steps))
    two_stage_lpft = (
        adapter_warmup_steps > 0
        and not raw_model.is_adapters_only
        and not raw_model.freeze_trunk
    )
    train_module: nn.Module = _TransferTrainingLossWrapper(raw_model)
    if args.compile and device.type == "cuda":
        train_module = torch.compile(train_module)  # type: ignore[assignment]
    if ddp is not None:
        train_module = DDP(
            train_module,
            device_ids=[ddp.local_rank],
            output_device=ddp.local_rank,
            find_unused_parameters=bool(two_stage_lpft),
            static_graph=(int(args.accum_steps) == 1 and not two_stage_lpft),
        )

    if float(args.trunk_lr_mult) > 0.0:
        eff_trunk_lr = float(args.adapter_lr) * float(args.trunk_lr_mult)
    elif args.arm == "scratch_full":
        eff_trunk_lr = float(args.adapter_lr)
    else:
        eff_trunk_lr = float(args.trunk_lr)
    optimizer = _build_optimizer(
        raw_model,
        adapter_lr=float(args.adapter_lr),
        trunk_lr=eff_trunk_lr,
        weight_decay=float(args.weight_decay),
        temporal_early_lr_mult=float(args.temporal_early_lr_mult),
    )
    meta["temporal_early_lr_mult"] = float(args.temporal_early_lr_mult)
    meta["p_consec_block_mask"] = float(args.p_consec_block_mask)
    meta["p_full_target_mask"] = float(args.p_full_target_mask)
    meta["p_hist_denoise"] = float(args.p_hist_denoise)
    meta["p_hist_denoise_tok"] = float(args.p_hist_denoise_tok)
    meta["adapter_warmup_steps"] = int(adapter_warmup_steps if two_stage_lpft else 0)
    meta["adapter_warmup_lr"] = float(args.adapter_warmup_lr)
    meta["trunk_lr_mult"] = float(args.trunk_lr_mult)
    meta["eff_trunk_lr"] = float(eff_trunk_lr)
    if two_stage_lpft:
        raw_model.set_trunk_trainable(False)

    train_ds = dynamics_v4.V4FrameCodeDataset(
        cache_dir=cache_dir,
        shots=train_shots,
        modalities=cfg.modalities,
        window_frames=int(args.window_frames),
        window_sample="live",
        preload_ram=bool(args.preload_ram),
        seed=int(args.seed) + rank,
    )
    val_ds = dynamics_v4.V4FrameCodeDataset(
        cache_dir=cache_dir,
        shots=val_shots,
        modalities=cfg.modalities,
        window_frames=int(args.window_frames),
        window_sample="first",
        preload_ram=bool(args.preload_ram),
        seed=int(args.seed) + 777,
    )

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=int(args.seed))
        if ddp is not None
        else None
    )
    val_sampler = (
        DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)
        if ddp is not None
        else None
    )
    if float(args.p_consec_block_mask) > 0.0 or float(args.p_full_target_mask) > 0.0:
        train_mask_cfg = dynamics_v4.V4MaskConfig(
            p_k0_zero=0.10,
            p_k0_one=0.15,
            k0_hist_min=8,
            k0_hist_max=48,
            p_consec_block_mask=float(args.p_consec_block_mask),
            consec_block_horizons=(4, 8, 16, 32, 48),
            p_full_target_mask=float(args.p_full_target_mask),
        )
    else:
        train_mask_cfg = None
    train_collator = dynamics_v4.V4TrainingCollator(
        cfg, mask_cfg=train_mask_cfg, sample_masks=True, seed=int(args.seed) + rank * 131
    )
    val_collator = dynamics_v4.V4TrainingCollator(cfg, sample_masks=False, seed=int(args.seed) + 999)
    hist_denoise_gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 51515 + rank * 97)

    nw = int(args.num_workers)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=nw,
        persistent_workers=(nw > 0),
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_ds) >= int(args.batch_size) * world_size,
        collate_fn=train_collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        sampler=val_sampler,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=val_collator,
    )

    # Resolve step budget from --max_steps and optional --max_epochs
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, int(args.accum_steps))))
    if int(args.max_epochs) > 0:
        epoch_steps = int(args.max_epochs) * steps_per_epoch
        total_steps = min(int(args.max_steps), epoch_steps) if int(args.max_steps) > 0 else epoch_steps
    else:
        total_steps = max(1, int(args.max_steps))

    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        pc = raw_model.parameter_counts()
        print(
            f"[ExpG:{args.arm}] train_shots={len(train_shots)}/{len(train_all)} "
            f"val_shots={len(val_shots)} (stratified) | steps={total_steps} (~{total_steps/steps_per_epoch:.1f} ep) | "
            f"params total={pc['total']/1e6:.2f}M trainable={pc['trainable']/1e6:.2f}M "
            f"(trunk={pc['trunk_trainable']/1e6:.2f}M, adapter={pc['adapter_trainable']/1e6:.2f}M) | "
            f"adapter_warmup={meta['adapter_warmup_steps']} trunk_lr={eff_trunk_lr:.2e} "
            f"lora_rank={raw_model.trunk_lora_rank}"
        )

    mod_weights = dict(dynamics_v4.DEFAULT_V4_MOD_WEIGHTS)
    amp_on = device.type == "cuda"
    best_gen = float("inf")
    best_gen_step = 0
    best_val = float("inf")
    best_val_step = 0
    no_improve_evals = 0
    history: list[dict[str, Any]] = []

    def _save_ckpt(name: str, step_i: int, val_metrics: dict[str, float]) -> None:
        if not is_main:
            return
        payload = {
            "git_sha": _git_sha(),
            "arm": str(args.arm),
            "step": int(step_i),
            "cfg": cfg.to_dict(),
            "ffn_mult": int(args.ffn_mult),
            "max_frames": int(args.max_frames),
            "use_io_proj": bool(args.use_io_proj),
            "trunk_lora_rank": int(raw_model.trunk_lora_rank),
            "trunk_lora_alpha": float(raw_model.trunk_lora_alpha),
            "trunk_lora_dropout": float(raw_model.trunk_lora_dropout),
            "adapter_init": str(raw_model.adapter_init),
            "portkey_variant": str(raw_model.portkey_variant),
            "n_reg_tokens": int(raw_model.n_reg_tokens),
            "platos_key_rank_rot": int(raw_model.platos_key_rank_rot),
            "platos_key_rank_shear": int(raw_model.platos_key_rank_shear),
            "train_shots_count": len(train_shots),
            "seed": int(args.seed),
            "meta": meta,
            "val_metrics": val_metrics,
            "model": raw_model.state_dict(),
        }
        torch.save(payload, out_dir / name)

    epoch = 0
    train_ds.set_epoch(epoch)
    if train_sampler is not None:
        train_sampler.set_epoch(epoch)
    data_iter = iter(train_loader)
    t0 = time.monotonic()
    final_step = 0

    for step in range(1, total_steps + 1):
        final_step = step
        if two_stage_lpft and step == adapter_warmup_steps + 1:
            raw_model.set_trunk_trainable(True)
            if is_main:
                pc_s2 = raw_model.parameter_counts()
                print(
                    f"[LP-FT Stage 2 @ step {step}] Unfroze trunk "
                    f"(lora_rank={raw_model.trunk_lora_rank}, "
                    f"trunk_trainable={pc_s2['trunk_trainable']/1e6:.2f}M, "
                    f"adapter_lr={float(args.adapter_lr):.2e}, trunk_lr={eff_trunk_lr:.2e})"
                )
        for g in optimizer.param_groups:
            g["lr"] = _compute_group_lr(
                step - 1,
                total_steps=total_steps,
                role=str(g.get("role", "adapter")),
                base_lr=float(g["base_lr"]),
                warmup_steps=int(args.warmup_steps),
                adapter_warmup_steps=(adapter_warmup_steps if two_stage_lpft else 0),
                adapter_warmup_lr=float(args.adapter_warmup_lr),
            )

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(int(args.accum_steps)):
            try:
                batch = next(data_iter)
            except StopIteration:
                epoch += 1
                train_ds.set_epoch(epoch)
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                data_iter = iter(train_loader)
                batch = next(data_iter)

            codes = {k: v.to(device, non_blocking=True) for k, v in batch["codes"].items()}
            soft = {
                k: v.to(device, non_blocking=True)
                for k, v in batch["soft_hi_weight"].items()
            }
            acts = batch["actuators"].to(device, non_blocking=True)
            present = batch["present"].to(device, non_blocking=True)
            live = batch["live"].to(device, non_blocking=True)
            premasked = batch.get("premasked")
            if premasked is not None:
                m_codes_in = premasked["masked_codes"]
                if float(args.p_hist_denoise) > 0.0:
                    m_codes_in = portkey_transfer.apply_dpot_history_denoising(
                        m_codes_in,
                        premasked["target_mask"],
                        cfg,
                        p_hist_denoise=float(args.p_hist_denoise),
                        p_hist_denoise_tok=float(args.p_hist_denoise_tok),
                        generator=hist_denoise_gen,
                    )
                premasked = {
                    "masked_codes": {
                        k: v.to(device, non_blocking=True)
                        for k, v in m_codes_in.items()
                    },
                    "masked_soft_hi_weight": {
                        k: v.to(device, non_blocking=True)
                        for k, v in premasked["masked_soft_hi_weight"].items()
                    },
                    "target_mask": {
                        k: v.to(device, non_blocking=True)
                        for k, v in premasked["target_mask"].items()
                    },
                    "actuators": premasked["actuators"].to(device, non_blocking=True),
                    "act_null": premasked["act_null"].to(device, non_blocking=True),
                }

            sync_ctx = (
                train_module.no_sync()
                if (isinstance(train_module, DDP) and micro < int(args.accum_steps) - 1)
                else contextlib.nullcontext()
            )
            ss_frac_micro = 0.0
            if float(args.ss_prob) > 0.0 and float(args.ss_final_frac) > 0.0:
                if random.random() < float(args.ss_prob):
                    ramp = min(1.0, float(step) / float(max(1, int(args.ss_ramp_steps))))
                    ss_frac_micro = ramp * float(args.ss_final_frac)

            with sync_ctx:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                    loss = train_module(
                        codes=codes,
                        actuators=acts,
                        soft_hi_weight=soft,
                        present=present,
                        live=live,
                        mod_weights=mod_weights,
                        premasked=premasked,
                        phase_id=batch["phase_id"].to(device, non_blocking=True),
                        hazard_target=batch["hazard_target"].to(device, non_blocking=True),
                        hazard_mask=batch["hazard_mask"].to(device, non_blocking=True),
                        ttd_targets=batch["ttd_targets"].to(device, non_blocking=True),
                        term_loss_weight=float(args.term_loss_weight),
                        ss_frac=ss_frac_micro,
                    )
                    scaled = loss / float(args.accum_steps)
                scaled.backward()
                step_loss += float(loss.detach().item()) / float(args.accum_steps)

        torch.nn.utils.clip_grad_norm_(
            [p for p in raw_model.parameters() if p.requires_grad], float(args.grad_clip)
        )
        optimizer.step()

        if step == 1 or step % int(args.log_every) == 0 or step == total_steps:
            if is_main:
                dt = time.monotonic() - t0
                print(
                    f"[step {step:>5d}/{total_steps} ep={epoch}] loss={step_loss:.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} elapsed={dt:.1f}s"
                )

        if step % int(args.eval_every) == 0 or step == total_steps:
            val_m = evaluate_validation(
                raw_model,
                val_loader,
                device=device,
                mod_weights=mod_weights,
                max_batches=int(args.max_val_batches),
                seed=int(args.seed) + 1000,
            )
            rec = {"step": step, "epoch": epoch, "train_loss": step_loss, **val_m}
            history.append(rec)
            if is_main:
                print(
                    f"[eval step {step:>5d}] gen_loss={val_m['gen_loss']:.4f} "
                    f"val_loss={val_m['val_loss']:.4f} (n_val_shots={val_m['n_val_shots']})"
                )
                with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
            if val_m["gen_loss"] < best_gen:
                best_gen = val_m["gen_loss"]
                best_gen_step = step
                no_improve_evals = 0
                _save_ckpt("transfer_best_gen.pt", step, val_m)
            else:
                no_improve_evals += 1
            if val_m["val_loss"] < best_val:
                best_val = val_m["val_loss"]
                best_val_step = step
                _save_ckpt("transfer_best.pt", step, val_m)
            _save_ckpt("transfer_last.pt", step, val_m)

            if int(args.early_stop_patience) > 0 and no_improve_evals >= int(args.early_stop_patience):
                if is_main:
                    print(f"[early_stop] gen_loss did not improve for {no_improve_evals} evals; stopping at step {step}")
                break

    summary = {
        "git_sha": _git_sha(),
        "arm": str(args.arm),
        "seed": int(args.seed),
        "train_shots": len(train_shots),
        "val_shots": len(val_shots),
        "total_steps": final_step,
        "epochs_completed": epoch,
        "best_gen_loss": best_gen,
        "best_gen_step": best_gen_step,
        "best_val_loss": best_val,
        "best_val_step": best_val_step,
        "param_counts": raw_model.parameter_counts(),
        "meta": meta,
        "history": history,
    }
    if is_main:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if ddp is not None:
        dynamics_v4.cleanup_ddp_v4(ddp)
    return summary


# ---------------------------------------------------------------------------
# S_phys Rollout Evaluation & Rigor Suite Export (--mode eval_sphys)
# ---------------------------------------------------------------------------


def export_records_for_rigor_suite(
    records: Sequence[Mapping[str, Any]],
    out_path: Path | str,
    *,
    model_label: str,
) -> Path:
    """Export decoded rollout records in the exact ``v3_rigor_eval_suite.py --rollout_pt`` schema."""
    shots_map: dict[int, dict[str, Any]] = {}
    for rec in records:
        sh = int(rec["shot"])
        dec_seeds = rec.get("decoded_seeds") or []
        if not dec_seeds:
            continue
        # Average slow physical predictions across seeds
        slow_keys = list((dec_seeds[0].get("slow") or {}).get("rollout", {}).keys())
        mean_slow: dict[str, np.ndarray] = {}
        for sk in slow_keys:
            arrs = [
                np.asarray(ds["slow"]["rollout"][sk], dtype=np.float32)
                for ds in dec_seeds
                if sk in (ds.get("slow") or {}).get("rollout", {})
            ]
            if arrs:
                mean_slow[sk] = np.nanmean(np.stack(arrs, axis=0), axis=0).astype(np.float32)
        shots_map[sh] = {
            "n_frames": int(rec["n_frames"]),
            "k0": int(rec["k0"]),
            "slow": {"rollout": mean_slow},
        }
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_label": str(model_label), "shots": shots_map}, out_p)
    return out_p


def run_eval_sphys_mode(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate a saved transfer checkpoint on ``v4_eval_rollout.py`` + optional Rigor export."""
    scripts_mast_dir = Path(__file__).resolve().parent
    if str(scripts_mast_dir) not in sys.path:
        sys.path.insert(0, str(scripts_mast_dir))
    import v4_eval_rollout

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, doc = load_transfer_checkpoint(args.transfer_ckpt, device=device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shots_list: list[int] | None = None
    if args.shots_json and Path(args.shots_json).is_file():
        sdoc = json.loads(Path(args.shots_json).read_text(encoding="utf-8"))
        raw_s = sdoc["shots"] if isinstance(sdoc, Mapping) and "shots" in sdoc else sdoc
        shots_list = [int(x) for x in raw_s]

    bundle = v4_eval_rollout.load_v4_model_and_codecs(
        Path(args.transfer_ckpt),
        cache_dir=Path(args.cache_dir),
        device=device,
        model_override=model,
        step_override=int(doc.get("step", 0)),
    )
    def _persist_rollouts_before_score(recs: list[dict[str, Any]]) -> None:
        if args.export_rollouts_pt:
            lbl = f"{doc.get('arm', 'transfer')}_s{doc.get('seed', 0)}"
            export_records_for_rigor_suite(recs, Path(args.export_rollouts_pt), model_label=lbl)

    per_mod_gumbel = v4_eval_rollout.resolve_per_modality_gumbel_v4(3.0)
    scorecard, records, _bundle = v4_eval_rollout.evaluate_rollout_cohort_v4(
        Path(args.transfer_ckpt),
        shots=shots_list,
        split="val",
        cache_dir=Path(args.cache_dir),
        n_shots=int(args.n_sphys_shots),
        n_seeds=int(args.n_sphys_seeds),
        gumbel=per_mod_gumbel,
        teacher_forced=bool(int(args.teacher_forced_eval)),
        device=device,
        bundle=bundle,
        return_records=True,
        pre_score_hook=_persist_rollouts_before_score if args.export_rollouts_pt else None,
    )
    (out_dir / "scorecard.json").write_text(
        json.dumps(scorecard, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return scorecard


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp G: Unconfounded Data-Sovereign DIII-D -> MAST Transfer & 3-Way Isometry Audit"
    )
    p.add_argument("--mode", choices=("train", "eval_sphys", "isometry"), default="train")
    p.add_argument("--arm", choices=VALID_ARMS, default="d3d_frozen_trunk")
    p.add_argument("--d3d_ckpt", type=str, default=str(DEFAULT_D3D_CKPT))
    p.add_argument("--cache_dir", type=str, default=str(DEFAULT_V4_CACHE_DIR))
    p.add_argument(
        "--exclude_modalities",
        type=str,
        default="",
        help="Comma-separated modality names to exclude at load time (zero re-caching)",
    )
    p.add_argument(
        "--fsq_io_mode",
        choices=("flat", "factorized", "factorized_no_cam"),
        default="flat",
        help="FSQ input/output parameterization (flat=1000-way, factorized=4-axis AR, factorized_no_cam=4-axis except video)",
    )
    p.add_argument("--out_dir", type=str, default=str(DEFAULT_V4_RUNS_DIR / "d3d_frozen_trunk"))

    # Architecture (defaults match nc1/IGNITE-v4 838M: depth=48, d=1024, H=16)
    p.add_argument("--depth", type=int, default=48)
    p.add_argument("--d_model", type=int, default=1024)
    p.add_argument("--n_heads", type=int, default=16)
    p.add_argument("--ffn_mult", type=int, default=4)
    p.add_argument("--max_frames", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--grad_ckpt", choices=("none", "full"), default="full")
    p.add_argument("--act_cross_attn", type=int, default=1)
    p.add_argument("--use_term_head", type=int, default=1)
    p.add_argument("--use_io_proj", type=int, default=1)

    # Training & epoch/compute-matched budgets
    p.add_argument("--train_shots", type=int, default=0, help="0 = full train split; else 100/500/2000")
    p.add_argument("--window_frames", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--accum_steps", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--max_epochs", type=int, default=0, help=">0 caps/sets total steps by epoch budget")
    p.add_argument("--early_stop_patience", type=int, default=0, help=">0 stops after N non-improving gen_loss evals")
    p.add_argument("--warmup_steps", type=int, default=150)
    p.add_argument("--adapter_lr", type=float, default=3e-4)
    p.add_argument("--trunk_lr", type=float, default=1e-4)
    p.add_argument(
        "--adapter_warmup_steps",
        type=int,
        default=0,
        help="LP-FT Stage 1: freeze trunk for first N steps while warming up MAST adapters",
    )
    p.add_argument(
        "--adapter_warmup_lr",
        type=float,
        default=1e-3,
        help="Peak LR for MAST adapters during LP-FT Stage 1 (--adapter_warmup_steps > 0)",
    )
    p.add_argument(
        "--trunk_lr_mult",
        type=float,
        default=0.0,
        help="If >0, sets Stage-2 trunk LR = adapter_lr * trunk_lr_mult (e.g. 0.15 for LP-FT)",
    )
    p.add_argument(
        "--trunk_lora_rank",
        type=int,
        default=0,
        help="If >0, freeze base trunk weights and wrap trunk Linear layers with rank-R LoRA",
    )
    p.add_argument(
        "--trunk_lora_alpha",
        type=float,
        default=0.0,
        help="LoRA scaling alpha (<=0 defaults to 2 * trunk_lora_rank)",
    )
    p.add_argument(
        "--trunk_lora_dropout",
        type=float,
        default=0.05,
        help="Dropout applied to LoRA branch input",
    )
    p.add_argument(
        "--adapter_init",
        choices=("default", "portkey", "scale_matched_random"),
        default="default",
        help="Adapter initialization & interface mode (portkey = DIII-D subspace/norm/temporal + ConformalPlatosKey + REG)",
    )
    p.add_argument(
        "--n_reg_tokens",
        type=int,
        default=-1,
        help="Chronos-2 REG sink tokens per frame (-1 = auto: 4 for portkey/scale_matched_random, 0 for default)",
    )
    p.add_argument("--ss_prob", type=float, default=0.0, help="Scheduled sampling microbatch probability (0=disabled)")
    p.add_argument("--ss_final_frac", type=float, default=0.0, help="Scheduled sampling final context replacement fraction")
    p.add_argument("--ss_ramp_steps", type=int, default=500, help="Scheduled sampling linear ramp steps")
    p.add_argument(
        "--teacher_forced_eval",
        type=int,
        default=0,
        help="If 1 in eval_sphys, feed true history frames back to KV-cache at every step (diagnostic)",
    )
    p.add_argument(
        "--platos_key_rank_rot",
        type=int,
        default=64,
        help="Skew-symmetric rotation rank for ConformalPlatosKey",
    )
    p.add_argument(
        "--platos_key_rank_shear",
        type=int,
        default=32,
        help="Low-rank shear rank for ConformalPlatosKey",
    )
    p.add_argument(
        "--portkey_variant",
        choices=portkey_transfer.VALID_PORTKEY_VARIANTS,
        default="base",
        help="Optional zero-init geometric/equivariant stem on top of PortKey",
    )
    p.add_argument(
        "--p_consec_block_mask",
        type=float,
        default=0.0,
        help="Poseidon all2all consecutive-block causal masking probability on train_collator",
    )
    p.add_argument(
        "--p_full_target_mask",
        type=float,
        default=0.0,
        help="Full target-frame masking probability on train_collator",
    )
    p.add_argument(
        "--frame_embed_init",
        choices=("default", "fourier_orth"),
        default="default",
        help="Temporal frame_embed initialization (fourier_orth = multi-scale sinusoidal orthogonal to DIII-D V_32)",
    )
    p.add_argument(
        "--temporal_early_lr_mult",
        type=float,
        default=1.0,
        help="Differential LR multiplier for blocks.{0..5}.{temporal,tn}.* (Aurora early-temporal unbinding)",
    )
    p.add_argument(
        "--p_hist_denoise",
        type=float,
        default=0.0,
        help="DPOT history-token denoising batch probability (perturbs visible seed frames t < k0)",
    )
    p.add_argument(
        "--p_hist_denoise_tok",
        type=float,
        default=0.10,
        help="Fraction of visible seed tokens perturbed when DPOT history denoising fires",
    )
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--term_loss_weight", type=float, default=0.1)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--max_val_batches", type=int, default=128, help=">=128 batches (>=256 random val shots); 0 = all")
    p.add_argument("--preload_ram", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    # --mode eval_sphys
    p.add_argument("--transfer_ckpt", type=str, default="")
    p.add_argument("--n_sphys_shots", type=int, default=24)
    p.add_argument("--n_sphys_seeds", type=int, default=4)
    p.add_argument("--shots_json", type=str, default="", help="Optional frozen cohort JSON (e.g. val_report_cohort.json)")
    p.add_argument("--export_rollouts_pt", type=str, default="", help="Export decoded_rollouts_simbench.pt for v3_rigor_eval_suite.py")

    # --mode isometry (3-way shot-level split + control baselines)
    p.add_argument("--native_v4_ckpt", type=str, default="")
    p.add_argument("--control_ckpts", type=str, default="", help="Comma-separated label=path control checkpoints")
    p.add_argument("--d3d_layers", type=str, default="", help="Comma-separated DIII-D trunk layer indices")
    p.add_argument("--mast_layers", type=str, default="", help="Comma-separated native MAST v4 layer indices")
    p.add_argument("--max_val_shots", type=int, default=0, help="0 = use all val shots for 3-way split")
    p.add_argument("--max_fit_frames", type=int, default=4096)
    p.add_argument("--max_select_frames", type=int, default=2048)
    p.add_argument("--max_eval_frames", type=int, default=2048)
    p.add_argument("--ridge_alpha", type=float, default=10.0)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.mode == "train":
        run_train_mode(args)
    elif args.mode == "eval_sphys":
        if not args.transfer_ckpt:
            raise ValueError("--mode eval_sphys requires --transfer_ckpt")
        run_eval_sphys_mode(args)
    elif args.mode == "isometry":
        if not args.transfer_ckpt or not args.native_v4_ckpt:
            raise ValueError("--mode isometry requires --transfer_ckpt and --native_v4_ckpt")
        run_isometry_mode(args)


if __name__ == "__main__":
    main()
