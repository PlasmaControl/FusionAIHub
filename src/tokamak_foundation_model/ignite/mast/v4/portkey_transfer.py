"""PortKey: Subspace-Aligned, Norm-Matched Cross-Reactor Transfer Interface (DIII-D -> MAST).

Fixes the 4 mechanistic bottlenecks discovered in ``nc1/IGNITE-v4`` (DIII-D 838M):
  1. 41x residual-stream norm collapse at Block 0 (DIII-D ||x_0||_2 ~= 52 vs naive 1.28).
  2. Ultra-sharp low-rank trunk input/output/actuator ports (r90 = 94 spatial, r90 = 33 actuator).
  3. Discarded temporal coordinate basis (``frame_embed`` is the sole temporal position signal).
  4. Physical 15-modality homology between DIII-D and MAST diagnostics.

Components:
  - ``ConformalPlatosKey``: exact Woodbury-Cayley conformal orthogonal rotation + low-rank shear
    ``W_key = exp(log_s) * R_orth + U V^T`` (exact identity at init, ~197K params at d=1024).
  - ``apply_portkey_init``: transfers ``frame_embed``, homologous ``modality_embed`` / ``[MASK]`` /
    1D-resampled ``pos_embed``, SVD subspace-aligned ``code_embed`` & ``heads`` (with 32-D
    Fourier-ordinal basis for 256-bin ``ordered_soft`` channels), and rank-33 ``act_embed``.
  - ``apply_scale_matched_random_init``: matched-norm random-subspace control.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .fsq_factorized import FactorizedFSQEmbed, FactorizedFSQHead

D3D_CANONICAL_MODALITIES: tuple[str, ...] = (
    "ece",
    "bes",
    "mhr",
    "co2",
    "mirnov",
    "tangtv_lower",
    "tangtv_upper",
    "ts_core_density",
    "ts_core_temp",
    "ts_tangential_density",
    "ts_tangential_temp",
    "cer_ti",
    "cer_rot",
    "mse",
    "filterscopes",
)

# Physical diagnostic homology: MAST v4 / FPP modality -> tuple of DIII-D parent modalities.
MAST_TO_D3D_HOMOLOGY: dict[str, tuple[str, ...]] = {
    "mirnov_omv": ("mirnov",),
    "mirnov_cc": ("mirnov", "mhr"),
    "camera_rgb": ("tangtv_lower", "tangtv_upper"),
    "camera_rgb_rbb": ("tangtv_lower", "tangtv_upper"),
    "camera_rgb_stats": ("tangtv_lower", "tangtv_upper"),
    "thomson_te": ("ts_core_temp", "ts_tangential_temp"),
    "thomson_ne": ("ts_core_density", "ts_tangential_density", "co2"),
    "interferometer": ("co2",),
    "cxrs": ("cer_ti", "cer_rot"),
    "dalpha": ("filterscopes",),
    "bolometer": ("filterscopes",),
    "sxr_upper": ("ece", "mhr"),
    "sxr_lower": ("ece", "mhr"),
    "sxr_tangential": ("ece", "mhr"),
    "sxr_level_stats": ("ece", "mhr"),
    "sxr_upper_rms": ("ece", "mhr"),
    "sxr_lower_rms": ("ece", "mhr"),
    "sxr_tangential_rms": ("ece", "mhr"),
    "efit_scalars": ("mse",),
    "efit_shape_psi": ("mse",),
    "efit_psi_grid": ("mse",),
    "eq_profiles": ("mse",),
    "magnetics_slow": ("mse",),
    "summary_extra": ("mse",),
    "actuators_out": ("ts_core_temp", "mse", "cer_ti"),
}

VALID_PORTKEY_VARIANTS: tuple[str, ...] = (
    "base",
    "transolver",
    "so2_geom",
    "relrep",
    "upt_perceiver",
)

# Target DIII-D interface scale statistics from nc1/IGNITE-v4 (step 21200).
TARGET_FRAME_EMBED_STD: float = 0.7792
TARGET_MODALITY_NORM: float = 26.45
TARGET_MASK_NORM: float = 25.17
TARGET_POS_EMBED_STD: float = 0.85
TARGET_CODE_EMBED_STD: float = 0.83
TARGET_HEAD_WEIGHT_STD: float = 0.125
TARGET_ACT_EMBED_STD: float = 0.158
TARGET_REG_TOKEN_NORM: float = 26.0


class ConformalPlatosKey(nn.Module):
    """Conformal orthogonal rotation + low-rank shear: ``exp(log_s) * R_orth(x) + U (V^T x)``.

    ``R_orth = (I - 0.5 S)^{-1} (I + 0.5 S)`` is the exact Cayley transform of the low-rank
    skew-symmetric generator ``S = A B^T - B A^T`` (``A, B in R^{d x rank_rot}``), applied in
    ``O(d * rank_rot)`` via Sherman-Morrison-Woodbury without materializing ``d x d`` matrices.

    At initialization (``log_s = 0, B = 0, V = 0``):
      - ``ConformalPlatosKey(x) == x`` identically to machine precision.
      - Gradients wrt ``B`` and ``V`` are non-zero at step 0 (``A`` and ``U`` are non-zero).
      - Parameter count at ``d = 1024, rank_rot = 64, rank_shear = 32`` is ``196,609`` (~197K).
    """

    def __init__(
        self,
        d_model: int,
        *,
        rank_rot: int = 64,
        rank_shear: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rank_rot = int(min(rank_rot, d_model))
        self.rank_shear = int(min(rank_shear, d_model))

        self.log_s = nn.Parameter(torch.zeros(()))
        self.rot_A = nn.Parameter(torch.empty(self.d_model, self.rank_rot))
        self.rot_B = nn.Parameter(torch.zeros(self.d_model, self.rank_rot))
        self.shear_U = nn.Parameter(torch.empty(self.d_model, self.rank_shear))
        self.shear_V = nn.Parameter(torch.zeros(self.d_model, self.rank_shear))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(max(1, self.d_model))
        nn.init.zeros_(self.log_s)
        nn.init.normal_(self.rot_A, mean=0.0, std=inv_sqrt_d)
        nn.init.zeros_(self.rot_B)
        nn.init.normal_(self.shear_U, mean=0.0, std=inv_sqrt_d)
        nn.init.zeros_(self.shear_V)

    def _apply_orthogonal(self, x: Tensor) -> Tensor:
        """Apply exact Cayley orthogonal matrix ``R_orth`` in strict FP32 (autocast-disabled)."""
        if self.rank_rot <= 0:
            return x
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            a = self.rot_A.float()
            b = self.rot_B.float()
            # S = A B^T - B A^T = M N^T with M = [A, -B], N = [B, A] in R^{d x 2r}
            m = torch.cat([a, -b], dim=1)
            n = torch.cat([b, a], dim=1)
            r2 = m.shape[1]
            eye = torch.eye(r2, device=x.device, dtype=torch.float32)
            # (I - 0.5 N^T M) is always well-conditioned because N^T M has purely imaginary spectrum
            k_mat = eye - 0.5 * (n.transpose(0, 1) @ m)
            # Project x: (..., d) @ (d, 2r) -> (..., 2r)
            nt_x = xf @ n
            flat_nt_x = nt_x.reshape(-1, r2).transpose(0, 1)  # (2r, N_elems)
            solved = torch.linalg.solve(k_mat, flat_nt_x).transpose(0, 1).reshape_as(nt_x)
            r_x = xf + (solved @ m.transpose(0, 1))
        return r_x.to(orig_dtype)

    def forward(self, x: Tensor) -> Tensor:
        r_x = self._apply_orthogonal(x)
        scale = torch.exp(self.log_s.float()).to(x.dtype)
        out = scale * r_x
        if self.rank_shear > 0:
            shear = (x @ self.shear_V.to(x.dtype)) @ self.shear_U.to(x.dtype).transpose(0, 1)
            out = out + shear
        return out


def _fourier_ordinal_basis(n_bins: int, dim: int) -> Tensor:
    """Deterministic ``(n_bins, dim)`` Fourier-ordinal basis over ``[0, 1]``."""
    u = torch.linspace(0.0, 1.0, steps=int(n_bins), dtype=torch.float32)
    n_harm = max(1, int(dim) // 2)
    cols: list[Tensor] = []
    for k in range(1, n_harm + 1):
        ang = math.pi * float(k) * u
        cols.append(torch.cos(ang))
        cols.append(torch.sin(ang))
    phi = torch.stack(cols, dim=1)[:, :dim]
    # Standardize columns to zero mean, unit variance
    phi = phi - phi.mean(dim=0, keepdim=True)
    col_std = phi.std(dim=0, keepdim=True).clamp_min(1e-6)
    return phi / col_std


def _resample_pos_embed(src: Tensor, target_len: int) -> Tensor:
    """1D linear interpolation of ``(S_src, d)`` position embeddings to ``(target_len, d)``."""
    src_f = src.float()
    s_src, d = int(src_f.shape[0]), int(src_f.shape[1])
    if s_src == target_len:
        return src_f.clone()
    if s_src == 1:
        return src_f.expand(target_len, d).clone()
    # (1, d, S_src) -> (1, d, target_len) -> (target_len, d)
    t = src_f.transpose(0, 1).unsqueeze(0)
    if target_len == 1:
        return src_f.mean(dim=0, keepdim=True)
    out = F.interpolate(t, size=target_len, mode="linear", align_corners=True)
    return out.squeeze(0).transpose(0, 1).contiguous()


def _scale_to_std(x: Tensor, target_std: float) -> Tensor:
    cur = float(x.float().std().item())
    if cur < 1e-8:
        return x
    return x * (float(target_std) / cur)


def _renorm_vec(v: Tensor, target_norm: float) -> Tensor:
    cur = float(v.float().norm().item())
    if cur < 1e-8:
        return v
    return v * (float(target_norm) / cur)


def _extract_d3d_interface_tensors(ckpt_path: str | Path) -> dict[str, Any]:
    """Load only the DIII-D interface tensors (``tok.*``, ``act_embed.*``, modality list)."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt) if isinstance(ckpt, Mapping) else ckpt

    def _strip(k: str) -> str:
        for pfx in ("_orig_mod.", "module.", "backbone."):
            if k.startswith(pfx):
                k = k[len(pfx) :]
        return k

    clean: dict[str, Tensor] = {}
    for k, v in sd.items():
        ck = _strip(str(k))
        if ck.startswith("tok.") or ck.startswith("act_embed."):
            clean[ck] = v.detach().float().cpu()

    raw_mods = ckpt.get("modalities") if isinstance(ckpt, Mapping) else None
    if isinstance(raw_mods, (list, tuple)) and raw_mods:
        d3d_mods = tuple(str(m[0]) if isinstance(m, (list, tuple)) else str(m) for m in raw_mods)
    else:
        d3d_mods = D3D_CANONICAL_MODALITIES

    return {"tensors": clean, "modalities": d3d_mods}


def _top_right_singular_vectors(mat: Tensor, rank: int) -> Tensor:
    """Compute top-``rank`` right singular vectors ``V_r in R^{d x rank}`` of ``mat (N, d)``."""
    m = mat.float()
    r = int(min(rank, m.shape[0], m.shape[1]))
    _u, _s, vh = torch.linalg.svd(m, full_matrices=False)
    return vh[:r].transpose(0, 1).contiguous()  # (d, r)


def _random_orthonormal_basis(d: int, rank: int, gen: torch.Generator) -> Tensor:
    r = int(min(rank, d))
    z = torch.randn(d, r, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(z, mode="reduced")
    return q[:, :r].contiguous()


def _init_reg_tokens(reg_tokens: Tensor, target_norm: float, gen: torch.Generator) -> None:
    z = torch.randn(reg_tokens.shape, generator=gen, dtype=torch.float32)
    norms = z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    z = z / norms * float(target_norm)
    reg_tokens.data.copy_(z.to(device=reg_tokens.device, dtype=reg_tokens.dtype))


@torch.no_grad()
def apply_portkey_init(
    model: nn.Module,
    d3d_ckpt_path: str | Path,
    *,
    seed: int = 0,
    rank_fsq: int = 128,
    rank_ordered: int = 32,
    rank_act: int = 33,
) -> dict[str, Any]:
    """Initialize MAST transfer model interfaces from DIII-D ``nc1/IGNITE-v4`` ports."""
    iface = _extract_d3d_interface_tensors(d3d_ckpt_path)
    tmap: dict[str, Tensor] = iface["tensors"]
    d3d_mods: tuple[str, ...] = iface["modalities"]
    d3d_mod_idx = {m: i for i, m in enumerate(d3d_mods)}

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 42421)
    d_model = int(model.cfg.d_model)
    device = model.frame_embed.weight.device
    dtype = model.frame_embed.weight.dtype

    # 1. Pretrained temporal basis (frame_embed)
    d3d_fe = tmap["tok.frame_embed.weight"]  # (100, d)
    n_src_f = int(d3d_fe.shape[0])
    n_dst_f = int(model.frame_embed.weight.shape[0])
    n_copy = min(n_src_f, n_dst_f)
    fe_new = torch.empty(n_dst_f, d_model, dtype=torch.float32)
    fe_new[:n_copy].copy_(d3d_fe[:n_copy])
    if n_dst_f > n_copy:
        # Smoothly extrapolate beyond frame 100 using mean recent drift + small damped noise,
        # then re-scale each extrapolated frame to match DIII-D per-frame L2 norm.
        last = d3d_fe[n_copy - 1]
        vel = (d3d_fe[n_copy - 1] - d3d_fe[max(0, n_copy - 5)]) / float(max(1, min(4, n_copy - 1)))
        ref_norm = float(d3d_fe.norm(dim=-1).mean().item())
        for idx in range(n_copy, n_dst_f):
            dt = float(idx - (n_copy - 1))
            damp = math.exp(-0.02 * dt)
            v = last + (dt * damp) * vel + 0.05 * torch.randn(d_model, generator=gen)
            fe_new[idx] = _renorm_vec(v, ref_norm)
    model.frame_embed.weight.data.copy_(fe_new.to(device=device, dtype=dtype))

    # 2. Homologous modality_embed, [MASK], 1D-resampled pos_embed, and subspace code_embed / heads
    d3d_me = tmap["tok.modality_embed.weight"]  # (15, d)
    svd_cache_code: dict[tuple[str, ...], Tensor] = {}
    svd_cache_head: dict[tuple[str, ...], Tensor] = {}

    for m_idx, spec in enumerate(model.cfg.modalities):
        m_name = spec.name
        parents_raw = MAST_TO_D3D_HOMOLOGY.get(m_name, ("mse",))
        parents = tuple(p for p in parents_raw if p in d3d_mod_idx and f"tok.code_embed.{p}.weight" in tmap)
        if not parents:
            parents = (d3d_mods[0],)

        # 2a. modality_embed (norm = 26.45)
        me_vec = torch.stack([d3d_me[d3d_mod_idx[p]] for p in parents], dim=0).mean(dim=0)
        me_vec = _renorm_vec(me_vec, TARGET_MODALITY_NORM)
        model.tok.modality_embed.weight.data[m_idx].copy_(me_vec.to(device=device, dtype=dtype))

        # 2b. [MASK] token (norm = 25.17)
        mask_vec = torch.stack(
            [tmap[f"tok.code_embed.{p}.weight"][-1] for p in parents], dim=0
        ).mean(dim=0)
        mask_vec = _renorm_vec(mask_vec, TARGET_MASK_NORM)
        model.tok.code_embed[m_name].weight.data[spec.mask_id].copy_(
            mask_vec.to(device=device, dtype=dtype)
        )

        # 2c. 1D-resampled pos_embed (std = 0.85)
        pos_parts = [
            _resample_pos_embed(tmap[f"tok.pos_embed.{p}.weight"], spec.n_tok) for p in parents
        ]
        pos_avg = _scale_to_std(torch.stack(pos_parts, dim=0).mean(dim=0), TARGET_POS_EMBED_STD)
        model.tok.pos_embed[m_name].weight.data.copy_(pos_avg.to(device=device, dtype=dtype))

        # 3. Subspace-aligned code_embed[:V] & heads[:V]
        if parents not in svd_cache_code:
            c_stack = torch.cat([tmap[f"tok.code_embed.{p}.weight"][:-1] for p in parents], dim=0)
            h_stack = torch.cat([tmap[f"tok.heads.{p}.weight"] for p in parents], dim=0)
            max_r = max(rank_fsq, rank_ordered)
            svd_cache_code[parents] = _top_right_singular_vectors(c_stack, max_r)
            svd_cache_head[parents] = _top_right_singular_vectors(h_stack, max_r)

        v_code = svd_cache_code[parents]
        v_head = svd_cache_head[parents]
        vocab = int(spec.codebook_size)

        if spec.ordered_soft:
            r = min(rank_ordered, v_code.shape[1], v_head.shape[1])
            phi = _fourier_ordinal_basis(vocab, r)  # (256, r)
            code_w = _scale_to_std(phi @ v_code[:, :r].transpose(0, 1), TARGET_CODE_EMBED_STD)
            head_w = _scale_to_std(phi @ v_head[:, :r].transpose(0, 1), TARGET_HEAD_WEIGHT_STD)
        else:
            r = min(rank_fsq, v_code.shape[1], v_head.shape[1])
            z_c = torch.randn(vocab, r, generator=gen, dtype=torch.float32)
            z_h = torch.randn(vocab, r, generator=gen, dtype=torch.float32)
            code_w = _scale_to_std(z_c @ v_code[:, :r].transpose(0, 1), TARGET_CODE_EMBED_STD)
            head_w = _scale_to_std(z_h @ v_head[:, :r].transpose(0, 1), TARGET_HEAD_WEIGHT_STD)

        model.tok.code_embed[m_name].weight.data[:vocab].copy_(code_w.to(device=device, dtype=dtype))
        model.tok.heads[m_name].weight.data.copy_(head_w.to(device=device, dtype=dtype))
        if model.tok.heads[m_name].bias is not None:
            model.tok.heads[m_name].bias.data.zero_()

    # 4. Rank-33 DIII-D actuator port (act_embed)
    d3d_act_w = tmap["act_embed.weight"]  # (1024, 88)
    d3d_act_b = tmap["act_embed.bias"]  # (1024,)
    u_act, _s_act, _vh_act = torch.linalg.svd(d3d_act_w, full_matrices=False)
    r_act = min(rank_act, u_act.shape[1])
    u_r = u_act[:, :r_act]  # (1024, 33)
    d_act_mast = int(model.act_embed.weight.shape[1])
    coeff = torch.randn(r_act, d_act_mast, generator=gen, dtype=torch.float32)
    # Match output std = 0.158 for unit-variance actuators (invariant to d_act_mast)
    act_w = _scale_to_std(u_r @ coeff, TARGET_ACT_EMBED_STD / math.sqrt(max(1, d_act_mast)))
    model.act_embed.weight.data.copy_(act_w.to(device=device, dtype=dtype))
    if model.act_embed.bias is not None:
        model.act_embed.bias.data.copy_(d3d_act_b.to(device=device, dtype=dtype))

    # 5. Reset ConformalPlatosKey to exact identity and init REG tokens (norm = 26.0)
    for proj_name in ("input_proj", "output_proj"):
        proj = getattr(model, proj_name, None)
        if isinstance(proj, ConformalPlatosKey):
            proj.reset_parameters()
    if getattr(model, "reg_tokens", None) is not None:
        _init_reg_tokens(model.reg_tokens, TARGET_REG_TOKEN_NORM, gen)

    return {
        "adapter_init": "portkey",
        "d3d_ckpt": str(d3d_ckpt_path),
        "n_modalities_mapped": len(model.cfg.modalities),
        "rank_fsq": int(rank_fsq),
        "rank_ordered": int(rank_ordered),
        "rank_act": int(r_act),
        "n_reg_tokens": int(getattr(model, "n_reg_tokens", 0)),
    }


@torch.no_grad()
def apply_scale_matched_random_init(
    model: nn.Module,
    *,
    seed: int = 0,
    rank_fsq: int = 128,
    rank_ordered: int = 32,
    rank_act: int = 33,
) -> dict[str, Any]:
    """Scale-matched random-subspace control (identical norms to PortKey, random subspaces/frames)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77177)
    d_model = int(model.cfg.d_model)
    device = model.frame_embed.weight.device
    dtype = model.frame_embed.weight.dtype

    # Random frame_embed at exact DIII-D std = 0.7792
    fe_rand = _scale_to_std(
        torch.randn(model.frame_embed.weight.shape, generator=gen, dtype=torch.float32),
        TARGET_FRAME_EMBED_STD,
    )
    model.frame_embed.weight.data.copy_(fe_rand.to(device=device, dtype=dtype))

    for m_idx, spec in enumerate(model.cfg.modalities):
        m_name = spec.name
        vocab = int(spec.codebook_size)

        me_vec = _renorm_vec(torch.randn(d_model, generator=gen, dtype=torch.float32), TARGET_MODALITY_NORM)
        model.tok.modality_embed.weight.data[m_idx].copy_(me_vec.to(device=device, dtype=dtype))

        mask_vec = _renorm_vec(torch.randn(d_model, generator=gen, dtype=torch.float32), TARGET_MASK_NORM)
        pos_w = _scale_to_std(
            torch.randn(spec.n_tok, d_model, generator=gen, dtype=torch.float32),
            TARGET_POS_EMBED_STD,
        )
        model.tok.pos_embed[m_name].weight.data.copy_(pos_w.to(device=device, dtype=dtype))

        ce_mod = model.tok.code_embed[m_name]
        hd_mod = model.tok.heads[m_name]
        if isinstance(ce_mod, FactorizedFSQEmbed):
            # Scale 4 axis embeddings + 4D coord_proj so E(c) matches TARGET_CODE_EMBED_STD
            n_terms = len(ce_mod.axis_embeds) + 1
            axis_std = TARGET_CODE_EMBED_STD / math.sqrt(float(n_terms))
            for ae in ce_mod.axis_embeds:
                aw = _scale_to_std(
                    torch.randn(ae.weight.shape, generator=gen, dtype=torch.float32), axis_std
                )
                ae.weight.data.copy_(aw.to(device=device, dtype=dtype))
            cw = _scale_to_std(
                torch.randn(ce_mod.coord_proj.weight.shape, generator=gen, dtype=torch.float32),
                axis_std / math.sqrt(float(len(ce_mod.levels))),
            )
            ce_mod.coord_proj.weight.data.copy_(cw.to(device=device, dtype=dtype))
            sp_idx = max(0, min(spec.mask_id - ce_mod.n_codes, ce_mod.special_embed.num_embeddings - 1))
            for si in range(ce_mod.special_embed.num_embeddings):
                sv = mask_vec if si == sp_idx else _renorm_vec(
                    torch.randn(d_model, generator=gen, dtype=torch.float32), TARGET_MASK_NORM
                )
                ce_mod.special_embed.weight.data[si].copy_(sv.to(device=device, dtype=dtype))
            if isinstance(hd_mod, FactorizedFSQHead):
                for h_mod in hd_mod.heads:
                    for sub in h_mod.modules():
                        if isinstance(sub, nn.Linear):
                            hw = _scale_to_std(
                                torch.randn(sub.weight.shape, generator=gen, dtype=torch.float32),
                                TARGET_HEAD_WEIGHT_STD,
                            )
                            sub.weight.data.copy_(hw.to(device=device, dtype=dtype))
                            if sub.bias is not None:
                                sub.bias.data.zero_()
                for cond_e in hd_mod.cond_embeds:
                    ew = _scale_to_std(
                        torch.randn(cond_e.weight.shape, generator=gen, dtype=torch.float32), 0.02
                    )
                    cond_e.weight.data.copy_(ew.to(device=device, dtype=dtype))
            continue

        ce_mod.weight.data[spec.mask_id].copy_(mask_vec.to(device=device, dtype=dtype))

        r = rank_ordered if spec.ordered_soft else rank_fsq
        q_code = _random_orthonormal_basis(d_model, r, gen)
        q_head = _random_orthonormal_basis(d_model, r, gen)
        if spec.ordered_soft:
            phi = _fourier_ordinal_basis(vocab, q_code.shape[1])
            code_w = _scale_to_std(phi @ q_code.transpose(0, 1), TARGET_CODE_EMBED_STD)
            head_w = _scale_to_std(phi @ q_head.transpose(0, 1), TARGET_HEAD_WEIGHT_STD)
        else:
            z_c = torch.randn(vocab, q_code.shape[1], generator=gen, dtype=torch.float32)
            z_h = torch.randn(vocab, q_head.shape[1], generator=gen, dtype=torch.float32)
            code_w = _scale_to_std(z_c @ q_code.transpose(0, 1), TARGET_CODE_EMBED_STD)
            head_w = _scale_to_std(z_h @ q_head.transpose(0, 1), TARGET_HEAD_WEIGHT_STD)

        ce_mod.weight.data[:vocab].copy_(code_w.to(device=device, dtype=dtype))
        hd_mod.weight.data.copy_(head_w.to(device=device, dtype=dtype))
        if hd_mod.bias is not None:
            hd_mod.bias.data.zero_()

    # Random rank-33 actuator port at std = 0.158, zero bias
    q_act = _random_orthonormal_basis(d_model, rank_act, gen)
    d_act_mast = int(model.act_embed.weight.shape[1])
    coeff = torch.randn(q_act.shape[1], d_act_mast, generator=gen, dtype=torch.float32)
    act_w = _scale_to_std(q_act @ coeff, TARGET_ACT_EMBED_STD / math.sqrt(max(1, d_act_mast)))
    model.act_embed.weight.data.copy_(act_w.to(device=device, dtype=dtype))
    if model.act_embed.bias is not None:
        model.act_embed.bias.data.zero_()

    for proj_name in ("input_proj", "output_proj"):
        proj = getattr(model, proj_name, None)
        if isinstance(proj, ConformalPlatosKey):
            proj.reset_parameters()
    if getattr(model, "reg_tokens", None) is not None:
        _init_reg_tokens(model.reg_tokens, TARGET_REG_TOKEN_NORM, gen)

    return {
        "adapter_init": "scale_matched_random",
        "n_modalities_mapped": len(model.cfg.modalities),
        "rank_fsq": int(rank_fsq),
        "rank_ordered": int(rank_ordered),
        "rank_act": int(rank_act),
        "n_reg_tokens": int(getattr(model, "n_reg_tokens", 0)),
    }


def is_portkey_anchor_param(name: str) -> bool:
    """Return True for transferred PortKey anchor params that should use weight_decay=0.0."""
    return (
        name.startswith("frame_embed.")
        or name.startswith("tok.modality_embed.")
        or name == "reg_tokens"
        or name.endswith(".log_s")
    )


# ---------------------------------------------------------------------------
# 4 Geometric / Equivariant PortKey Stems (Zero-Init Residual Gates)
# ---------------------------------------------------------------------------


class TransolverSliceStem(nn.Module):
    """O(N) Physics-Attention slicing into M=16 learnable physical-regime slices (zero-init gate)."""

    def __init__(self, d_model: int, *, n_slices: int = 16, n_heads: int = 8) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_slices = int(n_slices)
        self.n_heads = int(n_heads if d_model % n_heads == 0 else max(1, math.gcd(d_model, n_heads)))
        self.head_dim = self.d_model // self.n_heads

        self.ln_in = nn.LayerNorm(self.d_model)
        self.slice_proj = nn.Linear(self.d_model, self.n_slices)
        self.ln_slice = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor) -> Tensor:
        b, f_len, n_tok, d = x.shape
        h = self.ln_in(x)
        # Soft slice assignment in FP32 for numerical stability under BF16 autocast
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w = F.softmax(self.slice_proj(h).float(), dim=-1)  # (B, F, N, M)
            denom = w.sum(dim=-2, keepdim=True).transpose(-1, -2).clamp_min(1e-5)  # (B, F, M, 1)
            s_tok = (w.transpose(-1, -2) @ h.float()) / denom  # (B, F, M, D)
        s_tok = self.ln_slice(s_tok.to(x.dtype))

        bf = b * f_len
        qkv = self.qkv(s_tok.reshape(bf, self.n_slices, d))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bf, self.n_slices, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bf, self.n_slices, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bf, self.n_slices, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        s_out = self.out_proj(attn.transpose(1, 2).reshape(bf, self.n_slices, d)).view(
            b, f_len, self.n_slices, d
        )
        delta = (w.to(x.dtype) @ s_out)
        return x + self.alpha.to(x.dtype) * delta


def _build_mast_geometry_table(
    modalities: Sequence[Any],
    n_reg_tokens: int,
) -> Tensor:
    """Deterministic (K + N_diag, 12) physical coordinate features: 8 SO(2) harmonics + 4 poloidal/freq."""
    rows: list[Tensor] = []
    if n_reg_tokens > 0:
        rows.append(torch.zeros(n_reg_tokens, 12, dtype=torch.float32))

    for spec in modalities:
        name = str(spec.name)
        n_tok = int(spec.n_tok)
        idx = torch.linspace(0.0, 1.0, steps=max(1, n_tok), dtype=torch.float32)

        phi = torch.zeros(n_tok, dtype=torch.float32)
        r_norm = torch.zeros(n_tok, dtype=torch.float32)
        z_norm = torch.zeros(n_tok, dtype=torch.float32)
        psi_n = torch.full((n_tok,), 0.5, dtype=torch.float32)
        log_f = torch.full((n_tok,), -1.5, dtype=torch.float32)

        if name == "mirnov_omv":
            phi = 2.0 * math.pi * idx
            r_norm.fill_(1.0)
            z_norm.fill_(0.0)
            psi_n.fill_(1.0)
            log_f = -1.0 + 2.0 * idx
        elif name == "mirnov_cc":
            phi = 2.0 * math.pi * idx
            r_norm.fill_(-1.0)
            z_norm = -0.8 + 1.6 * idx
            psi_n.fill_(1.0)
            log_f = -1.0 + 2.0 * idx
        elif name.startswith("camera_rgb"):
            g = max(1, int(round(math.sqrt(n_tok))))
            gy = (torch.arange(n_tok, dtype=torch.float32) // g) / max(1.0, float(g - 1))
            gx = (torch.arange(n_tok, dtype=torch.float32) % g) / max(1.0, float(g - 1))
            r_norm = -1.0 + 2.0 * gx.clamp(0.0, 1.0)
            z_norm = -1.0 + 2.0 * gy.clamp(0.0, 1.0)
            psi_n = (r_norm.pow(2) + z_norm.pow(2)).sqrt().clamp(0.0, 1.0)
            log_f.fill_(-1.5)
        elif name in ("thomson_te", "thomson_ne", "cxrs"):
            r_norm = -0.9 + 1.8 * idx
            z_norm.fill_(0.0)
            psi_n = r_norm.pow(2).clamp(0.0, 1.0)
            log_f.fill_(-2.0)
        elif name.startswith("efit") or name == "eq_profiles":
            psi_n = idx
            r_norm = idx.sqrt()
            log_f.fill_(-2.0)
        elif name.startswith("sxr"):
            r_norm = -0.6 + 1.4 * idx
            z_norm = -0.7 + 1.4 * idx
            psi_n = (0.9 * idx).clamp(0.0, 1.0)
            log_f.fill_(0.5)
        elif name in ("bolometer", "dalpha", "interferometer"):
            z_norm = -1.0 + 2.0 * idx
            psi_n.fill_(0.95)
            log_f.fill_(-1.0)
        else:
            # magnetics_slow, summary_extra, actuators_out
            phi = 2.0 * math.pi * idx
            psi_n.fill_(1.0)
            log_f.fill_(-2.0)

        feats = [
            torch.cos(1.0 * phi),
            torch.sin(1.0 * phi),
            torch.cos(2.0 * phi),
            torch.sin(2.0 * phi),
            torch.cos(3.0 * phi),
            torch.sin(3.0 * phi),
            torch.cos(4.0 * phi),
            torch.sin(4.0 * phi),
            r_norm,
            z_norm,
            psi_n,
            log_f,
        ]
        rows.append(torch.stack(feats, dim=-1))
    return torch.cat(rows, dim=0).contiguous()


class SO2GeometryStem(nn.Module):
    """Toroidal SO(2) circular harmonics + dimensionless poloidal/regime coordinate stem (zero-init gate)."""

    def __init__(self, d_model: int, modalities: Sequence[Any], *, n_reg_tokens: int = 0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        coords = _build_mast_geometry_table(modalities, n_reg_tokens=n_reg_tokens)
        self.register_buffer("geom_coords", coords, persistent=True)
        self.proj = nn.Sequential(
            nn.Linear(12, 128),
            nn.GELU(),
            nn.Linear(128, self.d_model),
            nn.LayerNorm(self.d_model),
        )
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor) -> Tensor:
        g = self.proj(self.geom_coords.to(device=x.device, dtype=x.dtype))  # (N_tot, D)
        g = g * float(TARGET_CODE_EMBED_STD)
        return x + self.alpha.to(x.dtype) * g.view(1, 1, g.shape[0], self.d_model)


class RelativeRepStem(nn.Module):
    """Relative Representations / Anchor Stitching using K=64 frozen DIII-D weight-space anchors."""

    def __init__(self, d_model: int, *, n_anchors: int = 64, seed: int = 0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_anchors = int(n_anchors)
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 64064)
        init_a = _random_orthonormal_basis(self.d_model, self.n_anchors, gen).transpose(0, 1).contiguous()
        self.register_buffer("anchors", init_a, persistent=True)
        self.mlp = nn.Sequential(
            nn.Linear(self.n_anchors, 256),
            nn.GELU(),
            nn.Linear(256, self.d_model),
            nn.LayerNorm(self.d_model),
        )
        self.alpha = nn.Parameter(torch.zeros(()))

    @torch.no_grad()
    def set_anchors_from_d3d(self, d3d_ckpt_path: str | Path) -> None:
        """Extract K=64 deterministic unit anchors from DIII-D modality_embed + code_embed SVD (zero data)."""
        iface = _extract_d3d_interface_tensors(d3d_ckpt_path)
        tmap: dict[str, Tensor] = iface["tensors"]
        d3d_mods: tuple[str, ...] = iface["modalities"]

        parts: list[Tensor] = []
        if "tok.modality_embed.weight" in tmap:
            parts.append(tmap["tok.modality_embed.weight"].float())
        n_have = sum(p.shape[0] for p in parts)
        need = max(0, self.n_anchors - n_have)
        if need > 0:
            c_list = [
                tmap[f"tok.code_embed.{m}.weight"][:-1].float()
                for m in d3d_mods
                if f"tok.code_embed.{m}.weight" in tmap
            ]
            if c_list:
                c_stack = torch.cat(c_list, dim=0)
                v_top = _top_right_singular_vectors(c_stack, need).transpose(0, 1)  # (need, d)
                parts.append(v_top)
        mat = torch.cat(parts, dim=0)[: self.n_anchors]
        if mat.shape[0] < self.n_anchors:
            pad = torch.zeros(self.n_anchors - mat.shape[0], self.d_model, dtype=torch.float32)
            mat = torch.cat([mat, pad], dim=0)
        mat = F.normalize(mat, dim=-1)
        self.anchors.copy_(mat.to(device=self.anchors.device, dtype=self.anchors.dtype))

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xn = F.normalize(x.float(), dim=-1)
            anc = self.anchors.float()
            rel = xn @ anc.transpose(0, 1)  # (B, F, N, K)
        delta = self.mlp(rel.to(x.dtype)) * float(TARGET_CODE_EMBED_STD)
        return x + self.alpha.to(x.dtype) * delta


class UPTPerceiverStem(nn.Module):
    """UPT/HPT irregular-sensor Perceiver cross-attention bottleneck (L=32 latents, zero-init gate)."""

    def __init__(self, d_model: int, *, n_latents: int = 32, n_heads: int = 8) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_latents = int(n_latents)
        self.n_heads = int(n_heads if d_model % n_heads == 0 else max(1, math.gcd(d_model, n_heads)))
        self.head_dim = self.d_model // self.n_heads

        self.latents = nn.Parameter(torch.randn(1, self.n_latents, self.d_model) * 0.02)
        self.ln_x = nn.LayerNorm(self.d_model)
        self.ln_l1 = nn.LayerNorm(self.d_model)
        self.enc_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.enc_kv = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.enc_out = nn.Linear(self.d_model, self.d_model, bias=False)

        self.ln_l2 = nn.LayerNorm(self.d_model)
        self.lat_qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.lat_out = nn.Linear(self.d_model, self.d_model, bias=False)

        self.ln_l3 = nn.LayerNorm(self.d_model)
        self.dec_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.dec_kv = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.dec_out = nn.Linear(self.d_model, self.d_model, bias=False)
        self.alpha = nn.Parameter(torch.zeros(()))

    def _mha(self, q_in: Tensor, kv_in: Tensor, q_proj: nn.Linear, kv_proj: nn.Linear, out_proj: nn.Linear) -> Tensor:
        bf, nq, d = q_in.shape
        nk = kv_in.shape[1]
        q = q_proj(q_in).view(bf, nq, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = kv_proj(kv_in).chunk(2, dim=-1)
        k = k.view(bf, nk, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bf, nk, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return out_proj(out.transpose(1, 2).reshape(bf, nq, d))

    def forward(self, x: Tensor) -> Tensor:
        b, f_len, n_tok, d = x.shape
        bf = b * f_len
        xf = self.ln_x(x).reshape(bf, n_tok, d)
        lat = self.latents.to(device=x.device, dtype=x.dtype).expand(bf, -1, -1)

        # 1. Cross-attention encode: L=32 latents attend to N tokens
        lat = lat + self._mha(self.ln_l1(lat), xf, self.enc_q, self.enc_kv, self.enc_out)
        # 2. Latent self-attention (32 x 32)
        ln2 = self.ln_l2(lat)
        q, k, v = self.lat_qkv(ln2).chunk(3, dim=-1)
        q = q.view(bf, self.n_latents, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bf, self.n_latents, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bf, self.n_latents, self.n_heads, self.head_dim).transpose(1, 2)
        lat = lat + self.lat_out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bf, self.n_latents, d))
        # 3. Cross-attention decode: N tokens attend to L=32 latents
        delta = self._mha(xf, self.ln_l3(lat), self.dec_q, self.dec_kv, self.dec_out).view(b, f_len, n_tok, d)
        return x + self.alpha.to(x.dtype) * delta


def build_portkey_stem(
    variant: str,
    *,
    d_model: int,
    modalities: Sequence[Any],
    n_reg_tokens: int = 0,
    seed: int = 0,
) -> nn.Module | None:
    """Instantiate the optional geometric/equivariant PortKey stem for ``variant``."""
    v = str(variant)
    if v not in VALID_PORTKEY_VARIANTS:
        raise ValueError(f"Unknown portkey_variant {v!r}; expected one of {VALID_PORTKEY_VARIANTS}")
    if v == "base":
        return None
    if v == "transolver":
        return TransolverSliceStem(d_model, n_slices=16, n_heads=8)
    if v == "so2_geom":
        return SO2GeometryStem(d_model, modalities, n_reg_tokens=n_reg_tokens)
    if v == "relrep":
        return RelativeRepStem(d_model, n_anchors=64, seed=seed)
    if v == "upt_perceiver":
        return UPTPerceiverStem(d_model, n_latents=32, n_heads=8)
    raise ValueError(f"Unhandled portkey_variant {v!r}")


# ---------------------------------------------------------------------------
# Temporal Transfer Upgrades: Fourier-Orthogonal frame_embed & DPOT Denoising
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_fourier_orth_frame_embed(
    model: nn.Module,
    *,
    d3d_ckpt_path: str | Path | None = None,
    seed: int = 0,
    n_freqs: int = 32,
    min_wavelength: float = 4.0,
    max_wavelength: float = 256.0,
    orth_rank: int = 32,
    target_std: float = TARGET_FRAME_EMBED_STD,
) -> dict[str, Any]:
    """Initialize ``model.frame_embed`` with a log-spaced multi-scale sinusoidal basis
    projected strictly orthogonal to DIII-D ``frame_embed``'s top-32 SVD subspace (V_32).

    Prevents collision with DIII-D blocks.{0,1,2}.temporal.Q/K 50 ms Dirac-lag locks while
    preserving smooth local temporal geometry (cos(t, t+1) ~= 0.96) and exact std = 0.7792.
    """
    fe_w = model.frame_embed.weight
    max_frames, d_model = int(fe_w.shape[0]), int(fe_w.shape[1])
    device, dtype = fe_w.device, fe_w.dtype

    # 1. Log-spaced sinusoidal basis over t = 0..max_frames-1 (2 * n_freqs dims)
    n_f = int(min(n_freqs, max(1, (d_model - orth_rank) // 2)))
    wavelengths = torch.logspace(
        math.log10(float(min_wavelength)),
        math.log10(float(max_wavelength)),
        steps=n_f,
        dtype=torch.float32,
    )
    t = torch.arange(max_frames, dtype=torch.float32).unsqueeze(1)  # (T, 1)
    ang = (2.0 * math.pi) * t / wavelengths.unsqueeze(0)  # (T, n_f)
    # Weight lower frequencies slightly higher so cos(t, t+1) ~= 0.95-0.97
    freq_w = (wavelengths / float(min_wavelength)).pow(0.25).unsqueeze(0)
    basis = torch.cat([torch.cos(ang) * freq_w, torch.sin(ang) * freq_w], dim=1)  # (T, 2*n_f)
    basis = basis - basis.mean(dim=0, keepdim=True)
    dim_b = int(basis.shape[1])

    # 2. Orthonormal projection Q (d_model, dim_b) strictly orthogonal to DIII-D V_32
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 90917)
    z = torch.randn(d_model, dim_b, generator=gen, dtype=torch.float32)
    v_orth_proj = None
    if d3d_ckpt_path is not None and Path(d3d_ckpt_path).is_file():
        iface = _extract_d3d_interface_tensors(d3d_ckpt_path)
        tmap = iface["tensors"]
        if "tok.frame_embed.weight" in tmap:
            d3d_fe = tmap["tok.frame_embed.weight"].float()
            if d3d_fe.shape[1] == d_model:
                r = int(min(orth_rank, d3d_fe.shape[0], d_model - dim_b))
                if r > 0:
                    v_orth_proj = _top_right_singular_vectors(d3d_fe, r)  # (d, r)
                    z = z - v_orth_proj @ (v_orth_proj.transpose(0, 1) @ z)
    q, _ = torch.linalg.qr(z, mode="reduced")
    if v_orth_proj is not None:
        # Re-orthogonalize once for FP32 machine precision
        q = q - v_orth_proj @ (v_orth_proj.transpose(0, 1) @ q)
        q, _ = torch.linalg.qr(q, mode="reduced")

    fe_new = _scale_to_std(basis @ q.transpose(0, 1), target_std)
    fe_w.data.copy_(fe_new.to(device=device, dtype=dtype))

    # Measure adjacent cosine similarity for diagnostics
    cos_adj = float(
        F.cosine_similarity(fe_new[:-1], fe_new[1:], dim=-1).mean().item()
    ) if max_frames > 1 else 1.0
    leak_ratio = 0.0
    if v_orth_proj is not None:
        proj_norm = float((fe_new @ v_orth_proj).norm().item())
        leak_ratio = proj_norm / max(float(fe_new.norm().item()), 1e-8)

    return {
        "frame_embed_init": "fourier_orth",
        "n_freqs": n_f,
        "orth_to_d3d_v32": bool(v_orth_proj is not None),
        "cos_adj": cos_adj,
        "v32_leak_ratio": leak_ratio,
        "std": float(fe_new.std().item()),
    }


@torch.no_grad()
def apply_dpot_history_denoising(
    masked_codes: Mapping[str, Tensor],
    target_mask: Mapping[str, Tensor],
    cfg: Any,
    *,
    p_hist_denoise: float,
    p_hist_denoise_tok: float,
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """DPOT history-token denoising: perturb visible seed tokens (t < first masked frame)
    while keeping future masked targets 100% untouched.
    """
    out = {k: v.clone() for k, v in masked_codes.items()}
    if p_hist_denoise <= 0.0 or p_hist_denoise_tok <= 0.0:
        return out
    first_spec = cfg.modalities[0]
    ref_m = target_mask[first_spec.name]
    b, f_len = int(ref_m.shape[0]), int(ref_m.shape[1])
    device = ref_m.device

    # Per-sample coin flip for applying history denoising
    if generator is not None and generator.device != device:
        sample_u = torch.rand(b, generator=generator, device=generator.device).to(device)
    else:
        sample_u = torch.rand(b, generator=generator, device=device)
    apply_b = sample_u < float(p_hist_denoise)
    if not bool(apply_b.any().item()):
        return out

    # Identify per-sample frames that have ANY masked token across modalities
    frame_any_masked = torch.zeros(b, f_len, dtype=torch.bool, device=device)
    for spec in cfg.modalities:
        frame_any_masked |= target_mask[spec.name].any(dim=-1)

    # Seed frames are unmasked prefix frames strictly before the first masked frame
    # (or any completely unmasked frame if the sample has >=1 future masked frame)
    has_future = frame_any_masked.any(dim=1, keepdim=True)  # (B, 1)
    cum_masked = frame_any_masked.cumsum(dim=1) > 0
    is_seed_frame = (~cum_masked) & has_future & apply_b.unsqueeze(1)  # (B, F)
    if not bool(is_seed_frame.any().item()):
        return out

    for spec in cfg.modalities:
        name = spec.name
        codes = out[name]
        vocab = int(spec.codebook_size)
        valid_seed = is_seed_frame.unsqueeze(-1) & (~target_mask[name]) & (codes >= 0) & (codes < vocab)
        if not bool(valid_seed.any().item()):
            continue
        if generator is not None and generator.device != device:
            u_tok = torch.rand(codes.shape, generator=generator, device=generator.device).to(device)
        else:
            u_tok = torch.rand(codes.shape, generator=generator, device=device)
        perturb = valid_seed & (u_tok < float(p_hist_denoise_tok))
        if not bool(perturb.any().item()):
            continue
        if spec.ordered_soft:
            # Perturb by {-2, -1, +1, +2} clamped to [0, vocab-1]
            deltas_choices = torch.tensor([-2, -1, 1, 2], device=device, dtype=codes.dtype)
            if generator is not None and generator.device != device:
                d_idx = torch.randint(0, 4, codes.shape, generator=generator, device=generator.device).to(device)
            else:
                d_idx = torch.randint(0, 4, codes.shape, generator=generator, device=device)
            noisy = (codes + deltas_choices[d_idx]).clamp(0, vocab - 1)
        else:
            # Uniform random valid FSQ code in [0, vocab-1]
            if generator is not None and generator.device != device:
                noisy = torch.randint(0, vocab, codes.shape, generator=generator, device=generator.device).to(
                    device=device, dtype=codes.dtype
                )
            else:
                noisy = torch.randint(0, vocab, codes.shape, generator=generator, device=device, dtype=codes.dtype)
        out[name] = torch.where(perturb, noisy, codes)
    return out
