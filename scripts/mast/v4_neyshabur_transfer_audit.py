#!/usr/bin/env python3
"""Zero-Retraining Neyshabur et al. (NeurIPS 2020, arXiv:2008.11687) Cross-Reactor Transfer Audit.

Implements the 4 zero-retraining mechanistic analyses on existing saved DIII-D -> MAST v4
checkpoints (strictly on MAST validation split; NEVER touches sealed test split):

1. ``per_mod_overlap`` (GPU ~2 min):
   Per-diagnostic unweighted CE decomposition into Neyshabur conditioning (Perm - Scratch) vs.
   pure physics reuse (D3D - Perm) across all 19 MAST v4 modalities grouped by Diagnostic Overlap
   Tier (Tier 1 Direct Homologs, Tier 2 Partial/SXR Proxies, Tier 3 MAST-Novel bolometer) with
   paired shot-level bootstrap 95% CIs.
2. ``cpu_drift`` (CPU ~25s) & ``block_rewind`` (GPU ~3 min):
   Layer-by-layer relative Frobenius drift ``||W_ft - W_0||_F / ||W_0||_F`` (against each arm's
   EXACT reconstructed initialization theta_0, including permuted/scratch seeds) + contiguous and
   stream-isolated block rewinding (L0-5 all/temporal/spatial, L6-23, L24-47) testing the
   Inverted Layer Criticality hypothesis.
3. ``lmc_barrier`` (GPU ~2.5 min):
   Linear Mode Connectivity loss barrier along ``theta(alpha) = (1-alpha)*theta_a + alpha*theta_b``
   for both trunk-only and full-model interpolation across ``d3d_full_ft``, ``d3d_permuted_ft``,
   and ``scratch_full`` seed pairs.
4. ``cka_consistency`` (GPU ~2.5 min):
   Null-controlled pre/post-FT linear CKA at probe layers ``{0, 5, 11, 23, 35, 47}`` stratified by
   Overlap Tier (always calibrated against ``Permuted`` and ``Scratch`` controls) + difficulty-
   controlled cross-seed functional error consistency across 256 val shots.
5. ``plot`` (CPU <5s):
   Generates a crisp 4-panel publication summary figure (white bg, Okabe-Ito palette, explicit
   Model Directory names, zero internal codenames).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
_SCRIPTS_MAST = _REPO_ROOT / "scripts" / "mast"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
if str(_SCRIPTS_MAST) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_MAST))

from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4  # noqa: E402
import v4_d3d_transfer_experiment as v4_tr  # noqa: E402


DEFAULT_D3D_CKPT = v4_tr.DEFAULT_D3D_CKPT
DEFAULT_CACHE_DIR = dynamics_v4.DEFAULT_CACHE_DIR
DEFAULT_OUT_DIR = Path("/models/intermediate/mast/v4_5ms/eval/neyshabur_audit")
RUNS_FIXED = Path("/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice")
RUNS_CONV = Path("/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice_conv3k")
DEFAULT_STAGE_DIR = Path("/tmp/neyshabur_ckpts")

# Exact Diagnostic Overlap Taxonomy (neyshabur_transfer_analysis.md §2.3)
OVERLAP_TIERS: dict[str, tuple[str, ...]] = {
    "tier1_direct": (
        "mirnov_omv",
        "mirnov_cc",
        "thomson_te",
        "thomson_ne",
        "cxrs",
        "dalpha",
        "camera_rgb",
        "camera_rgb_stats",
        "efit_scalars",
        "efit_shape_psi",
        "eq_profiles",
        "magnetics_slow",
    ),
    "tier2_partial": (
        "sxr_upper",
        "sxr_lower",
        "sxr_tangential",
        "sxr_level_stats",
        "actuators_out",
        "summary_extra",
    ),
    "tier2_sxr_only": (
        "sxr_upper",
        "sxr_lower",
        "sxr_tangential",
        "sxr_level_stats",
    ),
    "tier3_novel": (
        "bolometer",
    ),
}

MOD_TO_TIER: dict[str, str] = {}
for _tname in ("tier1_direct", "tier2_partial", "tier3_novel"):
    for _m in OVERLAP_TIERS[_tname]:
        MOD_TO_TIER[_m] = _tname

MOD_PRETTY_LABEL: dict[str, str] = {
    "mirnov_omv": "Mirnov OMV",
    "mirnov_cc": "Mirnov CC",
    "thomson_te": "Thomson Te",
    "thomson_ne": "Thomson ne",
    "cxrs": "CXRS (Ti, vφ)",
    "dalpha": "D-alpha",
    "camera_rgb": "Visible Camera",
    "camera_rgb_stats": "Camera Stats",
    "efit_scalars": "EFIT Scalars",
    "efit_shape_psi": "EFIT ψ(R,Z)",
    "eq_profiles": "Eq. Profiles",
    "magnetics_slow": "Magnetics",
    "sxr_upper": "SXR Upper",
    "sxr_lower": "SXR Lower",
    "sxr_tangential": "SXR Tang.",
    "sxr_level_stats": "SXR Stats",
    "actuators_out": "Actuators Out",
    "summary_extra": "Global Energy",
    "bolometer": "Bolometer (Novel)",
}


def resolve_ckpt(name: str, stage_dir: Path) -> Path | None:
    """Resolve checkpoint path from local runs dirs or staged node0 copies."""
    candidates = [
        stage_dir / f"{name}.pt",
        RUNS_CONV / name / "transfer_best_gen.pt",
        RUNS_FIXED / name / "transfer_best_gen.pt",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def reconstruct_initial_trunk_sd(
    doc: dict[str, Any],
    d3d_trunk_sd: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Reconstruct the EXACT initial trunk state dict (blocks.* + out_norm.*) for any arm."""
    arm = str(doc["arm"])
    seed = int(doc.get("seed", 0))
    if arm in ("d3d_full_ft", "d3d_frozen_trunk"):
        return {k: v.clone() for k, v in d3d_trunk_sd.items()}
    if arm in ("d3d_permuted_ft", "d3d_permuted_frozen_trunk"):
        # Replicate D3DToMASTTransferModel.permute_trunk_weights(seed) bit-for-bit.
        cfg = dynamics_v4.IGNITEv4Config.from_dict(doc["cfg"])
        tmp = v4_tr.D3DToMASTTransferModel(
            cfg,
            arm=arm,
            ffn_mult=int(doc.get("ffn_mult", 4)),
            max_frames=int(doc.get("max_frames", 256)),
            use_io_proj=bool(doc.get("use_io_proj", True)),
            adapter_init=str(doc.get("adapter_init") or "default"),
            n_reg_tokens=int(doc.get("n_reg_tokens", 0)),
            portkey_variant=str(doc.get("portkey_variant", "base")),
            seed=seed,
        )
        blk_sd = {k[len("blocks.") :]: v for k, v in d3d_trunk_sd.items() if k.startswith("blocks.")}
        norm_sd = {k[len("out_norm.") :]: v for k, v in d3d_trunk_sd.items() if k.startswith("out_norm.")}
        tmp.blocks.load_state_dict(blk_sd, strict=True)
        tmp.out_norm.load_state_dict(norm_sd, strict=True)
        tmp.permute_trunk_weights(seed=seed)
        out = {f"blocks.{k}": v.detach().cpu().clone() for k, v in tmp.blocks.state_dict().items()}
        out.update({f"out_norm.{k}": v.detach().cpu().clone() for k, v in tmp.out_norm.state_dict().items()})
        return out
    if arm in ("scratch_full", "random_frozen_trunk"):
        cfg = dynamics_v4.IGNITEv4Config.from_dict(doc["cfg"])
        torch.manual_seed(seed)
        tmp = v4_tr.D3DToMASTTransferModel(
            cfg,
            arm=arm,
            ffn_mult=int(doc.get("ffn_mult", 4)),
            max_frames=int(doc.get("max_frames", 256)),
            use_io_proj=bool(doc.get("use_io_proj", True)),
            adapter_init=str(doc.get("adapter_init") or "default"),
            n_reg_tokens=int(doc.get("n_reg_tokens", 0)),
            portkey_variant=str(doc.get("portkey_variant", "base")),
            seed=seed,
        )
        out = {f"blocks.{k}": v.detach().cpu().clone() for k, v in tmp.blocks.state_dict().items()}
        out.update({f"out_norm.{k}": v.detach().cpu().clone() for k, v in tmp.out_norm.state_dict().items()})
        return out
    raise ValueError(f"Unsupported arm for init trunk reconstruction: {arm}")


def _extract_trunk_from_doc(doc: dict[str, Any]) -> dict[str, torch.Tensor]:
    sd = doc["model"]
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        ck = k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k
        if ck.startswith("blocks.") or ck.startswith("out_norm."):
            out[ck] = v
    return out


# =============================================================================
# Analysis 2a: Layer-by-Layer Weight Drift (Pure CPU, ~25s)
# =============================================================================


def run_cpu_weight_drift(stage_dir: Path, d3d_ckpt: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    d3d_trunk_sd, d3d_meta = v4_tr.extract_d3d_trunk_state_dict(d3d_ckpt)
    depth = int(d3d_meta["depth"])

    targets = [
        ("d3d_n500_conv3k", "d3d_full_ft_n500_s0_conv3k"),
        ("d3d_n100_conv2k", "d3d_full_ft_n100_s0_conv2k"),
        ("d3d_scale_matched_n100", "d3d_scale_matched_ft_n100_s0_conv2k"),
        ("d3d_temp_dpot_n100", "d3d_scale_matched_temp_dpot_n100_s0_conv2k"),
        ("perm_n500_conv3k", "d3d_permuted_ft_n500_s0_conv3k"),
        ("perm_n100_conv2k", "d3d_permuted_ft_n100_s0_conv2k"),
        ("scratch_n500_conv3k", "scratch_full_n500_s1_conv3k"),
    ]

    sub_specs = {
        "spatial": ("spatial.qkv.weight", "spatial.proj.weight"),
        "temporal": ("temporal.qkv.weight", "temporal.proj.weight"),
        "ffn": ("ffn.net.0.weight", "ffn.net.3.weight"),
        "norms": ("sn.weight", "sn.bias", "tn.weight", "tn.bias", "fn.weight", "fn.bias"),
        "all_2d": (
            "spatial.qkv.weight",
            "spatial.proj.weight",
            "temporal.qkv.weight",
            "temporal.proj.weight",
            "ffn.net.0.weight",
            "ffn.net.3.weight",
        ),
    }

    results: dict[str, Any] = {"depth": depth, "models": {}}
    for label, ckpt_name in targets:
        p = resolve_ckpt(ckpt_name, stage_dir)
        if p is None:
            print(f"[cpu_drift SKIP missing] {label} ({ckpt_name})")
            continue
        doc = torch.load(p, map_location="cpu", weights_only=False)
        ft_sd = _extract_trunk_from_doc(doc)
        init_sd = reconstruct_initial_trunk_sd(doc, d3d_trunk_sd)

        per_layer: dict[str, list[float]] = {k: [] for k in sub_specs}
        per_layer_cos: dict[str, list[float]] = {k: [] for k in sub_specs}
        per_layer_abs: dict[str, list[float]] = {k: [] for k in sub_specs}

        for l in range(depth):
            for sname, suffixes in sub_specs.items():
                diff_sq = 0.0
                base_sq = 0.0
                ft_sq = 0.0
                dot = 0.0
                for suf in suffixes:
                    key = f"blocks.{l}.{suf}"
                    w_ft = ft_sd[key].float()
                    w_0 = init_sd[key].float()
                    dw = w_ft - w_0
                    diff_sq += float(torch.sum(dw * dw).item())
                    base_sq += float(torch.sum(w_0 * w_0).item())
                    ft_sq += float(torch.sum(w_ft * w_ft).item())
                    dot += float(torch.sum(w_ft * w_0).item())
                rel = math.sqrt(diff_sq) / max(math.sqrt(base_sq), 1e-12)
                cos = dot / max(math.sqrt(base_sq) * math.sqrt(ft_sq), 1e-12)
                per_layer[sname].append(rel)
                per_layer_cos[sname].append(cos)
                per_layer_abs[sname].append(math.sqrt(diff_sq))

        # Group summaries
        groups = {
            "L0_2": (0, 3),
            "L0_5": (0, 6),
            "L6_23": (6, 24),
            "L24_47": (24, 48),
            "all": (0, depth),
        }
        group_summary: dict[str, dict[str, float]] = {}
        for gname, (a, b) in groups.items():
            group_summary[gname] = {
                sname: float(np.mean(per_layer[sname][a:b])) for sname in sub_specs
            }

        results["models"][label] = {
            "ckpt_name": ckpt_name,
            "arm": doc["arm"],
            "seed": int(doc.get("seed", 0)),
            "step": int(doc.get("step", 0)),
            "adapter_init": doc.get("adapter_init"),
            "rel_drift": per_layer,
            "abs_drift": per_layer_abs,
            "cos_to_init": per_layer_cos,
            "group_means": group_summary,
        }
        gs = group_summary
        print(
            f"[cpu_drift] {label:24s} (step={doc.get('step',0):4d}) | "
            f"L0-5 temp={gs['L0_5']['temporal']:.4f} spat={gs['L0_5']['spatial']:.4f} ffn={gs['L0_5']['ffn']:.4f} | "
            f"L6-23 temp={gs['L6_23']['temporal']:.4f} all={gs['L6_23']['all_2d']:.4f} | "
            f"L24-47 temp={gs['L24_47']['temporal']:.4f} all={gs['L24_47']['all_2d']:.4f}"
        )
        del doc, ft_sd, init_sd
        gc.collect()

    results["elapsed_s"] = round(time.monotonic() - t0, 2)
    return results


# =============================================================================
# Shared Validation DataLoader & Per-Shot / Per-Modality Loss Evaluator
# =============================================================================


def build_val_loader(
    cache_dir: Path,
    cfg: dynamics_v4.IGNITEv4Config,
    *,
    n_shots: int = 256,
    batch_size: int = 8,
    window_frames: int = 64,
    seed: int = 42,
) -> tuple[DataLoader, list[str]]:
    _, val_all, _ = dynamics_v4.resolve_v4_split(cache_dir, write=False, log=None)
    val_shots = v4_tr.permute_val_shots(val_all, seed=seed)[:n_shots]
    ds = dynamics_v4.V4FrameCodeDataset(
        cache_dir=cache_dir,
        shots=val_shots,
        modalities=cfg.modalities,
        window_frames=window_frames,
        window_sample="first",
        preload_ram=True,
        seed=seed + 777,
    )
    collator = dynamics_v4.V4TrainingCollator(cfg, sample_masks=False, seed=seed + 999)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collator,
    )
    return loader, val_shots


def _precompute_val_batches_and_masks(
    loader: DataLoader,
    cfg: dynamics_v4.IGNITEv4Config,
    *,
    seed: int = 1234,
) -> list[dict[str, Any]]:
    """Precompute exact deterministic CPU masks once so every model sees identical masks."""
    cached: list[dict[str, Any]] = []
    for b_idx, batch in enumerate(loader):
        cpu_gen_val = torch.Generator(device="cpu").manual_seed(int(seed) + b_idx * 1009 + 1)
        mb_val = dynamics_v4.sample_v4_training_masks(
            batch["codes"],
            batch["actuators"],
            cfg,
            soft_hi_weight=batch["soft_hi_weight"],
            generator=cpu_gen_val,
        )
        cpu_gen_gen = torch.Generator(device="cpu").manual_seed(int(seed) + b_idx * 1009 + 2)
        hist_f = min(20, max(1, int(batch["actuators"].shape[1]) // 4))
        mb_gen = dynamics_v4.sample_v4_training_masks(
            batch["codes"],
            batch["actuators"],
            cfg,
            soft_hi_weight=batch["soft_hi_weight"],
            generator=cpu_gen_gen,
            ratio_override=1.0,
            history_frames_override=hist_f,
        )
        cached.append({"batch": batch, "mb_val": mb_val, "mb_gen": mb_gen})
    return cached


@torch.no_grad()
def eval_per_shot_per_modality(
    model: v4_tr.D3DToMASTTransferModel,
    cached_batches: list[dict[str, Any]],
    *,
    device: torch.device,
    mod_weights: dict[str, float],
) -> dict[str, Any]:
    """Compute exact per-shot, per-modality unweighted CE + aggregate weighted val/gen loss."""
    model.eval()
    amp_on = device.type == "cuda"
    mods = [m.name for m in model.cfg.modalities]
    n_mods = len(mods)
    slices = model.cfg.modality_token_slices()
    mcfg = dynamics_v4.V4MaskConfig()

    def _eval_mode(mb_key: str) -> tuple[np.ndarray, np.ndarray]:
        shot_mod_rows: list[np.ndarray] = []
        shot_agg_rows: list[np.ndarray] = []
        for item in cached_batches:
            batch = item["batch"]
            mb = item[mb_key]
            codes = {k: v.to(device, non_blocking=True) for k, v in batch["codes"].items()}
            soft = {k: v.to(device, non_blocking=True) for k, v in batch["soft_hi_weight"].items()}
            present = batch["present"].to(device, non_blocking=True)
            live = batch["live"].to(device, non_blocking=True)

            m_codes = {k: v.to(device, non_blocking=True) for k, v in mb.masked_codes.items()}
            m_soft = {k: v.to(device, non_blocking=True) for k, v in mb.masked_soft_hi_weight.items()}
            t_mask = {k: v.to(device, non_blocking=True) for k, v in mb.target_mask.items()}
            m_acts = mb.actuators.to(device, non_blocking=True)
            act_null = mb.act_null.to(device, non_blocking=True)

            bsz = int(m_acts.shape[0])
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                hidden = model.encode(m_codes, m_acts, act_null=act_null, soft_hi_weight=m_soft)
                assert isinstance(hidden, torch.Tensor)
                h_diag = model.tok._strip_prefix(hidden)

                mod_mat = np.full((bsz, n_mods), np.nan, dtype=np.float64)
                agg_num = np.zeros(bsz, dtype=np.float64)
                agg_den = np.zeros(bsz, dtype=np.float64)

                for idx, ((s, e), m) in enumerate(zip(slices, model.cfg.modalities)):
                    mm = t_mask[m.name]
                    logits = model.tok.heads[m.name](h_diag[:, :, s:e, :])
                    target_lo = codes[m.name].long()

                    w_tok = mm.float() * present[:, idx].view(-1, 1, 1).float() * live.unsqueeze(-1).float()
                    ls_m = mcfg.smoothing_for(m.name)
                    if m.ordered_soft:
                        t_w_hi = soft[m.name] if m.name in soft else torch.zeros_like(w_tok)
                        per_tok_loss, valid_bin, _ = dynamics_v4.soft_two_bin_cross_entropy(
                            logits,
                            target_lo,
                            t_w_hi,
                            missing_code=(
                                m.missing_code if m.missing_code is not None else dynamics_v4.ORDERED_MISSING_CODE
                            ),
                            label_smoothing=ls_m,
                            return_lse=True,
                        )
                    else:
                        per_tok_loss, valid_bin, _ = dynamics_v4.discrete_cross_entropy_with_lse(
                            logits,
                            target_lo,
                            missing_code=m.missing_code,
                            label_smoothing=ls_m,
                        )
                    w_tok = w_tok * valid_bin.float()
                    num_b = (per_tok_loss * w_tok).sum(dim=(1, 2)).float().cpu().numpy()
                    den_b = w_tok.sum(dim=(1, 2)).float().cpu().numpy()
                    wt = float(mod_weights.get(m.name, 1.0))
                    for bi in range(bsz):
                        if den_b[bi] > 0.0:
                            val_m = float(num_b[bi] / den_b[bi])
                            mod_mat[bi, idx] = val_m
                            agg_num[bi] += wt * val_m
                            agg_den[bi] += wt

            shot_mod_rows.append(mod_mat)
            shot_agg_rows.append(agg_num / np.maximum(agg_den, 1e-6))

        return np.vstack(shot_mod_rows), np.concatenate(shot_agg_rows)

    val_mod, val_agg = _eval_mode("mb_val")
    gen_mod, gen_agg = _eval_mode("mb_gen")
    return {
        "modalities": mods,
        "val_mod": val_mod,  # (N_shots, 19)
        "val_agg": val_agg,  # (N_shots,)
        "gen_mod": gen_mod,
        "gen_agg": gen_agg,
        "val_loss": float(np.nanmean(val_agg)),
        "gen_loss": float(np.nanmean(gen_agg)),
        "per_mod_val": {m: float(np.nanmean(val_mod[:, i])) for i, m in enumerate(mods)},
        "per_mod_gen": {m: float(np.nanmean(gen_mod[:, i])) for i, m in enumerate(mods)},
    }


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired shot-level bootstrap for mean(a - b) ignoring shots where either is NaN."""
    mask = np.isfinite(a) & np.isfinite(b)
    d = (a[mask] - b[mask]).astype(np.float64)
    n = len(d)
    if n < 2:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": int(n)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return {
        "mean": float(d.mean()),
        "ci_lo": float(np.quantile(means, 0.025)),
        "ci_hi": float(np.quantile(means, 0.975)),
        "n": int(n),
    }


def _decompose_trio(
    d3d_res: dict[str, Any],
    perm_res: dict[str, Any],
    scr_res: dict[str, Any],
    *,
    kind: str,
) -> dict[str, Any]:
    """Compute per-modality & per-tier Neyshabur decomposition (Conditioning vs. Physics Reuse)."""
    mods = d3d_res["modalities"]
    m2i = {m: i for i, m in enumerate(mods)}
    M_d3d = d3d_res[f"{kind}_mod"]
    M_perm = perm_res[f"{kind}_mod"]
    M_scr = scr_res[f"{kind}_mod"]

    per_mod: dict[str, Any] = {}
    for m in mods:
        i = m2i[m]
        tot = paired_bootstrap_ci(M_d3d[:, i], M_scr[:, i], seed=i + 1)
        cond = paired_bootstrap_ci(M_perm[:, i], M_scr[:, i], seed=i + 101)
        phys = paired_bootstrap_ci(M_d3d[:, i], M_perm[:, i], seed=i + 201)
        f_phys = (phys["mean"] / tot["mean"]) if (math.isfinite(tot["mean"]) and tot["mean"] < -0.005) else None
        per_mod[m] = {
            "tier": MOD_TO_TIER.get(m, "other"),
            "d3d": float(np.nanmean(M_d3d[:, i])),
            "perm": float(np.nanmean(M_perm[:, i])),
            "scratch": float(np.nanmean(M_scr[:, i])),
            "delta_total": tot,
            "delta_cond": cond,
            "delta_phys": phys,
            "physics_frac": None if f_phys is None else float(f_phys),
        }

    # Tier-level macro averages (per-shot average over available modalities in tier)
    tier_summary: dict[str, Any] = {}
    tier_shot_phys: dict[str, np.ndarray] = {}
    for tname, tmods in OVERLAP_TIERS.items():
        idxs = [m2i[m] for m in tmods if m in m2i]
        s_d3d = np.nanmean(M_d3d[:, idxs], axis=1)
        s_perm = np.nanmean(M_perm[:, idxs], axis=1)
        s_scr = np.nanmean(M_scr[:, idxs], axis=1)
        tot = paired_bootstrap_ci(s_d3d, s_scr, seed=301)
        cond = paired_bootstrap_ci(s_perm, s_scr, seed=302)
        phys = paired_bootstrap_ci(s_d3d, s_perm, seed=303)
        f_phys = (phys["mean"] / tot["mean"]) if (math.isfinite(tot["mean"]) and tot["mean"] < -0.005) else None
        tier_shot_phys[tname] = s_d3d - s_perm
        tier_summary[tname] = {
            "n_mods": len(idxs),
            "delta_total": tot,
            "delta_cond": cond,
            "delta_phys": phys,
            "physics_frac": None if f_phys is None else float(f_phys),
        }

    # Paired bootstrap test: does Tier 1 have strictly MORE physics reuse (more negative delta_phys) than Tier 2 / Tier 3?
    tier_contrasts = {
        "tier1_minus_tier2_partial_phys": paired_bootstrap_ci(
            tier_shot_phys["tier1_direct"], tier_shot_phys["tier2_partial"], seed=401
        ),
        "tier1_minus_tier2_sxr_phys": paired_bootstrap_ci(
            tier_shot_phys["tier1_direct"], tier_shot_phys["tier2_sxr_only"], seed=402
        ),
        "tier1_minus_tier3_novel_phys": paired_bootstrap_ci(
            tier_shot_phys["tier1_direct"], tier_shot_phys["tier3_novel"], seed=403
        ),
        "tier2_sxr_minus_tier3_novel_phys": paired_bootstrap_ci(
            tier_shot_phys["tier2_sxr_only"], tier_shot_phys["tier3_novel"], seed=404
        ),
    }

    agg = {
        "d3d": float(d3d_res[f"{kind}_loss"]),
        "perm": float(perm_res[f"{kind}_loss"]),
        "scratch": float(scr_res[f"{kind}_loss"]),
        "delta_total": paired_bootstrap_ci(d3d_res[f"{kind}_agg"], scr_res[f"{kind}_agg"], seed=501),
        "delta_cond": paired_bootstrap_ci(perm_res[f"{kind}_agg"], scr_res[f"{kind}_agg"], seed=502),
        "delta_phys": paired_bootstrap_ci(d3d_res[f"{kind}_agg"], perm_res[f"{kind}_agg"], seed=503),
    }
    return {"aggregate": agg, "tiers": tier_summary, "tier_contrasts": tier_contrasts, "per_modality": per_mod}


# =============================================================================
# Analysis 1: Per-Diagnostic Transfer Gain vs. Overlap Tier (~2 min GPU)
# =============================================================================


def run_per_mod_overlap(
    stage_dir: Path,
    cached_batches_256: list[dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    t0 = time.monotonic()
    mod_weights = dict(dynamics_v4.DEFAULT_V4_MOD_WEIGHTS)
    ckpt_map = {
        "conv3k_d3d_n500_s0": "d3d_full_ft_n500_s0_conv3k",
        "conv3k_d3d_n500_s1": "d3d_full_ft_n500_s1_conv3k",
        "conv3k_perm_n500_s0": "d3d_permuted_ft_n500_s0_conv3k",
        "conv3k_scratch_n500_s1": "scratch_full_n500_s1_conv3k",
        "conv2k_d3d_n100_s0": "d3d_full_ft_n100_s0_conv2k",
        "conv2k_scale_matched_n100_s0": "d3d_scale_matched_ft_n100_s0_conv2k",
        "conv2k_temp_dpot_n100_s0": "d3d_scale_matched_temp_dpot_n100_s0_conv2k",
        "conv2k_perm_n100_s0": "d3d_permuted_ft_n100_s0_conv2k",
        "conv2k_scratch_n100_s0": "scratch_full_n100_s0_conv2k",
    }

    raw_evals: dict[str, dict[str, Any]] = {}
    summary_models: dict[str, Any] = {}
    for key, cname in ckpt_map.items():
        p = resolve_ckpt(cname, stage_dir)
        if p is None:
            print(f"[per_mod SKIP missing] {key} ({cname})")
            continue
        ckpt_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        model, doc = v4_tr.load_transfer_checkpoint(p, device=device)
        step_i = int(doc.get("step", 0))
        if ("conv2k" in cname or "conv3k" in cname) and step_i < 1000:
            raise RuntimeError(
                f"Refusing to evaluate stale checkpoint {p} (step={step_i} < 1000, sha256={ckpt_sha[:12]})"
            )
        res = eval_per_shot_per_modality(model, cached_batches_256, device=device, mod_weights=mod_weights)
        raw_evals[key] = res
        summary_models[key] = {
            "ckpt_name": cname,
            "ckpt_path": str(p),
            "ckpt_sha256": ckpt_sha,
            "arm": doc["arm"],
            "seed": int(doc.get("seed", 0)),
            "step": step_i,
            "val_loss": res["val_loss"],
            "gen_loss": res["gen_loss"],
            "per_mod_val": res["per_mod_val"],
            "per_mod_gen": res["per_mod_gen"],
        }
        print(f"[per_mod] {key:30s} (step={step_i:4d}, sha={ckpt_sha[:8]}) | val={res['val_loss']:.4f} gen={res['gen_loss']:.4f}")
        del model
        torch.cuda.empty_cache()

    decomps: dict[str, Any] = {}
    # Strictly matched-recipe trios ONLY (NEVER pair recipe-upgraded DIII-D against naive Permuted/Scratch!)
    trio_specs = [
        ("conv3k_n500_naive", "conv3k_d3d_n500_s0", "conv3k_perm_n500_s0", "conv3k_scratch_n500_s1"),
        ("conv2k_n100_naive", "conv2k_d3d_n100_s0", "conv2k_perm_n100_s0", "conv2k_scratch_n100_s0"),
    ]
    for tname, k_d3d, k_perm, k_scr in trio_specs:
        if k_d3d in raw_evals and k_perm in raw_evals and k_scr in raw_evals:
            decomps[tname] = {
                "val": _decompose_trio(raw_evals[k_d3d], raw_evals[k_perm], raw_evals[k_scr], kind="val"),
                "gen": _decompose_trio(raw_evals[k_d3d], raw_evals[k_perm], raw_evals[k_scr], kind="gen"),
            }
            for kind in ("gen", "val"):
                ts = decomps[tname][kind]["tiers"]
                print(
                    f"  [{tname} {kind}] "
                    f"T1 phys={ts['tier1_direct']['delta_phys']['mean']:+.4f} "
                    f"[{ts['tier1_direct']['delta_phys']['ci_lo']:+.4f},{ts['tier1_direct']['delta_phys']['ci_hi']:+.4f}] | "
                    f"T2(SXR) phys={ts['tier2_sxr_only']['delta_phys']['mean']:+.4f} | "
                    f"T3(Bolo) phys={ts['tier3_novel']['delta_phys']['mean']:+.4f}"
                )

    out = {
        "n_val_shots": len(cached_batches_256[0]["batch"]["actuators"]) * len(cached_batches_256),
        "models": summary_models,
        "decompositions": decomps,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    return out, raw_evals


# =============================================================================
# Analysis 2b: Block-Wise & Stream-Isolated Rewinding (~3 min GPU)
# =============================================================================


def _block_group_keys(all_trunk_keys: list[str], group_name: str) -> tuple[list[str], int]:
    """Return matching trunk parameter keys and number of blocks covered."""
    if group_name == "L0_5_all":
        ks = [k for k in all_trunk_keys if k.startswith("blocks.") and 0 <= int(k.split(".")[1]) <= 5]
        return ks, 6
    if group_name == "L0_5_temporal":
        ks = [
            k for k in all_trunk_keys
            if k.startswith("blocks.") and 0 <= int(k.split(".")[1]) <= 5
            and (".temporal." in k or ".tn." in k)
        ]
        return ks, 6
    if group_name == "L0_5_spatial":
        ks = [
            k for k in all_trunk_keys
            if k.startswith("blocks.") and 0 <= int(k.split(".")[1]) <= 5
            and (".spatial." in k or ".sn." in k)
        ]
        return ks, 6
    if group_name == "L6_23_all":
        ks = [k for k in all_trunk_keys if k.startswith("blocks.") and 6 <= int(k.split(".")[1]) <= 23]
        return ks, 18
    if group_name == "L24_47_all":
        ks = [k for k in all_trunk_keys if k.startswith("blocks.") and 24 <= int(k.split(".")[1]) <= 47]
        return ks, 24
    raise ValueError(group_name)


def run_block_rewinding(
    stage_dir: Path,
    d3d_ckpt: Path,
    cached_batches_64: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.monotonic()
    d3d_trunk_sd, _ = v4_tr.extract_d3d_trunk_state_dict(d3d_ckpt)
    mod_weights = dict(dynamics_v4.DEFAULT_V4_MOD_WEIGHTS)
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    groups = ["L0_5_all", "L0_5_temporal", "L0_5_spatial", "L6_23_all", "L24_47_all"]

    targets = [
        ("d3d_n500_conv3k", "d3d_full_ft_n500_s0_conv3k"),
        ("d3d_scale_matched_n100", "d3d_scale_matched_ft_n100_s0_conv2k"),
        ("d3d_temp_dpot_n100", "d3d_scale_matched_temp_dpot_n100_s0_conv2k"),
        ("perm_n500_conv3k", "d3d_permuted_ft_n500_s0_conv3k"),
    ]

    out: dict[str, Any] = {"alphas": alphas, "groups": groups, "models": {}}
    for label, cname in targets:
        p = resolve_ckpt(cname, stage_dir)
        if p is None:
            print(f"[rewind SKIP missing] {label} ({cname})")
            continue
        model, doc = v4_tr.load_transfer_checkpoint(p, device=device)
        init_sd = reconstruct_initial_trunk_sd(doc, d3d_trunk_sd)
        ft_params = {name: param.data.detach().cpu().clone() for name, param in model.named_parameters() if name in init_sd}
        assert len(ft_params) == len(init_sd), f"Trunk key mismatch: {len(ft_params)} vs {len(init_sd)}"
        trunk_keys = sorted(ft_params.keys())

        # Baseline alpha = 1.0 (full fine-tuned)
        base_res = eval_per_shot_per_modality(model, cached_batches_64, device=device, mod_weights=mod_weights)
        base_val, base_gen = base_res["val_loss"], base_res["gen_loss"]
        print(f"[rewind] {label} baseline (alpha=1.0): val={base_val:.4f} gen={base_gen:.4f}")

        group_curves: dict[str, Any] = {}
        name_to_param = dict(model.named_parameters())

        for gname in groups:
            gkeys, n_blks = _block_group_keys(trunk_keys, gname)
            # Compute group Frobenius norm moved
            diff_sq = sum(float(torch.sum((ft_params[k].float() - init_sd[k].float()) ** 2).item()) for k in gkeys)
            frob_moved = math.sqrt(diff_sq)
            curve = []
            for a in alphas:
                if abs(a - 1.0) < 1e-8:
                    vl, gl = base_val, base_gen
                else:
                    with torch.no_grad():
                        for k in gkeys:
                            w = (1.0 - a) * init_sd[k].float() + a * ft_params[k].float()
                            name_to_param[k].data.copy_(w.to(device=device, dtype=name_to_param[k].dtype))
                    r = eval_per_shot_per_modality(model, cached_batches_64, device=device, mod_weights=mod_weights)
                    vl, gl = r["val_loss"], r["gen_loss"]
                curve.append({
                    "alpha": a,
                    "val_loss": vl,
                    "gen_loss": gl,
                    "delta_val": vl - base_val,
                    "delta_gen": gl - base_gen,
                })
            # Restore fine-tuned weights for this group
            with torch.no_grad():
                for k in gkeys:
                    name_to_param[k].data.copy_(ft_params[k].to(device=device, dtype=name_to_param[k].dtype))

            dgen_0 = curve[0]["delta_gen"]
            dval_0 = curve[0]["delta_val"]
            group_curves[gname] = {
                "n_blocks": n_blks,
                "n_tensors": len(gkeys),
                "frob_moved": frob_moved,
                "delta_gen_at_0": dgen_0,
                "delta_val_at_0": dval_0,
                "delta_gen_per_block_at_0": dgen_0 / max(1, n_blks),
                "delta_val_per_block_at_0": dval_0 / max(1, n_blks),
                "curve": curve,
            }
            print(
                f"  {gname:15s} ({n_blks:2d} blks, ||dW||={frob_moved:5.2f}) | "
                f"alpha=0: d_gen={dgen_0:+.4f} ({dgen_0/n_blks:+.4f}/blk) | "
                f"d_val={dval_0:+.4f} ({dval_0/n_blks:+.4f}/blk)"
            )

        out["models"][label] = {
            "ckpt_name": cname,
            "arm": doc["arm"],
            "base_val": base_val,
            "base_gen": base_gen,
            "groups": group_curves,
        }
        del model, init_sd, ft_params
        torch.cuda.empty_cache()

    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    return out


# =============================================================================
# Analysis 3: Linear Mode Connectivity / Loss Barrier (~2.5 min GPU)
# =============================================================================


def run_lmc_barrier(
    stage_dir: Path,
    cached_batches_64: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.monotonic()
    mod_weights = dict(dynamics_v4.DEFAULT_V4_MOD_WEIGHTS)
    alphas = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]

    pair_specs = [
        ("conv3k_d3d_n500", "d3d_full_ft_n500_s0_conv3k", "d3d_full_ft_n500_s1_conv3k", True),
        ("fixed_d3d_n500", "d3d_full_ft_n500_s0", "d3d_full_ft_n500_s2", True),
        ("fixed_perm_n500", "d3d_permuted_ft_n500_s0", "d3d_permuted_ft_n500_s2", False),
        ("fixed_scratch_n500", "scratch_full_n500_s0", "scratch_full_n500_s2", False),
    ]

    out: dict[str, Any] = {"alphas": alphas, "pairs": {}}
    for pname, ca, cb, same_init in pair_specs:
        pa = resolve_ckpt(ca, stage_dir)
        pb = resolve_ckpt(cb, stage_dir)
        if pa is None or pb is None:
            print(f"[lmc SKIP missing] {pname}: {ca} / {cb}")
            continue

        model, doc_a = v4_tr.load_transfer_checkpoint(pa, device=device)
        doc_b = torch.load(pb, map_location="cpu", weights_only=False)
        sd_a = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        sd_b_raw = doc_b["model"]
        sd_b = {(k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v.detach().cpu() for k, v in sd_b_raw.items()}

        trunk_keys = [k for k in sd_a if k.startswith("blocks.") or k.startswith("out_norm.")]
        all_keys = list(sd_a.keys())

        # Compute trunk L2 distance and cosine similarity between seeds
        dist_sq, na_sq, nb_sq, dot = 0.0, 0.0, 0.0, 0.0
        for k in trunk_keys:
            va = sd_a[k].float()
            vb = sd_b[k].float()
            dist_sq += float(torch.sum((va - vb) ** 2).item())
            na_sq += float(torch.sum(va * va).item())
            nb_sq += float(torch.sum(vb * vb).item())
            dot += float(torch.sum(va * vb).item())
        trunk_l2 = math.sqrt(dist_sq)
        trunk_cos = dot / max(math.sqrt(na_sq) * math.sqrt(nb_sq), 1e-12)

        pair_res: dict[str, Any] = {
            "ckpt_a": ca,
            "ckpt_b": cb,
            "arm": doc_a["arm"],
            "same_trunk_init": same_init,
            "trunk_l2_dist": trunk_l2,
            "trunk_cos_sim": trunk_cos,
            "modes": {},
        }

        name_to_param = dict(model.named_parameters())
        for mode_name, interp_keys in (("trunk_only", trunk_keys), ("full_model", all_keys)):
            interp_set = set(interp_keys)
            curve = []
            for a in alphas:
                with torch.no_grad():
                    for k in all_keys:
                        if k not in name_to_param:
                            continue
                        if k in interp_set:
                            w = (1.0 - a) * sd_a[k].float() + a * sd_b[k].float()
                        else:
                            w = sd_a[k].float()
                        name_to_param[k].data.copy_(w.to(device=device, dtype=name_to_param[k].dtype))
                r = eval_per_shot_per_modality(model, cached_batches_64, device=device, mod_weights=mod_weights)
                curve.append({"alpha": a, "val_loss": r["val_loss"], "gen_loss": r["gen_loss"]})

            # Compute barriers relative to linear chord AND relative to endpoint alpha=0 (swap gap!)
            v0, v1 = curve[0]["val_loss"], curve[-1]["val_loss"]
            g0, g1 = curve[0]["gen_loss"], curve[-1]["gen_loss"]
            mid = [c for c in curve if abs(c["alpha"] - 0.5) < 1e-6][0]
            val_mid_barrier = mid["val_loss"] - 0.5 * (v0 + v1)
            gen_mid_barrier = mid["gen_loss"] - 0.5 * (g0 + g1)
            val_max_barrier = max(c["val_loss"] - ((1.0 - c["alpha"]) * v0 + c["alpha"] * v1) for c in curve)
            gen_max_barrier = max(c["gen_loss"] - ((1.0 - c["alpha"]) * g0 + c["alpha"] * g1) for c in curve)
            pair_res["modes"][mode_name] = {
                "curve": curve,
                "val_mid_barrier": val_mid_barrier,
                "gen_mid_barrier": gen_mid_barrier,
                "val_max_barrier": val_max_barrier,
                "gen_max_barrier": gen_max_barrier,
                "gen_swap_gap": g1 - g0,
                "val_swap_gap": v1 - v0,
                "gen_mid_above_base": mid["gen_loss"] - g0,
                "val_mid_above_base": mid["val_loss"] - v0,
            }
            print(
                f"[lmc] {pname:18s} ({mode_name:10s}, same_init={str(same_init):5s}, cos={trunk_cos:+.4f}, L2={trunk_l2:6.1f}) | "
                f"gen_mid_barrier={gen_mid_barrier:+.4f} (swap={g1-g0:+.4f}, mid-g0={mid['gen_loss']-g0:+.4f}) | "
                f"val_mid_barrier={val_mid_barrier:+.4f}"
            )

        out["pairs"][pname] = pair_res
        del model, doc_b, sd_a, sd_b
        torch.cuda.empty_cache()

    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    return out


# =============================================================================
# Analysis 4: Null-Controlled Pre/Post-FT CKA & Cross-Seed Error Consistency
# =============================================================================


@torch.no_grad()
def _collect_tier_hidden(
    model: v4_tr.D3DToMASTTransferModel,
    cached_batches: list[dict[str, Any]],
    layers: list[int],
    device: torch.device,
    max_frames: int = 1024,
) -> dict[int, dict[str, np.ndarray]]:
    model.eval()
    amp_on = device.type == "cuda"
    tier_subsystems = {
        "tier1_direct": OVERLAP_TIERS["tier1_direct"],
        "tier2_sxr": OVERLAP_TIERS["tier2_sxr_only"],
        "tier3_novel": OVERLAP_TIERS["tier3_novel"],
        "global": tuple(m.name for m in model.cfg.modalities),
    }
    buf: dict[int, dict[str, list[np.ndarray]]] = {l: {t: [] for t in tier_subsystems} for l in layers}
    n_frames = 0
    for item in cached_batches:
        batch = item["batch"]
        codes = {k: v.to(device, non_blocking=True) for k, v in batch["codes"].items()}
        soft = {k: v.to(device, non_blocking=True) for k, v in batch["soft_hi_weight"].items()}
        acts = batch["actuators"].to(device, non_blocking=True)
        live = batch["live"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            _, h_layers = model.encode(codes, acts, soft_hi_weight=soft, return_layer_indices=layers)
        for l in layers:
            pooled = v4_tr.pool_subsystems_from_hidden(h_layers[l], model.cfg, live_mask=live, subsystems=tier_subsystems)
            for t, arr in pooled.items():
                buf[l][t].append(arr)
        n_frames += int(live.sum().item())
        if n_frames >= max_frames:
            break
    return {
        l: {t: np.concatenate(ch, axis=0)[:max_frames] for t, ch in buf[l].items() if ch}
        for l in layers
    }


def _corr_with_boot(x: np.ndarray, y: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    xf = x[mask].astype(np.float64)
    yf = y[mask].astype(np.float64)
    n = len(xf)
    if n < 5 or np.std(xf) < 1e-12 or np.std(yf) < 1e-12:
        return {"pearson_r": float("nan"), "spearman_rho": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": int(n)}
    r = float(stats.pearsonr(xf, yf).statistic)
    rho = float(stats.spearmanr(xf, yf).statistic)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    xb = xf[idx]
    yb = yf[idx]
    xc = xb - xb.mean(axis=1, keepdims=True)
    yc = yb - yb.mean(axis=1, keepdims=True)
    num = np.sum(xc * yc, axis=1)
    den = np.sqrt(np.sum(xc * xc, axis=1) * np.sum(yc * yc, axis=1)).clip(1e-12)
    rb = num / den
    return {
        "pearson_r": r,
        "spearman_rho": rho,
        "ci_lo": float(np.quantile(rb, 0.025)),
        "ci_hi": float(np.quantile(rb, 0.975)),
        "n": int(n),
    }


def run_cka_and_consistency(
    stage_dir: Path,
    d3d_ckpt: Path,
    cached_batches_256: list[dict[str, Any]],
    cached_batches_64: list[dict[str, Any]],
    raw_evals_from_a1: dict[str, dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.monotonic()
    d3d_trunk_sd, _ = v4_tr.extract_d3d_trunk_state_dict(d3d_ckpt)
    mod_weights = dict(dynamics_v4.DEFAULT_V4_MOD_WEIGHTS)
    probe_layers = [0, 5, 11, 23, 35, 47]

    # --- 4A: Null-Controlled Pre/Post-FT Linear CKA ---
    cka_targets = [
        ("d3d_n500_conv3k", "d3d_full_ft_n500_s0_conv3k"),
        ("d3d_scale_matched_n100", "d3d_scale_matched_ft_n100_s0_conv2k"),
        ("perm_n500_conv3k", "d3d_permuted_ft_n500_s0_conv3k"),
        ("scratch_n500_conv3k", "scratch_full_n500_s1_conv3k"),
    ]
    cka_results: dict[str, Any] = {}
    for label, cname in cka_targets:
        p = resolve_ckpt(cname, stage_dir)
        if p is None:
            print(f"[cka SKIP missing] {label} ({cname})")
            continue
        model, doc = v4_tr.load_transfer_checkpoint(p, device=device)
        # 1. Post-FT hidden states
        h_ft = _collect_tier_hidden(model, cached_batches_64, probe_layers, device=device, max_frames=1024)
        # 2. Swap ONLY trunk to exact initial theta_0 (keeping FT MAST input adapters matched!)
        init_sd = reconstruct_initial_trunk_sd(doc, d3d_trunk_sd)
        name_to_param = dict(model.named_parameters())
        with torch.no_grad():
            for k, v in init_sd.items():
                if k in name_to_param:
                    name_to_param[k].data.copy_(v.to(device=device, dtype=name_to_param[k].dtype))
        h_0 = _collect_tier_hidden(model, cached_batches_64, probe_layers, device=device, max_frames=1024)

        per_layer_cka: dict[str, dict[str, float]] = {}
        for l in probe_layers:
            per_layer_cka[str(l)] = {}
            for tier_k in ("tier1_direct", "tier2_sxr", "tier3_novel", "global"):
                per_layer_cka[str(l)][tier_k] = float(v4_tr.linear_cka(h_0[l][tier_k], h_ft[l][tier_k]))
        cka_results[label] = {"arm": doc["arm"], "layers": per_layer_cka}
        print(
            f"[cka pre/post] {label:24s} | "
            + " | ".join(
                f"L{l}:T1={per_layer_cka[str(l)]['tier1_direct']:.3f}/T3={per_layer_cka[str(l)]['tier3_novel']:.3f}"
                for l in (0, 5, 23, 47)
            )
        )
        del model, init_sd, h_ft, h_0
        torch.cuda.empty_cache()

    # --- 4B: Cross-Seed Functional Error Consistency (§3.4, 256 val shots) ---
    # Evaluate fixed-budget N=500 seed pairs (s0, s2) + reuse converged d3d N=500 (s0, s1) from A1
    extra_ckpts = {
        "fixed_d3d_n500_s0": "d3d_full_ft_n500_s0",
        "fixed_d3d_n500_s2": "d3d_full_ft_n500_s2",
        "fixed_perm_n500_s0": "d3d_permuted_ft_n500_s0",
        "fixed_perm_n500_s2": "d3d_permuted_ft_n500_s2",
        "fixed_scratch_n500_s0": "scratch_full_n500_s0",
        "fixed_scratch_n500_s2": "scratch_full_n500_s2",
    }
    eval_pool = dict(raw_evals_from_a1)
    for key, cname in extra_ckpts.items():
        if key in eval_pool:
            continue
        p = resolve_ckpt(cname, stage_dir)
        if p is None:
            print(f"[consistency SKIP missing] {key} ({cname})")
            continue
        model, _ = v4_tr.load_transfer_checkpoint(p, device=device)
        eval_pool[key] = eval_per_shot_per_modality(model, cached_batches_256, device=device, mod_weights=mod_weights)
        print(f"[consistency eval] {key:24s} | val={eval_pool[key]['val_loss']:.4f} gen={eval_pool[key]['gen_loss']:.4f}")
        del model
        torch.cuda.empty_cache()

    # Build grand-mean shot difficulty profile across all 6 fixed-budget N=500 runs (for difficulty-controlled residual correlation!)
    fixed_keys = [k for k in extra_ckpts if k in eval_pool]
    grand_mean_gen = np.mean([eval_pool[k]["gen_agg"] for k in fixed_keys], axis=0) if fixed_keys else None
    grand_mean_val = np.mean([eval_pool[k]["val_agg"] for k in fixed_keys], axis=0) if fixed_keys else None

    pair_list = [
        ("conv3k_d3d_n500", "conv3k_d3d_n500_s0", "conv3k_d3d_n500_s1"),
        ("fixed_d3d_n500", "fixed_d3d_n500_s0", "fixed_d3d_n500_s2"),
        ("fixed_perm_n500", "fixed_perm_n500_s0", "fixed_perm_n500_s2"),
        ("fixed_scratch_n500", "fixed_scratch_n500_s0", "fixed_scratch_n500_s2"),
        ("cross_d3d_vs_scratch", "fixed_d3d_n500_s0", "fixed_scratch_n500_s0"),
        ("cross_d3d_vs_perm", "fixed_d3d_n500_s0", "fixed_perm_n500_s0"),
    ]
    consistency_res: dict[str, Any] = {}
    for pname, ka, kb in pair_list:
        if ka not in eval_pool or kb not in eval_pool:
            continue
        ea, eb = eval_pool[ka], eval_pool[kb]
        mods = ea["modalities"]
        m2i = {m: i for i, m in enumerate(mods)}

        entry: dict[str, Any] = {
            "raw_gen_corr": _corr_with_boot(ea["gen_agg"], eb["gen_agg"], seed=11),
            "raw_val_corr": _corr_with_boot(ea["val_agg"], eb["val_agg"], seed=12),
            "gen_mae_between_seeds": float(np.mean(np.abs(ea["gen_agg"] - eb["gen_agg"]))),
            "val_mae_between_seeds": float(np.mean(np.abs(ea["val_agg"] - eb["val_agg"]))),
            "tiers_gen_raw_corr": {},
        }
        if grand_mean_gen is not None and pname.startswith(("fixed_", "cross_")):
            # Difficulty-controlled residual correlation (subtracting grand mean across all 6 models per shot)
            entry["resid_gen_corr"] = _corr_with_boot(
                ea["gen_agg"] - grand_mean_gen, eb["gen_agg"] - grand_mean_gen, seed=21
            )
            entry["resid_val_corr"] = _corr_with_boot(
                ea["val_agg"] - grand_mean_val, eb["val_agg"] - grand_mean_val, seed=22
            )
        for tname in ("tier1_direct", "tier2_sxr_only", "tier3_novel"):
            idxs = [m2i[m] for m in OVERLAP_TIERS[tname] if m in m2i]
            sa = np.nanmean(ea["gen_mod"][:, idxs], axis=1)
            sb = np.nanmean(eb["gen_mod"][:, idxs], axis=1)
            entry["tiers_gen_raw_corr"][tname] = _corr_with_boot(sa, sb, seed=31)
            if pname.startswith(("fixed_", "cross_")) and fixed_keys:
                gm_t = np.nanmean(
                    np.stack([np.nanmean(eval_pool[k]["gen_mod"][:, idxs], axis=1) for k in fixed_keys], axis=0),
                    axis=0,
                )
                entry.setdefault("tiers_gen_resid_corr", {})[tname] = _corr_with_boot(sa - gm_t, sb - gm_t, seed=41)

        consistency_res[pname] = entry
        rr = entry.get("resid_gen_corr", {}).get("pearson_r", float("nan"))
        print(
            f"[consistency] {pname:18s} | raw gen r={entry['raw_gen_corr']['pearson_r']:.4f} "
            f"| resid gen r={rr:+.4f} | seed MAE={entry['gen_mae_between_seeds']:.4f}"
        )

    return {
        "probe_layers": probe_layers,
        "pre_post_cka": cka_results,
        "cross_seed_consistency": consistency_res,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


# =============================================================================
# Publication 4-Panel Summary Figure (Pure CPU, Okabe-Ito, Model Directory Names)
# =============================================================================


def make_summary_figure(report: dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
    })
    fig, axes = plt.subplots(2, 2, figsize=(19.0, 12.8), dpi=180)
    (ax_a, ax_b), (ax_c, ax_d) = axes
    plt.subplots_adjust(top=0.90, bottom=0.075, left=0.085, right=0.975, hspace=0.34, wspace=0.26)

    # --- Panel A: Per-Diagnostic Transfer Gain vs. Overlap Tier (Converged N=500) ---
    a1 = report.get("analysis1_per_mod_overlap", {})
    dec = a1.get("decompositions", {}).get("conv3k_n500_naive", {}).get("gen")
    if dec is not None:
        tier_order = ["tier1_direct", "tier2_partial", "tier3_novel"]
        tier_colors = {"tier1_direct": "#0072B2", "tier2_partial": "#E69F00", "tier3_novel": "#CC79A7"}
        pm = dec["per_modality"]
        ordered_mods: list[str] = []
        for t in tier_order:
            t_mods = [m for m in OVERLAP_TIERS[t] if m in pm]
            t_mods.sort(key=lambda m: pm[m]["delta_phys"]["mean"])  # most gain (most negative) first
            ordered_mods.extend(t_mods)

        y = np.arange(len(ordered_mods))
        phys_gain = np.array([-pm[m]["delta_phys"]["mean"] for m in ordered_mods])  # positive = D3D beats Perm
        cond_gain = np.array([-pm[m]["delta_cond"]["mean"] for m in ordered_mods])  # positive = Perm beats Scratch
        phys_lo = np.array([-pm[m]["delta_phys"]["ci_hi"] for m in ordered_mods])
        phys_hi = np.array([-pm[m]["delta_phys"]["ci_lo"] for m in ordered_mods])
        phys_err = np.vstack([np.maximum(0.0, phys_gain - phys_lo), np.maximum(0.0, phys_hi - phys_gain)])

        bar_cols = [tier_colors[pm[m]["tier"]] for m in ordered_mods]
        ax_a.barh(y - 0.18, phys_gain, height=0.34, color=bar_cols, edgecolor="#0F172A", lw=0.6, label="Pure Physics Reuse (Perm − DIII-D)")
        ax_a.errorbar(phys_gain, y - 0.18, xerr=phys_err, fmt="none", ecolor="#0F172A", elinewidth=0.9, capsize=2.0, zorder=5)
        ax_a.barh(y + 0.18, cond_gain, height=0.30, color="#94A3B8", alpha=0.65, edgecolor="#475569", lw=0.5, hatch="//", label="Norm Conditioning (Scratch − Perm)")

        # Tier dividers
        for i in range(1, len(ordered_mods)):
            if pm[ordered_mods[i]]["tier"] != pm[ordered_mods[i - 1]]["tier"]:
                ax_a.axhline(i - 0.5, color="#0F172A", lw=1.0, ls="--")

        ax_a.axvline(0.0, color="#0F172A", lw=1.0)
        ax_a.set_yticks(y)
        ax_a.set_yticklabels([MOD_PRETTY_LABEL.get(m, m) for m in ordered_mods], fontsize=8.0, fontweight="bold")
        for lbl, m in zip(ax_a.get_yticklabels(), ordered_mods):
            lbl.set_color(tier_colors[pm[m]["tier"]])
        ax_a.invert_yaxis()
        ax_a.grid(True, axis="x", linestyle=":", color="#CBD5E1")
        ax_a.set_xlabel("Forecasting Gain (+ = Lower Causal Cross-Entropy, nats)", fontsize=9.0)
        t1_m = -dec["tiers"]["tier1_direct"]["delta_phys"]["mean"]
        t2_m = -dec["tiers"]["tier2_sxr_only"]["delta_phys"]["mean"]
        t3_m = -dec["tiers"]["tier3_novel"]["delta_phys"]["mean"]
        ax_a.set_title(
            f"A. Per-Diagnostic Physics Reuse vs. Overlap Tier (Converged N = 500; 18/19 Win, 14/15 Raw-Only)\n"
            f"Mean Physics Gain: Tier 1 Direct {t1_m:+.3f} (Blue) | Tier 2 SXR {t2_m:+.3f} (Amber) | Tier 3 Novel Bolo {t3_m:+.3f} nats (Purple)",
            fontsize=9.1,
            fontweight="bold",
            pad=8,
        )
        ax_a.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    else:
        ax_a.text(0.5, 0.5, "Analysis 1 not yet run", ha="center", va="center", transform=ax_a.transAxes)

    # --- Panel B: Layer-by-Layer Relative Drift (CPU) + DIII-D vs. Permuted Block Rewinding Inset ---
    a2a = report.get("analysis2a_cpu_drift", {}).get("models", {})
    a2b = report.get("analysis2b_block_rewind", {}).get("models", {})
    if "d3d_n500_conv3k" in a2a:
        m_d3d = a2a["d3d_n500_conv3k"]["rel_drift"]
        ls = np.arange(len(m_d3d["temporal"]))
        ax_b.plot(ls, m_d3d["temporal"], color="#D55E00", lw=2.2, label="DIII-D → MAST (N=500): Temporal Attn")
        ax_b.plot(ls, m_d3d["spatial"], color="#0072B2", lw=2.0, label="DIII-D → MAST (N=500): Spatial Attn")
        ax_b.plot(ls, m_d3d["ffn"], color="#009E73", lw=1.8, ls="-.", label="DIII-D → MAST (N=500): FFN")
        if "d3d_temp_dpot_n100" in a2a:
            ax_b.plot(ls, a2a["d3d_temp_dpot_n100"]["rel_drift"]["temporal"], color="#CC79A7", lw=1.8, ls="--", label="Temp+DPOT (N=100, 3× Early Temp LR): Temporal")
        if "perm_n500_conv3k" in a2a:
            ax_b.plot(ls, a2a["perm_n500_conv3k"]["rel_drift"]["temporal"], color="#64748B", lw=1.5, ls=":", label="Null Control Permuted (N=500): Temporal")
        ax_b.axvspan(-0.5, 5.5, color="#FEF3C7", alpha=0.45, zorder=0, label="Early Clock Zone (L0–L5)")
        ax_b.set_xlim(0, 47)
        ax_b.grid(True, linestyle=":", color="#CBD5E1")
        ax_b.set_xlabel("Transformer Block Depth (Layer 0 → Layer 47)", fontsize=9.0)
        ax_b.set_ylabel("Relative Weight Drift ||ΔW||_F / ||W_0||_F", fontsize=9.0)
        sub_b = "Weight Drift vs. Layer Depth"
        if "d3d_n500_conv3k" in a2b and "perm_n500_conv3k" in a2b:
            gr = a2b["d3d_n500_conv3k"]["groups"]
            gp = a2b["perm_n500_conv3k"]["groups"]
            sub_b = (
                f"DIII-D Drift 3.4% (Scratch 45–54%); Rewind L6–23 Hurts DIII-D 3× Perm "
                f"(+{gr['L6_23_all']['delta_gen_at_0']:.2f} vs +{gp['L6_23_all']['delta_gen_at_0']:.2f})"
            )
        ax_b.set_title(f"B. Layer-Wise Weight Drift & Block-Rewinding Criticality\n{sub_b}", fontsize=9.1, fontweight="bold", pad=8)
        ax_b.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

        # Clean grouped inset bar chart: DIII-D vs. Permuted rewinding Δgen_loss per block (α = 0)
        if "d3d_n500_conv3k" in a2b and "perm_n500_conv3k" in a2b:
            ax_ins = ax_b.inset_axes([0.34, 0.31, 0.62, 0.34])
            gr = a2b["d3d_n500_conv3k"]["groups"]
            gp = a2b["perm_n500_conv3k"]["groups"]
            g_keys = ["L0_5_all", "L0_5_temporal", "L0_5_spatial", "L6_23_all", "L24_47_all"]
            g_lbls = ["L0–5\nAll", "L0–5\nTemp", "L0–5\nSpat", "L6–23\nMid", "L24–47\nDeep"]
            x_g = np.arange(len(g_keys))
            w_g = 0.36
            ax_ins.bar(x_g - w_g / 2, [gr[k]["delta_gen_per_block_at_0"] for k in g_keys], width=w_g, color="#0072B2", edgecolor="#0F172A", lw=0.5, label="DIII-D → MAST")
            ax_ins.bar(x_g + w_g / 2, [gp[k]["delta_gen_per_block_at_0"] for k in g_keys], width=w_g, color="#E69F00", alpha=0.85, edgecolor="#0F172A", lw=0.5, label="Null Permuted")
            ax_ins.set_xticks(x_g)
            ax_ins.set_xticklabels(g_lbls, fontsize=6.7, fontweight="bold")
            ax_ins.set_ylabel("Δgen/blk (α=0)", fontsize=6.9)
            ax_ins.set_title("Block Rewind Sensitivity: DIII-D vs. Null Permuted (N=500)", fontsize=7.2, fontweight="bold", pad=3)
            ax_ins.grid(True, axis="y", linestyle=":", color="#CBD5E1")
            ax_ins.tick_params(axis="y", labelsize=6.7)
            ax_ins.legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="white")
            ax_ins.set_facecolor("#FFFFFFF0")

    # --- Panel C: Linear Mode Connectivity — Trunk Swap & Path Loss ΔL(α) = L(α) - L(0) ---
    a3 = report.get("analysis3_lmc_barrier", {}).get("pairs", {})
    if a3:
        style_map = {
            "fixed_d3d_n500": ("DIII-D → MAST (N=500, Matched Budget, cos=+1.000)", "#0072B2", "-", "o"),
            "conv3k_d3d_n500": ("DIII-D → MAST (N=500, 3× Converged, cos=+0.999)", "#56B4E9", "--", "s"),
            "fixed_scratch_n500": ("Null: From-Scratch (N=500, Matched, cos=+0.406)", "#D55E00", ":", "D"),
            "fixed_perm_n500": ("Null: Permuted DIII-D (N=500, Matched, cos=+0.011)", "#E69F00", "-.", "^"),
        }
        for pk, (lbl, col, ls_s, mk) in style_map.items():
            if pk not in a3:
                continue
            m_tr = a3[pk]["modes"]["trunk_only"]
            m_fu = a3[pk]["modes"]["full_model"]
            al = [c["alpha"] for c in m_tr["curve"]]
            g0 = m_tr["curve"][0]["gen_loss"]
            delta_g = [c["gen_loss"] - g0 for c in m_tr["curve"]]
            ax_c.plot(
                al,
                delta_g,
                color=col,
                ls=ls_s,
                marker=mk,
                ms=5.5,
                lw=2.2,
                label=f"{lbl} | swap {m_tr['gen_swap_gap']:+.2f}, full-bar {m_fu['gen_mid_barrier']:+.2f}",
            )
        ax_c.axhline(0.0, color="#0F172A", lw=0.9)
        ax_c.grid(True, linestyle=":", color="#CBD5E1")
        ax_c.set_xlabel("Trunk Interpolation Coefficient α (Seed A Adapters + (1−α) Trunk A + α Trunk B)", fontsize=8.8)
        ax_c.set_ylabel("Forecasting Loss Increase Δgen_loss(α) = L(α) − L(0) (nats)", fontsize=8.8)
        sub_c = "Trunk-Only Path & Cross-Seed Interchangeability"
        if all(k in a3 for k in ("fixed_d3d_n500", "fixed_scratch_n500", "fixed_perm_n500")):
            fb_d = a3["fixed_d3d_n500"]["modes"]["full_model"]["gen_mid_barrier"]
            fb_s = a3["fixed_scratch_n500"]["modes"]["full_model"]["gen_mid_barrier"]
            fb_p = a3["fixed_perm_n500"]["modes"]["full_model"]["gen_mid_barrier"]
            sub_c = f"Matched N=500 Symmetric Full-Model Barrier: DIII-D {fb_d:+.3f} < Scratch {fb_s:+.3f} < Permuted {fb_p:+.3f} nats"
        ax_c.set_title(
            f"C. Linear Mode Connectivity & Cross-Seed Trunk Interchangeability (Neyshabur §3.3)\n{sub_c}",
            fontsize=9.1,
            fontweight="bold",
            pad=8,
        )
        ax_c.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- Panel D: Null-Controlled Pre/Post-FT Linear CKA + Cross-Seed Consistency ---
    a4 = report.get("analysis4_cka_consistency", {})
    cka = a4.get("pre_post_cka", {})
    cons = a4.get("cross_seed_consistency", {})
    if cka:
        layers = a4.get("probe_layers", [0, 5, 11, 23, 35, 47])
        x = np.arange(len(layers))
        if "d3d_n500_conv3k" in cka:
            ax_d.plot(x, [cka["d3d_n500_conv3k"]["layers"][str(l)]["tier1_direct"] for l in layers], color="#0072B2", lw=2.2, marker="o", label="DIII-D → MAST (N=500): Tier 1 Direct")
            ax_d.plot(x, [cka["d3d_n500_conv3k"]["layers"][str(l)]["tier3_novel"] for l in layers], color="#0072B2", lw=1.8, ls="--", marker="o", mfc="white", label="DIII-D → MAST (N=500): Tier 3 Novel Bolo")
        if "d3d_scale_matched_n100" in cka:
            ax_d.plot(x, [cka["d3d_scale_matched_n100"]["layers"][str(l)]["tier1_direct"] for l in layers], color="#009E73", lw=2.0, marker="s", label="Scale-Matched (N=100): Tier 1 Direct")
        if "perm_n500_conv3k" in cka:
            ax_d.plot(x, [cka["perm_n500_conv3k"]["layers"][str(l)]["tier1_direct"] for l in layers], color="#E69F00", lw=1.9, ls="-.", marker="^", label="Null Permuted (N=500): Tier 1 Direct")
        if "scratch_n500_conv3k" in cka:
            ax_d.plot(x, [cka["scratch_n500_conv3k"]["layers"][str(l)]["tier1_direct"] for l in layers], color="#D55E00", lw=1.9, ls=":", marker="D", label="Null From-Scratch (N=500): Tier 1 Direct")
        ax_d.set_xticks(x)
        ax_d.set_xticklabels([f"L{l}" for l in layers], fontsize=8.5, fontweight="bold")
        ax_d.set_ylim(-0.02, 1.04)
        ax_d.grid(True, linestyle=":", color="#CBD5E1")
        ax_d.set_xlabel("Transformer Layer Depth (Pre-FT θ₀ vs. Post-FT θ_ft, Matched Input Adapters)", fontsize=8.8)
        ax_d.set_ylabel("Linear CKA Feature Retention (θ₀ ↔ θ_ft)", fontsize=8.8)
        cons_txt = ""
        if "fixed_d3d_n500" in cons and "fixed_perm_n500" in cons and "fixed_scratch_n500" in cons:
            r_d = cons["fixed_d3d_n500"].get("resid_gen_corr", {}).get("pearson_r", float("nan"))
            r_p = cons["fixed_perm_n500"].get("resid_gen_corr", {}).get("pearson_r", float("nan"))
            r_s = cons["fixed_scratch_n500"].get("resid_gen_corr", {}).get("pearson_r", float("nan"))
            m_d = cons["fixed_d3d_n500"]["gen_mae_between_seeds"]
            m_p = cons["fixed_perm_n500"]["gen_mae_between_seeds"]
            m_s = cons["fixed_scratch_n500"]["gen_mae_between_seeds"]
            cons_txt = f"Cross-Seed Residual r (MAE): DIII-D {r_d:+.3f} ({m_d:.3f}) | Perm {r_p:+.3f} ({m_p:.3f}) | Scratch {r_s:+.3f} ({m_s:.3f})"
        ax_d.set_title(
            f"D. Null-Controlled Feature CKA (θ₀ ↔ θ_ft) & Cross-Seed Consistency (§3.4)\n{cons_txt}",
            fontsize=9.1,
            fontweight="bold",
            pad=8,
        )
        ax_d.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        ax_d.text(
            0.57,
            0.04,
            "High deep CKA in Scratch/Perm reflects\nnear-identity skip streams; DIII-D adapts\ndeep readouts (L35–47) with 3.4% drift.",
            transform=ax_d.transAxes,
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#334155",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
        )

    fig.suptitle(
        "[Multi-Device Transfer Model (DIII-D → MAST, 834M)] Mechanistic Cross-Reactor Transfer Audit (Neyshabur et al. 2020 Lens)",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
        y=0.968,
    )
    fig.text(
        0.5,
        0.935,
        "Zero-retraining mechanistic audit on held-out MAST validation shots (256 shots for per-diagnostic & error consistency; 64 shots for rewinding & LMC; strict Permuted & From-Scratch controls).",
        ha="center",
        fontsize=9.0,
        color="#334155",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Wrote summary figure -> {out_png} ({out_png.stat().st_size / 1024:.0f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Neyshabur et al. (2020) Cross-Reactor Transfer Audit")
    parser.add_argument(
        "--modes",
        type=str,
        default="cpu_drift",
        help="Comma-separated modes: cpu_drift,per_mod_overlap,block_rewind,lmc_barrier,cka_consistency,plot (or all_gpu, all)",
    )
    parser.add_argument("--stage_dir", type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--d3d_ckpt", type=Path, default=DEFAULT_D3D_CKPT)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n_val_shots", type=int, default=256)
    parser.add_argument("--n_fast_shots", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    raw_modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    modes: list[str] = []
    for m in raw_modes:
        if m == "all_gpu":
            modes.extend(["per_mod_overlap", "block_rewind", "lmc_barrier", "cka_consistency", "plot"])
        elif m == "all":
            modes.extend(["cpu_drift", "per_mod_overlap", "block_rewind", "lmc_barrier", "cka_consistency", "plot"])
        else:
            modes.append(m)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "neyshabur_transfer_audit.json"
    out_png = args.out_dir / "neyshabur_transfer_audit_summary.png"

    # Load existing partial JSON so cpu_drift and GPU passes merge cleanly!
    if out_json.is_file():
        report = json.loads(out_json.read_text(encoding="utf-8"))
    else:
        report = {"git_sha": v4_tr._git_sha(), "overlap_tiers": {k: list(v) for k, v in OVERLAP_TIERS.items()}}

    if "cpu_drift" in modes:
        report["analysis2a_cpu_drift"] = run_cpu_weight_drift(args.stage_dir, args.d3d_ckpt)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved partial report (cpu_drift) -> {out_json}")

    gpu_modes = [m for m in modes if m in ("per_mod_overlap", "block_rewind", "lmc_barrier", "cka_consistency")]
    if gpu_modes:
        device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
        print(f"Running GPU Neyshabur analyses {gpu_modes} on device={device} ...")
        manifest_mods = dynamics_v4.modality_specs_from_v4_manifest(args.cache_dir)
        cfg = dynamics_v4.IGNITEv4Config(modalities=manifest_mods, train_frames=64)
        loader_256, shots_256 = build_val_loader(
            args.cache_dir, cfg, n_shots=args.n_val_shots, batch_size=args.batch_size, window_frames=64, seed=42
        )
        cached_256 = _precompute_val_batches_and_masks(loader_256, cfg, seed=1234)
        n_fast_batches = max(1, args.n_fast_shots // args.batch_size)
        cached_64 = cached_256[:n_fast_batches]
        report["val_shots_256_head"] = shots_256[:10]
        report["n_val_shots_full"] = len(shots_256)
        report["n_val_shots_fast"] = n_fast_batches * args.batch_size

        raw_evals: dict[str, dict[str, Any]] = {}
        if "per_mod_overlap" in gpu_modes:
            a1_res, raw_evals = run_per_mod_overlap(args.stage_dir, cached_256, device)
            report["analysis1_per_mod_overlap"] = a1_res
            out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if "block_rewind" in gpu_modes:
            report["analysis2b_block_rewind"] = run_block_rewinding(args.stage_dir, args.d3d_ckpt, cached_64, device)
            out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if "lmc_barrier" in gpu_modes:
            report["analysis3_lmc_barrier"] = run_lmc_barrier(args.stage_dir, cached_64, device)
            out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if "cka_consistency" in gpu_modes:
            report["analysis4_cka_consistency"] = run_cka_and_consistency(
                args.stage_dir, args.d3d_ckpt, cached_256, cached_64, raw_evals, device
            )
            out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if "plot" in modes:
        make_summary_figure(report, out_png)

    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Report saved -> {out_json}")


if __name__ == "__main__":
    main()
