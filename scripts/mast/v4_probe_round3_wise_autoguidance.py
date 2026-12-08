"""Round 3 Zero-Training 8-Minute Frontier Probes (Pitch #5 Part A + Pitch #4 Part A).

1. Pitch #5 Part A — Block-Selective WiSE-FT + Trunk-Only Model Soup (~3 min):
   - Block-Selective WiSE-FT on finished 830M FactorizedFSQ N=100 checkpoint:
     L0-5.spatial -> alpha=0.0 (exact untouched DIII-D), L0-5.temporal & IO -> alpha=1.0,
     sweep L6-47 alpha in {0.5, 0.75, 0.9, 1.0}.
   - Trunk-Only Model Soup on N=500 DIII-D -> MAST seeds (s0, s2):
     average L0-47 trunk + out_norm across lambda in {0.0, 0.25, 0.5, 0.75, 1.0}, keeping s0 IO.
   - Pass Gate: beats single-seed checkpoint by >= 0.025 nats on val_loss or gen_loss.

2. Pitch #4 Part A — Modality-Selective Autoguidance on 500 ms Rollout (~5 min):
   - main = finished 830M FactorizedFSQ N=100 checkpoint
   - bad  = matched Permuted FactorizedFSQ checkpoint (same cache_d3d_adapted)
   - Sweep w in {0.0, 0.3, 0.6, 1.0} ONLY on {mirnov_omv, mirnov_cc, camera_rgb}
     (w = 0 on all Ordered-256 modalities) across the exact 7 val_report_100 shots
     (H=100 frames = 500 ms open-loop, K=1 seed for crisp deterministic comparison).

Usage:
  CUDA_VISIBLE_DEVICES=1 bash scripts/mast/py.sh scripts/mast/v4_probe_round3_wise_autoguidance.py
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

_REPO_ROOT = Path("/home/nvidia/FusionAIHub")
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts" / "mast")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v4_d3d_transfer_experiment as expg
import v4_eval_rollout
from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4 as dv4

D3D_CKPT = Path("/models/intermediate/d3d_ignite/ignite_dynamics_v4ft_ss75g_l48_v4ft_fdp_step21200.pt")
FACTFSQ_CKPT = Path(
    "/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice_conv3k/"
    "d3d_scale_matched_temp_dpot_adapted_tok_factfsq_n100_s0_conv2k/transfer_best_gen.pt"
)
PERM_FACTFSQ_CKPT = Path(
    "/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice_conv3k/"
    "d3d_permuted_temp_dpot_adapted_tok_factfsq_n100_s0_conv2k/transfer_best_gen.pt"
)
N500_S0_CKPT = Path(
    "/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice/d3d_full_ft_n500_s0/transfer_best_gen.pt"
)
N500_S2_CKPT = Path(
    "/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice/d3d_full_ft_n500_s2/transfer_best_gen.pt"
)
CACHE_ADAPTED = Path("/models/intermediate/mast/v4_5ms/cache_d3d_adapted")
CACHE_V4 = Path("/models/intermediate/mast/v4_5ms/cache")
COMPARE_JSON = Path("/models/intermediate/mast/v4_5ms/eval/adapted_tok_vs_native_rollout_compare.json")
OUT_DIR = Path("/models/intermediate/mast/v4_5ms/eval/round3_wise_autoguidance")

GUIDED_MODS = frozenset(("mirnov_omv", "mirnov_cc", "camera_rgb"))


def _build_val_loader(cache_dir: Path, modalities: tuple[dv4.ModalitySpecV4, ...], max_shots: int = 128) -> list[dict[str, Any]]:
    _, val_all, _ = dv4.resolve_v4_split(cache_dir, write=False, log=None)
    val_shots = expg.permute_val_shots(val_all, seed=0)[:max_shots]
    ds = dv4.V4FrameCodeDataset(
        cache_dir,
        val_shots,
        window_frames=64,
        modalities=modalities,
        window_sample="center",
        preload_ram=False,
    )
    batches: list[dict[str, Any]] = []
    bs = 4
    for i in range(0, len(ds), bs):
        items = [ds[j] for j in range(i, min(i + bs, len(ds)))]
        batches.append(torch.utils.data.default_collate(items))
    return batches


@torch.no_grad()
def _eval_val_and_gen(
    model: expg.D3DTransferModel,
    batches: list[dict[str, Any]],
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    mask_cfg = dv4.V4MaskConfig()
    val_losses, gen_losses = [], []
    gen = torch.Generator(device=device).manual_seed(2026)
    for b in batches:
        codes = {k: v.to(device, non_blocking=True) for k, v in b["codes"].items()}
        soft = {k: v.to(device, non_blocking=True) for k, v in b["soft_hi_weight"].items()}
        acts = b["actuators"].to(device, non_blocking=True)
        pres = b["present"].to(device, non_blocking=True)
        live = b["live"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lv = model.training_loss(
                codes, acts, soft_hi_weight=soft, present=pres, live=live,
                mask_cfg=mask_cfg, generator=gen, ratio_override=0.5, history_frames_override=0,
                term_loss_weight=0.0,
            )
            lg = model.training_loss(
                codes, acts, soft_hi_weight=soft, present=pres, live=live,
                mask_cfg=mask_cfg, generator=gen, ratio_override=1.0, history_frames_override=20,
                term_loss_weight=0.0,
            )
        val_losses.append(float(lv.item()))
        gen_losses.append(float(lg.item()))
    return float(np.mean(val_losses)), float(np.mean(gen_losses))


def run_pitch5_wise_and_soup(device: torch.device) -> dict[str, Any]:
    t0 = time.time()
    print("\n=== PITCH #5 PART A: Block-Selective WiSE-FT + Trunk-Only Model Soup ===", flush=True)
    d3d_trunk, _ = expg.extract_d3d_trunk_state_dict(D3D_CKPT)

    # 1. Block-Selective WiSE-FT on 830M FactorizedFSQ N=100
    model, doc = expg.load_transfer_checkpoint(FACTFSQ_CKPT, device=device)
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    batches_ad = _build_val_loader(CACHE_ADAPTED, model.cfg.modalities, max_shots=96)

    v0, g0 = _eval_val_and_gen(model, batches_ad, device)
    print(f"  [WiSE-FT] baseline (alpha=1.0 all): val={v0:.4f} gen={g0:.4f}", flush=True)
    wise_rows = [{"name": "baseline_all_1.0", "alpha_l05_spatial": 1.0, "alpha_l6_47": 1.0, "val_loss": round(v0, 4), "gen_loss": round(g0, 4)}]

    best_wise_v, best_wise_g = v0, g0
    for alpha_deep in (0.50, 0.75, 0.90, 1.00):
        new_sd = {}
        for k, v_ft in base_sd.items():
            if k in d3d_trunk and v_ft.shape == d3d_trunk[k].shape:
                v_d3d = d3d_trunk[k].to(dtype=v_ft.dtype)
                is_early = any(k.startswith(f"blocks.{i}.") for i in range(6))
                if is_early and (".spatial." in k or ".sn." in k):
                    # L0-5.spatial -> alpha=0.0 (exact untouched DIII-D!)
                    new_sd[k] = v_d3d
                elif is_early:
                    # L0-5.temporal & FFN -> keep alpha=1.0
                    new_sd[k] = v_ft
                else:
                    # L6-47 + out_norm -> interpolate
                    new_sd[k] = (1.0 - alpha_deep) * v_d3d + alpha_deep * v_ft
            else:
                new_sd[k] = v_ft
        model.load_state_dict(new_sd, strict=True)
        vv, gg = _eval_val_and_gen(model, batches_ad, device)
        best_wise_v = min(best_wise_v, vv)
        best_wise_g = min(best_wise_g, gg)
        print(f"  [WiSE-FT] L0-5.spat=0.0, L6-47={alpha_deep:.2f}: val={vv:.4f} (Δ={vv-v0:+.4f}) gen={gg:.4f} (Δ={gg-g0:+.4f})", flush=True)
        wise_rows.append({
            "name": f"l05spat0_deep{alpha_deep:.2f}",
            "alpha_l05_spatial": 0.0,
            "alpha_l6_47": alpha_deep,
            "val_loss": round(vv, 4),
            "gen_loss": round(gg, 4),
            "delta_val": round(vv - v0, 4),
            "delta_gen": round(gg - g0, 4),
        })

    del model, base_sd, batches_ad
    torch.cuda.empty_cache()

    # 2. Trunk-Only Model Soup on N=500 DIII-D -> MAST (s0 + s2)
    m_s0, _ = expg.load_transfer_checkpoint(N500_S0_CKPT, device=device)
    sd_s0 = {k: v.detach().cpu().clone() for k, v in m_s0.state_dict().items()}
    doc_s2 = torch.load(N500_S2_CKPT, map_location="cpu", weights_only=False)
    sd_s2 = doc_s2["model"]
    batches_v4 = _build_val_loader(CACHE_V4, m_s0.cfg.modalities, max_shots=96)

    soup_rows = []
    v_s0, g_s0 = _eval_val_and_gen(m_s0, batches_v4, device)
    print(f"  [Trunk Soup] s0 alone (lam=0.00): val={v_s0:.4f} gen={g_s0:.4f}", flush=True)
    soup_rows.append({"lambda_s2": 0.0, "val_loss": round(v_s0, 4), "gen_loss": round(g_s0, 4), "delta_val": 0.0, "delta_gen": 0.0})

    best_soup_v, best_soup_g = v_s0, g_s0
    for lam in (0.25, 0.50, 0.75, 1.00):
        new_sd = {}
        for k, v0_t in sd_s0.items():
            if (k.startswith("blocks.") or k.startswith("out_norm.")) and k in sd_s2 and sd_s2[k].shape == v0_t.shape:
                new_sd[k] = (1.0 - lam) * v0_t + lam * sd_s2[k].to(dtype=v0_t.dtype)
            else:
                new_sd[k] = v0_t
        m_s0.load_state_dict(new_sd, strict=True)
        vv, gg = _eval_val_and_gen(m_s0, batches_v4, device)
        if lam < 1.0:
            best_soup_v = min(best_soup_v, vv)
            best_soup_g = min(best_soup_g, gg)
        print(f"  [Trunk Soup] lam={lam:.2f} (s0 IO): val={vv:.4f} (Δ={vv-v_s0:+.4f}) gen={gg:.4f} (Δ={gg-g_s0:+.4f})", flush=True)
        soup_rows.append({
            "lambda_s2": lam,
            "val_loss": round(vv, 4),
            "gen_loss": round(gg, 4),
            "delta_val": round(vv - v_s0, 4),
            "delta_gen": round(gg - g_s0, 4),
        })

    del m_s0, sd_s0, sd_s2, batches_v4
    torch.cuda.empty_cache()

    best_gain_wise = max(v0 - best_wise_v, g0 - best_wise_g)
    best_gain_soup = max(v_s0 - best_soup_v, g_s0 - best_soup_g)
    return {
        "elapsed_s": round(time.time() - t0, 1),
        "wise_ft": wise_rows,
        "trunk_soup": soup_rows,
        "best_gain_wise_nats": round(best_gain_wise, 4),
        "best_gain_soup_nats": round(best_gain_soup, 4),
        "PASS_gate_0p025_nats": bool(max(best_gain_wise, best_gain_soup) >= 0.025),
    }


@torch.no_grad()
def _autoguided_rollout_shot(
    m_main: expg.D3DTransferModel,
    m_bad: expg.D3DTransferModel,
    entry: Mapping[str, Any],
    *,
    w_guide: float,
    k0: int = 20,
    horizon: int = 100,
    decode_steps: int = 8,
    device: torch.device,
) -> dict[str, Tensor]:
    """Single-seed MaskGIT rollout with modality-selective Autoguidance on GUIDED_MODS."""
    cfg = m_main.cfg
    n_live = int(entry.get("n_live", entry["actuators"].shape[0]))
    n_total = min(n_live, k0 + horizon)
    n_pred = n_total - k0
    if n_pred <= 0:
        return {}

    acts = torch.as_tensor(entry["actuators"][:n_total], dtype=torch.float32, device=device).unsqueeze(0)
    gt_codes = {m.name: torch.as_tensor(entry["codes"][m.name][:n_total], dtype=torch.long, device=device).unsqueeze(0) for m in cfg.modalities}
    raw_soft = entry.get("soft_hi_weight") or {}
    gt_soft = {
        m.name: torch.as_tensor(raw_soft[m.name][:k0], dtype=torch.float32, device=device).unsqueeze(0)
        for m in cfg.modalities
        if m.ordered_soft and m.name in raw_soft
    }

    seed_codes = {m.name: gt_codes[m.name][:, :k0] for m in cfg.modalities}
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        cache_main = m_main.start_history_cache(seed_codes, acts[:, :k0], soft_hi_weight=gt_soft, max_len=n_total)
        cache_bad = (
            m_bad.start_history_cache(seed_codes, acts[:, :k0], soft_hi_weight=gt_soft, max_len=n_total)
            if w_guide > 0.0
            else None
        )

    out_codes = {m.name: [gt_codes[m.name][:, :k0].cpu()] for m in cfg.modalities}
    keep_fracs = [math.cos(0.5 * math.pi * (s + 1) / decode_steps) for s in range(decode_steps)]
    gen = torch.Generator(device=device).manual_seed(42)

    def _logits_step(model: expg.D3DToMASTTransferModel, cache: Any, c_in: dict[str, Tensor], a_in: Tensor) -> dict[str, Tensor]:
        x = model._embed_inputs(c_in, a_in, frame_offset=cache.length)
        for idx, blk in enumerate(model.blocks):
            x, _, _ = blk.forward_next_frame(x, cache.past_k[idx], cache.past_v[idx])
        h = model._strip_reg(model.output_proj(model.out_norm(x)))
        return model.tok.logits_last(h)

    for step_f in range(n_pred):
        f_idx = k0 + step_f
        f_act = acts[:, f_idx : f_idx + 1]
        cur = {
            m.name: torch.full((1, 1, m.n_tok), m.mask_id, dtype=torch.long, device=device)
            for m in cfg.modalities
        }
        masked = {
            m.name: torch.ones((1, 1, m.n_tok), dtype=torch.bool, device=device)
            for m in cfg.modalities
        }
        for s_idx, kf in enumerate(keep_fracs):
            is_last = s_idx == decode_steps - 1
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_m = _logits_step(m_main, cache_main, cur, f_act)
                lg_b = _logits_step(m_bad, cache_bad, cur, f_act) if cache_bad is not None else None

            for m in cfg.modalities:
                lm = lg_m[m.name].float()  # (1, n_tok, V)
                if lg_b is not None and m.name in GUIDED_MODS:
                    lb = lg_b[m.name].float()
                    lm = lm + float(w_guide) * (lm - lb)
                if m.missing_code is not None and m.missing_code < lm.shape[-1]:
                    lm[..., m.missing_code] = -1e9
                probs = F.softmax(lm, dim=-1)
                samp = torch.multinomial(probs.reshape(-1, lm.shape[-1]), 1, generator=gen).reshape(1, m.n_tok)
                conf = probs.gather(-1, samp.unsqueeze(-1)).squeeze(-1)  # (1, n_tok)

                m_cur = masked[m.name][:, 0]  # (1, n_tok)
                cur[m.name][:, 0] = torch.where(m_cur, samp, cur[m.name][:, 0])
                if not is_last:
                    n_keep = int(round(kf * m.n_tok))
                    # Keep lowest-confidence tokens masked
                    score = torch.where(m_cur, conf, torch.full_like(conf, 2.0))
                    if n_keep > 0:
                        _, idx_low = torch.topk(score, k=min(n_keep, m.n_tok), dim=-1, largest=False)
                        new_m = torch.zeros_like(m_cur)
                        new_m.scatter_(1, idx_low, True)
                        new_m = new_m & m_cur
                    else:
                        new_m = torch.zeros_like(m_cur)
                    masked[m.name][:, 0] = new_m
                    cur[m.name][:, 0] = torch.where(new_m, torch.full_like(samp, m.mask_id), cur[m.name][:, 0])
                else:
                    masked[m.name].zero_()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            m_main.extend_history_cache(cache_main, cur, f_act)
            if cache_bad is not None:
                m_bad.extend_history_cache(cache_bad, cur, f_act)

        for m in cfg.modalities:
            out_codes[m.name].append(cur[m.name].cpu())

    return {m.name: torch.cat(out_codes[m.name], dim=1)[0] for m in cfg.modalities}


def run_pitch4_autoguidance(device: torch.device) -> dict[str, Any]:
    t0 = time.time()
    print("\n=== PITCH #4 PART A: Modality-Selective Autoguidance (500 ms Open-Loop, 7 Shots) ===", flush=True)
    comp = json.loads(COMPARE_JSON.read_text())
    eval_shots = [int(s) for s in comp["eval_shots"]]
    print(f"  Eval shots ({len(eval_shots)}): {eval_shots} (hero={comp.get('hero_shot')})", flush=True)

    m_main, _ = expg.load_transfer_checkpoint(FACTFSQ_CKPT, device=device)
    m_main.eval()
    m_bad, _ = expg.load_transfer_checkpoint(PERM_FACTFSQ_CKPT, device=device)
    m_bad.eval()

    # Load adapted Mirnov OMV + Camera decoders from cache_d3d_adapted manifest
    bundle = v4_eval_rollout.load_v4_model_and_codecs(
        FACTFSQ_CKPT,
        cache_dir=CACHE_ADAPTED,
        device=device,
        model_override=m_main,
        load_tokeye=False,
        load_camera=True,
    )
    mir_entry = bundle.spectro_codecs["mirnov_omv"]
    mir_codec = mir_entry[0] if isinstance(mir_entry, tuple) else mir_entry

    entries = [torch.load(CACHE_ADAPTED / f"{sh}.pt", map_location="cpu", weights_only=False) for sh in eval_shots]

    rows = []
    for w in (0.0, 0.3, 0.6, 1.0):
        mir_rmses, mir_late_rmses, mir_sharp_ratios = [], [], []
        cam_psnrs = []
        for sh, entry in zip(eval_shots, entries):
            pred = _autoguided_rollout_shot(m_main, m_bad, entry, w_guide=w, k0=20, horizon=100, decode_steps=8, device=device)
            if not pred:
                continue
            n_f = int(pred["mirnov_omv"].shape[0])
            k0 = 20

            # Mirnov OMV physical decode on predicted horizon [k0:n_f]
            if bool((entry.get("present") or {}).get("mirnov_omv", False)):
                gt_c = torch.as_tensor(entry["codes"]["mirnov_omv"][k0:n_f], dtype=torch.long, device=device).clamp(0, 999)
                pr_c = pred["mirnov_omv"][k0:n_f].to(device).clamp(0, 999)
                with torch.no_grad():
                    gt_spec = mir_codec.decode(mir_codec.quantizer.fsq.indices_to_codes(gt_c)).float().cpu().numpy()
                    pr_spec = mir_codec.decode(mir_codec.quantizer.fsq.indices_to_codes(pr_c)).float().cpu().numpy()
                rmse = float(np.sqrt(np.mean((pr_spec - gt_spec) ** 2)))
                mir_rmses.append(rmse)
                if pr_spec.shape[0] > 18:  # +90 ms onward
                    late_rmse = float(np.sqrt(np.mean((pr_spec[18:] - gt_spec[18:]) ** 2)))
                    mir_late_rmses.append(late_rmse)
                # 2D gradient sharpness ratio
                g_gt = float(np.mean(np.abs(np.diff(gt_spec, axis=-2))) + np.mean(np.abs(np.diff(gt_spec, axis=-1))))
                g_pr = float(np.mean(np.abs(np.diff(pr_spec, axis=-2))) + np.mean(np.abs(np.diff(pr_spec, axis=-1))))
                mir_sharp_ratios.append(g_pr / max(g_gt, 1e-8))

            # Camera RGB PSNR (if codec loaded and present)
            if bundle.camera_codec is not None and bool((entry.get("present") or {}).get("camera_rgb", False)):
                gt_cc = torch.as_tensor(entry["codes"]["camera_rgb"][k0:n_f], dtype=torch.long, device=device)
                pr_cc = pred["camera_rgb"][k0:n_f].to(device)
                valid_f = (gt_cc < 1000).all(dim=-1) & (pr_cc < 1000).all(dim=-1)
                if bool(valid_f.any()):
                    with torch.no_grad():
                        cc = bundle.camera_codec
                        gt_img = cc.decode(cc.quantizer.fsq.indices_to_codes(gt_cc[valid_f])).float()
                        pr_img = cc.decode(cc.quantizer.fsq.indices_to_codes(pr_cc[valid_f])).float()
                    mse = float((pr_img - gt_img).pow(2).mean().clamp(min=1e-8).item())
                    # Standardized z-space PSNR proxy (range ~6.0)
                    cam_psnrs.append(10.0 * math.log10(36.0 / mse))

        row = {
            "w_guide": w,
            "mirnov_rmse": round(float(np.mean(mir_rmses)), 4) if mir_rmses else None,
            "mirnov_late90ms_rmse": round(float(np.mean(mir_late_rmses)), 4) if mir_late_rmses else None,
            "mirnov_sharpness_ratio": round(float(np.mean(mir_sharp_ratios)), 4) if mir_sharp_ratios else None,
            "camera_z_psnr_db": round(float(np.mean(cam_psnrs)), 3) if cam_psnrs else None,
        }
        print(f"  [Autoguidance w={w:.1f}] {json.dumps(row)}", flush=True)
        rows.append(row)

    del m_main, m_bad, bundle
    torch.cuda.empty_cache()

    base = rows[0]
    best_late = min(r["mirnov_late90ms_rmse"] for r in rows if r["mirnov_late90ms_rmse"] is not None)
    return {
        "elapsed_s": round(time.time() - t0, 1),
        "bad_ckpt": str(PERM_FACTFSQ_CKPT),
        "guided_mods": sorted(GUIDED_MODS),
        "sweep": rows,
        "best_late90ms_rmse_gain_pct": round(100.0 * (base["mirnov_late90ms_rmse"] - best_late) / max(base["mirnov_late90ms_rmse"], 1e-8), 2),
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only_pitch4", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = OUT_DIR / "results.json"
    out = json.loads(out_path.read_text()) if out_path.is_file() else {}
    if not args.only_pitch4:
        out["pitch5_wise_and_soup"] = run_pitch5_wise_and_soup(device)
        out_path.write_text(json.dumps(out, indent=2))
    out["pitch4_autoguidance"] = run_pitch4_autoguidance(device)
    out_path.write_text(json.dumps(out, indent=2))
    print("\n=== ROUND 3 ZERO-TRAINING PROBES COMPLETE ===")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
