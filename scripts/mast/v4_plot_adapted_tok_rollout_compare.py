#!/usr/bin/env python3
"""Side-by-side held-out rollout comparison: Native MAST FSQ codecs vs. DIII-D->MAST adapted FSQ codecs.

Evaluates both N=100 Scale-Matched + Temporal-v1 + DPOT dynamics checkpoints on held-out val_report
shots with both Mirnov OMV and 2D Visible Camera, computes quantitative Mirnov/Camera rollout metrics,
and renders a publication-grade 180-DPI comparison PNG.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts" / "mast")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning)
    from tokamak_foundation_model.ignite import eval_dynamics as ev
    from tokamak_foundation_model.ignite.mast.v2 import camera_align
    from tokamak_foundation_model.ignite.mast.v3 import mirnov_data_v3

import v4_d3d_transfer_experiment as exp_g
import v4_eval_rollout as v4ev


def _decode_mirnov_omv_rollout(
    rec: dict[str, Any],
    bundle: v4ev.V4EvalBundle,
    *,
    seed_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``(gt_spec, pred_spec, k0)`` of shape ``(256, F*20)`` (channel-mean log-power)."""
    shot_id = int(rec["shot"])
    n_f = int(rec["n_frames"])
    k0 = int(rec["k0"])
    entry = torch.load(bundle.cache_dir / f"{shot_id}.pt", map_location="cpu", weights_only=False)
    codec, cfg, _ = bundle.spectro_codecs["mirnov_omv"]
    codec.eval()

    # Decode predicted codes & GT codes with the exact matching codec
    pred_c = rec["pred_codes_seeds"][seed_idx]["mirnov_omv"][:n_f].long().clamp(0, 999)
    gt_c = rec["gt_codes"]["mirnov_omv"][:n_f].long().clamp(0, 999)

    def _dec(codes_f: torch.Tensor) -> np.ndarray:
        arr = ev.decode_flat_chunked(codec, codes_f, bundle.device, chunk=32)  # (F, 3, 256, 20)
        # Reassemble contiguous (3, 256, F*20)
        arr = np.transpose(arr, (1, 2, 0, 3)).reshape(3, 256, n_f * 20)
        return arr

    pred_3 = _dec(pred_c)
    gt_dec_3 = _dec(gt_c)

    # Also compute exact raw ground-truth STFT for true reference
    norm_stats = mirnov_data_v3.load_mirnov_norm_stats(bundle.v3_codecs_dir)
    loaded = mirnov_data_v3.load_raw_mirnov_zarr(shot_id, "mirnov_omv", zarr_root=bundle.zarr_root)
    if loaded is not None:
        raw, t_mir = loaded
        audit_info = (bundle.tokeye_audit or {}).get("mirnov_omv", {}).get(shot_id)
        _, probe_ok = mirnov_data_v3.select_clean_probe_mask("mirnov_omv", audit_info)
        seg_all, nm_all = mirnov_data_v3.slice_mirnov_frame_5ms(raw, t_mir, float(entry["t0_s"]), n_frames=n_f)
        seg_f, _nm_f, _true_nm = mirnov_data_v3.prepare_mirnov_raw_frame(
            seg_all, nm_all, probe_ok, shot_id=shot_id, modality="mirnov_omv",
            norm_stats=norm_stats.get("mirnov_omv"), fill_unhealthy_with_ok=False,
        )
        with torch.no_grad():
            seg_t = torch.from_numpy(seg_f[None]).to(bundle.device, dtype=torch.float32)
            sp_raw = mirnov_data_v3.causal_log_power_stft_5ms(seg_t, cfg, n_frames=n_f)[0].float().cpu().numpy()
        live_ch = [c for c in range(3) if probe_ok[c] and float(np.abs(seg_f[c]).max()) > 0.0]
        if not live_ch:
            live_ch = [0, 1, 2]
        gt_2d = np.nanmean(sp_raw[live_ch], axis=0)
        pred_2d = np.nanmean(pred_3[live_ch], axis=0)
        gt_dec_2d = np.nanmean(gt_dec_3[live_ch], axis=0)
    else:
        gt_2d = np.nanmean(gt_dec_3, axis=0)
        pred_2d = np.nanmean(pred_3, axis=0)
        gt_dec_2d = gt_2d
    return gt_2d, pred_2d, gt_dec_2d, k0


def _decode_camera_rollout(
    rec: dict[str, Any],
    bundle: v4ev.V4EvalBundle,
    *,
    seed_idx: int = 0,
) -> dict[str, Any] | None:
    """Decode GT and predicted 2D camera luminance frames ``(F, 120, 160)`` in standardized z-space + log-lum u."""
    if bundle.camera_codec is None or bundle.camera_fit is None or bundle.camera_frames_dir is None:
        return None
    shot_id = int(rec["shot"])
    n_f = int(rec["n_frames"])
    k0 = int(rec["k0"])
    npz_p = bundle.camera_frames_dir / f"{shot_id}.npz"
    if not npz_p.is_file():
        return None
    entry = torch.load(bundle.cache_dir / f"{shot_id}.pt", map_location="cpu", weights_only=False)
    t0_s = float(entry["t0_s"])

    with np.load(npz_p, allow_pickle=False) as z:
        times = np.asarray(z["time"], dtype=np.float64)
        exp_s = float(np.asarray(z["exposure_s"], dtype=np.float64).reshape(()))
        u_arr = np.asarray(z["u"], dtype=np.float32)
        m_arr = np.asarray(z["m"], dtype=np.float32)
        s_arr = np.asarray(z["s"], dtype=np.float32)

    mapping = camera_align.align_exposures_25ms(
        times, exp_s, t0_s, n_f,
        dt_frame=0.005,
        convention=str(bundle.camera_fit.time_convention),
        min_overlap_s=0.001,
    )
    valid = mapping >= 0
    if not bool(valid[k0:].any()):
        return None

    # Build GT standardized frames (F, 120, 160)
    gt_u = np.zeros((n_f, 120, 160), dtype=np.float32)
    gt_z = np.zeros((n_f, 120, 160), dtype=np.float32)
    m_f = np.zeros(n_f, dtype=np.float32)
    s_f = np.ones(n_f, dtype=np.float32)
    for fi in np.flatnonzero(valid):
        ei = int(mapping[fi])
        u_img = torch.from_numpy(u_arr[ei])[None, None]
        if u_img.shape[-2:] != (120, 160):
            u_img = torch.nn.functional.interpolate(u_img, size=(120, 160), mode="bilinear", align_corners=False)
        u_np = u_img[0, 0].numpy()
        mv = float(m_arr[ei])
        sv = max(float(s_arr[ei]), float(bundle.camera_fit.s_floor))
        gt_u[fi] = u_np
        gt_z[fi] = (u_np - mv) / sv
        m_f[fi] = mv
        s_f[fi] = sv

    # Decode predicted camera_rgb codes & camera_rgb_stats
    pred_c = rec["pred_codes_seeds"][seed_idx]["camera_rgb"][:n_f].long()
    gt_c = rec["gt_codes"]["camera_rgb"][:n_f].long()
    pred_valid = valid & (pred_c[:, 0].numpy() < 1000)

    def _dec_cam(codes_f: torch.Tensor) -> np.ndarray:
        c_cl = codes_f.clamp(0, 999)
        dec = ev.decode_flat_chunked(bundle.camera_codec, c_cl, bundle.device, chunk=32)  # (F, 1, 1, 120, 160)
        return dec[:, 0, 0].astype(np.float32)

    pred_z = _dec_cam(pred_c)
    gt_dec_z = _dec_cam(gt_c)

    # Decode predicted camera_rgb_stats (m, s) if fixed_bundle is available
    pred_u = pred_z * s_f[:, None, None] + m_f[:, None, None]
    if bundle.fixed_bundle is not None and "camera_rgb_stats" in rec["pred_codes_seeds"][seed_idx]:
        st_c = rec["pred_codes_seeds"][seed_idx]["camera_rgb_stats"][:n_f].numpy()
        st_w = None
        w_map = rec.get("pred_soft_seeds", [{}])[seed_idx] if rec.get("pred_soft_seeds") else {}
        if "camera_rgb_stats" in w_map:
            st_w = w_map["camera_rgb_stats"][:n_f].numpy()
        try:
            st_dec = bundle.fixed_bundle.camera_stats.decode_soft_pair(st_c, st_w) if st_w is not None else bundle.fixed_bundle.camera_stats.decode_codes(st_c)
            pm = np.where(np.isfinite(st_dec[:, 0]), st_dec[:, 0], m_f)
            ps = np.where(np.isfinite(st_dec[:, 1]), np.maximum(st_dec[:, 1], float(bundle.camera_fit.s_floor)), s_f)
            pred_u = pred_z * ps[:, None, None] + pm[:, None, None]
        except Exception:
            pass

    return {
        "valid": pred_valid,
        "gt_u": gt_u,
        "pred_u": pred_u,
        "gt_z": gt_z,
        "pred_z": pred_z,
        "gt_dec_z": gt_dec_z,
        "k0": k0,
    }


def _spec_metrics(gt_2d: np.ndarray, pred_2d: np.ndarray, k0: int) -> dict[str, float]:
    c0 = k0 * 20
    g = gt_2d[:, c0:]
    p = pred_2d[:, c0:]
    # 2D gradient sharpness ratio
    def _grad_rms(a: np.ndarray) -> float:
        gx = np.diff(a, axis=1)
        gy = np.diff(a, axis=0)
        return float(math.sqrt(0.5 * (float(np.mean(gx * gx)) + float(np.mean(gy * gy)))))
    sharp = _grad_rms(p) / max(_grad_rms(g), 1e-8)
    # Frequency-profile PSD correlation
    pg = np.mean(g, axis=1)
    pp = np.mean(p, axis=1)
    pg_c = pg - pg.mean()
    pp_c = pp - pp.mean()
    psd_corr = float((pg_c * pp_c).sum() / max(math.sqrt(float((pg_c**2).sum() * (pp_c**2).sum())), 1e-12))
    # Overall 2D corr & RMSE
    gc = g.reshape(-1) - g.mean()
    pc = p.reshape(-1) - p.mean()
    corr2d = float((gc * pc).sum() / max(math.sqrt(float((gc**2).sum() * (pc**2).sum())), 1e-12))
    rmse = float(math.sqrt(float(np.mean((p - g) ** 2))))
    # Late-horizon (>= +100 ms, i.e., 20 frames = 400 STFT cols after rollout start) drift check
    c_late = min(g.shape[1] - 1, 20 * 20)
    g_late = g[:, c_late:]
    p_late = p[:, c_late:]
    late_rmse = float(math.sqrt(float(np.mean((p_late - g_late) ** 2))))
    late_bias = float(np.mean(p_late) - np.mean(g_late))
    return {
        "sharp_ratio": sharp,
        "psd_corr": psd_corr,
        "corr2d": corr2d,
        "rmse": rmse,
        "late_rmse": late_rmse,
        "late_bias": late_bias,
    }


def _cam_metrics(cam: dict[str, Any]) -> dict[str, float]:
    k0 = int(cam["k0"])
    v = cam["valid"].copy()
    v[:k0] = False
    idx = np.flatnonzero(v)
    if idx.size == 0:
        return {"z_rmse": float("nan"), "u_psnr": float("nan"), "hf_sharp": float("nan")}
    gz = cam["gt_z"][idx]
    pz = cam["pred_z"][idx]
    gu = cam["gt_u"][idx]
    pu = cam["pred_u"][idx]
    z_rmse = float(math.sqrt(float(np.mean((pz - gz) ** 2))))
    dr = max(float(np.percentile(gu, 99.5) - np.percentile(gu, 0.5)), 1.0)
    u_mse = float(np.mean((pu - gu) ** 2))
    u_psnr = float(20.0 * math.log10(dr / max(math.sqrt(u_mse), 1e-8)))

    def _lap_rms(a: np.ndarray) -> float:
        lap = a[:, 2:, 1:-1] + a[:, :-2, 1:-1] + a[:, 1:-1, 2:] + a[:, 1:-1, :-2] - 4.0 * a[:, 1:-1, 1:-1]
        return float(math.sqrt(float(np.mean(lap * lap))))

    hf_sharp = _lap_rms(pz) / max(_lap_rms(gz), 1e-8)
    return {"z_rmse": z_rmse, "u_psnr": u_psnr, "hf_sharp": hf_sharp}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--native_ckpt",
        default="/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice_conv3k/d3d_scale_matched_temp_dpot_n100_s0_conv2k/transfer_best_gen.pt",
    )
    ap.add_argument(
        "--adapted_ckpt",
        default="/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice_conv3k/d3d_scale_matched_temp_dpot_adapted_tok_n100_s0_conv2k/transfer_best_gen.pt",
    )
    ap.add_argument(
        "--factfsq_ckpt",
        default="/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice_conv3k/d3d_scale_matched_temp_dpot_adapted_tok_factfsq_n100_s0_conv2k/transfer_best_gen.pt",
        help="Optional 3rd model (DIII-D-Adapted + FactorizedFSQ); pass empty string '' for 3-column mode.",
    )
    ap.add_argument("--native_cache", default="/models/intermediate/mast/v4_5ms/cache")
    ap.add_argument("--adapted_cache", default="/models/intermediate/mast/v4_5ms/cache_d3d_adapted")
    ap.add_argument("--hero_shot", type=int, default=28308)
    ap.add_argument("--n_eval_shots", type=int, default=8)
    ap.add_argument("--out_png", default="/models/intermediate/mast/v4_5ms/eval/adapted_tok_factfsq_4col_rollout_compare.png")
    ap.add_argument("--out_json", default="/models/intermediate/mast/v4_5ms/eval/adapted_tok_factfsq_4col_rollout_compare.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vr = json.loads(Path("/models/intermediate/mast/v4_5ms/eval/rigor_val_report_100/val_report_cohort.json").read_text())
    vr_shots = [int(s) for s in (vr["shots"] if isinstance(vr, dict) else vr)]

    # Pick hero_shot + campaign-spread shots with BOTH mirnov_omv and camera_rgb
    c_ad = Path(args.adapted_cache)
    cand_shots = []
    for s in vr_shots:
        p = c_ad / f"{s}.pt"
        if not p.is_file():
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        if d["present"].get("mirnov_omv") and d["present"].get("camera_rgb") and int(d["n_live"]) >= 100:
            cand_shots.append(s)
    eval_shots = [int(args.hero_shot)]
    step_sz = max(1, len(cand_shots) // max(1, int(args.n_eval_shots) - 1))
    for s in cand_shots[::step_sz]:
        if s not in eval_shots and len(eval_shots) < int(args.n_eval_shots):
            eval_shots.append(s)
    print(f"[compare] evaluating {len(eval_shots)} held-out val_report shots: {eval_shots}", flush=True)

    arm_specs: list[tuple[str, str, str]] = [
        ("native", args.native_ckpt, args.native_cache),
        ("adapted", args.adapted_ckpt, args.adapted_cache),
    ]
    if str(args.factfsq_ckpt).strip():
        arm_specs.append(("factfsq", str(args.factfsq_ckpt).strip(), args.adapted_cache))
    arm_tags = [t for t, _, _ in arm_specs]

    bundles = {}
    for tag, ckpt_p, cache_p in arm_specs:
        model, doc = exp_g.load_transfer_checkpoint(ckpt_p, device=device)
        bundle = v4ev.load_v4_model_and_codecs(
            Path(ckpt_p),
            cache_dir=Path(cache_p),
            device=device,
            model_override=model,
            step_override=int(doc.get("step", 0)),
            load_tokeye=False,
            load_camera=True,
        )
        bundles[tag] = (bundle, doc)
        print(
            f"  loaded {tag}: step={doc.get('step')} fsq_io={model.cfg.fsq_io_mode} "
            f"cam_refine={bundle.camera_codec.cfg.refine_depth} cache={cache_p}",
            flush=True,
        )

    metrics_by_arm: dict[str, list[dict[str, Any]]] = {tag: [] for tag in arm_tags}
    hero_data: dict[str, Any] = {}

    for sh in eval_shots:
        parts = []
        for tag in arm_tags:
            bundle, _doc = bundles[tag]
            rec = v4ev.rollout_v4_shot(
                bundle, sh, k0=20, horizon=100, n_seeds=2, seed_base=0,
                split="val", stop_on_eos=False,
            )
            gt_sp, pr_sp, gt_dec_sp, k0 = _decode_mirnov_omv_rollout(rec, bundle, seed_idx=0)
            sm = _spec_metrics(gt_sp, pr_sp, k0)
            sm_codec = _spec_metrics(gt_sp, gt_dec_sp, k0)
            cam = _decode_camera_rollout(rec, bundle, seed_idx=0)
            cm = _cam_metrics(cam) if cam is not None else {}
            metrics_by_arm[tag].append({"shot": sh, "mirnov": sm, "mirnov_codec_gt": sm_codec, "camera": cm})
            if sh == int(args.hero_shot):
                hero_data[tag] = {
                    "gt_sp": gt_sp, "pr_sp": pr_sp, "gt_dec_sp": gt_dec_sp, "k0": k0,
                    "cam": cam, "mirnov_m": sm, "camera_m": cm,
                }
            parts.append(
                f"{tag}(rmse={sm['rmse']:.2f}, late_rmse={sm['late_rmse']:.2f}, late_bias={sm['late_bias']:+.2f}, "
                f"sharp={sm['sharp_ratio']:.2f}, psd={sm['psd_corr']:+.2f}, cam_z={cm.get('z_rmse', float('nan')):.3f})"
            )
        print(f"  shot #{sh}: " + " | ".join(parts), flush=True)

    summary = {"eval_shots": eval_shots, "hero_shot": int(args.hero_shot), "per_shot": metrics_by_arm, "aggregate": {}}
    for tag in arm_tags:
        rows = metrics_by_arm[tag]
        summary["aggregate"][tag] = {
            "mirnov_sharp_ratio": float(np.nanmean([r["mirnov"]["sharp_ratio"] for r in rows])),
            "mirnov_psd_corr": float(np.nanmean([r["mirnov"]["psd_corr"] for r in rows])),
            "mirnov_rmse": float(np.nanmean([r["mirnov"]["rmse"] for r in rows])),
            "mirnov_late_rmse": float(np.nanmean([r["mirnov"]["late_rmse"] for r in rows])),
            "mirnov_late_abs_bias": float(np.nanmean([abs(r["mirnov"]["late_bias"]) for r in rows])),
            "mirnov_codec_sharp_ratio": float(np.nanmean([r["mirnov_codec_gt"]["sharp_ratio"] for r in rows])),
            "camera_z_rmse": float(np.nanmean([r["camera"].get("z_rmse", float("nan")) for r in rows])),
            "camera_u_psnr": float(np.nanmean([r["camera"].get("u_psnr", float("nan")) for r in rows])),
            "camera_hf_sharp": float(np.nanmean([r["camera"].get("hf_sharp", float("nan")) for r in rows])),
        }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[aggregate]", json.dumps(summary["aggregate"], indent=2), flush=True)

    # ---- Render crisp 180-DPI side-by-side figure on Hero Shot #28308 ----
    h_nat = hero_data["native"]
    h_adp = hero_data["adapted"]
    h_fac = hero_data.get("factfsq")
    n_cols_fig = 4 if h_fac is not None else 3

    gt_sp = h_nat["gt_sp"]
    k0 = int(h_nat["k0"])
    n_cols = gt_sp.shape[1]
    t_ms = (np.arange(n_cols) * 0.25) - (k0 * 5.0)

    vmin = float(np.nanpercentile(gt_sp, 2.0))
    vmax = float(np.nanpercentile(gt_sp, 99.0))

    fig_w = 21.5 if n_cols_fig == 4 else 16.5
    fig = plt.figure(figsize=(fig_w, 11.4), dpi=180, facecolor="white")
    gs = fig.add_gridspec(
        3, n_cols_fig, height_ratios=[1.15, 1.0, 1.0], hspace=0.40, wspace=0.16,
        left=0.05, right=0.925, top=0.885, bottom=0.055,
    )

    subtitle_tail = (
        "Native Full-MAST (9k) vs. DIII-D-Adapted Flat FSQ vs. DIII-D-Adapted FactorizedFSQ (100 shots, Raw-Only)"
        if n_cols_fig == 4
        else "Native Full-MAST Codecs (9k shots) vs. DIII-D-Adapted Codecs (100 shots, Raw-Only)"
    )
    fig.suptitle(
        f"Universal View-Family Plasma Tokenizers + Multi-Device Transfer (DIII-D -> MAST, N = 100 shots)\n"
        f"Held-Out MAST Shot #{args.hero_shot} — Open-Loop Rollout: {subtitle_tail}",
        fontsize=12.5, fontweight="bold", y=0.965,
    )

    n_ev = len(eval_shots)
    # Row 0: Blues Mirnov MHD Spectrogram
    spec_panels = [
        ("Ground Truth\n(MAST Mirnov OMV)", gt_sp),
        (
            f"Native MAST Codec (9k, 19 mod, Flat FSQ)\n"
            f"RMSE={h_nat['mirnov_m']['rmse']:.2f} | Sharp={h_nat['mirnov_m']['sharp_ratio']:.2f} | PSD={h_nat['mirnov_m']['psd_corr']:+.2f} "
            f"({n_ev}-sh: {summary['aggregate']['native']['mirnov_rmse']:.2f} / {summary['aggregate']['native']['mirnov_sharp_ratio']:.2f})",
            h_nat["pr_sp"],
        ),
        (
            f"DIII-D-Adapted (100-sh, 15 raw+4 REG, Flat FSQ)\n"
            f"RMSE={h_adp['mirnov_m']['rmse']:.2f} | Sharp={h_adp['mirnov_m']['sharp_ratio']:.2f} | PSD={h_adp['mirnov_m']['psd_corr']:+.2f} "
            f"({n_ev}-sh: {summary['aggregate']['adapted']['mirnov_rmse']:.2f} / {summary['aggregate']['adapted']['mirnov_sharp_ratio']:.2f})",
            h_adp["pr_sp"],
        ),
    ]
    if h_fac is not None:
        spec_panels.append((
            f"DIII-D-Adapted (100-sh, 15 raw+4 REG, FactorizedFSQ)\n"
            f"RMSE={h_fac['mirnov_m']['rmse']:.2f} | Sharp={h_fac['mirnov_m']['sharp_ratio']:.2f} | PSD={h_fac['mirnov_m']['psd_corr']:+.2f} "
            f"({n_ev}-sh: {summary['aggregate']['factfsq']['mirnov_rmse']:.2f} / {summary['aggregate']['factfsq']['mirnov_sharp_ratio']:.2f})",
            h_fac["pr_sp"],
        ))

    im_last = None
    for ci, (title, sp) in enumerate(spec_panels):
        ax = fig.add_subplot(gs[0, ci])
        im_last = ax.imshow(
            sp, origin="lower", aspect="auto", cmap="Blues",
            extent=[float(t_ms[0]), float(t_ms[-1]), 0.0, 250.0],
            vmin=vmin, vmax=vmax,
        )
        ax.axvline(0.0, color="#D62728", linestyle="--", linewidth=1.3, label="Rollout start (t=0)")
        ax.set_title(title, fontsize=9.0 if n_cols_fig == 4 else 9.8, fontweight="bold")
        ax.set_xlabel("Time relative to rollout start (ms)", fontsize=8.8)
        if ci == 0:
            ax.set_ylabel("Mirnov OMV Frequency (kHz)", fontsize=9.5)
    cax = fig.add_axes([0.938, 0.640, 0.011, 0.24])
    cb = fig.colorbar(im_last, cax=cax)
    cb.set_label("Standardized Log Power", fontsize=8.8)

    # Rows 1 & 2: 2D Visible Plasma Camera at 2 rollout horizons (~+50 ms, ~+300 ms)
    cam_nat = h_nat["cam"]
    cam_adp = h_adp["cam"]
    cam_fac = h_fac["cam"] if h_fac is not None else None
    if cam_nat is not None and cam_adp is not None:
        n_f = cam_nat["gt_u"].shape[0]
        target_offsets = [10, 30, 60]
        chosen_f = []
        joint_valid = cam_nat["valid"] & cam_adp["valid"]
        if cam_fac is not None:
            joint_valid = joint_valid & cam_fac["valid"]
        vidx = np.flatnonzero(joint_valid)
        for off in target_offsets:
            f_t = min(n_f - 1, k0 + off)
            if vidx.size > 0:
                best = int(vidx[np.argmin(np.abs(vidx - f_t))])
                chosen_f.append(best)
            else:
                chosen_f.append(f_t)

        gt_stack = np.stack([cam_nat["gt_u"][f] for f in chosen_f], axis=0)
        c_lo = float(np.percentile(gt_stack, 1.0))
        c_hi = float(np.percentile(gt_stack, 99.5))

        t_pair = [chosen_f[0], chosen_f[2]]
        for ri, fi in enumerate(t_pair, start=1):
            dt_ms = (fi - k0) * 5
            panels_cam = [
                (f"Ground Truth Camera (t = +{dt_ms} ms)", cam_nat["gt_u"][fi]),
                (
                    f"Native MAST (t = +{dt_ms} ms, refine=0)\n"
                    f"{n_ev}-sh: z-RMSE={summary['aggregate']['native']['camera_z_rmse']:.3f}, PSNR={summary['aggregate']['native']['camera_u_psnr']:.1f} dB, HF={summary['aggregate']['native']['camera_hf_sharp']:.2f}",
                    cam_nat["pred_u"][fi],
                ),
                (
                    f"Adapted Flat FSQ (t = +{dt_ms} ms, refine=4, no-GAN)\n"
                    f"{n_ev}-sh: z-RMSE={summary['aggregate']['adapted']['camera_z_rmse']:.3f}, PSNR={summary['aggregate']['adapted']['camera_u_psnr']:.1f} dB, HF={summary['aggregate']['adapted']['camera_hf_sharp']:.2f}",
                    cam_adp["pred_u"][fi],
                ),
            ]
            if cam_fac is not None:
                panels_cam.append((
                    f"Adapted FactorizedFSQ (t = +{dt_ms} ms, refine=4, no-GAN)\n"
                    f"{n_ev}-sh: z-RMSE={summary['aggregate']['factfsq']['camera_z_rmse']:.3f}, PSNR={summary['aggregate']['factfsq']['camera_u_psnr']:.1f} dB, HF={summary['aggregate']['factfsq']['camera_hf_sharp']:.2f}",
                    cam_fac["pred_u"][fi],
                ))
            for ci, (ctitle, img) in enumerate(panels_cam):
                ax = fig.add_subplot(gs[ri, ci])
                ax.imshow(img, cmap="inferno", vmin=c_lo, vmax=c_hi, aspect="equal")
                ax.set_title(ctitle, fontsize=8.6 if n_cols_fig == 4 else 9.2, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])
                if ci == 0:
                    ax.set_ylabel(f"2D Visible Camera\n(t = +{dt_ms} ms)", fontsize=9.5)

    out_p = Path(args.out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"[DONE] Saved comparison figure -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
