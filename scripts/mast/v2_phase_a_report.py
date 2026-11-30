"""Validate all Phase-A codecs, generate visual review plots & report, and lock gate PENDING_HUMAN_REVIEW."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tokamak_foundation_model.ignite import data as ignite_data
from tokamak_foundation_model.ignite import eval_dynamics as ignite_eval
from tokamak_foundation_model.ignite.mast import transform
from tokamak_foundation_model.ignite.mast.v2 import (
    camera_align,
    fastts_data,
    mirnov_data,
    phase_a_codecs,
    spectral_metrics,
    timebase,
)


def _find_first(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.is_file():
            return p
    return None


def _require_inputs(codecs_dir: Path) -> dict[str, Any]:
    missing: list[str] = []
    found: dict[str, Any] = {}

    for mod in ("mirnov_omv", "mirnov_cc"):
        p = _find_first([codecs_dir / mod / "best.pt", codecs_dir / mod / "codec_final.pt"])
        if p is None:
            missing.append(f"{codecs_dir / mod}/best.pt")
        else:
            found[mod] = p

    for mod in ("dalpha", "sxr_upper", "sxr_lower"):
        pa = _find_first(
            [
                codecs_dir / mod / "arm_a" / "best.pt",
                codecs_dir / mod / "arm_a" / "codec_final.pt",
                codecs_dir / "fastts_gate" / mod / "arm_a" / "best.pt",
            ]
        )
        pb = _find_first(
            [
                codecs_dir / mod / "arm_b" / "best.pt",
                codecs_dir / mod / "arm_b" / "codec_final.pt",
                codecs_dir / "fastts_gate" / mod / "arm_b" / "best.pt",
            ]
        )
        if pa is None:
            missing.append(f"{codecs_dir / mod / 'arm_a'}/best.pt")
        if pb is None:
            missing.append(f"{codecs_dir / mod / 'arm_b'}/best.pt")
        if pa is not None and pb is not None:
            found[mod] = {"arm_a": pa, "arm_b": pb}

    if missing:
        raise FileNotFoundError(
            "Missing required Phase-A codec checkpoint(s): " + ", ".join(missing)
        )
    return found


def _plot_mirnov_recon(
    out_paths: list[Path],
    modality: str,
    samples: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rows = max(1, len(samples))
    fig, axs = plt.subplots(n_rows, 2, figsize=(11.0, 3.2 * n_rows), squeeze=False)
    for row_idx, s in enumerate(samples):
        t_lp = s["truth_lp"][:155]
        r_lp = s["recon_lp"][:155]
        fin = np.isfinite(t_lp)
        lo, hi = np.percentile(t_lp[fin], [2.0, 99.5]) if fin.any() else (-4.0, 2.0)
        ext = [0.0, 25.0, 0.0, 151.0]
        for col_idx, (title, arr, mask) in enumerate(
            [
                (f"Truth shot {s['shot']} ch{s['ch']}", t_lp, s.get("truth_mask")),
                (
                    f"Recon (sampled discrete codes, F1={s['f1']:.3f}, peak={s['other_peak_db']:.1f} dB)",
                    r_lp,
                    s.get("recon_mask"),
                ),
            ]
        ):
            ax = axs[row_idx, col_idx]
            ax.imshow(
                arr,
                aspect="auto",
                origin="lower",
                extent=ext,
                cmap="magma",
                vmin=lo,
                vmax=hi,
            )
            if mask is not None and mask.any():
                ax.contour(
                    np.linspace(0.0, 25.0, mask.shape[1]),
                    np.linspace(0.0, 500.0 / 512.0 * 255.0, mask.shape[0]),
                    mask.astype(float),
                    levels=[0.5],
                    colors="c",
                    linewidths=0.7,
                )
            ax.set_ylim(0, 151)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Time in 25 ms frame (ms)", fontsize=8)
            if col_idx == 0:
                ax.set_ylabel("Frequency (kHz)", fontsize=8)

    fig.suptitle(
        f"{modality} Phase-A v4 SpectroCodec | ncode={summary.get('n_distinct_codes')}/1000 | "
        f"env_corr={summary.get('envelope_corr', 0.0):.3f} | "
        f"spec_nrmse={summary.get('spec_nrmse', 0.0):.3f} | "
        f"DiagFD={summary.get('diag_fd', 0.0):.2f} (LB={summary.get('diag_fd_lower_bound', 0.0):.2f}) | "
        f"TokEye F1={summary.get('tokeye_f1', 0.0):.3f}",
        fontsize=10,
    )
    fig.tight_layout()
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=130)
    plt.close(fig)


def _select_representative_fastts_channel(win_cxw: np.ndarray, modality: str = "") -> int:
    """Pick a representative high-SNR core channel (ch01..06 for sxr_upper, ch00..05 for sxr_lower)."""
    n_ch = int(win_cxw.shape[0])
    stds = win_cxw.std(axis=-1)
    if n_ch <= 4:
        return int(np.argmax(stds))

    if modality == "sxr_upper":
        core_pool = [c for c in (1, 2, 3, 4, 5, 6) if c < n_ch]
    elif modality == "sxr_lower":
        core_pool = [c for c in (0, 1, 2, 3, 4, 5) if c < n_ch]
    else:
        core_pool = list(range(n_ch))

    for pool in (core_pool, list(range(n_ch))):
        best_ch = -1
        best_score = -1.0
        for ch in pool:
            row = win_cxw[ch]
            s = float(stds[ch])
            if not np.isfinite(s) or s <= 0.05:
                continue
            x0, x1 = row[:-1], row[1:]
            s0, s1 = float(x0.std()), float(x1.std())
            ac1 = float(np.corrcoef(x0, x1)[0, 1]) if (s0 > 1e-8 and s1 > 1e-8) else 0.0
            if np.isfinite(ac1) and ac1 > 0.30:
                score = s * ac1
                if score > best_score:
                    best_score = score
                    best_ch = ch
        if best_ch >= 0:
            return best_ch
    if core_pool:
        return int(core_pool[int(np.argmax(stds[core_pool]))])
    return int(np.argmax(stds))


def _select_clean_mode_rich_mirnov_windows(
    val_shots: list[int],
    modality: str,
    cfg: Any,
    tokeye_model: Any,
    tokeye_scores_dir: Path,
    zarr_root: Path,
    cache_v1_dir: Path,
    *,
    norm_stats: Any = None,
    device: torch.device,
    max_cand_shots: int = 180,
    target_windows: int = 40,
) -> list[dict[str, Any]]:
    """Select held-out val 25 ms windows ranked by non-pickup TokEye coherent mode area.

    Explicitly excludes stationary horizontal pickup rows (via ``probes.parquet``
    ``pickup_frac`` prefilter on ``cls == 'ok'`` probes and per-window
    ``specquality.pickup_rows == 0``) and black/padded edge frames (requiring
    ``fm > 0.5`` across the 25 ms window).
    """
    if tokeye_model is None:
        return []
    import pandas as pd
    from tokamak_foundation_model.ignite.mast.port import specquality
    from tokamak_foundation_model.ignite.mast.v2 import tokeye25

    pr_pq = tokeye_scores_dir / "probes.parquet"
    sig_pq = tokeye_scores_dir / "signals.parquet"
    fr_pq = tokeye_scores_dir / "frames.parquet"
    if not (pr_pq.is_file() and sig_pq.is_file()):
        return []

    s_short = "omv" if modality == "mirnov_omv" else "cc"
    val_set = {int(s) for s in val_shots}
    sig_df = pd.read_parquet(sig_pq)
    pr_df = pd.read_parquet(pr_pq)
    sig_df = sig_df.assign(shot_int=sig_df["shot"].astype(int))
    pr_df = pr_df.assign(shot_int=pr_df["shot"].astype(int))

    sub_sig = sig_df[(sig_df["sig"] == s_short) & (sig_df["shot_int"].isin(val_set)) & (sig_df["keep"] == True)]
    sub_pr = pr_df[(pr_df["sig"] == s_short) & (pr_df["shot_int"].isin(val_set))]
    assert len(sub_sig) > 0, f"No kept val shots found in {sig_pq} for {s_short}"

    # Optional per-5ms-frame mode score lookup from frames.parquet (cast shot to int!)
    shot_best_5ms_frames: dict[int, list[int]] = {}
    if fr_pq.is_file():
        fr_df = pd.read_parquet(fr_pq)
        fr_sub = fr_df[
            (fr_df["sig"] == s_short)
            & (fr_df["shot"].astype(int).isin(val_set))
            & (fr_df["mode"] > 0.05)
        ].copy()
        if len(fr_sub):
            fr_sub["shot_int"] = fr_sub["shot"].astype(int)
            fr_sub = fr_sub.sort_values("mode", ascending=False)
            for sh_i, grp in fr_sub.groupby("shot_int", sort=False):
                shot_best_5ms_frames[int(sh_i)] = [int(x) for x in grp["frame"].head(20).tolist()]

    ok_map: dict[int, list[bool]] = {}
    pk_map: dict[int, float] = {}
    for row in sub_pr.itertuples(index=False):
        sh = int(row.shot_int)
        is_ok = str(row.cls) == "ok"
        ok_map.setdefault(sh, [True, True, True])[int(row.probe)] = is_ok
        if is_ok:
            pf_raw = row.pickup_frac
            if pf_raw is not None and math.isfinite(float(pf_raw)):
                pk_map[sh] = max(pk_map.get(sh, 0.0), float(pf_raw))

    pf_thresh = 0.08 if modality == "mirnov_cc" else 0.10
    cands: list[tuple[int, float, float]] = []
    for row in sub_sig.itertuples(index=False):
        sh = int(row.shot_int)
        mf = float(row.mode_frac) if row.mode_frac is not None and math.isfinite(float(row.mode_frac)) else 0.0
        pf = pk_map.get(sh, float("nan"))
        if math.isfinite(pf) and pf < pf_thresh and mf > 0.15:
            cands.append((sh, mf, pf))
    # Strongly prefer zero/low-pickup shots first, then highest mode_frac
    cands.sort(key=lambda r: (0 if r[2] < 0.03 else 1, -r[1], r[0]))

    if modality == "mirnov_cc":
        # Interleave <20000 1-probe and >=20000 3-probe mode-rich shots so clean_wins covers both campaigns
        c_early = [c for c in cands if c[0] < mirnov_data.MIRNOV_CC_CAMPAIGN_SHOT_LT]
        c_late = [c for c in cands if c[0] >= mirnov_data.MIRNOV_CC_CAMPAIGN_SHOT_LT]
        ordered_cands: list[tuple[int, float, float]] = []
        for idx_c in range(max(len(c_early), len(c_late))):
            if idx_c < len(c_late):
                ordered_cands.append(c_late[idx_c])
            if idx_c < len(c_early):
                ordered_cands.append(c_early[idx_c])
        cands = ordered_cands

    stats_path = cache_v1_dir / "stats.npz"
    ip_stats = (
        transform.load_stats(stats_path)[timebase.PLASMA_IP_SIGNAL]
        if stats_path.is_file()
        else None
    )

    fill_ok = modality == "mirnov_cc"
    clean_wins: list[dict[str, Any]] = []
    for sid, _mf, _pf in cands[:max_cand_shots]:
        if len(clean_wins) >= target_windows:
            break
        loaded = mirnov_data.load_raw_mirnov_zarr(sid, modality, zarr_root=zarr_root)
        if loaded is None:
            continue
        raw, t_mir = loaded
        p_ok = ok_map.get(sid, [True, True, True])
        n_ok = sum(int(bool(b)) for b in p_ok)
        pr_r = phase_a_codecs._shot_plasma_range(sid, cache_v1_dir, ip_stats)
        w_t0, n_live = pr_r if pr_r is not None else mirnov_data._plasma_window_for_shot(sid, t_mir, None)
        if n_live < 2:
            continue
        # Candidate 25ms frame indices: prioritize frames.parquet mode-active frames (5ms -> 25ms)
        cand_25_set: list[int] = []
        t0_rel_base = float(w_t0) - float(t_mir[0])
        for f5 in shot_best_5ms_frames.get(sid, []):
            f25 = int(round((f5 * 0.005 - t0_rel_base) / 0.025))
            if 0 <= f25 < n_live and f25 not in cand_25_set:
                cand_25_set.append(f25)
        for f25 in range(0, n_live, max(1, n_live // 6)):
            if f25 not in cand_25_set:
                cand_25_set.append(f25)
        shot_wins = 0
        for f in cand_25_set[:8]:
            seg, nm = mirnov_data.slice_mirnov_frame(raw, t_mir, w_t0 + f * 0.025)
            seg_f, _, true_nm = mirnov_data.prepare_mirnov_raw_frame(
                seg,
                nm,
                p_ok,
                shot_id=sid,
                modality=modality,
                norm_stats=norm_stats,
                fill_unhealthy_with_ok=fill_ok,
            )
            sp, fm = mirnov_data.mirnov_stft_25ms(seg_f, true_nm, cfg)
            for c_i in range(3):
                if not p_ok[c_i]:
                    if not fill_ok:
                        sp[c_i] = 0.0
                    fm[c_i] = 0.0
            ok_chs = [c_i for c_i in range(3) if p_ok[c_i] and bool((fm[c_i] > 0.5).all())]
            if not ok_chs or not bool(torch.isfinite(sp).all()):
                continue
            ch = ok_chs[0]
            t_lp = phase_a_codecs.destandardize_mirnov_to_log10(sp[None].numpy(), cfg)[0, ch]
            tp_1ms = tokeye25._prepend_dummy_dc(
                tokeye25.pool_4x_hop128(np.power(10.0, np.clip(t_lp, -30.0, 30.0)))
            )
            vt = specquality.valid_columns(tp_1ms)
            if int(vt.sum()) < 20:
                continue
            lt = (
                specquality.segment(
                    tokeye_model,
                    specquality.tokeye_input(tp_1ms, vt),
                    str(device),
                )[0]
                >= specquality.LIT
            )
            pk_rows = specquality.pickup_rows(lt, vt, np.ones(lt.shape[1], dtype=bool))
            if int(pk_rows.sum()) > 0:
                continue
            coh_area = float(lt[~pk_rows][:, vt].mean())
            if coh_area < 0.005:
                continue
            clean_wins.append(
                {
                    "shot": int(sid),
                    "frame": int(f),
                    "ch": int(ch),
                    "n_ok": int(n_ok),
                    "coh_area": coh_area,
                    "sp": sp,
                    "fm": fm,
                }
            )
            shot_wins += 1
            if modality == "mirnov_cc" and shot_wins >= 2:
                break
    clean_wins.sort(key=lambda w: -w["coh_area"])
    assert len(clean_wins) >= 4, (
        f"_select_clean_mode_rich_mirnov_windows({modality}): expected >=4 clean non-pickup "
        f"val windows, found {len(clean_wins)}"
    )
    return clean_wins


def _spectro_2d_sharpness_and_spread(
    recon: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute finite 2D FFT high-frequency energy ratio and amplitude spread ratios."""
    r = np.asarray(recon, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    n, c, f, t_len = r.shape
    ky = np.fft.fftfreq(f)[:, None]
    kx = np.fft.fftfreq(t_len)[None, :]
    hf_mask = (ky * ky + kx * kx) > (0.125 ** 2)

    hf_r_vals: list[float] = []
    hf_t_vals: list[float] = []
    valid_r_vals: list[np.ndarray] = []
    valid_t_vals: list[np.ndarray] = []

    for i in range(n):
        for ch in range(c):
            if mask is not None and float(mask[i, ch].mean()) < 0.5:
                continue
            ti = t[i, ch]
            ri = r[i, ch]
            if not (np.isfinite(ti).all() and np.isfinite(ri).all()):
                continue
            if float(ti.std()) <= 1e-8:
                continue
            ti_c = ti - ti.mean()
            ri_c = ri - ri.mean()
            p_t = np.abs(np.fft.fft2(ti_c)) ** 2
            p_r = np.abs(np.fft.fft2(ri_c)) ** 2
            hf_t_vals.append(float(p_t[hf_mask].sum()))
            hf_r_vals.append(float(p_r[hf_mask].sum()))
            valid_t_vals.append(ti.ravel())
            valid_r_vals.append(ri.ravel())

    if hf_t_vals and sum(hf_t_vals) > 1e-12:
        sharpness_2d_ratio = float(sum(hf_r_vals) / sum(hf_t_vals))
    else:
        sharpness_2d_ratio = 1.0

    if valid_t_vals:
        t_all = np.concatenate(valid_t_vals)
        r_all = np.concatenate(valid_r_vals)
        t_std = float(np.std(t_all))
        r_std = float(np.std(r_all))
        t_iqr = float(np.percentile(t_all, 75) - np.percentile(t_all, 25))
        r_iqr = float(np.percentile(r_all, 75) - np.percentile(r_all, 25))
        amp_std_ratio = float(r_std / t_std) if t_std > 1e-12 else 1.0
        amp_iqr_ratio = float(r_iqr / t_iqr) if t_iqr > 1e-12 else 1.0
    else:
        amp_std_ratio = 1.0
        amp_iqr_ratio = 1.0

    return {
        "sharpness_2d_ratio": sharpness_2d_ratio,
        "amplitude_spread_ratio": amp_std_ratio,
        "amplitude_iqr_ratio": amp_iqr_ratio,
    }


def _plot_fastts_ab(
    out_paths: list[Path],
    modality: str,
    truth_50k: np.ndarray,
    pred_a_50k: np.ndarray,
    pred_b_50k: np.ndarray,
    shot_ids: list[int],
    comp: dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_win = min(4, truth_50k.shape[0])
    fig, axs = plt.subplots(n_win, 1, figsize=(11.0, 2.7 * n_win), squeeze=False)
    t_ms = np.linspace(0.0, 25.0, truth_50k.shape[-1])
    for i in range(n_win):
        ax = axs[i, 0]
        ch = _select_representative_fastts_channel(truth_50k[i], modality=modality)
        ax.plot(t_ms, truth_50k[i, ch], color="black", lw=1.1, label="Truth (50 kHz)")
        ax.plot(t_ms, pred_b_50k[i, ch], color="tab:blue", lw=0.95, alpha=0.85, label="Arm B (raw+SSIM+GAN)")
        ax.plot(t_ms, pred_a_50k[i, ch], color="tab:orange", lw=1.2, ls="--", alpha=0.9, label="Arm A (env+gain_shape)")
        ch_role = "core" if truth_50k.shape[1] > 4 else "ch"
        sid_lbl = f"val win {i} ch={ch}" if i >= len(shot_ids) else f"shot {shot_ids[i]} ch={ch} ({ch_role})"
        ax.set_title(sid_lbl, fontsize=9)
        ax.set_ylabel("Std amp", fontsize=8)
        if i == 0:
            ax.legend(loc="upper right", fontsize=8, ncol=3)
    axs[-1, 0].set_xlabel("Time in 25 ms frame (ms)", fontsize=8)

    ma = comp["arm_a"]
    mb = comp["arm_b"]
    codes_a = ma.get("val_n_distinct_codes", ma["n_distinct_codes"])
    codes_b = mb.get("val_n_distinct_codes", mb["n_distinct_codes"])
    fig.suptitle(
        f"{modality} A/B Gate | Winner: Arm {comp['winner']} | "
        f"Arm A (tok={ma['n_tok']}, codes={codes_a}, tf1={ma['impulse_metrics'].get('burst_timing_f1', 0.0):.3f}, "
        f"ssim_c={ma['impulse_metrics'].get('fastts_ssim_contrast', 0.0):.3f}) | "
        f"Arm B (tok={mb['n_tok']}, codes={codes_b}, tf1={mb['impulse_metrics'].get('burst_timing_f1', 0.0):.3f}, "
        f"ssim_c={mb['impulse_metrics'].get('fastts_ssim_contrast', 0.0):.3f})",
        fontsize=9.5,
    )
    fig.tight_layout()
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=130)
    plt.close(fig)


def _evaluate_and_plot_camera(
    val_shots: list[int],
    plots_dirs: list[Path],
    device: torch.device,
) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    codec, cam_cfg = camera_align.load_camera_codec(
        camera_align.CAMERA_CODEC_CKPT_DEFAULT, device=device
    )
    cam_fit = camera_align.load_camera_fit(camera_align.CAMERA_FIT_DIR_DEFAULT)

    cov_by_conv: dict[str, dict[str, Any]] = {}
    sample_panels: list[tuple[int, np.ndarray, np.ndarray]] = []
    cam_shots_checked: list[int] = []

    cand_shots = [s for s in val_shots if (camera_align.CAMERA_FRAMES_DIR_DEFAULT / f"{s}.npz").is_file()]
    for conv in ("centre", str(cam_fit.time_convention)):
        n_ok_shots = 0
        n_frames_tot = 0
        n_frames_aligned = 0
        psnrs: list[float] = []
        for s in cand_shots[:24]:
            npz_path = camera_align.CAMERA_FRAMES_DIR_DEFAULT / f"{s}.npz"
            with np.load(npz_path, allow_pickle=False) as fr:
                times = np.asarray(fr["time"], dtype=np.float64)
                exp_s = float(np.asarray(fr["exposure_s"], dtype=np.float64).reshape(()))
                u_arr = np.asarray(fr["u"], dtype=np.float32)
                m_arr = np.asarray(fr["m"], dtype=np.float32)
                s_arr = np.asarray(fr["s"], dtype=np.float32)
            if times.size < 4:
                continue
            t0 = float(times[0])
            n_f = max(1, min(24, int((float(times[-1]) - t0) / timebase.DT_FRAME_S)))
            mapping = camera_align.align_exposures_25ms(
                times, exp_s, t0, n_f, convention=conv
            )
            aligned = mapping >= 0
            n_frames_tot += n_f
            n_frames_aligned += int(aligned.sum())
            if aligned.any():
                n_ok_shots += 1
                if s not in cam_shots_checked:
                    cam_shots_checked.append(s)
            codes, _, present = camera_align.encode_camera_25ms(
                codec, cam_fit, npz_path, window_t0=t0, n_frames=n_f, convention=conv
            )
            if present and aligned.any():
                valid_f = np.flatnonzero(aligned)
                pick_f = int(valid_f[len(valid_f) // 2])
                exp_i = int(mapping[pick_f])
                z_true = (u_arr[exp_i].astype(np.float32) - float(m_arr[exp_i])) / max(
                    float(s_arr[exp_i]), float(cam_fit.s_floor)
                )
                c_f = codes[pick_f : pick_f + 1].to(device)
                with torch.no_grad():
                    z_hat_t = ignite_eval.decode_flat(codec, c_f)
                    z_true_t = torch.from_numpy(z_true)[None, None, None].to(device)
                    if z_true_t.shape[-2:] != z_hat_t.shape[-2:]:
                        z_true_t = torch.nn.functional.interpolate(
                            z_true_t.squeeze(2),
                            size=z_hat_t.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        ).unsqueeze(2)
                    z_true_std = codec.standardize_input(z_true_t)[0, 0, 0].cpu().numpy()
                    z_hat = z_hat_t[0, 0, 0].cpu().numpy()
                mse = float(np.mean((z_hat - z_true_std) ** 2))
                rng = float(z_true_std.max() - z_true_std.min())
                if mse > 1e-12 and rng > 1e-6:
                    psnrs.append(float(20.0 * math.log10(rng / math.sqrt(mse))))
                if conv == "centre" and len(sample_panels) < 4:
                    sample_panels.append((s, z_true_std, z_hat))

        cov_by_conv[conv] = {
            "n_shots_checked": min(len(cand_shots), 24),
            "n_shots_aligned": n_ok_shots,
            "aligned_frame_frac": float(n_frames_aligned / max(1, n_frames_tot)),
            "mean_psnr_db": float(np.mean(psnrs)) if psnrs else None,
        }

    if sample_panels:
        fig, axs = plt.subplots(len(sample_panels), 2, figsize=(7.5, 2.5 * len(sample_panels)), squeeze=False)
        for r, (sid, zt, zh) in enumerate(sample_panels):
            lo, hi = np.percentile(zt, [1.0, 99.0])
            axs[r, 0].imshow(zt, cmap="gray", vmin=lo, vmax=hi)
            axs[r, 0].set_title(f"Shot {sid} Truth (25ms aligned)", fontsize=8.5)
            axs[r, 1].imshow(zh, cmap="gray", vmin=lo, vmax=hi)
            axs[r, 1].set_title(f"Shot {sid} VideoCodec Recon", fontsize=8.5)
            for c_i in (0, 1):
                axs[r, c_i].axis("off")
        fig.suptitle("camera_rgb 25 ms Alignment & VideoCodec Roundtrip", fontsize=10)
        fig.tight_layout()
        for pd_dir in plots_dirs:
            pd_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(pd_dir / "camera_rgb_25ms_align.png", dpi=120)
        plt.close(fig)

    return {
        "ckpt": str(camera_align.CAMERA_CODEC_CKPT_DEFAULT),
        "n_tok": int(cam_cfg.n_tok),
        "codebook_size": int(cam_cfg.codebook_size),
        "camera_fit_time_convention": str(cam_fit.time_convention),
        "conventions": cov_by_conv,
        "shots_checked": cam_shots_checked,
    }


def _evaluate_and_plot_thomson(
    codecs_dir: Path,
    cache_v1_dir: Path,
    val_shots: list[int],
    plots_dirs: list[Path],
) -> dict[str, Any]:
    """Evaluate fixed Thomson Te/Ne codecs on held-out val shots (including 20384) and plot recons."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tokamak_foundation_model.ignite.mast import cache as mast_cache
    from tokamak_foundation_model.ignite.mast.v2 import fixed_codecs

    fc_dir = codecs_dir / "fixed_codecs"
    if not (fc_dir / "fixed_codecs.npz").is_file():
        return {"available": False}

    bundle = fixed_codecs.FixedCodecBundle.load(fc_dir)
    all_stats = transform.load_stats(cache_v1_dir / "stats.npz")
    ip_stats = all_stats[timebase.PLASMA_IP_SIGNAL]
    specs = fixed_codecs._signal_specs_map()

    val_set = set(int(s) for s in val_shots)
    # Explicitly include held-out val shot 20384 plus evenly spread val shots
    ordered_candidates = ([20384] if 20384 in val_set else []) + [
        s for s in sorted(val_set)[:: max(1, len(val_set) // 180)] if s != 20384
    ]
    read_names = [
        fixed_codecs.THOMSON_TE_SIGNAL,
        fixed_codecs.THOMSON_NE_SIGNAL,
        timebase.PLASMA_IP_SIGNAL,
    ]

    vis_data: dict[str, list[dict[str, Any]]] = {"thomson_te": [], "thomson_ne": []}
    shot_nrmses: dict[str, list[float]] = {"thomson_te": [], "thomson_ne": []}
    shot_recon_mins: dict[str, list[float]] = {"thomson_te": [], "thomson_ne": []}
    shot_recon_maxs: dict[str, list[float]] = {"thomson_te": [], "thomson_ne": []}
    shots_checked: list[int] = []
    shot_20384_summary: dict[str, Any] = {}

    for shot in ordered_candidates:
        h5_path = cache_v1_dir / "shots" / f"{shot}.h5"
        if not h5_path.is_file():
            continue
        sd = mast_cache.read_shot(h5_path, read_names)
        grid, _ = timebase.plasma_frame_range_25ms(sd, ip_stats)
        if grid is None:
            continue
        w_t0 = float(grid["window_t0"])
        n_live = int(grid["n_live_frames"])
        codes, _ = bundle.encode_frame(sd, w_t0, n_live, padded_frames=n_live)
        fi_map: dict[str, np.ndarray] = {}
        ts_ms_map: dict[str, np.ndarray] = {}
        truth_map: dict[str, np.ndarray] = {}
        for g, sn in (
            ("thomson_te", fixed_codecs.THOMSON_TE_SIGNAL),
            ("thomson_ne", fixed_codecs.THOMSON_NE_SIGNAL),
        ):
            cs = sd.get(sn)
            if cs is None or cs.values.shape[-1] == 0:
                continue
            fi = timebase.sample_frame_index(cs.values.shape[-1], cs.t0, cs.dt, w_t0)
            in_win = (fi >= 0) & (fi < n_live)
            if not in_win.any():
                continue
            fi_map[sn] = fi[in_win]
            ts_ms_map[sn] = (
                timebase.sample_times(cs.values.shape[-1], cs.t0, cs.dt)[in_win] - w_t0
            ) * 1000.0
            truth_map[sn] = transform.to_physical(cs.values[..., in_win], all_stats[sn])
        if not fi_map:
            continue

        dec = bundle.decode_to_signals(
            {g: codes[g] for g in ("thomson_te", "thomson_ne") if g in codes},
            sample_frames_by_signal=fi_map,
            n_frames=n_live,
        )
        shots_checked.append(int(shot))
        for g, sn in (
            ("thomson_te", fixed_codecs.THOMSON_TE_SIGNAL),
            ("thomson_ne", fixed_codecs.THOMSON_NE_SIGNAL),
        ):
            if sn not in truth_map or sn not in dec:
                continue
            tr = truth_map[sn]
            pr = dec[sn]
            ok = np.isfinite(tr) & np.isfinite(pr)
            if not ok.any():
                continue
            tm_sd = float(specs[sn].std) if float(specs[sn].std) > 0 else 1.0
            nrmse = float(np.sqrt(np.mean((pr[ok] - tr[ok]) ** 2)) / tm_sd)
            shot_nrmses[g].append(nrmse)
            shot_recon_mins[g].append(float(np.nanmin(pr)))
            shot_recon_maxs[g].append(float(np.nanmax(pr)))
            if shot == 20384:
                shot_20384_summary[g] = {
                    "nrmse_tokamark_std": nrmse,
                    "truth_min": float(np.nanmin(tr)),
                    "truth_max": float(np.nanmax(tr)),
                    "recon_min": float(np.nanmin(pr)),
                    "recon_max": float(np.nanmax(pr)),
                    "ridge": float(bundle.codecs[g].blocks[0].ridge),
                }
            if len(vis_data[g]) < 4:
                vis_data[g].append(
                    {
                        "shot": int(shot),
                        "t_ms": ts_ms_map[sn],
                        "truth": tr,
                        "recon": pr,
                        "nrmse": nrmse,
                    }
                )

    for g, unit_lbl, fname in (
        ("thomson_te", "Te (eV)", "thomson_te_recon.png"),
        ("thomson_ne", "ne (m^-3)", "thomson_ne_recon.png"),
    ):
        panels = vis_data[g]
        if not panels:
            continue
        fig, axs = plt.subplots(len(panels), 2, figsize=(11.0, 3.0 * len(panels)), squeeze=False)
        for r, p in enumerate(panels):
            tr = p["truth"]
            pr = p["recon"]
            fin = np.isfinite(tr)
            lo, hi = np.percentile(tr[fin], [1.0, 99.0]) if fin.any() else (0.0, 1.0)
            t0_ms = float(p["t_ms"][0]) if len(p["t_ms"]) else 0.0
            t1_ms = float(p["t_ms"][-1]) if len(p["t_ms"]) else 25.0
            ext = [t0_ms, t1_ms, 0.0, float(tr.shape[0] - 1)]
            cmap_t = plt.get_cmap("viridis").copy()
            cmap_t.set_bad(color="0.85")
            for c_i, (lbl, arr) in enumerate(
                [
                    (f"Truth shot {p['shot']} ({unit_lbl}, gray=NaN)", tr),
                    (
                        f"Recon shot {p['shot']} (NRMSE={p['nrmse']:.3f}, range=[{np.nanmin(pr):.2g}, {np.nanmax(pr):.2g}])",
                        pr,
                    ),
                ]
            ):
                ax = axs[r, c_i]
                ax.imshow(
                    arr,
                    aspect="auto",
                    origin="lower",
                    extent=ext,
                    cmap=cmap_t,
                    vmin=lo,
                    vmax=hi,
                )
                ax.set_title(lbl, fontsize=9)
                ax.set_xlabel("Time relative to window_t0 (ms)", fontsize=8)
                if c_i == 0:
                    ax.set_ylabel("Radial channel", fontsize=8)
        med_nr = float(np.median(shot_nrmses[g])) if shot_nrmses[g] else float("nan")
        fig.suptitle(
            f"{g} Grouped PCA+DCT Fixed Codec (ridge={bundle.codecs[g].blocks[0].ridge:.3f}) | "
            f"val median NRMSE={med_nr:.3f} across {len(shot_nrmses[g])} shots",
            fontsize=10,
        )
        fig.tight_layout()
        for pd_dir in plots_dirs:
            pd_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(pd_dir / fname, dpi=125)
        plt.close(fig)

    return {
        "available": True,
        "shots_checked": shots_checked,
        "shot_20384": shot_20384_summary,
        "thomson_te": {
            "ridge": float(bundle.codecs["thomson_te"].blocks[0].ridge),
            "median_shot_nrmse": float(np.median(shot_nrmses["thomson_te"])) if shot_nrmses["thomson_te"] else None,
            "mean_shot_nrmse": float(np.mean(shot_nrmses["thomson_te"])) if shot_nrmses["thomson_te"] else None,
            "recon_min": float(np.min(shot_recon_mins["thomson_te"])) if shot_recon_mins["thomson_te"] else None,
            "recon_max": float(np.max(shot_recon_maxs["thomson_te"])) if shot_recon_maxs["thomson_te"] else None,
            "n_shots": len(shot_nrmses["thomson_te"]),
        },
        "thomson_ne": {
            "ridge": float(bundle.codecs["thomson_ne"].blocks[0].ridge),
            "median_shot_nrmse": float(np.median(shot_nrmses["thomson_ne"])) if shot_nrmses["thomson_ne"] else None,
            "mean_shot_nrmse": float(np.mean(shot_nrmses["thomson_ne"])) if shot_nrmses["thomson_ne"] else None,
            "recon_min": float(np.min(shot_recon_mins["thomson_ne"])) if shot_recon_mins["thomson_ne"] else None,
            "recon_max": float(np.max(shot_recon_maxs["thomson_ne"])) if shot_recon_maxs["thomson_ne"] else None,
            "n_shots": len(shot_nrmses["thomson_ne"]),
        },
    }


def _extract_spotlight_fastts_windows(
    shot_ids: list[int],
    modality: str,
    cache_v1_dir: Path,
    val_set: set[int],
) -> list[tuple[int, torch.Tensor]]:
    """Extract highest-activity 25 ms window per spotlight held-out val shot (ELM / core MHD)."""
    from scipy.ndimage import uniform_filter1d

    stats_path = cache_v1_dir / "stats.npz"
    if not stats_path.is_file():
        return []
    ip_stats = transform.load_stats(stats_path)[timebase.PLASMA_IP_SIGNAL]
    healthy_mask = fastts_data.fastts_healthy_channel_mask(modality)
    core_ch = list(fastts_data.FASTTS_CORE_CHANNELS[modality])
    out: list[tuple[int, torch.Tensor]] = []
    for sid in shot_ids:
        if int(sid) not in val_set:
            continue
        loaded = fastts_data.load_fastts_shot(sid, modality, cache_v1_root=cache_v1_dir, physical=False)
        if loaded is None:
            continue
        vals, sig_t0, sig_dt = loaded
        pr = phase_a_codecs._shot_plasma_range(int(sid), cache_v1_dir, ip_stats)
        if pr is None:
            continue
        w_t0, n_live = pr
        if n_live < 1:
            continue
        frames, vmask = fastts_data.extract_fastts_frames(
            vals,
            sig_t0,
            sig_dt,
            w_t0,
            n_live,
            samples_per_frame=fastts_data.FASTTS_SAMPLES_PER_FRAME,
        )
        frames = fastts_data.apply_fastts_channel_mask(frames, modality)
        best_f = -1
        best_sc = -1.0
        for f in range(n_live):
            if not bool(vmask[f, healthy_mask].all()):
                continue
            if modality == "dalpha":
                sc = float(
                    (
                        np.percentile(frames[f, healthy_mask], 99.5, axis=-1)
                        - np.median(frames[f, healthy_mask], axis=-1)
                    ).max()
                )
            else:
                x_core = frames[f, core_ch]
                detrend = x_core - uniform_filter1d(x_core, size=200, axis=-1, mode="nearest")
                bp = uniform_filter1d(detrend, size=10, axis=-1, mode="nearest")
                sc = float(bp.std(axis=-1).mean())
            if math.isfinite(sc) and sc > best_sc:
                best_sc = sc
                best_f = f
        if best_f >= 0:
            out.append((int(sid), torch.from_numpy(frames[best_f].astype(np.float32))))
    return out


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--codecs_dir",
        "--codecs-dir",
        dest="codecs_dir",
        type=Path,
        default=phase_a_codecs.DEFAULT_V2_ROOT / "codecs",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=phase_a_codecs.DEFAULT_V2_ROOT,
    )
    ap.add_argument("--cache-v1", type=Path, default=timebase.CACHE_V1_DEFAULT)
    ap.add_argument("--zarr-root", type=Path, default=mirnov_data.DEFAULT_ZARR_ROOT)
    ap.add_argument(
        "--tokeye-scores",
        type=Path,
        default=phase_a_codecs.DEFAULT_TOKEYE_SCORES_DIR,
    )
    ap.add_argument(
        "--tokeye-ckpt",
        type=Path,
        default=phase_a_codecs.DEFAULT_TOKEYE_CKPT,
    )
    ap.add_argument("--n-val-shots", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    args = ap.parse_args(argv)
    torch.set_num_threads(4)

    # 1. Fail non-zero immediately if any required checkpoint or Arm A/B is missing
    try:
        ckpts = _require_inputs(args.codecs_dir)
    except FileNotFoundError as exc:
        print(f"[v2_phase_a_report] ERROR: {exc}", file=sys.stderr)
        return 2

    dev = torch.device(args.device)
    splits = timebase.load_splits(args.cache_v1)
    train_shots = list(splits["train"])
    val_shots = list(splits["val"])
    test_set = set(splits["test"])
    assert set(val_shots).isdisjoint(test_set)

    audit_all = phase_a_codecs.load_tokeye_audit(args.tokeye_scores)
    norm_stats_path = args.codecs_dir / "mirnov_norm_stats.npz"
    norm_all = (
        mirnov_data.load_mirnov_norm_stats(norm_stats_path)
        if norm_stats_path.is_file()
        else {}
    )
    tokeye_model = None

    plots_root = args.out / "plots"
    plots_phase_a = plots_root / "phase_a"
    plots_dirs = [plots_root, plots_phase_a]
    eval_dir = args.out / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    shots_used: set[int] = set()
    report_codecs: dict[str, Any] = {}

    # 2. Evaluate Mirnov OMV & CC + generate spectrogram reconstruction plots
    for idx, mod in enumerate(("mirnov_omv", "mirnov_cc")):
        codec, cfg, _ = phase_a_codecs.load_spectro_checkpoint(ckpts[mod], device=dev)
        audit = audit_all.get(mod, {})
        mod_norm = norm_all.get(mod)
        eval_pairs, frame_seq, m_val_shots, m_pair_shots = phase_a_codecs.build_mirnov_eval_data(
            val_shots,
            mod,
            cfg,
            tokeye_audit=audit,
            norm_stats=mod_norm,
            zarr_root=args.zarr_root,
            cache_v1_dir=args.cache_v1,
            eval_batches=8,
            eval_batch_size=8,
            eval_frames=6,
            seed=args.seed + 900 + idx,
            return_pair_shots=True,
        )
        assert set(m_val_shots).isdisjoint(test_set)
        shots_used.update(m_val_shots)

        # Representative shuffled active train & val pools for stabilized DiagFD & lower bound (never test!)
        train_ref, train_ref_masks, tr_ref_shots = phase_a_codecs.extract_mirnov_window_pool(
            train_shots,
            mod,
            cfg,
            tokeye_audit=audit,
            norm_stats=mod_norm,
            eval_true_probe_mask=True,
            zarr_root=args.zarr_root,
            cache_v1_dir=args.cache_v1,
            windows_per_shot=4,
            max_shots=4000,
            max_windows=6000,
            workers=32,
            seed=args.seed + 50 + idx,
            stft_device=dev,
        )
        val_ref, val_ref_masks, va_ref_shots = phase_a_codecs.extract_mirnov_window_pool(
            val_shots,
            mod,
            cfg,
            tokeye_audit=audit,
            norm_stats=mod_norm,
            eval_true_probe_mask=True,
            zarr_root=args.zarr_root,
            cache_v1_dir=args.cache_v1,
            windows_per_shot=6,
            max_shots=0,
            max_windows=6000,
            workers=32,
            seed=args.seed + 60 + idx,
            stft_device=dev,
        )
        assert set(tr_ref_shots).isdisjoint(test_set)
        assert set(va_ref_shots).isdisjoint(test_set)
        if tokeye_model is None and args.tokeye_ckpt.is_file():
            from labeler.events.unet import load_unet

            tokeye_model = load_unet(str(args.tokeye_ckpt), device=str(dev)).eval()

        summary = phase_a_codecs.evaluate_mirnov_codec_25ms(
            codec,
            cfg,
            eval_pairs,
            frame_seq,
            train_ref.numpy(),
            train_masks_ref=train_ref_masks.numpy(),
            modality=mod,
            tokeye_model=tokeye_model,
            device=dev,
        )
        # Recompute DiagFD on representative strided val_ref subset vs full train_ref & val_ref pools
        n_recon = min(int(val_ref.shape[0]), 1024 if dev.type == "cpu" else int(val_ref.shape[0]))
        if n_recon < int(val_ref.shape[0]):
            sub_idx = np.round(np.linspace(0, int(val_ref.shape[0]) - 1, n_recon)).astype(int)
        else:
            sub_idx = np.arange(int(val_ref.shape[0]), dtype=int)
        val_sub = val_ref[sub_idx]
        val_sub_masks = val_ref_masks[sub_idx]
        with torch.no_grad():
            val_ref_recons = []
            for lo in range(0, val_sub.shape[0], 32):
                val_ref_recons.append(codec(val_sub[lo : lo + 32].to(dev))["recon"].cpu())
            val_ref_recon_np = torch.cat(val_ref_recons, dim=0).numpy()
        tr_np = train_ref.numpy()
        tr_m_np = train_ref_masks.numpy()
        va_np = val_ref.numpy()
        va_m_np = val_ref_masks.numpy()
        va_sub_np = val_sub.numpy()
        va_sub_m_np = val_sub_masks.numpy()
        fd_model = float(
            spectral_metrics.diag_log_fas_fd(
                va_sub_np, val_ref_recon_np, mask_obs=va_sub_m_np, mask_syn=va_sub_m_np
            )
        )
        fd_bound = float(
            spectral_metrics.diag_log_fas_fd(
                tr_np, va_np, mask_obs=tr_m_np, mask_syn=va_m_np
            )
        )
        lb_folds = [
            float(
                spectral_metrics.diag_log_fas_fd(
                    tr_np[k::4], va_np[k::4], mask_obs=tr_m_np[k::4], mask_syn=va_m_np[k::4]
                )
            )
            for k in range(4)
        ]
        rep_fd = {
            "diag_fd": fd_model,
            "diag_log_fas_fd": fd_model,
            "diag_fd_lower_bound": fd_bound,
            "diag_fd_lower_bound_std": float(np.std(lb_folds)),
            "diag_fd_over_bound": (
                float(fd_model / fd_bound)
                if math.isfinite(fd_model) and math.isfinite(fd_bound) and fd_bound > 1e-12
                else float("nan")
            ),
            "diag_fd_train_vs_recon": float(
                spectral_metrics.diag_log_fas_fd(
                    tr_np, val_ref_recon_np, mask_obs=tr_m_np, mask_syn=va_sub_m_np
                )
            ),
        }
        sharp_spread = _spectro_2d_sharpness_and_spread(
            val_ref_recon_np, va_sub_np, va_sub_m_np
        )
        summary.update(rep_fd)
        summary.update(sharp_spread)
        summary["diag_fd_n_train_windows"] = int(train_ref.shape[0])
        summary["diag_fd_n_val_windows"] = int(val_ref.shape[0])
        summary["diag_fd_n_recon_windows"] = int(val_sub.shape[0])
        summary["val_shots_used"] = sorted(set(m_val_shots) | set(va_ref_shots))
        shots_used.update(va_ref_shots)
        report_codecs[mod] = summary

        # Refresh codecs/<mod>/gate.json DiagFD/sharpness fields without modifying best.pt weights
        gate_json_path = args.codecs_dir / mod / "gate.json"
        if gate_json_path.is_file():
            try:
                gate_doc = json.loads(gate_json_path.read_text())
                if isinstance(gate_doc, dict):
                    gate_doc.update(rep_fd)
                    gate_doc.update(sharp_spread)
                    gate_doc["diag_fd_n_train_windows"] = int(train_ref.shape[0])
                    gate_doc["diag_fd_n_val_windows"] = int(val_ref.shape[0])
                    gate_doc["diag_fd_n_recon_windows"] = int(val_sub.shape[0])
                    gate_json_path.write_text(
                        json.dumps(spectral_metrics.sanitize_json(gate_doc), indent=2, sort_keys=True) + "\n"
                    )
            except Exception:
                pass

        # Evaluate & plot genuinely mode-rich, non-pickup val windows using sampled discrete codes
        from tokamak_foundation_model.ignite.mast.port import specquality
        from tokamak_foundation_model.ignite.mast.v2 import tokeye25

        clean_wins = _select_clean_mode_rich_mirnov_windows(
            val_shots,
            mod,
            cfg,
            tokeye_model,
            args.tokeye_scores,
            args.zarr_root,
            args.cache_v1,
            norm_stats=mod_norm,
            device=dev,
        )
        if clean_wins:
            assert all(w["shot"] not in test_set for w in clean_wins)
            shots_used.update(int(w["shot"]) for w in clean_wins)
            c_sp = torch.stack([w["sp"] for w in clean_wins], dim=0)
            c_fm = torch.stack([w["fm"] for w in clean_wins], dim=0)
            with torch.no_grad():
                c_recs = []
                for lo in range(0, c_sp.shape[0], 32):
                    cq, _ = codec.quantize(codec.encode(c_sp[lo : lo + 32].to(dev)))
                    c_recs.append(codec.decode(cq).cpu())
                c_recon_np = torch.cat(c_recs, dim=0).numpy()
            c_truth_np = c_sp.numpy()
            c_fm_np = c_fm.numpy()
            c_t_lp = phase_a_codecs.destandardize_mirnov_to_log10(c_truth_np, cfg)
            c_r_lp = phase_a_codecs.destandardize_mirnov_to_log10(c_recon_np, cfg)
            c_f1s: list[float] = []
            c_c2ds: list[float] = []
            c_nrmses: list[float] = []
            for wi, w_meta in enumerate(clean_wins):
                ch_w = int(w_meta["ch"])
                ag_w = tokeye25.mode_agreement_25ms(
                    tokeye_model, c_t_lp[wi, ch_w], c_r_lp[wi, ch_w],
                    is_log10=True, has_dc=False, device=str(dev),
                )
                if math.isfinite(float(ag_w.get("f1", float("nan")))):
                    c_f1s.append(float(ag_w["f1"]))
                t_flat = c_truth_np[wi, ch_w].ravel()
                r_flat = c_recon_np[wi, ch_w].ravel()
                t_sd = float(np.std(t_flat))
                r_sd = float(np.std(r_flat))
                if t_sd > 1e-8:
                    c_nrmses.append(float(np.sqrt(np.mean((r_flat - t_flat) ** 2)) / t_sd))
                    if r_sd > 1e-8:
                        c_c2ds.append(float(np.corrcoef(t_flat, r_flat)[0, 1]))
            c_ss = _spectro_2d_sharpness_and_spread(c_recon_np, c_truth_np, c_fm_np)
            summary["clean_mode_eval"] = {
                "n_windows": len(clean_wins),
                "n_shots": len({int(w["shot"]) for w in clean_wins}),
                "shots": sorted({int(w["shot"]) for w in clean_wins}),
                "tokeye_f1": float(np.mean(c_f1s)) if c_f1s else None,
                "corr2d": float(np.mean(c_c2ds)) if c_c2ds else None,
                "spec_nrmse": float(np.mean(c_nrmses)) if c_nrmses else None,
                **c_ss,
            }
            # Pick top 4 distinct shots with highest non-pickup coherent mode area for visual plots.
            # For mirnov_cc, explicitly show both 3-probe (n_ok==3) AND early 1-probe (<20000) shots.
            seen_plot_shots: set[int] = set()
            picked_indices: list[int] = []
            if mod == "mirnov_cc":
                for wi, w_meta in enumerate(clean_wins):
                    sh_w = int(w_meta["shot"])
                    if sh_w in seen_plot_shots or int(w_meta.get("n_ok", 3)) != 3:
                        continue
                    seen_plot_shots.add(sh_w)
                    picked_indices.append(wi)
                    if len(picked_indices) >= 2:
                        break
                for wi, w_meta in enumerate(clean_wins):
                    sh_w = int(w_meta["shot"])
                    if (
                        sh_w in seen_plot_shots
                        or sh_w >= mirnov_data.MIRNOV_CC_CAMPAIGN_SHOT_LT
                        or int(w_meta.get("n_ok", 3)) != 1
                    ):
                        continue
                    seen_plot_shots.add(sh_w)
                    picked_indices.append(wi)
                    if len(picked_indices) >= 4:
                        break
            for wi, w_meta in enumerate(clean_wins):
                if len(picked_indices) >= 4:
                    break
                sh_w = int(w_meta["shot"])
                if sh_w in seen_plot_shots:
                    continue
                seen_plot_shots.add(sh_w)
                picked_indices.append(wi)
            vis_samples = []
            for wi in picked_indices:
                w_meta = clean_wins[wi]
                ch = int(w_meta["ch"])
                t_ch = c_t_lp[wi, ch]
                r_ch = c_r_lp[wi, ch]
                agree = tokeye25.mode_agreement_25ms(
                    tokeye_model, t_ch, r_ch, is_log10=True, has_dc=False, device=str(dev)
                )
                f1_v = float(agree["f1"]) if math.isfinite(float(agree.get("f1", float("nan")))) else 0.0
                pk_db = float(agree["other_peak_db"]) if math.isfinite(float(agree.get("other_peak_db", float("nan")))) else 0.0
                tp_1ms = tokeye25._prepend_dummy_dc(
                    tokeye25.pool_4x_hop128(np.power(10.0, np.clip(t_ch, -30.0, 30.0)))
                )
                rp_1ms = tokeye25._prepend_dummy_dc(
                    tokeye25.pool_4x_hop128(np.power(10.0, np.clip(r_ch, -30.0, 30.0)))
                )
                t_mask = (
                    specquality.segment(
                        tokeye_model,
                        specquality.tokeye_input(tp_1ms, specquality.valid_columns(tp_1ms)),
                        str(dev),
                    )[0]
                    >= specquality.LIT
                )
                r_mask = (
                    specquality.segment(
                        tokeye_model,
                        specquality.tokeye_input(rp_1ms, specquality.valid_columns(rp_1ms)),
                        str(dev),
                    )[0]
                    >= specquality.LIT
                )
                vis_samples.append(
                    {
                        "shot": int(w_meta["shot"]),
                        "ch": ch,
                        "truth_lp": t_ch,
                        "recon_lp": r_ch,
                        "truth_mask": t_mask,
                        "recon_mask": r_mask,
                        "f1": f1_v,
                        "other_peak_db": pk_db,
                    }
                )
        else:
            vis_samples = []
            sp_a, _, fm_a = eval_pairs[0]
            with torch.no_grad():
                codes_q, _ = codec.quantize(codec.encode(sp_a.to(dev)))
                recon_discrete = codec.decode(codes_q).cpu().numpy()
            truth_lp = phase_a_codecs.destandardize_mirnov_to_log10(sp_a.cpu().numpy(), cfg)
            recon_lp = phase_a_codecs.destandardize_mirnov_to_log10(recon_discrete, cfg)
            fm_np = fm_a.cpu().numpy()

            for b_i in range(min(4, truth_lp.shape[0])):
                ok_chs = np.flatnonzero(fm_np[b_i].mean(axis=-1) > 0.5)
                ch = int(ok_chs[0]) if ok_chs.size else 0
                t_ch = truth_lp[b_i, ch]
                r_ch = recon_lp[b_i, ch]
                t_mask = r_mask = None
                f1_v = float(summary.get("tokeye_f1") or 0.0)
                pk_db = float(summary.get("other_peak_db") or 0.0)
                if tokeye_model is not None:
                    agree = tokeye25.mode_agreement_25ms(
                        tokeye_model, t_ch, r_ch, is_log10=True, has_dc=False, device=str(dev)
                    )
                    if math.isfinite(float(agree.get("f1", float("nan")))):
                        f1_v = float(agree["f1"])
                    if math.isfinite(float(agree.get("other_peak_db", float("nan")))):
                        pk_db = float(agree["other_peak_db"])
                    tp_1ms = tokeye25._prepend_dummy_dc(
                        tokeye25.pool_4x_hop128(np.power(10.0, np.clip(t_ch, -30.0, 30.0)))
                    )
                    rp_1ms = tokeye25._prepend_dummy_dc(
                        tokeye25.pool_4x_hop128(np.power(10.0, np.clip(r_ch, -30.0, 30.0)))
                    )
                    t_mask = (
                        specquality.segment(
                            tokeye_model,
                            specquality.tokeye_input(tp_1ms, specquality.valid_columns(tp_1ms)),
                            str(dev),
                        )[0]
                        >= specquality.LIT
                    )
                    r_mask = (
                        specquality.segment(
                            tokeye_model,
                            specquality.tokeye_input(rp_1ms, specquality.valid_columns(rp_1ms)),
                            str(dev),
                        )[0]
                        >= specquality.LIT
                    )
                sid_lbl = m_pair_shots[0][b_i]
                vis_samples.append(
                    {
                        "shot": sid_lbl,
                        "ch": ch,
                        "truth_lp": t_ch,
                        "recon_lp": r_ch,
                        "truth_mask": t_mask,
                        "recon_mask": r_mask,
                        "f1": f1_v,
                        "other_peak_db": pk_db,
                    }
                )

        _plot_mirnov_recon(
            [d / f"{mod}_recon.png" for d in plots_dirs],
            mod,
            vis_samples,
            summary,
        )

    # 3. Evaluate FastTS Arm A vs Arm B + generate comparison plots
    fastts_gate: dict[str, Any] = {}
    for idx, mod in enumerate(("dalpha", "sxr_upper", "sxr_lower")):
        codec_a, cfg_a, _ = phase_a_codecs.load_fastts_checkpoint(ckpts[mod]["arm_a"], device=dev)
        codec_b, cfg_b, _ = phase_a_codecs.load_fastts_checkpoint(ckpts[mod]["arm_b"], device=dev)
        raw_pairs, raw_seq, f_val_shots, f_pair_shots = phase_a_codecs.build_fastts_eval_data(
            val_shots,
            mod,
            cache_v1_dir=args.cache_v1,
            eval_batches=12,
            eval_batch_size=8,
            eval_frames=6,
            seed=args.seed + 777 + idx * 10,
            return_pair_shots=True,
        )
        assert set(f_val_shots).isdisjoint(test_set)
        shots_used.update(f_val_shots)

        comp = phase_a_codecs.evaluate_fastts_ab_comparison(
            codec_a,
            cfg_a,
            codec_b,
            cfg_b,
            raw_pairs,
            raw_seq,
            modality=mod,
            cache_v1_dir=args.cache_v1,
            physical_units=True,
            val_shots=val_shots,
            device=dev,
        )
        winner = comp["winner"]
        mod_dir = args.codecs_dir / mod
        winner_src = ckpts[mod]["arm_a"] if winner == "A" else ckpts[mod]["arm_b"]
        for alias in ("best.pt", "codec_best.pt", "codec_final.pt"):
            if (mod_dir / alias).resolve() != winner_src.resolve():
                shutil.copy2(winner_src, mod_dir / alias)
        comp["winner_ckpt"] = str((mod_dir / "best.pt").resolve())
        comp["shots_used"] = f_val_shots
        fastts_gate[mod] = comp

        # Plot truth vs Arm A vs Arm B on spotlight val shots (ELM 12422/12781, SXR MHD 12597/12765)
        # plus top healthy-channel active eval windows
        healthy_idx = fastts_data.fastts_healthy_channel_indices(mod)
        spotlight_ids = [12422, 12781] if mod == "dalpha" else [12597, 12765]
        spotlight_wins = _extract_spotlight_fastts_windows(
            spotlight_ids, mod, args.cache_v1, set(val_shots)
        )
        raw_cat = torch.cat([a for a, _ in raw_pairs[:2]], dim=0)
        vis_pair_shots = [sid for batch_sids in f_pair_shots[:2] for sid in batch_sids]
        act_order = np.argsort(
            [-float(w[healthy_idx].std()) for w in raw_cat.numpy()]
        )
        vis_tensors: list[torch.Tensor] = [w for _, w in spotlight_wins]
        vis_shot_ids: list[int] = [sid for sid, _ in spotlight_wins]
        for k in act_order:
            if len(vis_tensors) >= 4:
                break
            sid_k = int(vis_pair_shots[int(k)])
            if sid_k in vis_shot_ids:
                continue
            vis_tensors.append(raw_cat[int(k)])
            vis_shot_ids.append(sid_k)
        for k in act_order:
            if len(vis_tensors) >= 4:
                break
            vis_tensors.append(raw_cat[int(k)])
            vis_shot_ids.append(int(vis_pair_shots[int(k)]))
        shots_used.update(vis_shot_ids)
        raw_vis = fastts_data.apply_fastts_channel_mask(torch.stack(vis_tensors, dim=0), mod)
        assert isinstance(raw_vis, torch.Tensor)
        with torch.no_grad():
            env_vis_a = codec_a(ignite_data.elm_envelope(raw_vis, cfg_a).to(dev))["recon"].cpu().numpy()
            pred_b_vis = fastts_data.apply_fastts_channel_mask(
                codec_b(ignite_data.fastts_raw_window(raw_vis, cfg_b).to(dev))["recon"].cpu().numpy(),
                mod,
            )
        truth_vis = raw_vis.numpy()
        pred_a_vis = fastts_data.apply_fastts_channel_mask(
            phase_a_codecs.render_envelope_to_50khz(
                env_vis_a, cfg_a, baseline_level=np.median(truth_vis, axis=-1)
            ),
            mod,
        )
        _plot_fastts_ab(
            [d / f"{mod}_ab_compare.png" for d in plots_dirs],
            mod,
            truth_vis,
            pred_a_vis,
            pred_b_vis,
            vis_shot_ids,
            comp,
        )

    # Save updated fastts_ab_gate.json
    fastts_gate_doc = spectral_metrics.sanitize_json(
        {**fastts_gate, "shots_used": sorted(shots_used)}
    )
    (eval_dir / "fastts_ab_gate.json").write_text(
        json.dumps(fastts_gate_doc, indent=2, sort_keys=True) + "\n"
    )
    (args.codecs_dir / "phase_a_gate_winner.json").write_text(
        json.dumps(fastts_gate_doc, indent=2, sort_keys=True) + "\n"
    )

    # 4. Verify camera_rgb 25 ms alignment on val shots
    cam_report = _evaluate_and_plot_camera(val_shots, plots_dirs, dev)
    shots_used.update(cam_report.get("shots_checked", []))

    # 5. Evaluate & plot fixed Thomson Te/Ne reconstructions (including shot 20384)
    thomson_report = _evaluate_and_plot_thomson(args.codecs_dir, args.cache_v1, val_shots, plots_dirs)
    shots_used.update(thomson_report.get("shots_checked", []))

    assert shots_used.isdisjoint(test_set), "Test split leak detected!"

    report = spectral_metrics.sanitize_json(
        {
            "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "shots_used": sorted(shots_used),
            "val_shots": sorted(shots_used),
            "codecs": report_codecs,
            "fastts_gate": fastts_gate,
            "mirnov_omv": report_codecs["mirnov_omv"],
            "mirnov_cc": report_codecs["mirnov_cc"],
            "dalpha": fastts_gate["dalpha"],
            "sxr_upper": fastts_gate["sxr_upper"],
            "sxr_lower": fastts_gate["sxr_lower"],
            "camera_rgb": cam_report,
            "thomson": thomson_report,
        }
    )

    report_json_path = eval_dir / "phase_a_report.json"
    report_json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.codecs_dir / "phase_a_gate_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    # Write Markdown summary
    md_lines = [
        "# IGNITE on MAST v2 (25 ms) — Phase-A Codec & Visual Review Report",
        "",
        f"- **Generated (UTC):** {report['created_utc']}",
        f"- **Held-out val shots used:** {len(report['shots_used'])} (0 test shots)",
        "",
        "## Mirnov `SpectroCodec` (Section 5.1 Shipped DIII-D v4 Config)",
        "",
        "| Modality | Codes Used | Stability | Env Corr | Spec NRMSE | DiagFD (LB / Tr-Recon) | 2D Sharpness / Spread | TokEye F1 | Peak Contrast dB (Truth / Recon) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mod in ("mirnov_omv", "mirnov_cc"):
        m = report[mod]
        cm = m.get("clean_mode_eval") or {}
        cm_str = (
            f" | clean_nonpickup(n={cm.get('n_windows', 0)}): F1={cm.get('tokeye_f1') or 0.0:.3f}, corr2d={cm.get('corr2d') or 0.0:.3f}"
            if cm
            else ""
        )
        md_lines.append(
            f"| `{mod}` | {m.get('n_distinct_codes')}/1000 | {m.get('stability', 0.0):.3f} | "
            f"{m.get('envelope_corr', 0.0):.3f} | {m.get('spec_nrmse', 0.0):.3f} | "
            f"{m.get('diag_fd', 0.0):.2f} ({m.get('diag_fd_lower_bound', 0.0):.2f} / {m.get('diag_fd_train_vs_recon', 0.0):.2f}) | "
            f"{m.get('sharpness_2d_ratio', 0.0):.2f} / {m.get('amplitude_spread_ratio', 0.0):.2f} | "
            f"{m.get('tokeye_f1', 0.0):.3f}{cm_str} | {m.get('truth_peak_db', 0.0):.1f} / {m.get('other_peak_db', 0.0):.1f} |"
        )
    md_lines.extend(
        [
            "",
            "## FastTS Head-to-Head Gate (Arm A `envelope+gain_shape` vs Arm B `raw+SSIM+GAN`)",
            "",
            "| Modality | Arm A (val codes, tok, timing F1, SSIM con, F4 MAE) | Arm B (val codes, tok, timing F1, SSIM con, nRMSE, level corr, F4 MAE) | Winner |",
            "|---|---|---|---|",
        ]
    )
    for mod in ("dalpha", "sxr_upper", "sxr_lower"):
        c = report[mod]
        ma = c["arm_a"]
        mb = c["arm_b"]
        ca = ma.get("val_n_distinct_codes", ma["n_distinct_codes"])
        cb = mb.get("val_n_distinct_codes", mb["n_distinct_codes"])
        md_lines.append(
            f"| `{mod}` | {ca}/1000, tok={ma['n_tok']}, "
            f"F1={ma['impulse_metrics'].get('burst_timing_f1', 0.0):.3f}, "
            f"con={ma['impulse_metrics'].get('fastts_ssim_contrast', 0.0):.3f}, "
            f"F4_err={ma['intermittency'].get('flatness_f4_log10_mae', 0.0):.3f} | "
            f"{cb}/1000, tok={mb['n_tok']}, "
            f"F1={mb['impulse_metrics'].get('burst_timing_f1', 0.0):.3f}, "
            f"con={mb['impulse_metrics'].get('fastts_ssim_contrast', 0.0):.3f}, "
            f"nRMSE={mb['decode'].get('fastts_nrmse', 0.0):.3f}, "
            f"lvl_r={mb.get('env_level_corr', 0.0):.3f}, "
            f"F4_err={mb['intermittency'].get('flatness_f4_log10_mae', 0.0):.3f} | **Arm {c['winner']}** |"
        )
    md_lines.extend(
        [
            "",
            "## `camera_rgb` 25 ms Alignment Check",
            "",
            f"- Checkpoint: `{cam_report['ckpt']}` (`n_tok={cam_report['n_tok']}`, `vocab={cam_report['codebook_size']}`, `camera_fit.time_convention={cam_report['camera_fit_time_convention']}`)",
            f"- Alignment stats: `{json.dumps(cam_report['conventions'])}`",
            "",
            "## Thomson `T_e` / `n_e` Fixed PCA+DCT Check",
            "",
            f"- `thomson` stats: `{json.dumps(thomson_report)}`",
            "",
            "## Plots",
            "",
            "- `plots/mirnov_omv_recon.png`, `plots/mirnov_cc_recon.png`",
            "- `plots/dalpha_ab_compare.png`, `plots/sxr_upper_ab_compare.png`, `plots/sxr_lower_ab_compare.png`",
            "- `plots/camera_rgb_25ms_align.png`, `plots/thomson_te_recon.png`, `plots/thomson_ne_recon.png`",
        ]
    )
    md_text = "\n".join(md_lines) + "\n"
    (eval_dir / "phase_a_report.md").write_text(md_text)
    (args.codecs_dir / "phase_a_gate_report.md").write_text(md_text)

    # 5. Write gate_status.json locking Phase B until human sign-off
    gate_status = {
        "status": "PENDING_HUMAN_REVIEW",
        "created_utc": report["created_utc"],
        "report_json": str(report_json_path),
        "report_md": str(eval_dir / "phase_a_report.md"),
        "plots_dir": str(plots_root),
    }
    (args.out / "gate_status.json").write_text(json.dumps(gate_status, indent=2, sort_keys=True) + "\n")
    print(f"[v2_phase_a_report] DONE. Gate status: PENDING_HUMAN_REVIEW -> {args.out / 'gate_status.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
