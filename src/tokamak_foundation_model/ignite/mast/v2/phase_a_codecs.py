"""Phase-A learned codecs (Mirnov v4 SpectroCodec & FastTS A/B gate) for IGNITE on MAST v2."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ... import data as ignite_data
from ... import fastts_train, gate as ignite_gate, spike, train_codec
from ...config import FastTSCodecConfig, SpectroCodecConfig
from ...codec import SpectroCodec
from ...discriminator import MultiScaleSpectroGAN
from ...fastts_codec import FastTSCodec
from ...fastts_discriminator import Env1DPatchGAN
from .. import cache, transform
from . import fastts_data, impulse_metrics, mirnov_data, spectral_metrics, timebase

DEFAULT_V2_ROOT: Path = Path("/models/intermediate/mast/v2_25ms")
DEFAULT_TOKEYE_SCORES_DIR: Path = Path(
    "/models/intermediate/mast/stage2r/tokeye/scores_v2"
)
DEFAULT_TOKEYE_CKPT: Path = Path(
    "/models/tokeye_dl/big_tf_unet/big_tf_unet_251210.pt"
)


# ---------------------------------------------------------------------------
# 1. Section 5.1 & Section 2.2 Config Builders with Strict Invariant Guards
# ---------------------------------------------------------------------------


def build_mirnov_v4_config(
    modality: str,
    norm_stats: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> SpectroCodecConfig:
    """Build Peter's shipped DIII-D v4 ``SpectroCodecConfig`` adapted to MAST 25 ms.

    Enforces Section 5.1 closed-negative invariants (never ``gain_shape=True``,
    ``consistency_weight > 0``, ``peak_weight > 0``, ``freq_grad_weight > 0``,
    ``target_time_smooth > 0``, ``input_instance_norm=True``, or
    ``discriminator != 'multiscale'``).
    """
    cfg = mirnov_data.default_mirnov_spectro_config(modality, **overrides)
    if norm_stats is not None:
        if modality in norm_stats and isinstance(norm_stats[modality], Mapping):
            st = norm_stats[modality]
        else:
            st = norm_stats
        mirnov_data.apply_mirnov_norm_stats(cfg, st)

    violations: list[str] = []
    if cfg.channels != 3 or cfg.freq_bins != 256 or cfg.time_frames != 96:
        violations.append(
            f"expected (3, 256, 96), got ({cfg.channels}, {cfg.freq_bins}, {cfg.time_frames})"
        )
    if cfg.band_pool != 0 or cfg.patch_f != 4 or cfg.patch_t != 32:
        violations.append(
            f"expected band_pool=0, patch_f=4, patch_t=32; got {cfg.band_pool}, {cfg.patch_f}, {cfg.patch_t}"
        )
    if cfg.gain_shape:
        violations.append("gain_shape must be False (closed negative)")
    if float(cfg.consistency_weight) != 0.0:
        violations.append("consistency_weight must be 0.0 (closed negative)")
    if int(cfg.target_time_smooth) != 0:
        violations.append("target_time_smooth must be 0 (closed negative)")
    if float(cfg.peak_weight) != 0.0:
        violations.append("peak_weight must be 0.0 (closed negative)")
    if float(cfg.freq_grad_weight) != 0.0:
        violations.append("freq_grad_weight must be 0.0 (closed negative)")
    if cfg.input_instance_norm:
        violations.append("input_instance_norm must be False (closed negative)")
    if cfg.discriminator != "multiscale":
        violations.append(f"discriminator must be 'multiscale', got {cfg.discriminator!r}")
    if int(cfg.refine_depth) != 6 or not bool(cfg.refine_dilated):
        violations.append("refine_depth=6 and refine_dilated=True required")
    if violations:
        raise ValueError("Mirnov v4 config invariant violation: " + "; ".join(violations))
    return cfg


def build_fastts_mode_a_config(
    modality: str,
    **overrides: Any,
) -> FastTSCodecConfig:
    """Build Arm (A) ``FastTSCodecConfig``: envelope + gain_shape + consistency + Env1DPatchGAN."""
    _, n_ch = fastts_data.FASTTS_SIGNALS[modality]
    defaults: dict[str, Any] = dict(
        adv_warmup_steps=1500,
        joint_entropy_weight=1.0,
        pixel_anchor_weight=1.0,
        adversarial_weight=0.1,
        fm_weight=0.5,
        consistency_weight=0.5,
        gain_shape=True,
        gain_tokens=2 if n_ch > 4 else 1,
        gain_scale=True,
        gain_weight=2.0,
        pool=125,
        baseline_win=100,
        env_bins=10,
        patch_e=1,
        ssim_win=impulse_metrics.SSIM_WIN_50KHZ,
    )
    defaults.update(overrides)
    cfg = fastts_data.default_fastts_config_25ms(modality, mode="envelope", **defaults)
    if cfg.target != "envelope":
        raise ValueError(f"Mode A requires target='envelope', got {cfg.target!r}")
    if not cfg.gain_shape:
        raise ValueError("Mode A requires gain_shape=True")
    if float(cfg.consistency_weight) <= 0.0:
        raise ValueError("Mode A requires consistency_weight > 0")
    if float(cfg.adversarial_weight) <= 0.0:
        raise ValueError("Mode A requires adversarial_weight > 0")
    return cfg


def build_fastts_mode_b_config(
    modality: str,
    **overrides: Any,
) -> FastTSCodecConfig:
    """Build Arm (B) ``FastTSCodecConfig``: raw + conv-stem + nrmse + 1D SSIM + Env1DPatchGAN.

    Explicitly raises ``ValueError`` if ``adversarial_weight <= 0``, ``ssim_weight <= 0``,
    or ``patch_w`` does not divide ``1250``.
    """
    _, n_ch = fastts_data.FASTTS_SIGNALS[modality]
    high_ch = n_ch > 4
    defaults: dict[str, Any] = dict(
        patch_w=25,  # 1250 // 25 = 50 tokens/frame (0.5 ms/tok)
        stem_channels=128 if high_ch else 64,
        stem_kernel=7,
        stem_layers=2,
        recon_loss="nrmse" if high_ch else "mse",
        pixel_anchor_weight=1.5 if high_ch else 3.0,
        ssim_win=impulse_metrics.SSIM_WIN_50KHZ,
        ssim_weight=3.0,
        adversarial_weight=0.15,
        fm_weight=1.0,
        entropy_weight=1.0,
        joint_entropy_weight=1.5 if high_ch else 2.0,
        adv_warmup_steps=1500,
        consistency_weight=0.0,
        gate_recon_floor=0.02,
    )
    defaults.update(overrides)
    patch_w = int(defaults.get("patch_w", 25))
    if patch_w <= 0 or fastts_data.FASTTS_SAMPLES_PER_FRAME % patch_w != 0:
        raise ValueError(
            f"Mode B requires patch_w ({patch_w}) to evenly divide "
            f"window={fastts_data.FASTTS_SAMPLES_PER_FRAME}"
        )
    if float(defaults.get("adversarial_weight", 0.0)) <= 0.0:
        raise ValueError(
            f"Mode B requires adversarial_weight > 0, got {defaults.get('adversarial_weight')}"
        )
    if float(defaults.get("ssim_weight", 0.0)) <= 0.0:
        raise ValueError(
            f"Mode B requires ssim_weight > 0, got {defaults.get('ssim_weight')}"
        )
    cfg = fastts_data.default_fastts_config_25ms(modality, mode="raw", **defaults)
    if not (5 <= cfg.n_tok <= 50):
        raise ValueError(f"Mode B token count {cfg.n_tok} outside [5, 50]")
    return cfg


# ---------------------------------------------------------------------------
# 2. TokEye Audit Lookup & Parallel 25 ms Window Extraction
# ---------------------------------------------------------------------------


def load_tokeye_audit(
    scores_dir: Path | str = DEFAULT_TOKEYE_SCORES_DIR,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Load read-only TokEye ``signals.parquet`` and ``probes.parquet`` per modality."""
    root = Path(scores_dir)
    out: dict[str, dict[int, dict[str, Any]]] = {"mirnov_omv": {}, "mirnov_cc": {}}
    sig_pq = root / "signals.parquet"
    pr_pq = root / "probes.parquet"
    if not (sig_pq.is_file() and pr_pq.is_file()):
        return out

    import pandas as pd

    sig_df = pd.read_parquet(sig_pq)
    pr_df = pd.read_parquet(pr_pq)
    sig_map = {"omv": "mirnov_omv", "cc": "mirnov_cc"}

    probe_ok_map: dict[tuple[str, int], list[bool]] = {}
    probe_pickup_map: dict[tuple[str, int], list[float]] = {}
    for row in pr_df.itertuples(index=False):
        s_short = str(row.sig)
        if s_short not in sig_map:
            continue
        shot_i = int(row.shot)
        key = (s_short, shot_i)
        arr = probe_ok_map.setdefault(key, [True, True, True])
        pf_arr = probe_pickup_map.setdefault(key, [float("nan"), float("nan"), float("nan")])
        p_idx = int(row.probe)
        if 0 <= p_idx < 3:
            arr[p_idx] = str(row.cls) == "ok"
            pf_raw = getattr(row, "pickup_frac", float("nan"))
            pf_arr[p_idx] = (
                float(pf_raw)
                if pf_raw is not None and math.isfinite(float(pf_raw))
                else float("nan")
            )

    for row in sig_df.itertuples(index=False):
        s_short = str(row.sig)
        if s_short not in sig_map:
            continue
        mod = sig_map[s_short]
        shot_i = int(row.shot)
        mf = getattr(row, "mode_frac", 0.0)
        mode_frac = float(mf) if mf is not None and math.isfinite(float(mf)) else 0.0
        p_ok = probe_ok_map.get((s_short, shot_i), [True, True, True])
        p_pfs = probe_pickup_map.get(
            (s_short, shot_i), [float("nan"), float("nan"), float("nan")]
        )
        ok_pfs = [p_pfs[i] for i in range(3) if p_ok[i] and math.isfinite(p_pfs[i])]
        max_ok_pf = max(ok_pfs) if ok_pfs else float("nan")
        out[mod][shot_i] = {
            "keep": bool(row.keep),
            "probe_ok": p_ok,
            "n_ok": int(getattr(row, "n_ok", 3)),
            "mode_frac": mode_frac,
            "probe_pickup_frac": p_pfs,
            "max_ok_probe_pickup_frac": max_ok_pf,
        }
    return out


def _shot_plasma_range(
    shot_id: int,
    cache_v1_dir: Path,
    ip_stats: transform.ChannelStats | None,
) -> tuple[float, int] | None:
    if ip_stats is None:
        return None
    h5_path = cache_v1_dir / "shots" / f"{int(shot_id)}.h5"
    if not h5_path.is_file():
        return None
    try:
        sd = cache.read_shot(h5_path, [timebase.PLASMA_IP_SIGNAL])
        grid, _ = timebase.plasma_frame_range_25ms(sd, ip_stats)
    except Exception:
        return None
    if grid is None:
        return None
    return float(grid["window_t0"]), int(grid["n_live_frames"])


def _extract_mirnov_shot_worker(
    task: tuple[Any, ...],
) -> tuple[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, list[bool]]]]:
    """Pure NumPy/Zarr/H5 worker (no torch/CUDA calls inside forked worker)."""
    (
        shot_id,
        modality,
        zarr_root_str,
        cache_v1_str,
        ip_stats,
        probe_ok,
        windows_per_shot,
        seed,
        norm_stats,
        fill_unhealthy_with_ok,
    ) = task
    loaded = mirnov_data.load_raw_mirnov_zarr(shot_id, modality, zarr_root=zarr_root_str)
    if loaded is None:
        return int(shot_id), []
    raw, t_mir = loaded
    pr = _shot_plasma_range(int(shot_id), Path(cache_v1_str), ip_stats)
    if pr is not None:
        w_t0, n_live = pr
    else:
        w_t0, n_live = mirnov_data._plasma_window_for_shot(int(shot_id), t_mir, None)

    if n_live <= 0:
        return int(shot_id), []
    rng = np.random.default_rng(int(seed) + int(shot_id) * 17)
    n_req = int(windows_per_shot)
    if n_live == n_req:
        frame_indices = list(range(n_live))
    elif n_live > n_req:
        frame_indices = sorted(
            int(f) for f in rng.choice(n_live, size=n_req, replace=False)
        )
    else:
        base = list(range(n_live))
        extra = [int(f) for f in rng.choice(n_live, size=n_req - n_live, replace=True)]
        frame_indices = sorted(base + extra)

    probe_ok_list = [bool(b) for b in probe_ok]
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[bool]]] = []
    for f in frame_indices:
        seg, nan_mask = mirnov_data.slice_mirnov_frame(raw, t_mir, w_t0 + f * 0.025)
        seg_f, nm_f, true_nm = mirnov_data.prepare_mirnov_raw_frame(
            seg,
            nan_mask,
            probe_ok_list,
            shot_id=int(shot_id),
            modality=modality,
            norm_stats=norm_stats,
            fill_unhealthy_with_ok=bool(fill_unhealthy_with_ok),
        )
        if not np.any(true_nm < 0.5):
            continue
        out.append(
            (
                seg_f.astype(np.float32),
                nm_f.astype(np.float32),
                true_nm.astype(np.float32),
                probe_ok_list,
            )
        )
    return int(shot_id), out


def extract_mirnov_window_pool(
    shots: Sequence[int],
    modality: str,
    cfg: SpectroCodecConfig,
    *,
    tokeye_audit: Mapping[int, Mapping[str, Any]] | None = None,
    norm_stats: Mapping[str, Any] | None = None,
    fill_unhealthy_with_ok: bool | None = None,
    eval_true_probe_mask: bool = False,
    zarr_root: Path | str = mirnov_data.DEFAULT_ZARR_ROOT,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    windows_per_shot: int = 6,
    max_shots: int = 0,
    max_windows: int = 40_000,
    workers: int = 32,
    seed: int = 0,
    stft_device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Parallel-extract TokEye-filtered 25 ms ``(N, 3, 256, 96)`` specs & ``(N, 3, 96)`` masks."""
    cache_dir = Path(cache_v1_dir)
    stats_path = cache_dir / "stats.npz"
    ip_stats = (
        transform.load_stats(stats_path)[timebase.PLASMA_IP_SIGNAL]
        if stats_path.is_file()
        else None
    )
    fill_flag = (modality == "mirnov_cc") if fill_unhealthy_with_ok is None else bool(fill_unhealthy_with_ok)

    worker_norm: dict[str, Any] | None = None
    if norm_stats is not None:
        st_mod = (
            norm_stats[modality]
            if modality in norm_stats and isinstance(norm_stats[modality], Mapping)
            else norm_stats
        )
        if isinstance(st_mod, Mapping) and (
            "campaign_gain" in st_mod or "campaign_gain_shot_lt" in st_mod
        ):
            worker_norm = {}
            if "campaign_gain" in st_mod:
                worker_norm["campaign_gain"] = float(st_mod["campaign_gain"])
            if "campaign_gain_shot_lt" in st_mod:
                worker_norm["campaign_gain_shot_lt"] = int(st_mod["campaign_gain_shot_lt"])

    has_audit = tokeye_audit is not None and len(tokeye_audit) > 0
    filtered_shots: list[tuple[int, list[bool], int]] = []
    for s in sorted(int(x) for x in shots):
        info = tokeye_audit.get(s) if tokeye_audit is not None else None
        if has_audit and modality == "mirnov_cc" and info is None:
            continue
        if info is not None:
            if not info.get("keep", True):
                continue
            p_ok = list(info.get("probe_ok", [True, True, True]))
            if not any(p_ok):
                continue
            m_frac = float(info.get("mode_frac", 0.0))
            if modality == "mirnov_cc":
                if "max_ok_probe_pickup_frac" in info:
                    max_ok_pf = float(info["max_ok_probe_pickup_frac"])
                    if not math.isfinite(max_ok_pf) or max_ok_pf >= 0.08:
                        continue
                n_ok = sum(int(bool(b)) for b in p_ok)
                n_w = int(windows_per_shot) * (2 if n_ok == 3 else 1) * (2 if m_frac >= 0.15 else 1)
            else:
                n_w = int(round(windows_per_shot * (1.5 if m_frac >= 0.15 else 1.0)))
        else:
            p_ok = [True, True, True]
            n_w = int(windows_per_shot)
        filtered_shots.append((s, p_ok, max(1, n_w)))

    if max_shots > 0 and len(filtered_shots) > max_shots:
        rng_s = np.random.default_rng(seed + 53)
        idx = sorted(int(i) for i in rng_s.choice(len(filtered_shots), size=max_shots, replace=False))
        filtered_shots = [filtered_shots[i] for i in idx]

    tasks = [
        (
            s,
            modality,
            str(zarr_root),
            str(cache_dir),
            ip_stats,
            p_ok,
            n_w,
            seed,
            worker_norm,
            fill_flag,
        )
        for s, p_ok, n_w in filtered_shots
    ]

    raw_segs: list[np.ndarray] = []
    raw_nans: list[np.ndarray] = []
    raw_true_nans: list[np.ndarray] = []
    raw_p_ok: list[list[bool]] = []
    shots_used: list[int] = []
    if workers > 1 and len(tasks) > 8:
        with ProcessPoolExecutor(
            max_workers=int(workers), mp_context=mp.get_context("fork")
        ) as ex:
            for sid, wins in ex.map(_extract_mirnov_shot_worker, tasks, chunksize=8):
                if wins:
                    shots_used.append(sid)
                    for seg, nm, true_nm, p_ok in wins:
                        raw_segs.append(seg)
                        raw_nans.append(nm)
                        raw_true_nans.append(true_nm)
                        raw_p_ok.append(p_ok)
    else:
        for t in tasks:
            sid, wins = _extract_mirnov_shot_worker(t)
            if wins:
                shots_used.append(sid)
                for seg, nm, true_nm, p_ok in wins:
                    raw_segs.append(seg)
                    raw_nans.append(nm)
                    raw_true_nans.append(true_nm)
                    raw_p_ok.append(p_ok)

    if not raw_segs:
        raise RuntimeError(f"extract_mirnov_window_pool({modality}): extracted 0 windows")

    if max_windows > 0 and len(raw_segs) > max_windows:
        rng = np.random.default_rng(seed + 101)
        sel = sorted(int(i) for i in rng.choice(len(raw_segs), size=max_windows, replace=False))
        raw_segs = [raw_segs[i] for i in sel]
        raw_nans = [raw_nans[i] for i in sel]
        raw_true_nans = [raw_true_nans[i] for i in sel]
        raw_p_ok = [raw_p_ok[i] for i in sel]

    # Batched STFT on stft_device (zero worker torch contention)
    dev_stft = torch.device(stft_device)
    specs_chunks: list[torch.Tensor] = []
    masks_chunks: list[torch.Tensor] = []
    use_true = bool(eval_true_probe_mask) or (not fill_flag)
    bs = 512
    for lo in range(0, len(raw_segs), bs):
        hi = min(len(raw_segs), lo + bs)
        seg_b = torch.from_numpy(np.stack(raw_segs[lo:hi], axis=0))
        nan_b = torch.from_numpy(
            np.stack((raw_true_nans if use_true else raw_nans)[lo:hi], axis=0)
        )
        with torch.no_grad():
            sp_b = ignite_data.log_power_stft(seg_b.to(dev_stft), cfg).cpu()
        fm_b = torch.ones((hi - lo, 3, cfg.time_frames), dtype=torch.float32)
        for j, p_ok in enumerate(raw_p_ok[lo:hi]):
            if float(nan_b[j].max()) > 0.5:
                fm_b[j] = ignite_data.spectro_frame_mask(seg_b[j], nan_b[j], cfg)
            for ch in range(3):
                if use_true:
                    if not p_ok[ch] or float(seg_b[j, ch].abs().max()) == 0.0:
                        fm_b[j, ch, :] = 0.0
                        if not fill_flag:
                            sp_b[j, ch, :, :] = 0.0
                else:
                    if float(seg_b[j, ch].abs().max()) == 0.0:
                        sp_b[j, ch, :, :] = 0.0
                        fm_b[j, ch, :] = 0.0
        keep_row = (fm_b.sum(dim=(1, 2)) > 0.0) & torch.isfinite(sp_b).all(dim=1).all(dim=1).all(dim=1)
        if bool(keep_row.any()):
            specs_chunks.append(sp_b[keep_row].to(torch.float32))
            masks_chunks.append(fm_b[keep_row].to(torch.float32))

    if not specs_chunks:
        raise RuntimeError(f"extract_mirnov_window_pool({modality}): 0 finite STFT windows")
    return torch.cat(specs_chunks, dim=0), torch.cat(masks_chunks, dim=0), sorted(set(shots_used))


def build_mirnov_eval_data(
    val_shots: Sequence[int],
    modality: str,
    cfg: SpectroCodecConfig,
    *,
    tokeye_audit: Mapping[int, Mapping[str, Any]] | None = None,
    norm_stats: Mapping[str, Any] | None = None,
    zarr_root: Path | str = mirnov_data.DEFAULT_ZARR_ROOT,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    eval_batches: int = 8,
    eval_batch_size: int = 8,
    eval_frames: int = 6,
    seed: int = 777,
    return_pair_shots: bool = False,
) -> (
    tuple[
        list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        torch.Tensor,
        list[int],
    ]
    | tuple[
        list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        torch.Tensor,
        list[int],
        list[list[int]],
    ]
):
    """Build genuine δ-shift ``eval_pairs`` + consecutive ``frame_seq`` from held-out ``val`` shots."""
    cache_dir = Path(cache_v1_dir)
    stats_path = cache_dir / "stats.npz"
    ip_stats = (
        transform.load_stats(stats_path)[timebase.PLASMA_IP_SIGNAL]
        if stats_path.is_file()
        else None
    )

    has_audit = tokeye_audit is not None and len(tokeye_audit) > 0
    fill_ok = modality == "mirnov_cc"
    candidates: list[tuple[int, list[bool], float]] = []
    for s in sorted(int(x) for x in val_shots):
        info = tokeye_audit.get(s) if tokeye_audit is not None else None
        if has_audit and modality == "mirnov_cc" and info is None:
            continue
        if info is not None:
            if not info.get("keep", True):
                continue
            p_ok = list(info.get("probe_ok", [True, True, True]))
            if not any(p_ok):
                continue
            if modality == "mirnov_cc" and "max_ok_probe_pickup_frac" in info:
                max_ok_pf = float(info["max_ok_probe_pickup_frac"])
                if not math.isfinite(max_ok_pf) or max_ok_pf >= 0.08:
                    continue
            n_ok = sum(int(bool(b)) for b in p_ok)
            mf = float(info.get("mode_frac", 0.0))
            score = (10.0 if n_ok == 3 else 0.0) + mf
        else:
            p_ok = [True, True, True]
            score = 0.0
        candidates.append((s, p_ok, score))

    # Prefer 3-ok mode-rich val shots first, keeping deterministic ordering
    candidates.sort(key=lambda r: (-r[2], r[0]))
    rng = np.random.default_rng(seed)

    n_pairs_need = int(eval_batches) * int(eval_batch_size)
    pair_specs_a: list[torch.Tensor] = []
    pair_specs_b: list[torch.Tensor] = []
    pair_masks: list[torch.Tensor] = []
    pair_shot_ids: list[int] = []
    seqs: list[torch.Tensor] = []
    n_seq_need = max(4, int(eval_batch_size))
    shots_used: set[int] = set()

    for shot_id, p_ok, _ in candidates:
        if len(pair_specs_a) >= n_pairs_need and len(seqs) >= n_seq_need:
            break
        loaded = mirnov_data.load_raw_mirnov_zarr(shot_id, modality, zarr_root=zarr_root)
        if loaded is None:
            continue
        raw, t_mir = loaded
        pr = _shot_plasma_range(shot_id, cache_dir, ip_stats)
        w_t0, n_live = pr if pr is not None else mirnov_data._plasma_window_for_shot(shot_id, t_mir, None)
        if n_live < 2:
            continue

        t_start = float(t_mir[0])
        # Build consecutive sequence if shot has >= eval_frames
        if len(seqs) < n_seq_need and n_live >= eval_frames and all(p_ok):
            f_seq: list[torch.Tensor] = []
            ok_seq = True
            start_f = max(0, (n_live - eval_frames) // 2)
            for k in range(eval_frames):
                seg, nm = mirnov_data.slice_mirnov_frame(raw, t_mir, w_t0 + (start_f + k) * 0.025)
                seg_f, nm_f, _ = mirnov_data.prepare_mirnov_raw_frame(
                    seg,
                    nm,
                    p_ok,
                    shot_id=shot_id,
                    modality=modality,
                    norm_stats=norm_stats,
                    fill_unhealthy_with_ok=fill_ok,
                )
                sp, fm = mirnov_data.mirnov_stft_25ms(seg_f, nm_f, cfg)
                if not bool((fm > 0.5).all()) or not bool(torch.isfinite(sp).all()):
                    ok_seq = False
                    break
                f_seq.append(sp)
            if ok_seq:
                seqs.append(torch.stack(f_seq, dim=0))
                shots_used.add(shot_id)

        # Build genuine delta-shifted pairs
        if len(pair_specs_a) < n_pairs_need:
            for f in range(0, n_live, max(1, n_live // 3)):
                if len(pair_specs_a) >= n_pairs_need:
                    break
                t0_abs = w_t0 + f * 0.025
                t0_rel = t0_abs - t_start
                delta_ms = float(rng.uniform(0.1, 2.0))
                try:
                    raw_a, raw_b = mirnov_data.raw_pair_windows_25ms(raw, t0=t0_rel, delta_ms=delta_ms)
                except ValueError:
                    continue
                seg_a = raw_a.numpy()
                seg_b = raw_b.numpy()
                nm_a = (~(np.isfinite(seg_a) & (np.abs(seg_a) < 1e20))).astype(np.float32)
                nm_b = (~(np.isfinite(seg_b) & (np.abs(seg_b) < 1e20))).astype(np.float32)
                seg_a = np.where(nm_a < 0.5, seg_a, 0.0)
                seg_b = np.where(nm_b < 0.5, seg_b, 0.0)
                seg_a_f, _, true_nm_a = mirnov_data.prepare_mirnov_raw_frame(
                    seg_a,
                    nm_a,
                    p_ok,
                    shot_id=shot_id,
                    modality=modality,
                    norm_stats=norm_stats,
                    fill_unhealthy_with_ok=fill_ok,
                )
                seg_b_f, _, true_nm_b = mirnov_data.prepare_mirnov_raw_frame(
                    seg_b,
                    nm_b,
                    p_ok,
                    shot_id=shot_id,
                    modality=modality,
                    norm_stats=norm_stats,
                    fill_unhealthy_with_ok=fill_ok,
                )
                sp_a, fm_a = mirnov_data.mirnov_stft_25ms(seg_a_f, true_nm_a, cfg)
                sp_b, _ = mirnov_data.mirnov_stft_25ms(seg_b_f, true_nm_b, cfg)
                for ch in range(3):
                    if not p_ok[ch]:
                        if not fill_ok:
                            sp_a[ch, :, :] = 0.0
                            sp_b[ch, :, :] = 0.0
                        fm_a[ch, :] = 0.0
                if float(fm_a.sum()) <= 0.0:
                    continue
                if not (torch.isfinite(sp_a).all() and torch.isfinite(sp_b).all()):
                    continue
                pair_specs_a.append(sp_a)
                pair_specs_b.append(sp_b)
                pair_masks.append(fm_a)
                pair_shot_ids.append(int(shot_id))
                shots_used.add(shot_id)

    if len(pair_specs_a) < n_pairs_need or len(seqs) < 2:
        raise RuntimeError(
            f"build_mirnov_eval_data({modality}): insufficient val data "
            f"(pairs={len(pair_specs_a)}/{n_pairs_need}, seqs={len(seqs)}/{n_seq_need})"
        )

    eval_pairs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    eval_pair_shots: list[list[int]] = []
    for bi in range(eval_batches):
        lo = bi * eval_batch_size
        hi = lo + eval_batch_size
        eval_pairs.append(
            (
                torch.stack(pair_specs_a[lo:hi], dim=0),
                torch.stack(pair_specs_b[lo:hi], dim=0),
                torch.stack(pair_masks[lo:hi], dim=0),
            )
        )
        eval_pair_shots.append(list(pair_shot_ids[lo:hi]))
    frame_seq = torch.stack(seqs, dim=0)
    if return_pair_shots:
        return eval_pairs, frame_seq, sorted(shots_used), eval_pair_shots
    return eval_pairs, frame_seq, sorted(shots_used)


class Mirnov25msPairDataset(Dataset):
    """In-memory or preloaded 25 ms ``(spec_a, spec_b, frame_mask)`` dataset for Mirnov."""

    def __init__(
        self,
        specs: torch.Tensor,
        frame_masks: torch.Tensor,
        *,
        specs_b: torch.Tensor | None = None,
    ) -> None:
        self.specs = specs
        self.specs_b = specs_b if specs_b is not None else specs
        self.frame_masks = frame_masks

    def __len__(self) -> int:
        return int(self.specs.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.specs[idx], self.specs_b[idx], self.frame_masks[idx]


# ---------------------------------------------------------------------------
# 3. FastTS 25 ms Window Extraction & Dataset
# ---------------------------------------------------------------------------


def _rank_norm(arr: np.ndarray) -> np.ndarray:
    n = int(arr.size)
    if n <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, n, dtype=np.float64)
    return ranks


def _score_fastts_valid_frames(
    frames: np.ndarray,
    valid_f: list[int],
    modality: str,
    healthy_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(primary_stds, active_stds, combined_win_scores)`` aligned with ``valid_f``."""
    if modality == "dalpha":
        stds = np.array(
            [float(frames[f, healthy_mask].std()) for f in valid_f], dtype=np.float64
        )
        proms = np.array(
            [
                float(
                    (
                        np.percentile(frames[f, healthy_mask], 99.5, axis=-1)
                        - np.median(frames[f, healthy_mask], axis=-1)
                    ).max()
                )
                for f in valid_f
            ],
            dtype=np.float64,
        )
        comb = _rank_norm(stds) + 2.0 * _rank_norm(proms)
        return stds, proms, comb

    from scipy.ndimage import uniform_filter1d

    core_ch = list(fastts_data.FASTTS_CORE_CHANNELS[modality])
    core_stds = np.array(
        [float(frames[f, core_ch].std(axis=-1).mean()) for f in valid_f],
        dtype=np.float64,
    )
    osc_stds = np.empty(len(valid_f), dtype=np.float64)
    for idx_f, f in enumerate(valid_f):
        x_core = frames[f, core_ch]
        detrend = x_core - uniform_filter1d(x_core, size=200, axis=-1, mode="nearest")
        bp = uniform_filter1d(detrend, size=10, axis=-1, mode="nearest")
        osc_stds[idx_f] = float(bp.std(axis=-1).mean())
    comb = _rank_norm(core_stds) + 1.5 * _rank_norm(osc_stds)
    return core_stds, osc_stds, comb


def _extract_fastts_shot_worker(
    task: tuple[Any, ...],
) -> tuple[int, np.ndarray | None, np.ndarray | None]:
    shot_id, modality, cache_v1_str, ip_stats, tail_samples, windows_per_shot, seed = task
    cache_dir = Path(cache_v1_str)
    loaded = fastts_data.load_fastts_shot(shot_id, modality, cache_v1_root=cache_dir, physical=False)
    if loaded is None:
        return int(shot_id), None, None
    vals, sig_t0, sig_dt = loaded
    pr = _shot_plasma_range(int(shot_id), cache_dir, ip_stats)
    if pr is None:
        return int(shot_id), None, None
    w_t0, n_live = pr
    if n_live < 2:
        return int(shot_id), None, None

    spf = fastts_data.FASTTS_SAMPLES_PER_FRAME
    tail = int(tail_samples)
    frames, vmask = fastts_data.extract_fastts_frames(
        vals,
        sig_t0,
        sig_dt,
        w_t0,
        n_live,
        dt_frame=timebase.DT_FRAME_S,
        samples_per_frame=spf,
    )
    frames = fastts_data.apply_fastts_channel_mask(frames, modality)
    healthy_mask = fastts_data.fastts_healthy_channel_mask(modality)
    # Keep frames f < n_live - 1 where healthy channels in frame f and tail from frame f+1
    # are finite, active, and free of near-dead quantization-noise channels (0 < std < 1e-3).
    valid_f = []
    for f in range(n_live - 1):
        if not (bool(vmask[f, healthy_mask].all()) and bool(vmask[f + 1, healthy_mask, :tail].all())):
            continue
        ch_stds = frames[f, healthy_mask].std(axis=-1)
        if float(ch_stds.max()) <= 1e-4:
            continue
        if bool(((ch_stds > 1e-8) & (ch_stds < 1e-3)).any()):
            continue
        valid_f.append(f)
    if not valid_f:
        return int(shot_id), None, None

    primary_s, active_s, comb_s = _score_fastts_valid_frames(
        frames, valid_f, modality, healthy_mask
    )
    if modality == "dalpha":
        raw_act = active_s
    else:
        raw_act = primary_s + 2.0 * active_s
    act_map = {valid_f[i]: float(raw_act[i]) for i in range(len(valid_f))}

    if windows_per_shot > 0 and len(valid_f) > windows_per_shot:
        rng = np.random.default_rng(int(seed) + int(shot_id) * 31)
        if modality == "dalpha":
            n_top = min(len(valid_f), max(1, (2 * windows_per_shot) // 3))
            top_idx = [valid_f[i] for i in np.argsort(comb_s)[-n_top:]]
        else:
            n_each = max(1, windows_per_shot // 3)
            top_std = [valid_f[i] for i in np.argsort(primary_s)[-n_each:]]
            top_osc = [valid_f[i] for i in np.argsort(active_s)[-n_each:]]
            top_idx = list(dict.fromkeys(top_std + top_osc))[:windows_per_shot]
        rem = [f for f in valid_f if f not in set(top_idx)]
        n_rand = min(len(rem), windows_per_shot - len(top_idx))
        rand_idx = list(rng.choice(rem, size=n_rand, replace=False)) if n_rand > 0 else []
        sel = sorted(set(top_idx + rand_idx))
    else:
        sel = valid_f
    ext = np.concatenate(
        [frames[sel], frames[[f + 1 for f in sel], :, :tail]],
        axis=-1,
    )
    sel_scores = np.array([act_map[f] for f in sel], dtype=np.float32)
    return int(shot_id), ext.astype(np.float32), sel_scores


def extract_fastts_raw_pool(
    shots: Sequence[int],
    modality: str,
    *,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    tail_samples: int = 128,
    windows_per_shot: int = 6,
    max_shots: int = 0,
    max_windows: int = 35_000,
    workers: int = 32,
    seed: int = 0,
) -> tuple[torch.Tensor, list[int]]:
    """Parallel-extract finite active ``(N, C, 1250 + tail)`` FastTS windows in standardized space."""
    cache_dir = Path(cache_v1_dir)
    stats_path = cache_dir / "stats.npz"
    ip_stats = (
        transform.load_stats(stats_path)[timebase.PLASMA_IP_SIGNAL]
        if stats_path.is_file()
        else None
    )
    shots_sorted = sorted(int(s) for s in shots)
    if max_shots > 0 and len(shots_sorted) > max_shots:
        rng_s = np.random.default_rng(seed + 53)
        idx = sorted(int(i) for i in rng_s.choice(len(shots_sorted), size=max_shots, replace=False))
        shots_sorted = [shots_sorted[i] for i in idx]

    tasks = [
        (s, modality, str(cache_dir), ip_stats, int(tail_samples), int(windows_per_shot), int(seed))
        for s in shots_sorted
    ]
    chunks: list[np.ndarray] = []
    score_chunks: list[np.ndarray] = []
    shots_used: list[int] = []
    if workers > 1 and len(tasks) > 8:
        with ProcessPoolExecutor(
            max_workers=int(workers), mp_context=mp.get_context("fork")
        ) as ex:
            for sid, arr, sc in ex.map(_extract_fastts_shot_worker, tasks, chunksize=32):
                if arr is not None and arr.shape[0] > 0:
                    chunks.append(arr)
                    if sc is not None:
                        score_chunks.append(sc)
                    shots_used.append(sid)
    else:
        for t in tasks:
            sid, arr, sc = _extract_fastts_shot_worker(t)
            if arr is not None and arr.shape[0] > 0:
                chunks.append(arr)
                if sc is not None:
                    score_chunks.append(sc)
                shots_used.append(sid)

    if not chunks:
        raise RuntimeError(f"extract_fastts_raw_pool({modality}): extracted 0 valid windows")

    all_wins = np.concatenate(chunks, axis=0)
    if max_windows > 0 and all_wins.shape[0] > max_windows:
        rng = np.random.default_rng(seed + 202)
        if score_chunks and sum(s.size for s in score_chunks) == all_wins.shape[0]:
            all_scores = np.concatenate(score_chunks, axis=0)
            n_keep_top = min(max_windows, int(round(0.6 * max_windows)))
            order_desc = np.argsort(all_scores, kind="mergesort")[::-1]
            top_sel = order_desc[:n_keep_top]
            rem_pool = order_desc[n_keep_top:]
            n_rand = max_windows - n_keep_top
            rand_sel = (
                rng.choice(rem_pool, size=n_rand, replace=False)
                if n_rand > 0 and rem_pool.size > 0
                else np.empty(0, dtype=np.int64)
            )
            sel = np.sort(np.concatenate([top_sel, rand_sel]))
            all_wins = all_wins[sel]
        else:
            sel = sorted(int(i) for i in rng.choice(all_wins.shape[0], size=max_windows, replace=False))
            all_wins = all_wins[sel]
    return torch.from_numpy(all_wins), sorted(shots_used)


def build_fastts_eval_data(
    val_shots: Sequence[int],
    modality: str,
    *,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    eval_batches: int = 8,
    eval_batch_size: int = 8,
    eval_frames: int = 6,
    seed: int = 777,
    return_pair_shots: bool = False,
) -> (
    tuple[
        list[tuple[torch.Tensor, torch.Tensor]],
        torch.Tensor,
        list[int],
    ]
    | tuple[
        list[tuple[torch.Tensor, torch.Tensor]],
        torch.Tensor,
        list[int],
        list[list[int]],
    ]
):
    """Build held-out raw ``(B, C, 1250 + tail)`` pairs and consecutive ``frame_seq`` from ``val``."""
    cache_dir = Path(cache_v1_dir)
    stats_path = cache_dir / "stats.npz"
    ip_stats = transform.load_stats(stats_path)[timebase.PLASMA_IP_SIGNAL]
    healthy_mask = fastts_data.fastts_healthy_channel_mask(modality)

    n_pairs_need = int(eval_batches) * int(eval_batch_size)
    n_seq_need = max(4, int(eval_batch_size))
    pair_a: list[torch.Tensor] = []
    pair_b: list[torch.Tensor] = []
    pair_shot_ids: list[int] = []
    seqs: list[torch.Tensor] = []
    shots_used: set[int] = set()
    rng = np.random.default_rng(seed)
    delta_hi_samp = int(round(0.002 * fastts_data.MAST_FASTTS_FS))

    sorted_vals = sorted(int(s) for s in val_shots)
    val_order = [sorted_vals[int(i)] for i in rng.permutation(len(sorted_vals))]

    for shot_id in val_order:
        if len(pair_a) >= n_pairs_need and len(seqs) >= n_seq_need:
            break
        loaded = fastts_data.load_fastts_shot(shot_id, modality, cache_v1_root=cache_dir, physical=False)
        if loaded is None:
            continue
        vals, sig_t0, sig_dt = loaded
        pr = _shot_plasma_range(shot_id, cache_dir, ip_stats)
        if pr is None:
            continue
        w_t0, n_live = pr
        if n_live < 2:
            continue

        # Consecutive 25 ms frames for persistence/forecastability
        fr_1250, vm_1250 = fastts_data.extract_fastts_frames(
            vals,
            sig_t0,
            sig_dt,
            w_t0,
            n_live,
            samples_per_frame=fastts_data.FASTTS_SAMPLES_PER_FRAME,
        )
        fr_1250 = fastts_data.apply_fastts_channel_mask(fr_1250, modality)
        if len(seqs) < n_seq_need and n_live >= eval_frames:
            start_f = max(0, (n_live - eval_frames) // 2)
            sl = slice(start_f, start_f + eval_frames)
            if (
                bool(vm_1250[sl][:, healthy_mask, :].all())
                and float(fr_1250[sl][:, healthy_mask, :].std(axis=-1).min()) > 1e-3
            ):
                seqs.append(torch.from_numpy(fr_1250[sl].astype(np.float32)))
                shots_used.add(shot_id)

        # Delta-shifted pairs using contiguous frames [f, f+1]
        if len(pair_a) < n_pairs_need:
            step_f = max(1, (n_live - 1) // 3)
            for f in range(0, n_live - 1, step_f):
                if len(pair_a) >= n_pairs_need:
                    break
                ch_stds = fr_1250[f, healthy_mask].std(axis=-1)
                if (
                    not bool(vm_1250[f, healthy_mask].all())
                    or not bool(vm_1250[f + 1, healthy_mask, : delta_hi_samp + 4].all())
                    or float(ch_stds.max()) <= 1e-4
                    or bool(((ch_stds > 1e-8) & (ch_stds < 1e-3)).any())
                ):
                    continue
                ext_f = np.concatenate(
                    [fr_1250[f], fr_1250[f + 1, :, : delta_hi_samp + 4]], axis=-1
                )
                shift_s = int(rng.integers(5, delta_hi_samp + 1))
                w_a = torch.from_numpy(ext_f[:, :1250].astype(np.float32))
                w_b = torch.from_numpy(ext_f[:, shift_s : shift_s + 1250].astype(np.float32))
                pair_a.append(w_a)
                pair_b.append(w_b)
                pair_shot_ids.append(int(shot_id))
                shots_used.add(shot_id)

    if len(pair_a) < n_pairs_need or len(seqs) < 2:
        raise RuntimeError(
            f"build_fastts_eval_data({modality}): insufficient val windows "
            f"(pairs={len(pair_a)}/{n_pairs_need}, seqs={len(seqs)}/{n_seq_need})"
        )

    eval_pairs = [
        (
            torch.stack(pair_a[bi * eval_batch_size : (bi + 1) * eval_batch_size], dim=0),
            torch.stack(pair_b[bi * eval_batch_size : (bi + 1) * eval_batch_size], dim=0),
        )
        for bi in range(eval_batches)
    ]
    eval_pair_shots = [
        list(pair_shot_ids[bi * eval_batch_size : (bi + 1) * eval_batch_size])
        for bi in range(eval_batches)
    ]
    if return_pair_shots:
        return eval_pairs, torch.stack(seqs, dim=0), sorted(shots_used), eval_pair_shots
    return eval_pairs, torch.stack(seqs, dim=0), sorted(shots_used)


class FastTS25msPairDataset(Dataset):
    """Dataset yielding ``(win_a, win_b)`` in target space (envelope or raw) from ``(N, C, W_ext)``."""

    def __init__(
        self,
        raw_windows: torch.Tensor,
        cfg: FastTSCodecConfig,
        *,
        seed: int = 0,
    ) -> None:
        self.raw_windows = raw_windows
        self.cfg = cfg
        self.seed = int(seed)
        self.w = int(cfg.window_samples)
        self.max_shift = max(1, int(raw_windows.shape[-1]) - self.w)

    def __len__(self) -> int:
        return int(self.raw_windows.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seg = self.raw_windows[idx]
        win_a = seg[:, : self.w]
        if float(self.cfg.consistency_weight) > 0.0 and self.max_shift > 1:
            lo_s = max(1, int(round(self.cfg.consistency_delta_ms[0] * 50.0)))
            hi_s = min(self.max_shift, max(lo_s + 1, int(round(self.cfg.consistency_delta_ms[1] * 50.0))))
            shift = int(torch.randint(lo_s, hi_s + 1, (1,)).item()) if hi_s > lo_s else lo_s
            win_b = seg[:, shift : shift + self.w]
            fn = ignite_data.fastts_raw_window if self.cfg.is_raw else ignite_data.elm_envelope
            out_a = fn(win_a.unsqueeze(0), self.cfg)[0]
            out_b = fn(win_b.unsqueeze(0), self.cfg)[0]
            return out_a, out_b

        if self.cfg.is_raw:
            out_a = ignite_data.fastts_raw_window(win_a.unsqueeze(0), self.cfg)[0]
        else:
            out_a = ignite_data.elm_envelope(win_a.unsqueeze(0), self.cfg)[0]
        return out_a, out_a


def _convert_fastts_eval_to_cfg(
    raw_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    raw_seq: torch.Tensor,
    cfg: FastTSCodecConfig,
    device: torch.device,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    fn = ignite_data.fastts_raw_window if cfg.is_raw else ignite_data.elm_envelope
    eval_pairs = [(fn(a, cfg).to(device), fn(b, cfg).to(device)) for a, b in raw_pairs]
    b, n_f, c, w = raw_seq.shape
    flat = fn(raw_seq.reshape(b * n_f, c, w), cfg)
    frame_seq = flat.reshape(b, n_f, c, -1).to(device)
    return eval_pairs, frame_seq


# ---------------------------------------------------------------------------
# 4. Training Loops (Mirnov SpectroCodec v4 & FastTSCodec)
# ---------------------------------------------------------------------------


def _save_final_aliases(
    out_dir: Path,
    codec: torch.nn.Module,
    disc: torch.nn.Module,
    cfg: Any,
    best_gate: dict[str, Any],
    best_step: int,
    best_score: float,
) -> None:
    best_pt = out_dir / "best.pt"
    codec_best_pt = out_dir / "codec_best.pt"
    codec_final_pt = out_dir / "codec_final.pt"

    if codec_best_pt.is_file():
        shutil.copy2(codec_best_pt, best_pt)
        shutil.copy2(codec_best_pt, codec_final_pt)
    else:
        payload = {
            "codec": codec.state_dict(),
            "disc": disc.state_dict(),
            "step": int(best_step),
            "score": float(best_score) if math.isfinite(best_score) else 0.0,
            "gate": spectral_metrics.sanitize_json(best_gate),
            "cfg": cfg,
        }
        torch.save(payload, codec_best_pt)
        torch.save(payload, best_pt)
        torch.save(payload, codec_final_pt)


def _flatten_spectro_gate_summary(
    modality: str,
    gate_dict: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    dec = gate_dict.get("decode", {})
    ut = gate_dict.get("utilization", {})
    fc = gate_dict.get("forecastability", {})
    out: dict[str, Any] = {
        "modality": modality,
        "step": int(gate_dict.get("step", 0)),
        "score": gate_dict.get("score"),
        "stability": float(gate_dict.get("stability", 0.0)),
        "persistence": float(gate_dict.get("persistence", 0.0)),
        "collapsed": bool(ut.get("collapsed", True)),
        "n_distinct_codes": int(ut.get("n_distinct_codes", 0)),
        "codebook_size": int(ut.get("codebook_size", 1000)),
        "frac_codes_used": float(ut.get("frac_codes_used", 0.0)),
        "effective_codes": float(ut.get("effective_codes", 0.0)),
        "min_dim_entropy": float(ut.get("min_dim_entropy", 0.0)),
        "envelope_corr": float(dec.get("envelope_corr", 0.0)),
        "peak_f1": float(dec.get("peak_f1", 0.0)),
        "sharpness": float(dec.get("sharpness", 0.0)),
        "spec_nrmse": float(dec.get("spec_nrmse", 0.0)),
        "spec_corr2d": float(dec.get("spec_corr2d", 0.0)),
        "patch_lattice_ratio": float(dec.get("patch_lattice_ratio", 0.0)),
        "margin_transition": float(fc.get("margin_transition", 0.0)),
        "decode": dict(dec),
        "utilization": dict(ut),
        "forecastability": dict(fc),
    }
    if extra:
        out.update(extra)
    return spectral_metrics.sanitize_json(out)


def train_mirnov_spectro_v2(
    cfg: SpectroCodecConfig,
    train_dataset: Dataset,
    eval_pairs: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    frame_seq: torch.Tensor,
    *,
    modality: str,
    out_dir: Path | str,
    steps: int = 18_000,
    batch_size: int = 64,
    eval_every: int = 1000,
    lr: float = 1e-3,
    disc_lr: float | None = None,
    num_workers: int = 4,
    seed: int = 0,
    device: str | torch.device = "cuda:0",
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train a 25 ms ``SpectroCodec`` + ``MultiScaleSpectroGAN`` with Section 5.1 recipe."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    codec = SpectroCodec(cfg).to(dev)
    disc = MultiScaleSpectroGAN(cfg).to(dev)
    betas = (float(getattr(cfg, "adam_beta1", 0.9)), float(getattr(cfg, "adam_beta2", 0.999)))
    opt_g = torch.optim.Adam(codec.parameters(), lr=lr, betas=betas)
    opt_d = torch.optim.Adam(
        disc.parameters(),
        lr=disc_lr if disc_lr is not None else lr,
        betas=betas,
    )
    gen_adapter = train_codec._GenLossAdapter(codec)

    eval_pairs_dev = [(a.to(dev), b.to(dev), m.to(dev)) for a, b, m in eval_pairs]
    frame_seq_dev = frame_seq.to(dev)

    direct_in_mem = isinstance(train_dataset, Mirnov25msPairDataset) and dev.type == "cuda"
    if direct_in_mem:
        n_pool = int(train_dataset.specs.shape[0])
        # Keep in GPU VRAM if < 20 GB (NVL72 has 299 GB!), else CPU pinned tensor
        pool_a = train_dataset.specs.to(dev)
        pool_b = train_dataset.specs_b.to(dev)
        pool_m = train_dataset.frame_masks.to(dev)
    else:
        loader = DataLoader(
            train_dataset,
            batch_size=min(batch_size, max(1, len(train_dataset))),
            shuffle=True,
            num_workers=num_workers if len(train_dataset) >= batch_size else 0,
            pin_memory=dev.type == "cuda",
            drop_last=len(train_dataset) >= batch_size,
        )
        stream = train_codec._epoch_cycler(loader)

    best_score = float("-inf")
    best_step = 0
    best_gate: dict[str, Any] = {}
    spike.reset_skipped_steps()
    t_start = time.time()

    for step in range(steps):
        if direct_in_mem:
            idx_b = torch.randint(0, n_pool, (batch_size,), device=dev)
            spec_a = pool_a[idx_b]
            spec_b = pool_b[idx_b]
            fmask = pool_m[idx_b]
        else:
            spec_a, spec_b, fmask = next(stream)
            spec_a = spec_a.to(dev, non_blocking=True)
            spec_b = spec_b.to(dev, non_blocking=True)
            fmask = fmask.to(dev, non_blocking=True)

        g_terms, d_loss = train_codec._ddp_codec_train_step(
            gen_adapter,
            codec,
            disc,
            disc,
            opt_g,
            opt_d,
            spec_a,
            spec_b,
            cfg,
            step,
            frame_mask=fmask,
        )

        is_last = step == steps - 1
        if (step % eval_every == 0) or is_last:
            g = spike.compute_gate(codec, eval_pairs_dev, frame_seq_dev, cfg)
            g["g_total"] = float(g_terms["total"].detach())
            g["d_loss"] = float(d_loss.detach())
            g["adaptive_weight"] = float(g_terms["adaptive_weight"])
            g["step"] = int(step)
            score = spike.gate_score(
                g,
                recon_floor=cfg.gate_recon_floor,
                hard_min_codes=getattr(cfg, "gate_hard_min_codes", 8),
            )
            g["score"] = float(score)
            is_best = score > best_score
            g["is_best"] = bool(is_best)

            elapsed = time.time() - t_start
            log_fn(
                f"[{modality} {elapsed:6.1f}s] "
                + spike._fmt_gate(step, g)
                + f" g_total={g['g_total']:+.3f} d_loss={g['d_loss']:.3f} score={score:+.3f}"
            )
            spike._save_checkpoint(out_path, step, codec, opt_g, opt_d, disc, cfg)
            spike._write_gate_json(out_path, step, g)
            if is_best or not best_gate:
                if is_best:
                    best_score = float(score)
                    best_step = int(step)
                best_gate = dict(g)
                if is_best:
                    spike._save_best_checkpoint(out_path, step, score, codec, disc, cfg, g)

    _save_final_aliases(out_path, codec, disc, cfg, best_gate, best_step, best_score)
    summary = _flatten_spectro_gate_summary(
        modality,
        best_gate,
        extra={
            "steps": int(steps),
            "best_step": int(best_step),
            "best_score": best_score if math.isfinite(best_score) else None,
            "skipped_steps": int(spike.skipped_steps()),
        },
    )
    (out_path / "gate.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def train_fastts_v2(
    cfg: FastTSCodecConfig,
    train_dataset: Dataset,
    raw_eval_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    raw_frame_seq: torch.Tensor,
    *,
    modality: str,
    arm: str,
    out_dir: Path | str,
    steps: int = 10_000,
    batch_size: int = 64,
    eval_every: int = 1000,
    lr: float = 1e-3,
    disc_lr: float | None = None,
    num_workers: int = 4,
    seed: int = 0,
    device: str | torch.device = "cuda:0",
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train a 25 ms ``FastTSCodec`` (Arm A or Arm B) + ``Env1DPatchGAN``."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    codec = FastTSCodec(cfg).to(dev)
    disc = Env1DPatchGAN(cfg).to(dev)
    opt_g = torch.optim.Adam(codec.parameters(), lr=lr)
    opt_d = torch.optim.Adam(disc.parameters(), lr=disc_lr if disc_lr is not None else lr)
    gen_adapter = fastts_train._FastTSGenLossAdapter(codec)

    eval_pairs_dev, frame_seq_dev = _convert_fastts_eval_to_cfg(
        raw_eval_pairs, raw_frame_seq, cfg, dev
    )

    direct_in_mem = isinstance(train_dataset, FastTS25msPairDataset) and dev.type == "cuda"
    if direct_in_mem:
        raw_pool_dev = train_dataset.raw_windows.to(dev)
        n_pool = int(raw_pool_dev.shape[0])
        w_len = int(cfg.window_samples)
        max_shift = max(1, int(raw_pool_dev.shape[-1]) - w_len)
        lo_s = max(1, int(round(cfg.consistency_delta_ms[0] * 50.0)))
        hi_s = min(max_shift, max(lo_s + 1, int(round(cfg.consistency_delta_ms[1] * 50.0))))
        fn_target = ignite_data.fastts_raw_window if cfg.is_raw else ignite_data.elm_envelope
    else:
        loader = DataLoader(
            train_dataset,
            batch_size=min(batch_size, max(1, len(train_dataset))),
            shuffle=True,
            num_workers=num_workers if len(train_dataset) >= batch_size else 0,
            pin_memory=dev.type == "cuda",
            drop_last=len(train_dataset) >= batch_size,
        )
        stream = train_codec._epoch_cycler(loader)

    best_score = float("-inf")
    best_step = 0
    best_gate: dict[str, Any] = {}
    spike.reset_skipped_steps()
    t_start = time.time()

    for step in range(steps):
        if direct_in_mem:
            idx_b = torch.randint(0, n_pool, (batch_size,), device=dev)
            seg_b = raw_pool_dev[idx_b]
            win_a = fn_target(seg_b[:, :, :w_len], cfg)
            if float(cfg.consistency_weight) > 0.0 and max_shift > 1:
                sh = int(torch.randint(lo_s, hi_s + 1, (1,)).item()) if hi_s > lo_s else lo_s
                win_b = fn_target(seg_b[:, :, sh : sh + w_len], cfg)
            else:
                win_b = win_a
        else:
            win_a, win_b = next(stream)
            win_a = win_a.to(dev, non_blocking=True)
            win_b = win_b.to(dev, non_blocking=True)

        g_terms, d_loss = fastts_train._ddp_fastts_train_step(
            gen_adapter,
            codec,
            disc,
            disc,
            opt_g,
            opt_d,
            win_a,
            win_b,
            cfg,
            step,
        )

        is_last = step == steps - 1
        if (step % eval_every == 0) or is_last:
            g = fastts_train.fastts_compute_gate(codec, eval_pairs_dev, frame_seq_dev, cfg)
            g["g_total"] = float(g_terms["total"].detach())
            g["d_loss"] = float(d_loss.detach())
            g["adaptive_weight"] = float(g_terms["adaptive_weight"])
            g["step"] = int(step)
            score = spike.gate_score(
                g,
                recon_floor=cfg.gate_recon_floor,
                hard_min_codes=getattr(cfg, "gate_hard_min_codes", 8),
            )
            g["score"] = float(score)
            is_best = score > best_score
            g["is_best"] = bool(is_best)

            ut = g["utilization"]
            dec = g["decode"]
            elapsed = time.time() - t_start
            extra_str = (
                f"env_nrmse={dec.get('env_nrmse', float('nan')):.3f} "
                f"ac_ratio={dec.get('env_ac_std_ratio', float('nan')):.3f} "
                f"burst={dec.get('env_burst_keep', float('nan')):.3f}"
                if not cfg.is_raw
                else f"nrmse={dec.get('fastts_nrmse', float('nan')):.3f} "
                f"ssim_con={dec.get('fastts_ssim_contrast', float('nan')):.3f} "
                f"std_rat={dec.get('fastts_std_ratio', float('nan')):.3f}"
            )
            log_fn(
                f"[{modality}/arm_{arm.lower()} step={step:5d} {elapsed:5.1f}s] "
                f"stab={g['stability']:.3f} persist={g['persistence']:.3f} "
                f"ncode={ut.get('n_distinct_codes')}/{ut.get('codebook_size')} "
                f"corr={dec.get('envelope_corr', 0.0):.3f} {extra_str} score={score:+.3f}"
            )
            spike._save_checkpoint(out_path, step, codec, opt_g, opt_d, disc, cfg)
            spike._write_gate_json(out_path, step, g)
            if is_best or not best_gate:
                if is_best:
                    best_score = float(score)
                    best_step = int(step)
                best_gate = dict(g)
                if is_best:
                    spike._save_best_checkpoint(out_path, step, score, codec, disc, cfg, g)

    _save_final_aliases(out_path, codec, disc, cfg, best_gate, best_step, best_score)
    ut = best_gate.get("utilization", {})
    dec = best_gate.get("decode", {})
    fc = best_gate.get("forecastability", {})
    summary = spectral_metrics.sanitize_json(
        {
            "modality": modality,
            "arm": arm.upper(),
            "target": cfg.target,
            "n_tok": int(cfg.n_tok),
            "steps": int(steps),
            "best_step": int(best_step),
            "best_score": best_score if math.isfinite(best_score) else None,
            "stability": float(best_gate.get("stability", 0.0)),
            "persistence": float(best_gate.get("persistence", 0.0)),
            "collapsed": bool(ut.get("collapsed", True)),
            "n_distinct_codes": int(ut.get("n_distinct_codes", 0)),
            "codebook_size": int(ut.get("codebook_size", 1000)),
            "frac_codes_used": float(ut.get("frac_codes_used", 0.0)),
            "min_dim_entropy": float(ut.get("min_dim_entropy", 0.0)),
            "envelope_corr": float(dec.get("envelope_corr", 0.0)),
            "margin_transition": float(fc.get("margin_transition", 0.0)),
            "decode": dec,
            "utilization": ut,
        }
    )
    (out_path / "gate.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


# ---------------------------------------------------------------------------
# 5. Checkpoint Loading, Evaluation & Head-to-Head Gate Selection
# ---------------------------------------------------------------------------


def load_spectro_checkpoint(
    ckpt_path: Path | str,
    device: torch.device | str = "cpu",
) -> tuple[SpectroCodec, SpectroCodecConfig, dict[str, Any]]:
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg") or ckpt.get("config")
    if isinstance(cfg, dict):
        cfg = SpectroCodecConfig(
            **{k: v for k, v in cfg.items() if k in SpectroCodecConfig.__dataclass_fields__}
        )
    codec = SpectroCodec(cfg)
    state = ckpt.get("codec") or ckpt.get("model") or ckpt.get("state_dict")
    codec.load_state_dict(state, strict=True)
    codec.eval().to(device)
    return codec, cfg, ckpt


def load_fastts_checkpoint(
    ckpt_path: Path | str,
    device: torch.device | str = "cpu",
) -> tuple[FastTSCodec, FastTSCodecConfig, dict[str, Any]]:
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg") or ckpt.get("config")
    if isinstance(cfg, dict):
        cfg = FastTSCodecConfig(
            **{k: v for k, v in cfg.items() if k in FastTSCodecConfig.__dataclass_fields__}
        )
    codec = FastTSCodec(cfg)
    state = ckpt.get("codec") or ckpt.get("model") or ckpt.get("state_dict")
    codec.load_state_dict(state, strict=True)
    codec.eval().to(device)
    return codec, cfg, ckpt


def destandardize_mirnov_to_log10(
    spec_norm: np.ndarray,
    cfg: SpectroCodecConfig,
) -> np.ndarray:
    """Invert per-(C, F) ``logpow_standardize`` back to ``log10(power)`` for TokEye."""
    arr = np.asarray(spec_norm, dtype=np.float32)
    if getattr(cfg, "logpow_standardize", False) and getattr(cfg, "logpow_freq_mean", None) is not None:
        fm = np.asarray(cfg.logpow_freq_mean, dtype=np.float32)
        fs = np.maximum(
            np.asarray(cfg.logpow_freq_std, dtype=np.float32),
            float(getattr(cfg, "logpow_std_floor", 0.25)),
        )
        return arr * fs[..., None] + fm[..., None]
    return arr


@torch.no_grad()
def evaluate_mirnov_codec_25ms(
    codec: SpectroCodec,
    cfg: SpectroCodecConfig,
    val_pairs: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    frame_seq: torch.Tensor,
    train_specs_ref: np.ndarray,
    *,
    modality: str,
    train_masks_ref: np.ndarray | None = None,
    tokeye_model: Any | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate Mirnov ``SpectroCodec`` on held-out val windows (gate + TokEye F1 + DiagFD)."""
    dev = torch.device(device)
    codec.eval().to(dev)

    eval_pairs_dev = [(a.to(dev), b.to(dev), m.to(dev)) for a, b, m in val_pairs]
    g = spike.compute_gate(codec, eval_pairs_dev, frame_seq.to(dev), cfg)

    recons_list: list[np.ndarray] = []
    truths_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    for sp_a, _, fm_a in eval_pairs_dev:
        out = codec(sp_a)
        recons_list.append(out["recon"].detach().cpu().numpy())
        truths_list.append(sp_a.detach().cpu().numpy())
        masks_list.append(fm_a.detach().cpu().numpy())

    recons = np.concatenate(recons_list, axis=0)
    truths = np.concatenate(truths_list, axis=0)
    masks = np.concatenate(masks_list, axis=0)

    fd_res = spectral_metrics.compute_diag_fd_with_lower_bound(
        recons,
        truths,
        train_specs_ref,
        mask_pred=masks,
        mask_val=masks,
        mask_train=train_masks_ref,
    )
    fd_res["diag_fd_train_vs_recon"] = float(
        spectral_metrics.diag_log_fas_fd(
            train_specs_ref, recons, mask_obs=train_masks_ref, mask_syn=masks
        )
    )
    ssim_chk = spectral_metrics.safe_ms_ssim_check(recons, truths)

    tokeye_metrics: dict[str, float] = {}
    if tokeye_model is not None:
        from . import tokeye25

        t_lp = destandardize_mirnov_to_log10(truths, cfg)
        r_lp = destandardize_mirnov_to_log10(recons, cfg)
        per_win: list[dict[str, float]] = []
        for i in range(t_lp.shape[0]):
            ok_ch = masks[i].mean(axis=-1) > 0.5
            if not ok_ch.any():
                continue
            agree = tokeye25.mode_agreement_25ms(
                tokeye_model,
                t_lp[i][ok_ch],
                r_lp[i][ok_ch],
                is_log10=True,
                has_dc=False,
                device=str(dev),
            )
            if math.isfinite(float(agree.get("f1", float("nan")))):
                per_win.append(agree)
        if per_win:
            for k in (
                "f1",
                "recall",
                "precision",
                "lit_ratio",
                "truth_peak_db",
                "other_peak_db",
            ):
                vals = [float(d[k]) for d in per_win if math.isfinite(float(d.get(k, float("nan"))))]
                if vals:
                    tokeye_metrics[f"tokeye_{k}"] = float(np.mean(vals))
            if "tokeye_truth_peak_db" in tokeye_metrics:
                tokeye_metrics["truth_peak_db"] = tokeye_metrics["tokeye_truth_peak_db"]
            if "tokeye_other_peak_db" in tokeye_metrics:
                tokeye_metrics["other_peak_db"] = tokeye_metrics["tokeye_other_peak_db"]
            if "tokeye_lit_ratio" in tokeye_metrics:
                tokeye_metrics["lit_ratio"] = tokeye_metrics["tokeye_lit_ratio"]

    extra = {**fd_res, **ssim_chk, **tokeye_metrics}
    return _flatten_spectro_gate_summary(modality, g, extra=extra)


def render_envelope_to_50khz(
    env: np.ndarray,
    cfg: FastTSCodecConfig,
    *,
    baseline_level: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministically render Arm (A) ``(B, C, E)`` log1p RMS envelope onto ``(B, C, W)`` 50 kHz."""
    arr = np.asarray(env, dtype=np.float64)
    b, c, e = arr.shape
    pool = int(cfg.pool)
    w = int(cfg.window_samples)
    amp = float(cfg.env_eps) * np.expm1(np.maximum(arr, 0.0))  # (B, C, E)
    # Smoothly interpolate bin RMS envelopes onto the 50 kHz sample grid
    bin_centers = (np.arange(e, dtype=np.float64) + 0.5) * pool
    samp_grid = np.arange(w, dtype=np.float64)
    out = np.zeros((b, c, w), dtype=np.float32)
    for bi in range(b):
        for ch in range(c):
            base = float(baseline_level[bi, ch]) if baseline_level is not None else 0.0
            out[bi, ch] = (base + np.interp(samp_grid, bin_centers, amp[bi, ch])).astype(
                np.float32
            )
    return out


@torch.no_grad()
def evaluate_fastts_code_utilization(
    codec: FastTSCodec,
    cfg: FastTSCodecConfig,
    val_shots: Sequence[int],
    modality: str,
    *,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    n_windows: int = 480,
    seed: int = 4242,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Measure FastTS codebook utilization over ``>= 400`` diverse active val windows."""
    dev = torch.device(device)
    codec.eval().to(dev)
    target_n = max(400, int(n_windows))
    pool, shots_used = extract_fastts_raw_pool(
        val_shots,
        modality,
        cache_v1_dir=cache_v1_dir,
        tail_samples=0,
        windows_per_shot=4,
        max_shots=min(len(val_shots), 300),
        max_windows=target_n,
        workers=8,
        seed=seed,
    )
    fn = ignite_data.fastts_raw_window if cfg.is_raw else ignite_data.elm_envelope
    codes_chunks: list[torch.Tensor] = []
    for lo in range(0, pool.shape[0], 64):
        x_in = fn(pool[lo : lo + 64, :, : cfg.window_samples], cfg).to(dev)
        _, c_q = codec.quantize(codec.encode(x_in))
        codes_chunks.append(c_q.detach().cpu())
    codes_all = torch.cat(codes_chunks, dim=0)  # (N, n_tok, fsq_dim)
    # gate.utilization expects (B, T, n_tok, fsq_dim) or (B, n_tok, fsq_dim)
    ut = ignite_gate.utilization(codes_all.unsqueeze(1), cfg=cfg)
    return {
        "val_n_distinct_codes": int(ut.get("n_distinct_codes", 0)),
        "val_effective_codes": float(ut.get("effective_codes", 0.0)),
        "val_frac_codes_used": float(ut.get("frac_codes_used", 0.0)),
        "val_min_dim_entropy": float(ut.get("min_dim_entropy", 0.0)),
        "val_collapsed": bool(ut.get("collapsed", True)),
        "val_n_windows": int(pool.shape[0]),
        "val_n_tokens": int(pool.shape[0] * cfg.n_tok),
        "val_util_shots": len(shots_used),
    }


@torch.no_grad()
def evaluate_fastts_ab_comparison(
    codec_a: FastTSCodec,
    cfg_a: FastTSCodecConfig,
    codec_b: FastTSCodec,
    cfg_b: FastTSCodecConfig,
    raw_eval_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    raw_frame_seq: torch.Tensor,
    *,
    modality: str,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    physical_units: bool = True,
    val_shots: Sequence[int] | None = None,
    val_util_windows: int = 480,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate Arm (A) and Arm (B) on the exact same held-out val set & select winner."""
    dev = torch.device(device)
    codec_a.eval().to(dev)
    codec_b.eval().to(dev)

    healthy_idx = fastts_data.fastts_healthy_channel_indices(modality)
    masked_eval_pairs = [
        (
            fastts_data.apply_fastts_channel_mask(a, modality),
            fastts_data.apply_fastts_channel_mask(b, modality),
        )
        for a, b in raw_eval_pairs
    ]
    masked_frame_seq = fastts_data.apply_fastts_channel_mask(raw_frame_seq, modality)

    pairs_a, seq_a = _convert_fastts_eval_to_cfg(masked_eval_pairs, masked_frame_seq, cfg_a, dev)
    pairs_b, seq_b = _convert_fastts_eval_to_cfg(masked_eval_pairs, masked_frame_seq, cfg_b, dev)

    gate_a = fastts_train.fastts_compute_gate(codec_a, pairs_a, seq_a, cfg_a)
    gate_b = fastts_train.fastts_compute_gate(codec_b, pairs_b, seq_b, cfg_b)

    # Reconstruct all eval windows for symmetric comparison
    raw_truth_cat = torch.cat([a for a, _ in masked_eval_pairs], dim=0).cpu()  # (N, C, 1250)
    env_truth_cat = ignite_data.elm_envelope(raw_truth_cat, cfg_a)
    env_recon_a = torch.cat([codec_a(a)["recon"].cpu() for a, _ in pairs_a], dim=0)
    raw_recon_b = torch.cat([codec_b(a)["recon"].cpu() for a, _ in pairs_b], dim=0)
    raw_recon_b = fastts_data.apply_fastts_channel_mask(raw_recon_b, modality)
    env_recon_b = ignite_data.elm_envelope(raw_recon_b, cfg_a)

    bits_a = float(cfg_a.n_tok * math.log2(float(cfg_a.codebook_size)))
    bits_b = float(cfg_b.n_tok * math.log2(float(cfg_b.codebook_size)))
    env_metrics_a = ignite_gate.fastts_envelope_metrics(
        env_recon_a[:, healthy_idx, :], env_truth_cat[:, healthy_idx, :], bits=bits_a
    )
    env_metrics_b = ignite_gate.fastts_envelope_metrics(
        env_recon_b[:, healthy_idx, :], env_truth_cat[:, healthy_idx, :], bits=bits_b
    )
    for gx, em in ((gate_a, env_metrics_a), (gate_b, env_metrics_b)):
        dec_x = gx.get("decode")
        if isinstance(dec_x, dict):
            for k, v in em.items():
                if k in dec_x:
                    dec_x[k] = v

    # 50 kHz waveform space (converted to physical units preserving (N, C, 1250) window boundaries)
    truth_50k = fastts_data.apply_fastts_channel_mask(raw_truth_cat.numpy(), modality)
    pred_b_50k = fastts_data.apply_fastts_channel_mask(raw_recon_b.numpy(), modality)
    base_level = np.median(truth_50k, axis=-1)
    pred_a_50k = fastts_data.apply_fastts_channel_mask(
        render_envelope_to_50khz(env_recon_a.numpy(), cfg_a, baseline_level=base_level),
        modality,
    )

    def _window_level_corr(pred_arr: np.ndarray, truth_arr: np.ndarray) -> float:
        p_m = pred_arr.mean(axis=-1).ravel()
        t_m = truth_arr.mean(axis=-1).ravel()
        if p_m.size < 2 or np.std(p_m) <= 1e-12 or np.std(t_m) <= 1e-12:
            return float("nan")
        return float(np.corrcoef(p_m, t_m)[0, 1])

    level_corr_a = _window_level_corr(pred_a_50k[:, healthy_idx, :], truth_50k[:, healthy_idx, :])
    level_corr_b = _window_level_corr(pred_b_50k[:, healthy_idx, :], truth_50k[:, healthy_idx, :])

    def _to_phys_3d(arr: np.ndarray, ch_stats: Any) -> np.ndarray:
        n_w, n_c, n_t = arr.shape
        flat = arr.transpose(1, 0, 2).reshape(n_c, n_w * n_t)
        phys_flat = transform.to_physical(flat, ch_stats)
        return phys_flat.reshape(n_c, n_w, n_t).transpose(1, 0, 2)

    stats_path = Path(cache_v1_dir) / "stats.npz"
    if physical_units and stats_path.is_file():
        sig_name, _ = fastts_data.FASTTS_SIGNALS[modality]
        ch_stats = transform.load_stats(stats_path)[sig_name]
        truth_phys = _to_phys_3d(truth_50k, ch_stats)
        pred_a_phys = _to_phys_3d(pred_a_50k, ch_stats)
        pred_b_phys = _to_phys_3d(pred_b_50k, ch_stats)
    else:
        truth_phys = truth_50k
        pred_a_phys = pred_a_50k
        pred_b_phys = pred_b_50k

    # Impulse suite and intermittency evaluated strictly on healthy channels within (N, C, 1250) windows
    imp_a = impulse_metrics.evaluate_impulse_suite(
        pred_a_phys[:, healthy_idx, :], truth_phys[:, healthy_idx, :]
    )
    imp_b = impulse_metrics.evaluate_impulse_suite(
        pred_b_phys[:, healthy_idx, :], truth_phys[:, healthy_idx, :]
    )
    inter_a = impulse_metrics.intermittency_agreement(
        pred_a_phys[:, healthy_idx, :], truth_phys[:, healthy_idx, :]
    )
    inter_b = impulse_metrics.intermittency_agreement(
        pred_b_phys[:, healthy_idx, :], truth_phys[:, healthy_idx, :]
    )
    inter_std_a = impulse_metrics.intermittency_agreement(
        pred_a_50k[:, healthy_idx, :], truth_50k[:, healthy_idx, :]
    )
    inter_std_b = impulse_metrics.intermittency_agreement(
        pred_b_50k[:, healthy_idx, :], truth_50k[:, healthy_idx, :]
    )

    util_val_a: dict[str, Any] = {}
    util_val_b: dict[str, Any] = {}
    if val_shots is not None and len(val_shots) > 0:
        util_val_a = evaluate_fastts_code_utilization(
            codec_a, cfg_a, val_shots, modality,
            cache_v1_dir=cache_v1_dir, n_windows=val_util_windows, device=dev,
        )
        util_val_b = evaluate_fastts_code_utilization(
            codec_b, cfg_b, val_shots, modality,
            cache_v1_dir=cache_v1_dir, n_windows=val_util_windows, device=dev,
        )

    def _pack_arm(
        arm_name: str,
        cfg_x: FastTSCodecConfig,
        gx: dict[str, Any],
        env_m: dict[str, float],
        imp_m: dict[str, float],
        inter_m: dict[str, Any],
        inter_std_m: dict[str, Any],
        level_corr: float,
        val_util: dict[str, Any],
    ) -> dict[str, Any]:
        ut = gx.get("utilization", {})
        dec = gx.get("decode", {})
        doc: dict[str, Any] = {
            "arm": arm_name,
            "target": cfg_x.target,
            "n_tok": int(cfg_x.n_tok),
            "stability": float(gx.get("stability", 0.0)),
            "persistence": float(gx.get("persistence", 0.0)),
            "collapsed": bool(ut.get("collapsed", True)),
            "n_distinct_codes": int(ut.get("n_distinct_codes", 0)),
            "codebook_size": int(ut.get("codebook_size", 1000)),
            "frac_codes_used": float(ut.get("frac_codes_used", 0.0)),
            "min_dim_entropy": float(ut.get("min_dim_entropy", 0.0)),
            "envelope_corr": float(dec.get("envelope_corr", 0.0)),
            "env_level_corr": float(level_corr),
            "decode": dict(dec),
            "envelope_metrics": dict(env_m),
            "impulse_metrics": dict(imp_m),
            "intermittency": {
                "flatness_f4_log10_mae": inter_m.get("flatness_f4_log10_mae"),
                "median_channel_flatness_f4_log10_mae": inter_m.get(
                    "median_channel_flatness_f4_log10_mae"
                ),
                "s2_log10_mae": inter_m.get("s2_log10_mae"),
                "flatness_f4_mean_ratio": inter_m.get("flatness_f4_mean_ratio"),
                "pred_short_lag_flatness": inter_m.get("pred_short_lag_flatness"),
                "truth_short_lag_flatness": inter_m.get("truth_short_lag_flatness"),
                "pred_median_channel_short_lag_flatness": inter_m.get(
                    "pred_median_channel_short_lag_flatness"
                ),
                "truth_median_channel_short_lag_flatness": inter_m.get(
                    "truth_median_channel_short_lag_flatness"
                ),
                "std_flatness_f4_log10_mae": inter_std_m.get("flatness_f4_log10_mae"),
                "std_median_channel_flatness_f4_log10_mae": inter_std_m.get(
                    "median_channel_flatness_f4_log10_mae"
                ),
                "structure_functions": inter_m.get("structure_functions"),
                "flatness_f4": inter_m.get("flatness_f4"),
            },
        }
        if val_util:
            doc.update(val_util)
        return doc

    arm_a_doc = _pack_arm(
        "A", cfg_a, gate_a, env_metrics_a, imp_a, inter_a, inter_std_a, level_corr_a, util_val_a
    )
    arm_b_doc = _pack_arm(
        "B", cfg_b, gate_b, env_metrics_b, imp_b, inter_b, inter_std_b, level_corr_b, util_val_b
    )
    winner, rationale, scores = select_fastts_winner(arm_a_doc, arm_b_doc)

    return spectral_metrics.sanitize_json(
        {
            "modality": modality,
            "n_eval_windows": int(raw_truth_cat.shape[0]),
            "arm_a": arm_a_doc,
            "arm_b": arm_b_doc,
            "winner": winner,
            "winner_metrics": arm_a_doc if winner == "A" else arm_b_doc,
            "selection_scores": scores,
            "rationale": rationale,
        }
    )


def _finite_or(val: Any, default: float) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _arm_composite_score(arm_doc: Mapping[str, Any]) -> float:
    if bool(arm_doc.get("collapsed", True)) or int(arm_doc.get("n_distinct_codes", 0)) < 8:
        return float("-inf")
    imp = arm_doc.get("impulse_metrics", {})
    env = arm_doc.get("envelope_metrics", {})
    inter = arm_doc.get("intermittency", {})
    dec = arm_doc.get("decode", {})

    pres_f1 = max(0.0, min(1.0, _finite_or(imp.get("burst_presence_f1"), 0.0)))
    time_f1 = max(0.0, min(1.0, _finite_or(imp.get("burst_timing_f1"), 0.0)))
    ssim_con = max(0.0, min(1.0, _finite_or(imp.get("fastts_ssim_contrast"), 0.0)))
    cnt_rat = _finite_or(imp.get("count_ratio_25ms"), 0.0)
    cnt_match = max(0.0, 1.0 - abs(cnt_rat - 1.0)) if cnt_rat > 0.0 else 0.0
    amp99 = _finite_or(imp.get("amp_p99_ratio"), 0.0)
    amp_match = max(0.0, 1.0 - abs(amp99 - 1.0)) if amp99 > 0.0 else 0.0
    f4_err = _finite_or(inter.get("flatness_f4_log10_mae"), 2.0)
    inter_score = 1.0 / (1.0 + max(0.0, f4_err))

    env_nrmse = _finite_or(env.get("env_nrmse"), 1.0)
    env_score = max(0.0, 1.0 - min(1.5, env_nrmse))
    env_ac = _finite_or(env.get("env_ac_std_ratio"), 0.0)
    env_ac_match = max(0.0, 1.0 - abs(env_ac - 1.0))

    util_frac = _finite_or(
        arm_doc.get("val_frac_codes_used"),
        _finite_or(arm_doc.get("frac_codes_used"), 0.0),
    )
    util = min(1.0, util_frac * 2.0)

    # Penalize severe raw waveform nRMSE (> 2.0) and negative DC/level tracking
    nrmse_penalty = 0.0
    if "fastts_nrmse" in dec:
        fn = _finite_or(dec.get("fastts_nrmse"), 1.0)
        if fn > 2.0:
            nrmse_penalty = 0.75 * min(4.0, fn - 2.0)
    level_bonus = 0.0
    if "env_level_corr" in arm_doc:
        elc = _finite_or(arm_doc.get("env_level_corr"), 0.0)
        level_bonus = 0.75 * max(-1.0, min(1.0, elc))

    return (
        2.0 * time_f1
        + 1.5 * pres_f1
        + 1.5 * ssim_con
        + 1.0 * cnt_match
        + 1.0 * amp_match
        + 1.0 * inter_score
        + 1.0 * env_score
        + 0.5 * env_ac_match
        + 0.5 * util
        + level_bonus
        - nrmse_penalty
    )


def select_fastts_winner(
    arm_a_doc: Mapping[str, Any],
    arm_b_doc: Mapping[str, Any],
) -> tuple[str, str, dict[str, Any]]:
    """Deterministically select Arm 'A' or 'B' from quantitative impulse, envelope & utilization metrics."""
    score_a = _arm_composite_score(arm_a_doc)
    score_b = _arm_composite_score(arm_b_doc)

    a_bad = not math.isfinite(score_a)
    b_bad = not math.isfinite(score_b)
    if a_bad and not b_bad:
        winner = "B"
        rationale = "Arm A disqualified (collapsed or <8 distinct codes); Arm B selected."
    elif b_bad and not a_bad:
        winner = "A"
        rationale = "Arm B disqualified (collapsed or <8 distinct codes); Arm A selected."
    elif score_b >= score_a:
        winner = "B"
        rationale = (
            f"Arm B ({score_b:.3f}) >= Arm A ({score_a:.3f}) on composite 50 kHz impulse "
            f"(timing_f1, ssim_contrast, intermittency F4) + envelope fidelity."
        )
    else:
        winner = "A"
        rationale = (
            f"Arm A ({score_a:.3f}) > Arm B ({score_b:.3f}) on composite 50 kHz impulse "
            f"+ envelope fidelity."
        )

    scores = {
        "score_a": score_a if math.isfinite(score_a) else None,
        "score_b": score_b if math.isfinite(score_b) else None,
    }
    return winner, rationale, scores
