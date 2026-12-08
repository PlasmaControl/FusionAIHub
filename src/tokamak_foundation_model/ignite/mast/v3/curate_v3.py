"""Combined 5 ms TokEye mode-active + D-alpha ELM-active window curation & oversampling for MAST v3."""

from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import os
import warnings
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .. import cache

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning)
    from ..v2 import impulse_metrics
from . import (
    fastts_data_v3,
    frame_cache,
    mirnov_data_v3,
    phase_a_codecs,
    timebase,
)

DEFAULT_MODE_COH: float = 0.02
DEFAULT_CC_MAX_PICKUP_FRAC_V3: float = mirnov_data_v3.MIRNOV_CC_MAX_PICKUP_FRAC_V3  # 0.05
DEFAULT_PROM_PERCENTILE: float = 75.0
DEFAULT_SIGMA_MULT: float = 5.0


def _map_tokeye_5ms_to_v3_frames(
    scores_npz_path: Path,
    shot_id: int,
    window_t0: float,
    n_live: int,
    tokeye_audit: Mapping[str, Mapping[int, Mapping[str, Any]]],
    *,
    cc_max_pickup_frac: float = DEFAULT_CC_MAX_PICKUP_FRAC_V3,
) -> np.ndarray:
    """Map 5 ms TokEye ``scores_v2`` coherent mode activity directly onto v3 5 ms frames."""
    out = np.zeros(int(n_live), dtype=np.float32)
    if n_live <= 0 or not scores_npz_path.is_file():
        return out

    with np.load(scores_npz_path, allow_pickle=False) as z:
        if "frame_t0" not in z or "n_frames" not in z:
            return out
        t0_5 = float(np.asarray(z["frame_t0"]).reshape(()))
        n_f5 = int(np.asarray(z["n_frames"]).reshape(()))
        if n_f5 <= 0 or not math.isfinite(t0_5):
            return out

        ts_5 = t0_5 + (np.arange(n_f5, dtype=np.float64) + 0.5) * timebase.DT_FRAME_S
        f5 = timebase.map_timestamps_to_frames(
            ts_5, float(window_t0), dt_frame=timebase.DT_FRAME_S
        )
        in_win = (f5 >= 0) & (f5 < int(n_live))
        if not bool(in_win.any()):
            return out

        for short, mod in (("omv", "mirnov_omv"), ("cc", "mirnov_cc")):
            key = f"{short}_coh"
            if key not in z:
                continue
            info = tokeye_audit.get(mod, {}).get(int(shot_id))
            keep, p_ok = mirnov_data_v3.select_clean_probe_mask(
                mod, info, cc_max_pickup_frac=cc_max_pickup_frac
            )
            if info is None or not keep:
                continue
            coh = np.asarray(z[key], dtype=np.float64)
            if coh.ndim != 2 or coh.shape[0] < 3 or coh.shape[1] < n_f5:
                continue
            sel = coh[:3, :n_f5][np.asarray(p_ok[:3], dtype=bool)]
            fin = np.isfinite(sel)
            cnt = fin.sum(axis=0)
            mean_5 = np.zeros(n_f5, dtype=np.float64)
            np.divide(np.where(fin, sel, 0.0).sum(axis=0), cnt, out=mean_5, where=cnt > 0)
            mean_5 = np.where(cnt > 0, np.maximum(mean_5, 0.0), 0.0)

            idx_5 = np.flatnonzero(in_win)
            np.maximum.at(out, f5[idx_5], mean_5[idx_5].astype(np.float32))
    return out


def _frame_dalpha_prom_and_sigma_5ms(
    frames: np.ndarray, valid_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-5ms-frame D-alpha ``(p99.5 - median)`` prominence and diff-MAD sigma."""
    n_f, n_ch, _ = frames.shape
    prom = np.zeros(n_f, dtype=np.float64)
    mad_sig = np.full(n_f, np.nan, dtype=np.float64)
    for f in range(n_f):
        ch_proms: list[float] = []
        ch_sigs: list[float] = []
        for ch in range(n_ch):
            m = valid_mask[f, ch]
            if int(m.sum()) < 8:
                continue
            row = frames[f, ch, m].astype(np.float64)
            ch_proms.append(max(0.0, float(np.percentile(row, 99.5)) - float(np.median(row))))
            diffs = np.diff(row)
            med_d = float(np.median(diffs))
            mad_d = float(np.median(np.abs(diffs - med_d)))
            sig = 1.4826 * mad_d / math.sqrt(2.0)
            if math.isfinite(sig) and sig > 0.0:
                ch_sigs.append(sig)
        if ch_proms:
            prom[f] = max(ch_proms)
        if ch_sigs:
            mad_sig[f] = float(np.median(ch_sigs))
    return prom, mad_sig


def _pass1_shot_worker(
    task: tuple[Any, ...],
) -> tuple[int, float, int, int, np.ndarray, np.ndarray, np.ndarray] | None:
    shot_id, cache_dir_str, cache_v1_str, scores_dir_str, tokeye_audit, cc_max_pickup = task
    pt_path = Path(cache_dir_str) / f"{int(shot_id)}.pt"
    if not pt_path.is_file():
        return None
    entry = torch.load(pt_path, map_location="cpu", weights_only=False)
    n_live = int(entry["n_live"])
    n_frames = int(entry["n_frames"])
    window_t0 = float(entry["t0_s"])
    if n_live <= 0:
        return None

    scores_npz = Path(scores_dir_str) / "shots" / f"{int(shot_id)}.npz"
    tokeye_mode = _map_tokeye_5ms_to_v3_frames(
        scores_npz,
        int(shot_id),
        window_t0,
        n_live,
        tokeye_audit,
        cc_max_pickup_frac=cc_max_pickup,
    )

    h5_path = Path(cache_v1_str) / "shots" / f"{int(shot_id)}.h5"
    sig_name, _ = fastts_data_v3.FASTTS_SIGNALS["dalpha"]
    prom = np.zeros(n_live, dtype=np.float64)
    mad_sig = np.full(n_live, np.nan, dtype=np.float64)
    if h5_path.is_file():
        sd = cache.read_shot(h5_path, [sig_name])
        cs = sd.get(sig_name)
        if cs is not None and cs.values.shape[-1] > 0:
            frames, vmask = fastts_data_v3.extract_fastts_frames_5ms(
                cs.values, float(cs.t0), float(cs.dt), window_t0, n_live
            )
            prom, mad_sig = _frame_dalpha_prom_and_sigma_5ms(frames, vmask)
    return int(shot_id), window_t0, n_live, n_frames, tokeye_mode, prom, mad_sig


def _pass2_spikes_worker(task: tuple[Any, ...]) -> tuple[int, np.ndarray]:
    shot_id, window_t0, n_live, cache_v1_str, abs_floor = task
    h5_path = Path(cache_v1_str) / "shots" / f"{int(shot_id)}.h5"
    spike_counts = np.zeros(n_live, dtype=np.int64)
    if not h5_path.is_file():
        return int(shot_id), spike_counts

    sig_name, _ = fastts_data_v3.FASTTS_SIGNALS["dalpha"]
    sd = cache.read_shot(h5_path, [sig_name])
    cs = sd.get(sig_name)
    if cs is None or cs.values.shape[-1] == 0:
        return int(shot_id), spike_counts

    frames, vmask = fastts_data_v3.extract_fastts_frames_5ms(
        cs.values, float(cs.t0), float(cs.dt), float(window_t0), int(n_live)
    )
    for f in range(int(n_live)):
        if not bool(vmask[f].any()):
            continue
        x_f = frames[f].astype(np.float64)
        x_f[~vmask[f]] = np.nan
        _, heights, _ = impulse_metrics.detect_spikes_1d(x_f, abs_floor=float(abs_floor))
        spike_counts[f] = int(sum(int(h.size) for h in heights))
    return int(shot_id), spike_counts


def compute_window_activity_5ms(
    shot_id: int,
    *,
    n_live: int,
    n_frames: int,
    tokeye_mode: np.ndarray,
    dalpha_prom: np.ndarray,
    dalpha_spikes: np.ndarray,
    prom_thresh: float,
    mode_coh: float = DEFAULT_MODE_COH,
    win: int = timebase.TRAIN_FRAMES,
    k0_seed: int = timebase.K0_SEED_DEFAULT,
    stride: int = 5,
    min_tokeye_frames: int = 5,
    min_elm_frames: int = 2,
    tokeye_factor: int = 1,
    elm_factor: int = 1,
) -> list[dict[str, Any]]:
    """Score 5 ms training windows (``win=80`` = 400 ms, default stride 25 ms) on predicted live frames."""
    n_l = int(n_live)
    n_f = int(n_frames)
    if n_f < int(win) or n_l <= 0:
        return []

    tok_arr = np.asarray(tokeye_mode, dtype=np.float64)[:n_l]
    prom_arr = np.asarray(dalpha_prom, dtype=np.float64)[:n_l]
    spk_arr = np.asarray(dalpha_spikes, dtype=np.int64)[:n_l]

    tok_active_f = tok_arr >= float(mode_coh)
    elm_active_f = (prom_arr >= float(prom_thresh)) & (spk_arr >= 1)

    rows: list[dict[str, Any]] = []
    step = max(1, int(stride))
    for start in range(0, n_f - int(win) + 1, step):
        pred_lo = start + int(k0_seed)
        pred_hi = min(start + int(win), n_l)
        if pred_lo >= pred_hi:
            pred_lo = start
            pred_hi = n_l
        n_pred_live = max(0, pred_hi - pred_lo)
        if n_pred_live <= 0:
            continue

        tok_cnt = int(tok_active_f[pred_lo:pred_hi].sum())
        elm_cnt = int(elm_active_f[pred_lo:pred_hi].sum())
        tok_req = min(int(min_tokeye_frames), max(1, n_pred_live))
        tok_flag = tok_cnt >= tok_req
        elm_flag = elm_cnt >= int(min_elm_frames)
        repeat = (int(tokeye_factor) if tok_flag else 0) + (int(elm_factor) if elm_flag else 0)

        rows.append(
            {
                "shot": int(shot_id),
                "start": int(start),
                "n_live": int(n_l),
                "tokeye_active": bool(tok_flag),
                "tokeye_active_frames": int(tok_cnt),
                "tokeye_score": float(tok_arr[pred_lo:pred_hi].mean()),
                "elm_active": bool(elm_flag),
                "elm_active_frames": int(elm_cnt),
                "dalpha_elm_score": float(prom_arr[pred_lo:pred_hi].max()),
                "repeat_factor": int(repeat),
            }
        )
    return rows


def build_oversample_index_v3(
    cache_dir: Path | str,
    *,
    splits: Mapping[str, Sequence[int]] | None = None,
    train_shots: Sequence[int] | None = None,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    tokeye_scores_dir: Path | str = phase_a_codecs.DEFAULT_TOKEYE_SCORES_DIR,
    mode_coh: float = DEFAULT_MODE_COH,
    cc_max_pickup_frac: float = DEFAULT_CC_MAX_PICKUP_FRAC_V3,
    prom_percentile: float = DEFAULT_PROM_PERCENTILE,
    sigma_mult: float = DEFAULT_SIGMA_MULT,
    win: int = timebase.TRAIN_FRAMES,
    k0_seed: int = timebase.K0_SEED_DEFAULT,
    stride: int = 5,
    min_tokeye_frames: int = 5,
    min_elm_frames: int = 2,
    tokeye_factor: int = 1,
    elm_factor: int = 1,
    workers: int = 32,
    write_outputs: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build combined 5 ms TokEye + D-alpha ELM oversampling index strictly on ``train`` split."""
    cdir = Path(cache_dir)
    if splits is None:
        splits_path = cdir / "splits.json"
        if splits_path.is_file():
            splits = json.loads(splits_path.read_text(encoding="utf-8"))
        else:
            splits = timebase.load_splits(cache_v1_dir)

    train_split_set = {int(s) for s in splits["train"]}
    val_set = {int(s) for s in splits["val"]}
    test_set = {int(s) for s in splits["test"]}
    forbidden = val_set | test_set
    if not train_split_set.isdisjoint(forbidden):
        raise ValueError("splits train overlaps val/test")

    if train_shots is None:
        cand_train = sorted(train_split_set)
    else:
        cand_train = sorted(int(s) for s in train_shots)
        leaked = set(cand_train) & forbidden
        if leaked:
            raise ValueError(
                f"Refusing to build oversample index with val/test shots: {sorted(leaked)[:10]}"
            )
        outside = set(cand_train) - train_split_set
        if outside:
            raise ValueError(
                f"train_shots contains shots not in splits['train']: {sorted(outside)[:10]}"
            )

    tokeye_audit = phase_a_codecs.load_tokeye_audit(tokeye_scores_dir)
    pass1_tasks = [
        (s, str(cdir), str(cache_v1_dir), str(tokeye_scores_dir), tokeye_audit, float(cc_max_pickup_frac))
        for s in cand_train
    ]

    shot_records: list[tuple[int, float, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    if int(workers) > 1 and len(pass1_tasks) > 16:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(workers), len(pass1_tasks)), mp_context=ctx
        ) as ex:
            for rec in ex.map(_pass1_shot_worker, pass1_tasks, chunksize=32):
                if rec is not None:
                    shot_records.append(rec)
    else:
        for t in pass1_tasks:
            rec = _pass1_shot_worker(t)
            if rec is not None:
                shot_records.append(rec)

    if not shot_records:
        raise RuntimeError(f"build_oversample_index_v3: no cached train shots found under {cdir}")

    all_sigmas = np.concatenate(
        [rec[6][np.isfinite(rec[6])] for rec in shot_records if np.isfinite(rec[6]).any()]
    )
    all_proms = np.concatenate([rec[5] for rec in shot_records])
    if all_sigmas.size == 0 or all_proms.size == 0:
        raise RuntimeError("build_oversample_index_v3: no valid D-alpha frames in train split")

    train_sigma_med = float(np.median(all_sigmas))
    abs_floor = float(sigma_mult) * train_sigma_med
    train_prom_thresh = float(np.percentile(all_proms, float(prom_percentile)))

    pass2_tasks = [(rec[0], rec[1], rec[2], str(cache_v1_dir), abs_floor) for rec in shot_records]
    spikes_by_shot: dict[int, np.ndarray] = {}
    if int(workers) > 1 and len(pass2_tasks) > 16:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(workers), len(pass2_tasks)), mp_context=ctx
        ) as ex:
            for sid, spk in ex.map(_pass2_spikes_worker, pass2_tasks, chunksize=32):
                spikes_by_shot[sid] = spk
    else:
        for t in pass2_tasks:
            sid, spk = _pass2_spikes_worker(t)
            spikes_by_shot[sid] = spk

    all_rows: list[dict[str, Any]] = []
    n_windows_total = 0
    for sid, _, n_live, n_frames, tok_mode, prom, _ in shot_records:
        rows = compute_window_activity_5ms(
            sid,
            n_live=n_live,
            n_frames=n_frames,
            tokeye_mode=tok_mode,
            dalpha_prom=prom,
            dalpha_spikes=spikes_by_shot[sid],
            prom_thresh=train_prom_thresh,
            mode_coh=mode_coh,
            win=win,
            k0_seed=k0_seed,
            stride=stride,
            min_tokeye_frames=min_tokeye_frames,
            min_elm_frames=min_elm_frames,
            tokeye_factor=tokeye_factor,
            elm_factor=elm_factor,
        )
        n_windows_total += len(rows)
        for r in rows:
            if int(r["repeat_factor"]) > 0:
                all_rows.append(r)

    cols = [
        "shot",
        "start",
        "n_live",
        "tokeye_active",
        "tokeye_active_frames",
        "tokeye_score",
        "elm_active",
        "elm_active_frames",
        "dalpha_elm_score",
        "repeat_factor",
    ]
    df = pd.DataFrame(all_rows, columns=cols) if all_rows else pd.DataFrame(columns=cols)
    if not df.empty:
        emitted_shots = {int(s) for s in df["shot"].unique()}
        if not emitted_shots.issubset(train_split_set) or not emitted_shots.isdisjoint(forbidden):
            raise AssertionError("Oversample index leaked non-train shots")

    stats: dict[str, Any] = {
        "split": "train",
        "dt_s": timebase.DT_FRAME_S,
        "win_frames": int(win),
        "stride_frames": int(stride),
        "n_train_shots": int(len(shot_records)),
        "n_windows_total": int(n_windows_total),
        "n_windows_oversampled": int(len(df)),
        "n_tokeye_active_windows": int(df["tokeye_active"].sum()) if not df.empty else 0,
        "n_elm_active_windows": int(df["elm_active"].sum()) if not df.empty else 0,
        "n_both_active_windows": int((df["tokeye_active"] & df["elm_active"]).sum()) if not df.empty else 0,
        "total_extra_windows": int(df["repeat_factor"].sum()) if not df.empty else 0,
        "train_sigma_med": train_sigma_med,
        "abs_floor": abs_floor,
        "train_prom_thresh": train_prom_thresh,
        "prom_percentile": float(prom_percentile),
        "mode_coh": float(mode_coh),
        "cc_max_pickup_frac": float(cc_max_pickup_frac),
    }

    if write_outputs:
        pq_path = cdir / "tokeye_elm_oversample_v3.parquet"
        tmp_pq = pq_path.with_name(f"{pq_path.name}.{os.getpid()}.tmp.parquet")
        try:
            df.to_parquet(tmp_pq, index=False)
            os.replace(tmp_pq, pq_path)
        finally:
            tmp_pq.unlink(missing_ok=True)
        frame_cache.save_json_atomic(stats, cdir / "oversample_stats_v3.json", indent=2)

    return df, stats


def load_oversample_windows_v3(
    parquet_path: Path | str,
    train_shots: Iterable[int | str],
    *,
    tokeye_factor: int | None = None,
    elm_factor: int | None = None,
) -> dict[str, list[tuple[int, int]]]:
    """Load ``{shot_str: [(start, repeat_factor), ...]}`` strictly restricted to ``train_shots``."""
    train_set = {str(int(s)) for s in train_shots}
    df = pd.read_parquet(Path(parquet_path))
    out: dict[str, list[tuple[int, int]]] = {}
    if df.empty:
        return out
    for row in df.itertuples(index=False):
        shot_s = str(int(row.shot))
        if shot_s not in train_set:
            continue
        if tokeye_factor is None and elm_factor is None:
            rep = int(row.repeat_factor)
        else:
            tf = int(tokeye_factor or 0)
            ef = int(elm_factor or 0)
            rep = (tf if bool(row.tokeye_active) else 0) + (ef if bool(row.elm_active) else 0)
        if rep > 0:
            out.setdefault(shot_s, []).append((int(row.start), rep))
    return out
