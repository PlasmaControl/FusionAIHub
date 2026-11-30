"""ELM / impulse evaluation suite for 50 kHz D-alpha and SXR waveforms."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage, signal, stats

from ... import gate as ignite_gate

MAST_FASTTS_FS: float = 50_000.0
SSIM_WIN_50KHZ: int = 85  # 1.70 ms at 50 kHz (exact 5x of 10 kHz win=17)
SSIM_SCALES_50KHZ: tuple[int, ...] = (1, 2, 4)

DEFAULT_SPIKE_LOCAL_K: float = 5.0
DEFAULT_BASELINE_WIN_S: float = 0.005  # 250 samples @ 50 kHz
DEFAULT_MIN_SEP_S: float = 0.0005    # 25 samples @ 50 kHz
DEFAULT_BURST_TOL_MS: float = 2.0


def _to_2d_channels(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return arr[None, :]
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        # (B, C, W) -> concatenate along time per channel or flatten (B*C, W)
        return arr.reshape(-1, arr.shape[-1])
    raise ValueError(f"expected 1D, 2D (C, T), or 3D (B, C, W) array, got {arr.shape}")


def _moving_median_1d(x: np.ndarray, win: int) -> np.ndarray:
    """1D moving median along last axis with finite-sample interpolation."""
    w = max(3, int(win) | 1)
    t = x.shape[-1]
    fin = np.isfinite(x)
    if not fin.any():
        return np.zeros_like(x)
    if fin.all():
        return ndimage.median_filter(x, size=w, mode="nearest")
    idx = np.arange(t)
    filled = np.interp(idx, idx[fin], x[fin])
    return ndimage.median_filter(filled, size=w, mode="nearest")


def _channel_sigma_and_threshold(
    row: np.ndarray,
    *,
    fs: float = MAST_FASTTS_FS,
    baseline_win_s: float = DEFAULT_BASELINE_WIN_S,
    local_k: float = DEFAULT_SPIKE_LOCAL_K,
    abs_floor: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Return ``(baseline (T,), sigma, threshold)`` for one 1D channel."""
    win = max(3, int(round(float(baseline_win_s) * float(fs))))
    baseline = _moving_median_1d(row, win)
    fin = np.isfinite(row)
    if int(fin.sum()) < 4:
        return baseline, 0.0, float(abs_floor or 0.0)
    diffs = np.diff(row[fin])
    med_d = float(np.median(diffs))
    mad_d = float(np.median(np.abs(diffs - med_d)))
    sigma = 1.4826 * mad_d / np.sqrt(2.0)
    row_std = float(np.std(row[fin]))
    thr = max(float(abs_floor or 0.0), float(local_k) * sigma, 0.05 * row_std)
    return baseline, float(sigma), float(thr)


def detect_spikes_1d(
    x: np.ndarray,
    *,
    fs: float = MAST_FASTTS_FS,
    baseline_win_s: float = DEFAULT_BASELINE_WIN_S,
    local_k: float = DEFAULT_SPIKE_LOCAL_K,
    abs_floor: float | Sequence[float] | None = None,
    min_sep_s: float = DEFAULT_MIN_SEP_S,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Detect impulse spikes per channel in a 1D/2D waveform.

    Returns ``(spike_times_s_per_ch, peak_heights_per_ch, baseline (C, T))``.
    """
    arr = _to_2d_channels(x)
    c, t = arr.shape
    min_dist = max(1, int(round(float(min_sep_s) * float(fs))))
    baselines = np.zeros_like(arr, dtype=np.float64)
    times_list: list[np.ndarray] = []
    heights_list: list[np.ndarray] = []

    for ch in range(c):
        row = arr[ch]
        ch_floor = (
            float(abs_floor[ch])
            if isinstance(abs_floor, (Sequence, np.ndarray))
            else abs_floor
        )
        base, _, thr = _channel_sigma_and_threshold(
            row,
            fs=fs,
            baseline_win_s=baseline_win_s,
            local_k=local_k,
            abs_floor=ch_floor,
        )
        baselines[ch] = base
        if thr <= 0.0 or t < 3:
            times_list.append(np.empty(0, dtype=np.float64))
            heights_list.append(np.empty(0, dtype=np.float64))
            continue
        excess = np.where(np.isfinite(row), row - base, -np.inf)
        peaks, _ = signal.find_peaks(excess, height=thr, distance=min_dist)
        times_list.append(peaks.astype(np.float64) / float(fs))
        heights_list.append(excess[peaks].astype(np.float64))
    return times_list, heights_list, baselines


def _truth_thresholds(
    truth_2d: np.ndarray,
    *,
    fs: float,
    baseline_win_s: float,
    local_k: float,
    abs_floor: float | Sequence[float] | None,
) -> list[float]:
    thrs: list[float] = []
    for ch in range(truth_2d.shape[0]):
        ch_floor = (
            float(abs_floor[ch])
            if isinstance(abs_floor, (Sequence, np.ndarray))
            else abs_floor
        )
        _, _, thr = _channel_sigma_and_threshold(
            truth_2d[ch],
            fs=fs,
            baseline_win_s=baseline_win_s,
            local_k=local_k,
            abs_floor=ch_floor,
        )
        thrs.append(thr)
    return thrs


def spike_rate_agreement(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    window_ms: Sequence[int] = (25, 50, 100),
    fs: float = MAST_FASTTS_FS,
    baseline_win_s: float = DEFAULT_BASELINE_WIN_S,
    local_k: float = DEFAULT_SPIKE_LOCAL_K,
    min_sep_s: float = DEFAULT_MIN_SEP_S,
) -> dict[str, float]:
    """Compare spike counts and firing rates across 25–100 ms bins using truth's threshold."""
    p2d = _to_2d_channels(pred)
    t2d = _to_2d_channels(truth)
    if p2d.shape != t2d.shape:
        raise ValueError(f"shape mismatch: pred {p2d.shape} vs truth {t2d.shape}")

    thrs = _truth_thresholds(
        t2d, fs=fs, baseline_win_s=baseline_win_s, local_k=local_k, abs_floor=None
    )
    t_times, _, _ = detect_spikes_1d(
        t2d, fs=fs, baseline_win_s=baseline_win_s, local_k=local_k, abs_floor=thrs, min_sep_s=min_sep_s
    )
    p_times, _, _ = detect_spikes_1d(
        p2d, fs=fs, baseline_win_s=baseline_win_s, local_k=local_k, abs_floor=thrs, min_sep_s=min_sep_s
    )

    t_len = t2d.shape[1]
    dur_s = t_len / float(fs)
    out: dict[str, float] = {}
    for w_ms in window_ms:
        w_s = float(w_ms) / 1000.0
        n_bins = max(1, int(np.floor(dur_s / w_s + 1e-9)))
        edges = np.arange(n_bins + 1, dtype=np.float64) * w_s
        c_p_list = []
        c_t_list = []
        for ch in range(t2d.shape[0]):
            pt = p_times[ch][p_times[ch] < edges[-1]]
            tt = t_times[ch][t_times[ch] < edges[-1]]
            cp, _ = np.histogram(pt, bins=edges)
            ct, _ = np.histogram(tt, bins=edges)
            c_p_list.append(cp.astype(np.float64))
            c_t_list.append(ct.astype(np.float64))
        cp_all = np.concatenate(c_p_list)
        ct_all = np.concatenate(c_t_list)
        rp_all = cp_all / w_s
        rt_all = ct_all / w_s
        out[f"count_mae_{w_ms}ms"] = float(np.mean(np.abs(cp_all - ct_all)))
        out[f"rate_hz_mae_{w_ms}ms"] = float(np.mean(np.abs(rp_all - rt_all)))
        out[f"count_ratio_{w_ms}ms"] = float(cp_all.sum() / max(ct_all.sum(), 1.0))
        if cp_all.size >= 2 and np.std(cp_all) > 0 and np.std(ct_all) > 0:
            out[f"rate_hz_corr_{w_ms}ms"] = float(np.corrcoef(rp_all, rt_all)[0, 1])
        else:
            out[f"rate_hz_corr_{w_ms}ms"] = float("nan")
    return out


def _greedy_match_1d(
    pred_t: np.ndarray, truth_t: np.ndarray, tol_s: float
) -> tuple[int, list[float]]:
    """Greedy 1-to-1 matching between sorted spike times within ``±tol_s``."""
    if pred_t.size == 0 or truth_t.size == 0:
        return 0, []
    p = np.sort(pred_t)
    t = np.sort(truth_t)
    used = np.zeros(p.size, dtype=bool)
    matched = 0
    dts: list[float] = []
    for tv in t:
        diffs = np.abs(p - tv)
        diffs[used] = np.inf
        j = int(np.argmin(diffs))
        if diffs[j] <= tol_s:
            used[j] = True
            matched += 1
            dts.append(float(diffs[j] * 1000.0))
    return matched, dts


def burst_timing_f1(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    tol_ms: float = DEFAULT_BURST_TOL_MS,
    presence_win_ms: int = 25,
    fs: float = MAST_FASTTS_FS,
    baseline_win_s: float = DEFAULT_BASELINE_WIN_S,
    local_k: float = DEFAULT_SPIKE_LOCAL_K,
    min_sep_s: float = DEFAULT_MIN_SEP_S,
) -> dict[str, float]:
    """Event-level burst timing F1 (within ``±tol_ms``) and window-presence F1."""
    p2d = _to_2d_channels(pred)
    t2d = _to_2d_channels(truth)
    if p2d.shape != t2d.shape:
        raise ValueError(f"shape mismatch: pred {p2d.shape} vs truth {t2d.shape}")

    thrs = _truth_thresholds(
        t2d, fs=fs, baseline_win_s=baseline_win_s, local_k=local_k, abs_floor=None
    )
    t_times, _, _ = detect_spikes_1d(
        t2d, fs=fs, baseline_win_s=baseline_win_s, local_k=local_k, abs_floor=thrs, min_sep_s=min_sep_s
    )
    p_times, _, _ = detect_spikes_1d(
        p2d, fs=fs, baseline_win_s=baseline_win_s, local_k=local_k, abs_floor=thrs, min_sep_s=min_sep_s
    )

    tol_s = float(tol_ms) / 1000.0
    tp = 0
    n_pred = 0
    n_truth = 0
    all_dts: list[float] = []
    for ch in range(t2d.shape[0]):
        m, dts = _greedy_match_1d(p_times[ch], t_times[ch], tol_s)
        tp += m
        n_pred += int(p_times[ch].size)
        n_truth += int(t_times[ch].size)
        all_dts.extend(dts)

    prec = float(tp / n_pred) if n_pred > 0 else (1.0 if n_truth == 0 else 0.0)
    rec = float(tp / n_truth) if n_truth > 0 else (1.0 if n_pred == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    # Window presence binary classification
    w_s = float(presence_win_ms) / 1000.0
    dur_s = t2d.shape[1] / float(fs)
    n_bins = max(1, int(np.floor(dur_s / w_s + 1e-9)))
    edges = np.arange(n_bins + 1, dtype=np.float64) * w_s
    pres_tp = 0
    pres_fp = 0
    pres_fn = 0
    for ch in range(t2d.shape[0]):
        cp, _ = np.histogram(p_times[ch][p_times[ch] < edges[-1]], bins=edges)
        ct, _ = np.histogram(t_times[ch][t_times[ch] < edges[-1]], bins=edges)
        bp = cp > 0
        bt = ct > 0
        pres_tp += int((bp & bt).sum())
        pres_fp += int((bp & ~bt).sum())
        pres_fn += int((~bp & bt).sum())
    p_prec = (
        float(pres_tp / (pres_tp + pres_fp))
        if (pres_tp + pres_fp) > 0
        else (1.0 if pres_fn == 0 else 0.0)
    )
    p_rec = (
        float(pres_tp / (pres_tp + pres_fn))
        if (pres_tp + pres_fn) > 0
        else (1.0 if pres_fp == 0 else 0.0)
    )
    p_f1 = (
        2.0 * p_prec * p_rec / (p_prec + p_rec) if (p_prec + p_rec) > 0.0 else 0.0
    )

    return {
        "burst_timing_f1": float(f1),
        "burst_timing_precision": float(prec),
        "burst_timing_recall": float(rec),
        "burst_timing_median_dt_ms": float(np.median(all_dts)) if all_dts else float("nan"),
        "burst_presence_f1": float(p_f1),
        "burst_presence_precision": float(p_prec),
        "burst_presence_recall": float(p_rec),
        "n_truth_spikes": float(n_truth),
        "n_pred_spikes": float(n_pred),
    }


def peak_amplitude_quantile_match(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    quantiles: Sequence[float] = (0.95, 0.99),
    fs: float = MAST_FASTTS_FS,
    baseline_win_s: float = DEFAULT_BASELINE_WIN_S,
    local_k: float = DEFAULT_SPIKE_LOCAL_K,
    min_sep_s: float = DEFAULT_MIN_SEP_S,
) -> dict[str, float]:
    """Compare 95th–99th percentile waveform excess and detected-spike peak distributions."""
    p2d = _to_2d_channels(pred)
    t2d = _to_2d_channels(truth)
    if p2d.shape != t2d.shape:
        raise ValueError(f"shape mismatch: pred {p2d.shape} vs truth {t2d.shape}")

    thrs = _truth_thresholds(
        t2d, fs=fs, baseline_win_s=baseline_win_s, local_k=local_k, abs_floor=None
    )
    _, t_heights, t_base = detect_spikes_1d(
        t2d, fs=fs, baseline_win_s=baseline_win_s, local_k=local_k, abs_floor=thrs, min_sep_s=min_sep_s
    )
    _, p_heights, p_base = detect_spikes_1d(
        p2d, fs=fs, baseline_win_s=baseline_win_s, local_k=local_k, abs_floor=thrs, min_sep_s=min_sep_s
    )

    t_exc = (t2d - t_base)[np.isfinite(t2d)]
    p_exc = (p2d - p_base)[np.isfinite(p2d)]
    out: dict[str, float] = {}
    for q in quantiles:
        tag = f"p{int(round(float(q) * 100))}"
        tq = float(np.quantile(t_exc, q)) if t_exc.size else float("nan")
        pq = float(np.quantile(p_exc, q)) if p_exc.size else float("nan")
        if np.isfinite(tq) and abs(tq) > 1e-12:
            out[f"amp_{tag}_ratio"] = float(pq / tq)
            out[f"amp_{tag}_rel_err"] = float(abs(pq - tq) / abs(tq))
        else:
            out[f"amp_{tag}_ratio"] = float("nan")
            out[f"amp_{tag}_rel_err"] = float("nan")

    th_all = np.concatenate(t_heights) if t_heights else np.empty(0)
    ph_all = np.concatenate(p_heights) if p_heights else np.empty(0)
    if th_all.size >= 5 and ph_all.size >= 5:
        ks_res = stats.ks_2samp(ph_all, th_all)
        out["peak_ks_stat"] = float(ks_res.statistic)
    else:
        out["peak_ks_stat"] = float("nan")

    for q in quantiles:
        tag = f"p{int(round(float(q) * 100))}"
        if th_all.size >= 1 and ph_all.size >= 1:
            tq_s = float(np.quantile(th_all, q))
            pq_s = float(np.quantile(ph_all, q))
            out[f"spike_{tag}_ratio"] = (
                float(pq_s / tq_s) if abs(tq_s) > 1e-12 else float("nan")
            )
        else:
            out[f"spike_{tag}_ratio"] = float("nan")
    return out


def ssim_1d_contrast(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    win: int = SSIM_WIN_50KHZ,
    scales: Sequence[int] = SSIM_SCALES_50KHZ,
    prefix: str = "",
) -> dict[str, float]:
    """1D structural similarity & contrast ratio delegating to ``ignite.gate.fastts_ssim_metrics``."""
    p_arr = np.asarray(pred, dtype=np.float64)
    t_arr = np.asarray(truth, dtype=np.float64)
    if p_arr.ndim == 1:
        p_arr = p_arr[None, None, :]
    elif p_arr.ndim == 2:
        p_arr = p_arr[None, :, :]
    if t_arr.ndim == 1:
        t_arr = t_arr[None, None, :]
    elif t_arr.ndim == 2:
        t_arr = t_arr[None, :, :]
    return ignite_gate.fastts_ssim_metrics(
        p_arr, t_arr, win=int(win), scales=scales, prefix=prefix
    )


def evaluate_impulse_suite(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    fs: float = MAST_FASTTS_FS,
    ssim_win: int = SSIM_WIN_50KHZ,
    window_ms: Sequence[int] = (25, 50, 100),
    tol_ms: float = DEFAULT_BURST_TOL_MS,
) -> dict[str, float]:
    """Run the complete ELM / impulse evaluation suite and return a flat metrics dict."""
    metrics: dict[str, float] = {}
    metrics.update(spike_rate_agreement(pred, truth, window_ms=window_ms, fs=fs))
    metrics.update(burst_timing_f1(pred, truth, tol_ms=tol_ms, fs=fs))
    metrics.update(peak_amplitude_quantile_match(pred, truth, fs=fs))
    metrics.update(ssim_1d_contrast(pred, truth, win=ssim_win))
    return metrics


DEFAULT_INTERMITTENCY_LAGS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)
DEFAULT_INTERMITTENCY_ORDERS: tuple[int, ...] = (2, 4, 6)


def _compute_intermittency_2d(
    arr_2d: np.ndarray,
    clean_lags: list[int],
    clean_orders: list[int],
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Compute structure functions and flatness on a 2D ``(N_rows, T)`` array without crossing rows."""
    structure_functions: dict[str, dict[str, float]] = {
        str(p): {} for p in clean_orders
    }
    flatness_f4: dict[str, float] = {}

    for tau in clean_lags:
        diff = arr_2d[:, tau:] - arr_2d[:, :-tau]
        fin = np.isfinite(diff)
        if not fin.any():
            for p in clean_orders:
                structure_functions[str(p)][str(tau)] = float("nan")
            flatness_f4[str(tau)] = float("nan")
            continue
        abs_d = np.abs(diff[fin])
        s2 = float(np.mean(abs_d ** 2))
        s4 = float(np.mean(abs_d ** 4))
        for p in clean_orders:
            if p == 2:
                structure_functions["2"][str(tau)] = s2
            elif p == 4:
                structure_functions["4"][str(tau)] = s4
            else:
                structure_functions[str(p)][str(tau)] = float(np.mean(abs_d ** p))
        flatness_f4[str(tau)] = float(s4 / (s2 * s2)) if s2 > 1e-24 else float("nan")
    return structure_functions, flatness_f4


def multiscale_intermittency(
    x: np.ndarray,
    *,
    lags: Sequence[int] = DEFAULT_INTERMITTENCY_LAGS,
    orders: Sequence[int] = DEFAULT_INTERMITTENCY_ORDERS,
) -> dict[str, object]:
    """Compute increment structure functions :math:`S_\\tau^{(p)}` and flatness :math:`F_\\tau^{(4)}`.

    Follows Li et al. (2024, *Nature Machine Intelligence*, ``arXiv:2307.08529``):
    ``dx_tau = x[..., tau:] - x[..., :-tau]``,
    ``S_tau^(p) = <|dx_tau|^p>``, and ``F_tau^(4) = S_tau^(4) / (S_tau^(2))^2``.

    When ``x`` is 3D ``(N, C, W)`` (multiple non-contiguous windows), increments are
    computed strictly **within** each contiguous ``W``-sample window (never crossing
    window boundaries), and per-channel median statistics are also reported.
    """
    raw = np.asarray(x, dtype=np.float64)
    arr = _to_2d_channels(raw)  # (N_rows, T) — increments never cross rows/windows
    t_len = arr.shape[-1]
    clean_lags = [int(tau) for tau in lags if 0 < int(tau) < t_len]
    clean_orders = sorted({int(p) for p in orders if int(p) > 0})
    if 2 not in clean_orders:
        clean_orders = sorted({2, *clean_orders})
    if 4 not in clean_orders:
        clean_orders = sorted({4, *clean_orders})

    structure_functions, flatness_f4 = _compute_intermittency_2d(
        arr, clean_lags, clean_orders
    )

    per_channel_flatness_f4: dict[str, float] = {}
    if raw.ndim == 3:
        # raw is (N, C, W): compute per-channel F_tau^(4) within contiguous windows,
        # then take median across channels so one high-gain channel cannot dominate.
        n_ch = raw.shape[1]
        per_ch_f4_list: list[dict[str, float]] = []
        for ch in range(n_ch):
            _, ch_f4 = _compute_intermittency_2d(raw[:, ch, :], clean_lags, clean_orders)
            per_ch_f4_list.append(ch_f4)
        for tau in clean_lags:
            k = str(tau)
            vals = [d[k] for d in per_ch_f4_list if np.isfinite(d[k])]
            per_channel_flatness_f4[k] = float(np.median(vals)) if vals else float("nan")
    else:
        per_channel_flatness_f4 = dict(flatness_f4)

    finite_f4 = [v for v in flatness_f4.values() if np.isfinite(v)]
    short_key = str(clean_lags[0]) if clean_lags else ""
    return {
        "lags": clean_lags,
        "orders": clean_orders,
        "structure_functions": structure_functions,
        "s_tau_p": structure_functions,
        "flatness": flatness_f4,
        "flatness_f4": flatness_f4,
        "f_tau_4": flatness_f4,
        "per_channel_median_flatness_f4": per_channel_flatness_f4,
        "short_lag_flatness": float(flatness_f4[short_key]) if short_key else float("nan"),
        "median_channel_short_lag_flatness": (
            float(per_channel_flatness_f4[short_key]) if short_key else float("nan")
        ),
        "mean_flatness": float(np.mean(finite_f4)) if finite_f4 else float("nan"),
    }


def intermittency_agreement(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    lags: Sequence[int] = DEFAULT_INTERMITTENCY_LAGS,
    orders: Sequence[int] = DEFAULT_INTERMITTENCY_ORDERS,
) -> dict[str, object]:
    """Compare multiscale intermittency (:math:`S_\\tau^{(p)}` and :math:`F_\\tau^{(4)}`) of ``pred`` vs ``truth``."""
    p_raw = np.asarray(pred, dtype=np.float64)
    t_raw = np.asarray(truth, dtype=np.float64)
    if p_raw.shape != t_raw.shape:
        raise ValueError(f"shape mismatch: pred {p_raw.shape} vs truth {t_raw.shape}")

    p_stat = multiscale_intermittency(p_raw, lags=lags, orders=orders)
    t_stat = multiscale_intermittency(t_raw, lags=lags, orders=orders)

    f_p = p_stat["flatness_f4"]
    f_t = t_stat["flatness_f4"]
    f_med_p = p_stat["per_channel_median_flatness_f4"]
    f_med_t = t_stat["per_channel_median_flatness_f4"]
    s2_p = p_stat["structure_functions"]["2"]
    s2_t = t_stat["structure_functions"]["2"]

    f4_log_errs: list[float] = []
    f4_med_log_errs: list[float] = []
    s2_log_errs: list[float] = []
    f4_ratios: list[float] = []
    for tau in t_stat["lags"]:  # type: ignore[attr-defined]
        key = str(tau)
        vp, vt = float(f_p[key]), float(f_t[key])  # type: ignore[index]
        if np.isfinite(vp) and np.isfinite(vt) and vp > 0.0 and vt > 0.0:
            f4_log_errs.append(abs(float(np.log10(vp / vt))))
            f4_ratios.append(vp / vt)
        mp, mt = float(f_med_p[key]), float(f_med_t[key])  # type: ignore[index]
        if np.isfinite(mp) and np.isfinite(mt) and mp > 0.0 and mt > 0.0:
            f4_med_log_errs.append(abs(float(np.log10(mp / mt))))
        sp, st = float(s2_p[key]), float(s2_t[key])  # type: ignore[index]
        if np.isfinite(sp) and np.isfinite(st) and sp > 0.0 and st > 0.0:
            s2_log_errs.append(abs(float(np.log10(sp / st))))

    return {
        "lags": t_stat["lags"],
        "orders": t_stat["orders"],
        "structure_functions": p_stat["structure_functions"],
        "s_tau_p": p_stat["structure_functions"],
        "flatness": p_stat["flatness_f4"],
        "flatness_f4": p_stat["flatness_f4"],
        "f_tau_4": p_stat["flatness_f4"],
        "per_channel_median_flatness_f4": p_stat["per_channel_median_flatness_f4"],
        "truth_structure_functions": t_stat["structure_functions"],
        "truth_flatness_f4": t_stat["flatness_f4"],
        "truth_per_channel_median_flatness_f4": t_stat["per_channel_median_flatness_f4"],
        "flatness_f4_log10_mae": float(np.mean(f4_log_errs)) if f4_log_errs else float("nan"),
        "median_channel_flatness_f4_log10_mae": (
            float(np.mean(f4_med_log_errs)) if f4_med_log_errs else float("nan")
        ),
        "s2_log10_mae": float(np.mean(s2_log_errs)) if s2_log_errs else float("nan"),
        "flatness_f4_mean_ratio": float(np.mean(f4_ratios)) if f4_ratios else float("nan"),
        "pred_short_lag_flatness": float(p_stat["short_lag_flatness"]),  # type: ignore[arg-type]
        "truth_short_lag_flatness": float(t_stat["short_lag_flatness"]),  # type: ignore[arg-type]
        "pred_median_channel_short_lag_flatness": float(
            p_stat["median_channel_short_lag_flatness"]  # type: ignore[arg-type]
        ),
        "truth_median_channel_short_lag_flatness": float(
            t_stat["median_channel_short_lag_flatness"]  # type: ignore[arg-type]
        ),
    }
