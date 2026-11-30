"""TokEye 25 ms (hop=128) spectrogram adapter: 4x mode-mask pooling and stride-4 noise probes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation

from ..port import specquality

MIRNOV_FS: float = 500_000.0
MIRNOV_N_FFT: int = 512
MIRNOV_HOP: int = 128
TOKEYE_POOL_T: int = 4
TOKEYE_DT_COL: float = TOKEYE_POOL_T * MIRNOV_HOP / MIRNOV_FS  # 1.024 ms
AGREE_TOL: int = specquality.AGREE_TOL
MODE_COH: float = specquality.MODE_COH
_RAW_SENTINEL: float = 1e20


def power_stft_hop128(
    raw: np.ndarray,
    *,
    n_fft: int = MIRNOV_N_FFT,
    hop: int = MIRNOV_HOP,
    drop_dc: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute linear STFT power ``|STFT|^2`` at ``hop=128`` and column validity mask.

    Returns ``(power (P, 256, T_128) float32, col_ok (P, T_128) bool)``. Invalid columns
    (any NaN/sentinel in the ``n_fft`` support or all-zero support) are set to ``NaN``
    in ``power``.
    """
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"expected (P, T_raw) or (T_raw,), got {arr.shape}")

    valid_samp = np.isfinite(arr) & (np.abs(arr) < _RAW_SENTINEL)
    x = torch.from_numpy(np.where(valid_samp, arr, 0.0).astype(np.float32))
    invalid_t = torch.from_numpy((~valid_samp).astype(np.float32)).unsqueeze(0)

    win = torch.hann_window(int(n_fft), dtype=torch.float32)
    stft = torch.stft(
        x,
        n_fft=int(n_fft),
        hop_length=int(hop),
        window=win,
        center=True,
        return_complex=True,
    )
    mag2 = stft.abs().pow(2)
    n_bins = int(n_fft) // 2
    if drop_dc:
        mag2 = mag2[:, 1 : 1 + n_bins, :]
    else:
        mag2 = mag2[:, :n_bins, :]

    inv_f = F.max_pool1d(
        invalid_t, kernel_size=int(n_fft), stride=int(hop), padding=int(n_fft) // 2
    ).squeeze(0)
    max_f = F.max_pool1d(
        x.abs().unsqueeze(0),
        kernel_size=int(n_fft),
        stride=int(hop),
        padding=int(n_fft) // 2,
    ).squeeze(0)
    col_ok = ((inv_f < 0.5) & (max_f > 0.0)).numpy()
    n_cols = min(mag2.shape[-1], col_ok.shape[-1])
    power_np = mag2[..., :n_cols].numpy().astype(np.float32)
    col_ok = col_ok[:, :n_cols]
    for p in range(power_np.shape[0]):
        power_np[p, :, ~col_ok[p]] = np.nan
    return power_np, col_ok


def pool_4x_hop128(power_128: np.ndarray, factor: int = TOKEYE_POOL_T) -> np.ndarray:
    """Mean-pool ``(..., F, T_128)`` along time by ``factor`` (default 4 -> 1.024 ms)."""
    arr = np.asarray(power_128, dtype=np.float64)
    k = int(factor)
    n_out = arr.shape[-1] // k
    if n_out < 1:
        raise ValueError(f"time length {arr.shape[-1]} shorter than pool factor {k}")
    blocks = arr[..., : n_out * k].reshape(*arr.shape[:-1], n_out, k)
    fin = np.isfinite(blocks)
    cnt = fin.sum(axis=-1)
    sums = np.where(fin, blocks, 0.0).sum(axis=-1)
    out = np.full(cnt.shape, np.nan, dtype=np.float32)
    np.divide(sums, cnt, out=out, where=cnt > 0, casting="unsafe")
    return out


def _prepend_dummy_dc(power: np.ndarray) -> np.ndarray:
    """Shift DC-dropped ``(256, T)`` bins ``1..256`` so ``[1:]`` keeps bin 1 (0.977 kHz)."""
    return np.concatenate([power[0:1], power[:-1]], axis=0)


def tokeye_input_25ms(
    power_1ms: np.ndarray,
    valid: np.ndarray,
    *,
    has_dc: bool = False,
) -> np.ndarray:
    """Build TokEye U-Net input ``(510, T_1ms)`` safely whether ``power_1ms`` has DC or not."""
    p = np.asarray(power_1ms, dtype=np.float64)
    if not has_dc:
        p = _prepend_dummy_dc(p)
    return specquality.tokeye_input(p, valid)


def score_shot_25ms(
    model: Any,
    raw_signals: Mapping[str, tuple[np.ndarray, float, float]],
    frame_t0: float,
    n_frames: int,
    frame_dt: float = 0.025,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Score raw 500 kHz Mirnov signals at 25 ms.

    Uses 4x-pooled ``hop=128`` columns (1.024 ms) for U-Net coherent/transient masks,
    pickup detection, and ``contrast_db``, while using non-overlapping **stride-4**
    columns (``::4``, equivalent to ``hop=512``) for ``ac1`` / ``coh5`` noise-probe
    classification so overlap correlation does not inflate white-noise ``ac1``.
    """
    out: dict[str, np.ndarray] = {
        "n_frames": np.int64(n_frames),
        "frame_t0": np.float64(frame_t0),
    }
    dt_128 = MIRNOV_HOP / MIRNOV_FS  # 0.256 ms
    for sig, (raw, sig_t0, _sig_dt) in raw_signals.items():
        short = specquality.SHORT.get(sig, sig.split("_")[-2])
        power_128, _ = power_stft_hop128(raw, drop_dc=False)
        power_pool = pool_4x_hop128(power_128, TOKEYE_POOL_T)
        power_stride = power_128[:, :, ::TOKEYE_POOL_T]

        p_cnt, _, t_pool = power_pool.shape
        # Block m averages hop=128 columns [4m..4m+3] centered at 0, 128, 256, 384 samples
        t0_pool = float(sig_t0) + 1.5 * dt_128 - 0.5 * TOKEYE_DT_COL
        fidx_pool = specquality.column_frames(
            t_pool, t0_pool, TOKEYE_DT_COL, frame_t0, frame_dt
        )
        in_plasma_pool = (fidx_pool >= 0) & (fidx_pool < n_frames)

        t_stride = power_stride.shape[-1]
        t0_stride = float(sig_t0) - 0.5 * TOKEYE_DT_COL
        fidx_stride = specquality.column_frames(
            t_stride, t0_stride, TOKEYE_DT_COL, frame_t0, frame_dt
        )
        in_plasma_stride = (fidx_stride >= 0) & (fidx_stride < n_frames)

        rows: dict[str, list[Any]] = {
            k: []
            for k in (
                "coh",
                "tra",
                "valid",
                "pickup_frac",
                "contrast_db",
                "ac1",
                "coh5",
                "n_pickup_rows",
                "band_ac1",
                "band_coh5",
            )
        }
        classes: list[str] = []
        for p in range(p_cnt):
            ps_pool = specquality.score_probe(
                model, power_pool[p], in_plasma_pool, device=device
            )
            valid_stride = specquality.valid_columns(power_stride[p])
            on_stride = valid_stride & in_plasma_stride
            with np.errstate(divide="ignore", invalid="ignore"):
                logp_stride = np.log10(
                    np.maximum(np.where(np.isfinite(power_stride[p]), power_stride[p], 0.0), 1e-30)
                )[1:]
            ac1_s, coh5_s = specquality.band_ac1_coh(logp_stride, on_stride)
            b_ac1_s, b_coh5_s = specquality.band_ac1_coh_per_band(logp_stride, on_stride)

            coh_f = specquality.to_frames(ps_pool.coh, fidx_pool, n_frames)
            tra_f = specquality.to_frames(ps_pool.tra, fidx_pool, n_frames)
            val_f = specquality.to_frames(
                ps_pool.valid.astype(np.float32), fidx_pool, n_frames
            )

            rows["coh"].append(coh_f)
            rows["tra"].append(tra_f)
            rows["valid"].append(val_f)
            rows["pickup_frac"].append(ps_pool.pickup_frac)
            rows["contrast_db"].append(ps_pool.contrast_db)
            rows["ac1"].append(ac1_s)
            rows["coh5"].append(coh5_s)
            rows["n_pickup_rows"].append(int(ps_pool.pickup.sum()))
            rows["band_ac1"].append(b_ac1_s)
            rows["band_coh5"].append(b_coh5_s)

            # Classify probe using stride-4 ac1/coh5
            val_plasma = (
                float(np.nanmean(val_f)) if np.isfinite(val_f).any() else float("nan")
            )
            max_ac1 = float(np.nanmax(b_ac1_s)) if np.isfinite(b_ac1_s).any() else float("nan")
            max_coh5 = (
                float(np.nanmax(b_coh5_s)) if np.isfinite(b_coh5_s).any() else float("nan")
            )
            classes.append(
                specquality.probe_class(
                    val_plasma, max_ac1, max_coh5, coh_frames=coh_f, short=short
                )
            )

        for k, v in rows.items():
            dtype = np.int64 if k == "n_pickup_rows" else np.float32
            out[f"{short}_{k}"] = np.asarray(v, dtype=dtype)
        out[f"{short}_probe_classes"] = np.asarray(classes)
        out[f"{short}_verdict"] = np.bool_(specquality.signal_verdict(classes))
    return out


def _peak_db_from_power(power_1ms: np.ndarray, valid: np.ndarray, rows_keep: np.ndarray) -> float:
    """Median coherent contrast in dB: 99th-percentile over median background power."""
    if not valid.any() or not rows_keep.any():
        return float("nan")
    sub = power_1ms[rows_keep][:, valid]
    fin = sub[np.isfinite(sub) & (sub > 0.0)]
    if fin.size < 16:
        return float("nan")
    hi = float(np.percentile(fin, 99.0))
    med = float(np.median(fin))
    if med <= 0.0 or hi <= 0.0:
        return float("nan")
    return float(10.0 * np.log10(hi / med))


def mode_agreement_25ms(
    model: Any,
    truth: np.ndarray,
    other: np.ndarray,
    *,
    is_log10: bool = True,
    has_dc: bool = False,
    device: str = "cpu",
    tol: int = AGREE_TOL,
) -> dict[str, float]:
    """Compute TokEye mode-mask F1, lit ratio, and peak contrast dB at 25 ms.

    Accepts ``(256, T_128)`` or ``(P, 256, T_128)`` log10-power (or linear power if
    ``is_log10=False``). Pools 4x along time to ``1.024 ms`` before running TokEye.
    """
    t_arr = np.asarray(truth, dtype=np.float64)
    o_arr = np.asarray(other, dtype=np.float64)
    if t_arr.shape != o_arr.shape:
        raise ValueError(f"shape mismatch: truth {t_arr.shape} vs other {o_arr.shape}")
    if t_arr.ndim == 2:
        t_arr = t_arr[None, :, :]
        o_arr = o_arr[None, :, :]
    if t_arr.ndim != 3:
        raise ValueError(f"expected (F, T) or (P, F, T), got {t_arr.shape}")

    if is_log10:
        t_lin = np.power(10.0, np.clip(t_arr, -30.0, 30.0))
        o_lin = np.power(10.0, np.clip(o_arr, -30.0, 30.0))
    else:
        t_lin = t_arr
        o_lin = o_arr

    t_pool = pool_4x_hop128(t_lin, TOKEYE_POOL_T)
    o_pool = pool_4x_hop128(o_lin, TOKEYE_POOL_T)

    per_probe: list[dict[str, float]] = []
    for p in range(t_pool.shape[0]):
        tp = t_pool[p] if has_dc else _prepend_dummy_dc(t_pool[p])
        op = o_pool[p] if has_dc else _prepend_dummy_dc(o_pool[p])
        vt = specquality.valid_columns(tp)
        vo = specquality.valid_columns(op)
        cols = vt & vo
        nan = float("nan")
        rec_d: dict[str, float] = dict(
            recall=nan,
            precision=nan,
            f1=nan,
            truth_lit=nan,
            other_lit=nan,
            lit_ratio=nan,
            truth_peak_db=nan,
            other_peak_db=nan,
            n_cols=int(cols.sum()),
        )
        if cols.sum() >= 4:
            lt = specquality.segment(model, specquality.tokeye_input(tp, vt), device)[0] >= specquality.LIT
            lo = specquality.segment(model, specquality.tokeye_input(op, vo), device)[0] >= specquality.LIT
            rows = ~specquality.pickup_rows(lt, vt, np.ones(lt.shape[1], dtype=bool))
            lt_r, lo_r = lt[rows][:, cols], lo[rows][:, cols]
            st = np.ones((2 * tol + 1, 2 * tol + 1), dtype=bool)
            lt_d = binary_dilation(lt_r, structure=st) if tol > 0 else lt_r
            lo_d = binary_dilation(lo_r, structure=st) if tol > 0 else lo_r
            nt, no = int(lt_r.sum()), int(lo_r.sum())
            rec = float((lt_r & lo_d).sum() / nt) if nt else nan
            pre = float((lo_r & lt_d).sum() / no) if no else nan
            f1 = (
                2.0 * rec * pre / (rec + pre)
                if nt and no and (rec + pre) > 0
                else (0.0 if nt else nan)
            )
            t_lit = float(lt_r.mean())
            o_lit = float(lo_r.mean())
            # Match rows to power bins (F_UP=2)
            rows_p = rows.reshape(-1, specquality.F_UP).all(axis=1)
            rows_p = np.concatenate([[False], rows_p])[: tp.shape[0]]
            rec_d.update(
                recall=rec,
                precision=pre,
                f1=float(f1),
                truth_lit=t_lit,
                other_lit=o_lit,
                lit_ratio=(float(o_lit / t_lit) if t_lit > 0.0 else nan),
                truth_peak_db=_peak_db_from_power(tp, cols, rows_p),
                other_peak_db=_peak_db_from_power(op, cols, rows_p),
            )
        per_probe.append(rec_d)

    if len(per_probe) == 1:
        return per_probe[0]
    keys = per_probe[0].keys()
    agg: dict[str, float] = {}
    for k in keys:
        vals = [d[k] for d in per_probe]
        if k == "n_cols":
            agg[k] = int(sum(vals))
        else:
            fin = [v for v in vals if np.isfinite(v)]
            agg[k] = float(np.mean(fin)) if fin else float("nan")
    return agg
