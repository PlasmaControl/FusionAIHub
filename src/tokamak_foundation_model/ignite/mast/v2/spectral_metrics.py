"""Section 5.3 spectral evaluation metrics (6-metric dashboard, DiagFD, JTFS-KAD, PRDC, CRPS, VS-0.5)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ... import gate as ignite_gate


def sanitize_json(obj: Any) -> Any:
    """Recursively convert tensors/ndarrays and replace non-finite floats with ``None``."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return sanitize_json(obj.detach().cpu().tolist())
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def _channel_freq_stats(
    specs: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-(channel, freq) mean and std over valid ``(N, T)`` spectrogram columns."""
    arr = np.asarray(specs, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    if arr.ndim != 4:
        raise ValueError(f"expected (N, C, F, T) or (N, F, T) spectrogram array, got {arr.shape}")
    n, c, f, t = arr.shape
    if mask is None:
        m_bct = np.ones((n, c, t), dtype=bool)
    else:
        m = np.asarray(mask)
        if m.ndim == 2 and m.shape == (n, c) and (c > 1 or t == 1):
            m_bct = np.broadcast_to((m > 0.5)[:, :, None], (n, c, t))
        elif m.ndim == 2 and m.shape == (n, t):
            m_bct = np.broadcast_to((m > 0.5)[:, None, :], (n, c, t))
        elif m.ndim == 3 and m.shape == (n, c, t):
            m_bct = m > 0.5
        else:
            raise ValueError(f"mask shape {m.shape} incompatible with specs shape {arr.shape}")

    mu = np.zeros((c, f), dtype=np.float64)
    sd = np.zeros((c, f), dtype=np.float64)
    valid_ch = np.zeros(c, dtype=bool)
    for ch in range(c):
        col_mask = m_bct[:, ch, :]  # (N, T)
        if not col_mask.any():
            continue
        # Transpose to (F, N, T) then index columns by (N, T) mask -> (F, M)
        vals = arr[:, ch, :, :].transpose(1, 0, 2)[:, col_mask]
        fin = np.isfinite(vals).all(axis=0)
        vals = vals[:, fin]
        if vals.shape[1] < 2:
            continue
        mu[ch] = vals.mean(axis=1)
        sd[ch] = vals.std(axis=1)
        valid_ch[ch] = True
    return mu, sd, valid_ch


def diag_log_fas_fd(
    obs: np.ndarray,
    syn: np.ndarray,
    *,
    mask_obs: np.ndarray | None = None,
    mask_syn: np.ndarray | None = None,
) -> float:
    """Diagonal Log-FAS Fréchet Distance (Palgunadi et al. 2025, HighFEM Eq. 14).

    Computes ``||mu_obs - mu_syn||_2^2 + ||sigma_obs - sigma_syn||_2^2`` across
    frequency bins per channel, averaged over channels valid in both ``obs`` and ``syn``.
    """
    mu_o, sd_o, ok_o = _channel_freq_stats(obs, mask_obs)
    mu_s, sd_s, ok_s = _channel_freq_stats(syn, mask_syn)
    if mu_o.shape != mu_s.shape:
        raise ValueError(f"channel/freq mismatch: obs {mu_o.shape} vs syn {mu_s.shape}")
    both = ok_o & ok_s
    if not both.any():
        return float("nan")
    per_ch = [
        float(np.sum((mu_o[ch] - mu_s[ch]) ** 2) + np.sum((sd_o[ch] - sd_s[ch]) ** 2))
        for ch in np.flatnonzero(both)
    ]
    return float(np.mean(per_ch))


def compute_diag_fd_with_lower_bound(
    pred_specs: np.ndarray,
    val_specs: np.ndarray,
    train_specs: np.ndarray,
    *,
    mask_pred: np.ndarray | None = None,
    mask_val: np.ndarray | None = None,
    mask_train: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute ``diag_fd`` (val vs pred) anchored to real ``diag_fd_lower_bound`` (train vs val)."""
    fd_model = diag_log_fas_fd(val_specs, pred_specs, mask_obs=mask_val, mask_syn=mask_pred)
    fd_bound = diag_log_fas_fd(train_specs, val_specs, mask_obs=mask_train, mask_syn=mask_val)
    ratio = (
        float(fd_model / fd_bound)
        if np.isfinite(fd_model) and np.isfinite(fd_bound) and fd_bound > 1e-12
        else float("nan")
    )
    return {
        "diag_fd": float(fd_model),
        "diag_log_fas_fd": float(fd_model),
        "diag_fd_lower_bound": float(fd_bound),
        "diag_fd_over_bound": ratio,
    }


def safe_ms_ssim_check(
    recon: np.ndarray,
    target: np.ndarray,
    *,
    win: int = 7,
    scales: tuple[int, ...] = (1, 2, 4),
) -> dict[str, Any]:
    """Report ``gate.ms_ssim`` alongside explicit signed/dark-floor pathology flags.

    Per Nilsson & Akenine-Möller (2020), signed z-scored spectrograms and sparse
    noise-floor regions cause MS-SSIM luminance/floor distortion; this reports both
    raw ``ms_ssim`` and non-negative shifted ``ms_ssim_nonneg`` as diagnostic checks
    (never as a standalone ranking metric).
    """
    r = np.asarray(recon, dtype=np.float32)
    t = np.asarray(target, dtype=np.float32)
    raw_val = float(ignite_gate.ms_ssim(r, t, win=win, scales=scales)["ms_ssim"])
    shift = float(min(float(np.nanmin(t)), float(np.nanmin(r))))
    r_pos = r - shift
    t_pos = t - shift
    nonneg_val = float(ignite_gate.ms_ssim(r_pos, t_pos, win=win, scales=scales)["ms_ssim"])
    return {
        "ms_ssim": raw_val,
        "ms_ssim_nonneg": nonneg_val,
        "signed_input_detected": bool(float(np.nanmin(t)) < 0.0 or float(np.nanmin(r)) < 0.0),
    }


def _ensure_ncft(arr: np.ndarray, name: str = "specs") -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 3:
        return a[:, None, :, :]
    if a.ndim == 4:
        return a
    raise ValueError(f"expected (N, C, F, T) or (N, F, T) for {name}, got {a.shape}")


def _valid_nc_mask(arr_ncft: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    n, c, _, t = arr_ncft.shape
    if mask is None:
        return np.ones((n, c), dtype=bool)
    m = np.asarray(mask)
    if m.ndim == 2 and m.shape == (n, c):
        return m > 0.5
    if m.ndim == 2 and m.shape == (n, t):
        return np.broadcast_to((m.mean(axis=1) >= 0.5)[:, None], (n, c))
    if m.ndim == 3 and m.shape == (n, c, t):
        return m.mean(axis=-1) >= 0.5
    raise ValueError(f"mask shape {m.shape} incompatible with specs shape {arr_ncft.shape}")


def amplitude_spread_ratio(
    obs: np.ndarray,
    syn: np.ndarray,
    *,
    mask_obs: np.ndarray | None = None,
    mask_syn: np.ndarray | None = None,
) -> float:
    """Mean per-(channel, freq) std ratio ``sd_syn / sd_obs`` (ideal 1.0)."""
    _, sd_o, ok_o = _channel_freq_stats(obs, mask_obs)
    _, sd_s, ok_s = _channel_freq_stats(syn, mask_syn)
    if sd_o.shape != sd_s.shape:
        raise ValueError(f"channel/freq mismatch: obs {sd_o.shape} vs syn {sd_s.shape}")
    both = ok_o & ok_s
    if not both.any():
        return float("nan")
    ratios: list[float] = []
    for ch in np.flatnonzero(both):
        valid_f = np.isfinite(sd_o[ch]) & np.isfinite(sd_s[ch]) & (sd_o[ch] > 1e-8)
        if valid_f.any():
            ratios.append(float(np.mean(sd_s[ch, valid_f] / sd_o[ch, valid_f])))
    return float(np.mean(ratios)) if ratios else float("nan")


def sharpness_2d_ratio(
    obs: np.ndarray,
    syn: np.ndarray,
    *,
    mask_obs: np.ndarray | None = None,
    mask_syn: np.ndarray | None = None,
    cutoff: float = 0.125,
) -> float:
    """2D FFT high-frequency energy ratio ``sum(HF_syn) / sum(HF_obs)`` (ideal 1.0)."""
    o = _ensure_ncft(obs, "obs")
    s = _ensure_ncft(syn, "syn")
    if o.shape[1:] != s.shape[1:]:
        raise ValueError(f"shape mismatch: obs {o.shape} vs syn {s.shape}")
    m_o = _valid_nc_mask(o, mask_obs)
    m_s = _valid_nc_mask(s, mask_syn)

    _, _, f_len, t_len = o.shape
    ky = np.fft.fftfreq(f_len)[:, None]
    kx = np.fft.fftfreq(t_len)[None, :]
    hf_mask = (ky * ky + kx * kx) > float(cutoff) ** 2

    def _hf_energy_mean(arr: np.ndarray, valid_nc: np.ndarray) -> float | None:
        vals: list[float] = []
        n_i, n_c = arr.shape[:2]
        for i in range(n_i):
            for ch in range(n_c):
                if not valid_nc[i, ch]:
                    continue
                x = arr[i, ch]
                if not np.isfinite(x).all() or float(x.std()) <= 1e-8:
                    continue
                xc = x - float(x.mean())
                pwr = np.abs(np.fft.fft2(xc)) ** 2
                vals.append(float(pwr[hf_mask].sum()))
        return float(np.mean(vals)) if vals else None

    eo = _hf_energy_mean(o, m_o)
    es = _hf_energy_mean(s, m_s)
    if eo is None or es is None or eo <= 1e-12:
        return float("nan")
    return float(es / eo)


def temporal_activity_ratio(
    obs: np.ndarray,
    syn: np.ndarray,
    *,
    frame_axis: int = 1,
    mask: np.ndarray | None = None,
) -> float:
    """Ratio of across-frame std of ``syn`` to ``obs`` (ideal 1.0; 0.0 = frozen)."""
    o = np.asarray(obs, dtype=np.float64)
    s = np.asarray(syn, dtype=np.float64)
    if o.shape != s.shape:
        raise ValueError(f"shape mismatch: obs {o.shape} vs syn {s.shape}")
    if o.shape[frame_axis] < 2:
        return float("nan")
    if mask is not None:
        m = np.asarray(mask) > 0.5
        while m.ndim < o.ndim:
            m = np.expand_dims(m, axis=-1)
        m = np.broadcast_to(m, o.shape)
        o = np.where(m, o, np.nan)
        s = np.where(m, s, np.nan)
    with np.errstate(invalid="ignore"):
        sd_o = np.nanstd(o, axis=frame_axis)
        sd_s = np.nanstd(s, axis=frame_axis)
    fin = np.isfinite(sd_o) & np.isfinite(sd_s) & (sd_o > 1e-8)
    if not fin.any():
        return float("nan")
    return float(np.mean(sd_s[fin]) / np.mean(sd_o[fin]))


def _fair_crps_tensor(ens: torch.Tensor, gt: torch.Tensor) -> float:
    """Fair CRPS over ensemble axis ``dim=1`` of ``ens (K, M, ...)`` vs ``gt (K, ...)``."""
    m_size = int(ens.shape[1])
    mae = (ens - gt.unsqueeze(1)).abs().mean()
    if m_size < 2:
        return float(mae.item())
    pair_sum = torch.zeros((), dtype=ens.dtype, device=ens.device)
    for a in range(m_size):
        for b in range(a + 1, m_size):
            pair_sum = pair_sum + (ens[:, a] - ens[:, b]).abs().mean()
    spread_term = pair_sum / float(m_size * (m_size - 1))
    return float((mae - spread_term).item())


def multiscale_pooled_crps_and_spread_skill(
    ensemble: np.ndarray,
    truth: np.ndarray,
    *,
    pool_hw: tuple[int, int] = (16, 16),
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute raw, Avg-pooled, and Max-pooled Fair CRPS plus finite-ensemble Spread-Skill."""
    gt_np = _ensure_ncft(truth, "truth")
    ens_raw = np.asarray(ensemble, dtype=np.float64)
    if ens_raw.ndim == 4:
        ens_raw = ens_raw[:, None, :, :, :]
    if ens_raw.ndim != 5:
        raise ValueError(f"expected (N, M, C, F, T) or (N, C, F, T) ensemble, got {ens_raw.shape}")
    if ens_raw.shape[0] != gt_np.shape[0] or ens_raw.shape[2:] != gt_np.shape[1:]:
        raise ValueError(f"ensemble {ens_raw.shape} and truth {gt_np.shape} mismatch")

    valid_nc = _valid_nc_mask(gt_np, mask)
    n, m_size, c, f_len, t_len = ens_raw.shape
    gt_items: list[np.ndarray] = []
    ens_items: list[np.ndarray] = []
    for i in range(n):
        for ch in range(c):
            if not valid_nc[i, ch]:
                continue
            g_ic = gt_np[i, ch]
            e_ic = ens_raw[i, :, ch]
            if np.isfinite(g_ic).all() and np.isfinite(e_ic).all():
                gt_items.append(g_ic)
                ens_items.append(e_ic)

    if not gt_items:
        return {
            "crps_raw": float("nan"),
            "crps_avg": float("nan"),
            "crps_max": float("nan"),
            "spread_skill_ratio": float("nan"),
        }

    gt_t = torch.from_numpy(np.stack(gt_items, axis=0)).float()  # (K, F, T)
    ens_t = torch.from_numpy(np.stack(ens_items, axis=0)).float()  # (K, M, F, T)

    crps_raw = _fair_crps_tensor(ens_t, gt_t)

    kh = min(int(pool_hw[0]), f_len)
    kw = min(int(pool_hw[1]), t_len)
    gt_4d = gt_t.unsqueeze(1)  # (K, 1, F, T)
    ens_4d = ens_t.reshape(-1, 1, f_len, t_len)  # (K*M, 1, F, T)
    gt_avg = F.avg_pool2d(gt_4d, kernel_size=(kh, kw), stride=(kh, kw)).squeeze(1)
    ens_avg = F.avg_pool2d(ens_4d, kernel_size=(kh, kw), stride=(kh, kw)).reshape(
        gt_t.shape[0], m_size, gt_avg.shape[1], gt_avg.shape[2]
    )
    gt_max = F.max_pool2d(gt_4d, kernel_size=(kh, kw), stride=(kh, kw)).squeeze(1)
    ens_max = F.max_pool2d(ens_4d, kernel_size=(kh, kw), stride=(kh, kw)).reshape(
        gt_t.shape[0], m_size, gt_max.shape[1], gt_max.shape[2]
    )
    crps_avg = _fair_crps_tensor(ens_avg, gt_avg)
    crps_max = _fair_crps_tensor(ens_max, gt_max)

    if m_size >= 2:
        ens_mean = ens_t.mean(dim=1)
        skill_rmse = float(torch.sqrt(((ens_mean - gt_t) ** 2).mean()).item())
        spread = float(torch.sqrt(ens_t.var(dim=1, unbiased=True).mean()).item())
        ss_ratio = (
            float(math.sqrt((m_size + 1.0) / m_size) * spread / skill_rmse)
            if skill_rmse > 1e-12
            else float("nan")
        )
    else:
        ss_ratio = 0.0

    return {
        "crps_raw": float(crps_raw),
        "crps_avg": float(crps_avg),
        "crps_max": float(crps_max),
        "spread_skill_ratio": float(ss_ratio),
    }


def variogram_scores(
    ensemble_or_pred: np.ndarray,
    truth: np.ndarray,
    *,
    p: float = 0.5,
    freq_bands: int = 16,
    std_floor: float = 0.25,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standardized Time Variogram ``vs_05`` and Freq Variogram ``vs_05_freq``.

    Expects ``truth`` of shape ``(N_shots, F_pred, C, F, T)`` and ``ensemble_or_pred``
    of shape ``(N_shots, M, F_pred, C, F, T)`` or ``(N_shots, F_pred, C, F, T)``.
    """
    gt = np.asarray(truth, dtype=np.float64)
    if gt.ndim == 4:
        # (N_shots, F_pred, F, T) -> insert C=1
        gt = gt[:, :, None, :, :]
    if gt.ndim != 5:
        raise ValueError(f"expected truth (N_shots, F_pred, C, F, T), got {gt.shape}")

    pred = np.asarray(ensemble_or_pred, dtype=np.float64)
    if pred.ndim == 4:
        pred = pred[:, None, :, None, :, :]
    elif pred.ndim == 5:
        pred = pred[:, None, :, :, :, :]
    elif pred.ndim != 6:
        raise ValueError(
            f"expected ensemble/pred (N_shots, [M,] F_pred, C, F, T), got {pred.shape}"
        )

    n_sh, m_sz, f_pred, c_ch, f_bins, t_cols = pred.shape
    if gt.shape != (n_sh, f_pred, c_ch, f_bins, t_cols):
        raise ValueError(f"shape mismatch: pred {pred.shape} vs truth {gt.shape}")

    # Valid (N_shots, C) mask
    if mask is None:
        valid_nc = np.isfinite(gt).all(axis=(1, 3, 4)) & np.isfinite(pred).all(axis=(1, 2, 4, 5))
    else:
        mk = np.asarray(mask) > 0.5
        if mk.shape == (n_sh, c_ch):
            valid_nc = mk
        elif mk.shape == (n_sh, f_pred, c_ch):
            valid_nc = mk.all(axis=1)
        elif mk.shape == (n_sh, f_pred, c_ch, t_cols):
            valid_nc = mk.mean(axis=-1).all(axis=1) >= 0.5
        else:
            raise ValueError(f"mask shape {mk.shape} incompatible with truth {gt.shape}")
        valid_nc = (
            valid_nc
            & np.isfinite(gt).all(axis=(1, 3, 4))
            & np.isfinite(pred).all(axis=(1, 2, 4, 5))
        )

    if not valid_nc.any():
        return {"vs_05": float("nan"), "vs_05_time": float("nan"), "vs_05_freq": float("nan")}

    # Per-(c, f) truth standardization with floor
    gt_std = np.full((c_ch, f_bins), float(std_floor), dtype=np.float64)
    for ch in range(c_ch):
        idx_sh = np.flatnonzero(valid_nc[:, ch])
        if idx_sh.size > 0:
            vals = gt[idx_sh, :, ch, :, :]  # (K, F_pred, F, T)
            sd_cf = vals.std(axis=(0, 1, 3))
            gt_std[ch] = np.maximum(sd_cf, float(std_floor))

    gt_n = gt / gt_std[None, None, :, :, None]
    pr_n = pred / gt_std[None, None, None, :, :, None]

    # Pool time within frame (mean over T) and frequency into freq_bands
    nb = min(int(freq_bands), f_bins)
    f_use = (f_bins // nb) * nb
    gt_b = gt_n[..., :f_use, :].mean(axis=-1).reshape(n_sh, f_pred, c_ch, nb, f_use // nb).mean(axis=-1)
    pr_b = pr_n[..., :f_use, :].mean(axis=-1).reshape(n_sh, m_sz, f_pred, c_ch, nb, f_use // nb).mean(axis=-1)

    p_exp = float(p)
    vs_time_list: list[float] = []
    vs_freq_list: list[float] = []

    for i in range(n_sh):
        for ch in range(c_ch):
            if not valid_nc[i, ch]:
                continue
            g_ic = gt_b[i, :, ch, :]  # (F_pred, nb)
            p_ic = pr_b[i, :, :, ch, :]  # (M, F_pred, nb)
            if f_pred >= 2:
                # Pairwise time lags
                t1, t2 = np.triu_indices(f_pred, k=1)
                dg_t = np.abs(g_ic[t1] - g_ic[t2]) ** p_exp  # (P_t, nb)
                dp_t = (np.abs(p_ic[:, t1] - p_ic[:, t2]) ** p_exp).mean(axis=0)  # (P_t, nb)
                vs_time_list.append(float(np.mean((dg_t - dp_t) ** 2)))
            if nb >= 2:
                b1, b2 = np.triu_indices(nb, k=1)
                dg_f = np.abs(g_ic[:, b1] - g_ic[:, b2]) ** p_exp  # (F_pred, P_b)
                dp_f = (np.abs(p_ic[:, :, b1] - p_ic[:, :, b2]) ** p_exp).mean(axis=0)  # (F_pred, P_b)
                vs_freq_list.append(float(np.mean((dg_f - dp_f) ** 2)))

    vs_time = float(np.mean(vs_time_list)) if vs_time_list else float("nan")
    vs_freq = float(np.mean(vs_freq_list)) if vs_freq_list else float("nan")
    return {
        "vs_05": vs_time,
        "vs_05_time": vs_time,
        "vs_05_freq": vs_freq,
    }


def _morlet_bank_1d(length: int, j_max: int, *, include_negative: bool, device: torch.device) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Build 1D Fourier-domain low-pass Gaussian ``phi`` and Morlet wavelets ``psis``."""
    freqs = torch.fft.fftfreq(int(length), device=device, dtype=torch.float32)
    sigma_phi = 0.35 / float(2 ** min(j_max, 3))
    phi = torch.exp(-0.5 * (freqs / max(sigma_phi, 1e-4)) ** 2)

    psis: list[torch.Tensor] = []
    spins = (1.0, -1.0) if include_negative else (1.0,)
    for j in range(int(j_max) + 1):
        xi = 0.42 * (0.5 ** j)
        bw = max(0.18 * (0.5 ** j), 0.025)
        for s in spins:
            center = s * xi
            gauss = torch.exp(-0.5 * ((freqs - center) / bw) ** 2)
            # Zero-mean admissibility correction at DC
            dc_corr = math.exp(-0.5 * (center / bw) ** 2) * torch.exp(-0.5 * (freqs / bw) ** 2)
            psi = gauss - dc_corr
            psi[0] = 0.0
            norm = torch.sqrt((psi * psi).mean()).clamp_min(1e-8)
            psis.append(psi / norm)
    return phi, psis


@torch.no_grad()
def extract_jtfs_features(
    specs: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 128,
    j_t: int = 3,
    j_f: int = 4,
) -> np.ndarray:
    """Extract pure-PyTorch native-resolution separable 2D Morlet scattering (JTFS) features.

    Operates directly on native ``(N, C, F, T)`` or ``(N, F, T)`` spectrograms without
    resizing, returning ``(N_valid_items, D_feat)`` float32 feature vectors.
    """
    arr = _ensure_ncft(specs, "specs")
    valid_nc = _valid_nc_mask(arr, mask)
    items: list[np.ndarray] = []
    for i in range(arr.shape[0]):
        for ch in range(arr.shape[1]):
            if valid_nc[i, ch] and np.isfinite(arr[i, ch]).all():
                items.append(arr[i, ch])
    if not items:
        return np.zeros((0, 1), dtype=np.float32)

    x_all = torch.from_numpy(np.stack(items, axis=0)).float()  # (K, F, T)
    k_total, f_len, t_len = x_all.shape
    dev = torch.device(device)

    phi_f, psis_f = _morlet_bank_1d(f_len, j_f, include_negative=True, device=dev)
    phi_t, psis_t = _morlet_bank_1d(t_len, j_t, include_negative=False, device=dev)

    # Build 2D separable filter stack: (N_filt, F, T)
    filters_2d: list[torch.Tensor] = [phi_f[:, None] * phi_t[None, :]]
    for pf in psis_f:
        filters_2d.append(pf[:, None] * phi_t[None, :])
    for pt in psis_t:
        filters_2d.append(phi_f[:, None] * pt[None, :])
    for pf in psis_f:
        for pt in psis_t:
            filters_2d.append(pf[:, None] * pt[None, :])
    fbank = torch.stack(filters_2d, dim=0)  # (M_filt, F, T)

    feats_out: list[np.ndarray] = []
    bs = max(1, int(batch_size))
    for lo in range(0, k_total, bs):
        xb = x_all[lo : lo + bs].to(dev)  # (B, F, T)
        # Order-0 spatial 4x4 stats
        s0_mean = F.adaptive_avg_pool2d(xb.unsqueeze(1), (4, 4)).reshape(xb.shape[0], -1)
        s0_sq = F.adaptive_avg_pool2d((xb * xb).unsqueeze(1), (4, 4)).reshape(xb.shape[0], -1)
        s0_std = torch.sqrt((s0_sq - s0_mean * s0_mean).clamp_min(0.0))

        xf = torch.fft.fft2(xb)  # (B, F, T)
        resp = torch.fft.ifft2(xf.unsqueeze(1) * fbank.unsqueeze(0)).abs()  # (B, M_filt, F, T)
        # Global mean, max, and 2x2 coarse pooled mean per filter
        g_mean = resp.mean(dim=(-2, -1))
        g_max = resp.amax(dim=(-2, -1))
        p2 = F.adaptive_avg_pool2d(resp, (2, 2)).reshape(xb.shape[0], -1)
        feat_b = torch.cat([s0_mean, s0_std, g_mean, g_max, p2], dim=1)
        feats_out.append(feat_b.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(feats_out, axis=0)


def jtfs_kad_and_prdc(
    ref_feats: np.ndarray,
    syn_feats: np.ndarray,
    *,
    alpha: float = 100.0,
    k: int = 5,
    max_items: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Compute unbiased RBF-MMD (``jtfs_kad``) and k-NN PRDC Fidelity/Diversity."""
    x = np.asarray(ref_feats, dtype=np.float64)
    y = np.asarray(syn_feats, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] < 2 or y.shape[0] < 2 or x.shape[1] != y.shape[1]:
        return {
            "jtfs_kad": float("nan"),
            "prdc_fidelity": float("nan"),
            "prdc_diversity": float("nan"),
            "jtfs_sigma": float("nan"),
        }

    rng = np.random.default_rng(int(seed))
    cap = max(2, int(max_items))
    if x.shape[0] > cap:
        idx_x = rng.choice(x.shape[0], size=cap, replace=False)
        x = x[np.sort(idx_x)]
    if y.shape[0] > cap:
        idx_y = rng.choice(y.shape[0], size=cap, replace=False)
        y = y[np.sort(idx_y)]

    # Pairwise squared Euclidean distances
    x2 = np.sum(x * x, axis=1, keepdims=True)
    y2 = np.sum(y * y, axis=1, keepdims=True)
    d2_xx = np.maximum(x2 + x2.T - 2.0 * (x @ x.T), 0.0)
    d2_yy = np.maximum(y2 + y2.T - 2.0 * (y @ y.T), 0.0)
    d2_xy = np.maximum(x2 + y2.T - 2.0 * (x @ y.T), 0.0)

    # Bandwidth sigma = median off-diagonal Euclidean distance on ref_feats ONLY
    m = x.shape[0]
    n = y.shape[0]
    iu_x, ju_x = np.triu_indices(m, k=1)
    d_xx_off = np.sqrt(d2_xx[iu_x, ju_x])
    pos_d = d_xx_off[d_xx_off > 0.0]
    sigma = float(np.median(pos_d)) if pos_d.size > 0 else 1.0
    gamma = 1.0 / (2.0 * sigma * sigma)

    k_xx = np.exp(-gamma * d2_xx)
    k_yy = np.exp(-gamma * d2_yy)
    k_xy = np.exp(-gamma * d2_xy)

    sum_xx = (k_xx.sum() - np.trace(k_xx)) / float(m * (m - 1))
    sum_yy = (k_yy.sum() - np.trace(k_yy)) / float(n * (n - 1))
    sum_xy = k_xy.mean()
    mmd2 = float(sum_xx + sum_yy - 2.0 * sum_xy)
    kad = float(alpha) * mmd2

    # PRDC (Naeem et al. 2020): k-nearest-neighbor radii within real manifold
    k_eff = min(int(k), m - 1, n - 1)
    if k_eff < 1:
        return {
            "jtfs_kad": kad,
            "prdc_fidelity": float("nan"),
            "prdc_diversity": float("nan"),
            "jtfs_sigma": sigma,
        }
    d2_xx_self = d2_xx.copy()
    np.fill_diagonal(d2_xx_self, np.inf)
    r_real_k = np.partition(d2_xx_self, kth=k_eff - 1, axis=1)[:, k_eff - 1]  # (m,)

    # Density (Fidelity): for each fake sample, count real balls containing it / k
    in_real_ball = d2_xy <= r_real_k[:, None]  # (m, n)
    fidelity = float(in_real_ball.sum(axis=0).mean() / float(k_eff))
    # Coverage (Diversity): fraction of real samples whose k-NN ball contains at least one fake sample
    diversity = float(in_real_ball.any(axis=1).mean())

    return {
        "jtfs_kad": kad,
        "prdc_fidelity": fidelity,
        "prdc_diversity": diversity,
        "jtfs_sigma": sigma,
    }


def lead_time_curves(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """Compute per-lead-frame ``vrmse_vs_lead`` and ``psd_vs_lead`` over ``(N_shots, F_pred, C, F, T)``."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    if p.ndim == 4:
        p = p[:, :, None, :, :]
        t = t[:, :, None, :, :]
    if p.shape != t.shape or p.ndim != 5:
        raise ValueError(f"expected (N_shots, F_pred, C, F, T) matching arrays, got {p.shape} vs {t.shape}")

    n_sh, f_pred, c_ch, _, _ = p.shape
    if mask is None:
        valid_nc = np.isfinite(t).all(axis=(1, 3, 4)) & np.isfinite(p).all(axis=(1, 3, 4))
    else:
        mk = np.asarray(mask) > 0.5
        if mk.shape == (n_sh, c_ch):
            valid_nc = mk
        elif mk.shape == (n_sh, f_pred, c_ch):
            valid_nc = mk.all(axis=1)
        elif mk.shape == (n_sh, f_pred, c_ch, p.shape[-1]):
            valid_nc = mk.mean(axis=-1).all(axis=1) >= 0.5
        else:
            raise ValueError(f"mask shape {mk.shape} incompatible with {p.shape}")
        valid_nc = valid_nc & np.isfinite(t).all(axis=(1, 3, 4)) & np.isfinite(p).all(axis=(1, 3, 4))

    vrmse_vs_lead: list[float] = []
    psd_vs_lead: list[float] = []
    sh_idx, ch_idx = np.nonzero(valid_nc)
    for h in range(f_pred):
        if sh_idx.size == 0:
            vrmse_vs_lead.append(float("nan"))
            psd_vs_lead.append(float("nan"))
            continue
        ph = p[sh_idx, h, ch_idx]  # (K, F, T)
        th = t[sh_idx, h, ch_idx]
        mse_h = float(np.mean((ph - th) ** 2))
        var_h = float(np.var(th))
        vrmse_vs_lead.append(float(math.sqrt(mse_h / (var_h + 1e-7))))
        psd_p = ph.mean(axis=-1)
        psd_t = th.mean(axis=-1)
        psd_vs_lead.append(float(np.mean((psd_p - psd_t) ** 2)))

    return {
        "vrmse_vs_lead": vrmse_vs_lead,
        "psd_vs_lead": psd_vs_lead,
    }


def blur_gt_2d(
    specs: np.ndarray,
    *,
    ksize: int = 9,
    passes: int = 2,
) -> np.ndarray:
    """Apply 2D separable Gaussian-like box smoothing across the last two dims ``(F, T)``."""
    arr = np.asarray(specs, dtype=np.float32)
    orig_shape = arr.shape
    if arr.ndim < 2:
        raise ValueError(f"expected >=2D specs, got {arr.shape}")
    k = max(3, int(ksize) | 1)
    pad = k // 2
    flat = torch.from_numpy(arr.reshape(-1, 1, orig_shape[-2], orig_shape[-1])).float()
    # Smooth separable Gaussian kernel
    coords = torch.arange(k, dtype=torch.float32) - pad
    sigma = max(1.0, k / 3.0)
    kern1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kern1d = kern1d / kern1d.sum()
    kern2d = (kern1d[:, None] * kern1d[None, :]).view(1, 1, k, k)
    x = flat
    for _ in range(max(1, int(passes))):
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        x = F.conv2d(x, kern2d)
    return x.numpy().reshape(orig_shape)


def time_shuffle_gt(
    specs: np.ndarray,
    *,
    frame_axis: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Permute frames along ``frame_axis`` independently per shot for the Time-Shuffled GT sanity row."""
    arr = np.array(specs, copy=True)
    if arr.ndim <= frame_axis:
        raise ValueError(f"frame_axis={frame_axis} out of bounds for shape {arr.shape}")
    f_len = arr.shape[frame_axis]
    if f_len < 2:
        return arr
    rng = np.random.default_rng(int(seed))
    # Assume axis 0 is shot index when frame_axis >= 1
    if frame_axis == 0:
        perm = rng.permutation(f_len)
        return arr[perm]
    for i in range(arr.shape[0]):
        perm = rng.permutation(f_len)
        if frame_axis == 1:
            arr[i] = arr[i, perm]
        else:
            arr[i] = np.take(arr[i], perm, axis=frame_axis - 1)
    return arr
