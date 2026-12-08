"""Domain-agnostic plasma camera evaluation metrics for IGNITE MAST v3.

Fills IGNITE v2's zero camera metric gap with physics-appropriate, ImageNet-free
evaluation metrics:

1. **Fréchet Wavelet Distance (FWD)** (Veeramacheneni et al., ICLR 2025):
   Multi-level 2D orthogonal wavelet packet transform (Haar / db2 / db4) with
   exact per-subband Gaussian Fréchet distances (zero ImageNet/I3D domain bias).
2. **Temporal Dynamics & Flicker (STREAM-T)**:
   Frame-to-frame difference energy ratio, second-difference flicker index, and
   temporal PSD ratio (catches static/frozen AND flickering rollouts).
3. **Spatial Radial PSD Ratio & High-Frequency Sharpness**:
   Azimuthally averaged 2D power spectrum ratio vs normalized spatial wavenumber
   ``k``, high-frequency sharpness ratio, effective spatial resolution ``k_eff``,
   and ChaosBench spectral divergence.
4. **Cross-Modal Camera <-> D-alpha Coherence**:
   Pearson and Spearman correlation between camera mean brightness trajectory
   and 50 kHz D-alpha burst rate / physical envelope across the rollout.
5. **Standard PSNR & 2D SSIM**:
   Reported alongside FWD/PSD/STREAM-T so blurriness vs sharpness tradeoffs are
   explicitly visible on visible-camera video too.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import ndimage, stats

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r".*torch\.jit\.script.*is deprecated.*",
        category=FutureWarning,
    )
    from ..v2 import impulse_metrics, spectral_metrics

# ---------------------------------------------------------------------------
# Orthogonal 1D QMF low-pass wavelet filter coefficients (unit L2 norm)
# ---------------------------------------------------------------------------

_SQRT2 = math.sqrt(2.0)
_SQRT3 = math.sqrt(3.0)

_WAVELET_LOWPASS: dict[str, np.ndarray] = {
    "haar": np.array([1.0 / _SQRT2, 1.0 / _SQRT2], dtype=np.float64),
    "db1": np.array([1.0 / _SQRT2, 1.0 / _SQRT2], dtype=np.float64),
    "db2": np.array(
        [
            (1.0 + _SQRT3) / (4.0 * _SQRT2),
            (3.0 + _SQRT3) / (4.0 * _SQRT2),
            (3.0 - _SQRT3) / (4.0 * _SQRT2),
            (1.0 - _SQRT3) / (4.0 * _SQRT2),
        ],
        dtype=np.float64,
    ),
    "db4": np.array(
        [
            -0.010597401784997278,
            0.032883011666982945,
            0.030841381835986965,
            -0.18703481171888114,
            -0.02798376941698385,
            0.6308807679295904,
            0.7148465705525415,
            0.23037781330885523,
        ],
        dtype=np.float64,
    ),
}


def _wavelet_qmf_pair(wavelet: str = "haar") -> tuple[np.ndarray, np.ndarray]:
    """Return orthonormal low-pass ``h`` and high-pass ``g`` analysis filters."""
    key = str(wavelet).strip().lower()
    if key not in _WAVELET_LOWPASS:
        raise ValueError(
            f"Unsupported wavelet {wavelet!r}; expected one of {sorted(_WAVELET_LOWPASS)}"
        )
    h = _WAVELET_LOWPASS[key]
    n = h.size
    # Exact quadrature mirror high-pass filter: g[k] = (-1)^k * h[n - 1 - k]
    signs = np.where((np.arange(n) % 2) == 0, 1.0, -1.0)
    g = signs * h[::-1]
    return h, g


def _to_nfhw(
    frames: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize camera video input to ``(N, F, H, W)`` float64 and ``(N, F)`` bool mask.

    Accepts:
      - ``(F, H, W)`` grayscale video
      - ``(N, F, H, W)`` batched grayscale videos
      - ``(F, C, H, W)`` or ``(F, H, W, C)`` with ``C in {1, 3}``
      - ``(N, F, C, H, W)`` or ``(N, F, H, W, C)`` with ``C in {1, 3}``
    """
    arr = np.asarray(frames, dtype=np.float64)
    if arr.ndim == 3:
        # (F, H, W)
        arr = arr[None, ...]
    elif arr.ndim == 4:
        # Could be (N, F, H, W), (F, 3, H, W), or (F, H, W, 3)
        if arr.shape[-1] in (1, 3) and arr.shape[1] > 4 and arr.shape[2] > 4:
            if arr.shape[-1] == 3:
                arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            else:
                arr = arr[..., 0]
            arr = arr[None, ...]
        elif arr.shape[1] == 3 and arr.shape[2] > 4 and arr.shape[3] > 4 and (
            valid_mask is not None and np.asarray(valid_mask).ndim == 1
        ):
            arr = 0.299 * arr[:, 0] + 0.587 * arr[:, 1] + 0.114 * arr[:, 2]
            arr = arr[None, ...]
    elif arr.ndim == 5:
        if arr.shape[2] in (1, 3):
            if arr.shape[2] == 3:
                arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            else:
                arr = arr[:, :, 0]
        elif arr.shape[-1] in (1, 3):
            if arr.shape[-1] == 3:
                arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            else:
                arr = arr[..., 0]
        else:
            raise ValueError(f"Ambiguous 5D camera array shape {arr.shape}")
    else:
        raise ValueError(
            f"Expected 3D/4D/5D camera video array, got shape {arr.shape}"
        )

    n_sh, n_f, h, w = arr.shape
    fin_mask = np.isfinite(arr).all(axis=(2, 3))
    if valid_mask is None:
        vm = fin_mask
    else:
        m = np.asarray(valid_mask, dtype=bool)
        if m.ndim == 1 and n_sh == 1 and m.shape[0] == n_f:
            m = m[None, :]
        if m.shape != (n_sh, n_f):
            raise ValueError(
                f"valid_mask shape {m.shape} incompatible with video (N={n_sh}, F={n_f})"
            )
        vm = m & fin_mask
    return arr, vm


def _dwt1d_step(arr: np.ndarray, h: np.ndarray, g: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Single-level 1D orthonormal DWT along ``axis`` with reflect padding and decimation."""
    x = np.moveaxis(arr, axis, -1)
    length = x.shape[-1]
    flen = h.size
    if length < 2:
        # Degenerate length-1 axis: return copy in low-pass, zeros in high-pass
        return np.moveaxis(x, -1, axis), np.moveaxis(np.zeros_like(x), -1, axis)
    # Pad symmetrically so output length is ceil(length / 2)
    pad_left = (flen - 1) // 2
    pad_right = flen // 2 + (length % 2)
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad_left, pad_right)], mode="reflect")
    # Vectorized strided dot product along last axis
    n_out = (xp.shape[-1] - flen) // 2 + 1
    # Use sliding_window_view for zero-copy vectorized decimated convolution
    windows = np.lib.stride_tricks.sliding_window_view(xp, window_shape=flen, axis=-1)
    dec = windows[..., ::2, :][..., :n_out, :]
    lo = np.tensordot(dec, h, axes=([-1], [0]))
    hi = np.tensordot(dec, g, axes=([-1], [0]))
    return np.moveaxis(lo, -1, axis), np.moveaxis(hi, -1, axis)


def wpt2d_subbands(
    images: np.ndarray,
    *,
    wavelet: str = "haar",
    level: int = 3,
) -> tuple[list[str], list[np.ndarray]]:
    """Compute full 2D Wavelet Packet Transform subbands on ``(M, H, W)`` frames.

    Returns ``(subband_names, subband_arrays)`` where each array has shape
    ``(M, H_l, W_l)``. The first subband ``'LL...'`` is the lowest-frequency
    approximation band; all remaining ``4^L - 1`` subbands capture multi-scale
    directional edges and fine spatial texture.
    """
    x = np.asarray(images, dtype=np.float64)
    if x.ndim == 2:
        x = x[None, :, :]
    if x.ndim != 3:
        raise ValueError(f"Expected (M, H, W) or (H, W) images, got {x.shape}")

    h_filt, g_filt = _wavelet_qmf_pair(wavelet)
    min_dim = min(int(x.shape[1]), int(x.shape[2]))
    max_lvl = max(1, int(math.floor(math.log2(max(min_dim, 2)))))
    eff_level = max(1, min(int(level), max_lvl))

    nodes: list[tuple[str, np.ndarray]] = [("", x)]
    for _ in range(eff_level):
        next_nodes: list[tuple[str, np.ndarray]] = []
        for prefix, arr in nodes:
            if arr.shape[1] < 2 or arr.shape[2] < 2:
                next_nodes.append((prefix + "LL", arr))
                continue
            r_lo, r_hi = _dwt1d_step(arr, h_filt, g_filt, axis=1)
            ll, lh = _dwt1d_step(r_lo, h_filt, g_filt, axis=2)
            hl, hh = _dwt1d_step(r_hi, h_filt, g_filt, axis=2)
            p = f"{prefix}/" if prefix else ""
            next_nodes.extend(
                [
                    (f"{p}LL", ll),
                    (f"{p}LH", lh),
                    (f"{p}HL", hl),
                    (f"{p}HH", hh),
                ]
            )
        nodes = next_nodes

    names = [name for name, _ in nodes]
    bands = [arr for _, arr in nodes]
    return names, bands


def _adaptive_pool_2d_np(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Adaptive 2D average pool of ``(M, H, W)`` -> ``(M, out_h, out_w)`` in pure NumPy."""
    m, h, w = arr.shape
    oh = min(int(out_h), h)
    ow = min(int(out_w), w)
    if oh == h and ow == w:
        return arr
    # Partition indices evenly into oh and ow bins
    h_edges = np.linspace(0, h, oh + 1, dtype=np.int64)
    w_edges = np.linspace(0, w, ow + 1, dtype=np.int64)
    out = np.empty((m, oh, ow), dtype=np.float64)
    for i in range(oh):
        r0, r1 = int(h_edges[i]), max(int(h_edges[i]) + 1, int(h_edges[i + 1]))
        for j in range(ow):
            c0, c1 = int(w_edges[j]), max(int(w_edges[j]) + 1, int(w_edges[j + 1]))
            out[:, i, j] = arr[:, r0:r1, c0:c1].mean(axis=(1, 2))
    return out


def _subband_feature_matrix(band: np.ndarray, pool_hw: tuple[int, int] = (4, 4)) -> np.ndarray:
    """Build ``(M, D)`` feature vectors for one wavelet packet subband ``(M, H_b, W_b)``.

    Combines spatial pooled coefficients (capturing spatial structure) with
    subband moments ``[mean, std, rms_energy, l1_energy]`` (capturing texture
    and sharpness even under slight spatial shifts).
    """
    m = band.shape[0]
    pooled = _adaptive_pool_2d_np(band, pool_hw[0], pool_hw[1]).reshape(m, -1)
    flat = band.reshape(m, -1)
    b_mean = flat.mean(axis=1, keepdims=True)
    b_std = flat.std(axis=1, keepdims=True)
    b_rms = np.sqrt(np.mean(flat * flat, axis=1, keepdims=True))
    b_l1 = np.mean(np.abs(flat), axis=1, keepdims=True)
    return np.concatenate([pooled, b_mean, b_std, b_rms, b_l1], axis=1)


def _gaussian_frechet_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Exact non-negative Gaussian Fréchet distance between ``x (M1, D)`` and ``y (M2, D)``.

    Uses symmetric eigendecomposition ``eigh`` for ``Tr((S1^{1/2} S2 S1^{1/2})^{1/2})``
    so identical distributions yield exactly ``0.0`` with zero complex-number drift.
    """
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    if x_a.shape[0] == 0 or y_a.shape[0] == 0:
        return float("nan")
    mu_x = x_a.mean(axis=0)
    mu_y = y_a.mean(axis=0)
    mean_term = float(np.sum((mu_x - mu_y) ** 2))

    if x_a.shape[0] < 2 or y_a.shape[0] < 2:
        return max(0.0, mean_term)

    dx = x_a - mu_x[None, :]
    dy = y_a - mu_y[None, :]
    cov_x = (dx.T @ dx) / float(x_a.shape[0] - 1)
    cov_y = (dy.T @ dy) / float(y_a.shape[0] - 1)
    cov_x = 0.5 * (cov_x + cov_x.T)
    cov_y = 0.5 * (cov_y + cov_y.T)

    evals_x, evecs_x = np.linalg.eigh(cov_x)
    evals_x = np.maximum(evals_x, 0.0)
    sqrt_cov_x = (evecs_x * np.sqrt(evals_x)[None, :]) @ evecs_x.T

    prod = sqrt_cov_x @ cov_y @ sqrt_cov_x
    prod = 0.5 * (prod + prod.T)
    evals_prod = np.maximum(np.linalg.eigvalsh(prod), 0.0)
    trace_term = float(np.trace(cov_x) + np.trace(cov_y) - 2.0 * np.sum(np.sqrt(evals_prod)))
    return float(max(0.0, mean_term + max(0.0, trace_term)))


def frechet_wavelet_distance(
    real_frames: np.ndarray,
    gen_frames: np.ndarray,
    *,
    wavelet: str = "haar",
    level: int = 3,
    pool_hw: tuple[int, int] = (4, 4),
    valid_real: np.ndarray | None = None,
    valid_gen: np.ndarray | None = None,
    normalize_by_real_std: bool = True,
) -> dict[str, Any]:
    """Compute domain-agnostic Fréchet Wavelet Distance (FWD) on 2D wavelet packets.

    Parameters
    ----------
    real_frames, gen_frames:
        Video tensors of shape ``(F, H, W)`` or ``(N, F, H, W)`` (or RGB).
    wavelet:
        Orthogonal wavelet family: ``"haar"`` (default), ``"db2"``, or ``"db4"``.
    level:
        Wavelet packet decomposition depth (default 3 -> 64 subbands).
    normalize_by_real_std:
        When True (default), standardizes both real and generated frames using
        real frames' global mean and std so FWD is invariant to arbitrary camera
        exposure/count scaling across shots.
    """
    r_arr, r_mask = _to_nfhw(real_frames, valid_real)
    g_arr, g_mask = _to_nfhw(gen_frames, valid_gen)
    r_flat = r_arr[r_mask]  # (M_r, H, W)
    g_flat = g_arr[g_mask]  # (M_g, H, W)

    if r_flat.shape[0] == 0 or g_flat.shape[0] == 0:
        return {
            "fwd": float("nan"),
            "fwd_low_freq": float("nan"),
            "fwd_high_freq": float("nan"),
            "wavelet": str(wavelet),
            "level": int(level),
            "n_subbands": 0,
            "n_real_frames": int(r_flat.shape[0]),
            "n_gen_frames": int(g_flat.shape[0]),
        }
    if r_flat.shape[1:] != g_flat.shape[1:]:
        raise ValueError(
            f"Spatial shape mismatch: real {r_flat.shape[1:]} vs gen {g_flat.shape[1:]}"
        )

    if normalize_by_real_std:
        mu = float(np.mean(r_flat))
        sd = float(np.std(r_flat))
        scale = sd if sd > 1e-8 else 1.0
        r_use = (r_flat - mu) / scale
        g_use = (g_flat - mu) / scale
    else:
        r_use = r_flat
        g_use = g_flat

    names, r_bands = wpt2d_subbands(r_use, wavelet=wavelet, level=level)
    _, g_bands = wpt2d_subbands(g_use, wavelet=wavelet, level=level)

    subband_fds: list[float] = []
    hf_fds: list[float] = []
    lf_fd = float("nan")

    for name, rb, gb in zip(names, r_bands, g_bands):
        xr = _subband_feature_matrix(rb, pool_hw=pool_hw)
        xg = _subband_feature_matrix(gb, pool_hw=pool_hw)
        fd = _gaussian_frechet_distance(xr, xg)
        subband_fds.append(fd)
        is_ll = all(tok == "LL" for tok in name.split("/"))
        if is_ll:
            lf_fd = fd
        else:
            hf_fds.append(fd)

    fin_all = [v for v in subband_fds if math.isfinite(v)]
    fin_hf = [v for v in hf_fds if math.isfinite(v)]
    return {
        "fwd": float(np.mean(fin_all)) if fin_all else float("nan"),
        "fwd_low_freq": float(lf_fd),
        "fwd_high_freq": float(np.mean(fin_hf)) if fin_hf else float("nan"),
        "wavelet": str(wavelet),
        "level": int(level),
        "n_subbands": int(len(names)),
        "n_real_frames": int(r_flat.shape[0]),
        "n_gen_frames": int(g_flat.shape[0]),
    }


def stream_t_temporal_dynamics(
    pred_frames: np.ndarray,
    truth_frames: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate temporal dynamics and flicker (STREAM-T) on camera videos.

    Measures:
      - ``frame_diff_energy_ratio``: ``E[||I_pred(t+1) - I_pred(t)||^2] / E[||I_true(t+1) - I_true(t)||^2]``
        (``0.0`` for static/frozen video; ``1.0`` ideal; ``>> 1`` for flicker).
      - ``flicker_index``: second-difference energy ratio ``E[||d2 I_pred||^2] / E[||d2 I_true||^2]``.
      - ``temporal_psd_ratio``: high-frequency temporal power spectrum ratio (upper half of frequencies).
      - ``stream_t_score``: bounded ``[0, 1]`` score penalizing both frozen and flickering rollouts.
    """
    p_arr, p_vm = _to_nfhw(pred_frames, valid_mask)
    t_arr, t_vm = _to_nfhw(truth_frames, valid_mask)
    if p_arr.shape != t_arr.shape:
        raise ValueError(f"Shape mismatch: pred {p_arr.shape} vs truth {t_arr.shape}")
    vm = p_vm & t_vm

    n_sh, n_f, _, _ = p_arr.shape
    if n_f < 2:
        return {
            "frame_diff_energy_ratio": float("nan"),
            "flicker_index": float("nan"),
            "temporal_psd_ratio": float("nan"),
            "stream_t_psd_log_err": float("nan"),
            "stream_t_score": float("nan"),
            "n_valid_transitions": 0,
        }

    d1_p_list: list[float] = []
    d1_t_list: list[float] = []
    d2_p_list: list[float] = []
    d2_t_list: list[float] = []
    tpsd_p_hf: list[float] = []
    tpsd_t_hf: list[float] = []
    tpsd_log_errs: list[float] = []
    n_trans = 0

    for i in range(n_sh):
        # Consecutive valid pairs
        pair_ok = vm[i, :-1] & vm[i, 1:]
        if pair_ok.any():
            idx = np.flatnonzero(pair_ok)
            dp = p_arr[i, idx + 1] - p_arr[i, idx]
            dt = t_arr[i, idx + 1] - t_arr[i, idx]
            d1_p_list.append(float(np.mean(dp * dp)))
            d1_t_list.append(float(np.mean(dt * dt)))
            n_trans += int(idx.size)

        if n_f >= 3:
            tri_ok = vm[i, :-2] & vm[i, 1:-1] & vm[i, 2:]
            if tri_ok.any():
                idx2 = np.flatnonzero(tri_ok)
                d2p = p_arr[i, idx2 + 2] - 2.0 * p_arr[i, idx2 + 1] + p_arr[i, idx2]
                d2t = t_arr[i, idx2 + 2] - 2.0 * t_arr[i, idx2 + 1] + t_arr[i, idx2]
                d2_p_list.append(float(np.mean(d2p * d2p)))
                d2_t_list.append(float(np.mean(d2t * d2t)))

        # Temporal spectral power along contiguous valid frames
        v_idx = np.flatnonzero(vm[i])
        if v_idx.size >= 4:
            pv = p_arr[i, v_idx]
            tv = t_arr[i, v_idx]
            pv_c = pv - pv.mean(axis=0, keepdims=True)
            tv_c = tv - tv.mean(axis=0, keepdims=True)
            # rfft along time axis=0 -> (K_t, H, W), average power across space
            pp = (np.abs(np.fft.rfft(pv_c, axis=0)) ** 2).mean(axis=(1, 2))
            pt = (np.abs(np.fft.rfft(tv_c, axis=0)) ** 2).mean(axis=(1, 2))
            if pp.size >= 3:
                # Ignore DC (index 0)
                pp_ac = pp[1:]
                pt_ac = pt[1:]
                hf_start = max(1, pp_ac.size // 2)
                tpsd_p_hf.append(float(np.sum(pp_ac[hf_start:])))
                tpsd_t_hf.append(float(np.sum(pt_ac[hf_start:])))
                good_f = pt_ac > 1e-12
                if good_f.any():
                    log_err = float(
                        np.mean(
                            np.abs(
                                np.log(
                                    np.maximum(pp_ac[good_f], 1e-12)
                                    / np.maximum(pt_ac[good_f], 1e-12)
                                )
                            )
                        )
                    )
                    tpsd_log_errs.append(log_err)

    if not d1_t_list:
        return {
            "frame_diff_energy_ratio": float("nan"),
            "flicker_index": float("nan"),
            "temporal_psd_ratio": float("nan"),
            "stream_t_psd_log_err": float("nan"),
            "stream_t_score": float("nan"),
            "n_valid_transitions": 0,
        }

    e1_p = float(np.mean(d1_p_list))
    e1_t = float(np.mean(d1_t_list))
    if e1_t <= 1e-12:
        diff_ratio = 1.0 if e1_p <= 1e-12 else float("inf")
    else:
        diff_ratio = float(e1_p / e1_t)

    if d2_t_list:
        e2_p = float(np.mean(d2_p_list))
        e2_t = float(np.mean(d2_t_list))
        flicker_idx = (
            (1.0 if e2_p <= 1e-12 else float("inf")) if e2_t <= 1e-12 else float(e2_p / e2_t)
        )
    else:
        flicker_idx = float("nan")

    if tpsd_t_hf and float(np.mean(tpsd_t_hf)) > 1e-12:
        tpsd_ratio = float(np.mean(tpsd_p_hf) / np.mean(tpsd_t_hf))
    else:
        tpsd_ratio = float("nan")

    psd_log_err = float(np.mean(tpsd_log_errs)) if tpsd_log_errs else 0.0

    # Static/frozen video (diff_ratio <= 1e-9) gets exact 0.0 STREAM-T score
    if not math.isfinite(diff_ratio) or diff_ratio <= 1e-9:
        st_score = 0.0
    else:
        diff_term = math.exp(-abs(math.log(diff_ratio)))
        flicker_term = (
            math.exp(-0.5 * abs(math.log(max(flicker_idx, 1e-9))))
            if (math.isfinite(flicker_idx) and flicker_idx > 0.0)
            else 1.0
        )
        psd_term = math.exp(-0.25 * min(psd_log_err, 20.0))
        st_score = float(np.clip(diff_term * math.sqrt(flicker_term) * psd_term, 0.0, 1.0))

    return {
        "frame_diff_energy_ratio": float(diff_ratio),
        "flicker_index": float(flicker_idx),
        "temporal_psd_ratio": float(tpsd_ratio),
        "stream_t_psd_log_err": float(psd_log_err),
        "stream_t_score": float(st_score),
        "n_valid_transitions": int(n_trans),
    }


def spatial_radial_psd_metrics(
    pred_frames: np.ndarray,
    truth_frames: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    n_bins: int = 24,
    hf_cutoff: float = 0.125,
    hann_window: bool = True,
) -> dict[str, Any]:
    """Azimuthally averaged 2D spatial power spectrum ratio vs wavenumber ``k``.

    Returns radial wavenumber centers, ``psd_true(k)``, ``psd_pred(k)``,
    ``psd_ratio(k)``, ``amp_ratio(k)``, high-frequency sharpness ratio
    (``k > hf_cutoff``), effective resolution ``effective_k_res`` (highest ``k``
    with ``amp_ratio(k) >= 0.5``), and ChaosBench ``spec_div``.
    """
    p_arr, p_vm = _to_nfhw(pred_frames, valid_mask)
    t_arr, t_vm = _to_nfhw(truth_frames, valid_mask)
    if p_arr.shape != t_arr.shape:
        raise ValueError(f"Shape mismatch: pred {p_arr.shape} vs truth {t_arr.shape}")
    vm = p_vm & t_vm

    p_flat = p_arr[vm]  # (M, H, W)
    t_flat = t_arr[vm]
    if p_flat.shape[0] == 0:
        return {
            "k_centers": [],
            "psd_true": [],
            "psd_pred": [],
            "psd_ratio": [],
            "amp_ratio": [],
            "hf_sharpness_ratio": float("nan"),
            "effective_k_res": float("nan"),
            "radial_psd_log10_mae": float("nan"),
            "spec_div": float("nan"),
            "n_valid_frames": 0,
        }

    _, h, w = p_flat.shape
    if hann_window and h >= 4 and w >= 4:
        wy = np.hanning(h)[:, None]
        wx = np.hanning(w)[None, :]
        win2d = wy * wx
    else:
        win2d = np.ones((h, w), dtype=np.float64)

    pc = (p_flat - p_flat.mean(axis=(1, 2), keepdims=True)) * win2d[None, :, :]
    tc = (t_flat - t_flat.mean(axis=(1, 2), keepdims=True)) * win2d[None, :, :]

    pwr_p = (np.abs(np.fft.fft2(pc, axes=(-2, -1))) ** 2).mean(axis=0)  # (H, W)
    pwr_t = (np.abs(np.fft.fft2(tc, axes=(-2, -1))) ** 2).mean(axis=0)

    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    kr = np.sqrt(ky * ky + kx * kx)

    # High-frequency energy ratio (excluding DC, k > hf_cutoff)
    hf_mask = kr > float(hf_cutoff)
    hf_t = float(pwr_t[hf_mask].sum()) if hf_mask.any() else 0.0
    hf_p = float(pwr_p[hf_mask].sum()) if hf_mask.any() else 0.0
    hf_ratio = float(hf_p / hf_t) if hf_t > 1e-12 else float("nan")

    # Radial binning over k in (0, 0.5]
    k_max = 0.5
    edges = np.linspace(0.0, k_max, int(n_bins) + 1)
    k_centers: list[float] = []
    psd_t_bins: list[float] = []
    psd_p_bins: list[float] = []
    psd_ratio_bins: list[float] = []
    amp_ratio_bins: list[float] = []

    for b in range(int(n_bins)):
        lo, hi = float(edges[b]), float(edges[b + 1])
        shell = (kr > lo) & (kr <= hi) if b == 0 else (kr > lo) & (kr <= hi)
        if not shell.any():
            continue
        vt = float(pwr_t[shell].mean())
        vp = float(pwr_p[shell].mean())
        k_centers.append(0.5 * (lo + hi))
        psd_t_bins.append(vt)
        psd_p_bins.append(vp)
        r = float(vp / vt) if vt > 1e-15 else float("nan")
        psd_ratio_bins.append(r)
        amp_ratio_bins.append(float(math.sqrt(max(r, 0.0))) if math.isfinite(r) else float("nan"))

    # Effective spatial resolution: highest contiguous k where amp_ratio >= 0.5
    eff_k = 0.0
    for kc, ar in zip(k_centers, amp_ratio_bins):
        if math.isfinite(ar) and ar >= 0.5:
            eff_k = kc
        elif math.isfinite(ar) and ar < 0.5:
            break

    # Log10 PSD MAE and ChaosBench SpecDiv (KL divergence of normalized radial PSD)
    pt_np = np.asarray(psd_t_bins, dtype=np.float64)
    pp_np = np.asarray(psd_p_bins, dtype=np.float64)
    good = (pt_np > 1e-15) & (pp_np > 1e-15)
    if good.any():
        log10_mae = float(np.mean(np.abs(np.log10(pp_np[good] / pt_np[good]))))
    else:
        log10_mae = float("nan")

    if pt_np.sum() > 1e-15 and pp_np.sum() > 1e-15:
        q_t = np.maximum(pt_np / pt_np.sum(), 1e-12)
        q_p = np.maximum(pp_np / pp_np.sum(), 1e-12)
        q_t = q_t / q_t.sum()
        q_p = q_p / q_p.sum()
        spec_div = float(np.sum(q_t * np.log(q_t / q_p)))
    else:
        spec_div = float("nan")

    return {
        "k_centers": k_centers,
        "psd_true": psd_t_bins,
        "psd_pred": psd_p_bins,
        "psd_ratio": psd_ratio_bins,
        "amp_ratio": amp_ratio_bins,
        "hf_sharpness_ratio": hf_ratio,
        "effective_k_res": float(eff_k),
        "radial_psd_log10_mae": log10_mae,
        "spec_div": spec_div,
        "n_valid_frames": int(p_flat.shape[0]),
    }


def _dalpha_frame_features(
    dalpha_wave: np.ndarray,
    n_frames: int,
    *,
    dt_frame_s: float = 0.005,
    fs: float = impulse_metrics.MAST_FASTTS_FS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame D-alpha physical envelope ``(F,)`` and burst rate ``(F,)``."""
    arr = np.asarray(dalpha_wave, dtype=np.float64)
    if arr.ndim == 3:
        # (F, C, W_per_frame) -> (C, F * W_per_frame)
        if arr.shape[0] == n_frames:
            arr_2d = np.transpose(arr, (1, 0, 2)).reshape(arr.shape[1], -1)
        else:
            arr_2d = arr.reshape(-1, arr.shape[-1])
    elif arr.ndim == 2:
        if arr.shape[0] == n_frames and arr.shape[1] >= 10:
            # (F, W_per_frame) single channel framed
            arr_2d = arr.reshape(1, -1)
        else:
            # (C, T_total)
            arr_2d = arr
    elif arr.ndim == 1:
        arr_2d = arr[None, :]
    else:
        raise ValueError(f"Unsupported dalpha shape {arr.shape}")

    c_ch, t_tot = arr_2d.shape
    if n_frames <= 0 or t_tot < n_frames:
        return np.full(max(n_frames, 0), np.nan), np.full(max(n_frames, 0), np.nan)

    # Fill isolated NaNs per channel before envelope/spike detection
    clean = np.empty_like(arr_2d)
    for ch in range(c_ch):
        row = arr_2d[ch]
        fin = np.isfinite(row)
        if fin.all():
            clean[ch] = row
        elif fin.any():
            clean[ch] = np.where(fin, row, float(np.median(row[fin])))
        else:
            clean[ch] = 0.0

    # Per-frame envelope: mean over channels of frame mean/90th-pct intensity
    spf = t_tot // n_frames
    trimmed = clean[:, : n_frames * spf].reshape(c_ch, n_frames, spf)
    env_per_frame = np.mean(np.percentile(trimmed, 90.0, axis=2), axis=0)  # (F,)

    # Per-frame spike burst rate (Hz) via impulse_metrics spike detector
    spike_times_list, _, _ = impulse_metrics.detect_spikes_1d(clean, fs=float(fs))
    edges = np.arange(n_frames + 1, dtype=np.float64) * float(dt_frame_s)
    rate_sum = np.zeros(n_frames, dtype=np.float64)
    for st in spike_times_list:
        if st.size > 0:
            cnts, _ = np.histogram(st, bins=edges)
            rate_sum += cnts.astype(np.float64)
    burst_rate_hz = rate_sum / max(float(c_ch) * float(dt_frame_s), 1e-9)
    return env_per_frame, burst_rate_hz


def _safe_corr_pair(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return ``(pearson_r, spearman_r)`` safely without ConstantInputWarning."""
    fin = np.isfinite(x) & np.isfinite(y)
    if int(fin.sum()) < 3:
        return float("nan"), float("nan")
    xf = x[fin]
    yf = y[fin]
    if float(np.std(xf)) <= 1e-12 or float(np.std(yf)) <= 1e-12:
        return float("nan"), float("nan")
    pr = float(np.corrcoef(xf, yf)[0, 1])
    sr_res = stats.spearmanr(xf, yf)
    sr = float(sr_res.statistic)
    return pr, sr


def camera_dalpha_coherence(
    camera_frames: np.ndarray,
    dalpha_wave: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    dt_frame_s: float = 0.005,
    fs: float = impulse_metrics.MAST_FASTTS_FS,
    truth_camera_frames: np.ndarray | None = None,
    truth_dalpha_wave: np.ndarray | None = None,
) -> dict[str, float]:
    """Cross-modal coherence between camera brightness trajectory and 50 kHz D-alpha.

    Computes Pearson and Spearman correlation between per-frame camera mean
    brightness and both D-alpha 90th-percentile envelope and D-alpha burst rate.
    When ``truth_camera_frames`` and ``truth_dalpha_wave`` are also supplied,
    reports the truth cross-modal correlation and absolute coherence gap.
    """
    cam_arr, cam_vm = _to_nfhw(camera_frames, valid_mask)
    n_sh, n_f, _, _ = cam_arr.shape

    # Collect per-shot brightness and D-alpha series
    bright_all: list[np.ndarray] = []
    env_all: list[np.ndarray] = []
    rate_all: list[np.ndarray] = []

    da = np.asarray(dalpha_wave, dtype=np.float64)
    for i in range(n_sh):
        if n_sh == 1:
            da_i = da[0] if (da.ndim == 4 and da.shape[0] == 1) else da
        else:
            da_i = da[i]
        env_i, rate_i = _dalpha_frame_features(da_i, n_f, dt_frame_s=dt_frame_s, fs=fs)
        br_i = np.where(cam_vm[i], cam_arr[i].mean(axis=(1, 2)), np.nan)
        # Standardize per shot before pooling across shots so shot-level DC offsets do not confound
        fin_b = np.isfinite(br_i)
        fin_e = np.isfinite(env_i)
        if int((fin_b & fin_e).sum()) < 3:
            continue
        if n_sh > 1:
            sb = float(np.nanstd(br_i[fin_b]))
            se = float(np.nanstd(env_i[fin_e]))
            sr = float(np.nanstd(rate_i))
            br_i = (br_i - float(np.nanmean(br_i[fin_b]))) / (sb if sb > 1e-12 else 1.0)
            env_i = (env_i - float(np.nanmean(env_i[fin_e]))) / (se if se > 1e-12 else 1.0)
            if sr > 1e-12:
                rate_i = (rate_i - float(np.mean(rate_i))) / sr
        bright_all.append(br_i)
        env_all.append(env_i)
        rate_all.append(rate_i)

    if not bright_all:
        out = {
            "cam_dalpha_env_pearson": float("nan"),
            "cam_dalpha_env_spearman": float("nan"),
            "cam_dalpha_burst_pearson": float("nan"),
            "cam_dalpha_burst_spearman": float("nan"),
        }
    else:
        b_cat = np.concatenate(bright_all)
        e_cat = np.concatenate(env_all)
        r_cat = np.concatenate(rate_all)
        ep, es = _safe_corr_pair(b_cat, e_cat)
        bp, bs = _safe_corr_pair(b_cat, r_cat)
        out = {
            "cam_dalpha_env_pearson": ep,
            "cam_dalpha_env_spearman": es,
            "cam_dalpha_burst_pearson": bp,
            "cam_dalpha_burst_spearman": bs,
        }

    if truth_camera_frames is not None and truth_dalpha_wave is not None:
        ref = camera_dalpha_coherence(
            truth_camera_frames,
            truth_dalpha_wave,
            valid_mask=valid_mask,
            dt_frame_s=dt_frame_s,
            fs=fs,
        )
        out["truth_cam_dalpha_env_pearson"] = ref["cam_dalpha_env_pearson"]
        out["truth_cam_dalpha_env_spearman"] = ref["cam_dalpha_env_spearman"]
        if math.isfinite(out["cam_dalpha_env_pearson"]) and math.isfinite(
            ref["cam_dalpha_env_pearson"]
        ):
            out["cam_dalpha_coherence_abs_err"] = abs(
                out["cam_dalpha_env_pearson"] - ref["cam_dalpha_env_pearson"]
            )
        else:
            out["cam_dalpha_coherence_abs_err"] = float("nan")
    return out


def _ssim_2d_single(
    img_p: np.ndarray,
    img_t: np.ndarray,
    *,
    data_range: float,
    sigma: float = 1.5,
) -> float:
    """Wang et al. (2004) 2D SSIM with Gaussian window in pure NumPy/SciPy."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_p = ndimage.gaussian_filter(img_p, sigma=sigma, mode="reflect")
    mu_t = ndimage.gaussian_filter(img_t, sigma=sigma, mode="reflect")
    mu_p2 = mu_p * mu_p
    mu_t2 = mu_t * mu_t
    mu_pt = mu_p * mu_t
    sig_p2 = np.maximum(ndimage.gaussian_filter(img_p * img_p, sigma=sigma, mode="reflect") - mu_p2, 0.0)
    sig_t2 = np.maximum(ndimage.gaussian_filter(img_t * img_t, sigma=sigma, mode="reflect") - mu_t2, 0.0)
    sig_pt = ndimage.gaussian_filter(img_p * img_t, sigma=sigma, mode="reflect") - mu_pt
    num = (2.0 * mu_pt + c1) * (2.0 * sig_pt + c2)
    den = (mu_p2 + mu_t2 + c1) * (sig_p2 + sig_t2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def camera_psnr_ssim(
    pred_frames: np.ndarray,
    truth_frames: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    data_range: float | None = None,
    psnr_cap_db: float = 100.0,
) -> dict[str, float]:
    """Compute standard PSNR (dB), 2D SSIM, RMSE, and NRMSE on valid camera frames."""
    p_arr, p_vm = _to_nfhw(pred_frames, valid_mask)
    t_arr, t_vm = _to_nfhw(truth_frames, valid_mask)
    if p_arr.shape != t_arr.shape:
        raise ValueError(f"Shape mismatch: pred {p_arr.shape} vs truth {t_arr.shape}")
    vm = p_vm & t_vm
    p_flat = p_arr[vm]
    t_flat = t_arr[vm]
    if p_flat.shape[0] == 0:
        return {
            "psnr_db": float("nan"),
            "ssim": float("nan"),
            "rmse": float("nan"),
            "nrmse": float("nan"),
            "n_valid_frames": 0,
        }

    if data_range is None:
        dr = float(np.max(t_flat) - np.min(t_flat))
        if not math.isfinite(dr) or dr <= 1e-8:
            dr = 1.0
    else:
        dr = float(data_range)

    t_std = float(np.std(t_flat))
    mse_all = float(np.mean((p_flat - t_flat) ** 2))
    rmse = math.sqrt(mse_all)
    nrmse = float(rmse / t_std) if t_std > 1e-12 else float("nan")

    psnr_vals: list[float] = []
    ssim_vals: list[float] = []
    for pf, tf in zip(p_flat, t_flat):
        mse_f = float(np.mean((pf - tf) ** 2))
        if mse_f <= 1e-15:
            psnr_vals.append(float(psnr_cap_db))
        else:
            psnr_vals.append(min(float(psnr_cap_db), float(10.0 * math.log10((dr * dr) / mse_f))))
        ssim_vals.append(_ssim_2d_single(pf, tf, data_range=dr))

    return {
        "psnr_db": float(np.mean(psnr_vals)),
        "ssim": float(np.mean(ssim_vals)),
        "rmse": float(rmse),
        "nrmse": float(nrmse),
        "n_valid_frames": int(p_flat.shape[0]),
    }


def compute_camera_composite_score(
    camera_metrics_doc: dict[str, Any] | None,
    *,
    fwd_scale: float = 2.0,
) -> float:
    """Compute bounded ``[0, 1]`` camera realism score for ``S_phys`` checkpoint selection.

    Combines domain-agnostic FWD (lower is better), STREAM-T temporal dynamics
    score (ideal 1.0), and spatial high-frequency sharpness ratio (ideal 1.0).
    Returns ``NaN`` when camera metrics are absent so ``S_phys`` can cleanly
    renormalize weights.
    """
    if not isinstance(camera_metrics_doc, dict):
        return float("nan")
    fwd = camera_metrics_doc.get("fwd")
    if fwd is None:
        fwd = camera_metrics_doc.get("fwd_haar")
    st = camera_metrics_doc.get("stream_t_score")
    hf = camera_metrics_doc.get("hf_sharpness_ratio")

    terms: list[tuple[float, float]] = []
    if fwd is not None and math.isfinite(float(fwd)):
        terms.append((0.45, 1.0 / (1.0 + max(0.0, float(fwd)) / max(float(fwd_scale), 1e-6))))
    if st is not None and math.isfinite(float(st)):
        terms.append((0.35, float(np.clip(float(st), 0.0, 1.0))))
    if hf is not None and math.isfinite(float(hf)):
        hf_f = float(hf)
        sharp_term = 0.0 if hf_f <= 1e-9 else math.exp(-abs(math.log(hf_f)))
        terms.append((0.20, float(sharp_term)))

    if not terms:
        return float("nan")
    w_sum = sum(w for w, _ in terms)
    return float(sum(w * v for w, v in terms) / w_sum)


def evaluate_camera_suite(
    pred_frames: np.ndarray,
    truth_frames: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    pred_dalpha: np.ndarray | None = None,
    truth_dalpha: np.ndarray | None = None,
    dt_frame_s: float = 0.005,
    fs_dalpha: float = impulse_metrics.MAST_FASTTS_FS,
    wavelets: Sequence[str] = ("haar", "db2"),
    wpt_level: int = 3,
    hf_cutoff: float = 0.125,
) -> dict[str, Any]:
    """Run the complete IGNITE MAST v3 camera video evaluation suite."""
    out: dict[str, Any] = {}

    fwd_primary: dict[str, Any] | None = None
    for wav in wavelets:
        res = frechet_wavelet_distance(
            truth_frames,
            pred_frames,
            wavelet=wav,
            level=wpt_level,
            valid_real=valid_mask,
            valid_gen=valid_mask,
        )
        out[f"fwd_{wav}"] = res["fwd"]
        out[f"fwd_{wav}_low_freq"] = res["fwd_low_freq"]
        out[f"fwd_{wav}_high_freq"] = res["fwd_high_freq"]
        if fwd_primary is None:
            fwd_primary = res
    if fwd_primary is not None:
        out["fwd"] = fwd_primary["fwd"]
        out["fwd_low_freq"] = fwd_primary["fwd_low_freq"]
        out["fwd_high_freq"] = fwd_primary["fwd_high_freq"]
        out["n_valid_frames"] = fwd_primary["n_real_frames"]

    out.update(
        stream_t_temporal_dynamics(pred_frames, truth_frames, valid_mask=valid_mask)
    )
    psd = spatial_radial_psd_metrics(
        pred_frames, truth_frames, valid_mask=valid_mask, hf_cutoff=hf_cutoff
    )
    out["hf_sharpness_ratio"] = psd["hf_sharpness_ratio"]
    out["effective_k_res"] = psd["effective_k_res"]
    out["radial_psd_log10_mae"] = psd["radial_psd_log10_mae"]
    out["spec_div"] = psd["spec_div"]
    out["radial_psd"] = {
        "k_centers": psd["k_centers"],
        "psd_true": psd["psd_true"],
        "psd_pred": psd["psd_pred"],
        "psd_ratio": psd["psd_ratio"],
        "amp_ratio": psd["amp_ratio"],
    }

    ps = camera_psnr_ssim(pred_frames, truth_frames, valid_mask=valid_mask)
    out["psnr_db"] = ps["psnr_db"]
    out["ssim"] = ps["ssim"]
    out["rmse"] = ps["rmse"]
    out["nrmse"] = ps["nrmse"]

    if pred_dalpha is not None:
        coh = camera_dalpha_coherence(
            pred_frames,
            pred_dalpha,
            valid_mask=valid_mask,
            dt_frame_s=dt_frame_s,
            fs=fs_dalpha,
            truth_camera_frames=truth_frames if truth_dalpha is not None else None,
            truth_dalpha_wave=truth_dalpha,
        )
        out.update(coh)

    out["camera_score"] = compute_camera_composite_score(out)
    return spectral_metrics.sanitize_json(out)
