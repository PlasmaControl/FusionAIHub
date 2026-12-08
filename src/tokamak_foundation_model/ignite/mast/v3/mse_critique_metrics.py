"""MSE-vs-Generative Proof Package & Full Probabilistic Calibration Suite for IGNITE MAST v3.

Implements the four mathematically grounded ML proofs demonstrating why point-wise
MSE penalizes physical realism and how a probabilistic world model spans the full
perception-distortion Pareto frontier (Blau & Michaeli CVPR 2018; Subich et al.
ICML 2025; GenCast Nature 2024; WeatherBench 2 2024; ChaosBench NeurIPS 2024;
Gneiting & Raftery JASA 2007):

1. **Proof 1 (`compute_ensemble_convergence_and_blur`, Fig 1 "MAST GenCast Fig. 2"):**
   Physical-space ensemble-mean NRMSE(K) vs theoretical Blau-Michaeli curve
   ``sqrt((1 + 1/K)/2) * NRMSE(1)``, paired with physical realism collapse
   (2D sharpness, high-k PSD, TokEye F1, Peak Contrast dB, ELM p99, flatness F4)
   on ``y_bar_K`` vs sharp individual samples ``y^(j)``.
2. **Proof 2 (`compute_perception_distortion_frontier`, Fig 2 "Blau-Michaeli Frontier"):**
   Empirical (Distortion, Physical Perception Error) frontier across Persistence,
   Blurred GT, Deterministic MSE, IGNITE v3 Single Samples, and IGNITE v3 Ensemble
   Mean ``y_bar_K`` with transition vector showing one generative model spans both
   corners of the tradeoff.
3. **Proof 3 (`compute_subich_spectral_coherence`, Fig 3 "Subich Spectral Law"):**
   Per-frequency/wavenumber Amplitude Ratio ``A(f) = sqrt(PSD_pred / PSD_true)``,
   Spectral Coherence ``Coh(f) = |S_xy| / sqrt(S_xx S_yy)``, Effective Resolution
   ``f_eff`` (highest frequency where ``A(f) >= 0.5``), and ChaosBench
   ``SpecDiv`` / ``SpecRes`` on both 1D waveforms and 2D spectrograms/camera.
4. **Proof 4 (`compute_jensen_nonlinear_audit`, Fig 4 "Jensen's Inequality Audit"):**
   Systematic bias, tail p95/p99 ratios, Brier Skill Score (BSS), and exceedance
   precision/recall on nonlinear physical observables (Mirnov |B~|^2 & peak dB,
   D-alpha/SXR ELM rate / p99 excess / F4, slow core pressure n_e*T_e, Greenwald
   fraction proxy, stored-energy proxy beta_N*I_p).
5. **Full Probabilistic Calibration Suite (all modalities):**
   Fair CRPS (raw + multiscale avg/max pooled), unbiased multivariate Energy Score
   (beta=1), finite-ensemble corrected Spread-Skill ratio vs lead time, Rank
   Histograms (chi2 + Wasserstein distance from uniform), and shot-level bootstrap
   95% confidence intervals.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal, stats

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r".*torch\.jit\.script.*is deprecated.*",
        category=FutureWarning,
    )
    from ..v2 import impulse_metrics, spectral_metrics

# Colorblind-safe Okabe-Ito publication palette
OKABE_ITO: dict[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "grey": "#7F7F7F",
}

_MODEL_STYLE_ORDER: tuple[tuple[str, str, str], ...] = (
    (OKABE_ITO["blue"], "o", "-"),
    (OKABE_ITO["vermillion"], "s", "--"),
    (OKABE_ITO["bluish_green"], "^", "-"),
    (OKABE_ITO["orange"], "D", "-."),
    (OKABE_ITO["reddish_purple"], "v", ":"),
    (OKABE_ITO["sky_blue"], "P", "--"),
    (OKABE_ITO["black"], "X", "-"),
    (OKABE_ITO["grey"], "*", ":"),
)


def _get_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save_figure_png_pdf(fig: Any, out_dir: Path | str, stem: str, *, dpi: int = 300) -> tuple[Path, Path]:
    """Save a matplotlib figure as both PNG and PDF and close it cleanly."""
    plt = _get_plt()
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    png_path = odir / f"{stem}.png"
    pdf_path = odir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=int(dpi), bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


# ===========================================================================
# 1. Bootstrap CIs & Full Probabilistic Calibration Suite (ALL Modalities)
# ===========================================================================


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    stat: str = "mean",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Non-parametric bootstrap confidence interval over shot-level scalar values."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    fin = arr[np.isfinite(arr)]
    n = int(fin.size)
    if n == 0:
        return {
            "estimate": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "std": float("nan"),
            "n": 0,
        }

    fn = np.median if stat == "median" else np.mean
    est = float(fn(fin))
    if n == 1:
        return {
            "estimate": est,
            "ci_low": est,
            "ci_high": est,
            "std": 0.0,
            "n": 1,
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_vals = np.median(fin[idx], axis=1) if stat == "median" else np.mean(fin[idx], axis=1)
    lo = float(np.quantile(boot_vals, float(alpha) / 2.0))
    hi = float(np.quantile(boot_vals, 1.0 - float(alpha) / 2.0))
    return {
        "estimate": est,
        "ci_low": lo,
        "ci_high": hi,
        "std": float(np.std(boot_vals, ddof=1)),
        "n": n,
    }


def paired_bootstrap_test(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    stat: str = "mean",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Paired shot-level bootstrap test for ``values_a - values_b``."""
    a = np.asarray(values_a, dtype=np.float64).reshape(-1)
    b = np.asarray(values_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must match in length: {a.shape} vs {b.shape}")
    fin = np.isfinite(a) & np.isfinite(b)
    diff = a[fin] - b[fin]
    res = bootstrap_ci(diff, stat=stat, n_boot=n_boot, alpha=alpha, seed=seed)
    n = int(diff.size)
    if n < 2:
        res["p_value"] = float("nan")
        return res
    rng = np.random.default_rng(int(seed) + 17)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_d = np.median(diff[idx], axis=1) if stat == "median" else np.mean(diff[idx], axis=1)
    p_pos = float(np.mean(boot_d >= 0.0))
    p_neg = float(np.mean(boot_d <= 0.0))
    res["p_value"] = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return res


def fair_crps(
    ensemble: np.ndarray,
    truth: np.ndarray,
    *,
    ensemble_axis: int = 0,
    mask: np.ndarray | None = None,
    return_per_element: bool = False,
) -> float | np.ndarray:
    """Exact unbiased Fair CRPS (Ferro 2014; GenCast Eq. 3) in ``O(K log K)`` time.

    Computes::

        CRPS_fair = (1/K) sum_k |y_hat^(k) - y| - 1/(2 K (K-1)) sum_{j != k} |y_hat^(j) - y_hat^(k)|

    When ``K == 1`` (deterministic forecast), the spread term is zero and Fair CRPS
    reduces to MAE.
    """
    ens = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    ens_k = np.moveaxis(ens, ensemble_axis, 0)  # (K, *shape)
    if ens_k.shape[1:] != y.shape:
        raise ValueError(
            f"Ensemble shape {ens.shape} (axis {ensemble_axis}) incompatible with truth {y.shape}"
        )
    k_size = int(ens_k.shape[0])
    if k_size < 1:
        raise ValueError("Ensemble must contain at least 1 member")

    valid = np.isfinite(y) & np.isfinite(ens_k).all(axis=0)
    if mask is not None:
        m = np.broadcast_to(np.asarray(mask, dtype=bool), y.shape)
        valid = valid & m

    if not valid.any():
        if return_per_element:
            return np.full(y.shape, np.nan, dtype=np.float64)
        return float("nan")

    # Compute on valid positions only for speed & NaN safety
    e_v = ens_k[:, valid]  # (K, M_valid)
    y_v = y[valid]         # (M_valid,)
    mae_v = np.mean(np.abs(e_v - y_v[None, :]), axis=0)
    if k_size >= 2:
        e_sorted = np.sort(e_v, axis=0)
        weights = (2.0 * np.arange(k_size, dtype=np.float64) - (k_size - 1.0))[:, None]
        # sum_{j < k} (x_(k) - x_(j)) = sum_i (2i - K + 1) x_(i)
        # spread_term = (1 / (2 K (K - 1))) * 2 * sum_{j < k} (x_(k) - x_(j))
        spread_v = np.sum(weights * e_sorted, axis=0) / float(k_size * (k_size - 1))
        crps_v = mae_v - spread_v
    else:
        crps_v = mae_v

    if return_per_element:
        out = np.full(y.shape, np.nan, dtype=np.float64)
        out[valid] = crps_v
        return out
    return float(np.mean(crps_v))


def _pool_array_along_axes(
    arr: np.ndarray,
    scale: int,
    axes: Sequence[int],
    mode: str = "avg",
) -> np.ndarray:
    """Non-overlapping ``avg`` or ``max`` pooling along ``axes`` by factor ``scale``."""
    s = int(scale)
    if s <= 1:
        return arr
    out = arr
    for ax in axes:
        ax_norm = ax % out.ndim
        dim = out.shape[ax_norm]
        n_blocks = dim // s
        if n_blocks < 1:
            # Pool full axis when shorter than scale
            if mode == "max":
                out = np.max(out, axis=ax_norm, keepdims=True)
            else:
                out = np.mean(out, axis=ax_norm, keepdims=True)
            continue
        sl = [slice(None)] * out.ndim
        sl[ax_norm] = slice(0, n_blocks * s)
        trimmed = out[tuple(sl)]
        new_shape = trimmed.shape[:ax_norm] + (n_blocks, s) + trimmed.shape[ax_norm + 1 :]
        reshaped = trimmed.reshape(new_shape)
        if mode == "max":
            out = np.max(reshaped, axis=ax_norm + 1)
        else:
            out = np.mean(reshaped, axis=ax_norm + 1)
    return out


def multiscale_fair_crps(
    ensemble: np.ndarray,
    truth: np.ndarray,
    *,
    scales: Sequence[int] = (1, 4, 16),
    ensemble_axis: int = 0,
    pool_axes: Sequence[int] | None = None,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute raw and multiscale avg-/max-pooled Fair CRPS across ``scales``.

    Works seamlessly for 1D waveforms, slow time series, 2D spectrograms, and
    camera videos. ``pool_axes`` indexes into ``truth`` (defaults to the last
    axis for 1D/2D arrays and last two axes for >=3D spatial/spectrogram fields).
    """
    ens = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    ens_k = np.moveaxis(ens, ensemble_axis, 0)  # (K, *y.shape)
    if ens_k.shape[1:] != y.shape:
        raise ValueError(
            f"Ensemble shape {ens.shape} incompatible with truth shape {y.shape}"
        )

    if pool_axes is None:
        if y.ndim == 1:
            p_axes = (0,)
        elif y.ndim == 2:
            p_axes = (1,)
        else:
            p_axes = (y.ndim - 2, y.ndim - 1)
    else:
        p_axes = tuple(ax % y.ndim for ax in pool_axes)

    # Shift pool axes by +1 for ens_k which has ensemble dim at axis 0
    ens_pool_axes = tuple(ax + 1 for ax in p_axes)

    # Replace masked/non-finite entries carefully for pooling
    valid_y = np.isfinite(y) & np.isfinite(ens_k).all(axis=0)
    if mask is not None:
        valid_y = valid_y & np.broadcast_to(np.asarray(mask, dtype=bool), y.shape)

    raw_crps = float(fair_crps(ens_k, y, ensemble_axis=0, mask=valid_y))
    by_scale: dict[str, dict[str, float]] = {}
    avg_vals: list[float] = []
    max_vals: list[float] = []

    y_clean = np.where(valid_y, y, 0.0)
    e_clean = np.where(valid_y[None, ...], ens_k, 0.0)
    vm_f = valid_y.astype(np.float64)

    for sc in scales:
        s = int(sc)
        if s <= 1:
            c_avg = raw_crps
            c_max = raw_crps
        else:
            vm_p = _pool_array_along_axes(vm_f, s, p_axes, mode="avg") >= 0.5
            y_avg = _pool_array_along_axes(y_clean, s, p_axes, mode="avg")
            e_avg = _pool_array_along_axes(e_clean, s, ens_pool_axes, mode="avg")
            c_avg = float(fair_crps(e_avg, y_avg, ensemble_axis=0, mask=vm_p))

            # For max pooling, set invalid elements to -inf before pooling
            y_for_max = np.where(valid_y, y, -np.inf)
            e_for_max = np.where(valid_y[None, ...], ens_k, -np.inf)
            y_max = _pool_array_along_axes(y_for_max, s, p_axes, mode="max")
            e_max = _pool_array_along_axes(e_for_max, s, ens_pool_axes, mode="max")
            vm_max = vm_p & np.isfinite(y_max) & np.isfinite(e_max).all(axis=0)
            c_max = float(fair_crps(e_max, y_max, ensemble_axis=0, mask=vm_max))

        by_scale[str(s)] = {"crps_avg": c_avg, "crps_max": c_max}
        if math.isfinite(c_avg):
            avg_vals.append(c_avg)
        if math.isfinite(c_max):
            max_vals.append(c_max)

    return {
        "crps_raw": raw_crps,
        "crps_avg_mean": float(np.mean(avg_vals)) if avg_vals else float("nan"),
        "crps_max_mean": float(np.mean(max_vals)) if max_vals else float("nan"),
        "by_scale": by_scale,
    }


def energy_score(
    ensemble: np.ndarray,
    truth: np.ndarray,
    *,
    beta: float = 1.0,
    batched: bool | None = None,
    normalize_std: float | np.ndarray | None = None,
    return_per_item: bool = False,
) -> float | tuple[float, np.ndarray]:
    """Exact unbiased multivariate Energy Score (Gneiting & Raftery 2007, Eq. 22).

    Strictly proper for ``beta in (0, 2)`` (default ``beta = 1.0``)::

        ES_beta = (1/K) sum_k ||y_hat^(k) - y||_2^beta
                  - 1/(2 K (K - 1)) sum_{j != k} ||y_hat^(j) - y_hat^(k)||_2^beta

    Accepts either:
      - Unbatched: ``ensemble (K, *D)`` and ``truth (*D)``
      - Batched:   ``ensemble (N, K, *D)`` and ``truth (N, *D)``
    """
    ens = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)

    if batched is None:
        if ens.ndim == y.ndim + 1 and ens.shape[1:] == y.shape:
            is_batched = False
        elif ens.ndim == y.ndim + 1 and ens.ndim >= 2 and ens.shape[0] == y.shape[0] and ens.shape[2:] == y.shape[1:]:
            # Ambiguous only when shape[0] == K; check ens.shape[2:] == y.shape[1:]
            is_batched = True
        elif ens.ndim >= 3 and ens.shape[0] == y.shape[0] and ens.shape[2:] == y.shape[1:]:
            is_batched = True
        else:
            raise ValueError(f"Incompatible shapes: ensemble {ens.shape} vs truth {y.shape}")
    else:
        is_batched = bool(batched)

    if not is_batched:
        ens_b = ens[None, ...]
        y_b = y[None, ...]
    else:
        ens_b = ens
        y_b = y

    n_items, k_size = int(ens_b.shape[0]), int(ens_b.shape[1])
    if k_size < 1:
        raise ValueError("Ensemble must have K >= 1")
    if not (0.0 < float(beta) <= 2.0):
        raise ValueError(f"beta must be in (0, 2], got {beta}")

    if normalize_std is not None:
        sc = np.asarray(normalize_std, dtype=np.float64)
        sc = np.where(np.isfinite(sc) & (sc > 1e-12), sc, 1.0)
        ens_b = ens_b / sc
        y_b = y_b / sc

    per_item = np.full(n_items, np.nan, dtype=np.float64)
    b_exp = float(beta)
    for i in range(n_items):
        ei = ens_b[i].reshape(k_size, -1)  # (K, D)
        yi = y_b[i].reshape(-1)            # (D,)
        fin = np.isfinite(yi) & np.isfinite(ei).all(axis=0)
        if not fin.any():
            continue
        ef = ei[:, fin]
        yf = yi[fin]
        # Scale by 1 / sqrt(D) so Energy Score magnitude stays comparable across vector dimensions
        d_scale = math.sqrt(float(ef.shape[1]))
        term1 = float(np.mean((np.linalg.norm(ef - yf[None, :], axis=1) / d_scale) ** b_exp))
        if k_size >= 2:
            # Pairwise Euclidean distances (K, K)
            diff = ef[:, None, :] - ef[None, :, :]
            pdist = np.linalg.norm(diff, axis=-1) / d_scale
            iu, ju = np.triu_indices(k_size, k=1)
            # 1 / (2 K (K - 1)) * 2 * sum_{j < k} ||x_j - x_k||^beta
            term2 = float(np.sum(pdist[iu, ju] ** b_exp) / float(k_size * (k_size - 1)))
            per_item[i] = term1 - term2
        else:
            per_item[i] = term1

    fin_scores = per_item[np.isfinite(per_item)]
    mean_es = float(np.mean(fin_scores)) if fin_scores.size > 0 else float("nan")
    if return_per_item:
        return mean_es, per_item
    return mean_es


def spread_skill_vs_lead(
    ensemble: np.ndarray,
    truth: np.ndarray,
    *,
    time_axis: int = -1,
    ensemble_axis: int = 1,
    sample_axis: int = 0,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Finite-ensemble corrected Spread-Skill ratio vs lead step.

    Uses the unbiased finite-ensemble correction factor ``sqrt((K + 1) / K)``
    (Fortin et al. 2014; WeatherBench 2 Eq. 11). Ideal calibrated ensemble gives
    ``spread_skill_ratio == 1.0``; deterministic MSE gives ``0.0``.
    """
    ens = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    if ens.ndim == y.ndim + 1 and ens.shape[1:] == y.shape:
        # Unbatched (K, *D) -> promote to (1, K, *D), shifting time_axis by +1 for prepended sample dim
        orig_y_ndim = y.ndim
        ens = ens[None, ...]
        y = y[None, ...]
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)[None, ...]
        sample_axis = 0
        ensemble_axis = 1
        time_axis = (time_axis % orig_y_ndim) + 1

    e_ax = ensemble_axis % ens.ndim
    s_ax = sample_axis % ens.ndim
    # Move sample_axis -> 0, ensemble_axis -> 1
    ens_nk = np.moveaxis(ens, (s_ax, e_ax), (0, 1))  # (N, K, *rest)
    y_n = np.moveaxis(y, sample_axis % y.ndim, 0)    # (N, *rest)
    if ens_nk.shape[0] != y_n.shape[0] or ens_nk.shape[2:] != y_n.shape[1:]:
        raise ValueError(f"Shape mismatch: ensemble {ens.shape} vs truth {y.shape}")

    t_ax_y = time_axis % y_n.ndim
    if t_ax_y == 0:
        raise ValueError("time_axis cannot be the same as sample_axis")

    # Move time axis to axis 1 of y_n (and axis 2 of ens_nk)
    y_nt = np.moveaxis(y_n, t_ax_y, 1)            # (N, T, *feat)
    ens_nkt = np.moveaxis(ens_nk, t_ax_y + 1, 2)  # (N, K, T, *feat)
    if mask is not None:
        m_n = np.moveaxis(np.asarray(mask, dtype=bool), sample_axis % np.asarray(mask).ndim, 0)
        m_nt = np.broadcast_to(np.moveaxis(m_n, t_ax_y, 1) if m_n.ndim == y_n.ndim else m_n[:, :, None], y_nt.shape)
    else:
        m_nt = np.ones(y_nt.shape, dtype=bool)

    n_sh, k_size, t_len = ens_nkt.shape[:3]
    ens_flat = ens_nkt.reshape(n_sh, k_size, t_len, -1)
    y_flat = y_nt.reshape(n_sh, t_len, -1)
    m_flat = m_nt.reshape(n_sh, t_len, -1)

    spread_list: list[float] = []
    skill_list: list[float] = []
    ssr_list: list[float] = []
    n_active_list: list[int] = []
    corr_factor = math.sqrt((k_size + 1.0) / float(k_size)) if k_size >= 2 else 0.0

    for t in range(t_len):
        yt = y_flat[:, t, :]       # (N, F)
        et = ens_flat[:, :, t, :]  # (N, K, F)
        mt = m_flat[:, t, :] & np.isfinite(yt) & np.isfinite(et).all(axis=1)
        if not mt.any():
            spread_list.append(float("nan"))
            skill_list.append(float("nan"))
            ssr_list.append(float("nan"))
            n_active_list.append(0)
            continue
        n_active_list.append(int(mt.any(axis=1).sum()))
        # Select valid (shot, feature) pairs
        e_mean = np.mean(et, axis=1)  # (N, F)
        skill = math.sqrt(float(np.mean((e_mean[mt] - yt[mt]) ** 2)))
        if k_size >= 2:
            e_var = np.var(et, axis=1, ddof=1)  # (N, F)
            spread = corr_factor * math.sqrt(float(np.mean(e_var[mt])))
            ssr = float(spread / skill) if skill > 1e-12 else float("nan")
        else:
            spread = 0.0
            ssr = 0.0
        spread_list.append(float(spread))
        skill_list.append(float(skill))
        ssr_list.append(float(ssr))

    fin_ssr = [v for v in ssr_list if math.isfinite(v)]
    return {
        "spread_vs_lead": spread_list,
        "skill_vs_lead": skill_list,
        "spread_skill_vs_lead": ssr_list,
        "n_active_vs_lead": n_active_list,
        "mean_spread_skill_ratio": float(np.mean(fin_ssr)) if fin_ssr else float("nan"),
        "mean_spread": float(np.nanmean(spread_list)) if any(math.isfinite(v) for v in spread_list) else float("nan"),
        "mean_skill": float(np.nanmean(skill_list)) if any(math.isfinite(v) for v in skill_list) else float("nan"),
    }


def rank_histogram(
    ensemble: np.ndarray,
    truth: np.ndarray,
    *,
    ensemble_axis: int = 0,
    mask: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Talagrand rank histogram with randomized tie-breaking, chi2, and Wasserstein distance.

    For a calibrated K-member ensemble, ranks are uniform on ``{0, 1, ..., K}``.
    Wasserstein-1 distance is computed on normalized bin positions ``i / K in [0, 1]``
    against the discrete uniform distribution (``0.0`` = perfectly uniform).
    """
    ens = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    ens_k = np.moveaxis(ens, ensemble_axis, 0)  # (K, *shape)
    if ens_k.shape[1:] != y.shape:
        raise ValueError(f"Ensemble {ens.shape} incompatible with truth {y.shape}")

    k_size = int(ens_k.shape[0])
    valid = np.isfinite(y) & np.isfinite(ens_k).all(axis=0)
    if mask is not None:
        valid = valid & np.broadcast_to(np.asarray(mask, dtype=bool), y.shape)
    if not valid.any():
        return {
            "counts": [0] * (k_size + 1),
            "frequencies": [float("nan")] * (k_size + 1),
            "n_obs": 0,
            "chi2_stat": float("nan"),
            "chi2_pvalue": float("nan"),
            "wasserstein_uniform": float("nan"),
        }

    e_v = ens_k[:, valid]  # (K, M)
    y_v = y[valid]         # (M,)
    n_obs = int(y_v.size)

    less = np.sum(e_v < y_v[None, :], axis=0)
    equal = np.sum(e_v == y_v[None, :], axis=0)
    ranks = less.astype(np.int64)
    if np.any(equal > 0):
        rng = np.random.default_rng(int(seed))
        tie_idx = np.flatnonzero(equal > 0)
        ranks[tie_idx] += rng.integers(0, equal[tie_idx] + 1)

    counts = np.bincount(ranks, minlength=k_size + 1).astype(np.int64)
    freqs = counts.astype(np.float64) / float(n_obs)
    expected = np.full(k_size + 1, float(n_obs) / float(k_size + 1), dtype=np.float64)
    chi2_res = stats.chisquare(counts, f_exp=expected)

    bin_pos = np.linspace(0.0, 1.0, k_size + 1)
    unif_w = np.full(k_size + 1, 1.0 / float(k_size + 1), dtype=np.float64)
    w_dist = float(stats.wasserstein_distance(bin_pos, bin_pos, freqs, unif_w))

    return {
        "counts": [int(c) for c in counts],
        "frequencies": [float(f) for f in freqs],
        "n_obs": n_obs,
        "chi2_stat": float(chi2_res.statistic),
        "chi2_pvalue": float(chi2_res.pvalue),
        "wasserstein_uniform": w_dist,
    }


def evaluate_probabilistic_calibration(
    ensemble: np.ndarray,
    truth: np.ndarray,
    *,
    scales: Sequence[int] = (1, 4, 16),
    time_axis: int = -1,
    pool_axes: Sequence[int] | None = None,
    normalize_std: float | None = None,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Unified probabilistic calibration scorecard for ANY modality (Mirnov, FastTS, Slow, Camera).

    Expects batched ``ensemble (N, K, *D)`` and ``truth (N, *D)`` (or unbatched
    ``(K, *D)`` and ``(*D)``, automatically promoted to ``N=1``).
    """
    ens = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    if ens.ndim == y.ndim + 1 and ens.shape[1:] == y.shape:
        ens = ens[None, ...]
        y = y[None, ...]
    if ens.shape[0] != y.shape[0] or ens.shape[2:] != y.shape[1:]:
        raise ValueError(f"Expected ensemble (N, K, *D) and truth (N, *D), got {ens.shape} vs {y.shape}")

    n_shots = int(y.shape[0])
    # Per-shot Fair CRPS and Energy Score for shot-level bootstrap 95% CIs
    crps_per_shot: list[float] = []
    crps_avg_per_shot: list[float] = []
    crps_max_per_shot: list[float] = []
    by_scale_acc: dict[str, dict[str, list[float]]] = {
        str(int(sc)): {"crps_avg": [], "crps_max": []} for sc in scales
    }

    for i in range(n_shots):
        sc_i = multiscale_fair_crps(
            ens[i], y[i], scales=scales, ensemble_axis=0, pool_axes=pool_axes
        )
        crps_per_shot.append(sc_i["crps_raw"])
        crps_avg_per_shot.append(sc_i["crps_avg_mean"])
        crps_max_per_shot.append(sc_i["crps_max_mean"])
        for sk, vals in sc_i["by_scale"].items():
            by_scale_acc[sk]["crps_avg"].append(vals["crps_avg"])
            by_scale_acc[sk]["crps_max"].append(vals["crps_max"])

    es_mean, es_per_shot = energy_score(
        ens, y, beta=1.0, batched=True, normalize_std=normalize_std, return_per_item=True
    )
    t_ax = time_axis % y.ndim
    if t_ax == 0 and y.ndim > 1:
        t_ax = y.ndim - 1
    ss_doc = (
        spread_skill_vs_lead(ens, y, time_axis=t_ax, ensemble_axis=1, sample_axis=0)
        if y.ndim >= 2
        else {"mean_spread_skill_ratio": float("nan"), "spread_skill_vs_lead": []}
    )
    rh_doc = rank_histogram(ens, y, ensemble_axis=1, seed=seed)

    by_scale_summary = {
        sk: {
            "crps_avg": float(np.nanmean(d["crps_avg"])) if any(math.isfinite(v) for v in d["crps_avg"]) else float("nan"),
            "crps_max": float(np.nanmean(d["crps_max"])) if any(math.isfinite(v) for v in d["crps_max"]) else float("nan"),
        }
        for sk, d in by_scale_acc.items()
    }

    return spectral_metrics.sanitize_json(
        {
            "n_shots": n_shots,
            "k_ensemble": int(ens.shape[1]),
            "crps_raw": float(np.nanmean(crps_per_shot)),
            "crps_raw_ci": bootstrap_ci(crps_per_shot, n_boot=n_boot, seed=seed),
            "crps_avg_mean": float(np.nanmean(crps_avg_per_shot)),
            "crps_max_mean": float(np.nanmean(crps_max_per_shot)),
            "crps_by_scale": by_scale_summary,
            "energy_score": float(es_mean),
            "energy_score_ci": bootstrap_ci(es_per_shot, n_boot=n_boot, seed=seed + 1),
            "spread_skill": ss_doc,
            "rank_histogram": rh_doc,
        }
    )


# ===========================================================================
# 2. Proof 1: Ensemble Convergence & Physical Blur Collapse ("MAST GenCast Fig. 2")
# ===========================================================================


def _peak_contrast_db(arr: np.ndarray, *, is_log10: bool = False) -> float:
    """99th-percentile over median contrast in dB on physical/linear power or excess."""
    x = np.asarray(arr, dtype=np.float64)
    fin = x[np.isfinite(x)]
    if fin.size < 16:
        return float("nan")
    if is_log10:
        # In log10 power units: 10 * (p99 - median)
        return float(10.0 * (np.percentile(fin, 99.0) - np.median(fin)))
    pos = np.abs(fin - np.median(fin))
    hi = float(np.percentile(pos, 99.0))
    med = float(np.median(pos))
    if med <= 1e-12:
        med = float(np.mean(pos))
    if med <= 1e-12 or hi <= 1e-12:
        return float("nan")
    return float(10.0 * math.log10(hi / med))


def _psd_high_k_ratio(pred: np.ndarray, truth: np.ndarray, *, cutoff: float = 0.125) -> float:
    """High-frequency FFT power ratio ``sum(HF_pred) / sum(HF_truth)`` for 1D or 2D fields."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: {p.shape} vs {t.shape}")
    if t.ndim >= 2 and t.shape[-2] >= 8 and t.shape[-1] >= 8:
        # 2D FFT along last two axes
        h, w = t.shape[-2], t.shape[-1]
        p2 = p.reshape(-1, h, w)
        t2 = t.reshape(-1, h, w)
        ky = np.fft.fftfreq(h)[:, None]
        kx = np.fft.fftfreq(w)[None, :]
        hf = (ky * ky + kx * kx) > float(cutoff) ** 2
        pc = p2 - p2.mean(axis=(-2, -1), keepdims=True)
        tc = t2 - t2.mean(axis=(-2, -1), keepdims=True)
        ep = float((np.abs(np.fft.fft2(pc, axes=(-2, -1))) ** 2)[:, hf].sum())
        et = float((np.abs(np.fft.fft2(tc, axes=(-2, -1))) ** 2)[:, hf].sum())
        return float(ep / et) if et > 1e-15 else float("nan")

    # 1D FFT along last axis
    length = t.shape[-1]
    if length < 4:
        return float("nan")
    p1 = p.reshape(-1, length)
    t1 = t.reshape(-1, length)
    freqs = np.fft.rfftfreq(length)
    hf = freqs > float(cutoff)
    if not hf.any():
        hf = freqs >= freqs[max(1, freqs.size // 2)]
    pc = p1 - p1.mean(axis=-1, keepdims=True)
    tc = t1 - t1.mean(axis=-1, keepdims=True)
    ep = float((np.abs(np.fft.rfft(pc, axis=-1)) ** 2)[:, hf].sum())
    et = float((np.abs(np.fft.rfft(tc, axis=-1)) ** 2)[:, hf].sum())
    return float(ep / et) if et > 1e-15 else float("nan")


def _compute_physical_realism_snapshot(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    modality: str = "generic",
    is_log10: bool = False,
    fs: float = impulse_metrics.MAST_FASTTS_FS,
    tokeye_fn: Callable[[np.ndarray, np.ndarray], Mapping[str, float]] | None = None,
) -> dict[str, float]:
    """Compute core physical sharpness, tail, flatness, and optional TokEye metrics."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    out: dict[str, float] = {}

    # High-k PSD sharpness ratio (always available for 1D or 2D)
    hf_ratio = _psd_high_k_ratio(p, t, cutoff=0.125)
    out["psd_high_k_ratio"] = hf_ratio
    out["sharpness_2d_ratio"] = hf_ratio

    # Amplitude spread ratio (std(pred) / std(truth))
    fin = np.isfinite(p) & np.isfinite(t)
    if fin.any():
        sd_t = float(np.std(t[fin]))
        sd_p = float(np.std(p[fin]))
        out["amplitude_spread_ratio"] = float(sd_p / sd_t) if sd_t > 1e-12 else float("nan")
        # 99th-percentile positive excess ratio
        t_exc = t[fin] - float(np.median(t[fin]))
        p_exc = p[fin] - float(np.median(p[fin]))
        q99_t = float(np.quantile(t_exc, 0.99))
        q99_p = float(np.quantile(p_exc, 0.99))
        out["amp_p99_ratio"] = float(q99_p / q99_t) if abs(q99_t) > 1e-12 else float("nan")
    else:
        out["amplitude_spread_ratio"] = float("nan")
        out["amp_p99_ratio"] = float("nan")

    out["peak_contrast_db"] = _peak_contrast_db(p, is_log10=is_log10)
    out["truth_peak_contrast_db"] = _peak_contrast_db(t, is_log10=is_log10)

    # Multiscale increment flatness F4 along last axis (1D/fastts/slow/spectrogram rows)
    length = t.shape[-1]
    if length >= 8:
        lags = [tau for tau in (1, 2, 4, 8, 16, 32) if tau < length]
        p2d = p.reshape(-1, length)
        t2d = t.reshape(-1, length)
        inter = impulse_metrics.intermittency_agreement(p2d, t2d, lags=lags)
        out["flatness_f4"] = float(inter["pred_short_lag_flatness"])
        out["truth_flatness_f4"] = float(inter["truth_short_lag_flatness"])
        out["flatness_f4_log10_mae"] = float(inter["flatness_f4_log10_mae"])
    else:
        out["flatness_f4"] = float("nan")
        out["truth_flatness_f4"] = float("nan")
        out["flatness_f4_log10_mae"] = float("nan")

    # Optional FastTS burst F1 for 50 kHz waveforms
    if modality == "fastts" and length >= 64:
        try:
            bt = impulse_metrics.burst_timing_f1(p.reshape(-1, length), t.reshape(-1, length), fs=fs)
            out["burst_timing_f1"] = float(bt["burst_timing_f1"])
        except Exception:
            out["burst_timing_f1"] = float("nan")

    # Optional TokEye callback for Mirnov spectrograms
    if tokeye_fn is not None:
        tok = tokeye_fn(t, p)
        if "f1" in tok:
            out["tokeye_f1"] = float(tok["f1"])
        if "other_peak_db" in tok:
            out["tokeye_peak_db"] = float(tok["other_peak_db"])

    return out


def _sample_k_subsets(k_total: int, k: int, max_subsets: int, rng: np.random.Generator) -> list[tuple[int, ...]]:
    """Return exact combinations if small, else random distinct subsets of size ``k``."""
    if k == 1:
        return [(i,) for i in range(k_total)]
    if k >= k_total:
        return [tuple(range(k_total))]
    n_comb = math.comb(k_total, k)
    if n_comb <= max_subsets:
        return list(itertools.combinations(range(k_total), k))
    seen: set[tuple[int, ...]] = set()
    out: list[tuple[int, ...]] = []
    # First add disjoint blocks for low-variance coverage
    perm = rng.permutation(k_total)
    for lo in range(0, k_total - k + 1, k):
        sub = tuple(sorted(int(x) for x in perm[lo : lo + k]))
        if sub not in seen:
            seen.add(sub)
            out.append(sub)
    attempts = 0
    while len(out) < max_subsets and attempts < max_subsets * 6:
        attempts += 1
        sub = tuple(sorted(int(x) for x in rng.choice(k_total, size=k, replace=False)))
        if sub not in seen:
            seen.add(sub)
            out.append(sub)
    return out


def compute_ensemble_convergence_and_blur(
    samples: np.ndarray,
    truth: np.ndarray,
    *,
    det_mse_pred: np.ndarray | None = None,
    blurred_gt: np.ndarray | None = None,
    k_values: Sequence[int] = (1, 2, 4, 8, 16),
    modality: str = "generic",
    is_log10: bool = False,
    norm_std: float | None = None,
    n_subsets: int = 32,
    fs: float = impulse_metrics.MAST_FASTTS_FS,
    tokeye_fn: Callable[[np.ndarray, np.ndarray], Mapping[str, float]] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Proof 1 ("MAST GenCast Fig. 2"): Ensemble-Mean MSE Convergence vs Physical Blur Collapse.

    Given ``K`` independent physical-space decoded rollouts ``samples (K, *D)``
    (or batched ``(N, K, *D)``) and ``truth (*D)`` (or ``(N, *D)``), computes:

    1. ``RMSE(k)`` and ``NRMSE(k)`` of the physical-space ensemble mean
       ``y_bar_k = (1/k) sum_{j=1}^k y_hat^(j)`` for ``k in k_values``, averaged
       over subsets of size ``k`` alongside the theoretical Blau-Michaeli curve
       ``sqrt((1 + 1/k) / 2) * NRMSE(1)``.
    2. Physical realism metrics (2D/1D high-k sharpness, amplitude spread, peak
       contrast dB, p99 tail ratio, flatness F4, and optional TokEye F1 / Burst F1)
       evaluated on BOTH individual samples ``y_hat^(j)`` AND on ``y_bar_k`` for
       every ``k``, plus optional ``det_mse_pred`` and ``blurred_gt``.
    """
    s_arr = np.asarray(samples, dtype=np.float64)
    y_arr = np.asarray(truth, dtype=np.float64)

    if s_arr.ndim == y_arr.ndim + 1 and s_arr.shape[1:] == y_arr.shape:
        # Single-shot (K, *D) -> (1, K, *D)
        s_b = s_arr[None, ...]
        y_b = y_arr[None, ...]
        det_b = np.asarray(det_mse_pred, dtype=np.float64)[None, ...] if det_mse_pred is not None else None
        blur_b = np.asarray(blurred_gt, dtype=np.float64)[None, ...] if blurred_gt is not None else None
    elif s_arr.ndim == y_arr.ndim + 1 and s_arr.shape[0] == y_arr.shape[0] and s_arr.shape[2:] == y_arr.shape[1:]:
        s_b = s_arr
        y_b = y_arr
        det_b = np.asarray(det_mse_pred, dtype=np.float64) if det_mse_pred is not None else None
        blur_b = np.asarray(blurred_gt, dtype=np.float64) if blurred_gt is not None else None
    else:
        raise ValueError(
            f"samples shape {s_arr.shape} incompatible with truth shape {y_arr.shape}"
        )

    n_shots, k_total = int(s_b.shape[0]), int(s_b.shape[1])
    if norm_std is not None and math.isfinite(float(norm_std)) and float(norm_std) > 0.0:
        denom = float(norm_std)
    else:
        fin_y = y_b[np.isfinite(y_b)]
        sd = float(np.std(fin_y)) if fin_y.size > 0 else 1.0
        denom = sd if sd > 1e-12 else 1.0

    ks_eff = sorted({int(k) for k in k_values if 1 <= int(k) <= k_total})
    if 1 not in ks_eff:
        ks_eff.insert(0, 1)
    if k_total not in ks_eff and k_total <= max(k_values, default=k_total):
        ks_eff.append(k_total)
        ks_eff = sorted(set(ks_eff))

    rng = np.random.default_rng(int(seed))
    curve_rows: list[dict[str, Any]] = []
    nrmse_1_ref: float | None = None

    def _rmse_per_shot(pred_b: np.ndarray) -> tuple[float, float, list[float]]:
        per_sh: list[float] = []
        sq_errs: list[float] = []
        for i in range(n_shots):
            fin = np.isfinite(pred_b[i]) & np.isfinite(y_b[i])
            if fin.any():
                mse_i = float(np.mean((pred_b[i][fin] - y_b[i][fin]) ** 2))
                per_sh.append(math.sqrt(mse_i) / denom)
                sq_errs.append(mse_i)
        rmse = math.sqrt(float(np.mean(sq_errs))) if sq_errs else float("nan")
        nrmse = float(rmse / denom) if math.isfinite(rmse) else float("nan")
        return rmse, nrmse, per_sh

    for k in ks_eff:
        subsets = _sample_k_subsets(k_total, k, int(n_subsets), rng)
        rmse_list: list[float] = []
        nrmse_list: list[float] = []
        per_shot_nrmse_acc = np.zeros(n_shots, dtype=np.float64)
        realism_rows: list[dict[str, float]] = []

        # Evaluate realism on up to 8 subsets (keeps compute crisp while smooth)
        n_real_sub = min(len(subsets), 8 if k < k_total else 1)
        for idx_s, sub in enumerate(subsets):
            y_bar = np.mean(s_b[:, list(sub), ...], axis=1)  # (N, *D)
            r_val, nr_val, per_sh = _rmse_per_shot(y_bar)
            rmse_list.append(r_val)
            nrmse_list.append(nr_val)
            if len(per_sh) == n_shots:
                per_shot_nrmse_acc += np.asarray(per_sh, dtype=np.float64)
            if idx_s < n_real_sub:
                realism_rows.append(
                    _compute_physical_realism_snapshot(
                        y_bar,
                        y_b,
                        modality=modality,
                        is_log10=is_log10,
                        fs=fs,
                        tokeye_fn=tokeye_fn,
                    )
                )

        mean_rmse = float(np.nanmean(rmse_list))
        mean_nrmse = float(np.nanmean(nrmse_list))
        if k == 1:
            nrmse_1_ref = mean_nrmse

        # Theoretical Blau-Michaeli / GenCast curve: sqrt((1 + 1/k)/2) * NRMSE(1)
        theo_nrmse = (
            float(math.sqrt((1.0 + 1.0 / float(k)) / 2.0) * nrmse_1_ref)
            if nrmse_1_ref is not None and math.isfinite(nrmse_1_ref)
            else float("nan")
        )

        # Aggregate realism metrics across evaluated subsets
        realism_agg: dict[str, float] = {}
        if realism_rows:
            for mkey in realism_rows[0]:
                vals = [float(r[mkey]) for r in realism_rows if mkey in r and math.isfinite(float(r[mkey]))]
                realism_agg[mkey] = float(np.mean(vals)) if vals else float("nan")

        shot_means = (per_shot_nrmse_acc / float(len(subsets))).tolist()
        curve_rows.append(
            {
                "k": int(k),
                "rmse": mean_rmse,
                "nrmse": mean_nrmse,
                "nrmse_ci": bootstrap_ci(shot_means, n_boot=400, seed=seed + k),
                "theory_blau_michaeli_nrmse": theo_nrmse,
                "n_subsets": int(len(subsets)),
                "realism": realism_agg,
            }
        )

    # Full ensemble mean y_bar_K summary and individual-sample summary
    single_row = curve_rows[0]
    full_row = curve_rows[-1]
    ens_mean_full = np.mean(s_b, axis=1)

    det_summary: dict[str, Any] | None = None
    if det_b is not None:
        d_rmse, d_nrmse, d_sh = _rmse_per_shot(det_b)
        det_summary = {
            "rmse": d_rmse,
            "nrmse": d_nrmse,
            "nrmse_ci": bootstrap_ci(d_sh, n_boot=400, seed=seed + 101),
            "realism": _compute_physical_realism_snapshot(
                det_b, y_b, modality=modality, is_log10=is_log10, fs=fs, tokeye_fn=tokeye_fn
            ),
        }

    blur_summary: dict[str, Any] | None = None
    if blur_b is not None:
        b_rmse, b_nrmse, b_sh = _rmse_per_shot(blur_b)
        blur_summary = {
            "rmse": b_rmse,
            "nrmse": b_nrmse,
            "nrmse_ci": bootstrap_ci(b_sh, n_boot=400, seed=seed + 102),
            "realism": _compute_physical_realism_snapshot(
                blur_b, y_b, modality=modality, is_log10=is_log10, fs=fs, tokeye_fn=tokeye_fn
            ),
        }

    n1 = float(single_row["nrmse"])
    nk = float(full_row["nrmse"])
    s1 = float(single_row["realism"].get("psd_high_k_ratio", float("nan")))
    sk = float(full_row["realism"].get("psd_high_k_ratio", float("nan")))

    return spectral_metrics.sanitize_json(
        {
            "modality": str(modality),
            "n_shots": n_shots,
            "k_total": k_total,
            "norm_std": denom,
            "k_values": [int(r["k"]) for r in curve_rows],
            "curve": curve_rows,
            "single_sample": {
                "nrmse": n1,
                "rmse": float(single_row["rmse"]),
                "realism": single_row["realism"],
            },
            "ensemble_mean": {
                "k": int(full_row["k"]),
                "nrmse": nk,
                "rmse": float(full_row["rmse"]),
                "realism": full_row["realism"],
            },
            "det_mse": det_summary,
            "blurred_gt": blur_summary,
            "nrmse_gain_ratio": float(n1 / nk) if math.isfinite(n1) and math.isfinite(nk) and nk > 1e-12 else float("nan"),
            "sharpness_collapse_ratio": float(sk / s1) if math.isfinite(s1) and math.isfinite(sk) and s1 > 1e-12 else float("nan"),
            "ensemble_mean_shape": list(ens_mean_full.shape),
        }
    )


def plot_proof1_ensemble_convergence(
    result: Mapping[str, Any],
    *,
    out_dir: Path | str,
    stem: str = "fig1_gencast_ensemble_blur",
    hero_panels: Mapping[str, np.ndarray] | None = None,
    title: str = "Proof 1 (MAST GenCast Fig. 2): Ensemble-Mean MSE Wins by Blurring Physics",
) -> tuple[Path, Path]:
    """Render Publication Fig 1: Optional Hero Shot panels + dual-axis NRMSE(K) vs Sharpness."""
    plt = _get_plt()
    curve = result["curve"]
    ks = [int(r["k"]) for r in curve]
    nrmse = [float(r["nrmse"]) for r in curve]
    theo = [float(r["theory_blau_michaeli_nrmse"]) for r in curve]
    sharp = [float(r["realism"].get("psd_high_k_ratio", float("nan"))) for r in curve]
    f4_vals = [float(r["realism"].get("flatness_f4", float("nan"))) for r in curve]

    has_hero = hero_panels is not None and len(hero_panels) >= 2
    if has_hero:
        assert hero_panels is not None
        panel_items = list(hero_panels.items())
        n_pan = len(panel_items)
        fig = plt.figure(figsize=(max(12.0, 2.3 * n_pan), 7.2))
        gs = fig.add_gridspec(2, n_pan, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.18)

        # Determine shared robust color limits from Truth if 2D
        first_arr = np.asarray(panel_items[0][1], dtype=np.float64)
        is_2d = first_arr.ndim == 2
        vmin = float(np.nanpercentile(first_arr, 2.0)) if is_2d else None
        vmax = float(np.nanpercentile(first_arr, 98.0)) if is_2d else None

        for j, (label, arr) in enumerate(panel_items):
            ax = fig.add_subplot(gs[0, j])
            a = np.asarray(arr, dtype=np.float64)
            if a.ndim == 2:
                ax.imshow(a, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.plot(a.reshape(-1), color=OKABE_ITO["blue"] if j > 0 else OKABE_ITO["black"], lw=0.9)
                ax.set_xticks([])
                ax.grid(alpha=0.25)
            ax.set_title(label, fontsize=9.5, fontweight="bold")
        ax_left = fig.add_subplot(gs[1, : max(1, n_pan // 2)])
        ax_right = fig.add_subplot(gs[1, max(1, n_pan // 2) :])
    else:
        fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.5, 4.4))
        fig.subplots_adjust(wspace=0.32)

    # Panel A: NRMSE(K) vs Blau-Michaeli theory + optional Det MSE line
    ax_left.plot(
        ks, nrmse, marker="o", lw=2.2, color=OKABE_ITO["blue"], label=r"IGNITE v3 $\bar{y}_K$ (physical mean)"
    )
    ax_left.plot(
        ks, theo, ls="--", lw=1.8, color=OKABE_ITO["black"], label=r"Blau-Michaeli $\sqrt{(1+1/K)/2}\,\mathrm{NRMSE}(1)$"
    )
    det = result.get("det_mse")
    if isinstance(det, Mapping) and det.get("nrmse") is not None:
        ax_left.axhline(
            float(det["nrmse"]),
            ls=":",
            lw=2.0,
            color=OKABE_ITO["vermillion"],
            label=f"Deterministic MSE ({float(det['nrmse']):.3f})",
        )
    ax_left.set_xscale("log", base=2)
    ax_left.set_xticks(ks)
    ax_left.set_xticklabels([str(k) for k in ks])
    ax_left.set_xlabel("Ensemble Size $K$ (Physical-Space Averaging)", fontsize=10)
    ax_left.set_ylabel("NRMSE (Lower = Better Point Error)", fontsize=10)
    ax_left.set_title("A. Point-Wise NRMSE Drops as $O(1/\\sqrt{K})$", fontsize=10.5, fontweight="bold")
    ax_left.grid(alpha=0.3)
    ax_left.legend(fontsize=8.5, frameon=True)

    # Panel B: Simultaneous collapse of physical sharpness & flatness F4
    ax_right.plot(
        ks, sharp, marker="s", lw=2.2, color=OKABE_ITO["vermillion"], label="High-$k$ PSD Sharpness Ratio (ideal = 1.0)"
    )
    ax_right.axhline(1.0, ls="--", lw=1.2, color=OKABE_ITO["bluish_green"], alpha=0.8, label="Truth Physical Realism (1.0)")
    if isinstance(det, Mapping) and isinstance(det.get("realism"), Mapping):
        ds = det["realism"].get("psd_high_k_ratio")
        if ds is not None and math.isfinite(float(ds)):
            ax_right.axhline(
                float(ds), ls=":", lw=1.8, color=OKABE_ITO["orange"], label=f"Det MSE Sharpness ({float(ds):.2f})"
            )
    ax_right.set_xscale("log", base=2)
    ax_right.set_xticks(ks)
    ax_right.set_xticklabels([str(k) for k in ks])
    ax_right.set_xlabel("Ensemble Size $K$", fontsize=10)
    ax_right.set_ylabel("High-$k$ Sharpness Ratio", fontsize=10, color=OKABE_ITO["vermillion"])
    ax_right.set_ylim(bottom=0.0, top=max(1.25, float(np.nanmax(sharp)) * 1.15) if any(math.isfinite(v) for v in sharp) else 1.25)
    ax_right.grid(alpha=0.3)
    ax_right.set_title("B. Averaging Collapses Physical Sharpness & Extremes", fontsize=10.5, fontweight="bold")

    if any(math.isfinite(v) for v in f4_vals):
        ax_f4 = ax_right.twinx()
        ax_f4.plot(
            ks, f4_vals, marker="^", ls="-.", lw=1.8, color=OKABE_ITO["reddish_purple"], label=r"Increment Flatness $F_4$"
        )
        ax_f4.set_ylabel(r"Flatness $F_4$ (Intermittency)", fontsize=9.5, color=OKABE_ITO["reddish_purple"])
        h1, l1 = ax_right.get_legend_handles_labels()
        h2, l2 = ax_f4.get_legend_handles_labels()
        ax_right.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="upper right", frameon=True)
    else:
        ax_right.legend(fontsize=8.5, loc="upper right", frameon=True)

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99)
    return _save_figure_png_pdf(fig, out_dir, stem)


# ===========================================================================
# 3. Proof 2: Blau-Michaeli Perception-Distortion Frontier (Fig 2)
# ===========================================================================


def _pareto_frontier_indices(xs: Sequence[float], ys: Sequence[float]) -> list[int]:
    """Indices of Pareto non-dominated points (minimizing both ``x`` and ``y``)."""
    valid = [
        i for i, (x, y) in enumerate(zip(xs, ys)) if math.isfinite(x) and math.isfinite(y)
    ]
    # Sort by ascending distortion x, then ascending perception error y
    valid.sort(key=lambda i: (xs[i], ys[i]))
    frontier: list[int] = []
    best_y = float("inf")
    for i in valid:
        if ys[i] < best_y - 1e-12:
            frontier.append(i)
            best_y = ys[i]
    return frontier


def compute_perception_distortion_frontier(
    models: Mapping[str, Mapping[str, float]],
    *,
    distortion_key: str = "nrmse",
    perception_key: str = "perception_error",
    single_sample_name: str = "IGNITE v3 (Single Sample)",
    ensemble_mean_name: str = "IGNITE v3 (Ensemble Mean)",
) -> dict[str, Any]:
    """Proof 2 ("Blau-Michaeli Frontier"): (Distortion, Physical Perception Error) analysis.

    Parameters
    ----------
    models:
        Mapping ``model_name -> metrics_dict`` where each metrics dict provides a
        distortion metric (``nrmse`` / ``vrmse``) and a perception-error metric
        (lower = more physically realistic, e.g., ``jtfs_kad``, ``1 - tokeye_f1``,
        ``flatness_f4_log10_mae``, ``1 - burst_timing_f1``, ``fwd``, or
        ``abs(1 - sharpness_2d_ratio)``). If ``perception_key`` is absent in a
        row, automatically derives ``perception_error`` from available fields.
    """
    points: list[dict[str, Any]] = []
    xs: list[float] = []
    ys: list[float] = []

    for name, row in models.items():
        d_val = row.get(distortion_key)
        if d_val is None:
            d_val = row.get("vrmse", row.get("nrmse", float("nan")))
        d_f = float(d_val) if d_val is not None else float("nan")

        p_val = row.get(perception_key)
        if p_val is None:
            # Graceful fallback hierarchy for physical perception error (lower is better)
            if "jtfs_kad" in row and row["jtfs_kad"] is not None:
                p_val = float(row["jtfs_kad"])
            elif "tokeye_f1" in row and row["tokeye_f1"] is not None:
                p_val = 1.0 - float(row["tokeye_f1"])
            elif "flatness_f4_log10_mae" in row and row["flatness_f4_log10_mae"] is not None:
                p_val = float(row["flatness_f4_log10_mae"])
            elif "burst_timing_f1" in row and row["burst_timing_f1"] is not None:
                p_val = 1.0 - float(row["burst_timing_f1"])
            elif "fwd" in row and row["fwd"] is not None:
                p_val = float(row["fwd"])
            elif "sharpness_2d_ratio" in row and row["sharpness_2d_ratio"] is not None:
                p_val = abs(1.0 - float(row["sharpness_2d_ratio"]))
            else:
                p_val = float("nan")
        p_f = float(p_val) if p_val is not None else float("nan")

        xs.append(d_f)
        ys.append(p_f)
        points.append(
            {
                "name": str(name),
                "distortion": d_f,
                "perception_error": p_f,
                "metrics": {str(k): float(v) for k, v in row.items() if v is not None},
            }
        )

    front_idx = _pareto_frontier_indices(xs, ys)
    front_set = set(front_idx)
    for i, pt in enumerate(points):
        pt["on_pareto_frontier"] = bool(i in front_set)

    # Identify transition arrow from Single-Sample IGNITE v3 -> Ensemble Mean y_bar_K
    arrow: dict[str, Any] | None = None
    pt_map = {p["name"]: p for p in points}
    if single_sample_name in pt_map and ensemble_mean_name in pt_map:
        p0 = pt_map[single_sample_name]
        p1 = pt_map[ensemble_mean_name]
        arrow = {
            "from": single_sample_name,
            "to": ensemble_mean_name,
            "from_xy": [p0["distortion"], p0["perception_error"]],
            "to_xy": [p1["distortion"], p1["perception_error"]],
            "delta_distortion": float(p1["distortion"] - p0["distortion"]),
            "delta_perception_error": float(p1["perception_error"] - p0["perception_error"]),
        }

    return spectral_metrics.sanitize_json(
        {
            "distortion_key": str(distortion_key),
            "perception_key": str(perception_key),
            "points": points,
            "pareto_frontier_names": [points[i]["name"] for i in front_idx],
            "single_to_ensemble_arrow": arrow,
        }
    )


def plot_proof2_perception_distortion(
    frontier_doc: Mapping[str, Any],
    *,
    out_dir: Path | str,
    stem: str = "fig2_blau_michaeli_frontier",
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str = "Proof 2 (Blau & Michaeli 2018): Perception-Distortion Pareto Frontier",
) -> tuple[Path, Path]:
    """Render Publication Fig 2: Blau-Michaeli Perception-Distortion Frontier."""
    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(7.6, 5.4))

    points = frontier_doc["points"]
    pareto_pts = [p for p in points if p.get("on_pareto_frontier")]
    pareto_pts.sort(key=lambda p: float(p["distortion"]))

    if len(pareto_pts) >= 2:
        px = [float(p["distortion"]) for p in pareto_pts]
        py = [float(p["perception_error"]) for p in pareto_pts]
        ax.plot(px, py, ls="--", lw=1.8, color=OKABE_ITO["black"], alpha=0.75, label="Empirical Pareto Frontier", zorder=2)

    for idx, pt in enumerate(points):
        dx = pt.get("distortion")
        py = pt.get("perception_error")
        if dx is None or py is None or not (math.isfinite(float(dx)) and math.isfinite(float(py))):
            continue
        color, marker, _ = _MODEL_STYLE_ORDER[idx % len(_MODEL_STYLE_ORDER)]
        is_front = bool(pt.get("on_pareto_frontier", False))
        ax.scatter(
            [float(dx)],
            [float(py)],
            s=115 if is_front else 80,
            color=color,
            marker=marker,
            edgecolors=OKABE_ITO["black"] if is_front else "none",
            linewidths=1.1,
            label=pt["name"],
            zorder=4,
        )
        ax.annotate(
            pt["name"],
            (float(dx), float(py)),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8.3,
            color=color,
            fontweight="bold" if is_front else "normal",
        )

    arrow = frontier_doc.get("single_to_ensemble_arrow")
    if isinstance(arrow, Mapping):
        x0, y0 = arrow["from_xy"]
        x1, y1 = arrow["to_xy"]
        if all(v is not None and math.isfinite(float(v)) for v in (x0, y0, x1, y1)):
            ax.annotate(
                "",
                xy=(float(x1), float(y1)),
                xytext=(float(x0), float(y0)),
                arrowprops=dict(
                    arrowstyle="-|>,head_width=0.35,head_length=0.6",
                    color=OKABE_ITO["blue"],
                    lw=2.2,
                    connectionstyle="arc3,rad=0.18",
                ),
                zorder=5,
            )
            xm = 0.5 * (float(x0) + float(x1))
            ym = 0.5 * (float(y0) + float(y1))
            ax.text(
                xm,
                ym,
                "Average $K$ samples\n(same model!)",
                fontsize=8.5,
                color=OKABE_ITO["blue"],
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=OKABE_ITO["blue"], alpha=0.85),
            )

    ax.set_xlabel(xlabel or f"Distortion ({frontier_doc.get('distortion_key', 'NRMSE')}, lower = better)", fontsize=10)
    ax.set_ylabel(ylabel or f"Physical Perception Error ({frontier_doc.get('perception_key', 'error')}, lower = sharper)", fontsize=10)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.0, loc="best", frameon=True)
    return _save_figure_png_pdf(fig, out_dir, stem)


# ===========================================================================
# 4. Proof 3: Subich Spectral Amplitude vs Coherence & Effective Resolution
# ===========================================================================


def compute_subich_spectral_coherence(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    mode: str = "1d",
    fs: float = 1.0,
    nperseg: int | None = None,
    n_radial_bins: int = 24,
    amp_threshold: float = 0.5,
    high_k_fraction: float = 0.5,
) -> dict[str, Any]:
    """Proof 3 (Subich et al. ICML 2025; ChaosBench NeurIPS 2024).

    Computes per-frequency/wavenumber:
      - ``psd_true(f)`` and ``psd_pred(f)``
      - **Amplitude Ratio** ``A(f) = sqrt(PSD_pred(f) / PSD_true(f))``
      - **Spectral Coherence** ``Coh(f) = |S_xy(f)| / sqrt(S_xx(f) S_yy(f))`` and
        signed real coherence ``Coh_re(f) = Re(S_xy(f)) / sqrt(S_xx(f) S_yy(f))``
      - **Subich Law MAE**: ``mean(|A(f) - max(0, Coh_re(f))|)`` (near 0 for MMSE!)
      - **Effective Resolution** ``f_eff`` (highest frequency where ``A(f) >= amp_threshold``)
      - **ChaosBench ``spec_div``** (KL divergence of normalized high-k PSD) and
        **``spec_res``** (RMSE of normalized PSD).

    Parameters
    ----------
    mode:
        ``"1d"`` for 1D signals ``(N, T)`` or ``(T,)`` (Welch + cross-shot
        averaged spectral densities), or ``"2d"`` for 2D fields ``(N, H, W)``
        or ``(H, W)`` (azimuthally averaged radial wavenumber shells).
    """
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs truth {t.shape}")

    if mode == "2d":
        if t.ndim == 2:
            p2 = p[None, :, :]
            t2 = t[None, :, :]
        else:
            h, w = t.shape[-2], t.shape[-1]
            p2 = p.reshape(-1, h, w)
            t2 = t.reshape(-1, h, w)

        _, h, w = t2.shape
        wy = np.hanning(h)[:, None] if h >= 4 else np.ones((h, 1))
        wx = np.hanning(w)[None, :] if w >= 4 else np.ones((1, w))
        win = wy * wx
        pc = (p2 - p2.mean(axis=(-2, -1), keepdims=True)) * win[None, :, :]
        tc = (t2 - t2.mean(axis=(-2, -1), keepdims=True)) * win[None, :, :]

        fp = np.fft.fft2(pc, axes=(-2, -1))
        ft = np.fft.fft2(tc, axes=(-2, -1))
        s_xx_2d = np.mean(np.abs(ft) ** 2, axis=0)
        s_yy_2d = np.mean(np.abs(fp) ** 2, axis=0)
        s_xy_2d = np.mean(ft * np.conj(fp), axis=0)

        ky = np.fft.fftfreq(h)[:, None]
        kx = np.fft.fftfreq(w)[None, :]
        kr = np.sqrt(ky * ky + kx * kx)

        edges = np.linspace(0.0, 0.5, int(n_radial_bins) + 1)
        freqs_list: list[float] = []
        psd_t_list: list[float] = []
        psd_p_list: list[float] = []
        sxy_list: list[complex] = []
        for b in range(int(n_radial_bins)):
            shell = (kr > edges[b]) & (kr <= edges[b + 1])
            if not shell.any():
                continue
            freqs_list.append(float(0.5 * (edges[b] + edges[b + 1])))
            psd_t_list.append(float(s_xx_2d[shell].mean()))
            psd_p_list.append(float(s_yy_2d[shell].mean()))
            sxy_list.append(complex(s_xy_2d[shell].mean()))
        freqs = np.asarray(freqs_list, dtype=np.float64)
        s_xx = np.asarray(psd_t_list, dtype=np.float64)
        s_yy = np.asarray(psd_p_list, dtype=np.float64)
        s_xy = np.asarray(sxy_list, dtype=np.complex128)
        f_nyq = 0.5
    elif mode == "1d":
        length = int(t.shape[-1])
        p1 = p.reshape(-1, length)
        t1 = t.reshape(-1, length)
        # Drop any rows containing NaN/inf
        ok = np.isfinite(p1).all(axis=1) & np.isfinite(t1).all(axis=1)
        p1 = p1[ok]
        t1 = t1[ok]
        if p1.shape[0] == 0 or length < 8:
            return spectral_metrics.sanitize_json(
                {
                    "mode": "1d",
                    "freqs": [],
                    "psd_true": [],
                    "psd_pred": [],
                    "amp_ratio": [],
                    "coherence": [],
                    "coherence_real": [],
                    "subich_law_mae": float("nan"),
                    "f_eff": float("nan"),
                    "f_eff_fraction": float("nan"),
                    "spec_div": float("nan"),
                    "spec_res": float("nan"),
                }
            )

        if nperseg is None:
            # Choose segment length so single-shot has >=4 Welch segments; multi-shot can use longer segments
            if p1.shape[0] >= 8:
                nps = min(256, length)
            else:
                nps = max(8, min(256, length // 4))
        else:
            nps = max(4, min(int(nperseg), length))
        noverlap = nps // 2

        freqs, pxx_all = signal.welch(
            t1, fs=float(fs), window="hann", nperseg=nps, noverlap=noverlap, axis=-1, detrend="constant"
        )
        _, pyy_all = signal.welch(
            p1, fs=float(fs), window="hann", nperseg=nps, noverlap=noverlap, axis=-1, detrend="constant"
        )
        _, pxy_all = signal.csd(
            t1, p1, fs=float(fs), window="hann", nperseg=nps, noverlap=noverlap, axis=-1, detrend="constant"
        )
        s_xx = np.mean(pxx_all, axis=0)
        s_yy = np.mean(pyy_all, axis=0)
        s_xy = np.mean(pxy_all, axis=0)
        # Drop DC bin (index 0)
        if freqs.size > 1 and freqs[0] == 0.0:
            freqs = freqs[1:]
            s_xx = s_xx[1:]
            s_yy = s_yy[1:]
            s_xy = s_xy[1:]
        f_nyq = 0.5 * float(fs)
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected '1d' or '2d'")

    if freqs.size == 0:
        return spectral_metrics.sanitize_json(
            {
                "mode": mode,
                "freqs": [],
                "psd_true": [],
                "psd_pred": [],
                "amp_ratio": [],
                "coherence": [],
                "coherence_real": [],
                "subich_law_mae": float("nan"),
                "f_eff": float("nan"),
                "f_eff_fraction": float("nan"),
                "spec_div": float("nan"),
                "spec_res": float("nan"),
            }
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        amp_ratio = np.where(s_xx > 1e-18, np.sqrt(np.maximum(s_yy, 0.0) / s_xx), np.nan)
        denom_coh = np.sqrt(np.maximum(s_xx * s_yy, 0.0))
        coh_mag = np.where(denom_coh > 1e-18, np.clip(np.abs(s_xy) / denom_coh, 0.0, 1.0), np.nan)
        coh_real = np.where(denom_coh > 1e-18, np.clip(np.real(s_xy) / denom_coh, -1.0, 1.0), np.nan)

    # Subich law residual: |A(f) - max(0, Coh_re(f))| across energetic bins
    e_thresh = float(np.max(s_xx)) * 1e-6 if s_xx.size > 0 else 0.0
    active = (s_xx > e_thresh) & np.isfinite(amp_ratio) & np.isfinite(coh_real)
    if active.any():
        subich_mae = float(np.mean(np.abs(amp_ratio[active] - np.maximum(coh_real[active], 0.0))))
        mean_amp_hf_idx = np.arange(freqs.size) >= int(freqs.size * (1.0 - float(high_k_fraction)))
        hf_active = active & mean_amp_hf_idx
        hf_amp_mean = float(np.mean(amp_ratio[hf_active])) if hf_active.any() else float(np.mean(amp_ratio[active]))
    else:
        subich_mae = float("nan")
        hf_amp_mean = float("nan")

    # Effective resolution f_eff: highest contiguous frequency where A(f) >= amp_threshold
    # (Skip isolated ultra-low-energy noise bins; scan across active frequencies)
    f_eff = 0.0
    for f_val, a_val, is_act in zip(freqs, amp_ratio, active):
        if not is_act:
            continue
        if a_val >= float(amp_threshold):
            f_eff = float(f_val)
        else:
            break
    f_eff_frac = float(f_eff / f_nyq) if f_nyq > 0.0 else float("nan")

    # ChaosBench SpecDiv & SpecRes on high-wavenumber band (top high_k_fraction of spectrum)
    hi_start = max(0, int(math.floor(freqs.size * (1.0 - float(high_k_fraction)))))
    pt_hi = np.maximum(s_xx[hi_start:], 0.0)
    pp_hi = np.maximum(s_yy[hi_start:], 0.0)
    if pt_hi.sum() > 1e-18 and pp_hi.sum() > 1e-18:
        qt = pt_hi / pt_hi.sum()
        qp = pp_hi / pp_hi.sum()
        qt_s = np.maximum(qt, 1e-12)
        qp_s = np.maximum(qp, 1e-12)
        qt_s /= qt_s.sum()
        qp_s /= qp_s.sum()
        spec_div = float(np.sum(qt_s * np.log(qt_s / qp_s)))
        spec_res = float(math.sqrt(float(np.mean((qp - qt) ** 2))))
    else:
        spec_div = float("nan")
        spec_res = float("nan")

    return spectral_metrics.sanitize_json(
        {
            "mode": str(mode),
            "fs": float(fs),
            "f_nyquist": float(f_nyq),
            "freqs": freqs.tolist(),
            "psd_true": s_xx.tolist(),
            "psd_pred": s_yy.tolist(),
            "amp_ratio": amp_ratio.tolist(),
            "coherence": coh_mag.tolist(),
            "coherence_real": coh_real.tolist(),
            "subich_law_mae": subich_mae,
            "high_freq_amp_ratio_mean": hf_amp_mean,
            "f_eff": float(f_eff),
            "f_eff_fraction": f_eff_frac,
            "spec_div": spec_div,
            "spec_res": spec_res,
        }
    )


def compare_subich_models(
    truth: np.ndarray,
    preds_by_model: Mapping[str, np.ndarray],
    *,
    mode: str = "1d",
    fs: float = 1.0,
    nperseg: int | None = None,
    n_radial_bins: int = 24,
) -> dict[str, Any]:
    """Run Subich spectral amplitude/coherence analysis across multiple models."""
    results: dict[str, Any] = {}
    for name, pred in preds_by_model.items():
        results[str(name)] = compute_subich_spectral_coherence(
            pred, truth, mode=mode, fs=fs, nperseg=nperseg, n_radial_bins=n_radial_bins
        )
    return spectral_metrics.sanitize_json({"mode": mode, "fs": float(fs), "models": results})


def plot_proof3_subich_coherence(
    subich_doc: Mapping[str, Any],
    *,
    out_dir: Path | str,
    stem: str = "fig3_subich_spectral_coherence",
    freq_unit: str = "Hz",
    title: str = "Proof 3 (Subich ICML 2025): MSE Follows $A(f) \\approx \\mathrm{Coh}(f) \\to 0$; Generative Keeps $A(f) \\approx 1$",
) -> tuple[Path, Path]:
    """Render Publication Fig 3: (A) Power Spectral Density and (B) Amplitude Ratio vs Coherence."""
    plt = _get_plt()
    models = subich_doc["models"] if "models" in subich_doc else {"Model": subich_doc}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    fig.subplots_adjust(wspace=0.28)

    plotted_truth = False
    for idx, (name, mdoc) in enumerate(models.items()):
        freqs = np.asarray(mdoc["freqs"], dtype=np.float64)
        if freqs.size == 0:
            continue
        psd_t = np.asarray(mdoc["psd_true"], dtype=np.float64)
        psd_p = np.asarray(mdoc["psd_pred"], dtype=np.float64)
        amp = np.asarray(mdoc["amp_ratio"], dtype=np.float64)
        coh = np.asarray(mdoc["coherence_real"], dtype=np.float64)

        color, _, ls = _MODEL_STYLE_ORDER[idx % len(_MODEL_STYLE_ORDER)]
        if not plotted_truth:
            ax1.loglog(freqs, np.maximum(psd_t, 1e-18), lw=2.4, color=OKABE_ITO["black"], label="Ground Truth PSD", zorder=5)
            plotted_truth = True
        ax1.loglog(freqs, np.maximum(psd_p, 1e-18), lw=1.9, ls=ls, color=color, label=name)

        f_eff = mdoc.get("f_eff")
        eff_str = f" ($f_{{\\mathrm{{eff}}}}={float(f_eff):.2g}$)" if f_eff is not None and math.isfinite(float(f_eff)) else ""
        ax2.plot(freqs, amp, lw=2.0, ls=ls, color=color, label=f"{name} $A(f)${eff_str}")
        if idx == 0 or "MSE" in name or "Mean" in name:
            ax2.plot(freqs, np.maximum(coh, 0.0), lw=1.2, ls=":", color=color, alpha=0.75, label=f"{name} $\\mathrm{{Coh}}(f)$")

    ax1.set_xlabel(f"Frequency / Wavenumber ({freq_unit})", fontsize=10)
    ax1.set_ylabel("Power Spectral Density", fontsize=10)
    ax1.set_title("A. Power Spectral Density (Log-Log)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8.2, frameon=True)

    ax2.axhline(1.0, ls="--", lw=1.3, color=OKABE_ITO["black"], alpha=0.8, label="Exact Spectrum $A(f)=1$")
    ax2.axhline(0.5, ls="-.", lw=1.2, color=OKABE_ITO["grey"], alpha=0.85, label="Effective Res. Cutoff $A=0.5$")
    ax2.set_xlabel(f"Frequency / Wavenumber ({freq_unit})", fontsize=10)
    ax2.set_ylabel(r"Amplitude Ratio $A(f)$ & Coherence $\mathrm{Coh}(f)$", fontsize=10)
    ax2.set_ylim(0.0, 1.45)
    ax2.set_title("B. Amplitude Ratio $A(f)$ vs Spectral Coherence", fontsize=10.5, fontweight="bold")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.8, loc="best", frameon=True)

    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.01)
    return _save_figure_png_pdf(fig, out_dir, stem)


# ===========================================================================
# 5. Proof 4: Jensen's Inequality & Nonlinear Extremes Audit (Fig 4)
# ===========================================================================


def _exceedance_skill(
    sample_obs: np.ndarray,
    mean_obs: np.ndarray,
    truth_obs: np.ndarray,
    *,
    det_obs: np.ndarray | None = None,
    quantile: float = 0.90,
) -> dict[str, float]:
    """Compute Brier Skill Score (BSS) & exceedance Precision/Recall/F1 above truth quantile."""
    t_flat = np.asarray(truth_obs, dtype=np.float64).reshape(-1)
    m_flat = np.asarray(mean_obs, dtype=np.float64).reshape(-1)
    s_arr = np.asarray(sample_obs, dtype=np.float64)
    k_size = int(s_arr.shape[0])
    s_flat = s_arr.reshape(k_size, -1)

    fin = np.isfinite(t_flat) & np.isfinite(m_flat) & np.isfinite(s_flat).all(axis=0)
    if int(fin.sum()) < 10:
        return {
            "threshold": float("nan"),
            "base_rate": float("nan"),
            "bss_ensemble": float("nan"),
            "bss_ens_mean": float("nan"),
            "bss_det_mse": float("nan"),
            "exceed_precision_ensemble": float("nan"),
            "exceed_recall_ensemble": float("nan"),
            "exceed_f1_ensemble": float("nan"),
            "exceed_recall_ens_mean": float("nan"),
            "exceed_f1_ens_mean": float("nan"),
        }

    tf = t_flat[fin]
    mf = m_flat[fin]
    sf = s_flat[:, fin]
    thr = float(np.quantile(tf, float(quantile)))
    obs_bin = (tf > thr).astype(np.float64)
    base_rate = float(np.mean(obs_bin))
    bs_clim = base_rate * (1.0 - base_rate)

    p_ens = np.mean((sf > thr).astype(np.float64), axis=0)
    p_mean = (mf > thr).astype(np.float64)

    bs_ens = float(np.mean((p_ens - obs_bin) ** 2))
    bs_mean = float(np.mean((p_mean - obs_bin) ** 2))
    bss_ens = float(1.0 - bs_ens / bs_clim) if bs_clim > 1e-12 else float("nan")
    bss_mean = float(1.0 - bs_mean / bs_clim) if bs_clim > 1e-12 else float("nan")

    def _prf(pred_bin: np.ndarray) -> tuple[float, float, float]:
        pb = pred_bin > 0.5
        ob = obs_bin > 0.5
        tp = int((pb & ob).sum())
        fp = int((pb & ~ob).sum())
        fn = int((~pb & ob).sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return prec, rec, f1

    # Individual sample average exceedance precision/recall/F1
    pr_s, rc_s, f1_s = [], [], []
    for k in range(k_size):
        pk, rk, fk = _prf((sf[k] > thr).astype(np.float64))
        pr_s.append(pk)
        rc_s.append(rk)
        f1_s.append(fk)

    _, rc_m, f1_m = _prf(p_mean)

    bss_det = float("nan")
    if det_obs is not None:
        d_flat = np.asarray(det_obs, dtype=np.float64).reshape(-1)
        if d_flat.shape == t_flat.shape and np.isfinite(d_flat[fin]).all():
            p_det = (d_flat[fin] > thr).astype(np.float64)
            bs_det = float(np.mean((p_det - obs_bin) ** 2))
            bss_det = float(1.0 - bs_det / bs_clim) if bs_clim > 1e-12 else float("nan")

    return {
        "threshold": thr,
        "base_rate": base_rate,
        "bss_ensemble": bss_ens,
        "bss_ens_mean": bss_mean,
        "bss_det_mse": bss_det,
        "exceed_precision_ensemble": float(np.mean(pr_s)),
        "exceed_recall_ensemble": float(np.mean(rc_s)),
        "exceed_f1_ensemble": float(np.mean(f1_s)),
        "exceed_recall_ens_mean": float(rc_m),
        "exceed_f1_ens_mean": float(f1_m),
    }


def _audit_single_observable(
    name: str,
    sample_vals: np.ndarray,
    ens_mean_vals: np.ndarray,
    truth_vals: np.ndarray,
    *,
    det_mse_vals: np.ndarray | None = None,
    exceed_quantile: float = 0.90,
) -> dict[str, Any]:
    """Audit one derived nonlinear physical observable across truth, samples, y_bar_K, and Det MSE."""
    t_a = np.asarray(truth_vals, dtype=np.float64)
    m_a = np.asarray(ens_mean_vals, dtype=np.float64)
    s_a = np.asarray(sample_vals, dtype=np.float64)
    d_a = np.asarray(det_mse_vals, dtype=np.float64) if det_mse_vals is not None else None

    t_fin = t_a[np.isfinite(t_a)]
    m_fin = m_a[np.isfinite(m_a)]
    s_fin = s_a[np.isfinite(s_a)]
    d_fin = d_a[np.isfinite(d_a)] if d_a is not None else np.empty(0)

    t_mean = float(np.mean(t_fin)) if t_fin.size else float("nan")
    s_mean = float(np.mean(s_fin)) if s_fin.size else float("nan")
    m_mean = float(np.mean(m_fin)) if m_fin.size else float("nan")
    d_mean = float(np.mean(d_fin)) if d_fin.size else float("nan")

    denom = abs(t_mean) if math.isfinite(t_mean) and abs(t_mean) > 1e-12 else float("nan")
    sample_rel_bias = float((s_mean - t_mean) / denom) if math.isfinite(denom) and math.isfinite(s_mean) else float("nan")
    ens_mean_rel_bias = float((m_mean - t_mean) / denom) if math.isfinite(denom) and math.isfinite(m_mean) else float("nan")
    det_mse_rel_bias = float((d_mean - t_mean) / denom) if math.isfinite(denom) and math.isfinite(d_mean) else float("nan")
    jensen_gap = float(s_mean - m_mean) if math.isfinite(s_mean) and math.isfinite(m_mean) else float("nan")

    def _tail_ratio(arr_fin: np.ndarray, q: float) -> float:
        if t_fin.size < 4 or arr_fin.size < 4:
            return float("nan")
        qt = float(np.quantile(t_fin, q))
        qp = float(np.quantile(arr_fin, q))
        return float(qp / qt) if abs(qt) > 1e-12 else float("nan")

    # Exceedance skill when array has multiple entries (> 10)
    exc = _exceedance_skill(s_a, m_a, t_a, det_obs=d_a, quantile=exceed_quantile)

    return {
        "observable": str(name),
        "truth_mean": t_mean,
        "sample_mean": s_mean,
        "ens_mean_val": m_mean,
        "det_mse_val": d_mean,
        "sample_rel_bias": sample_rel_bias,
        "ens_mean_rel_bias": ens_mean_rel_bias,
        "det_mse_rel_bias": det_mse_rel_bias,
        "jensen_gap": jensen_gap,
        "sample_p95_ratio": _tail_ratio(s_fin, 0.95),
        "ens_mean_p95_ratio": _tail_ratio(m_fin, 0.95),
        "det_mse_p95_ratio": _tail_ratio(d_fin, 0.95),
        "sample_p99_ratio": _tail_ratio(s_fin, 0.99),
        "ens_mean_p99_ratio": _tail_ratio(m_fin, 0.99),
        "det_mse_p99_ratio": _tail_ratio(d_fin, 0.99),
        **exc,
    }


def compute_jensen_nonlinear_audit(
    *,
    mirnov_samples: np.ndarray | None = None,
    mirnov_truth: np.ndarray | None = None,
    mirnov_det_mse: np.ndarray | None = None,
    mirnov_is_log10: bool = False,
    fastts_samples: np.ndarray | None = None,
    fastts_truth: np.ndarray | None = None,
    fastts_det_mse: np.ndarray | None = None,
    fastts_fs: float = impulse_metrics.MAST_FASTTS_FS,
    slow_samples: Mapping[str, np.ndarray] | None = None,
    slow_truth: Mapping[str, np.ndarray] | None = None,
    slow_det_mse: Mapping[str, np.ndarray] | None = None,
    custom_observables: Mapping[
        str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]
    ] | None = None,
    exceed_quantile: float = 0.90,
) -> dict[str, Any]:
    """Proof 4 ("Jensen's Inequality & Extremes Audit").

    Evaluates nonlinear physical observables on individual samples ``g(y^(k))``
    versus post-averaged ``g(y_bar_K)`` (and optional deterministic MSE ``g(y_det)``):

      1. Mirnov fluctuation energy ``|B~|^2`` (or linear power ``10**log10``) & peak contrast (dB)
      2. D-alpha / SXR ELM spike rate, 95th/99th peak excess, and flatness ``F_4``
      3. Slow nonlinear plasma observables:
         - Core pressure proxy ``n_e * T_e`` (Thomson profiles)
         - Greenwald fraction proxy ``n_e_line / |I_p|``
         - Stored-energy proxy ``beta_N * I_p`` (or ``beta_pol * I_p^2``)
      4. Any caller-supplied ``custom_observables``:
         ``name -> (sample_g (K, ...), ens_mean_g (...), truth_g (...), det_g_or_None)``.
    """
    rows: dict[str, dict[str, Any]] = {}

    # 1. Mirnov fluctuation energy |B~|^2 and Peak Contrast dB
    if mirnov_samples is not None and mirnov_truth is not None:
        ms = np.asarray(mirnov_samples, dtype=np.float64)
        mt = np.asarray(mirnov_truth, dtype=np.float64)
        mm = np.mean(ms, axis=0)
        md = np.asarray(mirnov_det_mse, dtype=np.float64) if mirnov_det_mse is not None else None

        if mirnov_is_log10:
            # Linear fluctuation power 10^P
            g_fn = lambda x: np.power(10.0, np.clip(x, -20.0, 20.0))
        else:
            # Fluctuation energy |B~|^2 around local mean
            g_fn = lambda x: (x - np.mean(x, axis=-1, keepdims=True)) ** 2

        rows["mirnov_fluct_energy"] = _audit_single_observable(
            "Mirnov Fluctuation Energy |B~|^2",
            np.stack([g_fn(ms[k]) for k in range(ms.shape[0])], axis=0),
            g_fn(mm),
            g_fn(mt),
            det_mse_vals=g_fn(md) if md is not None else None,
            exceed_quantile=exceed_quantile,
        )

        # Peak contrast (dB) evaluated per realization/sample
        k_m = ms.shape[0]
        s_pdb = np.array([_peak_contrast_db(ms[k], is_log10=mirnov_is_log10) for k in range(k_m)])
        m_pdb = np.array([_peak_contrast_db(mm, is_log10=mirnov_is_log10)])
        t_pdb = np.array([_peak_contrast_db(mt, is_log10=mirnov_is_log10)])
        d_pdb = np.array([_peak_contrast_db(md, is_log10=mirnov_is_log10)]) if md is not None else None
        rows["mirnov_peak_contrast_db"] = _audit_single_observable(
            "Mirnov Peak Contrast (dB)",
            s_pdb[:, None],
            m_pdb,
            t_pdb,
            det_mse_vals=d_pdb,
            exceed_quantile=exceed_quantile,
        )

    # 2. FastTS (D-alpha / SXR) ELM spike rate, peak excess, and flatness F4
    if fastts_samples is not None and fastts_truth is not None:
        fs_s = np.asarray(fastts_samples, dtype=np.float64)
        fs_t = np.asarray(fastts_truth, dtype=np.float64)
        fs_m = np.mean(fs_s, axis=0)
        fs_d = np.asarray(fastts_det_mse, dtype=np.float64) if fastts_det_mse is not None else None

        # Positive excess above median baseline (convex spike magnitude)
        t_med = np.median(fs_t, axis=-1, keepdims=True)
        exc_fn = lambda x: np.maximum(x - t_med, 0.0)
        rows["fastts_elm_excess"] = _audit_single_observable(
            "D-alpha/SXR ELM Positive Excess",
            np.stack([exc_fn(fs_s[k]) for k in range(fs_s.shape[0])], axis=0),
            exc_fn(fs_m),
            exc_fn(fs_t),
            det_mse_vals=exc_fn(fs_d) if fs_d is not None else None,
            exceed_quantile=exceed_quantile,
        )

        # ELM spike count/rate (Hz) using truth threshold
        t_len = fs_t.shape[-1]
        if t_len >= 32:
            t2d = fs_t.reshape(-1, t_len)
            base_thrs = impulse_metrics._truth_thresholds(
                t2d,
                fs=fastts_fs,
                baseline_win_s=impulse_metrics.DEFAULT_BASELINE_WIN_S,
                local_k=impulse_metrics.DEFAULT_SPIKE_LOCAL_K,
                abs_floor=None,
            )
            # Anchor ELM-scale threshold to physical truth spike amplitude so 1/K smeared ripples
            # are not miscounted as full ELM events when SNR is high.
            _, t_h_list, _ = impulse_metrics.detect_spikes_1d(
                t2d, fs=fastts_fs, abs_floor=base_thrs
            )
            thrs = []
            for ch_i, b_thr in enumerate(base_thrs):
                h_ch = t_h_list[ch_i]
                if h_ch.size > 0:
                    thrs.append(max(float(b_thr), 0.45 * float(np.median(h_ch))))
                else:
                    thrs.append(float(b_thr))
            dur_s = max(float(t_len) / float(fastts_fs), 1e-9)

            def _spike_rate(arr: np.ndarray) -> float:
                st, _, _ = impulse_metrics.detect_spikes_1d(
                    arr.reshape(-1, t_len), fs=fastts_fs, abs_floor=thrs
                )
                return float(sum(x.size for x in st) / max(len(st) * dur_s, 1e-9))

            k_f = fs_s.shape[0]
            s_rates = np.array([_spike_rate(fs_s[k]) for k in range(k_f)])[:, None]
            m_rate = np.array([_spike_rate(fs_m)])
            t_rate = np.array([_spike_rate(fs_t)])
            d_rate = np.array([_spike_rate(fs_d)]) if fs_d is not None else None
            rows["fastts_elm_spike_rate_hz"] = _audit_single_observable(
                "D-alpha/SXR ELM Spike Rate (Hz)",
                s_rates,
                m_rate,
                t_rate,
                det_mse_vals=d_rate,
                exceed_quantile=exceed_quantile,
            )

            # Increment flatness F4 (lag=1..8)
            lags = [tau for tau in (1, 2, 4, 8) if tau < t_len]

            def _short_f4(arr: np.ndarray) -> float:
                st_i = impulse_metrics.multiscale_intermittency(arr.reshape(-1, t_len), lags=lags)
                return float(st_i["short_lag_flatness"])

            s_f4 = np.array([_short_f4(fs_s[k]) for k in range(k_f)])[:, None]
            m_f4 = np.array([_short_f4(fs_m)])
            t_f4 = np.array([_short_f4(fs_t)])
            d_f4 = np.array([_short_f4(fs_d)]) if fs_d is not None else None
            rows["fastts_flatness_f4"] = _audit_single_observable(
                "D-alpha/SXR Flatness F4",
                s_f4,
                m_f4,
                t_f4,
                det_mse_vals=d_f4,
                exceed_quantile=exceed_quantile,
            )

    # 3. Slow nonlinear plasma observables
    if slow_samples is not None and slow_truth is not None:
        # 3a. Core pressure proxy p_core = n_e * T_e
        ne_key = "thomson_scattering-n_e"
        te_key = "thomson_scattering-t_e"
        if ne_key in slow_samples and te_key in slow_samples and ne_key in slow_truth and te_key in slow_truth:
            ne_s = np.asarray(slow_samples[ne_key], dtype=np.float64)
            te_s = np.asarray(slow_samples[te_key], dtype=np.float64)
            ne_t = np.asarray(slow_truth[ne_key], dtype=np.float64)
            te_t = np.asarray(slow_truth[te_key], dtype=np.float64)
            # Align shape along common time/channel dimensions
            p_s = ne_s * te_s
            p_m = np.mean(ne_s, axis=0) * np.mean(te_s, axis=0)
            p_t = ne_t * te_t
            p_d = (
                np.asarray(slow_det_mse[ne_key], dtype=np.float64)
                * np.asarray(slow_det_mse[te_key], dtype=np.float64)
                if slow_det_mse is not None and ne_key in slow_det_mse and te_key in slow_det_mse
                else None
            )
            rows["slow_core_pressure_ne_te"] = _audit_single_observable(
                "Core Pressure Proxy (n_e * T_e)",
                p_s,
                p_m,
                p_t,
                det_mse_vals=p_d,
                exceed_quantile=exceed_quantile,
            )

        # 3b. Greenwald fraction proxy f_G ~ n_e_line / |I_p|
        nel_key = "interferometer-n_e_line"
        ip_key = "summary-ip"
        if nel_key in slow_samples and ip_key in slow_samples and nel_key in slow_truth and ip_key in slow_truth:
            nel_s = np.asarray(slow_samples[nel_key], dtype=np.float64)
            ip_s = np.asarray(slow_samples[ip_key], dtype=np.float64)
            nel_t = np.asarray(slow_truth[nel_key], dtype=np.float64)
            ip_t = np.asarray(slow_truth[ip_key], dtype=np.float64)
            ip_floor = max(float(np.nanpercentile(np.abs(ip_t), 10.0)), 1e3)
            fg_s = nel_s / np.maximum(np.abs(ip_s), ip_floor)
            fg_m = np.mean(nel_s, axis=0) / np.maximum(np.abs(np.mean(ip_s, axis=0)), ip_floor)
            fg_t = nel_t / np.maximum(np.abs(ip_t), ip_floor)
            fg_d = (
                np.asarray(slow_det_mse[nel_key], dtype=np.float64)
                / np.maximum(np.abs(np.asarray(slow_det_mse[ip_key], dtype=np.float64)), ip_floor)
                if slow_det_mse is not None and nel_key in slow_det_mse and ip_key in slow_det_mse
                else None
            )
            rows["slow_greenwald_proxy"] = _audit_single_observable(
                "Greenwald Fraction Proxy (n_e_line / |I_p|)",
                fg_s,
                fg_m,
                fg_t,
                det_mse_vals=fg_d,
                exceed_quantile=exceed_quantile,
            )

        # 3c. Stored-energy proxy beta_N * I_p
        bn_key = "equilibrium-beta_normal"
        if bn_key in slow_samples and ip_key in slow_samples and bn_key in slow_truth and ip_key in slow_truth:
            bn_s = np.asarray(slow_samples[bn_key], dtype=np.float64)
            ip_s = np.asarray(slow_samples[ip_key], dtype=np.float64)
            bn_t = np.asarray(slow_truth[bn_key], dtype=np.float64)
            ip_t = np.asarray(slow_truth[ip_key], dtype=np.float64)
            # Align time axis if sampling rates differ (e.g. 200 Hz EFIT vs 4 kHz Ip)
            if bn_t.shape[-1] != ip_t.shape[-1]:
                idx = np.linspace(0, ip_t.shape[-1] - 1, bn_t.shape[-1]).round().astype(np.int64)
                ip_s_use = ip_s[..., idx]
                ip_t_use = ip_t[..., idx]
            else:
                ip_s_use = ip_s
                ip_t_use = ip_t
            se_s = bn_s * ip_s_use
            se_m = np.mean(bn_s, axis=0) * np.mean(ip_s_use, axis=0)
            se_t = bn_t * ip_t_use
            se_d = None
            if slow_det_mse is not None and bn_key in slow_det_mse and ip_key in slow_det_mse:
                bn_d = np.asarray(slow_det_mse[bn_key], dtype=np.float64)
                ip_d = np.asarray(slow_det_mse[ip_key], dtype=np.float64)
                if bn_d.shape[-1] != ip_d.shape[-1]:
                    idx_d = np.linspace(0, ip_d.shape[-1] - 1, bn_d.shape[-1]).round().astype(np.int64)
                    ip_d = ip_d[..., idx_d]
                se_d = bn_d * ip_d
            rows["slow_stored_energy_proxy"] = _audit_single_observable(
                "Stored-Energy Proxy (beta_N * I_p)",
                se_s,
                se_m,
                se_t,
                det_mse_vals=se_d,
                exceed_quantile=exceed_quantile,
            )

    # 4. Custom nonlinear observables
    if custom_observables:
        for key, (s_v, m_v, t_v, d_v) in custom_observables.items():
            rows[str(key)] = _audit_single_observable(
                str(key), s_v, m_v, t_v, det_mse_vals=d_v, exceed_quantile=exceed_quantile
            )

    # Aggregate summary metrics
    sample_abs_biases = [
        abs(float(r["sample_rel_bias"]))
        for r in rows.values()
        if math.isfinite(float(r["sample_rel_bias"]))
    ]
    ens_mean_abs_biases = [
        abs(float(r["ens_mean_rel_bias"]))
        for r in rows.values()
        if math.isfinite(float(r["ens_mean_rel_bias"]))
    ]
    bss_ens_vals = [
        float(r["bss_ensemble"])
        for r in rows.values()
        if math.isfinite(float(r["bss_ensemble"]))
    ]
    bss_mean_vals = [
        float(r["bss_ens_mean"])
        for r in rows.values()
        if math.isfinite(float(r["bss_ens_mean"]))
    ]

    return spectral_metrics.sanitize_json(
        {
            "observables": rows,
            "summary": {
                "n_observables": len(rows),
                "mean_abs_rel_bias_samples": float(np.mean(sample_abs_biases)) if sample_abs_biases else float("nan"),
                "mean_abs_rel_bias_ens_mean": float(np.mean(ens_mean_abs_biases)) if ens_mean_abs_biases else float("nan"),
                "mean_bss_ensemble": float(np.mean(bss_ens_vals)) if bss_ens_vals else float("nan"),
                "mean_bss_ens_mean": float(np.mean(bss_mean_vals)) if bss_mean_vals else float("nan"),
            },
        }
    )


def plot_proof4_jensen_audit(
    audit_doc: Mapping[str, Any],
    *,
    out_dir: Path | str,
    stem: str = "fig4_jensen_nonlinear_audit",
    title: str = "Proof 4 (Jensen's Inequality): MSE Averaging Biases Nonlinear Physics & Extremes",
) -> tuple[Path, Path]:
    """Render Publication Fig 4: Relative Bias, Tail p99 Ratios, and Brier Skill Score."""
    plt = _get_plt()
    obs_map = audit_doc.get("observables", {})
    names = list(obs_map.keys())
    labels = [str(obs_map[k].get("observable", k)) for k in names]
    n = len(names)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6.0, 3.5))
        ax.text(0.5, 0.5, "No observables audited", ha="center", va="center")
        return _save_figure_png_pdf(fig, out_dir, stem)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, max(4.2, 0.55 * n + 2.2)))
    fig.subplots_adjust(wspace=0.38)
    y_pos = np.arange(n, dtype=np.float64)
    h = 0.27

    def _vals(field: str, scale: float = 1.0) -> np.ndarray:
        out = []
        for k in names:
            v = obs_map[k].get(field)
            out.append(float(v) * scale if v is not None and math.isfinite(float(v)) else 0.0)
        return np.asarray(out, dtype=np.float64)

    has_det = any(
        obs_map[k].get("det_mse_rel_bias") is not None
        and math.isfinite(float(obs_map[k]["det_mse_rel_bias"]))
        for k in names
    )

    # Panel A: Relative Bias (%)
    ax1.barh(y_pos + h, _vals("sample_rel_bias", 100.0), height=h, color=OKABE_ITO["blue"], label="IGNITE v3 Samples")
    ax1.barh(y_pos, _vals("ens_mean_rel_bias", 100.0), height=h, color=OKABE_ITO["vermillion"], label=r"Ensemble Mean $\bar{y}_K$")
    if has_det:
        ax1.barh(y_pos - h, _vals("det_mse_rel_bias", 100.0), height=h, color=OKABE_ITO["orange"], label="Det MSE")
    ax1.axvline(0.0, color=OKABE_ITO["black"], lw=1.1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlabel("Relative Mean Bias (%)", fontsize=9.5)
    ax1.set_title("A. Jensen Mean Bias (%)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(fontsize=8.0, loc="best")

    # Panel B: 99th-Percentile Tail Ratio (ideal = 1.0)
    ax2.barh(y_pos + h, _vals("sample_p99_ratio"), height=h, color=OKABE_ITO["blue"], label="IGNITE v3 Samples")
    ax2.barh(y_pos, _vals("ens_mean_p99_ratio"), height=h, color=OKABE_ITO["vermillion"], label=r"Ensemble Mean $\bar{y}_K$")
    if has_det:
        ax2.barh(y_pos - h, _vals("det_mse_p99_ratio"), height=h, color=OKABE_ITO["orange"], label="Det MSE")
    ax2.axvline(1.0, color=OKABE_ITO["bluish_green"], ls="--", lw=1.4, label="Truth (1.0)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * n)
    ax2.set_xlabel("p99 Tail Ratio (Pred / Truth)", fontsize=9.5)
    ax2.set_title("B. Extreme Tail Preservation (p99)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)

    # Panel C: Brier Skill Score (BSS, higher = better)
    ax3.barh(y_pos + h / 2.0, _vals("bss_ensemble"), height=h, color=OKABE_ITO["blue"], label="Probabilistic Ensemble")
    ax3.barh(y_pos - h / 2.0, _vals("bss_ens_mean"), height=h, color=OKABE_ITO["vermillion"], label=r"Deterministic $\bar{y}_K$")
    ax3.axvline(0.0, color=OKABE_ITO["black"], lw=1.1, ls="--")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([""] * n)
    ax3.set_xlabel("Brier Skill Score (BSS, higher = better)", fontsize=9.5)
    ax3.set_title("C. Extreme Exceedance Skill (BSS)", fontsize=10.5, fontweight="bold")
    ax3.grid(axis="x", alpha=0.3)
    ax3.legend(fontsize=8.0, loc="best")

    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.01)
    return _save_figure_png_pdf(fig, out_dir, stem)
