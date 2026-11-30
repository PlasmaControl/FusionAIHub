"""Grouped 25 ms fixed codecs (vocab 65) for the 29 non-high-rate, non-actuator TokaMark signals."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import cache, registry, tasks, transform
from ..tokenizers import codecs as tok_codecs
from ..tokenizers import frames as tok_frames
from ..tokenizers.grid import GridSet, fit_ranges
from . import timebase

FIXED_VOCAB_SIZE: int = 65
FIXED_N_BINS: int = 64
FIXED_MISSING_CODE: int = 64
PLACEHOLDER_CODE: int = 0

GROUP_NAMES: tuple[str, ...] = (
    "efit_scalars",
    "efit_shape_psi",
    "thomson_te",
    "thomson_ne",
    "magnetics_slow",
)

EFIT_SCALAR_SIGNALS: tuple[str, ...] = (
    "equilibrium-beta_normal",
    "equilibrium-beta_pol",
    "equilibrium-beta_tor",
    "equilibrium-bphi_rmag",
    "equilibrium-bvac_rmag",
    "equilibrium-elongation",
    "equilibrium-elongation_axis",
    "equilibrium-magnetic_axis_r",
    "equilibrium-magnetic_axis_z",
    "equilibrium-minor_radius",
    "equilibrium-q95",
    "equilibrium-triangularity_lower",
    "equilibrium-triangularity_upper",
    "equilibrium-x_point_r",
    "equilibrium-x_point_z",
)

EFIT_SHAPE_SIGNALS: tuple[str, ...] = (
    "equilibrium-lcfs_r",
    "equilibrium-lcfs_z",
    "equilibrium-psi",
)
EFIT_SHAPE_N_COMP: dict[str, int] = {
    "equilibrium-lcfs_r": 16,
    "equilibrium-lcfs_z": 16,
    "equilibrium-psi": 16,
}

THOMSON_TE_SIGNAL: str = "thomson_scattering-t_e"
THOMSON_NE_SIGNAL: str = "thomson_scattering-n_e"
THOMSON_N_COMP: int = 32

MAGNETICS_SLOW_SIGNALS: tuple[str, ...] = (
    "interferometer-n_e_line",
    "magnetics-b_field_pol_probe_ccbv_field",
    "magnetics-b_field_pol_probe_obr_field",
    "magnetics-b_field_pol_probe_obv_field",
    "magnetics-b_field_tor_probe_saddle_voltage",
    "magnetics-flux_loop_flux",
    "pf_active-coil_current",
    "pf_active-solenoid_current",
    "summary-ip",
)

MAGNETICS_SLOW_KT: dict[str, int] = {
    "interferometer-n_e_line": 2,
    "magnetics-b_field_pol_probe_ccbv_field": 2,
    "magnetics-b_field_pol_probe_obr_field": 1,
    "magnetics-b_field_pol_probe_obv_field": 2,
    "magnetics-b_field_tor_probe_saddle_voltage": 1,
    "magnetics-flux_loop_flux": 2,
    "pf_active-coil_current": 2,
    "pf_active-solenoid_current": 2,
    "summary-ip": 2,
}

EFIT_SCALARS_KT: int = 2
EFIT_SHAPE_KT: int = 2
THOMSON_KT: int = 3

EXCLUDED_ACTUATOR_SIGNALS: frozenset[str] = frozenset(
    {
        "gas_injection-total_injected",
        "pf_active-coil_voltage",
        "pulse_schedule-i_plasma",
        "pulse_schedule-n_e_line",
        "summary-power_nbi",
    }
)

ALL_FIXED_SIGNALS: tuple[str, ...] = (
    EFIT_SCALAR_SIGNALS
    + EFIT_SHAPE_SIGNALS
    + (THOMSON_TE_SIGNAL, THOMSON_NE_SIGNAL)
    + MAGNETICS_SLOW_SIGNALS
)


_FALLBACK_SPECS_RAW: tuple[tuple[str, float, tuple[int, ...], float, float], ...] = (
    ("equilibrium-beta_normal", 0.005, (1,), 1.1225365006126509, 1.2273914554661285),
    ("equilibrium-beta_pol", 0.005, (1,), 0.23416291208616563, 0.2753377324758544),
    ("equilibrium-beta_tor", 0.005, (1,), 2.6908362846091736, 2.922725505433634),
    ("equilibrium-bphi_rmag", 0.005, (1,), -0.5367815626953263, 0.06575441873444009),
    ("equilibrium-bvac_rmag", 0.005, (1,), -0.4656853177466463, 0.06001337577023752),
    ("equilibrium-elongation", 0.005, (1,), 1.7445631841560596, 0.20231447092772267),
    ("equilibrium-elongation_axis", 0.005, (1,), 1.4378105964465715, 0.1946876593275688),
    ("equilibrium-lcfs_r", 0.005, (170,), 0.7490694612557987, 0.37880471201068383),
    ("equilibrium-lcfs_z", 0.005, (170,), -0.037044871025667676, 0.6554326402614647),
    ("equilibrium-magnetic_axis_r", 0.005, (1,), 0.8601123351294031, 0.08711880735937749),
    ("equilibrium-magnetic_axis_z", 0.005, (1,), -0.026865801729862235, 0.07615593352021491),
    ("equilibrium-minor_radius", 0.005, (1,), 0.5486557254201455, 0.05632782467780236),
    ("equilibrium-psi", 0.005, (65, 65), -0.026102678542290144, 0.054930705723548384),
    ("equilibrium-q95", 0.005, (1,), 7.51210131950448, 3.1487588878365953),
    ("equilibrium-triangularity_lower", 0.005, (1,), 0.3555538938726178, 0.09318516887892757),
    ("equilibrium-triangularity_upper", 0.005, (1,), 0.32950793379717097, 0.09897728098661833),
    ("equilibrium-x_point_r", 0.005, (2,), 0.5593496238210366, 0.07402709748530875),
    ("equilibrium-x_point_z", 0.005, (2,), -0.046512048157822436, 1.110593960870127),
    ("interferometer-n_e_line", 0.00025, (1,), 8.075512093147854e19, 4.479140283881537e20),
    ("magnetics-b_field_pol_probe_ccbv_field", 0.0002, (40,), 0.09063469567951761, 0.14267598561382674),
    ("magnetics-b_field_pol_probe_obr_field", 0.0002, (18,), -0.0055773414818552774, 0.07969049588690322),
    ("magnetics-b_field_pol_probe_obv_field", 0.0002, (18,), -0.027246179136424412, 0.03328656934178139),
    ("magnetics-b_field_tor_probe_saddle_voltage", 2e-05, (12,), 0.14424475293912084, 0.8362443766794024),
    ("magnetics-flux_loop_flux", 0.0002, (15,), -0.25546626077270007, 0.382853499608823),
    ("pf_active-coil_current", 0.00025, (10,), 602.582031490932, 5045.139271058076),
    ("pf_active-solenoid_current", 0.00025, (1,), -3099.1614727758138, 12522.061134526977),
    ("summary-ip", 0.00025, (1,), 352977.58724943904, 301642.02514258376),
    ("thomson_scattering-n_e", 0.005, (120,), 2.1920294896929776e19, 1.2774294747300338e19),
    ("thomson_scattering-t_e", 0.005, (120,), 423.92839565803274, 311.2860515210259),
)


def _signal_specs_map() -> dict[str, tasks.SignalSpec]:
    try:
        return {s.name: s for s in registry.all_signals()}
    except ImportError:
        return {
            name: tasks.SignalSpec(name, dt, shape, mean, std)
            for name, dt, shape, mean, std in _FALLBACK_SPECS_RAW
        }


def _interp_partial_nan_rows(seg: np.ndarray) -> np.ndarray:
    """Edge-held linear interpolation for partial-NaN rows of ``seg (C, L)``.

    All-NaN rows remain all-NaN; all-finite rows are returned unchanged.
    """
    arr = np.asarray(seg, dtype=np.float64)
    c, length = arr.shape
    if length <= 1:
        return arr
    fin = np.isfinite(arr)
    cnt = fin.sum(axis=1)
    part = (cnt > 0) & (cnt < length)
    if not part.any():
        return arr
    out = arr.copy()
    x_idx = np.arange(length, dtype=np.float64)
    for row_idx in np.flatnonzero(part):
        m = fin[row_idx]
        out[row_idx] = np.interp(x_idx, x_idx[m], arr[row_idx, m])
    return out


def _dct_25ms(
    u: np.ndarray,
    fi: np.ndarray,
    n_frames: int,
    k_t: int,
) -> np.ndarray:
    """Encode ``u (C, T)`` onto ``(n_frames, C, k_t)`` via edge-held interp + ``dct_values``."""
    c, _ = u.shape
    out = np.full((n_frames, c, k_t), np.nan, dtype=np.float64)
    keep = (fi >= 0) & (fi < n_frames)
    if not keep.any():
        return out

    idx = np.flatnonzero(keep)
    fi_k = fi[idx]
    u_k = u[:, idx]
    for f in np.unique(fi_k):
        cols = u_k[:, fi_k == f]
        if cols.shape[1] == 0:
            continue
        interp = _interp_partial_nan_rows(cols)
        out[int(f)] = tok_codecs.dct_values(interp, k_t)
    return out


def _idct_25ms(
    vals: np.ndarray,
    fi: np.ndarray,
    n_frames: int,
) -> np.ndarray:
    """Decode ``vals (n_frames, C, k_t)`` onto ``(C, len(fi))`` using frame indices ``fi``.

    Rows with finite DC (``vals[..., 0]``) have any missing AC coefficients (``k >= 1``)
    zero-filled before ``dct_decode``; rows with NaN DC decode to NaN.
    """
    _, c, _ = vals.shape
    n_samp = len(fi)
    out = np.full((c, n_samp), np.nan, dtype=np.float64)
    if n_samp == 0:
        return out

    dc_ok = np.isfinite(vals[..., 0])
    safe = vals.copy()
    if safe.shape[-1] > 1:
        ac_mask = dc_ok[..., None] & ~np.isfinite(safe[..., 1:])
        safe[..., 1:][ac_mask] = 0.0

    for f in np.unique(fi):
        if f < 0 or f >= n_frames:
            continue
        pos = np.flatnonzero(fi == f)
        out[:, pos] = tok_codecs.dct_decode(safe[int(f)], int(pos.size))
    return out


def _domain_from_model(
    z: np.ndarray,
    st: transform.ChannelStats,
    spec: tasks.SignalSpec,
    domain: str,
) -> np.ndarray:
    """Convert cache/v1 model units ``(*values_shape, T)`` to codec ``domain``."""
    z64 = np.asarray(z, dtype=np.float64)
    if domain == "compressed":
        return z64
    if domain == "linear":
        return tok_frames.linear_from_model(z64, st)
    if domain == "signal":
        phys = transform.to_physical(z64, st)
        return (phys - float(spec.mean)) / float(spec.std)
    raise ValueError(f"unsupported domain {domain!r}")


def _physical_from_domain(
    u: np.ndarray,
    st: transform.ChannelStats,
    spec: tasks.SignalSpec,
    domain: str,
) -> np.ndarray:
    """Convert codec ``domain`` ``(*values_shape, T)`` to physical units."""
    u64 = np.asarray(u, dtype=np.float64)
    if domain == "compressed":
        return transform.to_physical(u64, st)
    if domain == "linear":
        return tok_frames.from_linear(u64, st)
    if domain == "signal":
        return u64 * float(spec.std) + float(spec.mean)
    raise ValueError(f"unsupported domain {domain!r}")


def _resolve_signal_domain(st: transform.ChannelStats, asinh_domain: str) -> str:
    if st.compress == "asinh":
        return asinh_domain
    return "linear"


@dataclass
class GroupedFrameDCTCodec:
    """Grouped 25 ms temporal-DCT codec with flattened ``GridSet (n_tok, 1)``."""

    name: str
    signals: tuple[tasks.SignalSpec, ...]
    stats: dict[str, transform.ChannelStats]
    k_per_signal: dict[str, int]
    domains: dict[str, str]
    grids: GridSet

    def __post_init__(self) -> None:
        self._slices: dict[str, tuple[int, int, int, int]] = {}
        tok_off = 0
        for spec in self.signals:
            n_ch = int(np.prod(spec.values_shape))
            k = int(self.k_per_signal[spec.name])
            n_tok_sig = n_ch * k
            self._slices[spec.name] = (tok_off, tok_off + n_tok_sig, n_ch, k)
            tok_off += n_tok_sig
        self.n_tok = tok_off
        if self.grids.n_tok != self.n_tok or self.grids.n_val != 1:
            raise ValueError(
                f"{self.name}: grids shape {(self.grids.n_tok, self.grids.n_val)} != ({self.n_tok}, 1)"
            )

    @property
    def codebook_size(self) -> int:
        return int(self.grids.n_bins) + 1

    @property
    def missing_code(self) -> int:
        return int(self.grids.n_bins)

    def encode_values(
        self,
        shot_data: Mapping[str, cache.CachedSignal | None],
        window_t0: float,
        n_live_frames: int,
        *,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> tuple[np.ndarray, bool]:
        """Encode one shot onto unquantized ``(n_live_frames, n_tok)`` float64 values."""
        out = np.full((n_live_frames, self.n_tok), np.nan, dtype=np.float64)
        any_present = False
        for spec in self.signals:
            cs = shot_data.get(spec.name)
            if cs is None or cs.values.shape[-1] == 0:
                continue
            lo, hi, n_ch, k = self._slices[spec.name]
            vals = np.asarray(cs.values, dtype=np.float64)
            u = _domain_from_model(
                vals, self.stats[spec.name], spec, self.domains[spec.name]
            ).reshape(n_ch, vals.shape[-1])
            fi = timebase.sample_frame_index(
                u.shape[1], cs.t0, cs.dt, window_t0, dt_frame=dt_frame
            )
            dct_f = _dct_25ms(u, fi, n_live_frames, k)  # (F, n_ch, k)
            flat = dct_f.reshape(n_live_frames, n_tok_sig := n_ch * k)
            if np.isfinite(flat).any():
                any_present = True
                out[:, lo:hi] = flat
        return out, any_present

    def encode_codes(
        self,
        shot_data: Mapping[str, cache.CachedSignal | None],
        window_t0: float,
        n_live_frames: int,
        *,
        padded_frames: int = timebase.MAX_FRAMES,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> tuple[torch.LongTensor, bool]:
        vals, present = self.encode_values(
            shot_data, window_t0, n_live_frames, dt_frame=dt_frame
        )
        f_pad = max(int(padded_frames), n_live_frames)
        codes = torch.full((f_pad, self.n_tok), PLACEHOLDER_CODE, dtype=torch.long)
        if not present:
            codes[:n_live_frames] = self.missing_code
            return codes, False
        idx = self.grids.index(vals[..., None])[..., 0]  # (n_live, n_tok)
        arr = np.where(idx < 0, self.missing_code, idx).astype(np.int64)
        codes[:n_live_frames] = torch.from_numpy(arr)
        return codes, True

    def decode_to_signals(
        self,
        codes: torch.Tensor | np.ndarray,
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        arr = (
            codes.detach().cpu().numpy()
            if isinstance(codes, torch.Tensor)
            else np.asarray(codes)
        )
        if arr.ndim != 2 or arr.shape[1] != self.n_tok:
            raise ValueError(f"{self.name}: expected (F, {self.n_tok}), got {arr.shape}")
        n_f = int(n_frames) if n_frames is not None else int(arr.shape[0])
        arr = arr[:n_f]
        centres = self.grids.centres()[:, 0, :]  # (n_tok, n_bins)
        valid = (arr >= 0) & (arr < self.grids.n_bins)
        safe_idx = np.where(valid, arr, 0)
        vals = np.where(valid, centres[np.arange(self.n_tok)[None, :], safe_idx], np.nan)

        out: dict[str, np.ndarray] = {}
        for spec in self.signals:
            lo, hi, n_ch, k = self._slices[spec.name]
            if sample_frames_by_signal is not None and spec.name in sample_frames_by_signal:
                fi = np.asarray(sample_frames_by_signal[spec.name], dtype=np.int64)
            else:
                spf = max(1, int(round(float(dt_frame) / float(spec.dt))))
                fi = np.repeat(np.arange(n_f, dtype=np.int64), spf)
            sig_vals = vals[:, lo:hi].reshape(n_f, n_ch, k)
            u_dec = _idct_25ms(sig_vals, fi, n_f).reshape(*spec.values_shape, len(fi))
            out[spec.name] = _physical_from_domain(
                u_dec, self.stats[spec.name], spec, self.domains[spec.name]
            )
        return out


@dataclass
class PCABlock:
    """One spatial PCA sub-block inside :class:`GroupedPCADCTCodec`."""

    spec: tasks.SignalSpec
    stats: transform.ChannelStats
    profile_mean: np.ndarray  # (D,)
    basis: np.ndarray         # (n_comp, D)
    eigenvalues: np.ndarray   # (n_comp,)
    n_comp: int
    k_t: int
    domain: str = "signal"
    ridge: float = 0.0

    @property
    def n_points(self) -> int:
        return int(np.prod(self.spec.values_shape))

    @property
    def n_tok(self) -> int:
        return int(self.n_comp) * int(self.k_t)

    def min_valid_points(self) -> int:
        """Minimum finite spatial points required to solve the PCA projection."""
        return max(1, min(self.n_points, max(int(self.n_comp), self.n_points // 2)))

    def project_samples(self, u: np.ndarray) -> np.ndarray:
        """Project ``u (*values_shape, T)`` onto ``(n_comp, T)`` PCA scores."""
        t_len = u.shape[-1]
        r = u.reshape(self.n_points, t_len).T - self.profile_mean  # (T, D)
        a = np.full((t_len, self.n_comp), np.nan, dtype=np.float64)
        e = self.eigenvalues[: self.n_comp]
        active = np.flatnonzero(e > 0)
        ok = np.isfinite(r)
        min_valid = self.min_valid_points()
        has = ok.sum(axis=1) >= min_valid
        a[has] = 0.0
        if len(active) and has.any():
            lam = max(float(self.ridge), 1e-10 * float(e[0]))
            b = self.basis[: self.n_comp][active]  # (m, D)
            pen = lam / e[active]
            packed = np.packbits(ok, axis=1)
            _, first, inverse = np.unique(
                packed, axis=0, return_index=True, return_inverse=True
            )
            inverse = inverse.reshape(-1)
            for g in range(len(first)):
                rows = np.flatnonzero((inverse == g) & has)
                if not len(rows):
                    continue
                v = ok[first[g]]
                bv = b[:, v]
                # Shrink modes whose energy lies mostly on unobserved channels so missing
                # outer channels do not extrapolate core noise spikes.
                unobs = np.maximum(0.0, 1.0 - (bv * bv).sum(axis=1))
                extra_pen = 0.2 * (unobs * unobs) / np.maximum(e[active], 1e-6)
                sol = np.linalg.solve(
                    bv @ bv.T + np.diag(pen + extra_pen),
                    bv @ r[np.ix_(rows, np.flatnonzero(v))].T,
                )
                a[np.ix_(rows, active)] = sol.T
        return a.T  # (n_comp, T)

    def reconstruct_samples(self, a: np.ndarray) -> np.ndarray:
        """Reconstruct ``a (n_comp, T)`` back to ``(*values_shape, T)`` in domain."""
        dom = self.profile_mean + a.T @ self.basis[: self.n_comp]  # (T, D)
        return dom.T.reshape(*self.spec.values_shape, a.shape[1])


@dataclass
class GroupedPCADCTCodec:
    """Grouped 25 ms spatial-PCA + temporal-DCT codec with independent sub-blocks."""

    name: str
    blocks: tuple[PCABlock, ...]
    grids: GridSet

    def __post_init__(self) -> None:
        self._slices: dict[str, tuple[int, int]] = {}
        off = 0
        for blk in self.blocks:
            n_t = blk.n_tok
            self._slices[blk.spec.name] = (off, off + n_t)
            off += n_t
        self.n_tok = off
        if self.grids.n_tok != self.n_tok or self.grids.n_val != 1:
            raise ValueError(
                f"{self.name}: grids shape {(self.grids.n_tok, self.grids.n_val)} != ({self.n_tok}, 1)"
            )

    @property
    def signals(self) -> tuple[tasks.SignalSpec, ...]:
        return tuple(blk.spec for blk in self.blocks)

    @property
    def codebook_size(self) -> int:
        return int(self.grids.n_bins) + 1

    @property
    def missing_code(self) -> int:
        return int(self.grids.n_bins)

    def encode_values(
        self,
        shot_data: Mapping[str, cache.CachedSignal | None],
        window_t0: float,
        n_live_frames: int,
        *,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> tuple[np.ndarray, bool]:
        out = np.full((n_live_frames, self.n_tok), np.nan, dtype=np.float64)
        any_present = False
        for blk in self.blocks:
            cs = shot_data.get(blk.spec.name)
            if cs is None or cs.values.shape[-1] == 0:
                continue
            lo, hi = self._slices[blk.spec.name]
            u = _domain_from_model(cs.values, blk.stats, blk.spec, blk.domain)
            scores = blk.project_samples(u)  # (n_comp, T)
            fi = timebase.sample_frame_index(
                scores.shape[1], cs.t0, cs.dt, window_t0, dt_frame=dt_frame
            )
            dct_f = _dct_25ms(scores, fi, n_live_frames, blk.k_t)
            flat = dct_f.reshape(n_live_frames, blk.n_tok)
            if np.isfinite(flat).any():
                any_present = True
                out[:, lo:hi] = flat
        return out, any_present

    def encode_codes(
        self,
        shot_data: Mapping[str, cache.CachedSignal | None],
        window_t0: float,
        n_live_frames: int,
        *,
        padded_frames: int = timebase.MAX_FRAMES,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> tuple[torch.LongTensor, bool]:
        vals, present = self.encode_values(
            shot_data, window_t0, n_live_frames, dt_frame=dt_frame
        )
        f_pad = max(int(padded_frames), n_live_frames)
        codes = torch.full((f_pad, self.n_tok), PLACEHOLDER_CODE, dtype=torch.long)
        if not present:
            codes[:n_live_frames] = self.missing_code
            return codes, False
        idx = self.grids.index(vals[..., None])[..., 0]
        arr = np.where(idx < 0, self.missing_code, idx).astype(np.int64)
        codes[:n_live_frames] = torch.from_numpy(arr)
        return codes, True

    def decode_to_signals(
        self,
        codes: torch.Tensor | np.ndarray,
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        arr = (
            codes.detach().cpu().numpy()
            if isinstance(codes, torch.Tensor)
            else np.asarray(codes)
        )
        if arr.ndim != 2 or arr.shape[1] != self.n_tok:
            raise ValueError(f"{self.name}: expected (F, {self.n_tok}), got {arr.shape}")
        n_f = int(n_frames) if n_frames is not None else int(arr.shape[0])
        arr = arr[:n_f]
        centres = self.grids.centres()[:, 0, :]
        valid = (arr >= 0) & (arr < self.grids.n_bins)
        safe_idx = np.where(valid, arr, 0)
        vals = np.where(valid, centres[np.arange(self.n_tok)[None, :], safe_idx], np.nan)

        out: dict[str, np.ndarray] = {}
        for blk in self.blocks:
            lo, hi = self._slices[blk.spec.name]
            if (
                sample_frames_by_signal is not None
                and blk.spec.name in sample_frames_by_signal
            ):
                fi = np.asarray(sample_frames_by_signal[blk.spec.name], dtype=np.int64)
            else:
                spf = max(1, int(round(float(dt_frame) / float(blk.spec.dt))))
                fi = np.repeat(np.arange(n_f, dtype=np.int64), spf)
            sig_vals = vals[:, lo:hi].reshape(n_f, blk.n_comp, blk.k_t)
            a_dec = _idct_25ms(sig_vals, fi, n_f)  # (n_comp, T)
            dom_dec = blk.reconstruct_samples(a_dec)
            phys = _physical_from_domain(
                dom_dec, blk.stats, blk.spec, blk.domain
            )
            if blk.spec.name in (THOMSON_TE_SIGNAL, THOMSON_NE_SIGNAL):
                phys = np.maximum(phys, 0.0)
            out[blk.spec.name] = phys
        return out


@dataclass
class FixedCodecBundle:
    """Container of all 5 grouped 25 ms fixed codecs (vocab 65, 29 TokaMark signals)."""

    codecs: dict[str, GroupedFrameDCTCodec | GroupedPCADCTCodec]

    def __post_init__(self) -> None:
        if tuple(self.codecs.keys()) != GROUP_NAMES:
            # Reorder cleanly or validate completeness
            missing = set(GROUP_NAMES) - set(self.codecs)
            if missing:
                raise ValueError(f"FixedCodecBundle missing groups: {sorted(missing)}")
        seen_sigs: list[str] = []
        for g in GROUP_NAMES:
            for s in self.codecs[g].signals:
                seen_sigs.append(s.name)
        if set(seen_sigs) & EXCLUDED_ACTUATOR_SIGNALS:
            raise ValueError(
                f"actuator signal leaked into fixed codecs: {set(seen_sigs) & EXCLUDED_ACTUATOR_SIGNALS}"
            )
        if set(seen_sigs) != set(ALL_FIXED_SIGNALS):
            raise ValueError(
                f"signal coverage mismatch: {set(seen_sigs) ^ set(ALL_FIXED_SIGNALS)}"
            )

    @property
    def signal_names(self) -> tuple[str, ...]:
        return ALL_FIXED_SIGNALS

    def n_tokens(self) -> dict[str, int]:
        return {g: int(self.codecs[g].n_tok) for g in GROUP_NAMES}

    def encode_frame(
        self,
        shot_data: Mapping[str, cache.CachedSignal | None],
        window_t0: float,
        n_live_frames: int,
        *,
        padded_frames: int = timebase.MAX_FRAMES,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> tuple[dict[str, torch.LongTensor], dict[str, bool]]:
        """Encode all 5 grouped codecs onto padded ``(F_pad, n_tok)`` int64 tensors."""
        codes: dict[str, torch.LongTensor] = {}
        present: dict[str, bool] = {}
        for g in GROUP_NAMES:
            c, p = self.codecs[g].encode_codes(
                shot_data,
                window_t0,
                n_live_frames,
                padded_frames=padded_frames,
                dt_frame=dt_frame,
            )
            codes[g] = c
            present[g] = p
        return codes, present

    def decode_to_signals(
        self,
        codes_dict: Mapping[str, torch.Tensor | np.ndarray],
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        """Decode grouped codes back to exact 29 TokaMark signals in physical units."""
        out: dict[str, np.ndarray] = {}
        for g in GROUP_NAMES:
            if g not in codes_dict:
                continue
            out.update(
                self.codecs[g].decode_to_signals(
                    codes_dict[g],
                    sample_frames_by_signal=sample_frames_by_signal,
                    n_frames=n_frames,
                    dt_frame=dt_frame,
                )
            )
        return out

    def save(self, out_dir: Path | str) -> tuple[Path, Path]:
        """Save ``fixed_codecs.npz`` and ``fixed_codecs.json`` atomically."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        npz_path = out_path / "fixed_codecs.npz"
        json_path = out_path / "fixed_codecs.json"

        arrays: dict[str, np.ndarray] = {}
        meta: dict[str, Any] = {"groups": {}, "vocab_size": FIXED_VOCAB_SIZE, "n_bins": FIXED_N_BINS}

        for g in GROUP_NAMES:
            codec = self.codecs[g]
            arrays[f"{g}::grid_lo"] = np.asarray(codec.grids.lo, dtype=np.float64)
            arrays[f"{g}::grid_hi"] = np.asarray(codec.grids.hi, dtype=np.float64)
            arrays[f"{g}::grid_width"] = np.asarray(codec.grids.width, dtype=np.float64)

            if isinstance(codec, GroupedFrameDCTCodec):
                g_meta: dict[str, Any] = {
                    "kind": "frame_dct",
                    "n_tok": codec.n_tok,
                    "signals": [s.name for s in codec.signals],
                    "k_per_signal": dict(codec.k_per_signal),
                    "domains": dict(codec.domains),
                }
                for s in codec.signals:
                    st = codec.stats[s.name]
                    arrays[f"{g}::st::{s.name}::compress"] = np.array(st.compress)
                    arrays[f"{g}::st::{s.name}::scale"] = np.asarray(st.scale, dtype=np.float64)
                    arrays[f"{g}::st::{s.name}::mean"] = np.asarray(st.mean, dtype=np.float64)
                    arrays[f"{g}::st::{s.name}::std"] = np.asarray(st.std, dtype=np.float64)
                meta["groups"][g] = g_meta
            elif isinstance(codec, GroupedPCADCTCodec):
                blocks_meta = []
                for blk in codec.blocks:
                    sn = blk.spec.name
                    blocks_meta.append(
                        {
                            "signal": sn,
                            "n_comp": blk.n_comp,
                            "k_t": blk.k_t,
                            "domain": blk.domain,
                            "ridge": blk.ridge,
                        }
                    )
                    arrays[f"{g}::pca::{sn}::profile_mean"] = blk.profile_mean
                    arrays[f"{g}::pca::{sn}::basis"] = blk.basis
                    arrays[f"{g}::pca::{sn}::eigenvalues"] = blk.eigenvalues
                    arrays[f"{g}::st::{sn}::compress"] = np.array(blk.stats.compress)
                    arrays[f"{g}::st::{sn}::scale"] = np.asarray(blk.stats.scale, dtype=np.float64)
                    arrays[f"{g}::st::{sn}::mean"] = np.asarray(blk.stats.mean, dtype=np.float64)
                    arrays[f"{g}::st::{sn}::std"] = np.asarray(blk.stats.std, dtype=np.float64)
                meta["groups"][g] = {
                    "kind": "pca_dct",
                    "n_tok": codec.n_tok,
                    "blocks": blocks_meta,
                }

        tmp_npz = npz_path.with_name(f"{npz_path.name}.{os.getpid()}.tmp.npz")
        np.savez(tmp_npz, **arrays)
        os.replace(tmp_npz, npz_path)

        tmp_json = json_path.with_name(f"{json_path.name}.{os.getpid()}.tmp")
        tmp_json.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_json, json_path)
        return npz_path, json_path

    @classmethod
    def load(cls, path_or_dir: Path | str) -> FixedCodecBundle:
        """Load saved :class:`FixedCodecBundle` from ``fixed_codecs.{npz,json}``."""
        p = Path(path_or_dir)
        out_dir = p if p.is_dir() else p.parent
        meta = json.loads((out_dir / "fixed_codecs.json").read_text())
        n_bins = int(meta.get("n_bins", FIXED_N_BINS))
        specs = _signal_specs_map()

        codecs: dict[str, GroupedFrameDCTCodec | GroupedPCADCTCodec] = {}
        with np.load(out_dir / "fixed_codecs.npz", allow_pickle=False) as z:
            for g in GROUP_NAMES:
                gm = meta["groups"][g]
                grids = GridSet(
                    np.asarray(z[f"{g}::grid_lo"], dtype=np.float64),
                    np.asarray(z[f"{g}::grid_hi"], dtype=np.float64),
                    np.asarray(z[f"{g}::grid_width"], dtype=np.float64),
                    n_bins=n_bins,
                )
                if gm["kind"] == "frame_dct":
                    sigs = tuple(specs[sn] for sn in gm["signals"])
                    stats_map = {
                        sn: transform.ChannelStats(
                            str(z[f"{g}::st::{sn}::compress"]),
                            np.asarray(z[f"{g}::st::{sn}::scale"], dtype=np.float64),
                            np.asarray(z[f"{g}::st::{sn}::mean"], dtype=np.float64),
                            np.asarray(z[f"{g}::st::{sn}::std"], dtype=np.float64),
                        )
                        for sn in gm["signals"]
                    }
                    codecs[g] = GroupedFrameDCTCodec(
                        name=g,
                        signals=sigs,
                        stats=stats_map,
                        k_per_signal={k: int(v) for k, v in gm["k_per_signal"].items()},
                        domains=dict(gm["domains"]),
                        grids=grids,
                    )
                elif gm["kind"] == "pca_dct":
                    blocks = []
                    for bm in gm["blocks"]:
                        sn = str(bm["signal"])
                        st = transform.ChannelStats(
                            str(z[f"{g}::st::{sn}::compress"]),
                            np.asarray(z[f"{g}::st::{sn}::scale"], dtype=np.float64),
                            np.asarray(z[f"{g}::st::{sn}::mean"], dtype=np.float64),
                            np.asarray(z[f"{g}::st::{sn}::std"], dtype=np.float64),
                        )
                        blocks.append(
                            PCABlock(
                                spec=specs[sn],
                                stats=st,
                                profile_mean=np.asarray(z[f"{g}::pca::{sn}::profile_mean"], dtype=np.float64),
                                basis=np.asarray(z[f"{g}::pca::{sn}::basis"], dtype=np.float64),
                                eigenvalues=np.asarray(z[f"{g}::pca::{sn}::eigenvalues"], dtype=np.float64),
                                n_comp=int(bm["n_comp"]),
                                k_t=int(bm["k_t"]),
                                domain=str(bm["domain"]),
                                ridge=float(bm.get("ridge", 0.0)),
                            )
                        )
                    codecs[g] = GroupedPCADCTCodec(name=g, blocks=tuple(blocks), grids=grids)
                else:
                    raise ValueError(f"unknown codec kind {gm['kind']!r} for {g}")
        return cls(codecs=codecs)


def fit_fixed_codec_bundle(
    train_shots: Sequence[int | str],
    *,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    max_shots: int = 2000,
    seed: int = 0,
    n_bins: int = FIXED_N_BINS,
    margin: float = 0.05,
    efit_asinh_domain: str = "compressed",
    magnetics_asinh_domain: str = "compressed",
) -> FixedCodecBundle:
    """Fit all 5 grouped 25 ms fixed codecs on ``train_shots`` from ``cache/v1``."""
    v1_root = Path(cache_v1_dir)
    all_stats = transform.load_stats(v1_root / "stats.npz")
    specs = _signal_specs_map()
    ip_stats = all_stats[timebase.PLASMA_IP_SIGNAL]

    shots_sorted = sorted({int(s) for s in train_shots})
    if max_shots > 0 and len(shots_sorted) > max_shots:
        rng = np.random.default_rng(seed)
        shots_sel = sorted(
            int(s) for s in rng.choice(shots_sorted, size=int(max_shots), replace=False)
        )
    else:
        shots_sel = shots_sorted

    efit_scalars_specs = tuple(specs[s] for s in EFIT_SCALAR_SIGNALS)
    efit_scalars_k = {s: EFIT_SCALARS_KT for s in EFIT_SCALAR_SIGNALS}
    efit_scalars_domains = {
        s: _resolve_signal_domain(all_stats[s], efit_asinh_domain)
        for s in EFIT_SCALAR_SIGNALS
    }

    mag_specs = tuple(specs[s] for s in MAGNETICS_SLOW_SIGNALS)
    mag_k = dict(MAGNETICS_SLOW_KT)
    mag_domains = {
        s: _resolve_signal_domain(all_stats[s], magnetics_asinh_domain)
        for s in MAGNETICS_SLOW_SIGNALS
    }

    pca_specs = {
        s: specs[s]
        for s in (*EFIT_SHAPE_SIGNALS, THOMSON_TE_SIGNAL, THOMSON_NE_SIGNAL)
    }
    pca_sample_rows: dict[str, list[np.ndarray]] = {s: [] for s in pca_specs}

    # First pass: collect plasma windows, PCA sample matrices, and DCT values for frame_dct groups
    efit_dct_samples: list[np.ndarray] = []
    mag_dct_samples: list[np.ndarray] = []
    shot_windows: list[tuple[int, float, int]] = []

    read_names = list(ALL_FIXED_SIGNALS)
    if timebase.PLASMA_IP_SIGNAL not in read_names:
        read_names.append(timebase.PLASMA_IP_SIGNAL)

    for shot in shots_sel:
        h5_path = v1_root / "shots" / f"{shot}.h5"
        if not h5_path.is_file():
            continue
        sd = cache.read_shot(h5_path, read_names)
        grid, _ = timebase.plasma_frame_range_25ms(sd, ip_stats)
        if grid is None:
            continue
        w_t0 = float(grid["window_t0"])
        n_live = int(grid["n_live_frames"])
        shot_windows.append((shot, w_t0, n_live))

        # Accumulate PCA sample rows (in signal domain) for valid plasma time points
        for sn, spec in pca_specs.items():
            cs = sd.get(sn)
            if cs is None or cs.values.shape[-1] == 0:
                continue
            fi = timebase.sample_frame_index(cs.values.shape[-1], cs.t0, cs.dt, w_t0)
            in_win = (fi >= 0) & (fi < n_live)
            if not in_win.any():
                continue
            u = _domain_from_model(cs.values[..., in_win], all_stats[sn], spec, "signal")
            d = int(np.prod(spec.values_shape))
            rows = u.reshape(d, -1).T  # (T_in, D)
            n_comp_s = (
                EFIT_SHAPE_N_COMP[sn] if sn in EFIT_SHAPE_N_COMP else THOMSON_N_COMP
            )
            min_v = max(1, min(d, max(int(n_comp_s), d // 2)))
            valid_rows = np.isfinite(rows).sum(axis=1) >= min_v
            if valid_rows.any():
                pca_sample_rows[sn].append(rows[valid_rows].astype(np.float32))

        # Encode frame_dct values
        # efit_scalars
        n_tok_efit = sum(int(np.prod(sp.values_shape)) * EFIT_SCALARS_KT for sp in efit_scalars_specs)
        efit_mat = np.full((n_live, n_tok_efit), np.nan, dtype=np.float64)
        off = 0
        for sp in efit_scalars_specs:
            n_ch = int(np.prod(sp.values_shape))
            n_t = n_ch * EFIT_SCALARS_KT
            cs = sd.get(sp.name)
            if cs is not None and cs.values.shape[-1] > 0:
                u = _domain_from_model(
                    cs.values, all_stats[sp.name], sp, efit_scalars_domains[sp.name]
                ).reshape(n_ch, -1)
                fi = timebase.sample_frame_index(u.shape[1], cs.t0, cs.dt, w_t0)
                efit_mat[:, off : off + n_t] = _dct_25ms(u, fi, n_live, EFIT_SCALARS_KT).reshape(
                    n_live, n_t
                )
            off += n_t
        if np.isfinite(efit_mat).any():
            efit_dct_samples.append(efit_mat)

        # magnetics_slow
        n_tok_mag = sum(int(np.prod(sp.values_shape)) * mag_k[sp.name] for sp in mag_specs)
        mag_mat = np.full((n_live, n_tok_mag), np.nan, dtype=np.float64)
        off = 0
        for sp in mag_specs:
            n_ch = int(np.prod(sp.values_shape))
            k = mag_k[sp.name]
            n_t = n_ch * k
            cs = sd.get(sp.name)
            if cs is not None and cs.values.shape[-1] > 0:
                u = _domain_from_model(
                    cs.values, all_stats[sp.name], sp, mag_domains[sp.name]
                ).reshape(n_ch, -1)
                fi = timebase.sample_frame_index(u.shape[1], cs.t0, cs.dt, w_t0)
                mag_mat[:, off : off + n_t] = _dct_25ms(u, fi, n_live, k).reshape(
                    n_live, n_t
                )
            off += n_t
        if np.isfinite(mag_mat).any():
            mag_dct_samples.append(mag_mat)

    if not shot_windows:
        raise RuntimeError("fit_fixed_codec_bundle: no valid training shots loaded")

    def _fit_grid_from_rows(rows_list: list[np.ndarray]) -> GridSet:
        stacked = np.concatenate(rows_list, axis=0)  # (N_frames, n_tok)
        lo, hi, width = fit_ranges(stacked[:, :, None], margin=float(margin))
        return GridSet(lo, hi, width, n_bins=int(n_bins))

    efit_scalars_codec = GroupedFrameDCTCodec(
        name="efit_scalars",
        signals=efit_scalars_specs,
        stats={s: all_stats[s] for s in EFIT_SCALAR_SIGNALS},
        k_per_signal=efit_scalars_k,
        domains=efit_scalars_domains,
        grids=_fit_grid_from_rows(efit_dct_samples),
    )

    mag_slow_codec = GroupedFrameDCTCodec(
        name="magnetics_slow",
        signals=mag_specs,
        stats={s: all_stats[s] for s in MAGNETICS_SLOW_SIGNALS},
        k_per_signal=mag_k,
        domains=mag_domains,
        grids=_fit_grid_from_rows(mag_dct_samples),
    )

    # Fit PCA bases
    pca_blocks: dict[str, PCABlock] = {}
    n_comp_map = {
        **EFIT_SHAPE_N_COMP,
        THOMSON_TE_SIGNAL: THOMSON_N_COMP,
        THOMSON_NE_SIGNAL: THOMSON_N_COMP,
    }
    k_t_map = {
        **{s: EFIT_SHAPE_KT for s in EFIT_SHAPE_SIGNALS},
        THOMSON_TE_SIGNAL: THOMSON_KT,
        THOMSON_NE_SIGNAL: THOMSON_KT,
    }
    for sn, rows_list in pca_sample_rows.items():
        if not rows_list:
            raise RuntimeError(f"fit_fixed_codec_bundle: no training samples for PCA signal {sn}")
        mat = np.concatenate(rows_list, axis=0)
        n_comp = n_comp_map[sn]
        p_mean, basis, eig, total_var = tok_codecs.fit_pca(mat, n_comp)
        d_pts = int(np.prod(pca_specs[sn].values_shape))
        partly_valid = not bool(np.isfinite(mat).all())
        ridge_val = (
            max(0.0, float(total_var - float(np.asarray(eig)[:n_comp].sum())) / max(1, d_pts))
            if partly_valid
            else 0.0
        )
        pca_blocks[sn] = PCABlock(
            spec=pca_specs[sn],
            stats=all_stats[sn],
            profile_mean=p_mean,
            basis=basis,
            eigenvalues=eig,
            n_comp=n_comp,
            k_t=k_t_map[sn],
            domain="signal",
            ridge=ridge_val,
        )

    # Second pass: fit GridSets for the 3 PCA+DCT codecs
    pca_groups: dict[str, tuple[PCABlock, ...]] = {
        "efit_shape_psi": tuple(pca_blocks[s] for s in EFIT_SHAPE_SIGNALS),
        "thomson_te": (pca_blocks[THOMSON_TE_SIGNAL],),
        "thomson_ne": (pca_blocks[THOMSON_NE_SIGNAL],),
    }
    pca_dct_samples: dict[str, list[np.ndarray]] = {g: [] for g in pca_groups}
    pca_sig_names = list(pca_specs.keys())

    for shot, w_t0, n_live in shot_windows:
        sd = cache.read_shot(v1_root / "shots" / f"{shot}.h5", pca_sig_names)
        for g, blks in pca_groups.items():
            n_tok_g = sum(b.n_tok for b in blks)
            mat = np.full((n_live, n_tok_g), np.nan, dtype=np.float64)
            off = 0
            any_ok = False
            for blk in blks:
                cs = sd.get(blk.spec.name)
                if cs is not None and cs.values.shape[-1] > 0:
                    u = _domain_from_model(cs.values, blk.stats, blk.spec, blk.domain)
                    scores = blk.project_samples(u)
                    fi = timebase.sample_frame_index(scores.shape[1], cs.t0, cs.dt, w_t0)
                    dct_f = _dct_25ms(scores, fi, n_live, blk.k_t).reshape(n_live, blk.n_tok)
                    if np.isfinite(dct_f).any():
                        mat[:, off : off + blk.n_tok] = dct_f
                        any_ok = True
                off += blk.n_tok
            if any_ok:
                pca_dct_samples[g].append(mat)

    codecs_dict: dict[str, GroupedFrameDCTCodec | GroupedPCADCTCodec] = {
        "efit_scalars": efit_scalars_codec,
        "efit_shape_psi": GroupedPCADCTCodec(
            name="efit_shape_psi",
            blocks=pca_groups["efit_shape_psi"],
            grids=_fit_grid_from_rows(pca_dct_samples["efit_shape_psi"]),
        ),
        "thomson_te": GroupedPCADCTCodec(
            name="thomson_te",
            blocks=pca_groups["thomson_te"],
            grids=_fit_grid_from_rows(pca_dct_samples["thomson_te"]),
        ),
        "thomson_ne": GroupedPCADCTCodec(
            name="thomson_ne",
            blocks=pca_groups["thomson_ne"],
            grids=_fit_grid_from_rows(pca_dct_samples["thomson_ne"]),
        ),
        "magnetics_slow": mag_slow_codec,
    }
    return FixedCodecBundle(codecs=codecs_dict)
