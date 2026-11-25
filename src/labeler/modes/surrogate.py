"""Equilibrium-free Causal RoPE-SwiGLU Ring Transformer surrogate for MHD (m, n) labelling.

Scores every candidate ``|n| in {1, 2, 3}`` non-harmonic, non-line TokEye track directly from the
21 Mirnov probes in ``<shot>_processed.h5`` (all 16 phi=322 deg poloidal ring probes plus the 5
other toroidal midplane probes), with ZERO EFIT equilibrium, ZERO CER/ZIPFIT rotation, and ZERO
ECE/CO2/Thomson inputs.

Matches omnimode's ``option_a_rt_blocked_ring`` feature extraction, 1.67M-parameter
``CausalModernTransformer`` architecture, per-checkpoint standardization and temperature scaling,
and per-fold strictly causal cross-track belief carry-over (``apply_causal_continuity``).

Archived weights live at ``/projects/EKOLEMEN/tokamaksi/diiid/models/omnimode_surrogate_ring/``
(mirrored onto scratch for SLURM compute nodes) with a ``SHA256SUMS`` manifest verified on load.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from labeler.config import atomic_path

# ------------------------------------------------------------------ constants

#: Full 16-probe phi=322 deg poloidal ring (ref = row 15 MPI66M322D at index 0) + 5 extra toroidal.
MIR_RING_ROWS = (15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
TOR_EXTRA_ROWS = (16, 18, 20, 21, 22)
MIR_ALL_ROWS = MIR_RING_ROWS + TOR_EXTRA_ROWS  # 21 probes
TOR_LOCAL_IDX = (0, 16, 17, 18, 19, 20)
TOR_PHIS_RAD = np.deg2rad([317.4, 132.5, 312.4, 19.5, 97.4, 307.0])

#: Canonical 12-class order matching omnimode `modes.labelmodel.NAMES`.
NAMES = (
    "1/1",
    "2/1",
    "3/1",
    "4/1",
    "2/2",
    "3/2",
    "4/2",
    "5/2",
    "3/3",
    "4/3",
    "5/3",
    "7/3",
)
N_CLASSES = len(NAMES)
N_OF_CLASS = np.array([int(name.split("/")[1]) for name in NAMES], dtype=np.int64)

FEATURE_DIM = 451
MAX_LEN = 160
WIN_TOTAL_MS = 16.0
SUB_WIN_MS = 8.0
N_SUB = 4
SUB_OFFSETS_MS = (-16.0, -13.3333, -10.6667, -8.0)

DEFAULT_P_CONF = 0.55
SURROGATE_MODE = "option_a_causal_transformer_ring"
SOURCE = "surrogate_ring"
LOW_CONF_WHY = "low confidence"
DEFAULT_MODELS_DIR = Path("/projects/EKOLEMEN/tokamaksi/diiid/models/omnimode_surrogate_ring")


# ------------------------------------------------------------------ model architecture


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward network."""

    def __init__(self, dim: int, hidden: int, p_drop: float = 0.15):
        super().__init__()
        self.w_gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(p_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class ModalityGatedStem(nn.Module):
    """Physics-structured stem encoding [Mirnov(0:162), ECE(162:364), CO2(364:424), Scalars(424:451)]."""

    def __init__(self, d_in: int = FEATURE_DIM, d_model: int = 192, p_drop: float = 0.18):
        super().__init__()
        if d_in != FEATURE_DIM:
            raise ValueError(f"Expected D={FEATURE_DIM}, got {d_in}")
        self.mir_enc = nn.Sequential(nn.Linear(162, 96), RMSNorm(96), nn.SiLU())
        self.ece_enc = nn.Sequential(nn.Linear(202, 96), RMSNorm(96), nn.SiLU())
        self.co2_enc = nn.Sequential(nn.Linear(60, 48), RMSNorm(48), nn.SiLU())
        self.sca_enc = nn.Sequential(nn.Linear(27, 48), RMSNorm(48), nn.SiLU())
        self.mod_gate = nn.Sequential(nn.Linear(288, 64), nn.SiLU(), nn.Linear(64, 4))
        self.fuse = nn.Sequential(
            nn.Linear(288, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(p_drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_m = self.mir_enc(x[..., 0:162])
        h_e = self.ece_enc(x[..., 162:364])
        h_c = self.co2_enc(x[..., 364:424])
        h_s = self.sca_enc(x[..., 424:451])
        cat = torch.cat([h_m, h_e, h_c, h_s], dim=-1)
        g = torch.sigmoid(self.mod_gate(cat)) * 2.0
        gated = torch.cat(
            [h_m * g[..., 0:1], h_e * g[..., 1:2], h_c * g[..., 2:3], h_s * g[..., 3:4]],
            dim=-1,
        )
        return self.fuse(gated)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    L, Dh = q.size(2), q.size(3)
    inv_freq = 1.0 / (base ** (torch.arange(0, Dh, 2, device=q.device, dtype=torch.float32) / Dh))
    pos = torch.arange(L, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos()[None, None, :, :].to(q.dtype)
    sin = freqs.sin()[None, None, :, :].to(q.dtype)

    def _rot(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t[..., 0::2], t[..., 1::2]
        return torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1).flatten(-2)

    return _rot(q), _rot(k)


class CausalRoPEAttention(nn.Module):
    """Strictly causal Multi-Head Self-Attention with RoPE."""

    def __init__(self, d_model: int, n_heads: int = 4, p_drop: float = 0.15):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.p_drop = p_drop
        self.resid_drop = nn.Dropout(p_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rope(q, k)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.p_drop if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        return self.resid_drop(self.out_proj(y))


class CausalRoPETransformerBlock(nn.Module):
    """Pre-RMSNorm Causal RoPE Attention + SwiGLU FFN with learnable LayerScale."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 4,
        ffn_dim: int = 384,
        p_drop: float = 0.15,
        ls_init: float = 0.2,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalRoPEAttention(d_model, n_heads=n_heads, p_drop=p_drop)
        self.ls1 = nn.Parameter(torch.full((d_model,), ls_init))
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim, p_drop=p_drop)
        self.ls2 = nn.Parameter(torch.full((d_model,), ls_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1 * self.attn(self.norm1(x))
        x = x + self.ls2 * self.ffn(self.norm2(x))
        return x


class CausalModernTransformer(nn.Module):
    """Modality-Gated Modern Causal Transformer (RoPE + Pre-RMSNorm + SwiGLU + LayerScale)."""

    def __init__(
        self,
        d_in: int = FEATURE_DIM,
        n_classes: int = N_CLASSES,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 4,
        p_drop: float = 0.16,
    ):
        super().__init__()
        self.stem = ModalityGatedStem(d_in, d_model, p_drop=p_drop)
        self.blocks = nn.ModuleList(
            [
                CausalRoPETransformerBlock(
                    d_model, n_heads=n_heads, ffn_dim=2 * d_model, p_drop=p_drop
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_out = RMSNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(p_drop),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        h0 = self.stem(x)
        h = h0
        for blk in self.blocks:
            h = blk(h)
        h = self.norm_out(h)
        return self.head(torch.cat([h, h0], dim=-1))


# ------------------------------------------------------------------ causal Mirnov features


def _read_mirnov_stream(
    h5: h5py.File,
    rows: tuple[int, ...],
    t_lo: float,
    t_hi: float,
    max_fs_khz: float = 250.0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Read `mirnov` rows over `[t_lo - 25 ms, t_hi + 5 ms]`, strided to <= `max_fs_khz`."""
    if "mirnov" not in h5:
        return None, None
    grp = h5["mirnov"]
    if "xdata" not in grp or "ydata" not in grp:
        return None, None
    tx = np.asarray(grp["xdata"][:], dtype=np.float64)
    if tx.size < 16:
        return None, None
    if np.nanmax(tx) < 30.0:
        tx = tx * 1000.0
    dt = float(np.median(np.diff(tx[: min(2048, tx.size)])))
    if not np.isfinite(dt) or dt <= 0:
        return None, None
    i0 = max(0, int(np.searchsorted(tx, t_lo - 25.0, side="left")))
    i1 = min(tx.size, int(np.searchsorted(tx, t_hi + 5.0, side="right")))
    if i1 - i0 < 16:
        return None, None
    fs_khz = 1.0 / dt
    step = max(1, round(fs_khz / max_fs_khz)) if fs_khz > max_fs_khz * 1.25 else 1
    n_avail = grp["ydata"].shape[0]
    row_list = list(rows)
    valid_r = sorted({r for r in row_list if r < n_avail})
    if not valid_r:
        return None, None
    raw = np.asarray(grp["ydata"][valid_r, i0:i1:step], dtype=np.float32)
    t_sub = tx[i0:i1:step]
    out = np.full((len(row_list), t_sub.size), np.nan, dtype=np.float32)
    pos = {r: k for k, r in enumerate(valid_r)}
    for j, r in enumerate(row_list):
        if r in pos:
            out[j] = raw[pos[r]]
    return t_sub, out


def _causal_subwin_demod(
    t_arr: np.ndarray | None, y_arr: np.ndarray | None, t_k: float, f0_khz: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4-subwindow strictly causal (`t <= t_k`) Hann-windowed single-frequency demodulation."""
    C = y_arr.shape[0] if y_arr is not None else len(MIR_ALL_ROWS)
    Z = np.zeros((C, N_SUB), dtype=np.complex128)
    P_tot = np.zeros((C, N_SUB), dtype=np.float64)
    ok = np.zeros(C, dtype=bool)
    if t_arr is None or y_arr is None or t_arr.size < 16:
        return Z, P_tot, ok

    j_end = int(np.searchsorted(t_arr, t_k, side="right"))
    j_beg = int(np.searchsorted(t_arr, t_k - WIN_TOTAL_MS, side="left"))
    if j_end - j_beg < 16:
        return Z, P_tot, ok
    seg_all = y_arr[:, j_beg:j_end]
    fin = np.isfinite(seg_all).all(axis=1)
    if not fin.any():
        return Z, P_tot, ok

    for s_idx, off in enumerate(SUB_OFFSETS_MS):
        a = int(np.searchsorted(t_arr, t_k + off, side="left"))
        b = min(int(np.searchsorted(t_arr, t_k + off + SUB_WIN_MS, side="right")), j_end)
        n_s = b - a
        if n_s < 8:
            return Z, P_tot, np.zeros(C, dtype=bool)
        tt = t_arr[a:b] - t_k
        w = np.hanning(n_s)
        w_norm = float(np.sqrt(np.sum(w**2)))
        if w_norm <= 0:
            return Z, P_tot, np.zeros(C, dtype=bool)
        kern = (w / w_norm) * np.exp(1j * 2.0 * np.pi * f0_khz * tt)
        ys = y_arr[fin, a:b].astype(np.float64)
        ys = ys - np.mean(ys, axis=1, keepdims=True)
        Z[fin, s_idx] = ys @ kern
        P_tot[fin, s_idx] = np.sum((ys * (w / w_norm)[None, :]) ** 2, axis=1)

    ok = fin & (np.sum(P_tot, axis=1) > 1e-24)
    return Z, P_tot, ok


def _xspec_features(
    S_xm: np.ndarray,
    P_x: np.ndarray,
    P_m: float,
    P_tot_x: np.ndarray,
    ok_x: np.ndarray,
) -> np.ndarray:
    C = S_xm.size
    out = np.zeros((C, 6), dtype=np.float32)
    valid = ok_x & (P_x > 1e-24) & (P_m > 1e-24) & np.isfinite(S_xm)
    if not valid.any():
        return out
    mag = np.abs(S_xm[valid])
    g2 = np.clip((mag**2) / np.maximum(P_x[valid] * P_m, 1e-30), 0.0, 1.0)
    u = np.where(mag > 1e-30, S_xm[valid] / np.maximum(mag, 1e-30), 0.0 + 0.0j)
    amp_rel = np.log10(np.maximum(np.sqrt(P_x[valid] / max(P_m, 1e-30)), 1e-6))
    snr = np.log10(
        np.maximum(
            P_x[valid] / np.maximum(P_tot_x[valid] - P_x[valid], 1e-12 * P_tot_x[valid] + 1e-24),
            1e-4,
        )
    )
    out[valid, 0] = 1.0
    out[valid, 1] = g2
    out[valid, 2] = np.real(u)
    out[valid, 3] = np.imag(u)
    out[valid, 4] = np.clip(amp_rel, -6.0, 6.0)
    out[valid, 5] = np.clip(snr, -4.0, 4.0)
    return out


def _toroidal_nsign_feats(
    S_tor: np.ndarray, P_tor: np.ndarray, P_m: float, n_tor: int
) -> np.ndarray:
    out = np.zeros(3, dtype=np.float32)
    if P_m <= 1e-24:
        return out
    g2 = np.clip((np.abs(S_tor) ** 2) / np.maximum(P_tor * P_m, 1e-30), 0.0, 1.0)
    ok = np.isfinite(S_tor) & (P_tor > 1e-24) & (g2 >= 0.15) & (np.abs(S_tor) > 0)
    if ok.sum() < 3:
        return out
    u = S_tor[ok] / np.abs(S_tor[ok])
    s_pos = float(abs(np.mean(u * np.exp(-1j * n_tor * TOR_PHIS_RAD[ok]))))
    s_neg = float(abs(np.mean(u * np.exp(+1j * n_tor * TOR_PHIS_RAD[ok]))))
    out[0], out[1], out[2] = s_pos, s_neg, s_pos - s_neg
    return out


def candidate_mask(T_df: pd.DataFrame) -> np.ndarray:
    """Boolean mask of candidate ``|n| in {1, 2, 3}`` non-harmonic, non-line tracks."""
    if T_df is None or T_df.empty:
        return np.zeros(0, dtype=bool)
    n_abs = T_df["n"].fillna(0).astype(int).abs()
    harm = (
        T_df["harm"].astype("boolean").fillna(False).astype(bool)
        if "harm" in T_df.columns
        else pd.Series(False, index=T_df.index)
    )
    line = (
        T_df["line"].astype("boolean").fillna(False).astype(bool)
        if "line" in T_df.columns
        else pd.Series(False, index=T_df.index)
    )
    return (n_abs.isin([1, 2, 3]) & ~harm & ~line).to_numpy(dtype=bool)


def extract_ring_sequences(
    shot: int,
    T_df: pd.DataFrame,
    fr_df: pd.DataFrame,
    corpus_path: Path,
    *,
    max_len: int = MAX_LEN,
) -> list[dict]:
    """Extract strictly causal 451-dim ring-only sequences for all candidate tracks of `shot`.

    Reads ONLY the 21 Mirnov rows (`MIR_ALL_ROWS`) from `corpus_path`; excluded diagnostic blocks
    (`[162:424]`, `[433:440]`, `[449:451]`) remain strictly 0.0, matching
    ``option_a_rt_train.apply_feature_mask(X, "ring")``.
    """
    if T_df is None or T_df.empty or fr_df is None or fr_df.empty:
        return []
    cand = T_df.loc[candidate_mask(T_df)]
    if cand.empty:
        return []

    fid_meta = {
        int(row.family_id): (abs(int(row.n)), float(row.t0))
        for row in cand.itertuples(index=False)
    }

    # Causal concurrent-track index across ALL tracks in the shot (tracker n & f0 only)
    fid_to_n_all = dict(zip(T_df["family_id"].astype(int), T_df["n"].fillna(0).astype(int).abs()))
    all_t = fr_df["t_ms"].to_numpy(np.float64)
    all_f = fr_df["f0"].to_numpy(np.float64)
    all_fid = fr_df["family_id"].astype(np.int32).to_numpy()
    all_n = np.array([fid_to_n_all.get(int(f), 0) for f in all_fid], dtype=np.int32)
    ord_all = np.argsort(all_t)
    all_t, all_f, all_n, all_fid = (
        all_t[ord_all],
        all_f[ord_all],
        all_n[ord_all],
        all_fid[ord_all],
    )

    fr_sub = (
        fr_df[fr_df["family_id"].isin(fid_meta)]
        .sort_values(["family_id", "t_ms"])
        .reset_index(drop=True)
    )
    if fr_sub.empty:
        return []

    t_min, t_max = float(fr_sub["t_ms"].min()), float(fr_sub["t_ms"].max())
    with h5py.File(corpus_path, "r") as h5:
        t_mir, y_mir = _read_mirnov_stream(h5, MIR_ALL_ROWS, t_min, t_max, max_fs_khz=250.0)

    n_ring_nr = 15
    tor_lidx = np.asarray(TOR_LOCAL_IDX, dtype=int)
    seqs: list[dict] = []

    for fid, grp in fr_sub.groupby("family_id", sort=False):
        fid_i = int(fid)
        n_tor, t0_tr = fid_meta[fid_i]
        ts_arr = grp["t_ms"].to_numpy(np.float64)
        fs_arr = grp["f0"].to_numpy(np.float64)
        n_orig = len(ts_arr)
        X_tr = np.zeros((n_orig, FEATURE_DIM), dtype=np.float32)

        c_mir_S = np.zeros(len(MIR_ALL_ROWS), dtype=np.complex128)
        c_mir_Px = np.zeros(len(MIR_ALL_ROWS), dtype=np.float64)
        c_mir_Pm = 0.0

        for k_idx, (t_k, f_k) in enumerate(zip(ts_arr, fs_arr)):
            Zm, Ptm, okm = _causal_subwin_demod(t_mir, y_mir, t_k, f_k)
            ref_ok = bool(okm[0])
            z_ref = Zm[0]
            pm_f = float(np.sum(np.abs(z_ref) ** 2)) if ref_ok else 0.0
            pt_ref = float(np.sum(Ptm[0])) if ref_ok else 0.0

            mir_f = np.zeros((n_ring_nr, 6), dtype=np.float32)
            mir_c = np.zeros((n_ring_nr, 4), dtype=np.float32)
            par_feat = np.zeros(6, dtype=np.float32)
            ns_feat = np.zeros(6, dtype=np.float32)

            if ref_ok and pm_f > 1e-24:
                s_all = np.sum(Zm * np.conj(z_ref)[None, :], axis=1)
                px_all = np.sum(np.abs(Zm) ** 2, axis=1)
                pt_all = np.sum(Ptm, axis=1)
                mir_f = _xspec_features(
                    s_all[1:16], px_all[1:16], pm_f, pt_all[1:16], okm[1:16]
                )
                ok_m2 = okm & np.isfinite(s_all)
                c_mir_S[ok_m2] += s_all[ok_m2]
                c_mir_Px[ok_m2] += px_all[ok_m2]
                c_mir_Pm += pm_f
                if okm[1] and okm[9] and px_all[1] > 1e-24 and px_all[9] > 1e-24:
                    u1a = s_all[1] / max(abs(s_all[1]), 1e-30)
                    u1b = s_all[9] / max(abs(s_all[9]), 1e-30)
                    hfs_avg = 0.5 * (u1a + u1b)
                    g_par = min(
                        abs(s_all[1]) ** 2 / (px_all[1] * pm_f),
                        abs(s_all[9]) ** 2 / (px_all[9] * pm_f),
                    )
                    par_feat[0] = float(np.clip(g_par, 0.0, 1.0))
                    if abs(hfs_avg) > 1e-12:
                        par_feat[1] = float(hfs_avg.real / abs(hfs_avg))
                        par_feat[2] = float(hfs_avg.imag / abs(hfs_avg))
                ns_feat[:3] = _toroidal_nsign_feats(
                    s_all[tor_lidx], px_all[tor_lidx], pm_f, n_tor
                )

            if c_mir_Pm > 1e-24:
                mc_full = _xspec_features(
                    c_mir_S[1:16],
                    c_mir_Px[1:16],
                    c_mir_Pm,
                    np.maximum(c_mir_Px[1:16] * 2.0, 1e-24),
                    c_mir_Px[1:16] > 1e-24,
                )
                mir_c = mc_full[:, 1:5]
                if c_mir_Px[1] > 1e-24 and c_mir_Px[9] > 1e-24:
                    u1a = c_mir_S[1] / max(abs(c_mir_S[1]), 1e-30)
                    u1b = c_mir_S[9] / max(abs(c_mir_S[9]), 1e-30)
                    hfs_avg = 0.5 * (u1a + u1b)
                    g_par = min(
                        abs(c_mir_S[1]) ** 2 / (c_mir_Px[1] * c_mir_Pm),
                        abs(c_mir_S[9]) ** 2 / (c_mir_Px[9] * c_mir_Pm),
                    )
                    par_feat[3] = float(np.clip(g_par, 0.0, 1.0))
                    if abs(hfs_avg) > 1e-12:
                        par_feat[4] = float(hfs_avg.real / abs(hfs_avg))
                        par_feat[5] = float(hfs_avg.imag / abs(hfs_avg))
                ns_feat[3:] = _toroidal_nsign_feats(
                    c_mir_S[tor_lidx], c_mir_Px[tor_lidx], c_mir_Pm, n_tor
                )

            sc = np.zeros(27, dtype=np.float32)
            sc[0] = float(np.log10(max(f_k, 0.1)))
            sc[1] = 1.0 if n_tor == 1 else 0.0
            sc[2] = 1.0 if n_tor == 2 else 0.0
            sc[3] = 1.0 if n_tor == 3 else 0.0
            sc[4] = float(np.log1p(max(t_k - t0_tr, 0.0)))
            sc[5] = float(np.log1p(k_idx))
            if k_idx > 0 and ts_arr[k_idx] > ts_arr[k_idx - 1]:
                sc[6] = float(
                    np.clip((f_k - fs_arr[k_idx - 1]) / (ts_arr[k_idx] - ts_arr[k_idx - 1]), -5.0, 5.0)
                )
            if ref_ok and pm_f > 1e-24:
                sc[7] = float(np.clip(np.log10(np.sqrt(pm_f)), -8.0, 4.0))
                sc[8] = float(
                    np.clip(
                        np.log10(
                            max(pm_f / max(pt_ref - pm_f, 1e-12 * pt_ref + 1e-24), 1e-4)
                        ),
                        -4.0,
                        4.0,
                    )
                )
            # sc[9:16] (Ip, Thomson) and sc[25:27] (B_T0) stay 0.0 under the ring mask
            j_c1 = int(np.searchsorted(all_t, t_k, side="right"))
            j_c0 = int(np.searchsorted(all_t, t_k - 12.0, side="left"))
            if j_c1 > j_c0:
                m_oth = all_fid[j_c0:j_c1] != fid_i
                if m_oth.any():
                    fn_o = all_n[j_c0:j_c1][m_oth]
                    ff_o = all_f[j_c0:j_c1][m_oth]
                    sc[16] = float(np.sum(fn_o == 1) > 0)
                    sc[17] = float(np.sum(fn_o == 2) > 0)
                    sc[18] = float(np.sum(fn_o == 3) > 0)
                    ratios = ff_o / max(f_k, 0.1)
                    sc[19] = float(np.clip(np.min(ratios), 0.0, 5.0))
                    sc[20] = float(np.clip(np.max(ratios), 0.0, 5.0))
                    sc[21] = float(np.any(np.abs(ratios - 0.5) < 0.06))
                    sc[22] = float(np.any(np.abs(ratios - 2.0) < 0.12))
                    sc[23] = float(np.any((fn_o == 1) & (ratios < 0.9)))
                    sc[24] = float(np.log1p(len(np.unique(all_fid[j_c0:j_c1][m_oth]))))

            row_vec = X_tr[k_idx]
            row_vec[0:90] = mir_f.ravel()
            row_vec[90:150] = mir_c.ravel()
            row_vec[150:156] = par_feat
            row_vec[156:162] = ns_feat
            row_vec[424:451] = sc
            X_tr[k_idx] = np.nan_to_num(row_vec, nan=0.0, posinf=0.0, neginf=0.0)

        if n_orig > max_len:
            sel = np.unique(np.round(np.linspace(0, n_orig - 1, max_len)).astype(int))
        else:
            sel = np.arange(n_orig)
        seqs.append(
            {
                "shot": int(shot),
                "family_id": fid_i,
                "n": int(n_tor),
                "n_orig": n_orig,
                "X": X_tr[sel],
                "t_ms": ts_arr[sel].astype(np.float32),
                "f_khz": fs_arr[sel].astype(np.float32),
            }
        )
    return seqs


# ------------------------------------------------------------------ calibration & continuity


def class_mask_np(n_val: int) -> np.ndarray:
    return N_OF_CLASS == abs(int(n_val))


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(np.clip(z, -60.0, 0.0))
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-30)


def apply_causal_continuity(
    seqs: list[dict],
    probs: np.ndarray,
    alpha: float,
    max_gap_ms: float = 180.0,
    tau_ms: float = 90.0,
    max_df_khz: float = 2.5,
) -> np.ndarray:
    """Strictly causal cross-track belief carry-over (``t_end[prev] <= t_start[curr]``)."""
    out = np.asarray(probs, dtype=np.float64).copy()
    if alpha <= 0.0 or not seqs:
        return out
    by_shot: dict[int, list[int]] = {}
    for i, sq in enumerate(seqs):
        by_shot.setdefault(int(sq["shot"]), []).append(i)
    for idxs in by_shot.values():
        idxs.sort(key=lambda i: (float(seqs[i]["t_ms"][0]), float(seqs[i]["t_ms"][-1])))
        history: list[tuple[float, float, int, np.ndarray, float]] = []
        for i in idxs:
            sq = seqs[i]
            t_start = float(sq["t_ms"][0])
            t_end = float(sq["t_ms"][-1])
            f_start = float(sq["f_khz"][0])
            f_end = float(sq["f_khz"][-1])
            n_val = abs(int(sq["n"]))
            cm = class_mask_np(n_val)
            lp = np.where(cm, np.log(np.maximum(out[i], 1e-12)), -1e9)
            best_dt = max_gap_ms + 1.0
            best_prior = None
            best_w = 0.0
            for pe, pf, pn, plp, pw in history:
                if pn != n_val:
                    continue
                dt = t_start - pe
                if 0.0 <= dt <= max_gap_ms and abs(f_start - pf) <= max_df_khz and dt < best_dt:
                    best_dt = dt
                    best_prior = plp
                    best_w = pw
            if best_prior is not None:
                decay = alpha * float(np.exp(-best_dt / tau_ms)) * best_w
                comb = np.where(cm, lp + decay * best_prior, -1e9)
                comb = comb - np.max(comb[cm])
                e = np.where(cm, np.exp(np.clip(comb, -60.0, 0.0)), 0.0)
                p_new = e / max(float(e.sum()), 1e-30)
                out[i] = p_new
                lp_post = np.where(cm, np.log(np.maximum(p_new, 1e-12)), -1e9)
            else:
                lp_post = lp
            w_len = min(1.0, float(sq["n_orig"]) / 5.0)
            history.append((t_end, f_end, n_val, lp_post, w_len))
    return out


def credible_set(p_vec: np.ndarray, level: float = 0.90) -> tuple[str, float, str]:
    """`(map_name, pmax, set90)` matching `omnimode.modes.labelmodel.credible`."""
    p = np.asarray(p_vec, dtype=np.float64)
    order = np.argsort(-p)
    best = int(order[0])
    chosen, acc = [], 0.0
    for j in order:
        if p[j] <= 0:
            break
        chosen.append(NAMES[int(j)])
        acc += float(p[j])
        if acc >= level:
            break
    return NAMES[best], float(p[best]), "|".join(chosen)


# ------------------------------------------------------------------ ensemble loading & inference


def verify_weights(weights_dir: Path) -> str:
    """Verify every file listed in ``SHA256SUMS`` under `weights_dir`; returns manifest sha256."""
    weights_dir = Path(weights_dir)
    manifest = weights_dir / "SHA256SUMS"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing {manifest}")
    for raw in manifest.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        expected, name = line.split(None, 1)
        name = name.lstrip("* ")
        target = weights_dir / name
        if not target.is_file():
            raise FileNotFoundError(f"missing weight file {target}")
        h = hashlib.sha256()
        with target.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        got = h.hexdigest()
        if got != expected:
            raise ValueError(f"sha256 mismatch on {target}: got {got}, expected {expected}")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


@dataclass
class _Member:
    model: CausalModernTransformer
    mu: np.ndarray
    sd: np.ndarray
    temp: float


class RingEnsemble:
    """5-fold x 3-seed Causal RoPE-SwiGLU Ring Transformer ensemble."""

    def __init__(
        self,
        fold_members: dict[int, list[_Member]],
        fold_alphas: dict[int, float],
        *,
        device: torch.device,
        weights_dir: Path,
        sha256: str,
    ):
        self.fold_members = fold_members
        self.fold_alphas = fold_alphas
        self.device = device
        self.weights_dir = Path(weights_dir)
        self.sha256 = sha256
        self.folds = sorted(fold_members)

    @classmethod
    def load(
        cls,
        weights_dir: str | Path,
        *,
        device: str = "cpu",
        folds: Iterable[int] | None = None,
        verify: bool = True,
    ) -> RingEnsemble:
        wdir = Path(weights_dir)
        sha = verify_weights(wdir) if verify else ""
        dev = torch.device(device)
        pick_folds = list(range(5)) if folds is None else sorted({int(f) for f in folds})
        fold_members: dict[int, list[_Member]] = {}
        fold_alphas: dict[int, float] = {}
        for f in pick_folds:
            summary_path = wdir / f"fold_{f}_summary.json"
            if not summary_path.is_file():
                raise FileNotFoundError(f"missing {summary_path}")
            fold_alphas[f] = float(json.loads(summary_path.read_text()).get("alpha", 0.0))
            ckpts = sorted(wdir.glob(f"model_f{f}_s*.pt"))
            if not ckpts:
                raise FileNotFoundError(f"no model_f{f}_s*.pt in {wdir}")
            members: list[_Member] = []
            for p in ckpts:
                ck = torch.load(p, map_location="cpu", weights_only=False)
                arch = ck.get("arch", "transformer")
                if arch != "transformer":
                    raise ValueError(f"{p}: unsupported arch {arch!r}")
                mu = np.asarray(ck["mu"], dtype=np.float32)
                sd = np.asarray(ck["sd"], dtype=np.float32)
                model = CausalModernTransformer(int(mu.shape[0]), N_CLASSES).to(dev)
                model.load_state_dict(ck["state_dict"])
                model.eval()
                members.append(_Member(model=model, mu=mu, sd=sd, temp=float(ck["temp"])))
            fold_members[f] = members
        return cls(
            fold_members,
            fold_alphas,
            device=dev,
            weights_dir=wdir,
            sha256=sha,
        )

    @torch.no_grad()
    def _predict_member_last_logits(
        self, member: _Member, seqs: list[dict], bs: int = 256
    ) -> np.ndarray:
        n_cls_t = torch.as_tensor(N_OF_CLASS, dtype=torch.long, device=self.device)
        out = np.zeros((len(seqs), N_CLASSES), dtype=np.float32)
        for a in range(0, len(seqs), bs):
            chunk = seqs[a : a + bs]
            B = len(chunk)
            lens = np.array([sq["X"].shape[0] for sq in chunk], dtype=np.int64)
            L = int(lens.max())
            X_pad = np.zeros((B, L, FEATURE_DIM), dtype=np.float32)
            for i, sq in enumerate(chunk):
                li = int(lens[i])
                X_pad[i, :li] = np.clip((sq["X"] - member.mu) / member.sd, -8.0, 8.0)
            xb = torch.from_numpy(X_pad).to(self.device)
            lb = torch.from_numpy(lens).to(self.device)
            logits = member.model(xb, lb)
            nb = torch.as_tensor(
                [abs(int(sq["n"])) for sq in chunk], dtype=torch.long, device=self.device
            )
            cmask = (nb[:, None] == n_cls_t[None, :])[:, None, :]
            logits = logits.masked_fill(~cmask, -1e9).cpu().numpy()
            for i in range(B):
                out[a + i] = logits[i, int(lens[i]) - 1]
        return out

    def predict_sequences(
        self, seqs: list[dict], *, bs: int = 256
    ) -> tuple[np.ndarray, np.ndarray]:
        """`(p_causal, p_raw)` of shape `(len(seqs), 12)`: per-fold seed average + causal
        continuity, then averaged across all loaded folds."""
        if not seqs:
            empty = np.zeros((0, N_CLASSES), dtype=np.float32)
            return empty, empty
        p_raw_sum = np.zeros((len(seqs), N_CLASSES), dtype=np.float64)
        p_causal_sum = np.zeros((len(seqs), N_CLASSES), dtype=np.float64)
        for f in self.folds:
            members = self.fold_members[f]
            p_fold = np.zeros((len(seqs), N_CLASSES), dtype=np.float64)
            for member in members:
                logits = self._predict_member_last_logits(member, seqs, bs=bs)
                p_fold += softmax_np(logits / member.temp) / len(members)
            p_raw_sum += p_fold / len(self.folds)
            p_c = apply_causal_continuity(seqs, p_fold, alpha=self.fold_alphas[f])
            p_causal_sum += p_c / len(self.folds)
        return p_causal_sum.astype(np.float32), p_raw_sum.astype(np.float32)


# ------------------------------------------------------------------ shot-level labelling


def apply_predictions(
    T_df: pd.DataFrame,
    probs_by_fid: dict[int, np.ndarray],
    *,
    p_conf: float = DEFAULT_P_CONF,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return a copy of `T_df` with candidate tracks labelled by `probs_by_fid`."""
    out = T_df.copy()
    for col in ("modelled", "map", "pmax", "set90", "label", "status", "why", "cand", "p", "p_res"):
        if col not in out.columns:
            out[col] = np.nan if col in ("pmax", "p", "p_res") else ""
    for cname in NAMES:
        col = f"p_{cname}"
        if col not in out.columns:
            out[col] = np.nan
    out["source"] = ""
    # Ensure string columns accept strings cleanly even if pandas inferred float/null on empty slices
    for col in ("map", "set90", "label", "status", "why", "cand", "source"):
        out[col] = out[col].astype(object)

    counts = {"decided": 0, "low_confidence": 0, "missing_features": 0}
    mask = candidate_mask(out)
    for idx in out.index[mask]:
        fid = int(out.at[idx, "family_id"])
        p_vec = probs_by_fid.get(fid)
        out.at[idx, "source"] = SOURCE
        if p_vec is None or not np.isfinite(p_vec).all() or float(p_vec.sum()) <= 0.0:
            out.at[idx, "modelled"] = True
            out.at[idx, "status"] = "uncertain"
            out.at[idx, "label"] = ""
            out.at[idx, "cand"] = ""
            out.at[idx, "why"] = LOW_CONF_WHY
            out.at[idx, "p"] = 0.0
            out.at[idx, "p_res"] = 0.0
            out.at[idx, "pmax"] = 0.0
            out.at[idx, "map"] = ""
            out.at[idx, "set90"] = ""
            counts["missing_features"] += 1
            continue
        mp, p_best, s90 = credible_set(p_vec)
        out.at[idx, "modelled"] = True
        out.at[idx, "map"] = mp
        out.at[idx, "pmax"] = p_best
        out.at[idx, "set90"] = s90
        out.at[idx, "cand"] = mp
        out.at[idx, "p"] = p_best
        out.at[idx, "p_res"] = p_best
        for j, cname in enumerate(NAMES):
            out.at[idx, f"p_{cname}"] = float(p_vec[j])
        if p_best >= p_conf:
            out.at[idx, "status"] = "m/n"
            out.at[idx, "label"] = mp
            out.at[idx, "why"] = ""
            counts["decided"] += 1
        else:
            out.at[idx, "status"] = "uncertain"
            out.at[idx, "label"] = ""
            out.at[idx, "why"] = LOW_CONF_WHY
            counts["low_confidence"] += 1
    return out, counts


def score_shot(
    shot: int,
    raw_store: Path,
    out_store: Path,
    corpus_path: Path,
    ensemble: RingEnsemble,
    *,
    p_conf: float = DEFAULT_P_CONF,
    force: bool = False,
) -> dict:
    """Score one shot's TokEye tracks with `ensemble` and atomically write `out_store/<shot>.*`."""
    shot = int(shot)
    raw_store, out_store = Path(raw_store), Path(out_store)
    out_json = out_store / f"{shot}.json"
    raw_json = raw_store / f"{shot}.json"
    if (
        out_json.is_file()
        and not force
        and (not raw_json.is_file() or out_json.stat().st_mtime >= raw_json.stat().st_mtime)
    ):
        return {"shot": shot, "status": "cached"}
    if not raw_json.is_file():
        return {"shot": shot, "status": "no_raw_label"}

    info = json.loads(raw_json.read_text())
    raw_tracks = raw_store / f"{shot}.tracks.parquet"
    raw_frames = raw_store / f"{shot}.frames.parquet"
    T_df = pd.read_parquet(raw_tracks) if raw_tracks.is_file() else pd.DataFrame()
    fr_df = pd.read_parquet(raw_frames) if raw_frames.is_file() else pd.DataFrame()

    meta_extra = {
        "surrogate_mode": SURROGATE_MODE,
        "surrogate_source": SOURCE,
        "surrogate_p_conf": float(p_conf),
        "surrogate_folds": ensemble.folds,
        "surrogate_sha256": ensemble.sha256,
    }
    counts = {"decided": 0, "low_confidence": 0, "missing_features": 0}
    raw_status = str(info.get("status", ""))
    has_candidates = bool(len(T_df) and candidate_mask(T_df).any())

    if raw_status == "ok" and has_candidates:
        if not Path(corpus_path).is_file():
            new_info = {**info, **meta_extra, "status": f"read error: missing corpus {corpus_path}"}
            out_store.mkdir(parents=True, exist_ok=True)
            with atomic_path(out_store / f"{shot}.tracks.parquet") as tmp:
                T_df.to_parquet(tmp, index=False)
            with atomic_path(out_store / f"{shot}.frames.parquet") as tmp:
                fr_df.to_parquet(tmp, index=False)
            with atomic_path(out_json) as tmp:
                tmp.write_text(json.dumps(new_info, indent=1) + "\n")
            return {"shot": shot, "status": "missing_corpus"}
        seqs = extract_ring_sequences(shot, T_df, fr_df, Path(corpus_path))
        p_causal, _ = ensemble.predict_sequences(seqs)
        probs_by_fid = {int(sq["family_id"]): p_causal[i] for i, sq in enumerate(seqs)}
        T_out, counts = apply_predictions(T_df, probs_by_fid, p_conf=p_conf)
    else:
        T_out = T_df.copy()
        if "source" not in T_out.columns:
            T_out["source"] = ""

    new_info = {
        **info,
        **meta_extra,
        "surrogate_counts": counts,
    }
    out_store.mkdir(parents=True, exist_ok=True)
    with atomic_path(out_store / f"{shot}.tracks.parquet") as tmp:
        T_out.to_parquet(tmp, index=False)
    with atomic_path(out_store / f"{shot}.frames.parquet") as tmp:
        fr_df.to_parquet(tmp, index=False)
    # Write json last: its presence marks the shot complete
    with atomic_path(out_json) as tmp:
        tmp.write_text(json.dumps(new_info, indent=1) + "\n")
    return {"shot": shot, "status": raw_status, **counts}
