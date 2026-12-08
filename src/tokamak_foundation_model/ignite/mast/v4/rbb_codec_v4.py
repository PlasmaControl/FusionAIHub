"""Lightweight 5 ms monochrome ELM/filament camera FSQ codec for FAIR-MAST ``level1/rbb`` (16 tok/f).

Encodes variable-resolution ``uint8``/``uint16`` ``rbb`` frames binned onto the canonical 5 ms
FAIR-MAST v4 grid, resized to ``64x64`` grayscale with log1p dynamic-range compression in ``[0, 1]``,
into ``4x4 = 16`` discrete ``FSQ[8,5,5,5]`` tokens per frame (``codebook_size = 1000``,
``missing_code = 1000`` in cache -> vocab ``1001``).

Exposes ``self.quantizer.fsq`` and ``self.decode(z_q)`` so ``eval_dynamics.decode_flat`` /
``decode_flat_chunked`` work natively for BOTH discrete codes and continuous ``[0, 1]^4`` decoding.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset
from vector_quantize_pytorch import FSQ

from . import actuators_v4, timebase_v4

RBB_HEIGHT: int = 64
RBB_WIDTH: int = 64
RBB_LATENT_H: int = 4
RBB_LATENT_W: int = 4
RBB_N_TOK: int = RBB_LATENT_H * RBB_LATENT_W  # 16
RBB_FSQ_LEVELS: tuple[int, ...] = (8, 5, 5, 5)
RBB_CODEBOOK_SIZE: int = 1000
RBB_MISSING_CODE: int = 1000
RBB_LOG_GAIN: float = 255.0
RBB_LOG_NORM: float = math.log1p(RBB_LOG_GAIN)


# ---------------------------------------------------------------------------
# Fast 5 ms RBB Frame Extraction (Only Reads Selected 5 ms Bin Frames!)
# ---------------------------------------------------------------------------


def normalize_rbb_frame_to_01(raw_frame: np.ndarray, *, max_hint: float | None = None) -> np.ndarray:
    """Normalize a raw ``uint8`` or ``uint16`` monochrome ``rbb`` frame into log1p-compressed ``[0, 1]``."""
    arr = np.asarray(raw_frame)
    if arr.dtype == np.uint8:
        denom = 255.0
    elif np.issubdtype(arr.dtype, np.integer):
        peak = float(max_hint) if max_hint is not None else float(arr.max()) if arr.size else 255.0
        if peak <= 255.0:
            denom = 255.0
        elif peak <= 1023.0:
            denom = 1023.0
        elif peak <= 4095.0:
            denom = 4095.0
        else:
            denom = 65535.0
    else:
        peak = float(max_hint) if max_hint is not None else float(np.nanmax(arr)) if arr.size else 1.0
        denom = 1.0 if peak <= 1.0 else (255.0 if peak <= 255.0 else peak)
    x = np.clip(np.nan_to_num(arr.astype(np.float32), nan=0.0) / float(max(denom, 1e-6)), 0.0, 1.0)
    return (np.log1p(RBB_LOG_GAIN * x) / RBB_LOG_NORM).astype(np.float32)


def _resize_gray_batch(frames_nhw: np.ndarray, height: int = RBB_HEIGHT, width: int = RBB_WIDTH) -> np.ndarray:
    """Resize ``(N, H, W)`` float32 frames cleanly to ``(N, 1, height, width)`` in ``[0, 1]``."""
    t = torch.from_numpy(np.ascontiguousarray(frames_nhw, dtype=np.float32)).unsqueeze(1)
    _, _, h_in, w_in = t.shape
    if h_in == height and w_in == width:
        return t.numpy()
    if h_in >= height and w_in >= width:
        out = F.interpolate(t, size=(int(height), int(width)), mode="area")
    else:
        out = F.interpolate(t, size=(int(height), int(width)), mode="bilinear", align_corners=False)
    return out.clamp(0.0, 1.0).numpy()


def load_rbb_frames_5ms(
    shot_id: int | str,
    window_t0: float,
    n_live: int,
    *,
    level1_dir: Path | str = timebase_v4.LEVEL1_DEFAULT,
    level1_act_dir: Path | str | None = None,
    height: int = RBB_HEIGHT,
    width: int = RBB_WIDTH,
    dt_frame: float = timebase_v4.DT_FRAME_S,
    max_tol_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load 5 ms nearest-bin-center monochrome ``rbb`` frames ``(F, 1, H, W)`` in ``[0, 1]`` + ``valid (F,)``.

    Reads ONLY the selected nearest frame indices from Zarr (avoiding decoding 10,000+ raw 50 kHz
    frames when only ~100 frames fall on the 5 ms grid). Returns ``None`` if ``rbb`` is absent.
    """
    shot = int(shot_id)
    n_l = int(n_live)
    if n_l <= 0:
        return None

    roots = [Path(level1_dir)]
    if level1_act_dir is not None and Path(level1_act_dir) != roots[0]:
        roots.append(Path(level1_act_dir))

    grp = None
    for root in roots:
        grp = actuators_v4._open_zarr_group_safe(root / f"{shot}.zarr" / "rbb")
        if grp is not None and "data" in grp and "time" in grp:
            break
        grp = None
    if grp is None:
        return None

    t_arr = actuators_v4._read_array_f64(grp, "time")
    data_arr = grp["data"]
    if t_arr is None or t_arr.ndim != 1 or t_arr.size == 0 or data_arr.ndim != 3:
        return None
    n_raw = int(min(t_arr.size, data_arr.shape[0]))
    if n_raw == 0:
        return None
    t_raw = t_arr[:n_raw]
    fin_t = np.isfinite(t_raw)
    if not bool(fin_t.any()):
        return None
    if not bool(fin_t.all()):
        valid_raw_idx = np.flatnonzero(fin_t)
        t_clean = t_raw[valid_raw_idx]
    else:
        valid_raw_idx = None
        t_clean = t_raw

    # Ensure monotonic sorted timestamps for O(log N) searchsorted
    order: np.ndarray | None = None
    if t_clean.size > 1 and bool(np.any(np.diff(t_clean) < 0.0)):
        order = np.argsort(t_clean)
        t_clean = t_clean[order]

    centers = float(window_t0) + (np.arange(n_l, dtype=np.float64) + 0.5) * float(dt_frame)
    tol = float(dt_frame) if max_tol_s is None else float(max_tol_s)

    pos = np.searchsorted(t_clean, centers)
    idx_hi = np.clip(pos, 0, t_clean.size - 1)
    idx_lo = np.clip(pos - 1, 0, t_clean.size - 1)
    d_hi = np.abs(t_clean[idx_hi] - centers)
    d_lo = np.abs(t_clean[idx_lo] - centers)
    pick_sorted = np.where(d_lo <= d_hi, idx_lo, idx_hi)
    dist = np.minimum(d_lo, d_hi)
    valid = dist <= tol
    if not bool(valid.any()):
        return np.zeros((n_l, 1, int(height), int(width)), dtype=np.float32), valid

    sel_sorted = pick_sorted[valid]
    if order is not None:
        sel_raw = order[sel_sorted]
    else:
        sel_raw = sel_sorted
    if valid_raw_idx is not None:
        sel_raw = valid_raw_idx[sel_raw]

    # Deduplicate raw indices before Zarr read so repeated nearest frames are read only once
    uniq_raw, inv = np.unique(sel_raw, return_inverse=True)
    raw_slices: list[np.ndarray] = []
    for ri in uniq_raw:
        raw_slices.append(np.asarray(data_arr[int(ri)]))
    raw_stack = np.stack(raw_slices, axis=0)  # (U, H_raw, W_raw)

    # Consistent per-shot bit-depth ceiling across uint16 frames
    max_hint = float(raw_stack.max()) if raw_stack.size else 255.0
    norm_u = np.stack(
        [normalize_rbb_frame_to_01(raw_stack[i], max_hint=max_hint) for i in range(raw_stack.shape[0])],
        axis=0,
    )
    resized_u = _resize_gray_batch(norm_u, height=height, width=width)  # (U, 1, H, W)

    out = np.zeros((n_l, 1, int(height), int(width)), dtype=np.float32)
    out[valid] = resized_u[inv]
    return out, valid


# ---------------------------------------------------------------------------
# Lightweight 5 ms Grayscale FSQ Codec Architecture (64x64 -> 4x4 = 16 tok/f)
# ---------------------------------------------------------------------------


@dataclass
class RBBCodecConfig:
    height: int = RBB_HEIGHT
    width: int = RBB_WIDTH
    latent_h: int = RBB_LATENT_H
    latent_w: int = RBB_LATENT_W
    base_ch: int = 32
    d_model: int = 256
    enc_depth: int = 4
    dec_depth: int = 4
    heads: int = 8
    fsq_levels: tuple[int, ...] = RBB_FSQ_LEVELS
    dropout: float = 0.0

    @property
    def n_tok(self) -> int:
        return int(self.latent_h * self.latent_w)

    @property
    def codebook_size(self) -> int:
        return int(math.prod(self.fsq_levels))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["fsq_levels"] = list(self.fsq_levels)
        return d

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> RBBCodecConfig:
        kw = dict(doc)
        if "fsq_levels" in kw:
            kw["fsq_levels"] = tuple(int(x) for x in kw["fsq_levels"])
        return cls(**kw)


class _ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        g1 = math.gcd(8, in_ch) or 1
        g2 = math.gcd(8, out_ch) or 1
        self.norm1 = nn.GroupNorm(g1, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class _RBBFSQQuantizer(nn.Module):
    """Wrapper exposing ``.fsq`` matching ``eval_dynamics.decode_flat`` contract."""

    def __init__(self, levels: Sequence[int] = RBB_FSQ_LEVELS) -> None:
        super().__init__()
        self.fsq = FSQ(levels=[int(x) for x in levels])

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor]:
        return self.fsq(z)


class RBB5msCodec(nn.Module):
    """Lightweight 5 ms monochrome ELM/filament camera codec (``64x64 -> 16 tok/f``, ``FSQ[8,5,5,5]``)."""

    def __init__(self, cfg: RBBCodecConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or RBBCodecConfig()
        c0 = int(self.cfg.base_ch)
        dm = int(self.cfg.d_model)
        n_tok = int(self.cfg.n_tok)
        fsq_dim = len(self.cfg.fsq_levels)

        # Encoder: 64 -> 32 -> 16 -> 8 -> 4 (final GroupNorm keeps conv output at unit scale!)
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1, c0, kernel_size=3, padding=1),
            _ResBlock2D(c0, c0),
            nn.Conv2d(c0, c0 * 2, kernel_size=4, stride=2, padding=1),       # 32x32
            _ResBlock2D(c0 * 2, c0 * 2),
            nn.Conv2d(c0 * 2, c0 * 4, kernel_size=4, stride=2, padding=1),   # 16x16
            _ResBlock2D(c0 * 4, c0 * 4),
            nn.Conv2d(c0 * 4, dm, kernel_size=4, stride=2, padding=1),       # 8x8
            _ResBlock2D(dm, dm),
            nn.Conv2d(dm, dm, kernel_size=4, stride=2, padding=1),           # 4x4
            _ResBlock2D(dm, dm),
            nn.GroupNorm(math.gcd(8, dm) or 1, dm),
            nn.SiLU(),
        )
        self.enc_pos = nn.Parameter(torch.randn(1, n_tok, dm) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dm,
            nhead=int(self.cfg.heads),
            dim_feedforward=dm * 4,
            dropout=float(self.cfg.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc_tf = nn.TransformerEncoder(
            enc_layer,
            num_layers=int(self.cfg.enc_depth),
            norm=nn.LayerNorm(dm),
            enable_nested_tensor=False,
        )
        # Pre-FSQ LayerNorm + scaled projection keeps z_pre inside tanh's non-saturated [-2, +2] zone
        self.pre_fsq_norm = nn.LayerNorm(dm)
        self.to_fsq = nn.Linear(dm, fsq_dim)
        nn.init.normal_(self.to_fsq.weight, mean=0.0, std=1.0 / math.sqrt(max(dm, 1)))
        nn.init.zeros_(self.to_fsq.bias)
        self.quantizer = _RBBFSQQuantizer(self.cfg.fsq_levels)

        # Decoder: 4 -> 8 -> 16 -> 32 -> 64 (bilinear upsample + ResBlock avoids checkerboard artifacts)
        self.from_fsq = nn.Linear(fsq_dim, dm)
        self.dec_pos = nn.Parameter(torch.randn(1, n_tok, dm) * 0.02)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=dm,
            nhead=int(self.cfg.heads),
            dim_feedforward=dm * 4,
            dropout=float(self.cfg.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.dec_tf = nn.TransformerEncoder(
            dec_layer,
            num_layers=int(self.cfg.dec_depth),
            norm=nn.LayerNorm(dm),
            enable_nested_tensor=False,
        )
        self.dec_conv = nn.Sequential(
            _ResBlock2D(dm, dm),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 8x8
            _ResBlock2D(dm, dm),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 16x16
            _ResBlock2D(dm, c0 * 4),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 32x32
            _ResBlock2D(c0 * 4, c0 * 2),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 64x64
            _ResBlock2D(c0 * 2, c0),
            nn.GroupNorm(math.gcd(8, c0) or 1, c0),
            nn.SiLU(),
            nn.Conv2d(c0, 1, kernel_size=3, padding=1),
        )

    @property
    def codebook_size(self) -> int:
        return int(self.cfg.codebook_size)

    def encode_pre_quant(self, x: Tensor) -> Tensor:
        """Encode ``(B, 1, 64, 64)`` -> ``(B, 16, 4)`` pre-quantization FSQ latents."""
        h = self.enc_conv(x)
        if h.shape[-2:] != (self.cfg.latent_h, self.cfg.latent_w):
            h = F.adaptive_avg_pool2d(h, (self.cfg.latent_h, self.cfg.latent_w))
        toks = h.flatten(2).transpose(1, 2) + self.enc_pos
        toks = self.enc_tf(toks)
        return self.to_fsq(self.pre_fsq_norm(toks))

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Encode ``(B, 1, 64, 64)`` -> ``(z_q (B, 16, 4), codes (B, 16))``."""
        return self.quantizer(self.encode_pre_quant(x))

    @torch.no_grad()
    def encode_codes(self, x: Tensor) -> Tensor:
        _, codes = self.encode(x)
        return codes.long()

    def decode(self, z_q: Tensor) -> Tensor:
        """Decode quantized/continuous FSQ latents ``(B, 16, 4)`` -> ``(B, 1, 64, 64)`` in ``[0, 1]``."""
        b = int(z_q.shape[0])
        h = self.from_fsq(z_q) + self.dec_pos
        h = self.dec_tf(h)
        grid = h.transpose(1, 2).reshape(b, self.cfg.d_model, self.cfg.latent_h, self.cfg.latent_w)
        out = torch.sigmoid(self.dec_conv(grid))
        if out.shape[-2:] != (self.cfg.height, self.cfg.width):
            out = F.interpolate(out, size=(self.cfg.height, self.cfg.width), mode="bilinear", align_corners=False)
        return out

    @torch.no_grad()
    def decode_codes(self, codes: Tensor) -> Tensor:
        z_q = self.quantizer.fsq.indices_to_codes(codes.long())
        return self.decode(z_q)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        z_q, codes = self.encode(x)
        recon = self.decode(z_q)
        return recon, codes


# ---------------------------------------------------------------------------
# Losses, Metrics, Training Loop & Checkpoint Persistence
# ---------------------------------------------------------------------------


def _ssim_2d(x: Tensor, y: Tensor, win: int = 7) -> Tensor:
    """Differentiable 2D SSIM over ``(B, 1, H, W)`` frames in ``[0, 1]``."""
    pad = win // 2
    mu_x = F.avg_pool2d(x, win, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, win, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(x * x, win, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, win, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, win, stride=1, padding=pad) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x.clamp_min(0.0) + sigma_y.clamp_min(0.0) + c2)
    return (num / den.clamp_min(1e-8)).mean()


def _edge_grad_l1(pred: Tensor, target: Tensor) -> Tensor:
    """Finite-difference spatial gradient L1 loss to preserve sharp ELM filaments."""
    dx_p = pred[..., :, 1:] - pred[..., :, :-1]
    dx_t = target[..., :, 1:] - target[..., :, :-1]
    dy_p = pred[..., 1:, :] - pred[..., :-1, :]
    dy_t = target[..., 1:, :] - target[..., :-1, :]
    return 0.5 * (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t))


def save_rbb_codec(
    path: Path | str,
    model: RBB5msCodec,
    *,
    step: int = 0,
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "codec_type": "rbb_5ms_fsq",
        "cfg": model.cfg.to_dict(),
        "step": int(step),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metrics": dict(metrics or {}),
    }
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    try:
        torch.save(doc, tmp)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    return p


def load_rbb_codec(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> tuple[RBB5msCodec, RBBCodecConfig]:
    doc = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = RBBCodecConfig.from_dict(doc["cfg"])
    model = RBB5msCodec(cfg)
    model.load_state_dict(doc["model"], strict=True)
    model = model.to(torch.device(device)).eval()
    return model, cfg


@torch.no_grad()
def evaluate_rbb_codec(
    model: RBB5msCodec,
    val_frames: Tensor,
    *,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    mse_sum = 0.0
    l1_sum = 0.0
    ssim_sum = 0.0
    edge_p_sum = 0.0
    edge_t_sum = 0.0
    z_std_sum = 0.0
    n_tot = 0
    counts = np.zeros(model.codebook_size, dtype=np.int64)

    for s in range(0, int(val_frames.shape[0]), int(batch_size)):
        xb = val_frames[s : s + batch_size].to(device=device, dtype=torch.float32)
        z_pre = model.encode_pre_quant(xb)
        z_q, codes = model.quantizer(z_pre)
        rec = model.decode(z_q)
        b = int(xb.shape[0])
        mse_sum += float(F.mse_loss(rec, xb, reduction="mean").item()) * b
        l1_sum += float(F.l1_loss(rec, xb, reduction="mean").item()) * b
        ssim_sum += float(_ssim_2d(rec, xb).item()) * b
        dx_p = (rec[..., :, 1:] - rec[..., :, :-1]).abs().mean().item()
        dx_t = (xb[..., :, 1:] - xb[..., :, :-1]).abs().mean().item()
        edge_p_sum += float(dx_p) * b
        edge_t_sum += float(dx_t) * b
        z_std_sum += float(z_pre.std().item()) * b
        n_tot += b
        c_np = codes.detach().cpu().numpy().reshape(-1)
        np.add.at(counts, c_np[(c_np >= 0) & (c_np < model.codebook_size)], 1)

    denom = max(n_tot, 1)
    mse = mse_sum / denom
    psnr = float(10.0 * math.log10(1.0 / max(mse, 1e-10)))
    probs = counts / max(int(counts.sum()), 1)
    nz = probs[probs > 0]
    eff_codes = float(math.exp(-float(np.sum(nz * np.log(nz))))) if nz.size else 0.0
    if was_training:
        model.train()
    return {
        "val_mse": float(mse),
        "val_l1": float(l1_sum / denom),
        "val_psnr": psnr,
        "val_ssim": float(ssim_sum / denom),
        "edge_sharpness_ratio": float(edge_p_sum / max(edge_t_sum, 1e-8)),
        "z_pre_std": float(z_std_sum / denom),
        "n_distinct_codes": int((counts > 0).sum()),
        "effective_codes": eff_codes,
        "frac_codes_used": float((counts > 0).mean()),
    }


def train_rbb_codec_5ms(
    cfg: RBBCodecConfig,
    train_frames: Tensor,
    val_frames: Tensor,
    *,
    out_dir: Path | str,
    steps: int = 8000,
    batch_size: int = 64,
    eval_every: int = 1000,
    lr: float = 3e-4,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Train ``RBB5msCodec`` with L1 + MSE + 2D SSIM + filament edge-gradient + pre-FSQ bound loss."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    model = RBB5msCodec(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    total_steps = max(1, int(steps))
    warmup_steps = min(300, max(1, total_steps // 10)) if total_steps >= 20 else 0

    def _lr_mult(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(max(prog, 0.0), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

    ds = TensorDataset(train_frames)
    loader = DataLoader(ds, batch_size=min(int(batch_size), len(ds)), shuffle=True, drop_last=False)
    it = iter(loader)

    best_score = -1e9
    best_metrics: dict[str, Any] = {}
    best_path = od / "codec_best.pt"
    t0 = time.time()

    model.train()
    for step in range(1, total_steps + 1):
        try:
            (xb,) = next(it)
        except StopIteration:
            it = iter(loader)
            (xb,) = next(it)
        xb = xb.to(device=dev, dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        z_pre = model.encode_pre_quant(xb)
        z_q, _ = model.quantizer(z_pre)
        rec = model.decode(z_q)
        loss_l1 = F.l1_loss(rec, xb)
        loss_mse = F.mse_loss(rec, xb)
        loss_ssim = 1.0 - _ssim_2d(rec, xb)
        loss_edge = _edge_grad_l1(rec, xb)
        # Keep pre-FSQ latents out of tanh saturation (|z| <= 2.2 reaches all 8/5 FSQ bins cleanly!)
        loss_z_bound = F.relu(z_pre.abs() - 2.2).pow(2).mean()
        loss = loss_l1 + 0.5 * loss_mse + 0.5 * loss_ssim + 0.5 * loss_edge + 0.05 * loss_z_bound
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % max(1, int(eval_every)) == 0 or step == total_steps:
            vm = evaluate_rbb_codec(model, val_frames, device=dev, batch_size=batch_size)
            # Composite quality: PSNR + 20*SSIM (balances fidelity & structure)
            score = float(vm["val_psnr"] + 20.0 * vm["val_ssim"])
            print(
                f"[rbb_5ms step {step:5d}/{total_steps}] loss={float(loss.item()):.4f} "
                f"psnr={vm['val_psnr']:.2f}dB ssim={vm['val_ssim']:.4f} "
                f"edge={vm['edge_sharpness_ratio']:.3f} z_std={vm['z_pre_std']:.2f} "
                f"codes={vm['n_distinct_codes']}/{model.codebook_size} "
                f"eff={vm['effective_codes']:.0f} ({time.time() - t0:.1f}s)",
                flush=True,
            )
            if score > best_score or not best_path.is_file():
                best_score = score
                best_metrics = dict(vm, best_step=int(step), train_loss=float(loss.item()))
                save_rbb_codec(best_path, model, step=step, metrics=best_metrics)

    save_rbb_codec(od / "codec_latest.pt", model, step=int(steps), metrics=best_metrics)
    summary: dict[str, Any] = {
        "codec_type": "rbb_5ms_fsq",
        "cfg": cfg.to_dict(),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "steps": int(steps),
        **best_metrics,
    }
    (od / "gate.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
