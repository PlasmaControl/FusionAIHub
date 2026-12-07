#!/usr/bin/env python3
"""Universal View-Family Tokenizer Test 4: Channel-Independent (C=1, TOTEM-style) vs. Multi-Channel (C=18).

Trains ONE C=1 RMS-FSQ FastTSCodec jointly on univariate channels of sxr_upper (18ch) + dalpha (3ch),
then evaluates ZERO-SHOT (zero architectural changes, zero stem retraining) on:
  - In-training: sxr_upper (18ch) and dalpha (3ch)
  - Held-out sensors: sxr_lower (18ch) and sxr_tangential (18ch)
And compares against C=18 multi-channel + 1x1 linear channel adapter (500 steps) on dalpha.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path("/home/nvidia/FusionAIHub")
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts" / "mast")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tokamak_foundation_model.ignite.fastts_codec import FastTSCodec
from tokamak_foundation_model.ignite.mast.v3 import fastts_data_v3
from tokamak_foundation_model.ignite.mast.v4 import codecs_v4, dynamics_v4, fpp_v4

import v4_eval_universal_tokenizer_transfer as ueval
import v4_fpp_train_sxr_codecs as sxr_train


def _extract_dalpha_rms_pool(
    shots: list[int],
    *,
    cache_v1_dir: Path,
    zarr_root: Path,
    seqs_per_shot: int = 6,
    max_shots: int = 80,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    rng = np.random.default_rng(seed)
    pool = list(shots)
    rng.shuffle(pool)
    seqs, masks, lvls = [], [], []
    used = 0
    for sh in pool:
        if used >= max_shots:
            break
        loaded = fastts_data_v3.load_fastts_shot(int(sh), "dalpha", cache_v1_root=cache_v1_dir, physical=True)
        if loaded is None:
            continue
        vals, sig_t0, sig_dt = loaded  # (3, T)
        if vals.ndim != 2 or vals.shape[0] != 3 or vals.shape[1] < 2500:
            continue
        n_f = min(80, vals.shape[1] // 250)
        if n_f < 10:
            continue
        phys, vmask = fastts_data_v3.extract_fastts_frames_5ms(
            vals, sig_t0, sig_dt, sig_t0, n_f, dt_frame=0.005, samples_per_frame=250
        )  # (F, 3, 250)
        ch_live = np.array([bool(vmask[:, c, :].any() and np.nanstd(phys[:, c, :]) > 1e-8) for c in range(3)], dtype=bool)
        if not ch_live.any():
            continue
        phys = np.nan_to_num(phys, nan=0.0, posinf=0.0, neginf=0.0)
        shape_f, lvl_f = fpp_v4.factorize_sxr_frames_rms(phys, vmask, ch_live)
        cand = [f0 for f0 in range(0, n_f - 5 + 1) if bool(np.isfinite(lvl_f[f0 : f0 + 5]).all())]
        if not cand:
            continue
        pick = rng.choice(cand, size=min(seqs_per_shot, len(cand)), replace=False)
        for f0 in pick:
            seqs.append(shape_f[f0 : f0 + 5].astype(np.float32))
            masks.append(ch_live.astype(np.float32))
            lvls.append(lvl_f[f0 : f0 + 5].astype(np.float64))
        used += 1
    print(f"[dalpha_rms] extracted {len(seqs)} seqs from {used} shots", flush=True)
    return torch.from_numpy(np.stack(seqs)), torch.from_numpy(np.stack(masks)), np.stack(lvls)


def _flatten_live_univariate(seqs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Convert (N, F, C, W) + (N, C) -> (M_live, 1, W) univariate RMS-normalized windows."""
    out = []
    n, f_len, ch, w_len = seqs.shape
    for i in range(n):
        live_c = torch.nonzero(masks[i] > 0.5, as_tuple=False).squeeze(-1)
        if live_c.numel() == 0:
            continue
        # (F, n_live, W) -> (F * n_live, 1, W)
        sub = seqs[i, :, live_c, :].reshape(-1, 1, w_len)
        out.append(sub)
    return torch.cat(out, dim=0)


@torch.no_grad()
def _eval_c1_on_multich(
    codec_c1: FastTSCodec,
    seqs: torch.Tensor,
    masks: torch.Tensor,
    lvls: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, Any]:
    codec_c1.eval()
    n, f_len, ch, w_len = seqs.shape
    # Flatten all (N, F, C, W) -> (N*F*C, 1, W) and decode channel-independently
    flat = seqs.reshape(n * f_len * ch, 1, w_len)
    recs = []
    codes_all = []
    for i in range(0, flat.shape[0], batch_size):
        xb = flat[i : i + batch_size].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = codec_c1(xb)
        recs.append(out["recon"].float().cpu())
        codes_all.append(out["codes"].cpu().numpy())
    rec_np = torch.cat(recs, dim=0).view(n, f_len, ch, w_len).numpy()
    true_np = seqs.numpy()
    m_np = masks.numpy() > 0.5

    sp_list, st_list, pp_list, pt_list = [], [], [], []
    for bi in range(n):
        live_c = m_np[bi]
        if not live_c.any():
            continue
        sp = rec_np[bi, :, live_c, :]
        st = true_np[bi, :, live_c, :]
        sp_list.append(sp)
        st_list.append(st)
        mu = lvls[bi, :, 0][None, :, None]
        rms = np.power(10.0, lvls[bi, :, 1])[None, :, None]
        pp_list.append(sp * rms + mu)
        pt_list.append(st * rms + mu)

    sp_all = np.concatenate([a.reshape(-1) for a in sp_list])
    st_all = np.concatenate([a.reshape(-1) for a in st_list])
    pp_all = np.concatenate([a.reshape(-1) for a in pp_list])
    pt_all = np.concatenate([a.reshape(-1) for a in pt_list])
    return {
        "phys_nrmse": ueval._nrmse(pp_all, pt_all),
        "level_corr": ueval._pearson(pp_all, pt_all),
        "waveform_corr": ueval._pearson(sp_all, st_all),
        "active_codes": ueval._count_active_codes(codes_all),
    }


class ChannelAdapter1x1Wrapper(nn.Module):
    """Wraps a frozen C=18 FastTSCodec with lightweight 1x1 Conv1d(C_in -> 18) & Conv1d(18 -> C_in)."""

    def __init__(self, base_c18: FastTSCodec, c_in: int) -> None:
        super().__init__()
        self.base = base_c18
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.enc_1x1 = nn.Conv1d(c_in, 18, kernel_size=1)
        self.dec_1x1 = nn.Conv1d(18, c_in, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.enc_1x1(x)
        out = self.base(h)
        return {"recon": self.dec_1x1(out["recon"]), "codes": out["codes"]}


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fpp_cache = Path("/models/intermediate/mast/v4_fpp_5ms/cache")
    v4_cache = Path("/models/intermediate/mast/v4_5ms/cache")
    v1_cache = Path("/models/intermediate/mast/cache_v1")
    zarr_root = Path("/models/level2")

    train_shots, val_shots, _ = dynamics_v4.resolve_v4_split(fpp_cache, write=False, log=None)

    print("=== Test 4: Channel-Independent (C=1, TOTEM-style) vs. C=18 + 1x1 Adapter ===", flush=True)
    sxr_up_nat = ueval._load_fastts("/models/intermediate/mast/v4_fpp_5ms/codecs/sxr_upper/codec_best.pt", device=device)

    up_tr_s, up_tr_m, _, _ = sxr_train.extract_sxr_rms_5f_pool(
        train_shots, modality="sxr_upper", v4_cache_dir=v4_cache, cache_v1_dir=v1_cache,
        zarr_root=zarr_root, level2_dir=zarr_root, seqs_per_shot=6, max_shots=80, max_seqs=480, workers=8, seed=401,
    )
    up_va_s, up_va_m, up_va_l, _ = sxr_train.extract_sxr_rms_5f_pool(
        val_shots, modality="sxr_upper", v4_cache_dir=v4_cache, cache_v1_dir=v1_cache,
        zarr_root=zarr_root, level2_dir=zarr_root, seqs_per_shot=6, max_shots=30, max_seqs=180, workers=8, seed=402,
    )
    lo_va_s, lo_va_m, lo_va_l, _ = sxr_train.extract_sxr_rms_5f_pool(
        val_shots, modality="sxr_lower", v4_cache_dir=v4_cache, cache_v1_dir=v1_cache,
        zarr_root=zarr_root, level2_dir=zarr_root, seqs_per_shot=6, max_shots=30, max_seqs=180, workers=8, seed=403,
    )
    tg_va_s, tg_va_m, tg_va_l = ueval._extract_sxr_tangential_rms_pool(
        val_shots, zarr_root=zarr_root, seqs_per_shot=6, max_shots=30, seed=404,
    )
    da_cache = Path("/models/intermediate/mast/cache/v1")
    da_tr_s, da_tr_m, _ = _extract_dalpha_rms_pool(
        train_shots, cache_v1_dir=da_cache, zarr_root=zarr_root, seqs_per_shot=6, max_shots=80, seed=405,
    )
    da_va_s, da_va_m, da_va_l = _extract_dalpha_rms_pool(
        val_shots, cache_v1_dir=da_cache, zarr_root=zarr_root, seqs_per_shot=6, max_shots=30, seed=406,
    )

    # 1. Train ONE C=1 Channel-Independent FastTSCodec jointly on univariate sxr_upper + dalpha
    cfg_c1 = dataclasses.replace(sxr_up_nat.cfg, channels=1)
    c1_model = FastTSCodec(cfg_c1).to(device)
    uni_up = _flatten_live_univariate(up_tr_s, up_tr_m)
    uni_da = _flatten_live_univariate(da_tr_s, da_tr_m)
    print(f"[C=1 pool] sxr_upper={uni_up.shape[0]} + dalpha={uni_da.shape[0]} univariate windows", flush=True)

    opt = torch.optim.AdamW(c1_model.parameters(), lr=5e-4, weight_decay=1e-4)
    steps_c1 = 2000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_c1, eta_min=5e-5)
    gen = torch.Generator(device="cpu").manual_seed(404)
    t_tr = time.monotonic()
    c1_model.train()
    for st in range(1, steps_c1 + 1):
        i_u = torch.randint(0, uni_up.shape[0], (256,), generator=gen)
        i_d = torch.randint(0, uni_da.shape[0], (256,), generator=gen)
        xb = torch.cat([uni_up[i_u], uni_da[i_d]], dim=0).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            rec = c1_model(xb)["recon"]
            loss = torch.mean((rec - xb) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(c1_model.parameters(), 1.0)
        opt.step()
        sched.step()
        if st % 500 == 0:
            print(f"  [C=1 Universal step {st}/{steps_c1}] mse={loss.item():.4f} elapsed={time.monotonic()-t_tr:.1f}s", flush=True)
    c1_model.eval()

    # 2. Train C=18 frozen sxr_upper + 1x1 linear channel adapter (500 steps) on 3ch dalpha
    wrap = ChannelAdapter1x1Wrapper(copy.deepcopy(sxr_up_nat), c_in=3).to(device)
    opt_w = torch.optim.AdamW([p for p in wrap.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    n_da = int(da_tr_s.shape[0])
    wrap.train()
    for _ in range(500):
        idx = torch.randint(0, n_da, (min(48, n_da),), generator=gen)
        xb = da_tr_s[idx].to(device)
        mb = da_tr_m[idx].to(device)
        b_sz, f_len, ch, w_len = xb.shape
        x_f = xb.reshape(b_sz * f_len, ch, w_len)
        m_f = mb.unsqueeze(1).expand(b_sz, f_len, ch).reshape(b_sz * f_len, ch, 1)
        opt_w.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            rec_f = wrap(x_f)["recon"]
            diff = (rec_f - x_f) * m_f
            loss = (diff * diff).sum() / m_f.sum().clamp_min(1.0) / float(w_len)
        loss.backward()
        opt_w.step()
    wrap.eval()

    # Evaluate all rows
    rows = []
    def _add(name: str, metrics: dict[str, Any]) -> None:
        rows.append({"name": name, **metrics})
        print(f"  {name:52s} | {json.dumps(metrics)}", flush=True)

    _add("4a. C=1 Universal -> sxr_upper (18ch, in-family)", _eval_c1_on_multich(c1_model, up_va_s, up_va_m, up_va_l, device=device))
    _add("4a. C=1 Universal -> dalpha (3ch, in-family)", _eval_c1_on_multich(c1_model, da_va_s, da_va_m, da_va_l, device=device))
    _add("4b. C=1 Universal -> sxr_lower (18ch, HELD-OUT ZS)", _eval_c1_on_multich(c1_model, lo_va_s, lo_va_m, lo_va_l, device=device))
    _add("4b. C=1 Universal -> sxr_tangential (18ch, HELD-OUT ZS)", _eval_c1_on_multich(c1_model, tg_va_s, tg_va_m, tg_va_l, device=device))
    _add("4c. C=18 frozen + 1x1 adapter -> dalpha (3ch, 500 st)", ueval._eval_fastts_rms(wrap, da_va_s, da_va_m, da_va_l, perm_mode="identity", device=device))

    out_p = Path("/models/intermediate/mast/v4_fpp_5ms/eval/universal_tokenizer_test4.json")
    out_p.write_text(json.dumps({"elapsed_s": round(time.monotonic() - t0, 1), "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Test 4 DONE in {time.monotonic()-t0:.1f}s] Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
