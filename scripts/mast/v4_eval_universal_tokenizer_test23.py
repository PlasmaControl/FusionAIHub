#!/usr/bin/env python3
"""Universal View-Family Tokenizer Test 2 (1 Shared SXR Codec) & Test 3 (N=100 Low-Data ROI).

Runs on 1 GPU in ~8-10 min using large batch sizes on 280 GiB B200.
Strictly evaluates on held-out MAST validation shots (zero test-set leakage).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts" / "mast")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tokamak_foundation_model.ignite.fastts_codec import FastTSCodec
from tokamak_foundation_model.ignite.codec import SpectroCodec
from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4, rbb_codec_v4

import v4_eval_universal_tokenizer_transfer as ueval
import v4_fpp_train_sxr_codecs as sxr_train


def _eval_fastts_loss(model: FastTSCodec, seqs: torch.Tensor, masks: torch.Tensor, device: torch.device, batch_size: int = 32) -> float:
    model.eval()
    tot_num, tot_den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, min(int(seqs.shape[0]), 256), batch_size):
            xb = seqs[i : i + batch_size].to(device)
            mb = masks[i : i + batch_size].to(device)
            b_sz, f_len, ch, w_len = xb.shape
            x_f = xb.reshape(b_sz * f_len, ch, w_len)
            m_f = mb.unsqueeze(1).expand(b_sz, f_len, ch).reshape(b_sz * f_len, ch, 1)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                rec_f = model(x_f)["recon"]
                diff = (rec_f - x_f) * m_f
            tot_num += float((diff * diff).sum().item())
            tot_den += float(m_f.sum().clamp_min(1.0).item() * w_len)
    return tot_num / max(tot_den, 1e-8)


def _eval_spectro_loss(model: SpectroCodec, xs: torch.Tensor, ms: torch.Tensor, device: torch.device, batch_size: int = 32) -> float:
    model.eval()
    tot_num, tot_den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, min(int(xs.shape[0]), 256), batch_size):
            xb = xs[i : i + batch_size].to(device)
            mb = ms[i : i + batch_size].to(device).unsqueeze(-1).unsqueeze(-1)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                rec = model(xb)["recon"]
                diff = (rec - xb) * mb
            tot_num += float((diff * diff).sum().item())
            tot_den += float(mb.sum().clamp_min(1.0).item() * xb.shape[2] * xb.shape[3])
    return tot_num / max(tot_den, 1e-8)


def _eval_rbb_loss(model: rbb_codec_v4.RBB5msCodec, imgs: torch.Tensor, device: torch.device, batch_size: int = 64) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, min(int(imgs.shape[0]), 256), batch_size):
            xb = imgs[i : i + batch_size].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                rec, _ = model(xb)
                loss = F.l1_loss(rec, xb) + 0.5 * F.mse_loss(rec, xb)
            tot += float(loss.item()) * int(xb.shape[0])
            n += int(xb.shape[0])
    return tot / max(n, 1)


def run_test2_universal_sxr(
    train_shots: list[int],
    val_shots: list[int],
    *,
    device: torch.device,
    univ_steps: int = 2000,
) -> dict[str, Any]:
    print("\n================ TEST 2: FastTS-Universal-RMS (sxr_upper + sxr_lower -> held-out sxr_tangential) ================", flush=True)
    v4_cache = Path("/models/intermediate/mast/v4_5ms/cache")
    v1_cache = Path("/models/intermediate/mast/cache_v1")
    zarr_root = Path("/models/level2")

    sxr_up_nat = ueval._load_fastts("/models/intermediate/mast/v4_fpp_5ms/codecs/sxr_upper/codec_best.pt", device=device)
    sxr_lo_nat = ueval._load_fastts("/models/intermediate/mast/v4_fpp_5ms/codecs/sxr_lower/codec_best.pt", device=device)

    up_tr_s, up_tr_m, _, _ = sxr_train.extract_sxr_rms_5f_pool(
        train_shots, modality="sxr_upper", v4_cache_dir=v4_cache, cache_v1_dir=v1_cache,
        zarr_root=zarr_root, level2_dir=zarr_root, seqs_per_shot=6, max_shots=100, max_seqs=600, workers=8, seed=101,
    )
    lo_tr_s, lo_tr_m, _, _ = sxr_train.extract_sxr_rms_5f_pool(
        train_shots, modality="sxr_lower", v4_cache_dir=v4_cache, cache_v1_dir=v1_cache,
        zarr_root=zarr_root, level2_dir=zarr_root, seqs_per_shot=6, max_shots=100, max_seqs=600, workers=8, seed=102,
    )
    up_va_s, up_va_m, up_va_l, _ = sxr_train.extract_sxr_rms_5f_pool(
        val_shots, modality="sxr_upper", v4_cache_dir=v4_cache, cache_v1_dir=v1_cache,
        zarr_root=zarr_root, level2_dir=zarr_root, seqs_per_shot=6, max_shots=35, max_seqs=210, workers=8, seed=201,
    )
    lo_va_s, lo_va_m, lo_va_l, _ = sxr_train.extract_sxr_rms_5f_pool(
        val_shots, modality="sxr_lower", v4_cache_dir=v4_cache, cache_v1_dir=v1_cache,
        zarr_root=zarr_root, level2_dir=zarr_root, seqs_per_shot=6, max_shots=35, max_seqs=210, workers=8, seed=202,
    )
    tg_tr_s, tg_tr_m, _ = ueval._extract_sxr_tangential_rms_pool(train_shots, zarr_root=zarr_root, seqs_per_shot=6, max_shots=60, seed=103)
    tg_va_s, tg_va_m, tg_va_l = ueval._extract_sxr_tangential_rms_pool(val_shots, zarr_root=zarr_root, seqs_per_shot=6, max_shots=30, seed=203)

    # Train 1 shared FastTS-Universal-RMS from scratch jointly on sxr_upper + sxr_lower
    joint_s = torch.cat([up_tr_s, lo_tr_s], dim=0)
    joint_m = torch.cat([up_tr_m, lo_tr_m], dim=0)
    univ = FastTSCodec(sxr_up_nat.cfg).to(device)
    opt = torch.optim.AdamW(univ.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=univ_steps, eta_min=5e-5)

    t0 = time.monotonic()
    univ.train()
    n_j = int(joint_s.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(77)
    bs = 64  # 64 * 5 = 320 frames/step on 280 GiB B200
    for step in range(1, univ_steps + 1):
        idx = torch.randint(0, n_j, (min(bs, n_j),), generator=gen)
        xb = joint_s[idx].to(device)
        mb = joint_m[idx].to(device)
        b_sz, f_len, ch, w_len = xb.shape
        x_f = xb.reshape(b_sz * f_len, ch, w_len)
        m_f = mb.unsqueeze(1).expand(b_sz, f_len, ch).reshape(b_sz * f_len, ch, 1)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            rec_f = univ(x_f)["recon"]
            diff = (rec_f - x_f) * m_f
            loss = (diff * diff).sum() / m_f.sum().clamp_min(1.0) / float(w_len)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(univ.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"  [FastTS-Universal-RMS step {step}/{univ_steps}] loss={loss.item():.4f} elapsed={time.monotonic()-t0:.1f}s", flush=True)
    univ.eval()

    rows = []
    def _add(name: str, metrics: dict[str, Any]) -> None:
        rows.append({"name": name, **metrics})
        print(f"  {name:48s} | {json.dumps(metrics)}", flush=True)

    _add("2a. Native sxr_upper specialist (on upper val)", ueval._eval_fastts_rms(sxr_up_nat, up_va_s, up_va_m, up_va_l, perm_mode="identity", device=device))
    _add("2a. FastTS-Universal-RMS (on upper val)", ueval._eval_fastts_rms(univ, up_va_s, up_va_m, up_va_l, perm_mode="identity", device=device))
    _add("2a. Native sxr_lower specialist (on lower val)", ueval._eval_fastts_rms(sxr_lo_nat, lo_va_s, lo_va_m, lo_va_l, perm_mode="identity", device=device))
    _add("2a. FastTS-Universal-RMS (on lower val)", ueval._eval_fastts_rms(univ, lo_va_s, lo_va_m, lo_va_l, perm_mode="identity", device=device))

    # Held-out sxr_tangential comparison: Universal vs Single-Sensor sxr_upper
    _add("2b. Single sxr_upper -> sxr_tangential (ZS)", ueval._eval_fastts_rms(sxr_up_nat, tg_va_s, tg_va_m, tg_va_l, perm_mode="identity", device=device))
    _add("2b. FastTS-Universal -> sxr_tangential (ZS)", ueval._eval_fastts_rms(univ, tg_va_s, tg_va_m, tg_va_l, perm_mode="identity", device=device))
    ft_univ_s = ueval._finetune_fastts_rms(univ, tg_tr_s, tg_tr_m, perm_mode="identity", mode="stem_only", steps=500, device=device)
    _add("2b. FastTS-Universal -> sxr_tangential (stem500)", ueval._eval_fastts_rms(ft_univ_s, tg_va_s, tg_va_m, tg_va_l, perm_mode="identity", device=device))
    ft_univ_f = ueval._finetune_fastts_rms(univ, tg_tr_s, tg_tr_m, perm_mode="identity", mode="full", steps=500, device=device)
    _add("2b. FastTS-Universal -> sxr_tangential (full500)", ueval._eval_fastts_rms(ft_univ_f, tg_va_s, tg_va_m, tg_va_l, perm_mode="identity", device=device))

    return {"univ_steps": univ_steps, "train_s": round(time.monotonic() - t0, 1), "rows": rows}


def run_test3_n100_roi(
    train_shots: list[int],
    val_shots: list[int],
    *,
    device: torch.device,
) -> dict[str, Any]:
    print("\n================ TEST 3: Low-Data N = 100 Shots Pretrained vs. From-Scratch (Day-1 ROI) ================", flush=True)
    v4_cache = Path("/models/intermediate/mast/v4_5ms/cache")
    v1_cache = Path("/models/intermediate/mast/cache_v1")
    zarr_root = Path("/models/level2")

    rng = np.random.default_rng(0)
    n100_shots = [int(s) for s in rng.choice(train_shots, size=min(100, len(train_shots)), replace=False)]
    milestones = (200, 500, 1500)
    rows = []

    def _rec(target: str, arm: str, step: int, metrics: dict[str, Any]) -> None:
        r = {"target": target, "arm": arm, "step": step, **metrics}
        rows.append(r)
        print(f"  {target:18s} | {arm:16s} | st={step:4d} | {json.dumps(metrics)}", flush=True)

    # --- Target A: sxr_lower (N=100 shots) ---
    print("\n--- Target A: sxr_lower (N = 100 train shots) ---", flush=True)
    sxr_up_pre = ueval._load_fastts("/models/intermediate/mast/v4_fpp_5ms/codecs/sxr_upper/codec_best.pt", device=device)
    lo_tr_s, lo_tr_m, _, _ = sxr_train.extract_sxr_rms_5f_pool(
        n100_shots, modality="sxr_lower", v4_cache_dir=v4_cache, cache_v1_dir=v1_cache,
        zarr_root=zarr_root, level2_dir=zarr_root, seqs_per_shot=8, max_shots=100, max_seqs=800, workers=8, seed=301,
    )
    lo_va_s, lo_va_m, lo_va_l, _ = sxr_train.extract_sxr_rms_5f_pool(
        val_shots, modality="sxr_lower", v4_cache_dir=v4_cache, cache_v1_dir=v1_cache,
        zarr_root=zarr_root, level2_dir=zarr_root, seqs_per_shot=6, max_shots=35, max_seqs=210, workers=8, seed=302,
    )
    for arm_name, init_model in (("pretrained_upper", copy.deepcopy(sxr_up_pre)), ("from_scratch", FastTSCodec(sxr_up_pre.cfg))):
        m = init_model.to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(42)
        n_tr = int(lo_tr_s.shape[0])
        for st in range(1, max(milestones) + 1):
            m.train()
            idx = torch.randint(0, n_tr, (min(48, n_tr),), generator=gen)
            xb, mb = lo_tr_s[idx].to(device), lo_tr_m[idx].to(device)
            b_sz, f_len, ch, w_len = xb.shape
            x_f = xb.reshape(b_sz * f_len, ch, w_len)
            m_f = mb.unsqueeze(1).expand(b_sz, f_len, ch).reshape(b_sz * f_len, ch, 1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                rec_f = m(x_f)["recon"]
                diff = (rec_f - x_f) * m_f
                loss = (diff * diff).sum() / m_f.sum().clamp_min(1.0) / float(w_len)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if st in milestones:
                ev = ueval._eval_fastts_rms(m, lo_va_s, lo_va_m, lo_va_l, perm_mode="identity", device=device)
                tr_l = _eval_fastts_loss(m, lo_tr_s, lo_tr_m, device)
                va_l = _eval_fastts_loss(m, lo_va_s, lo_va_m, device)
                ev["train_mse"] = round(tr_l, 4)
                ev["val_mse"] = round(va_l, 4)
                ev["overfit_gap"] = round(va_l - tr_l, 4)
                _rec("3A. sxr_lower", arm_name, st, ev)

    # --- Target B: mirnov_cc (N=100 shots) ---
    print("\n--- Target B: mirnov_cc (N = 100 train shots) ---", flush=True)
    m_omv_pre = ueval._load_spectro("/models/intermediate/mast/v3_5ms/codecs/mirnov_omv/codec_best.pt", device=device)
    m_cc_nat = ueval._load_spectro("/models/intermediate/mast/v3_5ms/codecs/mirnov_cc/codec_best.pt", device=device)
    cc_tr_x, cc_tr_m = ueval._extract_mirnov_pool(n100_shots, "mirnov_cc", codec_cfg=m_cc_nat.cfg, max_shots=100, frames_per_shot=12, seed=311)
    cc_va_x, cc_va_m = ueval._extract_mirnov_pool(val_shots, "mirnov_cc", codec_cfg=m_cc_nat.cfg, max_shots=25, frames_per_shot=12, seed=312)
    for arm_name, init_model in (("pretrained_omv", copy.deepcopy(m_omv_pre)), ("from_scratch", SpectroCodec(m_cc_nat.cfg))):
        m = init_model.to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(42)
        n_tr = int(cc_tr_x.shape[0])
        for st in range(1, max(milestones) + 1):
            m.train()
            idx = torch.randint(0, n_tr, (min(48, n_tr),), generator=gen)
            xb = cc_tr_x[idx].to(device)
            mb = cc_tr_m[idx].to(device).unsqueeze(-1).unsqueeze(-1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                rec = m(xb)["recon"]
                diff = (rec - xb) * mb
                loss = (diff * diff).sum() / (mb.sum().clamp_min(1.0) * xb.shape[2] * xb.shape[3])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if st in milestones:
                ev = ueval._eval_spectro(m, cc_va_x, cc_va_m, device=device)
                tr_l = _eval_spectro_loss(m, cc_tr_x, cc_tr_m, device)
                va_l = _eval_spectro_loss(m, cc_va_x, cc_va_m, device)
                ev["train_mse"] = round(tr_l, 4)
                ev["val_mse"] = round(va_l, 4)
                ev["overfit_gap"] = round(va_l - tr_l, 4)
                _rec("3B. mirnov_cc", arm_name, st, ev)

    # --- Target C: 2D Camera (64x64 RBB pretrained -> camera_rgb_lum on N=100 shots) ---
    print("\n--- Target C: 2D Camera 64x64 (RBB pretrained vs. From-Scratch on N = 100 shots) ---", flush=True)
    rbb_ckpt = torch.load("/models/intermediate/mast/v4_fpp_5ms/codecs/rbb/codec_best.pt", map_location="cpu", weights_only=False)
    rbb_cfg = rbb_codec_v4.RBBCodecConfig(**rbb_ckpt["cfg"])
    rbb_pre = rbb_codec_v4.RBB5msCodec(rbb_cfg)
    rbb_pre.load_state_dict(rbb_ckpt["model"], strict=True)
    cam_tr_64 = ueval._load_camera_rgb_luminance_pool(n100_shots, height=64, width=64, max_shots=100, frames_per_shot=12, seed=321)
    cam_va_64 = ueval._load_camera_rgb_luminance_pool(val_shots, height=64, width=64, max_shots=30, frames_per_shot=12, seed=322)
    for arm_name, init_model in (("pretrained_rbb", copy.deepcopy(rbb_pre)), ("from_scratch", rbb_codec_v4.RBB5msCodec(rbb_cfg))):
        m = init_model.to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(42)
        n_tr = int(cam_tr_64.shape[0])
        for st in range(1, max(milestones) + 1):
            m.train()
            idx = torch.randint(0, n_tr, (min(64, n_tr),), generator=gen)
            xb = cam_tr_64[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                rec, _ = m(xb)
                loss = F.l1_loss(rec, xb) + 0.5 * F.mse_loss(rec, xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if st in milestones:
                ev = ueval._eval_rbb_codec(m, cam_va_64, flip_h=False, device=device)
                tr_l = _eval_rbb_loss(m, cam_tr_64, device)
                va_l = _eval_rbb_loss(m, cam_va_64, device)
                ev["train_loss"] = round(tr_l, 4)
                ev["val_loss"] = round(va_l, 4)
                ev["overfit_gap"] = round(va_l - tr_l, 4)
                _rec("3C. cam_64x64", arm_name, st, ev)

    return {"n_train_shots": len(n100_shots), "milestones": list(milestones), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ_steps", type=int, default=2000)
    ap.add_argument("--out_json", type=str, default="/models/intermediate/mast/v4_fpp_5ms/eval/universal_tokenizer_test23.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fpp_cache = Path("/models/intermediate/mast/v4_fpp_5ms/cache")
    train_shots, val_shots, _ = dynamics_v4.resolve_v4_split(fpp_cache, write=False, log=None)

    res2 = run_test2_universal_sxr(train_shots, val_shots, device=device, univ_steps=args.univ_steps)
    res3 = run_test3_n100_roi(train_shots, val_shots, device=device)
    out = {"elapsed_s": round(time.monotonic() - t0, 1), "test2": res2, "test3": res3}
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Test 2 + Test 3 DONE in {out['elapsed_s']}s] Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
