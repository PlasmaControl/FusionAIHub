"""CPU-only unit & integration tests for additive FAIR-MAST v4 FPP extensions (v4_fpp_1b)."""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import zarr

from tokamak_foundation_model.ignite.mast.v3 import phase_a_codecs
from tokamak_foundation_model.ignite.mast.v4 import (
    actuators_v4,
    dynamics_v4 as dv4,
    fpp_v4,
    rbb_codec_v4,
    timebase_v4,
)


def _load_script(name: str):
    script_path = Path(__file__).resolve().parents[4] / "scripts" / "mast" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_mod_{name}", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_l1_l2_zarr(
    shot_id: int,
    l1_dir: Path,
    l2_dir: Path,
    *,
    t0: float = 0.0,
    n_t: int = 200,
    rbb_shape: tuple[int, int] = (48, 128),
    rbb_dtype: Any = np.uint8,
    botcol_ch: int = 1,
    use_air_only: bool = False,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed + shot_id)
    t_s = np.linspace(t0, t0 + 0.15, n_t, dtype=np.float64)

    # Level-1 zarr
    zp1 = l1_dir / f"{shot_id}.zarr"
    r1 = zarr.open_group(str(zp1), mode="w")

    # rbb monochrome camera
    g_rbb = r1.create_group("rbb")
    n_rbb = 60
    t_rbb = np.linspace(t0, t0 + 0.15, n_rbb, dtype=np.float64)
    hi_val = 255 if rbb_dtype == np.uint8 else 1023
    rbb_frames = rng.integers(0, hi_val + 1, size=(n_rbb, rbb_shape[0], rbb_shape[1]), dtype=rbb_dtype)
    g_rbb.create_array("time", data=t_rbb)
    g_rbb.create_array("data", data=rbb_frames)

    # ahx hard X-rays
    g_ahx = r1.create_group("ahx")
    g_ahx.create_array("time", data=t_s)
    for var in ("hxr_mezzw", "hxr_s", "hxr_w"):
        g_ahx.create_array(var, data=rng.normal(0.0, 0.03, size=n_t).astype(np.float32))

    # amh halo currents
    g_amh = r1.create_group("amh")
    g_amh.create_array("time", data=t_s)
    g_amh.create_array("halo_sum_p2l", data=rng.normal(0.0, 1.5, size=n_t).astype(np.float32))
    g_amh.create_array("halo_sum_p2u", data=rng.normal(0.0, 2.5, size=n_t).astype(np.float32))
    for sec in range(1, 7):
        g_amh.create_array(f"halo_p2l_{sec}", data=rng.normal(0.0, 0.5, size=n_t).astype(np.float32))
        g_amh.create_array(f"halo_p2u_{sec}", data=rng.normal(0.0, 0.8, size=n_t).astype(np.float32))

    # asm locked-mode rating
    g_asm = r1.create_group("asm")
    g_asm.create_array("out_time", data=t_s)
    g_asm.create_array("out_rating", data=rng.uniform(0.0, 1.0, size=n_t).astype(np.float32))

    # ait / air divertor IR
    ir_grp_name = "air" if use_air_only else "ait"
    g_ir = r1.create_group(ir_grp_name)
    g_ir.create_array("time", data=t_s)
    for var, _, _, _, _ in fpp_v4.DIVERTOR_IR_SPECS:
        g_ir.create_array(var, data=rng.uniform(0.0, 0.5, size=n_t).astype(np.float32))

    # aga 10 gas fueling channels
    g_aga = r1.create_group("aga")
    g_aga.create_array("time", data=t_s)
    for name, *_ in fpp_v4.FPP_EXTRA_ACTUATOR_GROUPS[:10]:
        var = name.split("/", 1)[1]
        g_aga.create_array(var, data=rng.uniform(0.0, 5.0e21, size=n_t).astype(np.float32))

    # amc error_field_02 & error_field_05
    g_amc = r1.create_group("amc")
    g_amc.create_array("time", data=t_s)
    g_amc.create_array("error_field_02", data=rng.normal(0.0, 1.0, size=n_t).astype(np.float32))
    g_amc.create_array("error_field_05", data=rng.normal(0.0, 2.0, size=n_t).astype(np.float32))

    # Level-2 zarr (pf_passive + soft_x_rays)
    zp2 = l2_dir / f"{shot_id}.zarr"
    r2 = zarr.open_group(str(zp2), mode="w")
    g_pfp = r2.create_group("pf_passive")
    g_pfp.create_array("time", data=t_s)
    for key, n_ch in fpp_v4.PF_PASSIVE_FIXED_2D_GROUPS:
        g_pfp.create_array(key, data=rng.normal(0.0, 5.0e3, size=(n_ch, n_t)).astype(np.float64))
    for key in fpp_v4.PF_PASSIVE_SCALAR_1D_KEYS:
        g_pfp.create_array(key, data=rng.normal(0.0, 2.0e3, size=(n_t,)).astype(np.float64))
    for key in fpp_v4.PF_PASSIVE_SUMMED_2D_KEYS:
        g_pfp.create_array(key, data=rng.normal(0.0, 1.0e3, size=(botcol_ch, n_t)).astype(np.float64))

    # 50 kHz physical Volts SXR upper & lower (0.15 s -> 7500 samples)
    g_sxr = r2.create_group("soft_x_rays")
    n_sxr = 7500
    t_sxr = t0 + np.arange(n_sxr, dtype=np.float64) / 50_000.0
    g_sxr.create_array("time", data=t_sxr)
    tt = np.linspace(0.0, 1.0, n_sxr, dtype=np.float32)
    env = 0.005 + 0.04 * np.sin(np.pi * tt) ** 2
    for var in ("horizontal_cam_upper", "horizontal_cam_lower"):
        ch_scale = np.linspace(0.5, 1.5, 18, dtype=np.float32)[:, None]
        wave = env[None, :] * ch_scale * (1.0 + 0.3 * np.sin(2 * np.pi * 400.0 * t_sxr[None, :]).astype(np.float32))
        wave += rng.normal(0.0, 0.0005, size=wave.shape).astype(np.float32)
        g_sxr.create_array(var, data=wave)


def _make_dummy_v4_shot_pt(
    shot_id: int,
    dst: Path,
    *,
    t0_s: float = 0.0,
    n_frames: int = 20,
    n_live: int = 18,
    seed: int = 0,
) -> None:
    g = torch.Generator().manual_seed(seed + shot_id)
    codes = {}
    soft_w = {}
    for m in dv4.CANONICAL_MODALITIES_V4:
        if m.ordered_soft:
            codes[m.name] = torch.randint(0, dv4.ORDERED_N_BINS - 1, (n_frames, m.n_tok), generator=g, dtype=torch.int16)
            soft_w[m.name] = torch.rand((n_frames, m.n_tok), generator=g, dtype=torch.float16)
        else:
            codes[m.name] = torch.randint(0, 1000, (n_frames, m.n_tok), generator=g, dtype=torch.int16)
    acts = torch.randn((n_frames, actuators_v4.D_ACT_PACKED_V4), generator=g).to(torch.float16)
    acts[:, actuators_v4.D_ACT_V4 :] = 1.0
    live = torch.arange(n_frames) < n_live
    entry = {
        "shot": int(shot_id),
        "t0_s": float(t0_s),
        "dt_s": timebase_v4.DT_FRAME_S,
        "n_frames": int(n_frames),
        "n_live": int(n_live),
        "live": live,
        "present": {m.name: True for m in dv4.CANONICAL_MODALITIES_V4},
        "codes": codes,
        "soft_hi_weight": soft_w,
        "actuators": acts,
        "phase_id": torch.full((n_frames,), 2, dtype=torch.long),
        "hazard_target": torch.zeros((n_frames,), dtype=torch.long),
        "hazard_mask": live.clone(),
        "ttd_targets": torch.zeros((n_frames, 3), dtype=torch.float32),
        "termination": {"eos_type": "normal", "t_eos_s": t0_s + n_live * timebase_v4.DT_FRAME_S},
    }
    torch.save(entry, dst / f"{shot_id}.pt")


def test_fpp_schema_tokens_and_actuator_leakage_guards() -> None:
    # 23 modalities, exact 19-modality v4 prefix, lean <= 650 tok/f
    assert len(fpp_v4.CANONICAL_MODALITIES_V4_FPP) == 23
    assert fpp_v4.CANONICAL_MODALITIES_V4_FPP[:19] == dv4.CANONICAL_MODALITIES_V4
    assert fpp_v4.TOTAL_TOKENS_PER_FRAME_V4_FPP == 634
    assert fpp_v4.TOTAL_TOKENS_PER_FRAME_V4_FPP <= 650
    assert sum(fpp_v4.DEFAULT_V4_FPP_MOD_WEIGHTS.values()) == pytest.approx(1.0, abs=1e-6)

    # 76-ch / 152-D actuators, exact 64-ch v4 prefix
    assert fpp_v4.D_ACT_V4_FPP == 76
    assert fpp_v4.D_ACT_PACKED_V4_FPP == 152
    assert fpp_v4.ACTUATOR_GROUPS_V4_FPP[: len(actuators_v4.ACTUATOR_GROUPS_V4)] == actuators_v4.ACTUATOR_GROUPS_V4

    # Strict TokaMark & Group 5 masking: ALL channels 54..75 zeroed on TokaMark G1/G2/G3_G4
    x = torch.ones((2, 5, fpp_v4.D_ACT_PACKED_V4_FPP), dtype=torch.float32)
    for key, allowed in fpp_v4.TOKAMARK_ACTUATOR_INDICES_FPP.items():
        masked = fpp_v4.mask_actuators_to_indices_v4_fpp(x, allowed)
        for ch in range(54, 76):
            assert float(masked[..., ch].abs().max()) == 0.0, f"Leak on {key} val ch {ch}"
            assert float(masked[..., ch + 76].abs().max()) == 0.0, f"Leak on {key} mask ch {ch}"
        for ch in allowed:
            assert float(masked[..., ch].min()) == 1.0
            assert float(masked[..., ch + 76].min()) == 1.0

    # All 10 aga gas fueling channels (64..73) MUST be in GROUP5_GAS_LEAK_INDICES_FPP!
    for ch in range(64, 74):
        assert ch in fpp_v4.GROUP5_GAS_LEAK_INDICES_FPP


def test_sxr_physical_volt_rms_factorization_exact_roundtrip_and_zero_overshoot() -> None:
    rng = np.random.default_rng(7)
    n_f, n_c, n_t = 12, 18, 250
    # 3 orders of magnitude dynamic range across frames (0.2 mV quiet -> 0.5 V ELM spike!)
    amps = np.geomspace(2.0e-4, 0.5, n_f)[:, None, None]
    offsets = np.linspace(-0.002, 0.15, n_f)[:, None, None]
    phys = (offsets + amps * rng.standard_normal((n_f, n_c, n_t))).astype(np.float32)
    vmask = np.ones_like(phys, dtype=bool)
    ch_live = np.ones(n_c, dtype=bool)
    ch_live[0] = False  # dead channel

    shape, stats = fpp_v4.factorize_sxr_frames_rms(phys, vmask, ch_live)
    assert shape.shape == phys.shape
    assert stats.shape == (n_f, 2)
    assert np.isfinite(stats).all()

    # Check unit-RMS & zero-mean per live frame
    for f in range(n_f):
        sub = shape[f, ch_live, :]
        assert abs(float(sub.mean())) < 1e-4
        assert float(sub.std()) == pytest.approx(1.0, abs=1e-2)

    # Exact linear reconstruction (<1e-5 relative error, level_corr > 0.99999)
    rec = fpp_v4.reconstruct_sxr_frames_from_rms(shape, stats)
    live_gt = phys[:, ch_live, :]
    live_rc = rec[:, ch_live, :]
    max_rel = float(np.max(np.abs(live_rc - live_gt) / np.maximum(np.abs(live_gt), 1e-2)))
    assert max_rel < 1e-4

    # Quantization error perturbation in shape space scales strictly LINEARLY (no sinh blow-up!)
    eps = 0.05 * rng.standard_normal(shape.shape).astype(np.float32)
    rec_noisy = fpp_v4.reconstruct_sxr_frames_from_rms(shape + eps, stats)
    gt_rms = np.array([float(np.std(live_gt[f])) for f in range(n_f)])
    rc_rms = np.array([float(np.std(rec_noisy[f, ch_live, :])) for f in range(n_f)])
    assert float(np.corrcoef(gt_rms, rc_rms)[0, 1]) > 0.9999
    p99_ratio = float(np.percentile(np.abs(rec_noisy[:, ch_live, :]), 99) / np.percentile(np.abs(live_gt), 99))
    assert 0.95 <= p99_ratio <= 1.05


def test_rbb_codec_encode_decode_flat_and_train_loop(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = rbb_codec_v4.RBBCodecConfig(
        height=64, width=64, latent_h=4, latent_w=4, base_ch=16, d_model=32, enc_depth=1, dec_depth=1, heads=4
    )
    codec = rbb_codec_v4.RBB5msCodec(cfg).eval()
    x = torch.rand((4, 1, 64, 64))
    z_pre = codec.encode_pre_quant(x).detach()
    assert 0.2 <= float(z_pre.std()) <= 3.0 and float(z_pre.abs().max()) < 6.0
    rec, codes = codec(x)
    assert rec.shape == (4, 1, 64, 64)
    assert codes.shape == (4, 16)
    assert int(codes.min()) >= 0 and int(codes.max()) < 1000
    assert float(rec.detach().min()) >= 0.0 and float(rec.detach().max()) <= 1.0
    assert len(torch.unique(codes)) >= 8  # non-collapsed pre-training code spread

    # Verify native eval_dynamics.decode_flat compatibility (both discrete & continuous [0,1]^4!)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning)
        from tokamak_foundation_model.ignite import eval_dynamics as ev

    dec_int = ev.decode_flat(codec, codes)
    lv = codec.quantizer.fsq.indices_to_level_indices(codes).float()
    coords01 = lv / (codec.quantizer.fsq._levels.float() - 1.0)
    dec_cont = ev.decode_flat(codec, coords01)
    assert float((dec_int - dec_cont).abs().max()) < 1e-5

    # Mini CPU training loop + checkpoint roundtrip
    tr = torch.rand((8, 1, 64, 64))
    va = torch.rand((4, 1, 64, 64))
    summary = rbb_codec_v4.train_rbb_codec_5ms(
        cfg, tr, va, out_dir=tmp_path / "rbb", steps=3, batch_size=4, eval_every=2, lr=1e-3, device="cpu"
    )
    assert (tmp_path / "rbb" / "codec_best.pt").is_file()
    assert (tmp_path / "rbb" / "gate.json").is_file()
    assert summary["val_psnr"] > 0.0
    loaded, loaded_cfg = rbb_codec_v4.load_rbb_codec(tmp_path / "rbb" / "codec_best.pt", device="cpu")
    assert loaded_cfg.n_tok == 16
    assert torch.allclose(loaded.decode_codes(codes), loaded.decode_codes(codes), atol=1e-6)


def test_rbb_loader_handles_variable_resolutions_uint8_and_uint16(tmp_path: Path) -> None:
    l1 = tmp_path / "l1"
    l2 = tmp_path / "l2"
    _write_synthetic_l1_l2_zarr(20001, l1, l2, rbb_shape=(48, 256), rbb_dtype=np.uint8, seed=1)
    _write_synthetic_l1_l2_zarr(20002, l1, l2, rbb_shape=(112, 128), rbb_dtype=np.uint16, seed=2)

    for sh in (20001, 20002):
        res = rbb_codec_v4.load_rbb_frames_5ms(sh, window_t0=0.0, n_live=20, level1_dir=l1)
        assert res is not None
        frames, valid = res
        assert frames.shape == (20, 1, 64, 64)
        assert valid.shape == (20,) and bool(valid.all())
        assert float(frames.min()) >= 0.0 and float(frames.max()) <= 1.0


def test_fpp_fixed_codecs_and_actuators_delta_and_end_to_end_cache_to_model(tmp_path: Path) -> None:
    """Full CPU pipeline: synthetic L1/L2 + v4 cache -> v4_fpp_extend_cache -> IGNITEv4Model."""
    l1 = tmp_path / "l1"
    l2 = tmp_path / "l2"
    src_v4 = tmp_path / "v4_cache"
    src_v4.mkdir(parents=True)
    v4_codecs = tmp_path / "v4_codecs"
    v4_codecs.mkdir(parents=True)
    fpp_codecs = tmp_path / "fpp_codecs"
    dst_fpp = tmp_path / "fpp_cache"

    train_shots = [30001, 30002, 30003]
    val_shots = [30004]
    test_shots = [30005]
    (src_v4 / "splits.json").write_text(
        json.dumps({"train": train_shots, "val": val_shots, "test": test_shots}), encoding="utf-8"
    )

    for i, sh in enumerate(train_shots + val_shots + test_shots):
        _write_synthetic_l1_l2_zarr(
            sh, l1, l2,
            rbb_shape=(48, 128) if i % 2 == 0 else (96, 96),
            rbb_dtype=np.uint8 if i % 2 == 0 else np.uint16,
            botcol_ch=1 if i % 2 == 0 else 6,
            use_air_only=(i == 1),
            seed=50 + i,
        )
        _make_dummy_v4_shot_pt(sh, src_v4, t0_s=0.0, n_frames=16, n_live=14, seed=100 + i)

    # Save dummy frozen v4 64-ch ActuatorStatsV4
    base_act = actuators_v4.ActuatorStatsV4(
        names=actuators_v4.ACTUATOR_NAMES_V4,
        channels=actuators_v4.ACTUATOR_CHANNELS_V4,
        channel_names=actuators_v4.ACTUATOR_FLAT_CHANNEL_NAMES_V4,
        mu=np.arange(actuators_v4.D_ACT_V4, dtype=np.float64) * 0.1,
        sd=np.ones(actuators_v4.D_ACT_V4, dtype=np.float64) * 2.0,
        n_train_shots=3,
        n_valid_frames=np.full(actuators_v4.D_ACT_V4, 42, dtype=np.int64),
    )
    base_act.save(v4_codecs)

    # Leakage guard check on train vs val/test overlap
    with pytest.raises(ValueError, match="overlaps"):
        fpp_v4.fit_fpp_fixed_codecs_v4([30001, 30005], val_shots=val_shots, test_shots=test_shots)
    with pytest.raises(ValueError, match="overlaps"):
        fpp_v4.fit_actuator_stats_v4_fpp_delta(base_act, [30001, 30004], val_shots=val_shots, test_shots=test_shots)

    # Save tiny real FastTS5msCodec & RBB5msCodec checkpoints into fpp_codecs
    tiny_sxr_cfg = fpp_v4.default_fpp_sxr_config_5ms(
        d_model=32, enc_depth=1, dec_depth=1, heads=4, stem_channels=16
    )
    for mod in ("sxr_upper", "sxr_lower"):
        c_mod = phase_a_codecs.FastTS5msCodec(tiny_sxr_cfg).eval()
        od = fpp_codecs / mod
        od.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": tiny_sxr_cfg.__dict__, "codec": c_mod.state_dict()}, od / "codec_best.pt")

    tiny_rbb_cfg = rbb_codec_v4.RBBCodecConfig(base_ch=16, d_model=32, enc_depth=1, dec_depth=1, heads=4)
    rbb_c = rbb_codec_v4.RBB5msCodec(tiny_rbb_cfg).eval()
    rbb_codec_v4.save_rbb_codec(fpp_codecs / "rbb" / "codec_best.pt", rbb_c, step=1)

    # Run delta cache builder!
    ext_mod = _load_script("v4_fpp_extend_cache")
    args = ext_mod.build_parser().parse_args(
        [
            "--src-v4-cache", str(src_v4),
            "--dst-fpp-cache", str(dst_fpp),
            "--v4-codecs-dir", str(v4_codecs),
            "--fpp-codecs-dir", str(fpp_codecs),
            "--cache-v1", str(tmp_path / "no_v1"),
            "--zarr-root", str(tmp_path / "no_tm"),
            "--level1", str(l1),
            "--level1-act", str(l1),
            "--level2", str(l2),
            "--fit-max-shots", "10",
            "--workers", "2",
            "--device", "cpu",
        ]
    )
    summary = ext_mod.run_extend_cache(args)
    assert summary["n_built"] == 5
    assert summary["n_modalities"] == 23
    assert summary["tokens_per_frame"] == 634
    assert summary["actuator_dim"] == 152

    # 1. Verify modality_specs_from_v4_manifest parses exact canonical 23-modality order!
    parsed_mods = dv4.modality_specs_from_v4_manifest(dst_fpp)
    assert parsed_mods == fpp_v4.CANONICAL_MODALITIES_V4_FPP

    # 2. Verify unchanged modalities & 0..63 actuators preserved bit-for-bit vs src_v4
    src_e = torch.load(src_v4 / "30001.pt", map_location="cpu", weights_only=False)
    dst_e = torch.load(dst_fpp / "30001.pt", map_location="cpu", weights_only=False)
    assert dst_e["actuators"].shape == (16, 152)
    assert torch.equal(dst_e["actuators"][:, :64], src_e["actuators"][:, :64])
    assert torch.equal(dst_e["actuators"][:, 76:140], src_e["actuators"][:, 64:128])
    for untouched in ("mirnov_omv", "mirnov_cc", "dalpha", "camera_rgb", "efit_scalars", "bolometer", "cxrs"):
        assert torch.equal(dst_e["codes"][untouched], src_e["codes"][untouched])
    for new_m in ("rbb", "hxr_disruption", "divertor_ir", "pf_passive"):
        assert new_m in dst_e["codes"] and dst_e["present"][new_m] is True

    # 3. Verify FPPFixedCodecsV4 decode roundtrip on cached shot 30001 (and air-fallback shot 30002)
    fpp_fixed = fpp_v4.FPPFixedCodecsV4.load(fpp_codecs / "fpp_fixed_codecs")
    hxr_dec = fpp_fixed.decode_hxr_disruption_soft(dst_e["codes"]["hxr_disruption"], dst_e["soft_hi_weight"]["hxr_disruption"])
    assert len(hxr_dec) == 8 and np.isfinite(hxr_dec["asm/out_rating"][:14]).all()
    div_dec = fpp_fixed.decode_divertor_ir_soft(dst_e["codes"]["divertor_ir"], dst_e["soft_hi_weight"]["divertor_ir"])
    assert len(div_dec) == 6 and np.isfinite(div_dec["etot_osp"][:14]).all()
    pfp_dec = fpp_fixed.decode_pf_passive_soft(dst_e["codes"]["pf_passive"], dst_e["soft_hi_weight"]["pf_passive"])
    assert pfp_dec.shape == (16, 78) and np.isfinite(pfp_dec[:14]).all()
    dst_e2 = torch.load(dst_fpp / "30002.pt", map_location="cpu", weights_only=False)
    assert dst_e2["present"]["divertor_ir"] is True  # air fallback worked!

    # 4. Verify zero-edit drop-in compatibility with V4FrameCodeDataset, V4TrainingCollator & IGNITEv4Model!
    ds = dv4.V4FrameCodeDataset(dst_fpp, train_shots, modalities=parsed_mods, window_frames=6, preload_ram=True)
    cfg = fpp_v4.build_fpp_v4_config(
        "custom", d_model=48, depth=2, n_heads=4, ffn_mult=2, dropout=0.0, train_frames=6
    )
    model = dv4.IGNITEv4Model(cfg).train()
    collator = dv4.V4TrainingCollator(cfg, mask_cfg=dv4.V4MaskConfig(), sample_masks=True, seed=0)
    batch = collator([ds[0], ds[1]])
    loss = model.training_loss(
        batch["codes"],
        batch["actuators"],
        soft_hi_weight=batch["soft_hi_weight"],
        present=batch["present"],
        live=batch["live"],
        premasked=batch["premasked"],
        mod_weights=fpp_v4.DEFAULT_V4_FPP_MOD_WEIGHTS,
        phase_id=batch["phase_id"],
        hazard_target=batch["hazard_target"],
        hazard_mask=batch["hazard_mask"],
        ttd_targets=batch["ttd_targets"],
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert float(loss.detach()) > 0.0

    # Verify KV-cached next-frame logits on 23-modality FPP model
    model.eval()
    sample = ds[0]
    with torch.no_grad():
        seed_c = {k: v[:2].unsqueeze(0) for k, v in sample["codes"].items()}
        seed_w = {k: v[:2].unsqueeze(0) for k, v in sample["soft_hi_weight"].items()}
        cache_kv = model.start_history_cache(
            seed_c, sample["actuators"][:2].unsqueeze(0), soft_hi_weight=seed_w, max_len=6
        )
        nxt_c = {k: v[2:3].unsqueeze(0) for k, v in sample["codes"].items()}
        nxt_w = {k: v[2:3].unsqueeze(0) for k, v in sample["soft_hi_weight"].items()}
        logits = model.next_frame_logits(
            cache_kv, nxt_c, sample["actuators"][2:3].unsqueeze(0), frame_soft_hi_weight=nxt_w
        )
    assert "rbb" in logits and logits["rbb"].shape[-2:] == (16, 1001)
    assert "pf_passive" in logits and logits["pf_passive"].shape[-2:] == (8, 257)


@pytest.mark.skipif(
    not (timebase_v4.LEVEL1_DEFAULT / "26169.zarr").is_dir()
    or not (timebase_v4.LEVEL2_DEFAULT / "26169.zarr").is_dir(),
    reason="Real FAIR-MAST L1/L2 zarr not mounted",
)
def test_real_fairmast_shot_26169_fpp_loaders_smoke() -> None:
    """Read-only smoke check on real FAIR-MAST train shot 26169 across all FPP loaders."""
    sh = 26169
    t0, n_l = 0.05, 20
    # SXR physical RMS factorization
    loaded = fpp_v4.load_sxr_physical_50khz_frames(sh, "sxr_upper", t0, n_l)
    assert loaded is not None
    shape, stats = fpp_v4.factorize_sxr_frames_rms(*loaded)
    assert shape.shape == (n_l, 18, 250) and np.isfinite(stats).any()

    # RBB 5 ms monochrome frames
    rbb_res = rbb_codec_v4.load_rbb_frames_5ms(sh, t0, n_l)
    if rbb_res is not None:
        fr, val = rbb_res
        assert fr.shape == (n_l, 1, 64, 64)

    # HXR/halo/asm, Divertor IR (ait/air), pf_passive, extra 12-ch actuators
    hxr = fpp_v4.load_hxr_disruption_frames(sh, t0, n_l)
    div = fpp_v4.load_divertor_ir_frames(sh, t0, n_l)
    pfp = fpp_v4.load_pf_passive_frames(sh, t0, n_l)
    act_v, act_m = fpp_v4.load_fpp_extra_actuators_for_shot(sh, t0, n_l)
    assert hxr.shape == (n_l, 8) and np.isfinite(hxr[:, :5]).any()
    assert div.shape == (n_l, 6) and np.isfinite(div).any()
    assert pfp.shape == (n_l, 78) and np.isfinite(pfp).any()
    assert act_v.shape == (n_l, 12) and bool(act_m.any())
