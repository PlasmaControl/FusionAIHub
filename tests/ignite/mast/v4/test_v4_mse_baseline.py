"""CPU-only unit & end-to-end tests for Exp B (Matched Continuous MSE Baseline, v4)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from tokamak_foundation_model.ignite.mast.v3 import fixed_codecs as fc_v3, timebase as tb_v3
from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4 as dv4, timebase_v4
from tokamak_foundation_model.ignite.mast.v4.muon import build_v4_optimizer


def _load_mse_module():
    script_path = Path(__file__).resolve().parents[4] / "scripts" / "mast" / "v4_train_mse_baseline.py"
    spec = importlib.util.spec_from_file_location("v4_train_mse_baseline_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


vmb = _load_mse_module()


def _tiny_cfg(*, depth: int = 2, d_model: int = 64, n_heads: int = 4, train_frames: int = 6) -> dv4.IGNITEv4Config:
    return dv4.IGNITEv4Config(
        d_model=d_model,
        depth=depth,
        n_heads=n_heads,
        ffn_mult=2,
        dropout=0.0,
        grad_ckpt_mode="none",
        act_cross_attn=True,
        actuator_dim=108,
        train_frames=train_frames,
        use_termination_head=True,
    )


def _make_synthetic_batch(
    cfg: dv4.IGNITEv4Config,
    *,
    batch_size: int = 2,
    n_frames: int = 6,
    seed: int = 123,
    missing_camera: bool = False,
) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    codes: dict[str, torch.Tensor] = {}
    soft_w: dict[str, torch.Tensor] = {}
    for m in cfg.modalities:
        if m.ordered_soft:
            codes[m.name] = torch.randint(0, dv4.ORDERED_N_BINS - 1, (batch_size, n_frames, m.n_tok), generator=g)
            soft_w[m.name] = torch.rand((batch_size, n_frames, m.n_tok), generator=g)
        else:
            codes[m.name] = torch.randint(0, 1000, (batch_size, n_frames, m.n_tok), generator=g)
    present = torch.ones((batch_size, len(cfg.modalities)), dtype=torch.float32)
    if missing_camera:
        for idx, m in enumerate(cfg.modalities):
            if m.name in ("camera_rgb", "camera_rgb_stats"):
                present[:, idx] = 0.0
                if m.missing_code is not None:
                    codes[m.name].fill_(m.missing_code)
    live = torch.ones((batch_size, n_frames), dtype=torch.bool)
    acts = torch.randn((batch_size, n_frames, cfg.actuator_dim), generator=g)
    phase_id = torch.randint(0, cfg.n_phases, (batch_size, n_frames), generator=g)
    hazard_target = torch.zeros((batch_size, n_frames), dtype=torch.long)
    hazard_target[:, -1] = 1
    hazard_mask = torch.ones((batch_size, n_frames), dtype=torch.bool)
    ttd_targets = torch.zeros((batch_size, n_frames, cfg.n_ttd_horizons), dtype=torch.float32)
    ttd_targets[:, -2:, :] = 1.0
    return {
        "shot": torch.arange(10000, 10000 + batch_size, dtype=torch.long),
        "codes": codes,
        "soft_hi_weight": soft_w,
        "actuators": acts,
        "live": live,
        "present": present,
        "phase_id": phase_id,
        "hazard_target": hazard_target,
        "hazard_mask": hazard_mask,
        "ttd_targets": ttd_targets,
    }


def _make_nonuniform_grids(modalities: tuple[dv4.ModalitySpecV4, ...]) -> dict[str, fc_v3.GridSet]:
    rng = np.random.default_rng(7)
    out: dict[str, fc_v3.GridSet] = {}
    for m in modalities:
        if not m.ordered_soft:
            continue
        # Non-uniform asinh-warped GridSet matching FixedCodecBundleV3 / Tier1FixedCodecsV4
        lo = rng.uniform(-30.0, -1.0, size=(m.n_tok, 1)).astype(np.float32)
        hi = rng.uniform(1.0, 40.0, size=(m.n_tok, 1)).astype(np.float32)
        width = rng.uniform(0.5, 5.0, size=(m.n_tok, 1)).astype(np.float32)
        out[m.name] = fc_v3.GridSet(lo=lo, hi=hi, width=width, n_bins=dv4.ORDERED_N_BINS)
    return out


class _StubContinuousFSQCodec(nn.Module):
    """Lightweight continuous-capable FSQ decoder stub matching ``eval_dynamics.decode_flat``."""

    def __init__(self, n_tok: int, out_shape: tuple[int, ...], levels: tuple[int, ...] = (8, 5, 5, 5)) -> None:
        super().__init__()
        self.n_tok = int(n_tok)
        self.out_shape = tuple(int(x) for x in out_shape)
        self.codebook_size = int(math.prod(levels))
        self.levels = tuple(int(x) for x in levels)
        tbl = vmb.build_fsq_centered_table(self.levels)
        self.register_buffer("_tbl", tbl, persistent=False)
        lv_t = torch.tensor(self.levels, dtype=torch.int32)
        bs_t = torch.tensor([1, 8, 40, 200], dtype=torch.int32)

        def _idx_to_levels(idx: torch.Tensor) -> torch.Tensor:
            cols = [(idx.long() // int(b)) % int(lv) for lv, b in zip(self.levels, (1, 8, 40, 200))]
            return torch.stack(cols, dim=-1)

        fsq_obj = SimpleNamespace(
            _levels=lv_t,
            _basis=bs_t,
            implicit_codebook=tbl,
            indices_to_level_indices=_idx_to_levels,
            indices_to_codes=lambda idx: self._tbl[idx.long()],
        )
        self.quantizer = SimpleNamespace(fsq=fsq_obj)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        b_sz = int(z.shape[0])
        n_elem = int(math.prod(self.out_shape))
        flat = z.float().reshape(b_sz, -1)
        reps = (n_elem + flat.shape[1] - 1) // flat.shape[1]
        tiled = flat.repeat(1, reps)[:, :n_elem]
        return tiled.reshape(b_sz, *self.out_shape)


def test_fsq_centered_table_little_endian_roundtrip() -> None:
    tbl = vmb.build_fsq_centered_table((8, 5, 5, 5))
    assert tbl.shape == (1000, 4)
    assert tbl.dtype == torch.float32
    assert float(tbl.min()) == pytest.approx(-1.0)
    assert float(tbl.max()) == pytest.approx(1.0)
    # 1000 unique rows
    assert torch.unique(tbl, dim=0).shape[0] == 1000
    # Little-endian check: idx = l0 + 8*l1 + 40*l2 + 200*l3
    for idx in (0, 1, 7, 8, 39, 40, 199, 200, 513, 999):
        l0 = idx % 8
        l1 = (idx // 8) % 5
        l2 = (idx // 40) % 5
        l3 = (idx // 200) % 5
        expected = torch.tensor(
            [2.0 * l0 / 7.0 - 1.0, 2.0 * l1 / 4.0 - 1.0, 2.0 * l2 / 4.0 - 1.0, 2.0 * l3 / 4.0 - 1.0],
            dtype=torch.float32,
        )
        assert torch.allclose(tbl[idx], expected, atol=1e-6)
    c01 = vmb.fsq_centered_to_coords01(torch.tensor([-2.5, -1.0, 0.0, 1.0, 3.0]))
    assert torch.allclose(c01, torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0]), atol=1e-6)


def test_continuous_target_codec_ordered_soft_roundtrip_and_missing_mask() -> None:
    cfg = _tiny_cfg()
    grids = _make_nonuniform_grids(cfg.modalities)
    codec = vmb.ContinuousTargetCodecV4(cfg.modalities, ordered_grids=grids)

    # Check exact <1e-5 round-trip across random continuous values inside bin range (including edges)
    rng = np.random.default_rng(42)
    codes: dict[str, torch.Tensor] = {}
    soft_w: dict[str, torch.Tensor] = {}
    raw_truth: dict[str, np.ndarray] = {}

    b_sz, n_f = 2, 5
    for m in cfg.modalities:
        if m.ordered_soft:
            g = grids[m.name]
            centres = fc_v3.ordered_centres(g)  # (n_tok, 256)
            u = rng.uniform(0.0, 1.0, size=(b_sz, n_f, m.n_tok)).astype(np.float32)
            # Pin exact boundary values on frame 0 and 1
            u[0, 0, :] = 0.0
            u[0, 1, :] = 1.0
            v_raw = centres[None, None, :, 0] + u * (centres[None, None, :, -1] - centres[None, None, :, 0])
            lo_np, w_np = fc_v3.encode_soft_values(g, v_raw.reshape(-1, m.n_tok))
            codes[m.name] = torch.from_numpy(lo_np.reshape(b_sz, n_f, m.n_tok)).long()
            soft_w[m.name] = torch.from_numpy(w_np.reshape(b_sz, n_f, m.n_tok)).float()
            raw_truth[m.name] = v_raw
        else:
            codes[m.name] = torch.randint(0, 1000, (b_sz, n_f, m.n_tok))

    # Inject explicit missing codes
    codes["efit_scalars"][1, 2, 0] = dv4.ORDERED_MISSING_CODE
    codes["camera_rgb"][1, 3, :] = 1000
    present = torch.ones((b_sz, len(cfg.modalities)), dtype=torch.float32)
    cxrs_idx = [m.name for m in cfg.modalities].index("cxrs")
    present[0, cxrs_idx] = 0.0

    vals, valid = codec.codes_to_continuous(codes, soft_w, present=present)
    for m in cfg.modalities:
        if m.ordered_soft:
            assert vals[m.name].shape == (b_sz, n_f, m.n_tok, 1)
            rec = codec.std_to_raw(m.name, vals[m.name]).squeeze(-1).numpy()
            ok = valid[m.name].numpy()
            err = np.abs(rec[ok] - raw_truth[m.name][ok])
            rel = err / np.maximum(np.abs(raw_truth[m.name][ok]), 1.0)
            assert float(rel.max()) < 2e-5, f"{m.name} soft roundtrip error {rel.max()}"
        else:
            assert vals[m.name].shape == (b_sz, n_f, m.n_tok, 4)

    # Verify missing masking
    assert not bool(valid["efit_scalars"][1, 2, 0])
    assert float(vals["efit_scalars"][1, 2, 0, 0]) == 0.0
    assert not bool(valid["camera_rgb"][1, 3].any())
    assert float(vals["camera_rgb"][1, 3].abs().max()) == 0.0
    assert not bool(valid["cxrs"][0].any())
    assert float(vals["cxrs"][0].abs().max()) == 0.0


def test_trunk_param_parity_with_discrete_ignite_v4() -> None:
    cfg = _tiny_cfg(depth=2, d_model=64, n_heads=4)
    disc = dv4.IGNITEv4Model(cfg)
    tc = vmb.ContinuousTargetCodecV4(cfg.modalities, ordered_grids=None)
    cont = vmb.IGNITEv4ContinuousMSEModel(cfg, tc)

    disc_trunk = sum(
        p.numel()
        for mod in (disc.blocks, disc.out_norm, disc.device_embed, disc.act_embed, disc.act_cross, disc.term_head)
        if mod is not None
        for p in mod.parameters()
    )
    ps = cont.param_summary()
    assert ps["trunk_params"] == disc_trunk
    assert ps["total_params"] == ps["trunk_params"] + ps["io_params"]

    # Verify matched production presets on meta device (zero memory / instant)
    with torch.device("meta"):
        for preset in ("d1024_L16", "d1024_L24", "v4_1b"):
            cp = dv4.IGNITEv4Config.from_preset(preset)
            dp = dv4.IGNITEv4Model(cp)
            mp = vmb.IGNITEv4ContinuousMSEModel(cp, vmb.ContinuousTargetCodecV4(cp.modalities))
            d_tr = sum(
                p.numel()
                for mod in (dp.blocks, dp.out_norm, dp.device_embed, dp.act_embed, dp.act_cross, dp.term_head)
                if mod is not None
                for p in mod.parameters()
            )
            assert mp.param_summary()["trunk_params"] == d_tr


def test_causal_strictness_no_future_leakage() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg(depth=2, d_model=48, n_heads=4, train_frames=6)
    tc = vmb.ContinuousTargetCodecV4(cfg.modalities, ordered_grids=None)
    model = vmb.IGNITEv4ContinuousMSEModel(cfg, tc).eval()
    batch = _make_synthetic_batch(cfg, batch_size=1, n_frames=6, seed=11)
    vals, obs = tc.codes_to_continuous(batch["codes"], batch["soft_hi_weight"], present=batch["present"])
    acts = batch["actuators"]

    with torch.no_grad():
        pred_a, term_a = model(vals, obs, acts, return_termination=True)
        # Perturb future frames t >= 3 heavily
        vals_b = {k: v.clone() for k, v in vals.items()}
        for k in vals_b:
            vals_b[k][:, 3:] = vals_b[k][:, 3:] + 5.0
        acts_b = acts.clone()
        acts_b[:, 3:] = acts_b[:, 3:] - 7.0
        pred_b, term_b = model(vals_b, obs, acts_b, return_termination=True)

    for m in cfg.modalities:
        diff_past = float((pred_a[m.name][:, :3] - pred_b[m.name][:, :3]).abs().max().item())
        diff_fut = float((pred_a[m.name][:, 3:] - pred_b[m.name][:, 3:]).abs().max().item())
        assert diff_past < 1e-5, f"Causal leakage on {m.name}: past diff={diff_past}"
        assert diff_fut > 1e-4, f"Future perturbation had no effect on {m.name}"
    assert term_a is not None and term_b is not None
    for tk in ("phase_logits", "hazard_logits", "ttd_logits"):
        assert float((term_a[tk][:, :3] - term_b[tk][:, :3]).abs().max().item()) < 1e-5


def test_kv_cache_rollout_matches_full_causal_forward() -> None:
    torch.manual_seed(1)
    cfg = _tiny_cfg(depth=2, d_model=48, n_heads=4, train_frames=8)
    tc = vmb.ContinuousTargetCodecV4(cfg.modalities, ordered_grids=None)
    model = vmb.IGNITEv4ContinuousMSEModel(cfg, tc).eval()
    batch = _make_synthetic_batch(cfg, batch_size=1, n_frames=7, seed=19)
    vals, obs = tc.codes_to_continuous(batch["codes"], batch["soft_hi_weight"], present=batch["present"])
    acts = batch["actuators"]

    k0, n_f = 3, 7
    pred_vals, pred_term = model.rollout_continuous(vals, obs, acts, k0=k0, n_frames=n_f, amp_bf16=False)

    # Seed frames 0..k0-1 must equal ground truth exactly
    for m in cfg.modalities:
        assert torch.allclose(pred_vals[m.name][:, :k0], vals[m.name][:, :k0], atol=1e-6)

    # Full teacher-forced forward on the rolled-out inputs [0..n_f-2] with acts [1..n_f-1]
    in_full = {m.name: pred_vals[m.name][:, :-1] for m in cfg.modalities}
    obs_full = {
        m.name: torch.cat([obs[m.name][:, :k0], torch.ones_like(obs[m.name][:, k0:-1])], dim=1)
        for m in cfg.modalities
    }
    with torch.no_grad():
        full_preds, full_term = model(in_full, obs_full, acts[:, 1:], return_termination=True)

    for m in cfg.modalities:
        ref = full_preds[m.name][:, k0 - 1 :]
        if not m.ordered_soft:
            ref = ref.clamp(-1.0, 1.0)
        got = pred_vals[m.name][:, k0:]
        diff = float((ref - got).abs().max().item())
        assert diff < 1e-4, f"KV-cache vs full-forward mismatch on {m.name}: {diff}"

    assert pred_term is not None and full_term is not None
    for tk in ("phase_logits", "hazard_logits", "ttd_logits"):
        diff_t = float((full_term[tk][:, k0 - 1 :] - pred_term[tk][:, k0:]).abs().max().item())
        assert diff_t < 1e-4, f"KV-cache termination mismatch on {tk}: {diff_t}"


@pytest.mark.parametrize("opt_type", ("muon", "adamw"))
def test_training_loss_backward_optimizer_and_ema(opt_type: str) -> None:
    torch.manual_seed(2)
    cfg = _tiny_cfg(depth=2, d_model=48, n_heads=4, train_frames=5)
    tc = vmb.ContinuousTargetCodecV4(cfg.modalities, ordered_grids=None)
    model = vmb.IGNITEv4ContinuousMSEModel(cfg, tc).train()
    opt = build_v4_optimizer(model, optimizer_type=opt_type, lr=3e-3, weight_decay=0.01, adamw_weight_decay=0.01)
    ema = dv4.ModelEMAV4(model, decay=0.9, update_every=1)
    batch = _make_synthetic_batch(cfg, batch_size=2, n_frames=5, seed=29, missing_camera=True)

    losses: list[float] = []
    for step in range(1, 5):
        opt.zero_grad(set_to_none=True)
        loss, metrics = model.training_loss(
            batch,
            term_loss_weight=0.1,
            act_drop_p=0.25 if step == 1 else 0.0,
            ss_mse_prob=1.0 if step == 2 else 0.0,
            ss_frac=0.5 if step == 2 else 0.0,
        )
        assert torch.isfinite(loss)
        loss.backward()
        if step == 1:
            for name, p in model.named_parameters():
                assert p.grad is not None, f"Missing gradient on {name}"
                assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model, step)
        losses.append(float(metrics["loss"]))

    assert losses[-1] < losses[0], f"{opt_type} failed to decrease loss: {losses}"
    assert ema.num_updates == 4


def test_checkpoint_roundtrip_preserves_ema_and_fp32_codec_buffers(tmp_path: Path) -> None:
    torch.manual_seed(3)
    cfg = _tiny_cfg(depth=2, d_model=48, n_heads=4, train_frames=5)
    grids = _make_nonuniform_grids(cfg.modalities)
    tc = vmb.ContinuousTargetCodecV4(cfg.modalities, ordered_grids=grids)
    model = vmb.IGNITEv4ContinuousMSEModel(cfg, tc).eval()
    # Simulate CUDA BF16 EMA shadow to ensure target_codec FP32 buffers are never degraded
    ema = dv4.ModelEMAV4(model, decay=0.5, update_every=1, dtype=torch.bfloat16)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.25)
    ema.update(model, step=1)

    ckpt_p = tmp_path / "mse_test.pt"
    vmb.save_mse_checkpoint(ckpt_p, model=model, ema=ema, opt=None, step=7, val_mse=0.42)

    loaded_raw, cfg_raw, doc = vmb.load_mse_checkpoint(ckpt_p, device="cpu", use_ema=False)
    loaded_ema, _, _ = vmb.load_mse_checkpoint(ckpt_p, device="cpu", use_ema=True)
    assert doc["step"] == 7
    assert cfg_raw.d_model == cfg.d_model

    # Raw reload matches model parameters exactly
    for k, v in model.state_dict().items():
        assert torch.equal(loaded_raw.state_dict()[k], v)
    # EMA reload keeps exact FP32 target_codec buffers while overlaying EMA weights
    for k, v in model.target_codec.state_dict().items():
        assert torch.equal(loaded_ema.target_codec.state_dict()[k], v), f"Buffer {k} altered by EMA!"
    # Model parameter differs between raw and EMA since weights shifted +0.25 after init
    assert not torch.allclose(loaded_raw.act_embed.weight, loaded_ema.act_embed.weight)


def test_sealed_test_guard_refuses_test_without_flag(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="Refusing"):
        vmb.evaluate_mse_rollout_cohort(
            tmp_path / "nonexistent.pt",
            split="test",
            allow_sealed_test=False,
            sealed_log_path=tmp_path / "SEALED.json",
        )


def test_compute_fastts_50khz_bandwidth_summary_detects_lowpass_blur() -> None:
    rng = np.random.default_rng(123)
    k0, n_f, c_ch, s_per_f = 2, 12, 3, 250
    h = n_f - k0
    t_total = h * s_per_f
    # Broadband 50 kHz signal with energy up to 20 kHz
    t = np.arange(t_total, dtype=np.float64) / 50_000.0
    truth_1d = np.stack(
        [
            np.sin(2 * np.pi * 1_500 * t + ch)
            + 0.8 * np.sin(2 * np.pi * 8_000 * t + 0.5 * ch)
            + 0.7 * np.sin(2 * np.pi * 18_000 * t)
            + 0.25 * rng.standard_normal(t_total)
            for ch in range(c_ch)
        ],
        axis=0,
    )
    # Moving-average low-pass filter (~2 kHz cutoff -> MSE-style blur)
    kernel = np.ones(25, dtype=np.float64) / 25.0
    blurred_1d = np.stack([np.convolve(truth_1d[ch], kernel, mode="same") for ch in range(c_ch)], axis=0)

    def _pack(arr_c_t: np.ndarray) -> np.ndarray:
        out = np.zeros((n_f, c_ch, s_per_f), dtype=np.float32)
        out[k0:] = arr_c_t.reshape(c_ch, h, s_per_f).transpose(1, 0, 2)
        return out

    rec_sharp = {
        "k0": k0,
        "decoded_seeds": [
            {
                "fastts": {
                    "dalpha": {
                        "truth": _pack(truth_1d),
                        "rollout": _pack(truth_1d + 0.02 * rng.standard_normal(truth_1d.shape)),
                        "healthy_idx": np.arange(c_ch),
                    }
                }
            }
        ],
    }
    rec_blur = {
        "k0": k0,
        "decoded_seeds": [
            {
                "fastts": {
                    "dalpha": {
                        "truth": _pack(truth_1d),
                        "rollout": _pack(blurred_1d),
                        "healthy_idx": np.arange(c_ch),
                    }
                }
            }
        ],
    }
    s_sharp = vmb.compute_fastts_50khz_bandwidth_summary([rec_sharp])["dalpha"]
    s_blur = vmb.compute_fastts_50khz_bandwidth_summary([rec_blur])["dalpha"]
    assert s_sharp["n_series"] == 3
    assert s_sharp["f_eff_hz"] > 15_000.0
    assert s_blur["f_eff_hz"] < 4_000.0
    assert s_blur["high_freq_amp_ratio_mean"] < 0.35 * s_sharp["high_freq_amp_ratio_mean"]


def test_end_to_end_synthetic_train_and_eval_sphys(tmp_path: Path) -> None:
    """Full CPU end-to-end smoke: synthetic cache -> train_mse_baseline -> evaluate_mse_rollout_cohort."""
    cfg = _tiny_cfg(depth=2, d_model=48, n_heads=4, train_frames=6)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    out_dir = tmp_path / "run_mse"

    train_shots = [10001, 10002]
    val_shots = [10003, 10004]
    (cache_dir / "splits.json").write_text(
        json.dumps({"train": train_shots, "val": val_shots, "test": []}), encoding="utf-8"
    )
    for idx, sh in enumerate(train_shots + val_shots):
        b = _make_synthetic_batch(cfg, batch_size=1, n_frames=10, seed=100 + idx)
        entry = {
            "shot": sh,
            "t0_s": 0.10,
            "dt_s": timebase_v4.DT_FRAME_S,
            "n_frames": 10,
            "n_live": 10,
            "live": b["live"][0],
            "actuators": b["actuators"][0].to(torch.float16),
            "present": {m.name: True for m in cfg.modalities},
            "codes": {k: v[0].to(torch.int16) for k, v in b["codes"].items()},
            "soft_hi_weight": {k: v[0].to(torch.float16) for k, v in b["soft_hi_weight"].items()},
            "phase_id": b["phase_id"][0],
            "hazard_target": b["hazard_target"][0],
            "hazard_mask": b["hazard_mask"][0],
            "ttd_targets": b["ttd_targets"][0],
            "termination": {"eos_type": "normal", "t_eos_s": 0.145},
        }
        torch.save(entry, cache_dir / f"{sh}.pt")

    # 1. Train for 2 steps on CPU using real train_mse_baseline CLI path
    args = vmb.build_parser().parse_args(
        [
            "--mode", "train",
            "--cache_dir", str(cache_dir),
            "--v3_codecs_dir", str(tmp_path / "no_v3"),
            "--v4_codecs_dir", str(tmp_path / "no_v4"),
            "--allow_uniform_fallback", "1",
            "--out_dir", str(out_dir),
            "--force_cpu", "1",
            "--preset", "custom",
            "--d_model", "48",
            "--depth", "2",
            "--n_heads", "4",
            "--ffn_mult", "2",
            "--dropout", "0.0",
            "--window_frames", "6",
            "--optimizer", "muon",
            "--steps", "2",
            "--batch_size", "2",
            "--accum_steps", "1",
            "--num_workers", "0",
            "--val_every", "2",
            "--val_batches", "2",
            "--ckpt_every", "2",
            "--log_every", "1",
            "--ema", "1",
            "--ema_every", "1",
            "--amp_bf16", "0",
            "--preload_ram", "1",
        ]
    )
    best_ckpt = vmb.train_mse_baseline(args)
    assert best_ckpt.is_file()
    assert (out_dir / "train_log.csv").is_file()
    assert (out_dir / "loss_history.jsonl").is_file()
    assert (out_dir / "val_metrics.json").is_file()

    # 2. Evaluate through real eval_v3.evaluate_decoded_cohort_v3 with stub continuous decoders
    bundle = SimpleNamespace(
        device=torch.device("cpu"),
        step=2,
        splits={"train": train_shots, "val": val_shots, "test": []},
        spectro_codecs={
            "mirnov_omv": _StubContinuousFSQCodec(64, (3, 32, 20)),
            "mirnov_cc": _StubContinuousFSQCodec(64, (3, 32, 20)),
        },
        fastts_codecs={
            "dalpha": _StubContinuousFSQCodec(10, (3, 250)),
            "sxr_upper": _StubContinuousFSQCodec(10, (6, 250)),
            "sxr_lower": _StubContinuousFSQCodec(10, (6, 250)),
        },
        fixed_bundle=None,
        v1_stats={},
        signal_stds={},
        tier1_codecs=None,
        sxr_tangential_codec=_StubContinuousFSQCodec(10, (6, 250)),
        sxr_tangential_stats=None,
        camera_codec=None,
        camera_fit=None,
        tokeye_model=None,
        tokeye_audit={},
        act_stats=None,
        model=None,
    )
    out_eval = out_dir / "eval_val"
    sc = vmb.evaluate_mse_rollout_cohort(
        best_ckpt,
        shots=val_shots,
        split="val",
        cache_dir=cache_dir,
        k0=2,
        horizon=6,
        use_ema=True,
        load_camera=False,
        load_tokeye=False,
        include_sanity=False,
        device="cpu",
        out_eval=out_eval,
        out_plots=None,
        save_simbench_cache=True,
        bundle_override=bundle,
    )
    assert sc["version"] == "v4_5ms_continuous_mse"
    assert sc["model_type"] == "ignite_v4_continuous_mse"
    assert "mirnov" in sc and "impulse" in sc and "slow" in sc and "physical_score" in sc
    assert "fastts_50khz_bandwidth" in sc
    assert sc["fastts_50khz_bandwidth"]["dalpha"]["n_series"] > 0
    assert "termination" in sc and "v4_tier1" in sc
    assert (out_eval / "scorecard.json").is_file()
    # Verify strict JSON (allow_nan=False!)
    parsed = json.loads((out_eval / "scorecard.json").read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert parsed["version"] == "v4_5ms_continuous_mse"
    sb = torch.load(out_eval / "decoded_rollouts_simbench.pt", map_location="cpu", weights_only=False)
    assert set(sb["shots"].keys()) == set(val_shots)


def test_subsample_shots_deterministic_spans_campaigns() -> None:
    """AUDIT-009: capped subsampling must span early/mid/late MAST campaigns, never chronological prefix."""
    shots = list(range(11766, 30472, 2))  # ~9,353 sorted shot IDs across full MAST history
    sub_a = vmb.subsample_shots_deterministic(shots, 1000, seed=42)
    sub_b = vmb.subsample_shots_deterministic(shots, 1000, seed=42)
    assert sub_a == sub_b
    assert len(sub_a) == 1000
    assert sub_a == sorted(sub_a)
    assert sub_a != shots[:1000]
    # Must span early (<16000), mid (18000..24000), and late (>26000) MAST campaigns
    assert sum(1 for s in sub_a if s < 16000) > 100
    assert sum(1 for s in sub_a if 18000 <= s <= 24000) > 200
    assert sum(1 for s in sub_a if s > 26000) > 150
    # cap <= 0 or cap >= len returns full sorted list
    assert vmb.subsample_shots_deterministic(shots[:20], 0) == shots[:20]
    assert vmb.subsample_shots_deterministic(shots[:20], 50) == shots[:20]


def test_permute_val_shots_spans_campaigns_and_set_epoch_wired() -> None:
    """AUDIT-012: val_shots permutation spans campaigns in first 128 items & train_ds.set_epoch is invoked."""
    shots = list(range(11800, 30400, 16))  # ~1,163 sorted val shot IDs
    perm_a = vmb.permute_shots_deterministic(shots, seed=777)
    perm_b = vmb.permute_shots_deterministic(shots, seed=777)
    assert perm_a == perm_b
    assert set(perm_a) == set(shots) and len(perm_a) == len(shots)
    first_128 = perm_a[:128]
    assert sum(1 for s in first_128 if s < 16000) >= 15
    assert sum(1 for s in first_128 if 18000 <= s <= 24000) >= 25
    assert sum(1 for s in first_128 if s > 26000) >= 20
    # Verify train_mse_baseline source wires train_ds.set_epoch(epoch)
    import inspect
    src = inspect.getsource(vmb.train_mse_baseline)
    assert "train_ds.set_epoch(epoch)" in src
    assert "permute_shots_deterministic(val_shots" in src


def test_audit017_audit018_fail_loudly_and_ordered_clamp(tmp_path: Path) -> None:
    """AUDIT-017 (no silent uniform_fallback) + AUDIT-018 (ordered-256 clamp + ss_ramp_steps + FP32 EMA)."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(depth=1, d_model=32, n_heads=4, train_frames=4)
    tc = vmb.ContinuousTargetCodecV4(cfg.modalities, ordered_grids=None)

    # AUDIT-018: clamp_standardized bounds BOTH FSQ ([-1, 1]) and Ordered-256 ([c_0, c_255] standardized)
    extreme_fsq = torch.tensor([[[[-5.0, 3.0, -0.5, 9.0]]]], dtype=torch.float32)
    c_fsq = tc.clamp_standardized("mirnov_omv", extreme_fsq)
    assert float(c_fsq.min()) >= -1.0 and float(c_fsq.max()) <= 1.0

    n_efit = next(m.n_tok for m in cfg.modalities if m.name == "efit_scalars")
    extreme_ord = torch.full((1, 1, n_efit, 1), 999.0, dtype=torch.float32)
    c_ord = tc.clamp_standardized("efit_scalars", extreme_ord)
    c_hi_raw = tc.std_to_raw("efit_scalars", c_ord)
    expected_hi = tc.centres_of("efit_scalars")[:, -1]
    assert torch.allclose(c_hi_raw.reshape(-1), expected_hi, atol=1e-4)

    # AUDIT-017: train_mse_baseline refuses missing frozen codec grids when --allow_uniform_fallback 0
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "splits.json").write_text(json.dumps({"train": [99001], "val": [99002], "test": []}), encoding="utf-8")
    b = _make_synthetic_batch(cfg, batch_size=1, n_frames=4, seed=3)
    for sh in (99001, 99002):
        torch.save(
            {
                "shot": sh,
                "t0_s": 0.0,
                "dt_s": 0.005,
                "n_frames": 4,
                "n_live": 4,
                "live": b["live"][0],
                "present": {m.name: True for m in cfg.modalities},
                "codes": {k: v[0] for k, v in b["codes"].items()},
                "soft_hi_weight": {k: v[0] for k, v in b["soft_hi_weight"].items()},
                "actuators": b["actuators"][0],
            },
            cache_dir / f"{sh}.pt",
        )
    args = vmb.build_parser().parse_args(
        [
            "--mode", "train",
            "--cache_dir", str(cache_dir),
            "--v3_codecs_dir", str(tmp_path / "missing_v3"),
            "--v4_codecs_dir", str(tmp_path / "missing_v4"),
            "--camera_fit_dir", str(tmp_path / "missing_cam"),
            "--out_dir", str(tmp_path / "out_fail"),
            "--force_cpu", "1",
            "--preset", "custom",
            "--d_model", "32",
            "--depth", "1",
            "--n_heads", "4",
            "--steps", "1",
            "--ss_prob", "0.5",
            "--ss_final_frac", "0.75",
            "--ss_ramp_steps", "2000",
        ]
    )
    assert args.ss_mse_prob == pytest.approx(0.5)
    assert args.ss_ramp_steps == 2000
    with pytest.raises(RuntimeError, match="AUDIT-017"):
        vmb.train_mse_baseline(args)

    # AUDIT-016 defense-in-depth: train_mse_baseline explicitly passes dtype=torch.float32 to ModelEMAV4
    import inspect
    src = inspect.getsource(vmb.train_mse_baseline)
    assert "dtype=torch.float32" in src
    assert "do_ss=do_ss_now" in src
    assert "ss_frac_buf.fill_" in src

    # Hoisted do_ss + 0-D tensor ss_frac executes cleanly with finite gradients
    model = vmb.IGNITEv4ContinuousMSEModel(cfg, tc).train()
    ss_t = torch.tensor(0.5, dtype=torch.float32)
    loss_ss, m_ss = model.training_loss(b, ss_frac=ss_t, do_ss=True)
    assert torch.isfinite(loss_ss) and m_ss["loss"] > 0.0
    loss_ss.backward()
    loss_tf, _ = model.training_loss(b, ss_frac=ss_t, do_ss=False)
    assert torch.isfinite(loss_tf)


