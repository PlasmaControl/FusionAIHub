"""CPU unit tests for v4_eval_rollout.py SXR level calibration and <EOS> autonomous halting."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "mast" / "v4_eval_rollout.py"


def _load_rollout_module():
    spec = importlib.util.spec_from_file_location("v4_eval_rollout", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v4_eval_rollout"] = mod
    spec.loader.exec_module(mod)
    return mod


vr = _load_rollout_module()
from tokamak_foundation_model.ignite.mast.v4 import codecs_v4, dynamics_v4


def test_sxr_level_stats_calibration_eliminates_overshoot() -> None:
    rng = np.random.default_rng(42)
    f_len, n_ch, l_samp = 10, 4, 250
    t = np.linspace(0.0, 2.0 * np.pi, l_samp)
    # Realistic SXR bursts in Volts
    true_wave = np.zeros((f_len, n_ch, l_samp), dtype=np.float32)
    for f in range(f_len):
        amp = 0.2 + 0.15 * f
        dc = 0.5 + 0.1 * f
        true_wave[f] = dc + amp * np.sin(3.0 * t)[None, :] + 0.05 * rng.normal(size=(n_ch, l_samp))

    vmask = np.ones((f_len, n_ch, l_samp), dtype=bool)
    ch_live = np.array([True, True, True, False], dtype=bool)
    h_idx = np.flatnonzero(ch_live)

    # Exact codecs_v4.compute_sxr_level_stats_frames semantics
    sls = codecs_v4.compute_sxr_level_stats_frames(
        true_wave, vmask, ch_live, true_wave, vmask, ch_live, n_frames=f_len
    )

    # Simulate v3 asinh FSQ Jensen overshoot: 2.5x amplitude inflation + 0.8V DC offset
    overshot = true_wave * 2.5 + 0.8
    calibrated = vr.calibrate_sxr_waveform_with_level_stats(overshot, sls[:, 0:2], healthy_idx=h_idx)

    # Verify exact per-frame mean & std recovery on live channels
    for f in range(f_len):
        gt_vals = true_wave[f, h_idx, :]
        cal_vals = calibrated[f, h_idx, :]
        assert np.isclose(cal_vals.mean(), gt_vals.mean(), atol=1e-4)
        assert np.isclose(cal_vals.std(), gt_vals.std(), atol=1e-4)

    raw_nrmse = vr._nrmse_arrays(overshot[:, h_idx, :], true_wave[:, h_idx, :])
    cal_nrmse = vr._nrmse_arrays(calibrated[:, h_idx, :], true_wave[:, h_idx, :])
    raw_p99_ratio = float(np.percentile(np.abs(overshot[:, h_idx, :]), 99) / np.percentile(np.abs(true_wave[:, h_idx, :]), 99))
    cal_p99_ratio = float(np.percentile(np.abs(calibrated[:, h_idx, :]), 99) / np.percentile(np.abs(true_wave[:, h_idx, :]), 99))

    assert raw_p99_ratio > 2.2
    assert abs(cal_p99_ratio - 1.0) < 0.02
    assert cal_nrmse < 1e-4 and cal_nrmse < 0.01 * raw_nrmse

    # NaN stats row leaves frame untouched without propagating NaNs
    sls_nan = sls[:, 0:2].copy()
    sls_nan[3, :] = np.nan
    cal_nan = vr.calibrate_sxr_waveform_with_level_stats(overshot, sls_nan, healthy_idx=h_idx)
    assert np.allclose(cal_nan[3], overshot[3])
    assert np.isfinite(cal_nan).all()


def test_rollout_autonomous_eos_halting_stops_generation_early() -> None:
    mods = (
        dynamics_v4.ModalitySpecV4("mirnov_omv", "spectro", 4, 16, None, False),
        dynamics_v4.ModalitySpecV4("efit_scalars", "slowts", 4, 257, 256, True),
    )
    cfg = dynamics_v4.IGNITEv4Config(
        modalities=mods,
        d_model=32,
        depth=1,
        n_heads=4,
        ffn_mult=2,
        dropout=0.0,
        grad_ckpt_mode="none",
        actuator_dim=16,
        act_cross_attn=False,
        use_termination_head=True,
        train_frames=12,
    )
    torch.manual_seed(0)
    model = dynamics_v4.IGNITEv4Model(cfg).eval()

    # Track how many times extend_history_cache is invoked and inject high P(disrupt) at step_f >= 2
    call_counter = {"n": 0}
    orig_extend = model.extend_history_cache

    def _patched_extend(cache, frame_codes, frame_actuators, **kwargs):
        out = orig_extend(cache, frame_codes, frame_actuators, **kwargs)
        step_idx = call_counter["n"]
        call_counter["n"] += 1
        assert out is not None
        b = out["hazard_logits"].shape[0]
        hz = torch.zeros((b, 1, 3), dtype=torch.float32)
        if step_idx >= 2:
            hz[:, :, 2] = 10.0  # P(disrupt) ~ 1.0 -> with hysteresis=2, stops at step_idx=3!
        else:
            hz[:, :, 0] = 10.0  # P(alive) ~ 1.0
        out["hazard_logits"] = hz
        return out

    model.extend_history_cache = _patched_extend  # type: ignore[method-assign]

    k0, n_pred = 3, 8
    seed_codes = {
        "mirnov_omv": torch.randint(0, 16, (1, k0, 4)),
        "efit_scalars": torch.randint(0, 255, (1, k0, 4)),
    }
    acts = torch.zeros((1, k0 + n_pred, cfg.actuator_dim))

    # 1. With stop_on_eos=True, must halt at f_idx = k0 + 3 = 6 after only 4 extend calls!
    res_stop = vr.rollout_v4_samples(
        model,
        seed_codes,
        acts,
        n_predict=n_pred,
        n_seeds=2,
        decode_steps=2,
        stop_on_eos=True,
        eos_tau=0.50,
        eos_hysteresis=2,
    )
    assert res_stop["eos_stop_frame"].tolist() == [k0 + 3, k0 + 3]
    assert call_counter["n"] == 4  # Halted early! Did NOT run remaining 4 frames!
    # Post-EOS frames are frozen to frame k0+3 (no hallucinated post-shot tokens)
    for m_name in ("mirnov_omv", "efit_scalars"):
        c = res_stop["codes"][m_name]
        assert c.shape[1] == k0 + n_pred
        for f_after in range(k0 + 4, k0 + n_pred):
            assert torch.equal(c[:, f_after], c[:, k0 + 3])

    # 2. With stop_on_eos=False, runs all n_pred=8 frames and returns -1
    call_counter["n"] = 0
    res_nostop = vr.rollout_v4_samples(
        model,
        seed_codes,
        acts,
        n_predict=n_pred,
        n_seeds=2,
        decode_steps=2,
        stop_on_eos=False,
    )
    assert res_nostop["eos_stop_frame"].tolist() == [-1, -1]
    assert call_counter["n"] == n_pred


def test_scorecard_calibration_metrics_and_eos_plots(tmp_path: Path) -> None:
    f_len, k0 = 16, 4
    rng = np.random.default_rng(9)
    gt_sxr = 0.5 + 0.3 * rng.normal(size=(f_len, 2, 250))
    raw_sxr = gt_sxr * 2.4 + 0.7
    cal_sxr = gt_sxr + 0.03 * rng.normal(size=(f_len, 2, 250))

    hz_logits = torch.zeros((2, f_len, 3), dtype=torch.float32)
    hz_logits[:, :10, 0] = 6.0
    hz_logits[:, 10:, 2] = 6.0
    ttd_logits = torch.zeros((2, f_len, 3), dtype=torch.float32)
    phase_logits = torch.zeros((2, f_len, 7), dtype=torch.float32)

    dec_seed = {
        "sxr_calibrated": True,
        "slow": {
            "truth": {"summary-ip": np.linspace(5e5, 0.0, f_len)},
            "rollout": {"summary-ip": np.linspace(5e5, 0.0, f_len)},
            "persistence": {"summary-ip": np.full(f_len, 5e5)},
        },
        "fastts": {
            "sxr_upper": {
                "truth": gt_sxr,
                "rollout": cal_sxr,
                "persistence": gt_sxr,
                "truth_raw": gt_sxr,
                "rollout_raw": raw_sxr,
                "healthy_idx": np.array([0, 1], dtype=np.int64),
                "calibrated": True,
            },
            "sxr_lower": {
                "truth": gt_sxr,
                "rollout": cal_sxr,
                "persistence": gt_sxr,
                "truth_raw": gt_sxr,
                "rollout_raw": raw_sxr,
                "healthy_idx": np.array([0, 1], dtype=np.int64),
                "calibrated": True,
            },
        },
        "mirnov": {
            "mirnov_omv": {
                "truth": rng.normal(size=(f_len, 1, 16, 4)),
                "rollout": rng.normal(size=(f_len, 1, 16, 4)),
                "persistence": rng.normal(size=(f_len, 1, 16, 4)),
                "probe_ok": np.array([True]),
            }
        },
        "camera": {
            "present": True,
            "truth_u": rng.uniform(0.0, 1.0, size=(f_len, 16, 16)),
            "rollout_u": rng.uniform(0.0, 1.0, size=(f_len, 16, 16)),
            "frame_valid": np.ones(f_len, dtype=bool),
        },
        "v4_tier1": {},
    }
    rec = {
        "shot": 21516,
        "k0": k0,
        "n_frames": f_len,
        "requested_horizon": 24,
        "t0_s": 0.0,
        "dt_s": 0.005,
        "live_mask": np.ones(f_len, dtype=bool),
        "decoded_seeds": [dec_seed, dec_seed],
        "pred_termination": {
            "phase_logits": phase_logits,
            "hazard_logits": hz_logits,
            "ttd_logits": ttd_logits,
        },
        "gt_termination": {"termination": {"t_eos_s": 0.055, "regime": "disruption_cq"}},
        "stop_on_eos": True,
        "eos_stop_frames": [11, 11],
        "eos_stop_ms": [55.0, 55.0],
        "actuators_edited": None,
    }

    t1_scores = vr.score_v4_tier1_cohort([rec])
    cal_u = t1_scores["sxr_level_calibration"]["sxr_upper"]
    assert cal_u["calibrated_nrmse"] < 0.2 * cal_u["raw_nrmse"]
    assert abs(cal_u["calibrated_p99_ratio"] - 1.0) < abs(cal_u["raw_p99_ratio"] - 1.0)

    fake_bundle = SimpleNamespace(
        model=torch.nn.Linear(4, 4),
        step=2000,
        act_stats=None,
    )
    p1 = vr._plot_v4_shot_1d(rec, fake_bundle, tmp_path / "rollout_1d_21516.png")
    p2 = vr._plot_v4_shot_2d_mirnov(rec, fake_bundle, tmp_path / "rollout_2d_21516.png")
    p3 = vr._plot_v4_shot_camera(rec, fake_bundle, tmp_path / "rollout_camera_21516.png")
    assert p1.is_file() and p1.stat().st_size > 10_000
    assert p2 is not None and p2.is_file() and p2.stat().st_size > 10_000
    assert p3 is not None and p3.is_file() and p3.stat().st_size > 10_000


def test_cli_defaults_enable_sxr_calibration_and_eos_stopping() -> None:
    args = vr.build_parser().parse_args(["--ckpt", "dummy.pt"])
    assert args.calibrate_sxr_level == 1
    assert args.stop_on_eos == 1
    assert args.eos_tau == 0.50
    assert args.eos_hysteresis == 2
