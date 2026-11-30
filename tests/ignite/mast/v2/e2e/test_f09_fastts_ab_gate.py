"""F9 — D-alpha & SXR Head-to-Head Gate (Arm A vs Arm B) E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import numpy as np
import pytest

from . import _support
from .conftest import require_v2_artifact, require_v2_module, require_v2_script


# ---------------------------------------------------------------------------
# Tier 1: Arm A vs Arm B Configs, Held-Out Evaluation, Deterministic Winner
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f09_t1_arm_a_envelope_gain_shape_patchgan_contract(request: pytest.FixtureRequest) -> None:
    """F9-T1-1: Mode (A) FastTSCodecConfig builds envelope + gain_shape + consistency + Env1DPatchGAN."""
    import torch

    from tokamak_foundation_model.ignite.config import FastTSCodecConfig
    from tokamak_foundation_model.ignite.fastts_codec import FastTSCodec
    from tokamak_foundation_model.ignite.fastts_discriminator import Env1DPatchGAN

    require_v2_script("v2_train_fastts_gate.py", milestone="M2", request=request)
    cfg_a = FastTSCodecConfig(
        target="envelope",
        channels=3,
        env_bins=10,
        patch_e=1,
        pool=125,
        gain_shape=True,
        gain_tokens=1,
        consistency_weight=1.0,
        adversarial_weight=1.0,
    )
    assert cfg_a.codebook_size == 1000
    assert 5 <= cfg_a.n_tok <= 25
    codec = FastTSCodec(cfg_a)
    disc = Env1DPatchGAN(cfg_a)
    x_env = torch.randn(2, 3, 10)
    x_env_shift = torch.randn(2, 3, 10)
    out = codec(x_env)
    assert out["recon"].shape == (2, 3, 10)
    assert out["codes"].shape == (2, 10, 4)
    assert "gain_pred" in out and torch.isfinite(out["gain_pred"]).all()
    assert torch.isfinite(out["recon"]).all()
    scores = disc(out["recon"])
    assert len(scores) >= 1 and all(torch.isfinite(s).all() for s in scores)
    losses = codec.generator_losses(x_env, x_env_shift, disc, cfg_a, step=0)
    assert torch.isfinite(losses["total"]) and torch.isfinite(losses["consistency"])


@pytest.mark.e2e
@pytest.mark.tier1
def test_f09_t1_arm_b_raw_conv_stem_nrmse_ssim_patchgan_contract(request: pytest.FixtureRequest) -> None:
    """F9-T1-2: Mode (B) builds raw + conv-stem + nrmse + 1D SSIM (SSIM_WIN_50KHZ) + PatchGAN."""
    import torch

    from tokamak_foundation_model.ignite.config import fastts_raw_config
    from tokamak_foundation_model.ignite.fastts_codec import FastTSCodec

    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    require_v2_script("v2_train_fastts_gate.py", milestone="M2", request=request)
    cfg_b = fastts_raw_config(
        channels=3,
        window=1250,
        patch_w=50,
        stem_layers=2,
        recon_loss="nrmse",
        ssim_weight=1.0,
        ssim_win=int(im.SSIM_WIN_50KHZ),
        adversarial_weight=0.5,
        fm_weight=0.5,
    )
    assert cfg_b.target == "raw"
    assert cfg_b.gain_shape is False
    assert cfg_b.n_tok == 25 and cfg_b.codebook_size == 1000
    assert cfg_b.ssim_win == int(im.SSIM_WIN_50KHZ)
    codec = FastTSCodec(cfg_b)
    x = torch.randn(2, 3, 1250)
    out = codec(x)
    assert out["recon"].shape == (2, 3, 1250)
    assert out["codes"].shape == (2, 25, 4)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f09_t1_head_to_head_gate_evaluates_both_arms_on_same_val_set(
    request: pytest.FixtureRequest,
) -> None:
    """F9-T1-3: Gate comparison artifact reports Arm A and Arm B metrics for dalpha/sxr_upper/sxr_lower."""
    gate_json = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "eval" / "fastts_ab_gate.json",
            _support.V2_STORAGE_ROOT / "eval" / "phase_a_gate.json",
            _support.V2_STORAGE_ROOT / "phase_a_report.json",
        ]
    )
    if gate_json is None:
        require_v2_artifact("eval/fastts_ab_gate.json", milestone="M2", request=request)
    doc = _support.read_json(gate_json)
    for mod in ("dalpha", "sxr_upper", "sxr_lower"):
        section = doc.get(mod) or doc.get("fastts_gate", {}).get(mod)
        assert section is not None, f"Missing FastTS A/B gate entry for {mod!r}"
        assert "arm_a" in section or "A" in section
        assert "arm_b" in section or "B" in section


@pytest.mark.e2e
@pytest.mark.tier1
def test_f09_t1_winner_selection_reproducible_and_loadable(request: pytest.FixtureRequest) -> None:
    """F9-T1-4: Selected winner ('A' or 'B') for each 50 kHz modality has existing checkpoint."""
    gate_json = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "eval" / "fastts_ab_gate.json",
            _support.V2_STORAGE_ROOT / "eval" / "phase_a_gate.json",
            _support.V2_STORAGE_ROOT / "phase_a_report.json",
        ]
    )
    if gate_json is None:
        require_v2_artifact("eval/fastts_ab_gate.json", milestone="M2", request=request)
    doc = _support.read_json(gate_json)
    for mod in ("dalpha", "sxr_upper", "sxr_lower"):
        section = doc.get(mod) or doc.get("fastts_gate", {}).get(mod)
        winner = section.get("winner")
        assert winner in ("A", "B", "arm_a", "arm_b")
        ckpt = section.get("winner_ckpt") or section.get("checkpoint")
        assert ckpt, f"Missing winner_ckpt/checkpoint path for {mod!r} in {gate_json}"
        assert _support.REPO_ROOT.joinpath(ckpt).exists() or _support.V2_STORAGE_ROOT.joinpath(ckpt).exists()


@pytest.mark.e2e
@pytest.mark.tier1
def test_f09_t1_mode_b_50khz_sxr_18ch_shape_contract(request: pytest.FixtureRequest) -> None:
    """F9-T1-5: 18-ch SXR Mode B config (W=1250, patch_w=125) produces 10 tokens."""
    import torch

    from tokamak_foundation_model.ignite.config import fastts_raw_config
    from tokamak_foundation_model.ignite.fastts_codec import FastTSCodec

    require_v2_script("v2_train_fastts_gate.py", milestone="M2", request=request)
    cfg = fastts_raw_config(channels=18, window=1250, patch_w=125)
    assert cfg.n_tok == 10
    codec = FastTSCodec(cfg)
    x = torch.randn(2, 18, 1250)
    out = codec(x)
    assert out["recon"].shape == (2, 18, 1250)
    assert out["codes"].shape == (2, 10, 4)


# ---------------------------------------------------------------------------
# Tier 2: Config Guards, Divisibility, Missing SXR, SSIM_WIN_50KHZ Match
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f09_t2_mode_b_forbids_gain_shape_true() -> None:
    """F9-T2-1: FastTSCodecConfig(target='raw', gain_shape=True) raises ValueError."""
    from tokamak_foundation_model.ignite.config import FastTSCodecConfig

    with pytest.raises(ValueError, match="gain_shape"):
        FastTSCodecConfig(target="raw", gain_shape=True, window=1250, patch_w=50)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f09_t2_mode_b_enforces_adversarial_and_ssim_weights(request: pytest.FixtureRequest) -> None:
    """F9-T2-2: v2 Mode B config builder enforces adversarial_weight > 0 and ssim_weight > 0."""
    pa = require_v2_module("phase_a_codecs", milestone="M2", request=request)
    cfg_ok = pa.build_fastts_mode_b_config(modality="dalpha")
    assert cfg_ok.adversarial_weight > 0.0 and cfg_ok.ssim_weight > 0.0
    with pytest.raises(ValueError):
        pa.build_fastts_mode_b_config(modality="dalpha", adversarial_weight=0.0)
    with pytest.raises(ValueError):
        pa.build_fastts_mode_b_config(modality="dalpha", ssim_weight=0.0)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f09_t2_1250_not_divisible_by_patch_w_rejected() -> None:
    """F9-T2-3: FastTSCodecConfig rejects window=1250 with non-divisible patch_w=64."""
    from tokamak_foundation_model.ignite.config import FastTSCodecConfig

    with pytest.raises(AssertionError):
        FastTSCodecConfig(target="raw", window=1250, patch_w=64)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f09_t2_missing_sxr_or_nan_padded_frame_safe(request: pytest.FixtureRequest) -> None:
    """F9-T2-4: Missing SXR in shot 11766 or NaNs in 50 kHz frame handled without NaN loss."""
    fastts_data = require_v2_module("fastts_data", milestone="M1", request=request)
    res = fastts_data.load_fastts_shot(
        _support.SHOT_NO_ANB_NO_MIRNOV,
        "sxr_upper",
        cache_v1_root=_support.CACHE_V1_ROOT,
    )
    assert res is None or res[0].shape[0] == 18
    # Partial-NaN frame slicing stays finite
    vals = np.ones((3, 2500), dtype=np.float32)
    vals[:, :200] = np.nan
    frames, vmask = fastts_data.extract_fastts_frames(vals, sig_t0=0.0, sig_dt=2e-5, window_t0=0.0, n_frames=2)
    assert np.isfinite(frames).all()
    assert not vmask[0, 0, 0]


@pytest.mark.e2e
@pytest.mark.tier2
def test_f09_t2_ssim_win_50khz_matches_impulse_metrics(request: pytest.FixtureRequest) -> None:
    """F9-T2-5: Mode B ssim_win equals impulse_metrics.SSIM_WIN_50KHZ (not stale 10 kHz 17)."""
    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    fd = require_v2_module("fastts_data", milestone="M1", request=request)
    assert int(im.SSIM_WIN_50KHZ) != 17
    cfg = fd.default_fastts_config_25ms("dalpha", mode="raw")
    assert cfg.ssim_win == int(im.SSIM_WIN_50KHZ)
    require_v2_script("v2_train_fastts_gate.py", milestone="M2", request=request)
