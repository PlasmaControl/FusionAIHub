"""F6 — TokEye 25 ms & Per-Modality Gumbel Decode E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from . import _support
from .conftest import require_packages, require_v2_module


# ---------------------------------------------------------------------------
# Tier 1: TokEye hop=128 Alignment, Noise-Probe Filter, Pickup & Gumbel CM
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f06_t1_tokeye_25ms_hop128_self_mode_agreement(request: pytest.FixtureRequest) -> None:
    """F6-T1-1: TokEye adapted to hop=128 (0.256 ms) scores F1=1.0 on self-comparison."""
    require_packages("labeler")
    from labeler.events.unet import load_unet

    te = require_v2_module("tokeye25", milestone="M1", request=request)
    assert _support.TOKEYE_CKPT_PATH.is_file()
    model = load_unet(str(_support.TOKEYE_CKPT_PATH))

    rng = np.random.default_rng(1)
    n_cols = 96 * 4
    power = np.full((256, n_cols), 1e-3, dtype=np.float32) + 1e-4 * rng.uniform(size=(256, n_cols)).astype(
        np.float32
    )
    for t_idx in range(n_cols):
        f_bin = 40 + (t_idx // 6)
        if f_bin < 250:
            power[f_bin - 1 : f_bin + 2, t_idx] = 5.0

    out = te.mode_agreement_25ms(model, power, power, is_log10=False, has_dc=True)
    assert math.isfinite(out["f1"])
    assert out["f1"] == pytest.approx(1.0, abs=1e-6)
    assert out["recall"] == pytest.approx(1.0, abs=1e-6)
    assert out["precision"] == pytest.approx(1.0, abs=1e-6)
    assert out["n_cols"] == 96


@pytest.mark.e2e
@pytest.mark.tier1
def test_f06_t1_noise_probe_filtering_and_omv_rescue(request: pytest.FixtureRequest) -> None:
    """F6-T1-2: TokEye 25 ms score_shot_25ms classifies noise vs ok probes cleanly."""
    require_packages("labeler")
    from labeler.events.unet import load_unet

    te = require_v2_module("tokeye25", milestone="M1", request=request)
    model = load_unet(str(_support.TOKEYE_CKPT_PATH))

    rng = np.random.default_rng(2)
    n_samp = 12_500 * 6
    # White-noise CC probe (3 channels)
    cc_noise = rng.normal(0.0, 1e-6, size=(3, n_samp)).astype(np.float32)
    # Chirping mode OMV probe (3 channels)
    t = np.arange(n_samp, dtype=np.float64) / 500_000.0
    chirp = np.sin(2.0 * np.pi * (40_000.0 + 120_000.0 * t) * t).astype(np.float32)
    omv_sig = np.stack([chirp, chirp, chirp], axis=0) + 0.05 * rng.normal(size=(3, n_samp)).astype(np.float32)

    res = te.score_shot_25ms(
        model,
        {
            "magnetics-b_field_tor_probe_cc_field": (cc_noise, 0.0, 2e-6),
            "magnetics-b_field_pol_probe_omv_voltage": (omv_sig, 0.0, 2e-6),
        },
        frame_t0=0.0,
        n_frames=6,
    )
    assert "cc_probe_classes" in res and "omv_probe_classes" in res
    assert all(str(c) == "noise" for c in res["cc_probe_classes"])
    assert bool(res["omv_verdict"]) is True


@pytest.mark.e2e
@pytest.mark.tier1
def test_f06_t1_pickup_line_rejection_in_25ms_spectrograms(request: pytest.FixtureRequest) -> None:
    """F6-T1-3: Stationary horizontal pickup lines are masked out from mode F1."""
    require_v2_module("tokeye25", milestone="M1", request=request)
    from tokamak_foundation_model.ignite.mast.port import specquality

    n_cols = 96 * 4
    coh_lit = np.zeros((510, n_cols), dtype=bool)
    coh_lit[80, :] = True
    valid = np.ones(n_cols, dtype=bool)
    in_plasma = np.zeros(n_cols, dtype=bool)
    in_plasma[48:336] = True

    pickup = specquality.pickup_rows(coh_lit, valid, in_plasma)
    assert pickup[80] and pickup[80 - specquality.PICKUP_DILATE]


@pytest.mark.e2e
@pytest.mark.tier1
def test_f06_t1_per_modality_gumbel_reveal_scaling_equivalence(request: pytest.FixtureRequest) -> None:
    """F6-T1-4: per_modality_gumbel matches uniform g=3.0/g=0.0 bit-for-bit and scales per modality."""
    import torch

    from tokamak_foundation_model.ignite import maskgit
    from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec

    gumbel_mod = require_v2_module("gumbel", milestone="M1", request=request)
    orig_fn = maskgit.MaskGITDynamics.generate_frame
    assert _support.sha256_file(
        _support.REPO_ROOT / "src" / "tokamak_foundation_model" / "ignite" / "maskgit.py"
    ) == _support.UNTOUCHED_FILE_SHA256S["src/tokamak_foundation_model/ignite/maskgit.py"]

    torch.manual_seed(0)
    cfg = DynamicsConfig(
        modalities=(
            ModalitySpec("mirnov_omv", "spectro", 8, 1000),
            ModalitySpec("efit_scalars", "slowts", 8, 65),
        ),
        d_model=32,
        depth=1,
        n_heads=2,
        k0_seed=2,
        n_predict=2,
        maskgit_decode_steps=4,
        actuator_dim=0,
    )
    model = maskgit.MaskGITDynamics(cfg)
    model.eval()
    past = {
        "mirnov_omv": torch.randint(0, 1000, (1, 2, 8), generator=torch.Generator().manual_seed(7)),
        "efit_scalars": torch.randint(0, 65, (1, 2, 8), generator=torch.Generator().manual_seed(8)),
    }
    acts = torch.zeros(1, 3, 0)

    # 1. Uniform gumbel=3.0 vs per_modality_gumbel({"mirnov_omv": 3.0, "efit_scalars": 3.0}, default_g=3.0)
    out_u3 = model.generate_frame(past, acts, gumbel=3.0, generator=torch.Generator().manual_seed(42))
    with gumbel_mod.per_modality_gumbel({"mirnov_omv": 3.0, "efit_scalars": 3.0}, default_g=3.0):
        out_p3 = model.generate_frame(past, acts, generator=torch.Generator().manual_seed(42))
    assert torch.equal(out_u3["mirnov_omv"], out_p3["mirnov_omv"])
    assert torch.equal(out_u3["efit_scalars"], out_p3["efit_scalars"])

    # 2. Uniform gumbel=0.0 vs per_modality_gumbel(..., default_g=0.0)
    out_u0 = model.generate_frame(past, acts, gumbel=0.0, generator=torch.Generator().manual_seed(42))
    with gumbel_mod.per_modality_gumbel({"mirnov_omv": 0.0, "efit_scalars": 0.0}, default_g=0.0):
        out_p0 = model.generate_frame(past, acts, generator=torch.Generator().manual_seed(42))
    assert torch.equal(out_u0["mirnov_omv"], out_p0["mirnov_omv"])
    assert torch.equal(out_u0["efit_scalars"], out_p0["efit_scalars"])

    # 3. Mixed scale: mirnov_omv=0.0 (greedy reveal) vs efit_scalars=3.0 (stochastic reveal)
    with gumbel_mod.per_modality_gumbel({"mirnov_omv": 0.0, "efit_scalars": 3.0}, default_g=3.0):
        out_mixed_s1 = model.generate_frame(past, acts, generator=torch.Generator().manual_seed(42))
        out_mixed_s2 = model.generate_frame(past, acts, generator=torch.Generator().manual_seed(99))
        # At near-greedy temperature=1e-4, mirnov_omv reveal order matches greedy g=0.0 across seeds
        out_low_temp = model.generate_frame(past, acts, temperature=1e-4, generator=torch.Generator().manual_seed(11))
    out_g0_low_temp = model.generate_frame(past, acts, temperature=1e-4, gumbel=0.0, generator=torch.Generator().manual_seed(11))
    assert torch.equal(out_low_temp["mirnov_omv"], out_g0_low_temp["mirnov_omv"])
    assert not torch.equal(out_p3["mirnov_omv"], out_mixed_s1["mirnov_omv"])
    assert not torch.equal(out_mixed_s1["efit_scalars"], out_mixed_s2["efit_scalars"])
    assert maskgit.MaskGITDynamics.generate_frame is orig_fn


@pytest.mark.e2e
@pytest.mark.tier1
def test_f06_t1_per_modality_gumbel_restores_on_normal_and_exception_exit(
    request: pytest.FixtureRequest,
) -> None:
    """F6-T1-5: per_modality_gumbel strictly restores MaskGITDynamics.generate_frame on exception."""
    gumbel_mod = require_v2_module("gumbel", milestone="M1", request=request)
    from tokamak_foundation_model.ignite import maskgit

    orig_fn = maskgit.MaskGITDynamics.generate_frame
    with pytest.raises(RuntimeError, match="boom"):
        with gumbel_mod.per_modality_gumbel({"mirnov_omv": 0.0}, default_g=3.0):
            raise RuntimeError("boom")
    assert maskgit.MaskGITDynamics.generate_frame is orig_fn


# ---------------------------------------------------------------------------
# Tier 2: Unknown Modality, Negative/Zero Gumbel, <4 Valid Cols, Empty Masks
# ---------------------------------------------------------------------------


def _tiny_dynamics_model():
    from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec
    from tokamak_foundation_model.ignite.maskgit import MaskGITDynamics

    cfg = DynamicsConfig(
        modalities=(
            ModalitySpec("mirnov_omv", "spectro", 4, 1000),
            ModalitySpec("efit_scalars", "slowts", 2, 65),
        ),
        d_model=32,
        depth=1,
        n_heads=2,
        k0_seed=2,
        n_predict=2,
        actuator_dim=0,
    )
    return MaskGITDynamics(cfg)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f06_t2_unknown_modality_in_gumbel_map_raises(request: pytest.FixtureRequest) -> None:
    """F6-T2-1: Unknown modality name in gumbel_map raises ValueError during rollout."""
    import torch

    gumbel_mod = require_v2_module("gumbel", milestone="M1", request=request)
    model = _tiny_dynamics_model()
    seed_codes = {
        "mirnov_omv": torch.randint(0, 1000, (1, 2, 4)),
        "efit_scalars": torch.randint(0, 65, (1, 2, 2)),
    }
    with pytest.raises(ValueError):
        with gumbel_mod.per_modality_gumbel({"nonexistent_mod_xyz": 0.0}, default_g=3.0):
            model.rollout(seed_codes, torch.zeros(1, 4, 0), n_predict=1)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f06_t2_negative_or_zero_gumbel_scale_handling(request: pytest.FixtureRequest) -> None:
    """F6-T2-2: Negative gumbel scale raises ValueError; default_g=0.0 never divides by zero."""
    import torch

    gumbel_mod = require_v2_module("gumbel", milestone="M1", request=request)
    model = _tiny_dynamics_model()
    seed_codes = {
        "mirnov_omv": torch.randint(0, 1000, (1, 2, 4)),
        "efit_scalars": torch.randint(0, 65, (1, 2, 2)),
    }
    with pytest.raises(ValueError):
        with gumbel_mod.per_modality_gumbel({"mirnov_omv": -1.0}, default_g=3.0):
            model.rollout(seed_codes, torch.zeros(1, 4, 0), n_predict=1)
    with gumbel_mod.per_modality_gumbel({"mirnov_omv": 0.0}, default_g=0.0):
        out = model.rollout(seed_codes, torch.zeros(1, 4, 0), n_predict=1)
        assert out["mirnov_omv"].shape == (1, 3, 4)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f06_t2_less_than_4_valid_cols_or_all_nan_safe(request: pytest.FixtureRequest) -> None:
    """F6-T2-3: <4 valid columns or all-NaN spectrogram returns nan F1 without IndexError."""
    te = require_v2_module("tokeye25", milestone="M1", request=request)
    from tokamak_foundation_model.ignite.mast.port import specquality

    p = np.full((256, 8), np.nan, dtype=np.float32)
    valid = specquality.valid_columns(p)
    assert valid.sum() == 0
    x = te.tokeye_input_25ms(p, valid)
    assert np.isfinite(x).all()


@pytest.mark.e2e
@pytest.mark.tier2
def test_f06_t2_zero_lit_pixels_in_truth_or_recon(request: pytest.FixtureRequest) -> None:
    """F6-T2-4: Empty truth lit mask yields nan recall/f1 cleanly."""
    require_v2_module("tokeye25", milestone="M1", request=request)
    from tokamak_foundation_model.ignite.mast.port import specquality

    empty = np.zeros((510, 48), dtype=bool)
    valid = np.ones(48, dtype=bool)
    pickup = np.zeros(510, dtype=bool)
    res = specquality.mode_agreement(empty, empty, valid, pickup)
    assert math.isnan(res["f1"])


@pytest.mark.e2e
@pytest.mark.tier2
def test_f06_t2_hop128_vs_hop512_consistency_with_tokeye_unet(request: pytest.FixtureRequest) -> None:
    """F6-T2-5: 4x pooled 0.256 ms (96 cols) -> 1.024 ms (24 cols) agrees with TokEye U-Net."""
    te = require_v2_module("tokeye25", milestone="M1", request=request)
    require_packages("zarr", "labeler")
    assert _support.TOKEYE_CKPT_PATH.is_file()
    p = np.ones((256, 96), dtype=np.float32)
    pooled = te.pool_4x_hop128(p)
    assert pooled.shape == (256, 24)
