"""F7 — Mirnov Phase-A SpectroCodecs E2E Tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import numpy as np
import pytest

from . import _support
from .conftest import require_packages, require_v2_artifact, require_v2_module, require_v2_script


def _find_spectro_ckpt(probe: str) -> str | None:
    candidates = [
        _support.V2_STORAGE_ROOT / "codecs" / f"mirnov_{probe}" / "best.pt",
        _support.V2_STORAGE_ROOT / "codecs" / f"mirnov_{probe}" / "codec_final.pt",
        _support.V2_STORAGE_ROOT / "codecs" / f"spectro_{probe}" / "best.pt",
        _support.V2_STORAGE_ROOT / "codecs" / f"{probe}" / "best.pt",
    ]
    found = _support.find_first_existing(candidates)
    return str(found) if found is not None else None


# ---------------------------------------------------------------------------
# Tier 1: Separate OMV/CC Configs, MultiScaleGAN, Shape/Code Range & Gate
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f07_t1_separate_omv_cc_spectro_configs_and_vocab(request: pytest.FixtureRequest) -> None:
    """F7-T1-1: Separate mirnov_omv & mirnov_cc SpectroCodecConfig use shipped DIII-D v4 recipe (3,256,96), 192 tok."""
    import torch

    from tokamak_foundation_model.ignite.config import SpectroCodecConfig

    require_v2_script("v2_train_spectro.py", milestone="M2", request=request)
    for probe in ("omv", "cc"):
        ckpt_path = _find_spectro_ckpt(probe)
        if ckpt_path is None:
            require_v2_artifact(f"codecs/mirnov_{probe}/best.pt", milestone="M2", request=request)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("cfg") or ckpt.get("config")
        if isinstance(cfg, dict):
            cfg = SpectroCodecConfig(**{k: v for k, v in cfg.items() if k in SpectroCodecConfig.__dataclass_fields__})
        # Exact MAST (3, 256, 96) geometry -> 64 x 3 = 192 tokens, never band-pooled
        assert cfg.channels == 3
        assert cfg.freq_bins == 256
        assert cfg.time_frames == 96
        assert cfg.stft_n_fft == 512
        assert cfg.stft_hop == 128
        assert cfg.band_pool == 0
        assert cfg.patch_f == 4
        assert cfg.patch_t == 32
        assert cfg.n_tok == 192
        assert cfg.channel_groups == 1
        assert list(cfg.fsq_levels) == [8, 5, 5, 5]
        assert cfg.codebook_size == 1000
        # Transformer + 6-conv dilated refinement head
        assert cfg.d_model == 256
        assert cfg.enc_depth == 6
        assert cfg.dec_depth == 6
        assert cfg.heads == 8
        assert cfg.refine_depth == 6
        assert cfg.refine_hidden == 64
        assert cfg.refine_dilated is True
        # Normalization
        assert cfg.logpow_standardize is True
        assert cfg.logpow_std_floor == pytest.approx(0.25)
        assert cfg.input_instance_norm is False
        # Closed negatives strictly disabled
        assert cfg.consistency_weight == pytest.approx(0.0)
        assert cfg.target_time_smooth == 0
        assert cfg.peak_weight == pytest.approx(0.0)
        assert cfg.freq_grad_weight == pytest.approx(0.0)
        assert cfg.gain_shape is False
        # Shipped DIII-D v4 reconstruction, multi-scale GAN, and entropy losses
        assert cfg.pixel_anchor_weight == pytest.approx(5.0)
        assert cfg.multiscale_recon_weight == pytest.approx(2.0)
        assert tuple(cfg.multiscale_recon_scales) == (1, 2, 4)
        assert cfg.ms_ssim_weight == pytest.approx(20.0)
        assert tuple(cfg.ms_ssim_scales) == (1, 2, 4)
        assert cfg.discriminator == "multiscale"
        assert cfg.adversarial_weight == pytest.approx(0.2)
        assert cfg.fm_weight == pytest.approx(1.0)
        assert cfg.adv_warmup_steps == 1500
        assert cfg.disc_update_every == 2
        assert cfg.entropy_weight == pytest.approx(1.0)
        assert cfg.joint_entropy_weight == pytest.approx(1.0)
        assert cfg.mask_missing is True


@pytest.mark.e2e
@pytest.mark.tier1
def test_f07_t1_shipped_v4_multiscale_refine_and_losses_wired(request: pytest.FixtureRequest) -> None:
    """F7-T1-2: Shipped DIII-D v4 config (4x32, refine_depth=6, ms_ssim=20, MultiScaleSpectroGAN) runs cleanly."""
    import torch

    from tokamak_foundation_model.ignite.codec import SpectroCodec
    from tokamak_foundation_model.ignite.config import SpectroCodecConfig
    from tokamak_foundation_model.ignite.discriminator import MultiScaleSpectroGAN

    require_v2_script("v2_train_spectro.py", milestone="M2", request=request)
    cfg = SpectroCodecConfig(
        channels=3,
        freq_bins=256,
        time_frames=96,
        band_pool=0,
        patch_f=4,
        patch_t=32,
        stft_n_fft=512,
        stft_hop=128,
        fsq_levels=[8, 5, 5, 5],
        d_model=256,
        enc_depth=6,
        dec_depth=6,
        heads=8,
        refine_depth=6,
        refine_hidden=64,
        refine_dilated=True,
        logpow_standardize=True,
        logpow_std_floor=0.25,
        input_instance_norm=False,
        consistency_weight=0.0,
        target_time_smooth=0,
        peak_weight=0.0,
        freq_grad_weight=0.0,
        gain_shape=False,
        pixel_anchor_weight=5.0,
        multiscale_recon_weight=2.0,
        multiscale_recon_scales=(1, 2, 4),
        ms_ssim_weight=20.0,
        ms_ssim_scales=(1, 2, 4),
        discriminator="multiscale",
        adversarial_weight=0.2,
        fm_weight=1.0,
        adv_warmup_steps=1500,
        disc_update_every=2,
        entropy_weight=1.0,
        joint_entropy_weight=1.0,
        mask_missing=True,
    )
    assert cfg.n_tok == 192 and cfg.codebook_size == 1000
    codec = SpectroCodec(cfg)
    disc = MultiScaleSpectroGAN(cfg)
    assert codec.decoder.refine is not None
    x = torch.randn(2, 3, 256, 96)
    out = codec(x)
    assert isinstance(out, dict)
    assert "gain_pred" not in out
    recon = out["recon"]
    codes = out["codes"]
    assert recon.shape == (2, 3, 256, 96)
    assert codes.shape == (2, 192, 4)
    assert torch.isfinite(recon).all()

    losses = codec.generator_losses(x, x, disc, cfg, step=0)
    for k in ("total", "pixel", "multiscale", "ms_ssim", "feature_matching", "entropy", "adversarial", "consistency"):
        assert k in losses and torch.isfinite(losses[k]), f"Expected finite {k!r} loss"
    assert float(losses["peak"].detach()) == pytest.approx(0.0)
    assert float(losses["gain"].detach()) == pytest.approx(0.0)
    assert float(losses["freq_grad"].detach()) == pytest.approx(0.0)
    expected_warmup_total = (
        cfg.pixel_anchor_weight * losses["pixel"]
        + cfg.fm_weight * losses["feature_matching"]
        + cfg.multiscale_recon_weight * losses["multiscale"]
        + cfg.ms_ssim_weight * losses["ms_ssim"]
        + cfg.entropy_weight * losses["entropy"]
    )
    assert torch.allclose(losses["total"], expected_warmup_total, atol=1e-5)


@pytest.mark.e2e
@pytest.mark.tier1
def test_f07_t1_trained_mirnov_encode_decode_shape_and_code_range(request: pytest.FixtureRequest) -> None:
    """F7-T1-3: Trained mirnov_omv & mirnov_cc codecs encode (B,3,256,96) -> codes in [0,999] -> recon."""
    import torch

    from tokamak_foundation_model.ignite.codec import SpectroCodec
    from tokamak_foundation_model.ignite.config import SpectroCodecConfig

    require_v2_script("v2_train_spectro.py", milestone="M2", request=request)
    for probe in ("omv", "cc"):
        ckpt_path = _find_spectro_ckpt(probe)
        if ckpt_path is None:
            require_v2_artifact(f"codecs/mirnov_{probe}/best.pt", milestone="M2", request=request)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("cfg") or ckpt.get("config")
        if isinstance(cfg, dict):
            cfg = SpectroCodecConfig(**{k: v for k, v in cfg.items() if k in SpectroCodecConfig.__dataclass_fields__})
        codec = SpectroCodec(cfg)
        state = ckpt.get("codec") or ckpt.get("model") or ckpt.get("state_dict")
        codec.load_state_dict(state, strict=False)
        codec.eval()
        x = torch.randn(2, 3, 256, 96)
        with torch.no_grad():
            out = codec(x)
            recon = out["recon"] if isinstance(out, dict) else out[0]
            codes = out["codes"] if isinstance(out, dict) else out[1]
        assert recon.shape == (2, 3, 256, 96) and torch.isfinite(recon).all()
        assert codes.shape == (2, cfg.n_tok, len(cfg.fsq_levels))
        assert codes.shape == (2, 192, 4)
        assert codes.dtype == torch.int64
        flat_idx = torch.zeros(codes.shape[:-1], dtype=torch.int64, device=codes.device)
        stride = 1
        for d, lvl in enumerate(cfg.fsq_levels):
            lvl_i = int(lvl)
            assert int(codes[..., d].min()) >= 0
            assert int(codes[..., d].max()) < lvl_i
            flat_idx = flat_idx + codes[..., d] * stride
            stride *= lvl_i
        assert stride == int(cfg.codebook_size) == 1000
        assert int(flat_idx.min()) >= 0 and int(flat_idx.max()) < 1000
        assert int(torch.unique(flat_idx).numel()) >= 2


@pytest.mark.e2e
@pytest.mark.tier1
def test_f07_t1_phase_a_gate_targets_for_mirnov_codecs(request: pytest.FixtureRequest) -> None:
    """F7-T1-4: Phase-A gate metrics for mirnov_omv & mirnov_cc explicitly pass stability/collapse/corr/nrmse."""
    import math

    gate_path = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "codecs" / "mirnov_omv" / "gate.json",
            _support.V2_STORAGE_ROOT / "eval" / "phase_a_gate.json",
            _support.V2_STORAGE_ROOT / "phase_a_report.json",
        ]
    )
    if gate_path is None:
        require_v2_artifact("codecs/mirnov_omv/gate.json", milestone="M2", request=request)
    doc = _support.read_json(gate_path)
    codecs_section = doc.get("codecs", {})
    for mod in ("mirnov_omv", "mirnov_cc"):
        entry = doc.get(mod) if mod in doc else codecs_section.get(mod)
        if entry is None:
            per_mod_gate = _support.V2_STORAGE_ROOT / "codecs" / mod / "gate.json"
            if per_mod_gate.is_file():
                per_doc = _support.read_json(per_mod_gate)
                entry = per_doc.get(mod, per_doc)
        assert isinstance(entry, dict) and len(entry) > 0, f"Missing gate metrics entry for {mod!r} in {gate_path}"
        for req_key in ("stability", "collapsed", "n_distinct_codes", "envelope_corr", "spec_nrmse"):
            assert req_key in entry, f"Missing required metric {req_key!r} for {mod!r} in {gate_path}"
        stability = float(entry["stability"])
        assert math.isfinite(stability) and 0.0 <= stability <= 1.0
        assert entry["collapsed"] is False
        assert int(entry["n_distinct_codes"]) >= 8
        assert float(entry["envelope_corr"]) > 0.5
        assert math.isfinite(float(entry["spec_nrmse"])) and float(entry["spec_nrmse"]) < 1.0


@pytest.mark.e2e
@pytest.mark.tier1
def test_f07_t1_cc_scale_invariance_no_floor_collapse(request: pytest.FixtureRequest) -> None:
    """F7-T1-5: Shot 23403 CC (~1e-7..1e-5 T) standardized log-power avoids -10.0 floor collapse."""
    require_packages("zarr")
    import zarr

    mirnov_data = require_v2_module("mirnov_data", milestone="M1", request=request)
    grp = zarr.open_group(str(_support.TOKAMARK_V1_ROOT / f"{_support.SHOT_FULL}.zarr"), mode="r")
    cc = np.asarray(grp["magnetics"]["b_field_tor_probe_cc_field"][:], dtype=np.float32)
    stats = mirnov_data.fit_mirnov_norm_stats([_support.SHOT_FULL], "mirnov_cc", max_shots=1, windows_per_shot=4)
    cfg = mirnov_data.apply_mirnov_norm_stats(mirnov_data.default_mirnov_spectro_config("mirnov_cc"), stats)
    mid = cc.shape[1] // 2
    raw_win = np.where(np.isfinite(cc[:, mid : mid + 12_500]), cc[:, mid : mid + 12_500], 0.0).astype(np.float32)
    spec, _ = mirnov_data.mirnov_stft_25ms(raw_win, None, cfg)
    assert float(spec.std()) > 0.1, f"CC spectrogram collapsed to flat floor (std={float(spec.std()):.4f})"


# ---------------------------------------------------------------------------
# Tier 2: Config Validation, Probe Independence, Channel Masking, Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f07_t2_invalid_gain_tokens_or_channel_groups_rejected() -> None:
    """F7-T2-1: SpectroCodecConfig rejects non-divisible patch_f, invalid gain_tokens, or channel_groups > 1."""
    from tokamak_foundation_model.ignite.config import SpectroCodecConfig

    with pytest.raises(AssertionError):
        SpectroCodecConfig(freq_bins=256, time_frames=96, patch_f=5, patch_t=32)
    with pytest.raises(AssertionError):
        SpectroCodecConfig(freq_bins=256, time_frames=96, gain_shape=True, gain_tokens=15)
    with pytest.raises(AssertionError):
        SpectroCodecConfig(channels=4, freq_bins=256, time_frames=96, channel_groups=2, gain_shape=True)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f07_t2_cross_probe_independence_cc_only_shot_11789(request: pytest.FixtureRequest) -> None:
    """F7-T2-2: mirnov_cc loads shot 11789 cleanly even when mirnov_omv is absent."""
    require_packages("zarr")
    mirnov_data = require_v2_module("mirnov_data", milestone="M1", request=request)
    assert mirnov_data.load_raw_mirnov_zarr(_support.SHOT_CC_ONLY, "mirnov_cc") is not None
    assert mirnov_data.load_raw_mirnov_zarr(_support.SHOT_CC_ONLY, "mirnov_omv") is None


@pytest.mark.e2e
@pytest.mark.tier2
def test_f07_t2_masked_probe_channel_finite_losses(request: pytest.FixtureRequest) -> None:
    """F7-T2-3: SpectroCodec.generator_losses remains finite with valid gradients when a probe channel is masked."""
    import torch

    from tokamak_foundation_model.ignite.codec import SpectroCodec
    from tokamak_foundation_model.ignite.config import SpectroCodecConfig
    from tokamak_foundation_model.ignite.discriminator import MultiScaleSpectroGAN

    require_v2_script("v2_train_spectro.py", milestone="M2", request=request)
    cfg = SpectroCodecConfig(
        channels=3,
        freq_bins=256,
        time_frames=96,
        band_pool=0,
        patch_f=4,
        patch_t=32,
        stft_n_fft=512,
        stft_hop=128,
        refine_depth=6,
        refine_hidden=64,
        refine_dilated=True,
        logpow_standardize=True,
        logpow_std_floor=0.25,
        input_instance_norm=False,
        consistency_weight=0.0,
        target_time_smooth=0,
        peak_weight=0.0,
        freq_grad_weight=0.0,
        gain_shape=False,
        pixel_anchor_weight=5.0,
        multiscale_recon_weight=2.0,
        multiscale_recon_scales=(1, 2, 4),
        ms_ssim_weight=20.0,
        ms_ssim_scales=(1, 2, 4),
        discriminator="multiscale",
        adversarial_weight=0.2,
        fm_weight=1.0,
        adv_warmup_steps=1500,
        disc_update_every=2,
        entropy_weight=1.0,
        joint_entropy_weight=1.0,
        mask_missing=True,
    )
    codec = SpectroCodec(cfg)
    disc = MultiScaleSpectroGAN(cfg)
    x_a = torch.randn(2, 3, 256, 96)
    x_b = torch.randn(2, 3, 256, 96)
    fmask = torch.ones(2, 3, 96, dtype=torch.bool)
    fmask[0, 1, :] = False
    losses = codec.generator_losses(x_a, x_b, disc, cfg, step=0, frame_mask=fmask)
    assert torch.isfinite(losses["total"])
    assert torch.isfinite(losses["pixel"])
    losses["total"].backward()
    grads = [p.grad for p in codec.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f07_t2_delta_shift_boundary_near_shot_end(request: pytest.FixtureRequest) -> None:
    """F7-T2-4: Delta-shift extraction near shot end handles boundary cleanly without silent overrun."""
    mirnov_data = require_v2_module("mirnov_data", milestone="M1", request=request)
    cfg = mirnov_data.default_mirnov_spectro_config("mirnov_omv")
    raw = np.random.default_rng(3).normal(0.0, 1.0, size=(3, 12_600)).astype(np.float32)
    # Valid pair near end
    a, b = mirnov_data.shift_pair_windows_25ms(raw, t0=0.0, cfg=cfg, delta_ms=0.1)
    assert tuple(a.shape) == (3, 256, 96) and tuple(b.shape) == (3, 256, 96)
    # Overrun past shot end raises explicit ValueError
    with pytest.raises(ValueError):
        mirnov_data.shift_pair_windows_25ms(raw, t0=0.001, cfg=cfg, delta_ms=5.0)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f07_t2_untouched_ignite_codec_and_50ms_chunk_preserved() -> None:
    """F7-T2-5: Core ignite/codec.py, ignite/config.py, ignite/train_codec.py remain untouched."""
    from tokamak_foundation_model.ignite import config as ignite_cfg

    assert ignite_cfg.CHUNK_S == pytest.approx(0.05)
    for rel in (
        "src/tokamak_foundation_model/ignite/codec.py",
        "src/tokamak_foundation_model/ignite/config.py",
        "src/tokamak_foundation_model/ignite/data.py",
        "src/tokamak_foundation_model/ignite/train_codec.py",
    ):
        assert _support.sha256_file(_support.REPO_ROOT / rel) == _support.UNTOUCHED_FILE_SHA256S[rel]
