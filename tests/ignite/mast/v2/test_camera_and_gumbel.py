"""Unit tests for camera_align.py and gumbel.py."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite import maskgit
from tokamak_foundation_model.ignite.mast.v2 import camera_align, gumbel


def test_camera_align_exposures_25ms_centre_and_end():
    # Exposure every 10 ms with 9.09 ms exposure
    times = np.arange(0.0, 0.2, 0.01)
    idx_c = camera_align.align_exposures_25ms(
        times, exposure_s=0.00909, window_t0=0.0, n_frames=6, convention="centre"
    )
    idx_e = camera_align.align_exposures_25ms(
        times, exposure_s=0.00909, window_t0=0.0, n_frames=6, convention="end"
    )
    assert idx_c.shape == (6,)
    assert (idx_c >= 0).all()
    assert (idx_e >= 0).all()
    # Non-monotonic/NaN timestamp handling: LIS of [0.01, nan, 0.005, 0.03, 0.06] is [2, 3, 4]
    bad_t = np.array([0.01, np.nan, 0.005, 0.03, 0.06])
    idx_bad = camera_align.align_exposures_25ms(
        bad_t, exposure_s=0.009, window_t0=0.0, n_frames=3, convention="centre"
    )
    assert idx_bad[0] == 2
    assert idx_bad[1] == 3
    assert idx_bad[2] == 4


def test_real_camera_codec_loads_and_encodes_25ms():
    zarr = pytest.importorskip("zarr")
    del zarr
    ckpt = camera_align.CAMERA_CODEC_CKPT_DEFAULT
    frames_dir = camera_align.CAMERA_FRAMES_DIR_DEFAULT
    fit_dir = camera_align.CAMERA_FIT_DIR_DEFAULT
    if not (ckpt.is_file() and (frames_dir / "19385.npz").is_file() and fit_dir.is_dir()):
        pytest.skip("MAST camera artifacts not present on disk")
    codec, cfg = camera_align.load_camera_codec(ckpt, device="cpu")
    assert cfg.n_tok == 48
    cam_fit = camera_align.load_camera_fit(fit_dir)
    codes, stats_codes, present = camera_align.encode_camera_25ms(
        codec,
        cam_fit,
        frames_dir / "19385.npz",
        window_t0=0.05,
        n_frames=8,
        convention="centre",
    )
    assert present is True
    assert codes.shape == (8, 48)
    assert stats_codes.shape == (8, 2)


def test_resolve_gumbel_scales_and_strict_validation():
    base_g, facs = gumbel.resolve_gumbel_scales(
        ["mirnov_omv", "dalpha", "efit_scalars"],
        {"mirnov_omv": 0.0, "dalpha": 1.5},
        default_g=3.0,
    )
    assert base_g == pytest.approx(3.0)
    assert facs["mirnov_omv"] == pytest.approx(1e6)
    assert facs["dalpha"] == pytest.approx(2.0)
    assert facs["efit_scalars"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="unknown modalities"):
        gumbel.resolve_gumbel_scales(["a"], {"bad": 1.0}, default_g=0.0, strict=True)


def test_per_modality_gumbel_context_manager_restores_and_preserves_categorical():
    class _ToyBackbone:
        def __call__(self, sequence, actuators, act_null=None):
            b = next(iter(sequence.values())).shape[0]
            return {
                "mirnov": torch.tensor([[[10.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]).expand(b, -1, -1),
                "dalpha": torch.tensor([[[5.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]).expand(b, -1, -1),
            }

    class _ToyDyn(maskgit.MaskGITDynamics):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.cfg = SimpleNamespace(
                modalities=[
                    SimpleNamespace(name="mirnov", n_tok=2),
                    SimpleNamespace(name="dalpha", n_tok=2),
                ],
                maskgit_decode_steps=2,
            )
            self.backbone = _ToyBackbone()
            self.output = maskgit._CategoricalOutput()

        def _mask_id(self, _name: str) -> int:
            return 2

    dyn = _ToyDyn()
    orig_gen = maskgit.MaskGITDynamics.generate_frame
    orig_out = dyn.output
    seen_reveal_calls: list[tuple[bool, float]] = []

    orig_reveal = orig_out.reveal_score

    def _spy_reveal(conf):
        # Verify isinstance(..., _CategoricalOutput) holds inside generate_frame
        res = orig_reveal(conf)
        seen_reveal_calls.append((isinstance(dyn.output, maskgit._CategoricalOutput), float(res.abs().max())))
        return res

    orig_out.reveal_score = _spy_reveal  # type: ignore[method-assign]

    past = {
        "mirnov": torch.zeros((1, 1, 2), dtype=torch.long),
        "dalpha": torch.zeros((1, 1, 2), dtype=torch.long),
    }
    acts = torch.zeros((1, 2, 4))

    with gumbel.per_modality_gumbel({"mirnov": 0.0, "dalpha": 3.0}, default_g=3.0):
        out = dyn.generate_frame(past, acts, temperature=0.5, guidance=1.0, generator=torch.Generator().manual_seed(0))
        assert out["mirnov"].shape == (1, 2)
        assert out["dalpha"].shape == (1, 2)

    assert len(seen_reveal_calls) > 0
    assert all(flag for flag, _ in seen_reveal_calls)
    assert dyn.output is orig_out
    assert maskgit.MaskGITDynamics.generate_frame is orig_gen


def test_per_modality_gumbel_nested_reentrancy():
    from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec

    cfg = DynamicsConfig(
        modalities=(
            ModalitySpec("mirnov_omv", "spectro", n_tok=4, codebook_size=65),
            ModalitySpec("dalpha", "fastts", n_tok=4, codebook_size=65),
            ModalitySpec("efit_scalars", "slowts", n_tok=4, codebook_size=65),
        ),
        d_model=32,
        depth=1,
        n_heads=2,
        ffn_mult=2,
        k0_seed=1,
        n_predict=2,
        actuator_dim=4,
        fsq_levels=(8, 5, 5, 5),
        maskgit_decode_steps=2,
    )
    model = maskgit.MaskGITDynamics(cfg).eval()
    orig_out = model.output
    past = {
        "mirnov_omv": torch.zeros((1, 1, 4), dtype=torch.long),
        "dalpha": torch.zeros((1, 1, 4), dtype=torch.long),
        "efit_scalars": torch.zeros((1, 1, 4), dtype=torch.long),
    }
    acts = torch.zeros((1, 2, 4))

    base_orig = maskgit.MaskGITDynamics.generate_frame
    recorded: list[tuple[float | None, float, float, float, bool]] = []

    def _spy_generate_frame(self, *args, **kwargs):
        c = torch.full((1, 4), 0.5)
        scores = []
        for _ in range(3):
            self.output.sample(torch.zeros(1, 4, 65), 1.0, None)
            scores.append(float(self.output.reveal_score(c)[0, 0]))
        recorded.append(
            (kwargs.get("gumbel"), scores[0], scores[1], scores[2], self.output is orig_out)
        )
        return base_orig(self, *args, **kwargs)

    log_half = float(torch.tensor(0.5).log())
    maskgit.MaskGITDynamics.generate_frame = _spy_generate_frame  # type: ignore[method-assign]
    try:
        # 1) outer(mirnov_omv=3.0, def=0.0) -> inner(dalpha=5.0, def=0.0)
        with gumbel.per_modality_gumbel({"mirnov_omv": 3.0}, default_g=0.0):
            model.generate_frame(past, acts, generator=torch.Generator().manual_seed(1))
            with gumbel.per_modality_gumbel({"dalpha": 5.0}, default_g=0.0):
                model.generate_frame(past, acts, generator=torch.Generator().manual_seed(2))
            model.generate_frame(past, acts, generator=torch.Generator().manual_seed(3))

        assert maskgit.MaskGITDynamics.generate_frame is _spy_generate_frame
        assert model.output is orig_out

        # Outer before inner: gumbel=3.0, mirnov_omv=1.0*log(0.5), dalpha/efit=1e6*log(0.5)
        g0, s_mir0, s_dal0, s_efit0, is_orig0 = recorded[0]
        assert g0 == pytest.approx(3.0)
        assert s_mir0 == pytest.approx(log_half, rel=1e-4)
        assert s_dal0 == pytest.approx(1e6 * log_half, rel=1e-4)
        assert s_efit0 == pytest.approx(1e6 * log_half, rel=1e-4)
        assert is_orig0 is False

        # Inside inner: gumbel=5.0, mirnov_omv/efit=1e6*log(0.5), dalpha=1.0*log(0.5)
        g1, s_mir1, s_dal1, s_efit1, is_orig1 = recorded[1]
        assert g1 == pytest.approx(5.0)
        assert s_mir1 == pytest.approx(1e6 * log_half, rel=1e-4)
        assert s_dal1 == pytest.approx(log_half, rel=1e-4)
        assert s_efit1 == pytest.approx(1e6 * log_half, rel=1e-4)
        assert is_orig1 is False

        # Outer resumed after inner exits: identical scaling to recorded[0]
        assert recorded[2] == pytest.approx(recorded[0], rel=1e-4)

        # 2) outer(def=3.0) -> inner(all=0.0, def=0.0)
        recorded.clear()
        with gumbel.per_modality_gumbel({}, default_g=3.0):
            with gumbel.per_modality_gumbel(
                {"mirnov_omv": 0.0, "dalpha": 0.0, "efit_scalars": 0.0}, default_g=0.0
            ):
                model.generate_frame(
                    past, acts, gumbel=4.0, generator=torch.Generator().manual_seed(4)
                )
            model.generate_frame(past, acts, generator=torch.Generator().manual_seed(5))

        assert maskgit.MaskGITDynamics.generate_frame is _spy_generate_frame
        assert model.output is orig_out

        # Inner greedy overrides both outer default_g=3.0 and caller gumbel=4.0
        g_in, s_mir_in, s_dal_in, s_efit_in, is_orig_in = recorded[0]
        assert g_in == pytest.approx(0.0)
        assert s_mir_in == pytest.approx(log_half, rel=1e-4)
        assert s_dal_in == pytest.approx(log_half, rel=1e-4)
        assert s_efit_in == pytest.approx(log_half, rel=1e-4)
        assert is_orig_in is True

        # Outer resumes with default_g=3.0
        g_out, s_mir_out, s_dal_out, s_efit_out, is_orig_out = recorded[1]
        assert g_out == pytest.approx(3.0)
        assert s_mir_out == pytest.approx(log_half, rel=1e-4)
        assert s_dal_out == pytest.approx(log_half, rel=1e-4)
        assert s_efit_out == pytest.approx(log_half, rel=1e-4)
        assert is_orig_out is False

        # 3) Exception inside nested context restores outer, then original on outer exit
        recorded.clear()
        with pytest.raises(RuntimeError, match="outer boom"):
            with gumbel.per_modality_gumbel({"mirnov_omv": 3.0}, default_g=0.0):
                with pytest.raises(RuntimeError, match="inner boom"):
                    with gumbel.per_modality_gumbel({"dalpha": 5.0}, default_g=0.0):
                        raise RuntimeError("inner boom")
                model.generate_frame(past, acts, generator=torch.Generator().manual_seed(6))
                raise RuntimeError("outer boom")
        assert recorded[0][0] == pytest.approx(3.0)
        assert recorded[0][1] == pytest.approx(log_half, rel=1e-4)
        assert recorded[0][2] == pytest.approx(1e6 * log_half, rel=1e-4)
        assert maskgit.MaskGITDynamics.generate_frame is _spy_generate_frame
        assert model.output is orig_out
    finally:
        maskgit.MaskGITDynamics.generate_frame = base_orig  # type: ignore[method-assign]

    assert maskgit.MaskGITDynamics.generate_frame is base_orig
