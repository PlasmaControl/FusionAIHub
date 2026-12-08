"""Unit and integration tests for spectral_metrics.py extensions and eval_v2.py."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite.mast.v2 import eval_v2, frame_cache, spectral_metrics


def _synthetic_chirp_specs(n_shots: int = 4, f_pred: int = 8, c: int = 3, f_bins: int = 256, t_cols: int = 96) -> np.ndarray:
    rng = np.random.default_rng(123)
    y = np.linspace(0.0, 1.0, f_bins, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, t_cols, dtype=np.float32)[None, :]
    out = rng.normal(0.0, 0.2, size=(n_shots, f_pred, c, f_bins, t_cols)).astype(np.float32)
    for i in range(n_shots):
        for t in range(f_pred):
            center = 0.2 + 0.06 * t + 0.05 * i
            chirp = np.exp(-((y - (center + 0.15 * x)) ** 2) / (2 * 0.015 ** 2))
            harm = 0.6 * np.exp(-((y - (2.0 * center + 0.1 * x)) ** 2) / (2 * 0.02 ** 2))
            out[i, t] += (3.0 * chirp + 2.0 * harm)[None, :, :]
    return out


def test_spectral_metrics_blur_shuffle_freeze_sanity():
    gt_5d = _synthetic_chirp_specs(n_shots=4, f_pred=8)
    gt_4d = gt_5d.reshape(-1, 3, 256, 96)

    # 1. Blurred GT must collapse 2D sharpness and spike JTFS-KAD far above self-split floor
    blur_5d = spectral_metrics.blur_gt_2d(gt_5d, ksize=9, passes=2)
    blur_4d = blur_5d.reshape(-1, 3, 256, 96)
    sharp_blur = spectral_metrics.sharpness_2d_ratio(gt_4d, blur_4d)
    assert sharp_blur < 0.10

    f_gt = spectral_metrics.extract_jtfs_features(gt_4d)
    f_blur = spectral_metrics.extract_jtfs_features(blur_4d)
    half = f_gt.shape[0] // 2
    floor_kad = spectral_metrics.jtfs_kad_and_prdc(f_gt[:half], f_gt[half:])["jtfs_kad"]
    blur_kad = spectral_metrics.jtfs_kad_and_prdc(f_gt, f_blur)["jtfs_kad"]
    assert math.isfinite(floor_kad) and math.isfinite(blur_kad)
    assert blur_kad > max(10.0, 5.0 * abs(floor_kad))

    # 2. Time-Shuffled GT preserves DiagFD == 0 while spiking Time Variogram VS-0.5
    shuf_5d = spectral_metrics.time_shuffle_gt(gt_5d, frame_axis=1, seed=42)
    shuf_4d = shuf_5d.reshape(-1, 3, 256, 96)
    fd_shuf = spectral_metrics.diag_log_fas_fd(gt_4d, shuf_4d)
    assert fd_shuf == pytest.approx(0.0, abs=1e-6)
    vs_gt = spectral_metrics.variogram_scores(gt_5d, gt_5d)["vs_05"]
    vs_shuf = spectral_metrics.variogram_scores(shuf_5d, gt_5d)["vs_05"]
    assert vs_gt == pytest.approx(0.0, abs=1e-8)
    assert vs_shuf > 0.01

    # 3. Persistence (frozen across frames) -> temporal_activity == 0
    pers_5d = np.repeat(gt_5d[:, :1], gt_5d.shape[1], axis=1)
    t_act_pers = spectral_metrics.temporal_activity_ratio(gt_5d, pers_5d, frame_axis=1)
    assert t_act_pers == pytest.approx(0.0, abs=1e-7)

    # 4. Multiscale Pooled CRPS & Spread-Skill (M=4 ensemble)
    rng = np.random.default_rng(7)
    ens_5d = gt_4d[:, None] + rng.normal(0.0, 0.3, size=(gt_4d.shape[0], 4, 3, 256, 96)).astype(np.float32)
    crps = spectral_metrics.multiscale_pooled_crps_and_spread_skill(ens_5d, gt_4d, pool_hw=(16, 16))
    assert all(math.isfinite(v) and v >= 0.0 for v in crps.values())
    assert crps["crps_avg"] <= crps["crps_raw"] + 1e-6
    assert crps["spread_skill_ratio"] > 0.5

    # 5. Lead-time curves
    lt = spectral_metrics.lead_time_curves(pers_5d, gt_5d)
    assert len(lt["vrmse_vs_lead"]) == 8
    assert len(lt["psd_vs_lead"]) == 8
    assert all(math.isfinite(v) for v in lt["vrmse_vs_lead"])


def test_eval_v2_score_slow_signals_nan_and_normal():
    pred = {
        "thomson_scattering-t_e": np.zeros((120, 20), dtype=np.float32),
        "summary-ip": np.full((100,), 10.0, dtype=np.float32),
    }
    truth = {
        "thomson_scattering-t_e": np.full((120, 20), np.nan, dtype=np.float32),
        "summary-ip": np.zeros((100,), dtype=np.float32),
    }
    res = eval_v2.score_slow_signals(
        pred,
        truth,
        present={"thomson_scattering-t_e": False, "summary-ip": True},
        signal_stds={"summary-ip": 5.0},
    )
    assert math.isnan(res["thomson_scattering-t_e"])
    assert res["summary-ip"] == pytest.approx(2.0)


def test_eval_v2_repeat_rates_and_medoid_and_phys_score():
    gt = {"efit_scalars": torch.arange(24 * 4).reshape(24, 4) % 64}
    # Totally frozen predictions from k0=4..23 -> repeat_rate == 1.0
    frozen_pred = {"efit_scalars": torch.zeros((24, 4), dtype=torch.long)}
    rr = eval_v2.compute_repeat_rates(gt, frozen_pred, k0=4, n_live_frames=24)
    assert rr["repeat_rate"] == pytest.approx(1.0)
    assert rr["truth_repeat_rate"] == pytest.approx(0.0)

    # Medoid selection never averages: picks exact index 1
    seeds = np.zeros((3, 4, 2, 8), dtype=np.float32)
    seeds[0] = 10.0
    seeds[1] = 1.0
    seeds[2] = 0.5
    # pairwise distances: (0,1)=9*k, (0,2)=9.5*k, (1,2)=0.5*k -> medians: 0->9.25, 1->4.75, 2->5.0 -> idx 1
    assert eval_v2.select_medoid_seed(seeds) == 1

    good_sc = {
        "mirnov": {
            "omv": {"rollout": {"f1": 0.40, "jtfs_kad": 2.0, "sharpness_2d_ratio": 1.0}},
            "cc": {"rollout": {"f1": 0.35, "jtfs_kad": 3.0, "sharpness_2d_ratio": 1.0}},
        },
        "impulse": {
            "dalpha": {"v2": {"burst_timing_f1": 0.6}},
            "sxr_upper": {"v2": {"burst_timing_f1": 0.5}},
            "sxr_lower": {"v2": {"burst_timing_f1": 0.55}},
        },
        "slow": {"median_nrmse": 0.04},
    }
    bad_sc = {
        "mirnov": {
            "omv": {"rollout": {"f1": 0.05, "jtfs_kad": 80.0, "sharpness_2d_ratio": 0.1}},
            "cc": {"rollout": {"f1": 0.05, "jtfs_kad": 80.0, "sharpness_2d_ratio": 0.1}},
        },
        "impulse": {
            "dalpha": {"v2": {"burst_timing_f1": 0.1}},
            "sxr_upper": {"v2": {"burst_timing_f1": 0.1}},
            "sxr_lower": {"v2": {"burst_timing_f1": 0.1}},
        },
        "slow": {"median_nrmse": 0.15},
    }
    assert eval_v2.compute_physical_selection_score(good_sc) > eval_v2.compute_physical_selection_score(bad_sc)
    md = eval_v2.format_scorecard_markdown(
        {
            **good_sc,
            "step": 1000,
            "split": "val",
            "shots": [24649],
            "inference": {"gumbel": 3.0, "temperature": 1.0, "gate": 0.0, "consensus_n": 1},
            "physical_score": 0.75,
            "mirnov": {
                "omv": {**good_sc["mirnov"]["omv"], "persistence": {}, "stage2r_r8": {"f1": 0.12}, "stage2r_r9": {"f1": 0.21}},
                "cc": {**good_sc["mirnov"]["cc"], "persistence": {}, "stage2r_r8": {"f1": 0.11}, "stage2r_r9": {"f1": 0.14}},
            },
        }
    )
    assert "Mirnov Spectrogram" in md and "stage2r" in md


def test_real_cohort_selection_excludes_test_split():
    cdir = frame_cache.DEFAULT_CACHE_DIR
    if not (cdir / "splits.json").is_file():
        pytest.skip("25 ms frame cache not built on disk")
    import json

    splits = json.loads((cdir / "splits.json").read_text(encoding="utf-8"))
    test_set = {int(s) for s in splits["test"]}
    cohort = eval_v2.curate_eval_val_cohort(cdir, n_shots=24)
    assert len(cohort) == 24
    assert set(cohort).isdisjoint(test_set)
    assert 23503 in cohort and 24649 in cohort


def test_decode_rollout_to_physical_handles_3tuple_codecs_on_cpu(tmp_path):
    from types import SimpleNamespace

    from tokamak_foundation_model.ignite.codec import SpectroCodec
    from tokamak_foundation_model.ignite.fastts_codec import FastTSCodec
    from tokamak_foundation_model.ignite.mast.v2 import mirnov_data, phase_a_codecs

    scfg = mirnov_data.default_mirnov_spectro_config("mirnov_omv")
    scodec = SpectroCodec(scfg).eval()
    fcfg = phase_a_codecs.build_fastts_mode_b_config("dalpha")
    fcodec = FastTSCodec(fcfg).eval()

    class _DummyFixed:
        def decode_to_signals(self, codes_dict, *, n_frames=None, **_kwargs):
            n = int(n_frames or 6)
            return {"summary-ip": np.zeros((5 * n,), dtype=np.float32)}

    bundle = eval_v2.V2EvalBundle(
        ckpt_path=tmp_path / "ckpt.pt",
        cache_dir=tmp_path,
        codecs_dir=tmp_path,
        cache_v1_dir=tmp_path,
        device=torch.device("cpu"),
        model=None,
        cfg=SimpleNamespace(max_frames=24),
        step=1000,
        manifest={},
        splits={"train": [], "val": [24649], "test": []},
        presence={},
        spectro_codecs={"mirnov_omv": (scodec, scfg, {"step": 1})},
        fastts_codecs={"dalpha": (fcodec, fcfg, {"step": 1})},
        fixed_bundle=_DummyFixed(),
        mirnov_norm_stats={},
        tokeye_audit={},
        v1_stats={},
        signal_stds={"summary-ip": 1e5},
    )
    rollout_res = {
        "shot": 24649,
        "k0": 2,
        "n_frames": 6,
        "n_live_frames": 6,
        "t0": 0.0,
        "present": {"mirnov_omv": True, "dalpha": True, "efit_scalars": True},
        "gt_codes": {
            "mirnov_omv": torch.zeros((6, 192), dtype=torch.long),
            "dalpha": torch.zeros((6, 50), dtype=torch.long),
            "efit_scalars": torch.zeros((6, 34), dtype=torch.long),
        },
        "pred_codes": {
            "mirnov_omv": torch.ones((6, 192), dtype=torch.long),
            "dalpha": torch.ones((6, 50), dtype=torch.long),
            "efit_scalars": torch.ones((6, 34), dtype=torch.long),
        },
    }
    dec = eval_v2.decode_rollout_to_physical(
        rollout_res, bundle, load_raw_truth=False, load_camera=False
    )
    assert dec["mirnov"]["mirnov_omv"]["rollout"].shape == (6, 3, 256, 96)
    assert np.isfinite(dec["mirnov"]["mirnov_omv"]["rollout"]).all()
    assert dec["fastts"]["dalpha"]["rollout"].shape == (6, 3, 1250)
    assert np.isfinite(dec["fastts"]["dalpha"]["rollout"]).all()
    assert dec["slow"]["rollout"]["summary-ip"].shape == (30,)


def test_decode_and_score_multirate_slow_signals(tmp_path):
    """4 kHz (summary-ip) vs 200 Hz (efit) align identically between raw truth and fixed decode."""
    from types import SimpleNamespace

    class _MultiRateFixed:
        def __init__(self):
            self.codecs = {
                "efit_scalars": SimpleNamespace(
                    signals=[
                        SimpleNamespace(name="summary-ip", dt=0.00025),
                        SimpleNamespace(name="equilibrium-beta_pol", dt=0.005),
                    ]
                )
            }

        def decode_to_signals(self, codes_dict, *, sample_frames_by_signal=None, n_frames=None, **_kwargs):
            n = int(n_frames or 6)
            out = {}
            for sig, dt in [("summary-ip", 0.00025), ("equilibrium-beta_pol", 0.005)]:
                if sample_frames_by_signal is not None and sig in sample_frames_by_signal:
                    fi = np.asarray(sample_frames_by_signal[sig], dtype=np.int64)
                else:
                    spf = max(1, int(round(0.025 / dt)))
                    fi = np.repeat(np.arange(n, dtype=np.int64), spf)
                out[sig] = (fi.astype(np.float32) + 1.0)
            return out

    bundle = eval_v2.V2EvalBundle(
        ckpt_path=tmp_path / "ckpt.pt",
        cache_dir=tmp_path,
        codecs_dir=tmp_path,
        cache_v1_dir=tmp_path,
        device=torch.device("cpu"),
        model=None,
        cfg=SimpleNamespace(max_frames=24),
        step=1000,
        manifest={},
        splits={"train": [], "val": [24649], "test": []},
        presence={},
        spectro_codecs={},
        fastts_codecs={},
        fixed_bundle=_MultiRateFixed(),
        mirnov_norm_stats={},
        tokeye_audit={},
        v1_stats={},
        signal_stds={"summary-ip": 1.0, "equilibrium-beta_pol": 1.0},
    )
    rollout_res = {
        "shot": 24649,
        "k0": 2,
        "n_frames": 6,
        "n_live_frames": 6,
        "t0": 0.0,
        "present": {"efit_scalars": True},
        "gt_codes": {"efit_scalars": torch.zeros((6, 34), dtype=torch.long)},
        "pred_codes": {"efit_scalars": torch.ones((6, 34), dtype=torch.long)},
    }
    dec = eval_v2.decode_rollout_to_physical(rollout_res, bundle, load_raw_truth=False, load_camera=False)
    assert dec["slow"]["rollout"]["summary-ip"].shape == (600,)
    assert dec["slow"]["rollout"]["equilibrium-beta_pol"].shape == (30,)
    fi_ip = dec["slow"]["frame_idx"]["summary-ip"]
    fi_bp = dec["slow"]["frame_idx"]["equilibrium-beta_pol"]
    assert fi_ip.shape == (600,) and fi_bp.shape == (30,)
    m_ip = (fi_ip >= 2) & (fi_ip < 6)
    m_bp = (fi_bp >= 2) & (fi_bp < 6)
    sc = eval_v2.score_slow_signals(
        {
            "summary-ip": dec["slow"]["rollout"]["summary-ip"][m_ip],
            "equilibrium-beta_pol": dec["slow"]["rollout"]["equilibrium-beta_pol"][m_bp],
        },
        {
            "summary-ip": dec["slow"]["truth"]["summary-ip"][m_ip],
            "equilibrium-beta_pol": dec["slow"]["truth"]["equilibrium-beta_pol"][m_bp],
        },
        signal_stds=bundle.signal_stds,
    )
    assert sc["summary-ip"] == 0.0 and sc["equilibrium-beta_pol"] == 0.0


def test_diag_fd_and_amplitude_spread_accept_nc_channel_mask():
    rng = np.random.default_rng(7)
    specs = rng.normal(0.0, 1.0, size=(8, 3, 32, 24)).astype(np.float32)
    syn = specs + 0.1 * rng.normal(0.0, 1.0, size=(8, 3, 32, 24)).astype(np.float32)
    mask_nc = np.ones((8, 3), dtype=bool)
    mask_nc[:, 1] = False  # unhealthy probe 1
    fd = spectral_metrics.compute_diag_fd_with_lower_bound(
        syn, specs, specs, mask_pred=mask_nc, mask_val=mask_nc, mask_train=mask_nc
    )
    spread = spectral_metrics.amplitude_spread_ratio(specs, syn, mask_obs=mask_nc, mask_syn=mask_nc)
    assert math.isfinite(fd["diag_fd"]) and fd["diag_fd"] >= 0.0
    assert math.isfinite(spread) and abs(spread - 1.0) < 0.2

