"""Unit and integration tests for SimulatorBench v2 Equilibrium, MHD, Alfvén & IMAS/gEQDSK pipeline.

Run strictly CPU-only with warnings as errors, in the locked uv env
``scripts/mast/simbench_env/mhd`` (see its README):
    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu /models/envs/simbench_mhd_locked/bin/pytest -v -W error \\
        tests/test_simbench_v2_mhd_eq.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts.mast import simbench_v2_mhd_eq as sb

FAIRMAST_28308 = Path("/models/mast/fairmast/level2/28308.zarr")
TOKAMARK_28308 = Path("/models/mast/tokamark/v1/28308.zarr")
HAS_MAST_DATA = FAIRMAST_28308.exists() and TOKAMARK_28308.exists()


@pytest.fixture(scope="module")
def mast_28308_context():
    """Shared MAST #28308 t=0.25s flattop snapshot + raw magnetics + machine model."""
    if not HAS_MAST_DATA:
        pytest.skip("FAIR-MAST / TokaMark #28308 data not available on this host")
    gs_mod = sb.load_mast_gs_reconstructor()
    mach = sb.load_mast_machine_model(gs_mod, FAIRMAST_28308)
    z = sb._open_zarr_quiet(FAIRMAST_28308)
    snap = sb.load_fairmast_equilibrium_snapshot(FAIRMAST_28308, 0.25, shot=28308)
    _, _, _, _, mask_efit = gs_mod._find_axis_and_boundary(snap.psi_rz, mach, ip_sign=1.0)
    mag = sb._load_tokamark_gt_magnetics_at_time(28308, snap.time_s)
    assert mag is not None
    pn_ne, ne_prof = sb._extract_ts_ne_profile_on_psi_norm(z, snap)
    return {
        "gs_mod": gs_mod,
        "mach": mach,
        "zarr": z,
        "pf_zarr": z["pf_active"],
        "snap": snap,
        "mask_efit": mask_efit,
        "mag": mag,
        "pn_ne": pn_ne,
        "ne_prof": ne_prof,
    }


def test_sanitize_json_strips_nonfinite():
    raw = {
        "ok": 1.25,
        "nan_val": float("nan"),
        "inf_val": float("inf"),
        "ninf_val": float("-inf"),
        "arr": np.array([1.0, np.nan, 3.0]),
        "nested": (np.int64(7), np.bool_(True), Path("/tmp/a")),
    }
    clean = sb.sanitize_json(raw)
    assert clean["ok"] == 1.25
    assert clean["nan_val"] is None
    assert clean["inf_val"] is None
    assert clean["ninf_val"] is None
    assert clean["arr"] == [1.0, None, 3.0]
    assert clean["nested"] == [7, True, "/tmp/a"]
    # Strict JSON encoding with allow_nan=False must succeed
    s = json.dumps(clean, allow_nan=False)
    assert "NaN" not in s and "Infinity" not in s


def test_mirnov_alfven_spectroscopy_synthetic_and_null_control():
    """Verify exact f_TAE = v_A/(4*pi*q*R0) scaling, in-band ridge recall, and flipped-freq negative control."""
    n_frames = 60
    k0 = 10
    t_sub = 20
    n_cols = n_frames * t_sub
    t0_s = 0.0
    dt_frame_s = 0.005

    # Exact MAST-like plasma: B = 0.42 T, R0 = 0.90 m, q_core = 1.15, eps = 0.62, n_e = 2.5e19 m^-3 (D+)
    # v_A = 0.42 / sqrt(4pi*1e-7 * 2.5e19 * 2.0141 * 1.6605e-27) ~= 1.30e6 m/s
    # f_TAE = v_A / (4*pi*1.15*0.90) ~= 100 kHz -> TAE/EAE band ~ [47, 177] kHz (well below 250 kHz Nyquist)
    t_eq = np.linspace(0.0, 0.35, 36)
    b_eq = np.full_like(t_eq, 0.42)
    r_eq = np.full_like(t_eq, 0.90)
    q_eq = np.full_like(t_eq, 1.15)
    eps_eq = np.full_like(t_eq, 0.62)
    ne_gt = np.full(n_frames, 2.5e19)
    # Predicted n_e has a known +10% bias -> f_TAE drops by ~1/sqrt(1.1) ~= -4.65%
    ne_gen = np.full(n_frames, 2.75e19)

    rng = np.random.default_rng(42)
    bg = -4.0 + 0.12 * rng.standard_normal((256, n_cols))
    mirnov_gt = bg.copy()
    mirnov_gen = bg.copy()

    # Inject clean chirping TAE ridge around 80..105 kHz (inside TAE gap) + 12 kHz low-MHD mode
    freqs = sb.MIRNOV_FREQS_KHZ
    col_t = np.linspace(0.0, 1.0, n_cols)
    for c in range(n_cols):
        f_tae_ridge = 80.0 + 25.0 * math.sin(math.pi * col_t[c])
        ib_tae = int(np.argmin(np.abs(freqs - f_tae_ridge)))
        mirnov_gt[max(0, ib_tae - 2) : min(256, ib_tae + 3), c] += 2.6
        mirnov_gen[max(0, ib_tae - 2) : min(256, ib_tae + 3), c] += 2.4
        ib_low = int(np.argmin(np.abs(freqs - 12.0)))
        mirnov_gt[max(0, ib_low - 1) : min(256, ib_low + 2), c] += 2.2
        mirnov_gen[max(0, ib_low - 1) : min(256, ib_low + 2), c] += 2.2

    res = sb.score_mirnov_alfven_spectroscopy(
        mirnov_gt=mirnov_gt,
        mirnov_gen=mirnov_gen,
        k0=k0,
        n_frames=n_frames,
        t0_s=t0_s,
        eq_times_s=t_eq,
        eq_b_axis_t=b_eq,
        eq_r_mag_m=r_eq,
        eq_q_core=q_eq,
        eq_eps=eps_eq,
        ne_gt_core_m3=ne_gt,
        ne_gen_core_m3=ne_gen,
        alfvex_gap_khz=(55.0, 165.0),
        dt_frame_s=dt_frame_s,
    )
    assert res["valid"] is True
    # Exact analytical scaling check: f_TAE_gen / f_TAE_gt == 1 / sqrt(1.1)
    expected_ratio = 1.0 / math.sqrt(1.1)
    assert res["gen_ftae_median_khz"] / res["gt_ftae_median_khz"] == pytest.approx(expected_ratio, rel=1e-4)
    assert res["ne_propagated_ftae_med_rel_err"] == pytest.approx(1.0 - expected_ratio, abs=1e-3)
    # High-prominence ridges must sit squarely in the physical MHD + Alfvén bands
    assert res["gt"]["ridge_in_mhd_alfven_band_frac"] > 0.90
    assert res["gt"]["hf_ridge_in_alfven_gap_frac"] > 0.90
    assert res["gen_on_gt_eq_band"]["hf_ridge_in_alfven_gap_frac"] > 0.90
    assert res["alfven_gap_band_energy_corr"] > 0.85
    # Negative control: flipping frequency axis moves the 12 kHz MHD mode to 238 kHz (outside gap)
    assert (
        res["negative_control_freq_flipped"]["ridge_in_mhd_alfven_band_frac"]
        < res["gt"]["ridge_in_mhd_alfven_band_frac"] - 0.15
    )


def test_load_rollout_records_all_schemas(tmp_path: Path):
    """Verify Format A (hero bundle), Format B (simbench), Format C (rollouts_cache), and eval dir fallback."""
    import torch

    # Format A: hero bundle
    p_a = tmp_path / "hero_bundle.pt"
    torch.save(
        {
            "metrics": {"step": 3500},
            "shot_data": [
                {"shot": 28308, "n_frames": 80, "k0": 20, "t0_s": -0.05, "mirnov": {}, "traces": {}}
            ],
        },
        p_a,
    )
    lbl_a, _, recs_a = sb.load_rollout_records(p_a)
    assert lbl_a == "step_3500"
    assert len(recs_a) == 1 and recs_a[0]["shot"] == 28308 and recs_a[0]["pred_mag"] is None

    # Format B: decoded_rollouts_simbench.pt with slow magnetics
    p_b = tmp_path / "decoded_rollouts_simbench.pt"
    nf = 40
    slow_roll = {
        "magnetics-flux_loop_flux": np.zeros((15, nf), dtype=np.float32),
        "magnetics-b_field_pol_probe_ccbv_field": np.zeros((40, nf), dtype=np.float32),
        "magnetics-b_field_pol_probe_obr_field": np.zeros((18, nf), dtype=np.float32),
        "magnetics-b_field_pol_probe_obv_field": np.zeros((18, nf), dtype=np.float32),
        "pf_active-coil_current": np.zeros((10, nf), dtype=np.float32),
        "pf_active-solenoid_current": np.zeros((1, nf), dtype=np.float32),
        "summary-ip": np.full((1, nf), 5.0e5, dtype=np.float32),
    }
    torch.save(
        {"model_label": "ignite_v4_3500", "shots": {28308: {"n_frames": nf, "k0": 10, "t0_s": 0.0, "slow": {"rollout": slow_roll}}}},
        p_b,
    )
    lbl_b, _, recs_b = sb.load_rollout_records(p_b)
    assert lbl_b == "ignite_v4_3500"
    assert recs_b[0]["pred_mag"] is not None
    assert recs_b[0]["pred_mag"]["fl"].shape == (nf, 15)
    assert recs_b[0]["pred_mag"]["bp"].shape == (nf, 76)
    assert recs_b[0]["pred_mag"]["pf"].shape == (nf, 11)
    assert recs_b[0]["pred_mag"]["ip"].shape == (nf,)

    # Format C: rollouts_cache_*.pt
    p_c = tmp_path / "rollouts_cache_test.pt"
    mag_c = {"fl": np.zeros((nf, 15)), "bp": np.zeros((nf, 76)), "pf": np.zeros((nf, 11)), "ip": np.full(nf, 6e5)}
    torch.save({24649: {"shot": 24649, "n_frames": nf, "k0": 10, "t0_s": 0.0, "gt_codec": mag_c, "seeds": [mag_c]}}, p_c)
    lbl_c, _, recs_c = sb.load_rollout_records(p_c)
    assert lbl_c == "rollouts_cache_test"
    assert recs_c[0]["shot"] == 24649 and recs_c[0]["gt_mag"] is not None and recs_c[0]["pred_mag"] is not None

    # Format D: v4_eval_rollout directory with scorecard.json only
    eval_dir = tmp_path / "v4_eval_dir"
    eval_dir.mkdir()
    (eval_dir / "scorecard.json").write_text(json.dumps({"step": 3500, "shots": [28308, 29807], "k0": 20, "horizon": 80}))
    lbl_d, meta_d, recs_d = sb.load_rollout_records(eval_dir)
    assert lbl_d == "step_3500"
    assert meta_d["mode"] == "eval_dir_scorecard_gt_only"
    assert [r["shot"] for r in recs_d] == [28308, 29807]


def test_geqdsk_omas_imas_cocos_roundtrip(mast_28308_context, tmp_path: Path):
    """Verify FAIR-MAST COCOS 3 -> gEQDSK (freeqdsk readback) -> IMAS DD 4.1.1 (COCOS 17) + OMAS."""
    snap = mast_28308_context["snap"]
    assert snap.cocos == 3
    assert snap.ip > 5.0e5
    assert snap.b_centr < 0.0
    assert snap.psi_axis > snap.psi_boundary  # COCOS 3 with Ip > 0
    # Verify FAIR-MAST EFM_Q(R) fix: qpsi must be flux-surface q(psi_norm), NOT U-shaped midplane q(R)
    assert snap.qpsi[0] == pytest.approx(snap.q_axis, rel=1e-3)
    assert float(np.interp(0.95, snap.psi_norm, snap.qpsi)) == pytest.approx(snap.q95, rel=0.05)
    assert snap.qpsi[-1] > snap.qpsi[0]

    gpath = tmp_path / "g028308.00250.eqdsk"
    g_info = sb.export_geqdsk(snap, gpath, target_cocos=3, verify_freeqdsk=True)
    assert Path(g_info["path"]).is_file()
    assert g_info["cocos"] == 3
    assert g_info["freeqdsk_verified"] is True
    assert g_info["freeqdsk_axis_psi_err"] < 1e-4

    ods, eq_ids, imas_info = sb.export_omas_and_imas(snap, ne_profile_m3=mast_28308_context["ne_prof"])
    assert imas_info["target_cocos"] == 17
    assert imas_info["omas_validated"] is True
    assert imas_info["imas_validate_passed"] is True
    assert abs(float(eq_ids.time_slice[0].global_quantities.ip) - snap.ip) < 1.0
    assert float(eq_ids.time_slice[0].global_quantities.beta_tor_norm) == pytest.approx(snap.beta_n, rel=1e-4)
    assert "core_profiles.profiles_1d.0.electrons.density" in ods


def test_dual_inverse_gs_picard_and_gsfit_rs(mast_28308_context):
    """Verify both repo Picard GS and Tokamak Energy Rust gsfit_rs reconstruct #28308 from raw magnetics."""
    ctx = mast_28308_context
    gs_mod, mach, snap, mag = ctx["gs_mod"], ctx["mach"], ctx["snap"], ctx["mag"]

    r_p = gs_mod.reconstruct_equilibrium_magnetics_only(
        mach, fl_meas=mag["fl"], bp_meas=mag["bp"], pf_currents=mag["pf"], ip_meas=float(mag["ip"])
    )
    assert r_p["converged"] is True
    iou_p = float(gs_mod.lcfs_mask_iou(r_p["lcfs_mask"], ctx["mask_efit"]))
    assert iou_p > 0.90
    assert abs(r_p["r_mag"] - snap.r_mag) < 0.04

    m_rs, snap_rs = sb.run_gsfit_rs_reconstruction(
        mach,
        ctx["pf_zarr"],
        fl_meas=mag["fl"],
        bp_meas=mag["bp"],
        pf_currents=mag["pf"],
        ip_meas=float(mag["ip"]),
        b_centr=snap.b_centr,
        r_centr=snap.r_centr,
        time_s=snap.time_s,
        shot=28308,
        ref_mask=ctx["mask_efit"],
        gs_mod=gs_mod,
        init_r=float(r_p["r_mag"]),
        init_z=float(r_p["z_mag"]),
    )
    assert m_rs["converged"] is True
    assert snap_rs is not None
    assert m_rs["lcfs_iou_vs_ref"] > 0.95
    assert abs(snap_rs.r_mag - snap.r_mag) < 0.03
    assert abs(snap_rs.z_mag - snap.z_mag) < 0.03
    # Verify COCOS-3 invariants after COCOS-13 -> COCOS-3 conversion
    assert snap_rs.cocos == 3
    assert snap_rs.psi_axis > snap_rs.psi_boundary
    assert snap_rs.beta_n > 0.0
    assert np.all(snap_rs.qpsi > 0.0)


def test_freegsnke_forward_verifier(mast_28308_context):
    """Verify FreeGSNKE forward MAST free-boundary solver & Biot-Savart flux/field signs."""
    ctx = mast_28308_context
    snap, mag = ctx["snap"], ctx["mag"]
    fg = sb.FreeGSNKEMASTVerifier(ctx["mach"], ctx["pf_zarr"])
    res = fg.solve_forward(
        pf_currents=mag["pf"],
        ip=float(mag["ip"]),
        beta_pol=snap.beta_pol,
        fvac=snap.b_centr * snap.r_centr,
        fl_meas=mag["fl"],
        bp_meas=mag["bp"],
        ref_mask=ctx["mask_efit"],
        gs_mod=ctx["gs_mod"],
    )
    assert res["converged"] is True
    assert math.isfinite(res["fwd_med_fl_mWb"]) and math.isfinite(res["fwd_med_bp_mT"])
    assert res["lcfs_iou_vs_ref"] > 0.40


def test_tokamaker_fem_and_vde_stability(mast_28308_context):
    """Verify TokaMaker FEM equilibrium match + linear vertical instability (gamma_VDE) & wall eddy decay."""
    snap = mast_28308_context["snap"]
    tm = sb.TokaMakerMASTRunner(FAIRMAST_28308, nthreads=2)
    res = tm.evaluate_snapshot(snap)
    assert res["converged"] is True
    assert abs(res["ip"] - snap.ip) / snap.ip < 0.01
    assert abs(res["r_geo"] - snap.r_geo) < 0.02
    assert abs(res["kappa"] - snap.kappa) < 0.05
    # Elongated MAST plasma without active feedback is vertically unstable (gamma_VDE > 0)
    assert res["vde_unstable"] is True
    assert 10.0 < res["gamma_vde_s_inv"] < 2000.0
    # Resistive SS304L vacuum vessel yields negative eddy decay eigenvalue
    assert res["wall_eddy_decay_s_inv"] < -5.0


def test_chease_and_dcon_native_aarch64(mast_28308_context):
    """Verify compiled aarch64 EPFL CHEASE and Princeton DCON ideal MHD n=1 stability on #28308."""
    snap = mast_28308_context["snap"]

    ch = sb.run_chease_fixed_boundary(snap)
    assert ch["available"] is True
    assert ch["converged"] is True
    assert ch["ip_rel_err"] < 0.01
    assert abs(ch["aspect_ratio"] - (snap.r_geo / snap.a_minor)) < 0.05

    dc = sb.run_dcon_ideal_mhd(snap, nn=1)
    assert dc["available"] is True
    assert dc["converged"] is True
    assert dc["ideal_free_boundary_stable"] is True
    assert dc["dw_total"] > 0.0
    assert abs(dc["q95"] - snap.q95) < 0.25


def test_alfvex_boozer_transform_and_continuum(mast_28308_context):
    """Verify exact axisymmetric Boozer Jacobian accuracy (<2%) and ALFVEX Alfvén continuum on #28308."""
    ctx = mast_28308_context
    res = sb.run_alfvex_continuum(
        ctx["snap"], ne_psi_norm=ctx["pn_ne"], ne_m3=ctx["ne_prof"], n_modes=(1, 2), n_surf=14
    )
    assert res["converged"] is True
    assert abs(res["boozer_jacobian_ratio"] - 1.0) < 0.02
    assert res["boozer_jacobian_med_rel_std"] < 0.03
    assert 30.0 < res["f_tae_analytic_median_khz"] < 180.0
    gap_lo, gap_hi = res["alfvex_tae_gap_khz"]
    assert 15.0 < gap_lo < gap_hi < 250.0
    assert res["alfvex_bae_top_khz"] < gap_hi
