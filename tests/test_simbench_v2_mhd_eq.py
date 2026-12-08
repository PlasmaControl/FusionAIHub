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
    ts_prof = sb._extract_ts_ne_profile_on_psi_norm(z, snap)
    assert ts_prof is not None
    pn_ne, ne_prof = ts_prof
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
        ne_gt_core_m3=ne_gt,
        ne_gen_core_m3=ne_gen,
        alfvex_gap_khz=(55.0, 165.0),
        dt_frame_s=dt_frame_s,
    )
    assert res["valid"] is True
    assert res["gap_source"] == "alfvex_static"
    # Chance level = share of the 25..250 kHz bins inside the 55..165 kHz gap
    assert res["chance_hf_in_gap_frac"] == pytest.approx(110.0 / 225.0, abs=0.02)
    assert res["gt"]["hf_ridge_in_gap_lift_over_chance"] > 0.4
    assert res["gt_beats_flipped_control"] is True
    # Persistence (context frame held) carries the same stationary ridges but no chirp
    assert res["persistence_baseline"]["hf_ridge_in_alfven_gap_frac"] > 0.9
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
    assert snap.qpsi_source == "contour_integral"

    gpath = tmp_path / "g028308.00250.eqdsk"
    g_info = sb.export_geqdsk(snap, gpath, target_cocos=3, verify_freeqdsk=True)
    assert Path(g_info["path"]).is_file()
    assert g_info["cocos"] == 3
    assert g_info["freeqdsk_verified"] is True
    assert g_info["freeqdsk_axis_psi_err"] < 1e-4

    with pytest.raises(ValueError, match="profile_psi_norm"):
        sb.export_omas_and_imas(snap, ne_profile_m3=mast_28308_context["ne_prof"])
    pn_ne, ne_prof = mast_28308_context["pn_ne"], mast_28308_context["ne_prof"]
    ods, eq_ids, imas_info = sb.export_omas_and_imas(snap, profile_psi_norm=pn_ne, ne_profile_m3=ne_prof)
    assert imas_info["target_cocos"] == 17
    assert imas_info["omas_schema_checked"] is True
    assert imas_info["imas_validate_passed"] is True
    # Density is written on the Thomson points themselves, not stretched onto a uniform grid
    assert imas_info["core_profile_points"] == len(ne_prof)
    dens = np.asarray(ods["core_profiles.profiles_1d.0.electrons.density"])
    np.testing.assert_allclose(dens, ne_prof[np.argsort(pn_ne, kind="stable")])
    psi_grid = np.asarray(ods["core_profiles.profiles_1d.0.grid.psi"])
    pn_back = (psi_grid - imas_info["psi_axis_wb"]) / (imas_info["psi_boundary_wb"] - imas_info["psi_axis_wb"])
    np.testing.assert_allclose(pn_back, np.sort(pn_ne), atol=1e-9)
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
    geom = sb._open_zarr_quiet(sb.DEFAULT_GEOM_ZARR)
    elements = sb.load_fairmast_passive_elements(geom)
    assert len(elements) == 78 and not any(e["group"] == "coil_cases" for e in elements)
    cur = sb.load_fairmast_p6_and_passive_currents(ctx["zarr"], snap.time_s, elements)
    assert set(cur["p6"]) == {"p6_lower", "p6_upper"} and all(math.isfinite(v) for v in cur["p6"].values())
    assert len(cur["passive"]) == 78 and all(math.isfinite(v) for v in cur["passive"].values())

    fg = sb.FreeGSNKEMASTVerifier(ctx["mach"], geom["pf_active"], elements)
    kw = dict(
        pf_currents=mag["pf"], ip=float(mag["ip"]), beta_pol=snap.beta_pol, fvac=snap.b_centr * snap.r_centr,
        fl_meas=mag["fl"], bp_meas=mag["bp"], ref_mask=ctx["mask_efit"], gs_mod=ctx["gs_mod"],
    )
    # Missing P6 / passive currents are an error, not silently 0 A
    assert fg.solve_forward(**kw)["converged"] is False
    res = fg.solve_forward(p6_currents=cur["p6"], passive_currents=cur["passive"], **kw)
    assert res["n_passive_conductors"] == 78
    # `converged` must follow FreeGSNKE's GS residual, not "no exception was raised"
    assert math.isfinite(res["gs_relative_residual"])
    assert res["converged"] is (res["gs_relative_residual"] <= 1e-5)
    assert math.isfinite(res["fwd_med_fl_mWb"]) and math.isfinite(res["fwd_med_bp_mT"])


def test_tokamaker_fem_and_vde_stability(mast_28308_context):
    """Verify TokaMaker FEM equilibrium match + linear vertical instability (gamma_VDE) & wall eddy decay."""
    snap = mast_28308_context["snap"]
    tm = sb.TokaMakerMASTRunner(FAIRMAST_28308, nthreads=2)
    # Wall = FAIR-MAST pf_passive conductors; elements reaching into the limiter are dropped
    info = tm.passive_mesh_info
    assert info["n_elements"] == 78 and info["n_regions"] >= 10 and info["n_dropped"] <= 25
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
    # CHEASE recomputes q from the input p', FF' and boundary; it must match the input q(psi)
    assert ch["q_profile_med_rel_err_0p1_0p9"] < 0.02
    assert ch["q_axis_rel_err"] < 0.02
    assert math.isfinite(ch["beta_pol_rel_err"])
    assert abs(ch["aspect_ratio"] - (snap.r_geo / snap.a_minor)) < 0.05

    dc = sb.run_dcon_ideal_mhd(snap, nn=1)
    assert dc["available"] is True
    assert dc["converged"] is True
    assert dc["ideal_free_boundary_stable"] is True
    assert dc["dw_total"] > 0.0
    assert abs(dc["q95"] - snap.q95) < 0.25
    # Integrated from the axis: q_axis = 0.76 < 1, so the q = 1 surface is inside the domain
    assert dc["qlow"] == 0.0 and dc["q0"] < 1.0
    # No surface has ca1 < 0; ca1 == 0 (untested) covers at least the Mercier-unstable core
    assert dc["ballooning_unstable_frac"] == 0.0
    assert dc["mercier_unstable_frac"] <= dc["ballooning_not_tested_frac"] < 0.6


def test_chease_silent_exit_reports_a_reason(mast_28308_context, tmp_path):
    """A CHEASE that exits 0 without output is not converged and says why (persistence rows, 2026-12-07)."""
    stub = tmp_path / "chease"
    stub.write_text("#!/bin/sh\necho 'stub: stopped before the equilibrium'\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)
    ch = sb.run_chease_fixed_boundary(mast_28308_context["snap"], chease_bin=stub)
    assert ch["available"] is True and ch["converged"] is False
    assert "output_eqdsk=False" in ch["error"] and "stub: stopped before the equilibrium" in ch["error"]


def test_dcon_ballooning_sign_under_pressure_scaling(mast_28308_context):
    """Lowering the pressure may only turn surfaces ballooning-stable (old ca1 > 0 = unstable read 1.0 at 5 %)."""
    import dataclasses

    snap = mast_28308_context["snap"]
    full = sb.run_dcon_ideal_mhd(snap, nn=1)
    low = sb.run_dcon_ideal_mhd(
        dataclasses.replace(snap, pressure=snap.pressure * 0.05, pprime=snap.pprime * 0.05), nn=1
    )
    assert full["converged"] is True and low["converged"] is True
    assert low["ballooning_unstable_frac"] == 0.0
    assert low["mercier_unstable_frac"] == 0.0
    tested_stable_full = 1.0 - full["ballooning_not_tested_frac"] - full["ballooning_unstable_frac"]
    tested_stable_low = 1.0 - low["ballooning_not_tested_frac"] - low["ballooning_unstable_frac"]
    assert tested_stable_low > tested_stable_full + 0.2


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
    assert res["alfvex_tae_gaps_by_n_khz"] and all(lo < hi for lo, hi in res["alfvex_tae_gaps_by_n_khz"])
    assert res["alfvex_bae_top_khz"] < gap_hi


def test_load_rollout_records_codec_and_persistence_roles(tmp_path: Path):
    """Format B with truth/rollout/persistence slow blocks fills pred / codec_gt / persistence magnetics."""
    import torch

    nf = 30

    def _slow(fill: float) -> dict[str, np.ndarray]:
        return {
            "magnetics-flux_loop_flux": np.full((15, nf), fill, dtype=np.float32),
            "magnetics-b_field_pol_probe_ccbv_field": np.full((40, nf), fill, dtype=np.float32),
            "magnetics-b_field_pol_probe_obr_field": np.full((18, nf), fill, dtype=np.float32),
            "magnetics-b_field_pol_probe_obv_field": np.full((18, nf), fill, dtype=np.float32),
            "pf_active-coil_current": np.full((10, 2 * nf), fill, dtype=np.float32),
            "pf_active-solenoid_current": np.full((1, 2 * nf), fill, dtype=np.float32),
            "summary-ip": np.full((1, 2 * nf), 6.0e5 + fill, dtype=np.float32),
        }

    p_b = tmp_path / "decoded_rollouts_simbench.pt"
    torch.save(
        {"model_label": "m", "shots": {99999: {"n_frames": nf, "k0": 10, "t0_s": -0.05,
                                               "slow": {"truth": _slow(1.0), "rollout": _slow(2.0), "persistence": _slow(3.0)}}}},
        p_b,
    )
    _, _, recs = sb.load_rollout_records(p_b, cache_dir=tmp_path)
    r = recs[0]
    assert r["t0_s"] == -0.05
    assert float(r["codec_gt_mag"]["fl"][0, 0]) == 1.0
    assert float(r["pred_mag"]["fl"][0, 0]) == 2.0
    assert float(r["pers_mag"]["pf"][5, 3]) == 3.0
    assert r["pred_mag"]["pf"].shape == (nf, 11)

    # Hero bundle without t0_s and no cache entry: t0_s stays unknown instead of a -0.05 guess
    p_a = tmp_path / "hero_bundle.pt"
    torch.save({"metrics": {"step": 1}, "shot_data": [{"shot": 99999, "n_frames": nf, "k0": 10, "mirnov": {}, "traces": {}}]}, p_a)
    _, _, recs_a = sb.load_rollout_records(p_a, cache_dir=tmp_path)
    assert recs_a[0]["t0_s"] is None

    # Mirnov blocks named truth/rollout with every probe (frames, probes, 256, t_sub), as in the
    # IGNITE-MAST-v1 bundle, reach the scorer as one probe's (256, frames * t_sub) gt/gen
    rng = np.random.default_rng(1)
    truth = np.zeros((nf, 3, 256, 4), dtype=np.float32)
    truth[10:, 2] = rng.standard_normal((nf - 10, 256, 4))  # probe 2 varies most after k0 = 10
    p_v1 = tmp_path / "v1_bundle.pt"
    torch.save({"metrics": {"step": 1}, "shot_data": [{
        "shot": 99999, "n_frames": nf, "k0": 10, "t0_s": -0.04, "traces": {},
        "mirnov": {"mirnov_omv": {"truth": truth, "rollout": truth + 1.0}},
    }]}, p_v1)
    _, _, recs_v1 = sb.load_rollout_records(p_v1, cache_dir=tmp_path)
    m = recs_v1[0]["mirnov"]["mirnov_omv"]
    assert m["ch"] == 2 and m["gt"].shape == (256, nf * 4) and m["gen"].shape == (256, nf * 4)
    np.testing.assert_array_equal(m["gt"][:, 40:44], truth[10, 2])
    np.testing.assert_allclose(m["gen"] - m["gt"], 1.0, atol=1e-6)


def test_spectroscopy_without_gap_or_predicted_density():
    """No ALFVEX gap -> invalid (no invented band); no predicted n_e -> propagation metrics skipped."""
    n_frames, k0, t_sub = 40, 10, 20
    rng = np.random.default_rng(0)
    spec = -4.0 + 0.1 * rng.standard_normal((256, n_frames * t_sub))
    t_eq = np.linspace(0.0, 0.3, 31)
    kw = dict(
        mirnov_gt=spec, mirnov_gen=spec, k0=k0, n_frames=n_frames, t0_s=0.0, eq_times_s=t_eq,
        eq_b_axis_t=np.full_like(t_eq, 0.45), eq_r_mag_m=np.full_like(t_eq, 0.9), eq_q_core=np.full_like(t_eq, 1.2),
        ne_gt_core_m3=np.full(n_frames, 3e19),
    )
    assert sb.score_mirnov_alfven_spectroscopy(ne_gen_core_m3=None, **kw)["valid"] is False
    res = sb.score_mirnov_alfven_spectroscopy(ne_gen_core_m3=None, alfvex_gap_refs=[(0.1, [(60.0, 150.0)])], **kw)
    assert res["valid"] is True and res["gap_source"] == "alfvex_time_scaled"
    assert res["ne_gen_available"] is False and "ne_propagated_ftae_med_rel_err" not in res
    # A missing GT density frame is interpolated, not replaced by 2e19
    ne_gap = np.full(n_frames, 3e19)
    ne_gap[15] = np.nan
    kw["ne_gt_core_m3"] = ne_gap
    res2 = sb.score_mirnov_alfven_spectroscopy(ne_gen_core_m3=None, alfvex_gap_refs=[(0.1, [(60.0, 150.0)])], **kw)
    assert res2["gt_ftae_median_khz"] == pytest.approx(res["gt_ftae_median_khz"], rel=1e-9)


def test_passive_mesh_polygons_merge_and_drop():
    """Overlapping/touching conductors merge; ones reaching into the limiter or a coil are dropped."""
    from shapely.geometry import box

    lim = np.array([[0.5, -1.0], [1.5, -1.0], [1.5, 1.0], [0.5, 1.0]])
    els = [
        {"name": "a", "R": 1.80, "Z": 0.0, "dR": 0.02, "dZ": 0.50},
        {"name": "b", "R": 1.80, "Z": 0.25 + 0.20, "dR": 0.02, "dZ": 0.40},  # touches a
        {"name": "c", "R": 1.52, "Z": 0.0, "dR": 0.06, "dZ": 0.10},  # reaches into the limiter
        {"name": "d", "R": 0.30, "Z": 1.5, "dR": 0.05, "dZ": 0.05},  # inside a coil box
        {"name": "e", "R": 0.30, "Z": -1.5, "dR": 0.05, "dZ": 0.05},
    ]
    polys, info = sb._passive_mesh_polygons(els, lim, [box(0.25, 1.45, 0.35, 1.55)])
    names = sorted(n for n, _ in polys)
    assert names == ["a+b", "e"]
    assert sorted(info["dropped"]) == ["c", "d"]


@pytest.mark.skipif(not HAS_MAST_DATA, reason="FAIR-MAST #28308 not available")
def test_q_at_psi_norm_half_is_flux_surface_q():
    """q(psi_n=0.5) from psi contours matches the snapshot q profile, not EFM_Q(R) row 32 (midplane)."""
    z = sb._open_zarr_quiet(FAIRMAST_28308)
    eq = z["equilibrium"]
    t_eq = np.asarray(eq["time"][:])
    it = int(np.argmin(np.abs(t_eq - 0.38)))
    q_ser = sb.fairmast_q_at_psi_norm_series(eq, [it], psi_norm_target=0.5)
    assert np.isnan(q_ser[it - 1]) and math.isfinite(q_ser[it])
    snap = sb.load_fairmast_equilibrium_snapshot(FAIRMAST_28308, float(t_eq[it]), shot=28308)
    assert q_ser[it] == pytest.approx(float(np.interp(0.5, snap.psi_norm, snap.qpsi)), rel=0.03)
    assert q_ser[it] > snap.q_axis
    # The old proxy, midplane q(R) at R = 1.02 m, is far below the flux-surface value here
    assert float(eq["q"][32, it]) < 0.8 * q_ser[it]
