"""Tests for the five-branch N-D fitter, scale-anchor guard, contours, and correlation diagnostics."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from ihd_cosmo.analysis.correlations import (
    binned_covariance_residuals,
    cross_probe_tension,
    data_correlation_matrix,
    floor_by_epoch,
)
from ihd_cosmo.analysis.fitter import (
    MatchSpec,
    ScaleAnchorError,
    fit_dataset,
    profile_contour_2d,
)
from ihd_cosmo.constants import AUDIT_STAMP_LEGACY, Branch
from ihd_cosmo.datasets.loaders import load_builtin
from ihd_cosmo.datasets.schema import GaussianDataset, Observable
from ihd_cosmo.physics.background import IHDModel, LCDMModel, build_model
from ihd_cosmo.physics.observables import D_H, D_M, sound_horizon_eh98


def test_desi_dr2_free_vs_lcdm_and_frozen_branch_dof():
    desi = load_builtin("desi_dr2_bao")
    spec = MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.FREE, compare=(Branch.LCDM, Branch.FROZEN))
    res = fit_dataset(spec, desi)
    assert abs(res.primary.params["omega_m0"] - 0.297) < 0.005
    assert abs(res.delta_chi2_vs_lcdm) < 0.5
    assert res.comparisons["frozen"].n_free_bg == 0
    assert res.primary.n_free_bg == 1


def test_theory_closure_fits_H0_with_fixed_c_pi2_over_4():
    desi = load_builtin("desi_dr2_bao")
    spec = MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.THEORY_CLOSURE, anchor="bbn")
    res = fit_dataset(spec, desi)
    assert res.primary.n_free_bg == 1
    assert 65.0 < res.primary.params["H0"] < 70.5
    assert np.isclose(res.primary.params["c"], np.pi**2 / 4.0, rtol=1e-12)


def test_review_focus_unanchored_c_contour_raises_scale_anchor_error():
    desi = load_builtin("desi_dr2_bao")
    spec = MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.FREE, anchor="none")
    with pytest.raises(ScaleAnchorError, match="anchor"):
        profile_contour_2d(spec, desi, "omega_m0", "c")


def test_anchored_bbn_contour_and_correlation_matrix():
    desi = load_builtin("desi_dr2_bao")
    R = data_correlation_matrix(desi)
    assert R.shape == (13, 13) and np.allclose(np.diag(R), 1.0)
    assert np.all((R >= -1.0 - 1e-12) & (R <= 1.0 + 1e-12))
    spec = MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.FREE, anchor="bbn")
    t0 = time.perf_counter()
    contour = profile_contour_2d(spec, desi, "omega_m0", "c", grid_size=7)
    elapsed = time.perf_counter() - t0
    assert contour["delta_chi2"].shape == (7, 7) and np.nanmin(contour["delta_chi2"]) == pytest.approx(0.0, abs=1e-6)
    assert elapsed < 2.0


def test_fixed_branches_zero_free_bg_and_derived_params():
    desi = load_builtin("desi_dr2_bao")
    for branch in (Branch.FROZEN, Branch.THEORY_PLANCK, Branch.THEORY_REGISTERED):
        spec = MatchSpec(dataset_name="desi_dr2_bao", branch=branch)
        res = fit_dataset(spec, desi)
        assert res.primary.n_free_bg == 0
        assert res.primary.intervals_1sigma == {}
        assert res.primary.intervals_2sigma == {}
        for key in ("omega_m0", "H0", "alpha_I", "c"):
            assert key in res.primary.params
            assert res.primary.params[key] is not None
        if branch in (Branch.THEORY_PLANCK, Branch.THEORY_REGISTERED):
            assert np.isclose(res.primary.params["c"], np.pi**2 / 4.0, rtol=1e-12)

    # Unanchored free branch keeps c as None with explanatory note
    free_res = fit_dataset(MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.FREE, anchor="none"), desi)
    assert free_res.primary.params["c"] is None
    assert "omega_m0" in free_res.primary.params
    assert "alpha_I" in free_res.primary.params
    assert "H0" in free_res.primary.params
    assert any("anchor" in w.lower() for w in free_res.primary.warnings)


def test_w0wa_fit_unanchored_and_anchored():
    desi = load_builtin("desi_dr2_bao")
    spec_un = MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.W0WA, compare=(Branch.LCDM,))
    res_un = fit_dataset(spec_un, desi)
    assert res_un.primary.n_free_bg == 3
    assert {"omega_m0", "w0", "wa"} <= set(res_un.primary.params.keys())
    assert res_un.primary.chi2 <= res_un.comparisons["lcdm"].chi2 + 1e-4

    spec_anc = MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.W0WA, anchor="bbn", compare=(Branch.LCDM,))
    res_anc = fit_dataset(spec_anc, desi)
    assert res_anc.primary.n_free_bg == 5
    assert {"omega_b", "omega_c", "h", "omega_m0", "H0", "w0", "wa"} <= set(res_anc.primary.params.keys())
    assert res_anc.primary.chi2 <= res_anc.comparisons["lcdm"].chi2 + 1e-2

    c_w = profile_contour_2d(spec_un, desi, "w0", "wa", grid_size=5)
    assert c_w["delta_chi2"].shape == (5, 5)
    assert np.nanmin(c_w["delta_chi2"]) == pytest.approx(0.0, abs=1e-6)


def test_match_spec_and_fit_result_json_roundtrip():
    desi = load_builtin("desi_dr2_bao")
    spec = MatchSpec(
        dataset_name="desi_dr2_bao",
        branch=Branch.FREE,
        compare=(Branch.LCDM, Branch.FROZEN),
        anchor="bbn",
        backend="pure-python",
        profile_nuisance=True,
        legacy_audit=False,
    )
    roundtrip = MatchSpec.from_json(spec.to_json())
    assert roundtrip == spec

    res = fit_dataset(spec, desi)
    payload = json.loads(res.to_json())
    assert set(payload.keys()) == {"spec", "primary", "comparisons", "delta_chi2_vs_lcdm", "provenance"}
    assert set(payload["spec"].keys()) >= {
        "dataset_name",
        "branch",
        "compare",
        "anchor",
        "backend",
        "profile_nuisance",
        "legacy_audit",
        "data_path",
        "cov_path",
    }
    assert set(payload["primary"].keys()) >= {
        "chi2",
        "params",
        "n_free_bg",
        "dof",
        "p_value",
        "aic",
        "bic",
        "intervals_1sigma",
        "intervals_2sigma",
        "profiled_nuisances",
        "per_probe_chi2",
        "warnings",
    }
    assert set(payload["comparisons"].keys()) == {"lcdm", "frozen"}
    assert set(payload["provenance"].keys()) >= {
        "branch",
        "backend",
        "band_constant",
        "audit_stamp",
        "evidence_class",
        "open_gates",
    }
    assert payload["provenance"]["audit_stamp"] is None
    assert payload["primary"]["dof"] > 0
    assert 0.0 <= payload["primary"]["p_value"] <= 1.0
    assert np.isfinite(payload["primary"]["aic"]) and np.isfinite(payload["primary"]["bic"])
    assert payload["primary"]["params"]["c"] is not None
    lo, hi = payload["primary"]["intervals_1sigma"]["omega_m0"]
    lo2, hi2 = payload["primary"]["intervals_2sigma"]["omega_m0"]
    assert lo2 <= lo <= payload["primary"]["params"]["omega_m0"] <= hi <= hi2


def test_legacy_audit_stamps_provenance():
    desi = load_builtin("desi_dr2_bao")
    spec = MatchSpec(
        dataset_name="desi_dr2_bao",
        branch=Branch.FROZEN,
        legacy_audit=True,
    )
    res = fit_dataset(spec, desi)
    payload = res.to_dict()
    assert payload["provenance"]["audit_stamp"] == AUDIT_STAMP_LEGACY
    assert payload["spec"]["legacy_audit"] is True


def test_binned_covariance_residuals():
    rng = np.random.default_rng(42)
    z = np.linspace(0.02, 2.0, 60)
    # Correlated SPD covariance matrix
    a = rng.normal(size=(60, 60)) * 0.01
    cov = a @ a.T + np.eye(60) * 0.04
    residuals = np.full(60, 0.15)
    out = binned_covariance_residuals(z, residuals, cov, n_bins=12)
    assert len(out["z_bin"]) == 12
    assert np.allclose(out["residuals_bin"], 0.15, atol=1e-12)
    assert out["cov_bin"].shape == (12, 12)
    assert np.all(out["sigma_bin"] > 0.0)
    assert np.allclose(np.diag(out["corr_bin"]), 1.0)

    # Small-N passthrough
    out_small = binned_covariance_residuals(z[:5], residuals[:5], cov[:5, :5], n_bins=12)
    assert len(out_small["z_bin"]) == 5
    assert np.allclose(out_small["residuals_bin"], residuals[:5])


def test_cross_probe_tension():
    desi = load_builtin("desi_dr2_bao")
    res_desi = fit_dataset(MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.LCDM), desi)

    # Build a synthetic BAO dataset at noticeably higher Omega_m0 = 0.36
    m_shift = LCDMModel(omega_m0=0.36, H0=67.5)
    rd = sound_horizon_eh98(0.02233, 0.36, 0.675)
    z_syn = np.array([0.5, 0.8, 1.3, 2.33])
    obs_syn = [Observable.DM_OVER_RD, Observable.DH_OVER_RD] * 4
    z_full = np.repeat(z_syn, 2)
    vals = np.array(
        [
            val
            for z in z_syn
            for val in (D_M(m_shift, z) / rd, D_H(m_shift, z) / rd)
        ]
    )
    sig = 0.01 * vals
    ds_shift = GaussianDataset(
        name="synth_high_om",
        z=z_full,
        observables=obs_syn,
        values=vals,
        cov=np.diag(sig * sig),
    )
    res_shift = fit_dataset(MatchSpec(dataset_name="synth_high_om", branch=Branch.LCDM), ds_shift)

    tension = cross_probe_tension({"desi_dr2_bao": res_desi, "synth_high_om": res_shift}, param="omega_m0")
    assert tension["param"] == "omega_m0"
    assert len(tension["pairs"]) == 1
    assert tension["max_tension_sigma"] > 2.0


def test_floor_by_epoch_in_band_and_out_of_band():
    m = build_model(Branch.THEORY_PLANCK)
    assert isinstance(m, IHDModel)
    edges = [0.0, 0.4, 0.8, 1.5, 2.4]

    # Exact synthetic H(z) from IHD -> all bins inside [0.978, 1.0]
    z_h = np.array([0.1, 0.25, 0.35, 0.5, 0.65, 0.75, 0.9, 1.15, 1.4, 1.7, 2.0, 2.3])
    ds_h = GaussianDataset(
        name="hz_ihd_synth",
        z=z_h,
        observables=[Observable.H_Z] * len(z_h),
        values=m.H(z_h),
        cov=np.diag((0.02 * m.H(z_h)) ** 2),
    )
    fe = floor_by_epoch(ds_h, m, edges)
    assert fe["all_in_band"] is True
    assert fe["bin_cov"].shape == (4, 4)
    assert np.all((fe["rho_I_over_eps_I"] >= 0.978) & (fe["rho_I_over_eps_I"] <= 1.0))

    # Perturbed H(z) in second bin -> breaks [0.978, 1.0]
    vals_bad = m.H(z_h).copy()
    vals_bad[(z_h >= 0.4) & (z_h < 0.8)] *= 1.12
    ds_bad = GaussianDataset(
        name="hz_bad_synth",
        z=z_h,
        observables=[Observable.H_Z] * len(z_h),
        values=vals_bad,
        cov=np.diag((0.02 * m.H(z_h)) ** 2),
    )
    fe_bad = floor_by_epoch(ds_bad, m, edges)
    assert fe_bad["all_in_band"] is False

    # Direct FLOOR_RATIO observations
    ds_fr = GaussianDataset(
        name="floor_direct",
        z=z_h,
        observables=[Observable.FLOOR_RATIO] * len(z_h),
        values=m.F_I(z_h),
        cov=np.eye(len(z_h)) * 1e-6,
    )
    fe_fr = floor_by_epoch(ds_fr, m, edges)
    assert fe_fr["all_in_band"] is True
    assert fe_fr["bin_cov"].shape == (4, 4)

    # Non-IHD model rejected
    with pytest.raises(TypeError, match="IHDModel"):
        floor_by_epoch(ds_h, build_model(Branch.LCDM), edges)


def test_floor_by_epoch_on_desi_bao():
    m = build_model(Branch.THEORY_PLANCK)
    desi = load_builtin("desi_dr2_bao")
    fe = floor_by_epoch(desi, m, [0.0, 0.6, 1.2, 2.5])
    assert fe["bin_cov"].shape == (3, 3)
    assert np.all(np.isfinite(fe["rho_I_over_eps_I"]))
    assert np.all(np.isfinite(fe["errors"]))


def test_anchor_cc_without_hz_raises_scale_anchor_error():
    desi = load_builtin("desi_dr2_bao")
    spec = MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.FREE, anchor="cc")
    with pytest.raises(ScaleAnchorError, match="H_Z"):
        fit_dataset(spec, desi)
    with pytest.raises(ScaleAnchorError, match="H_Z"):
        profile_contour_2d(spec, desi, "omega_m0", "c")


def test_w0wa_contour_profiles_complementary_and_anchored_params():
    from ihd_cosmo.analysis.fitter import BBN_OMEGA_B_MEAN, BBN_OMEGA_B_SIGMA
    from ihd_cosmo.analysis.likelihood import evaluate_likelihood
    from ihd_cosmo.physics.background import W0WAModel

    desi = load_builtin("desi_dr2_bao")
    # 1. Unanchored (omega_m0, w0) profiles over wa instead of slicing at primary wa
    spec_un = MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.W0WA, anchor="none")
    fit_un = fit_dataset(spec_un, desi)
    c_om_w0 = profile_contour_2d(spec_un, desi, "omega_m0", "w0", grid_size=5)
    assert c_om_w0["delta_chi2"].shape == (5, 5)
    assert np.nanmin(c_om_w0["delta_chi2"]) == pytest.approx(0.0, abs=1e-6)
    wa_best = float(fit_un.primary.params["wa"])
    h0_best = float(fit_un.primary.params["H0"])
    # Check an off-center point: profiled chi2 must be strictly better than (or <=) fixed-wa slice
    improvements = []
    for ix, om_v in enumerate(c_om_w0["x"]):
        for iy, w0_v in enumerate(c_om_w0["y"]):
            chi2_slice = evaluate_likelihood(
                W0WAModel(omega_m0=float(om_v), H0=h0_best, w0=float(w0_v), wa=wa_best),
                desi,
                profile_nuisance=True,
            ).chi2
            chi2_prof = float(c_om_w0["chi2"][ix, iy])
            assert chi2_prof <= chi2_slice + 1e-4
            improvements.append(chi2_slice - chi2_prof)
    assert max(improvements) > 0.1

    # 2. Anchored (w0, wa) with BBN profiles over (omega_m0, H0, omega_b) instead of fixing H0/omega_b
    spec_bbn = MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.W0WA, anchor="bbn")
    fit_bbn = fit_dataset(spec_bbn, desi)
    c_w_bbn = profile_contour_2d(spec_bbn, desi, "w0", "wa", grid_size=5)
    assert c_w_bbn["delta_chi2"].shape == (5, 5)
    assert np.nanmin(c_w_bbn["delta_chi2"]) == pytest.approx(0.0, abs=1e-6)
    h0_bbn = float(fit_bbn.primary.params["H0"])
    wb_bbn = float(fit_bbn.primary.params["omega_b"])
    om_bbn = float(fit_bbn.primary.params["omega_m0"])
    bbn_pen = ((wb_bbn - BBN_OMEGA_B_MEAN) / BBN_OMEGA_B_SIGMA) ** 2
    improvements_bbn = []
    for ix, w0_v in enumerate(c_w_bbn["x"]):
        for iy, wa_v in enumerate(c_w_bbn["y"]):
            m_fix = W0WAModel(omega_m0=om_bbn, H0=h0_bbn, w0=float(w0_v), wa=float(wa_v))
            rd_fix = sound_horizon_eh98(wb_bbn, om_bbn, h0_bbn / 100.0)
            chi2_slice = evaluate_likelihood(
                m_fix, desi, profile_nuisance=False, r_d=rd_fix, omega_b=wb_bbn
            ).chi2 + bbn_pen
            chi2_prof = float(c_w_bbn["chi2"][ix, iy])
            if np.isfinite(chi2_prof):
                assert chi2_prof <= chi2_slice + 1e-4
                improvements_bbn.append(chi2_slice - chi2_prof)
    assert max(improvements_bbn) > 0.1


def test_contour_rejects_fixed_and_closure_branches_and_stamps_legacy_comparisons():
    desi = load_builtin("desi_dr2_bao")
    for branch in (Branch.FROZEN, Branch.THEORY_PLANCK, Branch.THEORY_REGISTERED, Branch.THEORY_CLOSURE):
        spec = MatchSpec(dataset_name="desi_dr2_bao", branch=branch, anchor="bbn")
        with pytest.raises(ValueError, match="2D parameter contours"):
            profile_contour_2d(spec, desi, "omega_m0", "c")

    # legacy_audit=True on LCDM primary with an IHD comparison still stamps audit_stamp
    spec_leg = MatchSpec(
        dataset_name="desi_dr2_bao",
        branch=Branch.LCDM,
        compare=(Branch.FROZEN,),
        legacy_audit=True,
    )
    res_leg = fit_dataset(spec_leg, desi)
    assert res_leg.provenance["audit_stamp"] == AUDIT_STAMP_LEGACY
    assert res_leg.provenance["L_is_legacy"] is True


def test_fixed_and_closure_rd_parity_under_bbn_and_cmb_anchors():
    from ihd_cosmo.analysis.fitter import BBN_OMEGA_B_MEAN, augment_dataset_for_spec
    from ihd_cosmo.analysis.likelihood import evaluate_likelihood
    from ihd_cosmo.physics.camb_backend import camb_background, is_camb_available

    desi = load_builtin("desi_dr2_bao")

    # 1. THEORY_PLANCK + anchor='bbn' reports exact EH98 r_d used for chi2 (not preset.r_d)
    spec_bbn = MatchSpec(
        dataset_name="desi_dr2_bao",
        branch=Branch.THEORY_PLANCK,
        anchor="bbn",
    )
    res_bbn = fit_dataset(spec_bbn, desi)
    m_tp = build_model(Branch.THEORY_PLANCK)
    expected_rd_eh98 = sound_horizon_eh98(BBN_OMEGA_B_MEAN, m_tp.omega_m0, m_tp.H0 / 100.0)
    assert res_bbn.primary.params["r_d"] == pytest.approx(expected_rd_eh98, rel=1e-12)
    assert res_bbn.primary.params["omega_b"] == pytest.approx(BBN_OMEGA_B_MEAN, rel=1e-12)
    ev_bbn = evaluate_likelihood(
        m_tp,
        desi,
        profile_nuisance=False,
        r_d=res_bbn.primary.params["r_d"],
        omega_b=res_bbn.primary.params["omega_b"],
    )
    assert res_bbn.primary.chi2 == pytest.approx(ev_bbn.chi2, abs=1e-12)

    # 2. All fixed/closure branches under anchor='cmb' evaluate r_d like-for-like (no A_bao profiling)
    spec_cmb = MatchSpec(
        dataset_name="desi_dr2_bao",
        branch=Branch.THEORY_PLANCK,
        compare=(Branch.FROZEN, Branch.THEORY_REGISTERED, Branch.THEORY_CLOSURE, Branch.FREE, Branch.LCDM),
        anchor="cmb",
        profile_nuisance=True,
    )
    eff_cmb, _ = augment_dataset_for_spec(spec_cmb, desi)
    res_cmb = fit_dataset(spec_cmb, desi)
    for key, summary in [(Branch.THEORY_PLANCK.value, res_cmb.primary), *res_cmb.comparisons.items()]:
        assert "A_bao" not in summary.profiled_nuisances, f"{key} silently profiled A_bao under anchor='cmb'"
        assert summary.params["r_d"] is not None
        assert summary.params["omega_b"] is not None
        wb = float(summary.params["omega_b"])
        rd = float(summary.params["r_d"])
        m_s = summary._model
        assert m_s is not None
        assert rd == pytest.approx(sound_horizon_eh98(wb, m_s.omega_m0, m_s.H0 / 100.0), rel=1e-12)
        ev_s = evaluate_likelihood(m_s, eff_cmb, profile_nuisance=False, r_d=rd, omega_b=wb)
        assert summary.chi2 == pytest.approx(ev_s.chi2, abs=1e-12)

    # 3. anchor='bbn' with explicit fixed_omega_b skips bbn_omega_b_prior penalty & prior point
    spec_fix_wb = MatchSpec(
        dataset_name="desi_dr2_bao",
        branch=Branch.FREE,
        anchor="bbn",
        fixed_omega_b=0.0235,
    )
    res_fix_wb = fit_dataset(spec_fix_wb, desi)
    assert "bbn_omega_b_prior" not in res_fix_wb.primary.per_probe_chi2
    assert res_fix_wb.primary.n_data == desi.n_data
    ev_fix_wb = evaluate_likelihood(
        res_fix_wb.primary._model,
        desi,
        profile_nuisance=False,
        r_d=res_fix_wb.primary.params["r_d"],
        omega_b=0.0235,
    )
    assert res_fix_wb.primary.chi2 == pytest.approx(ev_fix_wb.chi2, abs=1e-12)

    # 4. CAMB backend reports exact CAMB r_drag used (not preset.r_d) when available
    if is_camb_available():
        spec_camb = MatchSpec(
            dataset_name="desi_dr2_bao",
            branch=Branch.THEORY_PLANCK,
            anchor="bbn",
            backend="camb-background",
        )
        res_camb = fit_dataset(spec_camb, desi)
        h = m_tp.H0 / 100.0
        oc = m_tp.omega_m0 * h * h - BBN_OMEGA_B_MEAN - (0.06 / 93.14)
        rd_camb = camb_background(m_tp, omega_b=BBN_OMEGA_B_MEAN, omega_c=oc).r_drag
        assert res_camb.primary.params["r_d"] == pytest.approx(rd_camb, rel=1e-12)


def test_open_gates_canonical_parity_across_model_explain_and_fit():
    from ihd_cosmo.constants import IHD_OPEN_GATES
    from ihd_cosmo.explain import explain

    desi = load_builtin("desi_dr2_bao")
    for branch in Branch:
        expected = list(IHD_OPEN_GATES) if branch not in (Branch.LCDM, Branch.W0WA) else []
        assert build_model(branch).provenance()["open_gates"] == expected
        assert list(explain(branch.value).open_gates) == expected
        fit_res = fit_dataset(MatchSpec(dataset_name="desi_dr2_bao", branch=branch), desi)
        assert fit_res.provenance["open_gates"] == expected
