"""Tests for the covariance-exact & tabulated-grid likelihood engine and nuisance profiling."""

from __future__ import annotations

import numpy as np
import pytest

from ihd_cosmo.analysis.likelihood import LikelihoodEvaluation, evaluate_likelihood
from ihd_cosmo.constants import C_LIGHT_KMS, Branch
from ihd_cosmo.datasets.loaders import load_builtin
from ihd_cosmo.datasets.schema import (
    GaussianDataset,
    JointDataset,
    Observable,
    TabulatedGridDataset,
)
from ihd_cosmo.physics.background import build_model
from ihd_cosmo.physics.camb_backend import is_camb_available
from ihd_cosmo.physics.observables import (
    D_H,
    D_L,
    D_M,
    D_V,
    S8,
    cmb_distance_priors_analytic,
    distance_modulus,
    f_sigma8,
    ihd_native_diagnostics,
)


def test_desi_dr2_bao_profiled_chi2_matches_ihd_cal_017():
    desi = load_builtin("desi_dr2_bao")
    m = build_model(Branch.FREE, omega_m0=0.297, H0=67.8)
    ev = evaluate_likelihood(m, desi, profile_nuisance=True)
    assert isinstance(ev, LikelihoodEvaluation)
    assert np.isclose(ev.chi2, 10.2010426, atol=2e-2)
    assert np.isclose(np.sum(ev.whitened_pulls**2), ev.chi2, rtol=1e-12)
    assert "A_bao" in ev.profiled_nuisances
    assert np.isclose(
        ev.profiled_nuisances["r_d_profiled"],
        C_LIGHT_KMS / (m.H0 * ev.profiled_nuisances["A_bao"]),
        rtol=1e-12,
    )
    assert np.isclose(
        ev.profiled_nuisances["h_rd"],
        C_LIGHT_KMS / (100.0 * ev.profiled_nuisances["A_bao"]),
        rtol=1e-12,
    )
    assert np.allclose(
        ev.marginal_pulls,
        ev.residuals / np.sqrt(np.diag(desi.cov)),
        rtol=1e-12,
    )


def test_sn_analytic_magnitude_offset_profiling_exact():
    m = build_model(Branch.THEORY_PLANCK)
    z = np.array([0.05, 0.2, 0.5, 1.0])
    true_offset = -19.32
    mu_obs = distance_modulus(m, z) + true_offset
    ds = GaussianDataset(
        name="sn_synth",
        z=z,
        observables=[Observable.MU] * 4,
        values=mu_obs,
        cov=np.eye(4) * 0.01,
    )
    ev = evaluate_likelihood(m, ds, profile_nuisance=True)
    assert ev.chi2 < 1e-20
    assert np.isclose(ev.profiled_nuisances["delta_M"], true_offset, atol=1e-12)


def test_sn_and_dl_respect_separate_z_cmb_and_z_hel():
    m = build_model(Branch.THEORY_PLANCK)
    z_cmb = np.array([0.1, 0.5, 1.0])
    z_hel = np.array([0.102, 0.505, 1.008])
    mu_obs = distance_modulus(m, z_cmb, z_hel=z_hel)
    dl_obs = D_L(m, z_cmb, z_hel=z_hel)

    ds_mu = GaussianDataset(
        name="sn_hel",
        z=z_cmb,
        observables=[Observable.MU] * 3,
        values=mu_obs,
        cov=np.eye(3) * 0.01,
        metadata={"z_hel": z_hel},
    )
    ev_mu = evaluate_likelihood(m, ds_mu, profile_nuisance=False)
    assert ev_mu.chi2 < 1e-20

    ds_dl = GaussianDataset(
        name="dl_hel",
        z=z_cmb,
        observables=[Observable.D_L] * 3,
        values=dl_obs,
        cov=np.eye(3) * 1.0,
        metadata={"z_hel": z_hel},
    )
    ev_dl = evaluate_likelihood(m, ds_dl, profile_nuisance=False)
    assert ev_dl.chi2 < 1e-20


def test_joint_gaussian_plus_tabulated_grid_eval():
    joint = JointDataset([load_builtin("desi_dr2_bao"), load_builtin("sdss_dr16_grid")])
    m = build_model(Branch.THEORY_PLANCK)
    ev = evaluate_likelihood(m, joint, profile_nuisance=False, r_d=147.3467335)
    assert set(ev.per_probe_chi2.keys()) == {"desi_dr2_bao", "sdss_dr16_grid"}
    assert np.isclose(ev.chi2, sum(ev.per_probe_chi2.values()), rtol=1e-12)
    assert ev.n_points == 14
    assert ev.whitened_pulls is None
    assert ev.residuals is None
    assert ev.marginal_pulls is None


def test_growth_sigma8_0_profiling_exact_and_mixed_dataset():
    m = build_model(Branch.THEORY_PLANCK)
    z = np.array([0.2, 0.51, 0.85, 1.48])
    true_s8 = 0.793
    fs8_obs = f_sigma8(m, z, sigma8_0=true_s8)
    cov = np.array(
        [
            [0.0004, 0.00005, 0.0, 0.0],
            [0.00005, 0.0005, 0.00004, 0.0],
            [0.0, 0.00004, 0.0006, 0.0],
            [0.0, 0.0, 0.0, 0.0009],
        ]
    )
    ds = GaussianDataset(
        name="fs8_synth",
        z=z,
        observables=[Observable.FSIGMA8] * 4,
        values=fs8_obs,
        cov=cov,
    )
    ev = evaluate_likelihood(m, ds, profile_nuisance=True)
    assert ev.chi2 < 1e-20
    assert np.isclose(ev.profiled_nuisances["sigma8_0"], true_s8, atol=1e-12)

    # Fixed sigma8_0 disables profiling for sigma8_0
    ev_fixed = evaluate_likelihood(m, ds, profile_nuisance=True, sigma8_0=true_s8)
    assert ev_fixed.chi2 < 1e-20
    assert "sigma8_0" not in ev_fixed.profiled_nuisances

    # Mixed H(z) + fsigma8 (cc_growth_demo) and mixed BAO + fsigma8 (euclid_2027_blind)
    cc = load_builtin("cc_growth_demo")
    ev_cc = evaluate_likelihood(m, cc, profile_nuisance=True)
    assert np.isfinite(ev_cc.chi2) and ev_cc.chi2 > 0.0
    assert "sigma8_0" in ev_cc.profiled_nuisances

    euclid = load_builtin("euclid_2027_blind")
    ev_euc = evaluate_likelihood(m, euclid, profile_nuisance=True)
    assert np.isfinite(ev_euc.chi2)
    assert {"A_bao", "sigma8_0"} <= set(ev_euc.profiled_nuisances.keys())


def test_cmb_priors_and_all_16_observables_dispatch():
    m = build_model(Branch.THEORY_PLANCK)
    wb = 0.02249103782602182

    # Builtin CMB priors
    p18 = load_builtin("cmb_planck_2018")
    ev_p18 = evaluate_likelihood(m, p18, omega_b=wb)
    assert np.isfinite(ev_p18.chi2) and ev_p18.chi2 < 10.0
    assert ev_p18.warnings == []

    desi_cmb = load_builtin("cmb_desi_app_a")
    ev_desi_cmb = evaluate_likelihood(m, desi_cmb, omega_b=wb)
    assert np.isfinite(ev_desi_cmb.chi2) and ev_desi_cmb.chi2 > 0.0

    # Synthetic dataset containing all 16 Observable enum members
    z_all = np.array(
        [
            0.5,  # DM_OVER_RD
            0.5,  # DH_OVER_RD
            0.5,  # DV_OVER_RD
            0.5,  # H_Z
            0.5,  # MU
            0.5,  # D_L
            0.5,  # FSIGMA8
            0.0,  # S8
            0.5,  # OMEGA_I
            0.5,  # DELTA
            0.5,  # FLOOR_RATIO
            1089.92,  # THETA_STAR
            1089.92,  # R_CMB
            1089.92,  # LA_CMB
            1089.92,  # OMEGA_B
            1089.92,  # OMEGA_BC
        ]
    )
    obs_all = [
        Observable.DM_OVER_RD,
        Observable.DH_OVER_RD,
        Observable.DV_OVER_RD,
        Observable.H_Z,
        Observable.MU,
        Observable.D_L,
        Observable.FSIGMA8,
        Observable.S8,
        Observable.OMEGA_I,
        Observable.DELTA,
        Observable.FLOOR_RATIO,
        Observable.THETA_STAR,
        Observable.R_CMB,
        Observable.LA_CMB,
        Observable.OMEGA_B,
        Observable.OMEGA_BC,
    ]
    rd = 147.34673351880414
    s8_0 = 0.8075215141193277
    priors = cmb_distance_priors_analytic(m, omega_b=wb, z_star=1089.92)
    diag = ihd_native_diagnostics(m, 0.5)
    h = m.H0 / 100.0
    vals_all = np.array(
        [
            D_M(m, 0.5) / rd,
            D_H(m, 0.5) / rd,
            D_V(m, 0.5) / rd,
            m.H(0.5),
            distance_modulus(m, 0.5),
            D_L(m, 0.5),
            f_sigma8(m, 0.5, sigma8_0=s8_0),
            S8(m, sigma8_0=s8_0),
            float(diag["Omega_I"][0]),
            float(diag["Delta"][0]),
            float(diag["floor_ratio"][0]),
            np.pi / priors["l_A"],
            priors["R"],
            priors["l_A"],
            wb,
            m.omega_m0 * h * h - 0.06 / 93.14,
        ]
    )
    ds_all = GaussianDataset(
        name="all_16_obs",
        z=z_all,
        observables=obs_all,
        values=vals_all,
        cov=np.eye(len(obs_all)) * 0.01,
    )
    ev_all = evaluate_likelihood(
        m, ds_all, profile_nuisance=False, r_d=rd, sigma8_0=s8_0, omega_b=wb
    )
    assert ev_all.chi2 < 1e-20
    assert ev_all.n_points == 16

    # Non-IHD model rejects IHD-native observables
    lcdm = build_model(Branch.LCDM)
    ds_ihd_only = GaussianDataset(
        name="ihd_only",
        z=np.array([0.5]),
        observables=[Observable.OMEGA_I],
        values=np.array([0.5]),
        cov=np.array([[0.01]]),
    )
    with pytest.raises(TypeError, match="IHDModel"):
        evaluate_likelihood(lcdm, ds_ihd_only)


def test_tabulated_grid_oob_warning_and_none_pulls():
    sdss = load_builtin("sdss_dr16_grid")
    # Extreme H0/omega_m0 pushes D_V / r_d far outside the [3.44, 5.15] SDSS MGS grid
    m_oob = build_model(Branch.FREE, omega_m0=0.95, H0=120.0)
    ev = evaluate_likelihood(m_oob, sdss, profile_nuisance=False, r_d=147.35)
    assert ev.residuals is None
    assert ev.marginal_pulls is None
    assert ev.whitened_pulls is None
    assert ev.n_points == 1
    assert np.isfinite(ev.chi2) and ev.chi2 > 0.0
    assert any("out-of-bounds" in w.lower() or "oob" in w.lower() for w in ev.warnings)

    # Multi-dimensional grid with per-axis single redshift
    ax0 = np.linspace(30.0, 40.0, 5)
    ax1 = np.linspace(7.0, 11.0, 5)
    g0, g1 = np.meshgrid(ax0, ax1, indexing="ij")
    grid_2d = TabulatedGridDataset(
        name="test_2d_oob",
        z=2.33,
        observables=[Observable.DM_OVER_RD, Observable.DH_OVER_RD],
        axes=[ax0, ax1],
        chi2_grid=(g0 - 35.0) ** 2 + (g1 - 9.0) ** 2,
    )
    ev_2d = evaluate_likelihood(m_oob, grid_2d, r_d=147.35)
    assert ev_2d.residuals is None
    assert any("out-of-bounds" in w.lower() or "oob" in w.lower() for w in ev_2d.warnings)


def test_invalid_inputs_and_missing_parameters():
    m_free = build_model(Branch.FREE, omega_m0=0.3, H0=70.0)
    desi = load_builtin("desi_dr2_bao")
    with pytest.raises(ValueError, match="backend"):
        evaluate_likelihood(m_free, desi, backend="unknown-backend")
    with pytest.raises(ValueError, match="r_d"):
        evaluate_likelihood(m_free, desi, profile_nuisance=False)


@pytest.mark.skipif(not is_camb_available(), reason="optional [camb] not installed")
def test_camb_background_backend_likelihood():
    m = build_model(Branch.THEORY_PLANCK)
    wb = 0.02249103782602182
    desi = load_builtin("desi_dr2_bao")
    desi_cmb = load_builtin("cmb_desi_app_a")
    joint = JointDataset([desi, desi_cmb])

    ev = evaluate_likelihood(
        m,
        joint,
        profile_nuisance=False,
        omega_b=wb,
        backend="camb-background",
    )
    assert set(ev.per_probe_chi2.keys()) == {"desi_dr2_bao", "cmb_desi_app_a"}
    assert np.isclose(ev.chi2, sum(ev.per_probe_chi2.values()), rtol=1e-12)
    # With CAMB's exact recombination theta_star and r_drag, DESI CMB + BAO chi2 is small
    assert ev.per_probe_chi2["cmb_desi_app_a"] < 5.0
    assert np.isfinite(ev.per_probe_chi2["desi_dr2_bao"])
