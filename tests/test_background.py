import numpy as np
import pytest
from ihd_cosmo.constants import Branch, L_HBAR, L_OLD
from ihd_cosmo.physics.background import IHDModel, LCDMModel, build_model


def test_frozen_branch_matches_ihd_cal_016():
    m = build_model(Branch.FROZEN)
    assert np.isclose(m.L, L_HBAR, rtol=1e-12)
    assert np.isclose(m.omega_m0, 0.307680441866563, atol=1e-9)
    assert np.isclose(m.w_I(0.0), -0.997796621, atol=1e-7)
    assert np.isclose(m.E2(0.0), 1.0, atol=1e-13)


def test_exact_analytic_difference_identity():
    m = build_model(Branch.FROZEN)
    lcdm = LCDMModel(omega_m0=m.omega_m0, H0=m.H0, omega_r0=m.omega_r0)
    z = np.array([0.0, 0.5, 1.0, 2.0, 10.0])
    np.testing.assert_allclose(m.E2(z) - lcdm.E2(z), m.delta_E2_vs_lcdm(z), rtol=1e-12, atol=1e-13)


def test_flat_limit_recovers_lcdm_as_L_grows():
    m = IHDModel(omega_m0=0.3075, H0=67.89, L=1e8)
    lcdm = LCDMModel(omega_m0=0.3075, H0=67.89)
    z = np.linspace(0.0, 3.0, 25)
    np.testing.assert_allclose(m.E(z), lcdm.E(z), rtol=1e-7)


def test_legacy_band_requires_explicit_audit_flag_and_stamps_warning():
    with pytest.raises(ValueError, match="legacy_audit"):
        IHDModel(omega_m0=0.3075, H0=67.78, L=L_OLD)
    m = build_model(Branch.FROZEN, legacy_audit=True)
    assert m.provenance()["audit_stamp"] == "RETIRED BAND — AUDIT ONLY"
    assert np.isclose(m.L, L_OLD, rtol=1e-12)
