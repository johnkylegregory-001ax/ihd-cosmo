import math

import numpy as np
import pytest

from ihd_cosmo.constants import (
    AUDIT_STAMP_LEGACY,
    C_THEORY_REGISTERED,
    L_HBAR,
    L_OLD,
    OMEGA_R_DEFAULT,
    Branch,
)
from ihd_cosmo.physics.background import (
    IHDModel,
    LCDMModel,
    W0WAModel,
    alpha_from_c_h0,
    alpha_from_omega_m,
    build_model,
    c_from_alpha_h0,
)

PROVENANCE_KEYS = {
    "branch",
    "backend",
    "band_constant",
    "evidence_class",
    "maturity",
    "open_gates",
    "n_free_bg",
    "nuisance_mode",
    "audit_stamp",
    "reference",
}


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
    assert m.provenance()["audit_stamp"] == AUDIT_STAMP_LEGACY
    assert np.isclose(m.L, L_OLD, rtol=1e-12)


def test_theory_and_free_branches():
    tp = build_model(Branch.THEORY_PLANCK)
    tr = build_model(Branch.THEORY_REGISTERED)
    tc = build_model(Branch.THEORY_CLOSURE, H0=67.4)
    fr = build_model(Branch.FREE, omega_m0=0.30, H0=70.0)

    assert np.isclose(tp.c, C_THEORY_REGISTERED, rtol=1e-14)
    assert np.isclose(tp.H0, 67.88832614097082, rtol=1e-13)
    assert np.isclose(tp.omega_m0, 0.30745548590519567, atol=1e-10)

    assert np.isclose(tr.c, C_THEORY_REGISTERED, rtol=1e-14)
    assert np.isclose(tr.H0, 67.85, rtol=1e-13)
    assert np.isclose(tr.omega_m0, 0.3066785550877912, atol=1e-10)

    assert np.isclose(tc.c, C_THEORY_REGISTERED, rtol=1e-14)
    assert np.isclose(tc.H0, 67.4, rtol=1e-13)
    assert np.isclose(tc.milestones()["H_inf"], tp.milestones()["H_inf"], rtol=1e-12)
    assert np.isclose(tc.milestones()["H_inf"], tr.milestones()["H_inf"], rtol=1e-12)

    assert np.isclose(fr.omega_m0, 0.30, atol=1e-14)
    assert np.isclose(fr.H0, 70.0, atol=1e-14)
    assert np.isclose(fr.E2(0.0), 1.0, atol=1e-13)


def test_w0wa_matches_lcdm_limit_and_tracks_cpl():
    w_lcdm = build_model(Branch.W0WA, omega_m0=0.31, H0=68.0, w0=-1.0, wa=0.0)
    lcdm = build_model(Branch.LCDM, omega_m0=0.31, H0=68.0)
    z = np.array([0.0, 0.5, 1.5, 3.0])
    np.testing.assert_allclose(w_lcdm.E2(z), lcdm.E2(z), rtol=1e-14)
    np.testing.assert_allclose(w_lcdm.eps_H(z), lcdm.eps_H(z), rtol=1e-14)
    np.testing.assert_allclose(w_lcdm.q(z), lcdm.q(z), rtol=1e-14)

    w = W0WAModel(omega_m0=0.30, H0=68.0, w0=-0.9, wa=0.2)
    assert np.isclose(w.E2(0.0), 1.0, atol=1e-14)
    assert np.isclose(w.w_de(0.0), -0.9, atol=1e-14)
    assert np.isclose(w.w_de(1.0), -0.8, atol=1e-14)
    z0, dz = 0.7, 1e-6
    fd_eps = (1.0 + z0) * (w.E(z0 + dz) - w.E(z0 - dz)) / (2.0 * dz * w.E(z0))
    assert np.isclose(w.eps_H(z0), fd_eps, rtol=1e-9)


def test_milestones_eps_h_and_q_match_ihd_cal_016():
    m = build_model(Branch.FROZEN)
    ms = m.milestones()
    assert np.isclose(ms["z_acc"], 0.6496973217, atol=1e-8)
    assert np.isclose(ms["z_eq"], 0.3113311632, atol=1e-8)
    assert np.isclose(ms["a_IGB"], 2.716352011, atol=1e-8)
    assert np.isclose(ms["Delta_inf"], 0.7110125362, atol=1e-8)
    assert np.isclose(ms["E_inf"], 0.8308799173, atol=1e-8)
    assert np.isclose(ms["H_inf"], m.H0 * ms["E_inf"], rtol=1e-13)

    assert np.isclose(m.q(0.0), -0.5360114708, atol=1e-8)
    assert np.isclose(m.q(ms["z_acc"]), 0.0, atol=1e-12)
    z0, dz = 0.7, 1e-6
    fd_eps = (1.0 + z0) * (m.E(z0 + dz) - m.E(z0 - dz)) / (2.0 * dz * m.E(z0))
    assert np.isclose(m.eps_H(z0), fd_eps, rtol=1e-9)
    assert np.isclose(m.q(z0), m.eps_H(z0) - 1.0, atol=1e-14)
    fd_wI = -1.0 + (1.0 + z0) / 3.0 * (
        math.log(m.alpha_I * m.F_I(z0 + dz)) - math.log(m.alpha_I * m.F_I(z0 - dz))
    ) / (2.0 * dz)
    assert np.isclose(m.w_I(z0), fd_wI, rtol=1e-7)


def test_amplitude_conversions_and_ihd_constructors():
    m_om = IHDModel(omega_m0=0.305, H0=68.2)
    al = alpha_from_omega_m(0.305, L=L_HBAR, omega_r0=OMEGA_R_DEFAULT)
    c_val = c_from_alpha_h0(al, 68.2, L=L_HBAR)
    assert np.isclose(alpha_from_c_h0(c_val, 68.2, L=L_HBAR), al, rtol=1e-14)

    m_al = IHDModel(alpha_I=al, H0=68.2)
    m_c = IHDModel(c=c_val, H0=68.2)
    z = np.array([0.0, 0.5, 2.0])
    assert np.isclose(m_al.omega_m0, m_om.omega_m0, atol=1e-13)
    assert np.isclose(m_c.omega_m0, m_om.omega_m0, atol=1e-13)
    np.testing.assert_allclose(m_al.E2(z), m_om.E2(z), rtol=1e-13)
    np.testing.assert_allclose(m_c.E2(z), m_om.E2(z), rtol=1e-13)


def test_provenance_schema_across_branches():
    frozen_prov = build_model(Branch.FROZEN).provenance()
    assert PROVENANCE_KEYS.issubset(frozen_prov.keys())
    assert frozen_prov["branch"] == "frozen"
    assert frozen_prov["backend"] == "pure-python"
    assert np.isclose(frozen_prov["band_constant"], L_HBAR, rtol=1e-12)
    assert frozen_prov["n_free_bg"] == 0
    assert frozen_prov["audit_stamp"] is None
    assert frozen_prov["L_is_legacy"] is False

    legacy_prov = build_model(Branch.FROZEN, legacy_audit=True).provenance()
    assert legacy_prov["audit_stamp"] == AUDIT_STAMP_LEGACY
    assert legacy_prov["L_is_legacy"] is True
    assert np.isclose(legacy_prov["band_constant"], L_OLD, rtol=1e-12)

    lcdm_prov = build_model(Branch.LCDM).provenance()
    assert PROVENANCE_KEYS.issubset(lcdm_prov.keys())
    assert lcdm_prov["branch"] == "lcdm"
    assert lcdm_prov["band_constant"] is None
    assert lcdm_prov["audit_stamp"] is None

    w0wa_prov = build_model(Branch.W0WA).provenance()
    assert PROVENANCE_KEYS.issubset(w0wa_prov.keys())
    assert w0wa_prov["branch"] == "w0wa"
    assert w0wa_prov["n_free_bg"] == 3


@pytest.mark.parametrize("branch", [Branch.FROZEN, Branch.THEORY_PLANCK, Branch.THEORY_REGISTERED])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"H0": 72.0},
        {"omega_m0": 0.25},
        {"alpha_I": 0.8},
        {"c": 3.0},
        {"omega_m0": 0.25, "H0": 72.0},
    ],
)
def test_fixed_branches_reject_parameter_overrides(branch, kwargs):
    with pytest.raises(ValueError, match="Branch.FREE"):
        build_model(branch, **kwargs)


@pytest.mark.parametrize("kwargs", [{"omega_m0": 0.25}, {"alpha_I": 0.8}, {"c": 3.0}])
def test_theory_closure_rejects_non_h0_overrides(kwargs):
    with pytest.raises(ValueError, match="Branch.FREE"):
        build_model(Branch.THEORY_CLOSURE, **kwargs)


@pytest.mark.parametrize("omega_m0", [-0.01, 1.0])
def test_models_reject_unphysical_omega_m0(omega_m0):
    with pytest.raises(ValueError, match="omega_m0"):
        IHDModel(omega_m0=omega_m0, H0=68.0)
    with pytest.raises(ValueError, match="omega_m0"):
        LCDMModel(omega_m0=omega_m0, H0=68.0)
    with pytest.raises(ValueError, match="omega_m0"):
        W0WAModel(omega_m0=omega_m0, H0=68.0)


def test_ihd_model_rejects_amplitude_yielding_negative_omega_m0():
    with pytest.raises(ValueError, match="omega_m0"):
        IHDModel(alpha_I=2.0, H0=68.0)
    with pytest.raises(ValueError, match="omega_m0"):
        IHDModel(c=10.0, H0=68.0)
