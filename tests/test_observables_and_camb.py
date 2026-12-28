import subprocess
import sys

import numpy as np
import pytest
from scipy.integrate import quad

from ihd_cosmo.constants import C_LIGHT_KMS, Branch
from ihd_cosmo.physics.background import LCDMModel, W0WAModel, build_model
from ihd_cosmo.physics.camb_backend import (
    camb_background,
    ihd_w_of_a_table,
    is_camb_available,
)
from ihd_cosmo.physics.observables import (
    D_A,
    D_H,
    D_L,
    D_M,
    D_V,
    S8,
    bao_observables,
    cmb_distance_priors_analytic,
    comoving_distance,
    distance_modulus,
    f_sigma8,
    ihd_native_diagnostics,
    lensing_efficiency,
    linear_growth,
    pb1_noslip_status,
    sound_horizon_eh98,
)


def test_growth_fsigma8_matches_ihd_cal_019():
    m = build_model(Branch.FROZEN)
    z = np.array([0.0, 0.51, 1.48])
    fs8 = f_sigma8(m, z, sigma8_0=0.803975397912001)
    # IHD-CAL-019_results.json `fsigma8_cmb` at z=0.51, 1.48 comes from the pure-Python
    # growth ODE; `fsigma8_0_cmb` (0.418818) comes from CAMB with mnu=0.06, whereas the
    # pure-Python IHD-CAL-019 growth() ODE gives 0.418134 at z=0.0 (0.16% difference).
    np.testing.assert_allclose(fs8[1:], [0.467476, 0.373958], rtol=5e-4)
    np.testing.assert_allclose(fs8[0], 0.418134, rtol=1e-5)
    np.testing.assert_allclose(fs8[0], 0.418818, rtol=2e-3)


def test_sn_distance_modulus_uses_separate_z_cmb_and_z_hel():
    m = build_model(Branch.THEORY_PLANCK)
    mu_same = distance_modulus(m, np.array([0.5]))
    mu_hel = distance_modulus(m, np.array([0.5]), z_hel=np.array([0.505]))
    expected_delta = 5.0 * np.log10(1.505 / 1.500)
    assert np.isclose(mu_hel[0] - mu_same[0], expected_delta, atol=1e-12)


def test_ihd_native_diagnostics_and_pb1_noslip():
    m = build_model(Branch.FROZEN)
    diag = ihd_native_diagnostics(m, np.array([0.0, 0.5, 1.0, 2.0]))
    assert np.all((diag["floor_ratio"] >= 0.978) & (diag["floor_ratio"] <= 1.0))
    ns = pb1_noslip_status()
    assert (ns["mu"], ns["Sigma"], ns["gamma_slip"], ns["c_T"]) == (1.0, 1.0, 1.0, 1.0)
    assert 144.0 < sound_horizon_eh98(0.02249, 0.3075, 0.6789) < 151.0
    assert lensing_efficiency(m, 0.5, 1.5) > 0.0


@pytest.mark.skipif(not is_camb_available(), reason="optional [camb] not installed")
def test_camb_background_matches_ihd_cal_054_euclid_z1():
    m = build_model(Branch.THEORY_PLANCK)
    res = camb_background(m, omega_b=0.02249103782602182, omega_c=0.11857026274764243)
    assert np.isclose(res.r_drag, 147.34673351880414, rtol=5e-4)
    assert np.isclose(res.D_M(1.0) / res.r_drag, 23.002524191302285, rtol=5e-4)
    assert np.isclose(res.D_H(1.0) / res.r_drag, 16.863372752898933, rtol=5e-4)


def test_distances_scalar_array_zero_and_quad_accuracy():
    m = build_model(Branch.FROZEN)
    assert comoving_distance(m, 0.0) == 0.0
    assert isinstance(comoving_distance(m, 0.0), float)
    assert D_M(m, 0.0) == 0.0
    assert D_A(m, 0.0) == 0.0
    assert D_V(m, 0.0) == 0.0
    assert D_L(m, 0.0) == 0.0
    assert np.isclose(D_H(m, 0.0), C_LIGHT_KMS / m.H0, rtol=1e-13)

    z = np.array([0.0, 0.1, 0.5, 1.0, 2.33, 10.0, 1089.9])
    dc = comoving_distance(m, z)
    assert isinstance(dc, np.ndarray) and dc.shape == z.shape
    np.testing.assert_allclose(D_M(m, z), dc, rtol=1e-14)
    np.testing.assert_allclose(D_A(m, z), dc / (1.0 + z), rtol=1e-14)
    np.testing.assert_allclose(D_L(m, z), (1.0 + z) * dc, rtol=1e-14)
    np.testing.assert_allclose(D_H(m, z), C_LIGHT_KMS / m.H(z), rtol=1e-14)
    np.testing.assert_allclose(D_V(m, z), (z * dc**2 * D_H(m, z)) ** (1.0 / 3.0), rtol=1e-14)

    for zi, dci in zip(z[1:], dc[1:]):
        ref, _ = quad(lambda t: C_LIGHT_KMS / m.H(t), 0.0, float(zi), epsabs=0.0, epsrel=1e-12)
        assert np.isclose(dci, ref, rtol=1e-11)

    s = 0.5
    assert isinstance(D_M(m, s), float)
    assert isinstance(D_H(m, s), float)
    assert isinstance(D_V(m, s), float)
    assert isinstance(D_A(m, s), float)
    assert isinstance(D_L(m, s), float)
    assert isinstance(distance_modulus(m, s), float)
    assert np.isclose(distance_modulus(m, s), 5.0 * np.log10(D_L(m, s)) + 25.0, atol=1e-13)


def test_bao_observables_with_and_without_rd():
    m = build_model(Branch.FROZEN)
    z = np.array([0.51, 0.934, 2.33])
    res = bao_observables(m, z)
    assert set(res.keys()) == {"D_M", "D_H", "D_V"}
    np.testing.assert_allclose(res["D_M"], D_M(m, z), rtol=1e-14)
    np.testing.assert_allclose(res["D_H"], D_H(m, z), rtol=1e-14)
    np.testing.assert_allclose(res["D_V"], D_V(m, z), rtol=1e-14)

    rd = 147.35
    res_rd = bao_observables(m, z, r_d=rd)
    assert {"D_M_over_rd", "D_H_over_rd", "D_V_over_rd"}.issubset(res_rd.keys())
    np.testing.assert_allclose(res_rd["D_M_over_rd"], res["D_M"] / rd, rtol=1e-14)
    np.testing.assert_allclose(res_rd["D_H_over_rd"], res["D_H"] / rd, rtol=1e-14)
    np.testing.assert_allclose(res_rd["D_V_over_rd"], res["D_V"] / rd, rtol=1e-14)

    scalar_res = bao_observables(m, 0.51)
    assert scalar_res["D_M"].shape == (1,)

    with pytest.raises(ValueError, match="r_d"):
        bao_observables(m, z, r_d=0.0)


def test_linear_growth_normalization_and_eds_exact_limit():
    m = build_model(Branch.FROZEN)
    z = np.array([0.0, 0.5, 1.0, 2.0])
    D_norm, f = linear_growth(m, z)
    assert isinstance(D_norm, np.ndarray) and isinstance(f, np.ndarray)
    assert np.isclose(D_norm[0], 1.0, atol=1e-13)
    assert np.all(np.diff(D_norm) < 0.0)
    assert np.all((f > 0.0) & (f <= 1.0))

    d_scalar, f_scalar = linear_growth(m, 0.5)
    assert isinstance(d_scalar, np.ndarray) and isinstance(f_scalar, np.ndarray)
    assert np.isclose(d_scalar, D_norm[1], rtol=1e-13)
    assert np.isclose(f_scalar, f[1], rtol=1e-13)

    fs8_scalar = f_sigma8(m, 0.51, sigma8_0=0.804)
    assert isinstance(fs8_scalar, float)

    s8 = S8(m, 0.804)
    assert np.isclose(s8, 0.804 * np.sqrt(m.omega_m0 / 0.3), rtol=1e-14)

    # Exact Einstein-de Sitter analytical limit: D(z) = 1 / (1 + z), f(z) = 1.0
    eds = LCDMModel(omega_m0=1.0, H0=70.0, omega_r0=0.0)
    D_eds, f_eds = linear_growth(eds, z)
    np.testing.assert_allclose(D_eds, 1.0 / (1.0 + z), rtol=1e-10)
    np.testing.assert_allclose(f_eds, np.ones_like(z), rtol=1e-10)


def test_lensing_efficiency_and_guards():
    m = build_model(Branch.FROZEN)
    eff_near = lensing_efficiency(m, 0.5, 1.0)
    eff_far = lensing_efficiency(m, 0.5, 2.0)
    assert isinstance(eff_near, float)
    assert 0.0 < eff_near < eff_far < 1.0

    # Array inputs
    eff_arr = lensing_efficiency(m, np.array([0.2, 0.5]), np.array([1.0, 2.0]))
    assert isinstance(eff_arr, np.ndarray) and eff_arr.shape == (2,)
    assert np.isclose(eff_arr[1], eff_far, rtol=1e-14)

    # Exact flat-FLRW ratio check: (chi_s - chi_l) / chi_s
    expected = (comoving_distance(m, 2.0) - comoving_distance(m, 0.5)) / comoving_distance(m, 2.0)
    assert np.isclose(eff_far, expected, rtol=1e-14)

    for z_l, z_s, msg in [
        (0.5, 0.5, "z_l"),
        (1.0, 0.5, "z_l"),
        (-0.1, 1.0, "z_l"),
        (0.0, 0.0, "z_s"),
    ]:
        with pytest.raises(ValueError, match=msg):
            lensing_efficiency(m, z_l, z_s)
    with pytest.raises(ValueError, match="z_l"):
        lensing_efficiency(m, np.array([0.2, 1.5]), np.array([1.0, 1.0]))


def test_observable_input_validation_guards():
    m = build_model(Branch.FROZEN)
    with pytest.raises(ValueError, match="z"):
        comoving_distance(m, -0.1)
    with pytest.raises(ValueError, match="z"):
        D_H(m, -0.1)
    with pytest.raises(ValueError, match="z"):
        D_V(m, -0.1)
    with pytest.raises(ValueError, match="z_cmb"):
        distance_modulus(m, 0.0)
    with pytest.raises(ValueError, match="z_hel"):
        distance_modulus(m, 0.5, z_hel=-1.0)
    with pytest.raises(ValueError, match="a_init"):
        linear_growth(m, 0.5, a_init=0.0)
    with pytest.raises(ValueError, match="a_init"):
        linear_growth(m, 400.0, a_init=1.0 / 301.0)
    with pytest.raises(ValueError, match="sigma8_0"):
        f_sigma8(m, 0.5, sigma8_0=0.0)
    with pytest.raises(ValueError, match="sigma8_0"):
        S8(m, -0.8)
    with pytest.raises(ValueError, match="omega_b"):
        sound_horizon_eh98(-0.02, 0.3075, 0.6789)
    with pytest.raises(ValueError, match="omega_b"):
        sound_horizon_eh98(0.20, 0.3075, 0.6789)
    with pytest.raises(ValueError, match="h"):
        sound_horizon_eh98(0.02249, 0.3075, 0.0)
    with pytest.raises(ValueError, match="T_cmb"):
        sound_horizon_eh98(0.02249, 0.3075, 0.6789, T_cmb=-1.0)


def test_cmb_distance_priors_analytic_and_ihd_diagnostics_details():
    tp = build_model(Branch.THEORY_PLANCK)
    wb = 0.02249103782602182
    priors = cmb_distance_priors_analytic(tp, omega_b=wb)
    assert set(priors.keys()) >= {"R", "l_A", "omega_b"}
    assert np.isclose(priors["omega_b"], wb, rtol=1e-14)
    assert 1.70 < priors["R"] < 1.80
    assert 295.0 < priors["l_A"] < 308.0

    with pytest.raises(ValueError, match="omega_b"):
        cmb_distance_priors_analytic(tp, omega_b=0.25)
    with pytest.raises(ValueError, match="z_star"):
        cmb_distance_priors_analytic(tp, omega_b=wb, z_star=0.0)

    z = np.array([0.0, 0.5, 1.0, 2.0])
    diag = ihd_native_diagnostics(tp, z)
    assert diag["floor_band"] == (0.978, 1.0)
    np.testing.assert_allclose(diag["Delta"], tp.Delta(z), rtol=1e-14)
    np.testing.assert_allclose(diag["Omega_I"], tp.Omega_I(z), rtol=1e-14)
    np.testing.assert_allclose(diag["floor_ratio"], tp.F_I(z), rtol=1e-14)

    with pytest.raises(TypeError, match="IHDModel"):
        ihd_native_diagnostics(LCDMModel(omega_m0=0.31, H0=67.4), z)


def test_observables_never_imports_camb():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import ihd_cosmo.physics.observables; import ihd_cosmo.physics.camb_backend; assert 'camb' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_ihd_w_of_a_table_and_missing_camb_guard(monkeypatch):
    m = build_model(Branch.THEORY_PLANCK)
    a, w = ihd_w_of_a_table(m, n_points=512)
    assert a.shape == (512,) and w.shape == (512,)
    assert np.all(np.diff(a) > 0.0)
    assert np.isclose(a[-1], 1.0, atol=1e-15)
    np.testing.assert_allclose(w, m.w_I(1.0 / a - 1.0), rtol=1e-14)

    lcdm = LCDMModel(omega_m0=0.31, H0=67.4)
    _, w_lcdm = ihd_w_of_a_table(lcdm, n_points=32)
    np.testing.assert_allclose(w_lcdm, -1.0, atol=1e-15)

    w0wa = W0WAModel(omega_m0=0.31, H0=67.4, w0=-0.9, wa=0.2)
    a_cpl, w_cpl = ihd_w_of_a_table(w0wa, n_points=32)
    np.testing.assert_allclose(w_cpl, w0wa.w_de(1.0 / a_cpl - 1.0), rtol=1e-14)

    with pytest.raises(ValueError, match="n_points"):
        ihd_w_of_a_table(m, n_points=1)

    import importlib.util

    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: None if name == "camb" else orig_find_spec(name, package),
    )
    assert is_camb_available() is False
    with pytest.raises(ImportError, match="camb"):
        camb_background(m, omega_b=0.02249, omega_c=0.1186)


@pytest.mark.skipif(not is_camb_available(), reason="optional [camb] not installed")
def test_camb_background_additional_models_and_guards():
    m = build_model(Branch.THEORY_PLANCK)
    res = camb_background(m, omega_b=0.02249103782602182, omega_c=0.11857026274764243)
    assert res.backend == "camb-background"
    assert 0.010 < res.theta_star < 0.011
    z_arr = np.array([0.0, 0.5, 1.0])
    assert res.D_M(0.0) == 0.0
    assert isinstance(res.D_M(1.0), float)
    assert isinstance(res.D_H(1.0), float)
    assert isinstance(res.H(1.0), float)
    np.testing.assert_allclose(res.D_H(z_arr), C_LIGHT_KMS / res.H(z_arr), rtol=1e-13)

    lcdm = build_model(Branch.LCDM)
    res_l = camb_background(lcdm, omega_b=0.02237, omega_c=0.1200)
    assert res_l.backend == "camb-background"
    assert 144.0 < res_l.r_drag < 151.0

    w0wa = W0WAModel(omega_m0=0.31, H0=67.5, w0=-0.9, wa=0.2)
    res_w = camb_background(w0wa, omega_b=0.02237, omega_c=0.1200)
    assert res_w.backend == "camb-background"
    assert np.isclose(res_w.H(0.0), 67.5, rtol=1e-6)

    with pytest.raises(ValueError, match="z"):
        res.D_M(-0.1)
    with pytest.raises(ValueError, match="omega_b"):
        camb_background(m, omega_b=0.0, omega_c=0.12)
