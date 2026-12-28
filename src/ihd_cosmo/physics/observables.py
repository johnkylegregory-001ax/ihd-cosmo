"""Pure-Python cosmological observables, growth ODE, BBN/r_d, and CMB distance priors."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from ihd_cosmo.constants import (
    C_LIGHT_KMS,
    RHO_CRIT_100_SI,
    T_CMB_K,
    U_GAMMA_SI,
)
from ihd_cosmo.physics.background import IHDModel, LCDMModel, W0WAModel

BackgroundModel = IHDModel | LCDMModel | W0WAModel

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)
_FLOOR_BAND: tuple[float, float] = (0.978, 1.0)
_OMEGA_GAMMA_H2_REF: float = U_GAMMA_SI / RHO_CRIT_100_SI


def _format_output(arr: np.ndarray, scalar: bool) -> float | np.ndarray:
    return float(arr) if scalar else arr


def _validate_redshift(z: float | np.ndarray, *, name: str = "z", strictly_positive: bool = False) -> tuple[np.ndarray, bool]:
    scalar = np.ndim(z) == 0
    arr = np.asarray(z, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    if strictly_positive:
        if np.any(arr <= 0.0):
            raise ValueError(f"{name} must be strictly positive.")
    elif np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative.")
    return arr, scalar


def comoving_distance(model: BackgroundModel, z: float | np.ndarray) -> float | np.ndarray:
    """Compute line-of-sight comoving distance D_C(z) [Mpc] via 64-point Gauss-Legendre quadrature."""
    z_arr, scalar = _validate_redshift(z)
    u_max = np.log1p(z_arr)
    u_grid = 0.5 * u_max[..., None] * (_GL_X + 1.0)
    t_grid = np.expm1(u_grid)
    integrand = np.exp(u_grid) / np.asarray(model.E(t_grid), dtype=float)
    chi = (0.5 * u_max[..., None] * _GL_W * integrand).sum(axis=-1)
    return _format_output((C_LIGHT_KMS / model.H0) * chi, scalar)


def D_M(model: BackgroundModel, z: float | np.ndarray) -> float | np.ndarray:
    """Compute transverse comoving distance D_M(z) [Mpc] for a spatially flat FLRW universe."""
    return comoving_distance(model, z)


def D_H(model: BackgroundModel, z: float | np.ndarray) -> float | np.ndarray:
    """Compute Hubble distance D_H(z) = c / H(z) [Mpc]."""
    z_arr, scalar = _validate_redshift(z)
    return _format_output(C_LIGHT_KMS / np.asarray(model.H(z_arr), dtype=float), scalar)


def D_V(model: BackgroundModel, z: float | np.ndarray) -> float | np.ndarray:
    """Compute spherically averaged BAO distance D_V(z) = [z D_M(z)^2 D_H(z)]^(1/3) [Mpc]."""
    z_arr, scalar = _validate_redshift(z)
    dm = np.asarray(D_M(model, z_arr), dtype=float)
    dh = np.asarray(D_H(model, z_arr), dtype=float)
    return _format_output(np.cbrt(z_arr * dm * dm * dh), scalar)


def D_A(model: BackgroundModel, z: float | np.ndarray) -> float | np.ndarray:
    """Compute angular diameter distance D_A(z) = D_M(z) / (1 + z) [Mpc]."""
    z_arr, scalar = _validate_redshift(z)
    dm = np.asarray(D_M(model, z_arr), dtype=float)
    return _format_output(dm / (1.0 + z_arr), scalar)


def D_L(
    model: BackgroundModel,
    z_cmb: float | np.ndarray,
    z_hel: float | np.ndarray | None = None,
) -> float | np.ndarray:
    """Compute luminosity distance D_L(z_cmb, z_hel) = (1 + z_hel) D_M(z_cmb) [Mpc]."""
    z_cmb_arr, scalar_cmb = _validate_redshift(z_cmb, name="z_cmb")
    if z_hel is None:
        z_hel_arr = z_cmb_arr
        scalar = scalar_cmb
    else:
        scalar_hel = np.ndim(z_hel) == 0
        z_hel_arr = np.asarray(z_hel, dtype=float)
        if not np.all(np.isfinite(z_hel_arr)) or np.any(z_hel_arr <= -1.0):
            raise ValueError("z_hel must be finite and satisfy z_hel > -1.")
        z_cmb_arr, z_hel_arr = np.broadcast_arrays(z_cmb_arr, z_hel_arr)
        scalar = scalar_cmb and scalar_hel
    dm = np.asarray(D_M(model, z_cmb_arr), dtype=float)
    return _format_output((1.0 + z_hel_arr) * dm, scalar)


def distance_modulus(
    model: BackgroundModel,
    z_cmb: float | np.ndarray,
    z_hel: float | np.ndarray | None = None,
) -> float | np.ndarray:
    """Compute distance modulus mu(z_cmb, z_hel) = 5 log10(D_L / Mpc) + 25 [mag]."""
    z_cmb_arr, scalar_cmb = _validate_redshift(z_cmb, name="z_cmb", strictly_positive=True)
    if z_hel is None:
        scalar = scalar_cmb
    else:
        scalar = scalar_cmb and (np.ndim(z_hel) == 0)
    dl = np.asarray(D_L(model, z_cmb_arr, z_hel=z_hel), dtype=float)
    return _format_output(5.0 * np.log10(dl) + 25.0, scalar)


def bao_observables(
    model: BackgroundModel,
    z: float | np.ndarray,
    r_d: float | None = None,
) -> dict[str, np.ndarray]:
    """Compute BAO distance observables (D_M, D_H, D_V) in Mpc, plus ratios when r_d is supplied."""
    z_arr, _ = _validate_redshift(z)
    z_1d = np.atleast_1d(z_arr)
    dm = np.asarray(D_M(model, z_1d), dtype=float)
    dh = np.asarray(D_H(model, z_1d), dtype=float)
    dv = np.cbrt(z_1d * dm * dm * dh)
    out: dict[str, np.ndarray] = {"D_M": dm, "D_H": dh, "D_V": dv}
    if r_d is not None:
        rd_val = float(r_d)
        if not math.isfinite(rd_val) or rd_val <= 0.0:
            raise ValueError(f"r_d must be finite and positive, got {rd_val}.")
        out["D_M_over_rd"] = dm / rd_val
        out["D_H_over_rd"] = dh / rd_val
        out["D_V_over_rd"] = dv / rd_val
    return out


def linear_growth(
    model: BackgroundModel,
    z: float | np.ndarray,
    a_init: float = 1.0 / 301.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the GR-identical linear growth ODE (mu = Sigma = 1) and return (D_norm, f)."""
    z_arr, _ = _validate_redshift(z)
    a_0 = float(a_init)
    if not math.isfinite(a_0) or a_0 <= 0.0 or a_0 >= 1.0:
        raise ValueError(f"a_init must satisfy 0 < a_init < 1, got {a_0}.")
    z_max = 1.0 / a_0 - 1.0
    if np.any(z_arr > z_max):
        raise ValueError(
            f"Requested z exceeds growth ODE start redshift 1/a_init - 1 = {z_max:.6g}; decrease a_init."
        )

    n_init = math.log(a_0)

    def rhs(n: float, y: np.ndarray) -> list[float]:
        z_cur = math.expm1(-n)
        e2 = float(model.E2(z_cur))
        eps = float(model.eps_H(z_cur))
        om_z = model.omega_m0 * math.exp(-3.0 * n) / e2
        return [float(y[1]), -(2.0 - eps) * float(y[1]) + 1.5 * om_z * float(y[0])]

    sol = solve_ivp(
        rhs,
        (n_init, 0.0),
        [a_0, a_0],
        rtol=1e-11,
        atol=1e-13,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"Linear growth ODE integration failed: {sol.message}")

    d_today = float(sol.sol(0.0)[0])
    n_eval = -np.log1p(z_arr)
    y_eval = sol.sol(n_eval)
    d_norm = np.asarray(y_eval[0] / d_today, dtype=float)
    f_rate = np.asarray(y_eval[1] / y_eval[0], dtype=float)
    return d_norm, f_rate


def f_sigma8(
    model: BackgroundModel,
    z: float | np.ndarray,
    sigma8_0: float,
) -> float | np.ndarray:
    """Compute redshift-space growth observable f*sigma_8(z) = sigma8_0 * f(z) * D(z) / D(0)."""
    s8 = float(sigma8_0)
    if not math.isfinite(s8) or s8 <= 0.0:
        raise ValueError(f"sigma8_0 must be finite and positive, got {s8}.")
    _, scalar = _validate_redshift(z)
    d_norm, f_rate = linear_growth(model, z)
    return _format_output(s8 * f_rate * d_norm, scalar)


def S8(model: BackgroundModel, sigma8_0: float) -> float:
    """Compute clustering amplitude parameter S_8 = sigma8_0 * sqrt(Omega_m0 / 0.3)."""
    s8 = float(sigma8_0)
    if not math.isfinite(s8) or s8 <= 0.0:
        raise ValueError(f"sigma8_0 must be finite and positive, got {s8}.")
    return float(s8 * math.sqrt(model.omega_m0 / 0.3))


def lensing_efficiency(
    model: BackgroundModel,
    z_l: float | np.ndarray,
    z_s: float | np.ndarray,
) -> float | np.ndarray:
    """Compute flat-FLRW gravitational lensing distance efficiency D_ls / D_s = (chi_s - chi_l) / chi_s."""
    z_l_arr, scalar_l = _validate_redshift(z_l, name="z_l")
    z_s_arr, scalar_s = _validate_redshift(z_s, name="z_s", strictly_positive=True)
    z_l_b, z_s_b = np.broadcast_arrays(z_l_arr, z_s_arr)
    if np.any(z_l_b >= z_s_b):
        raise ValueError("Must satisfy 0 <= z_l < z_s for lensing efficiency.")
    chi_l = np.asarray(comoving_distance(model, z_l_b), dtype=float)
    chi_s = np.asarray(comoving_distance(model, z_s_b), dtype=float)
    return _format_output((chi_s - chi_l) / chi_s, scalar_l and scalar_s)


def pb1_noslip_status() -> dict[str, Any]:
    """Return conserved P-B1 gravitational-slip / modified-gravity status (D16-13/14)."""
    return {
        "mu": 1.0,
        "Sigma": 1.0,
        "gamma_slip": 1.0,
        "c_T": 1.0,
        "eta": 1.0,
        "status": "conserved",
        "reference": "D16-13/14",
        "evidence_class": "I",
        "description": (
            "Smooth information sector: GR-identical linear perturbations and "
            "gravitational lensing (mu = Sigma = gamma_slip = c_T = 1)."
        ),
    }


def sound_horizon_eh98(
    omega_b: float,
    omega_m: float,
    h: float,
    T_cmb: float = T_CMB_K,
) -> float:
    """Compute the Eisenstein & Hu (1998, Eq. 26) baryon-drag sound horizon r_d [Mpc].

    Matches the EH98 Eq. (26) fitting formula used in IHD-CAL-054:
    ``s = 44.5 * ln(9.83 / (omega_m h^2)) / sqrt(1 + 10 * omega_b^0.75)`` [Mpc].
    This fit is calibrated around ``T_cmb ~= 2.725 K`` (~1-2% above CAMB ``r_drag``);
    ``T_cmb`` is validated and retained in the signature for API compatibility.
    For sub-percent ``r_drag`` including neutrinos, use ``camb_backend.camb_background``.

    Parameters
    ----------
    omega_b : float
        Physical baryon density Omega_b * h^2.
    omega_m : float
        Fractional total matter density Omega_m0 at z = 0.
    h : float
        Dimensionless Hubble parameter H0 / (100 km/s/Mpc).
    T_cmb : float, optional
        CMB monopole temperature in Kelvin (default: T_CMB_K = 2.72548 K).
    """
    obh2 = float(omega_b)
    om = float(omega_m)
    h_val = float(h)
    t_val = float(T_cmb)
    if not math.isfinite(obh2) or obh2 <= 0.0:
        raise ValueError(f"omega_b must be finite and positive, got {obh2}.")
    if not math.isfinite(om) or om <= 0.0:
        raise ValueError(f"omega_m must be finite and positive, got {om}.")
    if not math.isfinite(h_val) or h_val <= 0.0:
        raise ValueError(f"h must be finite and positive, got {h_val}.")
    if not math.isfinite(t_val) or t_val <= 0.0:
        raise ValueError(f"T_cmb must be finite and positive, got {t_val}.")

    omh2 = om * h_val * h_val
    if obh2 >= omh2:
        raise ValueError(
            f"omega_b ({obh2}) must be smaller than omega_m * h^2 ({omh2})."
        )

    return float(44.5 * math.log(9.83 / omh2) / math.sqrt(1.0 + 10.0 * obh2**0.75))


def cmb_distance_priors_analytic(
    model: BackgroundModel,
    omega_b: float,
    z_star: float = 1089.9,
) -> dict[str, float]:
    """Compute analytic CMB distance priors (R, l_A, omega_b) using pure-Python quadrature."""
    obh2 = float(omega_b)
    zs = float(z_star)
    if not math.isfinite(obh2) or obh2 <= 0.0:
        raise ValueError(f"omega_b must be finite and positive, got {obh2}.")
    if not math.isfinite(zs) or zs <= 0.0:
        raise ValueError(f"z_star must be finite and positive, got {zs}.")
    h = model.H0 / 100.0
    omh2 = model.omega_m0 * h * h
    if obh2 >= omh2:
        raise ValueError(
            f"omega_b ({obh2}) must be smaller than Omega_m0 * h^2 ({omh2})."
        )

    a_star = 1.0 / (1.0 + zs)
    a_grid = 0.5 * a_star * (_GL_X + 1.0)
    z_grid = 1.0 / a_grid - 1.0
    r_b = (3.0 * obh2) / (4.0 * _OMEGA_GAMMA_H2_REF) * a_grid
    c_s_over_c = 1.0 / np.sqrt(3.0 * (1.0 + r_b))
    e_grid = np.asarray(model.E(z_grid), dtype=float)
    r_s_star = float(
        (C_LIGHT_KMS / model.H0)
        * (0.5 * a_star * _GL_W * c_s_over_c / (a_grid * a_grid * e_grid)).sum()
    )

    dm_star = float(D_M(model, zs))
    shift_r = math.sqrt(model.omega_m0) * (model.H0 / C_LIGHT_KMS) * dm_star
    l_a = math.pi * dm_star / r_s_star
    return {
        "R": float(shift_r),
        "l_A": float(l_a),
        "omega_b": obh2,
        "r_s_star": r_s_star,
        "z_star": zs,
    }


def ihd_native_diagnostics(
    model: IHDModel,
    z: float | np.ndarray,
) -> dict[str, Any]:
    """Return IHD-native background diagnostics: Delta, Omega_I, floor_ratio (F_I), and floor_band."""
    if not isinstance(model, IHDModel):
        raise TypeError("ihd_native_diagnostics requires an IHDModel instance.")
    z_arr, _ = _validate_redshift(z)
    z_1d = np.atleast_1d(z_arr)
    return {
        "Delta": np.asarray(model.Delta(z_1d), dtype=float),
        "Omega_I": np.asarray(model.Omega_I(z_1d), dtype=float),
        "floor_ratio": np.asarray(model.F_I(z_1d), dtype=float),
        "floor_band": _FLOOR_BAND,
    }
