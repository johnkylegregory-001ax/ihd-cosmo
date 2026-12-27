"""Canonical pure-Python Rev 16.1/16.3 background cosmology engine."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import brentq

from ihd_cosmo.constants import (
    AUDIT_STAMP_LEGACY,
    BRANCH_PRESETS,
    L_HBAR,
    L_OLD,
    OMEGA_R_DEFAULT,
    RHO_CRIT_100_SI,
    U_GAMMA_SI,
    Branch,
)


def _format_output(arr: np.ndarray, scalar: bool) -> float | np.ndarray:
    return float(arr) if scalar else arr


def _validate_omega_m0(omega_m0: float, omega_r0: float) -> float:
    val = float(omega_m0)
    upper = 1.0 - float(omega_r0)
    if not math.isfinite(val) or val < 0.0 or val > upper:
        raise ValueError(
            f"omega_m0 must satisfy 0 <= omega_m0 <= 1 - omega_r0 ({upper:.12g}), got {val}."
        )
    return val


def g_ihd(delta: float | np.ndarray) -> float | np.ndarray:
    """Compute g(Delta) = arctanh(Delta) + Delta."""
    scalar = np.ndim(delta) == 0
    d = np.asarray(delta, dtype=float)
    if np.any((d < 0.0) | (d >= 1.0)):
        raise ValueError("Delta must satisfy 0 <= Delta < 1.")
    return _format_output(np.arctanh(d) + d, scalar)


def F_ihd(delta: float | np.ndarray, L: float = L_HBAR) -> float | np.ndarray:
    """Compute the IHD floor suppression factor F_I(Delta) = 1 - g(Delta) / L."""
    if L <= 0.0:
        raise ValueError("Band constant L must be positive.")
    scalar = np.ndim(delta) == 0
    g_val = np.asarray(g_ihd(delta), dtype=float)
    return _format_output(1.0 - g_val / float(L), scalar)


def alpha_from_omega_m(
    omega_m0: float,
    L: float = L_HBAR,
    omega_r0: float = OMEGA_R_DEFAULT,
) -> float:
    """Solve alpha_I * F_I(sqrt(alpha_I / (1 + alpha_I))) = 1 - omega_m0 - omega_r0."""
    target = 1.0 - float(omega_m0) - float(omega_r0)
    if target <= 0.0:
        raise ValueError(
            f"Dark/information fraction 1 - omega_m0 - omega_r0 must be positive, got {target}."
        )
    if L <= 0.0:
        raise ValueError("Band constant L must be positive.")

    def residual(alpha: float) -> float:
        delta = math.sqrt(alpha / (1.0 + alpha))
        return alpha * float(F_ihd(delta, L)) - target

    lo = 1e-12
    hi = max(3.0, 4.0 * target + 1.0)
    if residual(lo) >= 0.0 or residual(hi) <= 0.0:
        raise ValueError(
            f"Could not bracket alpha_I for omega_m0={omega_m0}, omega_r0={omega_r0}, L={L}."
        )
    return float(brentq(residual, lo, hi, xtol=1e-15, rtol=1e-15))


def c_from_alpha_h0(alpha_I: float, H0: float, L: float = L_HBAR) -> float:
    """Convert (alpha_I, H0, L) to the floor coefficient c = eps_I / (L^2 u_gamma)."""
    if H0 <= 0.0 or L <= 0.0:
        raise ValueError("H0 and L must be positive.")
    h = float(H0) / 100.0
    eps_I = float(alpha_I) * RHO_CRIT_100_SI * h * h
    return eps_I / (float(L) ** 2 * U_GAMMA_SI)


def alpha_from_c_h0(c: float, H0: float, L: float = L_HBAR) -> float:
    """Convert (c, H0, L) to the dimensionless floor amplitude alpha_I."""
    if H0 <= 0.0 or L <= 0.0:
        raise ValueError("H0 and L must be positive.")
    h = float(H0) / 100.0
    return float(c) * (float(L) ** 2 * U_GAMMA_SI) / (RHO_CRIT_100_SI * h * h)


def _resolve_band(L: float | None, legacy_audit: bool) -> tuple[float, bool]:
    if L is None:
        return (L_OLD, True) if legacy_audit else (L_HBAR, False)
    L_val = float(L)
    if L_val <= 0.0:
        raise ValueError("Band constant L must be positive.")
    is_old = math.isclose(L_val, L_OLD, rel_tol=1e-6)
    if is_old and not legacy_audit:
        raise ValueError(
            f"Retired band L={L_val:.6f} (L_OLD) requires legacy_audit=True "
            f"({AUDIT_STAMP_LEGACY})."
        )
    is_legacy_stamp = legacy_audit and not math.isclose(L_val, L_HBAR, rel_tol=1e-12)
    return L_val, is_legacy_stamp


class IHDModel:
    """Canonical Rev 16.1/16.3 Information Horizon Dynamics background model."""

    def __init__(
        self,
        omega_m0: float | None = None,
        H0: float = 67.777941,
        *,
        alpha_I: float | None = None,
        c: float | None = None,
        L: float | None = None,
        omega_r0: float = OMEGA_R_DEFAULT,
        branch: Branch = Branch.FREE,
        legacy_audit: bool = False,
    ) -> None:
        if H0 <= 0.0:
            raise ValueError("H0 must be positive.")
        if omega_r0 < 0.0:
            raise ValueError("omega_r0 must be non-negative.")

        provided = sum(v is not None for v in (omega_m0, alpha_I, c))
        if provided != 1:
            raise ValueError(
                "Specify exactly one of omega_m0, alpha_I, or c for IHDModel."
            )

        self.branch = Branch(branch)
        self.H0 = float(H0)
        self.omega_r0 = float(omega_r0)
        self.L, self._is_legacy_band = _resolve_band(L, legacy_audit)
        self.legacy_audit = bool(legacy_audit)

        if alpha_I is not None:
            self.alpha_I = float(alpha_I)
            if self.alpha_I <= 0.0:
                raise ValueError("alpha_I must be positive.")
            self.Delta_0 = math.sqrt(self.alpha_I / (1.0 + self.alpha_I))
            self.F_I0 = float(F_ihd(self.Delta_0, self.L))
            self.Omega_I0 = self.alpha_I * self.F_I0
            self.omega_m0 = _validate_omega_m0(1.0 - self.omega_r0 - self.Omega_I0, self.omega_r0)
            self.c = c_from_alpha_h0(self.alpha_I, self.H0, self.L)
        elif c is not None:
            self.c = float(c)
            if self.c <= 0.0:
                raise ValueError("Floor coefficient c must be positive.")
            self.alpha_I = alpha_from_c_h0(self.c, self.H0, self.L)
            self.Delta_0 = math.sqrt(self.alpha_I / (1.0 + self.alpha_I))
            self.F_I0 = float(F_ihd(self.Delta_0, self.L))
            self.Omega_I0 = self.alpha_I * self.F_I0
            self.omega_m0 = _validate_omega_m0(1.0 - self.omega_r0 - self.Omega_I0, self.omega_r0)
        else:
            assert omega_m0 is not None
            self.omega_m0 = _validate_omega_m0(omega_m0, self.omega_r0)
            self.alpha_I = alpha_from_omega_m(self.omega_m0, self.L, self.omega_r0)
            self.Delta_0 = math.sqrt(self.alpha_I / (1.0 + self.alpha_I))
            self.F_I0 = float(F_ihd(self.Delta_0, self.L))
            self.Omega_I0 = 1.0 - self.omega_r0 - self.omega_m0
            self.c = c_from_alpha_h0(self.alpha_I, self.H0, self.L)

    def _matter_rad(self, z: np.ndarray) -> np.ndarray:
        zp1 = 1.0 + z
        return self.omega_m0 * zp1**3 + self.omega_r0 * zp1**4

    def _solve_E2_array(self, z_arr: np.ndarray, tol: float = 1e-14) -> np.ndarray:
        m = self._matter_rad(z_arr)
        x = m + self.alpha_I
        al = self.alpha_I
        L = self.L

        converged = False
        for _ in range(200):
            delta = np.sqrt(al / (al + x))
            x_new = m + al * (1.0 - (np.arctanh(delta) + delta) / L)
            err = np.abs(x_new - x) / np.maximum(1.0, np.abs(x_new))
            x = x_new
            if np.all(err < tol):
                converged = True
                break

        if not converged:
            flat_m = m.ravel()
            flat_x = x.ravel()
            for idx in range(flat_m.size):
                b = float(flat_m[idx])
                def res(val: float) -> float:
                    d = math.sqrt(al / (al + val))
                    return b + al * (1.0 - (math.atanh(d) + d) / L) - val

                cur = float(flat_x[idx])
                d_cur = math.sqrt(al / (al + max(cur, 1e-30)))
                err_i = abs(b + al * (1.0 - (math.atanh(d_cur) + d_cur) / L) - cur) / max(1.0, abs(cur))
                if not math.isfinite(cur) or err_i >= tol:
                    flat_x[idx] = brentq(
                        res,
                        max(b + 1e-14, 1e-14),
                        b + 2.0 * al + 1.0,
                        xtol=1e-14,
                        rtol=1e-15,
                    )
            x = flat_x.reshape(m.shape)
        return x

    def E2(self, z: float | np.ndarray) -> float | np.ndarray:
        """Dimensionless squared Hubble rate E^2(z) = H^2(z) / H0^2."""
        scalar = np.ndim(z) == 0
        z_arr = np.asarray(z, dtype=float)
        return _format_output(self._solve_E2_array(z_arr), scalar)

    def E(self, z: float | np.ndarray) -> float | np.ndarray:
        """Dimensionless Hubble rate E(z) = H(z) / H0."""
        scalar = np.ndim(z) == 0
        return _format_output(np.sqrt(np.asarray(self.E2(z), dtype=float)), scalar)

    def H(self, z: float | np.ndarray) -> float | np.ndarray:
        """Hubble parameter H(z) in km/s/Mpc."""
        scalar = np.ndim(z) == 0
        return _format_output(self.H0 * np.asarray(self.E(z), dtype=float), scalar)

    def Delta(self, z: float | np.ndarray) -> float | np.ndarray:
        """Master horizon coordinate Delta(z) = sqrt(alpha_I / (alpha_I + E^2(z)))."""
        scalar = np.ndim(z) == 0
        e2 = np.asarray(self.E2(z), dtype=float)
        return _format_output(np.sqrt(self.alpha_I / (self.alpha_I + e2)), scalar)

    def F_I(self, z: float | np.ndarray) -> float | np.ndarray:
        """Information-floor suppression factor F_I(Delta(z))."""
        return F_ihd(self.Delta(z), self.L)

    def Omega_I(self, z: float | np.ndarray) -> float | np.ndarray:
        """Fractional information-horizon density Omega_I(z) = alpha_I F_I(Delta(z)) / E^2(z)."""
        scalar = np.ndim(z) == 0
        e2 = np.asarray(self.E2(z), dtype=float)
        delta = np.sqrt(self.alpha_I / (self.alpha_I + e2))
        f_val = np.asarray(F_ihd(delta, self.L), dtype=float)
        return _format_output(self.alpha_I * f_val / e2, scalar)

    def _e2_and_eps(self, z_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        e2 = self._solve_E2_array(z_arr)
        d = np.sqrt(self.alpha_I / (self.alpha_I + e2))
        zp1 = 1.0 + z_arr
        num = 3.0 * self.omega_m0 * zp1**3 + 4.0 * self.omega_r0 * zp1**4
        denom = 2.0 * e2 * (1.0 - self.alpha_I * d * (2.0 - d * d) / (2.0 * self.L * e2))
        return e2, d, num / denom

    def eps_H(self, z: float | np.ndarray) -> float | np.ndarray:
        """Slow-roll / deceleration parameter epsilon_H(z) = -d(ln H)/d(ln a)."""
        scalar = np.ndim(z) == 0
        _, _, eps = self._e2_and_eps(np.asarray(z, dtype=float))
        return _format_output(eps, scalar)

    def q(self, z: float | np.ndarray) -> float | np.ndarray:
        """Deceleration parameter q(z) = epsilon_H(z) - 1."""
        scalar = np.ndim(z) == 0
        return _format_output(np.asarray(self.eps_H(z), dtype=float) - 1.0, scalar)

    def w_I(self, z: float | np.ndarray) -> float | np.ndarray:
        """Effective equation-of-state parameter w_I(z) of the information sector."""
        scalar = np.ndim(z) == 0
        _, d, eps = self._e2_and_eps(np.asarray(z, dtype=float))
        f_val = 1.0 - (np.arctanh(d) + d) / self.L
        return _format_output(-1.0 + d * (2.0 - d * d) * eps / (3.0 * self.L * f_val), scalar)

    def delta_E2_vs_lcdm(self, z: float | np.ndarray) -> float | np.ndarray:
        """Exact analytic difference E_IHD^2(z) - E_LCDM^2(z) = (alpha_I / L) (g(Delta_0) - g(Delta(z)))."""
        scalar = np.ndim(z) == 0
        delta = np.asarray(self.Delta(z), dtype=float)
        g0 = math.atanh(self.Delta_0) + self.Delta_0
        gz = np.arctanh(delta) + delta
        return _format_output((self.alpha_I / self.L) * (g0 - gz), scalar)

    def milestones(self) -> dict[str, float]:
        """Compute canonical background milestones: z_acc, z_eq, a_IGB, Delta_inf, H_inf (and E_inf)."""
        al = self.alpha_I
        L = self.L

        def find_root_or_nan(func, lo: float, hi: float) -> float:
            f_lo = func(lo)
            f_hi = func(hi)
            if math.isfinite(f_lo) and math.isfinite(f_hi) and f_lo * f_hi < 0.0:
                return float(brentq(func, lo, hi, xtol=1e-14, rtol=1e-15))
            return float("nan")

        # z_acc: eps_H(z) = 1
        z_acc = find_root_or_nan(lambda z: float(self.eps_H(z)) - 1.0, 0.0, 3.0)

        # z_eq: matter-information equality alpha_I F_I(Delta(z)) = omega_m0 (1 + z)^3
        def eq_res(z: float) -> float:
            e2 = float(self.E2(z))
            zp1 = 1.0 + z
            m = self.omega_m0 * zp1**3 + self.omega_r0 * zp1**4
            return (e2 - m) - self.omega_m0 * zp1**3

        z_eq = find_root_or_nan(eq_res, 0.0, 5.0)

        # a_IGB: future scale factor where E^2(a) = alpha_I (Delta = 1 / sqrt(2))
        def igb_res(a: float) -> float:
            return float(self.E2(1.0 / a - 1.0)) - al

        a_IGB = find_root_or_nan(igb_res, 1.0, 20.0)

        # Delta_inf: asymptotic future value where m -> 0
        def d_inf_res(d: float) -> float:
            return (d * d / (1.0 - d * d)) * (1.0 - (math.atanh(d) + d) / L) - 1.0

        Delta_inf = find_root_or_nan(d_inf_res, 0.1, 1.0 - 1e-12)
        if math.isfinite(Delta_inf):
            E_inf = math.sqrt(al * (1.0 - Delta_inf * Delta_inf)) / Delta_inf
            H_inf = self.H0 * E_inf
        else:
            E_inf = float("nan")
            H_inf = float("nan")

        return {
            "z_acc": z_acc,
            "z_eq": z_eq,
            "a_IGB": a_IGB,
            "Delta_inf": Delta_inf,
            "E_inf": E_inf,
            "H_inf": H_inf,
        }

    def provenance(self) -> dict[str, Any]:
        """Return structured provenance metadata for this model instance."""
        preset = BRANCH_PRESETS[self.branch]
        return {
            "branch": self.branch.value,
            "backend": "pure-python",
            "band_constant": float(self.L),
            "L_is_legacy": bool(self._is_legacy_band),
            "evidence_class": preset.evidence_class,
            "maturity": preset.maturity,
            "open_gates": list(preset.open_gates),
            "n_free_bg": preset.n_free_bg,
            "nuisance_mode": None,
            "audit_stamp": AUDIT_STAMP_LEGACY if self._is_legacy_band else None,
            "reference": preset.reference,
        }


class LCDMModel:
    """Flat Lambda-CDM comparator background model."""

    def __init__(
        self,
        omega_m0: float,
        H0: float = 67.35227021717216,
        *,
        omega_r0: float = OMEGA_R_DEFAULT,
        branch: Branch = Branch.LCDM,
    ) -> None:
        if H0 <= 0.0:
            raise ValueError("H0 must be positive.")
        if omega_r0 < 0.0:
            raise ValueError("omega_r0 must be non-negative.")
        self.branch = Branch(branch)
        self.omega_m0 = _validate_omega_m0(omega_m0, omega_r0)
        self.H0 = float(H0)
        self.omega_r0 = float(omega_r0)
        self.omega_de0 = 1.0 - self.omega_m0 - self.omega_r0

    def E2(self, z: float | np.ndarray) -> float | np.ndarray:
        """Dimensionless squared Hubble rate E^2(z)."""
        scalar = np.ndim(z) == 0
        zp1 = 1.0 + np.asarray(z, dtype=float)
        return _format_output(
            self.omega_m0 * zp1**3 + self.omega_r0 * zp1**4 + self.omega_de0,
            scalar,
        )

    def E(self, z: float | np.ndarray) -> float | np.ndarray:
        """Dimensionless Hubble rate E(z)."""
        scalar = np.ndim(z) == 0
        return _format_output(np.sqrt(np.asarray(self.E2(z), dtype=float)), scalar)

    def H(self, z: float | np.ndarray) -> float | np.ndarray:
        """Hubble parameter H(z) in km/s/Mpc."""
        scalar = np.ndim(z) == 0
        return _format_output(self.H0 * np.asarray(self.E(z), dtype=float), scalar)

    def eps_H(self, z: float | np.ndarray) -> float | np.ndarray:
        """Slow-roll / deceleration parameter epsilon_H(z) = -d(ln H)/d(ln a)."""
        scalar = np.ndim(z) == 0
        z_arr = np.asarray(z, dtype=float)
        zp1 = 1.0 + z_arr
        e2 = self.omega_m0 * zp1**3 + self.omega_r0 * zp1**4 + self.omega_de0
        num = 3.0 * self.omega_m0 * zp1**3 + 4.0 * self.omega_r0 * zp1**4
        return _format_output(num / (2.0 * e2), scalar)

    def q(self, z: float | np.ndarray) -> float | np.ndarray:
        """Deceleration parameter q(z) = epsilon_H(z) - 1."""
        scalar = np.ndim(z) == 0
        return _format_output(np.asarray(self.eps_H(z), dtype=float) - 1.0, scalar)

    def provenance(self) -> dict[str, Any]:
        """Return structured provenance metadata for this model instance."""
        preset = BRANCH_PRESETS[self.branch]
        return {
            "branch": self.branch.value,
            "backend": "pure-python",
            "band_constant": None,
            "evidence_class": preset.evidence_class,
            "maturity": preset.maturity,
            "open_gates": list(preset.open_gates),
            "n_free_bg": preset.n_free_bg,
            "nuisance_mode": None,
            "audit_stamp": None,
            "reference": preset.reference,
        }


class W0WAModel:
    """Flat CPL w0waCDM comparator background model."""

    def __init__(
        self,
        omega_m0: float,
        H0: float = 67.35227021717216,
        w0: float = -1.0,
        wa: float = 0.0,
        *,
        omega_r0: float = OMEGA_R_DEFAULT,
        branch: Branch = Branch.W0WA,
    ) -> None:
        if H0 <= 0.0:
            raise ValueError("H0 must be positive.")
        if omega_r0 < 0.0:
            raise ValueError("omega_r0 must be non-negative.")
        self.branch = Branch(branch)
        self.omega_m0 = _validate_omega_m0(omega_m0, omega_r0)
        self.H0 = float(H0)
        self.w0 = float(w0)
        self.wa = float(wa)
        self.omega_r0 = float(omega_r0)
        self.omega_de0 = 1.0 - self.omega_m0 - self.omega_r0

    def w_de(self, z: float | np.ndarray) -> float | np.ndarray:
        """CPL equation of state w(z) = w0 + wa * z / (1 + z)."""
        scalar = np.ndim(z) == 0
        z_arr = np.asarray(z, dtype=float)
        return _format_output(self.w0 + self.wa * z_arr / (1.0 + z_arr), scalar)

    def _f_de(self, z_arr: np.ndarray) -> np.ndarray:
        zp1 = 1.0 + z_arr
        return zp1 ** (3.0 * (1.0 + self.w0 + self.wa)) * np.exp(
            -3.0 * self.wa * z_arr / zp1
        )

    def E2(self, z: float | np.ndarray) -> float | np.ndarray:
        """Dimensionless squared Hubble rate E^2(z)."""
        scalar = np.ndim(z) == 0
        z_arr = np.asarray(z, dtype=float)
        zp1 = 1.0 + z_arr
        e2 = (
            self.omega_m0 * zp1**3
            + self.omega_r0 * zp1**4
            + self.omega_de0 * self._f_de(z_arr)
        )
        return _format_output(e2, scalar)

    def E(self, z: float | np.ndarray) -> float | np.ndarray:
        """Dimensionless Hubble rate E(z)."""
        scalar = np.ndim(z) == 0
        return _format_output(np.sqrt(np.asarray(self.E2(z), dtype=float)), scalar)

    def H(self, z: float | np.ndarray) -> float | np.ndarray:
        """Hubble parameter H(z) in km/s/Mpc."""
        scalar = np.ndim(z) == 0
        return _format_output(self.H0 * np.asarray(self.E(z), dtype=float), scalar)

    def eps_H(self, z: float | np.ndarray) -> float | np.ndarray:
        """Slow-roll / deceleration parameter epsilon_H(z) = -d(ln H)/d(ln a)."""
        scalar = np.ndim(z) == 0
        z_arr = np.asarray(z, dtype=float)
        zp1 = 1.0 + z_arr
        f_de = self._f_de(z_arr)
        w = self.w0 + self.wa * z_arr / zp1
        e2 = self.omega_m0 * zp1**3 + self.omega_r0 * zp1**4 + self.omega_de0 * f_de
        num = (
            3.0 * self.omega_m0 * zp1**3
            + 4.0 * self.omega_r0 * zp1**4
            + 3.0 * self.omega_de0 * (1.0 + w) * f_de
        )
        return _format_output(num / (2.0 * e2), scalar)

    def q(self, z: float | np.ndarray) -> float | np.ndarray:
        """Deceleration parameter q(z) = epsilon_H(z) - 1."""
        scalar = np.ndim(z) == 0
        return _format_output(np.asarray(self.eps_H(z), dtype=float) - 1.0, scalar)

    def provenance(self) -> dict[str, Any]:
        """Return structured provenance metadata for this model instance."""
        preset = BRANCH_PRESETS[self.branch]
        return {
            "branch": self.branch.value,
            "backend": "pure-python",
            "band_constant": None,
            "evidence_class": preset.evidence_class,
            "maturity": preset.maturity,
            "open_gates": list(preset.open_gates),
            "n_free_bg": preset.n_free_bg,
            "nuisance_mode": None,
            "audit_stamp": None,
            "reference": preset.reference,
        }


def build_model(
    branch: Branch,
    *,
    H0: float | None = None,
    omega_m0: float | None = None,
    alpha_I: float | None = None,
    c: float | None = None,
    w0: float = -1.0,
    wa: float = 0.0,
    omega_r0: float = OMEGA_R_DEFAULT,
    legacy_audit: bool = False,
) -> IHDModel | LCDMModel | W0WAModel:
    """Construct a cosmological background model from the canonical branch taxonomy."""
    b = Branch(branch)
    preset = BRANCH_PRESETS[b]

    fixed_branches = (Branch.FROZEN, Branch.THEORY_PLANCK, Branch.THEORY_REGISTERED)
    if b in fixed_branches:
        overrides = [
            name
            for name, val in (
                ("H0", H0),
                ("omega_m0", omega_m0),
                ("alpha_I", alpha_I),
                ("c", c),
            )
            if val is not None
        ]
        if overrides:
            raise ValueError(
                f"Branch '{b.value}' has fixed background parameters and rejects overrides "
                f"{overrides}; use Branch.FREE to vary background parameters."
            )
    elif b is Branch.THEORY_CLOSURE:
        overrides = [
            name
            for name, val in (
                ("omega_m0", omega_m0),
                ("alpha_I", alpha_I),
                ("c", c),
            )
            if val is not None
        ]
        if overrides:
            raise ValueError(
                f"Branch '{b.value}' fixes c = pi^2/4 and only accepts H0 overrides; "
                f"rejected {overrides}. Use Branch.FREE to vary other background parameters."
            )

    h0_val = preset.H0 if H0 is None else float(H0)
    assert h0_val is not None

    if b is Branch.LCDM:
        om_val = preset.omega_m0 if omega_m0 is None else float(omega_m0)
        assert om_val is not None
        return LCDMModel(omega_m0=om_val, H0=h0_val, omega_r0=omega_r0, branch=b)

    if b is Branch.W0WA:
        om_val = preset.omega_m0 if omega_m0 is None else float(omega_m0)
        assert om_val is not None
        return W0WAModel(
            omega_m0=om_val,
            H0=h0_val,
            w0=w0,
            wa=wa,
            omega_r0=omega_r0,
            branch=b,
        )

    provided = sum(v is not None for v in (omega_m0, alpha_I, c))
    if provided == 0:
        if b is Branch.FROZEN:
            alpha_I = preset.alpha_I
        elif b in (Branch.THEORY_PLANCK, Branch.THEORY_REGISTERED, Branch.THEORY_CLOSURE):
            c = preset.c
        else:
            omega_m0 = preset.omega_m0

    return IHDModel(
        omega_m0=omega_m0,
        H0=h0_val,
        alpha_I=alpha_I,
        c=c,
        omega_r0=omega_r0,
        branch=b,
        legacy_audit=legacy_audit,
    )
