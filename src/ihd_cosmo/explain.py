"""Equation explainer and scientific provenance metadata for IHD cosmology."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ihd_cosmo.constants import (
    AUDIT_STAMP_LEGACY,
    BRANCH_PRESETS,
    L_HBAR,
    L_OLD,
    Branch,
)
from ihd_cosmo.physics.background import (
    IHDModel,
    W0WAModel,
    build_model,
    g_ihd,
)
from ihd_cosmo.physics.observables import (
    BackgroundModel,
    D_A,
    D_H,
    D_L,
    D_M,
    D_V,
    S8,
    cmb_distance_priors_analytic,
    distance_modulus,
    lensing_efficiency,
    linear_growth,
    pb1_noslip_status,
    sound_horizon_eh98,
)

_OMEGA_B_FIDUCIAL: float = 0.02249103782602182
_SIGMA8_FIDUCIAL: float = (
    BRANCH_PRESETS[Branch.THEORY_PLANCK].sigma_8 or 0.8075215141193277
)
_FLOOR_BAND: tuple[float, float] = (0.978, 1.0)

_IHD_OPEN_GATES: tuple[str, ...] = (
    "PSD-3 (first-principles derivation of spectral/horizon floor band)",
    "PSD-8 (post-PB1 perturbation sector bounds beyond smooth background)",
    "CL-ε (closure floor scale c = pi^2/4 and H_eps derivation)",
)

_IHD_RETIREMENT_NOTES: tuple[str, ...] = (
    "Retired band constant L_old = 73.94740646 (L_log): replaced by canonical "
    "D16.1-1 band L_hbar = 73.028468; accessible only with legacy_audit=True "
    f"('{AUDIT_STAMP_LEGACY}').",
    "Retired Rev 7.1 curvature/shear couplings: superseded by conserved smooth "
    "P-B1 perturbation sector (D16-13/14, mu = Sigma = gamma_slip = 1).",
    "Retired running tensor mass / anomalous GW speed: gravitational-wave speed "
    "is conserved at c_T = 1 (D16-13/14).",
)

_BRANCH_DECISION_IDS: dict[Branch, tuple[str, ...]] = {
    Branch.FROZEN: ("D16.1-1", "D17.3A-6", "IHD-CAL-016"),
    Branch.THEORY_PLANCK: ("D16.1-1", "IHD-CAL-021"),
    Branch.THEORY_REGISTERED: ("D16.1-1", "D17.3A-7", "IHD-CAL-018"),
    Branch.THEORY_CLOSURE: ("D16.1-1", "IHD-CAL-031"),
    Branch.FREE: ("D16.1-1",),
    Branch.LCDM: ("IHD-CAL-021",),
    Branch.W0WA: ("CPL",),
}

_SYMBOLS: dict[str, dict[str, str]] = {
    "z": {
        "latex": r"z",
        "meaning": "Cosmological redshift (1 + z = 1/a)",
        "units": "dimensionless",
        "branch_role": "independent evaluation coordinate",
    },
    "E": {
        "latex": r"E(z)",
        "meaning": "Dimensionless Hubble rate H(z) / H_0",
        "units": "dimensionless",
        "branch_role": "derived by implicit fixed-point/Brent solver in IHD",
    },
    "H": {
        "latex": r"H(z)",
        "meaning": "Hubble expansion rate H_0 E(z)",
        "units": "km s^-1 Mpc^-1",
        "branch_role": "derived",
    },
    "H0": {
        "latex": r"H_0",
        "meaning": "Present-day Hubble constant at z = 0",
        "units": "km s^-1 Mpc^-1",
        "branch_role": "fixed in frozen/theory-planck/theory-registered; free in theory-closure/free/comparators",
    },
    "alpha_I": {
        "latex": r"\alpha_I",
        "meaning": "Dimensionless information-floor amplitude epsilon_I / rho_crit,0",
        "units": "dimensionless",
        "branch_role": "fixed in frozen; derived from (c, H_0) in theory branches; derived from Omega_m0 in free",
    },
    "c": {
        "latex": r"c",
        "meaning": "Odd-integer series floor coefficient epsilon_I / (L_hbar^2 u_gamma)",
        "units": "dimensionless",
        "branch_role": "fixed to pi^2/4 in theory branches; derived from (alpha_I, H_0) otherwise",
    },
    "H_eps": {
        "latex": r"H_\epsilon",
        "meaning": "Characteristic floor Hubble scale sqrt(alpha_I) H_0 (57.0447 km/s/Mpc for c = pi^2/4)",
        "units": "km s^-1 Mpc^-1",
        "branch_role": "fixed by c = pi^2/4 in theory branches",
    },
    "L_hbar": {
        "latex": r"L_{\hbar}",
        "meaning": "Canonical spectral band constant ln(T_P / T_gamma) ~= 73.028468 (D16.1-1)",
        "units": "dimensionless",
        "branch_role": "fixed physical constant (L_old = 73.9474 retired)",
    },
    "Delta": {
        "latex": r"\Delta(z)",
        "meaning": "Master horizon coordinate [1 + E^2(z) / alpha_I]^{-1/2} in [0, 1)",
        "units": "dimensionless",
        "branch_role": "derived",
    },
    "Delta_0": {
        "latex": r"\Delta_0",
        "meaning": "Present-day horizon coordinate sqrt(alpha_I / (1 + alpha_I))",
        "units": "dimensionless",
        "branch_role": "derived at z = 0",
    },
    "g_Delta": {
        "latex": r"g(\Delta)",
        "meaning": "Horizon saturation function artanh(Delta) + Delta",
        "units": "dimensionless",
        "branch_role": "derived",
    },
    "F_I": {
        "latex": r"F_I(\Delta)",
        "meaning": "Floor suppression ratio rho_I(z) / epsilon_I = 1 - g(Delta) / L_hbar",
        "units": "dimensionless",
        "branch_role": "derived (falsifier band [0.978, 1.0])",
    },
    "Omega_I": {
        "latex": r"\Omega_I(z)",
        "meaning": "Fractional information-horizon density alpha_I F_I(Delta) / E^2(z)",
        "units": "dimensionless",
        "branch_role": "derived",
    },
    "w_I": {
        "latex": r"w_I(z)",
        "meaning": "Effective information-sector equation-of-state parameter",
        "units": "dimensionless",
        "branch_role": "derived",
    },
    "Omega_m0": {
        "latex": r"\Omega_{m0}",
        "meaning": "Present-day total matter density parameter",
        "units": "dimensionless",
        "branch_role": "fixed in frozen/theory-planck/theory-registered; derived from flatness in theory-closure; free in free/comparators",
    },
    "Omega_r0": {
        "latex": r"\Omega_{r0}",
        "meaning": "Present-day radiation density parameter (default 9.0e-5 in pure-Python)",
        "units": "dimensionless",
        "branch_role": "configurable fixed background input",
    },
    "eps_H": {
        "latex": r"\epsilon_H(z)",
        "meaning": "Hubble slow-roll slope -d(ln H)/d(ln a)",
        "units": "dimensionless",
        "branch_role": "derived",
    },
    "q": {
        "latex": r"q(z)",
        "meaning": "Cosmic deceleration parameter epsilon_H(z) - 1",
        "units": "dimensionless",
        "branch_role": "derived",
    },
    "c_light": {
        "latex": r"c_{\mathrm{light}}",
        "meaning": "Speed of light (299792.458 km/s)",
        "units": "km s^-1",
        "branch_role": "exact SI constant",
    },
    "D_M": {
        "latex": r"D_M(z)",
        "meaning": "Transverse comoving distance (equals line-of-sight chi(z) in flat FLRW)",
        "units": "Mpc",
        "branch_role": "derived",
    },
    "D_H": {
        "latex": r"D_H(z)",
        "meaning": "Hubble distance c_light / H(z)",
        "units": "Mpc",
        "branch_role": "derived",
    },
    "D_V": {
        "latex": r"D_V(z)",
        "meaning": "Spherically averaged BAO distance [z D_M(z)^2 D_H(z)]^{1/3}",
        "units": "Mpc",
        "branch_role": "derived",
    },
    "D_A": {
        "latex": r"D_A(z)",
        "meaning": "Angular diameter distance D_M(z) / (1 + z)",
        "units": "Mpc",
        "branch_role": "derived",
    },
    "D_L": {
        "latex": r"D_L(z)",
        "meaning": "Luminosity distance (1 + z_hel) D_M(z_cmb)",
        "units": "Mpc",
        "branch_role": "derived",
    },
    "mu": {
        "latex": r"\mu(z)",
        "meaning": "Distance modulus 5 log10(D_L / Mpc) + 25",
        "units": "mag",
        "branch_role": "derived",
    },
    "D_z": {
        "latex": r"D(z)/D(0)",
        "meaning": "Normalized linear growth factor solving D'' + (2 - eps_H)D' - (3/2) Omega_m(a) D = 0",
        "units": "dimensionless",
        "branch_role": "derived (GR-identical under P-B1)",
    },
    "f": {
        "latex": r"f(z)",
        "meaning": "Logarithmic linear growth rate d(ln D)/d(ln a)",
        "units": "dimensionless",
        "branch_role": "derived",
    },
    "sigma_8": {
        "latex": r"\sigma_{8,0}",
        "meaning": "Present-day RMS linear matter fluctuation amplitude in 8 Mpc/h spheres",
        "units": "dimensionless",
        "branch_role": "fixed in theory-planck (0.80752); nuisance/input in other branches",
    },
    "fsigma8": {
        "latex": r"f\sigma_8(z)",
        "meaning": "Redshift-space distortion growth observable sigma_{8,0} f(z) D(z)/D(0)",
        "units": "dimensionless",
        "branch_role": "derived",
    },
    "S8": {
        "latex": r"S_8",
        "meaning": "Weak-lensing clustering amplitude sigma_{8,0} sqrt(Omega_m0 / 0.3)",
        "units": "dimensionless",
        "branch_role": "derived",
    },
    "lensing_efficiency": {
        "latex": r"D_{ls} / D_s",
        "meaning": "Flat-FLRW gravitational lensing distance efficiency (chi(z_s) - chi(z_l)) / chi(z_s)",
        "units": "dimensionless",
        "branch_role": "derived (conserved GR lensing under P-B1 Sigma = 1)",
    },
    "mu_grav": {
        "latex": r"\mu_{\mathrm{grav}}",
        "meaning": "Effective Poisson gravitational coupling ratio G_eff / G_N",
        "units": "dimensionless",
        "branch_role": "conserved unity (mu = 1) under P-B1 (D16-13/14)",
    },
    "Sigma": {
        "latex": r"\Sigma",
        "meaning": "Weyl-potential lensing coupling ratio",
        "units": "dimensionless",
        "branch_role": "conserved unity (Sigma = 1) under P-B1 (D16-13/14)",
    },
    "gamma_slip": {
        "latex": r"\gamma_{\mathrm{slip}}",
        "meaning": "Gravitational slip ratio Phi / Psi",
        "units": "dimensionless",
        "branch_role": "conserved unity (gamma_slip = 1) under P-B1 (D16-13/14)",
    },
    "c_T": {
        "latex": r"c_T",
        "meaning": "Tensor/gravitational-wave propagation speed in units of c_light",
        "units": "dimensionless",
        "branch_role": "conserved unity (c_T = 1) under P-B1 (D16-13/14)",
    },
    "r_d": {
        "latex": r"r_d",
        "meaning": "Sound horizon at baryon drag epoch (EH98 Eq. 26 pure-Python / CAMB r_drag)",
        "units": "Mpc",
        "branch_role": "derived from (omega_b, Omega_m0, h)",
    },
    "omega_b": {
        "latex": r"\omega_b",
        "meaning": "Physical baryon density Omega_b h^2",
        "units": "dimensionless",
        "branch_role": "BBN/CMB prior parameter",
    },
    "R": {
        "latex": r"R",
        "meaning": "CMB shift parameter sqrt(Omega_m0) (H_0 / c_light) D_M(z_*)",
        "units": "dimensionless",
        "branch_role": "derived",
    },
    "l_A": {
        "latex": r"\ell_A",
        "meaning": "CMB acoustic scale pi D_M(z_*) / r_s(z_*)",
        "units": "dimensionless",
        "branch_role": "derived",
    },
    "z_star": {
        "latex": r"z_*",
        "meaning": "Last-scattering photon decoupling redshift (~1089.9)",
        "units": "dimensionless",
        "branch_role": "reference recombination epoch",
    },
    "w0": {
        "latex": r"w_0",
        "meaning": "CPL present-day dark-energy equation-of-state parameter",
        "units": "dimensionless",
        "branch_role": "free parameter in w0wa comparator (fixed -1 in LCDM)",
    },
    "wa": {
        "latex": r"w_a",
        "meaning": "CPL dark-energy equation-of-state evolution slope -dw/da",
        "units": "dimensionless",
        "branch_role": "free parameter in w0wa comparator (fixed 0 in LCDM)",
    },
    "Omega_de0": {
        "latex": r"\Omega_{\mathrm{DE},0}",
        "meaning": "Present-day dark-energy density parameter 1 - Omega_m0 - Omega_r0",
        "units": "dimensionless",
        "branch_role": "derived from flatness in LCDM/w0wa",
    },
}


def _pick_symbols(*keys: str) -> dict[str, dict[str, str]]:
    return {k: dict(_SYMBOLS[k]) for k in keys}


def _dedup_tuple(*groups: tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for grp in groups:
        for item in grp:
            if item not in seen:
                seen.add(item)
                out.append(item)
    return tuple(out)


@dataclass(frozen=True)
class _ExplainSpec:
    target: str
    title: str
    latex: str
    plain_english: str
    symbol_keys: tuple[str, ...]
    governing_revision: str
    decision_ids: tuple[str, ...]
    evidence_class: str
    maturity: str
    open_gates: tuple[str, ...] = _IHD_OPEN_GATES
    retirement_notes: tuple[str, ...] = _IHD_RETIREMENT_NOTES
    ihd_only: bool = False


_SPECS: dict[str, _ExplainSpec] = {
    "E_z": _ExplainSpec(
        target="E_z",
        title="Dimensionless IHD Friedmann Expansion Rate E(z)",
        latex=(
            r"E^2(z) = \Omega_{m0}(1+z)^3 + \Omega_{r0}(1+z)^4 + "
            r"\alpha_I \left(1 - \frac{\operatorname{artanh}\Delta(z) + \Delta(z)}{L_{\hbar}}\right), "
            r"\quad \Delta(z) = \left(1 + \frac{E^2(z)}{\alpha_I}\right)^{-1/2}"
        ),
        plain_english=(
            "Self-consistent dimensionless Friedmann equation in Information Horizon "
            "Dynamics. Matter and radiation dilute normally while the information-horizon "
            "floor epsilon_I experiences logarithmic saturation F_I(Delta) governed by L_hbar."
        ),
        symbol_keys=("E", "z", "Omega_m0", "Omega_r0", "alpha_I", "Delta", "F_I", "L_hbar"),
        governing_revision="Rev 16.1/16.3",
        decision_ids=("D16.1-1",),
        evidence_class="C",
        maturity="H2",
    ),
    "H_z": _ExplainSpec(
        target="H_z",
        title="Hubble Expansion Rate H(z)",
        latex=r"H(z) = H_0 E(z)",
        plain_english=(
            "Physical Hubble expansion rate in km/s/Mpc obtained by scaling the "
            "dimensionless Friedmann expansion rate E(z) by H_0."
        ),
        symbol_keys=("H", "H0", "E", "z"),
        governing_revision="Rev 16.1/16.3",
        decision_ids=("D16.1-1",),
        evidence_class="C",
        maturity="H2",
    ),
    "Delta": _ExplainSpec(
        target="Delta",
        title="Master Horizon Coordinate Delta(z)",
        latex=(
            r"\Delta(z) = \left(1 + \frac{E^2(z)}{\alpha_I}\right)^{-1/2} = "
            r"\left(1 + \frac{H^2(z)}{H_\epsilon^2}\right)^{-1/2}, "
            r"\quad g(\Delta) = \operatorname{artanh}\Delta + \Delta"
        ),
        plain_english=(
            "Dimensionless ratio encoding the Hubble radius relative to the IHD "
            "characteristic floor scale H_eps = sqrt(alpha_I) H_0. Small Delta at high "
            "redshift recovers standard expansion; Delta approaches Delta_inf < 1 in the future."
        ),
        symbol_keys=("Delta", "E", "H", "alpha_I", "H_eps", "g_Delta", "z"),
        governing_revision="Rev 16.1/16.3 (IHD-CAL-039)",
        decision_ids=("D16.1-1", "IHD-CAL-039"),
        evidence_class="I",
        maturity="H2",
        ihd_only=True,
    ),
    "g_Delta": _ExplainSpec(
        target="g_Delta",
        title="Horizon Saturation Function g(Delta)",
        latex=r"g(\Delta) = \operatorname{artanh}(\Delta) + \Delta, \quad 0 \le \Delta < 1",
        plain_english=(
            "Exact analytic horizon saturation function entering the spectral floor "
            "suppression factor F_I(Delta) = 1 - g(Delta) / L_hbar."
        ),
        symbol_keys=("g_Delta", "Delta", "F_I", "L_hbar"),
        governing_revision="Rev 16.1/16.3",
        decision_ids=("D16.1-1",),
        evidence_class="I",
        maturity="H3",
        ihd_only=True,
    ),
    "F_I": _ExplainSpec(
        target="F_I",
        title="Information-Floor Suppression Factor F_I(Delta)",
        latex=r"F_I(\Delta) = 1 - \frac{\operatorname{artanh}(\Delta) + \Delta}{L_{\hbar}}",
        plain_english=(
            "Multiplicative suppression factor modulating the bare information-horizon "
            "floor epsilon_I. Approaches 1 at early times (Delta -> 0) and dips by ~2% at z = 0."
        ),
        symbol_keys=("F_I", "Delta", "g_Delta", "L_hbar"),
        governing_revision="Rev 16.1/16.3 (IHD-CAL-036)",
        decision_ids=("D16.1-1", "IHD-CAL-036"),
        evidence_class="C",
        maturity="H2",
        ihd_only=True,
    ),
    "floor_ratio": _ExplainSpec(
        target="floor_ratio",
        title="Floor-by-Epoch Diagnostic rho_I(z) / epsilon_I",
        latex=(
            r"\frac{\rho_I(z)}{\epsilon_I} = F_I(\Delta(z)) = "
            r"1 - \frac{\operatorname{artanh}(\Delta(z)) + \Delta(z)}{L_{\hbar}} "
            r"\in [0.978,\, 1.0]"
        ),
        plain_english=(
            "Epoch-by-epoch ratio of effective information-sector density to the bare "
            "horizon floor epsilon_I, bounded inside the IHD-CAL-036 falsifier band [0.978, 1.0]."
        ),
        symbol_keys=("F_I", "Delta", "L_hbar", "alpha_I", "z"),
        governing_revision="Rev 16.1/16.3 (IHD-CAL-036)",
        decision_ids=("D16.1-1", "IHD-CAL-036"),
        evidence_class="C",
        maturity="H2",
        ihd_only=True,
    ),
    "Omega_I": _ExplainSpec(
        target="Omega_I",
        title="Fractional Information-Horizon Density Omega_I(z)",
        latex=(
            r"\Omega_I(z) = \frac{\alpha_I F_I(\Delta(z))}{E^2(z)} = "
            r"\frac{\alpha_I}{E^2(z)}\left(1 - \frac{\operatorname{artanh}\Delta(z) + \Delta(z)}{L_{\hbar}}\right)"
        ),
        plain_english=(
            "Fraction of total critical energy density carried by the information-horizon "
            "sector at redshift z."
        ),
        symbol_keys=("Omega_I", "alpha_I", "F_I", "Delta", "E", "L_hbar", "z"),
        governing_revision="Rev 16.1/16.3 (IHD-CAL-036)",
        decision_ids=("D16.1-1", "IHD-CAL-036"),
        evidence_class="C",
        maturity="H2",
        ihd_only=True,
    ),
    "w_I": _ExplainSpec(
        target="w_I",
        title="Effective Information-Sector Equation of State w_I(z)",
        latex=(
            r"w_I(z) = -1 + \frac{\Delta(2 - \Delta^2)\,\epsilon_H}{3 L_{\hbar} F_I(\Delta)}"
        ),
        plain_english=(
            "Effective dark-sector equation-of-state parameter derived from the covariant "
            "conservation of the information-horizon floor; yields mild thawing (w_I0 ~= -0.9978)."
        ),
        symbol_keys=("w_I", "Delta", "eps_H", "L_hbar", "F_I", "z"),
        governing_revision="Rev 16.1/16.3",
        decision_ids=("D16.1-1",),
        evidence_class="C",
        maturity="H2",
        ihd_only=True,
    ),
    "delta_E2_vs_lcdm": _ExplainSpec(
        target="delta_E2_vs_lcdm",
        title="Exact Analytic Expansion Residual E_IHD^2(z) - E_LCDM^2(z)",
        latex=(
            r"E_{\mathrm{IHD}}^2(z) - E_{\Lambda\mathrm{CDM}}^2(z) = "
            r"\frac{\alpha_I}{L_{\hbar}}\bigl[g(\Delta_0) - g(\Delta(z))\bigr], "
            r"\quad g(\Delta) = \operatorname{artanh}\Delta + \Delta"
        ),
        plain_english=(
            "Exact closed-form identity comparing IHD against flat LCDM at matched "
            "(Omega_m0, Omega_r0). Positive at z > 0 because g(Delta_0) > g(Delta(z))."
        ),
        symbol_keys=("E", "alpha_I", "L_hbar", "g_Delta", "Delta_0", "Delta", "z"),
        governing_revision="Rev 16.1/16.3",
        decision_ids=("D16.1-1",),
        evidence_class="I",
        maturity="H3",
        ihd_only=True,
    ),
    "eps_H": _ExplainSpec(
        target="eps_H",
        title="Kinematic Slow-Roll Parameter epsilon_H(z) and Deceleration q(z)",
        latex=(
            r"\epsilon_H(z) = -\frac{d\ln H}{d\ln a} = "
            r"\frac{3\Omega_{m0}(1+z)^3 + 4\Omega_{r0}(1+z)^4}"
            r"{2 E^2(z)\left[1 - \frac{\alpha_I \Delta(2-\Delta^2)}{2 L_{\hbar} E^2(z)}\right]}, "
            r"\quad q(z) = \epsilon_H(z) - 1"
        ),
        plain_english=(
            "Exact logarithmic expansion-rate slope governing deceleration-to-acceleration "
            "transition (epsilon_H = 1) and the Hubble friction term in linear growth."
        ),
        symbol_keys=("eps_H", "q", "H", "E", "Omega_m0", "Omega_r0", "alpha_I", "Delta", "L_hbar", "z"),
        governing_revision="Rev 16.1/16.3",
        decision_ids=("D16.1-1",),
        evidence_class="I",
        maturity="H3",
    ),
    "D_M": _ExplainSpec(
        target="D_M",
        title="Transverse Comoving Distance D_M(z)",
        latex=r"D_M(z) = \chi(z) = \frac{c_{\mathrm{light}}}{H_0}\int_0^z \frac{dz'}{E(z')}",
        plain_english=(
            "Flat-FLRW transverse comoving distance in Mpc integrated via 64-point "
            "Gauss-Legendre quadrature over u = ln(1 + z)."
        ),
        symbol_keys=("D_M", "c_light", "H0", "E", "z"),
        governing_revision="Rev 16.1/16.3",
        decision_ids=("D16.1-1", "IHD-CAL-017"),
        evidence_class="I",
        maturity="H3",
    ),
    "D_H": _ExplainSpec(
        target="D_H",
        title="Hubble Distance D_H(z)",
        latex=r"D_H(z) = \frac{c_{\mathrm{light}}}{H(z)} = \frac{c_{\mathrm{light}}}{H_0 E(z)}",
        plain_english=(
            "Radial BAO Hubble distance scale in Mpc inversely proportional to H(z)."
        ),
        symbol_keys=("D_H", "c_light", "H", "H0", "E", "z"),
        governing_revision="Rev 16.1/16.3",
        decision_ids=("D16.1-1", "IHD-CAL-017"),
        evidence_class="I",
        maturity="H3",
    ),
    "D_V": _ExplainSpec(
        target="D_V",
        title="Spherically Averaged BAO Distance D_V(z)",
        latex=r"D_V(z) = \bigl[z\, D_M(z)^2\, D_H(z)\bigr]^{1/3}",
        plain_english=(
            "Isotropic volume-averaged BAO distance scale combining two transverse "
            "modes (D_M) and one radial mode (D_H)."
        ),
        symbol_keys=("D_V", "D_M", "D_H", "z"),
        governing_revision="Rev 16.1/16.3",
        decision_ids=("D16.1-1", "IHD-CAL-017"),
        evidence_class="I",
        maturity="H3",
    ),
    "D_A": _ExplainSpec(
        target="D_A",
        title="Angular Diameter Distance D_A(z)",
        latex=r"D_A(z) = \frac{D_M(z)}{1 + z}",
        plain_english=(
            "Physical angular diameter distance in Mpc relating observed angular size "
            "to proper transverse physical size."
        ),
        symbol_keys=("D_A", "D_M", "z"),
        governing_revision="Rev 16.1/16.3",
        decision_ids=("D16.1-1",),
        evidence_class="I",
        maturity="H3",
    ),
    "D_L": _ExplainSpec(
        target="D_L",
        title="Luminosity Distance D_L(z_cmb, z_hel)",
        latex=r"D_L(z_{\mathrm{cmb}}, z_{\mathrm{hel}}) = (1 + z_{\mathrm{hel}})\, D_M(z_{\mathrm{cmb}})",
        plain_english=(
            "Etherington distance-duality luminosity distance in Mpc, supporting distinct "
            "CMB-frame redshift z_cmb and heliocentric redshift z_hel for supernova catalogs."
        ),
        symbol_keys=("D_L", "D_M", "z"),
        governing_revision="Rev 16.1/16.3",
        decision_ids=("D16.1-1", "IHD-CAL-022"),
        evidence_class="I",
        maturity="H3",
    ),
    "mu": _ExplainSpec(
        target="mu",
        title="Supernova Distance Modulus mu(z)",
        latex=(
            r"\mu(z_{\mathrm{cmb}}, z_{\mathrm{hel}}) = "
            r"5\log_{10}\!\left(\frac{D_L(z_{\mathrm{cmb}}, z_{\mathrm{hel}})}{\mathrm{Mpc}}\right) + 25"
        ),
        plain_english=(
            "Standard astronomical distance modulus in magnitudes; absolute SN Ia "
            "magnitude M_B is profiled analytically in Gaussian likelihood evaluation."
        ),
        symbol_keys=("mu", "D_L", "z"),
        governing_revision="Rev 16.1/16.3 (IHD-CAL-022)",
        decision_ids=("D16.1-1", "IHD-CAL-022"),
        evidence_class="I",
        maturity="H3",
    ),
    "fsigma8": _ExplainSpec(
        target="fsigma8",
        title="Linear Growth Observable f*sigma_8(z)",
        latex=(
            r"D'' + (2 - \epsilon_H)D' - \frac{3}{2}\Omega_m(a) D = 0, \qquad "
            r"f\sigma_8(z) = \sigma_{8,0}\, f(z)\,\frac{D(z)}{D(0)}"
        ),
        plain_english=(
            "Redshift-space distortion growth rate observable integrated in N = ln(a). "
            "Under conserved P-B1 (mu = Sigma = 1), linear perturbations obey the GR ODE "
            "driven by the IHD background expansion H(z)."
        ),
        symbol_keys=("fsigma8", "sigma_8", "f", "D_z", "eps_H", "Omega_m0", "z"),
        governing_revision="Rev 16.1/16.3 (D16-13/14, IHD-CAL-019)",
        decision_ids=("D16.1-1", "D16-13", "D16-14", "IHD-CAL-019"),
        evidence_class="I",
        maturity="H2",
    ),
    "S8": _ExplainSpec(
        target="S8",
        title="Weak-Lensing Clustering Amplitude S_8",
        latex=r"S_8 = \sigma_{8,0} \sqrt{\frac{\Omega_{m0}}{0.3}}",
        plain_english=(
            "Standard weak-lensing degeneracy combination of matter clustering amplitude "
            "sigma_{8,0} and present-day matter fraction Omega_m0."
        ),
        symbol_keys=("S8", "sigma_8", "Omega_m0"),
        governing_revision="Rev 16.1/16.3 (D16-13/14)",
        decision_ids=("D16.1-1", "D16-13", "D16-14"),
        evidence_class="I",
        maturity="H2",
    ),
    "lensing_efficiency": _ExplainSpec(
        target="lensing_efficiency",
        title="Gravitational Lensing Distance Efficiency D_ls / D_s",
        latex=(
            r"\frac{D_{ls}}{D_s} = \frac{\chi(z_s) - \chi(z_l)}{\chi(z_s)}, "
            r"\qquad 0 \le z_l < z_s"
        ),
        plain_english=(
            "Flat-FLRW geometric lensing kernel ratio; combined with conserved P-B1 "
            "Sigma = 1 (D16-13/14), gravitational lensing depends purely on the IHD "
            "background distances."
        ),
        symbol_keys=("lensing_efficiency", "D_M", "Sigma", "z"),
        governing_revision="Rev 16.1/16.3 (D16-13/14)",
        decision_ids=("D16.1-1", "D16-13", "D16-14"),
        evidence_class="I",
        maturity="H3",
    ),
    "pb1_noslip": _ExplainSpec(
        target="pb1_noslip",
        title="Conserved P-B1 No-Slip & Tensor-Speed Invariance",
        latex=(
            r"\mu_{\mathrm{grav}} = 1, \qquad \Sigma = 1, \qquad "
            r"\gamma_{\mathrm{slip}} = \frac{\Phi}{\Psi} = 1, \qquad c_T = 1"
        ),
        plain_english=(
            "Smooth information-sector closure (P-B1) guarantees GR-identical linear "
            "matter growth, gravitational lensing potentials, zero anisotropic stress "
            "slip, and luminary tensor propagation speed c_T = 1."
        ),
        symbol_keys=("mu_grav", "Sigma", "gamma_slip", "c_T"),
        governing_revision="Rev 16.1/16.3 (D16-13/14)",
        decision_ids=("D16-13", "D16-14", "D16.1-1"),
        evidence_class="I",
        maturity="H3",
    ),
    "r_d": _ExplainSpec(
        target="r_d",
        title="Baryon-Drag Sound Horizon r_d",
        latex=(
            r"r_d^{\mathrm{EH98}} = \frac{44.5\,\ln\!\left(9.83 / (\Omega_{m0} h^2)\right)}"
            r"{\sqrt{1 + 10\,\omega_b^{0.75}}}\ \mathrm{Mpc}"
        ),
        plain_english=(
            "Pure-Python Eisenstein & Hu (1998, Eq. 26) baryon-drag sound horizon fitting "
            "formula (~1-2% above CAMB r_drag; use optional [camb] backend for sub-percent "
            "massive-neutrino r_drag)."
        ),
        symbol_keys=("r_d", "omega_b", "Omega_m0", "H0"),
        governing_revision="Rev 16.1/16.3 (IHD-CAL-054)",
        decision_ids=("D16.1-1", "IHD-CAL-054"),
        evidence_class="N",
        maturity="H2",
    ),
    "cmb_priors": _ExplainSpec(
        target="cmb_priors",
        title="Compressed CMB Distance Priors (R, l_A, omega_b)",
        latex=(
            r"R = \sqrt{\Omega_{m0}}\,\frac{H_0}{c_{\mathrm{light}}}\,D_M(z_*), \qquad "
            r"\ell_A = \frac{\pi\, D_M(z_*)}{r_s(z_*)}"
        ),
        plain_english=(
            "Analytic compressed CMB shift parameter R and acoustic scale l_A evaluated "
            "at decoupling z_* = 1089.9 via pure-Python Gauss-Legendre quadrature."
        ),
        symbol_keys=("R", "l_A", "omega_b", "z_star", "D_M", "Omega_m0", "H0", "c_light"),
        governing_revision="Rev 16.1/16.3 (IHD-CAL-017/018)",
        decision_ids=("D16.1-1", "IHD-CAL-017", "IHD-CAL-018"),
        evidence_class="N",
        maturity="H2",
    ),
    "frozen": _ExplainSpec(
        target="frozen",
        title="Branch: IHD Frozen (D17.3A-6)",
        latex=(
            r"\alpha_I = 0.7058279389, \quad H_0 = 67.777941\ \mathrm{km\,s^{-1}\,Mpc^{-1}}, "
            r"\quad \Omega_{m0} = 0.307680442, \quad L_{\hbar} = \ln(T_P/T_\gamma)"
        ),
        plain_english=(
            "Zero-free-background-parameter frozen IHD branch established in D17.3A-6 / "
            "IHD-CAL-016. Survey datasets serve strictly as out-of-sample comparison data."
        ),
        symbol_keys=("alpha_I", "H0", "Omega_m0", "L_hbar", "E", "Delta", "F_I"),
        governing_revision="Rev 16.1/16.3 (D17.3A-6)",
        decision_ids=("D16.1-1", "D17.3A-6", "IHD-CAL-016"),
        evidence_class=BRANCH_PRESETS[Branch.FROZEN].evidence_class,
        maturity=BRANCH_PRESETS[Branch.FROZEN].maturity,
    ),
    "theory-planck": _ExplainSpec(
        target="theory-planck",
        title="Branch: IHD Theory (Planck 2018 Anchor)",
        latex=(
            r"c = \frac{\pi^2}{4}, \quad H_0 = 67.888326\ \mathrm{km\,s^{-1}\,Mpc^{-1}}, "
            r"\quad \Omega_{m0} = 0.307468, \quad H_\epsilon = 57.0447\ \mathrm{km\,s^{-1}\,Mpc^{-1}}"
        ),
        plain_english=(
            "Zero-free-background-parameter theory branch with c = pi^2/4 anchored to "
            "Planck 2018 (IHD-CAL-021, r_d = 147.35 Mpc, sigma_8 = 0.80752). Only "
            "survey-specific nuisances may be profiled."
        ),
        symbol_keys=("c", "H0", "Omega_m0", "H_eps", "alpha_I", "L_hbar", "r_d", "sigma_8"),
        governing_revision="Rev 16.1/16.3 (IHD-CAL-021)",
        decision_ids=("D16.1-1", "IHD-CAL-021"),
        evidence_class=BRANCH_PRESETS[Branch.THEORY_PLANCK].evidence_class,
        maturity=BRANCH_PRESETS[Branch.THEORY_PLANCK].maturity,
    ),
    "theory-registered": _ExplainSpec(
        target="theory-registered",
        title="Branch: IHD Theory Registered (IHD-CAL-018 / D17.3A-7)",
        latex=(
            r"c = \frac{\pi^2}{4}, \quad H_0 = 67.85\ \mathrm{km\,s^{-1}\,Mpc^{-1}}, "
            r"\quad \Omega_{m0} = 0.3066, \quad L_{\hbar} = \ln(T_P/T_\gamma)"
        ),
        plain_english=(
            "Zero-free-background-parameter registered CMB-angle prediction from "
            "IHD-CAL-018 / D17.3A-7. Preserved immutably so later survey fits never "
            "overwrite the pre-registered benchmark."
        ),
        symbol_keys=("c", "H0", "Omega_m0", "alpha_I", "L_hbar", "H_eps"),
        governing_revision="Rev 16.1/16.3 (D17.3A-7)",
        decision_ids=("D16.1-1", "D17.3A-7", "IHD-CAL-018"),
        evidence_class=BRANCH_PRESETS[Branch.THEORY_REGISTERED].evidence_class,
        maturity=BRANCH_PRESETS[Branch.THEORY_REGISTERED].maturity,
    ),
    "theory-closure": _ExplainSpec(
        target="theory-closure",
        title="Branch: IHD Theory Closure (1D H_0 Fit, Fixed c = pi^2/4)",
        latex=(
            r"c = \frac{\pi^2}{4} \implies \alpha_I(H_0) = \left(\frac{H_\epsilon}{H_0}\right)^2, "
            r"\quad \Omega_{m0}(H_0) = 1 - \Omega_{r0} - \alpha_I F_I(\Delta_0)"
        ),
        plain_english=(
            "One-parameter theory-closure branch (IHD-CAL-031) holding c = pi^2/4 "
            "(H_eps = 57.0447 km/s/Mpc) fixed while fitting H_0 and deriving alpha_I "
            "and Omega_m0 from spatial flatness."
        ),
        symbol_keys=("c", "H_eps", "H0", "alpha_I", "Omega_m0", "Omega_r0", "F_I", "L_hbar"),
        governing_revision="Rev 16.1/16.3 (IHD-CAL-031)",
        decision_ids=("D16.1-1", "IHD-CAL-031"),
        evidence_class=BRANCH_PRESETS[Branch.THEORY_CLOSURE].evidence_class,
        maturity=BRANCH_PRESETS[Branch.THEORY_CLOSURE].maturity,
    ),
    "free": _ExplainSpec(
        target="free",
        title="Branch: IHD Free Fit (1D Omega_m0 or 3D Scale-Anchored)",
        latex=(
            r"\alpha_I F_I\!\left(\sqrt{\frac{\alpha_I}{1 + \alpha_I}}\right) = "
            r"1 - \Omega_{m0} - \Omega_{r0}"
        ),
        plain_english=(
            "Unconstrained phenomenological IHD branch fitting 1D Omega_m0 on unanchored "
            "distance data (or 3D omega_b, omega_c, h when scale-anchored) like-for-like "
            "against flat LCDM and w0waCDM."
        ),
        symbol_keys=("Omega_m0", "Omega_r0", "alpha_I", "F_I", "H0", "c", "L_hbar"),
        governing_revision="Rev 16.1/16.3",
        decision_ids=("D16.1-1",),
        evidence_class=BRANCH_PRESETS[Branch.FREE].evidence_class,
        maturity=BRANCH_PRESETS[Branch.FREE].maturity,
    ),
    "lcdm": _ExplainSpec(
        target="lcdm",
        title="Comparator: Flat Lambda-CDM",
        latex=r"E^2(z) = \Omega_{m0}(1+z)^3 + \Omega_{r0}(1+z)^4 + (1 - \Omega_{m0} - \Omega_{r0})",
        plain_english=(
            "Standard flat cosmological-constant comparator evaluated through the exact "
            "same numerical integrators and likelihoods for strictly like-for-like Delta chi^2."
        ),
        symbol_keys=("E", "Omega_m0", "Omega_r0", "Omega_de0", "H0", "z"),
        governing_revision="Baseline Comparator (IHD-CAL-021)",
        decision_ids=("IHD-CAL-021",),
        evidence_class=BRANCH_PRESETS[Branch.LCDM].evidence_class,
        maturity=BRANCH_PRESETS[Branch.LCDM].maturity,
        open_gates=(),
        retirement_notes=(),
    ),
    "w0wa": _ExplainSpec(
        target="w0wa",
        title="Comparator: Flat CPL w0waCDM",
        latex=(
            r"E^2(z) = \Omega_{m0}(1+z)^3 + \Omega_{r0}(1+z)^4 + "
            r"\Omega_{\mathrm{DE},0}(1+z)^{3(1 + w_0 + w_a)}\exp\!\left(-\frac{3 w_a z}{1+z}\right)"
        ),
        plain_english=(
            "Flat Chevallier-Polarski-Linder evolving dark-energy comparator with three "
            "background parameters (Omega_m0, w_0, w_a) on equal numerical footing."
        ),
        symbol_keys=("E", "Omega_m0", "Omega_r0", "Omega_de0", "w0", "wa", "H0", "z"),
        governing_revision="Baseline Comparator (CPL)",
        decision_ids=("CPL",),
        evidence_class=BRANCH_PRESETS[Branch.W0WA].evidence_class,
        maturity=BRANCH_PRESETS[Branch.W0WA].maturity,
        open_gates=(),
        retirement_notes=(),
    ),
}

EXPLAIN_CATALOG: tuple[str, ...] = tuple(_SPECS.keys())
_BRANCH_KEYS: frozenset[str] = frozenset(b.value for b in Branch)

_COMPARATOR_SPECS: dict[tuple[str, Branch], _ExplainSpec] = {
    ("E_z", Branch.LCDM): _ExplainSpec(
        target="E_z",
        title="Dimensionless Flat Lambda-CDM Expansion Rate E(z)",
        latex=(
            r"E^2(z) = \Omega_{m0}(1+z)^3 + \Omega_{r0}(1+z)^4 + "
            r"(1 - \Omega_{m0} - \Omega_{r0})"
        ),
        plain_english=(
            "Standard flat Lambda-CDM dimensionless Friedmann equation with matter, "
            "radiation, and a constant vacuum-energy fraction Omega_DE0 = 1 - Omega_m0 - Omega_r0."
        ),
        symbol_keys=("E", "z", "Omega_m0", "Omega_r0", "Omega_de0"),
        governing_revision="Baseline Comparator (IHD-CAL-021)",
        decision_ids=("IHD-CAL-021",),
        evidence_class=BRANCH_PRESETS[Branch.LCDM].evidence_class,
        maturity=BRANCH_PRESETS[Branch.LCDM].maturity,
        open_gates=(),
        retirement_notes=(),
    ),
    ("E_z", Branch.W0WA): _ExplainSpec(
        target="E_z",
        title="Dimensionless Flat CPL w0waCDM Expansion Rate E(z)",
        latex=(
            r"E^2(z) = \Omega_{m0}(1+z)^3 + \Omega_{r0}(1+z)^4 + "
            r"\Omega_{\mathrm{DE},0}(1+z)^{3(1 + w_0 + w_a)}\exp\!\left(-\frac{3 w_a z}{1+z}\right)"
        ),
        plain_english=(
            "Flat Chevallier-Polarski-Linder (CPL) dark-energy comparator with evolving "
            "equation of state w(z) = w_0 + w_a z / (1 + z)."
        ),
        symbol_keys=("E", "z", "Omega_m0", "Omega_r0", "Omega_de0", "w0", "wa"),
        governing_revision="Baseline Comparator (CPL)",
        decision_ids=("CPL",),
        evidence_class=BRANCH_PRESETS[Branch.W0WA].evidence_class,
        maturity=BRANCH_PRESETS[Branch.W0WA].maturity,
        open_gates=(),
        retirement_notes=(),
    ),
    ("eps_H", Branch.LCDM): _ExplainSpec(
        target="eps_H",
        title="Flat Lambda-CDM Kinematic Slow-Roll Parameter epsilon_H(z) and Deceleration q(z)",
        latex=(
            r"\epsilon_H(z) = -\frac{d\ln H}{d\ln a} = "
            r"\frac{3\Omega_{m0}(1+z)^3 + 4\Omega_{r0}(1+z)^4}{2 E^2(z)}, "
            r"\quad q(z) = \epsilon_H(z) - 1"
        ),
        plain_english=(
            "Exact logarithmic expansion-rate slope in flat Lambda-CDM where the "
            "cosmological constant (w = -1) contributes zero enthalpy term to the numerator."
        ),
        symbol_keys=("eps_H", "q", "H", "E", "Omega_m0", "Omega_r0", "Omega_de0", "z"),
        governing_revision="Baseline Comparator (IHD-CAL-021)",
        decision_ids=("IHD-CAL-021",),
        evidence_class="I",
        maturity=BRANCH_PRESETS[Branch.LCDM].maturity,
        open_gates=(),
        retirement_notes=(),
    ),
    ("eps_H", Branch.W0WA): _ExplainSpec(
        target="eps_H",
        title="Flat CPL w0waCDM Kinematic Slow-Roll Parameter epsilon_H(z) and Deceleration q(z)",
        latex=(
            r"\epsilon_H(z) = -\frac{d\ln H}{d\ln a} = "
            r"\frac{3\Omega_{m0}(1+z)^3 + 4\Omega_{r0}(1+z)^4 + "
            r"3\Omega_{\mathrm{DE},0}(1 + w(z)) f_{\mathrm{DE}}(z)}{2 E^2(z)}, "
            r"\quad w(z) = w_0 + \frac{w_a z}{1+z}, \quad q(z) = \epsilon_H(z) - 1"
        ),
        plain_english=(
            "Exact logarithmic expansion-rate slope in flat CPL w0waCDM including the "
            "evolving dark-energy enthalpy term (1 + w(z)) f_DE(z)."
        ),
        symbol_keys=("eps_H", "q", "H", "E", "Omega_m0", "Omega_r0", "Omega_de0", "w0", "wa", "z"),
        governing_revision="Baseline Comparator (CPL)",
        decision_ids=("CPL",),
        evidence_class="I",
        maturity=BRANCH_PRESETS[Branch.W0WA].maturity,
        open_gates=(),
        retirement_notes=(),
    ),
}


@dataclass(frozen=True)
class Explanation:
    """Structured mathematical and provenance explanation for an IHD observable or branch."""

    target: str
    title: str
    latex: str
    plain_english: str
    symbols: dict[str, dict[str, str]]
    governing_revision: str
    decision_ids: tuple[str, ...]
    evidence_class: str
    maturity: str
    open_gates: tuple[str, ...]
    retirement_notes: tuple[str, ...]
    trace: dict[str, Any] | None = None
    branch: str = Branch.THEORY_PLANCK.value
    band_constant: float | None = L_HBAR
    legacy_audit: bool = False
    audit_stamp: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "target": self.target,
            "title": self.title,
            "branch": self.branch,
            "band_constant": self.band_constant,
            "legacy_audit": self.legacy_audit,
            "audit_stamp": self.audit_stamp,
            "latex": self.latex,
            "plain_english": self.plain_english,
            "symbols": copy.deepcopy(self.symbols),
            "governing_revision": self.governing_revision,
            "decision_ids": list(self.decision_ids),
            "evidence_class": self.evidence_class,
            "maturity": self.maturity,
            "open_gates": list(self.open_gates),
            "retirement_notes": list(self.retirement_notes),
            "trace": copy.deepcopy(self.trace),
        }

    def to_markdown(self) -> str:
        """Render a clean terminal/notebook Markdown summary with LaTeX and provenance."""
        lines: list[str] = []
        if self.audit_stamp:
            lines.append(f"> **AUDIT STAMP:** `{self.audit_stamp}`")
            lines.append("")

        band_str = f"{self.band_constant:.6f}" if self.band_constant is not None else "N/A"
        lines.extend(
            [
                f"# {self.title} (`{self.target}`)",
                "",
                f"- **Branch:** `{self.branch}`",
                f"- **Band Constant:** `{band_str}`",
                f"- **Governing Revision:** {self.governing_revision}",
                f"- **Decision IDs:** {', '.join(self.decision_ids)}",
                f"- **Evidence Class / Maturity:** `{self.evidence_class}` / `{self.maturity}`",
                "",
                "## Equation",
                "",
                "$$",
                self.latex,
                "$$",
                "",
                "## Physical Meaning",
                "",
                self.plain_english,
                "",
                "## Symbols",
                "",
                "| Symbol | Meaning | Units | Branch Role |",
                "|---|---|---|---|",
            ]
        )
        for sym, info in self.symbols.items():
            lines.append(
                f"| `{sym}` | {info['meaning']} | {info['units']} | {info['branch_role']} |"
            )

        if self.trace is not None:
            lines.extend(["", f"## Numerical Evaluation Trace (`z = {self.trace['z']}`)", ""])
            for key, val in self.trace.items():
                if isinstance(val, float):
                    lines.append(f"- **{key}:** `{val:.10g}`")
                else:
                    lines.append(f"- **{key}:** `{val}`")

        lines.extend(["", "## Open Gates", ""])
        if self.open_gates:
            for gate in self.open_gates:
                lines.append(f"- {gate}")
        else:
            lines.append("- None (standard comparator)")

        lines.extend(["", "## Retirement Notices", ""])
        if self.retirement_notes:
            for note in self.retirement_notes:
                lines.append(f"- {note}")
        else:
            lines.append("- None")

        return "\n".join(lines)


def _validate_z(z: float) -> float:
    z_val = float(z)
    if not math.isfinite(z_val) or z_val < 0.0:
        raise ValueError(f"z must be finite and non-negative, got {z_val}.")
    return z_val


def _evaluate_trace(
    target_key: str,
    model: BackgroundModel,
    branch: Branch,
    z_val: float,
    audit_stamp: str | None,
) -> dict[str, Any]:
    preset = BRANCH_PRESETS[branch]
    e2 = float(model.E2(z_val))
    e_val = float(model.E(z_val))
    h_val = float(model.H(z_val))
    eps_h = float(model.eps_H(z_val))
    q_val = float(model.q(z_val))

    trace: dict[str, Any] = {
        "z": z_val,
        "branch": branch.value,
        "H0": float(model.H0),
        "omega_m0": float(model.omega_m0),
        "omega_r0": float(model.omega_r0),
        "E2": e2,
        "E": e_val,
        "H": h_val,
        "eps_H": eps_h,
        "q": q_val,
    }

    if isinstance(model, IHDModel):
        delta = float(model.Delta(z_val))
        g_val = float(g_ihd(delta))
        f_val = float(model.F_I(z_val))
        omega_i = float(model.Omega_I(z_val))
        w_i = float(model.w_I(z_val))
        trace.update(
            {
                "band_constant": float(model.L),
                "alpha_I": float(model.alpha_I),
                "c": float(model.c),
                "Delta": delta,
                "g_Delta": g_val,
                "F_I": f_val,
                "floor_ratio": f_val,
                "Omega_I": omega_i,
                "w_I": w_i,
            }
        )
    else:
        w_de = float(model.w_de(z_val)) if isinstance(model, W0WAModel) else -1.0
        trace.update({"band_constant": None, "w_de": w_de})

    if audit_stamp is not None:
        trace["audit_stamp"] = audit_stamp

    if target_key in _BRANCH_KEYS or target_key == "E_z":
        trace["value"] = e_val
    elif target_key == "H_z":
        trace["value"] = h_val
    elif target_key == "Delta":
        trace["value"] = trace["Delta"]
    elif target_key == "g_Delta":
        trace["value"] = trace["g_Delta"]
    elif target_key == "F_I":
        trace["value"] = trace["F_I"]
    elif target_key == "floor_ratio":
        trace["floor_band"] = list(_FLOOR_BAND)
        trace["value"] = trace["F_I"]
    elif target_key == "Omega_I":
        trace["value"] = trace["Omega_I"]
    elif target_key == "w_I":
        trace["value"] = trace["w_I"]
    elif target_key == "delta_E2_vs_lcdm":
        assert isinstance(model, IHDModel)
        d_e2 = float(model.delta_E2_vs_lcdm(z_val))
        trace["Delta_0"] = float(model.Delta_0)
        trace["value"] = d_e2
    elif target_key == "eps_H":
        trace["value"] = eps_h
    elif target_key == "D_M":
        dm = float(D_M(model, z_val))
        trace["D_M"] = dm
        trace["value"] = dm
    elif target_key == "D_H":
        dh = float(D_H(model, z_val))
        trace["D_H"] = dh
        trace["value"] = dh
    elif target_key == "D_V":
        dm = float(D_M(model, z_val))
        dh = float(D_H(model, z_val))
        dv = float(D_V(model, z_val))
        trace["D_M"] = dm
        trace["D_H"] = dh
        trace["D_V"] = dv
        trace["value"] = dv
    elif target_key == "D_A":
        da = float(D_A(model, z_val))
        trace["D_A"] = da
        trace["value"] = da
    elif target_key == "D_L":
        dl = float(D_L(model, z_val))
        trace["D_L"] = dl
        trace["value"] = dl
    elif target_key == "mu":
        mu_val = float(distance_modulus(model, z_val))
        dl = float(D_L(model, z_val))
        trace["D_L"] = dl
        trace["mu"] = mu_val
        trace["value"] = mu_val
    elif target_key == "fsigma8":
        sigma8_0 = preset.sigma_8 if preset.sigma_8 is not None else _SIGMA8_FIDUCIAL
        a_init = min(1.0 / 301.0, 1.0 / (z_val + 10.0))
        d_arr, f_arr = linear_growth(model, z_val, a_init=a_init)
        d_norm = float(np.asarray(d_arr).item())
        f_rate = float(np.asarray(f_arr).item())
        fs8 = float(sigma8_0 * f_rate * d_norm)
        trace["sigma8_0_fiducial"] = float(sigma8_0)
        trace["D_norm"] = d_norm
        trace["f"] = f_rate
        trace["fsigma8"] = fs8
        trace["value"] = fs8
    elif target_key == "S8":
        sigma8_0 = preset.sigma_8 if preset.sigma_8 is not None else _SIGMA8_FIDUCIAL
        s8_val = float(S8(model, sigma8_0))
        trace["sigma8_0_fiducial"] = float(sigma8_0)
        trace["S8"] = s8_val
        trace["value"] = s8_val
    elif target_key == "lensing_efficiency":
        z_s = max(2.0 * z_val, z_val + 0.5)
        eff = float(lensing_efficiency(model, z_val, z_s))
        trace["z_l"] = z_val
        trace["z_s_fiducial"] = z_s
        trace["lensing_efficiency"] = eff
        trace["value"] = eff
    elif target_key == "pb1_noslip":
        pb1 = pb1_noslip_status()
        trace["mu_grav"] = pb1["mu"]
        trace["Sigma"] = pb1["Sigma"]
        trace["gamma_slip"] = pb1["gamma_slip"]
        trace["c_T"] = pb1["c_T"]
        trace["eta"] = pb1["eta"]
        trace["status"] = pb1["status"]
        trace["value"] = 1.0
    elif target_key == "r_d":
        rd_val = float(
            sound_horizon_eh98(_OMEGA_B_FIDUCIAL, model.omega_m0, model.H0 / 100.0)
        )
        trace["omega_b_fiducial"] = _OMEGA_B_FIDUCIAL
        trace["r_d"] = rd_val
        trace["value"] = rd_val
    elif target_key == "cmb_priors":
        priors = cmb_distance_priors_analytic(model, _OMEGA_B_FIDUCIAL)
        trace["omega_b_fiducial"] = _OMEGA_B_FIDUCIAL
        trace["R"] = priors["R"]
        trace["l_A"] = priors["l_A"]
        trace["r_s_star"] = priors["r_s_star"]
        trace["z_star"] = priors["z_star"]
        trace["value"] = priors["l_A"]

    return trace


def explain(
    target: str,
    *,
    branch: Branch = Branch.THEORY_PLANCK,
    z: float | None = None,
    legacy_audit: bool = False,
) -> Explanation:
    """Return structured LaTeX, physical meaning, provenance, and optional trace at redshift z."""
    target_key = target.value if isinstance(target, Branch) else str(target)
    if target_key not in _SPECS:
        raise KeyError(
            f"Unknown target '{target_key}'. Available targets: {', '.join(EXPLAIN_CATALOG)}."
        )

    base_spec = _SPECS[target_key]
    try:
        requested_branch = Branch(branch)
    except ValueError as exc:
        raise ValueError(
            f"Unknown Branch '{branch}'. Expected one of {[b.value for b in Branch]}."
        ) from exc

    effective_branch = Branch(target_key) if target_key in _BRANCH_KEYS else requested_branch
    is_ihd_branch = effective_branch not in (Branch.LCDM, Branch.W0WA)

    if base_spec.ihd_only and not is_ihd_branch:
        raise ValueError(
            f"Target '{target_key}' is an IHD-native diagnostic and requires an IHD branch, "
            f"not '{effective_branch.value}'."
        )

    spec = _COMPARATOR_SPECS.get((target_key, effective_branch), base_spec)
    band_constant = (L_OLD if legacy_audit else L_HBAR) if is_ihd_branch else None
    audit_stamp = AUDIT_STAMP_LEGACY if legacy_audit else None

    if target_key in _BRANCH_KEYS or (target_key, effective_branch) in _COMPARATOR_SPECS:
        decision_ids = spec.decision_ids
    elif not is_ihd_branch:
        decision_ids = _dedup_tuple(
            tuple(d for d in spec.decision_ids if d != "D16.1-1"),
            _BRANCH_DECISION_IDS[effective_branch],
        )
    else:
        decision_ids = _dedup_tuple(
            spec.decision_ids,
            _BRANCH_DECISION_IDS[effective_branch],
        )

    open_gates = spec.open_gates if is_ihd_branch else ()
    retirement_notes = spec.retirement_notes if is_ihd_branch else ()

    trace: dict[str, Any] | None = None
    if z is not None:
        z_val = _validate_z(z)
        model = build_model(effective_branch, legacy_audit=bool(legacy_audit))
        trace = _evaluate_trace(target_key, model, effective_branch, z_val, audit_stamp)

    return Explanation(
        target=spec.target,
        title=spec.title,
        latex=spec.latex,
        plain_english=spec.plain_english,
        symbols=_pick_symbols(*spec.symbol_keys),
        governing_revision=spec.governing_revision,
        decision_ids=decision_ids,
        evidence_class=spec.evidence_class,
        maturity=spec.maturity,
        open_gates=open_gates,
        retirement_notes=retirement_notes,
        trace=trace,
        branch=effective_branch.value,
        band_constant=band_constant,
        legacy_audit=bool(legacy_audit),
        audit_stamp=audit_stamp,
    )
