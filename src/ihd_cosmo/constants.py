"""Canonical physical constants, band constants, and branch presets for IHD Rev 16.1/16.3."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

# Fundamental SI constants (CODATA 2018 values used in IHD-CAL-017 / IHD-CAL-021)
HBAR_SI: float = 1.054571817e-34
C_LIGHT_SI: float = 2.99792458e8
G_NEWTON_SI: float = 6.67430e-11
K_BOLTZMANN_SI: float = 1.380649e-23
MPC_METERS: float = 3.0856775814913673e22

# Cosmological temperatures & radiation defaults
T_CMB_K: float = 2.72548
T_PLANCK_K: float = 1.416784e32

C_LIGHT_KMS: float = 299792.458
OMEGA_R_DEFAULT: float = 9.0e-5

# Canonical Rev 16.1 / D16.1-1 band constant: ln(T_P / T_gamma)
L_HBAR: float = math.log(T_PLANCK_K / T_CMB_K)

# Retired Rev 17.3 band constant — accessible only with legacy_audit=True
L_OLD: float = 73.94740646
AUDIT_STAMP_LEGACY: str = "RETIRED BAND — AUDIT ONLY"

# Complete odd-integer series coefficient: 2 * sum_{n>=0} 1 / (2n + 1)^2 = pi^2 / 4
C_THEORY_REGISTERED: float = math.pi**2 / 4.0

# Radiation energy density u_gamma [J/m^3] and critical density at H0 = 100 km/s/Mpc [J/m^3]
U_GAMMA_SI: float = (
    math.pi**2 * (K_BOLTZMANN_SI * T_CMB_K) ** 4 / (15.0 * (HBAR_SI * C_LIGHT_SI) ** 3)
)
RHO_CRIT_100_SI: float = (
    3.0 * (1.0e5 / MPC_METERS) ** 2 * C_LIGHT_SI**2 / (8.0 * math.pi * G_NEWTON_SI)
)

# Characteristic floor Hubble scale H_eps = 100 * sqrt(c L^2 u_gamma / rho_crit_100) [km/s/Mpc]
H_EPS_THEORY_KMS_MPC: float = 57.0447


# Canonical open theory gates shared by model provenance, explain(), and fit_dataset()
IHD_OPEN_GATES: tuple[str, ...] = (
    "PSD-3 (first-principles derivation of spectral/horizon floor band)",
    "PSD-8 (post-PB1 perturbation sector bounds beyond smooth background)",
    "CL-ε (closure floor scale c = pi^2/4 and H_eps derivation)",
)


class Branch(str, Enum):
    """Strict five-branch IHD taxonomy plus flat LCDM and w0waCDM comparators."""

    FROZEN = "frozen"
    THEORY_PLANCK = "theory-planck"
    THEORY_REGISTERED = "theory-registered"
    THEORY_CLOSURE = "theory-closure"
    FREE = "free"
    LCDM = "lcdm"
    W0WA = "w0wa"


@dataclass(frozen=True)
class BranchPreset:
    """Immutable parameter and provenance defaults for a cosmological branch."""

    branch: Branch
    label: str
    reference: str
    n_free_bg: int
    evidence_class: str
    maturity: str
    H0: float | None = None
    omega_m0: float | None = None
    alpha_I: float | None = None
    c: float | None = None
    r_d: float | None = None
    sigma_8: float | None = None
    w0: float = -1.0
    wa: float = 0.0
    open_gates: tuple[str, ...] = ()
    notes: str = ""


BRANCH_PRESETS: dict[Branch, BranchPreset] = {
    Branch.FROZEN: BranchPreset(
        branch=Branch.FROZEN,
        label="IHD Frozen (D17.3A-6)",
        reference="D17.3A-6 / IHD-CAL-016",
        n_free_bg=0,
        evidence_class="C",
        maturity="H2",
        H0=67.777941,
        omega_m0=0.307680442,
        alpha_I=0.7058279389,
        open_gates=IHD_OPEN_GATES,
        notes="Frozen alpha_I and H0 on canonical band L_HBAR.",
    ),
    Branch.THEORY_PLANCK: BranchPreset(
        branch=Branch.THEORY_PLANCK,
        label="IHD Theory (Planck 2018)",
        reference="IHD-CAL-021",
        n_free_bg=0,
        evidence_class="N",
        maturity="H2",
        H0=67.88832614097082,
        omega_m0=0.30746762963824825,
        c=C_THEORY_REGISTERED,
        r_d=147.34673351880414,
        sigma_8=0.8075215141193277,
        open_gates=IHD_OPEN_GATES,
        notes="Theory branch c = pi^2/4 conditioned on Planck 2018.",
    ),
    Branch.THEORY_REGISTERED: BranchPreset(
        branch=Branch.THEORY_REGISTERED,
        label="IHD Theory Registered (IHD-CAL-018)",
        reference="IHD-CAL-018 / D17.3A-7",
        n_free_bg=0,
        evidence_class="C",
        maturity="H2",
        H0=67.85,
        omega_m0=0.3066,
        c=C_THEORY_REGISTERED,
        open_gates=IHD_OPEN_GATES,
        notes="Registered prediction with complete odd-integer series c = pi^2/4.",
    ),
    Branch.THEORY_CLOSURE: BranchPreset(
        branch=Branch.THEORY_CLOSURE,
        label="IHD Theory Closure (IHD-CAL-031)",
        reference="IHD-CAL-031",
        n_free_bg=1,
        evidence_class="N",
        maturity="H2",
        H0=67.88832614097082,
        c=C_THEORY_REGISTERED,
        open_gates=IHD_OPEN_GATES,
        notes="One free background parameter H0 with fixed c = pi^2/4 (H_eps = 57.0447 km/s/Mpc).",
    ),
    Branch.FREE: BranchPreset(
        branch=Branch.FREE,
        label="IHD Free",
        reference="Rev 16.1/16.3",
        n_free_bg=1,
        evidence_class="N",
        maturity="H2",
        H0=67.777941,
        omega_m0=0.307680442,
        open_gates=IHD_OPEN_GATES,
        notes="1D Omega_m0 unanchored or 3D (omega_b, omega_c, h) anchored.",
    ),
    Branch.LCDM: BranchPreset(
        branch=Branch.LCDM,
        label="Flat LCDM",
        reference="IHD-CAL-021 baseline",
        n_free_bg=1,
        evidence_class="N",
        maturity="H3",
        H0=67.35227021717216,
        omega_m0=0.3152307424973757,
        notes="Flat Lambda-CDM comparator.",
    ),
    Branch.W0WA: BranchPreset(
        branch=Branch.W0WA,
        label="Flat w0waCDM (CPL)",
        reference="CPL dark-energy comparator",
        n_free_bg=3,
        evidence_class="N",
        maturity="H2",
        H0=67.35227021717216,
        omega_m0=0.3152307424973757,
        w0=-1.0,
        wa=0.0,
        notes="Flat CPL w0waCDM comparator.",
    ),
}
