"""Optional [camb] background-only adapter for IHD, LCDM, and w0waCDM models."""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ihd_cosmo.constants import C_LIGHT_KMS
from ihd_cosmo.physics.background import IHDModel, LCDMModel, W0WAModel
from ihd_cosmo.physics.observables import BackgroundModel, _format_output, _validate_redshift


def is_camb_available() -> bool:
    """Return True if the optional `camb` package is importable without importing it."""
    return importlib.util.find_spec("camb") is not None


def ihd_w_of_a_table(
    model: BackgroundModel,
    n_points: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate an ascending (a, w(a)) dark-energy equation-of-state table on [1e-5, 1.0]."""
    n = int(n_points)
    if n < 2:
        raise ValueError(f"n_points must be >= 2, got {n}.")
    lna = np.linspace(math.log(1.0e-5), 0.0, n)
    a = np.exp(lna)
    z = 1.0 / a - 1.0
    if isinstance(model, IHDModel):
        w = np.asarray(model.w_I(z), dtype=float)
    elif isinstance(model, W0WAModel):
        w = np.asarray(model.w_de(z), dtype=float)
    elif isinstance(model, LCDMModel):
        w = np.full_like(a, -1.0, dtype=float)
    else:
        raise TypeError(f"Unsupported model type: {type(model).__name__}.")
    return a, w


@dataclass(frozen=True)
class CambBackgroundResult:
    """Background distance and recombination summary from CAMB."""

    r_drag: float
    theta_star: float
    H0: float
    omega_b: float
    omega_c: float
    mnu: float
    nnu: float
    T_cmb: float
    _results: Any
    backend: str = "camb-background"

    def _eval_vec(self, fn: Any, z: float | np.ndarray) -> float | np.ndarray:
        z_arr, scalar = _validate_redshift(z)
        if scalar:
            return float(fn(float(z_arr)))
        vals = np.asarray(fn(z_arr.ravel()), dtype=float).reshape(z_arr.shape)
        return _format_output(vals, False)

    def D_M(self, z: float | np.ndarray) -> float | np.ndarray:
        """Compute CAMB comoving radial (flat transverse) distance D_M(z) [Mpc]."""
        return self._eval_vec(self._results.comoving_radial_distance, z)

    def H(self, z: float | np.ndarray) -> float | np.ndarray:
        """Compute CAMB Hubble parameter H(z) [km/s/Mpc]."""
        return self._eval_vec(self._results.hubble_parameter, z)

    def D_H(self, z: float | np.ndarray) -> float | np.ndarray:
        """Compute CAMB Hubble distance D_H(z) = c / H(z) [Mpc]."""
        z_arr, scalar = _validate_redshift(z)
        return _format_output(C_LIGHT_KMS / np.asarray(self.H(z_arr), dtype=float), scalar)


def camb_background(
    model: BackgroundModel,
    omega_b: float,
    omega_c: float,
    H0: float | None = None,
    mnu: float = 0.06,
    nnu: float = 3.044,
    T_cmb: float = 2.7255,
) -> CambBackgroundResult:
    """Evaluate background distances, r_drag, and theta_star via optional CAMB DarkEnergyPPF."""
    if not is_camb_available():
        raise ImportError(
            "Optional dependency 'camb' is not installed. Install with: pip install 'ihd-cosmo[camb]'"
        )
    ob = float(omega_b)
    oc = float(omega_c)
    h0 = model.H0 if H0 is None else float(H0)
    mnu_val = float(mnu)
    nnu_val = float(nnu)
    t_val = float(T_cmb)
    if not math.isfinite(ob) or ob <= 0.0:
        raise ValueError(f"omega_b must be finite and positive, got {ob}.")
    if not math.isfinite(oc) or oc <= 0.0:
        raise ValueError(f"omega_c must be finite and positive, got {oc}.")
    if not math.isfinite(h0) or h0 <= 0.0:
        raise ValueError(f"H0 must be finite and positive, got {h0}.")
    if not math.isfinite(mnu_val) or mnu_val < 0.0:
        raise ValueError(f"mnu must be finite and non-negative, got {mnu_val}.")
    if not math.isfinite(nnu_val) or nnu_val <= 0.0:
        raise ValueError(f"nnu must be finite and positive, got {nnu_val}.")
    if not math.isfinite(t_val) or t_val <= 0.0:
        raise ValueError(f"T_cmb must be finite and positive, got {t_val}.")

    import camb

    pars = camb.set_params(
        H0=h0,
        ombh2=ob,
        omch2=oc,
        mnu=mnu_val,
        num_massive_neutrinos=1 if mnu_val > 0.0 else 0,
        nnu=nnu_val,
        TCMB=t_val,
        dark_energy_model="ppf",
    )
    if isinstance(model, IHDModel):
        de = camb.dark_energy.DarkEnergyPPF()
        de.set_w_a_table(*ihd_w_of_a_table(model))
        pars.DarkEnergy = de
    elif isinstance(model, W0WAModel):
        pars.set_dark_energy(w=model.w0, wa=model.wa, dark_energy_model="ppf")
    elif not isinstance(model, LCDMModel):
        raise TypeError(f"Unsupported model type: {type(model).__name__}.")

    res = camb.get_background(pars)
    derived = res.get_derived_params()
    return CambBackgroundResult(
        r_drag=float(derived["rdrag"]),
        theta_star=float(derived["thetastar"]) / 100.0,
        H0=h0,
        omega_b=ob,
        omega_c=oc,
        mnu=mnu_val,
        nnu=nnu_val,
        T_cmb=t_val,
        _results=res,
        backend="camb-background",
    )
