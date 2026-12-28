"""Core observatory dataset schemas, covariance validation, and fail-closed guards."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator, UnivariateSpline
from scipy.linalg import LinAlgError, cholesky, solve_triangular

_ASYMMETRY_AUTO_TOL: float = 1.0e-10


class Observable(str, Enum):
    """Canonical cosmological observable identifiers used across likelihood datasets."""

    DM_OVER_RD = "DM_over_rd"
    DH_OVER_RD = "DH_over_rd"
    DV_OVER_RD = "DV_over_rd"
    H_Z = "H_z"
    MU = "mu"
    D_L = "D_L"
    FSIGMA8 = "fsigma8"
    S8 = "S8"
    OMEGA_I = "Omega_I"
    DELTA = "Delta"
    FLOOR_RATIO = "floor_ratio"
    THETA_STAR = "theta_star"
    R_CMB = "R_CMB"
    LA_CMB = "l_A_CMB"
    OMEGA_B = "omega_b"
    OMEGA_BC = "omega_bc"


_OBSERVABLE_ALIASES: dict[str, Observable] = {
    "dm_over_rd": Observable.DM_OVER_RD,
    "dm_over_rs": Observable.DM_OVER_RD,
    "d_m_over_rd": Observable.DM_OVER_RD,
    "d_m_over_rs": Observable.DM_OVER_RD,
    "d_m": Observable.DM_OVER_RD,
    "dm": Observable.DM_OVER_RD,
    "dh_over_rd": Observable.DH_OVER_RD,
    "dh_over_rs": Observable.DH_OVER_RD,
    "d_h_over_rd": Observable.DH_OVER_RD,
    "d_h_over_rs": Observable.DH_OVER_RD,
    "d_h": Observable.DH_OVER_RD,
    "dh": Observable.DH_OVER_RD,
    "dv_over_rd": Observable.DV_OVER_RD,
    "dv_over_rs": Observable.DV_OVER_RD,
    "d_v_over_rd": Observable.DV_OVER_RD,
    "d_v_over_rs": Observable.DV_OVER_RD,
    "d_v": Observable.DV_OVER_RD,
    "dv": Observable.DV_OVER_RD,
    "h_z": Observable.H_Z,
    "hz": Observable.H_Z,
    "h(z)": Observable.H_Z,
    "h": Observable.H_Z,
    "mu": Observable.MU,
    "d_l": Observable.D_L,
    "dl": Observable.D_L,
    "fsigma8": Observable.FSIGMA8,
    "f_sigma8": Observable.FSIGMA8,
    "fs8": Observable.FSIGMA8,
    "s8": Observable.S8,
    "s_8": Observable.S8,
    "omega_i": Observable.OMEGA_I,
    "delta": Observable.DELTA,
    "floor_ratio": Observable.FLOOR_RATIO,
    "f_i": Observable.FLOOR_RATIO,
    "theta_star": Observable.THETA_STAR,
    "thetastar": Observable.THETA_STAR,
    "theta*": Observable.THETA_STAR,
    "r_cmb": Observable.R_CMB,
    "r": Observable.R_CMB,
    "l_a_cmb": Observable.LA_CMB,
    "la_cmb": Observable.LA_CMB,
    "l_a": Observable.LA_CMB,
    "la": Observable.LA_CMB,
    "omega_b": Observable.OMEGA_B,
    "ombh2": Observable.OMEGA_B,
    "omega_bc": Observable.OMEGA_BC,
    "ombch2": Observable.OMEGA_BC,
}


def parse_observable(raw: str | Observable) -> Observable:
    """Normalize an observable enum value or common survey alias to :class:`Observable`."""
    if isinstance(raw, Observable):
        return raw
    if not isinstance(raw, str):
        raise TypeError(f"Expected str or Observable, got {type(raw).__name__}.")
    key = raw.strip().lower().replace(" ", "_")
    if key in _OBSERVABLE_ALIASES:
        return _OBSERVABLE_ALIASES[key]
    for member in Observable:
        if member.value.lower() == key or member.name.lower() == key:
            return member
    valid = ", ".join(m.value for m in Observable)
    raise ValueError(f"Unknown observable {raw!r}. Supported observables: {valid}.")


class CovarianceError(ValueError):
    """Raised when a dataset covariance matrix is invalid, asymmetric, or not positive definite."""


class BlockedDatasetError(RuntimeError):
    """Raised when attempting to use a fail-closed blocked dataset without audit override."""


BLOCKED_DATASETS: dict[str, dict[str, str]] = {
    "spt3g_d1_kk_v3.0.1": {
        "label": "SPT-3G D1 kappa-kappa lensing likelihood v3.0.1",
        "reason": (
            "BLOCKED: SPT-3G D1 lensing likelihood v3.0.1 is gated closed pending "
            "validated upstream release 3.1.0 (IHD-CAL-016 / IHD-CAL-021)."
        ),
        "reference": "IHD-CAL-016 / IHD-CAL-021 / RESULTS_LEDGER.md",
        "status": "blocked",
    }
}


def _normalize_dataset_key(dataset_id: str) -> str:
    return dataset_id.strip().lower().replace("spt-3g", "spt3g").replace(" ", "_")


def check_blocked_dataset(dataset_id: str, *, allow_blocked_audit: bool = False) -> str | None:
    """Fail closed if *dataset_id* is blocked unless ``allow_blocked_audit=True``."""
    key = _normalize_dataset_key(dataset_id)
    entry = BLOCKED_DATASETS.get(key)
    if entry is None:
        return None
    if not allow_blocked_audit:
        raise BlockedDatasetError(entry["reason"])
    return f"{entry['reason']} [AUDIT ONLY OVERRIDE ENABLED]"


def _format_eigenvalue(val: float) -> str:
    if val == 0.0 or abs(val) >= 1.0e-4:
        return f"{val:.6f}"
    return f"{val:.3e}"


@dataclass
class GaussianDataset:
    """Validated multivariate Gaussian cosmological dataset backed by Cholesky factorization."""

    name: str
    z: np.ndarray
    observables: list[Observable]
    values: np.ndarray
    cov: np.ndarray
    dataset_id: str = ""
    sha256: str | None = None
    citation: str = ""
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    allow_blocked_audit: bool = False
    cholesky_L: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.dataset_id:
            self.dataset_id = self.name
        self.warnings = list(self.warnings)
        self.metadata = dict(self.metadata)

        blocked_warning = check_blocked_dataset(
            self.dataset_id, allow_blocked_audit=self.allow_blocked_audit
        )
        if blocked_warning is not None:
            self.warnings.append(blocked_warning)

        z_arr = np.array(self.z, dtype=float, copy=True)
        val_arr = np.array(self.values, dtype=float, copy=True)
        if z_arr.ndim != 1 or val_arr.ndim != 1:
            raise ValueError("z and values must be 1D arrays.")
        n = z_arr.shape[0]
        if n == 0:
            raise ValueError(f"Dataset '{self.name}' must contain at least one datum.")
        if val_arr.shape[0] != n:
            raise ValueError(
                f"Dataset '{self.name}': values length ({val_arr.shape[0]}) != z length ({n})."
            )
        if not np.all(np.isfinite(z_arr)) or np.any(z_arr < 0.0):
            raise ValueError(f"Dataset '{self.name}': z must be finite and non-negative.")
        if not np.all(np.isfinite(val_arr)):
            raise ValueError(f"Dataset '{self.name}': values must be finite.")

        obs_list = [parse_observable(o) for o in self.observables]
        if len(obs_list) != n:
            raise ValueError(
                f"Dataset '{self.name}': observables length ({len(obs_list)}) != z length ({n})."
            )

        cov_arr = np.array(self.cov, dtype=float, copy=True)
        if cov_arr.shape != (n, n):
            raise CovarianceError(
                f"Covariance matrix for '{self.name}' has shape {cov_arr.shape}, expected ({n}, {n})."
            )
        if not np.all(np.isfinite(cov_arr)):
            raise CovarianceError(f"Covariance matrix for '{self.name}' contains non-finite values.")

        asym = float(np.max(np.abs(cov_arr - cov_arr.T)))
        if asym > _ASYMMETRY_AUTO_TOL:
            raise CovarianceError(
                f"Covariance matrix for '{self.name}' is asymmetric "
                f"(max |C - C.T| = {asym:.3e} > {_ASYMMETRY_AUTO_TOL:.1e})."
            )
        if asym > 0.0:
            cov_arr = 0.5 * (cov_arr + cov_arr.T)
            self.warnings.append(
                f"Covariance matrix for '{self.name}' was symmetrized "
                f"(max |C - C.T| = {asym:.3e} <= {_ASYMMETRY_AUTO_TOL:.1e})."
            )

        try:
            chol = cholesky(cov_arr, lower=True, check_finite=True)
        except LinAlgError as exc:
            min_eig = float(np.min(np.linalg.eigvalsh(cov_arr)))
            raise CovarianceError(
                f"Covariance matrix for '{self.name}' is not positive definite "
                f"(min eigenvalue = {_format_eigenvalue(min_eig)})."
            ) from exc

        self.z = z_arr
        self.observables = obs_list
        self.values = val_arr
        self.cov = cov_arr
        self.cholesky_L = chol

    @property
    def n_data(self) -> int:
        return int(self.z.shape[0])

    def eval_chi2(self, theory_values: Sequence[float] | np.ndarray) -> float:
        """Compute exact Mahalanobis chi2 = ||L^-1 (y - mu)||^2 without matrix inversion."""
        theory = np.asarray(theory_values, dtype=float)
        if theory.shape != self.values.shape:
            raise ValueError(
                f"Expected theory vector of shape {self.values.shape}, got {theory.shape}."
            )
        if not np.all(np.isfinite(theory)):
            raise ValueError(f"Theory vector for '{self.name}' contains non-finite values.")
        residual = self.values - theory
        whitened = solve_triangular(self.cholesky_L, residual, lower=True, check_finite=False)
        return float(np.dot(whitened, whitened))


@dataclass
class TabulatedGridDataset:
    """1D, 2D, or 3D tabulated delta-chi2 likelihood evaluator with safe OOB clamping."""

    name: str
    z: float | np.ndarray
    observables: list[Observable]
    axes: list[np.ndarray]
    chi2_grid: np.ndarray
    dataset_id: str = ""
    sha256: str | None = None
    citation: str = ""
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    allow_blocked_audit: bool = False
    oob_penalty_scale: float = 100.0
    _interpolator: Any = field(init=False, repr=False)
    _min_grid: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.dataset_id:
            self.dataset_id = self.name
        self.warnings = list(self.warnings)
        self.metadata = dict(self.metadata)

        blocked_warning = check_blocked_dataset(
            self.dataset_id, allow_blocked_audit=self.allow_blocked_audit
        )
        if blocked_warning is not None:
            self.warnings.append(blocked_warning)

        z_arr = np.atleast_1d(np.array(self.z, dtype=float, copy=True))
        if z_arr.ndim != 1 or not np.all(np.isfinite(z_arr)) or np.any(z_arr < 0.0):
            raise ValueError(f"Dataset '{self.name}': z must be finite and non-negative.")

        obs_list = [parse_observable(o) for o in self.observables]
        axes_list = [np.array(ax, dtype=float, copy=True) for ax in self.axes]
        ndim = len(axes_list)
        if ndim not in (1, 2, 3):
            raise ValueError(f"TabulatedGridDataset supports 1D, 2D, or 3D grids, got {ndim}D.")
        if len(obs_list) != ndim:
            raise ValueError(
                f"Dataset '{self.name}': observables length ({len(obs_list)}) != ndim ({ndim})."
            )
        for i, ax in enumerate(axes_list):
            if ax.ndim != 1 or ax.shape[0] < 2:
                raise ValueError(f"Axis {i} in '{self.name}' must be 1D with at least 2 points.")
            if not np.all(np.isfinite(ax)) or not np.all(np.diff(ax) > 0.0):
                raise ValueError(f"Axis {i} in '{self.name}' must be finite and strictly increasing.")

        grid = np.array(self.chi2_grid, dtype=float, copy=True)
        expected_shape = tuple(ax.shape[0] for ax in axes_list)
        if grid.shape != expected_shape:
            raise ValueError(
                f"chi2_grid for '{self.name}' has shape {grid.shape}, expected {expected_shape}."
            )
        if not np.all(np.isfinite(grid)):
            raise ValueError(f"chi2_grid for '{self.name}' contains non-finite values.")
        if self.oob_penalty_scale < 0.0 or not np.isfinite(self.oob_penalty_scale):
            raise ValueError("oob_penalty_scale must be finite and non-negative.")

        self._min_grid = float(np.min(grid))
        if self._min_grid < -1.0e-12:
            self.warnings.append(
                f"Tabulated grid '{self.name}' contains negative chi2 entries "
                f"(min = {self._min_grid:.3e})."
            )

        if ndim == 1:
            k = min(3, axes_list[0].shape[0] - 1)
            self._interpolator = UnivariateSpline(axes_list[0], grid, k=k, s=0, ext=3)
        elif ndim == 2:
            kx = min(3, axes_list[0].shape[0] - 1)
            ky = min(3, axes_list[1].shape[0] - 1)
            self._interpolator = RectBivariateSpline(
                axes_list[0], axes_list[1], grid, kx=kx, ky=ky, s=0
            )
        else:
            method = "cubic" if all(ax.shape[0] >= 4 for ax in axes_list) else "linear"
            self._interpolator = RegularGridInterpolator(
                tuple(axes_list), grid, method=method, bounds_error=False, fill_value=None
            )

        self.z = z_arr
        self.observables = obs_list
        self.axes = axes_list
        self.chi2_grid = grid

    @property
    def ndim(self) -> int:
        return len(self.axes)

    @property
    def n_data(self) -> int:
        return self.ndim

    def _lookup_theory_value(
        self, theory_values: Mapping[str | Observable, float], obs: Observable
    ) -> float:
        if obs in theory_values:
            raw = theory_values[obs]
        elif obs.value in theory_values:
            raw = theory_values[obs.value]
        else:
            raw = None
            for key, val in theory_values.items():
                try:
                    if parse_observable(key) is obs:
                        raw = val
                        break
                except (TypeError, ValueError):
                    continue
            if raw is None:
                raise KeyError(
                    f"Missing theory prediction for {obs.value!r} in dataset '{self.name}'."
                )
        num = float(raw)
        if not np.isfinite(num):
            raise ValueError(f"Theory value for {obs.value!r} in '{self.name}' must be finite.")
        return num

    def eval_chi2(
        self, theory_values: Mapping[str | Observable, float]
    ) -> tuple[float, bool]:
        """Evaluate ``(chi2, out_of_bounds)`` with boundary clamping and quadratic OOB penalty."""
        clamped: list[float] = []
        oob = False
        penalty = 0.0
        for obs, ax in zip(self.observables, self.axes):
            val = self._lookup_theory_value(theory_values, obs)
            lo = float(ax[0])
            hi = float(ax[-1])
            span = hi - lo
            if val < lo:
                oob = True
                overshoot = (lo - val) / span
                penalty += self.oob_penalty_scale * overshoot * overshoot
                clamped.append(lo)
            elif val > hi:
                oob = True
                overshoot = (val - hi) / span
                penalty += self.oob_penalty_scale * overshoot * overshoot
                clamped.append(hi)
            else:
                clamped.append(val)

        if self.ndim == 1:
            base = float(self._interpolator(clamped[0]))
        elif self.ndim == 2:
            base = float(self._interpolator.ev(clamped[0], clamped[1]))
        else:
            base = float(self._interpolator(np.array([clamped], dtype=float))[0])

        if self._min_grid >= 0.0 and base < 0.0:
            base = 0.0
        return float(base + penalty), oob


Dataset = GaussianDataset | TabulatedGridDataset


class JointDataset:
    """Collection of independent datasets keyed deterministically by ``dataset_id``."""

    def __init__(self, datasets: Iterable[Dataset]) -> None:
        items = list(datasets)
        seen: set[str] = set()
        for ds in items:
            if not isinstance(ds, (GaussianDataset, TabulatedGridDataset)):
                raise TypeError(
                    f"JointDataset accepts GaussianDataset or TabulatedGridDataset, got {type(ds).__name__}."
                )
            if ds.dataset_id in seen:
                raise ValueError(f"Duplicate dataset_id {ds.dataset_id!r} in JointDataset.")
            seen.add(ds.dataset_id)
        self.datasets: list[Dataset] = items

    @property
    def dataset_ids(self) -> list[str]:
        return [ds.dataset_id for ds in self.datasets]

    @property
    def n_data(self) -> int:
        return sum(ds.n_data for ds in self.datasets)

    @property
    def warnings(self) -> list[str]:
        out: list[str] = []
        for ds in self.datasets:
            out.extend(ds.warnings)
        return out

    def eval_chi2(
        self, predictions_by_dataset: Mapping[str, Any]
    ) -> tuple[float, dict[str, float], bool]:
        """Evaluate joint chi2, returning ``(total_chi2, per_probe_chi2, any_oob)``."""
        per_probe: dict[str, float] = {}
        any_oob = False
        for ds in self.datasets:
            if ds.dataset_id not in predictions_by_dataset:
                raise KeyError(f"Missing predictions for dataset_id {ds.dataset_id!r}.")
            pred = predictions_by_dataset[ds.dataset_id]
            if isinstance(ds, TabulatedGridDataset):
                chi2_val, oob = ds.eval_chi2(pred)
                any_oob = any_oob or oob
            else:
                chi2_val = ds.eval_chi2(pred)
            per_probe[ds.dataset_id] = float(chi2_val)
        return float(sum(per_probe.values())), per_probe, any_oob
