"""Exact Cholesky Gaussian & tabulated-grid likelihood engine with analytical nuisance profiling."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular

from ihd_cosmo.constants import BRANCH_PRESETS, C_LIGHT_KMS
from ihd_cosmo.datasets.schema import (
    Dataset,
    GaussianDataset,
    JointDataset,
    Observable,
    TabulatedGridDataset,
)
from ihd_cosmo.physics.background import IHDModel
from ihd_cosmo.physics.camb_backend import CambBackgroundResult, camb_background
from ihd_cosmo.physics.observables import (
    BackgroundModel,
    D_H,
    D_L,
    D_M,
    D_V,
    S8,
    cmb_distance_priors_analytic,
    distance_modulus,
    f_sigma8,
    sound_horizon_eh98,
)

_SUPPORTED_BACKENDS: tuple[str, ...] = ("pure-python", "camb-background")
_OMEGA_B_FIDUCIAL: float = 0.02249103782602182
_OMEGA_NU_MINIMAL: float = 0.06 / 93.14
_Z_STAR_DEFAULT: float = 1089.9

_BAO_OBSERVABLES: frozenset[Observable] = frozenset(
    {Observable.DM_OVER_RD, Observable.DH_OVER_RD, Observable.DV_OVER_RD}
)
_GROWTH_OBSERVABLES: frozenset[Observable] = frozenset(
    {Observable.FSIGMA8, Observable.S8}
)
_CMB_PRIOR_OBSERVABLES: frozenset[Observable] = frozenset(
    {
        Observable.THETA_STAR,
        Observable.R_CMB,
        Observable.LA_CMB,
        Observable.OMEGA_B,
        Observable.OMEGA_BC,
    }
)
_IHD_ONLY_OBSERVABLES: frozenset[Observable] = frozenset(
    {Observable.OMEGA_I, Observable.DELTA, Observable.FLOOR_RATIO}
)


@dataclass
class LikelihoodEvaluation:
    """Structured output of evaluating a cosmological model against a dataset."""

    chi2: float
    n_points: int
    residuals: np.ndarray | None
    marginal_pulls: np.ndarray | None
    whitened_pulls: np.ndarray | None
    profiled_nuisances: dict[str, float] = field(default_factory=dict)
    per_probe_chi2: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class _EvalContext:
    """Shared evaluation state across single and joint datasets."""

    model: BackgroundModel
    backend: str
    r_d_arg: float | None
    sigma8_0_arg: float | None
    omega_b_arg: float | None
    camb_res: CambBackgroundResult | None = None
    camb_zstar: float | None = None
    resolved_omega_b: float | None = None
    warnings: list[str] = field(default_factory=list)

    def add_warning(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)

    def get_omega_b(self) -> float:
        if self.resolved_omega_b is not None:
            return self.resolved_omega_b
        h = self.model.H0 / 100.0
        omh2 = self.model.omega_m0 * h * h
        if self.omega_b_arg is not None:
            wb = self.omega_b_arg
        else:
            wb = _OMEGA_B_FIDUCIAL
            self.add_warning(
                f"omega_b was not provided; using fiducial omega_b = {_OMEGA_B_FIDUCIAL:.8g}."
            )
        if wb >= omh2:
            raise ValueError(
                f"omega_b ({wb}) must be smaller than Omega_m0 * h^2 ({omh2})."
            )
        self.resolved_omega_b = wb
        return wb

    def get_camb(self) -> CambBackgroundResult:
        if self.camb_res is not None:
            return self.camb_res
        wb = self.get_omega_b()
        h = self.model.H0 / 100.0
        omega_c = self.model.omega_m0 * h * h - wb - _OMEGA_NU_MINIMAL
        if omega_c <= 0.0:
            raise ValueError(
                f"Implied cold dark matter density omega_c={omega_c:.6g} must be positive "
                f"(Omega_m0*h^2={self.model.omega_m0 * h * h:.6g}, omega_b={wb:.6g})."
            )
        res = camb_background(self.model, omega_b=wb, omega_c=omega_c)
        derived = res._results.get_derived_params()
        self.camb_res = res
        self.camb_zstar = float(derived.get("zstar", _Z_STAR_DEFAULT))
        return res

    def get_r_d(self) -> float:
        if self.r_d_arg is not None:
            return self.r_d_arg
        if self.backend == "camb-background":
            return self.get_camb().r_drag
        if self.omega_b_arg is not None:
            return sound_horizon_eh98(
                self.omega_b_arg, self.model.omega_m0, self.model.H0 / 100.0
            )
        preset_rd = BRANCH_PRESETS[self.model.branch].r_d
        if preset_rd is not None:
            return float(preset_rd)
        raise ValueError(
            "r_d (or omega_b, or profile_nuisance=True for Gaussian BAO datasets) "
            "is required to evaluate BAO observables when the branch has no fixed r_d."
        )

    def get_sigma8_0(self) -> float:
        if self.sigma8_0_arg is not None:
            return self.sigma8_0_arg
        preset_s8 = BRANCH_PRESETS[self.model.branch].sigma_8
        if preset_s8 is not None:
            return float(preset_s8)
        raise ValueError(
            "sigma8_0 is required to evaluate FSIGMA8/S8 without nuisance profiling "
            "when the branch has no fixed sigma_8."
        )


def _validate_positive_optional(val: float | None, name: str) -> float | None:
    if val is None:
        return None
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {val!r}.")
    return fval


def _extract_z_hel(dataset: GaussianDataset) -> np.ndarray | None:
    if "z_hel" not in dataset.metadata:
        return None
    raw = np.asarray(dataset.metadata["z_hel"], dtype=float)
    if raw.ndim == 0:
        arr = np.full(dataset.n_data, float(raw), dtype=float)
    else:
        arr = raw
    if arr.shape != dataset.z.shape:
        raise ValueError(
            f"Dataset '{dataset.name}' metadata['z_hel'] has shape {arr.shape}, "
            f"expected {dataset.z.shape}."
        )
    if not np.all(np.isfinite(arr)) or np.any(arr <= -1.0):
        raise ValueError(
            f"Dataset '{dataset.name}' metadata['z_hel'] must be finite and > -1."
        )
    return arr


def _eval_dm(ctx: _EvalContext, z: np.ndarray) -> np.ndarray:
    if ctx.backend == "camb-background":
        return np.asarray(ctx.get_camb().D_M(z), dtype=float)
    return np.asarray(D_M(ctx.model, z), dtype=float)


def _eval_dh(ctx: _EvalContext, z: np.ndarray) -> np.ndarray:
    if ctx.backend == "camb-background":
        return np.asarray(ctx.get_camb().D_H(z), dtype=float)
    return np.asarray(D_H(ctx.model, z), dtype=float)


def _eval_hz(ctx: _EvalContext, z: np.ndarray) -> np.ndarray:
    if ctx.backend == "camb-background":
        return np.asarray(ctx.get_camb().H(z), dtype=float)
    return np.asarray(ctx.model.H(z), dtype=float)


def _eval_dv(ctx: _EvalContext, z: np.ndarray) -> np.ndarray:
    if ctx.backend == "camb-background":
        dm = _eval_dm(ctx, z)
        dh = _eval_dh(ctx, z)
        return np.cbrt(z * dm * dm * dh)
    return np.asarray(D_V(ctx.model, z), dtype=float)


def _eval_dl(
    ctx: _EvalContext, z_cmb: np.ndarray, z_hel: np.ndarray | None
) -> np.ndarray:
    if ctx.backend == "camb-background":
        z_h = z_cmb if z_hel is None else z_hel
        return (1.0 + z_h) * _eval_dm(ctx, z_cmb)
    return np.asarray(D_L(ctx.model, z_cmb, z_hel=z_hel), dtype=float)


def _eval_mu(
    ctx: _EvalContext, z_cmb: np.ndarray, z_hel: np.ndarray | None
) -> np.ndarray:
    if ctx.backend == "camb-background":
        if np.any(z_cmb <= 0.0):
            raise ValueError("z_cmb must be strictly positive for distance modulus mu.")
        dl = _eval_dl(ctx, z_cmb, z_hel)
        return 5.0 * np.log10(dl) + 25.0
    return np.asarray(distance_modulus(ctx.model, z_cmb, z_hel=z_hel), dtype=float)


def _predict_observable_vector(
    ctx: _EvalContext,
    z_arr: np.ndarray,
    observables: list[Observable],
    z_hel: np.ndarray | None = None,
    *,
    bao_unit_scale: bool = False,
    growth_unit_scale: bool = False,
) -> np.ndarray:
    """Predict all 16 Observable types cleanly for a vector of redshifts and observables."""
    n = len(observables)
    out = np.empty(n, dtype=float)
    obs_set = set(observables)

    if (obs_set & _IHD_ONLY_OBSERVABLES) and not isinstance(ctx.model, IHDModel):
        bad = next(o for o in observables if o in _IHD_ONLY_OBSERVABLES)
        raise TypeError(
            f"Observable {bad.value!r} requires an IHDModel, got {type(ctx.model).__name__}."
        )

    indices_by_obs: dict[Observable, list[int]] = {}
    for idx, obs in enumerate(observables):
        indices_by_obs.setdefault(obs, []).append(idx)

    # BAO distances
    if obs_set & _BAO_OBSERVABLES:
        bao_scale = (ctx.model.H0 / C_LIGHT_KMS) if bao_unit_scale else (1.0 / ctx.get_r_d())
        if Observable.DM_OVER_RD in indices_by_obs:
            idxs = indices_by_obs[Observable.DM_OVER_RD]
            out[idxs] = _eval_dm(ctx, z_arr[idxs]) * bao_scale
        if Observable.DH_OVER_RD in indices_by_obs:
            idxs = indices_by_obs[Observable.DH_OVER_RD]
            out[idxs] = _eval_dh(ctx, z_arr[idxs]) * bao_scale
        if Observable.DV_OVER_RD in indices_by_obs:
            idxs = indices_by_obs[Observable.DV_OVER_RD]
            out[idxs] = _eval_dv(ctx, z_arr[idxs]) * bao_scale

    # Direct expansion rate and SNe / luminosity distances
    if Observable.H_Z in indices_by_obs:
        idxs = indices_by_obs[Observable.H_Z]
        out[idxs] = _eval_hz(ctx, z_arr[idxs])

    if Observable.MU in indices_by_obs:
        idxs = indices_by_obs[Observable.MU]
        zh = None if z_hel is None else z_hel[idxs]
        out[idxs] = _eval_mu(ctx, z_arr[idxs], zh)

    if Observable.D_L in indices_by_obs:
        idxs = indices_by_obs[Observable.D_L]
        zh = None if z_hel is None else z_hel[idxs]
        out[idxs] = _eval_dl(ctx, z_arr[idxs], zh)

    # Linear growth observables
    if obs_set & _GROWTH_OBSERVABLES:
        s8_val = 1.0 if growth_unit_scale else ctx.get_sigma8_0()
        if Observable.FSIGMA8 in indices_by_obs:
            idxs = indices_by_obs[Observable.FSIGMA8]
            out[idxs] = np.asarray(
                f_sigma8(ctx.model, z_arr[idxs], sigma8_0=s8_val), dtype=float
            )
        if Observable.S8 in indices_by_obs:
            idxs = indices_by_obs[Observable.S8]
            out[idxs] = float(S8(ctx.model, sigma8_0=s8_val))

    # IHD-native background diagnostics
    if obs_set & _IHD_ONLY_OBSERVABLES:
        assert isinstance(ctx.model, IHDModel)
        if Observable.OMEGA_I in indices_by_obs:
            idxs = indices_by_obs[Observable.OMEGA_I]
            out[idxs] = np.asarray(ctx.model.Omega_I(z_arr[idxs]), dtype=float)
        if Observable.DELTA in indices_by_obs:
            idxs = indices_by_obs[Observable.DELTA]
            out[idxs] = np.asarray(ctx.model.Delta(z_arr[idxs]), dtype=float)
        if Observable.FLOOR_RATIO in indices_by_obs:
            idxs = indices_by_obs[Observable.FLOOR_RATIO]
            out[idxs] = np.asarray(ctx.model.F_I(z_arr[idxs]), dtype=float)

    # CMB distance priors and baryon / matter physical densities
    if obs_set & _CMB_PRIOR_OBSERVABLES:
        _fill_cmb_observables(ctx, z_arr, indices_by_obs, out)

    return out


def _fill_cmb_observables(
    ctx: _EvalContext,
    z_arr: np.ndarray,
    indices_by_obs: dict[Observable, list[int]],
    out: np.ndarray,
) -> None:
    if ctx.backend == "camb-background":
        camb_res = ctx.get_camb()
        if Observable.THETA_STAR in indices_by_obs:
            out[indices_by_obs[Observable.THETA_STAR]] = camb_res.theta_star
        if Observable.LA_CMB in indices_by_obs:
            out[indices_by_obs[Observable.LA_CMB]] = math.pi / camb_res.theta_star
        if Observable.R_CMB in indices_by_obs:
            idxs = indices_by_obs[Observable.R_CMB]
            z_star = ctx.camb_zstar if ctx.camb_zstar is not None else _Z_STAR_DEFAULT
            dm_star = float(camb_res.D_M(z_star))
            out[idxs] = math.sqrt(ctx.model.omega_m0) * (ctx.model.H0 / C_LIGHT_KMS) * dm_star
        if Observable.OMEGA_B in indices_by_obs:
            out[indices_by_obs[Observable.OMEGA_B]] = camb_res.omega_b
        if Observable.OMEGA_BC in indices_by_obs:
            out[indices_by_obs[Observable.OMEGA_BC]] = camb_res.omega_b + camb_res.omega_c
        return

    # pure-python path
    if Observable.OMEGA_B in indices_by_obs:
        out[indices_by_obs[Observable.OMEGA_B]] = ctx.get_omega_b()

    if Observable.OMEGA_BC in indices_by_obs:
        h = ctx.model.H0 / 100.0
        omega_bc = ctx.model.omega_m0 * h * h - _OMEGA_NU_MINIMAL
        out[indices_by_obs[Observable.OMEGA_BC]] = max(omega_bc, 0.0)

    analytic_needed = (
        Observable.THETA_STAR in indices_by_obs
        or Observable.R_CMB in indices_by_obs
        or Observable.LA_CMB in indices_by_obs
    )
    if analytic_needed:
        wb = ctx.get_omega_b()
        priors_cache: dict[float, dict[str, float]] = {}

        def get_priors(z_val: float) -> dict[str, float]:
            z_star = float(z_val) if z_val > 0.0 else _Z_STAR_DEFAULT
            if z_star not in priors_cache:
                priors_cache[z_star] = cmb_distance_priors_analytic(
                    ctx.model, omega_b=wb, z_star=z_star
                )
            return priors_cache[z_star]

        for obs in (Observable.THETA_STAR, Observable.R_CMB, Observable.LA_CMB):
            if obs not in indices_by_obs:
                continue
            for idx in indices_by_obs[obs]:
                priors = get_priors(float(z_arr[idx]))
                if obs is Observable.R_CMB:
                    out[idx] = priors["R"]
                elif obs is Observable.LA_CMB:
                    out[idx] = priors["l_A"]
                else:
                    out[idx] = math.pi / priors["l_A"]


def _evaluate_gaussian(
    ctx: _EvalContext,
    ds: GaussianDataset,
    *,
    profile_nuisance: bool,
) -> LikelihoodEvaluation:
    z_hel = _extract_z_hel(ds)
    obs_set = set(ds.observables)

    profile_bao = profile_nuisance and (ctx.r_d_arg is None) and bool(obs_set & _BAO_OBSERVABLES)
    profile_sn = profile_nuisance and (Observable.MU in obs_set)
    profile_growth = (
        profile_nuisance and (ctx.sigma8_0_arg is None) and bool(obs_set & _GROWTH_OBSERVABLES)
    )

    # Base prediction: 0 on linear-scaled profiled components, exact model prediction elsewhere.
    mu_base = np.zeros(ds.n_data, dtype=float)
    fixed_indices = [
        i
        for i, obs in enumerate(ds.observables)
        if not (
            (profile_bao and obs in _BAO_OBSERVABLES)
            or (profile_growth and obs in _GROWTH_OBSERVABLES)
        )
    ]
    if fixed_indices:
        z_sub = ds.z[fixed_indices]
        obs_sub = [ds.observables[i] for i in fixed_indices]
        zh_sub = None if z_hel is None else z_hel[fixed_indices]
        mu_base[fixed_indices] = _predict_observable_vector(
            ctx, z_sub, obs_sub, zh_sub, bao_unit_scale=False, growth_unit_scale=False
        )

    profiled_nuisances: dict[str, float] = {}
    local_warnings = list(ds.warnings)
    r_0 = ds.values - mu_base

    columns: list[tuple[str, np.ndarray]] = []
    if profile_bao:
        bao_idxs = [i for i, obs in enumerate(ds.observables) if obs in _BAO_OBSERVABLES]
        col = np.zeros(ds.n_data, dtype=float)
        col[bao_idxs] = _predict_observable_vector(
            ctx,
            ds.z[bao_idxs],
            [ds.observables[i] for i in bao_idxs],
            bao_unit_scale=True,
        )
        columns.append(("A_bao", col))

    if profile_sn:
        sn_idxs = [i for i, obs in enumerate(ds.observables) if obs is Observable.MU]
        col = np.zeros(ds.n_data, dtype=float)
        col[sn_idxs] = 1.0
        columns.append(("delta_M", col))

    if profile_growth:
        gr_idxs = [i for i, obs in enumerate(ds.observables) if obs in _GROWTH_OBSERVABLES]
        col = np.zeros(ds.n_data, dtype=float)
        col[gr_idxs] = _predict_observable_vector(
            ctx,
            ds.z[gr_idxs],
            [ds.observables[i] for i in gr_idxs],
            growth_unit_scale=True,
        )
        columns.append(("sigma8_0", col))

    if not columns:
        residuals = r_0
    elif len(columns) == 1:
        key, col = columns[0]
        t_w = solve_triangular(ds.cholesky_L, col, lower=True, check_finite=False)
        r_w = solve_triangular(ds.cholesky_L, r_0, lower=True, check_finite=False)
        denom = float(np.dot(t_w, t_w))
        if denom <= 0.0:
            raise ValueError(
                f"Degenerate nuisance template for {key!r} in dataset '{ds.name}'."
            )
        beta = float(np.dot(t_w, r_w) / denom)
        profiled_nuisances[key] = beta
        residuals = r_0 - beta * col
    else:
        design = np.column_stack([col for _, col in columns])
        design_w = solve_triangular(ds.cholesky_L, design, lower=True, check_finite=False)
        r_w = solve_triangular(ds.cholesky_L, r_0, lower=True, check_finite=False)
        betas, _, rank, _ = np.linalg.lstsq(design_w, r_w, rcond=None)
        if rank < len(columns):
            raise ValueError(
                f"Rank-deficient nuisance design matrix in dataset '{ds.name}'."
            )
        for (key, _), beta_val in zip(columns, betas):
            profiled_nuisances[key] = float(beta_val)
        residuals = r_0 - design @ betas

    if "A_bao" in profiled_nuisances:
        a_bao = profiled_nuisances["A_bao"]
        if a_bao > 0.0:
            profiled_nuisances["r_d_profiled"] = float(C_LIGHT_KMS / (ctx.model.H0 * a_bao))
            profiled_nuisances["h_rd"] = float(C_LIGHT_KMS / (100.0 * a_bao))
        else:
            local_warnings.append(
                f"Profiled BAO scale A_bao={a_bao:.6g} in '{ds.name}' is non-positive; "
                "derived r_d_profiled and h_rd omitted."
            )

    whitened = solve_triangular(ds.cholesky_L, residuals, lower=True, check_finite=False)
    chi2 = float(np.dot(whitened, whitened))
    marginal = residuals / np.sqrt(np.diag(ds.cov))
    for w in ctx.warnings:
        if w not in local_warnings:
            local_warnings.append(w)

    return LikelihoodEvaluation(
        chi2=chi2,
        n_points=ds.n_data,
        residuals=residuals,
        marginal_pulls=marginal,
        whitened_pulls=whitened,
        profiled_nuisances=profiled_nuisances,
        per_probe_chi2={ds.dataset_id: chi2},
        warnings=local_warnings,
    )


def _evaluate_tabulated_grid(
    ctx: _EvalContext,
    ds: TabulatedGridDataset,
) -> LikelihoodEvaluation:
    if ds.z.shape[0] == 1:
        z_vec = np.full(ds.ndim, float(ds.z[0]), dtype=float)
    elif ds.z.shape[0] == ds.ndim:
        z_vec = ds.z
    else:
        raise ValueError(
            f"TabulatedGridDataset '{ds.name}' has z length {ds.z.shape[0]} "
            f"incompatible with ndim={ds.ndim}."
        )

    pred_vec = _predict_observable_vector(ctx, z_vec, ds.observables)
    theory_map = {obs: float(val) for obs, val in zip(ds.observables, pred_vec)}
    chi2, oob = ds.eval_chi2(theory_map)

    local_warnings = list(ds.warnings)
    if oob:
        local_warnings.append(
            f"Out-of-bounds theory prediction for tabulated grid '{ds.name}'; "
            "clamped to grid boundary with quadratic penalty."
        )
    for w in ctx.warnings:
        if w not in local_warnings:
            local_warnings.append(w)

    return LikelihoodEvaluation(
        chi2=float(chi2),
        n_points=ds.n_data,
        residuals=None,
        marginal_pulls=None,
        whitened_pulls=None,
        profiled_nuisances={},
        per_probe_chi2={ds.dataset_id: float(chi2)},
        warnings=local_warnings,
    )


def _evaluate_joint(
    ctx: _EvalContext,
    joint: JointDataset,
    *,
    profile_nuisance: bool,
) -> LikelihoodEvaluation:
    if not joint.datasets:
        return LikelihoodEvaluation(
            chi2=0.0,
            n_points=0,
            residuals=None,
            marginal_pulls=None,
            whitened_pulls=None,
            profiled_nuisances={},
            per_probe_chi2={},
            warnings=list(ctx.warnings),
        )

    sub_evals: list[tuple[Dataset, LikelihoodEvaluation]] = []
    for sub in joint.datasets:
        if isinstance(sub, GaussianDataset):
            sub_ev = _evaluate_gaussian(ctx, sub, profile_nuisance=profile_nuisance)
        else:
            sub_ev = _evaluate_tabulated_grid(ctx, sub)
        sub_evals.append((sub, sub_ev))

    total_chi2 = float(sum(ev.chi2 for _, ev in sub_evals))
    total_points = int(sum(ev.n_points for _, ev in sub_evals))
    per_probe = {sub.dataset_id: float(ev.chi2) for sub, ev in sub_evals}

    all_gaussian = all(ev.whitened_pulls is not None for _, ev in sub_evals)
    if all_gaussian:
        residuals = np.concatenate([ev.residuals for _, ev in sub_evals if ev.residuals is not None])
        marginal = np.concatenate(
            [ev.marginal_pulls for _, ev in sub_evals if ev.marginal_pulls is not None]
        )
        whitened = np.concatenate(
            [ev.whitened_pulls for _, ev in sub_evals if ev.whitened_pulls is not None]
        )
    else:
        residuals = None
        marginal = None
        whitened = None

    combined_warnings: list[str] = []
    for _, ev in sub_evals:
        for w in ev.warnings:
            if w not in combined_warnings:
                combined_warnings.append(w)

    profiled_nuisances: dict[str, float] = {}
    for sub, ev in sub_evals:
        for key, val in ev.profiled_nuisances.items():
            if key not in profiled_nuisances:
                profiled_nuisances[key] = val
            else:
                profiled_nuisances[f"{sub.dataset_id}.{key}"] = val
                msg = (
                    f"Nuisance parameter {key!r} was profiled independently in multiple "
                    f"sub-datasets; see '{sub.dataset_id}.{key}'."
                )
                if msg not in combined_warnings:
                    combined_warnings.append(msg)

    return LikelihoodEvaluation(
        chi2=total_chi2,
        n_points=total_points,
        residuals=residuals,
        marginal_pulls=marginal,
        whitened_pulls=whitened,
        profiled_nuisances=profiled_nuisances,
        per_probe_chi2=per_probe,
        warnings=combined_warnings,
    )


def evaluate_likelihood(
    model: BackgroundModel,
    dataset: GaussianDataset | TabulatedGridDataset | JointDataset,
    *,
    profile_nuisance: bool = True,
    r_d: float | None = None,
    sigma8_0: float | None = None,
    omega_b: float | None = None,
    backend: str = "pure-python",
) -> LikelihoodEvaluation:
    """Evaluate exact covariance or tabulated-grid chi2 with optional closed-form nuisance profiling."""
    if backend not in _SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; expected one of {_SUPPORTED_BACKENDS}."
        )
    if not isinstance(dataset, (GaussianDataset, TabulatedGridDataset, JointDataset)):
        raise TypeError(
            "dataset must be GaussianDataset, TabulatedGridDataset, or JointDataset, "
            f"got {type(dataset).__name__}."
        )

    rd_val = _validate_positive_optional(r_d, "r_d")
    s8_val = _validate_positive_optional(sigma8_0, "sigma8_0")
    wb_val = _validate_positive_optional(omega_b, "omega_b")

    ctx = _EvalContext(
        model=model,
        backend=backend,
        r_d_arg=rd_val,
        sigma8_0_arg=s8_val,
        omega_b_arg=wb_val,
    )

    if isinstance(dataset, GaussianDataset):
        return _evaluate_gaussian(ctx, dataset, profile_nuisance=profile_nuisance)
    if isinstance(dataset, TabulatedGridDataset):
        return _evaluate_tabulated_grid(ctx, dataset)
    return _evaluate_joint(ctx, dataset, profile_nuisance=profile_nuisance)
