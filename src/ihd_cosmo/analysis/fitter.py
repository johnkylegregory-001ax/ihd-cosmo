"""Five-branch N-D profile fitter, scale-anchor guard, and 2D confidence contours."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2 as chi2_dist

from ihd_cosmo.analysis.likelihood import LikelihoodEvaluation, evaluate_likelihood
from ihd_cosmo.constants import (
    AUDIT_STAMP_LEGACY,
    BRANCH_PRESETS,
    IHD_OPEN_GATES,
    L_HBAR,
    L_OLD,
    OMEGA_R_DEFAULT,
    RHO_CRIT_100_SI,
    U_GAMMA_SI,
    Branch,
)
from ihd_cosmo.datasets.loaders import load_builtin
from ihd_cosmo.datasets.schema import (
    GaussianDataset,
    JointDataset,
    Observable,
    TabulatedGridDataset,
)
from ihd_cosmo.physics.background import (
    IHDModel,
    W0WAModel,
    alpha_from_omega_m,
    build_model,
)
from ihd_cosmo.physics.observables import BackgroundModel, sound_horizon_eh98

# Standard BBN prior on physical baryon density Omega_b * h^2 (matching task ruling)
BBN_OMEGA_B_MEAN: float = 0.02233
BBN_OMEGA_B_SIGMA: float = 0.00036

_OMEGA_NU_MINIMAL: float = 0.06 / 93.14
_VALID_ANCHORS: tuple[str, ...] = ("none", "bbn", "cmb", "cc")
_VALID_BACKENDS: tuple[str, ...] = ("pure-python", "camb-background")
_FIXED_BRANCHES: frozenset[Branch] = frozenset(
    {Branch.FROZEN, Branch.THEORY_PLANCK, Branch.THEORY_REGISTERED}
)
_BAO_OBSERVABLES: frozenset[Observable] = frozenset(
    {Observable.DM_OVER_RD, Observable.DH_OVER_RD, Observable.DV_OVER_RD}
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
_SCALE_ANCHOR_OBSERVABLES: frozenset[Observable] = frozenset(
    {Observable.H_Z} | _CMB_PRIOR_OBSERVABLES
)
_NUISANCE_CORE_KEYS: frozenset[str] = frozenset({"A_bao", "delta_M", "sigma8_0"})


class ScaleAnchorError(ValueError):
    """Raised when requesting c (or unanchored scale contours) without a scale anchor."""


DatasetLike = GaussianDataset | TabulatedGridDataset | JointDataset


def _validate_positive_optional(val: float | None, name: str) -> float | None:
    if val is None:
        return None
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {val!r}.")
    return fval


def _iter_subdatasets(dataset: DatasetLike) -> list[GaussianDataset | TabulatedGridDataset]:
    if isinstance(dataset, JointDataset):
        return list(dataset.datasets)
    return [dataset]


def _dataset_observables(dataset: DatasetLike) -> set[Observable]:
    obs: set[Observable] = set()
    for sub in _iter_subdatasets(dataset):
        obs.update(sub.observables)
    return obs


def _dataset_sha256(dataset: DatasetLike) -> str | dict[str, str | None] | None:
    if isinstance(dataset, JointDataset):
        return {sub.dataset_id: sub.sha256 for sub in dataset.datasets}
    return dataset.sha256


def _has_scale_anchor(spec: MatchSpec, dataset: DatasetLike) -> bool:
    if spec.anchor in {"bbn", "cmb"}:
        return True
    if spec.anchor == "cc":
        return Observable.H_Z in _dataset_observables(dataset)
    if spec.fixed_H0 is not None or spec.fixed_r_d is not None:
        return True
    return bool(_dataset_observables(dataset) & _SCALE_ANCHOR_OBSERVABLES)


def _require_scale_anchor(spec: MatchSpec, dataset: DatasetLike, requested: str) -> None:
    if spec.anchor == "cc" and Observable.H_Z not in _dataset_observables(dataset):
        raise ScaleAnchorError(
            f"anchor='cc' on dataset '{spec.dataset_name}' requires cosmic chronometer "
            "H_Z observations in the dataset, which are absent. Cannot constrain or "
            f"contour '{requested}'. Use a dataset containing H_Z or switch to a valid "
            "scale anchor: anchor='bbn' (omega_b = 0.02233 ± 0.00036), anchor='cmb', "
            "or fixed_r_d / fixed_H0."
        )
    if not _has_scale_anchor(spec, dataset):
        raise ScaleAnchorError(
            f"Cannot constrain or contour '{requested}' on dataset "
            f"'{spec.dataset_name}' with anchor='{spec.anchor}': unanchored BAO/SNe leave "
            "H0 degenerate with r_d or M_B, so the floor scale c = eps_I / (L^2 u_gamma) "
            "cannot be determined. Provide a valid scale anchor: anchor='bbn' "
            "(omega_b = 0.02233 ± 0.00036), anchor='cmb', cosmic chronometers (H_Z), "
            "or fixed_r_d / fixed_H0."
        )


def augment_dataset_for_spec(spec: MatchSpec, dataset: DatasetLike) -> tuple[DatasetLike, list[str]]:
    """Augment *dataset* with anchor-implied priors (e.g. Planck 2018 CMB for ``anchor='cmb'``)."""
    notes: list[str] = []
    if spec.anchor == "cc" and Observable.H_Z not in _dataset_observables(dataset):
        raise ScaleAnchorError(
            f"anchor='cc' on dataset '{spec.dataset_name}' requires cosmic chronometer "
            "H_Z observations in the dataset, which are absent. Provide a dataset with "
            "H_Z observations or use anchor='bbn', anchor='cmb', or fixed_r_d / fixed_H0."
        )
    if spec.anchor == "cmb" and not (_dataset_observables(dataset) & _CMB_PRIOR_OBSERVABLES):
        cmb_ds = load_builtin("cmb_planck_2018")
        assert isinstance(cmb_ds, GaussianDataset)
        if isinstance(dataset, JointDataset):
            if cmb_ds.dataset_id in dataset.dataset_ids:
                return dataset, notes
            aug = JointDataset([*dataset.datasets, cmb_ds])
        else:
            if dataset.dataset_id == cmb_ds.dataset_id:
                return dataset, notes
            aug = JointDataset([dataset, cmb_ds])
        notes.append("Added bundled Planck 2018 compressed CMB prior for anchor='cmb'.")
        return aug, notes
    return dataset, notes


def _count_profiled_nuisances(profiled: dict[str, float]) -> int:
    count = 0
    for key in profiled:
        base = key.split(".")[-1]
        if base in _NUISANCE_CORE_KEYS:
            count += 1
    return count


def _h_from_omega_m_c(omega_m0: float, c_val: float, L: float, omega_r0: float) -> float:
    alpha_I = alpha_from_omega_m(omega_m0, L=L, omega_r0=omega_r0)
    return math.sqrt(float(c_val) * (float(L) ** 2 * U_GAMMA_SI) / (alpha_I * RHO_CRIT_100_SI))


def _closure_h0_bounds(
    omega_r0: float,
    legacy_audit: bool,
    omega_b_guard: float | None,
) -> tuple[float, float]:
    """Compute safe H0 bounds inside [55, 85] for theory-closure with valid Omega_m0."""
    hi = 85.0

    def valid(h0: float) -> bool:
        try:
            m = build_model(
                Branch.THEORY_CLOSURE,
                H0=h0,
                omega_r0=omega_r0,
                legacy_audit=legacy_audit,
            )
        except ValueError:
            return False
        if m.omega_m0 < 0.05 or m.omega_m0 > 0.85:
            return False
        if omega_b_guard is not None:
            h = h0 / 100.0
            if m.omega_m0 * h * h <= omega_b_guard + _OMEGA_NU_MINIMAL + 1.0e-4:
                return False
        return True

    lo_probe = 55.0
    if valid(lo_probe):
        return lo_probe, hi
    a, b = 55.0, 75.0
    if not valid(b):
        return 60.0, hi
    for _ in range(40):
        mid = 0.5 * (a + b)
        if valid(mid):
            b = mid
        else:
            a = mid
    return b + 1.0e-4, hi


def _eval_model_with_spec(
    model: BackgroundModel,
    dataset: DatasetLike,
    spec: MatchSpec,
    *,
    omega_b: float | None = None,
    compute_rd_from_wb: bool = False,
) -> LikelihoodEvaluation:
    """Evaluate likelihood cleanly across pure-python and camb-background anchors."""
    obs = _dataset_observables(dataset)
    has_bao = bool(obs & _BAO_OBSERVABLES)
    has_non_bao_nuis = bool(obs & {Observable.MU, Observable.FSIGMA8, Observable.S8})

    rd_arg = spec.fixed_r_d
    s8_arg = spec.fixed_sigma8_0
    wb_arg = omega_b if omega_b is not None else spec.fixed_omega_b
    profile_flag = spec.profile_nuisance

    if rd_arg is None and compute_rd_from_wb and has_bao and wb_arg is not None:
        if spec.backend == "pure-python":
            rd_arg = sound_horizon_eh98(wb_arg, model.omega_m0, model.H0 / 100.0)
        else:
            if has_non_bao_nuis and profile_flag:
                from ihd_cosmo.physics.camb_backend import camb_background

                h = model.H0 / 100.0
                omega_c = model.omega_m0 * h * h - wb_arg - _OMEGA_NU_MINIMAL
                rd_arg = camb_background(model, omega_b=wb_arg, omega_c=omega_c).r_drag
            else:
                profile_flag = False

    return evaluate_likelihood(
        model,
        dataset,
        profile_nuisance=profile_flag,
        r_d=rd_arg,
        sigma8_0=s8_arg,
        omega_b=wb_arg,
        backend=spec.backend,
    )


def _extract_nuisance_mode(spec: MatchSpec, ev: LikelihoodEvaluation, compute_rd_from_wb: bool) -> str:
    if spec.fixed_r_d is not None:
        return "fixed_r_d"
    if compute_rd_from_wb:
        return f"anchored_{spec.anchor}" if spec.anchor != "none" else "anchored_omega_b"
    if ev.profiled_nuisances:
        keys = sorted({k.split(".")[-1] for k in ev.profiled_nuisances if k.split(".")[-1] in _NUISANCE_CORE_KEYS})
        if keys:
            return "profiled:" + ",".join(keys)
    return "fixed" if not spec.profile_nuisance else "none"


def _make_params_dict(
    model: BackgroundModel,
    *,
    anchored: bool,
    branch: Branch,
    omega_b: float | None = None,
    omega_c: float | None = None,
    r_d: float | None = None,
) -> dict[str, float | None]:
    params: dict[str, float | None] = {
        "omega_m0": float(model.omega_m0),
        "H0": float(model.H0),
    }
    if isinstance(model, IHDModel):
        params["alpha_I"] = float(model.alpha_I)
        if branch in _FIXED_BRANCHES or branch is Branch.THEORY_CLOSURE or anchored:
            params["c"] = float(model.c)
        else:
            params["c"] = None
    else:
        params["alpha_I"] = None
        params["c"] = None
        if isinstance(model, W0WAModel):
            params["w0"] = float(model.w0)
            params["wa"] = float(model.wa)

    if omega_b is not None:
        h = model.H0 / 100.0
        params["omega_b"] = float(omega_b)
        params["h"] = float(h)
        if omega_c is None:
            params["omega_c"] = float(model.omega_m0 * h * h - omega_b - _OMEGA_NU_MINIMAL)
        else:
            params["omega_c"] = float(omega_c)
    if r_d is not None:
        params["r_d"] = float(r_d)
    return params


def _build_covariance_from_hessian(
    fn: Callable[[np.ndarray], float],
    x_best: np.ndarray,
    bounds: list[tuple[float, float]],
    scales: np.ndarray,
) -> np.ndarray | None:
    """Compute approximate parameter covariance cov = (0.5 * H)^-1 via central differences."""
    n = len(x_best)
    u_best = x_best / scales
    u_lo = np.array([b[0] for b in bounds], dtype=float) / scales
    u_hi = np.array([b[1] for b in bounds], dtype=float) / scales

    def f_u(u: np.ndarray) -> float:
        return float(fn(u * scales))

    f0 = f_u(u_best)
    if not math.isfinite(f0):
        return None

    eps = np.empty(n, dtype=float)
    for i in range(n):
        room_lo = u_best[i] - u_lo[i]
        room_hi = u_hi[i] - u_best[i]
        step = min(1.0e-3 * max(1.0, abs(u_best[i])), 0.25 * room_lo, 0.25 * room_hi)
        eps[i] = max(step, 1.0e-5)

    hess = np.zeros((n, n), dtype=float)
    for i in range(n):
        ei = np.zeros(n, dtype=float)
        ei[i] = eps[i]
        if u_best[i] + eps[i] <= u_hi[i] and u_best[i] - eps[i] >= u_lo[i]:
            fp = f_u(u_best + ei)
            fm = f_u(u_best - ei)
            hess[i, i] = (fp - 2.0 * f0 + fm) / (eps[i] ** 2)
        else:
            return None

    for i in range(n):
        for j in range(i + 1, n):
            ei = np.zeros(n, dtype=float)
            ej = np.zeros(n, dtype=float)
            ei[i] = eps[i]
            ej[j] = eps[j]
            if (
                u_best[i] + eps[i] <= u_hi[i]
                and u_best[i] - eps[i] >= u_lo[i]
                and u_best[j] + eps[j] <= u_hi[j]
                and u_best[j] - eps[j] >= u_lo[j]
            ):
                fpp = f_u(u_best + ei + ej)
                fpm = f_u(u_best + ei - ej)
                fmp = f_u(u_best - ei + ej)
                fmm = f_u(u_best - ei - ej)
                hij = (fpp - fpm - fmp + fmm) / (4.0 * eps[i] * eps[j])
                hess[i, j] = hij
                hess[j, i] = hij

    if not np.all(np.isfinite(hess)):
        return None
    half_h = 0.5 * 0.5 * (hess + hess.T)
    eigvals, eigvecs = np.linalg.eigh(half_h)
    if np.all(eigvals > 1.0e-12):
        cov_u = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T
    else:
        pos = np.where(
            eigvals > 1.0e-9 * max(1.0, float(np.max(eigvals))),
            1.0 / np.maximum(eigvals, 1.0e-12),
            0.0,
        )
        cov_u = eigvecs @ np.diag(pos) @ eigvecs.T
    scale_mat = np.outer(scales, scales)
    cov_x = cov_u * scale_mat
    return 0.5 * (cov_x + cov_x.T)


def _interval_1d_root(
    fn: Callable[[float], float],
    x_best: float,
    chi2_min: float,
    lo_bound: float,
    hi_bound: float,
    delta: float,
) -> tuple[float, float]:
    target = chi2_min + delta

    def g(x: float) -> float:
        val = fn(x)
        if not math.isfinite(val):
            return 1.0e6
        return val - target

    lo_val = g(lo_bound)
    if lo_val <= 0.0 or x_best <= lo_bound + 1.0e-12:
        lo_res = lo_bound
    else:
        lo_res = float(brentq(g, lo_bound, x_best, xtol=1.0e-7, rtol=1.0e-7, maxiter=100))

    hi_val = g(hi_bound)
    if hi_val <= 0.0 or x_best >= hi_bound - 1.0e-12:
        hi_res = hi_bound
    else:
        hi_res = float(brentq(g, x_best, hi_bound, xtol=1.0e-7, rtol=1.0e-7, maxiter=100))

    return (lo_res, hi_res)


def _propagate_derived_intervals(
    param_names: list[str],
    x_best: np.ndarray,
    cov_x: np.ndarray | None,
    bounds: list[tuple[float, float]],
    derived_fn: Callable[[np.ndarray], dict[str, float | None]],
) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]]]:
    if cov_x is None:
        return {}, {}

    s1: dict[str, tuple[float, float]] = {}
    s2: dict[str, tuple[float, float]] = {}
    for idx, name in enumerate(param_names):
        var = float(cov_x[idx, idx])
        if var <= 0.0 or not math.isfinite(var):
            continue
        sig = math.sqrt(var)
        s1[name] = (float(x_best[idx] - sig), float(x_best[idx] + sig))
        s2[name] = (float(x_best[idx] - 2.0 * sig), float(x_best[idx] + 2.0 * sig))

    base_d = derived_fn(x_best)
    for dname, dval in base_d.items():
        if dval is None or dname in s1 or not math.isfinite(dval):
            continue
        grad = np.zeros(len(x_best), dtype=float)
        ok = True
        for i in range(len(x_best)):
            step = min(
                1.0e-5 * max(1.0, abs(x_best[i])),
                0.1 * (x_best[i] - bounds[i][0]),
                0.1 * (bounds[i][1] - x_best[i]),
            )
            if step <= 0.0:
                ok = False
                break
            xp = x_best.copy()
            xm = x_best.copy()
            xp[i] += step
            xm[i] -= step
            vp = derived_fn(xp).get(dname)
            vm = derived_fn(xm).get(dname)
            if vp is None or vm is None or not math.isfinite(vp) or not math.isfinite(vm):
                ok = False
                break
            grad[i] = (vp - vm) / (2.0 * step)
        if not ok:
            continue
        var_d = float(grad @ cov_x @ grad)
        if var_d > 0.0 and math.isfinite(var_d):
            sig_d = math.sqrt(var_d)
            s1[dname] = (float(dval - sig_d), float(dval + sig_d))
            s2[dname] = (float(dval - 2.0 * sig_d), float(dval + 2.0 * sig_d))
    return s1, s2


@dataclass(frozen=True)
class MatchSpec:
    """JSON-serializable fit specification driving the Python API, CLI, UI, and script export."""

    dataset_name: str
    branch: Branch = Branch.THEORY_PLANCK
    compare: tuple[Branch, ...] = ()
    anchor: str = "none"
    backend: str = "pure-python"
    profile_nuisance: bool = True
    legacy_audit: bool = False
    data_path: str | None = None
    cov_path: str | None = None
    fixed_H0: float | None = None
    fixed_r_d: float | None = None
    fixed_sigma8_0: float | None = None
    fixed_omega_b: float | None = None
    omega_r0: float = OMEGA_R_DEFAULT
    allow_blocked_audit: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "branch", Branch(self.branch))
        object.__setattr__(self, "compare", tuple(Branch(b) for b in self.compare))
        if self.anchor not in _VALID_ANCHORS:
            raise ValueError(f"Unknown anchor {self.anchor!r}; expected one of {_VALID_ANCHORS}.")
        if self.backend not in _VALID_BACKENDS:
            raise ValueError(f"Unknown backend {self.backend!r}; expected one of {_VALID_BACKENDS}.")
        object.__setattr__(self, "fixed_H0", _validate_positive_optional(self.fixed_H0, "fixed_H0"))
        object.__setattr__(self, "fixed_r_d", _validate_positive_optional(self.fixed_r_d, "fixed_r_d"))
        object.__setattr__(
            self, "fixed_sigma8_0", _validate_positive_optional(self.fixed_sigma8_0, "fixed_sigma8_0")
        )
        object.__setattr__(
            self, "fixed_omega_b", _validate_positive_optional(self.fixed_omega_b, "fixed_omega_b")
        )
        or0 = float(self.omega_r0)
        if not math.isfinite(or0) or or0 < 0.0:
            raise ValueError(f"omega_r0 must be finite and non-negative, got {self.omega_r0!r}.")
        object.__setattr__(self, "omega_r0", or0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "branch": self.branch.value,
            "compare": [b.value for b in self.compare],
            "anchor": self.anchor,
            "backend": self.backend,
            "profile_nuisance": bool(self.profile_nuisance),
            "legacy_audit": bool(self.legacy_audit),
            "data_path": self.data_path,
            "cov_path": self.cov_path,
            "fixed_H0": self.fixed_H0,
            "fixed_r_d": self.fixed_r_d,
            "fixed_sigma8_0": self.fixed_sigma8_0,
            "fixed_omega_b": self.fixed_omega_b,
            "omega_r0": float(self.omega_r0),
            "allow_blocked_audit": bool(self.allow_blocked_audit),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MatchSpec:
        return cls(
            dataset_name=str(data["dataset_name"]),
            branch=Branch(data.get("branch", Branch.THEORY_PLANCK.value)),
            compare=tuple(Branch(b) for b in data.get("compare", ())),
            anchor=str(data.get("anchor", "none")),
            backend=str(data.get("backend", "pure-python")),
            profile_nuisance=bool(data.get("profile_nuisance", True)),
            legacy_audit=bool(data.get("legacy_audit", False)),
            data_path=data.get("data_path"),
            cov_path=data.get("cov_path"),
            fixed_H0=data.get("fixed_H0"),
            fixed_r_d=data.get("fixed_r_d"),
            fixed_sigma8_0=data.get("fixed_sigma8_0"),
            fixed_omega_b=data.get("fixed_omega_b"),
            omega_r0=float(data.get("omega_r0", OMEGA_R_DEFAULT)),
            allow_blocked_audit=bool(data.get("allow_blocked_audit", False)),
        )

    @classmethod
    def from_json(cls, raw: str) -> MatchSpec:
        return cls.from_dict(json.loads(raw))


@dataclass
class BranchFitSummary:
    """Best-fit summary and goodness-of-fit diagnostics for a single cosmological branch."""

    branch: Branch
    chi2: float
    params: dict[str, float | None]
    n_data: int
    n_free_bg: int
    n_nuisance: int
    dof: int
    p_value: float | None
    aic: float
    bic: float
    intervals_1sigma: dict[str, tuple[float, float]] = field(default_factory=dict)
    intervals_2sigma: dict[str, tuple[float, float]] = field(default_factory=dict)
    profiled_nuisances: dict[str, float] = field(default_factory=dict)
    per_probe_chi2: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    nuisance_mode: str = "none"
    _evaluation: LikelihoodEvaluation | None = field(default=None, repr=False)
    _model: BackgroundModel | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch": self.branch.value,
            "chi2": float(self.chi2),
            "params": {k: (None if v is None else float(v)) for k, v in self.params.items()},
            "n_data": int(self.n_data),
            "n_free_bg": int(self.n_free_bg),
            "n_nuisance": int(self.n_nuisance),
            "dof": int(self.dof),
            "p_value": None if self.p_value is None else float(self.p_value),
            "aic": float(self.aic),
            "bic": float(self.bic),
            "intervals_1sigma": {k: [float(v[0]), float(v[1])] for k, v in self.intervals_1sigma.items()},
            "intervals_2sigma": {k: [float(v[0]), float(v[1])] for k, v in self.intervals_2sigma.items()},
            "profiled_nuisances": {k: float(v) for k, v in self.profiled_nuisances.items()},
            "per_probe_chi2": {k: float(v) for k, v in self.per_probe_chi2.items()},
            "warnings": list(self.warnings),
            "nuisance_mode": self.nuisance_mode,
        }


@dataclass
class FitResult:
    """Complete primary + comparator fit output with full provenance metadata."""

    spec: MatchSpec
    primary: BranchFitSummary
    comparisons: dict[str, BranchFitSummary]
    delta_chi2_vs_lcdm: float | None
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "primary": self.primary.to_dict(),
            "comparisons": {k: v.to_dict() for k, v in self.comparisons.items()},
            "delta_chi2_vs_lcdm": None
            if self.delta_chi2_vs_lcdm is None
            else float(self.delta_chi2_vs_lcdm),
            "provenance": dict(self.provenance),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def _finalize_summary(
    *,
    branch: Branch,
    spec: MatchSpec,
    model: BackgroundModel,
    ev: LikelihoodEvaluation,
    total_chi2: float,
    n_free_bg: int,
    n_prior_points: int,
    params: dict[str, float | None],
    intervals_1sigma: dict[str, tuple[float, float]],
    intervals_2sigma: dict[str, tuple[float, float]],
    extra_per_probe: dict[str, float],
    extra_warnings: list[str],
    compute_rd_from_wb: bool,
) -> BranchFitSummary:
    n_data = ev.n_points + n_prior_points
    n_nuis = _count_profiled_nuisances(ev.profiled_nuisances)
    k_total = n_free_bg + n_nuis
    dof = max(n_data - k_total, 0)
    p_val = float(chi2_dist.sf(total_chi2, dof)) if dof > 0 else None
    aic = float(total_chi2 + 2.0 * k_total)
    bic = float(total_chi2 + k_total * math.log(max(n_data, 1)))

    per_probe = dict(ev.per_probe_chi2)
    per_probe.update(extra_per_probe)

    warnings = list(ev.warnings)
    for w in extra_warnings:
        if w not in warnings:
            warnings.append(w)

    return BranchFitSummary(
        branch=branch,
        chi2=float(total_chi2),
        params=params,
        n_data=int(n_data),
        n_free_bg=int(n_free_bg),
        n_nuisance=int(n_nuis),
        dof=int(dof),
        p_value=p_val,
        aic=aic,
        bic=bic,
        intervals_1sigma=intervals_1sigma,
        intervals_2sigma=intervals_2sigma,
        profiled_nuisances=dict(ev.profiled_nuisances),
        per_probe_chi2=per_probe,
        warnings=warnings,
        nuisance_mode=_extract_nuisance_mode(spec, ev, compute_rd_from_wb),
        _evaluation=ev,
        _model=model,
    )


def _fit_single_branch(
    branch: Branch,
    spec: MatchSpec,
    dataset: DatasetLike,
    anchor_notes: list[str],
) -> BranchFitSummary:
    obs = _dataset_observables(dataset)
    has_bao = bool(obs & _BAO_OBSERVABLES)
    has_cmb = bool(obs & _CMB_PRIOR_OBSERVABLES)
    has_hz = Observable.H_Z in obs
    anchored = _has_scale_anchor(spec, dataset)
    bbn_active = spec.anchor == "bbn"
    preset = BRANCH_PRESETS[branch]

    extra_warnings = list(anchor_notes)
    if spec.legacy_audit and branch in (Branch.LCDM, Branch.W0WA):
        extra_warnings.append(
            f"legacy_audit=True has no effect on comparator branch '{branch.value}', "
            f"which has no IHD band constant ({AUDIT_STAMP_LEGACY})."
        )

    # 1. Fixed 0-free-parameter branches
    if branch in _FIXED_BRANCHES:
        model = build_model(
            branch, omega_r0=spec.omega_r0, legacy_audit=spec.legacy_audit
        )
        wb_fixed = spec.fixed_omega_b
        if wb_fixed is None and (bbn_active or has_cmb):
            wb_fixed = BBN_OMEGA_B_MEAN
        compute_rd = (bbn_active or has_cmb) and (spec.fixed_r_d is None)
        ev = _eval_model_with_spec(
            model,
            dataset,
            spec,
            omega_b=wb_fixed,
            compute_rd_from_wb=compute_rd,
        )
        rd_used = spec.fixed_r_d
        if (
            rd_used is None
            and (compute_rd or (wb_fixed is not None and not spec.profile_nuisance))
            and wb_fixed is not None
        ):
            if spec.backend == "pure-python":
                rd_used = sound_horizon_eh98(wb_fixed, model.omega_m0, model.H0 / 100.0)
            elif has_bao:
                from ihd_cosmo.physics.camb_backend import camb_background

                h = model.H0 / 100.0
                omega_c = model.omega_m0 * h * h - wb_fixed - _OMEGA_NU_MINIMAL
                rd_used = float(
                    camb_background(model, omega_b=wb_fixed, omega_c=omega_c).r_drag
                )
        elif rd_used is None and preset.r_d is not None and "A_bao" not in ev.profiled_nuisances:
            rd_used = preset.r_d
        params = _make_params_dict(
            model,
            anchored=True,
            branch=branch,
            omega_b=wb_fixed if (bbn_active or has_cmb or spec.fixed_omega_b is not None) else None,
            r_d=rd_used,
        )
        return _finalize_summary(
            branch=branch,
            spec=spec,
            model=model,
            ev=ev,
            total_chi2=ev.chi2,
            n_free_bg=0,
            n_prior_points=0,
            params=params,
            intervals_1sigma={},
            intervals_2sigma={},
            extra_per_probe={},
            extra_warnings=extra_warnings,
            compute_rd_from_wb=compute_rd,
        )

    # 2. Theory Closure: 1D bounded H0 fit holding c = pi^2/4 fixed
    if branch is Branch.THEORY_CLOSURE:
        wb_fixed = spec.fixed_omega_b
        if wb_fixed is None and (bbn_active or has_cmb):
            wb_fixed = BBN_OMEGA_B_MEAN
        compute_rd = (bbn_active or has_cmb) and (spec.fixed_r_d is None)

        wb_guard = wb_fixed if (compute_rd or has_cmb or spec.backend == "camb-background") else None
        h0_lo, h0_hi = _closure_h0_bounds(spec.omega_r0, spec.legacy_audit, wb_guard)

        def closure_obj(h0_val: float) -> float:
            try:
                m_try = build_model(
                    Branch.THEORY_CLOSURE,
                    H0=h0_val,
                    omega_r0=spec.omega_r0,
                    legacy_audit=spec.legacy_audit,
                )
                return _eval_model_with_spec(
                    m_try,
                    dataset,
                    spec,
                    omega_b=wb_fixed,
                    compute_rd_from_wb=compute_rd,
                ).chi2
            except ValueError:
                return 1.0e12

        opt = minimize_scalar(
            closure_obj,
            bounds=(h0_lo, h0_hi),
            method="bounded",
            options={"xatol": 1.0e-5, "maxiter": 200},
        )
        h0_best = float(opt.x)
        model = build_model(
            Branch.THEORY_CLOSURE,
            H0=h0_best,
            omega_r0=spec.omega_r0,
            legacy_audit=spec.legacy_audit,
        )
        ev = _eval_model_with_spec(
            model,
            dataset,
            spec,
            omega_b=wb_fixed,
            compute_rd_from_wb=compute_rd,
        )
        chi2_best = float(ev.chi2)
        h0_1s = _interval_1d_root(closure_obj, h0_best, chi2_best, h0_lo, h0_hi, 1.0)
        h0_2s = _interval_1d_root(closure_obj, h0_best, chi2_best, h0_lo, h0_hi, 4.0)

        def closure_derived(h0_pair: tuple[float, float]) -> dict[str, tuple[float, float]]:
            m_a = build_model(Branch.THEORY_CLOSURE, H0=h0_pair[0], omega_r0=spec.omega_r0, legacy_audit=spec.legacy_audit)
            m_b = build_model(Branch.THEORY_CLOSURE, H0=h0_pair[1], omega_r0=spec.omega_r0, legacy_audit=spec.legacy_audit)
            assert isinstance(m_a, IHDModel) and isinstance(m_b, IHDModel)
            return {
                "omega_m0": (min(m_a.omega_m0, m_b.omega_m0), max(m_a.omega_m0, m_b.omega_m0)),
                "alpha_I": (min(m_a.alpha_I, m_b.alpha_I), max(m_a.alpha_I, m_b.alpha_I)),
            }

        s1: dict[str, tuple[float, float]] = {"H0": h0_1s}
        s2: dict[str, tuple[float, float]] = {"H0": h0_2s}
        s1.update(closure_derived(h0_1s))
        s2.update(closure_derived(h0_2s))

        rd_used = spec.fixed_r_d
        if rd_used is None and compute_rd and wb_fixed is not None:
            if spec.backend == "pure-python":
                rd_used = sound_horizon_eh98(wb_fixed, model.omega_m0, model.H0 / 100.0)
            elif has_bao:
                from ihd_cosmo.physics.camb_backend import camb_background

                h = model.H0 / 100.0
                omega_c = model.omega_m0 * h * h - wb_fixed - _OMEGA_NU_MINIMAL
                rd_used = float(
                    camb_background(model, omega_b=wb_fixed, omega_c=omega_c).r_drag
                )
        params = _make_params_dict(
            model,
            anchored=True,
            branch=branch,
            omega_b=wb_fixed if (bbn_active or has_cmb or spec.fixed_omega_b is not None) else None,
            r_d=rd_used,
        )
        return _finalize_summary(
            branch=branch,
            spec=spec,
            model=model,
            ev=ev,
            total_chi2=chi2_best,
            n_free_bg=1,
            n_prior_points=0,
            params=params,
            intervals_1sigma=s1,
            intervals_2sigma=s2,
            extra_per_probe={},
            extra_warnings=extra_warnings,
            compute_rd_from_wb=compute_rd,
        )

    # 3. Determine parameter basis for free / lcdm / w0wa
    use_density_basis = anchored and (
        bbn_active
        or has_cmb
        or (has_bao and spec.fixed_r_d is None and not spec.profile_nuisance)
    )
    use_h0_free_no_wb = (
        anchored
        and not use_density_basis
        and spec.fixed_H0 is None
        and (has_hz or spec.fixed_r_d is not None)
    )
    is_w0wa = branch is Branch.W0WA

    # 3a. Unanchored (or fixed_H0-only) 1D (free/lcdm) or 3D (w0wa)
    if not use_density_basis and not use_h0_free_no_wb:
        h0_fixed = spec.fixed_H0 if spec.fixed_H0 is not None else float(preset.H0 or 67.8)
        if not anchored and branch is Branch.FREE:
            extra_warnings.append(
                "Scale unanchored (anchor='none'): c is degenerate with H0/r_d or M_B "
                "and is reported as None. Use anchor='bbn', anchor='cmb', cosmic chronometers "
                "(H_Z), or fixed_r_d / fixed_H0 to constrain c."
            )

        if not is_w0wa:
            def om_obj(om_val: float) -> float:
                try:
                    m_try = build_model(
                        branch,
                        omega_m0=om_val,
                        H0=h0_fixed,
                        omega_r0=spec.omega_r0,
                        legacy_audit=spec.legacy_audit,
                    )
                    return _eval_model_with_spec(m_try, dataset, spec).chi2
                except ValueError:
                    return 1.0e12

            opt = minimize_scalar(
                om_obj,
                bounds=(0.05, 0.7),
                method="bounded",
                options={"xatol": 1.0e-5, "maxiter": 200},
            )
            om_best = float(opt.x)
            model = build_model(
                branch,
                omega_m0=om_best,
                H0=h0_fixed,
                omega_r0=spec.omega_r0,
                legacy_audit=spec.legacy_audit,
            )
            ev = _eval_model_with_spec(model, dataset, spec)
            chi2_best = float(ev.chi2)
            om_1s = _interval_1d_root(om_obj, om_best, chi2_best, 0.05, 0.7, 1.0)
            om_2s = _interval_1d_root(om_obj, om_best, chi2_best, 0.05, 0.7, 4.0)
            s1 = {"omega_m0": om_1s}
            s2 = {"omega_m0": om_2s}
            if isinstance(model, IHDModel):
                ma1 = build_model(branch, omega_m0=om_1s[0], H0=h0_fixed, omega_r0=spec.omega_r0, legacy_audit=spec.legacy_audit)
                mb1 = build_model(branch, omega_m0=om_1s[1], H0=h0_fixed, omega_r0=spec.omega_r0, legacy_audit=spec.legacy_audit)
                ma2 = build_model(branch, omega_m0=om_2s[0], H0=h0_fixed, omega_r0=spec.omega_r0, legacy_audit=spec.legacy_audit)
                mb2 = build_model(branch, omega_m0=om_2s[1], H0=h0_fixed, omega_r0=spec.omega_r0, legacy_audit=spec.legacy_audit)
                assert isinstance(ma1, IHDModel) and isinstance(mb1, IHDModel)
                assert isinstance(ma2, IHDModel) and isinstance(mb2, IHDModel)
                s1["alpha_I"] = (min(ma1.alpha_I, mb1.alpha_I), max(ma1.alpha_I, mb1.alpha_I))
                s2["alpha_I"] = (min(ma2.alpha_I, mb2.alpha_I), max(ma2.alpha_I, mb2.alpha_I))
                if anchored:
                    s1["c"] = (min(ma1.c, mb1.c), max(ma1.c, mb1.c))
                    s2["c"] = (min(ma2.c, mb2.c), max(ma2.c, mb2.c))

            params = _make_params_dict(
                model,
                anchored=anchored,
                branch=branch,
                r_d=spec.fixed_r_d,
            )
            return _finalize_summary(
                branch=branch,
                spec=spec,
                model=model,
                ev=ev,
                total_chi2=chi2_best,
                n_free_bg=1,
                n_prior_points=0,
                params=params,
                intervals_1sigma=s1,
                intervals_2sigma=s2,
                extra_per_probe={},
                extra_warnings=extra_warnings,
                compute_rd_from_wb=False,
            )

        # W0WA 3D: (omega_m0, w0, wa)
        bounds_3 = [(0.05, 0.7), (-3.0, 1.0), (-5.0, 3.0)]
        scales_3 = np.array([0.05, 0.3, 1.0], dtype=float)

        def w0wa3_obj(x: np.ndarray) -> float:
            om, w0, wa = float(x[0]), float(x[1]), float(x[2])
            if not (0.05 <= om <= 0.7 and -3.0 <= w0 <= 1.0 and -5.0 <= wa <= 3.0):
                return 1.0e12
            try:
                m_try = W0WAModel(
                    omega_m0=om, H0=h0_fixed, w0=w0, wa=wa, omega_r0=spec.omega_r0
                )
                val = _eval_model_with_spec(m_try, dataset, spec).chi2
                return float(val) if math.isfinite(val) else 1.0e12
            except ValueError:
                return 1.0e12

        lcdm_opt = minimize_scalar(
            lambda om: w0wa3_obj(np.array([om, -1.0, 0.0])),
            bounds=(0.05, 0.7),
            method="bounded",
        )
        om_seed = float(lcdm_opt.x)
        starts = [
            np.array([om_seed, -1.0, 0.0]),
            np.array([om_seed, -0.75, -0.8]),
            np.array([min(om_seed + 0.02, 0.65), -0.5, -1.5]),
        ]
        x_best, f_best = _multistart_minimize(w0wa3_obj, starts, bounds_3, scales_3)
        model = W0WAModel(
            omega_m0=float(x_best[0]),
            H0=h0_fixed,
            w0=float(x_best[1]),
            wa=float(x_best[2]),
            omega_r0=spec.omega_r0,
        )
        ev = _eval_model_with_spec(model, dataset, spec)
        cov_x = _build_covariance_from_hessian(w0wa3_obj, x_best, bounds_3, scales_3)
        s1, s2 = _propagate_derived_intervals(
            ["omega_m0", "w0", "wa"],
            x_best,
            cov_x,
            bounds_3,
            lambda x: {"omega_m0": float(x[0]), "w0": float(x[1]), "wa": float(x[2])},
        )
        params = _make_params_dict(
            model,
            anchored=anchored,
            branch=branch,
            r_d=spec.fixed_r_d,
        )
        return _finalize_summary(
            branch=branch,
            spec=spec,
            model=model,
            ev=ev,
            total_chi2=f_best,
            n_free_bg=3,
            n_prior_points=0,
            params=params,
            intervals_1sigma=s1,
            intervals_2sigma=s2,
            extra_per_probe={},
            extra_warnings=extra_warnings,
            compute_rd_from_wb=False,
        )

    # 3b. Anchored without omega_b entering the likelihood: (omega_m0, H0) [+ (w0, wa)]
    if use_h0_free_no_wb:
        param_names = ["omega_m0", "H0"] + (["w0", "wa"] if is_w0wa else [])
        bounds_no_wb = [(0.05, 0.7), (55.0, 85.0)] + (
            [(-3.0, 1.0), (-5.0, 3.0)] if is_w0wa else []
        )
        scales_no_wb = np.array([0.05, 2.0] + ([0.3, 1.0] if is_w0wa else []), dtype=float)

        def no_wb_obj(x: np.ndarray) -> float:
            om, h0 = float(x[0]), float(x[1])
            if not (0.05 <= om <= 0.7 and 55.0 <= h0 <= 85.0):
                return 1.0e12
            try:
                if is_w0wa:
                    w0, wa = float(x[2]), float(x[3])
                    if not (-3.0 <= w0 <= 1.0 and -5.0 <= wa <= 3.0):
                        return 1.0e12
                    m_try: BackgroundModel = W0WAModel(
                        omega_m0=om, H0=h0, w0=w0, wa=wa, omega_r0=spec.omega_r0
                    )
                else:
                    m_try = build_model(
                        branch,
                        omega_m0=om,
                        H0=h0,
                        omega_r0=spec.omega_r0,
                        legacy_audit=spec.legacy_audit,
                    )
                val = _eval_model_with_spec(m_try, dataset, spec).chi2
                return float(val) if math.isfinite(val) else 1.0e12
            except ValueError:
                return 1.0e12

        starts_nw = [np.array([0.30, 68.0] + ([-1.0, 0.0] if is_w0wa else []))]
        if is_w0wa:
            starts_nw.append(np.array([0.30, 68.0, -0.75, -0.8]))
        x_best, f_best = _multistart_minimize(no_wb_obj, starts_nw, bounds_no_wb, scales_no_wb)
        if is_w0wa:
            model = W0WAModel(
                omega_m0=float(x_best[0]),
                H0=float(x_best[1]),
                w0=float(x_best[2]),
                wa=float(x_best[3]),
                omega_r0=spec.omega_r0,
            )
        else:
            model = build_model(
                branch,
                omega_m0=float(x_best[0]),
                H0=float(x_best[1]),
                omega_r0=spec.omega_r0,
                legacy_audit=spec.legacy_audit,
            )
        ev = _eval_model_with_spec(model, dataset, spec)
        cov_x = _build_covariance_from_hessian(no_wb_obj, x_best, bounds_no_wb, scales_no_wb)

        def nw_derived(x: np.ndarray) -> dict[str, float | None]:
            if is_w0wa:
                return {"omega_m0": float(x[0]), "H0": float(x[1]), "w0": float(x[2]), "wa": float(x[3])}
            m_d = build_model(branch, omega_m0=float(x[0]), H0=float(x[1]), omega_r0=spec.omega_r0, legacy_audit=spec.legacy_audit)
            if isinstance(m_d, IHDModel):
                return {"omega_m0": m_d.omega_m0, "H0": m_d.H0, "alpha_I": m_d.alpha_I, "c": m_d.c}
            return {"omega_m0": m_d.omega_m0, "H0": m_d.H0}

        s1, s2 = _propagate_derived_intervals(param_names, x_best, cov_x, bounds_no_wb, nw_derived)
        extra_warnings.append(
            "Dataset anchors (omega_m0, H0) without constraining omega_b; "
            f"fitting {len(param_names)} active background parameters."
        )
        params = _make_params_dict(
            model, anchored=True, branch=branch, r_d=spec.fixed_r_d
        )
        return _finalize_summary(
            branch=branch,
            spec=spec,
            model=model,
            ev=ev,
            total_chi2=f_best,
            n_free_bg=len(param_names),
            n_prior_points=0,
            params=params,
            intervals_1sigma=s1,
            intervals_2sigma=s2,
            extra_per_probe={},
            extra_warnings=extra_warnings,
            compute_rd_from_wb=False,
        )

    # 3c. Full density basis: (omega_b, omega_c, h) [+ (w0, wa)]
    param_names_d = ["omega_b", "omega_c", "h"] + (["w0", "wa"] if is_w0wa else [])
    wb_bound = (spec.fixed_omega_b, spec.fixed_omega_b) if spec.fixed_omega_b is not None else (0.015, 0.030)
    h_bound = (spec.fixed_H0 / 100.0, spec.fixed_H0 / 100.0) if spec.fixed_H0 is not None else (0.55, 0.85)
    bounds_d: list[tuple[float, float]] = [wb_bound, (0.05, 0.25), h_bound] + (
        [(-3.0, 1.0), (-5.0, 3.0)] if is_w0wa else []
    )
    free_idx = [i for i, (lo, hi) in enumerate(bounds_d) if hi > lo]
    scales_full = np.array([0.0005, 0.01, 0.02] + ([0.3, 1.0] if is_w0wa else []), dtype=float)
    compute_rd_d = spec.fixed_r_d is None and (bbn_active or has_cmb or has_bao)
    use_bbn_prior = bbn_active and (spec.fixed_omega_b is None)
    prior_pts = 1 if use_bbn_prior else 0

    def unpack_density(x_free: np.ndarray) -> np.ndarray:
        full = np.array(
            [
                wb_bound[0] if wb_bound[0] == wb_bound[1] else BBN_OMEGA_B_MEAN,
                0.120,
                h_bound[0] if h_bound[0] == h_bound[1] else 0.68,
                *([] if not is_w0wa else [-1.0, 0.0]),
            ],
            dtype=float,
        )
        for pos, idx in enumerate(free_idx):
            full[idx] = float(x_free[pos])
        return full

    def eval_density(full: np.ndarray) -> tuple[float, BackgroundModel | None, LikelihoodEvaluation | None, float]:
        wb, wc, h = float(full[0]), float(full[1]), float(full[2])
        if not (0.015 <= wb <= 0.030 and 0.05 <= wc <= 0.25 and 0.55 <= h <= 0.85):
            return 1.0e12, None, None, 0.0
        om = (wb + wc + _OMEGA_NU_MINIMAL) / (h * h)
        if not (0.05 <= om <= 0.85) or wb >= om * h * h - 1.0e-5:
            return 1.0e12, None, None, 0.0
        try:
            if is_w0wa:
                w0, wa = float(full[3]), float(full[4])
                if not (-3.0 <= w0 <= 1.0 and -5.0 <= wa <= 3.0):
                    return 1.0e12, None, None, 0.0
                m_try: BackgroundModel = W0WAModel(
                    omega_m0=om, H0=100.0 * h, w0=w0, wa=wa, omega_r0=spec.omega_r0
                )
            else:
                m_try = build_model(
                    branch,
                    omega_m0=om,
                    H0=100.0 * h,
                    omega_r0=spec.omega_r0,
                    legacy_audit=spec.legacy_audit,
                )
            ev_try = _eval_model_with_spec(
                m_try,
                dataset,
                spec,
                omega_b=wb,
                compute_rd_from_wb=compute_rd_d,
            )
            bbn_chi2 = ((wb - BBN_OMEGA_B_MEAN) / BBN_OMEGA_B_SIGMA) ** 2 if use_bbn_prior else 0.0
            tot = float(ev_try.chi2 + bbn_chi2)
            if not math.isfinite(tot):
                return 1.0e12, None, None, 0.0
            return tot, m_try, ev_try, float(bbn_chi2)
        except ValueError:
            return 1.0e12, None, None, 0.0

    def dens_obj(x_free: np.ndarray) -> float:
        return eval_density(unpack_density(x_free))[0]

    free_names = [param_names_d[i] for i in free_idx]
    free_bounds = [bounds_d[i] for i in free_idx]
    free_scales = scales_full[free_idx]

    if is_w0wa:
        lcdm_ref = _fit_single_branch(Branch.LCDM, spec, dataset, [])
        wb0 = float(lcdm_ref.params.get("omega_b") or BBN_OMEGA_B_MEAN)
        wc0 = float(lcdm_ref.params.get("omega_c") or 0.118)
        h0_s = float(lcdm_ref.params.get("h") or 0.68)
        raw_starts = [
            np.array([wb0, wc0, h0_s, -1.0, 0.0]),
            np.array([wb0, wc0, h0_s, -0.75, -0.8]),
        ]
    else:
        raw_starts = [
            np.array([BBN_OMEGA_B_MEAN, 0.118, 0.678]),
            np.array([BBN_OMEGA_B_MEAN, 0.115, 0.695]),
        ]
    starts_d = [s[free_idx] for s in raw_starts]

    x_best_d, f_best_d = _multistart_minimize(dens_obj, starts_d, free_bounds, free_scales)
    full_best = unpack_density(x_best_d)
    tot_chi2, model_best, ev_best, bbn_chi2 = eval_density(full_best)
    assert model_best is not None and ev_best is not None

    cov_x_d = _build_covariance_from_hessian(dens_obj, x_best_d, free_bounds, free_scales)

    def dens_derived(xf: np.ndarray) -> dict[str, float | None]:
        full = unpack_density(xf)
        wb, wc, h = float(full[0]), float(full[1]), float(full[2])
        om = (wb + wc + _OMEGA_NU_MINIMAL) / (h * h)
        out: dict[str, float | None] = {"omega_m0": om, "H0": 100.0 * h}
        if not is_w0wa and branch is Branch.FREE:
            m_d = build_model(
                branch,
                omega_m0=om,
                H0=100.0 * h,
                omega_r0=spec.omega_r0,
                legacy_audit=spec.legacy_audit,
            )
            assert isinstance(m_d, IHDModel)
            out["alpha_I"] = float(m_d.alpha_I)
            out["c"] = float(m_d.c)
        return out

    s1_d, s2_d = _propagate_derived_intervals(
        free_names, x_best_d, cov_x_d, free_bounds, dens_derived
    )
    extra_probe: dict[str, float] = {}
    if use_bbn_prior:
        extra_probe["bbn_omega_b_prior"] = float(bbn_chi2)

    rd_used = spec.fixed_r_d
    if rd_used is None and compute_rd_d:
        if spec.backend == "pure-python":
            rd_used = sound_horizon_eh98(float(full_best[0]), model_best.omega_m0, float(full_best[2]))
        elif has_bao:
            from ihd_cosmo.physics.camb_backend import camb_background

            rd_used = float(
                camb_background(
                    model_best,
                    omega_b=float(full_best[0]),
                    omega_c=float(full_best[1]),
                ).r_drag
            )
    params_d = _make_params_dict(
        model_best,
        anchored=True,
        branch=branch,
        omega_b=float(full_best[0]),
        omega_c=float(full_best[1]),
        r_d=rd_used,
    )
    return _finalize_summary(
        branch=branch,
        spec=spec,
        model=model_best,
        ev=ev_best,
        total_chi2=tot_chi2,
        n_free_bg=len(free_idx),
        n_prior_points=prior_pts,
        params=params_d,
        intervals_1sigma=s1_d,
        intervals_2sigma=s2_d,
        extra_per_probe=extra_probe,
        extra_warnings=extra_warnings,
        compute_rd_from_wb=compute_rd_d,
    )


def _multistart_minimize(
    obj: Callable[[np.ndarray], float],
    starts: list[np.ndarray],
    bounds: list[tuple[float, float]],
    scales: np.ndarray,
) -> tuple[np.ndarray, float]:
    scaled_bounds = [(lo / s, hi / s) for (lo, hi), s in zip(bounds, scales)]
    best_u: np.ndarray | None = None
    best_f = float("inf")

    for x0 in starts:
        u0 = np.clip(
            x0 / scales,
            [b[0] + 1.0e-7 for b in scaled_bounds],
            [b[1] - 1.0e-7 for b in scaled_bounds],
        )
        res = minimize(
            lambda u: obj(u * scales),
            u0,
            method="L-BFGS-B",
            bounds=scaled_bounds,
            options={"ftol": 1.0e-11, "gtol": 1.0e-7, "maxiter": 250},
        )
        if math.isfinite(res.fun) and res.fun < best_f:
            best_f = float(res.fun)
            best_u = np.asarray(res.x, dtype=float)

    if best_u is None:
        raise RuntimeError("Optimization failed to find a finite minimum within parameter bounds.")

    polish = minimize(
        lambda u: obj(u * scales),
        best_u,
        method="Powell",
        bounds=scaled_bounds,
        options={"xtol": 1.0e-4, "ftol": 1.0e-6, "maxiter": 120},
    )
    if math.isfinite(polish.fun) and polish.fun < best_f:
        best_f = float(polish.fun)
        best_u = np.asarray(polish.x, dtype=float)

    return best_u * scales, best_f


def fit_dataset(spec: MatchSpec, dataset: DatasetLike) -> FitResult:
    """Fit a dataset under ``spec.branch`` plus requested comparator branches."""
    if not isinstance(dataset, (GaussianDataset, TabulatedGridDataset, JointDataset)):
        raise TypeError(
            "dataset must be GaussianDataset, TabulatedGridDataset, or JointDataset, "
            f"got {type(dataset).__name__}."
        )
    eff_dataset, anchor_notes = augment_dataset_for_spec(spec, dataset)
    primary = _fit_single_branch(spec.branch, spec, eff_dataset, anchor_notes)

    comparisons: dict[str, BranchFitSummary] = {}
    for comp_branch in spec.compare:
        if comp_branch.value in comparisons:
            continue
        comparisons[comp_branch.value] = _fit_single_branch(
            comp_branch, spec, eff_dataset, anchor_notes
        )

    if Branch.LCDM.value in comparisons:
        delta_vs_lcdm: float | None = float(primary.chi2 - comparisons[Branch.LCDM.value].chi2)
    elif primary.branch is Branch.LCDM:
        delta_vs_lcdm = 0.0
    else:
        delta_vs_lcdm = None

    preset = BRANCH_PRESETS[spec.branch]
    is_ihd = spec.branch not in (Branch.LCDM, Branch.W0WA)
    any_ihd_evaluated = is_ihd or any(
        comp.branch not in (Branch.LCDM, Branch.W0WA) for comp in comparisons.values()
    )
    band_const: float | None = (L_OLD if spec.legacy_audit else L_HBAR) if is_ihd else None
    audit_stamp = AUDIT_STAMP_LEGACY if (spec.legacy_audit and any_ihd_evaluated) else None

    provenance: dict[str, Any] = {
        "branch": spec.branch.value,
        "backend": spec.backend,
        "band_constant": band_const,
        "L_is_legacy": bool(spec.legacy_audit and any_ihd_evaluated),
        "audit_stamp": audit_stamp,
        "evidence_class": preset.evidence_class,
        "maturity": preset.maturity,
        "open_gates": list(preset.open_gates) if is_ihd else [],
        "n_free_bg": primary.n_free_bg,
        "nuisance_mode": primary.nuisance_mode,
        "anchor": spec.anchor,
        "dataset_name": spec.dataset_name,
        "dataset_sha256": _dataset_sha256(dataset),
        "reference": preset.reference,
    }

    return FitResult(
        spec=spec,
        primary=primary,
        comparisons=comparisons,
        delta_chi2_vs_lcdm=delta_vs_lcdm,
        provenance=provenance,
    )


def _contour_span(
    best: float,
    interval: tuple[float, float] | None,
    fallback_half_width: float,
    lo_lim: float,
    hi_lim: float,
    grid_size: int,
) -> np.ndarray:
    if interval is not None and interval[1] > interval[0]:
        half = 2.5 * 0.5 * (interval[1] - interval[0])
    else:
        half = fallback_half_width
    half = min(half, max(best - lo_lim, hi_lim - best) * 0.95)
    half = max(half, fallback_half_width * 0.15)
    sym_half = min(half, best - lo_lim, hi_lim - best)
    if sym_half > 0.25 * half:
        return np.linspace(best - sym_half, best + sym_half, grid_size)
    return np.linspace(max(lo_lim, best - half), min(hi_lim, best + half), grid_size)


def profile_contour_2d(
    spec: MatchSpec,
    dataset: DatasetLike,
    param_x: str,
    param_y: str,
    grid_size: int = 21,
) -> dict[str, Any]:
    """Compute a profiled 2D delta-chi2 contour grid over ``(param_x, param_y)``."""
    if grid_size < 2:
        raise ValueError(f"grid_size must be >= 2, got {grid_size}.")
    if param_x == param_y:
        raise ValueError("param_x and param_y must be distinct.")

    if spec.branch in _FIXED_BRANCHES:
        raise ValueError(
            f"Branch '{spec.branch.value}' has 0 free background parameters and does not "
            "support 2D parameter contours; use Branch.FREE or Branch.W0WA."
        )
    if spec.branch is Branch.THEORY_CLOSURE:
        raise ValueError(
            "Branch 'theory-closure' has only 1 free background parameter (H0 with fixed "
            "c = pi^2/4) and does not support 2D parameter contours; use Branch.FREE."
        )

    pair = {param_x, param_y}
    is_ihd = spec.branch not in (Branch.LCDM, Branch.W0WA)

    if "c" in pair:
        if not is_ihd:
            raise ValueError(
                f"Parameter 'c' is IHD-only and undefined for branch '{spec.branch.value}'."
            )
        _require_scale_anchor(spec, dataset, "c")

    if "H0" in pair and spec.branch in (Branch.FREE, Branch.LCDM, Branch.W0WA):
        _require_scale_anchor(spec, dataset, "H0")

    supported_pairs = {
        frozenset({"omega_m0", "c"}),
        frozenset({"omega_m0", "H0"}),
        frozenset({"w0", "wa"}),
        frozenset({"omega_m0", "w0"}),
        frozenset({"omega_m0", "wa"}),
    }
    if frozenset(pair) not in supported_pairs:
        raise ValueError(
            f"Unsupported contour parameter pair ({param_x!r}, {param_y!r}). "
            "Supported pairs: ('omega_m0', 'c'), ('omega_m0', 'H0'), "
            "('w0', 'wa'), ('omega_m0', 'w0'), ('omega_m0', 'wa')."
        )

    if pair & {"w0", "wa"} and spec.branch is not Branch.W0WA:
        raise ValueError(
            f"Parameters ('w0', 'wa') require branch=Branch.W0WA, got '{spec.branch.value}'."
        )

    eff_dataset, _ = augment_dataset_for_spec(spec, dataset)
    fit_res = fit_dataset(spec, dataset)
    primary = fit_res.primary
    bbn_active = spec.anchor == "bbn"
    use_bbn_prior = bbn_active and (spec.fixed_omega_b is None)
    band_L = L_OLD if spec.legacy_audit else L_HBAR
    anchored = _has_scale_anchor(spec, eff_dataset)
    obs_eff = _dataset_observables(eff_dataset)
    compute_rd = spec.fixed_r_d is None and (
        bbn_active or bool(obs_eff & _CMB_PRIOR_OBSERVABLES)
    )

    def _profile_wb_for_model(model: BackgroundModel) -> float:
        if spec.fixed_omega_b is not None:
            wb = spec.fixed_omega_b
            ev = _eval_model_with_spec(model, eff_dataset, spec, omega_b=wb, compute_rd_from_wb=compute_rd)
            bbn = ((wb - BBN_OMEGA_B_MEAN) / BBN_OMEGA_B_SIGMA) ** 2 if use_bbn_prior else 0.0
            return float(ev.chi2 + bbn)

        h = model.H0 / 100.0
        omh2 = model.omega_m0 * h * h
        wb_hi = min(0.030, omh2 - _OMEGA_NU_MINIMAL - 1.0e-4)
        if wb_hi <= 0.015:
            return float("nan")
        if not (bbn_active or compute_rd):
            ev = _eval_model_with_spec(model, eff_dataset, spec, omega_b=None, compute_rd_from_wb=False)
            return float(ev.chi2)

        def wb_obj(wb: float) -> float:
            try:
                ev = _eval_model_with_spec(model, eff_dataset, spec, omega_b=wb, compute_rd_from_wb=compute_rd)
                bbn = ((wb - BBN_OMEGA_B_MEAN) / BBN_OMEGA_B_SIGMA) ** 2 if use_bbn_prior else 0.0
                val = float(ev.chi2 + bbn)
                return val if math.isfinite(val) else 1.0e12
            except ValueError:
                return 1.0e12

        wb_lo = max(0.015, BBN_OMEGA_B_MEAN - 5.0 * BBN_OMEGA_B_SIGMA) if bbn_active else 0.015
        wb_hi_eff = min(wb_hi, BBN_OMEGA_B_MEAN + 5.0 * BBN_OMEGA_B_SIGMA) if bbn_active else wb_hi
        if wb_hi_eff <= wb_lo:
            return float("nan")
        opt = minimize_scalar(
            wb_obj,
            bounds=(wb_lo, wb_hi_eff),
            method="bounded",
            options={"xatol": 1.0e-5, "maxiter": 40},
        )
        return float(opt.fun) if math.isfinite(opt.fun) and opt.fun < 1.0e11 else float("nan")

    def _profile_w0wa_point(fixed: dict[str, float]) -> float:
        """Profile all remaining free W0WA background/nuisance parameters at fixed (param_x, param_y)."""
        all_specs: list[tuple[str, float, float, float, float]] = [
            ("omega_m0", float(primary.params["omega_m0"] or 0.3), 0.05, 0.7, 0.05),
            ("H0", float(primary.params["H0"] or 68.0), 55.0, 85.0, 2.0),
            ("w0", float(primary.params.get("w0") if primary.params.get("w0") is not None else -1.0), -3.0, 1.0, 0.3),
            ("wa", float(primary.params.get("wa") if primary.params.get("wa") is not None else 0.0), -5.0, 3.0, 1.0),
        ]
        use_wb_profile = (bbn_active or compute_rd) and (spec.fixed_omega_b is None)
        wb_lo = max(0.015, BBN_OMEGA_B_MEAN - 5.0 * BBN_OMEGA_B_SIGMA) if bbn_active else 0.015
        wb_hi = min(0.030, BBN_OMEGA_B_MEAN + 5.0 * BBN_OMEGA_B_SIGMA) if bbn_active else 0.030
        if use_wb_profile:
            wb_init = float(primary.params.get("omega_b") or BBN_OMEGA_B_MEAN)
            all_specs.append(("omega_b", wb_init, wb_lo, wb_hi, 0.0005))

        h0_fixed_val = spec.fixed_H0 if spec.fixed_H0 is not None else float(primary.params["H0"] or 68.0)
        wb_fixed_val = (
            spec.fixed_omega_b
            if spec.fixed_omega_b is not None
            else (float(primary.params.get("omega_b") or BBN_OMEGA_B_MEAN) if (bbn_active or compute_rd) else None)
        )

        free_specs: list[tuple[str, float, float, float, float]] = []
        for pname, init, lo, hi, scale in all_specs:
            if pname in fixed:
                continue
            if pname == "H0" and (not anchored or spec.fixed_H0 is not None):
                continue
            free_specs.append((pname, init, lo, hi, scale))

        def eval_w0wa(full_vals: dict[str, float]) -> float:
            om_v = full_vals["omega_m0"]
            h0_v = full_vals.get("H0", h0_fixed_val)
            w0_v = full_vals["w0"]
            wa_v = full_vals["wa"]
            wb_v = full_vals.get("omega_b", wb_fixed_val)
            if not (0.05 <= om_v <= 0.7 and 55.0 <= h0_v <= 85.0 and -3.0 <= w0_v <= 1.0 and -5.0 <= wa_v <= 3.0):
                return 1.0e12
            if wb_v is not None:
                h_v = h0_v / 100.0
                if wb_v >= om_v * h_v * h_v - _OMEGA_NU_MINIMAL - 1.0e-5:
                    return 1.0e12
            try:
                m_v = W0WAModel(
                    omega_m0=om_v, H0=h0_v, w0=w0_v, wa=wa_v, omega_r0=spec.omega_r0
                )
                ev_v = _eval_model_with_spec(
                    m_v,
                    eff_dataset,
                    spec,
                    omega_b=wb_v,
                    compute_rd_from_wb=bool(compute_rd and wb_v is not None),
                )
                bbn = ((wb_v - BBN_OMEGA_B_MEAN) / BBN_OMEGA_B_SIGMA) ** 2 if (use_bbn_prior and wb_v is not None) else 0.0
                val = float(ev_v.chi2 + bbn)
                return val if math.isfinite(val) else 1.0e12
            except ValueError:
                return 1.0e12

        if not free_specs:
            val = eval_w0wa(dict(fixed))
            return val if math.isfinite(val) and val < 1.0e11 else float("nan")

        if len(free_specs) == 1:
            pname, _init, lo, hi, _scale = free_specs[0]

            def obj_1d(v: float) -> float:
                cur = dict(fixed)
                cur[pname] = float(v)
                return eval_w0wa(cur)

            opt = minimize_scalar(
                obj_1d,
                bounds=(lo, hi),
                method="bounded",
                options={"xatol": 1.0e-4, "maxiter": 60},
            )
            return float(opt.fun) if math.isfinite(opt.fun) and opt.fun < 1.0e11 else float("nan")

        names = [s[0] for s in free_specs]
        scales = np.array([s[4] for s in free_specs], dtype=float)
        scaled_bounds = [(s[2] / s[4], s[3] / s[4]) for s in free_specs]
        u0 = np.clip(
            np.array([s[1] / s[4] for s in free_specs], dtype=float),
            [b[0] + 1.0e-6 for b in scaled_bounds],
            [b[1] - 1.0e-6 for b in scaled_bounds],
        )

        def obj_nd(u: np.ndarray) -> float:
            cur = dict(fixed)
            for nm, val in zip(names, u * scales):
                cur[nm] = float(val)
            return eval_w0wa(cur)

        opt_nd = minimize(
            obj_nd,
            u0,
            method="L-BFGS-B",
            bounds=scaled_bounds,
            options={"ftol": 1.0e-8, "gtol": 1.0e-5, "maxiter": 80},
        )
        return float(opt_nd.fun) if math.isfinite(opt_nd.fun) and opt_nd.fun < 1.0e11 else float("nan")

    def _grid_for_param(pname: str) -> np.ndarray:
        best_val = float(primary.params[pname])  # type: ignore[arg-type]
        iv = primary.intervals_1sigma.get(pname)
        if pname == "omega_m0":
            return _contour_span(best_val, iv, 0.04, 0.08, 0.65, grid_size)
        if pname == "c":
            return _contour_span(best_val, iv, 0.35 * best_val, max(0.2, 0.25 * best_val), 2.5 * best_val, grid_size)
        if pname == "H0":
            return _contour_span(best_val, iv, 3.0, 55.0, 85.0, grid_size)
        if pname == "w0":
            return _contour_span(best_val, iv, 0.5, -2.5, 0.5, grid_size)
        return _contour_span(best_val, iv, 1.5, -4.5, 2.5, grid_size)

    x_grid = _grid_for_param(param_x)
    y_grid = _grid_for_param(param_y)
    chi2_grid = np.full((grid_size, grid_size), np.nan, dtype=float)

    for ix, vx in enumerate(x_grid):
        for iy, vy in enumerate(y_grid):
            vals = {param_x: float(vx), param_y: float(vy)}
            if pair == {"omega_m0", "c"}:
                om = vals["omega_m0"]
                c_val = vals["c"]
                try:
                    h_val = _h_from_omega_m_c(om, c_val, band_L, spec.omega_r0)
                    h0_val = 100.0 * h_val
                    if not (0.45 <= h_val <= 1.05):
                        continue
                    m = build_model(
                        Branch.FREE,
                        omega_m0=om,
                        H0=h0_val,
                        omega_r0=spec.omega_r0,
                        legacy_audit=spec.legacy_audit,
                    )
                    chi2_grid[ix, iy] = _profile_wb_for_model(m)
                except ValueError:
                    continue
            elif spec.branch is Branch.W0WA:
                chi2_grid[ix, iy] = _profile_w0wa_point(vals)
            elif pair == {"omega_m0", "H0"}:
                om = vals["omega_m0"]
                h0_val = vals["H0"]
                try:
                    m = build_model(
                        spec.branch,
                        omega_m0=om,
                        H0=h0_val,
                        omega_r0=spec.omega_r0,
                        legacy_audit=spec.legacy_audit,
                    )
                    chi2_grid[ix, iy] = _profile_wb_for_model(m)
                except ValueError:
                    continue

    if np.all(np.isnan(chi2_grid)):
        raise RuntimeError(
            f"All grid points in profile_contour_2d({param_x!r}, {param_y!r}) were invalid or unphysical."
        )
    chi2_min_grid = float(np.nanmin(chi2_grid))
    delta_chi2 = chi2_grid - chi2_min_grid

    return {
        "param_x": param_x,
        "param_y": param_y,
        "x": x_grid,
        "y": y_grid,
        "chi2": chi2_grid,
        "delta_chi2": delta_chi2,
        "best_fit": {
            param_x: float(primary.params[param_x]),  # type: ignore[arg-type]
            param_y: float(primary.params[param_y]),  # type: ignore[arg-type]
            "chi2": float(primary.chi2),
            "chi2_min_grid": chi2_min_grid,
        },
        "levels_sigma": {"1sigma": 2.2957, "2sigma": 6.1801},
        "branch": spec.branch.value,
        "anchor": spec.anchor,
        "backend": spec.backend,
        "provenance": dict(fit_res.provenance),
    }
