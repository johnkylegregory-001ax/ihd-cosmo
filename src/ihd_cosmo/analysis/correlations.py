"""Correlation matrices, covariance-weighted binned residuals, tension, and floor-by-epoch diagnostics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import LinAlgError, cholesky, solve_triangular
from scipy.optimize import least_squares

from ihd_cosmo.analysis.fitter import BBN_OMEGA_B_MEAN, FitResult
from ihd_cosmo.constants import BRANCH_PRESETS, C_LIGHT_KMS
from ihd_cosmo.datasets.schema import CovarianceError, GaussianDataset, Observable
from ihd_cosmo.physics.background import IHDModel
from ihd_cosmo.physics.observables import sound_horizon_eh98

_FLOOR_BAND: tuple[float, float] = (0.978, 1.0)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)
_BAO_OBSERVABLES: frozenset[Observable] = frozenset(
    {Observable.DM_OVER_RD, Observable.DH_OVER_RD, Observable.DV_OVER_RD}
)


def _cov_to_corr(cov: np.ndarray) -> np.ndarray:
    diag = np.diag(cov)
    sigma = np.sqrt(np.maximum(diag, 0.0))
    outer = np.outer(sigma, sigma)
    corr = np.zeros_like(cov, dtype=float)
    valid = outer > 0.0
    corr[valid] = cov[valid] / outer[valid]
    corr = 0.5 * (corr + corr.T)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def data_correlation_matrix(dataset: GaussianDataset) -> np.ndarray:
    """Return the exact dimensionless correlation matrix R_ij = C_ij / (sigma_i sigma_j)."""
    if not isinstance(dataset, GaussianDataset):
        raise TypeError(
            f"data_correlation_matrix requires a GaussianDataset, got {type(dataset).__name__}."
        )
    return _cov_to_corr(dataset.cov)


def binned_covariance_residuals(
    z: np.ndarray,
    residuals: np.ndarray,
    cov: np.ndarray,
    n_bins: int = 12,
) -> dict[str, Any]:
    """Compute optimal full-covariance quantile-binned residuals (matching IHD-CAL-022)."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    z_arr = np.asarray(z, dtype=float)
    r_arr = np.asarray(residuals, dtype=float)
    c_arr = np.asarray(cov, dtype=float)
    if z_arr.ndim != 1 or r_arr.ndim != 1 or z_arr.shape != r_arr.shape:
        raise ValueError("z and residuals must be 1D arrays of equal length.")
    n = z_arr.shape[0]
    if n == 0:
        raise ValueError("z and residuals must be non-empty.")
    if c_arr.shape != (n, n):
        raise CovarianceError(f"cov has shape {c_arr.shape}, expected ({n}, {n}).")
    if not (np.all(np.isfinite(z_arr)) and np.all(np.isfinite(r_arr)) and np.all(np.isfinite(c_arr))):
        raise ValueError("z, residuals, and cov must contain only finite values.")

    c_sym = 0.5 * (c_arr + c_arr.T)
    try:
        chol = cholesky(c_sym, lower=True, check_finite=True)
    except LinAlgError as exc:
        min_eig = float(np.min(np.linalg.eigvalsh(c_sym)))
        raise CovarianceError(
            f"cov is not positive definite (min eigenvalue = {min_eig:.3e})."
        ) from exc

    if n <= n_bins:
        sigma = np.sqrt(np.diag(c_sym))
        return {
            "z_bin": z_arr.copy(),
            "residuals_bin": r_arr.copy(),
            "sigma_bin": sigma,
            "cov_bin": c_sym.copy(),
            "corr_bin": _cov_to_corr(c_sym),
            "counts": np.ones(n, dtype=int),
            "bin_edges": None,
        }

    edges = np.unique(np.quantile(z_arr, np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.shape[0] < 2:
        raw_idx = np.zeros(n, dtype=int)
    else:
        raw_idx = np.clip(np.searchsorted(edges, z_arr, side="right") - 1, 0, edges.shape[0] - 2)
    active_bins = sorted(int(b) for b in np.unique(raw_idx))
    k = len(active_bins)
    design = np.zeros((n, k), dtype=float)
    z_bin = np.empty(k, dtype=float)
    counts = np.empty(k, dtype=int)
    for col, b in enumerate(active_bins):
        mask = raw_idx == b
        design[mask, col] = 1.0
        z_bin[col] = float(np.mean(z_arr[mask]))
        counts[col] = int(np.sum(mask))

    x_w = solve_triangular(chol, design, lower=True, check_finite=False)
    r_w = solve_triangular(chol, r_arr, lower=True, check_finite=False)
    prec_bin = x_w.T @ x_w
    cov_bin = np.linalg.inv(prec_bin)
    cov_bin = 0.5 * (cov_bin + cov_bin.T)
    r_bin = cov_bin @ (x_w.T @ r_w)
    sigma_bin = np.sqrt(np.maximum(np.diag(cov_bin), 0.0))

    return {
        "z_bin": z_bin,
        "residuals_bin": r_bin,
        "sigma_bin": sigma_bin,
        "cov_bin": cov_bin,
        "corr_bin": _cov_to_corr(cov_bin),
        "counts": counts,
        "bin_edges": edges,
    }


def cross_probe_tension(
    results: dict[str, FitResult],
    param: str = "omega_m0",
) -> dict[str, Any]:
    """Compute pairwise Gaussian tension |Delta p| / sqrt(sigma_a^2 + sigma_b^2) across probes."""
    if not results:
        raise ValueError("results dictionary must be non-empty.")

    estimates: dict[str, dict[str, Any]] = {}
    for name, fit_res in results.items():
        val = fit_res.primary.params.get(param)
        if val is None or not math.isfinite(float(val)):
            raise ValueError(
                f"Parameter {param!r} is missing or unanchored in probe {name!r}."
            )
        iv = fit_res.primary.intervals_1sigma.get(param)
        if iv is not None:
            sigma = 0.5 * abs(float(iv[1]) - float(iv[0]))
            iv_list: list[float] | None = [float(iv[0]), float(iv[1])]
        else:
            sigma = 0.0
            iv_list = None
        estimates[name] = {
            "value": float(val),
            "sigma": float(sigma),
            "interval_1sigma": iv_list,
        }

    names = list(estimates.keys())
    pairs: list[dict[str, Any]] = []
    max_tension = 0.0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ea, eb = estimates[a], estimates[b]
            delta = ea["value"] - eb["value"]
            sig_comb = math.hypot(ea["sigma"], eb["sigma"])
            if sig_comb > 0.0:
                tension = abs(delta) / sig_comb
            else:
                tension = 0.0 if delta == 0.0 else float("inf")
            if math.isfinite(tension) and tension > max_tension:
                max_tension = tension
            elif not math.isfinite(tension):
                max_tension = float("inf")
            pairs.append(
                {
                    "probe_a": a,
                    "probe_b": b,
                    "delta": float(delta),
                    "sigma_combined": float(sig_comb),
                    "tension_sigma": float(tension),
                }
            )

    return {
        "param": param,
        "estimates": estimates,
        "pairs": pairs,
        "max_tension_sigma": float(max_tension),
    }


def _solve_piecewise_E2(
    z_arr: np.ndarray,
    model: IHDModel,
    edges: np.ndarray,
    levels_all: np.ndarray,
) -> np.ndarray:
    """Solve E^2(z) = m(z) + level(z) * alpha_I * F_I(Delta) with piecewise floor levels."""
    zp1 = 1.0 + z_arr
    m = model.omega_m0 * zp1**3 + model.omega_r0 * zp1**4
    idx = np.clip(np.searchsorted(edges, z_arr, side="right") - 1, 0, len(levels_all) - 1)
    lev = levels_all[idx]
    al = model.alpha_I
    band_L = model.L

    x = np.maximum(m + lev * al, 1.0e-12)
    for _ in range(80):
        delta = np.clip(np.sqrt(al / (al + x)), 0.0, 1.0 - 1.0e-12)
        f_val = 1.0 - (np.arctanh(delta) + delta) / band_L
        x_new = np.maximum(m + lev * al * f_val, 1.0e-12)
        err = np.max(np.abs(x_new - x) / np.maximum(1.0, np.abs(x_new)))
        x = x_new
        if err < 1.0e-12:
            break
    return x


def _piecewise_comoving_distance(
    z_vals: np.ndarray,
    model: IHDModel,
    edges: np.ndarray,
    levels_all: np.ndarray,
) -> np.ndarray:
    """Integrate flat-FLRW D_M(z) accurately across piecewise floor-level bin boundaries."""
    z_max = float(np.max(z_vals))
    if z_max <= 0.0:
        return np.zeros_like(z_vals, dtype=float)
    breaks = np.unique(
        np.concatenate(([0.0], edges[(edges > 0.0) & (edges < z_max)], [z_max]))
    )
    knots: list[np.ndarray] = [np.array([0.0], dtype=float)]
    cum: list[np.ndarray] = [np.array([0.0], dtype=float)]
    running = 0.0
    for a, b in zip(breaks[:-1], breaks[1:]):
        n_seg = 12
        xg = _GL_X
        wg = _GL_W
        seg_edges = np.linspace(a, b, n_seg + 1)
        s_lo = seg_edges[:-1]
        s_hi = seg_edges[1:]
        mid = 0.5 * (s_lo + s_hi)[:, None]
        half = 0.5 * (s_hi - s_lo)[:, None]
        z_pts = mid + half * xg[None, :]
        e_pts = np.sqrt(_solve_piecewise_E2(z_pts, model, edges, levels_all))
        seg_int = (half * wg[None, :] / e_pts).sum(axis=1)
        cum_seg = running + np.cumsum(seg_int)
        running = float(cum_seg[-1])
        knots.append(s_hi)
        cum.append(cum_seg)

    z_grid = np.concatenate(knots)
    chi_grid = np.concatenate(cum) * (C_LIGHT_KMS / model.H0)
    return np.interp(z_vals, z_grid, chi_grid)


def floor_by_epoch(
    dataset: GaussianDataset,
    model: IHDModel,
    bin_edges: list[float],
    *,
    r_d: float | None = None,
    omega_b: float | None = None,
) -> dict[str, Any]:
    """Estimate piecewise rho_I / eps_I per redshift bin with full covariance (IHD-CAL-036)."""
    if not isinstance(dataset, GaussianDataset):
        raise TypeError(
            f"floor_by_epoch requires a GaussianDataset, got {type(dataset).__name__}."
        )
    if not isinstance(model, IHDModel):
        raise TypeError(
            f"floor_by_epoch requires an IHDModel instance, got {type(model).__name__}."
        )
    edges = np.asarray(bin_edges, dtype=float)
    if edges.ndim != 1 or edges.shape[0] < 2 or not np.all(np.isfinite(edges)):
        raise ValueError("bin_edges must be a finite 1D sequence with at least 2 edges.")
    if not np.all(np.diff(edges) > 0.0):
        raise ValueError("bin_edges must be strictly increasing.")

    n_total_bins = edges.shape[0] - 1
    in_range = (dataset.z >= edges[0]) & (dataset.z <= edges[-1])
    if not np.any(in_range):
        raise ValueError("No dataset points fall inside the supplied bin_edges.")
    sel_idx = np.nonzero(in_range)[0]
    z_sel = dataset.z[sel_idx]
    vals_sel = dataset.values[sel_idx]
    obs_sel = [dataset.observables[i] for i in sel_idx]
    cov_sel = dataset.cov[np.ix_(sel_idx, sel_idx)]
    chol_sel = cholesky(0.5 * (cov_sel + cov_sel.T), lower=True, check_finite=True)

    raw_bins = np.clip(np.searchsorted(edges, z_sel, side="right") - 1, 0, n_total_bins - 1)
    active_bins = sorted(int(b) for b in np.unique(raw_bins))
    k = len(active_bins)
    z_mids = np.array(
        [float(np.mean(z_sel[raw_bins == b])) for b in active_bins], dtype=float
    )
    f_mids = np.array([float(model.F_I(zm)) for zm in z_mids], dtype=float)
    warnings: list[str] = []

    if all(o is Observable.FLOOR_RATIO for o in obs_sel):
        design = np.zeros((len(z_sel), k), dtype=float)
        for col, b in enumerate(active_bins):
            design[raw_bins == b, col] = 1.0
        x_w = solve_triangular(chol_sel, design, lower=True, check_finite=False)
        y_w = solve_triangular(chol_sel, vals_sel, lower=True, check_finite=False)
        bin_cov = np.linalg.inv(x_w.T @ x_w)
        bin_cov = 0.5 * (bin_cov + bin_cov.T)
        rho_over_eps = bin_cov @ (x_w.T @ y_w)
        levels = rho_over_eps / f_mids
        r_w = y_w - x_w @ rho_over_eps
        chi2_val = float(np.dot(r_w, r_w))
    else:
        supported = {
            Observable.H_Z,
            Observable.DM_OVER_RD,
            Observable.DH_OVER_RD,
            Observable.DV_OVER_RD,
            Observable.MU,
            Observable.D_L,
        }
        bad = [o.value for o in obs_sel if o not in supported]
        if bad:
            raise ValueError(
                f"floor_by_epoch does not support observable(s) {sorted(set(bad))}."
            )

        obs_set = set(obs_sel)
        if obs_set & _BAO_OBSERVABLES:
            if r_d is not None:
                rd_eff = float(r_d)
            elif BRANCH_PRESETS[model.branch].r_d is not None:
                rd_eff = float(BRANCH_PRESETS[model.branch].r_d)
            else:
                wb_eff = BBN_OMEGA_B_MEAN if omega_b is None else float(omega_b)
                rd_eff = sound_horizon_eh98(wb_eff, model.omega_m0, model.H0 / 100.0)
                warnings.append(
                    f"Using EH98 sound horizon r_d = {rd_eff:.3f} Mpc (omega_b = {wb_eff:.5f}) for floor_by_epoch."
                )
        else:
            rd_eff = 1.0

        z_hel_sel: np.ndarray | None = None
        if "z_hel" in dataset.metadata:
            zh_all = np.asarray(dataset.metadata["z_hel"], dtype=float)
            if zh_all.shape == dataset.z.shape:
                z_hel_sel = zh_all[sel_idx]

        has_mu = Observable.MU in obs_set
        if has_mu:
            mu_col = np.array([1.0 if o is Observable.MU else 0.0 for o in obs_sel], dtype=float)
            u_mu = solve_triangular(chol_sel, mu_col, lower=True, check_finite=False)
            u_mu_norm = float(np.linalg.norm(u_mu))
            u_mu = u_mu / u_mu_norm if u_mu_norm > 0.0 else u_mu
        else:
            u_mu = None

        need_dm = bool(obs_set & {Observable.DM_OVER_RD, Observable.DV_OVER_RD, Observable.MU, Observable.D_L})

        def whitened_resid(levels_active: np.ndarray) -> np.ndarray:
            levels_all = np.ones(n_total_bins, dtype=float)
            for col, b in enumerate(active_bins):
                levels_all[b] = float(levels_active[col])
            e_sel = np.sqrt(_solve_piecewise_E2(z_sel, model, edges, levels_all))
            hz_sel = model.H0 * e_sel
            dh_sel = C_LIGHT_KMS / hz_sel
            dm_sel = _piecewise_comoving_distance(z_sel, model, edges, levels_all) if need_dm else np.zeros_like(z_sel)
            pred = np.empty(len(z_sel), dtype=float)
            for i, o in enumerate(obs_sel):
                if o is Observable.H_Z:
                    pred[i] = hz_sel[i]
                elif o is Observable.DM_OVER_RD:
                    pred[i] = dm_sel[i] / rd_eff
                elif o is Observable.DH_OVER_RD:
                    pred[i] = dh_sel[i] / rd_eff
                elif o is Observable.DV_OVER_RD:
                    pred[i] = math.cbrt(z_sel[i] * dm_sel[i] * dm_sel[i] * dh_sel[i]) / rd_eff
                elif o is Observable.D_L:
                    zh = z_sel[i] if z_hel_sel is None else z_hel_sel[i]
                    pred[i] = (1.0 + zh) * dm_sel[i]
                else:
                    zh = z_sel[i] if z_hel_sel is None else z_hel_sel[i]
                    dl = max((1.0 + zh) * dm_sel[i], 1.0e-12)
                    pred[i] = 5.0 * math.log10(dl) + 25.0
            rw = solve_triangular(chol_sel, vals_sel - pred, lower=True, check_finite=False)
            if u_mu is not None:
                rw = rw - u_mu * float(np.dot(u_mu, rw))
            return rw

        opt = least_squares(
            whitened_resid,
            np.ones(k, dtype=float),
            bounds=(-2.0, 5.0),
            diff_step=1.0e-4,
            ftol=1.0e-10,
            xtol=1.0e-10,
            max_nfev=200,
        )
        levels = np.asarray(opt.x, dtype=float)
        chi2_val = float(2.0 * opt.cost)
        jac = np.asarray(opt.jac, dtype=float)
        _, svals, _ = np.linalg.svd(jac, full_matrices=False)
        info = jac.T @ jac
        if svals.size > 0 and svals[0] > 0.0 and svals[-1] > 1.0e-10 * svals[0]:
            cov_levels = np.linalg.inv(info)
        else:
            cov_levels = np.linalg.pinv(info, rcond=1.0e-10)
            warnings.append(
                "One or more redshift bins have weak leverage on the floor level; "
                "using pseudoinverse covariance."
            )
        cov_levels = 0.5 * (cov_levels + cov_levels.T)
        rho_over_eps = levels * f_mids
        f_diag = np.diag(f_mids)
        bin_cov = f_diag @ cov_levels @ f_diag
        bin_cov = 0.5 * (bin_cov + bin_cov.T)

    errors = np.sqrt(np.maximum(np.diag(bin_cov), 0.0))
    bin_corr = _cov_to_corr(bin_cov)
    lo_band, hi_band = _FLOOR_BAND
    in_band_flags = (rho_over_eps >= lo_band) & (rho_over_eps <= hi_band)
    all_in_band = bool(np.all(in_band_flags))

    bins_meta: list[dict[str, Any]] = []
    for col, b in enumerate(active_bins):
        bins_meta.append(
            {
                "z_low": float(edges[b]),
                "z_high": float(edges[b + 1]),
                "z_mid": float(z_mids[col]),
                "n_points": int(np.sum(raw_bins == b)),
                "level": float(levels[col]),
                "rho_I_over_eps_I": float(rho_over_eps[col]),
                "error": float(errors[col]),
                "ihd_F_I": float(f_mids[col]),
                "in_band": bool(in_band_flags[col]),
            }
        )

    return {
        "bin_edges": [float(e) for e in edges],
        "bins": bins_meta,
        "rho_I_over_eps_I": rho_over_eps,
        "errors": errors,
        "level": levels,
        "ihd_F_I": f_mids,
        "bin_cov": bin_cov,
        "bin_corr": bin_corr,
        "floor_band": _FLOOR_BAND,
        "all_in_band": all_in_band,
        "chi2": float(chi2_val),
        "warnings": warnings,
    }
