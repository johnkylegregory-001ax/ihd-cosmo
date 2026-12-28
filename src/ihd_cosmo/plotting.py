"""Dual-theme publication plotting engine (Observatory Dark & Journal Light)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from scipy.linalg import LinAlgError

from ihd_cosmo.analysis.correlations import data_correlation_matrix, floor_by_epoch
from ihd_cosmo.analysis.fitter import FitResult, profile_contour_2d
from ihd_cosmo.analysis.likelihood import evaluate_likelihood
from ihd_cosmo.constants import (
    AUDIT_STAMP_LEGACY,
    BRANCH_PRESETS,
    C_THEORY_REGISTERED,
    Branch,
)
from ihd_cosmo.datasets.schema import (
    GaussianDataset,
    JointDataset,
    Observable,
    TabulatedGridDataset,
)
from ihd_cosmo.physics.background import IHDModel, build_model

PLOT_KINDS: tuple[str, ...] = ("residuals", "pulls", "corr", "contours", "floor")
THEMES: tuple[str, ...] = ("dark", "light")
_SUPPORTED_FORMATS: tuple[str, ...] = ("png", "pdf", "svg")
_IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".pdf", ".svg", ".eps", ".jpg", ".jpeg"})
_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X")
_FLOOR_BAND: tuple[float, float] = (0.978, 1.0)

_THEME_STYLES: dict[str, dict[str, Any]] = {
    "dark": {
        "name": "Observatory Dark",
        "bg": "#0B1124",
        "axes_bg": "#101933",
        "primary": "#FFB547",
        "secondary": "#8FC2FF",
        "accent": "#FF8FA3",
        "tertiary": "#7BE0C3",
        "text": "#F4F0E6",
        "muted": "#9AA8C7",
        "grid": "#243358",
        "spine": "#425582",
        "cmap_div": "RdBu_r",
        "cmap_seq": "viridis",
        "band_1s": "#8FC2FF",
        "band_2s": "#FF8FA3",
        "floor_band": "#7BE0C3",
        "audit_bg": "#6E1A2A",
        "audit_fg": "#FFE2E7",
        "audit_edge": "#FF8FA3",
    },
    "light": {
        "name": "Journal Light",
        "bg": "#FFFFFF",
        "axes_bg": "#FFFFFF",
        "primary": "#D55E00",
        "secondary": "#0072B2",
        "accent": "#CC79A7",
        "tertiary": "#009E73",
        "text": "#111827",
        "muted": "#4B5563",
        "grid": "#D1D5DB",
        "spine": "#374151",
        "cmap_div": "RdBu_r",
        "cmap_seq": "cividis",
        "band_1s": "#0072B2",
        "band_2s": "#CC79A7",
        "floor_band": "#009E73",
        "audit_bg": "#FEE2E2",
        "audit_fg": "#991B1B",
        "audit_edge": "#DC2626",
    },
}

_PARAM_LABELS: dict[str, str] = {
    "omega_m0": r"$\Omega_{m,0}$",
    "H0": r"$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$",
    "c": r"$c = \varepsilon_I / (L^2 u_\gamma)$",
    "alpha_I": r"$\alpha_I$",
    "w0": r"$w_0$",
    "wa": r"$w_a$",
    "omega_b": r"$\omega_b$",
    "omega_c": r"$\omega_c$",
    "h": r"$h$",
}


def _rc_for_theme(style: dict[str, Any]) -> dict[str, Any]:
    return {
        "figure.facecolor": style["bg"],
        "figure.edgecolor": style["bg"],
        "axes.facecolor": style["axes_bg"],
        "axes.edgecolor": style["spine"],
        "axes.labelcolor": style["text"],
        "axes.titlecolor": style["text"],
        "xtick.color": style["muted"],
        "ytick.color": style["muted"],
        "text.color": style["text"],
        "grid.color": style["grid"],
        "grid.linestyle": ":",
        "grid.linewidth": 0.7,
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.0,
        "legend.fontsize": 8.5,
        "legend.facecolor": style["axes_bg"],
        "legend.edgecolor": style["spine"],
        "legend.labelcolor": style["text"],
    }


def _new_figure(figsize: tuple[float, float], style: dict[str, Any]) -> Figure:
    fig = Figure(figsize=figsize, dpi=150, facecolor=style["bg"], edgecolor=style["bg"])
    FigureCanvasAgg(fig)
    return fig


def _style_axes(ax: Any, style: dict[str, Any], *, grid: bool = True) -> None:
    ax.set_facecolor(style["axes_bg"])
    for spine in ax.spines.values():
        spine.set_color(style["spine"])
        spine.set_linewidth(0.9)
    ax.tick_params(colors=style["muted"], which="both")
    if grid:
        ax.grid(True, color=style["grid"], linestyle=":", linewidth=0.7, alpha=0.85)


def _resolve_audit_stamp(fit_result: FitResult, contour_data: dict[str, Any] | None) -> str | None:
    stamp = fit_result.provenance.get("audit_stamp")
    if stamp:
        return str(stamp)
    if contour_data and isinstance(contour_data.get("provenance"), dict):
        c_stamp = contour_data["provenance"].get("audit_stamp")
        if c_stamp:
            return str(c_stamp)
    if fit_result.provenance.get("L_is_legacy") or fit_result.spec.legacy_audit:
        return AUDIT_STAMP_LEGACY
    return None


def _decorate_figure(
    fig: Figure,
    fit_result: FitResult,
    dataset: Any,
    style: dict[str, Any],
    kind_title: str,
    *,
    audit_stamp: str | None = None,
) -> float:
    """Apply consistent title, optional audit-stamp banner, and provenance footer."""
    ds_name = getattr(dataset, "name", fit_result.spec.dataset_name)
    branch_label = BRANCH_PRESETS[fit_result.primary.branch].label
    chi2 = fit_result.primary.chi2
    dof = fit_result.primary.dof
    subtitle = f"{ds_name} | {branch_label} | χ² = {chi2:.3f} (dof = {dof})"
    if fit_result.delta_chi2_vs_lcdm is not None and fit_result.primary.branch is not Branch.LCDM:
        subtitle += f" | Δχ² vs ΛCDM = {fit_result.delta_chi2_vs_lcdm:+.3f}"

    if audit_stamp:
        fig.text(
            0.5,
            0.968,
            audit_stamp,
            ha="center",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color=style["audit_fg"],
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": style["audit_bg"],
                "edgecolor": style["audit_edge"],
                "linewidth": 1.3,
            },
        )
        title_y = 0.912
        top_margin = 0.805
    else:
        title_y = 0.962
        top_margin = 0.855

    fig.text(
        0.5,
        title_y,
        f"{kind_title} — {subtitle}",
        ha="center",
        va="top",
        fontsize=11.0,
        fontweight="bold",
        color=style["text"],
    )

    prov = fit_result.provenance
    band_val = prov.get("band_constant")
    band_str = f"L={band_val:.5f}" if isinstance(band_val, (int, float)) else "L=n/a"
    footer = (
        f"branch={prov.get('branch')} | backend={prov.get('backend')} | "
        f"anchor={prov.get('anchor')} | {band_str} | "
        f"evidence={prov.get('evidence_class')} ({prov.get('maturity')}) | "
        f"theme={style['name']}"
    )
    fig.text(
        0.5,
        0.015,
        footer,
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=style["muted"],
    )
    return top_margin


def _ordered_comparators(fit_result: FitResult) -> list[tuple[str, Any]]:
    primary_key = fit_result.primary.branch.value
    items: list[tuple[str, Any]] = []
    if Branch.LCDM.value in fit_result.comparisons and primary_key != Branch.LCDM.value:
        items.append((Branch.LCDM.value, fit_result.comparisons[Branch.LCDM.value]))
    for key, summary in fit_result.comparisons.items():
        if key in (primary_key, Branch.LCDM.value):
            continue
        items.append((key, summary))
    return items[:3]


def _reconstruct_eval(
    summary: Any,
    spec: Any,
    sub_ds: GaussianDataset | JointDataset,
) -> Any:
    nuis = summary.profiled_nuisances or {}
    has_prof_bao = any(k.split(".")[-1] == "A_bao" for k in nuis)
    has_prof_any = any(
        k.split(".")[-1] in ("A_bao", "delta_M", "sigma8_0") for k in nuis
    )
    if not has_prof_bao:
        rd_val = summary.params.get("r_d")
        if rd_val is None:
            rd_val = spec.fixed_r_d
    else:
        rd_val = spec.fixed_r_d
    wb_val = summary.params.get("omega_b")
    if wb_val is None:
        wb_val = spec.fixed_omega_b
    s8_val = summary.params.get("sigma8_0")
    if s8_val is None:
        s8_val = spec.fixed_sigma8_0
    return evaluate_likelihood(
        summary._model,
        sub_ds,
        profile_nuisance=bool(has_prof_any),
        r_d=None if rd_val is None else float(rd_val),
        sigma8_0=None if s8_val is None else float(s8_val),
        omega_b=None if wb_val is None else float(wb_val),
        backend=spec.backend,
    )


def _extract_gaussian_bundle(
    fit_result: FitResult,
    dataset: GaussianDataset | TabulatedGridDataset | JointDataset,
) -> tuple[dict[str, Any] | None, list[TabulatedGridDataset]]:
    """Extract concatenated Gaussian arrays and any TabulatedGridDataset sub-datasets."""
    if isinstance(dataset, TabulatedGridDataset):
        return None, [dataset]

    if isinstance(dataset, GaussianDataset):
        g_list = [dataset]
        grids: list[TabulatedGridDataset] = []
    elif isinstance(dataset, JointDataset):
        g_list = [d for d in dataset.datasets if isinstance(d, GaussianDataset)]
        grids = [d for d in dataset.datasets if isinstance(d, TabulatedGridDataset)]
    else:
        raise TypeError(
            "dataset must be GaussianDataset, TabulatedGridDataset, or JointDataset, "
            f"got {type(dataset).__name__}."
        )

    if not g_list:
        return None, grids

    z = np.concatenate([g.z for g in g_list])
    values = np.concatenate([g.values for g in g_list])
    obs = [o for g in g_list for o in g.observables]
    n = z.shape[0]
    cov = np.zeros((n, n), dtype=float)
    offset = 0
    for g in g_list:
        m = g.n_data
        cov[offset : offset + m, offset : offset + m] = g.cov
        offset += m
    sigma = np.sqrt(np.maximum(np.diag(cov), 0.0))

    prim_ev = fit_result.primary._evaluation
    if (
        prim_ev is not None
        and not grids
        and prim_ev.residuals is not None
        and prim_ev.residuals.shape[0] == n
    ):
        resid_p = np.asarray(prim_ev.residuals, dtype=float)
        marg_p = np.asarray(prim_ev.marginal_pulls, dtype=float)
        white_p = np.asarray(prim_ev.whitened_pulls, dtype=float)
    elif fit_result.primary._model is not None:
        sub_ds: GaussianDataset | JointDataset = g_list[0] if len(g_list) == 1 else JointDataset(g_list)
        ev = _reconstruct_eval(fit_result.primary, fit_result.spec, sub_ds)
        assert ev.residuals is not None and ev.marginal_pulls is not None and ev.whitened_pulls is not None
        resid_p = ev.residuals
        marg_p = ev.marginal_pulls
        white_p = ev.whitened_pulls
    else:
        raise ValueError("FitResult lacks both cached evaluation residuals and fitted model.")

    comp_data: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for comp_key, comp_sum in _ordered_comparators(fit_result):
        comp_ev = comp_sum._evaluation
        label = BRANCH_PRESETS[comp_sum.branch].label
        if (
            comp_ev is not None
            and not grids
            and comp_ev.residuals is not None
            and comp_ev.residuals.shape[0] == n
        ):
            comp_data.append(
                (
                    comp_key,
                    label,
                    np.asarray(comp_ev.residuals, dtype=float),
                    np.asarray(comp_ev.marginal_pulls, dtype=float),
                    np.asarray(comp_ev.whitened_pulls, dtype=float),
                )
            )
        elif comp_sum._model is not None:
            sub_ds = g_list[0] if len(g_list) == 1 else JointDataset(g_list)
            ev_c = _reconstruct_eval(comp_sum, fit_result.spec, sub_ds)
            if ev_c.residuals is not None and ev_c.marginal_pulls is not None and ev_c.whitened_pulls is not None:
                comp_data.append((comp_key, label, ev_c.residuals, ev_c.marginal_pulls, ev_c.whitened_pulls))

    return (
        {
            "z": z,
            "values": values,
            "observables": obs,
            "cov": cov,
            "sigma": sigma,
            "residuals": resid_p,
            "marginal_pulls": marg_p,
            "whitened_pulls": white_p,
            "model_values": values - resid_p,
            "comparators": comp_data,
            "gaussian_datasets": g_list,
        },
        grids,
    )


def _plot_tabulated_grid(
    ax: Any,
    fig: Figure,
    grid_ds: TabulatedGridDataset,
    style: dict[str, Any],
    *,
    note: str = "",
) -> None:
    _style_axes(ax, style)
    if grid_ds.ndim == 1:
        x = grid_ds.axes[0]
        dchi2 = grid_ds.chi2_grid - float(np.min(grid_ds.chi2_grid))
        ax.plot(x, dchi2, color=style["primary"], lw=2.0, label=r"$\Delta\chi^2$")
        ax.axhline(1.0, color=style["band_1s"], ls="--", lw=1.0, label=r"$1\sigma$ ($\Delta\chi^2=1$)")
        ax.axhline(4.0, color=style["band_2s"], ls=":", lw=1.0, label=r"$2\sigma$ ($\Delta\chi^2=4$)")
        ax.set_xlabel(grid_ds.observables[0].value)
        ax.set_ylabel(r"$\Delta\chi^2$")
        ax.set_title(f"{grid_ds.name} (1D likelihood slice){note}")
        ax.legend(loc="best")
        return

    if grid_ds.ndim == 2:
        x, y = grid_ds.axes[0], grid_ds.axes[1]
        dchi2 = grid_ds.chi2_grid - float(np.min(grid_ds.chi2_grid))
        z_plot = dchi2.T
        title_suffix = " (2D likelihood)"
    else:
        x, y = grid_ds.axes[0], grid_ds.axes[1]
        marg = np.min(grid_ds.chi2_grid, axis=2)
        dchi2 = marg - float(np.min(marg))
        z_plot = dchi2.T
        title_suffix = f" (2D slice, min over {grid_ds.observables[2].value})"

    max_lvl = max(float(np.nanmax(z_plot)), 6.5)
    levels_fill = np.linspace(0.0, min(max_lvl, 20.0), 25)
    cf = ax.contourf(x, y, z_plot, levels=levels_fill, cmap=style["cmap_seq"], alpha=0.85)
    if max_lvl >= 2.30:
        c_levels = [2.30] + ([6.17] if max_lvl >= 6.17 else [])
        cs = ax.contour(x, y, z_plot, levels=c_levels, colors=[style["primary"], style["accent"]][: len(c_levels)], linewidths=1.6)
        ax.clabel(cs, fmt={2.30: r"1$\sigma$", 6.17: r"2$\sigma$"}, fontsize=8)
    cb = fig.colorbar(cf, ax=ax, pad=0.02)
    cb.set_label(r"$\Delta\chi^2$", color=style["text"])
    cb.ax.yaxis.set_tick_params(color=style["muted"])
    plt.setp(cb.ax.get_yticklabels(), color=style["muted"])
    ax.set_xlabel(grid_ds.observables[0].value)
    ax.set_ylabel(grid_ds.observables[1].value)
    ax.set_title(f"{grid_ds.name}{title_suffix}{note}")


def _render_residuals(
    fit_result: FitResult,
    dataset: GaussianDataset | TabulatedGridDataset | JointDataset,
    style: dict[str, Any],
    audit_stamp: str | None,
) -> Figure:
    bundle, grids = _extract_gaussian_bundle(fit_result, dataset)
    if bundle is None:
        fig = _new_figure((7.6, 5.4), style)
        top = _decorate_figure(fig, fit_result, dataset, style, "Likelihood Slice", audit_stamp=audit_stamp)
        ax = fig.add_subplot(111)
        _plot_tabulated_grid(ax, fig, grids[0], style, note=" — no Gaussian residual vector")
        fig.subplots_adjust(left=0.12, right=0.92, bottom=0.15, top=top - 0.05)
        return fig

    fig = _new_figure((8.8, 6.4), style)
    top = _decorate_figure(fig, fit_result, dataset, style, "Observables & Residuals", audit_stamp=audit_stamp)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.6, 1.0], hspace=0.14)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)
    _style_axes(ax_top, style)
    _style_axes(ax_bot, style)

    z = bundle["z"]
    y = bundle["values"]
    sigma = bundle["sigma"]
    obs_list: list[Observable] = bundle["observables"]
    model_p = bundle["model_values"]
    resid_p = bundle["residuals"]
    unique_obs = list(dict.fromkeys(obs_list))
    is_mixed = len(unique_obs) > 1
    use_fractional = is_mixed and bool(np.all(np.abs(model_p) > 1.0e-12))

    primary_label = BRANCH_PRESETS[fit_result.primary.branch].label
    for idx_o, obs in enumerate(unique_obs):
        mask = np.array([o is obs for o in obs_list], dtype=bool)
        order = np.argsort(z[mask])
        zo = z[mask][order]
        yo = y[mask][order]
        so = sigma[mask][order]
        mo = model_p[mask][order]
        ro = resid_p[mask][order]
        mk = _MARKERS[idx_o % len(_MARKERS)]

        ax_top.errorbar(
            zo,
            yo,
            yerr=so,
            fmt=mk,
            ms=5.5,
            capsize=2.5,
            lw=1.1,
            color=style["text"],
            markerfacecolor=style["primary"],
            markeredgecolor=style["text"],
            markeredgewidth=0.7,
            label=f"Data: {obs.value}",
            zorder=4,
        )
        ax_top.plot(
            zo,
            mo,
            color=style["primary"],
            lw=1.6,
            alpha=0.92,
            label=primary_label if idx_o == 0 else None,
            zorder=3,
        )

        if use_fractional:
            ry = 100.0 * ro / mo
            re = 100.0 * so / np.abs(mo)
        else:
            ry = ro
            re = so
        ax_bot.errorbar(
            zo,
            ry,
            yerr=re,
            fmt=mk,
            ms=5.0,
            capsize=2.5,
            lw=1.0,
            color=style["primary"],
            markeredgecolor=style["text"],
            markeredgewidth=0.5,
            label=obs.value if is_mixed else primary_label,
            zorder=4,
        )

    comp_colors = [style["secondary"], style["accent"], style["tertiary"]]
    for idx_c, (_ck, clabel, comp_resid, _cm, _cw) in enumerate(bundle["comparators"]):
        ccol = comp_colors[idx_c % len(comp_colors)]
        model_c = y - comp_resid
        for idx_o, obs in enumerate(unique_obs):
            mask = np.array([o is obs for o in obs_list], dtype=bool)
            order = np.argsort(z[mask])
            zo = z[mask][order]
            mco = model_c[mask][order]
            mpo = model_p[mask][order]
            ax_top.plot(
                zo,
                mco,
                ls="--",
                lw=1.35,
                color=ccol,
                alpha=0.9,
                label=clabel if idx_o == 0 else None,
                zorder=2,
            )
            diff_y = (100.0 * (mco - mpo) / mpo) if use_fractional else (mco - mpo)
            ax_bot.plot(
                zo,
                diff_y,
                ls="--",
                lw=1.25,
                color=ccol,
                alpha=0.88,
                label=f"{clabel} − primary" if idx_o == 0 else None,
                zorder=3,
            )

    ax_bot.axhline(0.0, color=style["muted"], lw=1.0, ls="-", zorder=1)
    ax_top.set_ylabel("Observable value" if is_mixed else unique_obs[0].value)
    ax_bot.set_ylabel(r"$(y - \mu) / \mu\ [\%]$" if use_fractional else r"$y - \mu$")
    ax_bot.set_xlabel("Redshift $z$")
    ax_top.tick_params(labelbottom=False)
    ax_top.legend(loc="best", ncol=2, frameon=True)
    ax_bot.legend(loc="best", ncol=2, frameon=True)
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.11, top=top - 0.02)
    return fig


def _render_pulls(
    fit_result: FitResult,
    dataset: GaussianDataset | TabulatedGridDataset | JointDataset,
    style: dict[str, Any],
    audit_stamp: str | None,
) -> Figure:
    bundle, grids = _extract_gaussian_bundle(fit_result, dataset)
    if bundle is None:
        fig = _new_figure((7.6, 5.4), style)
        top = _decorate_figure(fig, fit_result, dataset, style, "Likelihood Slice", audit_stamp=audit_stamp)
        ax = fig.add_subplot(111)
        _plot_tabulated_grid(ax, fig, grids[0], style, note=" — no Gaussian pull vector")
        fig.subplots_adjust(left=0.12, right=0.92, bottom=0.15, top=top - 0.05)
        return fig

    fig = _new_figure((8.8, 6.4), style)
    top = _decorate_figure(fig, fit_result, dataset, style, "Marginal & Whitened Pulls", audit_stamp=audit_stamp)
    gs = fig.add_gridspec(2, 1, hspace=0.34)
    ax_marg = fig.add_subplot(gs[0])
    ax_white = fig.add_subplot(gs[1])
    _style_axes(ax_marg, style)
    _style_axes(ax_white, style)

    z = bundle["z"]
    obs_list: list[Observable] = bundle["observables"]
    marg_p = bundle["marginal_pulls"]
    white_p = bundle["whitened_pulls"]
    idx = np.arange(1, len(white_p) + 1)

    for ax in (ax_marg, ax_white):
        ax.axhspan(-2.0, 2.0, color=style["band_2s"], alpha=0.12, zorder=0, label=r"$\pm 2\sigma$")
        ax.axhspan(-1.0, 1.0, color=style["band_1s"], alpha=0.18, zorder=1, label=r"$\pm 1\sigma$")
        ax.axhline(0.0, color=style["muted"], lw=1.0, ls="-", zorder=2)

    unique_obs = list(dict.fromkeys(obs_list))
    for idx_o, obs in enumerate(unique_obs):
        mask = np.array([o is obs for o in obs_list], dtype=bool)
        ax_marg.scatter(
            z[mask],
            marg_p[mask],
            s=36,
            marker=_MARKERS[idx_o % len(_MARKERS)],
            color=style["primary"],
            edgecolor=style["text"],
            linewidth=0.6,
            label=obs.value,
            zorder=4,
        )

    comp_colors = [style["secondary"], style["accent"], style["tertiary"]]
    for idx_c, (_ck, clabel, _cr, cmarg, cwhite) in enumerate(bundle["comparators"]):
        ccol = comp_colors[idx_c % len(comp_colors)]
        ax_marg.scatter(
            z,
            cmarg,
            s=24,
            marker="x",
            color=ccol,
            linewidths=1.2,
            label=clabel,
            zorder=3,
        )
        ax_white.scatter(
            idx,
            cwhite,
            s=24,
            marker="x",
            color=ccol,
            linewidths=1.2,
            label=clabel,
            zorder=3,
        )

    ax_white.vlines(idx, 0.0, white_p, color=style["primary"], alpha=0.55, lw=1.2, zorder=3)
    ax_white.scatter(
        idx,
        white_p,
        s=36,
        color=style["primary"],
        edgecolor=style["text"],
        linewidth=0.6,
        label=BRANCH_PRESETS[fit_result.primary.branch].label,
        zorder=4,
    )

    all_marg = [np.abs(marg_p)] + [
        np.abs(cmarg) for _ck, _cl, _cr, cmarg, _cw in bundle["comparators"]
    ]
    all_white = [np.abs(white_p)] + [
        np.abs(cwhite) for _ck, _cl, _cr, _cm, cwhite in bundle["comparators"]
    ]
    max_marg = max(
        (float(np.nanmax(a)) for a in all_marg if a.size and np.any(np.isfinite(a))),
        default=0.0,
    )
    max_white = max(
        (float(np.nanmax(a)) for a in all_white if a.size and np.any(np.isfinite(a))),
        default=0.0,
    )
    y_lim_m = max(2.6, 1.18 * max_marg)
    y_lim_w = max(2.95, 1.32 * max_white)
    ax_marg.set_ylim(-y_lim_m, y_lim_m)
    ax_white.set_ylim(-y_lim_w, y_lim_w)
    ax_marg.set_xlabel("Redshift $z$")
    ax_marg.set_ylabel(r"Marginal pull $r_i / \sigma_i$")
    ax_marg.set_title("Marginal Residuals Normalized by Diagonal Uncertainty")
    ax_marg.legend(loc="best", ncol=3, frameon=True)

    chi2_sum = float(np.dot(white_p, white_p))
    stats_text = (
        f"Σ uᵢ² = {chi2_sum:.3f}  |  mean = {np.mean(white_p):+.2f}  |  "
        f"std = {np.std(white_p):.2f}  |  max|uᵢ| = {np.max(np.abs(white_p)):.2f}"
    )
    ax_white.text(
        0.015,
        0.955,
        stats_text,
        transform=ax_white.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        color=style["text"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": style["bg"], "edgecolor": style["spine"], "alpha": 0.85},
    )
    ax_white.set_xlabel("Datum index $i$")
    ax_white.set_ylabel(r"Whitened pull $u_i = (L^{-1} r)_i$")
    ax_white.set_title("Cholesky-Whitened Orthogonal Pulls")
    ax_white.legend(loc="lower right", frameon=True)
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.11, top=top - 0.04)
    return fig


def _render_corr(
    fit_result: FitResult,
    dataset: GaussianDataset | TabulatedGridDataset | JointDataset,
    style: dict[str, Any],
    audit_stamp: str | None,
) -> Figure:
    bundle, grids = _extract_gaussian_bundle(fit_result, dataset)
    if bundle is None:
        fig = _new_figure((7.6, 5.4), style)
        top = _decorate_figure(fig, fit_result, dataset, style, "Likelihood Grid", audit_stamp=audit_stamp)
        ax = fig.add_subplot(111)
        _plot_tabulated_grid(ax, fig, grids[0], style, note=" — no Gaussian R_ij matrix")
        fig.subplots_adjust(left=0.12, right=0.92, bottom=0.15, top=top - 0.05)
        return fig

    g_list: list[GaussianDataset] = bundle["gaussian_datasets"]
    n = int(bundle["z"].shape[0])
    if len(g_list) == 1:
        corr = data_correlation_matrix(g_list[0])
    else:
        corr = np.zeros((n, n), dtype=float)
        offset = 0
        for g in g_list:
            m = g.n_data
            corr[offset : offset + m, offset : offset + m] = data_correlation_matrix(g)
            offset += m

    fig = _new_figure((7.8, 6.8), style)
    top = _decorate_figure(fig, fit_result, dataset, style, "Data Correlation Matrix", audit_stamp=audit_stamp)
    ax = fig.add_subplot(111)
    _style_axes(ax, style, grid=False)

    im = ax.imshow(corr, vmin=-1.0, vmax=1.0, cmap=style["cmap_div"], origin="upper", aspect="equal")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"$R_{ij} = C_{ij} / (\sigma_i \sigma_j)$", color=style["text"])
    cb.ax.yaxis.set_tick_params(color=style["muted"])
    plt.setp(cb.ax.get_yticklabels(), color=style["muted"])

    if n <= 16:
        labels = [
            f"{obs.value.replace('_over_rd', '/r_d')} ({zv:.2f})"
            for obs, zv in zip(bundle["observables"], bundle["z"])
        ]
        ticks = np.arange(n)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticklabels(labels, fontsize=7.5)
        ann_size = 7.2 if n <= 10 else 6.0
        for i in range(n):
            for j in range(n):
                val = float(corr[i, j])
                txt_col = "#FFFFFF" if abs(val) >= 0.55 else "#111827"
                ax.text(
                    j,
                    i,
                    f"{val:+.2f}" if i != j else "1.00",
                    ha="center",
                    va="center",
                    fontsize=ann_size,
                    color=txt_col,
                )
    else:
        ax.set_xlabel("Datum index $j$")
        ax.set_ylabel("Datum index $i$")

    note = f" (block-diag of {len(g_list)} probes)" if len(g_list) > 1 else ""
    if grids:
        note += f"; {len(grids)} grid(s) omitted"
    ax.set_title(f"Dimensionless Covariance Correlation R_ij (N={n}){note}")
    fig.subplots_adjust(left=0.19 if n <= 16 else 0.11, right=0.88, bottom=0.19 if n <= 16 else 0.11, top=top - 0.04)
    return fig


def _default_contour_data(fit_result: FitResult, dataset: Any) -> dict[str, Any]:
    branch = fit_result.spec.branch
    if branch is Branch.FREE:
        px, py = "omega_m0", "c"
    elif branch is Branch.LCDM:
        px, py = "omega_m0", "H0"
    elif branch is Branch.W0WA:
        px, py = "w0", "wa"
    else:
        raise ValueError(
            f"No default 2D contour is defined for branch '{branch.value}'. "
            "Pass contour_data explicitly or fit an anchored 'free', 'lcdm', or 'w0wa' branch."
        )
    return profile_contour_2d(fit_result.spec, dataset, px, py, grid_size=15)


def _render_contours(
    fit_result: FitResult,
    dataset: Any,
    style: dict[str, Any],
    contour_data: dict[str, Any] | None,
    audit_stamp: str | None,
) -> Figure:
    cdata = contour_data if contour_data is not None else _default_contour_data(fit_result, dataset)
    if "delta_chi2" not in cdata or "x" not in cdata:
        raise ValueError("contour_data must contain at least 'x' and 'delta_chi2'.")

    x = np.asarray(cdata["x"], dtype=float)
    dchi2 = np.asarray(cdata["delta_chi2"], dtype=float)
    param_x = str(cdata.get("param_x", "x"))
    best_fit = cdata.get("best_fit", {}) or {}

    fig = _new_figure((7.6, 6.0), style)
    top = _decorate_figure(fig, fit_result, dataset, style, "Profile Likelihood Contours", audit_stamp=audit_stamp)
    ax = fig.add_subplot(111)
    _style_axes(ax, style)

    if dchi2.ndim == 1:
        if x.ndim != 1 or dchi2.shape[0] != x.shape[0]:
            raise ValueError("1D contour_data requires matching 1D 'x' and 'delta_chi2'.")
        if not np.any(np.isfinite(dchi2)):
            raise ValueError("contour_data['delta_chi2'] contains no finite values.")
        ax.plot(x, dchi2, color=style["primary"], lw=2.2, label=r"Profile $\Delta\chi^2$")
        ax.axhline(1.0, color=style["band_1s"], ls="--", lw=1.2, label=r"$1\sigma$ ($\Delta\chi^2 = 1.00$)")
        ax.axhline(4.0, color=style["band_2s"], ls=":", lw=1.2, label=r"$2\sigma$ ($\Delta\chi^2 = 4.00$)")
        if param_x in best_fit and best_fit[param_x] is not None:
            bx = float(best_fit[param_x])
            ax.axvline(bx, color=style["primary"], ls="-.", lw=1.0, alpha=0.8)
            ax.scatter([bx], [0.0], marker="*", s=120, color=style["primary"], edgecolor=style["text"], zorder=5, label="Best fit")
        if param_x == "c":
            ax.axvline(C_THEORY_REGISTERED, color=style["tertiary"], ls="--", lw=1.2, label=r"$c = \pi^2/4$")
        ax.set_xlabel(_PARAM_LABELS.get(param_x, param_x))
        ax.set_ylabel(r"$\Delta\chi^2$")
        ax.set_title(f"1D Profile Likelihood: {param_x}")
        ax.legend(loc="best", frameon=True)
        fig.subplots_adjust(left=0.12, right=0.95, bottom=0.14, top=top - 0.04)
        return fig

    if dchi2.ndim != 2 or "y" not in cdata:
        raise ValueError("2D contour_data requires 'x', 'y', and a 2D 'delta_chi2' array.")
    y = np.asarray(cdata["y"], dtype=float)
    param_y = str(cdata.get("param_y", "y"))
    if dchi2.shape != (x.shape[0], y.shape[0]):
        raise ValueError(
            f"2D contour_data['delta_chi2'] has shape {dchi2.shape}, expected {(x.shape[0], y.shape[0])}."
        )
    if not np.any(np.isfinite(dchi2)):
        raise ValueError("contour_data['delta_chi2'] contains no finite values.")

    lvls = cdata.get("levels_sigma", {}) or {}
    lvl_1 = float(lvls.get("1sigma", 2.30))
    lvl_2 = float(lvls.get("2sigma", 6.17))
    z_plot = dchi2.T
    z_max = float(np.nanmax(z_plot))
    z_clean = np.ma.masked_invalid(z_plot)

    ax.contourf(
        x,
        y,
        z_clean,
        levels=[0.0, lvl_2],
        colors=[style["band_2s"]],
        alpha=0.28,
    )
    ax.contourf(
        x,
        y,
        z_clean,
        levels=[0.0, lvl_1],
        colors=[style["band_1s"]],
        alpha=0.42,
    )
    line_levels = [lvl for lvl in (lvl_1, lvl_2) if lvl <= z_max + 1.0e-9]
    if line_levels:
        colors_l = [style["primary"], style["accent"]][: len(line_levels)]
        ax.contour(x, y, z_clean, levels=line_levels, colors=colors_l, linewidths=1.8)

    handles = [
        Patch(facecolor=style["band_1s"], edgecolor=style["primary"], alpha=0.55, label=rf"$1\sigma$ ($\Delta\chi^2 = {lvl_1:.2f}$)"),
        Patch(facecolor=style["band_2s"], edgecolor=style["accent"], alpha=0.42, label=rf"$2\sigma$ ($\Delta\chi^2 = {lvl_2:.2f}$)"),
    ]
    if (
        param_x in best_fit
        and param_y in best_fit
        and best_fit[param_x] is not None
        and best_fit[param_y] is not None
    ):
        bx = float(best_fit[param_x])
        by = float(best_fit[param_y])
        sc = ax.scatter(
            [bx],
            [by],
            marker="*",
            s=140,
            color=style["primary"],
            edgecolor=style["text"],
            linewidth=0.7,
            zorder=5,
            label="Best fit",
        )
        handles.append(sc)
    if param_y == "c":
        ln = ax.axhline(C_THEORY_REGISTERED, color=style["tertiary"], ls="--", lw=1.3, label=r"$c = \pi^2 / 4$")
        handles.append(ln)
    elif param_x == "c":
        ln = ax.axvline(C_THEORY_REGISTERED, color=style["tertiary"], ls="--", lw=1.3, label=r"$c = \pi^2 / 4$")
        handles.append(ln)

    ax.set_xlabel(_PARAM_LABELS.get(param_x, param_x))
    ax.set_ylabel(_PARAM_LABELS.get(param_y, param_y))
    ax.set_title(f"2D Confidence Contours ({param_x}, {param_y})")
    ax.legend(handles=handles, loc="best", frameon=True)
    fig.subplots_adjust(left=0.13, right=0.95, bottom=0.14, top=top - 0.04)
    return fig


def _resolve_ihd_model_for_floor(fit_result: FitResult) -> tuple[IHDModel, str]:
    if isinstance(fit_result.primary._model, IHDModel):
        return fit_result.primary._model, BRANCH_PRESETS[fit_result.primary.branch].label
    for comp in fit_result.comparisons.values():
        if isinstance(comp._model, IHDModel):
            return comp._model, f"{BRANCH_PRESETS[comp.branch].label} (comparator)"
    ref = build_model(Branch.THEORY_PLANCK, legacy_audit=fit_result.spec.legacy_audit)
    assert isinstance(ref, IHDModel)
    return ref, f"Ref: {BRANCH_PRESETS[Branch.THEORY_PLANCK].label}"


def _auto_floor_data(
    fit_result: FitResult,
    dataset: Any,
    model: IHDModel,
) -> dict[str, Any] | None:
    g_ds: GaussianDataset | None = None
    if isinstance(dataset, GaussianDataset):
        g_ds = dataset
    elif isinstance(dataset, JointDataset):
        g_candidates = [d for d in dataset.datasets if isinstance(d, GaussianDataset)]
        if len(g_candidates) == 1:
            g_ds = g_candidates[0]
    if g_ds is None:
        return None
    uniq_z = np.unique(g_ds.z)
    if uniq_z.size < 2:
        return None
    n_bins = min(4, max(2, uniq_z.size // 2))
    edges = np.quantile(g_ds.z, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if edges.size < 2:
        return None
    edges[0] = max(0.0, float(edges[0]) - 1.0e-6)
    edges[-1] = float(edges[-1]) + 1.0e-6
    r_d = (
        fit_result.primary.params.get("r_d")
        or fit_result.primary.profiled_nuisances.get("r_d_profiled")
        or fit_result.spec.fixed_r_d
    )
    wb = fit_result.primary.params.get("omega_b") or fit_result.spec.fixed_omega_b
    try:
        return floor_by_epoch(
            g_ds,
            model,
            edges.tolist(),
            r_d=None if r_d is None else float(r_d),
            omega_b=None if wb is None else float(wb),
        )
    except (ValueError, TypeError, LinAlgError, RuntimeError):
        return None


def _render_floor(
    fit_result: FitResult,
    dataset: Any,
    style: dict[str, Any],
    floor_data: dict[str, Any] | None,
    audit_stamp: str | None,
) -> Figure:
    ihd_model, model_label = _resolve_ihd_model_for_floor(fit_result)
    z_max = 2.6
    if isinstance(dataset, GaussianDataset):
        z_max = max(z_max, float(np.max(dataset.z)) * 1.12)
    elif isinstance(dataset, JointDataset):
        g_z = [float(np.max(d.z)) for d in dataset.datasets if isinstance(d, GaussianDataset)]
        if g_z:
            z_max = max(z_max, max(g_z) * 1.12)

    z_grid = np.linspace(0.0, z_max, 240)
    delta_grid = np.asarray(ihd_model.Delta(z_grid), dtype=float)
    omega_i_grid = np.asarray(ihd_model.Omega_I(z_grid), dtype=float)
    f_i_grid = np.asarray(ihd_model.F_I(z_grid), dtype=float)

    fdata = floor_data if floor_data is not None else _auto_floor_data(fit_result, dataset, ihd_model)
    band_lo, band_hi = _FLOOR_BAND
    if fdata is not None and "floor_band" in fdata:
        band_lo, band_hi = float(fdata["floor_band"][0]), float(fdata["floor_band"][1])

    fig = _new_figure((13.4, 4.7), style)
    top = _decorate_figure(fig, fit_result, dataset, style, "IHD Horizon & Floor Diagnostics", audit_stamp=audit_stamp)
    axes = fig.subplots(1, 3)
    for ax in axes:
        _style_axes(ax, style)

    # Panel 1: Delta(z)
    axes[0].plot(z_grid, delta_grid, color=style["primary"], lw=2.1, label=model_label)
    axes[0].scatter(
        [0.0],
        [ihd_model.Delta_0],
        marker="*",
        s=110,
        color=style["secondary"],
        edgecolor=style["text"],
        zorder=5,
        label=rf"$\Delta_0 = {ihd_model.Delta_0:.4f}$",
    )
    axes[0].set_xlabel("Redshift $z$")
    axes[0].set_ylabel(r"Horizon coordinate $\Delta(z)$")
    axes[0].set_title(r"$\Delta(z) = \sqrt{\alpha_I / (\alpha_I + E^2)}$")
    axes[0].legend(loc="best", frameon=True)

    # Panel 2: Omega_I(Delta)
    axes[1].plot(delta_grid, omega_i_grid, color=style["secondary"], lw=2.1, label=r"$\Omega_I(\Delta)$")
    axes[1].scatter(
        [ihd_model.Delta_0],
        [ihd_model.Omega_I0],
        marker="*",
        s=110,
        color=style["primary"],
        edgecolor=style["text"],
        zorder=5,
        label=rf"Today ($\Omega_{{I,0}} = {ihd_model.Omega_I0:.4f}$)",
    )
    axes[1].set_xlabel(r"Horizon coordinate $\Delta$")
    axes[1].set_ylabel(r"Information fraction $\Omega_I(\Delta)$")
    axes[1].set_title(r"$\Omega_I(\Delta)$ Trajectory")
    axes[1].legend(loc="best", frameon=True)

    # Panel 3: rho_I(z) / eps_I with [0.978, 1.0] falsifier band
    axes[2].axhspan(
        band_lo,
        band_hi,
        color=style["floor_band"],
        alpha=0.25,
        zorder=1,
        label=f"Falsifier band [{band_lo:.3f}, {band_hi:.3f}]",
    )
    axes[2].axhline(band_lo, color=style["floor_band"], ls="--", lw=0.9, alpha=0.8)
    axes[2].axhline(band_hi, color=style["floor_band"], ls="-", lw=0.9, alpha=0.8)
    axes[2].plot(z_grid, f_i_grid, color=style["primary"], lw=2.1, label=r"IHD smooth $F_I(z)$", zorder=3)

    if fdata is not None and fdata.get("bins"):
        z_mids = np.array([float(b["z_mid"]) for b in fdata["bins"]], dtype=float)
        ratios = np.array([float(b["rho_I_over_eps_I"]) for b in fdata["bins"]], dtype=float)
        errs = np.array([float(b["error"]) for b in fdata["bins"]], dtype=float)
        axes[2].errorbar(
            z_mids,
            ratios,
            yerr=errs,
            fmt="o",
            ms=5.5,
            capsize=3.0,
            lw=1.3,
            color=style["accent"],
            markeredgecolor=style["text"],
            markeredgewidth=0.6,
            label=r"Binned $\rho_I / \varepsilon_I$",
            zorder=4,
        )
        y_lo = min(band_lo - 0.01, float(np.min(ratios - errs)) - 0.05, float(np.min(f_i_grid)) - 0.005)
        y_hi = max(band_hi + 0.01, float(np.max(ratios + errs)) + 0.03, float(np.max(f_i_grid)) + 0.005)
        span = y_hi - y_lo
        if span > 1.0:
            axes[2].set_ylim(max(0.5, y_lo), min(1.5, y_hi))
        else:
            axes[2].set_ylim(y_lo, y_hi)
    else:
        axes[2].set_ylim(min(band_lo - 0.015, float(np.min(f_i_grid)) - 0.008), 1.012)

    axes[2].set_xlabel("Redshift $z$")
    axes[2].set_ylabel(r"$\rho_I(z) / \varepsilon_I$")
    axes[2].set_title("Normalized Floor Ratio")
    axes[2].legend(loc="lower left", fontsize=7.8, frameon=True)

    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.18, top=top - 0.06, wspace=0.28)
    return fig


def render_plot(
    kind: str,
    fit_result: FitResult,
    dataset: GaussianDataset | TabulatedGridDataset | JointDataset,
    *,
    theme: str = "dark",
    contour_data: dict[str, Any] | None = None,
    floor_data: dict[str, Any] | None = None,
) -> Figure:
    """Render a publication-ready figure without touching global pyplot state or display servers."""
    if kind not in PLOT_KINDS:
        raise ValueError(f"Unknown plot kind {kind!r}; expected one of {PLOT_KINDS}.")
    if theme not in THEMES:
        raise ValueError(f"Unknown theme {theme!r}; expected one of {THEMES}.")

    style = _THEME_STYLES[theme]
    audit_stamp = _resolve_audit_stamp(fit_result, contour_data)

    with matplotlib.rc_context(_rc_for_theme(style)):
        if kind == "residuals":
            return _render_residuals(fit_result, dataset, style, audit_stamp)
        if kind == "pulls":
            return _render_pulls(fit_result, dataset, style, audit_stamp)
        if kind == "corr":
            return _render_corr(fit_result, dataset, style, audit_stamp)
        if kind == "contours":
            return _render_contours(fit_result, dataset, style, contour_data, audit_stamp)
        return _render_floor(fit_result, dataset, style, floor_data, audit_stamp)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)


def save_plot(
    fig: Figure,
    out_path: Path | str,
    *,
    formats: tuple[str, ...] = ("png",),
    provenance: dict[str, Any] | None = None,
) -> list[Path]:
    """Save a figure in the requested formats plus ``<stem>_provenance.json`` and close ``fig``."""
    norm_formats: list[str] = []
    for raw_fmt in formats:
        fmt = str(raw_fmt).lower().lstrip(".")
        if fmt not in _SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported plot format {raw_fmt!r}; expected one of {_SUPPORTED_FORMATS}."
            )
        if fmt not in norm_formats:
            norm_formats.append(fmt)
    if not norm_formats:
        raise ValueError("formats must contain at least one output format.")

    target = Path(out_path)
    base = target.with_suffix("") if target.suffix.lower() in _IMAGE_SUFFIXES else target
    base.parent.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    facecolor = fig.get_facecolor()
    try:
        for fmt in norm_formats:
            dest = Path(f"{base}.{fmt}")
            fig.savefig(
                dest,
                format=fmt,
                dpi=250,
                facecolor=facecolor,
                edgecolor=facecolor,
                bbox_inches="tight",
                pad_inches=0.12,
            )
            written.append(dest)

        prov_path = Path(f"{base}_provenance.json")
        payload: dict[str, Any] = dict(provenance) if provenance is not None else {}
        payload["formats"] = list(norm_formats)
        payload["dpi"] = 250
        payload["outputs"] = [str(p) for p in written]
        prov_path.write_text(json.dumps(payload, indent=2, default=_json_safe), encoding="utf-8")
        written.append(prov_path)
    finally:
        plt.close(fig)

    return written
