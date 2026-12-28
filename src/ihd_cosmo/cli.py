"""Scriptable CLI (`ihd-cosmo`) for equations, likelihood fits, correlations, plots, verification, and exports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ihd_cosmo.analysis.correlations import cross_probe_tension, data_correlation_matrix
from ihd_cosmo.analysis.fitter import (
    BranchFitSummary,
    FitResult,
    MatchSpec,
    ScaleAnchorError,
    fit_dataset,
)
from ihd_cosmo.constants import AUDIT_STAMP_LEGACY, L_HBAR, L_OLD, Branch
from ihd_cosmo.datasets.loaders import (
    load_builtin,
    load_csv,
    load_desi_bao,
    load_fits,
    load_parquet,
    load_tabulated_grid,
)
from ihd_cosmo.datasets.schema import (
    BlockedDatasetError,
    CovarianceError,
    Dataset,
    GaussianDataset,
    JointDataset,
    Observable,
)
from ihd_cosmo.explain import explain
from ihd_cosmo.export import (
    export_camb_ppf_table,
    export_cobaya_starter,
    export_python_script,
)
from ihd_cosmo.physics.background import build_model
from ihd_cosmo.physics.observables import BackgroundModel
from ihd_cosmo.plotting import PLOT_KINDS, THEMES, render_plot, save_plot
from ihd_cosmo.verify import run_verification

_BRANCH_CHOICES: tuple[str, ...] = tuple(b.value for b in Branch)
_ANCHOR_CHOICES: tuple[str, ...] = ("none", "bbn", "cmb", "cc")
_BACKEND_CHOICES: tuple[str, ...] = ("pure-python", "camb-background", "camb")
_PROBE_CHOICES: tuple[str, ...] = ("bao", "sn", "cc", "fs8", "cmb", "grid", "auto")
_CMB_PRIOR_OBSERVABLES: frozenset[Observable] = frozenset(
    {
        Observable.THETA_STAR,
        Observable.R_CMB,
        Observable.LA_CMB,
        Observable.OMEGA_B,
        Observable.OMEGA_BC,
    }
)


def _normalize_backend(raw: str) -> str:
    return "camb-background" if raw == "camb" else raw


def _parse_compare(raw: str | None) -> tuple[Branch, ...]:
    if not raw:
        return ()
    return tuple(Branch(part.strip()) for part in raw.split(",") if part.strip())


def _load_file_dataset(
    data_path: str | Path,
    *,
    cov_path: str | Path | None = None,
    probe: str = "auto",
    name: str | None = None,
) -> Dataset:
    fpath = Path(data_path)
    if not fpath.exists():
        raise FileNotFoundError(f"Dataset file not found: {fpath}")
    if cov_path is not None and not Path(cov_path).exists():
        raise FileNotFoundError(f"Covariance file not found: {cov_path}")

    obs_hint = {"cc": "H_z", "sn": "mu", "fs8": "fsigma8"}.get(probe)
    suffix = fpath.suffix.lower()

    if probe == "grid":
        return load_tabulated_grid(fpath, name=name)
    if suffix in {".fits", ".fit", ".fts"}:
        return load_fits(fpath, cov_path=cov_path, observable=obs_hint, name=name)
    if suffix in {".parquet", ".pq"}:
        return load_parquet(fpath, cov_path=cov_path, observable=obs_hint, name=name)
    if suffix == ".json":
        return load_tabulated_grid(fpath, name=name)
    if suffix in {".txt", ".dat"}:
        if cov_path is not None:
            return load_desi_bao(fpath, cov_path, name=name or fpath.stem)
        return load_tabulated_grid(fpath, name=name)
    return load_csv(fpath, cov_path=cov_path, observable=obs_hint, name=name)


def _augment_cmb_if_needed(spec: MatchSpec, dataset: Dataset | JointDataset) -> Dataset | JointDataset:
    if spec.anchor != "cmb":
        return dataset
    subs = list(dataset.datasets) if isinstance(dataset, JointDataset) else [dataset]
    obs: set[Observable] = set()
    for sub in subs:
        obs.update(sub.observables)
    if obs & _CMB_PRIOR_OBSERVABLES:
        return dataset
    cmb_ds = load_builtin("cmb_planck_2018")
    assert isinstance(cmb_ds, GaussianDataset)
    if isinstance(dataset, JointDataset):
        if cmb_ds.dataset_id in dataset.dataset_ids:
            return dataset
        return JointDataset([*dataset.datasets, cmb_ds])
    if dataset.dataset_id == cmb_ds.dataset_id:
        return dataset
    return JointDataset([dataset, cmb_ds])


def _rebuild_model_from_summary(summary_data: dict[str, Any], spec: MatchSpec) -> BackgroundModel:
    branch = Branch(summary_data["branch"])
    params = summary_data.get("params", {}) or {}
    if branch in (Branch.FROZEN, Branch.THEORY_PLANCK, Branch.THEORY_REGISTERED):
        return build_model(branch, omega_r0=spec.omega_r0, legacy_audit=spec.legacy_audit)
    if branch is Branch.THEORY_CLOSURE:
        return build_model(
            branch,
            H0=float(params["H0"]),
            omega_r0=spec.omega_r0,
            legacy_audit=spec.legacy_audit,
        )
    if branch is Branch.W0WA:
        return build_model(
            branch,
            omega_m0=float(params["omega_m0"]),
            H0=float(params["H0"]),
            w0=float(params.get("w0", -1.0)),
            wa=float(params.get("wa", 0.0)),
            omega_r0=spec.omega_r0,
        )
    return build_model(
        branch,
        omega_m0=float(params["omega_m0"]),
        H0=float(params["H0"]),
        omega_r0=spec.omega_r0,
        legacy_audit=spec.legacy_audit,
    )


def _summary_from_dict(data: dict[str, Any], spec: MatchSpec) -> BranchFitSummary:
    return BranchFitSummary(
        branch=Branch(data["branch"]),
        chi2=float(data["chi2"]),
        params=dict(data.get("params", {})),
        n_data=int(data["n_data"]),
        n_free_bg=int(data["n_free_bg"]),
        n_nuisance=int(data["n_nuisance"]),
        dof=int(data["dof"]),
        p_value=None if data.get("p_value") is None else float(data["p_value"]),
        aic=float(data["aic"]),
        bic=float(data["bic"]),
        intervals_1sigma={
            k: (float(v[0]), float(v[1]))
            for k, v in (data.get("intervals_1sigma") or {}).items()
        },
        intervals_2sigma={
            k: (float(v[0]), float(v[1]))
            for k, v in (data.get("intervals_2sigma") or {}).items()
        },
        profiled_nuisances={
            k: float(v) for k, v in (data.get("profiled_nuisances") or {}).items()
        },
        per_probe_chi2={k: float(v) for k, v in (data.get("per_probe_chi2") or {}).items()},
        warnings=list(data.get("warnings") or []),
        nuisance_mode=str(data.get("nuisance_mode", "none")),
        _model=_rebuild_model_from_summary(data, spec),
    )


def _fit_result_from_dict(raw: dict[str, Any]) -> tuple[FitResult, Dataset | JointDataset]:
    if "spec" not in raw or "primary" not in raw:
        raise ValueError("Run JSON must contain 'spec' and 'primary' fields from FitResult.")
    spec = MatchSpec.from_dict(raw["spec"])
    ds_src = raw.get("dataset_source")

    dataset: Dataset | JointDataset
    if isinstance(ds_src, dict):
        kind = ds_src.get("kind")
        if kind == "builtin":
            dataset = load_builtin(
                str(ds_src["name"]),
                allow_blocked_audit=bool(
                    ds_src.get("allow_blocked_audit", spec.allow_blocked_audit)
                ),
            )
        elif kind == "file":
            dataset = _load_file_dataset(
                ds_src["data_path"],
                cov_path=ds_src.get("cov_path"),
                probe=str(ds_src.get("probe", "auto")),
                name=ds_src.get("name", spec.dataset_name),
            )
        else:
            raise ValueError(f"Unsupported dataset_source.kind {kind!r} in run JSON.")
    elif spec.data_path is not None:
        dataset = _load_file_dataset(
            spec.data_path,
            cov_path=spec.cov_path,
            name=spec.dataset_name,
        )
    else:
        dataset = load_builtin(
            spec.dataset_name,
            allow_blocked_audit=spec.allow_blocked_audit,
        )

    eff_dataset = _augment_cmb_if_needed(spec, dataset)
    primary = _summary_from_dict(raw["primary"], spec)
    comparisons = {
        k: _summary_from_dict(v, spec) for k, v in (raw.get("comparisons") or {}).items()
    }
    delta = raw.get("delta_chi2_vs_lcdm")
    fit_result = FitResult(
        spec=spec,
        primary=primary,
        comparisons=comparisons,
        delta_chi2_vs_lcdm=None if delta is None else float(delta),
        provenance=dict(raw.get("provenance") or {}),
    )
    return fit_result, eff_dataset


def _cmd_explain(args: argparse.Namespace) -> int:
    exp = explain(
        args.target,
        branch=Branch(args.branch),
        z=args.z,
        legacy_audit=bool(args.legacy_audit),
    )
    if args.json:
        print(json.dumps(exp.to_dict(), indent=2))
    else:
        print(exp.to_markdown())
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    if args.builtin is not None and args.cov is not None:
        raise ValueError("--cov can only be used with --data, not --builtin.")

    if args.builtin is not None:
        dataset_name = str(args.builtin)
        dataset = load_builtin(
            dataset_name,
            allow_blocked_audit=bool(args.allow_blocked_audit),
        )
        data_path_str: str | None = None
        cov_path_str: str | None = None
        dataset_source: dict[str, Any] = {
            "kind": "builtin",
            "name": dataset_name,
            "allow_blocked_audit": bool(args.allow_blocked_audit),
        }
    else:
        resolved_data = str(Path(args.data).resolve())
        resolved_cov = str(Path(args.cov).resolve()) if args.cov is not None else None
        dataset = _load_file_dataset(
            resolved_data,
            cov_path=resolved_cov,
            probe=args.probe,
        )
        dataset_name = dataset.name
        data_path_str = resolved_data
        cov_path_str = resolved_cov
        dataset_source = {
            "kind": "file",
            "data_path": resolved_data,
            "cov_path": resolved_cov,
            "probe": args.probe,
            "name": dataset_name,
            "allow_blocked_audit": bool(args.allow_blocked_audit),
        }

    spec = MatchSpec(
        dataset_name=dataset_name,
        branch=Branch(args.branch),
        compare=_parse_compare(args.compare),
        anchor=args.anchor,
        backend=_normalize_backend(args.backend),
        profile_nuisance=not bool(args.no_profile),
        legacy_audit=bool(args.legacy_audit),
        data_path=data_path_str,
        cov_path=cov_path_str,
        fixed_H0=args.fixed_h0,
        fixed_r_d=args.fixed_rd,
        fixed_sigma8_0=args.fixed_sigma8,
        fixed_omega_b=args.fixed_omega_b,
        allow_blocked_audit=bool(args.allow_blocked_audit),
    )
    result = fit_dataset(spec, dataset)
    payload = result.to_dict()
    payload["dataset_source"] = dataset_source

    if args.out is not None:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "fit_result.json").write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "reproduce.py").write_text(
            export_python_script(spec),
            encoding="utf-8",
        )

    print(json.dumps(payload, indent=2))
    return 0


def _cmd_correlate(args: argparse.Namespace) -> int:
    if args.builtin is not None and args.cov is not None:
        raise ValueError("--cov can only be used with --data, not --builtin.")
    if args.data is not None and len(args.data) > 1 and args.cov is not None:
        raise ValueError(
            "--cov can only be used with a single --data file; provide sigma columns for multi-file tables."
        )

    branch = Branch(args.branch)
    backend = _normalize_backend(args.backend)
    loaded: list[tuple[str, Dataset, MatchSpec]] = []

    if args.builtin is not None:
        for bname in args.builtin:
            ds = load_builtin(
                bname,
                allow_blocked_audit=bool(args.allow_blocked_audit),
            )
            if isinstance(ds, JointDataset):
                raise ValueError(f"correlate does not accept composite JointDataset '{bname}'.")
            spec = MatchSpec(
                dataset_name=bname,
                branch=branch,
                anchor=args.anchor,
                backend=backend,
                legacy_audit=bool(args.legacy_audit),
                allow_blocked_audit=bool(args.allow_blocked_audit),
            )
            loaded.append((bname, ds, spec))
    else:
        for dpath in args.data:
            resolved_data = str(Path(dpath).resolve())
            resolved_cov = str(Path(args.cov).resolve()) if args.cov is not None else None
            ds = _load_file_dataset(
                resolved_data,
                cov_path=resolved_cov,
                probe=args.probe,
            )
            key = ds.dataset_id
            if any(existing_key == key for existing_key, _, _ in loaded):
                key = f"{key}_{len(loaded) + 1}"
            spec = MatchSpec(
                dataset_name=ds.name,
                branch=branch,
                anchor=args.anchor,
                backend=backend,
                legacy_audit=bool(args.legacy_audit),
                data_path=resolved_data,
                cov_path=resolved_cov,
                allow_blocked_audit=bool(args.allow_blocked_audit),
            )
            loaded.append((key, ds, spec))

    probes_out: dict[str, Any] = {}
    fit_results: dict[str, FitResult] = {}
    first_corr: list[list[float]] | None = None

    for key, ds, spec in loaded:
        fit_res = fit_dataset(spec, ds)
        fit_results[key] = fit_res
        if isinstance(ds, GaussianDataset):
            corr_list = data_correlation_matrix(ds).tolist()
            if first_corr is None:
                first_corr = corr_list
        else:
            corr_list = None
        probes_out[key] = {
            "dataset_id": ds.dataset_id,
            "n_data": int(ds.n_data),
            "correlation_matrix": corr_list,
            "fit": fit_res.primary.to_dict(),
        }

    is_ihd = branch not in (Branch.LCDM, Branch.W0WA)
    band_val = (L_OLD if args.legacy_audit else L_HBAR) if is_ihd else None
    payload: dict[str, Any] = {
        "branch": branch.value,
        "anchor": args.anchor,
        "backend": backend,
        "probes": probes_out,
        "provenance": {
            "branch": branch.value,
            "backend": backend,
            "band_constant": band_val,
            "legacy_audit": bool(args.legacy_audit),
            "audit_stamp": AUDIT_STAMP_LEGACY if (args.legacy_audit and is_ihd) else None,
        },
    }
    if len(loaded) == 1 and first_corr is not None:
        payload["correlation_matrix"] = first_corr
    if len(loaded) >= 2:
        payload["cross_probe_tension"] = cross_probe_tension(fit_results, param=args.param)

    if args.out is not None:
        out_path = Path(args.out)
        if out_path.suffix.lower() == ".json":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            dest = out_path
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            dest = out_path / "correlations.json"
        dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2))
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    run_path = Path(args.run)
    if not run_path.exists():
        raise FileNotFoundError(f"Run JSON file not found: {run_path}")
    raw = json.loads(run_path.read_text(encoding="utf-8"))
    fit_result, dataset = _fit_result_from_dict(raw)

    formats = tuple(fmt.strip() for fmt in args.format.split(",") if fmt.strip())
    fig = render_plot(args.kind, fit_result, dataset, theme=args.theme)
    written = save_plot(
        fig,
        args.out,
        formats=formats,
        provenance=fit_result.provenance,
    )
    print(json.dumps({"outputs": [str(p) for p in written]}, indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    report = run_verification(suite=args.suite, out_dir=args.out)
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.overall_status == "PASS" else 1


def _cmd_export_camb(args: argparse.Namespace) -> int:
    model = build_model(
        Branch(args.branch),
        H0=args.H0,
        omega_m0=args.omega_m,
        w0=args.w0,
        wa=args.wa,
        legacy_audit=bool(args.legacy_audit),
    )
    dest = export_camb_ppf_table(model, args.out, n_points=args.n_points)
    print(
        json.dumps(
            {
                "out": str(dest),
                "branch": model.branch.value,
                "n_points": int(args.n_points),
                "legacy_audit": bool(args.legacy_audit),
            },
            indent=2,
        )
    )
    return 0


def _cmd_export_cobaya(args: argparse.Namespace) -> int:
    if args.data is None and args.cov is not None:
        raise ValueError("--cov can only be used with --data, not --builtin.")
    if args.data is not None:
        dataset_name = Path(args.data).stem
        data_path_str: str | None = str(Path(args.data).resolve())
        cov_path_str: str | None = str(Path(args.cov).resolve()) if args.cov is not None else None
    else:
        dataset_name = str(args.builtin) if args.builtin is not None else "desi_dr2_bao"
        data_path_str = None
        cov_path_str = None

    spec = MatchSpec(
        dataset_name=dataset_name,
        branch=Branch(args.branch),
        anchor=args.anchor,
        legacy_audit=bool(args.legacy_audit),
        data_path=data_path_str,
        cov_path=cov_path_str,
    )
    paths = export_cobaya_starter(spec, args.out)
    print(
        json.dumps(
            {
                "yaml": str(paths["yaml"]),
                "theory_py": str(paths["theory_py"]),
                "branch": spec.branch.value,
                "dataset_name": spec.dataset_name,
            },
            indent=2,
        )
    )
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    from ihd_cosmo.ui.server import run_ui

    kwargs: dict[str, Any] = {
        "host": args.host,
        "port": args.port,
        "open_browser": not bool(args.no_browser),
    }
    if args.base_prefix:
        kwargs["base_prefix"] = args.base_prefix
    run_ui(**kwargs)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``ihd-cosmo`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="ihd-cosmo",
        description="Information Horizon Dynamics (IHD Rev 16.1/16.3) cosmology engine CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # explain
    p_explain = sub.add_parser("explain", help="Inspect equation LaTeX, symbols, provenance, and trace at z.")
    p_explain.add_argument("target", help="Equation, observable, or branch target (e.g. E_z, Delta, frozen).")
    p_explain.add_argument("--z", type=float, default=None, help="Optional redshift z for numerical evaluation trace.")
    p_explain.add_argument("--branch", choices=_BRANCH_CHOICES, default=Branch.THEORY_PLANCK.value)
    p_explain.add_argument("--legacy-audit", action="store_true", help="Evaluate with retired L_old audit stamp.")
    p_explain.add_argument("--json", action="store_true", help="Emit structured JSON instead of Markdown.")

    # fit
    p_fit = sub.add_parser("fit", help="Run exact Cholesky likelihood fit with optional comparators.")
    fit_src = p_fit.add_mutually_exclusive_group(required=True)
    fit_src.add_argument("--builtin", help="Bundled dataset name (e.g. desi_dr2_bao, sdss_dr16_grid).")
    fit_src.add_argument("--data", help="Path to external CSV/TSV, FITS, Parquet, DESI TXT, or grid file.")
    p_fit.add_argument("--cov", default=None, help="Optional covariance matrix file for --data.")
    p_fit.add_argument("--probe", choices=_PROBE_CHOICES, default="auto", help="Probe type hint for --data.")
    p_fit.add_argument("--branch", choices=_BRANCH_CHOICES, default=Branch.THEORY_PLANCK.value)
    p_fit.add_argument("--anchor", choices=_ANCHOR_CHOICES, default="none", help="Scale anchor for H0/r_d/c.")
    p_fit.add_argument("--backend", choices=_BACKEND_CHOICES, default="pure-python")
    p_fit.add_argument("--compare", default="", help="Comma-separated comparator branches (e.g. lcdm,w0wa).")
    p_fit.add_argument("--no-profile", action="store_true", help="Disable analytical nuisance profiling.")
    p_fit.add_argument("--legacy-audit", action="store_true", help="Use retired L_old band with audit stamp.")
    p_fit.add_argument("--allow-blocked-audit", action="store_true", help="Explicit override for blocked datasets.")
    p_fit.add_argument("--fixed-h0", type=float, default=None, dest="fixed_h0", help="Fixed H0 [km/s/Mpc].")
    p_fit.add_argument("--fixed-rd", type=float, default=None, dest="fixed_rd", help="Fixed sound horizon r_d [Mpc].")
    p_fit.add_argument("--fixed-omega-b", type=float, default=None, dest="fixed_omega_b", help="Fixed omega_b.")
    p_fit.add_argument("--fixed-sigma8", type=float, default=None, dest="fixed_sigma8", help="Fixed sigma8_0.")
    p_fit.add_argument("--out", default=None, help="Output directory for fit_result.json and reproduce.py.")

    # correlate
    p_corr = sub.add_parser("correlate", help="Compute data correlation matrices and cross-probe tension.")
    corr_src = p_corr.add_mutually_exclusive_group(required=True)
    corr_src.add_argument("--builtin", nargs="+", help="One or more bundled dataset names.")
    corr_src.add_argument("--data", nargs="+", help="One or more external dataset file paths.")
    p_corr.add_argument("--cov", default=None, help="Optional covariance matrix file for single --data.")
    p_corr.add_argument("--probe", choices=_PROBE_CHOICES, default="auto", help="Probe type hint for --data.")
    p_corr.add_argument("--branch", choices=_BRANCH_CHOICES, default=Branch.THEORY_PLANCK.value)
    p_corr.add_argument("--anchor", choices=_ANCHOR_CHOICES, default="none")
    p_corr.add_argument("--backend", choices=_BACKEND_CHOICES, default="pure-python")
    p_corr.add_argument("--param", default="omega_m0", help="Parameter for cross-probe tension.")
    p_corr.add_argument("--legacy-audit", action="store_true")
    p_corr.add_argument("--allow-blocked-audit", action="store_true")
    p_corr.add_argument("--out", default=None, help="Output directory (or .json file) for correlation report.")

    # plot
    p_plot = sub.add_parser("plot", help="Render publication figures from a saved fit_result.json.")
    p_plot.add_argument("--run", required=True, help="Path to fit_result.json generated by ihd-cosmo fit.")
    p_plot.add_argument("--kind", required=True, choices=PLOT_KINDS, help="Figure template kind.")
    p_plot.add_argument("--theme", choices=THEMES, default="dark", help="Visual theme.")
    p_plot.add_argument("--format", default="png", help="Comma-separated output formats (png,pdf,svg).")
    p_plot.add_argument("--out", required=True, help="Output figure path stem or filename.")

    # verify
    p_ver = sub.add_parser("verify", help="Run two-tier benchmark verification suite.")
    p_ver.add_argument("--suite", choices=("core", "full"), default="core")
    p_ver.add_argument("--out", default=None, help="Output directory for verification_report.json and SHA256SUMS.txt.")

    # export-camb
    p_camb = sub.add_parser("export-camb", help="Export ascending (a, w(a)) table for CAMB DarkEnergyPPF.")
    p_camb.add_argument("--branch", choices=_BRANCH_CHOICES, required=True)
    p_camb.add_argument("--omega-m", type=float, default=None, dest="omega_m", help="Matter density Omega_m0.")
    p_camb.add_argument("--H0", type=float, default=None, dest="H0", help="Hubble constant H0 [km/s/Mpc].")
    p_camb.add_argument("--w0", type=float, default=-1.0, help="w0 parameter (for w0wa branch).")
    p_camb.add_argument("--wa", type=float, default=0.0, help="wa parameter (for w0wa branch).")
    p_camb.add_argument("--n-points", type=int, default=1024, help="Number of table rows.")
    p_camb.add_argument("--legacy-audit", action="store_true")
    p_camb.add_argument("--out", required=True, help="Output path for (a, w(a)) table.")

    # export-cobaya
    p_cobaya = sub.add_parser("export-cobaya", help="Generate starter Cobaya YAML and IHDTheory wrapper.")
    p_cobaya.add_argument("--branch", choices=_BRANCH_CHOICES, required=True)
    cobaya_src = p_cobaya.add_mutually_exclusive_group()
    cobaya_src.add_argument("--builtin", default=None, help="Bundled dataset name (default: desi_dr2_bao).")
    cobaya_src.add_argument("--data", default=None, help="Optional external dataset path.")
    p_cobaya.add_argument("--cov", default=None, help="Optional covariance path when --data is set.")
    p_cobaya.add_argument("--anchor", choices=_ANCHOR_CHOICES, default="none")
    p_cobaya.add_argument("--legacy-audit", action="store_true")
    p_cobaya.add_argument("--out", required=True, help="Output directory for ihd_cobaya.yaml and ihd_theory.py.")

    # ui
    p_ui = sub.add_parser("ui", help="Launch offline local interactive web workbench.")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8502)
    p_ui.add_argument("--no-browser", action="store_true")
    p_ui.add_argument("--base-prefix", default="", help="Optional URL mount prefix (e.g. /cosmo).")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success and 2 on validation/domain errors."""
    parser = build_parser()
    args = parser.parse_args(argv)

    handlers = {
        "explain": _cmd_explain,
        "fit": _cmd_fit,
        "correlate": _cmd_correlate,
        "plot": _cmd_plot,
        "verify": _cmd_verify,
        "export-camb": _cmd_export_camb,
        "export-cobaya": _cmd_export_cobaya,
        "ui": _cmd_ui,
    }
    try:
        return int(handlers[args.command](args))
    except (
        CovarianceError,
        BlockedDatasetError,
        ScaleAnchorError,
        KeyError,
        ValueError,
        FileNotFoundError,
        ImportError,
    ) as exc:
        print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
