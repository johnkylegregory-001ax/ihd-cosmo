"""Reproducible standalone Python script, CAMB PPF w(a) table, and Cobaya starter exports."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ihd_cosmo.analysis.fitter import MatchSpec
from ihd_cosmo.constants import (
    AUDIT_STAMP_LEGACY,
    BRANCH_PRESETS,
    C_THEORY_REGISTERED,
    L_HBAR,
    L_OLD,
    Branch,
)
from ihd_cosmo.physics.background import IHDModel, LCDMModel, W0WAModel
from ihd_cosmo.physics.camb_backend import ihd_w_of_a_table
from ihd_cosmo.physics.observables import BackgroundModel


def _extra_loader_kwargs(
    *,
    observable: str | None = None,
    column_map: Mapping[str, str] | None = None,
) -> str:
    lines: list[str] = []
    if observable is not None:
        lines.append(f"        observable={observable!r},\n")
    if column_map:
        lines.append(f"        column_map={dict(column_map)!r},\n")
    return "".join(lines)


def _dataset_loader_snippet(
    spec: MatchSpec,
    data_path: str | None,
    cov_path: str | None,
    *,
    observable: str | None = None,
    column_map: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    if data_path is None:
        return (
            "from ihd_cosmo.datasets.loaders import load_builtin",
            (
                f"    dataset = load_builtin(\n"
                f"        {spec.dataset_name!r},\n"
                f"        allow_blocked_audit={spec.allow_blocked_audit!r},\n"
                f"    )"
            ),
        )

    rel_note = (
        "    # Place the uploaded data file(s) alongside this script (or update the path(s) below).\n"
        if not Path(data_path).is_absolute()
        else ""
    )
    extra_kw = _extra_loader_kwargs(observable=observable, column_map=column_map)
    suffix = Path(data_path).suffix.lower()
    if suffix in {".fits", ".fit", ".fts"}:
        return (
            "from ihd_cosmo.datasets.loaders import load_fits",
            (
                f"{rel_note}"
                f"    dataset = load_fits(\n"
                f"        {data_path!r},\n"
                f"        cov_path={cov_path!r},\n"
                f"{extra_kw}"
                f"        name={spec.dataset_name!r},\n"
                f"    )"
            ),
        )
    if suffix in {".parquet", ".pq"}:
        return (
            "from ihd_cosmo.datasets.loaders import load_parquet",
            (
                f"{rel_note}"
                f"    dataset = load_parquet(\n"
                f"        {data_path!r},\n"
                f"        cov_path={cov_path!r},\n"
                f"{extra_kw}"
                f"        name={spec.dataset_name!r},\n"
                f"    )"
            ),
        )
    if suffix == ".json":
        return (
            "from ihd_cosmo.datasets.loaders import load_tabulated_grid",
            (
                f"{rel_note}"
                f"    dataset = load_tabulated_grid(\n"
                f"        {data_path!r},\n"
                f"        name={spec.dataset_name!r},\n"
                f"    )"
            ),
        )
    if suffix in {".txt", ".dat"} and cov_path is not None:
        return (
            "from ihd_cosmo.datasets.loaders import load_desi_bao",
            (
                f"{rel_note}"
                f"    dataset = load_desi_bao(\n"
                f"        {data_path!r},\n"
                f"        {cov_path!r},\n"
                f"        name={spec.dataset_name!r},\n"
                f"    )"
            ),
        )
    if suffix in {".txt", ".dat"}:
        return (
            "from ihd_cosmo.datasets.loaders import load_tabulated_grid",
            (
                f"{rel_note}"
                f"    dataset = load_tabulated_grid(\n"
                f"        {data_path!r},\n"
                f"        name={spec.dataset_name!r},\n"
                f"    )"
            ),
        )
    return (
        "from ihd_cosmo.datasets.loaders import load_csv",
        (
            f"{rel_note}"
            f"    dataset = load_csv(\n"
            f"        {data_path!r},\n"
            f"        cov_path={cov_path!r},\n"
            f"{extra_kw}"
            f"        name={spec.dataset_name!r},\n"
            f"    )"
        ),
    )


def export_python_script(
    spec: MatchSpec,
    *,
    data_path: str | None = None,
    cov_path: str | None = None,
    observable: str | None = None,
    column_map: Mapping[str, str] | None = None,
) -> str:
    """Emit a clean standalone Python script that reproduces ``fit_dataset(spec, dataset)``."""
    eff_data_path = data_path if data_path is not None else spec.data_path
    eff_cov_path = cov_path if cov_path is not None else spec.cov_path
    loader_import, loader_call = _dataset_loader_snippet(
        spec,
        eff_data_path,
        eff_cov_path,
        observable=observable,
        column_map=column_map,
    )

    compare_expr = (
        "(" + ", ".join(f"Branch.{b.name}" for b in spec.compare) + ("," if len(spec.compare) == 1 else "") + ")"
        if spec.compare
        else "()"
    )
    warning_line = f"# WARNING: {AUDIT_STAMP_LEGACY}\n" if spec.legacy_audit else ""

    return (
        f'"""Standalone reproduction script for ihd-cosmo fit ({spec.dataset_name})."""\n'
        f"\n"
        f"{warning_line}"
        f"from __future__ import annotations\n"
        f"\n"
        f"import argparse\n"
        f"from pathlib import Path\n"
        f"\n"
        f"from ihd_cosmo.analysis.fitter import MatchSpec, fit_dataset\n"
        f"from ihd_cosmo.constants import Branch\n"
        f"{loader_import}\n"
        f"\n"
        f"\n"
        f"def main() -> None:\n"
        f"    parser = argparse.ArgumentParser(description='Reproduce ihd-cosmo fit.')\n"
        f"    parser.add_argument('--save-plots', type=Path, default=None, help='Optional output directory for figures.')\n"
        f"    parser.add_argument('--theme', choices=('dark', 'light'), default='dark', help='Plot theme when --save-plots is set.')\n"
        f"    args = parser.parse_args()\n"
        f"\n"
        f"    spec = MatchSpec(\n"
        f"        dataset_name={spec.dataset_name!r},\n"
        f"        branch=Branch.{spec.branch.name},\n"
        f"        compare={compare_expr},\n"
        f"        anchor={spec.anchor!r},\n"
        f"        backend={spec.backend!r},\n"
        f"        profile_nuisance={spec.profile_nuisance!r},\n"
        f"        legacy_audit={spec.legacy_audit!r},\n"
        f"        data_path={eff_data_path!r},\n"
        f"        cov_path={eff_cov_path!r},\n"
        f"        fixed_H0={spec.fixed_H0!r},\n"
        f"        fixed_r_d={spec.fixed_r_d!r},\n"
        f"        fixed_sigma8_0={spec.fixed_sigma8_0!r},\n"
        f"        fixed_omega_b={spec.fixed_omega_b!r},\n"
        f"        omega_r0={spec.omega_r0!r},\n"
        f"        allow_blocked_audit={spec.allow_blocked_audit!r},\n"
        f"    )\n"
        f"{loader_call}\n"
        f"    result = fit_dataset(spec, dataset)\n"
        f"\n"
        f"    if args.save_plots is not None:\n"
        f"        from ihd_cosmo.plotting import render_plot, save_plot\n"
        f"\n"
        f"        args.save_plots.mkdir(parents=True, exist_ok=True)\n"
        f"        for kind in ('residuals', 'pulls', 'corr', 'floor'):\n"
        f"            fig = render_plot(kind, result, dataset, theme=args.theme)\n"
        f"            save_plot(fig, args.save_plots / f'{{kind}}_{{args.theme}}', formats=('png',), provenance=result.provenance)\n"
        f"\n"
        f"    print(result.to_json())\n"
        f"\n"
        f"\n"
        f"if __name__ == '__main__':\n"
        f"    main()\n"
    )


def export_camb_ppf_table(
    model: BackgroundModel,
    out_path: Path | str,
    n_points: int = 1024,
) -> Path:
    """Export an ascending two-column ``(a, w(a))`` table compatible with CAMB DarkEnergyPPF."""
    a_vals, w_vals = ihd_w_of_a_table(model, n_points=n_points)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    header_lines: list[str] = []
    is_legacy = False
    if isinstance(model, IHDModel):
        is_legacy = bool(model.legacy_audit or model._is_legacy_band)
        if is_legacy:
            header_lines.append(f"WARNING: {AUDIT_STAMP_LEGACY}")
        if not is_legacy and math.isclose(model.L, L_HBAR, rel_tol=1e-12):
            band_label = "L_hbar"
        elif math.isclose(model.L, L_OLD, rel_tol=1e-6):
            band_label = "L_old"
        else:
            band_label = "band_constant"
        header_lines.extend(
            [
                f"ihd-cosmo CAMB DarkEnergyPPF w(a) table ({type(model).__name__})",
                f"branch={model.branch.value}",
                f"{band_label}={model.L:.12g}",
                f"alpha_I={model.alpha_I:.12g}",
                f"c={model.c:.12g}",
                f"omega_m0={model.omega_m0:.12g}",
                f"H0={model.H0:.12g}",
                f"omega_r0={model.omega_r0:.12g}",
                f"n_points={len(a_vals)}",
                "a w(a)",
            ]
        )
    elif isinstance(model, W0WAModel):
        header_lines.extend(
            [
                f"ihd-cosmo CAMB DarkEnergyPPF w(a) table ({type(model).__name__})",
                f"branch={model.branch.value}",
                f"w0={model.w0:.12g}",
                f"wa={model.wa:.12g}",
                f"omega_m0={model.omega_m0:.12g}",
                f"H0={model.H0:.12g}",
                f"omega_r0={model.omega_r0:.12g}",
                f"n_points={len(a_vals)}",
                "a w(a)",
            ]
        )
    elif isinstance(model, LCDMModel):
        header_lines.extend(
            [
                f"ihd-cosmo CAMB DarkEnergyPPF w(a) table ({type(model).__name__})",
                f"branch={model.branch.value}",
                f"omega_m0={model.omega_m0:.12g}",
                f"H0={model.H0:.12g}",
                f"omega_r0={model.omega_r0:.12g}",
                f"n_points={len(a_vals)}",
                "a w(a)",
            ]
        )

    table = np.column_stack([a_vals, w_vals])
    np.savetxt(
        dest,
        table,
        fmt="%.12e",
        header="\n".join(header_lines),
        comments="# ",
    )
    return dest


def _cobaya_params_block(spec: MatchSpec) -> str:
    preset = BRANCH_PRESETS[spec.branch]
    om_ref = preset.omega_m0 if preset.omega_m0 is not None else 0.3075
    h0_ref = spec.fixed_H0 if spec.fixed_H0 is not None else (preset.H0 if preset.H0 is not None else 67.85)
    if spec.branch is Branch.THEORY_CLOSURE:
        return (
            f"  H0:\n"
            f"    prior: {{min: 55.0, max: 85.0}}\n"
            f"    ref: {h0_ref:.6f}\n"
            f"    proposal: 0.4\n"
            f"  omega_m0:\n"
            f"    derived: true\n"
            f"  alpha_I:\n"
            f"    derived: true\n"
            f"  c:\n"
            f"    value: {C_THEORY_REGISTERED:.12f}\n"
        )
    if spec.branch is Branch.W0WA:
        return (
            f"  omega_m0:\n"
            f"    prior: {{min: 0.1, max: 0.6}}\n"
            f"    ref: {om_ref:.6f}\n"
            f"    proposal: 0.01\n"
            f"  H0:\n"
            f"    prior: {{min: 55.0, max: 85.0}}\n"
            f"    ref: {h0_ref:.6f}\n"
            f"    proposal: 0.5\n"
            f"  w0:\n"
            f"    prior: {{min: -2.5, max: 0.5}}\n"
            f"    ref: -1.0\n"
            f"    proposal: 0.05\n"
            f"  wa:\n"
            f"    prior: {{min: -4.0, max: 2.0}}\n"
            f"    ref: 0.0\n"
            f"    proposal: 0.15\n"
        )
    if spec.branch in (Branch.FROZEN, Branch.THEORY_PLANCK, Branch.THEORY_REGISTERED):
        return (
            f"  omega_m0:\n"
            f"    value: {om_ref:.12f}\n"
            f"  H0:\n"
            f"    value: {h0_ref:.12f}\n"
            f"  alpha_I:\n"
            f"    derived: true\n"
            f"  c:\n"
            f"    derived: true\n"
        )
    if spec.branch is Branch.LCDM:
        return (
            f"  omega_m0:\n"
            f"    prior: {{min: 0.1, max: 0.6}}\n"
            f"    ref: {om_ref:.6f}\n"
            f"    proposal: 0.01\n"
            f"  H0:\n"
            f"    prior: {{min: 55.0, max: 85.0}}\n"
            f"    ref: {h0_ref:.6f}\n"
            f"    proposal: 0.5\n"
        )
    return (
        f"  omega_m0:\n"
        f"    prior: {{min: 0.1, max: 0.6}}\n"
        f"    ref: {om_ref:.6f}\n"
        f"    proposal: 0.01\n"
        f"  H0:\n"
        f"    prior: {{min: 55.0, max: 85.0}}\n"
        f"    ref: {h0_ref:.6f}\n"
        f"    proposal: 0.5\n"
        f"  alpha_I:\n"
        f"    derived: true\n"
        f"  c:\n"
        f"    derived: true\n"
    )


def export_cobaya_starter(spec: MatchSpec, out_dir: Path | str) -> dict[str, Path]:
    """Generate starter ``ihd_cobaya.yaml`` and ``ihd_theory.py`` files inside ``out_dir``."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    yaml_path = dest / "ihd_cobaya.yaml"
    theory_path = dest / "ihd_theory.py"

    warning_line = f"# WARNING: {AUDIT_STAMP_LEGACY}\n" if spec.legacy_audit else ""
    band_val = L_OLD if spec.legacy_audit else L_HBAR
    data_comment = f"  # data_path: {spec.data_path}\n" if spec.data_path else ""
    cov_comment = f"  # cov_path: {spec.cov_path}\n" if spec.cov_path else ""

    yaml_text = (
        f"# Cobaya starter configuration generated by ihd-cosmo\n"
        f"{warning_line}"
        f"# dataset: {spec.dataset_name} | branch: {spec.branch.value} | anchor: {spec.anchor}\n"
        f"theory:\n"
        f"  ihd_theory.IHDTheory:\n"
        f"    branch: {spec.branch.value!r}\n"
        f"    legacy_audit: {str(spec.legacy_audit).lower()}\n"
        f"    omega_r0: {spec.omega_r0!r}\n"
        f"    # band_constant L = {band_val:.12g}\n"
        f"\n"
        f"params:\n"
        f"{_cobaya_params_block(spec)}"
        f"\n"
        f"likelihood:\n"
        f"  # Wire your Cobaya likelihood corresponding to {spec.dataset_name!r} here:\n"
        f"{data_comment}"
        f"{cov_comment}"
        f"  one: null\n"
        f"\n"
        f"sampler:\n"
        f"  mcmc:\n"
        f"    max_tries: 1000\n"
        f"    Rminus1_stop: 0.01\n"
        f"\n"
        f"output: chains/ihd_{spec.dataset_name}_{spec.branch.value}\n"
    )

    theory_text = (
        f'"""Cobaya Theory wrapper starter for ihd-cosmo ({spec.branch.value})."""\n'
        f"\n"
        f"{warning_line}"
        f"from __future__ import annotations\n"
        f"\n"
        f"from typing import Any\n"
        f"\n"
        f"import numpy as np\n"
        f"\n"
        f"from ihd_cosmo.constants import Branch\n"
        f"from ihd_cosmo.physics.background import IHDModel, build_model\n"
        f"from ihd_cosmo.physics.camb_backend import ihd_w_of_a_table\n"
        f"from ihd_cosmo.physics.observables import D_H, D_M\n"
        f"\n"
        f"try:\n"
        f"    from cobaya.theory import Theory as _BaseTheory\n"
        f"except ImportError:  # pragma: no cover - optional runtime dependency\n"
        f"    class _BaseTheory:\n"
        f'        """Fallback base class when cobaya is not installed."""\n'
        f"        def initialize(self) -> None:\n"
        f"            pass\n"
        f"\n"
        f"\n"
        f"class IHDTheory(_BaseTheory):\n"
        f'    """Minimal Cobaya-compatible Theory providing IHD background and PPF w(a) tables."""\n'
        f"\n"
        f"    branch: str = {spec.branch.value!r}\n"
        f"    legacy_audit: bool = {spec.legacy_audit!r}\n"
        f"    omega_r0: float = {spec.omega_r0!r}\n"
        f"\n"
        f"    def get_can_provide_params(self) -> list[str]:\n"
        f"        b = Branch(self.branch)\n"
        f"        if b is Branch.FREE:\n"
        f"            return ['alpha_I', 'c']\n"
        f"        if b in (\n"
        f"            Branch.FROZEN,\n"
        f"            Branch.THEORY_PLANCK,\n"
        f"            Branch.THEORY_REGISTERED,\n"
        f"            Branch.THEORY_CLOSURE,\n"
        f"        ):\n"
        f"            return ['omega_m0', 'alpha_I', 'c']\n"
        f"        return []\n"
        f"\n"
        f"    def get_requirements(self) -> dict[str, Any]:\n"
        f"        b = Branch(self.branch)\n"
        f"        if b in (Branch.FROZEN, Branch.THEORY_PLANCK, Branch.THEORY_REGISTERED):\n"
        f"            return {{}}\n"
        f"        if b is Branch.THEORY_CLOSURE:\n"
        f"            return {{'H0': None}}\n"
        f"        if b is Branch.W0WA:\n"
        f"            return {{'omega_m0': None, 'H0': None, 'w0': None, 'wa': None}}\n"
        f"        return {{'omega_m0': None, 'H0': None}}\n"
        f"\n"
        f"    def calculate(self, state: dict[str, Any], want_derived: bool = True, **params: Any) -> None:\n"
        f"        b = Branch(self.branch)\n"
        f"        if b in (Branch.FROZEN, Branch.THEORY_PLANCK, Branch.THEORY_REGISTERED):\n"
        f"            model = build_model(b, omega_r0=self.omega_r0, legacy_audit=self.legacy_audit)\n"
        f"        elif b is Branch.THEORY_CLOSURE:\n"
        f"            model = build_model(\n"
        f"                b,\n"
        f"                H0=float(params['H0']),\n"
        f"                omega_r0=self.omega_r0,\n"
        f"                legacy_audit=self.legacy_audit,\n"
        f"            )\n"
        f"        elif b is Branch.W0WA:\n"
        f"            model = build_model(\n"
        f"                b,\n"
        f"                omega_m0=float(params['omega_m0']),\n"
        f"                H0=float(params['H0']),\n"
        f"                w0=float(params['w0']),\n"
        f"                wa=float(params['wa']),\n"
        f"                omega_r0=self.omega_r0,\n"
        f"            )\n"
        f"        else:\n"
        f"            model = build_model(\n"
        f"                b,\n"
        f"                omega_m0=float(params['omega_m0']),\n"
        f"                H0=float(params['H0']),\n"
        f"                omega_r0=self.omega_r0,\n"
        f"                legacy_audit=self.legacy_audit,\n"
        f"            )\n"
        f"        state['model'] = model\n"
        f"        if want_derived:\n"
        f"            derived: dict[str, float] = {{}}\n"
        f"            if b in (\n"
        f"                Branch.FROZEN,\n"
        f"                Branch.THEORY_PLANCK,\n"
        f"                Branch.THEORY_REGISTERED,\n"
        f"                Branch.THEORY_CLOSURE,\n"
        f"            ):\n"
        f"                derived['omega_m0'] = float(model.omega_m0)\n"
        f"            if isinstance(model, IHDModel):\n"
        f"                derived['alpha_I'] = float(model.alpha_I)\n"
        f"                derived['c'] = float(model.c)\n"
        f"            state['derived'] = derived\n"
        f"\n"
        f"    def get_w_of_a_table(self, model: Any, n_points: int = 1024) -> tuple[np.ndarray, np.ndarray]:\n"
        f"        return ihd_w_of_a_table(model, n_points=n_points)\n"
        f"\n"
        f"    def get_angular_distances(self, model: Any, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:\n"
        f"        return np.asarray(D_M(model, z), dtype=float), np.asarray(D_H(model, z), dtype=float)\n"
    )

    yaml_path.write_text(yaml_text, encoding="utf-8")
    theory_path.write_text(theory_text, encoding="utf-8")
    return {"yaml": yaml_path, "theory_py": theory_path}
