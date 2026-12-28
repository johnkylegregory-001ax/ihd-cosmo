"""Tests for dual-theme publication plotting and script/CAMB/Cobaya export."""

from __future__ import annotations

import json
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest

from ihd_cosmo.analysis.fitter import MatchSpec, fit_dataset, profile_contour_2d
from ihd_cosmo.constants import AUDIT_STAMP_LEGACY, Branch
from ihd_cosmo.datasets.loaders import load_builtin, load_csv, load_desi_bao
from ihd_cosmo.datasets.schema import JointDataset
from ihd_cosmo.export import (
    export_camb_ppf_table,
    export_cobaya_starter,
    export_python_script,
)
from ihd_cosmo.physics.background import build_model
from ihd_cosmo.plotting import PLOT_KINDS, THEMES, render_plot, save_plot


def test_render_and_save_dark_and_light_plots_with_provenance(tmp_path):
    desi = load_builtin("desi_dr2_bao")
    res = fit_dataset(
        MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.FREE, compare=(Branch.LCDM,)),
        desi,
    )
    for kind, theme in (
        ("residuals", "dark"),
        ("pulls", "light"),
        ("corr", "dark"),
        ("floor", "light"),
    ):
        fig = render_plot(kind, res, desi, theme=theme)
        paths = save_plot(
            fig,
            tmp_path / f"{kind}_{theme}",
            formats=("png", "svg"),
            provenance=res.provenance,
        )
        assert any(p.suffix == ".png" and p.stat().st_size > 1000 for p in paths)
        assert any(p.suffix == ".svg" and p.stat().st_size > 500 for p in paths)
        json_paths = [p for p in paths if p.suffix == ".json"]
        assert len(json_paths) == 1
        meta = json.loads(json_paths[0].read_text(encoding="utf-8"))
        assert meta["branch"] == Branch.FREE.value
        assert meta["dataset_name"] == "desi_dr2_bao"
    assert len(plt.get_fignums()) == 0


def test_review_focus_exported_python_script_executes_and_matches_chi2(tmp_path):
    desi = load_builtin("desi_dr2_bao")
    spec = MatchSpec(
        dataset_name="desi_dr2_bao",
        branch=Branch.FREE,
        compare=(Branch.LCDM,),
    )
    res = fit_dataset(spec, desi)
    script_path = tmp_path / "repro_desi.py"
    script_path.write_text(export_python_script(spec), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert np.isclose(out["primary"]["chi2"], res.primary.chi2, atol=1e-10)
    assert np.isclose(
        out["comparisons"]["lcdm"]["chi2"],
        res.comparisons["lcdm"].chi2,
        atol=1e-10,
    )


def test_camb_ppf_and_cobaya_exports(tmp_path):
    spec = MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.THEORY_PLANCK)
    ppf = export_camb_ppf_table(build_model(Branch.THEORY_PLANCK), tmp_path / "ihd_w_a.txt")
    arr = np.loadtxt(ppf)
    assert arr.shape == (1024, 2) and np.all(np.diff(arr[:, 0]) > 0)
    assert arr[0, 0] > 0.0 and np.isclose(arr[-1, 0], 1.0)
    files = export_cobaya_starter(spec, tmp_path / "cobaya")
    assert files["yaml"].exists() and files["theory_py"].exists()
    assert "ihd_theory" in files["yaml"].read_text(encoding="utf-8")
    assert "IHDTheory" in files["theory_py"].read_text(encoding="utf-8")
    import importlib.util

    spec_mod = importlib.util.spec_from_file_location("ihd_theory_test", files["theory_py"])
    assert spec_mod is not None and spec_mod.loader is not None
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    th = mod.IHDTheory()
    state: dict = {}
    th.calculate(state)
    assert "model" in state and "derived" in state and "c" in state["derived"]


def test_render_contours_explicit_default_and_errors(tmp_path):
    desi = load_builtin("desi_dr2_bao")

    # Anchored FREE fit supports both explicit contour_data and default auto-computation
    spec_free = MatchSpec(
        dataset_name="desi_dr2_bao",
        branch=Branch.FREE,
        anchor="bbn",
        compare=(Branch.LCDM,),
    )
    res_free = fit_dataset(spec_free, desi)
    contour = profile_contour_2d(spec_free, desi, "omega_m0", "c", grid_size=7)
    fig_explicit = render_plot("contours", res_free, desi, theme="dark", contour_data=contour)
    paths = save_plot(
        fig_explicit,
        tmp_path / "contours_explicit.png",
        formats=("png", "pdf"),
        provenance=res_free.provenance,
    )
    assert any(p.suffix == ".png" and p.stat().st_size > 1000 for p in paths)
    assert any(p.suffix == ".pdf" and p.stat().st_size > 1000 for p in paths)

    # Default auto-contour on anchored FREE fit
    fig_default = render_plot("contours", res_free, desi, theme="light")
    paths_def = save_plot(fig_default, tmp_path / "contours_default", formats=("png",))
    assert any(p.suffix == ".png" and p.stat().st_size > 1000 for p in paths_def)

    # 1D contour payload
    x_1d = np.linspace(0.25, 0.35, 11)
    c1d = {
        "param_x": "omega_m0",
        "x": x_1d,
        "delta_chi2": ((x_1d - 0.30) / 0.02) ** 2,
        "best_fit": {"omega_m0": 0.30},
    }
    fig_1d = render_plot("contours", res_free, desi, theme="light", contour_data=c1d)
    paths_1d = save_plot(fig_1d, tmp_path / "contours_1d", formats=("png",))
    assert any(p.suffix == ".png" and p.stat().st_size > 1000 for p in paths_1d)

    # Fixed 0-parameter branch without contour_data must fail loudly with ValueError
    spec_fixed = MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.THEORY_PLANCK)
    res_fixed = fit_dataset(spec_fixed, desi)
    with pytest.raises(ValueError):
        render_plot("contours", res_fixed, desi, theme="dark")


def test_legacy_audit_stamp_on_figures_and_exports(tmp_path):
    desi = load_builtin("desi_dr2_bao")
    spec = MatchSpec(
        dataset_name="desi_dr2_bao",
        branch=Branch.FREE,
        compare=(Branch.LCDM,),
        legacy_audit=True,
    )
    res = fit_dataset(spec, desi)
    assert res.provenance["audit_stamp"] == AUDIT_STAMP_LEGACY

    fig = render_plot("residuals", res, desi, theme="dark")
    assert any(AUDIT_STAMP_LEGACY in t.get_text() for t in fig.texts)
    paths = save_plot(
        fig,
        tmp_path / "legacy_residuals",
        formats=("png", "pdf"),
        provenance=res.provenance,
    )
    assert any(p.suffix == ".pdf" and p.stat().st_size > 1000 for p in paths)
    meta = json.loads((tmp_path / "legacy_residuals_provenance.json").read_text(encoding="utf-8"))
    assert meta["audit_stamp"] == AUDIT_STAMP_LEGACY

    script = export_python_script(spec)
    assert f"WARNING: {AUDIT_STAMP_LEGACY}" in script

    legacy_model = build_model(Branch.THEORY_PLANCK, legacy_audit=True)
    ppf = export_camb_ppf_table(legacy_model, tmp_path / "legacy_w_a.txt", n_points=64)
    header = ppf.read_text(encoding="utf-8").splitlines()[:10]
    assert any(AUDIT_STAMP_LEGACY in ln for ln in header)
    assert np.loadtxt(ppf).shape == (64, 2)

    cobaya = export_cobaya_starter(spec, tmp_path / "cobaya_legacy")
    assert AUDIT_STAMP_LEGACY in cobaya["yaml"].read_text(encoding="utf-8")
    assert AUDIT_STAMP_LEGACY in cobaya["theory_py"].read_text(encoding="utf-8")


def test_exported_script_custom_data_path_and_pdf_format(tmp_path):
    # Test custom CSV with diagonal sigma
    csv_path = tmp_path / "custom_hz.csv"
    csv_path.write_text(
        "z,observable,value,sigma\n"
        "0.1,H_z,69.0,5.0\n"
        "0.5,H_z,90.0,6.0\n"
        "1.0,H_z,120.0,8.0\n",
        encoding="utf-8",
    )
    ds = load_csv(csv_path, name="custom_hz")
    spec = MatchSpec(
        dataset_name="custom_hz",
        branch=Branch.FREE,
        compare=(Branch.LCDM,),
        data_path=str(csv_path),
    )
    res = fit_dataset(spec, ds)
    script_path = tmp_path / "repro_csv.py"
    script_path.write_text(export_python_script(spec, data_path=str(csv_path)), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert np.isclose(out["primary"]["chi2"], res.primary.chi2, atol=1e-10)

    # Also test custom DESI BAO data_path + cov_path
    mean_path = tmp_path / "bao_mean.txt"
    cov_path = tmp_path / "bao_cov.txt"
    mean_path.write_text(
        "0.51 13.62 DM_over_rd\n"
        "0.51 20.98 DH_over_rd\n"
        "0.71 16.85 DM_over_rd\n",
        encoding="utf-8",
    )
    cov_path.write_text(
        "0.04 0.01 0.00\n"
        "0.01 0.25 0.00\n"
        "0.00 0.00 0.09\n",
        encoding="utf-8",
    )
    bao_ds = load_desi_bao(mean_path, cov_path, name="custom_bao")
    bao_spec = MatchSpec(
        dataset_name="custom_bao",
        branch=Branch.THEORY_PLANCK,
        data_path=str(mean_path),
        cov_path=str(cov_path),
    )
    bao_res = fit_dataset(bao_spec, bao_ds)
    bao_script = tmp_path / "repro_bao.py"
    bao_script.write_text(
        export_python_script(bao_spec, data_path=str(mean_path), cov_path=str(cov_path)),
        encoding="utf-8",
    )
    bao_proc = subprocess.run(
        [sys.executable, str(bao_script)],
        capture_output=True,
        text=True,
        check=True,
    )
    bao_out = json.loads(bao_proc.stdout)
    assert np.isclose(bao_out["primary"]["chi2"], bao_res.primary.chi2, atol=1e-10)

    # Verify PDF save + clean plot closing
    fig = render_plot("pulls", res, ds, theme="light")
    paths = save_plot(
        fig,
        tmp_path / "custom_pulls",
        formats=("png", "pdf", "svg"),
        provenance=res.provenance,
    )
    assert {p.suffix for p in paths} == {".png", ".pdf", ".svg", ".json"}
    assert all(p.stat().st_size > 500 for p in paths)
    assert len(plt.get_fignums()) == 0


def test_render_tabulated_grid_and_joint_datasets(tmp_path):
    grid_ds = load_builtin("sdss_dr16_grid")
    res_grid = fit_dataset(
        MatchSpec(dataset_name="sdss_dr16_grid", branch=Branch.THEORY_PLANCK),
        grid_ds,
    )
    for kind in ("residuals", "pulls", "corr"):
        fig = render_plot(kind, res_grid, grid_ds, theme="dark")
        paths = save_plot(fig, tmp_path / f"grid_{kind}", formats=("png",))
        assert any(p.suffix == ".png" and p.stat().st_size > 1000 for p in paths)

    desi = load_builtin("desi_dr2_bao")
    cc = load_builtin("cc_growth_demo")
    joint = JointDataset([desi, cc])
    res_joint = fit_dataset(
        MatchSpec(dataset_name="joint_demo", branch=Branch.LCDM),
        joint,
    )
    for kind in ("residuals", "corr", "floor"):
        fig = render_plot(kind, res_joint, joint, theme="light")
        paths = save_plot(fig, tmp_path / f"joint_{kind}", formats=("png",))
        assert any(p.suffix == ".png" and p.stat().st_size > 1000 for p in paths)


def test_plotting_constants_and_validation_errors(tmp_path):
    assert PLOT_KINDS == ("residuals", "pulls", "corr", "contours", "floor")
    assert THEMES == ("dark", "light")
    desi = load_builtin("desi_dr2_bao")
    res = fit_dataset(MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.THEORY_PLANCK), desi)

    with pytest.raises(ValueError, match="kind"):
        render_plot("unknown_kind", res, desi)
    with pytest.raises(ValueError, match="theme"):
        render_plot("residuals", res, desi, theme="neon")

    fig = render_plot("corr", res, desi, theme="dark")
    with pytest.raises(ValueError, match="format"):
        save_plot(fig, tmp_path / "bad", formats=("bmp",))
    # Close properly when testing invalid format error
    paths = save_plot(fig, tmp_path / "corr_v1.0.png", formats=("png",))
    assert paths[0].name == "corr_v1.0.png"
    assert paths[1].name == "corr_v1.0_provenance.json"
