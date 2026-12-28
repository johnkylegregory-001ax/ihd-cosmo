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


def test_reloaded_fit_result_pulls_match_chi2_under_bbn_and_cmb():
    from ihd_cosmo.analysis.fitter import augment_dataset_for_spec
    from ihd_cosmo.cli import _fit_result_from_dict
    from ihd_cosmo.datasets.schema import GaussianDataset, JointDataset, Observable
    from ihd_cosmo.physics.observables import distance_modulus
    from ihd_cosmo.plotting import _extract_gaussian_bundle

    desi = load_builtin("desi_dr2_bao")

    # 1. anchor='bbn' reloaded from JSON (no _evaluation cached)
    spec_bbn = MatchSpec(
        dataset_name="desi_dr2_bao",
        branch=Branch.FREE,
        compare=(Branch.THEORY_PLANCK, Branch.LCDM),
        anchor="bbn",
    )
    res_bbn = fit_dataset(spec_bbn, desi)
    reloaded_bbn, ds_bbn = _fit_result_from_dict(json.loads(res_bbn.to_json()))
    assert reloaded_bbn.primary._evaluation is None
    bundle_bbn, _ = _extract_gaussian_bundle(reloaded_bbn, ds_bbn)
    assert bundle_bbn is not None
    expected_data_chi2 = res_bbn.primary.chi2 - res_bbn.primary.per_probe_chi2.get("bbn_omega_b_prior", 0.0)
    assert float(np.sum(bundle_bbn["whitened_pulls"] ** 2)) == pytest.approx(expected_data_chi2, abs=1e-9)
    for comp_key, _label, _r, _m, cwhite in bundle_bbn["comparators"]:
        comp_sum = res_bbn.comparisons[comp_key]
        exp_c = comp_sum.chi2 - comp_sum.per_probe_chi2.get("bbn_omega_b_prior", 0.0)
        assert float(np.sum(cwhite**2)) == pytest.approx(exp_c, abs=1e-9)

    # 2. anchor='cmb' reloaded from JSON matches full 16-point chi2
    spec_cmb = MatchSpec(
        dataset_name="desi_dr2_bao",
        branch=Branch.THEORY_PLANCK,
        compare=(Branch.FROZEN, Branch.FREE),
        anchor="cmb",
    )
    res_cmb = fit_dataset(spec_cmb, desi)
    reloaded_cmb, ds_cmb = _fit_result_from_dict(json.loads(res_cmb.to_json()))
    assert len(ds_cmb.z if hasattr(ds_cmb, "z") else [p for s in ds_cmb.datasets for p in s.z]) == 16
    bundle_cmb, _ = _extract_gaussian_bundle(reloaded_cmb, ds_cmb)
    assert bundle_cmb is not None
    assert float(np.sum(bundle_cmb["whitened_pulls"] ** 2)) == pytest.approx(res_cmb.primary.chi2, abs=1e-9)
    for comp_key, _label, _r, _m, cwhite in bundle_cmb["comparators"]:
        assert float(np.sum(cwhite**2)) == pytest.approx(res_cmb.comparisons[comp_key].chi2, abs=1e-9)

    # 3. Joint BAO + SN under anchor='bbn' keeps r_d fixed while profiling delta_M
    m_tp = build_model(Branch.THEORY_PLANCK)
    z_sn = np.array([0.1, 0.4, 0.8])
    sn_ds = GaussianDataset(
        name="sn_mini",
        z=z_sn,
        observables=[Observable.MU] * len(z_sn),
        values=np.asarray(distance_modulus(m_tp, z_sn)) - 19.3,
        cov=np.eye(3) * (0.05**2),
    )
    joint = JointDataset([desi, sn_ds])
    spec_j = MatchSpec(dataset_name="joint_bao_sn", branch=Branch.THEORY_PLANCK, anchor="bbn")
    res_j = fit_dataset(spec_j, joint)
    res_j.primary._evaluation = None
    eff_j, _ = augment_dataset_for_spec(spec_j, joint)
    bundle_j, _ = _extract_gaussian_bundle(res_j, eff_j)
    assert bundle_j is not None
    assert float(np.sum(bundle_j["whitened_pulls"] ** 2)) == pytest.approx(res_j.primary.chi2, abs=1e-9)


def test_render_pulls_unclipped_comparator_and_contours_none_best_fit():
    from ihd_cosmo.datasets.schema import GaussianDataset, Observable

    # High-precision synthetic H(z) where primary fits exactly and comparator is >5 sigma off
    m_lcdm = build_model(Branch.LCDM, omega_m0=0.30, H0=68.0)
    z_s = np.array([0.2, 0.5, 0.9, 1.4])
    ds = GaussianDataset(
        name="pull_bound_test",
        z=z_s,
        observables=[Observable.H_Z] * 4,
        values=np.asarray(m_lcdm.H(z_s)),
        cov=np.eye(4) * (0.05**2),
    )
    res = fit_dataset(
        MatchSpec(dataset_name="pull_bound_test", branch=Branch.LCDM, compare=(Branch.FROZEN,)),
        ds,
    )
    fig = render_plot("pulls", res, ds, theme="dark")
    ax_marg, ax_white = fig.axes[:2]
    comp_ev = res.comparisons["frozen"]._evaluation
    assert comp_ev is not None and comp_ev.whitened_pulls is not None and comp_ev.marginal_pulls is not None
    comp_max = float(np.max(np.abs(comp_ev.whitened_pulls)))
    assert comp_max > 3.0
    assert ax_marg.get_ylim()[1] >= float(np.max(np.abs(comp_ev.marginal_pulls)))
    assert ax_white.get_ylim()[1] >= comp_max
    plt.close(fig)

    # 2D contours with None best_fit values must not crash
    x_g = np.linspace(0.25, 0.35, 5)
    y_g = np.linspace(1.8, 3.0, 5)
    xx, yy = np.meshgrid(x_g, y_g, indexing="ij")
    c2d = {
        "param_x": "omega_m0",
        "param_y": "c",
        "x": x_g,
        "y": y_g,
        "delta_chi2": ((xx - 0.30) / 0.02) ** 2 + ((yy - 2.4) / 0.3) ** 2,
        "best_fit": {"omega_m0": None, "c": 2.4},
    }
    fig_c = render_plot("contours", res, ds, theme="light", contour_data=c2d)
    assert len(fig_c.axes) >= 1
    plt.close(fig_c)


def test_cobaya_parameter_contract_and_camb_ppf_band_label(tmp_path):
    import importlib.util

    from ihd_cosmo.constants import L_HBAR, L_OLD
    from ihd_cosmo.physics.background import IHDModel

    expected_provide = {
        Branch.FREE: ["alpha_I", "c"],
        Branch.FROZEN: ["omega_m0", "alpha_I", "c"],
        Branch.THEORY_PLANCK: ["omega_m0", "alpha_I", "c"],
        Branch.THEORY_REGISTERED: ["omega_m0", "alpha_I", "c"],
        Branch.THEORY_CLOSURE: ["omega_m0", "alpha_I", "c"],
        Branch.LCDM: [],
        Branch.W0WA: [],
    }
    for branch, expected in expected_provide.items():
        out_dir = tmp_path / f"cobaya_{branch.value}"
        files = export_cobaya_starter(MatchSpec(dataset_name="desi_dr2_bao", branch=branch), out_dir)
        spec_mod = importlib.util.spec_from_file_location(f"ihd_th_{branch.name}", files["theory_py"])
        assert spec_mod is not None and spec_mod.loader is not None
        mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(mod)
        th = mod.IHDTheory()
        provide = th.get_can_provide_params()
        reqs = set(th.get_requirements().keys())
        assert provide == expected
        assert reqs.isdisjoint(provide)

    # CAMB PPF header uses L_hbar=, L_old=, or band_constant=
    p_std = export_camb_ppf_table(build_model(Branch.THEORY_PLANCK), tmp_path / "std.dat", n_points=32)
    assert f"L_hbar={L_HBAR:.12g}" in p_std.read_text(encoding="utf-8")

    p_old = export_camb_ppf_table(
        build_model(Branch.THEORY_PLANCK, legacy_audit=True), tmp_path / "old.dat", n_points=32
    )
    old_txt = p_old.read_text(encoding="utf-8")
    assert f"L_old={L_OLD:.12g}" in old_txt
    assert "L_hbar=" not in old_txt

    p_custom = export_camb_ppf_table(
        IHDModel(omega_m0=0.30, H0=68.0, L=50.0), tmp_path / "custom.dat", n_points=32
    )
    custom_txt = p_custom.read_text(encoding="utf-8")
    assert "band_constant=50" in custom_txt
    assert "L_hbar=" not in custom_txt
