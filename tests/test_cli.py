"""Tests for the scriptable ihd-cosmo CLI and top-level package exports."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from ihd_cosmo.cli import main


def test_cli_explain_fit_plot_verify_and_exports(tmp_path, capsys):
    assert main(["explain", "E_z", "--branch", "frozen", "--z", "0.51"]) == 0
    assert "73.028468" in capsys.readouterr().out

    run_dir = tmp_path / "run"
    assert (
        main(
            [
                "fit",
                "--builtin",
                "desi_dr2_bao",
                "--branch",
                "free",
                "--compare",
                "lcdm,frozen",
                "--out",
                str(run_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    fit_json = run_dir / "fit_result.json"
    assert fit_json.exists() and (run_dir / "reproduce.py").exists()
    assert abs(json.loads(fit_json.read_text(encoding="utf-8"))["delta_chi2_vs_lcdm"]) < 0.5

    assert (
        main(
            [
                "plot",
                "--run",
                str(fit_json),
                "--kind",
                "residuals",
                "--theme",
                "light",
                "--format",
                "png",
                "--out",
                str(tmp_path / "fig"),
            ]
        )
        == 0
    )
    assert (tmp_path / "fig.png").exists()

    ver_dir = tmp_path / "ver"
    assert main(["verify", "--suite", "core", "--out", str(ver_dir)]) == 0
    assert (ver_dir / "SHA256SUMS.txt").exists()

    assert (
        main(
            [
                "export-camb",
                "--branch",
                "theory-planck",
                "--out",
                str(tmp_path / "w_a.txt"),
            ]
        )
        == 0
    )
    assert (tmp_path / "w_a.txt").exists()


def test_cli_explain_json_and_legacy_audit(capsys):
    rc = main(
        [
            "explain",
            "E_z",
            "--branch",
            "frozen",
            "--z",
            "0.51",
            "--legacy-audit",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["target"] == "E_z"
    assert payload["branch"] == "frozen"
    assert payload["legacy_audit"] is True
    assert payload["audit_stamp"] == "RETIRED BAND — AUDIT ONLY"
    assert payload["trace"]["z"] == pytest.approx(0.51)


def test_cli_correlate_single_and_multi_probe(tmp_path, capsys):
    corr_single = tmp_path / "corr_single"
    assert (
        main(
            [
                "correlate",
                "--builtin",
                "desi_dr2_bao",
                "--branch",
                "theory-planck",
                "--out",
                str(corr_single),
            ]
        )
        == 0
    )
    capsys.readouterr()
    single_file = corr_single / "correlations.json"
    assert single_file.exists()
    single_data = json.loads(single_file.read_text(encoding="utf-8"))
    assert "desi_dr2_bao" in single_data["probes"]
    assert len(single_data["probes"]["desi_dr2_bao"]["correlation_matrix"]) == 13
    assert "cross_probe_tension" not in single_data

    corr_multi = tmp_path / "corr_multi"
    assert (
        main(
            [
                "correlate",
                "--builtin",
                "desi_dr2_bao",
                "cc_growth_demo",
                "--branch",
                "free",
                "--out",
                str(corr_multi),
            ]
        )
        == 0
    )
    capsys.readouterr()
    multi_file = corr_multi / "correlations.json"
    assert multi_file.exists()
    multi_data = json.loads(multi_file.read_text(encoding="utf-8"))
    assert set(multi_data["probes"].keys()) == {"desi_dr2_bao", "cc_growth_demo"}
    assert "cross_probe_tension" in multi_data
    assert len(multi_data["cross_probe_tension"]["pairs"]) == 1


def test_cli_export_cobaya(tmp_path, capsys):
    cobaya_dir = tmp_path / "cobaya_out"
    assert (
        main(
            [
                "export-cobaya",
                "--branch",
                "theory-planck",
                "--builtin",
                "desi_dr2_bao",
                "--anchor",
                "bbn",
                "--out",
                str(cobaya_dir),
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert (cobaya_dir / "ihd_cobaya.yaml").exists()
    assert (cobaya_dir / "ihd_theory.py").exists()
    assert Path(out["yaml"]).name == "ihd_cobaya.yaml"

    # External --data with --cov should succeed cleanly
    mean_file = tmp_path / "bao_mean.txt"
    cov_file = tmp_path / "bao_cov.txt"
    mean_file.write_text("0.51 13.62 DM_over_rd\n", encoding="utf-8")
    cov_file.write_text("0.04\n", encoding="utf-8")
    cobaya_data_dir = tmp_path / "cobaya_data_out"
    assert (
        main(
            [
                "export-cobaya",
                "--branch",
                "free",
                "--data",
                str(mean_file),
                "--cov",
                str(cov_file),
                "--out",
                str(cobaya_data_dir),
            ]
        )
        == 0
    )
    data_out = json.loads(capsys.readouterr().out)
    assert data_out["dataset_name"] == "bao_mean"
    yaml_text = (cobaya_data_dir / "ihd_cobaya.yaml").read_text(encoding="utf-8")
    assert str(mean_file.resolve()) in yaml_text
    assert str(cov_file.resolve()) in yaml_text

    # --builtin (or omitted --data) with --cov must fail cleanly
    assert (
        main(
            [
                "export-cobaya",
                "--branch",
                "theory-planck",
                "--builtin",
                "desi_dr2_bao",
                "--cov",
                str(cov_file),
                "--out",
                str(tmp_path / "cobaya_bad"),
            ]
        )
        == 2
    )
    assert "--cov" in capsys.readouterr().err

    # Omitting both --builtin and --data defaults to desi_dr2_bao
    cobaya_def_dir = tmp_path / "cobaya_default"
    assert (
        main(
            [
                "export-cobaya",
                "--branch",
                "theory-planck",
                "--out",
                str(cobaya_def_dir),
            ]
        )
        == 0
    )
    def_out = json.loads(capsys.readouterr().out)
    assert def_out["dataset_name"] == "desi_dr2_bao"


def test_cli_external_csv_fit_and_plot_run(tmp_path, capsys):
    csv_path = tmp_path / "external_hz.csv"
    csv_path.write_text(
        "z,observable,value,sigma\n"
        "0.10,H_z,69.5,4.0\n"
        "0.40,H_z,84.0,5.0\n"
        "0.75,H_z,105.0,6.0\n"
        "1.20,H_z,138.0,8.0\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "ext_run"
    assert (
        main(
            [
                "fit",
                "--data",
                str(csv_path),
                "--probe",
                "cc",
                "--branch",
                "free",
                "--compare",
                "lcdm",
                "--out",
                str(run_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    fit_json = run_dir / "fit_result.json"
    repro_py = run_dir / "reproduce.py"
    assert fit_json.exists() and repro_py.exists()

    fit_payload = json.loads(fit_json.read_text(encoding="utf-8"))
    assert fit_payload["dataset_source"]["kind"] == "file"

    proc = subprocess.run(
        [sys.executable, str(repro_py)],
        capture_output=True,
        text=True,
        check=True,
    )
    repro_payload = json.loads(proc.stdout)
    assert repro_payload["primary"]["chi2"] == pytest.approx(
        fit_payload["primary"]["chi2"], abs=1e-10
    )

    assert (
        main(
            [
                "plot",
                "--run",
                str(fit_json),
                "--kind",
                "pulls",
                "--theme",
                "dark",
                "--format",
                "png,pdf",
                "--out",
                str(tmp_path / "ext_pulls"),
            ]
        )
        == 0
    )
    assert (tmp_path / "ext_pulls.png").exists()
    assert (tmp_path / "ext_pulls.pdf").exists()
    assert (tmp_path / "ext_pulls_provenance.json").exists()


def test_cli_error_exit_codes(tmp_path, capsys):
    # Unknown explain target -> KeyError -> non-zero exit code
    assert main(["explain", "nonexistent_target_xyz"]) == 2
    assert "nonexistent_target_xyz" in capsys.readouterr().err

    # ScaleAnchorError: anchor=cc on BAO-only dataset
    assert (
        main(
            [
                "fit",
                "--builtin",
                "desi_dr2_bao",
                "--branch",
                "free",
                "--anchor",
                "cc",
            ]
        )
        == 2
    )
    err = capsys.readouterr().err
    assert "H_Z" in err or "anchor" in err.lower()

    # ScaleAnchorError on contours for unanchored free fit
    run_dir = tmp_path / "unanchored"
    assert (
        main(
            [
                "fit",
                "--builtin",
                "desi_dr2_bao",
                "--branch",
                "free",
                "--out",
                str(run_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "plot",
                "--run",
                str(run_dir / "fit_result.json"),
                "--kind",
                "contours",
                "--out",
                str(tmp_path / "bad_contour"),
            ]
        )
        == 2
    )
    assert "anchor" in capsys.readouterr().err.lower()

    # BlockedDatasetError without --allow-blocked-audit
    assert main(["fit", "--builtin", "spt3g_d1_kk_v3.0.1"]) == 2
    assert "BLOCKED" in capsys.readouterr().err

    # CovarianceError: non-positive-definite covariance matrix
    bad_mean = tmp_path / "bad_bao.txt"
    bad_cov = tmp_path / "bad_cov.txt"
    bad_mean.write_text("0.5 13.5 DM_over_rd\n0.8 19.0 DM_over_rd\n", encoding="utf-8")
    bad_cov.write_text("1.0 2.0\n2.0 1.0\n", encoding="utf-8")
    assert (
        main(
            [
                "fit",
                "--data",
                str(bad_mean),
                "--cov",
                str(bad_cov),
                "--probe",
                "bao",
            ]
        )
        == 2
    )
    assert "positive definite" in capsys.readouterr().err.lower()


def test_cli_ui_lazy_import(monkeypatch):
    calls: list[dict[str, object]] = []
    ui_pkg = types.ModuleType("ihd_cosmo.ui")
    ui_server = types.ModuleType("ihd_cosmo.ui.server")

    def fake_run_ui(*, host: str = "127.0.0.1", port: int = 8502, open_browser: bool = True) -> None:
        calls.append({"host": host, "port": port, "open_browser": open_browser})

    ui_server.run_ui = fake_run_ui  # type: ignore[attr-defined]
    ui_pkg.server = ui_server  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ihd_cosmo.ui", ui_pkg)
    monkeypatch.setitem(sys.modules, "ihd_cosmo.ui.server", ui_server)

    assert main(["ui", "--host", "127.0.0.1", "--port", "8502", "--no-browser"]) == 0
    assert calls == [{"host": "127.0.0.1", "port": 8502, "open_browser": False}]


def test_top_level_package_exports_smoke():
    import ihd_cosmo

    expected_attrs = (
        "__version__",
        "Branch",
        "L_HBAR",
        "L_OLD",
        "AUDIT_STAMP_LEGACY",
        "IHDModel",
        "LCDMModel",
        "W0WAModel",
        "build_model",
        "explain",
        "Explanation",
        "GaussianDataset",
        "TabulatedGridDataset",
        "JointDataset",
        "Observable",
        "CovarianceError",
        "BlockedDatasetError",
        "ScaleAnchorError",
        "load_builtin",
        "load_csv",
        "load_desi_bao",
        "MatchSpec",
        "FitResult",
        "fit_dataset",
        "evaluate_likelihood",
        "data_correlation_matrix",
        "cross_probe_tension",
        "floor_by_epoch",
        "run_verification",
        "render_plot",
        "save_plot",
        "export_python_script",
        "export_camb_ppf_table",
        "export_cobaya_starter",
    )
    for attr in expected_attrs:
        assert hasattr(ihd_cosmo, attr), f"Missing top-level export: {attr}"


def test_installed_console_script_help():
    cli_bin = Path(sys.executable).with_name("ihd-cosmo")
    proc = subprocess.run(
        [str(cli_bin), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for subcmd in (
        "explain",
        "fit",
        "correlate",
        "plot",
        "verify",
        "export-camb",
        "export-cobaya",
        "ui",
    ):
        assert subcmd in proc.stdout
