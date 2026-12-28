"""Tests for the two-tier (core/full) verification suite and SHA-256 provenance."""

from __future__ import annotations

import hashlib
import importlib.util
import json

import pytest

from ihd_cosmo.constants import L_HBAR
from ihd_cosmo.physics.camb_backend import is_camb_available
from ihd_cosmo.verify import CheckResult, VerificationReport, run_verification


def test_core_verification_suite_passes_and_writes_sha256_bundle(tmp_path):
    rep = run_verification(suite="core", out_dir=tmp_path)
    assert isinstance(rep, VerificationReport)
    assert rep.suite == "core"
    assert rep.overall_status == "PASS"
    assert rep.skipped_count == 0
    ids = {c.check_id for c in rep.checks}
    assert {
        "IHD-CAL-016-BG",
        "IHD-CAL-017-DESI-BAO",
        "IHD-CAL-017-SDSS-GRID",
        "IHD-CAL-019-GROWTH",
        "IHD-CAL-022-SN-OFFSET",
        "IHD-CAL-036-FLOOR-BAND",
        "IHD-CAL-039-DELTA-Z0",
        "ID-EXACT-DIFF",
        "ID-FLAT-LIMIT",
        "ID-CHOLESKY-VS-INV",
    } <= ids
    assert all(isinstance(c, CheckResult) and c.status == "PASS" for c in rep.checks)
    assert all(c.backend == "pure-python" for c in rep.checks)

    report_path = tmp_path / "verification_report.json"
    sums_path = tmp_path / "SHA256SUMS.txt"
    assert report_path.exists()
    assert sums_path.exists()

    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["overall_status"] == "PASS"
    assert data["environment"]["backend_core"] == "pure-python"
    assert data["environment"]["band_constant"] == pytest.approx(L_HBAR, rel=1e-12)
    assert {
        "ihd_cosmo_version",
        "python_version",
        "numpy_version",
        "scipy_version",
        "camb_version",
        "backend_core",
        "band_constant",
    } <= set(data["environment"].keys())
    assert {
        "desi_dr2_bao_mean.txt",
        "desi_dr2_bao_cov.txt",
        "sdss_dr16_grid_fixture.json",
        "ihd_20obj_residuals.csv",
    } <= set(data["input_sha256"].keys())
    assert all(len(v) == 64 for v in data["input_sha256"].values())

    # Verify SHA256SUMS.txt matches standard `<hex>  verification_report.json` format and actual bytes
    sums_lines = sums_path.read_text(encoding="utf-8").splitlines()
    assert len(sums_lines) == 1
    expected_hex = hashlib.sha256(report_path.read_bytes()).hexdigest()
    assert sums_lines[0] == f"{expected_hex}  verification_report.json"


def test_full_verification_suite_runs_or_skips_camb_checks_gracefully():
    rep = run_verification(suite="full")
    assert rep.suite == "full"
    assert rep.overall_status == "PASS"
    camb_checks = [c for c in rep.checks if c.backend == "camb-background"]
    assert len(camb_checks) >= 2
    assert {
        "IHD-CAL-017-CMB-PRIOR",
        "IHD-CAL-021-THEORY-PLANCK",
        "IHD-CAL-054-EUCLID-2027",
    } <= {c.check_id for c in camb_checks}
    if is_camb_available():
        assert all(c.status == "PASS" for c in camb_checks)
        assert rep.skipped_count == 0
        assert rep.environment["camb_version"] is not None
    else:
        assert all(c.status == "SKIP" for c in camb_checks)
        assert rep.skipped_count == len(camb_checks)
        assert rep.environment["camb_version"] is None


def test_full_verification_suite_skips_cleanly_when_camb_absent(monkeypatch):
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: None if name == "camb" else orig_find_spec(name, package),
    )
    rep = run_verification(suite="full")
    assert rep.overall_status == "PASS"
    assert rep.environment["camb_version"] is None

    core_checks = [c for c in rep.checks if c.backend == "pure-python"]
    camb_checks = [c for c in rep.checks if c.backend == "camb-background"]
    assert len(core_checks) == 10
    assert all(c.status == "PASS" for c in core_checks)
    assert len(camb_checks) == 3
    assert all(c.status == "SKIP" and c.measured is None and c.notes for c in camb_checks)
    assert rep.skipped_count == 3


def test_invalid_verification_suite_raises_value_error():
    with pytest.raises(ValueError, match="suite"):
        run_verification(suite="unknown-tier")


def test_core_verification_never_imports_camb_and_bundle_return_paths(tmp_path):
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from ihd_cosmo.verify import run_verification; "
                "rep = run_verification('core'); "
                "assert rep.overall_status == 'PASS'; "
                "assert 'camb' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    rep = run_verification(suite="core")
    bundle = rep.write_bundle(tmp_path / "sub")
    assert set(bundle.keys()) == {"verification_report", "sha256sums"}
    assert bundle["verification_report"].name == "verification_report.json"
    assert bundle["sha256sums"].name == "SHA256SUMS.txt"
    assert bundle["verification_report"].exists() and bundle["sha256sums"].exists()


def test_full_verification_input_sha256_matches_manifest_and_fail_status(monkeypatch):
    from ihd_cosmo.datasets.loaders import DATA_DIR
    import ihd_cosmo.verify as verify_mod

    manifest = json.loads((DATA_DIR / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    rep = run_verification(suite="full")
    for fname in (
        "desi_dr2_bao_mean.txt",
        "desi_dr2_bao_cov.txt",
        "sdss_dr16_grid_fixture.json",
        "ihd_20obj_residuals.csv",
        "cmb_priors.json",
        "euclid_2027_blind.json",
    ):
        assert rep.input_sha256[fname] == manifest["files"][fname]["sha256"]

    monkeypatch.setattr(
        verify_mod,
        "_check_id_flat_limit",
        lambda: CheckResult(
            check_id="ID-FLAT-LIMIT",
            benchmark="Flat Limit",
            status="FAIL",
            measured={"max_rel_diff": 1.0},
            expected={"max_rel_diff_bound": 1e-7},
            tolerance={"rtol": 1e-7},
            backend="pure-python",
            notes="Injected failure test.",
        ),
    )
    rep_fail = run_verification(suite="core")
    assert rep_fail.overall_status == "FAIL"
    assert rep_fail.to_dict()["failed_count"] == 1


def test_cal_022_sn_offset_notes_external_catalogs():
    rep = run_verification(suite="core")
    cal22 = next(c for c in rep.checks if c.check_id == "IHD-CAL-022-SN-OFFSET")
    assert cal22.status == "PASS"
    assert "Pantheon+" in cal22.notes
    assert "Union3" in cal22.notes
    assert "DES-SN5YR" in cal22.notes
    assert "fetched externally" in cal22.notes

