"""Tests for observatory dataset schemas, fail-closed guards, loaders, and fixtures."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from ihd_cosmo.datasets.lakehouse import load_from_duckdb, load_from_postgres
from ihd_cosmo.datasets.loaders import (
    DATA_DIR,
    compute_file_sha256,
    list_builtins,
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
    GaussianDataset,
    JointDataset,
    Observable,
    TabulatedGridDataset,
    check_blocked_dataset,
)


def test_builtin_desi_dr2_and_sdss_grid_load_cleanly():
    names = {b["name"] for b in list_builtins()}
    assert {
        "desi_dr2_bao",
        "sdss_dr16_grid",
        "euclid_2027_blind",
        "cmb_planck_2018",
        "cmb_desi_app_a",
    } <= names
    desi = load_builtin("desi_dr2_bao")
    assert isinstance(desi, GaussianDataset) and len(desi.z) == 13 and desi.cov.shape == (13, 13)
    sdss = load_builtin("sdss_dr16_grid")
    chi2_in, oob_in = sdss.eval_chi2({"DV_over_rd": 4.47})
    assert np.isfinite(chi2_in) and not oob_in


def test_review_focus_covariance_asymmetry_and_non_pd():
    # Tiny float asymmetry symmetrizes with warning
    cov_asym = np.array([[1.0, 0.2], [0.2 + 1e-11, 1.0]])
    ds = GaussianDataset(
        name="asym",
        z=np.array([0.3, 0.5]),
        observables=[Observable.H_Z, Observable.H_Z],
        values=np.array([80.0, 90.0]),
        cov=cov_asym,
    )
    assert any("symmetrized" in w.lower() for w in ds.warnings)
    assert np.allclose(ds.cov, ds.cov.T, atol=0.0, rtol=0.0)
    # Non-PD matrix raises CovarianceError with min eigenvalue
    cov_bad = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(CovarianceError, match=r"-1\.0"):
        GaussianDataset(
            name="bad",
            z=np.array([0.3, 0.5]),
            observables=[Observable.H_Z, Observable.H_Z],
            values=np.array([80.0, 90.0]),
            cov=cov_bad,
        )


def test_covariance_large_asymmetry_and_tiny_negative_eig():
    cov_large_asym = np.array([[1.0, 0.2], [0.2 + 1e-6, 1.0]])
    with pytest.raises(CovarianceError, match="asymmetric"):
        GaussianDataset(
            name="large_asym",
            z=np.array([0.3, 0.5]),
            observables=[Observable.H_Z, Observable.H_Z],
            values=np.array([80.0, 90.0]),
            cov=cov_large_asym,
        )

    cov_tiny_neg = np.array([[-1e-8, 0.0], [0.0, 1.0]])
    with pytest.raises(CovarianceError, match=r"-1\.000e-08"):
        GaussianDataset(
            name="tiny_neg",
            z=np.array([0.3, 0.5]),
            observables=[Observable.H_Z, Observable.H_Z],
            values=np.array([80.0, 90.0]),
            cov=cov_tiny_neg,
        )


def test_review_focus_tabulated_grid_oob_clamps_without_nan():
    sdss = load_builtin("sdss_dr16_grid")
    chi2_oob, oob = sdss.eval_chi2({"DV_over_rd": 999.0})
    assert oob is True and np.isfinite(chi2_oob) and chi2_oob >= 0.0
    # Penalty grows monotonically further out of bounds
    chi2_far, oob_far = sdss.eval_chi2({"DV_over_rd": 1500.0})
    assert oob_far is True and chi2_far > chi2_oob


def test_review_focus_fail_closed_blocked_dataset():
    with pytest.raises(BlockedDatasetError, match="SPT-3G"):
        check_blocked_dataset("spt3g_d1_kk_v3.0.1")
    warning = check_blocked_dataset("spt3g_d1_kk_v3.0.1", allow_blocked_audit=True)
    assert "BLOCKED" in warning

    # Case/hyphen normalization also blocks
    with pytest.raises(BlockedDatasetError, match="SPT-3G"):
        check_blocked_dataset("SPT-3G_D1_kk_v3.0.1")

    # Builtin loader and dataset constructors also fail closed
    with pytest.raises(BlockedDatasetError, match="SPT-3G"):
        load_builtin("spt3g_d1_kk_v3.0.1")
    with pytest.raises(BlockedDatasetError, match="SPT-3G"):
        GaussianDataset(
            name="audit_attempt",
            dataset_id="spt3g_d1_kk_v3.0.1",
            z=np.array([0.5]),
            observables=[Observable.S8],
            values=np.array([0.8]),
            cov=np.array([[0.001]]),
        )


def test_fits_roundtrip_loader(tmp_path):
    p = tmp_path / "cc.fits"
    Table({"z": [0.2, 0.5], "H_z": [75.0, 91.0], "sigma": [4.0, 5.0]}).write(p, format="fits")
    ds = load_fits(p, observable=Observable.H_Z)
    assert len(ds.z) == 2 and np.allclose(ds.values, [75.0, 91.0])
    assert ds.sha256 == compute_file_sha256(p)
    assert np.allclose(ds.cov, np.diag([16.0, 25.0]))


def test_all_builtins_preserve_exact_name_and_dataset_id():
    expected = {
        "desi_dr2_bao",
        "sdss_dr16_grid",
        "euclid_2027_blind",
        "cmb_planck_2018",
        "cmb_desi_app_a",
        "ihd_20obj_residuals",
        "cc_growth_demo",
    }
    listed = {b["name"] for b in list_builtins()}
    assert expected == listed
    for name in sorted(expected):
        ds = load_builtin(name)
        assert ds.name == name
        assert ds.dataset_id == name
        assert ds.sha256 is not None and len(ds.sha256) == 64


def test_builtin_contents_and_provenance():
    euclid = load_builtin("euclid_2027_blind")
    assert isinstance(euclid, GaussianDataset)
    assert len(euclid.z) == 12
    assert euclid.cov.shape == (12, 12)
    assert euclid.metadata["blind_forecast"] is True
    # First bin DM-DH block has negative correlation (~ -0.412)
    assert euclid.cov[0, 1] < 0.0
    assert euclid.cov[0, 2] == 0.0

    p18 = load_builtin("cmb_planck_2018")
    assert p18.observables == [Observable.R_CMB, Observable.LA_CMB, Observable.OMEGA_B]
    assert np.allclose(p18.values, [1.7502, 301.471, 0.02236])
    assert np.isclose(p18.cov[0, 0], 0.0046**2)

    desi_cmb = load_builtin("cmb_desi_app_a")
    assert desi_cmb.observables == [
        Observable.THETA_STAR,
        Observable.OMEGA_B,
        Observable.OMEGA_BC,
    ]
    assert np.allclose(desi_cmb.values, [0.01041, 0.02223, 0.14208])

    res20 = load_builtin("ihd_20obj_residuals")
    assert len(res20.z) == 20
    assert res20.metadata["is_diagnostic_only"] is True
    assert any("placeholder" in w.lower() for w in res20.warnings)

    cc = load_builtin("cc_growth_demo")
    assert len(cc.z) == 21
    assert sum(o is Observable.H_Z for o in cc.observables) == 16
    assert sum(o is Observable.FSIGMA8 for o in cc.observables) == 5

    with pytest.raises(KeyError, match="desi_dr2_bao"):
        load_builtin("nonexistent_probe")


def test_tabulated_grid_2d_and_3d_evaluation():
    # 2D quadratic grid centered at (DM=38.0, DH=8.6)
    dm_ax = np.linspace(35.0, 41.0, 13)
    dh_ax = np.linspace(7.0, 10.0, 13)
    dm_g, dh_g = np.meshgrid(dm_ax, dh_ax, indexing="ij")
    chi2_2d = ((dm_g - 38.0) / 0.5) ** 2 + ((dh_g - 8.6) / 0.3) ** 2

    grid_2d = TabulatedGridDataset(
        name="sdss_lya_2d_test",
        z=2.334,
        observables=[Observable.DM_OVER_RD, Observable.DH_OVER_RD],
        axes=[dm_ax, dh_ax],
        chi2_grid=chi2_2d,
    )
    assert grid_2d.ndim == 2
    val0, oob0 = grid_2d.eval_chi2({"DM_over_rd": 38.0, "DH_over_rd": 8.6})
    assert not oob0 and val0 == pytest.approx(0.0, abs=1e-6)
    val1, oob1 = grid_2d.eval_chi2({"DM_over_rd": 38.5, "DH_over_rd": 8.9})
    assert not oob1 and val1 == pytest.approx(2.0, abs=1e-4)
    val_oob, oob2 = grid_2d.eval_chi2({"DM_over_rd": 50.0, "DH_over_rd": 8.6})
    assert oob2 and np.isfinite(val_oob) and val_oob > val1

    # 3D quadratic grid centered at (DM=19.0, DH=19.5, fsigma8=0.35)
    ax0 = np.linspace(17.0, 21.0, 5)
    ax1 = np.linspace(17.5, 21.5, 5)
    ax2 = np.linspace(0.2, 0.5, 5)
    g0, g1, g2 = np.meshgrid(ax0, ax1, ax2, indexing="ij")
    chi2_3d = ((g0 - 19.0) / 1.0) ** 2 + ((g1 - 19.5) / 1.0) ** 2 + ((g2 - 0.35) / 0.1) ** 2

    grid_3d = TabulatedGridDataset(
        name="sdss_elg_3d_test",
        z=0.845,
        observables=[Observable.DM_OVER_RD, Observable.DH_OVER_RD, Observable.FSIGMA8],
        axes=[ax0, ax1, ax2],
        chi2_grid=chi2_3d,
    )
    assert grid_3d.ndim == 3
    v3, oob3 = grid_3d.eval_chi2({"DM_over_rd": 19.0, "DH_over_rd": 19.5, "fsigma8": 0.35})
    assert not oob3 and v3 == pytest.approx(0.0, abs=1e-6)
    v3_off, oob3_off = grid_3d.eval_chi2({"DM_over_rd": 20.0, "DH_over_rd": 19.5, "fsigma8": 0.45})
    assert not oob3_off and v3_off == pytest.approx(2.0, abs=1e-3)
    v3_oob, oob3_flag = grid_3d.eval_chi2({"DM_over_rd": 19.0, "DH_over_rd": 19.5, "fsigma8": 2.0})
    assert oob3_flag and np.isfinite(v3_oob) and v3_oob > v3_off

    with pytest.raises(ValueError, match="finite"):
        grid_3d.eval_chi2({"DM_over_rd": float("nan"), "DH_over_rd": 19.5, "fsigma8": 0.35})
    with pytest.raises(KeyError):
        grid_3d.eval_chi2({"DM_over_rd": 19.0})
    with pytest.raises(ValueError, match="strictly increasing"):
        TabulatedGridDataset(
            name="bad_axis",
            z=0.15,
            observables=[Observable.DV_OVER_RD],
            axes=[np.array([2.0, 1.0, 3.0])],
            chi2_grid=np.array([0.0, 1.0, 2.0]),
        )


def test_csv_tsv_desi_and_tabulated_ascii_loaders(tmp_path):
    tsv_path = tmp_path / "growth.tsv"
    tsv_path.write_text(
        "# comment line\nred\tobs_val\terr\n0.3\t0.48\t0.04\n0.7\t0.44\t0.05\n",
        encoding="utf-8",
    )
    ds = load_csv(
        tsv_path,
        column_map={"z": "red", "value": "obs_val", "sigma": "err"},
        observable=Observable.FSIGMA8,
        name="custom_tsv",
    )
    assert ds.name == "custom_tsv"
    assert np.allclose(ds.z, [0.3, 0.7])
    assert np.allclose(ds.cov, np.diag([0.04**2, 0.05**2]))

    # External packed Cobaya-style covariance file
    cov_path = tmp_path / "packed.cov"
    cov_path.write_text("2\n0.0016 0.0002\n0.0002 0.0025\n", encoding="utf-8")
    ds_cov = load_csv(
        tsv_path,
        cov_path=cov_path,
        column_map={"z": "red", "value": "obs_val"},
        observable=Observable.FSIGMA8,
    )
    assert np.allclose(ds_cov.cov, [[0.0016, 0.0002], [0.0002, 0.0025]])
    assert ds_cov.metadata["cov_sha256"] == compute_file_sha256(cov_path)

    # load_desi_bao direct call matches builtin
    desi_direct = load_desi_bao(
        DATA_DIR / "desi_dr2_bao_mean.txt",
        DATA_DIR / "desi_dr2_bao_cov.txt",
        name="DESI DR2",
    )
    assert len(desi_direct.z) == 13
    assert desi_direct.eval_chi2(desi_direct.values) == pytest.approx(0.0, abs=1e-12)

    # 2D ASCII likelihood grid (DM, DH, L)
    ascii_grid = tmp_path / "lya_grid.txt"
    rows = []
    for x in np.linspace(37.0, 41.0, 5):
        for y in np.linspace(7.5, 9.5, 5):
            like = np.exp(-0.5 * ((x - 39.0) ** 2 + (y - 8.5) ** 2))
            rows.append(f"{x:.4f} {y:.4f} {like:.12e}")
    ascii_grid.write_text("\n".join(rows) + "\n", encoding="utf-8")
    g = load_tabulated_grid(ascii_grid, name="lya_ascii")
    assert g.ndim == 2
    c0, oob = g.eval_chi2({"DM_over_rd": 39.0, "DH_over_rd": 8.5})
    assert not oob and c0 == pytest.approx(0.0, abs=1e-6)


def test_joint_dataset_aggregates_deterministically():
    desi = load_builtin("desi_dr2_bao")
    sdss = load_builtin("sdss_dr16_grid")
    joint = JointDataset([desi, sdss])
    assert joint.dataset_ids == ["desi_dr2_bao", "sdss_dr16_grid"]
    assert joint.n_data == 14

    total, per_probe, any_oob = joint.eval_chi2(
        {
            "desi_dr2_bao": desi.values,
            "sdss_dr16_grid": {"DV_over_rd": 4.4657},
        }
    )
    assert set(per_probe.keys()) == {"desi_dr2_bao", "sdss_dr16_grid"}
    assert total == pytest.approx(sum(per_probe.values()))
    assert not any_oob

    with pytest.raises(ValueError, match="Duplicate"):
        JointDataset([desi, desi])


def test_data_manifest_sha256_integrity():
    manifest_path = DATA_DIR / "DATA_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, entry in manifest["files"].items():
        fpath = DATA_DIR / fname
        assert fpath.is_file(), f"Missing fixture file {fname}"
        assert compute_file_sha256(fpath) == entry["sha256"], f"SHA-256 mismatch for {fname}"
        assert fpath.stat().st_size == entry["size_bytes"]


def test_optional_lakehouse_and_parquet_import_errors_and_mocks(tmp_path, monkeypatch):
    fake_parquet = tmp_path / "sample.parquet"
    fake_parquet.write_bytes(b"placeholder")

    # Missing extras raise clear ImportError mentioning [lakehouse]
    with pytest.raises(ImportError, match="lakehouse"):
        load_parquet(fake_parquet)
    with pytest.raises(ImportError, match="lakehouse"):
        load_from_postgres("postgresql://localhost/test", "obs_table")
    with pytest.raises(ImportError, match="lakehouse"):
        load_from_duckdb(":memory:", "SELECT z, H_z, sigma FROM obs")

    # Mock pyarrow.parquet
    fake_table = types.SimpleNamespace(
        to_pydict=lambda: {"z": [0.2, 0.5], "H_z": [74.0, 92.0], "sigma": [4.0, 5.0]}
    )
    fake_pq = types.ModuleType("pyarrow.parquet")
    fake_pq.read_table = lambda _p: fake_table
    fake_pa = types.ModuleType("pyarrow")
    fake_pa.parquet = fake_pq
    monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)
    ds_pq = load_parquet(fake_parquet, observable=Observable.H_Z)
    assert len(ds_pq.z) == 2 and np.allclose(ds_pq.values, [74.0, 92.0])

    # Mock duckdb
    class _FakeDuckConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, _q):
            self.description = [("z",), ("H_z",), ("sigma",)]
            return self

        def fetchall(self):
            return [(0.3, 80.0, 5.0), (0.6, 95.0, 6.0)]

    fake_duck = types.ModuleType("duckdb")
    fake_duck.connect = lambda *_a, **_k: _FakeDuckConn()
    monkeypatch.setitem(sys.modules, "duckdb", fake_duck)
    ds_dk = load_from_duckdb(":memory:", "SELECT z, H_z, sigma FROM obs", observable=Observable.H_Z)
    assert len(ds_dk.z) == 2 and np.allclose(ds_dk.values, [80.0, 95.0])

    # Mock psycopg + SQL identifier injection guard
    class _FakePgCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, _q):
            self.description = [
                types.SimpleNamespace(name="z"),
                types.SimpleNamespace(name="H_z"),
                types.SimpleNamespace(name="sigma"),
            ]

        def fetchall(self):
            return [(0.4, 83.0, 4.5)]

    class _FakePgConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return _FakePgCursor()

    class _FakeSQL:
        def __init__(self, text):
            self.text = text

        def format(self, *args):
            return self

    fake_pg_sql = types.ModuleType("psycopg.sql")
    fake_pg_sql.SQL = _FakeSQL
    fake_pg_sql.Identifier = lambda *parts: ".".join(parts)
    fake_pg = types.ModuleType("psycopg")
    fake_pg.connect = lambda *_a, **_k: _FakePgConn()
    fake_pg.sql = fake_pg_sql
    monkeypatch.setitem(sys.modules, "psycopg", fake_pg)
    monkeypatch.setitem(sys.modules, "psycopg.sql", fake_pg_sql)

    with pytest.raises(ValueError, match="Invalid SQL table identifier"):
        load_from_postgres("postgresql://localhost/test", "obs; DROP TABLE users;--")

    ds_pg = load_from_postgres(
        "postgresql://localhost/test", "public.obs_table", observable=Observable.H_Z
    )
    assert len(ds_pg.z) == 1 and np.allclose(ds_pg.values, [83.0])


def test_csv_whitespace_headers_and_fits_hdu_bounds(tmp_path):
    csv_ws = tmp_path / "ws.csv"
    csv_ws.write_text("z, value, sigma\n0.1, 70.0, 2.0\n0.3, 82.0, 3.0\n", encoding="utf-8")
    ds = load_csv(csv_ws, observable=Observable.H_Z)
    assert len(ds.z) == 2
    assert np.allclose(ds.z, [0.1, 0.3])
    assert np.allclose(ds.values, [70.0, 82.0])
    assert np.allclose(np.diag(ds.cov), [4.0, 9.0])

    fits_path = tmp_path / "bounds.fits"
    Table({"z": [0.2], "H_z": [75.0], "sigma": [4.0]}).write(fits_path, format="fits")
    for bad_hdu in (-1, 5):
        with pytest.raises(ValueError, match="HDU index"):
            load_fits(fits_path, hdu=bad_hdu, observable=Observable.H_Z)


def test_public_metadata_contains_no_private_repo_paths():
    forbidden = (
        "analysis/desi/de_fit.py",
        "corpus/data/",
        "internal-ihd-corpus",
        "internal-ihd-cal-054",
    )
    for fname in ("DATA_MANIFEST.json", "cmb_priors.json"):
        text = (DATA_DIR / fname).read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Found private metadata token {token!r} in {fname}"
