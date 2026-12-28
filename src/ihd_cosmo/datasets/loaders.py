"""Observatory dataset loaders for CSV/TSV, FITS, Parquet, DESI, SDSS grids, and builtins."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

from ihd_cosmo.datasets.schema import (
    CovarianceError,
    GaussianDataset,
    JointDataset,
    Observable,
    TabulatedGridDataset,
    check_blocked_dataset,
    parse_observable,
)

DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"

_Z_CANDIDATES = ("z", "z_eff", "zeff", "redshift", "zcmb")
_OBS_CANDIDATES = ("observable", "obs", "quantity", "quant", "type")
_VAL_CANDIDATES = (
    "value",
    "val",
    "mean",
    "data",
    "y",
    "H_z",
    "Hz",
    "DM_over_rd",
    "DH_over_rd",
    "DV_over_rd",
    "mu",
    "D_L",
    "fsigma8",
    "f_sigma8",
    "S8",
)
_SIGMA_CANDIDATES = ("sigma", "err", "error", "std", "unc", "uncertainty", "sigma_tot", "yerr")


def compute_file_sha256(path: str | Path) -> str:
    """Return the lowercase SHA-256 hex digest of *path*."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_covariance_file(cov_path: str | Path, n: int) -> tuple[np.ndarray, list[str]]:
    rows = [
        [float(tok) for tok in ln.split()]
        for ln in Path(cov_path).read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not rows:
        raise CovarianceError(f"Covariance file '{cov_path}' is empty.")

    warnings: list[str] = []
    lengths = {len(r) for r in rows}
    if len(lengths) == 1 and next(iter(lengths)) > 1 and len(rows) > 1:
        return np.asarray(rows, dtype=float), warnings

    flat = np.asarray([val for r in rows for val in r], dtype=float)
    if flat.shape[0] == 1 and n == 1:
        return flat.reshape((1, 1)), warnings
    if flat.shape[0] == n:
        warnings.append(f"1D covariance file '{cov_path}' interpreted as diagonal variances.")
        return np.diag(flat), warnings
    if flat.shape[0] == n * n:
        return flat.reshape((n, n)), warnings
    if flat.shape[0] == n * n + 1 and int(round(flat[0])) == n:
        return flat[1:].reshape((n, n)), warnings
    raise CovarianceError(
        f"Covariance file '{cov_path}' with {flat.shape[0]} entries cannot be reshaped to ({n}, {n})."
    )


def _find_column(
    columns: Mapping[str, Any],
    canonical: str,
    candidates: tuple[str, ...],
    column_map: Mapping[str, str] | None,
) -> str | None:
    if column_map and canonical in column_map:
        target = column_map[canonical]
        if target not in columns:
            raise KeyError(
                f"Mapped column {target!r} for {canonical!r} not found. "
                f"Available columns: {list(columns.keys())}."
            )
        return target
    lower_map = {str(k).lower(): str(k) for k in columns}
    for cand in candidates:
        if cand in columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _decode_str_list(raw_col: Any) -> list[str]:
    out: list[str] = []
    for item in raw_col:
        if isinstance(item, (bytes, np.bytes_)):
            out.append(item.decode("utf-8").strip())
        else:
            out.append(str(item).strip())
    return out


def _table_to_gaussian_dataset(
    columns: Mapping[str, Any],
    *,
    source_name: str,
    cov_path: str | Path | None = None,
    column_map: Mapping[str, str] | None = None,
    observable: str | Observable | None = None,
    name: str | None = None,
    dataset_id: str | None = None,
    sha256: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> GaussianDataset:
    ds_name = name or source_name
    ds_id = dataset_id or ds_name

    z_col = _find_column(columns, "z", _Z_CANDIDATES, column_map)
    if z_col is None:
        raise KeyError(f"Could not find redshift column in '{ds_name}'. Columns: {list(columns)}")

    val_candidates = _VAL_CANDIDATES
    if observable is not None:
        obs_enum = parse_observable(observable)
        val_candidates = (obs_enum.value, obs_enum.name, *_VAL_CANDIDATES)
    else:
        obs_enum = None

    val_col = _find_column(columns, "value", val_candidates, column_map)
    if val_col is None:
        raise KeyError(f"Could not find value column in '{ds_name}'. Columns: {list(columns)}")

    z_arr = np.asarray(columns[z_col], dtype=float)
    val_arr = np.asarray(columns[val_col], dtype=float)
    n = z_arr.shape[0]

    obs_col = _find_column(columns, "observable", _OBS_CANDIDATES, column_map)
    if obs_col is not None:
        obs_list = [parse_observable(s) for s in _decode_str_list(columns[obs_col])]
    elif obs_enum is not None:
        obs_list = [obs_enum] * n
    else:
        obs_list = [parse_observable(val_col)] * n

    warnings: list[str] = []
    metadata: dict[str, Any] = dict(extra_metadata or {})
    if cov_path is not None:
        cov_arr, cov_warnings = _load_covariance_file(cov_path, n)
        warnings.extend(cov_warnings)
        metadata["cov_sha256"] = compute_file_sha256(cov_path)
        metadata["cov_path"] = str(cov_path)
    else:
        sigma_col = _find_column(columns, "sigma", _SIGMA_CANDIDATES, column_map)
        if sigma_col is None:
            raise CovarianceError(
                f"Dataset '{ds_name}' has neither cov_path nor a sigma/error column."
            )
        sigma_arr = np.asarray(columns[sigma_col], dtype=float)
        if sigma_arr.shape[0] != n or not np.all(np.isfinite(sigma_arr)) or np.any(sigma_arr <= 0.0):
            raise CovarianceError(
                f"Sigma column '{sigma_col}' in '{ds_name}' must contain positive finite values."
            )
        cov_arr = np.diag(sigma_arr * sigma_arr)

    return GaussianDataset(
        name=ds_name,
        dataset_id=ds_id,
        z=z_arr,
        observables=obs_list,
        values=val_arr,
        cov=cov_arr,
        sha256=sha256,
        warnings=warnings,
        metadata=metadata,
    )


def load_csv(
    path: str | Path,
    *,
    cov_path: str | Path | None = None,
    column_map: Mapping[str, str] | None = None,
    observable: str | Observable | None = None,
    name: str | None = None,
    delimiter: str | None = None,
) -> GaussianDataset:
    """Load a CSV or TSV observatory table into a :class:`GaussianDataset`."""
    fpath = Path(path)
    delim = delimiter
    if delim is None:
        delim = "\t" if fpath.suffix.lower() in {".tsv", ".tab"} else ","

    lines = [
        ln
        for ln in fpath.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"Tabular file '{fpath}' contains no data rows.")

    reader = csv.DictReader(lines, delimiter=delim)
    if reader.fieldnames is None:
        raise ValueError(f"Tabular file '{fpath}' is missing a header row.")

    header_pairs = [(col, col.strip()) for col in reader.fieldnames if col is not None]
    columns: dict[str, list[str]] = {clean: [] for _, clean in header_pairs}
    for row in reader:
        for raw_col, clean_col in header_pairs:
            columns[clean_col].append(row[raw_col])

    return _table_to_gaussian_dataset(
        columns,
        source_name=fpath.stem,
        cov_path=cov_path,
        column_map=column_map,
        observable=observable,
        name=name,
        sha256=compute_file_sha256(fpath),
        extra_metadata={"source_path": str(fpath)},
    )


def load_fits(
    path: str | Path,
    *,
    hdu: int = 1,
    cov_path: str | Path | None = None,
    column_map: Mapping[str, str] | None = None,
    observable: str | Observable | None = None,
    name: str | None = None,
) -> GaussianDataset:
    """Load an Astropy FITS table HDU into a :class:`GaussianDataset`."""
    from astropy.io import fits

    fpath = Path(path)
    hdu_idx = int(hdu)
    with fits.open(fpath) as hdul:
        n_hdus = len(hdul)
        if hdu_idx < 0 or hdu_idx >= n_hdus:
            raise ValueError(
                f"FITS HDU index {hdu_idx} out of range for '{fpath}' (valid range: 0..{n_hdus - 1})."
            )
    table = Table.read(fpath, format="fits", hdu=hdu_idx)
    columns = {col: np.asarray(table[col]) for col in table.colnames}
    return _table_to_gaussian_dataset(
        columns,
        source_name=fpath.stem,
        cov_path=cov_path,
        column_map=column_map,
        observable=observable,
        name=name,
        sha256=compute_file_sha256(fpath),
        extra_metadata={"source_path": str(fpath), "hdu": hdu_idx},
    )


def load_parquet(
    path: str | Path,
    *,
    cov_path: str | Path | None = None,
    column_map: Mapping[str, str] | None = None,
    observable: str | Observable | None = None,
    name: str | None = None,
) -> GaussianDataset:
    """Load a Parquet observatory table using optional ``pyarrow``."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Parquet loading requires optional extra 'pyarrow'. "
            "Install with: pip install 'ihd-cosmo[lakehouse]'."
        ) from exc

    fpath = Path(path)
    columns = pq.read_table(fpath).to_pydict()
    return _table_to_gaussian_dataset(
        columns,
        source_name=fpath.stem,
        cov_path=cov_path,
        column_map=column_map,
        observable=observable,
        name=name,
        sha256=compute_file_sha256(fpath),
        extra_metadata={"source_path": str(fpath)},
    )


def load_desi_bao(
    mean_path: str | Path,
    cov_path: str | Path,
    *,
    name: str = "DESI BAO",
    dataset_id: str | None = None,
) -> GaussianDataset:
    """Load a CobayaSampler-format DESI BAO mean vector and covariance matrix."""
    mpath = Path(mean_path)
    cpath = Path(cov_path)
    rows = [
        ln.split()
        for ln in mpath.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not rows:
        raise ValueError(f"DESI BAO mean file '{mpath}' is empty.")

    z_arr = np.array([float(r[0]) for r in rows], dtype=float)
    val_arr = np.array([float(r[1]) for r in rows], dtype=float)
    obs_list = [parse_observable(r[2]) for r in rows]
    cov_arr, cov_warnings = _load_covariance_file(cpath, len(rows))

    return GaussianDataset(
        name=name,
        dataset_id=dataset_id or name,
        z=z_arr,
        observables=obs_list,
        values=val_arr,
        cov=cov_arr,
        sha256=compute_file_sha256(mpath),
        warnings=cov_warnings,
        metadata={
            "mean_path": str(mpath),
            "cov_path": str(cpath),
            "cov_sha256": compute_file_sha256(cpath),
        },
    )


def _load_ascii_likelihood_grid(
    path: Path,
    *,
    name: str,
    dataset_id: str,
    z: float = 0.0,
    observables: list[Observable] | None = None,
) -> TabulatedGridDataset:
    data = np.loadtxt(path, dtype=float)
    if data.ndim != 2 or data.shape[1] not in (2, 3, 4):
        raise ValueError(
            f"ASCII grid '{path}' must have 2, 3, or 4 columns (axes + likelihood)."
        )
    ndim = data.shape[1] - 1
    if observables is None:
        default_obs = {
            1: [Observable.DV_OVER_RD],
            2: [Observable.DM_OVER_RD, Observable.DH_OVER_RD],
            3: [Observable.DM_OVER_RD, Observable.DH_OVER_RD, Observable.FSIGMA8],
        }
        obs_list = default_obs[ndim]
    else:
        obs_list = [parse_observable(o) for o in observables]

    axes = [np.unique(data[:, i]) for i in range(ndim)]
    shape = tuple(len(ax) for ax in axes)
    grid = np.full(shape, np.nan, dtype=float)
    indices = tuple(np.searchsorted(axes[i], data[:, i]) for i in range(ndim))
    likes = data[:, -1]
    l_max = float(np.max(likes))
    if not np.isfinite(l_max) or l_max <= 0.0:
        raise ValueError(f"ASCII likelihood grid '{path}' has non-positive maximum likelihood.")
    delta_chi2 = -2.0 * np.log(np.maximum(likes / l_max, 1.0e-300))
    grid[indices] = delta_chi2
    if np.isnan(grid).any():
        raise ValueError(f"ASCII likelihood grid '{path}' is incomplete (missing grid cells).")

    return TabulatedGridDataset(
        name=name,
        dataset_id=dataset_id,
        z=z,
        observables=obs_list,
        axes=axes,
        chi2_grid=grid,
        sha256=compute_file_sha256(path),
        metadata={"source_path": str(path), "format": "ascii_likelihood_grid"},
    )


def load_tabulated_grid(
    path: str | Path,
    *,
    name: str | None = None,
    dataset_id: str | None = None,
    z: float | None = None,
    observables: list[str | Observable] | None = None,
) -> TabulatedGridDataset:
    """Load a 1D/2D/3D tabulated delta-chi2 grid from JSON or SDSS-style ASCII format."""
    fpath = Path(path)
    if fpath.suffix.lower() != ".json":
        ds_name = name or fpath.stem
        return _load_ascii_likelihood_grid(
            fpath,
            name=ds_name,
            dataset_id=dataset_id or ds_name,
            z=0.0 if z is None else float(z),
            observables=observables,
        )

    payload = json.loads(fpath.read_text(encoding="utf-8"))
    ds_name = name or str(payload.get("name", fpath.stem))
    ds_id = dataset_id or str(payload.get("dataset_id", ds_name))
    obs_raw = observables if observables is not None else payload["observables"]
    axes = [np.asarray(ax, dtype=float) for ax in payload["axes"]]
    chi2_grid = np.asarray(payload["chi2"], dtype=float)
    z_val = payload["z"] if z is None else z

    return TabulatedGridDataset(
        name=ds_name,
        dataset_id=ds_id,
        z=z_val,
        observables=[parse_observable(o) for o in obs_raw],
        axes=axes,
        chi2_grid=chi2_grid,
        sha256=compute_file_sha256(fpath),
        citation=str(payload.get("citation", "")),
        metadata={
            k: v
            for k, v in payload.items()
            if k not in {"name", "dataset_id", "z", "observables", "axes", "chi2"}
        },
        oob_penalty_scale=float(payload.get("oob_penalty_scale", 100.0)),
    )


def list_builtins() -> list[dict[str, Any]]:
    """Return metadata entries for all bundled public reference datasets."""
    manifest = json.loads((DATA_DIR / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    entries: list[dict[str, Any]] = []
    for item in manifest["builtins"]:
        primary_file = item["files"][0]
        fmeta = files.get(primary_file, {})
        entries.append(
            {
                "name": item["name"],
                "kind": item["kind"],
                "files": list(item["files"]),
                "sha256": fmeta.get("sha256"),
                "evidence_class": item["evidence_class"],
                "citation": item["citation"],
                "description": item["description"],
            }
        )
    return entries


def _load_euclid_blind_fixture(name: str, fpath: Path) -> GaussianDataset:
    raw = json.loads(fpath.read_text(encoding="utf-8"))
    area_key = "full_survey"
    z_vals: list[float] = []
    obs_list: list[Observable] = []
    means: list[float] = []
    n = 3 * len(raw["bins"])
    cov = np.zeros((n, n), dtype=float)

    for idx, b in enumerate(raw["bins"]):
        z_bin = float(b["z"])
        pred = b["predicted"]
        err = b["expected_error"][area_key]
        dm = float(pred["D_M"])
        dh = float(pred["D_H"])
        fs8 = float(pred["f_sigma8"])

        s_dm = float(err["across"]) * dm
        s_dh = float(err["along"]) * dh
        rho = float(err["correlation"])
        s_fs8 = float(err["growth"]) * fs8

        i0 = 3 * idx
        z_vals.extend([z_bin, z_bin, z_bin])
        obs_list.extend([Observable.DM_OVER_RD, Observable.DH_OVER_RD, Observable.FSIGMA8])
        means.extend([dm, dh, fs8])

        cov[i0, i0] = s_dm * s_dm
        cov[i0 + 1, i0 + 1] = s_dh * s_dh
        cov[i0, i0 + 1] = rho * s_dm * s_dh
        cov[i0 + 1, i0] = rho * s_dm * s_dh
        cov[i0 + 2, i0 + 2] = s_fs8 * s_fs8

    return GaussianDataset(
        name=name,
        dataset_id=name,
        z=np.asarray(z_vals, dtype=float),
        observables=obs_list,
        values=np.asarray(means, dtype=float),
        cov=cov,
        sha256=compute_file_sha256(fpath),
        citation="IHD-CAL-054 (2026-12-25), Euclid 2027 blind forecast",
        metadata={
            "blind_forecast": True,
            "forecast_area": area_key,
            "areas": raw["areas"],
            "r_d": raw["r_d"],
            "H0": raw["H0"],
            "moving_floor": raw["moving_floor"],
            "separation_sigma": raw["separation_sigma"],
            "written": raw.get("written"),
        },
    )


def _load_ihd_20obj_fixture(name: str, fpath: Path) -> GaussianDataset:
    lines = [ln for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    reader = csv.DictReader(lines)
    objects: list[str] = []
    z_vals: list[float] = []
    h_before: list[float] = []
    h_after: list[float] = []
    dm_before: list[float] = []
    dm_after: list[float] = []
    for row in reader:
        objects.append(row["Object"])
        z_vals.append(float(row["z"]))
        h_before.append(float(row["H residual before [%]"]))
        h_after.append(float(row["H residual after [%]"]))
        dm_before.append(float(row["D_M residual before [%]"]))
        dm_after.append(float(row["D_M residual after [%]"]))

    n = len(z_vals)
    return GaussianDataset(
        name=name,
        dataset_id=name,
        z=np.asarray(z_vals, dtype=float),
        observables=[Observable.H_Z] * n,
        values=np.asarray(h_after, dtype=float),
        cov=np.eye(n, dtype=float),
        sha256=compute_file_sha256(fpath),
        citation="IHD Rev 16.1/16.3 public calibration series (20-object residuals)",
        warnings=[
            "Unit-variance placeholder covariance: ihd_20obj_residuals.csv provides "
            "diagnostic residuals without published uncertainties; do not interpret chi2 statistically."
        ],
        metadata={
            "is_diagnostic_only": True,
            "value_kind": "H_residual_after_pct",
            "objects": objects,
            "H_residual_before_pct": h_before,
            "H_residual_after_pct": h_after,
            "DM_residual_before_pct": dm_before,
            "DM_residual_after_pct": dm_after,
        },
    )


def load_builtin(
    name: str,
    *,
    allow_blocked_audit: bool = False,
) -> GaussianDataset | TabulatedGridDataset | JointDataset:
    """Load a bundled public fixture by canonical name, failing closed on blocked IDs."""
    check_blocked_dataset(name, allow_blocked_audit=allow_blocked_audit)

    if name == "desi_dr2_bao":
        return load_desi_bao(
            DATA_DIR / "desi_dr2_bao_mean.txt",
            DATA_DIR / "desi_dr2_bao_cov.txt",
            name=name,
            dataset_id=name,
        )
    if name == "sdss_dr16_grid":
        return load_tabulated_grid(
            DATA_DIR / "sdss_dr16_grid_fixture.json",
            name=name,
            dataset_id=name,
        )
    if name == "euclid_2027_blind":
        return _load_euclid_blind_fixture(name, DATA_DIR / "euclid_2027_blind.json")
    if name in {"cmb_planck_2018", "cmb_desi_app_a"}:
        fpath = DATA_DIR / "cmb_priors.json"
        payload = json.loads(fpath.read_text(encoding="utf-8"))[name]
        return GaussianDataset(
            name=name,
            dataset_id=name,
            z=np.asarray(payload["z"], dtype=float),
            observables=[parse_observable(o) for o in payload["observables"]],
            values=np.asarray(payload["values"], dtype=float),
            cov=np.asarray(payload["cov"], dtype=float),
            sha256=compute_file_sha256(fpath),
            citation=str(payload.get("citation", "")),
            metadata={
                "doi_or_arxiv": payload.get("doi_or_arxiv", ""),
                "notes": payload.get("notes", ""),
            },
        )
    if name == "ihd_20obj_residuals":
        return _load_ihd_20obj_fixture(name, DATA_DIR / "ihd_20obj_residuals.csv")
    if name == "cc_growth_demo":
        ds = load_csv(DATA_DIR / "cc_growth_demo.csv", name=name)
        ds.dataset_id = name
        ds.citation = (
            "arXiv:2609.04746 Table 1 (IHD-CAL-029); SDSS Alam et al. (2021) (IHD-CAL-025)"
        )
        return ds

    available = ", ".join(b["name"] for b in list_builtins())
    raise KeyError(f"Unknown builtin dataset {name!r}. Available builtins: {available}.")
