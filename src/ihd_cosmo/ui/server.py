"""Offline, prefix-mountable WSGI + stdlib HTTP workbench server (`ihd-cosmo ui`)."""

from __future__ import annotations

import base64
import binascii
import csv
import html
import io
import json
import math
import re
import tempfile
import threading
import urllib.parse
import uuid
import webbrowser
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import ihd_cosmo
from ihd_cosmo.analysis.fitter import (
    MatchSpec,
    ScaleAnchorError,
    augment_dataset_for_spec,
    fit_dataset,
    profile_contour_2d,
)
from ihd_cosmo.constants import L_HBAR, OMEGA_R_DEFAULT, Branch
from ihd_cosmo.datasets.loaders import (
    list_builtins,
    load_builtin,
    load_csv,
    load_desi_bao,
    load_fits,
    load_tabulated_grid,
)
from ihd_cosmo.datasets.schema import (
    BlockedDatasetError,
    CovarianceError,
    Dataset,
    GaussianDataset,
    JointDataset,
    TabulatedGridDataset,
)
from ihd_cosmo.explain import EXPLAIN_CATALOG, explain
from ihd_cosmo.export import export_python_script
from ihd_cosmo.physics.camb_backend import is_camb_available
from ihd_cosmo.plotting import PLOT_KINDS, THEMES, render_plot
from ihd_cosmo.verify import run_verification

STATIC_DIR: Path = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES: int = 16 * 1024 * 1024
MAX_UPLOADS: int = 32
_PLOT_LOCK = threading.Lock()

_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}
_PLOT_FORMATS: dict[str, str] = {
    "png": "image/png",
    "svg": "image/svg+xml",
    "pdf": "application/pdf",
}
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_PREFIX_RE = re.compile(r"^/[A-Za-z0-9._~/-]*$")
_DOMAIN_ERRORS = (
    ScaleAnchorError,
    CovarianceError,
    BlockedDatasetError,
    ValueError,
    KeyError,
    ImportError,
    TypeError,
    OSError,
)


@dataclass
class _UploadedEntry:
    upload_id: str
    filename: str
    name: str
    dataset: Dataset
    columns: list[str] = field(default_factory=list)
    observable: str | None = None
    column_map: dict[str, str] | None = None
    cov_filename: str | None = None


def normalize_prefix(base_prefix: str) -> str:
    """Normalize a URL mount prefix to ``''`` or ``'/segment'`` without trailing slash."""
    orig = base_prefix or ""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in orig):
        raise ValueError(f"Invalid control character in base_prefix {base_prefix!r}.")
    raw = orig.strip()
    if raw in ("", "/"):
        return ""
    if not raw.startswith("/"):
        raw = "/" + raw
    raw = raw.rstrip("/")
    if raw in ("", "/"):
        return ""
    if not _SAFE_PREFIX_RE.fullmatch(raw) or "//" in raw:
        raise ValueError(f"Invalid base_prefix {base_prefix!r}.")
    if ".." in raw.split("/"):
        raise ValueError(f"base_prefix must not contain '..': {base_prefix!r}.")
    return raw


def _sanitize_json(obj: Any) -> Any:
    """Convert numpy objects and non-finite floats into strict RFC 8259 JSON values."""
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _json_response(status: int, payload: Any) -> tuple[int, str, bytes]:
    data = json.dumps(_sanitize_json(payload), allow_nan=False).encode("utf-8")
    return status, "application/json; charset=utf-8", data


def _error_response(
    status: int,
    message: str,
    error_type: str,
    extra: dict[str, Any] | None = None,
) -> tuple[int, str, bytes]:
    body: dict[str, Any] = {"error": message, "error_type": error_type}
    if extra:
        body.update(extra)
    return _json_response(status, body)


def _safe_slug(text: str) -> str:
    cleaned = _SLUG_RE.sub("_", text.strip()).strip("._")
    return cleaned or "dataset"


def _parse_bool(raw: Any, *, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    text = str(raw).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off", ""):
        return False
    raise ValueError(f"Invalid boolean value {raw!r}.")


def _parse_optional_float(raw: Any, field_name: str) -> float | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a valid number, got {raw!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite, got {raw!r}.")
    return val


def _parse_json_object(body: bytes) -> dict[str, Any]:
    if not body or not body.strip():
        return {}
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON request body: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("JSON request body must be an object.")
    return parsed


def _parse_compare_branches(raw: Any) -> tuple[Branch, ...]:
    if raw is None or raw == "" or raw == []:
        return ()
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, list):
        items = [str(part).strip() for part in raw if str(part).strip()]
    else:
        raise ValueError("compare must be a list of branch names or comma-separated string.")
    return tuple(Branch(item) for item in items)


def _normalize_backend(raw: Any) -> str:
    text = str(raw or "pure-python").strip()
    return "camb-background" if text == "camb" else text


def _extract_tabular_columns(text: str, suffix: str, delimiter: str | None) -> list[str]:
    delim = delimiter or ("\t" if suffix in {".tsv", ".tab"} else ",")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return []
    reader = csv.reader([lines[0]], delimiter=delim)
    row = next(reader, [])
    return [c.strip() for c in row if c and c.strip()]


def _extract_fits_columns(raw_bytes: bytes, hdu: int) -> list[str]:
    try:
        from astropy.table import Table

        tbl = Table.read(io.BytesIO(raw_bytes), format="fits", hdu=hdu)
        return [str(c) for c in tbl.colnames]
    except Exception:
        return []


def _dataset_summary(entry: _UploadedEntry) -> dict[str, Any]:
    ds = entry.dataset
    if isinstance(ds, GaussianDataset):
        obs_unique = [o.value for o in dict.fromkeys(ds.observables)]
        return {
            "upload_id": entry.upload_id,
            "filename": entry.filename,
            "name": ds.name,
            "kind": "gaussian",
            "n_points": int(ds.n_data),
            "observables": obs_unique,
            "z_min": float(np.min(ds.z)),
            "z_max": float(np.max(ds.z)),
            "columns": list(entry.columns),
            "warnings": list(ds.warnings),
            "sha256": ds.sha256,
        }
    z_arr = np.atleast_1d(ds.z)
    return {
        "upload_id": entry.upload_id,
        "filename": entry.filename,
        "name": ds.name,
        "kind": "grid",
        "n_points": int(ds.n_data),
        "observables": [o.value for o in ds.observables],
        "z_min": float(np.min(z_arr)),
        "z_max": float(np.max(z_arr)),
        "columns": list(entry.columns),
        "warnings": list(ds.warnings),
        "sha256": ds.sha256,
    }


def _status_reason(code: int) -> str:
    try:
        return HTTPStatus(code).phrase
    except ValueError:
        return "Status"


class WorkbenchApp:
    """Prefix-mountable WSGI + direct-dispatch application for the ``ihd-cosmo`` UI."""

    def __init__(self, base_prefix: str = "", static_dir: Path | None = None) -> None:
        self.base_prefix: str = normalize_prefix(base_prefix)
        self.static_dir: Path = (static_dir or STATIC_DIR).resolve()
        self._uploads: OrderedDict[str, _UploadedEntry] = OrderedDict()
        self._upload_lock = threading.Lock()

    def _store_upload(self, entry: _UploadedEntry) -> None:
        with self._upload_lock:
            self._uploads[entry.upload_id] = entry
            self._uploads.move_to_end(entry.upload_id)
            while len(self._uploads) > MAX_UPLOADS:
                self._uploads.popitem(last=False)

    def _get_upload(self, upload_id: str) -> _UploadedEntry:
        with self._upload_lock:
            if upload_id not in self._uploads:
                raise KeyError(
                    f"Unknown or expired upload_id {upload_id!r}. Please re-upload the dataset."
                )
            entry = self._uploads[upload_id]
            self._uploads.move_to_end(upload_id)
            return entry

    def _strip_prefix(self, path: str) -> str | None:
        if not self.base_prefix:
            return path or "/"
        if path == self.base_prefix:
            return "/"
        prefix_slash = self.base_prefix + "/"
        if path.startswith(prefix_slash):
            return path[len(self.base_prefix) :]
        return None

    def _render_index(self) -> tuple[int, str, bytes]:
        index_path = self.static_dir / "index.html"
        if not index_path.is_file():
            return _error_response(404, "index.html not found.", "NotFoundError")
        page_html = index_path.read_text(encoding="utf-8")
        safe_attr_prefix = html.escape(self.base_prefix, quote=True)
        safe_js_prefix = json.dumps(self.base_prefix).replace("</", "<\\/")
        page_html = page_html.replace("__IHD_COSMO_BASE_JSON__", safe_js_prefix)
        page_html = page_html.replace("__IHD_COSMO_BASE__", safe_attr_prefix)
        return 200, "text/html; charset=utf-8", page_html.encode("utf-8")

    def _serve_static(self, raw_rel: str) -> tuple[int, str, bytes]:
        decoded = urllib.parse.unquote(raw_rel)
        if (
            not decoded
            or decoded.startswith("/")
            or "\\" in decoded
            or "\x00" in decoded
            or ".." in decoded.split("/")
            or "\\" in raw_rel
            or ".." in raw_rel.split("/")
        ):
            return _error_response(403, "Forbidden static path.", "ForbiddenError")
        try:
            candidate = (self.static_dir / decoded).resolve()
            candidate.relative_to(self.static_dir)
        except (ValueError, OSError):
            return _error_response(403, "Forbidden static path.", "ForbiddenError")
        if not candidate.is_file():
            return _error_response(404, "Static asset not found.", "NotFoundError")
        mime = _MIME_TYPES.get(candidate.suffix.lower(), "application/octet-stream")
        return 200, mime, candidate.read_bytes()

    def _handle_health(self) -> tuple[int, str, bytes]:
        return _json_response(
            200,
            {
                "status": "ok",
                "version": str(ihd_cosmo.__version__),
                "base_prefix": self.base_prefix,
                "backend_core": "pure-python",
                "camb_available": bool(is_camb_available()),
                "band_constant": float(L_HBAR),
                "branches": [b.value for b in Branch],
                "plot_kinds": list(PLOT_KINDS),
                "themes": list(THEMES),
            },
        )

    def _handle_explain(self, query: str) -> tuple[int, str, bytes]:
        params = urllib.parse.parse_qs(query, keep_blank_values=False)
        target = params.get("target", ["E_z"])[0]
        branch_raw = params.get("branch", [Branch.THEORY_PLANCK.value])[0]
        z_raw = params.get("z", [None])[0]
        legacy_raw = params.get("legacy_audit", ["false"])[0]
        z_val = _parse_optional_float(z_raw, "z")
        legacy_audit = _parse_bool(legacy_raw, default=False)
        exp = explain(
            target,
            branch=Branch(branch_raw),
            z=z_val,
            legacy_audit=legacy_audit,
        )
        out = exp.to_dict()
        out["catalog"] = list(EXPLAIN_CATALOG)
        return _json_response(200, out)

    def _handle_upload(self, body: bytes) -> tuple[int, str, bytes]:
        payload = _parse_json_object(body)
        raw_filename = str(payload.get("filename") or "").strip()
        filename = Path(raw_filename).name
        if not filename or filename in (".", ".."):
            raise ValueError("Upload requires a valid filename (e.g. 'data.csv').")

        suffix = Path(filename).suffix.lower()
        name_override = str(payload["name"]).strip() if payload.get("name") else None
        obs_hint = str(payload["observable"]).strip() if payload.get("observable") else None
        kind_hint = str(payload.get("kind") or "auto").strip().lower()
        delimiter = str(payload["delimiter"]) if payload.get("delimiter") else None
        hdu = int(payload.get("hdu", 1))
        raw_col_map = payload.get("column_map")
        column_map: dict[str, str] | None = None
        if isinstance(raw_col_map, dict):
            column_map = {
                str(k): str(v).strip()
                for k, v in raw_col_map.items()
                if v is not None and str(v).strip()
            } or None

        content_b64 = payload.get("content_base64")
        content_text = payload.get("content")
        detected_columns: list[str] = []

        if content_b64 is not None:
            try:
                raw_bytes = base64.b64decode(str(content_b64), validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"Invalid base64 content: {exc}") from exc
            if len(raw_bytes) > MAX_BODY_BYTES:
                return _error_response(413, "Uploaded file exceeds 16 MB limit.", "PayloadTooLarge")
            if suffix in {".fits", ".fit", ".fts"}:
                detected_columns = _extract_fits_columns(raw_bytes, hdu)
            else:
                try:
                    decoded_text = raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    decoded_text = ""
                if suffix in {".csv", ".tsv", ".tab"} and decoded_text:
                    detected_columns = _extract_tabular_columns(decoded_text, suffix, delimiter)
        elif content_text is not None:
            decoded_text = str(content_text)
            raw_bytes = decoded_text.encode("utf-8")
            if suffix in {".csv", ".tsv", ".tab"}:
                detected_columns = _extract_tabular_columns(decoded_text, suffix, delimiter)
        else:
            raise ValueError("Upload payload must include 'content' or 'content_base64'.")

        cov_content = payload.get("cov_content")
        raw_cov_filename = payload.get("cov_filename")
        cov_filename = "cov.txt"
        has_cov = cov_content is not None and bool(str(cov_content).strip())
        if raw_cov_filename is not None and str(raw_cov_filename).strip():
            raw_cf = str(raw_cov_filename).strip()
            if "/" in raw_cf or "\\" in raw_cf or "\x00" in raw_cf or raw_cf in (".", ".."):
                raise ValueError(
                    "Invalid cov_filename; provide a plain filename such as 'cov.txt'."
                )
            cov_filename = raw_cf

        try:
            with tempfile.TemporaryDirectory(prefix="ihd_cosmo_upload_") as tmpdir:
                tmp_root = Path(tmpdir)
                data_file = tmp_root / filename
                data_file.write_bytes(raw_bytes)
                cov_file: Path | None = None
                if has_cov:
                    cov_file = tmp_root / cov_filename
                    cov_file.write_text(str(cov_content), encoding="utf-8")

                if kind_hint == "grid" or (kind_hint == "auto" and suffix == ".json"):
                    dataset: Dataset = load_tabulated_grid(data_file, name=name_override)
                elif kind_hint == "desi_bao" or (
                    kind_hint == "auto" and suffix in {".txt", ".dat"} and cov_file is not None
                ):
                    if cov_file is None:
                        raise CovarianceError("DESI BAO format requires 'cov_content'.")
                    dataset = load_desi_bao(
                        data_file,
                        cov_file,
                        name=name_override or Path(filename).stem,
                    )
                elif suffix in {".txt", ".dat"}:
                    dataset = load_tabulated_grid(data_file, name=name_override)
                elif suffix in {".fits", ".fit", ".fts"}:
                    dataset = load_fits(
                        data_file,
                        hdu=hdu,
                        cov_path=cov_file,
                        column_map=column_map,
                        observable=obs_hint,
                        name=name_override,
                    )
                elif suffix in {".csv", ".tsv", ".tab"}:
                    dataset = load_csv(
                        data_file,
                        cov_path=cov_file,
                        column_map=column_map,
                        observable=obs_hint,
                        name=name_override,
                        delimiter=delimiter,
                    )
                else:
                    raise ValueError(
                        f"Unsupported upload file extension {suffix!r}. "
                        "Use .csv, .tsv, .txt, .json, or .fits."
                    )
        except _DOMAIN_ERRORS as exc:
            extra = {"columns": detected_columns} if detected_columns else None
            return _error_response(400, str(exc), type(exc).__name__, extra=extra)

        raw_extra_warnings = payload.get("extra_warnings")
        if raw_extra_warnings is not None:
            if not isinstance(raw_extra_warnings, list):
                raise ValueError("'extra_warnings' must be a list of strings.")
            for item in raw_extra_warnings:
                msg = str(item or "").strip()
                if msg and msg not in dataset.warnings:
                    dataset.warnings.append(msg)

        upload_id = uuid.uuid4().hex[:12]
        entry = _UploadedEntry(
            upload_id=upload_id,
            filename=filename,
            name=dataset.name,
            dataset=dataset,
            columns=detected_columns,
            observable=obs_hint,
            column_map=dict(column_map) if column_map else None,
            cov_filename=cov_filename if has_cov else None,
        )
        self._store_upload(entry)
        return _json_response(200, _dataset_summary(entry))

    def _resolve_spec_and_dataset(
        self,
        payload: dict[str, Any],
        *,
        for_export: bool = False,
    ) -> tuple[MatchSpec, Dataset | JointDataset | None, str]:
        builtin = payload.get("builtin")
        upload_id = payload.get("upload_id")
        if bool(builtin) == bool(upload_id):
            raise ValueError("Provide exactly one of 'builtin' or 'upload_id'.")

        allow_blocked = _parse_bool(payload.get("allow_blocked_audit"), default=False)
        branch = Branch(str(payload.get("branch") or Branch.THEORY_PLANCK.value))
        compare = _parse_compare_branches(payload.get("compare"))
        anchor = str(payload.get("anchor") or "none").strip()
        backend = _normalize_backend(payload.get("backend"))
        profile_nuisance = _parse_bool(payload.get("profile_nuisance"), default=True)
        legacy_audit = _parse_bool(payload.get("legacy_audit"), default=False)
        fixed_h0 = _parse_optional_float(payload.get("fixed_H0"), "fixed_H0")
        fixed_rd = _parse_optional_float(payload.get("fixed_r_d"), "fixed_r_d")
        fixed_s8 = _parse_optional_float(payload.get("fixed_sigma8_0"), "fixed_sigma8_0")
        fixed_wb = _parse_optional_float(payload.get("fixed_omega_b"), "fixed_omega_b")
        omega_r0 = _parse_optional_float(payload.get("omega_r0"), "omega_r0")
        eff_omega_r0 = OMEGA_R_DEFAULT if omega_r0 is None else omega_r0

        if builtin:
            dataset_name = str(builtin).strip()
            dataset: Dataset | JointDataset | None = (
                None if for_export else load_builtin(dataset_name, allow_blocked_audit=allow_blocked)
            )
            data_path_str: str | None = None
            cov_path_str: str | None = None
            slug = _safe_slug(dataset_name)
        else:
            entry = self._get_upload(str(upload_id).strip())
            dataset_name = entry.name
            dataset = None if for_export else entry.dataset
            data_path_str = entry.filename if for_export else None
            cov_path_str = entry.cov_filename if for_export else None
            slug = _safe_slug(entry.name)

        spec = MatchSpec(
            dataset_name=dataset_name,
            branch=branch,
            compare=compare,
            anchor=anchor,
            backend=backend,
            profile_nuisance=profile_nuisance,
            legacy_audit=legacy_audit,
            data_path=data_path_str,
            cov_path=cov_path_str,
            fixed_H0=fixed_h0,
            fixed_r_d=fixed_rd,
            fixed_sigma8_0=fixed_s8,
            fixed_omega_b=fixed_wb,
            omega_r0=eff_omega_r0,
            allow_blocked_audit=allow_blocked,
        )
        return spec, dataset, slug

    def _handle_fit(self, body: bytes) -> tuple[int, str, bytes]:
        payload = _parse_json_object(body)
        spec, dataset, _slug = self._resolve_spec_and_dataset(payload, for_export=False)
        assert dataset is not None
        result = fit_dataset(spec, dataset)
        return _json_response(200, result.to_dict())

    def _handle_plot(self, body: bytes) -> tuple[int, str, bytes]:
        payload = _parse_json_object(body)
        kind = str(payload.get("kind") or "residuals").strip()
        theme = str(payload.get("theme") or "dark").strip()
        fmt = str(payload.get("format") or "png").strip().lower().lstrip(".")
        if kind not in PLOT_KINDS:
            raise ValueError(f"Unknown plot kind {kind!r}; expected one of {PLOT_KINDS}.")
        if theme not in THEMES:
            raise ValueError(f"Unknown theme {theme!r}; expected one of {THEMES}.")
        if fmt not in _PLOT_FORMATS:
            raise ValueError(f"Unsupported format {fmt!r}; expected one of {tuple(_PLOT_FORMATS)}.")

        spec, dataset, slug = self._resolve_spec_and_dataset(payload, for_export=False)
        assert dataset is not None
        result = fit_dataset(spec, dataset)

        contour_data: dict[str, Any] | None = None
        raw_contour = payload.get("contour_params")
        if kind == "contours" and isinstance(raw_contour, dict):
            px = str(raw_contour.get("param_x") or "omega_m0")
            py = str(raw_contour.get("param_y") or "c")
            raw_gs = raw_contour.get("grid_size")
            if raw_gs is None or raw_gs == "":
                grid_size = 13
            else:
                if isinstance(raw_gs, bool) or (
                    isinstance(raw_gs, float) and not raw_gs.is_integer()
                ):
                    raise ValueError(
                        "contour_params.grid_size must be an integer between 2 and 41."
                    )
                grid_size = int(raw_gs)
                if grid_size < 2 or grid_size > 41:
                    raise ValueError(
                        f"contour_params.grid_size must be between 2 and 41, got {grid_size}."
                    )
            contour_data = profile_contour_2d(spec, dataset, px, py, grid_size=grid_size)

        eff_dataset, _ = augment_dataset_for_spec(spec, dataset)
        buf = io.BytesIO()
        with _PLOT_LOCK:
            fig = render_plot(kind, result, eff_dataset, theme=theme, contour_data=contour_data)
            try:
                facecolor = fig.get_facecolor()
                fig.savefig(
                    buf,
                    format=fmt,
                    dpi=180,
                    facecolor=facecolor,
                    edgecolor=facecolor,
                    bbox_inches="tight",
                    pad_inches=0.12,
                )
            finally:
                plt.close(fig)

        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        filename = f"ihd_{slug}_{spec.branch.value}_{kind}_{theme}.{fmt}"
        return _json_response(
            200,
            {
                "kind": kind,
                "theme": theme,
                "format": fmt,
                "mime": _PLOT_FORMATS[fmt],
                "data_base64": encoded,
                "provenance": result.provenance,
                "filename": filename,
            },
        )

    def _handle_verify(self, body: bytes) -> tuple[int, str, bytes]:
        payload = _parse_json_object(body)
        suite = str(payload.get("suite") or "core").strip()
        report = run_verification(suite=suite)
        return _json_response(200, report.to_dict())

    def _handle_export_script(self, body: bytes) -> tuple[int, str, bytes]:
        payload = _parse_json_object(body)
        spec, _dataset, slug = self._resolve_spec_and_dataset(payload, for_export=True)
        obs_hint: str | None = None
        col_map: dict[str, str] | None = None
        upload_id = payload.get("upload_id")
        if upload_id:
            entry = self._get_upload(str(upload_id).strip())
            obs_hint = entry.observable
            col_map = entry.column_map
        script = export_python_script(
            spec,
            data_path=spec.data_path,
            cov_path=spec.cov_path,
            observable=obs_hint,
            column_map=col_map,
        )
        filename = f"reproduce_{slug}_{spec.branch.value}.py"
        return _json_response(200, {"script": script, "filename": filename})

    def handle(
        self,
        method: str,
        path: str,
        query: str = "",
        body: bytes = b"",
    ) -> tuple[int, str, bytes]:
        """Dispatch an HTTP request directly, returning ``(status, content_type, body_bytes)``."""
        if len(body) > MAX_BODY_BYTES:
            return _error_response(
                413,
                f"Request body exceeds maximum size of {MAX_BODY_BYTES} bytes.",
                "PayloadTooLarge",
            )

        rel_path = self._strip_prefix(path)
        if rel_path is None:
            return _error_response(404, "Not found.", "NotFoundError")

        verb = method.upper()
        try:
            if verb == "GET" and rel_path == "/":
                return self._render_index()
            if verb == "GET" and rel_path.startswith("/static/"):
                return self._serve_static(rel_path[len("/static/") :])
            if verb == "GET" and rel_path == "/api/v1/health":
                return self._handle_health()
            if verb == "GET" and rel_path == "/api/v1/builtins":
                return _json_response(200, list_builtins())
            if verb == "GET" and rel_path == "/api/v1/explain":
                return self._handle_explain(query)
            if verb == "POST" and rel_path == "/api/v1/upload":
                return self._handle_upload(body)
            if verb == "POST" and rel_path == "/api/v1/fit":
                return self._handle_fit(body)
            if verb == "POST" and rel_path == "/api/v1/plot":
                return self._handle_plot(body)
            if verb == "POST" and rel_path == "/api/v1/verify":
                return self._handle_verify(body)
            if verb == "POST" and rel_path == "/api/v1/export-script":
                return self._handle_export_script(body)
        except _DOMAIN_ERRORS as exc:
            return _error_response(400, str(exc), type(exc).__name__)
        except Exception:
            return _error_response(500, "Internal workbench error.", "InternalServerError")

        return _error_response(404, f"Route not found: {verb} {rel_path}", "NotFoundError")

    def __call__(
        self,
        environ: dict[str, Any],
        start_response: Callable[[str, list[tuple[str, str]]], Any],
    ) -> Iterable[bytes]:
        """Standard WSGI entrypoint compatible with prefix-mounting hosts."""
        method = str(environ.get("REQUEST_METHOD") or "GET").upper()
        script_name = str(environ.get("SCRIPT_NAME") or "")
        path_info = str(environ.get("PATH_INFO") or "/")
        query = str(environ.get("QUERY_STRING") or "")

        if self.base_prefix:
            prefix_match = (
                path_info == self.base_prefix
                or path_info.startswith(self.base_prefix + "/")
            )
            if not prefix_match and script_name.rstrip("/") == self.base_prefix:
                full_path = self.base_prefix + (path_info if path_info.startswith("/") else "/" + path_info)
            else:
                full_path = path_info
            if method == "GET" and full_path == self.base_prefix:
                start_response(
                    "302 Found",
                    [
                        ("Location", self.base_prefix + "/"),
                        ("Content-Length", "0"),
                        ("X-Content-Type-Options", "nosniff"),
                    ],
                )
                return [b""]
        else:
            full_path = path_info

        raw_len = environ.get("CONTENT_LENGTH") or "0"
        try:
            content_length = int(raw_len)
        except ValueError:
            status, ctype, data = _error_response(400, "Invalid Content-Length header.", "ValueError")
        else:
            if content_length < 0:
                status, ctype, data = _error_response(400, "Invalid Content-Length header.", "ValueError")
            elif content_length > MAX_BODY_BYTES:
                status, ctype, data = _error_response(
                    413,
                    f"Request body exceeds maximum size of {MAX_BODY_BYTES} bytes.",
                    "PayloadTooLarge",
                )
            else:
                stream = environ.get("wsgi.input")
                body = stream.read(min(content_length, MAX_BODY_BYTES + 1)) if (stream and content_length > 0) else b""
                status, ctype, data = self.handle(method, full_path, query, body)

        headers = [
            ("Content-Type", ctype),
            ("Content-Length", str(len(data))),
            ("X-Content-Type-Options", "nosniff"),
        ]
        if "/api/" in full_path:
            headers.append(("Cache-Control", "no-store"))
        start_response(f"{status} {_status_reason(status)}", headers)
        return [data]


class _WorkbenchHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    app: WorkbenchApp


def _make_handler(app: WorkbenchApp) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, content_type: str, data: bytes, *, is_api: bool = False) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Content-Type-Options", "nosniff")
                if is_api:
                    self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            if app.base_prefix and parsed.path == app.base_prefix:
                try:
                    self.send_response(302)
                    self.send_header("Location", app.base_prefix + "/")
                    self.send_header("Content-Length", "0")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            status, ctype, data = app.handle("GET", parsed.path, parsed.query, b"")
            self._send(status, ctype, data, is_api="/api/" in parsed.path)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            raw_len = self.headers.get("Content-Length") or "0"
            try:
                length = int(raw_len)
            except ValueError:
                status, ctype, data = _error_response(400, "Invalid Content-Length header.", "ValueError")
                self._send(status, ctype, data, is_api=True)
                return
            if length < 0:
                status, ctype, data = _error_response(400, "Invalid Content-Length header.", "ValueError")
                self._send(status, ctype, data, is_api=True)
                return
            if length > MAX_BODY_BYTES:
                status, ctype, data = _error_response(
                    413,
                    f"Request body exceeds maximum size of {MAX_BODY_BYTES} bytes.",
                    "PayloadTooLarge",
                )
                self._send(status, ctype, data, is_api=True)
                return
            body = self.rfile.read(length) if length > 0 else b""
            status, ctype, data = app.handle("POST", parsed.path, parsed.query, body)
            self._send(status, ctype, data, is_api=True)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return _Handler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8502,
    base_prefix: str = "",
) -> ThreadingHTTPServer:
    """Create a local stdlib ``ThreadingHTTPServer`` serving :class:`WorkbenchApp`."""
    app = WorkbenchApp(base_prefix=base_prefix)
    server = _WorkbenchHTTPServer((host, int(port)), _make_handler(app))
    server.app = app
    return server


def run_ui(
    host: str = "127.0.0.1",
    port: int = 8502,
    open_browser: bool = True,
    base_prefix: str = "",
) -> None:
    """Start the offline local ``ihd-cosmo`` workbench server until interrupted."""
    server = create_server(host=host, port=port, base_prefix=base_prefix)
    actual_port = server.server_address[1]
    prefix = server.app.base_prefix
    url = f"http://{host}:{actual_port}{prefix}/"
    print(f"ihd-cosmo workbench running at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ihd-cosmo workbench.", flush=True)
    finally:
        server.server_close()
