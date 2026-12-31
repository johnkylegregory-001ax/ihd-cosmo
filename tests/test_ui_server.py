"""Tests for the offline prefix-mountable local web workbench (ihd-cosmo ui)."""

from __future__ import annotations

import base64
import inspect
import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.table import Table

from ihd_cosmo import cli
from ihd_cosmo.ui.server import WorkbenchApp, create_server, run_ui


def _post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _get_json(url: str) -> tuple[int, Any]:
    try:
        with urllib.request.urlopen(url) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _run_wsgi(
    app: WorkbenchApp,
    method: str,
    path_info: str,
    *,
    script_name: str = "",
    query_string: str = "",
    body: bytes = b"",
    content_type: str = "application/json",
) -> tuple[int, dict[str, str], bytes]:
    captured: dict[str, Any] = {}

    def start_response(status: str, headers: list[tuple[str, str]]) -> None:
        captured["status"] = int(status.split(" ", 1)[0])
        captured["headers"] = dict(headers)

    environ = {
        "REQUEST_METHOD": method,
        "SCRIPT_NAME": script_name,
        "PATH_INFO": path_info,
        "QUERY_STRING": query_string,
        "CONTENT_LENGTH": str(len(body)),
        "CONTENT_TYPE": content_type,
        "wsgi.input": io.BytesIO(body),
    }
    chunks = list(app(environ, start_response))
    return captured["status"], captured["headers"], b"".join(chunks)


def test_review_focus_prefix_mounted_api_and_zero_cdn_static_assets() -> None:
    srv = create_server(host="127.0.0.1", port=0, base_prefix="/cosmo")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}/cosmo"
        html = urllib.request.urlopen(f"{base}/").read().decode()
        assert "ihd-cosmo" in html
        assert "https://" not in html and "http://" not in html  # zero external CDN links

        health = json.loads(urllib.request.urlopen(f"{base}/api/v1/health").read())
        assert health["status"] == "ok" and health["base_prefix"] == "/cosmo"

        req = urllib.request.Request(
            f"{base}/api/v1/fit",
            data=json.dumps({"builtin": "desi_dr2_bao", "branch": "free", "compare": ["lcdm"]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        fit_resp = json.loads(urllib.request.urlopen(req).read())
        assert abs(fit_resp["delta_chi2_vs_lcdm"]) < 0.5

        req_py = urllib.request.Request(
            f"{base}/api/v1/export-script",
            data=json.dumps({"builtin": "desi_dr2_bao", "branch": "free", "compare": ["lcdm"]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        py_code = json.loads(urllib.request.urlopen(req_py).read())["script"]
        assert "fit_dataset" in py_code
    finally:
        srv.shutdown()
        srv.server_close()

    static_dir = Path(__file__).resolve().parents[1] / "src/ihd_cosmo/ui/static"
    files = list(static_dir.iterdir())
    assert len(files) >= 3
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert "https://" not in text and "http://" not in text
        assert "cdn." not in text and "unpkg.com" not in text and "fonts.googleapis.com" not in text


def test_root_mount_static_assets_builtins_explain_and_verify() -> None:
    srv = create_server(host="127.0.0.1", port=0, base_prefix="")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "ihd-cosmo" in html
            assert 'window.IHD_COSMO_BASE = ""' in html

        with urllib.request.urlopen(f"{base}/static/style.css") as resp:
            assert resp.status == 200
            assert "text/css" in resp.headers.get("Content-Type", "")
            assert "#0B1124" in resp.read().decode("utf-8")

        with urllib.request.urlopen(f"{base}/static/app.js") as resp:
            assert resp.status == 200
            assert "javascript" in resp.headers.get("Content-Type", "")
            assert "IHD_COSMO_BASE" in resp.read().decode("utf-8")

        status, health = _get_json(f"{base}/api/v1/health")
        assert status == 200
        assert health["status"] == "ok"
        assert health["base_prefix"] == ""
        assert health["backend_core"] == "pure-python"
        assert isinstance(health["camb_available"], bool)
        assert abs(health["band_constant"] - 73.028468) < 1e-4

        status, builtins = _get_json(f"{base}/api/v1/builtins")
        assert status == 200
        assert isinstance(builtins, list)
        names = {item["name"] for item in builtins}
        assert "desi_dr2_bao" in names
        assert "sdss_dr16_grid" in names

        status, exp = _get_json(
            f"{base}/api/v1/explain?target=Delta&branch=theory-planck&z=0.5"
        )
        assert status == 200
        assert exp["target"] == "Delta"
        assert exp["branch"] == "theory-planck"
        assert exp["trace"]["z"] == 0.5
        assert "Delta" in exp["catalog"]

        status, exp_legacy = _get_json(
            f"{base}/api/v1/explain?target=E_z&branch=frozen&legacy_audit=true"
        )
        assert status == 200
        assert exp_legacy["legacy_audit"] is True
        assert exp_legacy["audit_stamp"] is not None

        status, ver = _post_json(f"{base}/api/v1/verify", {"suite": "core"})
        assert status == 200
        assert ver["overall_status"] == "PASS"
        assert ver["suite"] == "core"
        assert ver["failed_count"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_upload_csv_fits_and_fit_and_plot_endpoints() -> None:
    app = WorkbenchApp(base_prefix="/cosmo")

    # CSV upload with explicit column_map
    csv_text = "redshift,obs_h,unc_h\n0.1,70.5,3.0\n0.5,89.0,4.5\n1.0,120.0,6.0\n"
    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/upload",
        "",
        json.dumps(
            {
                "filename": "custom_cc.csv",
                "name": "Custom CC",
                "content": csv_text,
                "observable": "H_z",
                "column_map": {"z": "redshift", "value": "obs_h", "sigma": "unc_h"},
            }
        ).encode("utf-8"),
    )
    assert st == 200
    up = json.loads(body.decode("utf-8"))
    assert up["upload_id"]
    assert up["name"] == "Custom CC"
    assert up["n_points"] == 3
    assert up["observables"] == ["H_z"]

    # Fit the uploaded dataset
    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/fit",
        "",
        json.dumps(
            {
                "upload_id": up["upload_id"],
                "branch": "theory-planck",
                "compare": ["lcdm"],
            }
        ).encode("utf-8"),
    )
    assert st == 200
    fit = json.loads(body.decode("utf-8"))
    assert fit["primary"]["n_data"] == 3
    assert fit["primary"]["chi2"] >= 0.0

    # Export script for uploaded dataset
    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/export-script",
        "",
        json.dumps({"upload_id": up["upload_id"], "branch": "theory-planck"}).encode("utf-8"),
    )
    assert st == 200
    exp_py = json.loads(body.decode("utf-8"))
    assert "fit_dataset" in exp_py["script"]
    assert "custom_cc.csv" in exp_py["script"]
    assert exp_py["filename"].endswith(".py")

    # Binary FITS upload via content_base64
    tbl = Table(
        {
            "z": np.array([0.2, 0.7]),
            "H_z": np.array([75.0, 102.0]),
            "sigma": np.array([4.0, 5.5]),
        }
    )
    buf = io.BytesIO()
    tbl.write(buf, format="fits")
    fits_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/upload",
        "",
        json.dumps(
            {
                "filename": "cc_sample.fits",
                "content_base64": fits_b64,
            }
        ).encode("utf-8"),
    )
    assert st == 200
    up_fits = json.loads(body.decode("utf-8"))
    assert up_fits["n_points"] == 2
    assert up_fits["observables"] == ["H_z"]

    # TSV upload with external covariance text
    tsv_text = "z\tvalue\tobservable\n0.3\t81.0\tH_z\n0.8\t108.0\tH_z\n"
    cov_text = "16.0 2.0\n2.0 25.0\n"
    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/upload",
        "",
        json.dumps(
            {
                "filename": "cc_cov.tsv",
                "content": tsv_text,
                "cov_content": cov_text,
            }
        ).encode("utf-8"),
    )
    assert st == 200
    assert json.loads(body.decode("utf-8"))["n_points"] == 2

    # Server-rendered PNG and SVG plots
    for fmt, magic in (("png", b"\x89PNG"), ("svg", b"<svg")):
        st, _ct, body = app.handle(
            "POST",
            "/cosmo/api/v1/plot",
            "",
            json.dumps(
                {
                    "builtin": "desi_dr2_bao",
                    "branch": "free",
                    "compare": ["lcdm"],
                    "kind": "residuals",
                    "theme": "dark" if fmt == "png" else "light",
                    "format": fmt,
                }
            ).encode("utf-8"),
        )
        assert st == 200
        plot_resp = json.loads(body.decode("utf-8"))
        assert plot_resp["format"] == fmt
        raw = base64.b64decode(plot_resp["data_base64"])
        assert magic in raw[:400]
        assert plot_resp["provenance"]["branch"] == "free"


def test_security_traversal_body_cap_and_domain_errors() -> None:
    app = WorkbenchApp(base_prefix="/cosmo")

    # Static path traversal attempts rejected cleanly
    for bad_path in (
        "/cosmo/static/../server.py",
        "/cosmo/static/%2e%2e/server.py",
        "/cosmo/static/%2e%2e%2fserver.py",
        "/cosmo/static/..%5cserver.py",
    ):
        st, _ct, body = app.handle("GET", bad_path, "", b"")
        assert st in (403, 404), f"Expected 403/404 for {bad_path}, got {st}"

    # Outside prefix returns 404
    st, _ct, _body = app.handle("GET", "/other/api/v1/health", "", b"")
    assert st == 404

    # Oversized body rejected with 413
    st, _ct, body = app.handle("POST", "/cosmo/api/v1/upload", "", b"x" * (16 * 1024 * 1024 + 1))
    assert st == 413
    assert json.loads(body.decode("utf-8"))["error_type"] == "PayloadTooLarge"

    # ScaleAnchorError returns clean HTTP 400 JSON
    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/fit",
        "",
        json.dumps({"builtin": "desi_dr2_bao", "branch": "free", "anchor": "cc"}).encode("utf-8"),
    )
    assert st == 400
    err = json.loads(body.decode("utf-8"))
    assert err["error_type"] == "ScaleAnchorError"
    assert "H_Z" in err["error"]

    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/plot",
        "",
        json.dumps(
            {
                "builtin": "desi_dr2_bao",
                "branch": "free",
                "anchor": "none",
                "kind": "contours",
            }
        ).encode("utf-8"),
    )
    assert st == 400
    assert json.loads(body.decode("utf-8"))["error_type"] == "ScaleAnchorError"

    # BlockedDatasetError returns clean HTTP 400 JSON
    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/fit",
        "",
        json.dumps({"builtin": "spt3g_d1_kk_v3.0.1", "branch": "theory-planck"}).encode("utf-8"),
    )
    assert st == 400
    assert json.loads(body.decode("utf-8"))["error_type"] == "BlockedDatasetError"

    # CovarianceError on non-PD upload returns clean HTTP 400 JSON
    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/upload",
        "",
        json.dumps(
            {
                "filename": "bad_cov.csv",
                "content": "z,value,observable\n0.1,70,H_z\n0.2,75,H_z\n",
                "cov_content": "1.0 5.0\n5.0 1.0\n",
            }
        ).encode("utf-8"),
    )
    assert st == 400
    assert json.loads(body.decode("utf-8"))["error_type"] == "CovarianceError"

    # Unknown explain target returns HTTP 400 JSON
    st, _ct, body = app.handle("GET", "/cosmo/api/v1/explain", "target=nonexistent_eq", b"")
    assert st == 400
    assert json.loads(body.decode("utf-8"))["error_type"] == "KeyError"


def test_wsgi_approach_c_mountability_and_prefix_normalization() -> None:
    app = WorkbenchApp(base_prefix="cosmo/")
    assert app.base_prefix == "/cosmo"

    # Unstripped PATH_INFO
    st, hdrs, body = _run_wsgi(app, "GET", "/cosmo/api/v1/health")
    assert st == 200
    assert "application/json" in hdrs["Content-Type"]
    assert json.loads(body.decode("utf-8"))["base_prefix"] == "/cosmo"

    # Stripped SCRIPT_NAME + PATH_INFO (typical WSGI mount middleware)
    st, _hdrs, body = _run_wsgi(app, "GET", "/api/v1/health", script_name="/cosmo")
    assert st == 200
    assert json.loads(body.decode("utf-8"))["status"] == "ok"

    # Trailing-slash redirect on bare prefix
    st, hdrs, _body = _run_wsgi(app, "GET", "/cosmo")
    assert st == 302
    assert hdrs["Location"] == "/cosmo/"

    # HTML injects /cosmo asset paths and base global
    st, hdrs, body = _run_wsgi(app, "GET", "/cosmo/")
    assert st == 200
    assert "text/html" in hdrs["Content-Type"]
    html = body.decode("utf-8")
    assert "/cosmo/static/style.css" in html
    assert "/cosmo/static/app.js" in html
    assert 'window.IHD_COSMO_BASE = "/cosmo"' in html


def test_cli_ui_signature_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    sig = inspect.signature(run_ui)
    for expected_param in ("host", "port", "open_browser", "base_prefix"):
        assert expected_param in sig.parameters

    captured: dict[str, Any] = {}

    def fake_run_ui(**kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr("ihd_cosmo.ui.server.run_ui", fake_run_ui)
    rc = cli.main(["ui", "--host", "127.0.0.1", "--port", "9001", "--no-browser", "--base-prefix", "/cosmo"])
    assert rc == 0
    assert captured == {
        "host": "127.0.0.1",
        "port": 9001,
        "open_browser": False,
        "base_prefix": "/cosmo",
    }


def test_prefix_xss_guards_and_wsgi_boundary() -> None:
    from ihd_cosmo.ui.server import normalize_prefix

    for bad in (
        '/foo" onclick="alert(1)',
        "/foo'bar",
        "/foo<script>",
        "/foo bar",
        "/foo\nbar",
        "/foo\x00bar",
        "/foo?x=1",
        "/foo#frag",
        "/foo\\bar",
        "/foo/../bar",
        "/foo//bar",
        "/cosmo\n",
    ):
        with pytest.raises(ValueError):
            normalize_prefix(bad)

    app = WorkbenchApp(base_prefix="/cosmo")
    # /cosmos must NOT match /cosmo prefix
    st, _hdrs, _body = _run_wsgi(app, "GET", "/cosmos/api/v1/health")
    assert st == 404
    # With script_name="/cosmo", /cosmo_sub does not falsely match unstripped prefix
    st, _hdrs, _body = _run_wsgi(app, "GET", "/cosmo_sub", script_name="/cosmo")
    assert st == 404  # properly prepends /cosmo -> /cosmo/cosmo_sub -> unknown route

    # _render_index escapes attribute value even if base_prefix were mutated
    app.base_prefix = '/x" onerror="alert(1)'
    st, _ct, data = app._render_index()
    assert st == 200
    assert 'href="/x&quot; onerror=&quot;alert(1)/static/style.css"' in data.decode("utf-8")


def test_plot_grid_size_bounds_and_cov_filename_validation() -> None:
    app = WorkbenchApp(base_prefix="/cosmo")

    for bad_gs in (0, 1, -5, 42, 1000, True, 3.5):
        st, _ct, body = app.handle(
            "POST",
            "/cosmo/api/v1/plot",
            "",
            json.dumps(
                {
                    "builtin": "desi_dr2_bao",
                    "branch": "free",
                    "anchor": "bbn",
                    "kind": "contours",
                    "contour_params": {"param_x": "omega_m0", "param_y": "c", "grid_size": bad_gs},
                }
            ).encode("utf-8"),
        )
        assert st == 400, f"Expected 400 for grid_size={bad_gs!r}, got {st}"
        assert json.loads(body.decode("utf-8"))["error_type"] == "ValueError"

    for bad_cov in ("..", ".", "../secret.txt", "sub/cov.txt", "sub\\cov.txt"):
        st, _ct, body = app.handle(
            "POST",
            "/cosmo/api/v1/upload",
            "",
            json.dumps(
                {
                    "filename": "ok.csv",
                    "content": "z,value,observable\n0.1,70,H_z\n",
                    "cov_content": "4.0\n",
                    "cov_filename": bad_cov,
                }
            ).encode("utf-8"),
        )
        assert st == 400, f"Expected 400 for cov_filename={bad_cov!r}, got {st}"
        assert json.loads(body.decode("utf-8"))["error_type"] == "ValueError"


def test_upload_export_script_preserves_loader_kwargs_and_runs_standalone(tmp_path: Path) -> None:
    import subprocess
    import sys

    app = WorkbenchApp(base_prefix="/cosmo")
    csv_text = "redshift,obs_h\n0.1,70.5\n0.5,89.0\n1.0,120.0\n"
    cov_text = "9.0 0.5 0.0\n0.5 20.25 0.5\n0.0 0.5 36.0\n"
    col_map = {"z": "redshift", "value": "obs_h"}

    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/upload",
        "",
        json.dumps(
            {
                "filename": "my_cc.csv",
                "name": "My CC",
                "content": csv_text,
                "observable": "H_z",
                "column_map": col_map,
                "cov_content": cov_text,
                "cov_filename": "my_cov.txt",
            }
        ).encode("utf-8"),
    )
    assert st == 200
    up = json.loads(body.decode("utf-8"))

    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/fit",
        "",
        json.dumps({"upload_id": up["upload_id"], "branch": "theory-planck"}).encode("utf-8"),
    )
    assert st == 200
    ui_chi2 = json.loads(body.decode("utf-8"))["primary"]["chi2"]

    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/export-script",
        "",
        json.dumps({"upload_id": up["upload_id"], "branch": "theory-planck"}).encode("utf-8"),
    )
    assert st == 200
    script = json.loads(body.decode("utf-8"))["script"]
    assert "cov_path='my_cov.txt'" in script
    assert "observable='H_z'" in script
    assert "column_map=" in script
    assert "alongside this script" in script

    (tmp_path / "my_cc.csv").write_text(csv_text, encoding="utf-8")
    (tmp_path / "my_cov.txt").write_text(cov_text, encoding="utf-8")
    script_path = tmp_path / "repro.py"
    script_path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["primary"]["chi2"] == pytest.approx(ui_chi2, abs=1e-10)


def test_ui_plot_cmb_anchor_uses_augmented_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    import ihd_cosmo.ui.server as server_mod
    from ihd_cosmo.plotting import _extract_gaussian_bundle

    captured: dict[str, Any] = {}
    orig_render = server_mod.render_plot

    def spy_render(kind: str, fit_result: Any, dataset: Any, **kwargs: Any) -> Any:
        bundle, _ = _extract_gaussian_bundle(fit_result, dataset)
        assert bundle is not None
        captured["n_points"] = int(bundle["z"].shape[0])
        captured["chi2_sum"] = float(np.sum(bundle["whitened_pulls"] ** 2))
        return orig_render(kind, fit_result, dataset, **kwargs)

    monkeypatch.setattr(server_mod, "render_plot", spy_render)
    app = WorkbenchApp(base_prefix="/cosmo")
    payload = {
        "builtin": "desi_dr2_bao",
        "branch": "theory-planck",
        "anchor": "cmb",
    }
    st, _ct, body = app.handle("POST", "/cosmo/api/v1/fit", "", json.dumps(payload).encode("utf-8"))
    assert st == 200
    fit_chi2 = json.loads(body.decode("utf-8"))["primary"]["chi2"]

    plot_payload = {**payload, "kind": "pulls", "theme": "dark", "format": "svg"}
    st, _ct, body = app.handle("POST", "/cosmo/api/v1/plot", "", json.dumps(plot_payload).encode("utf-8"))
    assert st == 200
    assert captured["n_points"] == 16
    assert captured["chi2_sum"] == pytest.approx(fit_chi2, abs=1e-10)


def test_app_js_same_origin_postmessage_handoff_hook() -> None:
    js = (
        Path(__file__).resolve().parents[1] / "src/ihd_cosmo/ui/static/app.js"
    ).read_text(encoding="utf-8")
    assert "ihd-cosmo:load-upload" in js
    assert "ihd-cosmo:ready" in js
    assert "event.origin !== window.location.origin" in js
    assert "event.source !== window.parent" in js
    assert "http://" not in js and "https://" not in js


def test_upload_extra_warnings_persist_into_fit_warnings() -> None:
    app = WorkbenchApp(base_prefix="/cosmo")
    csv_text = "z,value,sigma\n0.1,70.0,3.0\n0.5,90.0,4.0\n1.0,120.0,6.0\n"
    caveat = "Diagonal errors only (Lakehouse bridge caveat)."
    st, _ct, body = app.handle(
        "POST",
        "/cosmo/api/v1/upload",
        "",
        json.dumps(
            {
                "filename": "cc.csv",
                "content": csv_text,
                "observable": "H_z",
                "extra_warnings": [caveat],
            }
        ).encode("utf-8"),
    )
    assert st == 200
    up = json.loads(body)
    assert caveat in up["warnings"]

    st_f, _ct_f, body_f = app.handle(
        "POST",
        "/cosmo/api/v1/fit",
        "",
        json.dumps({"upload_id": up["upload_id"], "branch": "theory-planck"}).encode("utf-8"),
    )
    assert st_f == 200
    fit_data = json.loads(body_f)
    assert caveat in fit_data["primary"]["warnings"]


