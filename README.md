# ihd-cosmo

Public Apache-2.0 Python package, CLI, and offline prefix-mountable local web
workbench for **Information Horizon Dynamics (IHD) Rev 16.1/16.3** background
cosmology.

- **Pure-Python core** (`numpy`, `scipy`, `matplotlib`, `astropy`) with exact
  implicit Friedmann solver, linear growth ODE, Eisenstein & Hu (1998) drag
  horizon, Cholesky-exact multivariate Gaussian likelihoods, and 1D/2D/3D
  tabulated likelihood grids.
- **Strict five-branch taxonomy**: `frozen`, `theory-planck`,
  `theory-registered`, `theory-closure`, and `free`, evaluated like-for-like
  against flat `lcdm` and CPL `w0wa` comparators.
- **Canonical band constant**: `L_hbar = ln(T_P / T_gamma) ~= 73.028468`
  (D16.1-1). Retired `L_old` requires explicit `legacy_audit=True` and stamps
  every output `RETIRED BAND — AUDIT ONLY`.
- **Fail-closed guard**: blocked dataset `spt3g_d1_kk_v3.0.1` raises
  `BlockedDatasetError` unless explicitly overridden for audit.
- **Offline web workbench**: zero external CDNs, stdlib `ThreadingHTTPServer`
  and WSGI-compatible `WorkbenchApp(base_prefix="/cosmo")` ready for prefix
  mounting.

## Installation

```bash
# Development checkout (uv)
uv sync --extra dev

# Optional CAMB background-only adapter (DarkEnergyPPF w(a) table)
uv sync --extra dev --extra camb

# Optional Parquet / DuckDB / PostgreSQL loaders
uv sync --extra dev --extra lakehouse
```

With `pip`:

```bash
pip install -e ".[dev]"
pip install -e ".[camb]"
pip install -e ".[lakehouse]"
```

Requires Python 3.12+.

## Python API Quickstart

```python
from ihd_cosmo import (
    Branch,
    MatchSpec,
    build_model,
    explain,
    export_python_script,
    fit_dataset,
    load_builtin,
    render_plot,
    run_verification,
    save_plot,
)

# 1. Inspect equations, symbols, provenance, and numerical trace at z
info = explain("Delta", branch=Branch.THEORY_PLANCK, z=0.51)
print(info.to_markdown())

# 2. Evaluate the background cosmology directly
model = build_model(Branch.FROZEN)
print(model.E(0.51), model.Delta(0.51), model.F_I(0.51))

# 3. Fit DESI DR2 13-point BAO with analytical nuisance profiling
desi = load_builtin("desi_dr2_bao")
spec = MatchSpec(
    dataset_name="desi_dr2_bao",
    branch=Branch.FREE,
    compare=(Branch.LCDM,),
)
result = fit_dataset(spec, desi)
print(result.primary.chi2, result.delta_chi2_vs_lcdm)

# 4. Render publication figures (Observatory Dark or Journal Light)
fig = render_plot("residuals", result, desi, theme="dark")
save_plot(fig, "out/desi_residuals", formats=("png", "svg"), provenance=result.provenance)

# 5. Export standalone reproduction script
repro_py = export_python_script(spec)

# 6. Run two-tier verification suite ("core" pure-Python or "full" + CAMB)
report = run_verification(suite="core")
print(report.overall_status)
```

> **Note on SN Ia catalogs (`IHD-CAL-022`):** The `core` verification suite
> includes `IHD-CAL-022-SN-OFFSET`, which verifies exact distance-modulus offset
> profiling and correlated residual binning on `theory-planck` across
> `z = 0.05..2.087` against the analytic reference. Full
> multi-thousand-lightcurve Pantheon+, Union3, and DES-SN5YR catalogs are
> fetched externally rather than bundled inside this lightweight package.

## CLI (`ihd-cosmo`)

```bash
# Equations & provenance
ihd-cosmo explain Delta --branch theory-planck --z 0.51
ihd-cosmo explain E_z --branch frozen --json

# Covariance-exact fitting (bundled or external CSV/TSV/FITS/Parquet/DESI/grid)
ihd-cosmo fit --builtin desi_dr2_bao --branch free --compare lcdm,w0wa --out runs/desi
ihd-cosmo fit --data my_cc.csv --branch theory-closure --anchor cc --out runs/cc

# Correlation matrices and cross-probe tension
ihd-cosmo correlate --builtin desi_dr2_bao --branch theory-planck

# Publication figures from saved fit_result.json
ihd-cosmo plot --run runs/desi/fit_result.json --kind residuals --theme dark --format png,svg --out figs/desi_resid

# Verification suite
ihd-cosmo verify --suite core --out runs/verify
ihd-cosmo verify --suite full --out runs/verify_full

# CAMB DarkEnergyPPF ascending (a, w(a)) table & Cobaya starter files
ihd-cosmo export-camb --branch theory-planck --out exports/ihd_wa.dat
ihd-cosmo export-cobaya --branch free --builtin desi_dr2_bao --out exports/cobaya_starter
```

## Offline Local Web Workbench (`ihd-cosmo ui`)

Launch the five-tab local workbench (**1. Equations**, **2. Load Data**,
**3. Fit & Correlations**, **4. Verify**, **5. Export**) with zero external
network or CDN dependencies:

```bash
ihd-cosmo ui --host 127.0.0.1 --port 8502
# Optional headless or prefix-mounted mode:
ihd-cosmo ui --host 127.0.0.1 --port 8502 --no-browser --base-prefix /cosmo
```

- **Observatory Dark & Journal Light themes** synced across CSS and
  server-rendered `matplotlib` figures (`residuals`, `pulls`, `corr`,
  `contours`, `floor`).
- **Uploads** support CSV, TSV, TXT (DESI BAO mean + covariance or ASCII grid),
  JSON likelihood grids, and binary FITS tables (base64, parsed in temporary
  memory, max 16 MB, bounded 32-entry session store) with an interactive column
  mapper.
- **Approach C WSGI mounting**: host applications can mount `WorkbenchApp`
  directly under a URL prefix (handling both unstripped `PATH_INFO` and
  middleware-stripped `SCRIPT_NAME`):

```python
from ihd_cosmo.ui import WorkbenchApp

cosmo_app = WorkbenchApp(base_prefix="/cosmo")
# Pass cosmo_app as a WSGI callable, or invoke cosmo_app.handle(method, path, query, body)
```

### Workbench API Endpoints

All endpoints are served under `{base_prefix}`:

| Method & Path | Purpose |
|---|---|
| `GET /` | Offline 5-tab workbench HTML with injected `base_prefix` |
| `GET /static/<file>` | Local CSS/JS assets (strict path-traversal guard) |
| `GET /api/v1/health` | Status, version, `base_prefix`, CAMB availability, `L_hbar` |
| `GET /api/v1/builtins` | Bundled public dataset manifest metadata |
| `GET /api/v1/explain` | Equation LaTeX, symbols, provenance, trace, and `catalog` |
| `POST /api/v1/upload` | Parse CSV/TSV/TXT/JSON/FITS dataset + optional covariance |
| `POST /api/v1/fit` | Execute `fit_dataset` (HTTP 400 JSON on domain errors) |
| `POST /api/v1/plot` | Render base64 PNG/SVG/PDF figure via `ihd_cosmo.plotting` |
| `POST /api/v1/verify` | Run `core` or `full` benchmark verification suite |
| `POST /api/v1/export-script` | Emit standalone reproducible Python script |

## License

Apache License 2.0 — see [LICENSE](LICENSE).
