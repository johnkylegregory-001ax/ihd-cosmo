"""Two-tier (`core` and `full`) benchmark verification suite with SHA-256 provenance."""

from __future__ import annotations

import importlib.metadata
import json
import math
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import scipy

import ihd_cosmo
from ihd_cosmo.analysis.correlations import binned_covariance_residuals, floor_by_epoch
from ihd_cosmo.analysis.fitter import MatchSpec, fit_dataset
from ihd_cosmo.analysis.likelihood import evaluate_likelihood
from ihd_cosmo.constants import BRANCH_PRESETS, L_HBAR, OMEGA_R_DEFAULT, Branch
from ihd_cosmo.datasets.loaders import DATA_DIR, compute_file_sha256, load_builtin
from ihd_cosmo.datasets.schema import GaussianDataset, JointDataset, Observable, TabulatedGridDataset
from ihd_cosmo.physics.background import IHDModel, LCDMModel, build_model
from ihd_cosmo.physics.camb_backend import camb_background, is_camb_available
from ihd_cosmo.physics.observables import (
    D_M,
    D_V,
    distance_modulus,
    f_sigma8,
    ihd_native_diagnostics,
    pb1_noslip_status,
)

CheckStatus = Literal["PASS", "FAIL", "SKIP"]

_THEORY_OMEGA_B: float = 0.02249103782602182
_THEORY_OMEGA_C: float = 0.11857026274764243
_VALID_SUITES: tuple[str, ...] = ("core", "full")


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and Paths to plain JSON-serializable objects."""
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else str(val)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj


@dataclass(frozen=True)
class CheckResult:
    """Result record for a single verification check."""

    check_id: str
    benchmark: str
    status: CheckStatus
    measured: Any
    expected: Any
    tolerance: Any
    backend: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this check result to a JSON-compatible dictionary."""
        return {
            "check_id": self.check_id,
            "benchmark": self.benchmark,
            "status": self.status,
            "measured": _to_json_safe(self.measured),
            "expected": _to_json_safe(self.expected),
            "tolerance": _to_json_safe(self.tolerance),
            "backend": self.backend,
            "notes": self.notes,
        }


@dataclass
class VerificationReport:
    """Complete verification suite report with environment and SHA-256 provenance."""

    suite: str
    overall_status: str
    checks: list[CheckResult]
    environment: dict[str, Any]
    input_sha256: dict[str, str]
    skipped_count: int = 0

    def __post_init__(self) -> None:
        self.skipped_count = sum(1 for c in self.checks if c.status == "SKIP")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the verification report to a JSON-compatible dictionary."""
        passed = sum(1 for c in self.checks if c.status == "PASS")
        failed = sum(1 for c in self.checks if c.status == "FAIL")
        skipped = sum(1 for c in self.checks if c.status == "SKIP")
        return {
            "schema_version": "1.0",
            "suite": self.suite,
            "overall_status": self.overall_status,
            "passed_count": passed,
            "failed_count": failed,
            "skipped_count": skipped,
            "checks": [c.to_dict() for c in self.checks],
            "environment": _to_json_safe(self.environment),
            "input_sha256": dict(self.input_sha256),
        }

    def write_bundle(self, out_dir: str | Path) -> dict[str, Path]:
        """Write ``verification_report.json`` and ``SHA256SUMS.txt`` to *out_dir*."""
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        report_path = target_dir / "verification_report.json"
        sums_path = target_dir / "SHA256SUMS.txt"

        payload = json.dumps(self.to_dict(), indent=2) + "\n"
        report_path.write_text(payload, encoding="utf-8")
        digest = compute_file_sha256(report_path)
        sums_path.write_text(f"{digest}  verification_report.json\n", encoding="utf-8")
        return {
            "verification_report": report_path,
            "sha256sums": sums_path,
        }


def _collect_environment() -> dict[str, Any]:
    camb_ver: str | None = None
    if is_camb_available():
        try:
            camb_ver = str(importlib.metadata.version("camb"))
        except importlib.metadata.PackageNotFoundError:
            import camb

            camb_ver = str(getattr(camb, "__version__", "unknown"))
    return {
        "ihd_cosmo_version": str(ihd_cosmo.__version__),
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "scipy_version": str(scipy.__version__),
        "camb_version": camb_ver,
        "backend_core": "pure-python",
        "band_constant": float(L_HBAR),
        "omega_r0_core": float(OMEGA_R_DEFAULT),
    }


def _run_guarded_check(
    check_id: str,
    benchmark: str,
    backend: str,
    fn: Callable[[], CheckResult],
) -> CheckResult:
    try:
        return fn()
    except Exception as exc:  # pragma: no cover - defensive failure capture
        return CheckResult(
            check_id=check_id,
            benchmark=benchmark,
            status="FAIL",
            measured=None,
            expected=None,
            tolerance=None,
            backend=backend,
            notes=f"Exception during check: {type(exc).__name__}: {exc}",
        )


def _check_cal_016_bg() -> CheckResult:
    frozen = build_model(Branch.FROZEN)
    assert isinstance(frozen, IHDModel)
    ms = frozen.milestones()
    measured = {
        "L": float(frozen.L),
        "omega_m0": float(frozen.omega_m0),
        "w_I0": float(frozen.w_I(0.0)),
        "E2_0": float(frozen.E2(0.0)),
        "z_acc": float(ms["z_acc"]),
        "z_eq": float(ms["z_eq"]),
        "a_IGB": float(ms["a_IGB"]),
        "Delta_inf": float(ms["Delta_inf"]),
        "E_inf": float(ms["E_inf"]),
        "q_0": float(frozen.q(0.0)),
    }
    expected = {
        "L": float(L_HBAR),
        "omega_m0": 0.307680441866563,
        "w_I0": -0.997796621,
        "E2_0": 1.0,
        "z_acc": 0.6496973217,
        "z_eq": 0.3113311632,
        "a_IGB": 2.716352011,
        "Delta_inf": 0.7110125362,
        "E_inf": 0.8308799173,
        "q_0": -0.5360114708,
    }
    tolerance = {
        "L": 1e-12,
        "omega_m0": 1e-9,
        "w_I0": 1e-7,
        "E2_0": 1e-13,
        "milestones_and_q": 1e-8,
    }
    passed = (
        math.isclose(measured["L"], expected["L"], rel_tol=1e-12, abs_tol=0.0)
        and abs(measured["omega_m0"] - expected["omega_m0"]) <= 1e-9
        and abs(measured["w_I0"] - expected["w_I0"]) <= 1e-7
        and abs(measured["E2_0"] - expected["E2_0"]) <= 1e-13
        and all(
            abs(measured[k] - expected[k]) <= 1e-8
            for k in ("z_acc", "z_eq", "a_IGB", "Delta_inf", "E_inf", "q_0")
        )
    )
    return CheckResult(
        check_id="IHD-CAL-016-BG",
        benchmark="IHD-CAL-016 (Frozen Background & Milestones)",
        status="PASS" if passed else "FAIL",
        measured=measured,
        expected=expected,
        tolerance=tolerance,
        backend="pure-python",
        notes="Verified frozen D17.3A-6 branch on canonical band L_hbar.",
    )


def _check_cal_017_desi_bao(desi: GaussianDataset) -> CheckResult:
    spec = MatchSpec(dataset_name="desi_dr2_bao", branch=Branch.FREE, compare=(Branch.LCDM,))
    fit_res = fit_dataset(spec, desi)
    ev_ref = evaluate_likelihood(
        build_model(Branch.FREE, omega_m0=0.297, H0=67.8),
        desi,
        profile_nuisance=True,
    )
    om_fit = float(fit_res.primary.params["omega_m0"])  # type: ignore[arg-type]
    delta_chi2 = float(fit_res.delta_chi2_vs_lcdm)  # type: ignore[arg-type]
    measured = {
        "omega_m0_fit": om_fit,
        "chi2_fit": float(fit_res.primary.chi2),
        "delta_chi2_vs_lcdm": delta_chi2,
        "chi2_at_0297": float(ev_ref.chi2),
    }
    expected = {
        "omega_m0_fit": 0.297,
        "chi2_fit": 10.201,
        "delta_chi2_vs_lcdm_abs_max": 0.5,
        "chi2_at_0297": 10.2010426,
    }
    tolerance = {
        "omega_m0_atol": 0.005,
        "chi2_fit_atol": 0.05,
        "delta_chi2_abs_max": 0.5,
        "chi2_at_0297_atol": 2e-2,
    }
    passed = (
        abs(om_fit - 0.297) <= 0.005
        and abs(fit_res.primary.chi2 - 10.201) <= 0.05
        and abs(delta_chi2) < 0.5
        and abs(ev_ref.chi2 - 10.2010426) <= 2e-2
    )
    return CheckResult(
        check_id="IHD-CAL-017-DESI-BAO",
        benchmark="IHD-CAL-017 (DESI DR2 13-point BAO)",
        status="PASS" if passed else "FAIL",
        measured=measured,
        expected=expected,
        tolerance=tolerance,
        backend="pure-python",
        notes="Analytically profiled BAO scale A_bao over 13x13 Cholesky covariance.",
    )


def _check_cal_017_sdss_grid(
    desi: GaussianDataset, sdss: TabulatedGridDataset
) -> CheckResult:
    tp = build_model(Branch.THEORY_PLANCK)
    rd_tp = float(BRANCH_PRESETS[Branch.THEORY_PLANCK].r_d or 147.34673351880414)
    ev_sdss = evaluate_likelihood(tp, sdss, profile_nuisance=False, r_d=rd_tp)
    ev_desi = evaluate_likelihood(tp, desi, profile_nuisance=False, r_d=rd_tp)
    ev_joint = evaluate_likelihood(tp, JointDataset([desi, sdss]), profile_nuisance=False, r_d=rd_tp)

    dv_over_rd = float(D_V(tp, 0.15) / rd_tp)
    ref_mean = float(sdss.metadata["reference_mean"])
    chi2_min, oob_min = sdss.eval_chi2({"DV_over_rd": ref_mean})

    measured = {
        "dv_over_rd_z015": dv_over_rd,
        "chi2_theory_planck": float(ev_sdss.chi2),
        "chi2_at_ref_mean": float(chi2_min),
        "oob_at_ref_mean": bool(oob_min),
        "joint_additivity_err": abs(float(ev_joint.chi2 - (ev_desi.chi2 + ev_sdss.chi2))),
    }
    expected = {
        "dv_over_rd_z015": 4.28028225,
        "chi2_theory_planck": 1.215712,
        "chi2_at_ref_mean_max": 1e-4,
        "oob_at_ref_mean": False,
        "joint_additivity_err": 0.0,
    }
    tolerance = {
        "dv_over_rd_atol": 1e-4,
        "chi2_theory_planck_atol": 1e-3,
        "joint_additivity_atol": 1e-12,
    }
    passed = (
        (not oob_min)
        and chi2_min < 1e-4
        and abs(dv_over_rd - 4.28028225) <= 1e-4
        and abs(ev_sdss.chi2 - 1.215712) <= 1e-3
        and measured["joint_additivity_err"] <= 1e-12
    )
    return CheckResult(
        check_id="IHD-CAL-017-SDSS-GRID",
        benchmark="IHD-CAL-017 (SDSS DR16 MGS Tabulated Grid)",
        status="PASS" if passed else "FAIL",
        measured=measured,
        expected=expected,
        tolerance=tolerance,
        backend="pure-python",
        notes="Verified 1D spline grid evaluation and JointDataset additivity.",
    )


def _check_cal_019_growth() -> CheckResult:
    frozen = build_model(Branch.FROZEN)
    z_eval = np.array([0.0, 0.51, 1.48], dtype=float)
    fs8 = np.asarray(f_sigma8(frozen, z_eval, sigma8_0=0.803975397912001), dtype=float)
    expected_fs8 = np.array([0.418134, 0.467476, 0.373958], dtype=float)
    pb1 = pb1_noslip_status()
    rel_errs = np.abs(fs8 - expected_fs8) / expected_fs8

    measured = {
        "z": z_eval.tolist(),
        "fsigma8": fs8.tolist(),
        "max_rel_err": float(np.max(rel_errs)),
        "pb1_noslip": {
            "mu": pb1["mu"],
            "Sigma": pb1["Sigma"],
            "gamma_slip": pb1["gamma_slip"],
            "c_T": pb1["c_T"],
        },
    }
    expected = {
        "z": z_eval.tolist(),
        "fsigma8": expected_fs8.tolist(),
        "pb1_noslip": {"mu": 1.0, "Sigma": 1.0, "gamma_slip": 1.0, "c_T": 1.0},
    }
    passed = bool(
        np.allclose(fs8, expected_fs8, rtol=5e-4, atol=0.0)
        and (pb1["mu"], pb1["Sigma"], pb1["gamma_slip"], pb1["c_T"]) == (1.0, 1.0, 1.0, 1.0)
    )
    return CheckResult(
        check_id="IHD-CAL-019-GROWTH",
        benchmark="IHD-CAL-019 (Linear Growth ODE & P-B1 No-Slip)",
        status="PASS" if passed else "FAIL",
        measured=measured,
        expected=expected,
        tolerance={"rtol": 5e-4},
        backend="pure-python",
        notes=(
            "Pure-Python ODE with Omega_r0=9e-5; IHD-CAL-019 CAMB mnu=0.06 at z=0 "
            "is 0.418818 (0.16% higher)."
        ),
    )


def _check_cal_022_sn_offset() -> CheckResult:
    """Verify IHD-CAL-022 distance-modulus offset profiling and correlated binning across z=0.05..2.087."""
    tp = build_model(Branch.THEORY_PLANCK)
    frozen = build_model(Branch.FROZEN)
    lcdm_matched = LCDMModel(omega_m0=tp.omega_m0, H0=tp.H0, omega_r0=tp.omega_r0)
    z_sn = np.array([0.05, 0.25, 0.5, 1.0, 1.5, 2.087], dtype=float)
    mu_tp = np.asarray(distance_modulus(tp, z_sn), dtype=float)
    mu_fr = np.asarray(distance_modulus(frozen, z_sn), dtype=float)
    mu_lc = np.asarray(distance_modulus(lcdm_matched, z_sn), dtype=float)

    dmu_vs_frozen = mu_tp - mu_fr
    dmu_vs_lcdm = mu_tp - mu_lc
    expected_dmu_frozen = np.array(
        [
            -0.003515330497833702,
            -0.003444451678390692,
            -0.0033656802566426336,
            -0.0032479730744086055,
            -0.003172382347138125,
            -0.0031158305791691987,
        ],
        dtype=float,
    )
    expected_dmu_lcdm = np.array(
        [
            -0.00012165576711709036,
            -0.0005482374400074264,
            -0.0009294570983371386,
            -0.0012833985188649422,
            -0.0013539500465213905,
            -0.0013198914867231792,
        ],
        dtype=float,
    )

    delta_m_true = -19.253
    cov = np.eye(len(z_sn), dtype=float) * (0.015**2)
    for i in range(len(z_sn) - 1):
        cov[i, i + 1] = 0.25 * (0.015**2)
        cov[i + 1, i] = 0.25 * (0.015**2)

    sn_ds = GaussianDataset(
        name="cal022_sn_ref",
        z=z_sn,
        observables=[Observable.MU] * len(z_sn),
        values=mu_tp + delta_m_true,
        cov=cov,
    )
    ev = evaluate_likelihood(tp, sn_ds, profile_nuisance=True)
    dm_prof = float(ev.profiled_nuisances["delta_M"])
    ev_fr = evaluate_likelihood(frozen, sn_ds, profile_nuisance=True)
    assert ev_fr.residuals is not None
    binned = binned_covariance_residuals(z_sn, ev_fr.residuals, cov, n_bins=3)
    bin_eigs = np.linalg.eigvalsh(binned["cov_bin"])

    measured = {
        "z": z_sn.tolist(),
        "delta_mu_tp_minus_frozen": dmu_vs_frozen.tolist(),
        "delta_mu_tp_minus_matched_lcdm": dmu_vs_lcdm.tolist(),
        "profiled_delta_M": dm_prof,
        "chi2_self_after_profiling": float(ev.chi2),
        "chi2_frozen_after_profiling": float(ev_fr.chi2),
        "binned_min_eig": float(np.min(bin_eigs)),
    }
    expected = {
        "delta_mu_tp_minus_frozen": expected_dmu_frozen.tolist(),
        "delta_mu_tp_minus_matched_lcdm": expected_dmu_lcdm.tolist(),
        "profiled_delta_M": delta_m_true,
        "chi2_self_after_profiling": 0.0,
    }
    tolerance = {
        "delta_mu_atol": 1e-7,
        "delta_M_atol": 1e-10,
        "chi2_self_atol": 1e-12,
    }
    passed = (
        bool(np.allclose(dmu_vs_frozen, expected_dmu_frozen, atol=1e-7, rtol=0.0))
        and bool(np.allclose(dmu_vs_lcdm, expected_dmu_lcdm, atol=1e-7, rtol=0.0))
        and abs(dm_prof - delta_m_true) <= 1e-10
        and float(ev.chi2) <= 1e-12
        and float(np.min(bin_eigs)) > 0.0
    )
    return CheckResult(
        check_id="IHD-CAL-022-SN-OFFSET",
        benchmark="IHD-CAL-022 (SN Distance-Modulus Offset Profiling)",
        status="PASS" if passed else "FAIL",
        measured=measured,
        expected=expected,
        tolerance=tolerance,
        backend="pure-python",
        notes=(
            "Analytic reference check for IHD-CAL-022 distance-modulus offset profiling "
            "Delta_mu(z=0.05..2.087) on THEORY_PLANCK vs FROZEN (IHD-CAL-016) and matched LCDM. "
            "Full multi-thousand-lightcurve Pantheon+, Union3, and DES-SN5YR catalogs are "
            "fetched externally rather than bundled inside ihd-cosmo."
        ),
    )


def _check_cal_036_floor_band() -> CheckResult:
    tp = build_model(Branch.THEORY_PLANCK)
    assert isinstance(tp, IHDModel)
    z_probe = np.array([0.0, 0.5, 1.0, 2.0, 10.0], dtype=float)
    diag = ihd_native_diagnostics(tp, z_probe)
    fr = np.asarray(diag["floor_ratio"], dtype=float)

    z_h = np.array([0.1, 0.25, 0.35, 0.5, 0.65, 0.75, 0.9, 1.15, 1.4, 1.7, 2.0, 2.3])
    hz = np.asarray(tp.H(z_h), dtype=float)
    ds_h = GaussianDataset(
        name="cal036_hz_synth",
        z=z_h,
        observables=[Observable.H_Z] * len(z_h),
        values=hz,
        cov=np.diag((0.02 * hz) ** 2),
    )
    fe = floor_by_epoch(ds_h, tp, [0.0, 0.4, 0.8, 1.5, 2.4])

    measured = {
        "floor_band": list(diag["floor_band"]),
        "floor_ratio": fr.tolist(),
        "floor_ratio_z0": float(fr[0]),
        "epoch_all_in_band": bool(fe["all_in_band"]),
        "epoch_rho_over_eps": np.asarray(fe["rho_I_over_eps_I"], dtype=float).tolist(),
    }
    expected = {
        "floor_band": [0.978, 1.0],
        "floor_ratio_z0": 0.98073186,
        "monotonic_increasing": True,
        "epoch_all_in_band": True,
    }
    passed = (
        diag["floor_band"] == (0.978, 1.0)
        and bool(np.all((fr >= 0.978) & (fr <= 1.0)))
        and bool(np.all(np.diff(fr) > 0.0))
        and abs(float(fr[0]) - 0.98073186) <= 1e-6
        and bool(fe["all_in_band"])
    )
    return CheckResult(
        check_id="IHD-CAL-036-FLOOR-BAND",
        benchmark="IHD-CAL-036 (Floor Ratio & Epoch Band [0.978, 1.0])",
        status="PASS" if passed else "FAIL",
        measured=measured,
        expected=expected,
        tolerance={"floor_ratio_z0_atol": 1e-6, "band": [0.978, 1.0]},
        backend="pure-python",
        notes="Verified F_I(z) inside [0.978, 1.0] falsifier band and floor_by_epoch recovery.",
    )


def _check_cal_039_delta_z0(res20: GaussianDataset) -> CheckResult:
    tp = build_model(Branch.THEORY_PLANCK)
    frozen = build_model(Branch.FROZEN)
    assert isinstance(tp, IHDModel) and isinstance(frozen, IHDModel)

    h_eps_tp = math.sqrt(tp.alpha_I) * tp.H0
    delta_0_analytic = 1.0 / math.sqrt(1.0 + (tp.H0 / h_eps_tp) ** 2)
    delta_0_tp = float(tp.Delta(0.0))
    delta_0_frozen = float(frozen.Delta(0.0))

    max_h_after = float(np.max(np.abs(res20.metadata["H_residual_after_pct"])))
    max_dm_after = float(np.max(np.abs(res20.metadata["DM_residual_after_pct"])))

    measured = {
        "Delta_0_theory_planck": delta_0_tp,
        "Delta_0_analytic": delta_0_analytic,
        "H_eps_theory_planck": h_eps_tp,
        "Delta_0_frozen": delta_0_frozen,
        "n_objects_20obj": int(res20.n_data),
        "max_H_residual_after_pct": max_h_after,
        "max_DM_residual_after_pct": max_dm_after,
    }
    expected = {
        "Delta_0_theory_planck": 0.6433146867,
        "Delta_0_consistency_atol": 1e-13,
        "n_objects_20obj": 20,
        "max_residual_after_pct_limit": 0.03,
    }
    passed = (
        abs(delta_0_tp - tp.Delta_0) <= 1e-13
        and abs(delta_0_tp - delta_0_analytic) <= 1e-13
        and abs(delta_0_tp - 0.6433146867) <= 1e-8
        and abs(delta_0_frozen - frozen.Delta_0) <= 1e-13
        and res20.n_data == 20
        and bool(res20.metadata.get("is_diagnostic_only"))
        and max_h_after < 0.03
        and max_dm_after < 0.03
    )
    return CheckResult(
        check_id="IHD-CAL-039-DELTA-Z0",
        benchmark="IHD-CAL-039 (Master Horizon Coordinate Delta(z=0) & 20-Object Residuals)",
        status="PASS" if passed else "FAIL",
        measured=measured,
        expected=expected,
        tolerance={"Delta_0_atol": 1e-8, "identity_atol": 1e-13, "residual_pct_max": 0.03},
        backend="pure-python",
        notes="Verified Delta(0) = [1 + (H0/H_eps)^2]^(-1/2) and 20-object diagnostic fixture.",
    )


def _check_id_exact_diff() -> CheckResult:
    frozen = build_model(Branch.FROZEN)
    assert isinstance(frozen, IHDModel)
    lcdm = LCDMModel(omega_m0=frozen.omega_m0, H0=frozen.H0, omega_r0=frozen.omega_r0)
    z = np.array([0.0, 0.5, 1.0, 2.0, 10.0], dtype=float)
    lhs = np.asarray(frozen.E2(z), dtype=float) - np.asarray(lcdm.E2(z), dtype=float)
    rhs = np.asarray(frozen.delta_E2_vs_lcdm(z), dtype=float)
    max_abs = float(np.max(np.abs(lhs - rhs)))
    passed = bool(np.allclose(lhs, rhs, rtol=1e-12, atol=1e-13))
    return CheckResult(
        check_id="ID-EXACT-DIFF",
        benchmark="Analytic E2_IHD - E2_LCDM Identity",
        status="PASS" if passed else "FAIL",
        measured={"max_abs_err": max_abs, "values": rhs.tolist()},
        expected={"max_abs_err_bound": 1e-13, "values": lhs.tolist()},
        tolerance={"rtol": 1e-12, "atol": 1e-13},
        backend="pure-python",
        notes="Checks E_IHD^2 - E_LCDM^2 == (alpha_I / L_hbar) * (g(Delta_0) - g(Delta(z))).",
    )


def _check_id_flat_limit() -> CheckResult:
    m_flat = IHDModel(omega_m0=0.3075, H0=67.89, L=1.0e8)
    lcdm = LCDMModel(omega_m0=0.3075, H0=67.89)
    z = np.linspace(0.0, 3.0, 25)
    e_ihd = np.asarray(m_flat.E(z), dtype=float)
    e_lcdm = np.asarray(lcdm.E(z), dtype=float)
    max_rel = float(np.max(np.abs(e_ihd - e_lcdm) / e_lcdm))
    passed = max_rel <= 1e-7
    return CheckResult(
        check_id="ID-FLAT-LIMIT",
        benchmark="Flat Limit L -> inf Recovers LCDM",
        status="PASS" if passed else "FAIL",
        measured={"max_rel_diff": max_rel},
        expected={"max_rel_diff_bound": 1e-7},
        tolerance={"rtol": 1e-7},
        backend="pure-python",
        notes="Evaluated at L = 1e8 over z in [0, 3].",
    )


def _check_id_cholesky_vs_inv(desi: GaussianDataset) -> CheckResult:
    tp = build_model(Branch.THEORY_PLANCK)
    rd_tp = float(BRANCH_PRESETS[Branch.THEORY_PLANCK].r_d or 147.34673351880414)
    ev = evaluate_likelihood(tp, desi, profile_nuisance=False, r_d=rd_tp)
    assert ev.residuals is not None and ev.whitened_pulls is not None
    chi2_inv = float(ev.residuals @ np.linalg.inv(desi.cov) @ ev.residuals)
    chi2_white = float(np.sum(ev.whitened_pulls**2))
    diff_inv = abs(float(ev.chi2) - chi2_inv)
    diff_white = abs(float(ev.chi2) - chi2_white)
    passed = diff_inv <= 1e-10 and diff_white <= 1e-12
    return CheckResult(
        check_id="ID-CHOLESKY-VS-INV",
        benchmark="Cholesky vs Direct Covariance Inverse",
        status="PASS" if passed else "FAIL",
        measured={
            "chi2_cholesky": float(ev.chi2),
            "chi2_inv": chi2_inv,
            "chi2_whitened": chi2_white,
            "abs_diff_inv": diff_inv,
            "abs_diff_whitened": diff_white,
        },
        expected={"abs_diff_inv_max": 1e-10, "abs_diff_whitened_max": 1e-12},
        tolerance={"abs_diff_inv": 1e-10, "abs_diff_whitened": 1e-12},
        backend="pure-python",
        notes="Exact agreement between Cholesky solve_triangular and np.linalg.inv on DESI DR2.",
    )


def _skip_camb_check(check_id: str, benchmark: str, expected: Any, tolerance: Any) -> CheckResult:
    return CheckResult(
        check_id=check_id,
        benchmark=benchmark,
        status="SKIP",
        measured=None,
        expected=expected,
        tolerance=tolerance,
        backend="camb-background",
        notes="Optional [camb] package is not installed; install with `pip install 'ihd-cosmo[camb]'`.",
    )


def _check_cal_017_cmb_prior(
    desi: GaussianDataset, desi_cmb: GaussianDataset
) -> CheckResult:
    expected = {"theta_star": 0.01041, "cmb_chi2_max": 5.0}
    tolerance = {"theta_star_rtol": 5e-4, "cmb_chi2_max": 5.0}
    if not is_camb_available():
        return _skip_camb_check(
            "IHD-CAL-017-CMB-PRIOR",
            "IHD-CAL-017_CMB_Prior (DESI DR2 Appendix A + BAO)",
            expected,
            tolerance,
        )
    tp = build_model(Branch.THEORY_PLANCK)
    ev_cmb = evaluate_likelihood(tp, desi_cmb, omega_b=_THEORY_OMEGA_B, backend="camb-background")
    ev_joint = evaluate_likelihood(
        tp,
        JointDataset([desi, desi_cmb]),
        profile_nuisance=False,
        omega_b=_THEORY_OMEGA_B,
        backend="camb-background",
    )
    res = camb_background(tp, omega_b=_THEORY_OMEGA_B, omega_c=_THEORY_OMEGA_C)
    measured = {
        "theta_star": float(res.theta_star),
        "cmb_chi2": float(ev_cmb.chi2),
        "joint_chi2": float(ev_joint.chi2),
        "joint_cmb_chi2": float(ev_joint.per_probe_chi2["cmb_desi_app_a"]),
    }
    passed = (
        math.isfinite(ev_cmb.chi2)
        and ev_cmb.chi2 < 5.0
        and math.isclose(ev_joint.per_probe_chi2["cmb_desi_app_a"], ev_cmb.chi2, rel_tol=1e-12)
        and math.isclose(res.theta_star, 0.01041, rel_tol=5e-4)
    )
    return CheckResult(
        check_id="IHD-CAL-017-CMB-PRIOR",
        benchmark="IHD-CAL-017_CMB_Prior (DESI DR2 Appendix A + BAO)",
        status="PASS" if passed else "FAIL",
        measured=measured,
        expected=expected,
        tolerance=tolerance,
        backend="camb-background",
        notes="CAMB background DarkEnergyPPF evaluation against cmb_desi_app_a + desi_dr2_bao.",
    )


def _check_cal_021_theory_planck() -> CheckResult:
    expected = {
        "r_drag": 147.34673351880414,
        "theta_star": 0.0104126,
    }
    tolerance = {
        "r_drag_rtol": 5e-4,
        "theta_star_rtol": 5e-4,
        "camb_vs_pure_python_rtol": 2e-3,
    }
    if not is_camb_available():
        return _skip_camb_check(
            "IHD-CAL-021-THEORY-PLANCK",
            "IHD-CAL-021 (Theory-Planck CAMB Background)",
            expected,
            tolerance,
        )
    tp = build_model(Branch.THEORY_PLANCK)
    res = camb_background(tp, omega_b=_THEORY_OMEGA_B, omega_c=_THEORY_OMEGA_C)
    dm_camb = float(res.D_M(0.51))
    h_camb = float(res.H(0.51))
    dm_py = float(D_M(tp, 0.51))
    h_py = float(tp.H(0.51))
    measured = {
        "r_drag": float(res.r_drag),
        "theta_star": float(res.theta_star),
        "D_M_051_camb": dm_camb,
        "D_M_051_pure_python": dm_py,
        "H_051_camb": h_camb,
        "H_051_pure_python": h_py,
    }
    passed = (
        math.isclose(res.r_drag, 147.34673351880414, rel_tol=5e-4)
        and math.isclose(res.theta_star, 0.0104126, rel_tol=5e-4)
        and math.isclose(dm_camb, dm_py, rel_tol=2e-3)
        and math.isclose(h_camb, h_py, rel_tol=2e-3)
    )
    return CheckResult(
        check_id="IHD-CAL-021-THEORY-PLANCK",
        benchmark="IHD-CAL-021 (Theory-Planck CAMB Background)",
        status="PASS" if passed else "FAIL",
        measured=measured,
        expected=expected,
        tolerance=tolerance,
        backend="camb-background",
        notes="CAMB DarkEnergyPPF with mnu=0.06 vs pure-Python Omega_r0=9e-5 (within 0.2%).",
    )


def _check_cal_054_euclid_2027(euclid: GaussianDataset) -> CheckResult:
    expected = {
        "r_drag": 147.3467335,
        "D_M_over_rd_z1": 23.002524,
        "D_H_over_rd_z1": 16.863373,
        "euclid_chi2_max": 1.0,
    }
    tolerance = {"rtol": 5e-4, "euclid_chi2_max": 1.0}
    if not is_camb_available():
        return _skip_camb_check(
            "IHD-CAL-054-EUCLID-2027",
            "IHD-CAL-054 (Euclid 2027 Blind Forecast)",
            expected,
            tolerance,
        )
    tp = build_model(Branch.THEORY_PLANCK)
    res = camb_background(tp, omega_b=_THEORY_OMEGA_B, omega_c=_THEORY_OMEGA_C)
    dm_rd_1 = float(res.D_M(1.0) / res.r_drag)
    dh_rd_1 = float(res.D_H(1.0) / res.r_drag)
    sigma8_tp = float(BRANCH_PRESETS[Branch.THEORY_PLANCK].sigma_8 or 0.8075215141193277)
    ev_euc = evaluate_likelihood(
        tp,
        euclid,
        profile_nuisance=False,
        r_d=res.r_drag,
        sigma8_0=sigma8_tp,
        omega_b=_THEORY_OMEGA_B,
        backend="camb-background",
    )
    measured = {
        "r_drag": float(res.r_drag),
        "D_M_over_rd_z1": dm_rd_1,
        "D_H_over_rd_z1": dh_rd_1,
        "euclid_chi2": float(ev_euc.chi2),
    }
    passed = (
        math.isclose(res.r_drag, 147.3467335, rel_tol=5e-4)
        and math.isclose(dm_rd_1, 23.002524, rel_tol=5e-4)
        and math.isclose(dh_rd_1, 16.863373, rel_tol=5e-4)
        and math.isfinite(ev_euc.chi2)
        and ev_euc.chi2 < 1.0
    )
    return CheckResult(
        check_id="IHD-CAL-054-EUCLID-2027",
        benchmark="IHD-CAL-054 (Euclid 2027 Blind Forecast)",
        status="PASS" if passed else "FAIL",
        measured=measured,
        expected=expected,
        tolerance=tolerance,
        backend="camb-background",
        notes="Verified CAMB r_drag, D_M(1.0)/r_d, D_H(1.0)/r_d, and 4-bin forecast chi2.",
    )


def run_verification(
    suite: str = "core",
    *,
    out_dir: str | Path | None = None,
) -> VerificationReport:
    """Run the ``core`` (pure-Python) or ``full`` (+ optional CAMB) verification suite."""
    if suite not in _VALID_SUITES:
        raise ValueError(
            f"Unknown verification suite {suite!r}; expected one of {_VALID_SUITES}."
        )

    desi = load_builtin("desi_dr2_bao")
    sdss = load_builtin("sdss_dr16_grid")
    res20 = load_builtin("ihd_20obj_residuals")
    assert isinstance(desi, GaussianDataset)
    assert isinstance(sdss, TabulatedGridDataset)
    assert isinstance(res20, GaussianDataset)

    input_sha256: dict[str, str] = {
        "desi_dr2_bao_mean.txt": str(desi.sha256 or compute_file_sha256(DATA_DIR / "desi_dr2_bao_mean.txt")),
        "desi_dr2_bao_cov.txt": str(
            desi.metadata.get("cov_sha256") or compute_file_sha256(DATA_DIR / "desi_dr2_bao_cov.txt")
        ),
        "sdss_dr16_grid_fixture.json": str(
            sdss.sha256 or compute_file_sha256(DATA_DIR / "sdss_dr16_grid_fixture.json")
        ),
        "ihd_20obj_residuals.csv": str(
            res20.sha256 or compute_file_sha256(DATA_DIR / "ihd_20obj_residuals.csv")
        ),
    }

    checks: list[CheckResult] = [
        _run_guarded_check(
            "IHD-CAL-016-BG",
            "IHD-CAL-016 (Frozen Background & Milestones)",
            "pure-python",
            _check_cal_016_bg,
        ),
        _run_guarded_check(
            "IHD-CAL-017-DESI-BAO",
            "IHD-CAL-017 (DESI DR2 13-point BAO)",
            "pure-python",
            lambda: _check_cal_017_desi_bao(desi),
        ),
        _run_guarded_check(
            "IHD-CAL-017-SDSS-GRID",
            "IHD-CAL-017 (SDSS DR16 MGS Tabulated Grid)",
            "pure-python",
            lambda: _check_cal_017_sdss_grid(desi, sdss),
        ),
        _run_guarded_check(
            "IHD-CAL-019-GROWTH",
            "IHD-CAL-019 (Linear Growth ODE & P-B1 No-Slip)",
            "pure-python",
            _check_cal_019_growth,
        ),
        _run_guarded_check(
            "IHD-CAL-022-SN-OFFSET",
            "IHD-CAL-022 (SN Distance-Modulus Offset Profiling)",
            "pure-python",
            _check_cal_022_sn_offset,
        ),
        _run_guarded_check(
            "IHD-CAL-036-FLOOR-BAND",
            "IHD-CAL-036 (Floor Ratio & Epoch Band [0.978, 1.0])",
            "pure-python",
            _check_cal_036_floor_band,
        ),
        _run_guarded_check(
            "IHD-CAL-039-DELTA-Z0",
            "IHD-CAL-039 (Master Horizon Coordinate Delta(z=0) & 20-Object Residuals)",
            "pure-python",
            lambda: _check_cal_039_delta_z0(res20),
        ),
        _run_guarded_check(
            "ID-EXACT-DIFF",
            "Analytic E2_IHD - E2_LCDM Identity",
            "pure-python",
            _check_id_exact_diff,
        ),
        _run_guarded_check(
            "ID-FLAT-LIMIT",
            "Flat Limit L -> inf Recovers LCDM",
            "pure-python",
            _check_id_flat_limit,
        ),
        _run_guarded_check(
            "ID-CHOLESKY-VS-INV",
            "Cholesky vs Direct Covariance Inverse",
            "pure-python",
            lambda: _check_id_cholesky_vs_inv(desi),
        ),
    ]

    if suite == "full":
        desi_cmb = load_builtin("cmb_desi_app_a")
        euclid = load_builtin("euclid_2027_blind")
        assert isinstance(desi_cmb, GaussianDataset)
        assert isinstance(euclid, GaussianDataset)
        input_sha256["cmb_priors.json"] = str(
            desi_cmb.sha256 or compute_file_sha256(DATA_DIR / "cmb_priors.json")
        )
        input_sha256["euclid_2027_blind.json"] = str(
            euclid.sha256 or compute_file_sha256(DATA_DIR / "euclid_2027_blind.json")
        )
        checks.extend(
            [
                _run_guarded_check(
                    "IHD-CAL-017-CMB-PRIOR",
                    "IHD-CAL-017_CMB_Prior (DESI DR2 Appendix A + BAO)",
                    "camb-background",
                    lambda: _check_cal_017_cmb_prior(desi, desi_cmb),
                ),
                _run_guarded_check(
                    "IHD-CAL-021-THEORY-PLANCK",
                    "IHD-CAL-021 (Theory-Planck CAMB Background)",
                    "camb-background",
                    _check_cal_021_theory_planck,
                ),
                _run_guarded_check(
                    "IHD-CAL-054-EUCLID-2027",
                    "IHD-CAL-054 (Euclid 2027 Blind Forecast)",
                    "camb-background",
                    lambda: _check_cal_054_euclid_2027(euclid),
                ),
            ]
        )

    any_failed = any(c.status == "FAIL" for c in checks)
    report = VerificationReport(
        suite=suite,
        overall_status="FAIL" if any_failed else "PASS",
        checks=checks,
        environment=_collect_environment(),
        input_sha256=input_sha256,
    )
    if out_dir is not None:
        report.write_bundle(out_dir)
    return report
