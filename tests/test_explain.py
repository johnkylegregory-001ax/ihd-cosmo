"""Tests for equation explainer and scientific provenance metadata."""

from __future__ import annotations

import json
import math

import pytest

from ihd_cosmo.constants import (
    AUDIT_STAMP_LEGACY,
    BRANCH_PRESETS,
    L_HBAR,
    L_OLD,
    Branch,
)
from ihd_cosmo.explain import EXPLAIN_CATALOG, Explanation, explain
from ihd_cosmo.physics import (
    D_A,
    D_H,
    D_L,
    D_M,
    D_V,
    S8,
    build_model,
    cmb_distance_priors_analytic,
    distance_modulus,
    f_sigma8,
    ihd_native_diagnostics,
    lensing_efficiency,
    pb1_noslip_status,
    sound_horizon_eh98,
)


def test_explain_catalog_covers_core_observables_and_branches():
    for key in (
        "E_z",
        "Delta",
        "F_I",
        "Omega_I",
        "floor_ratio",
        "D_M",
        "D_H",
        "D_V",
        "mu",
        "fsigma8",
        "pb1_noslip",
        "frozen",
        "theory-planck",
        "theory-closure",
    ):
        assert key in EXPLAIN_CATALOG


def test_explain_evaluates_numerical_trace_and_carries_governance_metadata():
    exp = explain("E_z", branch=Branch.FROZEN, z=0.51)
    assert isinstance(exp, Explanation)
    assert r"\operatorname{artanh}" in exp.latex or r"\mathrm{artanh}" in exp.latex
    assert "D16.1-1" in exp.decision_ids
    assert exp.evidence_class in {"I", "C", "N", "D", "O"}
    assert exp.trace is not None and "Delta" in exp.trace and "F_I" in exp.trace and "E" in exp.trace
    md = exp.to_markdown()
    assert "PSD-3" in md and "73.028468" in md


def test_explain_unknown_target_raises_helpful_error():
    with pytest.raises(KeyError, match="Unknown target"):
        explain("nonexistent_observable")


def test_explain_all_catalog_entries_metadata_and_serialization():
    ihd_branches = {
        Branch.FROZEN.value,
        Branch.THEORY_PLANCK.value,
        Branch.THEORY_REGISTERED.value,
        Branch.THEORY_CLOSURE.value,
        Branch.FREE.value,
    }
    for key in EXPLAIN_CATALOG:
        exp = explain(key)
        assert exp.target == key
        assert exp.title
        assert exp.latex
        assert exp.plain_english
        assert isinstance(exp.symbols, dict) and len(exp.symbols) > 0
        assert exp.governing_revision
        assert len(exp.decision_ids) > 0
        assert exp.evidence_class in {"I", "C", "N", "D", "O"}
        assert exp.maturity in {"H0", "H1", "H2", "H3"}
        assert exp.trace is None
        assert exp.legacy_audit is False
        assert exp.audit_stamp is None

        if key in ihd_branches or key not in {Branch.LCDM.value, Branch.W0WA.value}:
            gate_blob = " ".join(exp.open_gates)
            assert "PSD-3" in gate_blob
            assert "PSD-8" in gate_blob
            assert "CL-ε" in gate_blob
            ret_blob = " ".join(exp.retirement_notes)
            assert "73.9474" in ret_blob
            assert "Rev 7.1" in ret_blob
            assert "c_T" in ret_blob or "tensor mass" in ret_blob.lower()

        as_dict = exp.to_dict()
        dumped = json.dumps(as_dict)
        assert dumped
        assert as_dict["target"] == key
        assert as_dict["audit_stamp"] is None

        md = exp.to_markdown()
        assert exp.title in md
        assert exp.latex in md


def test_explain_all_catalog_entries_with_z_trace():
    z_eval = 0.51
    for key in EXPLAIN_CATALOG:
        exp = explain(key, branch=Branch.THEORY_PLANCK, z=z_eval)
        assert exp.trace is not None
        assert math.isclose(exp.trace["z"], z_eval, rel_tol=0.0, abs_tol=1e-15)
        assert math.isfinite(exp.trace["E"])
        assert math.isfinite(exp.trace["H"])

        if key not in (Branch.LCDM.value, Branch.W0WA.value):
            for field in ("Delta", "g_Delta", "F_I", "Omega_I", "w_I"):
                assert field in exp.trace
                assert math.isfinite(exp.trace[field])

        dumped = json.dumps(exp.to_dict())
        assert dumped
        md = exp.to_markdown()
        assert str(z_eval) in md


def test_explain_branch_specific_governance_and_presets():
    for br, expected_id in (
        (Branch.FROZEN, "D17.3A-6"),
        (Branch.THEORY_PLANCK, "IHD-CAL-021"),
        (Branch.THEORY_REGISTERED, "D17.3A-7"),
        (Branch.THEORY_CLOSURE, "IHD-CAL-031"),
        (Branch.FREE, "D16.1-1"),
    ):
        exp = explain(br.value, z=0.51)
        assert exp.branch == br.value
        assert expected_id in exp.decision_ids
        assert exp.evidence_class == BRANCH_PRESETS[br].evidence_class
        assert exp.maturity == BRANCH_PRESETS[br].maturity
        assert math.isclose(exp.band_constant, L_HBAR, rel_tol=1e-12)
        assert math.isclose(exp.trace["H"], build_model(br).H(0.51), rel_tol=1e-13)

    for br in (Branch.LCDM, Branch.W0WA):
        exp = explain(br.value, z=0.51)
        assert exp.branch == br.value
        assert exp.band_constant is None
        assert math.isclose(exp.trace["H"], build_model(br).H(0.51), rel_tol=1e-13)


def test_explain_trace_matches_physics_observables():
    z_eval = 0.51
    model = build_model(Branch.THEORY_PLANCK)
    sigma8_0 = BRANCH_PRESETS[Branch.THEORY_PLANCK].sigma_8
    assert sigma8_0 is not None
    diag = ihd_native_diagnostics(model, z_eval)

    assert math.isclose(explain("E_z", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], model.E(z_eval), rel_tol=1e-13)
    assert math.isclose(explain("H_z", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], model.H(z_eval), rel_tol=1e-13)
    assert math.isclose(explain("Delta", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], float(diag["Delta"][0]), rel_tol=1e-13)
    assert math.isclose(explain("F_I", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], float(diag["floor_ratio"][0]), rel_tol=1e-13)
    assert math.isclose(explain("floor_ratio", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], float(diag["floor_ratio"][0]), rel_tol=1e-13)
    assert math.isclose(explain("Omega_I", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], float(diag["Omega_I"][0]), rel_tol=1e-13)
    assert math.isclose(explain("D_M", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], D_M(model, z_eval), rel_tol=1e-13)
    assert math.isclose(explain("D_H", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], D_H(model, z_eval), rel_tol=1e-13)
    assert math.isclose(explain("D_V", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], D_V(model, z_eval), rel_tol=1e-13)
    assert math.isclose(explain("D_A", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], D_A(model, z_eval), rel_tol=1e-13)
    assert math.isclose(explain("D_L", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], D_L(model, z_eval), rel_tol=1e-13)
    assert math.isclose(explain("fsigma8", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], f_sigma8(model, z_eval, sigma8_0), rel_tol=1e-13)
    assert math.isclose(explain("S8", branch=Branch.THEORY_PLANCK, z=z_eval).trace["value"], S8(model, sigma8_0), rel_tol=1e-13)

    exp_lens = explain("lensing_efficiency", branch=Branch.THEORY_PLANCK, z=z_eval)
    assert math.isclose(
        exp_lens.trace["value"],
        lensing_efficiency(model, z_eval, exp_lens.trace["z_s_fiducial"]),
        rel_tol=1e-13,
    )

    exp_mu = explain("mu", branch=Branch.THEORY_PLANCK, z=z_eval)
    assert math.isclose(
        exp_mu.trace["value"],
        distance_modulus(model, z_eval),
        rel_tol=1e-13,
    )

    exp_pb1 = explain("pb1_noslip", branch=Branch.THEORY_PLANCK, z=z_eval)
    pb1 = pb1_noslip_status()
    assert exp_pb1.evidence_class == "I"
    assert "D16-13" in exp_pb1.decision_ids and "D16-14" in exp_pb1.decision_ids
    assert exp_pb1.trace["mu_grav"] == pb1["mu"] == 1.0
    assert exp_pb1.trace["Sigma"] == pb1["Sigma"] == 1.0
    assert exp_pb1.trace["c_T"] == pb1["c_T"] == 1.0

    exp_rd = explain("r_d", branch=Branch.THEORY_PLANCK, z=z_eval)
    omega_b_fid = exp_rd.trace["omega_b_fiducial"]
    assert math.isclose(
        exp_rd.trace["value"],
        sound_horizon_eh98(omega_b_fid, model.omega_m0, model.H0 / 100.0),
        rel_tol=1e-13,
    )

    exp_cmb = explain("cmb_priors", branch=Branch.THEORY_PLANCK, z=z_eval)
    priors = cmb_distance_priors_analytic(model, exp_cmb.trace["omega_b_fiducial"])
    assert math.isclose(exp_cmb.trace["R"], priors["R"], rel_tol=1e-13)
    assert math.isclose(exp_cmb.trace["l_A"], priors["l_A"], rel_tol=1e-13)


def test_explain_legacy_audit_stamps_dict_and_markdown():
    exp = explain("E_z", branch=Branch.FROZEN, z=0.51, legacy_audit=True)
    assert exp.legacy_audit is True
    assert exp.audit_stamp == AUDIT_STAMP_LEGACY
    assert math.isclose(exp.band_constant, L_OLD, rel_tol=1e-12)
    assert exp.trace is not None
    assert math.isclose(exp.trace["band_constant"], L_OLD, rel_tol=1e-12)
    assert exp.trace["audit_stamp"] == AUDIT_STAMP_LEGACY

    as_dict = exp.to_dict()
    assert as_dict["legacy_audit"] is True
    assert as_dict["audit_stamp"] == AUDIT_STAMP_LEGACY

    md = exp.to_markdown()
    assert AUDIT_STAMP_LEGACY in md
    assert "73.947406" in md

    exp_lcdm_legacy = explain("E_z", branch=Branch.LCDM, z=0.51, legacy_audit=True)
    assert exp_lcdm_legacy.to_dict()["audit_stamp"] == AUDIT_STAMP_LEGACY
    assert AUDIT_STAMP_LEGACY in exp_lcdm_legacy.to_markdown()


def test_explain_invalid_redshift_and_branch_guards():
    with pytest.raises(ValueError, match="non-negative"):
        explain("E_z", branch=Branch.FROZEN, z=-0.1)

    with pytest.raises(ValueError, match="finite"):
        explain("E_z", branch=Branch.FROZEN, z=float("nan"))

    with pytest.raises(ValueError, match="finite"):
        explain("E_z", branch=Branch.FROZEN, z=float("inf"))

    with pytest.raises(ValueError, match="strictly positive"):
        explain("mu", branch=Branch.FROZEN, z=0.0)

    with pytest.raises(ValueError, match="IHD branch"):
        explain("Delta", branch=Branch.LCDM, z=0.5)

    with pytest.raises(ValueError, match="Branch"):
        explain("E_z", branch="not_a_branch")  # type: ignore[arg-type]


def test_explain_comparator_branches_use_comparator_equations_and_clear_ihd_gates():
    exp_lcdm = explain("E_z", branch=Branch.LCDM, z=0.51)
    assert r"1 - \Omega_{m0} - \Omega_{r0}" in exp_lcdm.latex
    assert r"\alpha_I" not in exp_lcdm.latex
    assert r"L_{\hbar}" not in exp_lcdm.latex
    assert "Omega_de0" in exp_lcdm.symbols
    assert "alpha_I" not in exp_lcdm.symbols
    assert exp_lcdm.open_gates == ()
    assert exp_lcdm.retirement_notes == ()
    assert "D16.1-1" not in exp_lcdm.decision_ids
    assert math.isclose(exp_lcdm.trace["value"], build_model(Branch.LCDM).E(0.51), rel_tol=1e-13)

    exp_w0wa_ez = explain("E_z", branch=Branch.W0WA, z=0.51)
    assert r"\exp" in exp_w0wa_ez.latex and "w_0" in exp_w0wa_ez.latex
    assert r"\alpha_I" not in exp_w0wa_ez.latex
    assert exp_w0wa_ez.open_gates == ()
    assert exp_w0wa_ez.retirement_notes == ()

    exp_w0wa_eps = explain("eps_H", branch=Branch.W0WA, z=0.51)
    assert "w(z)" in exp_w0wa_eps.latex and r"f_{\mathrm{DE}}(z)" in exp_w0wa_eps.latex
    assert r"\alpha_I" not in exp_w0wa_eps.latex
    assert r"L_{\hbar}" not in exp_w0wa_eps.latex
    assert "w0" in exp_w0wa_eps.symbols and "wa" in exp_w0wa_eps.symbols
    assert exp_w0wa_eps.open_gates == ()
    assert exp_w0wa_eps.retirement_notes == ()
    assert math.isclose(
        exp_w0wa_eps.trace["value"],
        build_model(Branch.W0WA).eps_H(0.51),
        rel_tol=1e-13,
    )

    exp_lcdm_eps = explain("eps_H", branch=Branch.LCDM, z=0.51)
    assert r"\alpha_I" not in exp_lcdm_eps.latex
    assert exp_lcdm_eps.open_gates == ()
    assert exp_lcdm_eps.retirement_notes == ()

    exp_lcdm_dm = explain("D_M", branch=Branch.LCDM, z=0.51)
    assert exp_lcdm_dm.open_gates == ()
    assert exp_lcdm_dm.retirement_notes == ()
    assert "D16.1-1" not in exp_lcdm_dm.decision_ids

