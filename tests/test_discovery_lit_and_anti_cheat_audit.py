"""Unit tests for zero-fit literature envelopes, Pecunia-2025 BLIP, and anti-cheat veto auditor."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from kane3d.discovery.audit import (
    ADMISSIBLE_DIRT_BOUNDS,
    EXPERIMENTAL_SIGMA_MEAS,
    HARD_CONSERVATION_RESIDUAL_MAX,
    HARD_MAX_AST_PRIMITIVES,
    HARD_STAGE1_CU_CEILING,
    KANE3D_V250_PAPER_VAULT_SUMMARY,
    MATERIAL_ENVELOPES,
    MATERIAL_PARAMETER_ENVELOPES,
    PROTOCOL_SIGMA_MEAS,
    Q7_LIGAND_NOISE_ENVELOPE,
    VERIFIED_LITERATURE_ANCHORS,
    audit_campaign_report,
    audit_colab_provenance_payload,
    audit_column_config,
    audit_mdl_law,
    audit_minimax_certificate,
    audit_oracle_comparison_result,
    audit_pecunia_2025_detector_claim,
    audit_rag_citations_quarantine,
    compute_blackbody_photon_flux_cm2_s,
    compute_blip_detectivity_jones,
    get_admissible_dirt_bounds,
    get_explorer_parameter_bounds,
    get_material_envelope,
    get_protocol_sigma_meas,
    infer_expression_dimension,
    scan_embargo_and_quarantine_text,
    scan_embargo_and_quarantine_tree,
)
from kane3d.discovery.schemas import (
    BANNED_AST_MACROS,
    BarePrimitiveMDLLaw,
    ColumnDisorderConfig,
    MinimaxProtocolCertificate,
    OracleComparisonResult,
)


def _valid_hgte_config(**overrides: object) -> ColumnDisorderConfig:
    base = dict(
        material="HgTe",
        nx=2,
        ny=2,
        lz=20,
        dot_diameter_nm=6.4,
        neck_ratio=0.48,
        sigma_e_eV=0.022,
        p_intact=0.85,
        throat_trap_fraction=0.08,
        throat_trap_energy_eV=0.015,
        unpassivated_surface_fraction=0.10,
        biplane_step_parity=0,
        temperature_K=77.0,
        fermi_energy_eV=0.02,
        bias_V=0.05,
        magnetic_field_T=0.0,
        fluence_uJ_cm2=1.0,
        polaron_reorg_eV=0.008,
        collective_boson_rank_m=0,
        seed=42,
        card_sha256="dad88888f8bf815f2f3604856c739db00ba2d67b031a3280700015a3b64b7af2",
    )
    base.update(overrides)
    return ColumnDisorderConfig(**base)  # type: ignore[arg-type]


def _valid_oracle_result(tier: str = "colab-l4", precision_policy: str = "c64_f64_accum") -> OracleComparisonResult:
    return OracleComparisonResult(
        config=_valid_hgte_config(),
        tier=tier,
        precision_policy=precision_policy,
        quantum_conductance_G0=1.2e-2,
        quantum_j_dark_A_cm2=2.5e-4,
        quantum_fano_factor=0.38,
        quantum_absorption_int=1.1e4,
        classical_conductance_G0=4.0e-4,
        classical_j_dark_A_cm2=8.3e-6,
        classical_fano_factor=1.00,
        classical_absorption_int=1.05e4,
        conductance_ratio_q_over_c=30.0,
        fano_divergence=0.62,
        j_anomaly_score=30.5,
        stiff_pi={"Pi_dis": 0.45, "Pi_perc": 1.8},
        unitarity_residual=1.2e-14,
        hermiticity_residual=3.5e-15,
        kirchhoff_current_residual=2.1e-14,
        monomer_limit_residual=1.0e-15,
    )


def _valid_mdl_law(**overrides: object) -> BarePrimitiveMDLLaw:
    base = dict(
        law_id="law_a1_hgte_cliff",
        zone="A1",
        target_observable="conductance_ratio_q_over_c",
        expression_str="exp(div(sub(w_band_eV, sigma_e_eV), add(kT_eV, sigma_e_eV)))",
        ast_primitives_used=["exp", "div", "sub", "add"],
        primitive_count=4,
        output_dimension="[1]",
        ast_bits=24.0,
        error_bits=41.5,
        total_mdl_bits=65.5,
        train_r2_log=0.96,
        ood_holdout_r2_log=0.92,
        ood_median_rel_err=0.11,
        multiscale_closure_residual=1.0e-12,
        breakdown_boundaries=["Breaks down for p_intact < 0.45 below 3D percolation threshold"],
        macro_free_verified=True,
    )
    base.update(overrides)
    return BarePrimitiveMDLLaw(**base)  # type: ignore[arg-type]


def _valid_minimax_cert(**overrides: object) -> MinimaxProtocolCertificate:
    bounds = get_admissible_dirt_bounds()
    mid_point = {k: 0.5 * (v[0] + v[1]) for k, v in bounds.items()}
    base = dict(
        protocol_id="B1_B2_combined",
        target_anomaly_id="anom_a1_01",
        competing_hypothesis_l1="Quantum_Kramers_Resonant_Bridge",
        competing_hypothesis_l2="Classical_Kirchhoff_Pinhole_Crack_Adversary",
        admissible_dirt_bounds=bounds,
        worst_case_dirt_a1=dict(mid_point),
        worst_case_dirt_a2=dict(mid_point),
        delta_sep=0.54,
        sigma_meas=0.10,
        sep_over_sigma=5.4,
        passed_3sigma_gate=True,
        zero_posthoc_fit_verified=True,
        falsification_notes="Multi-mesa 5um lower envelope + same-pixel Fano/VRS eliminates static shunts.",
    )
    base.update(overrides)
    return MinimaxProtocolCertificate(**base)  # type: ignore[arg-type]


def test_zero_fit_literature_envelopes_and_blip_parity() -> None:
    assert set(MATERIAL_ENVELOPES.keys()) == {"HgTe", "PbSe", "PbS", "CsPbBr3"}
    assert set(MATERIAL_PARAMETER_ENVELOPES.keys()) == {"HgTe", "PbSe", "PbS", "CsPbBr3"}
    assert KANE3D_V250_PAPER_VAULT_SUMMARY["paper_count"] == 20
    assert KANE3D_V250_PAPER_VAULT_SUMMARY["all_envelopes_monotonic"] is True

    for mat in ("HgTe", "PbSe", "PbS", "CsPbBr3"):
        env = get_material_envelope(mat)
        assert env.neck_ratio_bounds == (0.30, 0.72)
        assert env.lz_bounds == (1, 20)
        box = get_explorer_parameter_bounds(mat)
        assert box["neck_ratio"] == (0.30, 0.72)
        assert box["dot_diameter_nm"][0] < box["dot_diameter_nm"][1]

    # Verify all 11 canonical Path B DirtParameters coordinates are registered in A_phys
    expected_dirt_keys = {
        "xi_def_nm",
        "rho_shunt_um2",
        "g_pinhole_S",
        "phi_pinhole_eV",
        "r_series_ohm_cm2",
        "dead_zone_fraction",
        "sigma_r_frac",
        "n_trap_cm3",
        "tau_gr_s",
        "e_bind_q7_eV",
        "alpha_q7_telegraph",
    }
    assert set(ADMISSIBLE_DIRT_BOUNDS.keys()) == expected_dirt_keys
    assert get_protocol_sigma_meas("B1_B2_combined") == pytest.approx(0.10)
    assert EXPERIMENTAL_SIGMA_MEAS["fano_factor"] == pytest.approx(0.05)
    assert Q7_LIGAND_NOISE_ENVELOPE.classical_poisson_shunt_fano == 1.0

    # Verify Section 7 primary literature anchors (Shaw, Machta, Ghosh, Gladkij, Raino, Lan, Pecunia, Guyot-Sionnest)
    required_anchors = {
        "Shaw2026_arXiv2509.22445",
        "MachtaSethna2013",
        "Ghosh2025_arXiv2511.02678",
        "Gladkij2026_PRB_arXiv2511.03600",
        "Raino2018",
        "Lan2020_P07",
        "Ackerman2018",
        "Tang2019",
        "LiuGuyotSionnest2014_JAP",
        "Melnychuk2018_Auger",
        "Pecunia2025",
    }
    assert required_anchors.issubset(set(VERIFIED_LITERATURE_ANCHORS.keys()))

    # Exact parity against kane3d v2.5.0 RC38 BLIP table (P18 Qin 2023 PV 2.50 um, 180 deg, unity QE = 4.9352485e12 Jones)
    phi_2p5 = compute_blackbody_photon_flux_cm2_s(cutoff_um=2.50, T_bg_K=300.0, fov_deg=180.0)
    assert phi_2p5 > 0.0
    d_blip_p18 = compute_blip_detectivity_jones(
        cutoff_um=2.50, T_bg_K=300.0, fov_deg=180.0, quantum_efficiency=1.0, mode="photovoltaic"
    )
    assert d_blip_p18 is not None
    assert d_blip_p18 == pytest.approx(4.935248512170751e12, rel=1.0e-9)

    # P17 Chu 2021 PC 2.50 um cutoff, 1.55 um signal, 180 deg, unity QE = 2.16364357e12 Jones
    d_blip_p17 = compute_blip_detectivity_jones(
        cutoff_um=2.50,
        T_bg_K=300.0,
        fov_deg=180.0,
        quantum_efficiency=1.0,
        mode="photoconductive",
        signal_wavelength_um=1.55,
    )
    assert d_blip_p17 is not None
    assert d_blip_p17 == pytest.approx(2.1636435676739902e12, rel=1.0e-9)


def test_mdl_ast_vetoes_banned_macros_dimensional_mismatch_bloat_and_fitted_constants() -> None:
    # 1. Valid macro-free bare-primitive law passes cleanly
    clean_law = _valid_mdl_law()
    v_pass = audit_mdl_law(clean_law)
    assert v_pass.passed and v_pass.status == "PASS"

    # Vector quantile / mean / scale_step dimensional propagation works cleanly
    dim_vec, prims, count = infer_expression_dimension(
        "div(quantile(neck_t_vec_eV, p_intact), add(kT_eV, mean(neck_t_vec_eV)))"
    )
    assert dim_vec.to_tag() == "[1]"
    assert count == 4
    assert prims == ["quantile", "mean", "add", "div"]

    # 2. Every banned textbook macro is VETOed
    for macro in BANNED_AST_MACROS:
        bad_macro_law = _valid_mdl_law(
            expression_str=f"{macro}(Pi_dis, p_intact)",
            ast_primitives_used=[macro],
            primitive_count=1,
        )
        verdict = audit_mdl_law(bad_macro_law)
        assert not verdict.passed and verdict.status == "VETO"
        assert any("macro" in msg.lower() for msg in verdict.violations)

    # 3. Dimensional mismatches (adding [E] + [1], or exp([E])) are VETOed
    bad_dim_add = _valid_mdl_law(
        expression_str="add(sigma_e_eV, neck_ratio)",
        ast_primitives_used=["add"],
        primitive_count=1,
    )
    v_dim1 = audit_mdl_law(bad_dim_add)
    assert not v_dim1.passed and any("Dimensional" in m for m in v_dim1.violations)

    bad_dim_exp = _valid_mdl_law(
        expression_str="exp(sigma_e_eV)",
        ast_primitives_used=["exp"],
        primitive_count=1,
    )
    v_dim2 = audit_mdl_law(bad_dim_exp)
    assert not v_dim2.passed and any("dimensionless" in m for m in v_dim2.violations)

    # 4. > 15 primitive bloat is VETOed
    bloated_expr = "Pi_dis"
    for _ in range(HARD_MAX_AST_PRIMITIVES + 1):
        bloated_expr = f"add({bloated_expr}, 1)"
    bloated_law = _valid_mdl_law(
        expression_str=bloated_expr,
        ast_primitives_used=["add"],
        primitive_count=16,
    )
    v_bloat = audit_mdl_law(bloated_law)
    assert not v_bloat.passed and any("bloat" in m.lower() for m in v_bloat.violations)

    # 5. Post-hoc fitted continuous floating-point constant is VETOed
    fitted_float_law = _valid_mdl_law(
        expression_str="mul(1.3742, Pi_dis)",
        ast_primitives_used=["mul"],
        primitive_count=1,
    )
    v_fit = audit_mdl_law(fitted_float_law)
    assert not v_fit.passed and any("fitted free constant" in m.lower() for m in v_fit.violations)

    # 6. Missing breakdown_boundaries is VETOed
    no_boundary_law = _valid_mdl_law(breakdown_boundaries=[])
    v_nb = audit_mdl_law(no_boundary_law)
    assert not v_nb.passed and any("breakdown_boundaries" in m for m in v_nb.violations)

    # 7. Poor OOD generalization emits warning in smoke mode and VETO when require_ood_predictive=True
    poor_ood_law = _valid_mdl_law(ood_holdout_r2_log=-0.25)
    v_smoke_ood = audit_mdl_law(poor_ood_law, require_ood_predictive=False)
    assert v_smoke_ood.passed and len(v_smoke_ood.warnings) == 1
    v_strict_ood = audit_mdl_law(poor_ood_law, require_ood_predictive=True)
    assert not v_strict_ood.passed and any("ood_holdout_r2_log" in m for m in v_strict_ood.violations)


def test_oracle_and_runner_roofline_conservation_and_provenance_vetoes() -> None:
    # Valid colab-l4 c64+f64 result passes both smoke and production checks
    ok_res = _valid_oracle_result(tier="colab-l4", precision_policy="c64_f64_accum")
    assert audit_oracle_comparison_result(ok_res, production_claim=True).passed

    # Valid colab-a100 c128 anchor result passes
    a100_res = _valid_oracle_result(tier="colab-a100", precision_policy="c128_exact_anchor")
    assert audit_oracle_comparison_result(a100_res, production_claim=True).passed

    # Full-grid complex128 on Ada/Turing/Pascal is strictly VETOed
    for low_fp64_tier in ("local-rtx4060-smoke", "colab-t4", "colab-l4"):
        bad_prec = _valid_oracle_result(tier=low_fp64_tier, precision_policy="c128_exact_anchor")
        verdict = audit_oracle_comparison_result(bad_prec)
        assert not verdict.passed and any("Roofline violation" in m for m in verdict.violations)

    # Conservation / unitarity residual >= 1e-10 is strictly VETOed
    bad_unit = _valid_oracle_result()
    bad_unit.unitarity_residual = HARD_CONSERVATION_RESIDUAL_MAX
    v_unit = audit_oracle_comparison_result(bad_unit)
    assert not v_unit.passed and any("unitarity_residual" in m for m in v_unit.violations)

    # Out-of-envelope neck_ratio=0.85 or lz=25 is VETOed; monomer neck_ratio=0.0 passes ONLY with allow_monomer_zero_neck
    assert not audit_column_config(_valid_hgte_config(neck_ratio=0.85)).passed
    assert not audit_column_config(_valid_hgte_config(lz=25)).passed
    assert not audit_column_config(_valid_hgte_config(neck_ratio=0.0)).passed
    assert audit_column_config(_valid_hgte_config(neck_ratio=0.0), allow_monomer_zero_neck=True).passed

    # SMOKE_PREVIEW masquerading as production, CU > 15, or leaked session is VETOed
    smoke_res = _valid_oracle_result(tier="local-rtx4060-smoke", precision_policy="c64_f64_accum")
    assert audit_oracle_comparison_result(smoke_res, production_claim=False).passed
    assert not audit_oracle_comparison_result(smoke_res, production_claim=True).passed

    bad_ledger = {
        "provenance_tier": "SMOKE_PREVIEW",
        "precision_policy": "c64_f64_accum",
        "sha256": "a" * 64,
        "estimated_cu_burn": HARD_STAGE1_CU_CEILING + 0.5,
        "active_sessions_remaining": 1,
        "max_conservation_residual": 1.0e-13,
    }
    v_ledger = audit_colab_provenance_payload(bad_ledger, allow_smoke_preview=False)
    assert not v_ledger.passed
    assert len(v_ledger.violations) == 3


def test_minimax_certificate_and_pecunia_2025_blip_vetoes() -> None:
    ok_cert = _valid_minimax_cert()
    assert audit_minimax_certificate(ok_cert, require_full_preregistered_box=True).passed

    # Out-of-bounds dirt parameter is VETOed
    bad_dirt = dict(ok_cert.worst_case_dirt_a1)
    bad_dirt["rho_shunt_um2"] = 0.50  # > 2.0e-2 um^-2
    v_dirt = audit_minimax_certificate(_valid_minimax_cert(worst_case_dirt_a1=bad_dirt))
    assert not v_dirt.passed and any("rho_shunt_um2" in m for m in v_dirt.violations)

    # Artificially shrinking A_phys box is VETOed when require_full_preregistered_box=True
    shrunk_bounds = get_admissible_dirt_bounds()
    shrunk_bounds["xi_def_nm"] = (50.0, 100.0)
    v_shrunk = audit_minimax_certificate(
        _valid_minimax_cert(admissible_dirt_bounds=shrunk_bounds),
        require_full_preregistered_box=True,
    )
    assert not v_shrunk.passed and any("shrinkage" in m for m in v_shrunk.violations)

    # Deflating sigma_meas below realistic lab floor is VETOed
    v_deflate = audit_minimax_certificate(
        _valid_minimax_cert(delta_sep=0.05, sigma_meas=0.005, sep_over_sigma=10.0)
    )
    assert not v_deflate.passed and any("deflation" in m for m in v_deflate.violations)

    # Pecunia-2025 detector checks: valid sub-BLIP PV detector passes; super-BLIP / missing FOV / EQE>1 VETOed
    valid_claim = {
        "claim_id": "hgte_pv_200k_valid",
        "temperature_K": 200.0,
        "bias_V": -0.05,
        "cutoff_um": 2.50,
        "fov_deg": 60.0,
        "modulation_freq_hz": 1000.0,
        "noise_bandwidth_hz": 1.0,
        "device_area_cm2": 2.5e-5,
        "mode": "photovoltaic",
        "eqe": 0.45,
        "reported_d_star_jones": 8.0e11,
        "noise_measured_directly": True,
    }
    assert audit_pecunia_2025_detector_claim(valid_claim).passed

    super_blip_claim = dict(valid_claim, reported_d_star_jones=5.0e13)
    v_sblip = audit_pecunia_2025_detector_claim(super_blip_claim)
    assert not v_sblip.passed and any("super-BLIP" in m for m in v_sblip.violations)

    gain_cheat_claim = dict(valid_claim, eqe=10.0, has_internal_gain=False)
    v_gain = audit_pecunia_2025_detector_claim(gain_cheat_claim)
    assert not v_gain.passed and any("eqe_exceeds_unity_without_gain" in m for m in v_gain.violations)

    incomplete_claim = dict(valid_claim, fov_deg=None, noise_bandwidth_hz=None)
    v_inc = audit_pecunia_2025_detector_claim(incomplete_claim)
    assert not v_inc.passed and any("incomplete_operating_tuple" in m for m in v_inc.violations)


def test_static_embargo_quarantine_and_campaign_report_hook() -> None:
    # Construct embargo tokens dynamically so this test source file stays 100% embargo-clean
    forbidden_samples = [
        "2025-" + "P4",
        "2026-" + "P2",
        "2026 - " + "P9",
        "2026-" + "P" + "10",
        "2026-" + "P12",
        "2027-" + "NSFC",
        "MF-" + "005",
        "4-" + "HTP",
        "QUAR-" + "EXT-01",
        "cqd-" + "ir-bench/oracles/secret",
    ]
    for tok in forbidden_samples:
        verdict = scan_embargo_and_quarantine_text(f"Reference leak: {tok}")
        assert not verdict.passed and verdict.status == "VETO"

    # RAG quarantine floor min_q_hat >= 0.5
    assert audit_rag_citations_quarantine([{"doc_id": "Ackerman2018", "q_hat": 0.90}]).passed
    assert not audit_rag_citations_quarantine([{"doc_id": "bad_doc", "q_hat": 0.20}]).passed
    assert not audit_rag_citations_quarantine(
        [{"doc_id": "quar_doc", "q_hat": 0.80, "quarantine_tag": "FLAGGED"}]
    ).passed

    # Campaign report end-to-end hook
    mock_report = {
        "tier": "colab-l4",
        "provenance_tier": "colab-l4",
        "precision_audit": {
            "precision_policy": "c64_f64_accum",
            "full_grid_c128_used_on_low_fp64_gpu": False,
        },
        "physics_gates": {
            "max_unitarity_residual": 1.0e-13,
            "max_hermiticity_residual": 2.0e-14,
            "max_kirchhoff_residual": 1.0e-13,
            "max_monomer_residual": 1.0e-15,
        },
        "path_a": {
            "top_anomalies": [_valid_oracle_result().to_dict()],
            "mdl_laws": [_valid_mdl_law().to_dict()],
        },
        "path_b": {
            "certificates": [_valid_minimax_cert().to_dict()],
        },
    }
    rep_verdict = audit_campaign_report(mock_report, production_claim=True)
    assert rep_verdict["passed"] is True
    assert rep_verdict["status"] == "PASS"

    # Static tree scan over our audit module & test file must find 0 embargo hits
    project_root = Path(__file__).resolve().parents[1]
    assert scan_embargo_and_quarantine_tree(project_root / "src" / "kane3d" / "discovery" / "audit").passed
    assert scan_embargo_and_quarantine_tree(Path(__file__).resolve()).passed


@pytest.mark.parametrize("token", [
    "P" + "10", "P" + "13", "2025" + "P45", "2026_" + "P2", "2027 - " + "P36",
    "Sw" + "arm CI", "Work" + "er 2", "Inter" + "rogate Lens", "nano" + "banana",
    "cqd-" + "ir-sim", "QUAR-" + "EXT-1", "QUAR-" + "EXT-135",
])
def test_public_source_scanner(tmp_path, token):
    path = tmp_path / "public.jsx"
    path.write_text(token)
    assert not scan_embargo_and_quarantine_tree(tmp_path).passed


def test_notebook_scans_text_not_png_payload(tmp_path):
    path = tmp_path / "example.ipynb"
    marker = "g" + "92W"
    code = {"cell_type": "code", "source": ["print(1)"], "outputs": [
        {"data": {"image/png": ["iVBORw0KGgo+", marker, "+AAAA"], "text/plain": "figure"}}]}
    prose = {"cell_type": "markdown", "source": ["Caption"]}

    def clean():
        path.write_text(json.dumps({"cells": [prose, code]}))
        return scan_embargo_and_quarantine_tree(path).passed

    assert clean()
    for cell in (code, prose):
        cell["source"] = ["text\n", "P", "13"]
        assert not clean()
        cell["source"] = ["OK"]
    code["outputs"][0]["data"]["text/plain"] = marker
    assert not clean()
    path.unlink()
    (tmp_path / ("nano" + "banana_render.png")).touch()
    assert not scan_embargo_and_quarantine_tree(tmp_path).passed
