"""v0.2 Pre-Device Zero-Null Calibration, Blind 5-Wafer Falsification, RG Closure & Stratified Hunter Tests.

Verifies:
1. 0.00 sigma (< 1e-12) Path B minimax separability across all zones (A0..A4) whenever
   Oracle Q == Oracle C dummy/null inputs are passed, while genuine quantum deviations
   continue to clear > 3.0 sigma.
2. Complete removal of hardcoded 12.0 / 11.0 anomaly floors in dirt_adversary.py (verified
   both by AST inspection and uninflated hypothesis construction).
3. Deterministic 5/5 blind noisy wafer classification (run_blind_5wafer_benchmark with
   32 pads/area across [5^2, 15^2, 50^2, 200^2] um^2 and pre-registered zero-fit gates).
4. Non-tautological renormalization semi-group closure in compute_multiscale_closure_residual
   (rejecting arbitrary polynomials, rationals, logarithms, and non-monotonic functions of lz)
   plus bare-primitive MDL distillation of rare-event AMS trigger laws using
   max_local_field_concentration, min_resonant_trap_detuning_over_hyb, and l_phi_over_lz.
5. Per-zone round-robin stratified top-10 anomaly ranking (<= 3 slots max per zone across 4 active zones).
6. Static embargo & quarantine cleanliness across all owned v0.2 files.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kane3d.discovery.audit.ast_and_param_veto import (
    audit_mdl_law,
    audit_minimax_certificate,
    scan_embargo_and_quarantine_text,
)
from kane3d.discovery.hunter.explorer import select_stratified_top_anomalies
from kane3d.discovery.hunter.mdl_distiller import (
    DIM_ONE,
    BarePrimitiveMDLDistiller,
    compute_multiscale_closure_residual,
    default_feature_catalog,
    extract_typed_features,
    parse_and_verify_bare_expression,
    partition_train_and_ood_holdout,
)
from kane3d.discovery.minimax import (
    DirtParameters,
    DirtSpaceCodec,
    DirtyFilmSimulator,
    MinimaxOptimizationBudget,
    NaiveSingleMesaDCProtocol,
    ProtocolB1B2Combined,
    ProtocolB1WeibullMesa,
    ProtocolB2ConjugatePixel,
    ProtocolB3FluenceScaling,
    build_hypotheses_from_oracle_result,
    canonical_zone_hypothesis_pair,
    challenge_oracle_anomaly,
    compute_minimax_separability,
    compute_oracle_quantum_divergence_weight,
    resolve_admissible_dirt_bounds,
    run_blind_5wafer_benchmark,
)
from kane3d.discovery.schemas import ColumnDisorderConfig, OracleComparisonResult

FAST_TEST_BUDGET = MinimaxOptimizationBudget(
    de_popsize_total=10,
    de_maxiter=5,
    n_local_restarts=1,
    powell_maxiter=2,
    powell_maxfev=90,
    lbfgsb_maxiter=8,
    lbfgsb_maxfun=100,
)


def _make_null_oracle_result(zone: str, seed: int = 101) -> OracleComparisonResult:
    """Build a null dummy OracleComparisonResult with identical Oracle Q and Oracle C outputs."""
    mat_by_zone = {
        "A0": "PbS",
        "A1": "HgTe",
        "A2": "PbSe",
        "A3": "HgTe",
        "A4": "CsPbBr3",
    }
    mat = mat_by_zone.get(zone, "HgTe")
    cfg = ColumnDisorderConfig(
        material=mat,
        nx=1,
        ny=1,
        lz=12,
        dot_diameter_nm=8.8 if mat == "CsPbBr3" else 6.2,
        neck_ratio=0.64 if zone == "A0" else (0.38 if zone == "A4" else 0.50),
        sigma_e_eV=0.018,
        p_intact=0.95,
        biplane_step_parity=1 if zone == "A2" else 0,
        temperature_K=150.0 if zone == "A0" else 77.0,
        fermi_energy_eV=0.05,
        bias_V=0.08,
        fluence_uJ_cm2=10.0,
        polaron_reorg_eV=0.040 if mat == "CsPbBr3" else 0.010,
        collective_boson_rank_m=3 if zone == "A4" else 0,
        seed=seed,
        card_sha256="0c86e31d7503af80d1bc75dbd5538bb1ab60696f06e1957e1d69aee82d657de2",
    )
    g_shared = 1.45e-4
    j_shared = 3.20e-6
    f_shared = 0.88
    a_shared = 12.5
    return OracleComparisonResult(
        config=cfg,
        tier="cpu-ci",
        precision_policy="c64_f64_accum",
        quantum_conductance_G0=g_shared,
        quantum_j_dark_A_cm2=j_shared,
        quantum_fano_factor=f_shared,
        quantum_absorption_int=a_shared,
        classical_conductance_G0=g_shared,
        classical_j_dark_A_cm2=j_shared,
        classical_fano_factor=f_shared,
        classical_absorption_int=a_shared,
        conductance_ratio_q_over_c=1.0,
        fano_divergence=0.0,
        j_anomaly_score=0.0,
        stiff_pi={"Pi_dis": 1.25, "Pi_coop": 4.2, "Pi_perc": 1.8},
        unitarity_residual=1.0e-15,
        hermiticity_residual=1.0e-15,
        kirchhoff_current_residual=1.0e-15,
        monomer_limit_residual=1.0e-15,
        extra_observables={
            "zone": zone,
            "n_coh": 3.5,
            "eta_superradiant": 4.0,
            "auger_suppression_ratio_c_over_q": 1.0,
        },
    )


def test_zero_null_calibration_across_all_zones_and_genuine_3sigma_retention() -> None:
    """(1) Verify 0.00 sigma (< 1e-12) across A0..A4 when Oracle Q == Oracle C, while real anomalies clear > 3 sigma."""
    bounds = resolve_admissible_dirt_bounds()
    codec = DirtSpaceCodec(bounds)
    rng = np.random.default_rng(20261223)
    protocols = (
        NaiveSingleMesaDCProtocol(),
        ProtocolB1WeibullMesa(),
        ProtocolB2ConjugatePixel(),
        ProtocolB1B2Combined(),
        ProtocolB3FluenceScaling(),
    )

    for zone in ("A0", "A1", "A2", "A3", "A4"):
        null_res = _make_null_oracle_result(zone)
        assert compute_oracle_quantum_divergence_weight(null_res) == 0.0

        l1, l2 = build_hypotheses_from_oracle_result(null_res, zone_override=zone)
        assert l1.resolved_quantum_weight() == 0.0
        assert l2.resolved_quantum_weight() == 0.0

        # Identical observables for identical dirt A across all protocols
        for _ in range(4):
            dirt, _ = codec.decode_unit(rng.uniform(0.0, 1.0, size=codec.dim))
            for proto in protocols:
                o1 = proto.evaluate_observables(l1, dirt)
                o2 = proto.evaluate_observables(l2, dirt)
                assert float(np.max(np.abs(o1 - o2))) < 1.0e-12, (
                    f"Null observable mismatch in zone {zone} under {proto.protocol_id}"
                )

        # Full adversarial minimax challenge must return 0.00 sigma (< 1e-12)
        null_rec = null_res.to_dict()
        null_rec["zone"] = zone
        report = challenge_oracle_anomaly(
            null_rec,
            tier="cpu-ci",
            seed=42,
            budget=FAST_TEST_BUDGET,
        )
        for cert in (
            report.naive_dc_certificate,
            report.recommended_certificate,
            report.b1_certificate,
            report.b2_certificate,
            report.b3_certificate,
        ):
            if cert is None:
                continue
            assert cert.delta_sep < 1.0e-12, f"Non-zero null Delta_sep={cert.delta_sep} in zone {zone}"
            assert cert.sep_over_sigma < 1.0e-12, f"Fake sigma={cert.sep_over_sigma} on null zone {zone}"
            assert cert.passed_3sigma_gate is False
            verdict = audit_minimax_certificate(
                cert,
                require_3sigma_pass=False,
                require_full_preregistered_box=True,
            )
            assert verdict.passed, f"Null certificate structural audit failed: {verdict.violations}"

    # Confirm genuine quantum deviations across A1..A4 still clear > 3.0 sigma
    for zone in ("A1", "A2", "A3", "A4"):
        l1_real, l2_real = canonical_zone_hypothesis_pair(zone)
        proto_rec = ProtocolB3FluenceScaling() if zone == "A4" else ProtocolB1B2Combined()
        cert_real = compute_minimax_separability(
            protocol=proto_rec,
            hypothesis_l1=l1_real,
            hypothesis_l2=l2_real,
            target_anomaly_id=f"v02_genuine_{zone}",
            seed=42,
            budget=FAST_TEST_BUDGET,
        )
        assert cert_real.passed_3sigma_gate is True
        assert cert_real.sep_over_sigma > 3.0


def test_zero_hardcoded_12_and_11_floors_in_dirt_adversary() -> None:
    """(2) Verify hardcoded 12.0 and 11.0 floors are completely removed from dirt_adversary.py."""
    repo_root = Path(__file__).resolve().parents[1]
    adv_path = repo_root / "src" / "kane3d" / "discovery" / "minimax" / "dirt_adversary.py"
    src_text = adv_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    # Check AST of build_hypotheses_from_oracle_result for any 11.0 or 12.0 numeric constants
    found_build_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "build_hypotheses_from_oracle_result":
            found_build_fn = True
            numeric_consts = [
                float(sub.value)
                for sub in ast.walk(node)
                if isinstance(sub, ast.Constant)
                and isinstance(sub.value, (int, float))
                and not isinstance(sub.value, bool)
            ]
            assert 12.0 not in numeric_consts, "Hardcoded 12.0 floor found in build_hypotheses_from_oracle_result"
            assert 11.0 not in numeric_consts, "Hardcoded 11.0 floor found in build_hypotheses_from_oracle_result"
    assert found_build_fn

    # Behavioral check: mild Zone A3 j_anomaly_score=2.4 must NOT be inflated to 12.0
    mild_a3 = replace(
        _make_null_oracle_result("A3"),
        quantum_j_dark_A_cm2=1.0e-6,
        classical_j_dark_A_cm2=2.4e-6,
        j_anomaly_score=2.4,
        extra_observables={"zone": "A3"},
    )
    l1_a3, _ = build_hypotheses_from_oracle_result(mild_a3, zone_override="A3")
    assert l1_a3.auger_suppression_factor <= 2.4 + 1.0e-9

    # Behavioral check: mild Zone A4 abs_ratio=1.8 must NOT be inflated to 11.0
    mild_a4 = replace(
        _make_null_oracle_result("A4"),
        quantum_absorption_int=18.0,
        classical_absorption_int=10.0,
        j_anomaly_score=1.8,
        stiff_pi={},
        extra_observables={"zone": "A4"},
    )
    l1_a4, _ = build_hypotheses_from_oracle_result(mild_a4, zone_override="A4")
    assert l1_a4.collective_pi_coop <= 1.8 + 1.0e-9


def test_blind_5wafer_predevice_falsification_benchmark() -> None:
    """(3) Verify 5/5 exact blind noisy wafer classification across 32 pads/size and [5^2..200^2] um^2."""
    saw_non_identity_shuffle = False
    for seed in (20261223, 42, 137):
        report = run_blind_5wafer_benchmark(seed=seed, n_pads_per_area=32)
        assert report.n_pads_per_area == 32
        assert report.mesa_areas_um2 == (25.0, 225.0, 2500.0, 40000.0)
        assert report.zero_posthoc_fit_verified is True
        assert report.total_wafers == 5
        assert report.exact_matches == 5, f"Failed 5/5 on seed={seed}: {report.to_dict()}"
        assert report.accuracy == 1.0
        assert report.all_passed is True

        blind_labels = [v.blind_label for v in report.blind_verdicts]
        assert blind_labels == ["wafer_0", "wafer_1", "wafer_2", "wafer_3", "wafer_4"]
        if list(report.blind_to_true_wafer_map.values()) != ["W1", "W2", "W3", "W4", "W5"]:
            saw_non_identity_shuffle = True

        by_w = report.verdicts_by_true_wafer
        # W1: Genuine Quantum Resonant / Coherent Superlattice Wafer -> ACCEPTED
        assert by_w["W1"].CLASSIFICATION == "INTRINSIC_QUANTUM_OR_CLEAN_CRYSTAL"
        assert by_w["W1"].wafer_accepted is True
        assert by_w["W1"].quantum_anomaly_accepted is True
        assert by_w["W1"].is_clean_bulk_control is False

        # W2: Clean Bulk-Like Crystal Control Wafer (Zone A0 PbS Ohmic wafer) -> ACCEPTED as clean control
        assert by_w["W2"].CLASSIFICATION == "INTRINSIC_QUANTUM_OR_CLEAN_CRYSTAL"
        assert by_w["W2"].wafer_accepted is True
        assert by_w["W2"].extrinsic_fake_rejected is True
        assert by_w["W2"].quantum_anomaly_accepted is False
        assert by_w["W2"].is_clean_bulk_control is True

        # W3: Classical Extrinsic Pinhole-Short Fake Wafer -> REJECTED
        assert by_w["W3"].CLASSIFICATION == "REJECTED_EXTRINSIC_PINHOLE_SHUNT"
        assert by_w["W3"].wafer_accepted is False
        assert by_w["W3"].extrinsic_fake_rejected is True
        assert by_w["W3"].quantum_anomaly_accepted is False

        # W4: Classical Noisy Surface-Ligand Fake Wafer (Dynamic Q7 1/f telegraph) -> REJECTED
        assert by_w["W4"].CLASSIFICATION == "REJECTED_CLASSICAL_LIGAND_TELEGRAPH"
        assert by_w["W4"].wafer_accepted is False
        assert by_w["W4"].extrinsic_fake_rejected is True
        assert by_w["W4"].quantum_anomaly_accepted is False

        # W5: Classical Optical Saturable-Trap Bleaching Fake Wafer -> REJECTED
        assert by_w["W5"].CLASSIFICATION == "REJECTED_CLASSICAL_TRAP_BLEACHING"
        assert by_w["W5"].wafer_accepted is False
        assert by_w["W5"].extrinsic_fake_rejected is True
        assert by_w["W5"].quantum_anomaly_accepted is False

    assert saw_non_identity_shuffle, "Blind wafer labels must be genuinely shuffled prior to classification"


def test_nontautological_rg_scale_closure_and_rare_event_motif_mdl() -> None:
    """(4) Verify non-RG functions of lz do NOT trivially get 0.0 closure, and rare-event AMS features distill cleanly."""
    cat = default_feature_catalog()
    for rare_var in (
        "max_local_field_concentration",
        "min_resonant_trap_detuning_over_hyb",
        "l_phi_over_lz",
    ):
        assert rare_var in cat
        assert cat[rare_var].dimension == DIM_ONE

    base_res = _make_null_oracle_result("A1")
    base_res.extra_observables.update(
        {
            "max_local_field_concentration": 4.2,
            "min_resonant_trap_detuning_over_hyb": 0.18,
            "l_phi_over_lz": 0.75,
        }
    )
    feat_row = extract_typed_features(base_res)
    assert np.isclose(float(feat_row["max_local_field_concentration"]), 4.2)
    assert np.isclose(float(feat_row["min_resonant_trap_detuning_over_hyb"]), 0.18)
    assert np.isclose(float(feat_row["l_phi_over_lz"]), 0.75)

    # True RG semigroup laws (intensive fixed-point, multiplicative block-RG, power-law RG) -> ~0.0
    rg_valid_exprs = (
        "add(1, div(Pi_coop, add(1, Pi_dis)))",
        "scale_step(add(biplane_step_parity, neck_ratio), lz)",
        "mul(Pi_coop, lz)",
        "div(mul(max_local_field_concentration, l_phi_over_lz), add(1, min_resonant_trap_detuning_over_hyb))",
    )
    for expr in rg_valid_exprs:
        node_ok = parse_and_verify_bare_expression(expr, catalog=cat, expected_dimension="[1]")
        res_ok = compute_multiscale_closure_residual(node_ok, [feat_row])
        assert res_ok < 1.0e-12, f"Valid RG law {expr!r} unexpectedly had residual {res_ok}"

    # Non-RG polynomials, rationals, logarithms, and non-monotonic tent/oscillatory functions of lz MUST fail (> 0.01)
    non_rg_exprs = (
        "add(1, lz)",
        "add(mul(lz, lz), add(mul(2, lz), 1))",
        "div(lz, add(1, lz))",
        "log(lz)",
        "add(1, abs(sub(lz, 6)))",
    )
    for bad_expr in non_rg_exprs:
        node_bad = parse_and_verify_bare_expression(bad_expr, catalog=cat, expected_dimension="[1]")
        res_bad = compute_multiscale_closure_residual(node_bad, [feat_row])
        assert res_bad > 1.0e-2, (
            f"Non-RG expression {bad_expr!r} trivially scored near-zero closure residual {res_bad}"
        )

    # Synthetic AMS rare-event harvest governed by rare-event trigger law:
    # G_Q / G_C = (max_local_field_concentration * l_phi_over_lz) / (1 + min_resonant_trap_detuning_over_hyb)
    rng = np.random.default_rng(202602)
    ams_harvest: list[OracleComparisonResult] = []
    for idx in range(24):
        lz_val = int(rng.choice([6, 8, 12, 16]))
        field_conc = float(rng.uniform(1.2, 6.5))
        trap_det = float(rng.uniform(0.05, 3.0))
        l_phi_ratio = float(rng.uniform(0.25, 1.0))
        gq_over_gc = (field_conc * l_phi_ratio) / (1.0 + trap_det)
        g_c = 1.0e-4
        g_q = g_c * gq_over_gc
        cfg_i = replace(
            base_res.config,
            lz=lz_val,
            seed=500 + idx,
            card_sha256=f"{idx + 1:064x}",
        )
        ams_harvest.append(
            OracleComparisonResult(
                config=cfg_i,
                tier="cpu-ci",
                precision_policy="c64_f64_accum",
                quantum_conductance_G0=g_q,
                quantum_j_dark_A_cm2=g_q * 1.0e-2,
                quantum_fano_factor=0.35,
                quantum_absorption_int=10.0,
                classical_conductance_G0=g_c,
                classical_j_dark_A_cm2=g_c * 1.0e-2,
                classical_fano_factor=1.0,
                classical_absorption_int=10.0,
                conductance_ratio_q_over_c=gq_over_gc,
                fano_divergence=0.65,
                j_anomaly_score=max(gq_over_gc, 1.0 / max(gq_over_gc, 1.0e-9)),
                stiff_pi={"Pi_dis": 0.9, "Pi_perc": 1.2, "Pi_shunt": 0.1},
                unitarity_residual=1.0e-15,
                hermiticity_residual=1.0e-15,
                kirchhoff_current_residual=1.0e-15,
                monomer_limit_residual=1.0e-15,
                extra_observables={
                    "zone": "A1",
                    "max_local_field_concentration": field_conc,
                    "min_resonant_trap_detuning_over_hyb": trap_det,
                    "l_phi_over_lz": l_phi_ratio,
                },
            )
        )

    tr_ams, ho_ams = partition_train_and_ood_holdout(ams_harvest)
    distiller = BarePrimitiveMDLDistiller(seed=20261223, evolutionary_generations=12, population_size=32)
    rare_law = distiller.distill_zone_law(
        zone="A1",
        train_results=tr_ams,
        holdout_results=ho_ams,
        include_rare_event_features=True,
    )
    assert rare_law.macro_free_verified is True
    assert rare_law.primitive_count <= 15
    assert rare_law.ood_holdout_r2_log > 0.85
    assert rare_law.multiscale_closure_residual < 1.0e-9
    assert any(
        rv in rare_law.expression_str
        for rv in (
            "max_local_field_concentration",
            "min_resonant_trap_detuning_over_hyb",
            "l_phi_over_lz",
        )
    )
    verdict = audit_mdl_law(
        rare_law,
        var_dimensions={k: v.dimension.to_tag() for k, v in cat.items()},
        require_ood_predictive=True,
    )
    assert verdict.passed, f"Rare-event MDL law failed audit: {verdict.violations}"


def test_stratified_per_zone_top_k_ranking_prevents_single_zone_monopoly() -> None:
    """(5) Verify select_stratified_top_anomalies caps every zone at <= 3 slots when 4 zones are active."""
    results_by_zone: dict[str, list[OracleComparisonResult]] = {}
    # Zone A1 has 12 massive scores (10^6 .. 10^7) that would hog all 10 slots under global sorting
    results_by_zone["A1"] = [
        replace(
            _make_null_oracle_result("A1", seed=100 + i),
            j_anomaly_score=1.0e6 * (20 - i),
            extra_observables={"zone": "A1"},
        )
        for i in range(12)
    ]
    for z_idx, zone in enumerate(("A2", "A3", "A4"), start=1):
        results_by_zone[zone] = [
            replace(
                _make_null_oracle_result(zone, seed=200 * z_idx + i),
                j_anomaly_score=float(100 - 5 * i - z_idx),
                extra_observables={"zone": zone},
            )
            for i in range(6)
        ]

    top10 = select_stratified_top_anomalies(results_by_zone, top_k=10)
    assert len(top10) == 10

    zone_counts = Counter(str(r.extra_observables["zone"]) for r in top10)
    assert set(zone_counts.keys()) == {"A1", "A2", "A3", "A4"}
    for zone, cnt in zone_counts.items():
        assert 2 <= cnt <= 3, f"Zone {zone} received {cnt} slots (expected 2..3 across 4 active zones)"

    # Within each zone, selected items must be strictly its top-ranked anomalies in descending order
    for zone in ("A1", "A2", "A3", "A4"):
        picked_scores = [float(r.j_anomaly_score) for r in top10 if r.extra_observables["zone"] == zone]
        expected_top = sorted(
            (float(r.j_anomaly_score) for r in results_by_zone[zone]),
            reverse=True,
        )[: len(picked_scores)]
        assert picked_scores == expected_top


def test_owned_v02_files_are_embargo_and_quarantine_clean() -> None:
    """(6) Ensure zero embargoed or quarantined identifiers appear across all owned v0.2 files."""
    repo_root = Path(__file__).resolve().parents[1]
    owned_files = (
        repo_root / "src" / "kane3d" / "discovery" / "minimax" / "__init__.py",
        repo_root / "src" / "kane3d" / "discovery" / "minimax" / "dirt_adversary.py",
        repo_root / "src" / "kane3d" / "discovery" / "minimax" / "protocols.py",
        repo_root / "src" / "kane3d" / "discovery" / "hunter" / "mdl_distiller.py",
        repo_root / "src" / "kane3d" / "discovery" / "hunter" / "explorer.py",
        repo_root / "tests" / "test_discovery_predevice_null_and_blind_wafers.py",
    )
    for fp in owned_files:
        verdict = scan_embargo_and_quarantine_text(
            fp.read_text(encoding="utf-8"),
            source_label=str(fp),
        )
        assert verdict.passed, f"Embargo/quarantine violation in {fp}: {verdict.violations}"
