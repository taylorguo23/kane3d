"""Self-contained Wave-2 literature-envelope, BLIP physics, and CLI regression tests."""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import Boltzmann as _BOLTZMANN_CONSTANT
from scipy.constants import c as _SPEED_OF_LIGHT
from scipy.constants import h as _PLANCK_CONSTANT
from scipy.constants import k as _BOLTZMANN_J_K
from scipy.constants import sigma as _STEFAN_BOLTZMANN

import kane3d.solvers as solvers
from kane3d.cli.main import main as cli_main
from kane3d.solvers import (
    AntiHeroAuditResult,
    LiteraturePaperRecord,
    audit_literature_paper,
    compute_blackbody_photon_flux_cm2_s,
    compute_blip_detectivity_jones,
    evaluate_pecunia_2025_and_blip,
    infer_core_diameter_from_optical_gap_nm,
    load_literature_records,
    run_literature_audit_suite,
)
from kane3d.solvers import literature_envelope_audit as engine

REPO_ROOT = Path(__file__).resolve().parents[1]
LITERATURE_JSON = REPO_ROOT / "benchmarks/results/quality_maps_and_audit/literature_20_extracted.json"
AUDIT_REPORT_JSON = REPO_ROOT / "benchmarks/results/quality_maps_and_audit/literature_audit_report.json"
HANDOFF_JSON = REPO_ROOT / "benchmarks/results/quality_maps_and_audit/cqd_ir_sim_handoff_batch.json"
EXPECTED_PAPER_IDS = tuple(f"P{i:02d}" for i in range(1, 21))
EXPECTED_HANDOFF_IDS = ["P07", "P13", "P17", "P18", "P19", "P20"]
EXPECTED_HANDOFF_CLAIM_IDS = [
    "P07::detector_primary",
    "P13::detector_primary",
    "P17::detector_primary",
    "P18::detector_primary",
    "P19::detector_primary",
    "P20::substudy_PbS_LDP",
]
EXPECTED_AUDIT_CLASSIFICATIONS = (
    "CONSISTENT_WITH_REPORTED_QUALITY",
    "BELOW_PESSIMISTIC_ENVELOPE",
    "REQUIRES_UNSTATED_HIGH_QUALITY",
    "EXCEEDS_CLEAN_CEILING",
    "UNTESTABLE_INSUFFICIENT_SPEC",
    "OUTSIDE_MODEL_DOMAIN",
    "THEORY_OR_REVIEW_REFERENCE",
)
EXPECTED_DETECTOR_CLASSIFICATIONS = (
    "NOT_A_DETECTOR_CLAIM",
    "MEASURED_NOISE_WITH_METADATA_GAPS",
    "GAIN_AMPLIFIED_EQE_AND_METADATA_CAVEAT",
    "MODELED_OR_SHOT_NOISE_DSTAR_SHORTCUT",
    "NON_SIMULTANEOUS_CONDITION_SPLICING_RISK",
    "DEMONSTRATED_PHYSICAL_BLIP_CONFLICT",
)
EXPECTED_CLASSIFICATIONS_BY_PAPER = {
    **{pid: "CONSISTENT_WITH_REPORTED_QUALITY" for pid in ("P03", "P04", "P12", "P13", "P16")},
    "P07": "REQUIRES_UNSTATED_HIGH_QUALITY",
    **{
        pid: "UNTESTABLE_INSUFFICIENT_SPEC"
        for pid in ("P01", "P06", "P09", "P14", "P17", "P18", "P19")
    },
    **{pid: "OUTSIDE_MODEL_DOMAIN" for pid in ("P10", "P11", "P20")},
    **{pid: "THEORY_OR_REVIEW_REFERENCE" for pid in ("P02", "P05", "P08", "P15")},
}
EXPECTED_VERDICTS = set(EXPECTED_AUDIT_CLASSIFICATIONS)


@pytest.fixture(scope="module")
def raw_collection():
    return json.loads(LITERATURE_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def records(raw_collection):
    return load_literature_records(LITERATURE_JSON)


@pytest.fixture(scope="module")
def full_suite(records):
    # Live end-to-end replay across all 20 records + 9 operating points.
    return run_literature_audit_suite(records)


def _assert_json_structures_close(actual, expected, *, rel_tol: float = 1.0e-9, abs_tol: float = 1.0e-12, path: str = "$") -> None:
    if isinstance(expected, bool) or isinstance(actual, bool):
        assert type(actual) is type(expected) and actual == expected, f"{path}: {actual!r} != {expected!r}"
        return
    if isinstance(expected, int) and isinstance(actual, int):
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"
        return
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        assert math.isclose(float(actual), float(expected), rel_tol=rel_tol, abs_tol=abs_tol), (
            f"{path}: {actual!r} not close to {expected!r} (rel_tol={rel_tol}, abs_tol={abs_tol})"
        )
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {type(actual).__name__}"
        assert set(actual.keys()) == set(expected.keys()), (
            f"{path}: key mismatch {set(actual.keys()) ^ set(expected.keys())}"
        )
        for key in expected:
            _assert_json_structures_close(
                actual[key], expected[key], rel_tol=rel_tol, abs_tol=abs_tol, path=f"{path}.{key}"
            )
        return
    if isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: expected list, got {type(actual).__name__}"
        assert len(actual) == len(expected), f"{path}: len {len(actual)} != {len(expected)}"
        for idx, (a_item, e_item) in enumerate(zip(actual, expected)):
            _assert_json_structures_close(
                a_item, e_item, rel_tol=rel_tol, abs_tol=abs_tol, path=f"{path}[{idx}]"
            )
        return
    assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _strip_runtime_provenance(obj):
    if isinstance(obj, dict):
        return {
            k: _strip_runtime_provenance(v)
            for k, v in obj.items()
            if k not in {"timestamp_utc", "kane3d_version", "schema_version"}
        }
    if isinstance(obj, list):
        return [_strip_runtime_provenance(item) for item in obj]
    return obj


def test_checked_in_artifacts_match_live_suite_replay(full_suite):
    assert full_suite["report"]["kane3d_version"] == "1.0.0"
    assert full_suite["handoff_batch"]["kane3d_version"] == "1.0.0"
    saved_report = json.loads(AUDIT_REPORT_JSON.read_text(encoding="utf-8"))
    saved_handoff = json.loads(HANDOFF_JSON.read_text(encoding="utf-8"))
    live_report = _strip_runtime_provenance(json.loads(json.dumps(full_suite["report"], allow_nan=False)))
    disk_report = _strip_runtime_provenance(saved_report)
    live_handoff = _strip_runtime_provenance(json.loads(json.dumps(full_suite["handoff_batch"], allow_nan=False)))
    disk_handoff = _strip_runtime_provenance(saved_handoff)
    # Floating-point replay values (near-zero intramanifold tails) differ by up to ~2e-4 relative across BLAS/CPU platforms;
    # keys, list lengths, strings, booleans and integer counts are still compared exactly.
    _assert_json_structures_close(live_report, disk_report, rel_tol=1.0e-3, abs_tol=1.0e-12, path="report")
    _assert_json_structures_close(live_handoff, disk_handoff, rel_tol=1.0e-3, abs_tol=1.0e-12, path="handoff_batch")


@pytest.fixture(scope="module")
def results_by_id(full_suite):
    return {row["paper_id"]: row for row in full_suite["report"]["results"]}


def _record(records, paper_id):
    return next(record for record in records if record.paper_id == paper_id)


def _claim(result, claim_id):
    return next(claim for claim in result["claims"] if claim["claim_id"] == claim_id)


def _with_metrics(record, **updates):
    metrics = dict(record.reported_metrics)
    metrics.update(updates)
    return replace(record, reported_metrics=metrics)


def _with_quality(record, **updates):
    quality = dict(record.reported_quality)
    quality.update(updates)
    return replace(record, reported_quality=quality)


def _quadrature_photon_flux(cutoff_um, temperature_K, fov_deg):
    """Independent Gauss-Legendre Planck integral using scipy.constants."""
    cutoff_m = cutoff_um * 1.0e-6
    x_cutoff = _PLANCK_CONSTANT * _SPEED_OF_LIGHT / (cutoff_m * _BOLTZMANN_J_K * temperature_K)

    def dimensionless_integrand(x):
        return x * x / np.expm1(x)

    nodes, weights = np.polynomial.legendre.leggauss(128)
    # Frequencies above the cutoff correspond to x = h*nu/(k*T) in [x_c, infinity).
    upper = max(60.0, x_cutoff + 40.0)
    points = 0.5 * (upper - x_cutoff) * nodes + 0.5 * (upper + x_cutoff)
    integral = 0.5 * (upper - x_cutoff) * float(np.dot(weights, dimensionless_integrand(points)))
    prefactor = 2.0 * (_BOLTZMANN_J_K * temperature_K) ** 3 / (_PLANCK_CONSTANT**3 * _SPEED_OF_LIGHT**2)
    projected_solid_angle = math.pi * math.sin(math.radians(fov_deg / 2.0)) ** 2
    return 1.0e-4 * prefactor * projected_solid_angle * integral


def test_solver_package_exports():
    for name in (
        "LiteraturePaperRecord",
        "AntiHeroAuditResult",
        "compute_blackbody_photon_flux_cm2_s",
        "compute_blip_detectivity_jones",
        "evaluate_pecunia_2025_and_blip",
        "load_literature_records",
        "audit_literature_paper",
        "run_literature_audit_suite",
    ):
        assert name in solvers.__all__
        assert getattr(solvers, name) is not None


@pytest.mark.parametrize("cutoff_um,temperature_K,fov_deg", [(5.0, 300.0, 180.0), (10.0, 200.0, 60.0)])
def test_photon_flux_matches_independent_planck_quadrature(cutoff_um, temperature_K, fov_deg):
    actual = compute_blackbody_photon_flux_cm2_s(cutoff_um, temperature_K, fov_deg)
    expected = _quadrature_photon_flux(cutoff_um, temperature_K, fov_deg)
    assert actual == pytest.approx(expected, rel=1.0e-8)
    assert actual > 0.0


def test_photon_flux_stefan_boltzmann_limit():
    temperature = 300.0
    # This cutoff includes essentially the entire Planck spectrum.
    flux = compute_blackbody_photon_flux_cm2_s(1.0e8, temperature, 180.0)
    mean_photon_energy_over_kT = math.pi**4 / (30.0 * 1.2020569031595942)  # pi * zeta(4) / zeta(3)
    rayleigh_jeans_photon_flux = _STEFAN_BOLTZMANN * temperature**4 / (mean_photon_energy_over_kT * _BOLTZMANN_CONSTANT * temperature)
    assert flux == pytest.approx(1.0e-4 * rayleigh_jeans_photon_flux, rel=1.0e-8)


@pytest.mark.parametrize("mode,noise_factor", [("photovoltaic", 2.0), ("photoconductive", 4.0)])
@pytest.mark.parametrize("cutoff_um,temperature_K,fov_deg,qe", [(2.5, 300.0, 180.0, 1.0), (5.0, 200.0, 60.0, 0.37)])
def test_blip_matches_independent_shot_noise_formula(mode, noise_factor, cutoff_um, temperature_K, fov_deg, qe):
    flux = _quadrature_photon_flux(cutoff_um, temperature_K, fov_deg)
    expected = (cutoff_um * 1.0e-6 / (6.62607015e-34 * 299792458.0)) * math.sqrt(qe / (noise_factor * flux))
    actual = compute_blip_detectivity_jones(cutoff_um, temperature_K, fov_deg, qe, mode)
    assert actual == pytest.approx(expected, rel=1.0e-8)


def test_exact_blip_scaling_and_monotonicity():
    cutoff, temperature, fov, qe = 4.0, 300.0, 90.0, 0.36
    pv = compute_blip_detectivity_jones(cutoff, temperature, fov, qe, "photovoltaic")
    pc = compute_blip_detectivity_jones(cutoff, temperature, fov, qe, "photoconductive")
    assert pv / pc == pytest.approx(math.sqrt(2.0), rel=1.0e-14)

    hemisphere = compute_blip_detectivity_jones(cutoff, temperature, 180.0, qe)
    narrow = compute_blip_detectivity_jones(cutoff, temperature, fov, qe)
    assert narrow / hemisphere == pytest.approx(1.0 / math.sin(math.radians(fov / 2.0)), rel=1.0e-14)

    half_qe = compute_blip_detectivity_jones(cutoff, temperature, fov, qe / 4.0)
    assert pv / half_qe == pytest.approx(math.sqrt(4.0), rel=1.0e-14)

    # Longer cutoff monotonically increases background photon flux; D* itself is
    # not wavelength-monotonic because both responsivity and background noise grow.
    assert compute_blackbody_photon_flux_cm2_s(5.0, temperature, fov) > compute_blackbody_photon_flux_cm2_s(cutoff, temperature, fov)
    assert compute_blip_detectivity_jones(cutoff, 200.0, fov, qe) > pv
    assert compute_blackbody_photon_flux_cm2_s(cutoff, 400.0, fov) > compute_blackbody_photon_flux_cm2_s(cutoff, temperature, fov)
    assert compute_blackbody_photon_flux_cm2_s(cutoff, temperature, 180.0) > compute_blackbody_photon_flux_cm2_s(cutoff, temperature, fov)
    assert compute_blip_detectivity_jones(cutoff, temperature, fov, qe, " PHOTOVOLTAIC ") == pv


@pytest.mark.parametrize(
    "function,kwargs",
    [
        (compute_blackbody_photon_flux_cm2_s, {"cutoff_um": 0.0}),
        (compute_blackbody_photon_flux_cm2_s, {"cutoff_um": -1.0}),
        (compute_blackbody_photon_flux_cm2_s, {"cutoff_um": float("nan")}),
        (compute_blackbody_photon_flux_cm2_s, {"T_bg_K": 0.0}),
        (compute_blackbody_photon_flux_cm2_s, {"T_bg_K": float("inf")}),
        (compute_blackbody_photon_flux_cm2_s, {"fov_deg": 0.0}),
        (compute_blackbody_photon_flux_cm2_s, {"fov_deg": 180.1}),
        (compute_blip_detectivity_jones, {"cutoff_um": 0.0}),
        (compute_blip_detectivity_jones, {"T_bg_K": -300.0}),
        (compute_blip_detectivity_jones, {"fov_deg": -1.0}),
        (compute_blip_detectivity_jones, {"fov_deg": 181.0}),
        (compute_blip_detectivity_jones, {"quantum_efficiency": 0.0}),
        (compute_blip_detectivity_jones, {"quantum_efficiency": 1.01}),
        (compute_blip_detectivity_jones, {"quantum_efficiency": float("nan")}),
        (compute_blip_detectivity_jones, {"mode": "avalanche"}),
        (compute_blip_detectivity_jones, {"mode": None}),
    ],
)
def test_blip_paired_negative_controls(function, kwargs):
    arguments = {"cutoff_um": 4.0}
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        function(**arguments)


def test_non_detector_pecunia_short_circuit(records):
    result = evaluate_pecunia_2025_and_blip(records[0])
    assert result["evaluated"] is False
    assert result["is_photodetector_claim"] is False
    assert result["risk_flags"] == []
    assert result["pecunia_completeness_score"] == 1.0


def test_pecunia_super_blip_and_thin_film_omitted_fov(records):
    base = next(record for record in records if record.paper_id == "P18")
    unity_limit = compute_blip_detectivity_jones(
        base.reported_metrics["cutoff_um"], fov_deg=180.0, quantum_efficiency=1.0
    )
    thin_limit = compute_blip_detectivity_jones(
        base.reported_metrics["cutoff_um"], fov_deg=180.0, quantum_efficiency=0.25
    )
    assert thin_limit < unity_limit

    super_blip = _with_metrics(_with_quality(base, fov_deg=180.0), d_star_jones=2.0 * unity_limit)
    check = evaluate_pecunia_2025_and_blip(super_blip)
    assert check["exceeds_unity_qe_blip"] is True
    assert check["exceeds_thin_film_blip"] is False
    assert "SUPER_BLIP_UNITY_QE_VIOLATION" in check["risk_flags"]

    thin_film = _with_metrics(base, d_star_jones=0.75 * unity_limit)
    check = evaluate_pecunia_2025_and_blip(thin_film)
    assert check["exceeds_unity_qe_blip"] is False
    assert check["exceeds_thin_film_blip"] is True
    assert "OMITTED_FOV_AND_ASSUMED_QE_SENSITIVITY_CAVEAT" in check["risk_flags"]

    paired = _with_quality(thin_film, fov_deg=180.0)
    assert evaluate_pecunia_2025_and_blip(paired)["exceeds_thin_film_blip"] is False


def test_pecunia_gain_inflated_eqe_paired_control(records):
    record = next(record for record in records if record.paper_id == "P17")
    flagged = evaluate_pecunia_2025_and_blip(record)
    assert flagged["gain_inflated_eqe_flag"] is True
    assert "GAIN_INFLATED_EQE_OVER_100PCT" in flagged["risk_flags"]
    assert "primary_unity_bounded_eqe_pct" in flagged["missing_pecunia_knobs"]
    unity_bounded = _with_metrics(record, eqe_pct=25.0)
    clean = evaluate_pecunia_2025_and_blip(unity_bounded)
    assert clean["gain_inflated_eqe_flag"] is False
    assert "primary_unity_bounded_eqe_pct" not in clean["missing_pecunia_knobs"]


@pytest.mark.parametrize("paper_id", ["P20"])
def test_pecunia_shot_noise_only_vs_negated_measured_noise(records, paper_id):
    record = next(record for record in records if record.paper_id == paper_id)
    flagged = evaluate_pecunia_2025_and_blip(record)
    assert flagged["shot_noise_or_theoretical_noise_flag"] is True
    assert "SHOT_OR_CALCULATED_NOISE_DSTAR_ESTIMATE" in flagged["risk_flags"]

    measured = _with_metrics(
        record,
        measurement_notes=(
            "Noise was measured with a spectrum analyzer; D* uses the measured noise spectral density. "
            "This is not a shot-noise-only or Johnson-plus-shot calculation."
        ),
    )
    clean = evaluate_pecunia_2025_and_blip(measured)
    assert clean["shot_noise_or_theoretical_noise_flag"] is False
    assert "SHOT_OR_CALCULATED_NOISE_DSTAR_ESTIMATE" not in clean["risk_flags"]


@pytest.mark.parametrize("paper_id", ["P20"])
def test_pecunia_spliced_conditions_paired_control(records, paper_id):
    record = next(record for record in records if record.paper_id == paper_id)
    flagged = evaluate_pecunia_2025_and_blip(record)
    assert flagged["spliced_conditions_flag"] is True
    assert "NON_SIMULTANEOUS_BIAS_OR_CONDITION_SPLICING" in flagged["risk_flags"]
    simultaneous = _with_metrics(
        record,
        measurement_notes="All noise, responsivity, and detectivity were acquired simultaneously at one bias and frequency.",
    )
    assert evaluate_pecunia_2025_and_blip(simultaneous)["spliced_conditions_flag"] is False


def test_literature_record_schema_and_roundtrip(records, raw_collection):
    assert raw_collection["paper_count"] == 20
    assert raw_collection["schema_version"] == "kane3d.v250.literature_20_extracted.v1"
    assert tuple(record.paper_id for record in records) == EXPECTED_PAPER_IDS
    assert len(records) == 20
    for record, raw in zip(records, raw_collection["papers"]):
        assert isinstance(record, LiteraturePaperRecord)
        assert record.to_dict() == raw
        assert record.evidence_quotes
        assert all(quote["page"] >= 1 and quote["quote"].strip() for quote in record.evidence_quotes)


@pytest.mark.parametrize(
    "updates",
    [
        {"paper_id": ""},
        {"year": 1949},
        {"year": True},
        {"journal": " "},
        {"doi": ""},
        {"category": "unsupported"},
        {"material": "unsupported"},
        {"reported_quality": []},
        {"reported_metrics": []},
        {"evidence_quotes": ()},
        {"evidence_quotes": ({"field": "year", "page": 0, "quote": "valid words"},)},
        {"evidence_quotes": ({"field": "year", "page": 1, "quote": " "},)},
        {"omitted_quality_knobs": None},
    ],
)
def test_literature_record_paired_negative_controls(records, updates):
    with pytest.raises((ValueError, TypeError)):
        replace(records[0], **updates)


def test_literature_record_missing_keys_and_nonfinite_negative_controls(records):
    for section, key in (("reported_quality", "core_diameter_nm"), ("reported_metrics", "cutoff_um")):
        payload = records[0].to_dict()
        del payload[section][key]
        with pytest.raises(ValueError, match="missing required keys"):
            LiteraturePaperRecord.from_dict(payload)
    with pytest.raises(ValueError):
        _with_metrics(records[0], mobility_cm2_Vs=float("nan"))
    with pytest.raises(ValueError):
        _with_quality(records[0], temperature_K=float("inf"))
    with pytest.raises(ValueError):
        LiteraturePaperRecord.from_dict([])
    with pytest.raises(ValueError):
        audit_literature_paper(object())
    with pytest.raises(ValueError):
        run_literature_audit_suite([])


def test_loader_rejects_missing_and_malformed_json(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_literature_records(tmp_path / "missing.json")
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not valid JSON", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_literature_records(malformed)
    empty = tmp_path / "empty.json"
    empty.write_text('{"papers": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_literature_records(empty)


def test_full_suite_schema_verdicts_and_monotonic_envelopes(full_suite):
    report = full_suite["report"]
    handoff = full_suite["handoff_batch"]
    assert report["schema_version"] == "kane3d.literature_envelope_audit_report.v1.0.0"
    assert report["paper_count"] == 20
    assert report["all_envelopes_monotonic"] is True
    assert set(report["classification_counts"]) == EXPECTED_VERDICTS
    assert report["classification_counts"] == {
        "CONSISTENT_WITH_REPORTED_QUALITY": 5,
        "BELOW_PESSIMISTIC_ENVELOPE": 0,
        "REQUIRES_UNSTATED_HIGH_QUALITY": 1,
        "EXCEEDS_CLEAN_CEILING": 0,
        "UNTESTABLE_INSUFFICIENT_SPEC": 7,
        "OUTSIDE_MODEL_DOMAIN": 3,
        "THEORY_OR_REVIEW_REFERENCE": 4,
    }
    assert set(report["detector_classification_counts"]) == set(EXPECTED_DETECTOR_CLASSIFICATIONS)
    assert sum(report["classification_counts"].values()) == 20
    assert sum(report["detector_classification_counts"].values()) == 20
    assert [row["paper_id"] for row in report["summary_table"]] == list(EXPECTED_PAPER_IDS)
    assert {result["classification"] for result in report["results"]} == {
        "CONSISTENT_WITH_REPORTED_QUALITY",
        "REQUIRES_UNSTATED_HIGH_QUALITY",
        "UNTESTABLE_INSUFFICIENT_SPEC",
        "OUTSIDE_MODEL_DOMAIN",
        "THEORY_OR_REVIEW_REFERENCE",
    }
    assert {result["paper_id"]: result["classification"] for result in report["results"]} == EXPECTED_CLASSIFICATIONS_BY_PAPER

    materials_checked = set()
    for result in report["results"]:
        assert isinstance(result, dict)
        assert result["envelope_monotonicity_ok"] is True
        assert result["classification"] in EXPECTED_VERDICTS
        json.dumps(result, allow_nan=False)
        envelopes = result["envelopes"]
        if result["audited_material"] is None:
            assert envelopes == {}
            continue
        materials_checked.add(result["audited_material"])
        assert set(envelopes) == {"pessimistic_disorder", "nominal_reported", "clean_single_grain_ceiling"}
        pess = envelopes["pessimistic_disorder"]
        nominal = envelopes["nominal_reported"]
        clean = envelopes["clean_single_grain_ceiling"]
        assert pess["effective_mobility_cm2_Vs"] <= nominal["effective_mobility_cm2_Vs"] + 1.0e-12
        assert nominal["effective_mobility_cm2_Vs"] <= clean["effective_mobility_cm2_Vs"] + 1.0e-12
        # Compare Urbach ordering only when both fits exist; an absent fit is
        # explicitly represented as None rather than fabricated as zero.
        if pess["urbach_energy_meV"] is not None and nominal["urbach_energy_meV"] is not None:
            assert pess["urbach_energy_meV"] + 0.25 >= nominal["urbach_energy_meV"]
        if nominal["urbach_energy_meV"] is not None and clean["urbach_energy_meV"] is not None:
            assert nominal["urbach_energy_meV"] + 0.25 >= clean["urbach_energy_meV"]
        assert all(envelope["peierls_f_sum_passed"] is True for envelope in envelopes.values())
        assert all(math.isfinite(envelope["effective_mobility_cm2_Vs"]) for envelope in envelopes.values())
        assert result["scenario_metadata"]["audited_material"] == result["audited_material"]
    assert materials_checked == {"HgTe", "PbSe", "PbS"}

    assert handoff["schema_version"] == "kane3d.cqd_ir_sim_handoff_batch.v1.0.0"
    assert handoff["sibling_imports_used"] is False
    assert handoff["ir_photodetector_paper_count"] == 6
    assert handoff["representative_operating_point_count"] == 9
    assert [paper["paper_id"] for paper in handoff["ir_photodetector_papers"]] == EXPECTED_HANDOFF_IDS
    assert [paper["claim_id"] for paper in handoff["ir_photodetector_papers"]] == EXPECTED_HANDOFF_CLAIM_IDS
    assert report["cqd_ir_sim_handoff_summary"]["ir_photodetector_paper_ids"] == EXPECTED_HANDOFF_IDS
    assert report["cqd_ir_sim_handoff_summary"]["ir_photodetector_claim_ids"] == EXPECTED_HANDOFF_CLAIM_IDS
    for paper in handoff["ir_photodetector_papers"]:
        assert paper["audited_cqd_material"] in {"HgTe", "PbSe", "PbS"}
        assert "InAs" not in json.dumps(paper)
        assert paper["pecunia_blip_check"]["checklist_kind"] == "internal_metadata_completeness_checklist"
        assert set(paper["scenario_handoffs"]) == {"pessimistic_disorder", "nominal_reported", "clean_single_grain_ceiling"}

    points = handoff["representative_superlattice_operating_points"]
    assert len(points) == 9
    assert len({point["operating_point_id"] for point in points}) == 9
    assert {point["cqd_ir_sim_handoff"]["material"] for point in points} == {"HgTe", "PbSe", "PbS"}
    for material in ("HgTe", "PbSe", "PbS"):
        material_points = [point for point in points if point["cqd_ir_sim_handoff"]["material"] == material]
        assert len(material_points) == 3
        assert {point["quality_tier"] for point in material_points} == {"worse_disorder", "typical_nominal", "clean_ceiling"}
    for point in points:
        reference = point["blip_reference_300K_bg"]
        unity = reference["d_star_blip_pv_unity_qe_jones"]
        film = reference["d_star_blip_pv_500nm_film_jones"]
        pc_film = reference["d_star_blip_pc_500nm_film_jones"]
        assert unity / film == pytest.approx(1.0 / math.sqrt(reference["thin_film_500nm_absorptance_qe"]), rel=1.0e-3)
        assert film / pc_film == pytest.approx(math.sqrt(2.0), rel=1.0e-14)
        assert point["cqd_ir_sim_handoff"]["material"] in {"HgTe", "PbSe", "PbS"}


def test_cli_filtered_json_run_writes_report_and_handoff(tmp_path, capsys, monkeypatch, full_suite):
    # The full-suite test already exercises operating-point generation; reuse it
    # here so CLI I/O coverage does not repeat that expensive solve.
    from kane3d.solvers import literature_envelope_audit

    monkeypatch.setattr(
        literature_envelope_audit,
        "_build_representative_9_operating_points",
        lambda: full_suite["handoff_batch"]["representative_superlattice_operating_points"],
    )
    out_json = tmp_path / "nested" / "report.json"
    handoff_json = tmp_path / "nested" / "handoff.json"
    rc = cli_main(
        [
            "audit-literature",
            "--input",
            str(LITERATURE_JSON),
            "--paper-id",
            "P05",
            "--out-json",
            str(out_json),
            "--handoff-json",
            str(handoff_json),
            "--json",
        ]
    )
    assert rc == 0
    stdout = json.loads(capsys.readouterr().out)
    saved_report = json.loads(out_json.read_text(encoding="utf-8"))
    saved_handoff = json.loads(handoff_json.read_text(encoding="utf-8"))
    assert stdout == saved_report
    assert saved_report["paper_count"] == 1
    assert saved_report["results"][0]["paper_id"] == "P05"
    assert saved_report["all_envelopes_monotonic"] is True
    assert saved_handoff["ir_photodetector_paper_count"] == 0
    assert saved_handoff["representative_operating_point_count"] == 9
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("failure_mode", ["missing", "malformed", "unmatched_filter"])
def test_cli_negative_controls_return_two(tmp_path, capsys, failure_mode):
    input_path = tmp_path / f"{failure_mode}.json"
    arguments = ["audit-literature", "--input", str(input_path)]
    if failure_mode == "malformed":
        input_path.write_text("{broken", encoding="utf-8")
    elif failure_mode == "unmatched_filter":
        input_path.write_text(LITERATURE_JSON.read_text(encoding="utf-8"), encoding="utf-8")
        arguments.extend(["--paper-id", "DOES_NOT_EXIST"])
    rc = cli_main(arguments)
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "kane3d audit-literature error:" in captured.err


# ---------------------------------------------------------------------------
# Wave 3B: target-blind construction, threshold controls, and claim splitting
# ---------------------------------------------------------------------------


def test_wave3b_classification_state_spaces_are_exact():
    assert engine.AUDIT_CLASSIFICATIONS == EXPECTED_AUDIT_CLASSIFICATIONS
    assert engine.DETECTOR_AUDIT_CLASSIFICATIONS == EXPECTED_DETECTOR_CLASSIFICATIONS
    assert engine.ENSEMBLE_UNCERTAINTY_SEEDS == (0, 1, 3, 42, 123)


def test_target_blind_specs_ignore_all_outcome_metrics_on_all_20_papers(records):
    outcome_keys = (
        "mobility_cm2_Vs",
        "electron_mobility_cm2_Vs",
        "hole_mobility_cm2_Vs",
        "d_star_jones",
        "eqe_pct",
        "j_dark_A_cm2",
        "r0a_ohm_cm2",
    )
    for index, record in enumerate(records):
        baseline_material, baseline_specs, baseline_meta = engine._resolve_audit_material_and_specs(record)
        updates = {
            key: (1.0e-8 if (index + offset) % 2 == 0 else 300.0)
            for offset, key in enumerate(outcome_keys)
        }
        mutated_material, mutated_specs, mutated_meta = engine._resolve_audit_material_and_specs(
            _with_metrics(record, **updates)
        )
        assert mutated_material == baseline_material, record.paper_id
        assert mutated_meta == baseline_meta, record.paper_id
        assert {
            name: spec.to_dict() for name, spec in mutated_specs.items()
        } == {name: spec.to_dict() for name, spec in baseline_specs.items()}, record.paper_id


def test_target_blind_p04_carrier_polarity_and_p14_ptype_metadata(records):
    p04 = _record(records, "P04")
    _, base_specs, base_meta = engine._resolve_audit_material_and_specs(p04)
    for electron, hole in ((None, None), (0.54, 0.2), (13.0, 1.0e-8)):
        _, specs, meta = engine._resolve_audit_material_and_specs(
            _with_metrics(
                p04,
                electron_mobility_cm2_Vs=electron,
                hole_mobility_cm2_Vs=hole,
            )
        )
        assert specs == base_specs
        assert meta == base_meta
        assert meta["carrier_polarity_from_quality_metadata"] == "ambipolar_n_reference"
        assert specs["nominal_reported"].doping_cm3 > 0.0

    p14 = _record(records, "P14")
    material, specs, meta = engine._resolve_audit_material_and_specs(p14)
    assert material == "PbS"
    assert meta["doping_cm3_used"] < 0.0
    assert meta["carrier_polarity_from_quality_metadata"] == "p_type"
    assert all(spec.doping_cm3 < 0.0 for spec in specs.values())
    assert all(spec.trap_species == "donor" for spec in specs.values())


def test_conditional_optical_inversion_is_explicit_and_never_clipped(records):
    for paper_id in ("P13", "P17", "P18", "P19"):
        _, specs, meta = engine._resolve_audit_material_and_specs(_record(records, paper_id))
        assert meta["conditional_optical_inversion"] is True
        assert meta["self_validation_disabled_observables"] == ["optical_gap_eV", "cutoff_um"]
        assert set(specs) == set(engine.SCENARIO_ORDER)

    for target in (1.0e-6, 1000.0):
        with pytest.raises(ValueError, match="Unreachable optical_gap target"):
            infer_core_diameter_from_optical_gap_nm("PbS", target, 300.0)

    from kane3d.solvers.cqd_superlattice_transport import (
        _single_dot_energies_detailed,
        get_cqd_material_baseline,
    )

    gap = float(_single_dot_energies_detailed(get_cqd_material_baseline("PbS"), 5.0, 300.0)["raw_opt_gap_eV"])
    assert infer_core_diameter_from_optical_gap_nm("PbS", gap, 300.0) == pytest.approx(5.0, abs=1.0e-3)


def test_synthetic_unseen_blind_holdout_has_identical_specs(records):
    source = _record(records, "P03")
    _, source_specs, source_meta = engine._resolve_audit_material_and_specs(source)
    holdout = replace(
        source,
        paper_id="HOLDOUT_99",
        title="Unseen coupled nanocrystal film with a quantitative transport result",
        authors_short="Synthetic control",
        doi=None,
        reported_metrics={
            **source.reported_metrics,
            "mobility_cm2_Vs": 260.0,
            "electron_mobility_cm2_Vs": 260.0,
            "hole_mobility_cm2_Vs": 1.0e-8,
            "d_star_jones": 1.0e14,
            "eqe_pct": 1000.0,
            "j_dark_A_cm2": -3.4e-8,
            "r0a_ohm_cm2": 2.88e6,
        },
    )
    material, specs, meta = engine._resolve_audit_material_and_specs(holdout)
    assert material == "PbSe"
    assert specs == source_specs
    assert meta == source_meta


def test_p01_p06_p19_insufficient_spec_and_no_detector_fov_in_transport_gaps(results_by_id):
    for paper_id in ("P01", "P06", "P19"):
        result = results_by_id[paper_id]
        assert result["classification"] == "UNTESTABLE_INSUFFICIENT_SPEC"
        assert "fov_deg" not in result["quality_gap_analysis"]["required_unstated_knobs"]
    assert results_by_id["P01"]["quality_gap_analysis"]["envelope_zone"] == "NO_DIRECT_NON_CIRCULAR_TRANSPORT_TARGET"
    assert results_by_id["P06"]["reported_metrics"]["mobility_cm2_Vs"] is None
    assert results_by_id["P19"]["reported_metrics"]["mobility_cm2_Vs"] is None


def test_p03_sheet_density_uncertainty_and_multiseed_post_bruggeman_bands(records, results_by_id):
    result = results_by_id["P03"]
    nominal = result["envelopes"]["nominal_reported"]
    spec = nominal["quality_spec"]
    from kane3d.solvers.cqd_superlattice_transport import (
        SuperlatticeQualitySpec,
        _compute_pitch_and_packing_detailed,
    )

    probe = SuperlatticeQualitySpec(
        material="PbSe",
        lattice_topology="square_2d",
        core_diameter_nm=spec["core_diameter_nm"],
        neck_diameter_nm=spec["neck_diameter_nm"],
        ligand_length_nm=spec["ligand_length_nm"],
    )
    pitch_nm, volume_nm3, _, _, _ = _compute_pitch_and_packing_detailed(probe)
    sheet_density = spec["doping_cm3"] * (volume_nm3 * 1.0e-21) / ((pitch_nm * 1.0e-7) ** 2)
    assert sheet_density == pytest.approx(5.0e12, rel=1.0e-12)
    assert result["scenario_metadata"]["doping_source"] == "converted_from_reported_sheet_density_cm2"
    assert result["classification"] == "CONSISTENT_WITH_REPORTED_QUALITY"
    assert engine._extract_reported_mobility_std_cm2_Vs(_record(records, "P03")) == 2.0

    uncertainty = result["uncertainty_analysis"]
    assert uncertainty["ensemble_seeds"] == [0, 1, 3, 42, 123]
    assert uncertainty["reported_mobility_cm2_Vs"] == 13.0
    assert uncertainty["reported_mobility_std_cm2_Vs"] == 2.0
    assert uncertainty["relative_model_discretization_uncertainty"] == 0.10
    assert uncertainty["nominal_seed_std_cm2_Vs"] >= 0.0
    assert uncertainty["nominal_upper_decision_bound_cm2_Vs"] >= max(
        uncertainty["nominal_seed_min_max_cm2_Vs"]
    )
    assert uncertainty["clean_ceiling_upper_decision_bound_cm2_Vs"] >= max(
        uncertainty["clean_ceiling_seed_min_max_cm2_Vs"]
    )
    assert uncertainty["pessimistic_lower_decision_bound_cm2_Vs"] <= min(
        uncertainty["pessimistic_seed_min_max_cm2_Vs"]
    )


@pytest.mark.parametrize(
    "mobility,expected_classification",
    [(1.0e-8, "BELOW_PESSIMISTIC_ENVELOPE"), (260.0, "EXCEEDS_CLEAN_CEILING")],
)
def test_p03_extreme_mobility_controls_are_never_consistent(records, monkeypatch, mobility, expected_classification):
    monkeypatch.setattr(engine, "ENSEMBLE_UNCERTAINTY_SEEDS", (42,))
    result = audit_literature_paper(
        _with_metrics(
            _record(records, "P03"),
            mobility_cm2_Vs=mobility,
            electron_mobility_cm2_Vs=mobility,
        )
    )
    assert result.classification == expected_classification
    assert result.envelope_monotonicity_ok is True
    assert result.classification != "CONSISTENT_WITH_REPORTED_QUALITY"


def test_p10_p11_filling_exceeds_single_manifold_and_p11_subcapacity_control(records, results_by_id, monkeypatch):
    for paper_id, expected_max in (("P10", 30.0), ("P11", 22.0)):
        result = results_by_id[paper_id]
        meta = result["scenario_metadata"]
        assert result["classification"] == "OUTSIDE_MODEL_DOMAIN"
        assert meta["implied_filling_max_e_per_dot"] == expected_max
        assert meta["single_manifold_capacity_e_per_dot"] == 8
        assert meta["implied_filling_max_e_per_dot"] > meta["single_manifold_capacity_e_per_dot"]
        assert any("exceeds_single_manifold_capacity" in reason for reason in meta["domain_violation_reasons"])
    assert "hexagonal" in results_by_id["P11"]["scenario_metadata"]["topology_approximation_note"]

    p11 = _with_quality(
        _with_metrics(
            _record(records, "P11"),
            measurement_notes="Mean HC electron mobility is 19 ± 8 cm2V−1s−1.",
            mobility_std_cm2_Vs=None,
        ),
        doping_or_carrier_density="n-type PbS at 1e17 cm^-3",
        lattice_topology="2D square PbS superlattice",
        temperature_K=300.0,
    )
    monkeypatch.setattr(engine, "ENSEMBLE_UNCERTAINTY_SEEDS", (42,))
    result = audit_literature_paper(p11)
    assert result.scenario_metadata["implied_filling_max_e_per_dot"] < 8
    assert result.scenario_metadata["outside_model_domain"] is False
    assert result.uncertainty_analysis["reported_mobility_std_cm2_Vs"] == 8.0
    assert result.envelopes["nominal_reported"]["effective_mobility_cm2_Vs"] > 13.0
    assert result.classification == "CONSISTENT_WITH_REPORTED_QUALITY"
    assert result.uncertainty_analysis["nominal_upper_decision_bound_cm2_Vs"] >= 19.0


@pytest.mark.parametrize("failed_field", ["f_sum_converged", "neutrality_satisfied", "out_of_domain"])
def test_transport_diagnostic_gate_fails_closed(records, monkeypatch, failed_field):
    p03 = _record(records, "P03")
    _, specs, _ = engine._resolve_audit_material_and_specs(p03)
    valid = engine.solve_cqd_superlattice_transport(specs["nominal_reported"])
    invalid = replace(valid, **{failed_field: failed_field == "out_of_domain"})
    monkeypatch.setattr(engine, "solve_cqd_superlattice_transport", lambda *args, **kwargs: invalid)
    result = audit_literature_paper(p03)
    assert result.envelope_monotonicity_ok is False
    assert result.classification != "CONSISTENT_WITH_REPORTED_QUALITY"
    assert result.quality_gap_analysis["transport_diagnostics_valid"] is False
    assert result.quality_gap_analysis["envelope_zone"] == "INVALID_TRANSPORT_DIAGNOSTICS_FAIL_CLOSED"
    assert set(result.quality_gap_analysis["failed_diagnostic_scenarios"]) == set(engine.SCENARIO_ORDER)
    for envelope in result.envelopes.values():
        assert envelope["valid_envelope_bound"] is False


def test_p07_dual_transport_and_detector_claims_do_not_mix_specs(results_by_id, full_suite):
    result = results_by_id["P07"]
    transport = _claim(result, "P07::transport_primary")
    detector = _claim(result, "P07::detector_primary")
    assert transport["claim_verdict"] == "REQUIRES_UNSTATED_HIGH_QUALITY"
    assert transport["claim_key"]["temperature_K"] == 77.0
    assert detector["claim_verdict"] == "MEASURED_NOISE_WITH_METADATA_GAPS"
    assert detector["claim_key"]["temperature_K"] == 80.0
    assert detector["claim_key"]["device_id"] == "photodetector_9.0nm"
    assert detector["reported_claim_metrics"]["d_star_jones"] == 5.4e10
    check = detector["detector_audit"]
    assert check["exceeds_unity_qe_blip"] is False
    assert check["cutoff_um_used"] == pytest.approx(4.21, abs=0.01)
    assert check["cutoff_um_used"] != pytest.approx(4.95, abs=0.2)
    assert result["quality_gap_analysis"]["envelope_zone"] == "ABOVE_NOMINAL_WITHIN_CLEAN_CEILING"

    handoff = next(
        item for item in full_suite["handoff_batch"]["ir_photodetector_papers"]
        if item["paper_id"] == "P07"
    )
    assert handoff["claim_operating_conditions"]["temperature_K"] == 80.0
    for scenario in handoff["scenario_handoffs"].values():
        quality = scenario["quality_spec"]
        assert quality["core_diameter_nm"] == pytest.approx(9.0)
        assert quality["temperature_K"] == 80.0


def test_p09_primary_3d_topology_and_local_sts_observable_separation(results_by_id):
    result = results_by_id["P09"]
    assert result["classification"] == "UNTESTABLE_INSUFFICIENT_SPEC"
    assert result["scenario_metadata"]["topology_used"] == "simple_cubic_3d"
    assert result["envelopes"]["nominal_reported"]["quality_spec"]["supercell_shape"] == [3, 3, 3]
    separation = result["quality_gap_analysis"]["local_spectroscopy_observable_separation"]
    assert separation["reported_sts_qd_bandgap_eV"] == 0.7
    assert separation["reported_sts_neck_bandgap_eV"] == 1.1
    assert separation["model_3d_superlattice_quasiparticle_gap_eV"] != 0.7
    assert separation["model_3d_film_optical_gap_eV"] != 0.7
    assert separation["comparable_to_film_optical_gap"] is False
    transport = _claim(result, "P09::transport_primary")
    assert transport["claim_key"]["measurement_type"] == "local_sts_and_eels_spectroscopy"
    assert transport["reported_claim_metrics"]["optical_gap_eV"] is None
    assert transport["reported_claim_metrics"]["sts_qd_bandgap_eV"] == 0.7


def test_p13_gain_and_frequency_ambiguity_are_independent_flags(records, results_by_id):
    check = results_by_id["P13"]["pecunia_blip_check"]
    assert check["frequency_or_condition_ambiguity_flag"] is True
    assert check["photoconductive_gain_reported_flag"] is True
    assert check["spliced_conditions_flag"] is False
    assert "CAPTION_VS_TEXT_MODULATION_FREQUENCY_AMBIGUITY" in check["risk_flags"]
    assert "10 Hz" in _record(records, "P13").reported_metrics["measurement_notes"]
    assert "30 Hz" in _record(records, "P13").reported_metrics["measurement_notes"]

    gain_only = evaluate_pecunia_2025_and_blip(
        _with_metrics(_record(records, "P13"), measurement_notes="photoconductive gain of order 10,000")
    )
    assert gain_only["photoconductive_gain_reported_flag"] is True
    assert gain_only["gain_inflated_eqe_flag"] is False
    assert gain_only["spliced_conditions_flag"] is False
    assert gain_only["frequency_or_condition_ambiguity_flag"] is False


def test_p14_recombination_centre_prose_does_not_create_transport_target(records, results_by_id):
    record = _record(records, "P14")
    assert "10^16 cm^-3" in record.reported_metrics["measurement_notes"]
    assert record.reported_metrics["mobility_cm2_Vs"] is None
    result = results_by_id["P14"]
    assert result["classification"] == "UNTESTABLE_INSUFFICIENT_SPEC"
    assert result["quality_gap_analysis"]["envelope_zone"] == "NO_DIRECT_NON_CIRCULAR_TRANSPORT_TARGET"
    assert result["scenario_metadata"]["doping_cm3_used"] < 0.0


def test_p02_p05_contextual_theory_references_and_p08_arrhenius(results_by_id):
    for paper_id in ("P02", "P05"):
        comparison = results_by_id[paper_id]["theory_comparison"]
        assert comparison["quantitative_validation_performed"] is False
        assert comparison["quantitative_agreement_established"] is False
        assert results_by_id[paper_id]["classification"] == "THEORY_OR_REVIEW_REFERENCE"

    comparison = results_by_id["P08"]["theory_comparison"]
    assert comparison["arrhenius_temperatures_K"] == [220.0, 250.0, 280.0, 305.0, 330.0]
    assert len(comparison["nominal_dc_conductivity_S_m"]) == 5
    assert len(comparison["pessimistic_dc_conductivity_S_m"]) == 5
    for scenario in ("nominal", "pessimistic"):
        slope, _ = np.polyfit(
            1.0 / np.asarray(comparison["arrhenius_temperatures_K"]),
            np.log(comparison[f"{scenario}_dc_conductivity_S_m"]),
            1,
        )
        expected_ea = round(float(-1000.0 * engine.KB_EV_K * slope), 2)
        # Conductivities are serialized to 8 decimals; allow only the resulting
        # sub-meV round-trip difference in the independently refitted slope.
        assert comparison[f"ea_{scenario}_arrhenius_meV"] == pytest.approx(expected_ea, abs=0.5)
        stored_ea = comparison[f"ea_{scenario}_arrhenius_meV"]
        assert f"{stored_ea:.2f} meV" in comparison["agreement_assessment"]
    assert comparison["nominal_within_published_range"] is True
    assert comparison["pessimistic_within_published_range"] is False
    assert comparison["partial_range_overlap"] is True
    assert comparison["quantitative_agreement_established"] is False
    assert "partially overlaps" in comparison["agreement_assessment"]


@pytest.mark.parametrize(
    "ea_nominal,ea_pessimistic,expected_phrase",
    [(110.0, 130.0, "both lie within"), (200.0, 250.0, "lies outside")],
)
def test_p08_arrhenius_agreement_updates_dynamically(records, monkeypatch, ea_nominal, ea_pessimistic, expected_phrase):
    from dataclasses import dataclass
    from types import SimpleNamespace

    @dataclass(frozen=True)
    class SyntheticSpec:
        temperature_K: float
        doping_cm3: float

    activation = {1.0e17: ea_pessimistic, 1.0e16: ea_nominal}

    def synthetic_solve(spec, **kwargs):
        ea = activation[spec.doping_cm3]
        conductivity = math.exp(-(ea * 1.0e-3) / (engine.KB_EV_K * spec.temperature_K))
        return SimpleNamespace(
            spec=SyntheticSpec(spec.temperature_K, spec.doping_cm3),
            dc_conductivity_S_m=conductivity,
            trap_drift_factor=0.5,
        )

    monkeypatch.setattr(engine, "solve_cqd_superlattice_transport", synthetic_solve)
    reports = {
        "nom": SimpleNamespace(
            spec=SyntheticSpec(300.0, 1.0e16),
            trap_drift_factor=0.5,
        ),
        "pess": SimpleNamespace(
            spec=SyntheticSpec(300.0, 1.0e17),
            trap_drift_factor=0.5,
        ),
    }
    comparison = engine._build_theory_or_review_comparison(_record(records, "P08"), reports)
    assert comparison["ea_nominal_arrhenius_meV"] == pytest.approx(ea_nominal, abs=0.01)
    assert comparison["ea_pessimistic_arrhenius_meV"] == pytest.approx(ea_pessimistic, abs=0.01)
    assert expected_phrase in comparison["agreement_assessment"]
    assert f"{ea_nominal:.2f} meV" in comparison["agreement_assessment"]
    assert f"{ea_pessimistic:.2f} meV" in comparison["agreement_assessment"]
    assert comparison["quantitative_agreement_established"] is (expected_phrase == "both lie within")


def test_p15_neck_ratio_sweep_numbers_and_soc_caveat(results_by_id):
    comparison = results_by_id["P15"]["theory_comparison"]
    ratios = [0.15, 0.25, 0.35, 0.45, 0.55]
    assert comparison["sampled_d_over_D_ratios"] == ratios
    sweep = comparison["kane3d_honeycomb_predictions"]
    assert list(sweep) == [f"d_over_D_{ratio:.2f}" for ratio in ratios]
    widths = [sweep[f"d_over_D_{ratio:.2f}"]["conduction_miniband_width_meV"] for ratio in ratios]
    qp_gaps = [sweep[f"d_over_D_{ratio:.2f}"]["quasiparticle_gap_eV"] for ratio in ratios]
    optical_gaps = [sweep[f"d_over_D_{ratio:.2f}"]["optical_gap_eV"] for ratio in ratios]
    assessment = comparison["agreement_assessment"]
    # The prose reports the exact extrema of each below/above-0.30 group.
    assert f"{widths[0]:.2f}-{widths[1]:.2f} meV" in assessment
    assert f"{widths[2]:.2f}-{widths[-1]:.2f} meV" in assessment
    assert all(widths[index] <= widths[index + 1] for index in range(len(widths) - 1))
    assert f"{min(qp_gaps):.4f}-{max(qp_gaps):.4f} eV" in assessment
    assert f"{min(optical_gaps):.4f}-{max(optical_gaps):.4f} eV" in assessment
    assert f"{min(abs(gap - 0.40) for gap in qp_gaps):.4f} eV" in assessment
    assert comparison["monotonic_bandwidth_vs_neck_ratio"] is True
    assert comparison["sharp_onset_at_0p30_observed"] is False
    assert "increases smoothly" in assessment
    assert comparison["soc_topological_verification_available"] is False
    assert "2-band scalar" in comparison["model_scope_limitation"]
    assert "spin-orbit coupling" in comparison["model_scope_limitation"]


def test_p17_signal_cutoff_and_temperature_claims_are_separate(results_by_id):
    result = results_by_id["P17"]
    detector = _claim(result, "P17::detector_primary")
    gain = _claim(result, "P17::gain_eqe_room_temp")
    assert detector["claim_key"]["temperature_K"] == 200.0
    assert detector["reported_claim_metrics"]["d_star_jones"] == 2.0e12
    assert detector["reported_claim_metrics"]["eqe_pct"] is None
    assert gain["claim_key"]["temperature_K"] == 300.0
    assert gain["reported_claim_metrics"]["eqe_pct"] == 1000.0
    assert gain["reported_claim_metrics"]["d_star_jones"] is None
    check = detector["detector_audit"]
    assert check["lambda_signal_um"] == 1.55
    assert check["lambda_cutoff_um"] == 2.5
    assert check["detector_classification"] == "GAIN_AMPLIFIED_EQE_AND_METADATA_CAVEAT"
    assert check["gain_inflated_eqe_flag"] is True
    assert check["exceeds_unity_qe_blip"] is False


def test_p18_fpa_primary_is_not_contaminated_by_single_pixel_comparator(records, results_by_id):
    result = results_by_id["P18"]
    primary = _claim(result, "P18::detector_primary")
    comparator = _claim(result, "P18::detector_single_pixel_comparator")
    assert primary["reported_claim_metrics"]["d_star_jones"] == 3.0e10
    assert primary["detector_audit"]["shot_noise_or_theoretical_noise_flag"] is False
    assert primary["claim_key"]["freq_hz"] is None
    raw_claims = engine.extract_paper_claims(_record(records, "P18"))
    raw_primary = next(claim for claim in raw_claims if claim["claim_id"] == "P18::detector_primary")
    assert raw_primary["speed_test_modulation_freq_hz"] == 500.0
    assert raw_primary["freq_is_speed_test_only"] is True
    assert "modulation_freq_hz" in primary["detector_audit"]["missing_metadata_knobs"]
    assert comparator["reported_claim_metrics"]["d_star_jones"] == 1.0e11
    assert comparator["claim_key"]["noise_method"] == "modeled_or_shot_noise_equation"
    assert comparator["detector_audit"]["detector_classification"] == "MODELED_OR_SHOT_NOISE_DSTAR_SHORTCUT"


def test_p19_zero_bias_johnson_claim_is_separate_from_reverse_bias_dark_current(results_by_id):
    result = results_by_id["P19"]
    primary = _claim(result, "P19::detector_primary")
    dark = _claim(result, "P19::dark_current_reverse_bias")
    assert primary["claim_key"]["bias_V"] == 0.0
    assert primary["reported_claim_metrics"]["j_dark_A_cm2"] is None
    assert primary["reported_claim_metrics"]["r0a_ohm_cm2"] == 2.88e6
    assert primary["claim_key"]["lambda_signal_um"] == 1.35
    assert dark["claim_key"]["bias_V"] == -1.0
    assert dark["reported_claim_metrics"]["j_dark_A_cm2"] == 3.4e-8
    check = primary["detector_audit"]
    assert check["noise_method"] == "measured_psd_johnson_limited"
    # QE is the detector claim's own Beer-Lambert scenario; the noise term
    # must contain only the matched 0 V Johnson resistance, never J_dark.
    qe = check["thin_film_qe_assumed"]
    expected = (qe * engine.E_CHARGE_C * 1.35e-6 / (engine.H_PLANCK_J_S * engine.C_LIGHT_M_PER_S)) / math.sqrt(
        4.0 * engine.KB_J_K * 300.0 / 2.88e6
    )
    assert check["d_star_thermal_shot_limit_jones"] == pytest.approx(expected, rel=1.0e-3)


def test_p20_inas_primary_and_pbs_substudy_have_isolated_handoffs(results_by_id, full_suite):
    result = results_by_id["P20"]
    assert result["classification"] == "OUTSIDE_MODEL_DOMAIN"
    primary = _claim(result, "P20::detector_primary")
    substudy = _claim(result, "P20::substudy_PbS_LDP")
    assert primary["claim_key"]["material"] == "InAs"
    assert primary["in_cqd_model_domain"] is False
    assert primary["claim_verdict"] == "OUTSIDE_MODEL_DOMAIN"
    assert substudy["claim_key"]["material"] == "PbS"
    assert substudy["in_cqd_model_domain"] is True
    assert substudy["claim_key"]["bias_V"] == -0.1
    assert substudy["reported_claim_metrics"]["j_dark_A_cm2"] == 6.0e-7
    assert substudy["reported_claim_metrics"]["d_star_jones"] == 5.8e11

    handoff = next(
        item for item in full_suite["handoff_batch"]["ir_photodetector_papers"]
        if item["claim_id"] == "P20::substudy_PbS_LDP"
    )
    assert handoff["paper_id"] == "P20"
    assert handoff["reported_primary_material"] == "other"
    assert handoff["audited_cqd_material"] == "PbS"
    assert handoff["claim_operating_conditions"]["bias_V"] == -0.1
    assert "InAs" not in json.dumps(handoff)


# ---------------------------------------------------------------------------
# Wave 3B: exact SI BLIP controls, JSON-safe thermal floor, and provenance
# ---------------------------------------------------------------------------


def test_blip_exact_fov_mode_and_signal_cutoff_scaling():
    pv = compute_blip_detectivity_jones(2.5, 300.0, 180.0, 1.0, "photovoltaic")
    narrow = compute_blip_detectivity_jones(2.5, 300.0, 60.0, 1.0, "photovoltaic")
    pc = compute_blip_detectivity_jones(2.5, 300.0, 180.0, 1.0, "photoconductive")
    signal_scaled = compute_blip_detectivity_jones(
        2.5, 300.0, 180.0, 1.0, "photovoltaic", signal_wavelength_um=1.55
    )
    assert narrow / pv == pytest.approx(2.0, rel=1.0e-14)
    assert pv / pc == pytest.approx(math.sqrt(2.0), rel=1.0e-14)
    assert signal_scaled / pv == pytest.approx(1.55 / 2.5, rel=1.0e-14)
    with pytest.raises(ValueError, match="cannot exceed step-response cutoff"):
        compute_blip_detectivity_jones(2.5, signal_wavelength_um=2.6)


def test_blip_thermal_floor_returns_finite_json_safe_log_domain_result():
    assert compute_blip_detectivity_jones(0.06, 300.0) is None
    detailed = engine.compute_blip_detectivity_detailed(0.06, 300.0)
    assert detailed["x_c"] >= 700.0
    assert detailed["d_star_blip_jones"] is None
    assert detailed["photon_flux_cm2_s"] is None
    assert detailed["status"] == "beyond_float64_thermal_floor"
    assert math.isfinite(detailed["log10_d_star_blip_jones"])
    assert math.isfinite(detailed["log10_photon_flux_cm2_s"])
    json.dumps(detailed, allow_nan=False)


def _thermal_shot_ceiling(j_dark):
    return engine._evaluate_detector_claim_metrics(
        title="Synthetic reverse-bias detector",
        notes="Measured dark current at -1 V; measured noise spectral density.",
        omitted_quality_knobs=(),
        temperature_K=300.0,
        bias_V=-1.0,
        fov_deg=None,
        freq_hz=None,
        freq_is_speed_test_only=False,
        lambda_signal_um=1.35,
        lambda_cutoff_um=None,
        d_star_jones=None,
        eqe_pct=25.0,
        j_dark_A_cm2=j_dark,
        j_dark_matched_bias=True,
        r0a_ohm_cm2=None,
        r0a_matched_bias=False,
    )["d_star_thermal_shot_limit_jones"]


def test_thermal_shot_ceiling_uses_absolute_reverse_bias_dark_current():
    positive = _thermal_shot_ceiling(3.4e-8)
    negative = _thermal_shot_ceiling(-3.4e-8)
    assert positive is not None and math.isfinite(positive)
    assert negative == positive


def test_wavelength_units_are_si_normalized_and_millimetres_rejected(records):
    p17 = _record(records, "P17")
    for text in ("1550 nm", "1,550 nm", "1.55 um", "1.55 μm"):
        record = _with_metrics(p17, measurement_notes=f"Headline detectivity at {text} laser diode.")
        wavelengths = engine._extract_signal_and_cutoff_wavelengths_um(record)
        assert wavelengths["lambda_signal_um"] == 1.55
        assert wavelengths["lambda_cutoff_um"] == 2.5
        assert wavelengths["signal_source"] == "notes_signal_or_peak_wavelength"

    rejected = engine._extract_signal_and_cutoff_wavelengths_um(
        _with_metrics(p17, measurement_notes="Headline detectivity at 1.55 mm laser diode.")
    )
    assert rejected["lambda_signal_um"] is None


def test_provenance_paraphrase_negation_and_splicing_negative_controls():
    evaluated = engine._evaluate_detector_claim_metrics(
        title="Synthetic detector",
        notes="D* was inferred using the shot-noise equation from measured dark current.",
        omitted_quality_knobs=(),
        temperature_K=300.0,
        bias_V=-0.2,
        fov_deg=None,
        freq_hz=10.0,
        freq_is_speed_test_only=False,
        lambda_signal_um=1.55,
        lambda_cutoff_um=2.5,
        d_star_jones=1.0e10,
        eqe_pct=25.0,
        j_dark_A_cm2=3.4e-8,
        j_dark_matched_bias=True,
        r0a_ohm_cm2=None,
        r0a_matched_bias=False,
    )
    assert evaluated["shot_noise_or_theoretical_noise_flag"] is True
    assert evaluated["detector_classification"] == "MODELED_OR_SHOT_NOISE_DSTAR_SHORTCUT"
    assert evaluated["checklist_kind"] == "internal_metadata_completeness_checklist"

    spliced = engine._classify_noise_and_condition_provenance(
        "The device combines responsivity at one bias with noise at another."
    )
    assert spliced["spliced_conditions"] is True
    negated = engine._classify_noise_and_condition_provenance(
        "The device does not combine responsivity at one bias with noise at another; "
        "detectivity is not calculated from shot noise."
    )
    assert negated["spliced_conditions"] is False
    assert negated["shot_or_calc_noise"] is False

