"""Standalone release-candidate regressions for 3D CQD closure contracts."""
from __future__ import annotations

import importlib.util
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kane3d.electrostatics.poisson_3d import build_cqd_superlattice_hamiltonian
from kane3d.solvers import cqd_superlattice_transport as transport
from kane3d.solvers.contact_slicing import (
    ContactBlockSystem,
    _thick_restart_lanczos_lm,
    factor_hermitian_dense_ldl,
    solve_contact_slicing,
)
from kane3d.solvers.literature_envelope_audit import (
    LiteraturePaperRecord,
    _is_transport_report_diagnostically_valid,
    evaluate_pecunia_2025_and_blip,
    extract_paper_claims,
    load_literature_records,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GRID_SHAPES = ((4, 3, 3), (3, 4, 3), (3, 3, 4))
PERIODIC_AXES = {
    "periodic": (True, True, True),
    "open": (False, False, False),
    "slab_z": (True, True, False),
    "dirichlet_z": (True, True, False),
}


def _reference_hamiltonian(
    grid_shape,
    *,
    bc,
    spinful,
    valence_eV=-0.25,
    conduction_eV=0.25,
    t_val_eV=0.025,
    t_cond_eV=-0.035,
    t_inter_eV=0.010,
    defect_site_idx=None,
    defect_dv_eV=0.0,
):
    """Independent scalar-loop complex128 tight-binding reference."""
    nx, ny, nz = grid_shape
    n_dots = nx * ny * nz
    n_spin = 2 if spinful else 1
    n_orb = 2 * n_spin
    periodic_axes = PERIODIC_AXES[bc]
    h = np.zeros((n_dots * n_orb, n_dots * n_orb), dtype=np.complex128)
    onsite = (
        [valence_eV, valence_eV, conduction_eV, conduction_eV]
        if spinful
        else [valence_eV, conduction_eV]
    )
    for q in range(n_dots):
        for orbital, energy in enumerate(onsite):
            h[q * n_orb + orbital, q * n_orb + orbital] += energy

    def add_bond(src, dst):
        for spin in range(n_spin):
            sv, sc = src * n_orb + spin, src * n_orb + n_spin + spin
            dv, dc = dst * n_orb + spin, dst * n_orb + n_spin + spin
            h[sv, dv] += t_val_eV
            h[dv, sv] += t_val_eV
            h[sc, dc] += t_cond_eV
            h[dc, sc] += t_cond_eV
            h[sv, dc] += t_inter_eV
            h[dc, sv] += t_inter_eV
            h[sc, dv] -= t_inter_eV
            h[dv, sc] -= t_inter_eV

    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                src = np.ravel_multi_index((x, y, z), grid_shape)
                for axis in range(3):
                    coord = (x, y, z)
                    if periodic_axes[axis]:
                        dst_coord = list(coord)
                        dst_coord[axis] = (dst_coord[axis] + 1) % grid_shape[axis]
                        dst = np.ravel_multi_index(tuple(dst_coord), grid_shape)
                    elif coord[axis] + 1 < grid_shape[axis]:
                        dst_coord = list(coord)
                        dst_coord[axis] += 1
                        dst = np.ravel_multi_index(tuple(dst_coord), grid_shape)
                    else:
                        continue
                    add_bond(src, dst)

    if defect_site_idx is not None:
        for orbital in range(n_orb):
            idx = defect_site_idx * n_orb + orbital
            h[idx, idx] += defect_dv_eV
    return h


@pytest.mark.parametrize("grid_shape", GRID_SHAPES)
@pytest.mark.parametrize("bc", sorted(PERIODIC_AXES))
@pytest.mark.parametrize("spinful", [False, True])
def test_hamiltonian_matches_independent_complex_reference(grid_shape, bc, spinful):
    got = build_cqd_superlattice_hamiltonian(grid_shape, bc=bc, spinful=spinful)
    expected = _reference_hamiltonian(grid_shape, bc=bc, spinful=spinful)
    assert got.dtype == np.float64
    assert np.max(np.abs(got.toarray().astype(np.complex128) - expected)) < 1e-13


@pytest.mark.parametrize("spinful", [False, True])
def test_open_spectrum_is_permutation_invariant_but_slab_is_distinct(spinful):
    spectra = [
        np.linalg.eigvalsh(
            build_cqd_superlattice_hamiltonian(shape, bc="open", spinful=spinful).toarray()
        )
        for shape in GRID_SHAPES
    ]
    for spectrum in spectra[1:]:
        assert np.max(np.abs(spectrum - spectra[0])) < 1e-13
    for bc in ("slab_z", "dirichlet_z"):
        slab = np.linalg.eigvalsh(
            build_cqd_superlattice_hamiltonian(GRID_SHAPES[0], bc=bc, spinful=spinful).toarray()
        )
        assert np.max(np.abs(slab - spectra[0])) > 1e-6


@pytest.mark.parametrize("grid_shape", GRID_SHAPES)
@pytest.mark.parametrize("bc", ["periodic", "open"])
@pytest.mark.parametrize("spinful", [False, True])
def test_defect_hamiltonian_exact_parity(grid_shape, bc, spinful):
    got = build_cqd_superlattice_hamiltonian(
        grid_shape, bc=bc, spinful=spinful, defect_site_idx=13, defect_dv_eV=0.22
    ).toarray()
    expected = _reference_hamiltonian(
        grid_shape, bc=bc, spinful=spinful, defect_site_idx=13, defect_dv_eV=0.22
    )
    assert np.max(np.abs(got.astype(np.complex128) - expected)) < 1e-13


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bc": "invalid"},
        {"defect_site_idx": -1},
        {"defect_site_idx": 36},
        {"defect_site_idx": True},
        {"defect_site_idx": np.bool_(True)},
        {"defect_site_idx": -0.5},
        {"defect_site_idx": 12.9},
        {"defect_site_idx": float("inf")},
        {"defect_dv_eV": float("nan")},
        {"defect_dv_eV": float("inf")},
    ],
    ids=[
        "invalid_bc",
        "negative_site",
        "site_at_bound",
        "bool_site",
        "np_bool_site",
        "neg_float_site",
        "pos_float_site",
        "inf_site",
        "nan_defect",
        "inf_defect",
    ],
)
def test_hamiltonian_rejects_invalid_contract_inputs(kwargs):
    params = {"defect_site_idx": 13, "defect_dv_eV": 0.22, **kwargs}
    with pytest.raises((ValueError, TypeError)):
        build_cqd_superlattice_hamiltonian((3, 4, 3), **params)


@pytest.mark.parametrize("spinful", [False, True])
@pytest.mark.parametrize("bc", ["periodic", "open"])
def test_contact_slicing_matches_dense_defect_window(spinful, bc):
    h_defect_csr = build_cqd_superlattice_hamiltonian(
        (3, 4, 3), bc=bc, spinful=spinful, defect_site_idx=13, defect_dv_eV=0.22
    ).astype(np.complex128)
    dense = h_defect_csr.toarray()
    boundary = np.arange(8)
    interior = np.arange(8, dense.shape[0])
    system = ContactBlockSystem.from_callable(
        lambda _k: h_defect_csr, boundary, interior, local_dim=2 if spinful else 1
    )
    window = (-0.2, 0.2)
    result = solve_contact_slicing(
        system, [(0.0, 0.0, 0.0)], window, sigma_eV=0.05, compute_band_edges=False
    )
    assert result.all_counts_match is True
    assert result.k_results[0].certificate.count_match is True
    expected = np.linalg.eigvalsh(dense)
    expected = expected[(expected > window[0]) & (expected < window[1])]
    got = result.k_results[0].eigenvalues_eV
    assert got.size == expected.size
    assert np.max(np.abs(got - expected)) < 1e-9


def _load_wo4():
    path = REPO_ROOT / "benchmarks" / "bench_3d_multiscale_defect.py"
    spec = importlib.util.spec_from_file_location("_rc3_wo4", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def wo4():
    return _load_wo4()


def test_wo4_3d_trap_contract(wo4):
    result = wo4.verify_wo4_3d_trap_contract()
    assert result["grid_shape"] == [2, 2, 2]
    assert result["n_edges"] == 24
    assert result["full_dimension"] == 576
    assert result["periodic_winding_rank"] == 3
    assert result["open_cube_winding_rank"] == 0
    assert isinstance(result["resonant_trap_neck_idx"], int)
    assert result["resonant_trap_neck_idx"] is not None
    assert result["trap_spectral_shift_eV"] > 1e-5


def test_gate0c_holdouts_preserves_3d_grid_shape(wo4, monkeypatch):
    # Exercise the benchmark orchestration and returned 3D shape with tiny exact
    # systems; the real 3D spectral contract is covered by the trap test above.
    from types import SimpleNamespace

    import scipy.sparse as sp

    class TinyHoldoutSystem:
        def __init__(self, material_card, n_core_sites, n_modes):
            self.card_sha256 = material_card.name
            self.config = wo4._spinor_config_from_material_card(
                material_card, n_core_sites=n_core_sites
            )
            self.window_eV = (-1.5, 1.5)
            self.n_modes = n_modes

        def build_full_superlattice_and_patches(self, dots, necks, **kwargs):
            identity = np.eye(dots.shape[0] * self.n_modes, dtype=np.complex128)
            h = sp.csr_matrix(identity)
            return h, [identity], [], None

        def oracle_sample(self, dots, necks, *args):
            return dots.copy(), necks.copy()

        def make_evaluators(self):
            def core(dots):
                return np.zeros((dots.shape[0], 4, 4), dtype=np.complex128), None

            def dimer(src, dst, necks):
                n = necks.shape[0]
                zeros = np.zeros((n, 4, 4), dtype=np.complex128)
                return zeros, zeros.copy(), zeros.copy(), None, None, None

            return core, dimer

    class TinyNSA:
        def __init__(self, **kwargs):
            pass

        def build_effective_operator(self, h, projectors, **kwargs):
            return SimpleNamespace(
                window_eigenvalues_eV=np.zeros(h.shape[0]),
                max_full_residual_eV=0.0,
                orthogonality_defect=0.0,
                hermiticity_err=0.0,
                trs_err=0.0,
                promoted_sink_indices=[],
                remainder_diagnostic=SimpleNamespace(pole_intrusion_detected=False),
            )

    class ExactLocalDecoder:
        @staticmethod
        def assemble_superlattice_conformal(dots, **kwargs):
            return SimpleNamespace(
                assembly=SimpleNamespace(H_csr=sp.csr_matrix(np.eye(dots.shape[0] * 4, dtype=np.complex128))),
                gate_stats=SimpleNamespace(
                    edge_fallback_rate=0.0,
                    foreign_card_fallback_rate=0.0,
                    foreign_card_detected=False,
                ),
            )

    class LightweightLearner:
        def __init__(self, **kwargs):
            pass

        def run(self, *args, **kwargs):
            return SimpleNamespace(
                decoder=ExactLocalDecoder(), oracle_queries_total=0,
                oracle_label_time_s=0.0, training_time_s=100.0,
                calibration_time_s=0.0, total_cold_investment_s=100.0,
                error_reduction_ratio=1.0, learning_curve=[],
            )

    def measure_without_tracing(fn):
        start = __import__("time").perf_counter()
        result = fn()
        return result, float(__import__("time").perf_counter() - start), 0

    class TinyRouter:
        def __init__(self, atom_ctx, **kwargs):
            self.enable_learned_surrogate = kwargs["enable_learned_surrogate"]
            self.learned_stage_status = kwargs["learned_stage_status"]

        def assemble(self, dots):
            return SimpleNamespace(
                executed_route="deterministic",
                learned_stage_status=self.learned_stage_status,
                card_sha256="tiny",
            )

    monkeypatch.setattr(wo4, "AtomisticWannierDimerContext", lambda **kwargs: object())
    monkeypatch.setattr(wo4, "PathP3MultiscaleRouter", TinyRouter)
    monkeypatch.setattr(wo4, "_FullSpaceMultiscaleHoldoutSystem", TinyHoldoutSystem)
    monkeypatch.setattr(wo4, "ResolventNSAOperator", TinyNSA)
    monkeypatch.setattr(wo4, "VerifiableOracleActiveLearner", LightweightLearner)
    monkeypatch.setattr(wo4, "_measure_peak_and_time", measure_without_tracing)
    result = wo4.benchmark_gate0c_holdouts_and_pruning(n_queries_per_holdout=1)
    assert isinstance(result, dict)
    assert result["grid_shape"] == [2, 2, 2]


def _fast_spec(n_realizations=1):
    return transport.SuperlatticeQualitySpec(
        material="HgTe",
        temperature_K=30.0,
        seed=14,
        size_polydispersity_frac=0.12,
        doping_cm3=3.0e18,
        supercell_shape=(2, 2, 2),
        n_disorder_realizations=n_realizations,
        n_k_twist=1,
    )


def _assert_nonfinite_report(report, *, kcl=False, joule=False, conductivity=False):
    assert "kirchhoff_nonfinite_diagnostic" in report.validity_flags
    if kcl:
        assert "kirchhoff_kcl_nonconserving" in report.validity_flags
        assert not math.isfinite(report.kirchhoff_normalized_kcl_residual)
    if joule:
        assert "kirchhoff_joule_flux_mismatch" in report.validity_flags
        assert not math.isfinite(report.kirchhoff_joule_vs_flux_rel_err)
    if conductivity:
        assert not math.isfinite(report.dc_conductivity_S_m)
    assert report.out_of_domain is True
    assert _is_transport_report_diagnostically_valid(report) is False
    with pytest.raises(ValueError):
        report.to_cqd_ir_sim_handoff()


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf")], ids=["nan", "inf"])
@pytest.mark.parametrize(
    "field",
    [
        "normalized_kcl_residual",
        "kcl_residual_rel",
        "joule_vs_flux_rel_err",
        "joule_flux_rel_err",
        "conductivity_S_m",
    ],
)
def test_single_carrier_nonfinite_diagnostic_propagates(monkeypatch, field, nonfinite):
    original = transport._solve_linear_kirchhoff_from_log_conductances
    calls = 0

    def injected(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        # Two preliminary neutrality networks precede the final electron/hole pair.
        if calls == 6:
            result = dict(result)
            result[field] = nonfinite
        return result

    monkeypatch.setattr(transport, "_solve_linear_kirchhoff_from_log_conductances", injected)
    report = transport.solve_cqd_superlattice_transport(_fast_spec())
    assert calls == 6
    kcl = field in ("normalized_kcl_residual", "kcl_residual_rel")
    joule = field in ("joule_vs_flux_rel_err", "joule_flux_rel_err")
    _assert_nonfinite_report(report, kcl=kcl, joule=joule, conductivity=field == "conductivity_S_m")


@pytest.mark.parametrize(
    "field", ["normalized_kcl_residual", "joule_vs_flux_rel_err"]
)
def test_later_realization_nonfinite_survives_finite_accumulator(monkeypatch, field):
    original = transport.solve_kirchhoff_miller_abrahams_network
    calls = 0

    def injected(*args, **kwargs):
        nonlocal calls
        report = original(*args, **kwargs)
        calls += 1
        if calls == 2:
            assert math.isfinite(getattr(report, field))
            report = replace(report, **{field: float("nan")})
        return report

    monkeypatch.setattr(transport, "solve_kirchhoff_miller_abrahams_network", injected)
    report = transport.solve_cqd_superlattice_transport(_fast_spec(n_realizations=2))
    assert calls == 2
    assert len(report.per_realization_kirchhoff) == 2
    assert math.isfinite(getattr(report.per_realization_kirchhoff[0], field))
    assert math.isnan(getattr(report.per_realization_kirchhoff[1], field))
    _assert_nonfinite_report(
        report, kcl=field == "normalized_kcl_residual", joule=field == "joule_vs_flux_rel_err"
    )


@pytest.fixture(scope="module")
def literature_records():
    corpus = REPO_ROOT / "benchmarks" / "results" / "quality_maps_and_audit" / "literature_20_extracted.json"
    return {record.paper_id: record for record in load_literature_records(corpus)}


def _with_notes(record, notes):
    return replace(record, reported_metrics={**record.reported_metrics, "measurement_notes": notes})


def _claims_by_id(record):
    return {claim["claim_id"]: claim for claim in extract_paper_claims(record)}


@pytest.mark.parametrize(
    "notes",
    [
        "Transport used 13.1 nm dots at 77 K. The 200 µm detector was tested at 300 K. Its dots were 9 nm in diameter.",
        "Transport used 13.1 nm dots at 77 K. The 200 µm detector was tested at 300 K. These QDs were 9 nm across.",
        "Transport used 13.1 nm dots at 77 K. The 200 µm detector used 9 nm dots at 300 K.",
    ],
)
def test_p07_anaphoric_detector_followup_stays_detector_scoped(literature_records, notes):
    claims = _claims_by_id(_with_notes(literature_records["P07"], notes))
    detector = claims["P07::detector_primary"]
    assert detector["core_diameter_nm_override"] == 9.0
    assert detector["core_diameter_nm_override"] not in (13.1, 200.0)
    assert detector["claim_key"]["temperature_K"] == 300.0
    transport_claim = claims["P07::transport_primary"]
    assert transport_claim["core_diameter_nm_override"] == 13.1
    assert transport_claim["claim_key"]["temperature_K"] == 77.0


def test_p17_unrelated_electronics_ambient_does_not_split_local_eqe(literature_records):
    notes = (
        "The photocurrent gain EQE of 1000% was measured at 200 K under 1 V. "
        "D* was measured at 200 K under 1000 mV. "
        "Ambient temperature of the electronics was 300 K."
    )
    claims = _claims_by_id(_with_notes(literature_records["P17"], notes))
    assert "P17::gain_eqe_room_temp" not in claims
    primary = claims["P17::detector_primary"]
    assert primary["claim_key"]["temperature_K"] == 200.0
    assert primary["reported_claim_metrics"]["eqe_pct"] == 1000.0


def test_p17_explicit_room_temperature_eqe_positive_control(literature_records):
    notes = (
        "The photocurrent gain EQE of 1000% was measured at room temperature under 1 V. "
        "D* was measured at 200 K under 1000 mV."
    )
    claims = _claims_by_id(_with_notes(literature_records["P17"], notes))
    primary = claims["P17::detector_primary"]
    assert primary["claim_key"]["temperature_K"] == 200.0
    assert claims["P17::gain_eqe_room_temp"]["claim_key"]["temperature_K"] == 300.0


@pytest.mark.parametrize(
    "notes, expected_bias",
    [
        (
            "The selected dark current is 3 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "The FPA D* is 3e10 Jones at 0 V. Single-pixel results are separate.",
            0.0,
        ),
        (
            "The selected dark current is 3 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "The FPA D* is 3e10 Jones.",
            None,
        ),
        (
            "The selected dark current is 3 microA/mm2. "
            "The FPA D* is 3e10 Jones at 500 mV.",
            0.5,
        ),
    ],
    ids=["dstar_zero_bias", "dstar_bias_unreported", "dark_bias_unparsed"],
)
def test_p18_observable_bias_matching_rejects_spliced_dark_current(
    literature_records, notes, expected_bias
):
    record = _with_notes(literature_records["P18"], notes)
    primary = _claims_by_id(record)["P18::detector_primary"]
    assert primary["claim_key"]["bias_V"] == expected_bias
    assert primary["j_dark_matched_bias"] is False
    evaluation = evaluate_pecunia_2025_and_blip(record)
    assert evaluation["d_star_thermal_shot_limit_jones"] is None


@pytest.mark.parametrize(
    "paraphrase",
    [
        "shot-noise-estimated D*",
        "shot-noise-derived D*",
        "shot-noise-inferred D*",
        "shot-noise-computed D*",
    ],
)
def test_p20_shot_noise_lexical_paraphrases_preserve_substudy(literature_records, paraphrase):
    base = literature_records["P20"]
    notes = base.reported_metrics["measurement_notes"]
    assert "shot-noise-calculated D*" in notes
    record = _with_notes(base, notes.replace("shot-noise-calculated D*", paraphrase))
    substudy = _claims_by_id(record)["P20::substudy_PbS_LDP"]
    assert substudy["claim_key"]["material"] == "PbS"
    assert substudy["claim_key"]["bias_V"] == pytest.approx(-0.1)
    metrics = substudy["reported_claim_metrics"]
    assert metrics["d_star_jones"] == 5.8e11
    assert metrics["j_dark_A_cm2"] == 6.0e-7
    assert substudy["claim_key"]["noise_method"] == "modeled_or_shot_noise_equation"


def _synthetic_blip(literature_records, notes):
    base = literature_records["P19"]
    quality = dict(base.reported_quality)
    quality.update(cutoff_um=2.5, fov_deg=180.0, temperature_K=300.0, bias_V=0.0)
    metrics = dict(base.reported_metrics)
    metrics.update(
        cutoff_um=2.5,
        eqe_pct=50.0,
        d_star_jones=1.0e17,
        modulation_freq_hz=100.0,
        measurement_notes=notes,
    )
    return replace(
        base,
        paper_id="SYNTH_BLIP",
        title="Synthetic PbS detector with matched conditions",
        reported_quality=quality,
        reported_metrics=metrics,
        omitted_quality_knobs=tuple(
            knob for knob in base.omitted_quality_knobs if knob != "noise_bandwidth_hz"
        ),
    )


@pytest.mark.parametrize(
    "notes",
    [
        "Single-pixel dark current is 3 microA/mm2 at 0.5 V; FPA EQE is 25% at 0.5 V. "
        "The FPA D* is 3e10 Jones at 0.5 V.",
        "A different detector had dark current 3 microA/mm2 at 0.5 V; FPA EQE is 25% at 0.5 V. "
        "The FPA D* is 3e10 Jones at 0.5 V.",
        "The single-pixel dark current is 3 microA/mm2 at 500 mV. "
        "FPA dark current was not measured at 500 mV. FPA EQE is 25% at 500 mV. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and the single-pixel dark current is 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is not 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and the single-pixel dark current is "
        "8 microA/mm2 at 500 mV for comparison with the FPA. FPA EQE is 25% at 500 mV. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV for the "
        "single-pixel detector rather than the FPA. FPA EQE is 25% at 500 mV. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and the single\u2011pixel dark current is "
        "8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV, for the "
        "single-pixel detector rather than the FPA. FPA EQE is 25% at 500 mV. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and the single\u00ADpixel dark current is "
        "8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV, with the latter "
        "value (8e-4 A/cm2) for the single-pixel detector rather than the FPA. FPA EQE is 25% at "
        "500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV, i.e. for the "
        "single-pixel detector rather than the FPA. FPA EQE is 25% at 500 mV. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "For the single-pixel detector rather than the FPA, dark current is 8 microA/mm2 at "
        "500 mV and EQE is 12% at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "For the other detector rather than the FPA, dark current is 8 microA/mm2 at 500 mV "
        "and EQE is 12% at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV; however, the "
        "latter value was measured for the single-pixel detector rather than the FPA. "
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "For the other detectors rather than the FPA, dark current is 8 microA/mm2 at 500 mV "
        "and EQE is 12% at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "For the other photodetector rather than the FPA, dark current is 8 microA/mm2 at 500 mV "
        "and EQE is 12% at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "For the unknown companion structure rather than the FPA, dark current is 8 microA/mm2 at "
        "500 mV and EQE is 12% at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. However, the "
        "latter value was measured for the single-pixel detector rather than the FPA. "
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV; however, the "
        "latter value was not measured for the FPA. "
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. Note that the 500 mV dark current was not measured for the FPA. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "The second value belongs to a discrete photodiode. "
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. Note that 8 microA/mm2 at 500 mV is for a single-pixel diode. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The other diode dark current is 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 500 mV dark current belongs to the other diode. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 8 microA/mm2 value belongs to the single-pixel detector. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 8 microA/mm2 value belongs to a quartz coupon. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 8 microA/mm2 value belongs to a quartz coupon. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The selected dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 8 microA/mm2 value belongs to the single-pixel detector. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 500 mV dark current belongs to the other diode. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 8 microA/mm2 value was obtained from a quartz coupon. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 8 microA/mm2 value was obtained from a quartz coupon. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The selected dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 8 microA/mm2 value refers to a quartz coupon. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 8 microA/mm2 value corresponds to a quartz coupon. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The quartz coupon dark current is 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 500 mV value was obtained from a quartz coupon. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 8 microA/mm2 value was obtained from a quartz coupon at 100 mV. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 500 mV result was obtained from a quartz coupon. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The selected dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 500 mV observation was obtained from a quartz coupon. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 8 microA/mm2 value was obtained from a quartz coupon at 100 mV, not from the FPA. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 8 microA/mm2 value was obtained from a quartz coupon at 100 mV, rather than from the FPA. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 500 mV result was obtained from a quartz coupon at a modulation frequency of 100 Hz. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 500-mV result was obtained from a quartz coupon. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 5e-1 V result was obtained from a quartz coupon. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The .8 mA/cm2 value was obtained from a quartz coupon. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 500 mV result was obtained from a quartz coupon at a modulation frequency of 100 Hz, not from the FPA. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. The 500-mV result was obtained from a quartz coupon at a modulation frequency of 100 Hz, rather than from the FPA. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV. "
        "The FPA dark current of 8 microA/mm2 at 500 mV is provisionally attributed to the FPA; ownership remains unresolved.",
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV. "
        "FPA dark current is 8 microA/mm2 at 500 mV. The source of this reading is unsettled.",
        "FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV. "
        "The text also reports that ownership of the dark current remains unresolved.",
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV. "
        "FPA dark current is recorded: 8 microA/mm2 at 500 mV. The 0,8 mA/cm2 dark current at 500 mV was measured on the witness coupon.",
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV. "
        "The selected dark current is 8 microA/mm2 at 500 mV. The FPA never generated that reading.",
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV. "
        "FPA dark current is reported: 8 microA/mm2 at 500 mV. At 0.5 V, it remains to be determined whether that reading belongs to the FPA.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. Noise/D*: noise was measured with a spectrum analyzer, "
        "but the 500 mV result was obtained from a quartz coupon at a modulation frequency of 100 Hz, "
        "not from the FPA, with calculated Johnson noise and shot noise; "
        "the FPA noise voltage includes detector, ROIC and wiring noise. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. Noise/D*: the 100 mV result is not from the FPA; "
        "it was reassigned to a quartz coupon. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 8 microA/mm2 at 500 mV and 77 K. "
        "FPA EQE is 25% at 500 mV at room temperature. FPA D* is 3e10 Jones at 500 mV at room temperature.",
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. Noise/D* : the 100 mV result was withdrawn by the FPA team. "
        "FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 8 microA/mm2 at 500 mV and 7.7e13 pK. "
        "FPA EQE is 25% at 500 mV at room temperature. FPA D* is 3e10 Jones at 500 mV at room temperature.",
        "The FPA dark current is 8 microA/mm2 at 500 mV and 77 k. "
        "FPA EQE is 25% at 500 mV at room temperature. FPA D* is 3e10 Jones at 500 mV at room temperature.",
    ],
    ids=[
        "single_pixel_dark_vs_fpa",
        "different_detector_dark_vs_fpa",
        "negated_fpa_dark_does_not_borrow_single_pixel",
        "coordinated_fpa_0v_and_single_pixel_500mv",
        "negated_fpa_value_at_500mv",
        "single_pixel_for_comparison_with_fpa",
        "single_pixel_rather_than_fpa",
        "single_pixel_nonbreaking_hyphen_u2011",
        "comma_detached_single_pixel_rather_than_fpa",
        "single_pixel_soft_hyphen_u00ad",
        "parenthesized_conversion_single_pixel_rather_than_fpa",
        "ie_abbrev_single_pixel_rather_than_fpa",
        "fronted_single_pixel_owner_two_observables",
        "fronted_other_detector_owner_two_observables",
        "semicolon_however_single_pixel_latter_value",
        "fronted_plural_other_detectors_rather_than_fpa",
        "fronted_other_photodetector_rather_than_fpa",
        "fronted_unrecognized_owner_excluding_fpa",
        "cross_sentence_however_latter_value_single_pixel",
        "semicolon_however_latter_value_not_measured_for_fpa",
        "non_adjacent_fpa_dark_retraction",
        "cross_sentence_second_value_discrete_photodiode",
        "non_adjacent_value_only_single_pixel_retraction",
        "other_diode_dark_current",
        "non_adjacent_belongs_to_other_diode",
        "non_adjacent_value_only_no_bias_single_pixel_retraction",
        "non_adjacent_value_only_unrecognized_owner_retraction",
        "unscoped_fallback_value_only_quartz_coupon_retraction",
        "selected_fallback_value_only_single_pixel_retraction",
        "unscoped_fallback_bias_only_other_diode_retraction",
        "unscoped_obtained_from_quartz_coupon",
        "fpa_obtained_from_quartz_coupon",
        "selected_refers_to_quartz_coupon",
        "fpa_corresponds_to_quartz_coupon",
        "single_sentence_quartz_coupon_unscoped_owner",
        "non_adjacent_bias_value_only_quartz_coupon_retraction",
        "different_bias_100mv_duplicate_value_quartz_coupon",
        "bias_only_500mv_result_quartz_coupon",
        "selected_bias_only_500mv_observation_quartz_coupon",
        "different_bias_100mv_not_from_fpa_exclusion_preserves_veto",
        "different_bias_100mv_rather_than_fpa_preserves_veto",
        "bias_only_500mv_with_modulation_frequency_qualifier",
        "hyphenated_500_mv_result_quartz_coupon",
        "scientific_5e_minus_1_v_result_quartz_coupon",
        "leading_dot_0p8_ma_cm2_quartz_coupon",
        "combined_modulation_and_not_from_fpa_exclusion",
        "combined_modulation_and_rather_than_fpa_hyphenated_500mv",
        "provisional_unresolved_fpa_ownership",
        "unsettled_source_non_dark_followup",
        "the_text_also_reports_prefix_evasion_blocked",
        "malformed_decimal_comma_witness_coupon",
        "fpa_never_generated_reverse_order_negation",
        "remains_to_be_determined_bias_only_followup",
        "noise_dstar_wrapper_with_embedded_coupon_exclusion",
        "excluded_100mv_noise_dstar_does_not_overwrite_500mv_fpa_claim_bias",
        "77k_dark_current_does_not_supply_room_temp_fpa_limit",
        "spaced_noise_dstar_withdrawn_100mv_does_not_overwrite_500mv_bias",
        "picokelvin_7p7e13_pk_dark_current_rejected_against_room_temp",
        "lowercase_77_k_unparsed_temp_qualifier_fails_closed",
    ],
)
def test_p18_cross_device_dark_current_does_not_leak_to_fpa(literature_records, notes):
    record = _with_notes(literature_records["P18"], notes)
    primary = _claims_by_id(record)["P18::detector_primary"]
    assert primary["claim_key"]["bias_V"] == pytest.approx(0.5)
    assert primary["j_dark_matched_bias"] is False
    assert primary["reported_claim_metrics"]["j_dark_A_cm2"] is None
    evaluation = evaluate_pecunia_2025_and_blip(record)
    assert evaluation["d_star_thermal_shot_limit_jones"] is None


def test_p18_explicit_fpa_dark_current_overrides_single_pixel_value(literature_records):
    notes = (
        "The single-pixel dark current is 3 microA/mm2 at 500 mV. "
        "The FPA dark current is 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV."
    )
    record = _with_notes(literature_records["P18"], notes)
    primary = _claims_by_id(record)["P18::detector_primary"]
    assert primary["j_dark_matched_bias"] is True
    assert primary["reported_claim_metrics"]["j_dark_A_cm2"] == pytest.approx(8.0e-4, rel=1e-12)
    evaluation = evaluate_pecunia_2025_and_blip(record)
    assert evaluation["d_star_thermal_shot_limit_jones"] is not None
    assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(3.1484622502614853e10, rel=1e-6)


@pytest.mark.parametrize(
    "notes",
    [
        "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
        "The FPA dark current is 8 microA/mm2 at 500 mV and 3 microA/mm2 at 0 V. "
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
    ],
    ids=["0v_then_500mv", "500mv_then_0v"],
)
def test_p18_multi_pair_fpa_dark_current_is_order_independent(literature_records, notes):
    record = _with_notes(literature_records["P18"], notes)
    primary = _claims_by_id(record)["P18::detector_primary"]
    assert primary["j_dark_matched_bias"] is True
    assert primary["reported_claim_metrics"]["j_dark_A_cm2"] == pytest.approx(8.0e-4, rel=1e-12)
    evaluation = evaluate_pecunia_2025_and_blip(record)
    assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(3.1484622502614853e10, rel=1e-6)


def test_p18_ambiguous_unpaired_fpa_dark_current_fails_closed(literature_records):
    notes = (
        "The FPA dark current was 3 microA/mm2 and 8 microA/mm2 across 0 V and 500 mV. "
        "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV."
    )
    record = _with_notes(literature_records["P18"], notes)
    primary = _claims_by_id(record)["P18::detector_primary"]
    assert primary["j_dark_matched_bias"] is False
    assert primary["reported_claim_metrics"]["j_dark_A_cm2"] is None
    evaluation = evaluate_pecunia_2025_and_blip(record)
    assert evaluation["d_star_thermal_shot_limit_jones"] is None


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes",
    [
        "Noise bandwidth is unknown and was not reported.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%.",
        "Noise bandwidth 1 Hz is an assumed sensitivity scenario only.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "Noise spectral density measured at 300 K without measuring noise bandwidth.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "0 Hz noise bandwidth at 100 Hz modulation frequency at 300 K under 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "Noise bandwidth 1 Hz was measured at 80 K; D* reported at 300 K under 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "Simulated noise spectrum using 1 Hz bandwidth solely for a different device at 300 K under 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "Measured noise bandwidth was 1 Hz at 77 K and 2 V, whereas D* was measured at 300 K and 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was -1 Hz at 300 K and 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was -1e-3 Hz at 300 K and 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was not 1 Hz at 300 K and 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 77 kelvin and 0 V, whereas D* was measured at 300 K and 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at -196 °C and 2 volts.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth wasn't 1 Hz at 300 K and 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at -196 degrees Celsius and 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and 2e0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and .5 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and 2kV.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 77mK and 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and \u00bd V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and a non-zero bias.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and 1e309 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K under reverse-bias conditions.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K under reverse\u2011bias conditions.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K under forward-bias conditions.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K under positive bias.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K under negative bias.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at cryogenic temperature and 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K, but only under reverse bias.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 0 V, but only at cryogenic temperature.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K, but not at 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K under\nreverse-bias conditions.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K under positive voltages.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K. However, it was only under reverse bias.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K. This bandwidth does not apply at 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K. This bandwidth corresponds to a bias of 2 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K. This bandwidth holds only under reverse bias.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K. However, it was measured only at cryogenic temperatures.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K and 0 V. Primary EQE 50%. "
        "That bandwidth does not apply at 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K and 0 V. Primary EQE 50%. "
        "That bandwidth corresponds to a bias of 2 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K. The 1 Hz value does not apply at 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and 0 V. It fails to hold at 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K. This bandwidth is inapplicable at 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K. This bandwidth excludes 0 V operation.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K. Primary EQE 50%. "
        "This measured noise bandwidth applies only at 2 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K. Primary EQE 50%. "
        "This measured noise bandwidth was used only under reverse bias.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K. Primary EQE 50%. "
        "This measured noise bandwidth applies only at cryogenic temperatures.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and 0 V. "
        "The measured noise bandwidth applies only at 2 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K. Primary EQE 50%. "
        "This measured noise bandwidth applies only at \u00bd V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K. Primary EQE 50%. "
        "This measured noise bandwidth applies only above 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K. Primary EQE 50%. "
        "This bandwidth applies only above 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K. Primary EQE 50%. "
        "This measured noise bandwidth applies only below 300 K.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K. Primary EQE 50%. "
        "This bandwidth applies only below 300 K.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and 0 V. "
        "The measured noise bandwidth applies only above 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and bias > 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at T < 300 K and 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at temperatures under 300.0 K.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K. Primary EQE 50%. "
        "This measured noise bandwidth applies at temperatures under 300.0 K.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz for biases of 1 mV to 5 mV.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz for biases of 1 mV \u2013 5 mV.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz for temperatures of 290 K to 295 K.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at \u226a 300 K.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at \u226b 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K (\u4ec5\u6a21\u62df).",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 0.9999 nV and 1.0001 nV.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at \u226a 300 K.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at zero bias and 0.5 pV.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 0.5 pV and zero bias.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 0.5 pV and short circuit.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at zero bias. Primary EQE 50%. "
        "The noise bandwidth was measured at 0.5 pV.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K. Primary EQE 50%. "
        "The noise bandwidth was measured at 299 K.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at Room temperature and 299 K.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 299 K and Room temperature.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and 0 V. The response speed of that acquisition was measured at 77 K and +5 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth is 1 Hz at 300 K under 0 V. The paper reports that value as pending confirmation.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "Measured noise bandwidth is 1 Hz. The cited noise figure is ~1 Hz, and the interval includes zero.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at Room Temperature under Zero Bias.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth is used with the detector bandwidth of 1 kHz at 300 K under 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "Measured noise bandwidth was 1\u202e Hz at 300 K under 0 V.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
        "The measured noise bandwidth was 1 Hz at 300 K and 0 V. Primary EQE 50%. "
        "The noise bandwidth was measured at a temperature of 77 degrees.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and 0 V for FOV 30 degrees.",
        "Primary EQE 50%. The measured noise bandwidth was 1 Hz at 299 K.",
        "Primary EQE 50%. The measured noise bandwidth was 1 Hz at 0.5 pV.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and 1e-400 V.",
        "Primary EQE 50%. The measured noise bandwidth was 1 Hz at 300.0000000000000000000000000000000000000000000000000000000000001 K.",
        "The measured noise bandwidth was 1 Hz for FOV 179.999999999999999999999999999999999999999999999999999999999999 degrees.",
        "Primary EQE 50.0000000000000000000000000000000000000000000000000000000000001%. The measured noise bandwidth was 1 Hz.",
        "Measured cutoff 2.50000000000000000000000000000000000000000000000000000000000001 um. The measured noise bandwidth was 1 Hz.",
    ],
    ids=[
        "explicitly_unknown",
        "absent",
        "assumed_only",
        "without_measuring_clause",
        "zero_hz_with_modulation_hz",
        "mismatched_temp_bandwidth",
        "simulated_different_device",
        "whereas_contrast_mismatched_operating_point",
        "negative_signed_hz",
        "negative_scientific_hz",
        "explicit_value_negation",
        "mismatched_kelvin_word",
        "mismatched_celsius_and_volts_word",
        "contracted_negation_wasnt",
        "spelled_out_degrees_celsius",
        "sci_notation_voltage_mismatch",
        "leading_dot_voltage_mismatch",
        "compact_2kv_voltage_mismatch",
        "compact_77mk_temp_mismatch",
        "unicode_vulgar_fraction_half_volt",
        "qualitative_nonzero_bias_vs_zero_bias",
        "nonfinite_overflow_1e309_volt",
        "hyphenated_reverse_bias",
        "nonbreaking_hyphen_reverse_bias",
        "hyphenated_forward_bias",
        "positive_bias_phrase",
        "negative_bias_phrase",
        "unresolved_cryogenic_temperature",
        "but_only_under_reverse_bias",
        "but_only_at_cryogenic_temp",
        "but_not_at_0v",
        "newline_split_reverse_bias",
        "plural_positive_voltages",
        "cross_sentence_however_reverse_bias",
        "cross_sentence_this_bandwidth_does_not_apply_at_0v",
        "cross_sentence_this_bandwidth_corresponds_to_2v",
        "cross_sentence_this_bandwidth_holds_only_reverse_bias",
        "cross_sentence_however_cryogenic_contradicting_300k",
        "non_adjacent_that_bandwidth_does_not_apply_at_0v",
        "non_adjacent_that_bandwidth_corresponds_to_2v",
        "cross_sentence_1hz_value_does_not_apply_at_0v",
        "cross_sentence_it_fails_to_hold_at_0v",
        "cross_sentence_bandwidth_inapplicable_at_0v",
        "cross_sentence_bandwidth_excludes_0v",
        "non_adjacent_affirmative_measured_noise_bw_2v",
        "non_adjacent_affirmative_measured_noise_bw_reverse_bias",
        "non_adjacent_affirmative_measured_noise_bw_cryogenic",
        "adjacent_the_measured_noise_bw_applies_only_2v",
        "non_adjacent_affirmative_measured_noise_bw_half_volt",
        "strict_bound_only_above_0v_measured_noise_bw",
        "strict_bound_only_above_0v_bandwidth",
        "strict_bound_only_below_300k_measured_noise_bw",
        "strict_bound_only_below_300k_bandwidth",
        "adjacent_strict_bound_only_above_0v",
        "symbolic_gt_0v_strict_bound",
        "symbolic_lt_300k_strict_bound",
        "decimal_strict_bound_temperatures_under_300_0k",
        "non_adjacent_decimal_strict_bound_temperatures_under_300_0k",
        "bias_range_1mv_to_5mv",
        "bias_range_1mv_endash_5mv",
        "temp_range_290k_to_295k",
        "unicode_much_less_than_300k",
        "unicode_much_greater_than_0v",
        "non_ascii_cjk_simulation_qualifier",
        "order_independent_near_tolerance_cluster_nv",
        "non_adjacent_unicode_much_less_than_300k",
        "qualitative_zero_bias_and_0p5_pv",
        "0p5_pv_and_qualitative_zero_bias",
        "0p5_pv_and_short_circuit",
        "non_adjacent_zero_bias_and_0p5_pv",
        "non_adjacent_300k_and_299k",
        "capitalized_room_temperature_and_299k",
        "299k_and_capitalized_room_temperature",
        "speed_sentence_hiding_77k_5v_mismatch",
        "detached_pending_confirmation_caveat",
        "detached_approx_tilde_interval_includes_zero",
        "qualitative_room_temp_zero_bias_shorthand_rejected",
        "indirect_used_with_detector_bandwidth_rejected",
        "bidi_rtl_override_cf_obfuscation_rejected",
        "unresolved_temperature_77_degrees_not_stripped_as_fov",
        "conflicting_fov_30_degrees_vs_structured_180",
        "exact_decimal_299k_vs_structured_300k",
        "exact_decimal_0p5_pv_vs_structured_0v",
        "exact_decimal_1e_minus_400_v_no_float_underflow",
        "exact_fraction_61digit_temp_no_rounding",
        "exact_fraction_61digit_fov_no_rounding",
        "exact_fraction_61digit_eqe_no_rounding",
        "exact_fraction_61digit_cutoff_no_rounding",
    ],
)
def test_blip_escalation_blocked_without_explicit_measured_bandwidth(
    literature_records, notes, round_trip
):
    record = _synthetic_blip(literature_records, notes)
    if round_trip:
        record = replace(record, omitted_quality_knobs=())
        record = LiteraturePaperRecord.from_dict(record.to_dict())
        assert record.to_dict()["omitted_quality_knobs"] == []
    evaluation = evaluate_pecunia_2025_and_blip(record)
    assert evaluation["detector_classification"] != "DEMONSTRATED_PHYSICAL_BLIP_CONFLICT"
    assert "DEMONSTRATED_PHYSICAL_BLIP_CONFLICT" not in evaluation["risk_flags"]
    assert "noise_bandwidth_hz" in evaluation["missing_metadata_knobs"]
    assert "CONDITIONAL_BLIP_SENSITIVITY_CAVEAT" in evaluation["risk_flags"]
    assert "MISSING_EXPLICIT_NOISE_BANDWIDTH" in evaluation["risk_flags"]
    assert evaluation["detector_classification"] == "MEASURED_NOISE_WITH_METADATA_GAPS"


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes,expected_escalate",
    [
        ("Primary EQE 50%. The measured noise bandwidth was 1 Hz at -0.5 V.", False),
        ("Primary EQE 50%. The measured noise bandwidth was 1 Hz at 0.50000000000000000000000000000000000000000000000000000000000001 V.", False),
        ("Primary EQE 50%. The measured noise bandwidth was 1 Hz at 500 mV.", True),
    ],
    ids=["opposite_polarity_minus_0p5v_blocked", "exact_fraction_61digit_voltage_blocked", "matched_signed_500mv_escalates"],
)
def test_blip_escalation_signed_bias_and_61digit_exact_fraction(
    literature_records, notes, expected_escalate, round_trip
):
    record = _synthetic_blip(literature_records, notes)
    q = dict(record.reported_quality)
    q["bias_V"] = 0.5
    record = replace(record, reported_quality=q, omitted_quality_knobs=())
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_escalate:
        assert evaluation["missing_metadata_knobs"] == []
        assert evaluation["detector_classification"] == "DEMONSTRATED_PHYSICAL_BLIP_CONFLICT"
    else:
        assert evaluation["detector_classification"] == "MEASURED_NOISE_WITH_METADATA_GAPS"
        assert "noise_bandwidth_hz" in evaluation["missing_metadata_knobs"]


@pytest.mark.parametrize(
    "notes",
    [
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "Explicit measured noise bandwidth 1 Hz.",
        "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. Primary EQE 50%. "
        "The measured noise bandwidth was 1 Hz at 300 K and 0e-3 V.",
    ],
    ids=["explicit_1hz", "matched_sci_zero_voltage_0e_minus_3_v"],
)
def test_blip_escalation_positive_control_with_explicit_measured_bandwidth(literature_records, notes):
    evaluation = evaluate_pecunia_2025_and_blip(_synthetic_blip(literature_records, notes))
    assert evaluation["missing_metadata_knobs"] == []
    assert evaluation["detector_classification"] == "DEMONSTRATED_PHYSICAL_BLIP_CONFLICT"


def test_factor_hermitian_dense_ldl_does_not_mutate_caller_rhs():
    matrix = np.array(
        [
            [4.0 + 0.0j, 1.0 - 0.5j, 0.2 + 0.1j],
            [1.0 + 0.5j, 3.0 + 0.0j, -0.3 + 0.4j],
            [0.2 - 0.1j, -0.3 - 0.4j, 5.0 + 0.0j],
        ],
        dtype=np.complex128,
    )
    _n_neg, _rcond, solve_fn = factor_hermitian_dense_ldl(matrix)
    rhs_1d = np.array([1.0 + 2.0j, -0.5 + 0.25j, 3.0 - 1.0j], dtype=np.complex128)
    rhs_1d_orig = rhs_1d.copy()
    sol_1d = solve_fn(rhs_1d)
    assert np.array_equal(rhs_1d, rhs_1d_orig)
    assert np.linalg.norm(matrix @ sol_1d - rhs_1d_orig) < 1e-13

    rhs_2d_f = np.asfortranarray(np.column_stack([rhs_1d_orig, rhs_1d_orig * 2.0]))
    rhs_2d_f_orig = rhs_2d_f.copy()
    sol_2d_f = solve_fn(rhs_2d_f)
    assert np.array_equal(rhs_2d_f, rhs_2d_f_orig)
    assert np.linalg.norm(matrix @ sol_2d_f - rhs_2d_f_orig) < 1e-13


def test_thick_restart_lanczos_exhausted_restarts_preserves_consistent_ritz_pairs():
    diag = np.linspace(0.1, 1.0, 1024)
    rng = np.random.default_rng(7)
    v0 = rng.standard_normal(1024) + 1j * rng.standard_normal(1024)
    vals, vecs = _thick_restart_lanczos_lm(
        lambda v: diag * v,
        1024,
        4,
        v0,
        tol=1e-14,
        max_restarts=1,
    )
    assert vals.shape == (4,)
    assert vecs.shape == (1024, 4)
    assert np.linalg.norm(vecs.conj().T @ vecs - np.eye(4)) < 1e-10
    for idx in range(4):
        rayleigh = float(np.real(np.vdot(vecs[:, idx], diag * vecs[:, idx])))
        assert abs(rayleigh - float(vals[idx])) < 1e-10


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_matched, expected_j_dark",
    [
        (
            "The FPA dark current is 3 microA/mm2 at 0 V and 8 microA/mm2 at 500 mV. "
            "FPA EQE is 25% at 500 mV. FPA Noise/D* : 100 mV. FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            False,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "FPA D* is 1e10 Jones at 500 mV. FPA D* is 3e10 Jones at 100 mV.",
            0.1,
            False,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "FPA D* is 3e10 Jones at 100 mV. FPA D* is 1e10 Jones at 500 mV.",
            0.1,
            False,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "FPA D* is 1e10 Jones at 100 mV. FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            8.0e-4,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "FPA D* is 3e10 Jones at 500 mV. FPA D* is 1e10 Jones at 100 mV.",
            0.5,
            True,
            8.0e-4,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "FPA D* is 3e10 Jones above 500 mV.",
            None,
            False,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "FPA D* is above 3e10 Jones at 500 mV.",
            None,
            False,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "FPA D* is 3e10 Jones at 100 - 500 mV.",
            None,
            False,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "FPA D* is 3e10 Jones at 500 mV. FPA D* is 3e10 Jones at 100 mV.",
            None,
            False,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV and 299 K. "
            "FPA EQE is 25% at 500 mV at room temperature. FPA D* is 3e10 Jones at 500 mV at room temperature.",
            0.5,
            False,
            None,
        ),
    ],
    ids=[
        "prefixed_fpa_noise_dstar_heading_ignored",
        "dstar_value_join_order_1e10_500mv_then_3e10_100mv",
        "dstar_value_join_order_3e10_100mv_then_1e10_500mv",
        "dstar_value_join_order_1e10_100mv_then_3e10_500mv",
        "dstar_value_join_order_3e10_500mv_then_1e10_100mv",
        "strict_bound_above_500mv_not_point_bias",
        "strict_bound_above_3e10_jones_not_point_value",
        "range_100_to_500mv_not_point_bias",
        "conflicting_biases_for_same_selected_dstar_abstains",
        "exact_rational_299K_dark_vs_300K_room_temp_withholds",
    ],
)
def test_p18_order_independent_dstar_value_join_and_point_bias_bounds(
    literature_records, notes, expected_bias, expected_matched, expected_j_dark, round_trip
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["j_dark_matched_bias"] is expected_matched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_j_dark is None:
        assert primary["reported_claim_metrics"]["j_dark_A_cm2"] is None
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert primary["reported_claim_metrics"]["j_dark_A_cm2"] == pytest.approx(expected_j_dark, rel=1e-12)
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(3.1484622502614853e10, rel=1e-6)


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_escalate",
    [
        ("Primary EQE 50%. The measured noise bandwidth was 1 Hz at ١ V.", False),
        ("Primary EQE 50%. The measured noise bandwidth was 1 Hz at ٠ V.", True),
        ("Primary EQE 50%. The measured noise bandwidth was 1 Hz at ०.५ V.", False),
        ("Primary EQE 50%. The measured noise bandwidth was 1 Hz at ١e-999999999 V.", False),
        ("Primary EQE 50%. The measured noise bandwidth was 1 Hz at ٠e-999999999 V.", True),
        ("Primary EQE 50%. The measured noise bandwidth was ١ Hz at ٠ V.", True),
        ("Primary EQE 50%. The measured noise bandwidth was ٠ Hz at ٠ V.", False),
    ],
    ids=[
        "arabic_indic_1V_blocked_at_zero_bias",
        "arabic_indic_0V_script_equivalent_to_0V",
        "devanagari_0p5V_blocked_at_zero_bias",
        "arabic_indic_1e_minus_999999999V_blocked",
        "arabic_indic_0e_minus_999999999V_script_equivalent",
        "arabic_indic_1Hz_0V_script_equivalent",
        "arabic_indic_0Hz_blocked",
    ],
)
def test_blip_escalation_unicode_decimal_script_equivalence_and_nonzero_blocking(
    literature_records, notes, expected_escalate, round_trip
):
    record = _synthetic_blip(literature_records, notes)
    record = replace(record, omitted_quality_knobs=())
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_escalate:
        assert evaluation["missing_metadata_knobs"] == []
        assert evaluation["detector_classification"] == "DEMONSTRATED_PHYSICAL_BLIP_CONFLICT"
    else:
        assert evaluation["detector_classification"] == "MEASURED_NOISE_WITH_METADATA_GAPS"
        assert "noise_bandwidth_hz" in evaluation["missing_metadata_knobs"]


def test_blip_escalation_unicode_digit_sweep_six_scripts_at_zero_bias(literature_records):
    scripts = {
        "ascii": "0123456789",
        "fullwidth": "０１２３４５６７８９",
        "arabic_indic": "٠١٢٣٤٥٦٧٨٩",
        "ext_arabic_indic": "۰۱۲۳۴۵۶۷۸۹",
        "devanagari": "०१२३४५६७८९",
        "bengali": "০১২৩৪५৬७৮९",
    }
    for script_name, digits in scripts.items():
        for digit_val, ch in enumerate(digits):
            notes = f"Primary EQE 50%. The measured noise bandwidth was 1 Hz at {ch} V."
            record = replace(_synthetic_blip(literature_records, notes), omitted_quality_knobs=())
            ev = evaluate_pecunia_2025_and_blip(record)
            if digit_val == 0:
                assert ev["detector_classification"] == "DEMONSTRATED_PHYSICAL_BLIP_CONFLICT", (script_name, digit_val)
                assert ev["missing_metadata_knobs"] == []
            else:
                assert ev["detector_classification"] == "MEASURED_NOISE_WITH_METADATA_GAPS", (script_name, digit_val)
                assert "noise_bandwidth_hz" in ev["missing_metadata_knobs"]


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes",
    [
        "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones above a bias of 500 mV.",
        "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones above (500 mV).",
        "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is above (3e10 Jones) at 500 mV.",
        "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV. FPA D* is 3e10 Jones at 0.500000001 V.",
        "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 0.500000001 V. FPA D* is 3e10 Jones at 500 mV.",
    ],
    ids=[
        "strict_bound_above_a_bias_of_500mv",
        "strict_bound_above_paren_500mv",
        "strict_bound_above_paren_3e10_jones",
        "near_neighbor_500mv_then_0p500000001v",
        "near_neighbor_0p500000001v_then_500mv",
    ],
)
def test_p18_rc23_strict_qualifier_scope_and_exact_near_neighbor_conflict(
    literature_records, notes, round_trip
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    assert primary["claim_key"]["bias_V"] is None
    assert primary["j_dark_matched_bias"] is False
    assert primary["reported_claim_metrics"]["j_dark_A_cm2"] is None
    evaluation = evaluate_pecunia_2025_and_blip(record)
    assert evaluation["d_star_thermal_shot_limit_jones"] is None


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
def test_p18_rc23_all_six_permutations_near_equal_dstar_and_eqe_biases(literature_records, round_trip):
    import itertools

    for perm in itertools.permutations(["0.500000002 V", "0.500000003 V", "0.500000004 V"]):
        notes_d = (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            f"FPA D* is 3e10 Jones at {perm[0]}. FPA D* is 3e10 Jones at {perm[1]}. FPA D* is 3e10 Jones at {perm[2]}."
        )
        rec_d = _with_notes(literature_records["P18"], notes_d)
        if round_trip:
            rec_d = LiteraturePaperRecord.from_dict(rec_d.to_dict())
        prim_d = _claims_by_id(rec_d)["P18::detector_primary"]
        assert prim_d["claim_key"]["bias_V"] is None, perm
        assert prim_d["j_dark_matched_bias"] is False, perm
        assert evaluate_pecunia_2025_and_blip(rec_d)["d_star_thermal_shot_limit_jones"] is None, perm

        notes_e = (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            f"FPA EQE is 25% at {perm[0]}. FPA EQE is 25% at {perm[1]}. FPA EQE is 25% at {perm[2]}. "
            "FPA D* is 3e10 Jones at 500 mV."
        )
        rec_e = _with_notes(literature_records["P18"], notes_e)
        if round_trip:
            rec_e = LiteraturePaperRecord.from_dict(rec_e.to_dict())
        prim_e = _claims_by_id(rec_e)["P18::detector_primary"]
        assert prim_e["eqe_bias_mismatched"] is True, perm
        assert evaluate_pecunia_2025_and_blip(rec_e)["d_star_thermal_shot_limit_jones"] is None, perm


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_eqe_mismatched, expected_limit",
    [
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 100 mV. "
            "FPA EQE is 10% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 10% at 500 mV. "
            "FPA EQE is 25% at 100 mV. FPA D* is 3e10 Jones at 500 mV.",
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "FPA EQE is 10% at 100 mV. FPA D* is 3e10 Jones at 500 mV.",
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 10% at 100 mV. "
            "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% above a bias of 500 mV. "
            "FPA D* is 3e10 Jones at 500 mV.",
            True,
            None,
        ),
    ],
    ids=[
        "eqe_25_at_100mv_then_10_at_500mv_withholds",
        "eqe_10_at_500mv_then_25_at_100mv_withholds",
        "eqe_25_at_500mv_then_10_at_100mv_passes",
        "eqe_10_at_100mv_then_25_at_500mv_passes",
        "eqe_strict_bound_above_a_bias_of_500mv_withholds",
    ],
)
def test_p18_rc23_value_bound_order_independent_eqe_join(
    literature_records, notes, expected_eqe_mismatched, expected_limit, round_trip
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)




@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 100 mV, FPA D* is 3e10 Jones and FPA EQE is 10%. "
            "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV. "
            "At 100 mV, FPA D* is 3e10 Jones and FPA EQE is 10%.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 100 mV, FPA EQE is 25% and FPA D* is 1e10 Jones. "
            "FPA EQE is 10% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 10% at 500 mV. FPA D* is 3e10 Jones at 500 mV. "
            "At 100 mV, FPA EQE is 25% and FPA D* is 1e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 10%. Single-pixel EQE is 25% at 100 mV. "
            "FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "Single-pixel EQE is 25% at 100 mV. FPA EQE is 10%. "
            "FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "Single-pixel EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 25%. FPA EQE is 10% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "Above 500 mV, FPA D* is 3e10 Jones and FPA EQE is 25%.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 100 mV, FPA D* is 3e10 Jones at 500 mV and FPA EQE is 25%.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA EQE is 25% and FPA D* is 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "leading_100mv_dstar_conflict_order1",
        "leading_100mv_dstar_conflict_order2",
        "leading_100mv_eqe_mismatch_order1",
        "leading_100mv_eqe_mismatch_order2",
        "unbiased_conflicting_fpa_eqe_10pct_order1",
        "unbiased_conflicting_fpa_eqe_10pct_order2",
        "single_pixel_eqe_25pct_only_no_fpa_eqe",
        "unbiased_fpa_eqe_25pct_contradicted_by_10pct_at_500mv",
        "leading_strict_bound_above_500mv_abstains",
        "leading_100mv_conflicts_with_inline_500mv",
        "leading_500mv_shared_dstar_and_eqe_positive_control",
    ],
)
def test_p18_rc24_shared_leading_voltage_and_unbiased_eqe_device_constraints(
    literature_records, notes, expected_bias, expected_eqe_mismatched, expected_limit, round_trip
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)




@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 100 mV FPA D* is 1e10 Jones and FPA EQE is 25%. "
            "FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA D* is 3e10 Jones at 500 mV. "
            "At 100 mV FPA D* is 1e10 Jones and FPA EQE is 25%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 100 mV FPA EQE is 10% and FPA D* is 3e10 Jones. "
            "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones at 500 mV. "
            "At 100 mV FPA EQE is 10% and FPA D* is 3e10 Jones.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 10%. FPA EQE is 25%. FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 25%. FPA EQE is 10%. FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 10%. Single-pixel EQE is 25% at 100 mV. FPA EQE is 25%. "
            "FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 25%. FPA EQE is 10%. Single-pixel EQE is 25% at 100 mV. "
            "FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 25% at 500 mV. FPA D* is 1e10 Jones and 3e10 Jones at 500 mV.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 25% at 500 mV. FPA D* is 3e10 Jones and 1e10 Jones at 500 mV.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "Above 500 mV FPA D* is 3e10 Jones and FPA EQE is 25%.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV FPA EQE is 25% and FPA D* is 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "no_comma_leading_100mv_dstar_then_eqe_order1",
        "no_comma_leading_100mv_dstar_then_eqe_order2",
        "no_comma_leading_100mv_eqe_then_dstar_order1",
        "no_comma_leading_100mv_eqe_then_dstar_order2",
        "unbiased_conflicting_fpa_eqe_10_then_25",
        "unbiased_conflicting_fpa_eqe_25_then_10",
        "unbiased_conflicting_fpa_eqe_10_sp25_fpa25",
        "unbiased_conflicting_fpa_eqe_25_fpa10_sp25",
        "partial_bias_coordinated_dstar_1e10_and_3e10_at_500mv",
        "partial_bias_coordinated_dstar_3e10_and_1e10_at_500mv",
        "no_comma_leading_above_500mv_abstains",
        "no_comma_leading_500mv_positive_control",
    ],
)
def test_p18_rc25_punctuation_independent_leading_scope_and_unbiased_eqe_conflict(
    literature_records, notes, expected_bias, expected_eqe_mismatched, expected_limit, round_trip
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)



@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, EQE is 25% and FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "For the single-pixel detector at 500 mV, EQE is 25% and FPA D* is 3e10 Jones at 500 mV. "
            "The FPA dark current is 8 microA/mm2 at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV EQE is 25% and FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, for the single-pixel detector, EQE is 25% and FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, D* is 3e10 Jones and FPA EQE is 25% at 500 mV.",
            None,
            True,
            None,
        ),
        (
            "For the single-pixel detector at 500 mV, D* is 3e10 Jones and FPA EQE is 25% at 500 mV. "
            "The FPA dark current is 8 microA/mm2 at 500 mV.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV D* is 3e10 Jones and FPA EQE is 25% at 500 mV.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, EQE is 25% and FPA D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "Not for the FPA at 500 mV, EQE is 25% and D* is 3e10 Jones.",
            None,
            False,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, EQE is 25% and FPA D* is 3e10 Jones at 500 mV.",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV D* is 3e10 Jones and FPA EQE is 25% at 500 mV.",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, EQE is 25% and D* is 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "sp_before_voltage_comma_eqe_fpa_dstar_order1",
        "sp_before_voltage_comma_eqe_fpa_dstar_order2",
        "sp_before_voltage_nocomma_eqe_fpa_dstar",
        "two_comma_voltage_then_sp_eqe_fpa_dstar",
        "sp_before_voltage_comma_dstar_fpa_eqe_order1",
        "sp_before_voltage_comma_dstar_fpa_eqe_order2",
        "sp_before_voltage_nocomma_dstar_fpa_eqe",
        "unowned_eqe_before_fpa_dstar_abstains",
        "excluded_not_for_fpa_leading_abstains",
        "all_fpa_before_voltage_comma_positive_control",
        "all_fpa_before_voltage_nocomma_dstar_first_positive_control",
        "all_fpa_leading_shared_both_observables_positive_control",
    ],
)
def test_p18_rc26_leading_device_and_exclusion_scope_preservation(
    literature_records, notes, expected_bias, expected_eqe_mismatched, expected_limit, round_trip
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        # RC26 Astra counterexamples: detached 'and, for the FPA,' / 'and for the FPA,' / comma-only / parens / em-dash
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, EQE is 25% and, for the FPA, D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, D* is 3e10 Jones and, for the FPA, EQE is 25%.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, EQE is 25% and for the FPA, D* is 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, D* is 3e10 Jones and for the FPA, EQE is 25% at 500 mV.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, EQE is 25% and, for the FPA, D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, D* is 3e10 Jones and, for the FPA, EQE is 25%.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the other device at 500 mV, EQE is 25% and, for the FPA, D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the other device at 500 mV, D* is 3e10 Jones and, for the FPA, EQE is 25%.",
            None,
            True,
            None,
        ),
        # Order-invariance of unscoped sibling when FPA precedes bare observable
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* is 3e10 Jones and EQE is 25%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA EQE is 25% and D* is 3e10 Jones.",
            None,
            True,
            None,
        ),
        # Parenthetical, em-dash, comma-only, and unseparated mashup boundaries
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, D* is 3e10 Jones (for the FPA, EQE is 25%). FPA EQE is 25% at 500 mV.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, EQE is 25% — for the FPA, D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, D* is 3e10 Jones for the FPA EQE is 25%. FPA EQE is 25% at 500 mV.",
            None,
            True,
            None,
        ),
        # Reverse switch (FPA lead -> detached single-pixel second observable) and detached conflicting voltage
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, EQE is 25% and, for the single-pixel detector, D* is 3e10 Jones.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA, EQE is 25% at 500 mV and, at 100 mV, D* is 3e10 Jones.",
            0.1,
            True,
            None,
        ),
        # Contradictory first observable ('For the single-pixel detector..., EQE is 25%, for the FPA, and D*...')
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, EQE is 25%, for the FPA, and D* is 3e10 Jones.",
            None,
            True,
            None,
        ),
        # All-FPA detached positive controls (both observable orders + detached matching voltage)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, EQE is 25% and, for the FPA, D* is 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, D* is 3e10 Jones and, for the FPA, EQE is 25%.",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, for the FPA, EQE is 25% and, for the FPA, D* is 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 25% at 500 mV and, at 500 mV, FPA D* is 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "sp_lead_and_comma_fpa_eqe_first",
        "sp_lead_and_comma_fpa_dstar_first",
        "sp_lead_and_fpa_comma_eqe_first_rep500",
        "sp_lead_and_fpa_comma_dstar_first_rep500",
        "unscoped_lead_and_comma_fpa_eqe_first",
        "unscoped_lead_and_comma_fpa_dstar_first",
        "other_lead_and_comma_fpa_eqe_first",
        "other_lead_and_comma_fpa_dstar_first",
        "order_invariant_fpa_dstar_then_bare_eqe",
        "order_invariant_fpa_eqe_then_bare_dstar",
        "parenthetical_fpa_subclause_no_backward_leak",
        "emdash_fpa_subclause_no_backward_leak",
        "unseparated_mashup_fails_closed",
        "fpa_lead_detached_single_pixel_dstar_abstains",
        "fpa_lead_detached_100mv_dstar_mismatches",
        "contradictory_first_obs_sp_and_trailing_fpa_abstains",
        "all_fpa_detached_eqe_first_positive",
        "all_fpa_detached_dstar_first_positive",
        "all_fpa_two_detached_prefixes_positive",
        "all_fpa_detached_matching_voltage_positive",
    ],
)
def test_p18_rc27_conjunct_scoped_detached_qualifier_attribution(
    literature_records, notes, expected_bias, expected_eqe_mismatched, expected_limit, round_trip
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        # RC27 Astra counterexamples: abbreviated parenthetical FPA measurement + outer predicate
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, D* is 1e10 Jones (for the FPA, D* 3e10 Jones) and EQE is 25%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, D* is 1e10 Jones (for the FPA, D* is 3e10 Jones) and EQE is 25%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, EQE is 25% and D* is 1e10 Jones (for the FPA, D* 3e10 Jones).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, EQE is 10% (for the FPA, EQE 25%) and D* is 3e10 Jones.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, D* is 1e10 Jones (for the FPA, D* 3e10 Jones) and EQE is 25%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, EQE is 10% (for the FPA, EQE 25%) and D* is 3e10 Jones.",
            None,
            True,
            None,
        ),
        # RC27 Astra reported-verb & abbreviated measurement order-invariance
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, the FPA reported D* of 3e10 Jones and EQE is 25%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, EQE is 25% and the FPA reported D* of 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA D* 3e10 Jones and FPA EQE is 25% at 500 mV.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE is 25% at 500 mV and FPA D* 3e10 Jones.",
            None,
            True,
            None,
        ),
        # Multi-observable parenthetical-local lead scope & voltage isolation (outer FPA cannot leak into inner SP!)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, D* is 3e10 Jones (for the single-pixel detector, D* is 1e10 Jones and EQE is 25%).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, D* is 3e10 Jones (single-pixel D* is 1e10 Jones and EQE is 25%).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, EQE is 25% (at 100 mV, EQE is 10% and D* is 3e10 Jones).",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, D* is 3e10 Jones (for the single-pixel detector, D* is 1e10 Jones (EQE is 25%)).",
            0.5,
            True,
            None,
        ),
        # Positive controls: abbreviated all-FPA lead and explicit all-FPA parenthetical
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, D* 3e10 Jones and EQE 25%.",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, D* is 1e10 Jones (for the FPA, D* is 3e10 Jones and EQE is 25%).",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "sp_abbr_paren_fpa_dstar_outer_eqe",
        "sp_copula_paren_fpa_dstar_outer_eqe",
        "sp_reordered_outer_eqe_then_abbr_paren_fpa_dstar",
        "sp_abbr_paren_fpa_eqe_outer_dstar",
        "unscoped_abbr_paren_fpa_dstar_outer_eqe",
        "unscoped_abbr_paren_fpa_eqe_outer_dstar",
        "reported_verb_fpa_dstar_then_bare_eqe",
        "reported_verb_bare_eqe_then_fpa_dstar",
        "abbr_fpa_dstar_no_voltage_steal_order1",
        "abbr_fpa_dstar_no_voltage_steal_order2",
        "outer_fpa_inner_sp_lead_multi_obs_paren_isolated",
        "outer_fpa_inner_sp_attached_multi_obs_paren_isolated",
        "outer_fpa_inner_100mv_multi_obs_paren_isolated",
        "nested_paren_inherits_enclosing_sp_not_outer_fpa",
        "all_fpa_abbreviated_positive_control",
        "all_fpa_explicit_multi_obs_paren_positive_control",
    ],
)
def test_p18_rc28_parenthetical_scope_isolation_and_strict_bare_np(
    literature_records, notes, expected_bias, expected_eqe_mismatched, expected_limit, round_trip
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        # RC28 Astra clause-level leading-child parenthetical family + paired controls (both observable orders)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (for the FPA at 500 mV, D* is 3e10 Jones), EQE is 25%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (for the FPA, D* is 3e10 Jones), EQE is 25%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, EQE is 25% (for the FPA at 500 mV, D* is 3e10 Jones).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (for the FPA at 500 mV, D* 3e10 Jones), EQE is 25%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (for the FPA at 500 mV, EQE is 25%), D* is 3e10 Jones.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (for the FPA, EQE is 25%), D* is 3e10 Jones.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, D* is 3e10 Jones (for the FPA at 500 mV, EQE is 25%).",
            None,
            True,
            None,
        ),
        # RC28 Astra nested leading-child parenthetical family + paired controls (both observable orders)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, D* is 1e10 Jones (at 500 mV (for the FPA, D* is 3e10 Jones), EQE is 25%).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, D* is 1e10 Jones (at 500 mV (for the FPA D* is 3e10 Jones), EQE is 25%).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, D* is 1e10 Jones (at 500 mV, EQE is 25% (for the FPA, D* is 3e10 Jones)).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, EQE is 10% (at 500 mV (for the FPA, EQE is 25%), D* is 3e10 Jones).",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV, EQE is 10% (at 500 mV (for the FPA EQE is 25%), D* is 3e10 Jones).",
            None,
            True,
            None,
        ),
        # Leading-start parenthetical, 3-level nesting, same-class parenthetical, and unbalanced paren fail-closed
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "(For the FPA at 500 mV, D* is 3e10 Jones), at 500 mV, EQE is 25%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (at 500 mV (for the FPA at 500 mV, D* is 3e10 Jones), EQE is 25%), EQE is 10%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "For the single-pixel detector at 500 mV (for the FPA, D* is 1e10 Jones), D* is 3e10 Jones.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (for the FPA at 500 mV, D* is 3e10 Jones, EQE is 25%.",
            None,
            False,
            None,
        ),
        # Positive controls: all-FPA enclosing lead with leading child comparator
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV (for the FPA at 500 mV, D* is 3e10 Jones), EQE is 25%.",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV (for the single-pixel detector, D* is 1e10 Jones), EQE is 25% and D* is 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "clause_leading_child_fpa_dstar_outer_eqe",
        "clause_leading_child_fpa_dstar_local_ctrl",
        "clause_leading_child_fpa_dstar_reordered",
        "clause_leading_child_fpa_dstar_abbr",
        "clause_leading_child_fpa_eqe_outer_dstar",
        "clause_leading_child_fpa_eqe_local_ctrl",
        "clause_leading_child_fpa_eqe_reordered",
        "nested_leading_child_fpa_dstar_outer_eqe",
        "nested_leading_child_fpa_dstar_local_ctrl",
        "nested_leading_child_fpa_dstar_reordered",
        "nested_leading_child_fpa_eqe_outer_dstar",
        "nested_leading_child_fpa_eqe_local_ctrl",
        "leading_start_paren_fpa_dstar_outer_eqe",
        "three_level_nested_leading_child_isolated",
        "same_class_leading_child_paren_isolated",
        "unbalanced_paren_fails_closed",
        "all_fpa_leading_child_positive_control",
        "all_fpa_with_sp_child_comparator_positive_control",
    ],
)
def test_p18_rc29_depth_pure_recursive_paren_and_lead_isolation(
    literature_records, notes, expected_bias, expected_eqe_mismatched, expected_limit, round_trip
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        # RC29 Astra Family 1: positional child slots block backward device-scope transfer from later conjuncts
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (D* is 3e10 Jones) and, for the FPA, EQE is 25%.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (D* 3e10 Jones) and, for the FPA, EQE is 25%.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (EQE is 25%) and, for the FPA, D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (EQE 25%) and, for the FPA, D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (D* is 3e10 Jones) and, for the FPA, (EQE is 25%).",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (EQE is 25%) and, for the FPA, (D* is 3e10 Jones).",
            0.5,
            True,
            None,
        ),
        # RC29 Astra Family 2: global balanced-paren guard on single-observable clauses (unmatched open & close)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "At 500 mV (for the FPA, D* is 3e10 Jones.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "At 500 mV, for the FPA, D* is 3e10 Jones).",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA D* is 3e10 Jones at 500 mV. "
            "At 500 mV (for the FPA, EQE is 25%.",
            0.5,
            False,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA D* is 3e10 Jones at 500 mV. "
            "At 500 mV, for the FPA, EQE is 25%).",
            0.5,
            False,
            None,
        ),
        # Balanced positive controls for Family 2
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA EQE is 25% at 500 mV. "
            "At 500 mV (for the FPA, D* is 3e10 Jones).",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. FPA D* is 3e10 Jones at 500 mV. "
            "At 500 mV (for the FPA, EQE is 25%).",
            0.5,
            False,
            31484622502.614853,
        ),
        # RC29 Astra Family 3: plural predicate value binding (conflicting & compatible, are/were, both orders)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE and D* are 10% and 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE and D* were 10% and 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA D* and EQE are 1e10 Jones and 25% at 500 mV.",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "Single-pixel EQE and FPA D* are 25% and 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE and D* are 25% and 3e10 Jones at 500 mV.",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, (EQE is 25%) and (D* is 3e10 Jones).",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "backward_transfer_child_dstar_copula",
        "backward_transfer_child_dstar_abbr",
        "backward_transfer_child_eqe_copula",
        "backward_transfer_child_eqe_abbr",
        "two_child_parens_dstar_first_isolated",
        "two_child_parens_eqe_first_isolated",
        "unbalanced_open_single_dstar_blocked",
        "unbalanced_close_single_dstar_blocked",
        "unbalanced_open_single_eqe_blocked",
        "unbalanced_close_single_eqe_blocked",
        "balanced_single_dstar_positive",
        "balanced_single_eqe_positive",
        "plural_are_conflicting_eqe_10pct_blocked",
        "plural_were_conflicting_eqe_10pct_blocked",
        "plural_are_conflicting_dstar_1e10_blocked",
        "plural_mixed_sp_eqe_fpa_dstar_blocked",
        "plural_compatible_25pct_positive",
        "two_child_parens_all_fpa_positive",
    ],
)
def test_p18_rc30_positional_child_slots_balanced_single_class_and_plural_values(
    literature_records, notes, expected_bias, expected_eqe_mismatched, expected_limit, round_trip
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        # RC30 Astra Family 1: unseparated child-pair with sandwiched 'for the FPA' (single-pixel & unscoped, both orders)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV (D* is 3e10 Jones) for the FPA (EQE is 25%).",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the single-pixel detector at 500 mV (EQE is 25%) for the FPA (D* is 3e10 Jones).",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (D* is 3e10 Jones) for the FPA (EQE is 25%).",
            None,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV (EQE is 25%) for the FPA (D* is 3e10 Jones).",
            None,
            True,
            None,
        ),
        # RC30 Astra Family 3: nested plural-predicate conflicts at depth 1 & depth 2 (shared & explicit, are/were)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, (EQE and D* are 10% and 3e10 Jones).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, ((EQE and D* were 10% and 3e10 Jones)).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "(FPA EQE and FPA D* are 10% and 3e10 Jones at 500 mV).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "((FPA EQE and FPA D* were 10% and 3e10 Jones at 500 mV)).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, (FPA EQE and D* are 10% and 3e10 Jones).",
            0.5,
            True,
            None,
        ),
        # Positive controls: nested plural 25% (depth 1 & 2) + adjacent all-FPA children
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, (EQE and D* are 25% and 3e10 Jones).",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, ((EQE and D* were 25% and 3e10 Jones)).",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, (D* is 3e10 Jones) (EQE is 25%).",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "unsep_child_pair_sp_dstar_first",
        "unsep_child_pair_sp_eqe_first",
        "unsep_child_pair_unscoped_dstar_first",
        "unsep_child_pair_unscoped_eqe_first",
        "nested_plural_shared_10pct_depth1",
        "nested_plural_shared_10pct_depth2",
        "nested_plural_explicit_10pct_depth1",
        "nested_plural_explicit_10pct_depth2",
        "nested_plural_fpa_bare_np_10pct_depth1",
        "nested_plural_shared_25pct_depth1_pos",
        "nested_plural_shared_25pct_depth2_pos",
        "adjacent_all_fpa_children_pos",
    ],
)
def test_p18_rc31_unseparated_child_pairs_and_nested_plural_predicates(
    literature_records, notes, expected_bias, expected_eqe_mismatched, expected_limit, round_trip
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit, expected_fpa_eqe_pct",
    [
        # RC31 Astra extended_matrix: subject-only parenthesization (10% conflict + 25% exact-entry positive)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, (EQE) and D* are 10% and 3e10 Jones.",
            0.5,
            True,
            None,
            10,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "((For the FPA at 500 mV, (EQE) and D* were 10% and 3e10 Jones)).",
            0.5,
            True,
            None,
            10,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, (FPA EQE) and FPA D* are 10% and 3e10 Jones.",
            0.5,
            True,
            None,
            10,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, (EQE) and D* are 25% and 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
            25,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, (FPA EQE) and FPA D* were 25% and 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
            25,
        ),
        # RC31 Astra extended_matrix: point-voltage-qualified subjects ('at 500 mV' and '(500 mV)')
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE at 500 mV and FPA D* at 500 mV are 10% and 3e10 Jones.",
            0.5,
            True,
            None,
            10,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE (500 mV) and FPA D* (500 mV) are 10% and 3e10 Jones.",
            0.5,
            True,
            None,
            10,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "((FPA EQE at 500 mV and FPA D* at 500 mV were 25% and 3e10 Jones)).",
            0.5,
            False,
            31484622502.614853,
            25,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE (500 mV) and FPA D* (500 mV) are 25% and 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
            25,
        ),
        # Both-parenthesized, grouped-pair, reversed observable order, and singular parenthesized subject
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "(FPA EQE) and (FPA D*) are 10% and 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
            10,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "(FPA EQE) and (FPA D*) are 25% and 3e10 Jones at 500 mV.",
            0.5,
            False,
            31484622502.614853,
            25,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA D* at 500 mV and FPA EQE at 500 mV are 3e10 Jones and 10%.",
            0.5,
            True,
            None,
            10,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, (EQE and D*) are 10% and 3e10 Jones.",
            0.5,
            True,
            None,
            10,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, (EQE) is 10% and (D*) is 3e10 Jones.",
            0.5,
            True,
            None,
            10,
        ),
        # Mixed devices, mixed local biases, and unresolved percentage ownership (fail-closed)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "(Single-pixel EQE) and FPA D* are 25% and 3e10 Jones at 500 mV.",
            0.5,
            True,
            None,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE at 100 mV and FPA D* at 500 mV are 25% and 3e10 Jones.",
            0.5,
            True,
            None,
            25,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE and FPA D* at 500 mV are 25% and 3e10 Jones.",
            0.5,
            True,
            None,
            25,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, D* is 3e10 Jones and 10%.",
            0.5,
            True,
            None,
            None,
        ),
    ],
    ids=[
        "child_subj_shared_lead_10pct",
        "child_subj_shared_lead_depth2_were_10pct",
        "child_subj_explicit_fpa_10pct",
        "child_subj_shared_lead_25pct_pos",
        "child_subj_explicit_fpa_25pct_pos",
        "point_subj_at_500mV_10pct",
        "point_subj_paren_500mV_10pct",
        "point_subj_at_500mV_depth2_25pct_pos",
        "point_subj_paren_500mV_25pct_pos",
        "both_child_subj_10pct",
        "both_child_subj_25pct_pos",
        "point_subj_reversed_dstar_first_10pct",
        "grouped_child_pair_10pct",
        "singular_child_subj_10pct",
        "mixed_device_child_single_pixel_eqe_25pct",
        "mixed_local_bias_100mV_vs_500mV",
        "unbiased_eqe_subject_vs_biased_dstar_subject",
        "unresolved_percentage_conservation_10pct",
    ],
)
def test_p18_rc32_subject_grouping_point_qualified_plural_and_pct_conservation(
    literature_records,
    notes,
    expected_bias,
    expected_eqe_mismatched,
    expected_limit,
    expected_fpa_eqe_pct,
    round_trip,
):
    from fractions import Fraction
    from kane3d.solvers.literature_envelope_audit import _extract_bias_roles_V

    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)
    roles = _extract_bias_roles_V(notes, is_fpa_primary_claim=True)
    if expected_fpa_eqe_pct is not None:
        assert any(
            e.get("eqe_exact_pct") == Fraction(expected_fpa_eqe_pct)
            for e in roles["fpa_eqe_entries"]
        )
    else:
        assert roles["fpa_eqe_entries"] == []


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        # RC32 Astra F05-R32-A: grouped partial-bias veto (all 4 grouping modes, both orders, depth 2)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "(FPA EQE) and FPA D* at 500 mV are 25% and 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE and (FPA D* at 500 mV) are 25% and 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA EQE and (FPA D*) at 500 mV were 25% and 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "(((FPA EQE) and (FPA D* at 500 mV) are 25% and 3e10 Jones)).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "(FPA D* at 500 mV) and (FPA EQE) are 3e10 Jones and 25%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "(FPA EQE) and FPA D* (500 mV) are 25% and 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        # RC32 Astra F05-R32-B: repeated-percentage ownership (equal comparator, child comparator, repeated 25%, child-trailing)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, single-pixel EQE is 10% and FPA D* is 3e10 Jones and 10%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* was 3e10 Jones and 10% and single-pixel EQE was 10%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, (single-pixel EQE is 10%) and D* is 3e10 Jones and 10%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, EQE is 25% and D* is 3e10 Jones and 25%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, single-pixel EQE is 10% and (FPA D* is 3e10 Jones) and 10%.",
            0.5,
            True,
            None,
        ),
        # Positive controls: clean comparator without stray % + independently matched grouped biases
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, single-pixel EQE is 10% and FPA D* is 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "(FPA EQE at 500 mV) and (FPA D* at 500 mV) are 25% and 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "r32a_wrap_eqe_partial_bias",
        "r32a_wrap_dstar_with_bias_partial_bias",
        "r32a_wrap_dstar_before_bias_partial_bias",
        "r32a_wrap_both_depth2_partial_bias",
        "r32a_reversed_dstar_first_partial_bias",
        "r32a_paren_500mV_partial_bias",
        "r32b_equal_sp_10pct_and_stray_10pct",
        "r32b_reversed_stray_10pct_and_sp_10pct",
        "r32b_child_sp_10pct_under_fpa_lead_and_stray_10pct",
        "r32b_repeated_25pct_in_dstar_segment",
        "r32b_child_trailing_stray_10pct",
        "r32b_clean_sp_10pct_no_stray_pos",
        "r32a_both_local_500mV_grouped_pos",
    ],
)
def test_p18_rc33_grouped_partial_bias_and_repeated_percentage_ownership(
    literature_records,
    notes,
    expected_bias,
    expected_eqe_mismatched,
    expected_limit,
    round_trip,
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        # RC33 Astra F05-R33-A: surplus % in shared plural predicate (plain, explicit 'for the FPA', parenthesized, reversed)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, single-pixel EQE and FPA D* are 11% and 3e10 Jones and 10% for the FPA.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, (single-pixel EQE) and (FPA D*) are 10% and 3e10 Jones and 10%.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "((At 500 mV, (single-pixel EQE) and (FPA D*) were 11% and 3e10 Jones and 10% for the FPA)).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* and single-pixel EQE are 3e10 Jones and 11% and 10% for the FPA.",
            0.5,
            True,
            None,
        ),
        # Unscoped EQE & singular comparator with surplus/FPA-mixed % -> MUST ABSTAIN
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, EQE and FPA D* are 11% and 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, EQE is 10% and FPA D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, single-pixel EQE is 11% and 10% for the FPA and FPA D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        # Clean plural single-pixel comparator positive controls (no surplus %) -> MUST REMAIN FINITE
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, single-pixel EQE and FPA D* are 11% and 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, (single-pixel EQE) and (FPA D*) were 10% and 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "r33a_plural_sp_surplus_10pct_for_fpa",
        "r33a_plural_grouped_sp_surplus_10pct",
        "r33a_plural_depth2_were_surplus_10pct_for_fpa",
        "r33a_plural_reversed_dstar_sp_surplus_10pct_for_fpa",
        "r33a_unscoped_eqe_plural_11pct",
        "r33a_unscoped_eqe_singular_10pct",
        "r33a_singular_sp_surplus_10pct_for_fpa",
        "r33a_clean_plural_sp_11pct_pos",
        "r33a_clean_plural_grouped_sp_10pct_pos",
    ],
)
def test_p18_rc34_plural_surplus_percentage_and_unscoped_eqe_ownership(
    literature_records,
    notes,
    expected_bias,
    expected_eqe_mismatched,
    expected_limit,
    round_trip,
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        # RC34 Astra F05-R34-A: trailing/leading FPA qualifier outside parenthesized single-pixel EQE predicate
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, (single-pixel EQE is 10%) for the FPA and FPA D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* was 3e10 Jones and (single-pixel EQE was 11%) for the FPA.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "((At 500 mV, (single-pixel EQE is 10%) for the FPA and FPA D* is 3e10 Jones)).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA D* is 3e10 Jones at 500 mV. At 500 mV, (single-pixel EQE is 10%) for the FPA.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA D* is 3e10 Jones at 500 mV. At 500 mV, for the FPA, (single-pixel EQE is 10%).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, (for the single-pixel detector, (EQE is 10%)) for the FPA and FPA D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA D* is 3e10 Jones at 500 mV. At 500 mV, (single-pixel EQE is 10%) for the FPA (single-pixel D* is 1e11 Jones).",
            0.5,
            True,
            None,
        ),
        # Clean parenthesized comparator positive controls (no conflicting direct qualifier)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, (single-pixel EQE is 10%) and FPA D* is 3e10 Jones.",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, D* is 3e10 Jones and (single-pixel EQE is 10%).",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA D* is 3e10 Jones at 500 mV. At 500 mV, (single-pixel EQE is 10%).",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "r34a_trailing_for_fpa_outside_child_eqe_first",
        "r34a_trailing_for_fpa_outside_child_dstar_first",
        "r34a_trailing_for_fpa_outside_child_depth2",
        "r34a_separate_sentence_trailing_for_fpa",
        "r34a_separate_sentence_leading_comma_for_fpa",
        "r34a_nested_local_lead_conflict_for_fpa",
        "r34a_sandwiched_for_fpa_between_sp_children",
        "r34a_clean_grouped_sp_comparator_pos",
        "r34a_clean_second_conjunct_sp_comparator_pos",
        "r34a_clean_separate_sentence_sp_comparator_pos",
    ],
)
def test_p18_rc35_direct_child_qualifier_conflict_and_comparator_preservation(
    literature_records,
    notes,
    expected_bias,
    expected_eqe_mismatched,
    expected_limit,
    round_trip,
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        # RC35 Astra F05-R35-A: shared-segment between-child and trailing qualifiers with unparenthesized FPA D*
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* is 3e10 Jones (single-pixel EQE is 10%) for the FPA (single-pixel D* is 1e11 Jones).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* was 3e10 Jones (single-pixel D* was 1e11 Jones) for the FPA (single-pixel EQE was 11%).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "((At 500 mV, FPA D* is 3e10 Jones (single-pixel EQE is 10%) for the FPA (single-pixel D* is 1e11 Jones))).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* is 3e10 Jones (single-pixel EQE is 10%) for the FPA.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, for the FPA (single-pixel EQE is 10%) FPA D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* is 3e10 Jones (EQE is 25%) for the single-pixel detector.",
            None,
            True,
            None,
        ),
        # Clean shared-segment comparator positive controls (no conflicting qualifier)
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* is 3e10 Jones (single-pixel EQE is 10%) (single-pixel D* is 1e11 Jones).",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* is 3e10 Jones (single-pixel EQE is 10%).",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "r35a_shared_seg_sandwich_eqe_first",
        "r35a_shared_seg_sandwich_dstar_first",
        "r35a_shared_seg_sandwich_depth2",
        "r35a_shared_seg_single_child_trailing_for_fpa",
        "r35a_shared_seg_single_child_leading_for_fpa",
        "r35a_shared_seg_eqe_25_trailing_for_sp",
        "r35a_shared_seg_no_qualifier_pos",
        "r35a_shared_seg_single_sp_child_pos",
    ],
)
def test_p18_rc36_shared_segment_child_boundary_qualifiers(
    literature_records,
    notes,
    expected_bias,
    expected_eqe_mismatched,
    expected_limit,
    round_trip,
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes, expected_bias, expected_eqe_mismatched, expected_limit",
    [
        # RC36 Astra F05-R36-A: hyphenated & Unicode-dash focal-plane array qualifiers across geometries
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* is 3e10 Jones (single-pixel EQE is 10%) for the focal-plane array (single-pixel D* is 1e11 Jones).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* is 3e10 Jones (single-pixel EQE is 10%) for the focal\u2011plane array (single-pixel D* is 1e11 Jones).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, single-pixel EQE is 11% for the focal-plane array and FPA D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        # RC36 Astra F05-R36-B: leading FPA qualifier conflict on first child of shared segment
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, for the FPA, (single-pixel EQE is 10%) FPA D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV (single-pixel EQE is 10%) FPA D* is 3e10 Jones.",
            0.5,
            True,
            None,
        ),
        # RC36 Astra F05-R36-C: bidirectional same-segment parent-child partial-bias ambiguity
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA D* is 3e10 Jones at 500 mV (FPA EQE is 25%).",
            0.5,
            True,
            None,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "(FPA D* is 3e10 Jones at 500 mV) FPA EQE is 25%.",
            0.5,
            True,
            None,
        ),
        # Clean positive controls: shared bias, both explicit, clean after parent, clean unbiased single-pixel child
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* is 3e10 Jones (FPA EQE is 25%).",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA D* is 3e10 Jones at 500 mV (FPA EQE is 25% at 500 mV).",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "For the FPA at 500 mV, D* is 3e10 Jones (single-pixel EQE is 10%).",
            0.5,
            False,
            31484622502.614853,
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "FPA D* is 3e10 Jones at 500 mV (single-pixel EQE is 10%).",
            0.5,
            False,
            31484622502.614853,
        ),
    ],
    ids=[
        "r36a_ascii_hyphen_focal_plane_array_sandwich",
        "r36a_u2011_hyphen_focal_plane_array_sandwich",
        "r36a_ascii_hyphen_focal_plane_array_flat",
        "r36b_comma_lead_first_child_shared_seg",
        "r36b_lead_before_bias_first_child_shared_seg",
        "r36c_only_eqe_grouped_same_seg_partial_bias",
        "r36c_only_dstar_grouped_same_seg_partial_bias",
        "r36c_shared_lead_bias_same_seg_pos",
        "r36c_both_explicit_bias_same_seg_pos",
        "r36b_clean_sp_child_after_parent_dstar_pos",
        "r36c_clean_unbiased_sp_child_after_biased_fpa_dstar_pos",
    ],
)
def test_p18_rc37_hyphenated_fpa_shared_seg_lead_and_parent_child_partial_bias(
    literature_records,
    notes,
    expected_bias,
    expected_eqe_mismatched,
    expected_limit,
    round_trip,
):
    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    if expected_bias is None:
        assert primary["claim_key"]["bias_V"] is None
    else:
        assert primary["claim_key"]["bias_V"] == pytest.approx(expected_bias)
    assert primary["eqe_bias_mismatched"] is expected_eqe_mismatched
    evaluation = evaluate_pecunia_2025_and_blip(record)
    if expected_limit is None:
        assert evaluation["d_star_thermal_shot_limit_jones"] is None
    else:
        assert evaluation["d_star_thermal_shot_limit_jones"] == pytest.approx(expected_limit, rel=1e-6)


@pytest.mark.parametrize("round_trip", [False, True], ids=["direct", "round_trip"])
@pytest.mark.parametrize(
    "notes",
    [
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, single-pixel EQE is 10% for the focal plane array and FPA D* is 3e10 Jones."
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, FPA D* is 3e10 Jones and (single-pixel EQE is 10% for the focal-plane array)."
        ),
        (
            "The FPA dark current is 8 microA/mm2 at 500 mV. "
            "At 500 mV, single-pixel EQE is 11% for the focal\u2011plane array and FPA D* is 3e10 Jones."
        ),
    ],
    ids=[
        "r38_flat_space_mixed_routes_to_ambig_non_fpa",
        "r38_inside_ascii_hyphen_mixed_routes_to_ambig_non_fpa",
        "r38_flat_u2011_hyphen_mixed_routes_to_ambig_non_fpa",
    ],
)
def test_p18_rc38_mixed_single_pixel_fpa_eqe_routes_to_ambiguous_non_fpa_entries(
    literature_records,
    notes,
    round_trip,
):
    from kane3d.solvers.literature_envelope_audit import _extract_bias_roles_V

    record = _with_notes(literature_records["P18"], notes)
    if round_trip:
        record = LiteraturePaperRecord.from_dict(record.to_dict())
    primary = _claims_by_id(record)["P18::detector_primary"]
    assert primary["claim_key"]["bias_V"] == pytest.approx(0.5)
    assert primary["eqe_bias_mismatched"] is True
    evaluation = evaluate_pecunia_2025_and_blip(record)
    assert evaluation["d_star_thermal_shot_limit_jones"] is None
    roles = _extract_bias_roles_V(notes, is_fpa_primary_claim=True)
    assert roles["fpa_eqe_entries"] == []
    assert any(
        e.get("scope") == "ambiguous" and e.get("ambiguous") is True
        for e in roles["non_fpa_eqe_entries"]
    )
