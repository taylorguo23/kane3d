"""Fast regression coverage for the shared Wave 3C atomistic extractor closures."""
from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kane3d.gpu_tb.qd_geometries import atom_positions_A, build_qdsl_mask
from kane3d.gpu_tb.stencil_cuda import (
    SITE_SURFACE,
    SITE_VACUUM,
    MatrixFreeZincblendeStencil,
)
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.solvers import atomistic_optical_extractor as extractor
from kane3d.solvers.atomistic_optical_extractor import (
    CheckpointProvenanceMismatchError,
    _CompactHermitianStencil,
    build_atomistic_region_masks,
    compute_provenance_sha256,
    compute_subgap_ldos_contrast,
    evaluate_multik_batched_kubo_optics,
    extract_unclipped_optical_metrics,
    plan_nominal_first_ablation_order,
    run_kubo_precision_parity_check,
    summarize_region_mask_counts,
    validate_checkpoint_provenance,
)
from kane3d.solvers.cqd_superlattice_transport import (
    SuperlatticeQualitySpec,
    solve_cqd_superlattice_transport,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE1_PATH = REPO_ROOT / "benchmarks" / "bench_gpu_atomistic_anchors.py"
WAVE2_PATH = REPO_ROOT / "benchmarks" / "bench_quality_maps_and_ablations.py"


def _load_wave2():
    spec = importlib.util.spec_from_file_location("_quality_maps_under_test", WAVE2_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def wave2():
    return _load_wave2()


def _assert_unresolved(metrics, status=None):
    assert metrics["resolved"] is False
    assert metrics["optical_onset_50pct_eV"] is None
    assert metrics["optical_cutoff_wavelength_um"] is None
    assert metrics["optical_onset_sheet_conductance_S"] is None
    if status is not None:
        assert metrics["resolution_status"] == status


@pytest.mark.parametrize(
    "alpha, kwargs, status",
    [
        ([-80.0, -30.0, -5.0], {}, "no_positive_peak_in_window"),
        ([0.0, 0.0, 0.0], {}, "no_positive_peak_in_window"),
        ([12.0, 12.0, 12.0], {}, "no_rising_50pct_crossing_in_grid"),
        ([0.0, 1.0, 2.0], {"alpha_se_cm1": [2.0, 2.0, 2.0]}, "peak_not_statistically_resolved_above_noise"),
    ],
    ids=["all_negative", "all_zero", "flat_positive", "noise_dominated"],
)
def test_unresolved_optical_controls_never_return_grid_boundary(alpha, kwargs, status):
    metrics = extract_unclipped_optical_metrics([0.1, 0.2, 0.3], alpha, **kwargs)
    _assert_unresolved(metrics, status)
    np.testing.assert_array_equal(metrics["alpha_signed_cm1"], alpha)


def test_unclipped_signed_values_and_inverse_thickness_sheet_invariance():
    omega = np.array([0.1, 0.2, 0.3])
    alpha = np.array([-80.0, -30.0, -5.0])
    sigma = np.array([-12.5, -4.5, -0.75])
    sigma_se = np.array([0.5, 0.25, 0.125])
    base = extractor.extract_unclipped_optical_metrics(
        omega,
        alpha,
        sigma_re_signed_S_m=sigma,
        sigma_re_se_S_m=sigma_se,
        slab_thickness_A=50.0,
        refractive_index=3.5,
    )
    np.testing.assert_array_equal(base["alpha_signed_cm1"], alpha)
    np.testing.assert_array_equal(base["sigma_re_signed_S_m"], sigma)
    np.testing.assert_array_equal(base["sigma_re_signed_S_m"] * 50.0e-10, base["sheet_conductance_S"])
    np.testing.assert_array_equal(
        base["sheet_conductance_se_S"], sigma_se * 50.0e-10
    )

    rescaled = extractor.extract_unclipped_optical_metrics(
        omega,
        4.0 * alpha,
        sigma_re_signed_S_m=4.0 * sigma,
        sigma_re_se_S_m=4.0 * sigma_se,
        slab_thickness_A=12.5,
        refractive_index=3.5,
    )
    np.testing.assert_array_equal(rescaled["alpha_signed_cm1"], 4.0 * alpha)
    np.testing.assert_array_equal(rescaled["sigma_re_signed_S_m"], 4.0 * sigma)
    np.testing.assert_allclose(
        rescaled["sheet_conductance_S"], base["sheet_conductance_S"], rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        rescaled["sheet_conductance_se_S"], base["sheet_conductance_se_S"], rtol=0.0, atol=0.0
    )
    assert np.all(base["sheet_conductance_S"] < 0.0)


def test_default_sigma_conversion_also_preserves_negative_sign():
    alpha = np.array([-80.0, -30.0, -5.0])
    metrics = extractor.extract_unclipped_optical_metrics(
        [0.1, 0.2, 0.3], alpha, refractive_index=3.5, slab_thickness_A=50.0
    )
    expected_sigma = alpha * (3.5 / extractor.ALPHA_FROM_SIGMA_CM1)
    np.testing.assert_array_equal(metrics["sigma_re_signed_S_m"], expected_sigma)
    assert np.all(metrics["sigma_re_signed_S_m"] < 0.0)


def test_resolved_optical_onset_and_finite_subbatch_jackknife_se():
    omega = np.linspace(0.1, 0.5, 5)
    shifts = np.array([0.0, 0.02, -0.02, 0.01])
    batch = np.stack([np.array([-20.0, -10.0, 0.0, 20.0, 80.0]) + shift for shift in shifts])
    metrics = extractor.extract_unclipped_optical_metrics(
        omega,
        batch.mean(axis=0),
        alpha_se_cm1=np.full(omega.size, 1.0),
        batch_alpha_signed_cm1=batch,
        slab_thickness_A=50.0,
    )
    assert metrics["resolved"] is True
    assert 0.1 < metrics["optical_onset_50pct_eV"] < 0.5
    assert math.isfinite(metrics["optical_onset_se_eV"])
    assert metrics["optical_onset_se_eV"] >= 0.0
    assert metrics["onset_jackknife_resolved_fraction"] == 1.0
    assert metrics["optical_cutoff_wavelength_um"] == pytest.approx(
        extractor.HC_EV_UM / metrics["optical_onset_50pct_eV"]
    )


def test_optical_onset_fails_closed_when_one_jackknife_replicate_is_unresolved():
    omega = np.array([0.1, 0.2, 0.3, 0.4])
    # The mean resolves, but deleting the rising batch leaves an all-negative curve.
    batch = np.array([[-10.0, -10.0, -10.0, -10.0], [-10.0, 0.0, 10.0, 100.0]])
    metrics = extractor.extract_unclipped_optical_metrics(
        omega, batch.mean(axis=0), batch_alpha_signed_cm1=batch
    )
    _assert_unresolved(metrics, "jackknife_subbatch_onset_unstable")
    assert metrics["optical_onset_se_eV"] is None
    assert metrics["onset_jackknife_resolved_fraction"] == 0.5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"omega_eV": [0.1], "alpha_signed_cm1": [1.0]},
        {"omega_eV": [0.1, 0.2], "alpha_signed_cm1": [1.0]},
        {"omega_eV": [0.2, 0.1], "alpha_signed_cm1": [1.0, 2.0]},
        {"omega_eV": [0.1, float("nan")], "alpha_signed_cm1": [1.0, 2.0]},
        {"omega_eV": [0.1, 0.2], "alpha_signed_cm1": [1.0, float("inf")]},
        {"omega_eV": [0.1, 0.2], "alpha_signed_cm1": [1.0, 2.0], "slab_thickness_A": 0.0},
        {"omega_eV": [0.1, 0.2], "alpha_signed_cm1": [1.0, 2.0], "refractive_index": -1.0},
        {"omega_eV": [0.1, 0.2], "alpha_signed_cm1": [1.0, 2.0], "alpha_se_cm1": [-1.0, 0.0]},
    ],
)
def test_optical_input_validation(kwargs):
    with pytest.raises(ValueError):
        extractor.extract_unclipped_optical_metrics(**kwargs)


def _material_mask(material, lattice, core_diameter_nm, neck_diameter_nm):
    card = get_material_card(material)
    raw_a0 = card.a0_A
    a0_A = float(raw_a0.get(material, next(iter(raw_a0.values()))) if isinstance(raw_a0, dict) else raw_a0)
    return card, build_qdsl_mask(
        geometry="square_2d",
        n=(4, 4, 4),
        core_diameter_nm=core_diameter_nm,
        neck_diameter_nm=neck_diameter_nm,
        dot_shape="truncated_cube",
        truncation_q=0.45,
        neck_mode="epitaxial_contact",
        lattice=lattice,
        a_ref_A=a0_A,
        vacuum_z_nm=0.45,
        mark_surface_sites=True,
    )


def _material_stencil(material, lattice, mask):
    card = get_material_card(material)
    if lattice == "zincblende":
        return MatrixFreeZincblendeStencil.from_2bit_masks(
            repeat=mask.repeat,
            anion_codes=mask.anion_codes,
            cation_codes=mask.cation_codes,
            params=card,
            a_ref_A=mask.a_ref_A,
            k_frac=(0.0, 0.0, 0.0),
            passivation_anion_shift_eV=-15.0,
            passivation_cation_shift_eV=15.0,
        )
    return MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=mask.repeat,
        anion_codes=mask.anion_codes,
        cation_codes=mask.cation_codes,
        params=card.to_gpu_stencil_params(),
        a_ref_A=mask.a_ref_A,
        k_frac=(0.0, 0.0, 0.0),
        include_nnn=False,
        surface_anion_shift_eV=-0.30,
        surface_cation_shift_eV=0.30,
    )


@pytest.fixture(scope="module", params=[("HgTe", "zincblende", 2.1), ("PbSe", "rocksalt", 2.0)])
def material_geometry(request):
    material, lattice, core = request.param
    card, mask = _material_mask(material, lattice, core, 1.1)
    regions = build_atomistic_region_masks(
        mask, lattice, core_diameter_nm=core, neck_diameter_nm=1.1
    )
    return SimpleNamespace(
        material=material,
        lattice=lattice,
        core=core,
        card=card,
        mask=mask,
        regions=regions,
        stencil=_material_stencil(material, lattice, mask),
    )


def test_bridge_only_neck_is_epitaxial_subset_disjoint_from_dot_and_facets(material_geometry):
    geom = material_geometry
    mask, regions = geom.mask, geom.regions
    raw_bridge = np.asarray(mask.region_mask("bridged_neck"), dtype=bool).ravel()
    active = np.asarray(mask.region_mask("active"), dtype=bool).ravel()
    neck = regions["bridge_only_neck"]
    dot = regions["dot_center"]

    assert np.count_nonzero(neck) >= 4
    assert not np.any(neck & ~raw_bridge)
    assert not np.any(neck & ~active)
    assert not np.any(neck & dot)
    assert np.count_nonzero(raw_bridge & ~dot) >= np.count_nonzero(neck)

    pos_nm = 0.1 * atom_positions_A(mask.repeat, mask.a_ref_A, lattice=geom.lattice).reshape(-1, 3)
    lx, ly = mask.repeat[0] * mask.a_ref_A * 0.1, mask.repeat[1] * mask.a_ref_A * 0.1
    dx = np.minimum(pos_nm[:, 0], lx - pos_nm[:, 0])
    dy = np.minimum(pos_nm[:, 1], ly - pos_nm[:, 1])
    throat_x = (dx <= 0.22 * lx) & (np.abs(pos_nm[:, 1] - 0.5 * ly) <= 0.55 * 1.1)
    throat_y = (dy <= 0.22 * ly) & (np.abs(pos_nm[:, 0] - 0.5 * lx) <= 0.55 * 1.1)
    assert np.all((throat_x | throat_y)[neck])
    assert not np.any(neck & (dx < 0.22 * lx) & (dy < 0.22 * ly)), "corner selected as bridge"

    counts = summarize_region_mask_counts(regions, bridged_neck_superset=raw_bridge)
    assert counts["active_full_atoms"] == int(active.sum())
    for region in ("dot_center", "bridge_only_neck", "surface"):
        assert counts[f"{region}_atoms"] == int(regions[region].sum())
    assert counts["dot_and_bridge_neck_disjoint"] is True
    assert counts["bridge_neck_strictly_inside_epitaxial_bridge"] is True
    assert counts["core_interior_atoms"] == int((active & ~regions["surface"]).sum())


@pytest.mark.parametrize(
    "lattice, expected",
    [
        ("zincblende", {"passivated": (-15.0, 15.0), "zero_shift": (0.0, 0.0), "unpassivated": (0.0, 0.0)}),
        ("rocksalt", {"passivated": (-0.30, 0.30), "zero_shift": (0.0, 0.0), "unpassivated": (0.18, -0.18)}),
    ],
)
def test_surface_shift_modes_for_both_lattices(wave2, lattice, expected):
    for mode, shifts in expected.items():
        assert wave2._resolve_surface_shifts_eV(lattice, mode) == shifts
    assert wave2._resolve_surface_shifts_eV(f" {lattice.upper()} ", " ZERO_SHIFT ") == (0.0, 0.0)
    with pytest.raises(ValueError):
        wave2._resolve_surface_shifts_eV(lattice, "unknown_mode")


def _site_code_regions(stencil):
    if hasattr(stencil, "unpack_site_codes"):
        anion, cation = stencil.unpack_site_codes()
    else:
        from kane3d.gpu_tb.stencil_cuda import unpack_2bit

        anion = unpack_2bit(stencil.anion_codes, int(stencil.n_prim))
        cation = unpack_2bit(stencil.cation_codes, int(stencil.n_prim))
    codes = np.stack((anion, cation), axis=-1).reshape(-1)
    return codes != SITE_VACUUM, codes == SITE_SURFACE


def test_site_disorder_isolates_core_surface_and_vacuum(wave2, material_geometry):
    geom = material_geometry
    active, surface = _site_code_regions(geom.stencil)
    core = active & ~surface
    assert np.any(core) and np.any(surface) and np.any(~active)

    core_only = wave2.make_site_disorder_vector(
        geom.stencil, sigma_core_eV=0.08, sigma_surf_eV=0.0, seed=71
    )
    surface_only = wave2.make_site_disorder_vector(
        geom.stencil, sigma_core_eV=0.0, sigma_surf_eV=0.35, seed=71
    )
    combined = wave2.make_site_disorder_vector(
        geom.stencil, sigma_core_eV=0.08, sigma_surf_eV=0.35, seed=71
    )
    for vector in (core_only, surface_only, combined):
        assert vector.dtype == np.float64
        assert np.all(np.isfinite(vector))
        assert np.all(vector[~active] == 0.0)
    assert np.all(core_only[surface] == 0.0)
    assert np.all(surface_only[core] == 0.0)
    assert np.any(core_only[core] != 0.0)
    assert np.any(surface_only[surface] != 0.0)
    assert np.max(np.abs(core_only[core])) <= 3.0 * 0.08
    assert np.max(np.abs(surface_only[surface])) <= 3.0 * 0.35
    np.testing.assert_array_equal(combined[core], core_only[core])
    np.testing.assert_array_equal(combined[surface], surface_only[surface])
    np.testing.assert_array_equal(
        combined, wave2.make_site_disorder_vector(
            geom.stencil, sigma_core_eV=0.08, sigma_surf_eV=0.35, seed=71
        )
    )


def test_nominal_first_ablation_order_survives_arbitrary_shuffles():
    variants = [
        {"case_id": "neck_nominal_clean", "payload": [1, 2]},
        *[{"case_id": f"variant_{i}", "payload": [i]} for i in range(12)],
    ]
    rng = np.random.default_rng(123)
    for _ in range(100):
        shuffled = [variants[int(i)] for i in rng.permutation(len(variants))]
        ordered = plan_nominal_first_ablation_order(shuffled)
        assert ordered[0]["case_id"] == "neck_nominal_clean"
        assert len(ordered) == len(variants)
        assert {item["case_id"] for item in ordered} == {item["case_id"] for item in variants}
    assert variants[0]["case_id"] == "neck_nominal_clean"
    with pytest.raises(ValueError):
        plan_nominal_first_ablation_order(variants[1:])


def _ldos_record(gap_resolved, subgap, se=0.0, leakage=0.0):
    return {
        "gap_resolved": gap_resolved,
        "subgap_integrated_states_per_atom": subgap,
        "subgap_integrated_se_states_per_atom": se,
        "kpm_leakage_floor_states_per_atom": leakage,
        "surface_to_core_subgap_ratio": 1.25,
    }


@pytest.mark.parametrize("clean_resolved, perturbed_resolved", [(True, False), (False, True), (False, False)])
def test_subgap_ratio_fails_closed_for_any_unresolved_gap(clean_resolved, perturbed_resolved):
    clean = _ldos_record(clean_resolved, 0.001, se=0.0001, leakage=0.00001)
    perturbed = _ldos_record(perturbed_resolved, 0.2, se=0.002, leakage=0.00002)
    result = compute_subgap_ldos_contrast(perturbed, clean)
    assert result["subgap_ldos_ratio"] is None
    assert result["subgap_ldos_ratio_se"] is None
    assert result["gap_collapsed"] is (not perturbed_resolved)
    assert result["clean_gap_resolved"] is clean_resolved
    assert result["subgap_delta_states_per_atom"] == pytest.approx(0.2 - 0.001)
    assert result["kpm_leakage_floor_states_per_atom"] == 0.00001
    assert result["surface_to_core_subgap_ratio"] == 1.25


def test_subgap_ratio_and_se_are_exact_unrounded_float64():
    clean_sub = np.float64(0.00123456789012345)
    pert_sub = np.float64(0.00345678901234567)
    clean_se = np.float64(0.0000123456789012345)
    pert_se = np.float64(0.0000234567890123456)
    result = compute_subgap_ldos_contrast(
        _ldos_record(True, pert_sub, pert_se, leakage=0.00003),
        _ldos_record(True, clean_sub, clean_se, leakage=0.00001),
    )
    expected_ratio = np.float64(pert_sub / clean_sub)
    expected_se = abs(expected_ratio) * np.sqrt((pert_se / pert_sub) ** 2 + (clean_se / clean_sub) ** 2)
    assert result["gap_resolved"] is True
    assert result["gap_collapsed"] is False
    assert result["subgap_ldos_ratio"] == expected_ratio
    assert result["subgap_ldos_ratio_se"] == expected_se
    assert result["kpm_leakage_floor_states_per_atom"] == 0.00001
    assert result["subgap_ldos_ratio"] != round(float(expected_ratio), 4)


def test_full_gap_and_bridge_neck_gap_opposite_sign_detection(wave2):
    pinched = {"full_ldos_gap_eV": 0.52, "bridge_only_neck_gap_eV": 0.18}
    wide = {"full_ldos_gap_eV": 0.48, "bridge_only_neck_gap_eV": 0.24}
    full_shift = 1000.0 * (pinched["full_ldos_gap_eV"] - wide["full_ldos_gap_eV"])
    neck_shift = 1000.0 * (pinched["bridge_only_neck_gap_eV"] - wide["bridge_only_neck_gap_eV"])
    assert full_shift > 0.0 and neck_shift < 0.0
    assert (full_shift * neck_shift) < 0.0
    assert wave2._build_ablation_variants(0.5)[0]["case_id"] == "neck_nominal_clean"

    # The benchmark's summary must actually retain the opposite-sign diagnostic.
    tree = ast.parse(WAVE2_PATH.read_text(encoding="utf-8"))
    sign_tests = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and any(isinstance(op, (ast.Lt, ast.Gt)) for op in node.ops)
        and any(isinstance(child, ast.BinOp) and isinstance(child.op, ast.Mult) for child in ast.walk(node))
    ]
    assert sign_tests, "missing full-vs-bridge sign-disagreement predicate"


def _checkpoint_fixture():
    top_sha = compute_provenance_sha256({"schema": "unit", "smoke_mode": True})
    exp1_sha = compute_provenance_sha256({"case": "exp1"})
    exp2_sha = compute_provenance_sha256({"case": "exp2"})
    payload = {
        "smoke_mode": True,
        "provenance_sha256": top_sha,
        "experiment1_gpu_atomistic_ablations": {
            "materials": {
                "HgTe": {"cases": {
                    "neck_nominal_clean": {"completed": True, "case_provenance_sha256": exp1_sha},
                    "pending": {"completed": False},
                }}
            }
        },
        "experiment2_quality_phase_diagrams": {
            "platforms": {
                "HgTe_MWIR_200K": {"completed": True, "case_provenance_sha256": exp2_sha}
            }
        },
    }
    digests = {"exp1::HgTe::neck_nominal_clean": exp1_sha, "exp2::HgTe_MWIR_200K": exp2_sha}
    return payload, top_sha, digests


def test_checkpoint_provenance_accepts_valid_top_level_and_case_digests():
    payload, top_sha, digests = _checkpoint_fixture()
    validate_checkpoint_provenance(
        payload,
        expected_provenance_sha256=top_sha,
        expected_smoke_mode=True,
        expected_case_digests=digests,
    )
    # Incomplete cases need no digest and do not block resume.
    payload["experiment1_gpu_atomistic_ablations"]["materials"]["HgTe"]["cases"]["pending"]["completed"] = True
    with pytest.raises(CheckpointProvenanceMismatchError):
        validate_checkpoint_provenance(
            payload, expected_provenance_sha256=top_sha, expected_smoke_mode=True,
            expected_case_digests=digests,
        )


@pytest.mark.parametrize("tampering", ["top", "smoke", "case", "missing_case", "missing_expected"])
def test_checkpoint_provenance_rejects_tampering(tampering):
    payload, top_sha, digests = _checkpoint_fixture()
    expected_digests = dict(digests)
    if tampering == "top":
        payload["provenance_sha256"] = "0" * 64
    elif tampering == "smoke":
        payload["smoke_mode"] = False
    elif tampering == "case":
        payload["experiment1_gpu_atomistic_ablations"]["materials"]["HgTe"]["cases"]["neck_nominal_clean"]["case_provenance_sha256"] = "f" * 64
    elif tampering == "missing_case":
        del payload["experiment1_gpu_atomistic_ablations"]["materials"]["HgTe"]["cases"]["neck_nominal_clean"]["case_provenance_sha256"]
    else:
        del expected_digests["exp2::HgTe_MWIR_200K"]
    with pytest.raises(CheckpointProvenanceMismatchError):
        validate_checkpoint_provenance(
            payload, expected_provenance_sha256=top_sha, expected_smoke_mode=True,
            expected_case_digests=expected_digests,
        )


@pytest.mark.parametrize("material", ["HgTe", "PbSe"])
def test_true_zero_hop_reference_has_zero_hopping_and_dc_conductivity(material):
    report = solve_cqd_superlattice_transport(
        SuperlatticeQualitySpec(
            material=material,
            lattice_topology="simple_cubic_3d",
            core_diameter_nm=6.5,
            neck_diameter_nm=0.0,
            ligand_length_nm=0.45,
            size_polydispersity_frac=0.015,
            broken_neck_fraction=0.05,
            neck_width_disorder_frac=0.08,
            trap_density_cm3=1.0e15,
            doping_cm3=5.0e16,
            kappa_matrix=3.2,
            supercell_shape=(2, 2, 2),
            n_disorder_realizations=1,
            n_k_twist=1,
            override_t_c_eV=0.0,
            override_t_v_eV=0.0,
        )
    )
    assert report.t_c_nominal_eV == 0.0
    assert report.t_v_nominal_eV == 0.0
    assert report.conduction_miniband_width_eV == 0.0
    assert report.valence_miniband_width_eV == 0.0
    assert report.hopping_conductivity_S_m == 0.0
    assert report.dc_conductivity_S_m == 0.0


def test_mesoscopic_mixing_and_conductivity_shares_are_separate(wave2):
    report = SimpleNamespace(
        dc_conductivity_S_m=100.0,
        electron_dc_conductivity_S_m=60.0,
        hole_dc_conductivity_S_m=40.0,
        coherence_weight_electron=0.25,
        coherence_weight_hole=0.75,
        weighted_coherent_conductivity_S_m=35.0,
        trap_drift_factor=0.6,
    )
    mixing, coherent_share, free_fraction = wave2._extract_mesoscopic_mixing_and_shares(report)
    assert mixing == pytest.approx((60.0 * 0.25 + 40.0 * 0.75) / 100.0)
    assert coherent_share == pytest.approx(0.35)
    assert free_fraction == pytest.approx(0.6)
    assert mixing != coherent_share != free_fraction

    report.dc_conductivity_S_m = 0.0
    report.weighted_coherent_conductivity_S_m = 0.0
    assert wave2._extract_mesoscopic_mixing_and_shares(report) == (0.5, 0.0, 0.6)


class _NoPaperIdMapping(dict):
    def __getitem__(self, key):
        if key == "paper_id":
            raise AssertionError("secondary mobility extraction must not inspect paper_id")
        return super().__getitem__(key)


def test_claim_derived_secondary_mobilities_use_notes_not_paper_id(wave2):
    row = _NoPaperIdMapping(
        reported_metrics={
            "mobility_cm2_Vs": 100.0,
            "measurement_notes": (
                "THz local mobility 850 cm^2/Vs; champion device up to 1200 cm^2/Vs; "
                "850 cm^2/Vs repeated; 150 cm^2/Vs below threshold"
            ),
        }
    )
    assert wave2._extract_claim_derived_secondary_mobilities(row) == [
        (850.0, "THz local"), (1200.0, "max champion")
    ]
    row["paper_id"] = "deliberately_unrelated_identifier"
    assert wave2._extract_claim_derived_secondary_mobilities(row)[0] == (850.0, "THz local")
    assert wave2._extract_claim_derived_secondary_mobilities({"reported_metrics": {"mobility_cm2_Vs": 100.0}}) == []


@pytest.mark.parametrize("path", [WAVE1_PATH, WAVE2_PATH])
def test_benchmarks_import_shared_extractors_without_duplicate_definitions(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert "_extract_kubo_optical_metrics" not in functions
    assert "_build_region_masks" not in functions
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "kane3d.solvers.atomistic_optical_extractor"
        for alias in node.names
    }
    assert "build_atomistic_region_masks" in imported
    assert "extract_unclipped_optical_metrics" not in functions


def test_cpu_smoke_kubo_precision_parity_is_below_1e_4_threshold():
    result = run_kubo_precision_parity_check(backend="cpu", smoke=True)
    compact = result["compact_exact_trace_20dof"]
    assert result["backend_tested"] == "cpu"
    assert compact["c128_exact_parity_passed"] is True
    assert compact["c128_active_backend_vs_dense_max_rel_err"] < 1.0e-4


def test_multik_subbatch_kubo_averages_in_c128_and_restores_k(monkeypatch):
    rng = np.random.default_rng(4)
    a_mat = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    h_mat = 0.5 * (a_mat + a_mat.conj().T) * 0.4
    b_mat = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    v_mat = 0.5 * (b_mat + b_mat.conj().T)
    stencil = _CompactHermitianStencil(h_mat, v_mat)
    original_k = (0.11, 0.22, 0.33)
    stencil.k_frac = original_k

    def set_k(k):
        stencil.k_frac = tuple(k)

    stencil.set_k_frac = set_k
    omega = np.linspace(0.1, 1.5, 10)
    k_points = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)]
    weights = np.array([0.25, 0.75])
    real_compute = extractor.compute_kubo_optical_conductivity
    calls = []

    def spy(st, **kwargs):
        result = real_compute(st, **kwargs)
        calls.append((tuple(st.k_frac), kwargs, result))
        return result

    monkeypatch.setattr(extractor, "compute_kubo_optical_conductivity", spy)
    result = evaluate_multik_batched_kubo_optics(
        stencil,
        omega_eV=omega,
        fermi_eV=0.0,
        k_points=k_points,
        k_weights=weights,
        n_subbatches=3,
        probes_per_subbatch_per_k=1,
        fermi_degree=32,
        n_time_steps=32,
        bounds=stencil.estimate_spectral_bounds(),
        slab_area_A2=25.0,
        slab_thickness_A=20.0,
        refractive_index=3.3,
        backend="cpu",
        dtype="c128",
    )
    assert len(calls) == 6
    assert all(kwargs["dtype"] == "c128" and kwargs["backend"] == "cpu" for _, kwargs, _ in calls)
    assert {k for k, _, _ in calls} == set(k_points)
    assert result["dtype"] == "c128"
    assert result["total_probe_k_evaluations"] == 6
    assert stencil.k_frac == original_k

    expected_batch_sigma = np.zeros((3, omega.size), dtype=np.float64)
    for b_i in range(3):
        for ik in range(2):
            _, _, sub_result = calls[ik * 3 + b_i]
            expected_batch_sigma[b_i] += weights[ik] * sub_result.sigma_re_S_m
    expected_sigma = expected_batch_sigma.mean(axis=0)
    np.testing.assert_array_equal(result["sigma_re_signed_S_m"], expected_sigma)
    np.testing.assert_array_equal(
        result["batch_alpha_signed_cm1"],
        expected_batch_sigma * (extractor.ALPHA_FROM_SIGMA_CM1 / 3.3),
    )
    np.testing.assert_array_equal(
        result["sheet_conductance_S"], expected_sigma * 20.0e-10
    )


def test_multik_restores_k_even_when_kubo_evaluation_raises(monkeypatch):
    stencil = SimpleNamespace(k_frac=(0.1, 0.2, 0.3))

    def set_k(k):
        stencil.k_frac = tuple(k)

    stencil.set_k_frac = set_k

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic solver failure")

    monkeypatch.setattr(extractor, "compute_kubo_optical_conductivity", fail)
    with pytest.raises(RuntimeError, match="synthetic solver failure"):
        evaluate_multik_batched_kubo_optics(
            stencil,
            omega_eV=np.array([0.1, 0.2]),
            fermi_eV=0.0,
            k_points=[(0.5, 0.0, 0.0)],
            k_weights=[1.0],
            n_subbatches=2,
            slab_area_A2=25.0,
            slab_thickness_A=20.0,
            refractive_index=3.3,
            backend="cpu",
        )
    assert stencil.k_frac == (0.1, 0.2, 0.3)


def test_end_to_end_shuffled_and_partial_resume_invariance(wave2, monkeypatch, tmp_path):
    """Prove canonical, shuffled non-nominal order, and partial checkpoint resume yield identical results."""
    for env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(env_k, "1")
    hgte_only = [
        {
            "material": "HgTe",
            "lattice": "zincblende",
            "repeat": (4, 4, 4),
            "core_diameter_nm": 2.1,
            "nominal_neck_ratio": 0.50,
            "dot_shape": "truncated_cube",
            "vacuum_z_nm": 0.45,
            "ef_window_eV": (-0.30, 0.30),
            "refractive_index": 3.3,
        }
    ]
    monkeypatch.setattr(wave2, "_atomistic_material_baselines", lambda _smoke: hgte_only)
    orig_ldos = wave2.compute_region_projected_ldos
    orig_kubo = wave2.evaluate_multik_batched_kubo_optics

    def _fast_smoke_ldos(stencil, reg_masks, **kwargs):
        kwargs["n_moments"] = 128
        kwargs["n_probes"] = 1
        kwargs["lanczos_steps"] = 16
        kwargs["k_points"] = [(0.0, 0.0, 0.0)]
        kwargs["k_weights"] = [1.0]
        return orig_ldos(stencil, reg_masks, **kwargs)

    def _fast_smoke_kubo(stencil, **kwargs):
        kwargs["fermi_degree"] = 16
        kwargs["n_time_steps"] = 8
        kwargs["probes_per_subbatch_per_k"] = 1
        kwargs["k_points"] = [(0.0, 0.0, 0.0)]
        kwargs["k_weights"] = [1.0]
        return orig_kubo(stencil, **kwargs)

    monkeypatch.setattr(wave2, "compute_region_projected_ldos", _fast_smoke_ldos)
    monkeypatch.setattr(wave2, "evaluate_multik_batched_kubo_optics", _fast_smoke_kubo)
    top_sha, case_digests, _, _ = wave2._build_wave2_provenance_digests(smoke=True, backend="cpu")

    # 1. Canonical nominal-first run
    p_canon: dict = {"smoke_mode": True, "provenance_sha256": top_sha}
    f_canon = tmp_path / "canon.json"
    wave2._run_experiment1_atomistic_ablations(
        p_canon,
        f_canon,
        backend="cpu",
        smoke=True,
        cp=None,
        dev_name="CPU",
        case_digests=case_digests,
        shuffle_non_nominal_seed=None,
    )

    # 2. Shuffled non-nominal run (with nominal placed last before planner pins it first)
    p_shuf: dict = {"smoke_mode": True, "provenance_sha256": top_sha}
    f_shuf = tmp_path / "shuf.json"
    wave2._run_experiment1_atomistic_ablations(
        p_shuf,
        f_shuf,
        backend="cpu",
        smoke=True,
        cp=None,
        dev_name="CPU",
        case_digests=case_digests,
        shuffle_non_nominal_seed=91,
    )

    def _strip_timers(d: dict) -> dict:
        return {k: v for k, v in d.items() if k not in ("elapsed_s", "gpu_kernel_ms")}

    m_canon = p_canon["experiment1_gpu_atomistic_ablations"]["materials"]["HgTe"]
    m_shuf = p_shuf["experiment1_gpu_atomistic_ablations"]["materials"]["HgTe"]
    assert m_canon["locked_nominal_reference"] == m_shuf["locked_nominal_reference"]
    assert m_canon["ablation_summary"] == m_shuf["ablation_summary"]
    for cid in m_canon["cases"]:
        assert _strip_timers(m_canon["cases"][cid]["kpm_ldos"]) == _strip_timers(
            m_shuf["cases"][cid]["kpm_ldos"]
        )
        assert _strip_timers(m_canon["cases"][cid]["kubo_optics"]) == _strip_timers(
            m_shuf["cases"][cid]["kubo_optics"]
        )

    # 3. Partial checkpoint resume (keep nominal + 5 non-nominal cases, drop 2 & summary)
    import copy

    p_resume = copy.deepcopy(p_canon)
    res_mat = p_resume["experiment1_gpu_atomistic_ablations"]["materials"]["HgTe"]
    del res_mat["ablation_summary"]
    for drop_cid in (
        "neck_pinched_0p30D",
        "surface_unpassivated_disordered",
    ):
        del res_mat["cases"][drop_cid]

    validate_checkpoint_provenance(
        p_resume,
        expected_provenance_sha256=top_sha,
        expected_smoke_mode=True,
        expected_case_digests=case_digests,
    )
    f_res = tmp_path / "resume.json"
    wave2._run_experiment1_atomistic_ablations(
        p_resume,
        f_res,
        backend="cpu",
        smoke=True,
        cp=None,
        dev_name="CPU",
        case_digests=case_digests,
        shuffle_non_nominal_seed=17,
    )
    m_res = p_resume["experiment1_gpu_atomistic_ablations"]["materials"]["HgTe"]
    assert m_res["ablation_summary"] == m_canon["ablation_summary"]
    for cid in m_canon["cases"]:
        assert _strip_timers(m_res["cases"][cid]["kpm_ldos"]) == _strip_timers(
            m_canon["cases"][cid]["kpm_ldos"]
        )
        assert _strip_timers(m_res["cases"][cid]["kubo_optics"]) == _strip_timers(
            m_canon["cases"][cid]["kubo_optics"]
        )
    # Confirm unpassivated HgTe gap collapse yields subgap_ldos_ratio=None (never a bogus trap ratio!)
    unp_c = m_res["ablation_summary"]["surface_and_disorder_contrasts"]["surface_unpassivated_disordered"]
    assert unp_c["gap_collapsed"] is True
    assert unp_c["subgap_ldos_ratio"] is None


# Wave 3 RC2 counterexamples: keep these extractor/transport checks isolated from
# the slower atomistic ablation end-to-end test above.
@pytest.fixture(scope="module")
def literature_records():
    from kane3d.solvers.literature_envelope_audit import load_literature_records

    path = REPO_ROOT / "benchmarks" / "results" / "quality_maps_and_audit" / "literature_20_extracted.json"
    return {record.paper_id: record for record in load_literature_records(path)}


def _literature_variant(record, replacements=(), **metric_updates):
    import copy
    import json

    variant = copy.deepcopy(record)
    notes = variant.reported_metrics.get("measurement_notes") or ""
    for old, new in replacements:
        assert old in notes
        notes = notes.replace(old, new)
    variant.reported_metrics["measurement_notes"] = notes
    variant.reported_metrics.update(metric_updates)
    return json.loads(json.dumps(variant.to_dict()))


def _claims_by_id(record):
    from kane3d.solvers.literature_envelope_audit import LiteraturePaperRecord, extract_paper_claims

    if not isinstance(record, LiteraturePaperRecord):
        record = LiteraturePaperRecord.from_dict(record)
    return {claim["claim_id"]: claim for claim in extract_paper_claims(record)}


def _evaluate_record(record):
    from kane3d.solvers.literature_envelope_audit import LiteraturePaperRecord, evaluate_pecunia_2025_and_blip

    if not isinstance(record, LiteraturePaperRecord):
        record = LiteraturePaperRecord.from_dict(record)
    return evaluate_pecunia_2025_and_blip(record)


def test_rc2_three_edge_periodic_kirchhoff_precision():
    import numpy as np
    from kane3d.solvers.cqd_superlattice_transport import _solve_linear_kirchhoff_from_log_conductances

    result = _solve_linear_kirchhoff_from_log_conductances(
        n_nodes=3,
        u_idx=np.array([0, 1, 2]),
        v_idx=np.array([1, 2, 0]),
        log_g_bonds=np.log(np.array([1.0, 1.1e-8, 9.9e-9])),
        emf_bonds_V=np.full(3, 1.0e-3),
        e_field_V_per_nm=1.0e-3,
        cell_volume_nm3=3.0,
    )
    assert result["conductivity_S_m"] == pytest.approx(15.63157887, rel=1.0e-9)
    assert result["normalized_kcl_residual"] < 1.0e-12
    assert result["joule_vs_flux_rel_err"] < 1.0e-12


def test_rc2_public_hgte_kirchhoff_and_handoff_audit_negative_controls():
    from dataclasses import replace
    from kane3d.solvers.literature_envelope_audit import _is_transport_report_diagnostically_valid

    report = solve_cqd_superlattice_transport(
        SuperlatticeQualitySpec(
            material="HgTe",
            temperature_K=30.0,
            seed=14,
            size_polydispersity_frac=0.12,
            doping_cm3=3.0e18,
            supercell_shape=(2, 2, 2),
            n_disorder_realizations=1,
        )
    )
    assert report.kirchhoff_normalized_kcl_residual < 1.0e-8
    assert report.kirchhoff_joule_vs_flux_rel_err < 1.0e-8
    assert _is_transport_report_diagnostically_valid(report) is True
    assert report.to_cqd_ir_sim_handoff()["schema_version"] == "kane3d.cqd_ir_sim_handoff.v1.0.0"

    violations = [
        {"kirchhoff_normalized_kcl_residual": 1.0e-3},
        {"kirchhoff_joule_vs_flux_rel_err": 1.0e-2},
        {"validity_flags": ("kirchhoff_kcl_nonconserving",)},
        {"validity_flags": ("kirchhoff_joule_flux_mismatch",)},
    ]
    for changes in violations:
        bad_report = replace(report, **changes)
        assert _is_transport_report_diagnostically_valid(bad_report) is False
        with pytest.raises(ValueError, match="Refusing to export cqd_ir_sim handoff"):
            bad_report.to_cqd_ir_sim_handoff()


def test_rc2_p07_detector_paraphrase_preserves_separate_9nm_80k_claim(literature_records):
    record = _literature_variant(literature_records["P07"], [("compares", "characterizes")])
    claims = _claims_by_id(record)
    detector = claims["P07::detector_primary"]
    assert "compares" not in record["reported_metrics"]["measurement_notes"].lower()
    assert detector["core_diameter_nm_override"] == 9.0
    assert detector["claim_key"]["temperature_K"] == 80.0
    assert detector["core_diameter_nm_override"] != 13.1
    assert claims["P07::transport_primary"]["core_diameter_nm_override"] == 13.1


@pytest.mark.parametrize("room_temp", ["300 K", "RT", "295 K"])
def test_rc2_p17_room_temperature_units_split_gain_eqe(literature_records, room_temp):
    record = _literature_variant(
        literature_records["P17"], [("room temperature", room_temp)]
    )
    claims = _claims_by_id(record)
    primary = claims["P17::detector_primary"]
    gain = claims["P17::gain_eqe_room_temp"]
    assert primary["claim_key"]["temperature_K"] == 200.0
    assert primary["reported_claim_metrics"]["eqe_pct"] is None
    assert gain["claim_key"]["temperature_K"] == (295.0 if room_temp == "295 K" else 300.0)
    assert gain["reported_claim_metrics"]["eqe_pct"] == 1000.0
    assert gain["reported_claim_metrics"]["d_star_jones"] is None


@pytest.mark.parametrize("bias_pair", [("-0.2 V", "-200 mV"), ("-0.15 V", "-150 mV")])
def test_rc2_p20_millivolt_bias_preserves_splicing_controls(literature_records, bias_pair):
    record = _literature_variant(
        literature_records["P20"], [bias_pair, ("-0.1 V", "-100 mV")]
    )
    claims = _claims_by_id(record)
    primary = claims["P20::detector_primary"]
    substudy = claims["P20::substudy_PbS_LDP"]
    assert primary["j_dark_matched_bias"] is False
    assert primary["claim_key"]["bias_V"] == pytest.approx(-0.15)
    assert substudy["claim_key"]["bias_V"] == pytest.approx(-0.1)
    assert substudy["j_dark_matched_bias"] is True
    assert _evaluate_record(record)["spliced_conditions_flag"] is True


@pytest.mark.parametrize("fpa_clause", ["", " for the FPA at 500 mV"])
def test_rc2_p18_fpa_dark_bias_requires_explicit_match(literature_records, fpa_clause):
    record = _literature_variant(
        literature_records["P18"],
        [("for the FPA at room temperature", "for the FPA at room temperature" + fpa_clause)],
    )
    primary = _claims_by_id(record)["P18::detector_primary"]
    evaluation = _evaluate_record(record)
    if fpa_clause:
        assert primary["j_dark_matched_bias"] is True
        assert primary["claim_key"]["bias_V"] == pytest.approx(0.5)
        assert evaluation["d_star_thermal_shot_limit_jones"] is not None
        assert evaluation["d_star_thermal_shot_limit_jones"] > 0.0
    else:
        assert primary["j_dark_matched_bias"] is False
        assert evaluation["d_star_thermal_shot_limit_jones"] is None


def test_rc2_blip_escalation_requires_all_five_matched_conditions(literature_records):
    from dataclasses import replace

    stress = _literature_variant(literature_records["P19"], d_star_jones=1.0e17)
    evaluation = _evaluate_record(stress)
    assert evaluation["detector_classification"] == "MEASURED_NOISE_WITH_METADATA_GAPS"
    assert "DEMONSTRATED_PHYSICAL_BLIP_CONFLICT" not in evaluation["risk_flags"]
    assert "CONDITIONAL_BLIP_SENSITIVITY_CAVEAT" in evaluation["risk_flags"]

    base = literature_records["P19"]
    quality = dict(base.reported_quality)
    quality.update(fov_deg=180.0, temperature_K=300.0, bias_V=0.0)
    metrics = dict(base.reported_metrics)
    metrics.update(
        cutoff_um=2.5,
        eqe_pct=50.0,
        d_star_jones=1.0e17,
        measurement_notes=(
            "Measured cutoff 2.5 um. FOV 180 degrees at 300 K under 0 V. "
            "Primary EQE 50%. Explicit measured noise bandwidth 1 Hz."
        ),
    )
    matched = replace(
        base,
        paper_id="SYNTH_BLIP",
        title="Synthetic PbS detector with matched conditions",
        reported_quality=quality,
        reported_metrics=metrics,
        omitted_quality_knobs=tuple(
            knob for knob in base.omitted_quality_knobs if knob != "noise_bandwidth_hz"
        ),
    )
    evaluation = _evaluate_record(matched)
    assert evaluation["missing_metadata_knobs"] == []
    assert evaluation["exceeds_unity_qe_blip"] is True
    assert evaluation["detector_classification"] == "DEMONSTRATED_PHYSICAL_BLIP_CONFLICT"


def test_rc2_checked_in_gpu_quality_maps_completeness_and_null_masking():
    import json

    payload = json.loads(
        (REPO_ROOT / "benchmarks" / "results" / "quality_maps_and_audit" / "gpu_quality_ablations_and_maps.json").read_text(
            encoding="utf-8"
        )
    )
    experiment1 = payload["experiment1_gpu_atomistic_ablations"]["materials"]
    cases = [
        (material, case_id, case)
        for material, material_result in experiment1.items()
        for case_id, case in material_result["cases"].items()
    ]
    assert len(cases) == 24
    assert all(case["completed"] is True for _, _, case in cases)
    assert all(case["kubo_optics"]["dtype"] == "c128" for _, _, case in cases)

    platforms = payload["experiment2_quality_phase_diagrams"]["platforms"]
    assert len(platforms) == 3
    total_grid_a_outside = 0
    for platform in platforms.values():
        for grid_name in ("grid_a", "grid_b"):
            grid = platform[grid_name]
            mask = grid["out_of_domain_mask"]
            assert len(mask) == 11
            assert all(isinstance(row, list) and len(row) == 11 for row in mask)
            assert all(type(flag) is bool for row in mask for flag in row)
            if grid_name == "grid_a":
                total_grid_a_outside += sum(sum(row) for row in mask)
                for field, values in grid.items():
                    if field == "out_of_domain_mask" or not isinstance(values, list):
                        continue
                    assert len(values) == 11
                    assert all(isinstance(row, list) and len(row) == 11 for row in values)
                    for i, row in enumerate(values):
                        for j, value in enumerate(row):
                            if mask[i][j]:
                                assert value is None, (field, i, j, value)
    assert total_grid_a_outside == 6
