"""Numerical and release-contract tests for sparse contact-block slicing."""
from __future__ import annotations

import copy
import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy import linalg, sparse as sp

from kane3d.gpu_tb.qd_geometries import build_2d_qdsl_mask, build_single_qd_mask
from kane3d.hamiltonians.layer0_symmetry import (
    CanonicalHoppingTable,
    build_canonical_hopping_table_from_mask,
    check_patch_j_representation_closure,
    wigner_d_bond_frame_batched,
)
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.multiscale.lora_dimer_tb import AtomisticWannierDimerContext
from kane3d.observables.optics import compute_optical_absorption
from kane3d.schema.crystal_contract import RealizedCrystalSpec, certify_hopping_graph
from kane3d.solvers.contact_slicing import (
    ContactBlockSystem,
    ShiftRefusedError,
    SparseHermitianLDL,
    WindowCountCertificate,
    count_eigenvalues_below_shift_cbr,
    solve_contact_slicing,
)


ROOT = Path(__file__).resolve().parents[1]
GATE0_DIR = ROOT / "tests" / "gate0" / "gate0"


def _tiny_hopping_table() -> CanonicalHoppingTable:
    onsite = np.array(
        [
            [[-1.2, 0.1j], [-0.1j, -0.8]],
            [[-0.4, 0.0], [0.0, 0.3]],
            [[0.5, 0.2], [0.2, 0.9]],
            [[1.4, -0.1j], [0.1j, 1.8]],
        ],
        dtype=np.complex128,
    )
    hops = np.array(
        [
            [[0.21, 0.03j], [0.04, -0.17]],
            [[0.13, -0.02], [0.05j, 0.19]],
            [[0.11, 0.01j], [-0.03, 0.16]],
            [[0.07, -0.04j], [0.02j, 0.09]],
        ],
        dtype=np.complex128,
    )
    shifts = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.int32)
    site_offsets = np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.0], [0.2, 0.4, 0.0], [0.3, 0.6, 0.0]])
    src = np.array([0, 0, 1, 2], dtype=np.int32)
    dst = np.array([1, 3, 2, 3], dtype=np.int32)
    return CanonicalHoppingTable(
        lattice="zincblende",
        local_dim=2,
        n_active_atoms=4,
        dimension=8,
        onsite_blocks=onsite,
        src_atoms=src,
        dst_atoms=dst,
        hopping_blocks=hops,
        phase_frac_vectors=site_offsets[dst] - site_offsets[src] + shifts,
        bond_vectors_A=np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),
        cell_shifts=shifts,
    )


def _small_pbse_mask():
    return build_single_qd_mask(
        shape="truncated_cube",
        core_diameter_nm=2.0,
        padding_nm=0.8,
        n=4,
        a_ref_A=6.12,
        lattice="rocksalt",
        truncation_q=0.31,
    )


def _contact_gauge_is_exactly_k_independent() -> None:
    table = _tiny_hopping_table()
    k = np.array([0.173, 0.293, 0.413])
    h0 = table.assemble_contact_gauge_csr((0.0, 0.0, 0.0))
    hk = table.assemble_contact_gauge_csr(k)
    interior = np.array([2, 3, 4, 5])
    delta = hk[interior, :] - h0[interior, :]
    assert delta.nnz == 0 or float(np.max(np.abs(delta.data))) == 0.0
    assert np.array_equal(hk[interior, :].toarray(), h0[interior, :].toarray())

    primitive = table.assemble_csr(k)
    contact = table.assemble_csr(k, gauge="contact")
    assert np.max(np.abs(linalg.eigvalsh(primitive.toarray()) - linalg.eigvalsh(contact.toarray()))) < 1e-12
    herm = contact - contact.conj().T
    assert herm.nnz == 0 or np.max(np.abs(herm.data)) < 1e-15


def test_contact_gauge_interior_rows_and_spectrum() -> None:
    _contact_gauge_is_exactly_k_independent()


@pytest.mark.parametrize("mutation", ["unresolved", "sha", "basis", "neck", "material"])
def test_graph_certificate_rejects_spec_mismatches(mutation: str) -> None:
    mask = _small_pbse_mask()
    mask.metadata["neck_mode"] = "epitaxial_contact"
    card = get_material_card("PbSe")
    spec = RealizedCrystalSpec.from_mask_and_card(mask, card, neck_mode="epitaxial_contact")
    if mutation == "unresolved":
        spec = replace(spec, material_card_id="not_a_material_card")
    elif mutation == "sha":
        spec = replace(spec, card_sha256="0" * 64)
    elif mutation == "basis":
        spec = replace(spec, basis_orbitals_per_atom=10)
    elif mutation == "material":
        # A valid PbS ID cannot launder the unchanged PbSe digest, even with
        # the correct explicit PbSe card supplied by the caller.
        spec = replace(spec, material_card_id="PbS")
    else:
        spec = replace(spec, neck_mode="legacy_cylinder")
    with pytest.raises(ValueError):
        certify_hopping_graph(mask, None if mutation == "unresolved" else get_material_card("PbSe"), spec=spec)


def test_single_qd_truncation_metadata_round_trip() -> None:
    mask = _small_pbse_mask()
    assert mask.metadata["truncation_q"] == pytest.approx(0.31, abs=0.0)
    spec = RealizedCrystalSpec.from_mask_and_card(mask, get_material_card("PbSe"), neck_mode="ligand_gap")
    assert spec.core_shape_and_truncation_q == ("truncated_cube", 0.31)


@pytest.fixture(scope="module")
def dimer_context() -> AtomisticWannierDimerContext:
    return AtomisticWannierDimerContext(n_modes=4)


def test_projected_patch_generators_enforce_cylindrical_closure(dimer_context: AtomisticWannierDimerContext) -> None:
    raw = dimer_context.raw_patch_j_generators
    closed, defect, axial = check_patch_j_representation_closure(raw, bond_direction=(1.0, 0.0, 0.0))
    assert closed is False
    assert defect > 0.1
    assert dimer_context.patch_j_raw_so3_closure_defect == pytest.approx(defect, rel=0.0, abs=1e-14)
    assert dimer_context.patch_j_so3_closed is False

    with pytest.raises(ValueError, match="closure"):
        wigner_d_bond_frame_batched(
            np.array([0.21, -0.37]),
            n_modes=4,
            patch_j_generators=raw,
            require_so3_closure=True,
        )

    assert dimer_context.diagnostics["patch_j_enforced_closure_defect"] == 0.0
    axial_generator = axial[0]
    axial_commutator = axial_generator @ axial_generator - axial_generator @ axial_generator
    assert float(np.linalg.norm(axial_commutator)) == 0.0
    u_4pi = linalg.expm(-4j * np.pi * axial_generator)
    u_2pi = linalg.expm(-2j * np.pi * axial_generator)
    assert np.max(np.abs(u_4pi - np.eye(4))) < 1e-12
    assert np.max(np.abs(u_2pi + np.eye(4))) < 1e-12
    assert np.max(np.abs(linalg.eigvalsh(axial_generator) - np.array([-1.5, -0.5, 0.5, 1.5]))) < 1e-12
    phi1, phi2 = 0.31, -0.47
    u1, u2, u12 = wigner_d_bond_frame_batched(
        np.array([phi1, phi2, phi1 + phi2]),
        n_modes=4,
        patch_j_generators=raw,
        enforce_representation_closure=True,
    )
    assert np.max(np.abs(u1 @ u2 - u12)) < 1e-14
    assert np.max(np.abs(u12.conj().T @ u12 - np.eye(4))) < 1e-14


class _StatefulBrokenCSR(sp.csr_matrix):
    """Return a nonzero operator once, then zero, exposing a broken k response."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe_calls = 0

    def __matmul__(self, other):
        self.probe_calls += 1
        if self.probe_calls == 1:
            return super().__matmul__(other)
        return np.zeros_like(other, dtype=np.complex128)


def test_csr_graph_canonicalizes_duplicate_cancellations() -> None:
    coo = sp.coo_matrix(
        (
            np.array([0.4, -0.4, 0.4, -0.4], dtype=np.complex128),
            (np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])),
        ),
        shape=(20, 20),
    )
    cert = certify_hopping_graph({(0, 0, 0): coo}, basis_orbitals_per_atom=20)
    assert cert.crossing_bond_count == 0
    assert cert.periodic_winding_ranks == (0,)
    assert cert.active_atoms == 1


def test_csr_graph_rejects_operator_that_vanshes_at_nonzero_k() -> None:
    base = sp.coo_matrix(
        (np.array([0.4, 0.4], dtype=np.complex128), (np.array([0, 1]), np.array([1, 0]))), shape=(20, 20)
    ).tocsr()
    broken = _StatefulBrokenCSR(base)
    with pytest.raises(ValueError, match="gauge|null|residual"):
        certify_hopping_graph({(0, 0, 0): broken}, basis_orbitals_per_atom=20)


def _random_unitary(rng: np.random.Generator, n: int) -> np.ndarray:
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases.conj()[None, :]


@pytest.mark.parametrize("multiplet_dim", [2, 4])
def test_intraband_drude_is_invariant_under_degenerate_basis_rotation(multiplet_dim: int) -> None:
    rng = np.random.default_rng(440 + multiplet_dim)
    n = 2 * multiplet_dim
    energies = np.repeat([-0.8, 0.9], multiplet_dim)
    vecs = np.eye(n, dtype=np.complex128)
    v = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    v = 0.5 * (v + v.conj().T)
    rotation = linalg.block_diag(_random_unitary(rng, multiplet_dim), _random_unitary(rng, multiplet_dim))
    rotated_vecs = vecs @ rotation
    omega = np.linspace(0.0, 0.12, 31)
    kwargs = dict(
        fermi_eV=-0.8,
        photon_eV_grid=omega,
        broadening_eV=0.015,
        polarization=(1.0, 0.0, 0.0),
        include_intraband=True,
        degeneracy_tol_eV=1e-7,
    )
    first = compute_optical_absorption(energies, vecs, v, np.zeros_like(v), np.zeros_like(v), **kwargs)
    second = compute_optical_absorption(energies, rotated_vecs, v, np.zeros_like(v), np.zeros_like(v), **kwargs)
    a = first["sigma_intraband_S_m"]
    b = second["sigma_intraband_S_m"]
    assert np.max(a) > 0.0
    assert np.max(np.abs(a - b)) / np.max(np.abs(a)) < 1e-13


def test_sparse_ldl_input_guardrails() -> None:
    with pytest.raises(TypeError):
        SparseHermitianLDL(np.eye(3))
    nonhermitian = sp.csr_matrix(np.array([[1.0, 1.0], [0.0, 2.0]], dtype=np.complex128))
    with pytest.raises(ValueError, match="Hermitian"):
        SparseHermitianLDL(nonhermitian)


def test_streaming_endpoint_enforces_global_hager_rcond() -> None:
    n = 1_001
    diagonal = np.full(n, 2.0)
    diagonal[0] = diagonal[-1] = 1.0
    diagonal += 5e-13
    neumann = sp.diags(
        [np.full(n - 1, -1.0), diagonal, np.full(n - 1, -1.0)],
        [-1, 0, 1],
        format="csr",
        dtype=np.complex128,
    )
    # The tiny diagonal perturbation moves the zero mode away from the shift,
    # but the global 1-norm rcond remains below the safety threshold. Streaming
    # endpoint counts and retained pivot factorizations must refuse identically.
    for keep_factors in (False, True):
        with pytest.raises(ShiftRefusedError, match="rcond|condition|shift"):
            SparseHermitianLDL(neumann, shift_eV=0.0, keep_factors=keep_factors)


def test_sparse_ldl_refuses_exact_pole_and_can_nudge() -> None:
    diagonal = sp.diags([-1.0, 0.0, 1.0], format="csr", dtype=np.complex128)
    with pytest.raises(ShiftRefusedError):
        SparseHermitianLDL(diagonal, shift_eV=0.0)
    system = ContactBlockSystem(
        dimension=3,
        local_dim=1,
        B_indices=np.empty(0, dtype=np.int64),
        I_indices=np.arange(3, dtype=np.int64),
        D_csr=diagonal,
        R_csr=sp.csr_matrix((3, 0), dtype=np.complex128),
        R_H_csr=sp.csr_matrix((0, 3), dtype=np.complex128),
        assemble_H_BB=lambda k: np.empty((0, 0), dtype=np.complex128),
    )
    result = solve_contact_slicing(
        system,
        [(0.0, 0.0, 0.0)],
        (-1.0, 1.0),
        sigma_eV=0.0,
        allow_shift_nudge=True,
    )
    cert = result.certificates[0]
    # V01: endpoints {-1.0, +1.0} lie directly on the requested boundary, so the nudged
    # effective window resolves all 3 roots while requested open-interval coverage stays unresolved.
    assert cert.sliver_root_free_certified is False
    assert cert.count_match is False
    assert cert.found_count == cert.expected_count
    assert cert.nudged_shifts
    assert np.min(np.abs(result.k_results[0].eigenvalues_eV)) == pytest.approx(0.0, abs=1e-13)


def test_sparse_ldl_inertia_and_multi_rhs_match_dense() -> None:
    block = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    matrix = sp.block_diag([block, block, np.array([[2.0]], dtype=np.complex128)], format="csr")
    dense = matrix.toarray()
    rng = np.random.default_rng(912)
    rhs = rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4))
    for shift in (-2.0, -0.5, 0.0, 0.5, 1.7):
        factor = SparseHermitianLDL(matrix, shift_eV=shift)
        expected_negative = int(np.sum(linalg.eigvalsh(dense - shift * np.eye(5)) < 0.0))
        assert factor.n_neg == expected_negative
        solution = factor.solve(rhs)
        relative = np.linalg.norm((dense - shift * np.eye(5)) @ solution - rhs) / np.linalg.norm(rhs)
        assert relative < 1e-13


def test_sparse_ldl_handles_empty_contact_partition() -> None:
    matrix = sp.diags([-1.5, -0.2, 0.4, 1.6], format="csr", dtype=np.complex128)
    system = ContactBlockSystem(
        dimension=4,
        local_dim=1,
        B_indices=np.empty(0, dtype=np.int64),
        I_indices=np.arange(4, dtype=np.int64),
        D_csr=matrix,
        R_csr=sp.csr_matrix((4, 0), dtype=np.complex128),
        R_H_csr=sp.csr_matrix((0, 4), dtype=np.complex128),
        assemble_H_BB=lambda k: np.empty((0, 0), dtype=np.complex128),
    )
    result = solve_contact_slicing(system, [(0.0, 0.0, 0.0)], (-1.0, 1.0), sigma_eV=0.0)
    assert result.contact_dim_B == 0
    assert result.all_counts_match
    assert np.allclose(result.k_results[0].eigenvalues_eV, [-0.2, 0.4], atol=1e-13, rtol=0.0)


def _sample_certificate() -> WindowCountCertificate:
    return WindowCountCertificate(
        window_eV=(-0.6, 0.92),
        k_frac=(0.173, 0.293, 0.0),
        n_below_a=20,
        n_below_b=30,
        expected_count=10,
        found_count=10,
        count_match=True,
        max_residual_eV=2e-10,
        max_orthogonality_defect=3e-11,
        min_shift_rcond=0.02,
        solver_path="sparse_nd_ldlh_cbr",
        peak_rss_mib=100.0,
        interior_dim_I=1000,
        contact_dim_B=20,
    )


def test_window_certificate_round_trip_and_tamper_detection() -> None:
    cert = _sample_certificate()
    assert WindowCountCertificate.from_json(cert.to_json()).to_dict() == cert.to_dict()
    assert WindowCountCertificate.from_dict(cert.to_dict()).certificate_sha256() == cert.certificate_sha256()
    payload = cert.to_dict()
    payload["found_count"] = 9
    with pytest.raises(ValueError, match="SHA-256|digest|count_match"):
        WindowCountCertificate.from_dict(payload)

    # Logical count mismatches are rejected independently of SHA-256 tampering.
    with pytest.raises(ValueError, match="count_match"):
        replace(cert, found_count=9, count_match=True)
    with pytest.raises(ValueError, match="expected_count < 0"):
        replace(cert, expected_count=-1, found_count=0, n_below_a=-1, n_below_b=-1, count_match=True)


def _build_gate0_system(neck: float) -> ContactBlockSystem:
    card = get_material_card("PbSe")
    mask = build_2d_qdsl_mask(
        geometry="square_2d",
        n=(4, 4, 4),
        n_dots_xy=(1, 1),
        core_diameter_nm=1.9,
        neck_diameter_nm=neck,
        dot_shape="truncated_cube",
        truncation_q=0.45,
        vacuum_z_nm=0.8,
        vacuum_pores=True,
        a_ref_A=6.12,
        lattice="rocksalt",
    )
    spec = RealizedCrystalSpec.from_mask_and_card(mask, card, neck_mode="epitaxial_contact")
    cert = certify_hopping_graph(
        mask,
        card,
        spec=spec,
        expected_rank=2,
        expected_periodic_winding_ranks=(2,),
        require_vacuum_isolation=True,
    )
    table, _, _ = build_canonical_hopping_table_from_mask(
        mask,
        card,
        passivation_anion_shift_eV=0.0,
        passivation_cation_shift_eV=0.0,
    )
    return ContactBlockSystem.from_table_and_certificate(table, cert, mask=mask, n_occ=spec.n_occ)


@pytest.fixture(scope="module")
def gate0_results() -> dict[str, ContactBlockSystem | object]:
    mesh = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.173, 0.293, 0.0)]
    output: dict[str, object] = {}
    for neck in (0.5, 1.0):
        system = _build_gate0_system(neck)
        output[str(neck)] = (system, solve_contact_slicing(system, mesh, (-0.60, 0.92), sigma_eV=0.16))
    base = _build_gate0_system(1.0)
    contact_identity = np.eye(base.contact_dim, dtype=np.complex128)
    challenged = replace(
        base,
        assemble_H_BB=lambda k: base.assemble_H_BB(k) + 0.05 * contact_identity,
    )
    output["challenge"] = (
        challenged,
        solve_contact_slicing(challenged, [(0.223, 0.109, 0.0)], (-0.60, 0.92), sigma_eV=0.16),
    )
    return output


def _assert_certificate(cert: WindowCountCertificate) -> None:
    assert cert.count_match is True
    assert cert.found_count == cert.expected_count
    assert cert.max_residual_eV < 1e-8
    assert cert.max_orthogonality_defect < 1e-8
    assert cert.min_shift_rcond >= 1e-12


def test_gate0_all_78_roots_and_occupation_edges(gate0_results) -> None:
    total_roots = 0
    expected_totals = {"0.5": 40, "1.0": 30, "challenge": 8}
    for key, (system, result) in gate0_results.items():
        prefix = "challenge/" if key == "challenge" else ""
        suffix = "1.0" if key == "challenge" else key
        refs = sorted(GATE0_DIR.glob(f"{prefix}ref{suffix}_*.npy"))
        assert len(refs) == len(result.k_results)
        for index, (ref_path, kresult) in enumerate(zip(refs, result.k_results), start=1):
            assert ref_path.name == f"ref{suffix}_{index}.npy"
            reference = np.load(ref_path, allow_pickle=False)
            expected = reference[(reference > -0.60) & (reference < 0.92)]
            found = np.sort(kresult.eigenvalues_eV)
            assert found.shape == expected.shape
            assert np.max(np.abs(found - expected), initial=0.0) < 1e-12
            n_occ = int(system.n_occ)
            assert kresult.edge_eigenvalues_eV is not None
            assert np.max(np.abs(np.asarray(kresult.edge_eigenvalues_eV) - reference[n_occ - 1 : n_occ + 1])) < 1e-12
            _assert_certificate(kresult.certificate)
            total_roots += int(found.size)
        assert sum(kr.certificate.found_count for kr in result.k_results) == expected_totals[key]
    assert total_roots == 78


def _build_kalesaki_case(n: int, core: float, neck: float, window: tuple[float, float]):
    card = get_material_card("PbSe")
    mask = build_2d_qdsl_mask(
        geometry="square_2d",
        n=n,
        n_dots_xy=(1, 1),
        core_diameter_nm=core,
        neck_diameter_nm=neck,
        dot_shape="truncated_cube",
        truncation_q=0.45,
        vacuum_z_nm=1.0,
        vacuum_pores=True,
        a_ref_A=6.12,
        lattice="rocksalt",
    )
    pitch_nm = 0.1 * mask.repeat[0] * mask.a_ref_A
    spec = RealizedCrystalSpec.from_mask_and_card(mask, card, neck_mode="epitaxial_contact")
    cert = certify_hopping_graph(
        mask,
        card,
        spec=spec,
        expected_rank=2,
        expected_periodic_winding_ranks=(2,),
        require_vacuum_isolation=True,
        vacuum_axis=2,
    )
    assert cert.periodic_winding_ranks == (2,)
    assert cert.vacuum_axis_rank == 0
    assert cert.gauged_bloch_null_residual < 1e-12
    table, _, _ = build_canonical_hopping_table_from_mask(
        mask,
        card,
        passivation_anion_shift_eV=0.0,
        passivation_cation_shift_eV=0.0,
    )
    system = ContactBlockSystem.from_table_and_certificate(table, cert, mask=mask, n_occ=spec.n_occ)
    kpoints = [(0.0, 0.0, 0.0), (0.25, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0)]
    result = solve_contact_slicing(system, kpoints, window, sigma_eV=None)
    return mask, cert, system, result, pitch_nm


@pytest.fixture(scope="module")
def kalesaki_results():
    return {
        7: _build_kalesaki_case(7, 3.72, 1.50, (-0.305, 0.575)),
        8: _build_kalesaki_case(8, 4.32, 1.70, (-0.285, 0.560)),
    }


def _direct_gap(kresult) -> float:
    assert kresult.edge_eigenvalues_eV is not None
    return float(kresult.edge_eigenvalues_eV[1] - kresult.edge_eigenvalues_eV[0])


def _assert_kramers_edge(kresult) -> None:
    assert kresult.edge_eigenvalues_eV is not None
    values = np.sort(kresult.eigenvalues_eV)
    for edge in kresult.edge_eigenvalues_eV:
        nearest = np.argsort(np.abs(values - edge))[:2]
        assert abs(values[nearest[1]] - values[nearest[0]]) < 1e-11


def test_kalesaki_square_slabs_counts_and_parity_reversal(kalesaki_results) -> None:
    for n, (mask, cert, system, result, pitch_nm) in kalesaki_results.items():
        expected_pitch = 4.284 if n == 7 else 4.896
        assert pitch_nm == pytest.approx(expected_pitch, abs=1e-12)
        assert result.interior_dim_I == system.interior_dim
        assert result.all_counts_match is True
        assert result.max_residual_eV < 1e-8
        assert result.max_orthogonality_defect < 1e-8
        for kresult in result.k_results:
            _assert_certificate(kresult.certificate)
        gamma, intermediate, xpoint, mpoint = result.k_results
        gap_gamma, gap_m = _direct_gap(gamma), _direct_gap(mpoint)
        vbm_gamma, cbm_gamma = gamma.edge_eigenvalues_eV
        vbm_m, cbm_m = mpoint.edge_eigenvalues_eV
        valley_splitting = min(
            abs(vbm_gamma - vbm_m),
            abs(cbm_gamma - cbm_m),
            abs(vbm_gamma - xpoint.edge_eigenvalues_eV[0]),
            abs(cbm_gamma - xpoint.edge_eigenvalues_eV[1]),
        )
        assert valley_splitting > 5e-3
        _assert_kramers_edge(gamma)
        _assert_kramers_edge(mpoint)
        if n == 7:
            assert gap_m < 0.72
            assert gap_gamma > 0.84
            assert gap_m < gap_gamma
            assert vbm_m > vbm_gamma
            assert cbm_m < cbm_gamma
        else:
            assert gap_gamma < 0.69
            assert gap_m > 0.77
            assert gap_gamma < gap_m
            assert vbm_gamma > vbm_m
            assert cbm_gamma < cbm_m


def test_large_interior_automatically_routes_to_chebfd() -> None:
    n_interior = 100_020
    n_contact = 20
    analytic = np.array([-0.32, -0.23, -0.11, 0.02, 0.13, 0.24, 0.31, 0.39])
    interior_values = np.full(n_interior, 5.0, dtype=np.float64)
    interior_values[: analytic.size] = analytic
    d = sp.diags(interior_values, format="csr", dtype=np.complex128)
    r = sp.csr_matrix((n_interior, n_contact), dtype=np.complex128)
    system = ContactBlockSystem(
        dimension=n_interior + n_contact,
        local_dim=2,
        B_indices=np.arange(n_interior, n_interior + n_contact, dtype=np.int64),
        I_indices=np.arange(n_interior, dtype=np.int64),
        D_csr=d,
        R_csr=r,
        R_H_csr=r.conj().T.tocsr(),
        assemble_H_BB=lambda k: -5.0 * np.eye(n_contact, dtype=np.complex128),
    )
    result = solve_contact_slicing(
        system,
        [(0.0, 0.0, 0.0)],
        (-0.4, 0.4),
        chebfd_subspace_dim=16,
        chebfd_poly_degree=140,
        strict=False,
    )
    assert system.interior_dim == 100_020 > 10**5
    assert result.solver_path == "chebfd_ofrr_handoff"
    assert result.certificates[0].solver_path == "chebfd_ofrr_handoff"
    found = np.sort(result.k_results[0].eigenvalues_eV)
    assert found.shape == analytic.shape
    assert np.max(np.abs(found - analytic)) < 1e-10
    assert result.max_residual_eV < 1e-8
    assert result.certificates[0].count_match is False
    assert result.certificates[0].expected_count == -1
    assert result.all_counts_match is False
    with pytest.raises(RuntimeError, match="inertia|completeness"):
        solve_contact_slicing(
            system,
            [(0.0, 0.0, 0.0)],
            (-0.4, 0.4),
            chebfd_subspace_dim=16,
            chebfd_poly_degree=140,
            strict=True,
        )

    # Exact missed-root regression: the degree-2 filter sees only the -5 root
    # and must never certify the isolated zero eigenvalue as complete.
    n_missed = 100_001
    missed_values = np.full(n_missed, 5.0)
    missed_values[0], missed_values[1] = 0.0, -5.0
    missed_system = ContactBlockSystem(
        dimension=n_missed,
        local_dim=1,
        B_indices=np.empty(0, dtype=np.int64),
        I_indices=np.arange(n_missed, dtype=np.int64),
        D_csr=sp.diags(missed_values, format="csr", dtype=np.complex128),
        R_csr=sp.csr_matrix((n_missed, 0), dtype=np.complex128),
        R_H_csr=sp.csr_matrix((0, n_missed), dtype=np.complex128),
        assemble_H_BB=lambda k: np.empty((0, 0), dtype=np.complex128),
    )
    missed = solve_contact_slicing(
        missed_system,
        [(0.0, 0.0, 0.0)],
        (-0.1, 0.1),
        chebfd_subspace_dim=8,
        chebfd_poly_degree=2,
        strict=False,
    )
    assert missed.certificates[0].count_match is False
    assert missed.certificates[0].expected_count == -1
    assert missed.certificates[0].found_count < 1
    with pytest.raises(RuntimeError, match="expected=1, found=0|independent_count_mismatch"):
        solve_contact_slicing(
            missed_system,
            [(0.0, 0.0, 0.0)],
            (-0.1, 0.1),
            chebfd_subspace_dim=8,
            chebfd_poly_degree=2,
            strict=True,
            chebfd_independent_expected_counts=[1],
        )


def _energy_config() -> dict:
    return {
        "units": {"length": "nm", "energy": "eV"},
        "material": {"name": "PbSe", "include_nnn": False},
        "geometry": {
            "kind": "square_2d",
            "n": 3,
            "n_dots_xy": [1, 1],
            "core_diameter_nm": 1.5,
            "neck_diameter_nm": 0.8,
            "neck_mode": "epitaxial_contact",
            "dot_shape": "truncated_cube",
            "truncation_q": 0.45,
            "facet_orientation": "[001]",
            "lattice": "rocksalt",
            "a_ref_A": 6.12,
            "padding_nm": 0.6,
            "vacuum_z_nm": 0.8,
        },
        "energy_reference": {"convention": "isolated_dot_midgap"},
        "solver": {"window_eV": [-1.0, 1.0], "sigma_eV": 0.16, "allow_shift_nudge": True},
        "k_path": {
            "set": [
                {"label": "Gamma", "k_frac": [0.0, 0.0, 0.0]},
                {"label": "X", "k_frac": [0.5, 0.0, 0.0]},
            ]
        },
        "refinement_grid_xy": {
            "set": [
                {"label": "Gamma", "k_frac": [0.0, 0.0]},
                {"label": "M", "k_frac": [0.5, 0.5]},
            ]
        },
        "uncertainty": {"model_uncertainty_eV": 0.0},
    }


@pytest.fixture(scope="module")
def energy_outputs(tmp_path_factory):
    import yaml
    from kane3d.cli.main import main as cli_main
    from kane3d.solvers.energy_diagram_mvp import run_energy_diagram_mvp

    base = tmp_path_factory.mktemp("energy-diagram")
    config = _energy_config()
    config_path = base / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    library_dir = base / "library"
    library_result = run_energy_diagram_mvp(config_path, out_dir=library_dir)
    cli_dir = base / "cli"
    rc = cli_main(["energy-diagram", "--config", str(config_path), "--out-dir", str(cli_dir)])
    assert rc == 0
    unresolved_config = copy.deepcopy(config)
    unresolved_config["uncertainty"]["model_uncertainty_eV"] = 10.0
    unresolved = run_energy_diagram_mvp(unresolved_config)
    return library_result, library_dir, cli_dir, unresolved


def _assert_region_partition(region_weights: dict) -> None:
    for section in ("vbm", "cbm"):
        weights = region_weights[section]
        assert weights["core"] + weights["shell"] + weights["neck"] == pytest.approx(1.0, abs=1e-12)
    for section in ("path", "isolated"):
        core = np.asarray(region_weights[section]["core"])
        shell = np.asarray(region_weights[section]["shell"])
        neck = np.asarray(region_weights[section]["neck"])
        assert np.max(np.abs(core + shell + neck - 1.0)) < 1e-12


def test_energy_diagram_library_cli_artifacts_and_json(energy_outputs) -> None:
    result, library_dir, cli_dir, unresolved = energy_outputs
    assert unresolved.gap_status == "gap unresolved"
    for directory in (library_dir, cli_dir):
        for name in (
            "energy_diagram.svg",
            "energy_diagram.pdf",
            "energy_diagram_bands.csv",
            "energy_diagram_result.json",
        ):
            path = directory / name
            assert path.is_file()
            assert path.stat().st_size > 0
        payload = json.loads((directory / "energy_diagram_result.json").read_text(encoding="utf-8"))
        for key in (
            "periodic_spec",
            "isolated_spec",
            "periodic_certificate",
            "isolated_certificate",
            "window_certificates",
            "isolated_window_certificate",
            "isolated_levels_eV",
            "periodic_bands_eV",
            "k_refined_extrema",
            "region_weights",
        ):
            assert key in payload
        assert payload["window_certificates"]
        assert all(cert["count_match"] for cert in payload["window_certificates"])
        _assert_region_partition(payload["region_weights"])
        with (directory / "energy_diagram_bands.csv").open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames == [
                "kind", "k_index", "k_label", "kx_frac", "ky_frac", "kz_frac", "band_index",
                "energy_eV", "raw_energy_eV", "residual_eV", "core_weight", "shell_weight", "neck_weight",
            ]
            assert list(reader)
    assert result.periodic_spec.__class__ is RealizedCrystalSpec
    assert result.window_certificates


def test_energy_diagram_rejects_bad_units_and_missing_shell_offset() -> None:
    from kane3d.solvers.energy_diagram_mvp import run_energy_diagram_mvp

    config = _energy_config()
    config["units"]["energy"] = "J"
    with pytest.raises(ValueError, match="units"):
        run_energy_diagram_mvp(config)
    config = _energy_config()
    del config["units"]
    with pytest.raises(ValueError, match="units"):
        run_energy_diagram_mvp(config)
    config = _energy_config()
    config["geometry"]["shell_thickness_nm"] = 0.3
    with pytest.raises(ValueError, match="band_offset_eV"):
        run_energy_diagram_mvp(config)


def test_mvp_rejects_valence_only_and_empty_windows_failing_closed() -> None:
    from kane3d.solvers.energy_diagram_mvp import run_energy_diagram_mvp

    for window, sigma in (([-1.2, -0.55], -0.8), ([0.12, 0.18], 0.15)):
        config = _energy_config()
        config["solver"]["window_eV"] = window
        config["solver"]["sigma_eV"] = sigma
        with pytest.raises(ValueError, match="window|occupation|VBM|CBM|0 levels"):
            run_energy_diagram_mvp(config)


def test_energy_diagram_shell_material_rank_enforcement_and_provenance(tmp_path) -> None:
    from kane3d.schema.crystal_contract import compute_material_card_sha256
    from kane3d.solvers.energy_diagram_mvp import run_energy_diagram_mvp

    config = _energy_config()
    config["geometry"]["n"] = 4
    config["geometry"].update(
        shell_material="PbS",
        shell_thickness_nm=0.25,
        neck_diameter_nm=0.9,
        band_offset_eV=0.25,
        barrier_eV=0.50,
    )
    result = run_energy_diagram_mvp(config, out_dir=tmp_path / "shell")
    heterostructure = result.metadata["heterostructure"]
    assert heterostructure["shell_material"] == "PbS"
    assert heterostructure["shell_card_sha256"] == compute_material_card_sha256(get_material_card("PbS"))
    assert heterostructure["shell_thickness_nm"] == pytest.approx(0.25)
    assert heterostructure["band_offset_eV"] == pytest.approx(0.25)
    assert heterostructure["barrier_eV"] == pytest.approx(0.50)
    git_commit = result.metadata["provenance"]["git_commit"]
    head_ok = (
        subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        == 0
    )
    if head_ok:
        assert git_commit != "unknown"
        assert len(git_commit) == 40
    else:
        assert git_commit == "unknown"
    assert result.metadata["provenance"]["kane3d_version"] == "1.0.0"
    assert "unused_config_fields" not in result.metadata
    assert result.k_refined_extrema["grid_point_count"] > result.k_refined_extrema["coarse_grid_point_count"]

    # Epitaxial intent requires genuine rank-2 percolation; disconnected dots
    # must fail closed rather than silently degrading to isolated nanocrystals.
    config = _energy_config()
    config["geometry"]["neck_diameter_nm"] = 0.0
    config["geometry"]["neck_mode"] = "epitaxial_contact"
    with pytest.raises(ValueError, match="rank|percolat|connect|component"):
        run_energy_diagram_mvp(config)


def test_energy_diagram_notebook_contract() -> None:
    import ast

    notebook_path = ROOT / "notebooks" / "kane3d_superlattice_energy_diagram.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert isinstance(notebook["cells"], list)
    code_cells = [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]
    assert code_cells, "Expected executable code cells in notebook"
    combined_code = "\n\n".join(code_cells)
    tree = ast.parse(combined_code)
    imported_mvp = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "kane3d.solvers.energy_diagram_mvp"
        and any(alias.name == "run_energy_diagram_mvp" for alias in node.names)
        for node in ast.walk(tree)
    )
    called_mvp = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_energy_diagram_mvp"
        for node in ast.walk(tree)
    )
    assert imported_mvp, "Notebook must import run_energy_diagram_mvp from kane3d.solvers.energy_diagram_mvp"
    assert called_mvp, "Notebook code cell must invoke run_energy_diagram_mvp(...)"


def test_sparse_ldl_handles_disconnected_multicomponent_and_diagonal_interiors() -> None:
    rng = np.random.default_rng(2026)
    diagonal_480 = np.linspace(-1.0, 1.0, 480)
    fac_480 = SparseHermitianLDL(
        sp.diags(diagonal_480, format="csr", dtype=np.complex128),
        shift_eV=0.011,
        keep_factors=False,
    )
    assert fac_480.max_front_dofs == 1
    assert fac_480.n_neg == int(np.sum(diagonal_480 < 0.011))

    # A dense 64x64 clique encoded sparsely still needs a 64-DOF front; the
    # resource ceiling must reject it before attempting that dense allocation.
    clique = sp.csr_matrix(np.ones((64, 64), dtype=np.complex128))
    with pytest.raises(ValueError, match="max_front_dofs_limit|dense allocation"):
        SparseHermitianLDL(clique, shift_eV=0.0, max_front_dofs_limit=32)

    # 1. Two disconnected 120x120 tridiagonal blocks coupled to a 4-orbital boundary R
    t = sp.diags(
        [np.ones(119) * (0.25 + 0.05j), np.linspace(-2.0, 2.0, 120), np.ones(119) * (0.25 - 0.05j)],
        [-1, 0, 1],
        format="csr",
        dtype=np.complex128,
    )
    D_two = sp.block_diag([t, t], format="csr")
    R_dense = rng.normal(size=(240, 4)) + 1j * rng.normal(size=(240, 4))
    R_csr = sp.csr_matrix(R_dense)
    shift = 0.07
    fac = SparseHermitianLDL(D_two, shift_eV=shift, leaf_max_dofs=150, coupling_R=R_csr, keep_factors=True)
    D_dense = D_two.toarray() - shift * np.eye(240)
    assert fac.n_neg == int(np.sum(linalg.eigvalsh(D_dense) < 0.0))
    rhs = rng.normal(size=(240, 3)) + 1j * rng.normal(size=(240, 3))
    sol = fac.solve(rhs)
    assert np.linalg.norm(D_dense @ sol - rhs) / np.linalg.norm(rhs) < 1e-13
    V_ref = R_dense.conj().T @ linalg.solve(D_dense, R_dense)
    assert fac.schur_V is not None
    assert np.max(np.abs(fac.schur_V - V_ref)) < 1e-12

    # 2. 2000-DOF diagonal matrix (2000 single-vertex components) must not hit RecursionError
    diag_vals = np.linspace(-3.0, 3.0, 2000)
    D_diag = sp.diags(diag_vals, format="csr", dtype=np.complex128)
    fac_diag = SparseHermitianLDL(D_diag, shift_eV=0.011, leaf_max_dofs=200, keep_factors=True)
    assert fac_diag.n_neg == int(np.sum(diag_vals < 0.011))
    b_vec = rng.normal(size=2000) + 1j * rng.normal(size=2000)
    x_vec = fac_diag.solve(b_vec)
    assert np.linalg.norm((diag_vals - 0.011) * x_vec - b_vec) / np.linalg.norm(b_vec) < 1e-13


def test_ofrr_polish_eliminates_complex_gram_error() -> None:
    from kane3d.solvers.contact_slicing import _ofrr_polish_c128

    H = np.diag(np.array([-1.0, 0.5, 2.0, 3.5], dtype=np.complex128))
    U = np.zeros((4, 2), dtype=np.complex128)
    U[0, 0] = 1.0
    U[0, 1] = 1e-5j
    U[1, 1] = 1.0
    evals, U_pol, res, orth = _ofrr_polish_c128(lambda X: H @ X, U)
    assert np.allclose(evals, [-1.0, 0.5], atol=1e-14)
    assert float(np.max(res)) < 1e-14
    assert orth < 1e-14


def test_cli_energy_diagram_empty_certificates_fails_closed() -> None:
    from kane3d.cli.main import _energy_diagram_artifact_paths, _energy_diagram_count_matches

    assert _energy_diagram_count_matches({"gap_status": "resolved"}) == []
    paths = _energy_diagram_artifact_paths(
        {
            "artifacts": {
                "energy_diagram.pdf": "/tmp/a.pdf",
                "energy_diagram_config.yaml": "/tmp/a.yaml",
            }
        }
    )
    assert "/tmp/a.pdf" in paths and "/tmp/a.yaml" in paths


def test_round2_p0_coupled_woodbury_conditioning_refuses_false_certificate() -> None:
    H = np.array(
        [
            [1.3883786791423036, 0.6299258575761434],
            [0.6299258575761434, 0.28580573297781714],
        ],
        dtype=np.complex128,
    )
    system = ContactBlockSystem.from_callable(
        lambda k: sp.csr_matrix(H),
        contact_orbital_indices_B=[1],
        interior_orbital_indices_I=[0],
        verify_k_probe=None,
    )
    k_points = [(0.0, 0.0, 0.0)]

    with pytest.raises(ShiftRefusedError) as exc:
        count_eigenvalues_below_shift_cbr(
            system, k_points, shift_eV=0.0, allow_shift_nudge=False
        )
    assert exc.value.rcond < 1e-12

    for sigma in (0.25, 0.0):
        with pytest.raises(ShiftRefusedError) as exc:
            solve_contact_slicing(
                system,
                k_points,
                (0.0, 0.5),
                sigma_eV=sigma,
                allow_shift_nudge=False,
            )
        assert exc.value.rcond < 1e-12

    for sigma in (0.25, 0.0):
        result = solve_contact_slicing(
            system,
            k_points,
            (0.0, 0.5),
            sigma_eV=sigma,
            allow_shift_nudge=True,
        )
        assert result.slice_a is not None
        assert result.slice_a.shift_eV < 0.0
        assert len(result.certificates) == 1
        cert = result.certificates[0]
        assert cert.expected_count == 1
        assert cert.found_count == 1
        # V01: root lies at exact requested lower endpoint 0.0 -> effective window matches, requested sliver unresolved
        assert cert.sliver_root_free_certified is False
        assert cert.count_match is False
        assert result.k_results[0].eigenvalues_eV.size == 1
        assert result.k_results[0].eigenvalues_eV[0] == pytest.approx(
            linalg.eigvalsh(H)[0], abs=1e-12
        )


def test_round2_p1_unconverged_coarse_k_grid_fails_closed() -> None:
    from kane3d.solvers.energy_diagram_mvp import run_energy_diagram_mvp

    config = _energy_config()
    config["refinement_grid_xy"] = {"set": [{"label": "Gamma", "k_frac": [0.0, 0.0]}]}
    config["uncertainty"] = {
        "model_uncertainty_eV": 0.0,
        "k_convergence_tol_eV": 0.005,
    }
    res = run_energy_diagram_mvp(config)
    assert res.k_refined_extrema["coarse_to_fine_delta_eV"] > 0.005
    assert res.k_refined_extrema["k_grid_converged"] is False
    assert "k_refinement_unconverged" in res.suspect_state_flags
    assert "gap_unresolved" in res.suspect_state_flags
    assert res.gap_status == "gap unresolved"


def test_round2_p1_zero_and_sublattice_shell_provenance_and_surface_barrier() -> None:
    from kane3d.solvers.energy_diagram_mvp import _build, run_energy_diagram_mvp

    def _assert_zero_shell(result) -> None:
        assert result.metadata["heterostructure"]["periodic_shell_site_count"] == 0
        assert result.metadata["heterostructure"]["isolated_shell_site_count"] == 0
        for section in ("vbm", "cbm"):
            assert result.region_weights[section]["shell"] == 0.0
        for section in ("path", "isolated"):
            shell = np.asarray(result.region_weights[section]["shell"])
            assert np.all(shell == 0.0)

    _assert_zero_shell(run_energy_diagram_mvp(_energy_config()))

    def _build_periodic(config):
        geom = config["geometry"]
        common = dict(
            geometry=geom["kind"],
            n=geom["n"],
            core_diameter_nm=geom["core_diameter_nm"],
            shell_thickness_nm=geom["shell_thickness_nm"],
            neck_diameter_nm=geom["neck_diameter_nm"],
            neck_mode=geom["neck_mode"],
            max_meniscus_gap_uc=geom.get("max_meniscus_gap_uc", 1.0),
            vacuum_pores=geom.get("vacuum_pores", True),
            a_ref_A=geom["a_ref_A"],
            lattice=geom["lattice"],
            mark_surface_sites=geom.get("mark_surface_sites", True),
            min_coordination=geom.get("min_coordination", 1),
            interdiffusion_nm=geom.get("interdiffusion_nm", 0.0),
            seed=geom.get("seed", 0),
            dot_shape=geom["dot_shape"],
            truncation_q=geom.get("truncation_q", 0.45),
            buckling_nm=geom.get("buckling_nm", 0.0),
            honeycomb_cell=geom.get("honeycomb_cell", "orthorhombic_4dot"),
            n_dots_xy=geom.get("n_dots_xy"),
            vacuum_z_nm=geom["vacuum_z_nm"],
            facet_orientation=geom["facet_orientation"],
        )
        mask = build_2d_qdsl_mask(**common)
        raw_common = dict(common, mark_surface_sites=False)
        raw_mask = build_2d_qdsl_mask(**raw_common)
        return _build(
            mask, raw_mask, get_material_card(config["material"]["name"]),
            config, isolated=False,
        )

    config = _energy_config()
    config["geometry"].update(
        shell_thickness_nm=1e-6,
        shell_material="PbS",
        band_offset_eV=0.45,
        barrier_eV=0.0,
    )
    tiny_parts = _build_periodic(config)[2]
    assert int(np.sum(tiny_parts[3])) == 0
    tiny_system = _build_periodic(config)[3]
    tiny_result = run_energy_diagram_mvp(config)
    _assert_zero_shell(tiny_result)

    config["geometry"]["shell_thickness_nm"] = 0.0
    zero_parts = _build_periodic(config)[2]
    zero_system = _build_periodic(config)[3]
    for a, b in zip(
        (tiny_system.D_csr, tiny_system.R_csr),
        (zero_system.D_csr, zero_system.R_csr),
    ):
        assert (a != b).nnz == 0
    assert np.array_equal(
        tiny_system.assemble_H_BB([0, 0, 0]),
        zero_system.assemble_H_BB([0, 0, 0]),
    )
    assert int(np.sum(zero_parts[3])) == 0

    config["geometry"].update(mark_surface_sites=False, barrier_eV=0.5)
    low_parts = _build_periodic(config)[2]
    low_system = _build_periodic(config)[3]
    config["geometry"]["barrier_eV"] = 2.0
    high_system = _build_periodic(config)[3]
    surface_orbitals = np.repeat(low_parts[4], low_system.local_dim)
    surface_orbitals = surface_orbitals.astype(bool)

    def _full_hamiltonian(system):
        full = np.zeros((system.dimension, system.dimension), dtype=np.complex128)
        full[np.ix_(system.I_indices, system.I_indices)] = system.D_csr.toarray()
        full[np.ix_(system.I_indices, system.B_indices)] = system.R_csr.toarray()
        full[np.ix_(system.B_indices, system.I_indices)] = system.R_H_csr.toarray()
        full[np.ix_(system.B_indices, system.B_indices)] = system.assemble_H_BB([0, 0, 0])
        return full

    low_H = _full_hamiltonian(low_system)
    high_H = _full_hamiltonian(high_system)
    delta = high_H - low_H
    expected_delta = np.zeros_like(delta)
    expected_delta[np.ix_(surface_orbitals, surface_orbitals)] = 1.5 * np.eye(
        int(np.sum(surface_orbitals))
    )
    assert surface_orbitals.any()
    assert np.array_equal(delta, expected_delta)

    config["geometry"].update(mark_surface_sites=True, barrier_eV=2.0)
    marked_system = _build_periodic(config)[3]
    assert np.max(np.abs(_full_hamiltonian(marked_system) - high_H)) < 1e-13


def test_round2_p1_explicit_stored_zeros_eliminated_before_nested_dissection() -> None:
    from kane3d.solvers.contact_slicing import NestedDissectionSymbolic

    diagonal = np.linspace(-2.0, 3.0, 480)
    D_diag = sp.diags(diagonal, format="csr", dtype=np.complex128)
    D_with_explicit_zeros = sp.coo_matrix(
        (
            np.ones(480 * 480, dtype=np.complex128),
            (np.repeat(np.arange(480), 480), np.tile(np.arange(480), 480)),
        ),
        shape=(480, 480),
    ).tocsr()
    D_with_explicit_zeros.data[:] = D_diag.toarray().ravel()
    assert D_diag.nnz == 480
    assert D_with_explicit_zeros.nnz == 480 * 480
    assert np.count_nonzero(D_with_explicit_zeros.data) == 480
    assert (D_diag != D_with_explicit_zeros).nnz == 0

    symbolic_diag = NestedDissectionSymbolic.build(
        D_diag, leaf_max_dofs=32, block_size=1
    )
    symbolic_zeros = NestedDissectionSymbolic.build(
        D_with_explicit_zeros, leaf_max_dofs=32, block_size=1
    )
    assert symbolic_diag.max_front_dofs == 1
    assert symbolic_zeros.max_front_dofs == 1

    system = ContactBlockSystem(
        dimension=482,
        local_dim=20,
        B_indices=np.array([480, 481], dtype=np.int64),
        I_indices=np.arange(480, dtype=np.int64),
        D_csr=D_with_explicit_zeros,
        R_csr=sp.csr_matrix((480, 2), dtype=np.complex128),
        R_H_csr=sp.csr_matrix((2, 480), dtype=np.complex128),
        assemble_H_BB=lambda k: np.zeros((2, 2), dtype=np.complex128),
        coords_I=None,
        leaf_max_dofs=32,
    )
    assert system.get_symbolic().max_front_dofs == 1

    shift = 0.011
    fac_diag = SparseHermitianLDL(
        D_diag, shift_eV=shift, leaf_max_dofs=32, keep_factors=True
    )
    fac_zeros = SparseHermitianLDL(
        D_with_explicit_zeros, shift_eV=shift, leaf_max_dofs=32, keep_factors=True
    )
    assert fac_diag.max_front_dofs == fac_zeros.max_front_dofs == 1
    assert fac_diag.n_neg == fac_zeros.n_neg == int(np.sum(diagonal < shift))
    assert fac_diag.n_zero == fac_zeros.n_zero == 0
    assert fac_diag.n_pos == fac_zeros.n_pos == int(np.sum(diagonal > shift))
    rng = np.random.default_rng(2026)
    rhs = rng.normal(size=(480, 3)) + 1j * rng.normal(size=(480, 3))
    assert np.array_equal(fac_diag.solve(rhs), fac_zeros.solve(rhs))


def test_round3_p0_schur_norm_scaled_pivot_and_nullspace_conditioning() -> None:
    H = np.array(
        [
            [1.0, 0.4999999999999999, 0.5, 0.0],
            [0.4999999999999999, 1.0, 1.0, 0.0],
            [0.5, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.125],
        ],
        dtype=np.complex128,
    )
    sys = ContactBlockSystem(
        dimension=4,
        local_dim=1,
        I_indices=np.array([0], dtype=np.int64),
        B_indices=np.array([1, 2, 3], dtype=np.int64),
        D_csr=sp.csr_matrix(H[:1, :1]),
        R_csr=sp.csr_matrix(H[:1, 1:]),
        R_H_csr=sp.csr_matrix(H[1:, :1]),
        assemble_H_BB=lambda k: H[1:, 1:],
        coords_I=None,
    )
    k = [(0.0, 0.0, 0.0)]
    with pytest.raises(ShiftRefusedError) as exc:
        count_eigenvalues_below_shift_cbr(sys, k, 0.0, allow_shift_nudge=False)
    assert exc.value.rcond < 1e-12

    for compute_band_edges in (False, True):
        with pytest.raises(ShiftRefusedError) as exc:
            solve_contact_slicing(
                sys,
                k,
                (-0.25, 0.0),
                sigma_eV=-0.125,
                allow_shift_nudge=False,
                compute_band_edges=compute_band_edges,
            )
        assert exc.value.rcond < 1e-12

    # The local Schur self-rcond is healthy (0.1), but its absolute scale
    # relative to the full Hamiltonian makes the coupled pivot ratio 1e-15.
    amplified = ContactBlockSystem(
        dimension=4,
        local_dim=1,
        I_indices=np.array([0], dtype=np.int64),
        B_indices=np.array([1, 2, 3], dtype=np.int64),
        D_csr=sp.csr_matrix(np.array([[1e10]], dtype=np.complex128)),
        R_csr=sp.csr_matrix(np.array([[0.0, 0.0, 0.0]], dtype=np.complex128)),
        R_H_csr=sp.csr_matrix(np.zeros((3, 1), dtype=np.complex128)),
        assemble_H_BB=lambda k: np.diag([1e-5, -1e-5, 1e-4]).astype(
            np.complex128
        ),
        coords_I=None,
    )
    assert amplified.contact_dim == 3
    assert amplified.assemble_H_BB(k[0]).shape == (3, 3)
    with pytest.raises(ShiftRefusedError) as exc:
        solve_contact_slicing(
            amplified,
            k,
            (-0.25, 0.0),
            sigma_eV=0.0,
            allow_shift_nudge=False,
            compute_band_edges=False,
        )
    assert exc.value.stage == "full_woodbury"
    assert exc.value.rcond < 1e-12


def test_round3_p0_interior_front_zhetrf_and_graded_singular_guard() -> None:
    from kane3d.solvers.contact_slicing import factor_hermitian_dense_ldl

    B = 4.0 * np.eye(70, dtype=np.complex128) + 0.03125 * (
        np.ones((70, 70), dtype=np.complex128)
        - np.eye(70, dtype=np.complex128)
    )
    B[35, :] = B[0, :]
    B[:, 35] = B[:, 0]
    B[35, 35] = B[0, 0]

    nullvector = np.zeros(70, dtype=np.complex128)
    nullvector[0] = 1.0
    nullvector[35] = -1.0
    assert np.linalg.norm(B @ nullvector, ord=np.inf) == 0.0
    hetrf = linalg.lapack.get_lapack_funcs("hetrf", (B,))
    _, _, info = hetrf(B, lower=1)
    assert info == 36

    # A leading 1e9 front must not mask the singular 70x70 interior front.
    A1 = sp.block_diag(
        [sp.csr_matrix([[1e9 + 0.0j]]), sp.csr_matrix(B)], format="csr"
    )
    with pytest.raises(ShiftRefusedError) as exc:
        SparseHermitianLDL(A1, shift_eV=0.0, rcond_min=1e-12)
    assert exc.value.stage == "interior"

    # A graded diagonal must not hide exact singularity at either solver.
    B2 = B.copy()
    B2[69, 69] = 1e9
    B2[35, :] = B2[0, :]
    B2[:, 35] = B2[:, 0]
    B2[35, 35] = B2[0, 0]
    assert np.linalg.norm(B2 @ nullvector, ord=np.inf) == 0.0
    with pytest.raises(ShiftRefusedError):
        SparseHermitianLDL(sp.csr_matrix(B2), shift_eV=0.0, rcond_min=1e-12)
    with pytest.raises(ShiftRefusedError):
        factor_hermitian_dense_ldl(B2, shift_eV=0.0, rcond_min=1e-12)

    # zhetrf succeeds here, but the graded matrix remains badly conditioned.
    B3 = B2.copy()
    B3[35, 35] += 1e-13
    _, _, info = hetrf(B3, lower=1)
    assert info == 0
    with pytest.raises(ShiftRefusedError):
        SparseHermitianLDL(sp.csr_matrix(B3), shift_eV=0.0, rcond_min=1e-12)

