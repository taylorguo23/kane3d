"""Unit & mathematical verification tests for Milestone R1 Full-BZ Lipschitz Bracketing and kernels."""
from __future__ import annotations

import math
import numpy as np
from scipy import sparse as sp

from kane3d.solvers.bz_lipschitz import (
    bracket_full_bz_band_edges,
    compute_tight_binding_lipschitz_bound,
)


def test_r1_full_bz_lipschitz_catches_off_wedge_anisotropic_crossing():
    """Verify full-BZ branch-and-bound catches an off-wedge gap minimum at (0, 1/6) with zero wedge assumption.

    Mirrors the v2.9 anisotropic band-crossing counterexample where symmetric-wedge sampling
    (Gamma, X, M) misses a sharp off-wedge minimum at k_y = 1/6.
    """
    # Construct exact 2x2 Hermitian Bloch Hamiltonian H(kx, ky) whose gap vanishes at (0, 1/6):
    # H(k) = [d(k), 0.05; 0.05, -d(k)] with d(k) = 0.5*(1 - cos(2*pi*kx)) + 0.5*(1 - cos(2*pi*(ky - 1/6)))
    # Minimal direct gap = 0.10 eV at (0, 1/6), whereas at Gamma=(0,0) gap ~ 0.51 eV, X=(0.5,0) gap ~ 2.5 eV!
    def _eval(kf):
        kx, ky, _ = kf
        d = 0.5 * (1.0 - math.cos(2.0 * math.pi * kx)) + 0.5 * (1.0 - math.cos(2.0 * math.pi * (ky - 1.0 / 6.0)))
        e = math.hypot(d, 0.05)
        return (-e, +e)

    # Exact Lipschitz bound: |dE/dk_alpha| <= |dd/dk_alpha| <= pi
    res = bracket_full_bz_band_edges(
        _eval,
        lipschitz_eV_per_frac=(math.pi, math.pi, 0.0),
        active_axes=(True, True, False),
        tol_eV=0.05,
        max_evals=600,
        initial_subdivisions=4,
    )
    assert res.certified_within_tol
    assert abs(res.best_gap_upper_eV - 0.10) < 0.015
    assert res.global_gap_lower_bound_eV <= 0.10 + 1e-9
    assert res.best_gap_upper_eV - res.global_gap_lower_bound_eV <= 0.05 + 1e-9


def test_r1_schur_lipschitz_upper_bound_dominates_spectral_norm():
    rng = np.random.default_rng(2026)
    H1 = sp.csr_matrix(rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16)))
    blocks = {
        (0, 0, 0): sp.eye(16, format="csr", dtype=np.complex128),
        (1, 0, 0): H1,
        (-1, 0, 0): H1.conj().T.tocsr(),
    }
    lx, ly, lz = compute_tight_binding_lipschitz_bound(blocks)
    exact_dH_norm = 2.0 * math.pi * 2.0 * float(np.linalg.svd(H1.toarray(), compute_uv=False)[0])
    assert lx >= exact_dH_norm - 1e-12
    assert ly == 0.0 and lz == 0.0


def test_r1_step5_block_fiedler_order_preserves_sylvester_inertia_and_reduces_front():
    from kane3d.gpu_tb.qd_geometries import build_qdsl_mask
    from kane3d.hamiltonians.layer0_symmetry import build_canonical_hopping_table_from_mask
    from kane3d.hamiltonians.materials_library import get_material_card
    from kane3d.schema.crystal_contract import RealizedCrystalSpec, certify_hopping_graph
    from kane3d.solvers.block_separator import block_fiedler_order
    from kane3d.solvers.contact_slicing import ContactBlockSystem, SparseHermitianLDL

    card = get_material_card("PbSe")
    mask = build_qdsl_mask(
        geometry="square_2d",
        n=(3, 3, 3),
        core_diameter_nm=1.25,
        neck_diameter_nm=0.75,
        dot_shape="truncated_cube",
        truncation_q=0.45,
        neck_mode="epitaxial_contact",
        lattice="rocksalt",
        a_ref_A=float(card.a0_A),
        vacuum_z_nm=0.5,
        mark_surface_sites=True,
    )
    cert = certify_hopping_graph(mask, card, expected_periodic_winding_ranks=[2], require_vacuum_isolation=True)
    spec = RealizedCrystalSpec.from_mask_and_card(mask, card)
    tbl, _, _ = build_canonical_hopping_table_from_mask(mask, card, include_nnn=False)
    cbs = ContactBlockSystem.from_table_and_certificate(tbl, cert, mask=mask, n_occ=spec.n_occ)

    perm, info = block_fiedler_order(cbs.D_csr, block_size=20, return_info=True)
    assert perm.shape == (cbs.interior_dim,)
    assert np.array_equal(np.sort(perm), np.arange(cbs.interior_dim))
    D_p = cbs.D_csr[perm, :][:, perm].tocsr()
    ldl_orig = SparseHermitianLDL(cbs.D_csr, shift_eV=0.16, coords=cbs.coords_I, block_size=20, leaf_max_dofs=240, keep_factors=False)
    ldl_fied = SparseHermitianLDL(D_p, shift_eV=0.16, coords=None, block_size=20, leaf_max_dofs=240, keep_factors=False)
    assert ldl_fied.n_neg == ldl_orig.n_neg
    assert ldl_fied.max_front_dofs <= ldl_orig.max_front_dofs


def test_r1_step5_disjoint_neck_lipschitz_bound_exact_and_tighter():
    from kane3d.gpu_tb.qd_geometries import build_qdsl_mask
    from kane3d.hamiltonians.layer0_symmetry import build_canonical_hopping_table_from_mask
    from kane3d.hamiltonians.materials_library import get_material_card
    from kane3d.solvers.bz_lipschitz import compute_canonical_table_lipschitz_bound

    card = get_material_card("PbSe")
    mask = build_qdsl_mask(
        geometry="square_2d",
        n=(3, 3, 3),
        core_diameter_nm=1.25,
        neck_diameter_nm=0.75,
        dot_shape="truncated_cube",
        truncation_q=0.45,
        neck_mode="epitaxial_contact",
        lattice="rocksalt",
        a_ref_A=float(card.a0_A),
        vacuum_z_nm=0.5,
        mark_surface_sites=True,
    )
    tbl, _, _ = build_canonical_hopping_table_from_mask(mask, card, include_nnn=False)
    lx, ly, lz = compute_canonical_table_lipschitz_bound(tbl)
    assert lz == 0.0
    assert 10.0 < lx < 50.0  # tightened ~3x vs ~98 eV/frac coarse Schur bound
    # Verify bound rigorously dominates exact finite-difference ||dH_contact/dk_x||_2 at random k
    h0 = tbl.assemble_csr((0.17, 0.29, 0.0), gauge="contact")
    h1 = tbl.assemble_csr((0.17 + 1e-6, 0.29, 0.0), gauge="contact")
    dH_fd = (h1 - h0) / 1e-6
    from scipy.sparse.linalg import svds
    exact_norm = float(svds(dH_fd, k=1, return_singular_vectors=False)[0])
    assert lx >= exact_norm - 1e-4
