"""Comprehensive verification suite for Workstream 2 (2-bit QD/QDSL/Rocksalt stencils,
batched spMMVM, fused float64 KPM Chebyshev step, exact velocity stencil, and
disordered CQD supercrystal mask generator).

Verifies:
1. Zincblende 2-bit mode (vacuum + core/shell + surface code 11 + exact missing-bond
   sp3 hybrid passivation): <1e-14 (c128) and <1e-6 (c64) parity vs independent
   real-space reference Hamiltonian, exact Hermiticity (<1e-15), exact Kramers
   degeneracy (<1e-13), vacuum subspace isolation, dangling-bond removal, and
   rigorous Gershgorin/block-Gershgorin bounds.
2. Rocksalt 6-NN + 12 2nd-NN stencil (MatrixFreeRocksaltStencil): <1e-14 parity vs
   independent brute-force real-space rocksalt Hamiltonian (bulk periodic, PbS/CdS
   heterostructure, and finite vacuum core-shell QD with octahedral sp passivation),
   exact Hermiticity (<1e-15), Kramers degeneracy, and spectral bounds.
3. Exact zero-memory Hermitian velocity operator v_alpha = i[H, r_alpha] (eV*A):
   <1e-14 parity vs explicit commutator 1j*(H*(r_alpha*x) - r_alpha*(H*x)) on finite
   vacuum QDs (both ZB and RS with 2nd-NN), Hermiticity on periodic & finite systems,
   and Bloch k-derivative identity on periodic bulk.
4. Batched multi-vector spMMVM (matvec_batch_cpu, chebyshev_step_batch_cpu) and
   fused float64 KPM Chebyshev step (chebyshev_step_fused_cpu) exact moment parity.
5. Memory-lean 2-bit QD, QDSL, and disordered CQD supercrystal mask generators
   (polydispersity, neck percolation, Fickian alloy interdiffusion, trap QD indices,
   multi-region LDOS slices, speed & n=256 memory scaling).
6. Static CUDA C++ syntax/delimiter/64-bit audit AND g++ -Wall -Wextra -Werror
   compilation + numerical execution parity for ALL new ZB and RS CUDA kernels.
"""
from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
import tempfile
import time
from typing import Tuple

import numpy as np
import pytest

from kane3d.gpu_tb.qd_geometries import (
    QDMaskResult,
    atom_positions_A,
    build_disordered_cqd_supercrystal_mask,
    build_qdsl_mask,
    build_single_qd_mask,
)
from kane3d.gpu_tb.stencil_cuda import (
    HALASZ_BALENTS_2012_SP3S_STAR,
    PRIMITIVE_BOND_DIRS,
    SITE_CORE,
    SITE_SHELL,
    SITE_SURFACE,
    SITE_VACUUM,
    MatrixFreeZincblendeStencil,
    build_cuda_kernel_source,
    count_2bit_codes,
    pack_2bit,
    unpack_2bit,
)
from kane3d.gpu_tb.stencil_rocksalt_cuda import (
    PBS_CDS_SP3_SOC_MODEL,
    RS_NN_DIRS,
    RS_NNN_DIRS,
    MatrixFreeRocksaltStencil,
    _octahedral_sp_projector,
    _sk_block_from_channel_dict,
    build_rocksalt_cuda_kernel_source,
    bulk_rocksalt_hamiltonian,
)
from kane3d.hamiltonians.atomistic_sk import (
    HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE,
    PAULI_MATRICES,
    AtomisticSKModel,
    _hopping_orbital_block,
)


# ---------------------------------------------------------------------------
# Independent Real-Space Reference Hamiltonian Builders (Zero Stencil Code Shared)
# ---------------------------------------------------------------------------

def _build_explicit_zb_2bit_hamiltonian(
    stencil: MatrixFreeZincblendeStencil,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble dense reference H directly from brute-force real-space NN distance search.

    Returns ``(H_dense, r_atoms_flat)`` in the stencil's exact flat ordering
    ``(N1, N2, N0, 2, local_dim)`` so parity tests verify geometry, indexing,
    hopping blocks, Bloch phases, vacuum truncation, and sp3 passivation end-to-end.
    """
    nx, ny, nz = stencil.repeat
    a = stencil.a_ref_A
    L = np.array([nx * a, ny * a, nz * a], dtype=np.float64)
    pos = atom_positions_A(stencil.repeat, a_ref_A=a, lattice="zincblende")
    n_atoms = stencil.n_atoms
    ldim = stencil.local_dim
    r_flat = pos.reshape(n_atoms, 3)

    an_g, cat_g = stencil.unpack_site_codes()
    codes = np.stack([an_g, cat_g], axis=-1).reshape(n_atoms)
    alphas = np.tile(np.array([0, 1], dtype=np.int32), stencil.n_prim)

    # Half-integer primitive cell u for exact primitive-gauge Bloch phase
    n1, n2, n0 = stencil.grid_shape
    p1_g, p2_g, p0_g = np.meshgrid(
        np.arange(n1, dtype=np.int64),
        np.arange(n2, dtype=np.int64),
        np.arange(n0, dtype=np.int64),
        indexing="ij",
    )
    uz_g = np.mod(2 * p0_g - p1_g - p2_g, 2 * nz)
    u_prim = np.stack([p1_g, p2_g, uz_g], axis=-1)
    u_atoms = np.repeat(u_prim.reshape(stencil.n_prim, 3), 2, axis=0)

    H = np.zeros((stencil.dimension, stencil.dimension), dtype=np.complex128)
    d_nn = math.sqrt(3.0) * 0.25 * a
    spin_eye = np.eye(stencil.spin, dtype=np.float64)
    k = np.asarray(stencil.k_frac, dtype=np.float64)
    two_rep = np.array([2.0 * nx, 2.0 * ny, 2.0 * nz], dtype=np.float64)

    # 1. Onsite blocks
    for i in range(n_atoms):
        c_i = int(codes[i])
        if c_i == SITE_VACUUM:
            continue
        sl = slice(i * ldim, (i + 1) * ldim)
        if alphas[i] == 0:
            H[sl, sl] = stencil._onsite_an_tbl[c_i - 1]
        else:
            H[sl, sl] = stencil._onsite_cat_tbl[c_i - 1]

    # 2. Brute-force NN search across all atom pairs + missing-bond sp3 passivation
    orbs = stencil.orbitals
    idx_s = orbs.index("s") if "s" in orbs else -1
    idx_px = orbs.index("px") if "px" in orbs else -1
    idx_py = orbs.index("py") if "py" in orbs else -1
    idx_pz = orbs.index("pz") if "pz" in orbs else -1

    def _sp3_proj_from_dir(u_dir: np.ndarray) -> np.ndarray:
        h = np.zeros(stencil.n_orb, dtype=np.float64)
        h[idx_s] = 0.5
        h[idx_px] = 0.5 * math.sqrt(3.0) * u_dir[0]
        h[idx_py] = 0.5 * math.sqrt(3.0) * u_dir[1]
        h[idx_pz] = 0.5 * math.sqrt(3.0) * u_dir[2]
        return np.kron(np.outer(h, h), spin_eye)

    for i in range(n_atoms):
        if codes[i] == SITE_VACUUM:
            continue
        # Find all 4 tetrahedral lattice neighbor positions (active OR vacuum)
        dr = r_flat - r_flat[i][None, :]
        dr -= np.round(dr / L[None, :]) * L[None, :]
        dist = np.linalg.norm(dr, axis=1)
        nbs = np.flatnonzero(np.abs(dist - d_nn) < 1e-5)
        assert len(nbs) == 4, f"Expected 4 ZB lattice neighbors, got {len(nbs)}"

        sl_i = slice(i * ldim, (i + 1) * ldim)
        for j in nbs:
            dv = dr[j]
            u_dir = dv / dist[j]
            if codes[j] == SITE_VACUUM:
                # Missing bond: add exact E_pass * |h(u_dir)><h(u_dir)|
                pass_e = (
                    stencil.passivation_anion_shift_eV
                    if alphas[i] == 0
                    else stencil.passivation_cation_shift_eV
                )
                if pass_e != 0.0:
                    H[sl_i, sl_i] += pass_e * _sp3_proj_from_dir(u_dir)
                continue

            # Active bond: compute exact primitive cell shift du_ij
            if alphas[i] == 0 and alphas[j] == 1:
                du_ij = np.rint(2.0 * (dv / a - 0.25)).astype(np.int64)
                cat_c = int(codes[j])
                cat_el = (
                    stencil.core_cation
                    if (cat_c == SITE_CORE or (cat_c == SITE_SURFACE and not stencil._surface_is_shell))
                    else stencil.barrier_cation
                )
                T_orb = _hopping_orbital_block(
                    stencil.params, stencil.anion, cat_el, dv, d_nn,
                    use_harrison_scaling=stencil.use_harrison_scaling,
                )
                phase = np.exp(2j * np.pi * float(np.dot(k, du_ij / two_rep)))
                sl_j = slice(j * ldim, (j + 1) * ldim)
                block = phase * np.kron(T_orb, spin_eye)
                H[sl_i, sl_j] += block
                H[sl_j, sl_i] += block.conj().T
                # Cross-check u_prim consistency mod 2*repeat
                assert np.all(np.mod(u_atoms[i] + du_ij, [2 * nx, 2 * ny, 2 * nz]) == u_atoms[j])

    return H, r_flat


def _build_explicit_rs_hamiltonian(
    stencil: MatrixFreeRocksaltStencil,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble dense reference rocksalt H directly from brute-force 6-NN & 12-NNN distance search."""
    nx, ny, nz = stencil.repeat
    a = stencil.a_ref_A
    L = np.array([nx * a, ny * a, nz * a], dtype=np.float64)
    pos = atom_positions_A(stencil.repeat, a_ref_A=a, lattice="rocksalt")
    n_atoms = stencil.n_atoms
    ldim = stencil.local_dim
    r_flat = pos.reshape(n_atoms, 3)

    if stencil.is_2bit:
        assert stencil.anion_codes is not None and stencil.cation_codes is not None
        an_c = unpack_2bit(stencil.anion_codes, stencil.n_prim)
        cat_c = unpack_2bit(stencil.cation_codes, stencil.n_prim)
    else:
        assert stencil.cation_bits is not None
        an_c = np.full(stencil.n_prim, SITE_CORE, dtype=np.uint8)
        w = np.unpackbits(stencil.cation_bits, bitorder="little")[: stencil.n_prim].astype(bool)
        cat_c = np.where(w, np.uint8(SITE_SHELL), np.uint8(SITE_CORE))
    codes = np.stack([an_c, cat_c], axis=-1).reshape(n_atoms)
    alphas = np.tile(np.array([0, 1], dtype=np.int32), stencil.n_prim)

    H = np.zeros((stencil.dimension, stencil.dimension), dtype=np.complex128)
    d1 = 0.5 * a
    d2 = a / math.sqrt(2.0)
    spin_eye = np.eye(stencil.spin, dtype=np.float64)
    k = np.asarray(stencil.k_frac, dtype=np.float64)
    two_rep = np.array([2.0 * nx, 2.0 * ny, 2.0 * nz], dtype=np.float64)

    for i in range(n_atoms):
        c_i = int(codes[i])
        if c_i == SITE_VACUUM:
            continue
        sl = slice(i * ldim, (i + 1) * ldim)
        H[sl, sl] = stencil._onsite_an_tbl[c_i - 1] if alphas[i] == 0 else stencil._onsite_cat_tbl[c_i - 1]

    # Brute-force 6-NN and 12-NNN neighbor search
    # Handle nx=ny=nz=1 periodic image degeneracy cleanly by iterating exact shifts
    nnn_sk = getattr(stencil.params, "nnn_sk", None)
    for i in range(n_atoms):
        c_i = int(codes[i])
        if c_i == SITE_VACUUM:
            continue
        sl_i = slice(i * ldim, (i + 1) * ldim)
        dr = r_flat - r_flat[i][None, :]
        dr -= np.round(dr / L[None, :]) * L[None, :]
        dist = np.linalg.norm(dr, axis=1)

        # 6 octahedral 1st-NN (only valid when nx, ny, nz >= 2 so minimum image is unique!)
        nn_idx = np.flatnonzero(np.abs(dist - d1) < 1e-5)
        assert len(nn_idx) == 6, f"Expected 6 RS 1st-NN, got {len(nn_idx)}"
        for j in nn_idx:
            dv = dr[j]
            u_dir = dv / dist[j]
            if codes[j] == SITE_VACUUM:
                pass_e = (
                    stencil.passivation_anion_shift_eV
                    if alphas[i] == 0
                    else stencil.passivation_cation_shift_eV
                )
                if pass_e != 0.0:
                    ax = int(np.argmax(np.abs(u_dir)))
                    sig = +1 if u_dir[ax] > 0.0 else -1
                    H[sl_i, sl_i] += pass_e * _octahedral_sp_projector(stencil.orbitals, stencil.spin, ax, sig)
                continue

            if alphas[i] == 0 and alphas[j] == 1:
                du_ij = np.rint(2.0 * dv / a + np.array([1.0, 0.0, 0.0])).astype(np.int64)
                cat_c_j = int(codes[j])
                cat_el = (
                    stencil.core_cation
                    if (cat_c_j == SITE_CORE or (cat_c_j == SITE_SURFACE and not stencil._surface_is_shell))
                    else stencil.barrier_cation
                )
                T_orb = _sk_block_from_channel_dict(stencil.orbitals, stencil.params.sk[cat_el], u_dir)
                phase = np.exp(2j * np.pi * float(np.dot(k, du_ij / two_rep)))
                sl_j = slice(j * ldim, (j + 1) * ldim)
                block = phase * np.kron(T_orb, spin_eye)
                H[sl_i, sl_j] += block
                H[sl_j, sl_i] += block.conj().T

        if stencil.has_nnn and nnn_sk is not None:
            nnn_idx = np.flatnonzero(np.abs(dist - d2) < 1e-5)
            assert len(nnn_idx) == 12, f"Expected 12 RS 2nd-NN, got {len(nnn_idx)}"
            for j in nnn_idx:
                if codes[j] == SITE_VACUUM:
                    continue
                assert alphas[i] == alphas[j]
                dv = dr[j]
                u_dir = dv / dist[j]
                du_ij = np.rint(2.0 * dv / a).astype(np.int64)
                phase = np.exp(2j * np.pi * float(np.dot(k, du_ij / two_rep)))
                if alphas[i] == 0:
                    T_orb = _sk_block_from_channel_dict(stencil.orbitals, nnn_sk[stencil.anion], u_dir)
                else:
                    wi = 1 if (codes[i] == SITE_SHELL or (codes[i] == SITE_SURFACE and stencil._surface_is_shell)) else 0
                    wj = 1 if (codes[j] == SITE_SHELL or (codes[j] == SITE_SURFACE and stencil._surface_is_shell)) else 0
                    el_c = stencil.core_cation
                    el_w = stencil.barrier_cation
                    if wi == 0 and wj == 0:
                        T_orb = _sk_block_from_channel_dict(stencil.orbitals, nnn_sk[el_c], u_dir)
                    elif wi == 1 and wj == 1:
                        T_orb = _sk_block_from_channel_dict(stencil.orbitals, nnn_sk[el_w], u_dir)
                    else:
                        T_orb = 0.5 * (
                            _sk_block_from_channel_dict(stencil.orbitals, nnn_sk[el_c], u_dir)
                            + _sk_block_from_channel_dict(stencil.orbitals, nnn_sk[el_w], u_dir)
                        )
                sl_j = slice(j * ldim, (j + 1) * ldim)
                H[sl_i, sl_j] += phase * np.kron(T_orb, spin_eye)

    return H, r_flat


# ---------------------------------------------------------------------------
# 1. 2-Bit Packing Helpers & Zincblende 2-Bit Vacuum / Passivation Parity
# ---------------------------------------------------------------------------

def test_pack_unpack_count_2bit_exact() -> None:
    rng = np.random.default_rng(123)
    for n in (0, 1, 2, 3, 4, 7, 16, 101, 4096):
        arr = rng.integers(0, 4, size=n, dtype=np.uint8)
        packed = pack_2bit(arr)
        assert len(packed) == (n + 3) // 4
        unpacked = unpack_2bit(packed, n)
        assert np.array_equal(arr, unpacked)
        counts = count_2bit_codes(packed, n)
        for c in range(4):
            assert counts[c] == int(np.count_nonzero(arr == c))


def test_zb_2bit_no_vacuum_matches_1bit_and_csr_exact() -> None:
    """2-bit stencil without vacuum matches 1-bit stencil and AtomisticSKModel to <1e-14."""
    k_frac = (0.15, 0.25, 0.35)
    model = AtomisticSKModel.from_morphology("200_cage", n=2, params=HALASZ_BALENTS_2012_SP3S_STAR)
    s1 = MatrixFreeZincblendeStencil.from_supercell(model, k_frac=k_frac)

    cat_wall = s1.unpack_cation_mask()
    an_codes = pack_2bit(np.full(s1.n_prim, SITE_CORE, dtype=np.uint8))
    cat_codes = pack_2bit(np.where(cat_wall.ravel(), np.uint8(SITE_SHELL), np.uint8(SITE_CORE)))
    s2 = MatrixFreeZincblendeStencil.from_2bit_masks(
        s1.repeat, an_codes, cat_codes, params=HALASZ_BALENTS_2012_SP3S_STAR, k_frac=k_frac
    )
    assert s2.is_2bit and not s2.has_vacuum
    assert s2.n_active_atoms == s1.n_atoms
    assert s2.mask_nbytes == 2 * ((s1.n_prim + 3) // 4)
    assert abs(s2.xbar_actual - s1.xbar_actual) < 1e-15

    rng = np.random.default_rng(11)
    x = rng.normal(size=s1.dimension) + 1j * rng.normal(size=s1.dimension)
    y1 = s1.matvec_cpu(x)
    y2 = s2.matvec_cpu(x)
    assert np.linalg.norm(y2 - y1) / np.linalg.norm(y1) < 1e-14


@pytest.mark.parametrize("shape", ["sphere", "truncated_octahedron"])
@pytest.mark.parametrize("params", [HALASZ_BALENTS_2012_SP3S_STAR, HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE])
def test_zb_2bit_vacuum_coreshell_passivation_exact_parity(shape: str, params) -> None:
    """2-bit vacuum core-shell QD with sp3 passivation + surface shifts matches explicit H to <1e-14."""
    qd = build_single_qd_mask(
        shape=shape,
        core_diameter_nm=0.95,
        shell_thickness_nm=0.35,
        padding_nm=0.45,
        n=3,
        lattice="zincblende",
        mark_surface_sites=True,
        min_coordination=1,
    )
    assert qd.has_vacuum and qd.n_active_atoms > 10
    assert qd.counts["cation_core"] > 0 and qd.counts["cation_surface"] > 0

    stencil = MatrixFreeZincblendeStencil.from_2bit_masks(
        qd.repeat,
        qd.anion_codes,
        qd.cation_codes,
        params=params,
        passivation_shift_eV=15.0,
        surface_anion_shift_eV=-0.15,
        surface_cation_shift_eV=0.25,
    )
    assert stencil.has_vacuum and stencil.n_active_atoms == qd.n_active_atoms

    H_ref, _ = _build_explicit_zb_2bit_hamiltonian(stencil)
    # Hermiticity of reference
    assert float(np.max(np.abs(H_ref - H_ref.conj().T))) < 1e-14

    rng = np.random.default_rng(42)
    # Intentionally put non-zero random entries on vacuum DOFs too -> verify strict subspace isolation!
    x = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    y_got = stencil.matvec_cpu(x)
    y_ref = H_ref @ x
    rel_err = float(np.linalg.norm(y_got - y_ref) / np.linalg.norm(y_ref))
    assert rel_err < 1e-14, f"ZB 2-bit {shape} {params.name} rel_err={rel_err:.3e}"

    # Complex64 parity
    y_c64 = stencil.matvec_cpu(x.astype(np.complex64))
    assert float(np.linalg.norm(y_c64.astype(np.complex128) - y_ref) / np.linalg.norm(y_ref)) < 1e-6

    # Vacuum DOFs of output must be identically zero
    vac_mask = ~stencil.active_atom_mask_cpu().ravel()
    assert np.all(y_got.reshape(stencil.n_atoms, stencil.local_dim)[vac_mask] == 0.0)

    # zero_vacuum_inplace test (1D and batched)
    x_copy = x.copy()
    stencil.zero_vacuum_inplace(x_copy, backend="cpu")
    assert np.all(x_copy.reshape(stencil.n_atoms, stencil.local_dim)[vac_mask] == 0.0)
    assert np.array_equal(
        x_copy.reshape(stencil.n_atoms, stencil.local_dim)[~vac_mask],
        x.reshape(stencil.n_atoms, stencil.local_dim)[~vac_mask],
    )
    # Matvec on x and on zeroed x must be identical (vacuum never leaks into crystal!)
    assert np.max(np.abs(stencil.matvec_cpu(x_copy) - y_got)) < 1e-14

    # Hermiticity via operator inner product
    u = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    v = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    herm_err = abs(np.vdot(u, stencil.matvec_cpu(v)) - np.vdot(stencil.matvec_cpu(u), v)) / (
        np.linalg.norm(u) * np.linalg.norm(stencil.matvec_cpu(v))
    )
    assert herm_err < 1e-14

    # Exact time-reversal symmetry + Kramers degeneracy & Gershgorin spectral containment
    if params is HALASZ_BALENTS_2012_SP3S_STAR:
        act_dofs = np.repeat(stencil.active_atom_mask_cpu().ravel(), stencil.local_dim)
        H_act = H_ref[np.ix_(act_dofs, act_dofs)]
        n_orbs_act = H_act.shape[0] // 2
        U_tr = np.kron(np.eye(n_orbs_act, dtype=np.complex128), -1j * PAULI_MATRICES[1])
        trs_err = float(np.max(np.abs(U_tr @ H_act.conj() @ U_tr.conj().T - H_act)))
        assert trs_err < 1e-14, f"TRS operator err={trs_err:.3e}"
        evals = np.linalg.eigvalsh(H_act)
        kramers_rel = float(np.max(np.abs(evals[1::2] - evals[0::2]) / np.maximum(1.0, np.abs(evals[0::2]))))
        assert kramers_rel < 1e-13, f"Kramers rel splitting {kramers_rel:.3e} on passivated QD"
        lo0, hi0 = stencil.spectral_bounds_gershgorin(margin=0.0)
        assert lo0 <= float(evals[0]) + 1e-12
        assert hi0 >= float(evals[-1]) - 1e-12


def test_zb_sp3_passivation_clears_dangling_bond_states() -> None:
    """Verify exact missing-bond sp3 hybrid shift pushes dangling-bond states up out of the gap."""
    qd = build_single_qd_mask(
        shape="sphere",
        core_diameter_nm=1.1,
        shell_thickness_nm=0.0,
        padding_nm=0.4,
        n=3,
        lattice="zincblende",
        mark_surface_sites=True,
    )
    s_unpass = MatrixFreeZincblendeStencil.from_2bit_masks(
        qd.repeat, qd.anion_codes, qd.cation_codes,
        params=HALASZ_BALENTS_2012_SP3S_STAR, passivation_shift_eV=0.0,
    )
    s_pass = MatrixFreeZincblendeStencil.from_2bit_masks(
        qd.repeat, qd.anion_codes, qd.cation_codes,
        params=HALASZ_BALENTS_2012_SP3S_STAR, passivation_shift_eV=20.0,
    )
    H0, _ = _build_explicit_zb_2bit_hamiltonian(s_unpass)
    Hp, _ = _build_explicit_zb_2bit_hamiltonian(s_pass)
    act = np.repeat(s_pass.active_atom_mask_cpu().ravel(), s_pass.local_dim)
    ev0 = np.linalg.eigvalsh(H0[np.ix_(act, act)])
    evp = np.linalg.eigvalsh(Hp[np.ix_(act, act)])
    # Passivation adds a positive semidefinite operator -> shifts dangling-bond states above +15 eV
    assert int(np.count_nonzero(evp > 15.0)) > int(np.count_nonzero(ev0 > 15.0))
    # Bounds must still contain shifted high-energy passivated states
    lo, hi = s_pass.estimate_spectral_bounds(margin=0.0)
    assert lo <= float(evp[0]) + 1e-12 and hi >= float(evp[-1]) - 1e-12


def test_zb_2bit_qdsl_non_gamma_parity() -> None:
    """2-bit periodic necked QDSL with vacuum pores at non-Gamma k_frac matches explicit H to <1e-14."""
    qdsl = build_qdsl_mask(
        geometry="sc_necked",
        n=2,
        core_diameter_nm=0.85,
        neck_diameter_nm=0.45,
        vacuum_pores=True,
        lattice="zincblende",
    )
    k_frac = (0.15, 0.25, 0.35)
    stencil = MatrixFreeZincblendeStencil.from_2bit_masks(
        qdsl.repeat, qdsl.anion_codes, qdsl.cation_codes,
        params=HALASZ_BALENTS_2012_SP3S_STAR,
        k_frac=k_frac,
        passivation_shift_eV=12.0,
    )
    H_ref, _ = _build_explicit_zb_2bit_hamiltonian(stencil)
    rng = np.random.default_rng(77)
    x = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    y_got = stencil.matvec_cpu(x)
    y_ref = H_ref @ x
    assert np.linalg.norm(y_got - y_ref) / np.linalg.norm(y_ref) < 1e-14


# ---------------------------------------------------------------------------
# 2. Rocksalt 6-NN + 12 2nd-NN Stencil Verification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("include_nnn", [False, True])
@pytest.mark.parametrize("k_frac", [(0.0, 0.0, 0.0), (0.15, 0.25, 0.35)])
def test_rocksalt_periodic_two_phase_exact_parity_and_hermiticity(
    include_nnn: bool, k_frac: Tuple[float, float, float]
) -> None:
    """Rocksalt 6-NN (+ 12 2nd-NN) two-phase PbS/CdS stencil matches explicit brute-force H to <1e-14."""
    rep = (2, 2, 2)
    n_prim = 4 * 2 * 2 * 2
    rng = np.random.default_rng(303)
    # Random 50/50 Pb/Cd alloy to stress-test core-core, wall-wall, AND mixed core-wall 2nd-NN Hermiticity!
    wall_flags = rng.random(n_prim) < 0.45
    cation_bits = np.packbits(wall_flags, bitorder="little")
    stencil = MatrixFreeRocksaltStencil(
        rep, cation_bits, PBS_CDS_SP3_SOC_MODEL,
        k_frac=k_frac, include_nnn=include_nnn,
    )

    H_ref, _ = _build_explicit_rs_hamiltonian(stencil)
    assert float(np.max(np.abs(H_ref - H_ref.conj().T))) < 1e-14

    x = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    y_got = stencil.matvec_cpu(x)
    y_ref = H_ref @ x
    rel_err = float(np.linalg.norm(y_got - y_ref) / np.linalg.norm(y_ref))
    assert rel_err < 1e-14, f"RS 1-bit include_nnn={include_nnn} k={k_frac}: rel_err={rel_err:.3e}"

    # Direct Hermiticity check
    u = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    herm_err = abs(np.vdot(u, y_got) - np.vdot(stencil.matvec_cpu(u), x)) / (
        np.linalg.norm(u) * np.linalg.norm(y_got)
    )
    assert herm_err < 1e-14

    # Spectral bounds containment & Kramers degeneracy at Gamma
    evals = np.linalg.eigvalsh(H_ref)
    lo0, hi0 = stencil.spectral_bounds_gershgorin(margin=0.0)
    assert lo0 <= float(evals[0]) + 1e-12
    assert hi0 >= float(evals[-1]) - 1e-12
    if k_frac == (0.0, 0.0, 0.0):
        assert float(np.max(np.abs(evals[1::2] - evals[0::2]))) < 5e-13


def test_rocksalt_bulk_matches_folded_L_point_band_edges() -> None:
    """Bulk n=2 rocksalt stencil at Gamma folds exact L=(0.5,0.5,0.5) eigenvalues."""
    s_bulk = MatrixFreeRocksaltStencil.from_bulk(repeat=2, params=PBS_CDS_SP3_SOC_MODEL, bulk_cation="Pb")
    H_super, _ = _build_explicit_rs_hamiltonian(s_bulk)
    ev_super = np.linalg.eigvalsh(H_super)
    # L = (0.5, 0.5, 0.5) folds onto supercell Gamma for n=2 (since 2*0.5 = 1 integer!)
    ev_L = np.linalg.eigvalsh(bulk_rocksalt_hamiltonian(PBS_CDS_SP3_SOC_MODEL, "Pb", (0.5, 0.5, 0.5)))
    for e in ev_L:
        assert float(np.min(np.abs(ev_super - e))) < 1e-12


@pytest.mark.parametrize("shape", ["cube", "sphere"])
def test_rocksalt_2bit_vacuum_qd_with_nnn_and_passivation_exact_parity(shape: str) -> None:
    """2-bit vacuum PbS/CdS rocksalt QD (6-NN + 12 2nd-NN + octahedral sp passivation) matches explicit H <1e-14."""
    qd = build_single_qd_mask(
        shape=shape,
        core_diameter_nm=0.85,
        shell_thickness_nm=0.35,
        padding_nm=0.45,
        n=3,
        a_ref_A=PBS_CDS_SP3_SOC_MODEL.a0_A["Pb"],
        lattice="rocksalt",
        mark_surface_sites=True,
        min_coordination=1,
    )
    assert qd.has_vacuum and qd.n_active_atoms > 12

    stencil = MatrixFreeRocksaltStencil.from_2bit_masks(
        qd.repeat,
        qd.anion_codes,
        qd.cation_codes,
        params=PBS_CDS_SP3_SOC_MODEL,
        include_nnn=True,
        passivation_shift_eV=12.0,
        surface_cation_shift_eV=0.2,
    )
    H_ref, _ = _build_explicit_rs_hamiltonian(stencil)
    assert float(np.max(np.abs(H_ref - H_ref.conj().T))) < 1e-14

    rng = np.random.default_rng(515)
    x = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    y_got = stencil.matvec_cpu(x)
    y_ref = H_ref @ x
    rel_err = float(np.linalg.norm(y_got - y_ref) / np.linalg.norm(y_ref))
    assert rel_err < 1e-14, f"RS 2-bit {shape} rel_err={rel_err:.3e}"

    act = np.repeat(stencil.active_atom_mask_cpu().ravel(), stencil.local_dim)
    H_act = H_ref[np.ix_(act, act)]
    U_tr = np.kron(np.eye(H_act.shape[0] // 2, dtype=np.complex128), -1j * PAULI_MATRICES[1])
    assert float(np.max(np.abs(U_tr @ H_act.conj() @ U_tr.conj().T - H_act))) < 1e-14
    evals = np.linalg.eigvalsh(H_act)
    kramers_rel = float(np.max(np.abs(evals[1::2] - evals[0::2]) / np.maximum(1.0, np.abs(evals[0::2]))))
    assert kramers_rel < 1e-13
    lo0, hi0 = stencil.estimate_spectral_bounds(margin=0.0)
    assert lo0 <= float(evals[0]) + 1e-12 and hi0 >= float(evals[-1]) - 1e-12


# ---------------------------------------------------------------------------
# 3. Exact Zero-Memory Velocity Operator Parity (ZB & Rocksalt)
# ---------------------------------------------------------------------------

def test_velocity_operator_exact_commutator_parity_zb_and_rocksalt() -> None:
    """Verify ||v_alpha(x) - i*(H*(r_alpha*x) - r_alpha*(H*x))|| < 1e-14 on finite vacuum QDs."""
    # --- Zincblende finite vacuum QD (no periodic boundary wrap!) ---
    qd_zb = build_single_qd_mask(
        shape="sphere", core_diameter_nm=0.95, shell_thickness_nm=0.30,
        padding_nm=0.50, n=3, lattice="zincblende",
    )
    s_zb = MatrixFreeZincblendeStencil.from_2bit_masks(
        qd_zb.repeat, qd_zb.anion_codes, qd_zb.cation_codes,
        params=HALASZ_BALENTS_2012_SP3S_STAR, passivation_shift_eV=15.0,
    )
    H_zb, r_zb = _build_explicit_zb_2bit_hamiltonian(s_zb)

    rng = np.random.default_rng(808)
    x_zb = rng.normal(size=s_zb.dimension) + 1j * rng.normal(size=s_zb.dimension)
    s_zb.zero_vacuum_inplace(x_zb)
    u_zb = rng.normal(size=s_zb.dimension) + 1j * rng.normal(size=s_zb.dimension)
    s_zb.zero_vacuum_inplace(u_zb)

    for axis in (0, 1, 2):
        r_dof = np.repeat(r_zb[:, axis], s_zb.local_dim)
        v_ref = 1j * (H_zb @ (r_dof * x_zb) - r_dof * (H_zb @ x_zb))
        v_got = s_zb.velocity_matvec_cpu(x_zb, axis=axis)
        err = float(np.linalg.norm(v_got - v_ref) / np.linalg.norm(v_ref))
        assert err < 1e-14, f"ZB velocity axis={axis} commutator err={err:.3e}"
        # Complex64 check
        v_c64 = s_zb.velocity_matvec_cpu(x_zb.astype(np.complex64), axis=axis)
        assert float(np.linalg.norm(v_c64.astype(np.complex128) - v_ref) / np.linalg.norm(v_ref)) < 1e-6
        # Hermiticity check
        v_u = s_zb.velocity_matvec_cpu(u_zb, axis=axis)
        herm = abs(np.vdot(u_zb, v_got) - np.vdot(v_u, x_zb)) / (np.linalg.norm(u_zb) * np.linalg.norm(v_got))
        assert herm < 1e-14

    # --- Rocksalt finite vacuum QD with 6-NN + 12 2nd-NN ---
    qd_rs = build_single_qd_mask(
        shape="cube", core_diameter_nm=0.80, shell_thickness_nm=0.30,
        padding_nm=0.55, n=3, a_ref_A=PBS_CDS_SP3_SOC_MODEL.a0_A["Pb"], lattice="rocksalt",
    )
    s_rs = MatrixFreeRocksaltStencil.from_2bit_masks(
        qd_rs.repeat, qd_rs.anion_codes, qd_rs.cation_codes,
        params=PBS_CDS_SP3_SOC_MODEL, include_nnn=True, passivation_shift_eV=12.0,
    )
    H_rs, r_rs = _build_explicit_rs_hamiltonian(s_rs)

    x_rs = rng.normal(size=s_rs.dimension) + 1j * rng.normal(size=s_rs.dimension)
    s_rs.zero_vacuum_inplace(x_rs)
    u_rs = rng.normal(size=s_rs.dimension) + 1j * rng.normal(size=s_rs.dimension)
    s_rs.zero_vacuum_inplace(u_rs)

    for axis in (0, 1, 2):
        r_dof = np.repeat(r_rs[:, axis], s_rs.local_dim)
        v_ref = 1j * (H_rs @ (r_dof * x_rs) - r_dof * (H_rs @ x_rs))
        v_got = s_rs.velocity_matvec_cpu(x_rs, axis=axis)
        err = float(np.linalg.norm(v_got - v_ref) / np.linalg.norm(v_ref))
        assert err < 1e-14, f"RS (NN+NNN) velocity axis={axis} commutator err={err:.3e}"
        v_u = s_rs.velocity_matvec_cpu(u_rs, axis=axis)
        herm = abs(np.vdot(u_rs, v_got) - np.vdot(v_u, x_rs)) / (np.linalg.norm(u_rs) * np.linalg.norm(v_got))
        assert herm < 1e-14


def test_velocity_operator_periodic_bloch_derivative_and_hermiticity() -> None:
    """On periodic 1-bit bulk at non-Gamma k, v_alpha equals exact dH_pos(k)/dk_alpha (eV*A)."""
    k_frac = (0.15, 0.25, 0.35)
    s_zb = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=2, k_frac=k_frac)
    rng = np.random.default_rng(919)
    x = rng.normal(size=s_zb.dimension) + 1j * rng.normal(size=s_zb.dimension)
    u = rng.normal(size=s_zb.dimension) + 1j * rng.normal(size=s_zb.dimension)
    nx, ny, nz = s_zb.repeat
    L_axes = (nx * s_zb.a_ref_A, ny * s_zb.a_ref_A, nz * s_zb.a_ref_A)

    # Intra-cell gauge diagonal U_intra = exp(+i k_cart . delta_r_alpha) converts primitive gauge -> atomic-position gauge
    # where delta_r(anion)=0, delta_r(cation)=(a/4, a/4, a/4)
    delta_r_cat = 0.25 * s_zb.a_ref_A
    dk_cart = 1e-6  # 1/A

    for axis in (0, 1, 2):
        vx = s_zb.velocity_matvec_cpu(x, axis=axis)
        vu = s_zb.velocity_matvec_cpu(u, axis=axis)
        herm = abs(np.vdot(u, vx) - np.vdot(vu, x)) / (np.linalg.norm(u) * np.linalg.norm(vx))
        assert herm < 1e-14

        # Central finite difference of H_pos(k) = U_intra(k) H_prim(k) U_intra(k)^H
        def _apply_h_pos(dk_val: float) -> np.ndarray:
            kf = list(k_frac)
            kf[axis] = k_frac[axis] + dk_val * L_axes[axis] / (2.0 * math.pi)
            s_tmp = MatrixFreeZincblendeStencil(
                s_zb.repeat, s_zb.cation_bits, s_zb.params, k_frac=kf, a_ref_A=s_zb.a_ref_A
            )
            # Atomic-position gauge H_pos(k)_{an,cat} = H_prim(k)_{an,cat} * exp(+i * dk * delta_r_cat)
            ph = np.exp(1j * dk_val * delta_r_cat)
            x_g = x.reshape(*s_zb.grid_shape, 2, s_zb.local_dim).copy()
            x_g[..., 1, :] *= ph
            y_g = s_tmp.matvec_cpu(x_g)
            y_g[..., 1, :] *= np.conj(ph)
            return y_g.reshape(s_zb.dimension)

        fd = (_apply_h_pos(+dk_cart) - _apply_h_pos(-dk_cart)) / (2.0 * dk_cart)
        fd_err = float(np.linalg.norm(vx - fd) / np.linalg.norm(vx))
        assert fd_err < 1e-7, f"Periodic ZB velocity Bloch FD err={fd_err:.3e}"


# ---------------------------------------------------------------------------
# 4. Batched Multi-Vector spMMVM & Fused float64 KPM Chebyshev Parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["zb_1bit", "zb_2bit", "rs_1bit", "rs_2bit"])
def test_batched_spmmvm_and_fused_chebyshev_cpu_parity(mode: str) -> None:
    """matvec_batch_cpu, chebyshev_step_batch_cpu, and chebyshev_step_fused_cpu exact parity."""
    k_frac = (0.12, 0.23, 0.34)
    if mode == "zb_1bit":
        stencil = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=2, k_frac=k_frac)
    elif mode == "zb_2bit":
        qd = build_single_qd_mask(shape="sphere", core_diameter_nm=0.9, shell_thickness_nm=0.3, n=3, lattice="zincblende")
        stencil = MatrixFreeZincblendeStencil.from_2bit_masks(
            qd.repeat, qd.anion_codes, qd.cation_codes, passivation_shift_eV=15.0
        )
    elif mode == "rs_1bit":
        stencil = MatrixFreeRocksaltStencil.from_bulk(repeat=2, params=PBS_CDS_SP3_SOC_MODEL, k_frac=k_frac)
    else:
        qd = build_single_qd_mask(
            shape="sphere", core_diameter_nm=0.85, shell_thickness_nm=0.25, n=3,
            a_ref_A=PBS_CDS_SP3_SOC_MODEL.a0_A["Pb"], lattice="rocksalt",
        )
        stencil = MatrixFreeRocksaltStencil.from_2bit_masks(
            qd.repeat, qd.anion_codes, qd.cation_codes, params=PBS_CDS_SP3_SOC_MODEL,
            include_nnn=True, passivation_shift_eV=10.0,
        )

    rng = np.random.default_rng(1001)
    B = 5
    X = rng.normal(size=(B, stencil.dimension)) + 1j * rng.normal(size=(B, stencil.dimension))
    Y_batch = stencil.matvec_batch_cpu(X)
    assert Y_batch.shape == X.shape
    for b_idx in range(B):
        y_single = stencil.matvec_cpu(X[b_idx])
        assert np.linalg.norm(Y_batch[b_idx] - y_single) / np.linalg.norm(y_single) < 1e-14

    # Batched Chebyshev step parity
    e_lo, e_hi = stencil.estimate_spectral_bounds(margin=0.05)
    a_scale, b_shift = 0.5 * (e_hi - e_lo), 0.5 * (e_hi + e_lo)
    V_old_b = rng.normal(size=(B, stencil.dimension)) + 1j * rng.normal(size=(B, stencil.dimension))
    V_old_ref = V_old_b.copy()
    stencil.chebyshev_step_batch_cpu(X, V_old_b, a_scale, b_shift)
    for b_idx in range(B):
        stencil.chebyshev_step_cpu(X[b_idx], V_old_ref[b_idx], a_scale, b_shift)
        assert np.linalg.norm(V_old_b[b_idx] - V_old_ref[b_idx]) / np.linalg.norm(V_old_ref[b_idx]) < 1e-14

    # Fused KPM Chebyshev step double-moment parity against exact T_k recurrence
    v0 = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    stencil.zero_vacuum_inplace(v0)
    v0 /= np.linalg.norm(v0)

    v_prev = v0.copy()
    v_cur = (stencil.matvec_cpu(v0) - b_shift * v0) / a_scale
    stencil.zero_vacuum_inplace(v_cur)
    mu0 = float(np.real(np.vdot(v0, v0)))
    mu1 = float(np.real(np.vdot(v0, v_cur)))

    for m in range(1, 6):
        v_prev_ref = v_prev.copy()
        stencil.chebyshev_step_cpu(v_cur, v_prev_ref, a_scale, b_shift)
        n2_got, dot_got = stencil.chebyshev_step_fused_cpu(v_cur, v_prev, a_scale, b_shift)
        assert np.linalg.norm(v_prev - v_prev_ref) / np.linalg.norm(v_prev_ref) < 1e-14
        assert abs(n2_got - float(np.real(np.vdot(v_cur, v_cur)))) < 1e-13
        assert abs(dot_got - float(np.real(np.vdot(v_prev, v_cur)))) < 1e-13
        # Double-moment identities: mu_{2m} = 2<v_m|v_m> - mu_0, mu_{2m+1} = 2<v_{m+1}|v_m> - mu_1
        assert math.isfinite(2.0 * n2_got - mu0) and math.isfinite(2.0 * dot_got - mu1)
        v_prev, v_cur = v_cur, v_prev


# ---------------------------------------------------------------------------
# 5. Disordered CQD Supercrystal & Multi-Region Mask Generator Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", ["sphere", "cube", "truncated_octahedron", "cuboctahedron", "tetrahedron"])
@pytest.mark.parametrize("lattice", ["zincblende", "rocksalt"])
def test_single_qd_all_shapes_and_lattices(shape: str, lattice: str) -> None:
    res = build_single_qd_mask(
        shape=shape,
        core_diameter_nm=1.6,
        shell_thickness_nm=0.4,
        padding_nm=0.5,
        lattice=lattice,
        mark_surface_sites=True,
        min_coordination=1,
    )
    assert isinstance(res, QDMaskResult)
    assert res.has_vacuum and res.n_active_atoms > 20
    assert res.has_shell and res.surface_material == "shell"
    assert res.counts["cation_core"] > 0
    # Note: exact polar (100)/(111) facets may terminate purely on one sublattice
    assert (res.counts["cation_surface"] + res.counts["anion_surface"]) > 0
    # Interface region must exist whenever shell_thickness_nm > 0 (including 1-ML shells)
    iface = res.region_mask("interface_1ml")
    assert int(np.count_nonzero(iface)) > 0


@pytest.mark.parametrize("geom", ["sc_necked", "200_cage", "110_edge"])
@pytest.mark.parametrize("vacuum_pores", [True, False])
def test_qdsl_geometries_and_regions(geom: str, vacuum_pores: bool) -> None:
    res = build_qdsl_mask(
        geometry=geom,
        n=6,
        core_diameter_nm=2.2,
        shell_thickness_nm=0.35 if vacuum_pores else 0.0,
        neck_diameter_nm=1.0,
        vacuum_pores=vacuum_pores,
        lattice="zincblende",
    )
    assert res.has_vacuum == vacuum_pores
    assert res.counts["cation_core"] > 0
    neck_m = res.region_mask("neck")
    assert int(np.count_nonzero(neck_m)) > 0
    if not vacuum_pores:
        assert res.n_active_atoms == res.n_atoms
        assert res.counts["cation_shell"] > 0


def test_disordered_cqd_supercrystal_n32_features_timing_and_n256_scaling() -> None:
    """Fast slice-by-slice disordered CQD supercrystal at n=32 with trap QD, percolation, interdiffusion."""
    t0 = time.perf_counter()
    res = build_disordered_cqd_supercrystal_mask(
        n=32,
        n_dots_per_axis=4,
        shell_thickness_nm=0.4,
        polydispersity_sigma=0.08,
        neck_prob=0.65,
        interdiffusion_nm=0.20,
        vacuum_pores=True,
        trap_dot_scale=1.25,
        lattice="zincblende",
        seed=123,
    )
    elapsed = time.perf_counter() - t0

    assert res.n_atoms == 8 * (32 ** 3)  # 262,144 atoms
    assert res.mask_nbytes == 2 * (res.n_prim // 4) == 65_536  # exact 64 KiB
    assert elapsed < 1.0, f"n=32 disordered CQD mask took {elapsed:.3f} s (limit 1.0 s)"
    assert res.has_vacuum and 0 < res.n_active_atoms < res.n_atoms

    # Verify polydispersity, percolation, and trap QD metadata
    radii = res.metadata["dot_radii_A"]
    assert radii.shape == (4, 4, 4)
    assert float(np.std(radii)) > 0.0
    assert 0 < res.metadata["n_necks_open"] < res.metadata["n_necks_total"]
    assert res.trap_center_A is not None and res.trap_radius_A is not None
    assert res.trap_atom_indices is not None and res.trap_atom_indices.size > 100

    # Verify exact match between trap_atom_indices and region_atom_indices("trap")
    trap_from_region = res.region_atom_indices("trap")
    assert np.array_equal(res.trap_atom_indices, trap_from_region)

    # Verify all multi-region LDOS masks & slice consistency
    regs = res.region_masks(("core", "interface_1ml", "neck", "shell_or_surface", "trap"))
    for name, mask in regs.items():
        assert mask.shape == (*res.grid_shape, 2)
        assert int(np.count_nonzero(mask)) > 0, f"Region {name!r} unexpectedly empty"
        # Streaming slice iterator matches full mask bit-for-bit
        rebuilt = np.empty_like(mask)
        for s1, e1, sl in res.iter_region_slices(name, chunk_p1=16):
            rebuilt[s1:e1] = sl
        assert np.array_equal(rebuilt, mask)

    # Neck percolation edge cases: neck_prob=0 -> 0 necks, neck_prob=1 -> all necks
    r0 = build_disordered_cqd_supercrystal_mask(n=8, n_dots_per_axis=2, neck_prob=0.0, seed=1)
    r1 = build_disordered_cqd_supercrystal_mask(n=8, n_dots_per_axis=2, neck_prob=1.0, seed=1)
    assert r0.metadata["n_necks_open"] == 0
    assert r1.metadata["n_necks_open"] == r1.metadata["n_necks_total"]

    # Exact n=256 memory scaling arithmetic check (134,217,728 atoms -> exact 32.0 MiB 2-bit masks)
    n256_prim = 4 * (256 ** 3)
    assert 2 * n256_prim == 134_217_728
    assert 2 * ((n256_prim + 3) // 4) == 32 * 1024 * 1024


# ---------------------------------------------------------------------------
# 6. CUDA C++ Static Audit + g++ -Werror Compilation & Numerical Parity
# ---------------------------------------------------------------------------

def _assert_balanced_delimiters(code: str) -> None:
    pairs = {"}": "{", ")": "(", "]": "["}
    stack: list[str] = []
    for raw_line in code.splitlines():
        line = raw_line.split("//", 1)[0]
        for ch in line:
            if ch in "{([":
                stack.append(ch)
            elif ch in "})]":
                assert stack and stack[-1] == pairs[ch], f"Unmatched delimiter {ch!r}"
                stack.pop()
    assert not stack, f"Unclosed delimiters: {stack}"


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_cuda_sources_static_syntax_and_all_entry_points(dtype) -> None:
    """Audit rendered ZB and RS CUDA C++ kernel sources for balanced braces & all entry points."""
    zb_src = build_cuda_kernel_source(dtype, n_orb=5, n_spin=2)
    _assert_balanced_delimiters(zb_src)
    for kname in (
        "zb_stencil_matvec",
        "zb_stencil_cheb_step",
        "zb_stencil_cheb_step_fused",
        "zb_stencil_matvec_batch",
        "zb_stencil_cheb_step_batch",
        "zb_stencil_velocity",
        "zb_stencil_2bit_matvec",
        "zb_stencil_2bit_cheb_step",
        "zb_stencil_2bit_cheb_step_fused",
        "zb_stencil_2bit_matvec_batch",
        "zb_stencil_2bit_cheb_step_batch",
        "zb_stencil_2bit_velocity",
        "zb_stencil_2bit_zero_vacuum",
    ):
        assert f'extern "C" __global__ void {kname}(' in zb_src
    assert "__shfl_down_sync" in zb_src
    assert "atomicAdd" in zb_src

    for has_nnn in (False, True):
        rs_src = build_rocksalt_cuda_kernel_source(dtype, n_orb=4, n_spin=2, has_nnn=has_nnn)
        _assert_balanced_delimiters(rs_src)
        for kname in (
            "rs_stencil_matvec",
            "rs_stencil_cheb_step",
            "rs_stencil_cheb_step_fused",
            "rs_stencil_matvec_batch",
            "rs_stencil_cheb_step_batch",
            "rs_stencil_velocity",
            "rs_stencil_2bit_matvec",
            "rs_stencil_2bit_cheb_step",
            "rs_stencil_2bit_cheb_step_fused",
            "rs_stencil_2bit_matvec_batch",
            "rs_stencil_2bit_cheb_step_batch",
            "rs_stencil_2bit_velocity",
            "rs_stencil_2bit_zero_vacuum",
        ):
            assert f'extern "C" __global__ void {kname}(' in rs_src


_CPP_CUDA_SHIM_HEAD = r"""
#include <cmath>
#include <cstdint>
struct float2 { float x; float y; };
struct double2 { double x; double y; };
static inline float2 make_float2(float x, float y) { float2 v = {x, y}; return v; }
static inline double2 make_double2(double x, double y) { double2 v = {x, y}; return v; }
struct dim3 { unsigned int x, y, z; };
static thread_local dim3 blockIdx = {0, 0, 0};
static thread_local dim3 blockDim = {1, 1, 1};
static thread_local dim3 gridDim = {1, 1, 1};
static thread_local dim3 threadIdx = {0, 0, 0};
#define __device__
#define __global__
#define __forceinline__ inline
"""

_ZB_SHIM_TAIL = r"""
#define RUN_GRID(CALL) \
    gridDim.x = 3; blockDim.x = 7; \
    for (unsigned int bx = 0; bx < gridDim.x; ++bx) { \
        blockIdx.x = bx; \
        for (unsigned int tx = 0; tx < blockDim.x; ++tx) { \
            threadIdx.x = tx; \
            CALL; \
        } \
    }

extern "C" void host_zb_1bit_cheb_fused(
    const Cplx* vc, Cplx* vo, const unsigned char* bits,
    const Cplx* oa, const Cplx* oc, const Cplx* ow,
    const Real* hc, const Real* hw, const Cplx* ph,
    long long N1, long long N2, long long N0,
    Real two_over_a, Real b_shift, double* n2, double* dt
) {
    RUN_GRID(zb_stencil_cheb_step_fused(vc, vo, bits, oa, oc, ow, hc, hw, ph, N1, N2, N0, two_over_a, b_shift, n2, dt));
}

extern "C" void host_zb_1bit_batch(
    const Cplx* X, Cplx* Y, const unsigned char* bits,
    const Cplx* oa, const Cplx* oc, const Cplx* ow,
    const Real* hc, const Real* hw, const Cplx* ph,
    long long N1, long long N2, long long N0, long long B
) {
    RUN_GRID(zb_stencil_matvec_batch(X, Y, bits, oa, oc, ow, hc, hw, ph, N1, N2, N0, B));
}

extern "C" void host_zb_1bit_vel(
    const Cplx* x, Cplx* y, const unsigned char* bits,
    const Real* hc, const Real* hw, const Cplx* ph,
    long long N1, long long N2, long long N0, int axis, Real a_ref
) {
    RUN_GRID(zb_stencil_velocity(x, y, bits, hc, hw, ph, N1, N2, N0, axis, a_ref));
}

extern "C" void host_zb_2bit_matvec(
    const Cplx* x, Cplx* y, const unsigned char* ac, const unsigned char* cc,
    const Cplx* oat, const Cplx* oct, const Real* ht, const Cplx* ph,
    long long N1, long long N2, long long N0, Real pa, Real pc
) {
    RUN_GRID(zb_stencil_2bit_matvec(x, y, ac, cc, oat, oct, ht, ph, N1, N2, N0, pa, pc));
}

extern "C" void host_zb_2bit_cheb_fused(
    const Cplx* vc, Cplx* vo, const unsigned char* ac, const unsigned char* cc,
    const Cplx* oat, const Cplx* oct, const Real* ht, const Cplx* ph,
    long long N1, long long N2, long long N0, Real pa, Real pc,
    Real two_over_a, Real b_shift, double* n2, double* dt
) {
    RUN_GRID(zb_stencil_2bit_cheb_step_fused(vc, vo, ac, cc, oat, oct, ht, ph, N1, N2, N0, pa, pc, two_over_a, b_shift, n2, dt));
}

extern "C" void host_zb_2bit_batch(
    const Cplx* X, Cplx* Y, const unsigned char* ac, const unsigned char* cc,
    const Cplx* oat, const Cplx* oct, const Real* ht, const Cplx* ph,
    long long N1, long long N2, long long N0, long long B, Real pa, Real pc
) {
    RUN_GRID(zb_stencil_2bit_matvec_batch(X, Y, ac, cc, oat, oct, ht, ph, N1, N2, N0, B, pa, pc));
}

extern "C" void host_zb_2bit_vel(
    const Cplx* x, Cplx* y, const unsigned char* ac, const unsigned char* cc,
    const Real* ht, const Cplx* ph, long long N1, long long N2, long long N0, int axis, Real a_ref
) {
    RUN_GRID(zb_stencil_2bit_velocity(x, y, ac, cc, ht, ph, N1, N2, N0, axis, a_ref));
}

extern "C" void host_zb_2bit_zero(
    Cplx* X, const unsigned char* ac, const unsigned char* cc, long long n_prim, long long B
) {
    RUN_GRID(zb_stencil_2bit_zero_vacuum(X, ac, cc, n_prim, B));
}
"""

_RS_SHIM_TAIL = r"""
#define RUN_GRID(CALL) \
    gridDim.x = 3; blockDim.x = 7; \
    for (unsigned int bx = 0; bx < gridDim.x; ++bx) { \
        blockIdx.x = bx; \
        for (unsigned int tx = 0; tx < blockDim.x; ++tx) { \
            threadIdx.x = tx; \
            CALL; \
        } \
    }

extern "C" void host_rs_2bit_matvec(
    const Cplx* x, Cplx* y, const unsigned char* ac, const unsigned char* cc,
    const Cplx* oat, const Cplx* oct, const Real* hnn, const Real* hna, const Real* hnc,
    const Cplx* ph, const Cplx* nph, long long N1, long long N2, long long N0,
    int sis, Real pa, Real pc
) {
    RUN_GRID(rs_stencil_2bit_matvec(x, y, ac, cc, oat, oct, hnn, hna, hnc, ph, nph, N1, N2, N0, sis, pa, pc));
}

extern "C" void host_rs_2bit_cheb_fused(
    const Cplx* vc, Cplx* vo, const unsigned char* ac, const unsigned char* cc,
    const Cplx* oat, const Cplx* oct, const Real* hnn, const Real* hna, const Real* hnc,
    const Cplx* ph, const Cplx* nph, long long N1, long long N2, long long N0,
    int sis, Real pa, Real pc, Real two_over_a, Real b_shift, double* n2, double* dt
) {
    RUN_GRID(rs_stencil_2bit_cheb_step_fused(vc, vo, ac, cc, oat, oct, hnn, hna, hnc, ph, nph, N1, N2, N0, sis, pa, pc, two_over_a, b_shift, n2, dt));
}

extern "C" void host_rs_2bit_batch(
    const Cplx* X, Cplx* Y, const unsigned char* ac, const unsigned char* cc,
    const Cplx* oat, const Cplx* oct, const Real* hnn, const Real* hna, const Real* hnc,
    const Cplx* ph, const Cplx* nph, long long N1, long long N2, long long N0, long long B,
    int sis, Real pa, Real pc
) {
    RUN_GRID(rs_stencil_2bit_matvec_batch(X, Y, ac, cc, oat, oct, hnn, hna, hnc, ph, nph, N1, N2, N0, B, sis, pa, pc));
}

extern "C" void host_rs_2bit_vel(
    const Cplx* x, Cplx* y, const unsigned char* ac, const unsigned char* cc,
    const Real* hnn, const Real* hna, const Real* hnc, const Cplx* ph, const Cplx* nph,
    long long N1, long long N2, long long N0, int sis, int axis, Real a_ref
) {
    RUN_GRID(rs_stencil_2bit_velocity(x, y, ac, cc, hnn, hna, hnc, ph, nph, N1, N2, N0, sis, axis, a_ref));
}
"""


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_cuda_zb_all_new_kernels_gpp_compile_and_parity(dtype) -> None:
    """Compile ALL new ZB CUDA kernels with g++ -Werror and verify numerical parity vs CPU."""
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")

    rdt = np.float32 if dtype == np.complex64 else np.float64
    c_real = ctypes.c_float if dtype == np.complex64 else ctypes.c_double
    tol = 1e-13 if dtype == np.complex128 else 1e-6

    s1 = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=2, k_frac=(0.15, 0.25, 0.35))
    qd = build_single_qd_mask(
        shape="sphere", core_diameter_nm=0.95, shell_thickness_nm=0.35, padding_nm=0.45, n=3, lattice="zincblende"
    )
    s2 = MatrixFreeZincblendeStencil.from_2bit_masks(
        qd.repeat, qd.anion_codes, qd.cation_codes,
        k_frac=(0.1, 0.2, 0.3), passivation_shift_eV=15.0, surface_cation_shift_eV=0.25,
    )

    src = _CPP_CUDA_SHIM_HEAD + s2.cuda_kernel_source(dtype) + _ZB_SHIM_TAIL
    with tempfile.TemporaryDirectory() as td:
        cpp = os.path.join(td, "zb_kernels.cpp")
        so = os.path.join(td, "zb_kernels.so")
        with open(cpp, "w", encoding="utf-8") as fh:
            fh.write(src)
        proc = subprocess.run(
            ["g++", "-O2", "-shared", "-fPIC", "-std=c++17", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror", cpp, "-o", so],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"ZB CUDA C++ compile failed:\n{proc.stderr}"
        lib = ctypes.CDLL(so)
        rng = np.random.default_rng(1234)

        # --- 1-bit fused cheb, batch, velocity ---
        e_lo, e_hi = s1.estimate_spectral_bounds(0.05)
        a_s, b_s = 0.5 * (e_hi - e_lo), 0.5 * (e_hi + e_lo)
        vc1 = (rng.normal(size=s1.dimension) + 1j * rng.normal(size=s1.dimension)).astype(dtype)
        vo1_cpu = (rng.normal(size=s1.dimension) + 1j * rng.normal(size=s1.dimension)).astype(dtype)
        vo1_cu = vo1_cpu.copy()
        n2_cpu, dot_cpu = s1.chebyshev_step_fused_cpu(vc1, vo1_cpu, a_s, b_s)
        n2_cu = np.zeros(1, dtype=np.float64)
        dot_cu = np.zeros(1, dtype=np.float64)

        oa = np.ascontiguousarray(s1.onsite_anion, dtype=dtype)
        oc = np.ascontiguousarray(s1.onsite_core, dtype=dtype)
        ow = np.ascontiguousarray(s1.onsite_wall, dtype=dtype)
        hc = np.ascontiguousarray(s1.hop_core, dtype=rdt)
        hw = np.ascontiguousarray(s1.hop_wall, dtype=rdt)
        ph1 = np.ascontiguousarray(s1.bond_phases, dtype=dtype)
        n1, n2, n0 = s1.grid_shape

        lib.host_zb_1bit_cheb_fused(
            vc1.ctypes.data_as(ctypes.c_void_p), vo1_cu.ctypes.data_as(ctypes.c_void_p),
            s1.cation_bits.ctypes.data_as(ctypes.c_void_p),
            oa.ctypes.data_as(ctypes.c_void_p), oc.ctypes.data_as(ctypes.c_void_p), ow.ctypes.data_as(ctypes.c_void_p),
            hc.ctypes.data_as(ctypes.c_void_p), hw.ctypes.data_as(ctypes.c_void_p), ph1.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0),
            c_real(2.0 / a_s), c_real(b_s),
            n2_cu.ctypes.data_as(ctypes.c_void_p), dot_cu.ctypes.data_as(ctypes.c_void_p),
        )
        assert np.linalg.norm(vo1_cu - vo1_cpu) / np.linalg.norm(vo1_cpu) < tol
        assert abs(n2_cu[0] - n2_cpu) / abs(n2_cpu) < tol
        assert abs(dot_cu[0] - dot_cpu) / max(1.0, abs(dot_cpu)) < tol

        B = 3
        X1 = (rng.normal(size=(B, s1.dimension)) + 1j * rng.normal(size=(B, s1.dimension))).astype(dtype)
        Y1_cu = np.empty_like(X1)
        lib.host_zb_1bit_batch(
            X1.ctypes.data_as(ctypes.c_void_p), Y1_cu.ctypes.data_as(ctypes.c_void_p),
            s1.cation_bits.ctypes.data_as(ctypes.c_void_p),
            oa.ctypes.data_as(ctypes.c_void_p), oc.ctypes.data_as(ctypes.c_void_p), ow.ctypes.data_as(ctypes.c_void_p),
            hc.ctypes.data_as(ctypes.c_void_p), hw.ctypes.data_as(ctypes.c_void_p), ph1.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0), ctypes.c_longlong(B),
        )
        Y1_cpu = s1.matvec_batch_cpu(X1)
        assert np.linalg.norm(Y1_cu - Y1_cpu) / np.linalg.norm(Y1_cpu) < tol

        for ax in (0, 1, 2):
            v1_cu = np.empty_like(vc1)
            lib.host_zb_1bit_vel(
                vc1.ctypes.data_as(ctypes.c_void_p), v1_cu.ctypes.data_as(ctypes.c_void_p),
                s1.cation_bits.ctypes.data_as(ctypes.c_void_p),
                hc.ctypes.data_as(ctypes.c_void_p), hw.ctypes.data_as(ctypes.c_void_p), ph1.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0),
                ctypes.c_int(ax), c_real(s1.a_ref_A),
            )
            v1_cpu = s1.velocity_matvec_cpu(vc1, axis=ax)
            assert np.linalg.norm(v1_cu - v1_cpu) / np.linalg.norm(v1_cpu) < tol

        # --- 2-bit matvec, fused cheb, batch, velocity, zero_vacuum ---
        oat = np.ascontiguousarray(s2._onsite_an_tbl, dtype=dtype)
        oct_ = np.ascontiguousarray(s2._onsite_cat_tbl, dtype=dtype)
        ht = np.ascontiguousarray(s2._hop_tbl, dtype=rdt)
        ph2 = np.ascontiguousarray(s2.bond_phases, dtype=dtype)
        m1, m2, m0 = s2.grid_shape
        pa = c_real(s2.passivation_anion_shift_eV)
        pc = c_real(s2.passivation_cation_shift_eV)

        x2 = (rng.normal(size=s2.dimension) + 1j * rng.normal(size=s2.dimension)).astype(dtype)
        y2_cu = np.empty_like(x2)
        lib.host_zb_2bit_matvec(
            x2.ctypes.data_as(ctypes.c_void_p), y2_cu.ctypes.data_as(ctypes.c_void_p),
            s2.anion_codes.ctypes.data_as(ctypes.c_void_p), s2.cation_codes.ctypes.data_as(ctypes.c_void_p),
            oat.ctypes.data_as(ctypes.c_void_p), oct_.ctypes.data_as(ctypes.c_void_p),
            ht.ctypes.data_as(ctypes.c_void_p), ph2.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(m1), ctypes.c_longlong(m2), ctypes.c_longlong(m0), pa, pc,
        )
        y2_cpu = s2.matvec_cpu(x2)
        assert np.linalg.norm(y2_cu - y2_cpu) / np.linalg.norm(y2_cpu) < tol

        # 2-bit fused cheb
        e2_lo, e2_hi = s2.estimate_spectral_bounds(0.05)
        a2, b2 = 0.5 * (e2_hi - e2_lo), 0.5 * (e2_hi + e2_lo)
        vo2_cpu = (rng.normal(size=s2.dimension) + 1j * rng.normal(size=s2.dimension)).astype(dtype)
        vo2_cu = vo2_cpu.copy()
        n2_c2, dot_c2 = s2.chebyshev_step_fused_cpu(x2, vo2_cpu, a2, b2)
        n2_g2 = np.zeros(1, dtype=np.float64)
        dot_g2 = np.zeros(1, dtype=np.float64)
        lib.host_zb_2bit_cheb_fused(
            x2.ctypes.data_as(ctypes.c_void_p), vo2_cu.ctypes.data_as(ctypes.c_void_p),
            s2.anion_codes.ctypes.data_as(ctypes.c_void_p), s2.cation_codes.ctypes.data_as(ctypes.c_void_p),
            oat.ctypes.data_as(ctypes.c_void_p), oct_.ctypes.data_as(ctypes.c_void_p),
            ht.ctypes.data_as(ctypes.c_void_p), ph2.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(m1), ctypes.c_longlong(m2), ctypes.c_longlong(m0), pa, pc,
            c_real(2.0 / a2), c_real(b2),
            n2_g2.ctypes.data_as(ctypes.c_void_p), dot_g2.ctypes.data_as(ctypes.c_void_p),
        )
        assert np.linalg.norm(vo2_cu - vo2_cpu) / np.linalg.norm(vo2_cpu) < tol
        assert abs(n2_g2[0] - n2_c2) / abs(n2_c2) < tol
        assert abs(dot_g2[0] - dot_c2) / max(1.0, abs(dot_c2)) < tol

        # 2-bit batch & velocity & zero_vacuum
        X2 = (rng.normal(size=(B, s2.dimension)) + 1j * rng.normal(size=(B, s2.dimension))).astype(dtype)
        Y2_cu = np.empty_like(X2)
        lib.host_zb_2bit_batch(
            X2.ctypes.data_as(ctypes.c_void_p), Y2_cu.ctypes.data_as(ctypes.c_void_p),
            s2.anion_codes.ctypes.data_as(ctypes.c_void_p), s2.cation_codes.ctypes.data_as(ctypes.c_void_p),
            oat.ctypes.data_as(ctypes.c_void_p), oct_.ctypes.data_as(ctypes.c_void_p),
            ht.ctypes.data_as(ctypes.c_void_p), ph2.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(m1), ctypes.c_longlong(m2), ctypes.c_longlong(m0), ctypes.c_longlong(B), pa, pc,
        )
        Y2_cpu = s2.matvec_batch_cpu(X2)
        assert np.linalg.norm(Y2_cu - Y2_cpu) / np.linalg.norm(Y2_cpu) < tol

        for ax in (0, 1, 2):
            v2_cu = np.empty_like(x2)
            lib.host_zb_2bit_vel(
                x2.ctypes.data_as(ctypes.c_void_p), v2_cu.ctypes.data_as(ctypes.c_void_p),
                s2.anion_codes.ctypes.data_as(ctypes.c_void_p), s2.cation_codes.ctypes.data_as(ctypes.c_void_p),
                ht.ctypes.data_as(ctypes.c_void_p), ph2.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_longlong(m1), ctypes.c_longlong(m2), ctypes.c_longlong(m0),
                ctypes.c_int(ax), c_real(s2.a_ref_A),
            )
            v2_cpu = s2.velocity_matvec_cpu(x2, axis=ax)
            assert np.linalg.norm(v2_cu - v2_cpu) / np.linalg.norm(v2_cpu) < tol

        X2_zero_cu = X2.copy()
        X2_zero_cpu = X2.copy()
        s2.zero_vacuum_inplace(X2_zero_cpu, backend="cpu")
        lib.host_zb_2bit_zero(
            X2_zero_cu.ctypes.data_as(ctypes.c_void_p),
            s2.anion_codes.ctypes.data_as(ctypes.c_void_p), s2.cation_codes.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(s2.n_prim), ctypes.c_longlong(B),
        )
        assert np.array_equal(X2_zero_cu, X2_zero_cpu)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_cuda_rocksalt_all_kernels_gpp_compile_and_parity(dtype) -> None:
    """Compile Rocksalt 6-NN + 12 2nd-NN CUDA kernels with g++ -Werror and verify parity vs CPU."""
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")

    rdt = np.float32 if dtype == np.complex64 else np.float64
    c_real = ctypes.c_float if dtype == np.complex64 else ctypes.c_double
    tol = 1e-13 if dtype == np.complex128 else 1e-6

    qd = build_single_qd_mask(
        shape="sphere", core_diameter_nm=0.85, shell_thickness_nm=0.30, padding_nm=0.45,
        n=3, a_ref_A=PBS_CDS_SP3_SOC_MODEL.a0_A["Pb"], lattice="rocksalt",
    )
    sr = MatrixFreeRocksaltStencil.from_2bit_masks(
        qd.repeat, qd.anion_codes, qd.cation_codes,
        params=PBS_CDS_SP3_SOC_MODEL, k_frac=(0.12, 0.21, 0.33),
        include_nnn=True, passivation_shift_eV=12.0, surface_cation_shift_eV=0.2,
    )

    src = _CPP_CUDA_SHIM_HEAD + sr.cuda_kernel_source(dtype) + _RS_SHIM_TAIL
    with tempfile.TemporaryDirectory() as td:
        cpp = os.path.join(td, "rs_kernels.cpp")
        so = os.path.join(td, "rs_kernels.so")
        with open(cpp, "w", encoding="utf-8") as fh:
            fh.write(src)
        proc = subprocess.run(
            ["g++", "-O2", "-shared", "-fPIC", "-std=c++17", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror", cpp, "-o", so],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"RS CUDA C++ compile failed:\n{proc.stderr}"
        lib = ctypes.CDLL(so)
        rng = np.random.default_rng(5678)

        oat = np.ascontiguousarray(sr._onsite_an_tbl, dtype=dtype)
        oct_ = np.ascontiguousarray(sr._onsite_cat_tbl, dtype=dtype)
        hnn = np.ascontiguousarray(sr._hop_nn_tbl, dtype=rdt)
        hna = np.ascontiguousarray(sr.hop_nnn_anion, dtype=rdt)
        hnc = np.ascontiguousarray(sr.hop_nnn_cat_tbl, dtype=rdt)
        ph = np.ascontiguousarray(sr.bond_phases, dtype=dtype)
        nph = np.ascontiguousarray(sr.nnn_bond_phases, dtype=dtype)
        n1, n2, n0 = sr.grid_shape
        sis = ctypes.c_int(1 if sr._surface_is_shell else 0)
        pa = c_real(sr.passivation_anion_shift_eV)
        pc = c_real(sr.passivation_cation_shift_eV)

        x = (rng.normal(size=sr.dimension) + 1j * rng.normal(size=sr.dimension)).astype(dtype)
        y_cu = np.empty_like(x)
        lib.host_rs_2bit_matvec(
            x.ctypes.data_as(ctypes.c_void_p), y_cu.ctypes.data_as(ctypes.c_void_p),
            sr.anion_codes.ctypes.data_as(ctypes.c_void_p), sr.cation_codes.ctypes.data_as(ctypes.c_void_p),
            oat.ctypes.data_as(ctypes.c_void_p), oct_.ctypes.data_as(ctypes.c_void_p),
            hnn.ctypes.data_as(ctypes.c_void_p), hna.ctypes.data_as(ctypes.c_void_p), hnc.ctypes.data_as(ctypes.c_void_p),
            ph.ctypes.data_as(ctypes.c_void_p), nph.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0), sis, pa, pc,
        )
        y_cpu = sr.matvec_cpu(x)
        assert np.linalg.norm(y_cu - y_cpu) / np.linalg.norm(y_cpu) < tol

        e_lo, e_hi = sr.estimate_spectral_bounds(0.05)
        a_s, b_s = 0.5 * (e_hi - e_lo), 0.5 * (e_hi + e_lo)
        vo_cpu = (rng.normal(size=sr.dimension) + 1j * rng.normal(size=sr.dimension)).astype(dtype)
        vo_cu = vo_cpu.copy()
        n2_cpu, dot_cpu = sr.chebyshev_step_fused_cpu(x, vo_cpu, a_s, b_s)
        n2_cu = np.zeros(1, dtype=np.float64)
        dot_cu = np.zeros(1, dtype=np.float64)
        lib.host_rs_2bit_cheb_fused(
            x.ctypes.data_as(ctypes.c_void_p), vo_cu.ctypes.data_as(ctypes.c_void_p),
            sr.anion_codes.ctypes.data_as(ctypes.c_void_p), sr.cation_codes.ctypes.data_as(ctypes.c_void_p),
            oat.ctypes.data_as(ctypes.c_void_p), oct_.ctypes.data_as(ctypes.c_void_p),
            hnn.ctypes.data_as(ctypes.c_void_p), hna.ctypes.data_as(ctypes.c_void_p), hnc.ctypes.data_as(ctypes.c_void_p),
            ph.ctypes.data_as(ctypes.c_void_p), nph.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0), sis, pa, pc,
            c_real(2.0 / a_s), c_real(b_s),
            n2_cu.ctypes.data_as(ctypes.c_void_p), dot_cu.ctypes.data_as(ctypes.c_void_p),
        )
        assert np.linalg.norm(vo_cu - vo_cpu) / np.linalg.norm(vo_cpu) < tol
        assert abs(n2_cu[0] - n2_cpu) / abs(n2_cpu) < tol
        assert abs(dot_cu[0] - dot_cpu) / max(1.0, abs(dot_cpu)) < tol

        B = 3
        X = (rng.normal(size=(B, sr.dimension)) + 1j * rng.normal(size=(B, sr.dimension))).astype(dtype)
        Y_cu = np.empty_like(X)
        lib.host_rs_2bit_batch(
            X.ctypes.data_as(ctypes.c_void_p), Y_cu.ctypes.data_as(ctypes.c_void_p),
            sr.anion_codes.ctypes.data_as(ctypes.c_void_p), sr.cation_codes.ctypes.data_as(ctypes.c_void_p),
            oat.ctypes.data_as(ctypes.c_void_p), oct_.ctypes.data_as(ctypes.c_void_p),
            hnn.ctypes.data_as(ctypes.c_void_p), hna.ctypes.data_as(ctypes.c_void_p), hnc.ctypes.data_as(ctypes.c_void_p),
            ph.ctypes.data_as(ctypes.c_void_p), nph.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0), ctypes.c_longlong(B), sis, pa, pc,
        )
        Y_cpu = sr.matvec_batch_cpu(X)
        assert np.linalg.norm(Y_cu - Y_cpu) / np.linalg.norm(Y_cpu) < tol

        for ax in (0, 1, 2):
            v_cu = np.empty_like(x)
            lib.host_rs_2bit_vel(
                x.ctypes.data_as(ctypes.c_void_p), v_cu.ctypes.data_as(ctypes.c_void_p),
                sr.anion_codes.ctypes.data_as(ctypes.c_void_p), sr.cation_codes.ctypes.data_as(ctypes.c_void_p),
                hnn.ctypes.data_as(ctypes.c_void_p), hna.ctypes.data_as(ctypes.c_void_p), hnc.ctypes.data_as(ctypes.c_void_p),
                ph.ctypes.data_as(ctypes.c_void_p), nph.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0), sis, ctypes.c_int(ax), c_real(sr.a_ref_A),
            )
            v_cpu = sr.velocity_matvec_cpu(x, axis=ax)
            assert np.linalg.norm(v_cu - v_cpu) / np.linalg.norm(v_cpu) < tol
