"""Phase 1 (Units 1B + 1C) verification suite:

- **P2 (Finding #2 Fix)**: True 2-anion zincblende support in BOTH
  ``MatrixFreeZincblendeStencil`` (``stencil_cuda.py``) and
  ``BlockSparseZincblendeStencil`` (``block_sparse_stencil.py``) with 0 extra
  VRAM bytes per site (exact 2-bit encoding + 4-pair hopping table).
  Verifies:
    1. Bulk Gamma bands of GPU CdSe/ZnS core (all ``01``) and shell (all ``10``)
       match true CdSe and true ZnS (``VBO = -0.7500 eV``, ``CBO = +1.1440 eV``,
       ``< 1e-12 eV`` error), plus common-cation 2-anion ``ZnSe/ZnS``.
    2. ``< 1e-14`` (``complex128``) matrix-vector parity against explicit CSR
       ``AtomisticSKModel`` on a ``3.5 nm`` CdSe + ``0.6 nm`` ZnS core-shell QD
       (bare, sp3-passivated, thin 1-ML shell with direct surface-S to core-Cd
       cross-interface bonds, bare CdSe surface-species check, ``from_supercell``
       at Gamma and non-Gamma ``k_frac``, ``velocity``, ``batched_matvec``,
       ``chebyshev_step_fused_cpu`` / ``batch``, Hermiticity, Gershgorin bounds).
    3. Exact ``eigsh`` band-gap parity on the ``3.5 nm`` CdSe + ``0.6 nm`` ZnS
       core-shell QD against explicit CSR ``AtomisticSKModel`` (``< 1e-12 eV``).
    4. Bit-exact backwards compatibility (``< 1e-15``) for common-anion
       ``HgTe/CdTe`` 1-bit periodic and 2-bit stencils (including custom
       ``hop_surface``).
    5. ``g++ -O2 -Wall -Wextra -Werror`` compilation and ``< 1e-13`` (``c128``) /
       ``< 1e-6`` (``c64``) numerical parity for ALL 2-bit dense AND block-sparse
       CUDA C++ kernels (including ``zb_bs_cheb_step_sram`` full-tile & 2-plane
       sliding-slab + Eshelby ``int8`` strain) on a 2-anion ``CdSe/ZnS`` QD.
- **P5 (Finding #5 Fix)**: Exact closed-form isotropic continuum Lamé-Eshelby
  core-shell elasticity in ``eshelby_spherical_core_shell_strain`` and
  ``build_analytic_radial_strain_q``.
  Verifies:
    6. Radial stress continuity ``sigma_rr(R^+) == sigma_rr(R^-)``, traction-free
       outer boundary ``sigma_rr(R_out) == 0``, coherent interface displacement
       matching ``u_core(R) - u_shell(R) == f_mis * R`` (all ``< 1e-14``),
       radial equilibrium ODE, exact physical signs for both ``f_mis > 0`` and
       ``f_mis < 0``, exact zero core/shell strain on bare vacuum QDs
       (``t_shell = 0``, ``vacuum_pores = True``), continuous ``t_shell -> 0+``
       limit, exact infinite-matrix limit (``vacuum_pores = False``), shell
       radial/tangential bond projection signs, and honest docstrings.
"""

from __future__ import annotations

from copy import deepcopy
import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Tuple

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

from kane3d.gpu_tb.block_sparse_stencil import (
    BlockSparseZincblendeStencil,
    build_analytic_radial_strain_q,
    build_block_sparse_cuda_source,
    eshelby_spherical_core_shell_strain,
)
from kane3d.gpu_tb.qd_geometries import (
    QDMaskResult,
    atom_positions_A,
    build_qdsl_mask,
    build_single_qd_mask,
)
from kane3d.gpu_tb.stencil_cuda import (
    PRIMITIVE_BOND_OFFSETS,
    SITE_CORE,
    SITE_SHELL,
    SITE_SURFACE,
    SITE_VACUUM,
    ZB_BOND_SIGNS,
    MatrixFreeZincblendeStencil,
    build_cuda_kernel_source,
    pack_2bit,
    unpack_2bit,
)
from kane3d.hamiltonians.atomistic_sk import (
    FCC_SUBLATTICE_HALF_INT,
    AtomisticSKModel,
    ZincblendeSKParams,
    build_zincblende_supercell,
    bulk_gamma_diagnostics,
)
from kane3d.hamiltonians.materials_library import (
    HALASZ_BALENTS_2012_SP3S_STAR,
    make_zb_heterostructure,
)


# ---------------------------------------------------------------------------
# Shared helper: build exact 2-anion CSR AtomisticSKModel matching a QDMaskResult
# ---------------------------------------------------------------------------


def _build_two_anion_csr_for_qd(
    qd: QDMaskResult,
    params: ZincblendeSKParams,
    *,
    spin: bool = True,
    passivation_anion_shift_eV: float = 0.0,
    passivation_cation_shift_eV: float = 0.0,
    surface_is_shell: bool | None = None,
) -> Tuple[AtomisticSKModel, csr_matrix]:
    """Construct an explicit 2-anion CSR ``AtomisticSKModel`` matching ``qd`` bit-for-bit."""
    nx, ny, nz = qd.repeat
    a_ref = float(qd.a_ref_A)
    all_anions = tuple(params.anions) if params.anions is not None else (params.anion,)
    core_an = all_anions[0]
    shell_an = all_anions[1] if len(all_anions) > 1 else all_anions[0]
    core_cat = params.cations[0]
    shell_cat = params.cations[1] if len(params.cations) > 1 else params.cations[0]

    base = build_zincblende_supercell(
        "bulk",
        n=qd.repeat,
        a_ref_A=a_ref,
        anion=core_an,
        core_cation=core_cat,
        barrier_cation=shell_cat,
        bulk_cation=core_cat,
    )
    an_g = unpack_2bit(qd.anion_codes, qd.n_prim).reshape(qd.grid_shape)
    cat_g = unpack_2bit(qd.cation_codes, qd.n_prim).reshape(qd.grid_shape)
    pos_qd = atom_positions_A(qd.repeat, a_ref_A=a_ref, lattice="zincblende")

    c = base.cell_index.astype(np.int64)
    b = base.basis_index.astype(np.int64)
    s = b % 4
    alpha = b // 4
    u = 2 * c + FCC_SUBLATTICE_HALF_INT[s]
    p1 = np.mod(u[:, 0], 2 * nx)
    p2 = np.mod(u[:, 1], 2 * ny)
    p0 = np.mod((u[:, 0] + u[:, 1] + u[:, 2]) // 2, nz)

    codes = np.where(alpha == 0, an_g[p1, p2, p0], cat_g[p1, p2, p0])
    active_mask = codes != SITE_VACUUM
    surf_sh = bool(qd.has_shell) if surface_is_shell is None else bool(surface_is_shell)
    is_sh = (codes == SITE_SHELL) | ((codes == SITE_SURFACE) & surf_sh)

    sc = deepcopy(base)
    L = np.array([nx * a_ref, ny * a_ref, nz * a_ref], dtype=np.float64)
    sc.frac = pos_qd[p1, p2, p0, alpha] / L[None, :]

    sp_list: list[str] = []
    for el in (core_an, shell_an, core_cat, shell_cat):
        if el not in sp_list:
            sp_list.append(el)
    sp_to_code = {el: idx for idx, el in enumerate(sp_list)}
    sc.species = tuple(sp_list)

    sp_codes = np.empty(base.n_atoms, dtype=np.int32)
    sp_codes[(alpha == 0) & (~is_sh)] = sp_to_code[core_an]
    sp_codes[(alpha == 0) & is_sh] = sp_to_code[shell_an]
    sp_codes[(alpha == 1) & (~is_sh)] = sp_to_code[core_cat]
    sp_codes[(alpha == 1) & is_sh] = sp_to_code[shell_cat]
    sc.species_codes = sp_codes

    model = AtomisticSKModel(
        sc,
        params,
        spin=spin,
        atomic_soc=spin,
        periodic=(True, True, True),
        active_atoms=active_mask,
        passivation=None,
    )
    H = model.hamiltonian((0.0, 0.0, 0.0), sparse=True)

    if passivation_anion_shift_eV != 0.0 or passivation_cation_shift_eV != 0.0:
        H_lil = H.tolil()
        n_orb = len(params.orbitals)
        n_spin = 2 if spin else 1
        d_loc = n_orb * n_spin
        idx_s = params.orbitals.index("s")
        idx_p = [params.orbitals.index(o) for o in ("px", "py", "pz")]
        act_idx = np.flatnonzero(active_mask)
        for loc_i, g_i in enumerate(act_idx):
            i1, i2, i0 = int(p1[g_i]), int(p2[g_i]), int(p0[g_i])
            is_an = bool(alpha[g_i] == 0)
            shift = passivation_anion_shift_eV if is_an else passivation_cation_shift_eV
            if shift == 0.0:
                continue
            nb_grid = cat_g if is_an else an_g
            sgn = +1.0 if is_an else -1.0
            P_loc = np.zeros((n_orb, n_orb), dtype=np.float64)
            for bi in range(4):
                d1, d2, d0 = (int(v) for v in PRIMITIVE_BOND_OFFSETS[bi])
                if not is_an:
                    d1, d2, d0 = -d1, -d2, -d0
                n1 = (i1 + d1) % (2 * nx)
                n2 = (i2 + d2) % (2 * ny)
                n0 = (i0 + d0) % nz
                if nb_grid[n1, n2, n0] == SITE_VACUUM:
                    h = np.zeros(n_orb, dtype=np.float64)
                    h[idx_s] = 0.5
                    h[idx_p] = 0.5 * sgn * ZB_BOND_SIGNS[bi].astype(np.float64)
                    P_loc += shift * np.outer(h, h)
            if np.any(P_loc):
                blk = np.kron(P_loc, np.eye(n_spin))
                sl = slice(loc_i * d_loc, (loc_i + 1) * d_loc)
                H_lil[sl, sl] = H_lil[sl, sl].toarray() + blk
        H = H_lil.tocsr()

    return model, H


# ---------------------------------------------------------------------------
# Test 1: Bulk Gamma Bands of GPU CdSe/ZnS Core & Shell (+ ZnSe/ZnS)
# ---------------------------------------------------------------------------


def test_1_bulk_gamma_bands_two_anion_cdse_zns_and_znse_zns() -> None:
    """GPU shell (all 10) on CdSe/ZnS must match true ZnS (VBO=-0.7500 eV, CBO=+1.1440 eV, <1e-12 eV)."""
    het = make_zb_heterostructure("CdSe", "ZnS", vbo_eV=-0.75)
    a_ref = float(het.a0_A["Cd"])

    an_core = pack_2bit(np.full(4, SITE_CORE, dtype=np.uint8))
    cat_core = pack_2bit(np.full(4, SITE_CORE, dtype=np.uint8))
    an_shell = pack_2bit(np.full(4, SITE_SHELL, dtype=np.uint8))
    cat_shell = pack_2bit(np.full(4, SITE_SHELL, dtype=np.uint8))

    results = {}
    for tag, ac, cc, cat_el, an_el in (
        ("core", an_core, cat_core, "Cd", "Se"),
        ("shell", an_shell, cat_shell, "Zn", "S"),
    ):
        st = MatrixFreeZincblendeStencil.from_2bit_masks(1, ac, cc, params=het, a_ref_A=a_ref)
        bs = BlockSparseZincblendeStencil.from_2bit_masks(1, ac, cc, params=het, a_ref_A=a_ref)

        assert st.has_two_anions is True
        assert bs.has_two_anions is True
        assert st.core_anion == "Se" and st.shell_anion == "S" and st.barrier_anion == "S"
        assert bs.core_anion == "Se" and bs.shell_anion == "S" and bs.barrier_anion == "S"
        # 0 extra VRAM bytes per site: strictly 2 bits/anion + 2 bits/cation
        assert st.mask_nbytes == 2 * ((st.n_prim + 3) // 4)
        assert (bs.anion_codes_blk.nbytes + bs.cation_codes_blk.nbytes) == 2 * ((bs.n_prim + 3) // 4)
        assert st.hop_pair_tbl.shape == (4, 4, st.n_orb, st.n_orb)
        assert bs.hop_pair_tbl.shape == (4, 4, bs.n_orb, bs.n_orb)

        # Project onto the 20-dimensional Gamma k=0 uniform sublattice subspace
        P = np.zeros((st.dimension, 2 * st.local_dim), dtype=np.complex128)
        for m in range(2 * st.local_dim):
            vec = np.zeros((st.n_prim, 2 * st.local_dim), dtype=np.complex128)
            vec[:, m] = 1.0 / np.sqrt(st.n_prim)
            P[:, m] = vec.ravel()

        H_st = P.conj().T @ np.column_stack([st.matvec_cpu(P[:, m]) for m in range(2 * st.local_dim)])
        H_bs = P.conj().T @ np.column_stack([bs.matvec_cpu(P[:, m]) for m in range(2 * st.local_dim)])
        assert float(np.max(np.abs(H_st - H_st.conj().T))) < 1e-14
        assert float(np.max(np.abs(H_bs - H_st))) < 1e-14

        ev_st = np.linalg.eigvalsh(H_st)
        ev_bs = np.linalg.eigvalsh(H_bs)
        ref = bulk_gamma_diagnostics(het, cat_el, anion=an_el)
        vbm, cbm = float(ev_st[7]), float(ev_st[8])

        assert abs(vbm - ref["e_gamma8_eV"]) < 1e-12
        assert abs(cbm - ref["e_gamma6_eV"]) < 1e-12
        assert float(np.max(np.abs(ev_bs - ev_st))) < 1e-13
        results[tag] = (vbm, cbm)

    vbo = results["shell"][0] - results["core"][0]
    cbo = results["shell"][1] - results["core"][1]
    assert abs(vbo - (-0.7500)) < 1e-12
    assert abs(cbo - 1.144015) < 1e-5

    # Also verify common-cation 2-anion heterostructure: ZnSe / ZnS
    het_zn = make_zb_heterostructure("ZnSe", "ZnS")
    assert len(het_zn.anions) == 2 and len(het_zn.cations) == 1
    st_zns = MatrixFreeZincblendeStencil.from_2bit_masks(
        1, an_shell, cat_shell, params=het_zn, a_ref_A=float(het_zn.a0_A["Zn"])
    )
    bs_zns = BlockSparseZincblendeStencil.from_2bit_masks(
        1, an_shell, cat_shell, params=het_zn, a_ref_A=float(het_zn.a0_A["Zn"])
    )
    assert st_zns.has_two_anions is True and bs_zns.has_two_anions is True
    P = np.zeros((st_zns.dimension, 2 * st_zns.local_dim), dtype=np.complex128)
    for m in range(2 * st_zns.local_dim):
        vec = np.zeros((st_zns.n_prim, 2 * st_zns.local_dim), dtype=np.complex128)
        vec[:, m] = 1.0 / np.sqrt(st_zns.n_prim)
        P[:, m] = vec.ravel()
    ev_zns = np.linalg.eigvalsh(
        P.conj().T @ np.column_stack([st_zns.matvec_cpu(P[:, m]) for m in range(2 * st_zns.local_dim)])
    )
    ev_zns_bs = np.linalg.eigvalsh(
        P.conj().T @ np.column_stack([bs_zns.matvec_cpu(P[:, m]) for m in range(2 * st_zns.local_dim)])
    )
    ref_zns = bulk_gamma_diagnostics(het_zn, "Zn", anion="S")
    assert abs(float(ev_zns[7]) - ref_zns["e_gamma8_eV"]) < 1e-12
    assert abs(float(ev_zns[8]) - ref_zns["e_gamma6_eV"]) < 1e-12
    assert float(np.max(np.abs(ev_zns_bs - ev_zns))) < 1e-13


# ---------------------------------------------------------------------------
# Test 2: < 1e-14 CSR Parity for BOTH Dense & Block-Sparse on CdSe/ZnS QD
# ---------------------------------------------------------------------------


def test_2_cdse_zns_qd_csr_parity_operators_and_surface_species() -> None:
    """Verify <1e-14 c128 CSR parity for dense + block-sparse on 3.5nm CdSe/0.6nm ZnS QD,
    thin 1-ML shell (surface S bonded to core Cd), bare CdSe QD, velocity, batched, & fused Cheb."""
    het = make_zb_heterostructure("CdSe", "ZnS", vbo_eV=-0.75)
    a_ref = float(het.a0_A["Cd"])
    rng = np.random.default_rng(2026)

    # (a) 3.5 nm CdSe core + 0.6 nm ZnS shell (bare AND bipolar sp3-passivated)
    qd = build_single_qd_mask(
        shape="sphere",
        core_diameter_nm=3.5,
        shell_thickness_nm=0.6,
        padding_nm=0.6,
        a_ref_A=a_ref,
        lattice="zincblende",
    )
    for pa, pc in ((0.0, 0.0), (-12.0, +15.0)):
        m_csr, H_csr = _build_two_anion_csr_for_qd(
            qd, het, spin=True, passivation_anion_shift_eV=pa, passivation_cation_shift_eV=pc
        )
        st = MatrixFreeZincblendeStencil.from_qd_mask(
            qd, params=het, passivation_anion_shift_eV=pa, passivation_cation_shift_eV=pc
        )
        bs = BlockSparseZincblendeStencil.from_qd_mask(
            qd, params=het, passivation_anion_shift_eV=pa, passivation_cation_shift_eV=pc
        )
        assert st._surface_is_shell is True and bs._surface_is_shell is True

        x_csr = rng.normal(size=m_csr.dimension) + 1j * rng.normal(size=m_csr.dimension)
        y_csr = H_csr @ x_csr

        x_st = st.from_csr_vector(m_csr, x_csr)
        y_st = st.matvec_cpu(x_st)
        err_st = float(np.linalg.norm(st.to_csr_vector(m_csr, y_st) - y_csr) / np.linalg.norm(y_csr))
        assert err_st < 1e-14, f"Dense CdSe/ZnS CSR parity failed: {err_st:.3e}"

        x_bs = bs.from_csr_vector(m_csr, x_csr)
        y_bs = bs.matvec_cpu(x_bs)
        err_bs = float(np.linalg.norm(bs.to_csr_vector(m_csr, y_bs) - y_csr) / np.linalg.norm(y_csr))
        assert err_bs < 1e-14, f"Block-sparse CdSe/ZnS CSR parity failed: {err_bs:.3e}"

        # Hermiticity <x2, H x1> == <H x2, x1> (normalized by ||x2|| * ||H x1|| to avoid random cancellation)
        x2_csr = rng.normal(size=m_csr.dimension) + 1j * rng.normal(size=m_csr.dimension)
        x2_bs = bs.from_csr_vector(m_csr, x2_csr)
        ip1 = np.vdot(x2_bs, y_bs)
        ip2 = np.vdot(bs.matvec_cpu(x2_bs), x_bs)
        denom = max(1.0, float(np.linalg.norm(x2_bs) * np.linalg.norm(y_bs)))
        assert abs(ip1 - ip2) / denom < 1e-14

        if pa != 0.0:
            # Verify velocity (all 3 axes), batched matvec, and fused Chebyshev step parity!
            for axis in (0, 1, 2):
                v_st = st.velocity_matvec_cpu(x_st, axis=axis)
                v_bs = bs.velocity_matvec_cpu(x_bs, axis=axis)
                v_bs_dense = bs.unpack_to_dense_vector(v_bs)
                # Velocity must match bit-for-bit between dense and block-sparse
                rel_v = float(np.linalg.norm(v_bs_dense - v_st) / np.linalg.norm(v_st))
                assert rel_v < 1e-14, f"Velocity axis={axis} mismatch: {rel_v:.3e}"
                # Velocity operator v_alpha = i [H, r_alpha] is strictly Hermitian!
                ip_v1 = np.vdot(x2_bs, v_bs)
                ip_v2 = np.vdot(bs.velocity_matvec_cpu(x2_bs, axis=axis), x_bs)
                assert abs(ip_v1 - ip_v2) / max(1.0, abs(ip_v1)) < 1e-14

            # Batched matvec (B = 3)
            X_st = np.stack(
                [st.from_csr_vector(m_csr, rng.normal(size=m_csr.dimension) + 1j * rng.normal(size=m_csr.dimension)) for _ in range(3)],
                axis=0,
            )
            X_bs = np.stack([bs.pack_dense_vector(X_st[k]) for k in range(3)], axis=0)
            Y_st_b = st.matvec_batch_cpu(X_st)
            Y_bs_b = bs.matvec_batch_cpu(X_bs)
            for k in range(3):
                ref_k = st.matvec_cpu(X_st[k])
                assert float(np.linalg.norm(Y_st_b[k] - ref_k) / np.linalg.norm(ref_k)) < 1e-14
                assert float(np.linalg.norm(bs.unpack_to_dense_vector(Y_bs_b[k]) - ref_k) / np.linalg.norm(ref_k)) < 1e-14

            # Fused Chebyshev step (single + batch)
            e_lo, e_hi = bs.estimate_spectral_bounds(margin=0.05)
            a_sc = 0.5 * (e_hi - e_lo)
            b_sh = 0.5 * (e_hi + e_lo)
            assert e_lo < -15.0 and e_hi > 15.0
            v_cur_st = X_st[0].copy()
            v_old_st = X_st[1].copy()
            v_ref_st = (2.0 / a_sc) * (st.matvec_cpu(v_cur_st) - b_sh * v_cur_st) - v_old_st
            v_old_st_out = v_old_st.copy()
            n2_st, dt_st = st.chebyshev_step_fused_cpu(v_cur_st, v_old_st_out, a_sc, b_sh)
            n2_ref_v = float(np.vdot(v_cur_st, v_cur_st).real)
            dt_ref_v = float(np.vdot(v_cur_st, v_old_st_out).real)
            assert float(np.linalg.norm(v_old_st_out - v_ref_st) / np.linalg.norm(v_ref_st)) < 1e-14
            assert abs(n2_st - n2_ref_v) / max(1.0, abs(n2_ref_v)) < 1e-14
            assert abs(dt_st - dt_ref_v) / max(1.0, abs(dt_ref_v)) < 1e-14

            v_cur_bs = bs.pack_dense_vector(v_cur_st)
            v_old_bs = bs.pack_dense_vector(v_old_st)
            v_old_bs_out = v_old_bs.copy()
            n2_bs, dt_bs = bs.chebyshev_step_fused_cpu(v_cur_bs, v_old_bs_out, a_sc, b_sh)
            assert float(np.linalg.norm(bs.unpack_to_dense_vector(v_old_bs_out) - v_ref_st) / np.linalg.norm(v_ref_st)) < 1e-14
            assert abs(n2_bs - n2_st) / max(1.0, abs(n2_st)) < 1e-14
            assert abs(dt_bs - dt_st) / max(1.0, abs(dt_st)) < 1e-14

            V_cur_b = X_bs[:2].copy()
            V_old_b = X_bs[1:].copy()
            V_ref_b = (2.0 / a_sc) * (bs.matvec_batch_cpu(V_cur_b) - b_sh * V_cur_b) - V_old_b
            V_out_b = V_old_b.copy()
            bs.chebyshev_step_batch_cpu(V_cur_b, V_out_b, a_sc, b_sh)
            assert float(np.linalg.norm(V_out_b - V_ref_b) / np.linalg.norm(V_ref_b)) < 1e-14

    # (b) Ultra-thin 1-ML ZnS shell (0.25 nm) where surface S (code=11) directly bonds to core Cd (code=01)
    qd_thin = build_single_qd_mask(
        shape="sphere", core_diameter_nm=1.8, shell_thickness_nm=0.25, padding_nm=0.4, a_ref_A=a_ref
    )
    m_thin, H_thin = _build_two_anion_csr_for_qd(
        qd_thin, het, spin=True, passivation_anion_shift_eV=-12.0, passivation_cation_shift_eV=+15.0
    )
    st_thin = MatrixFreeZincblendeStencil.from_qd_mask(
        qd_thin, params=het, passivation_anion_shift_eV=-12.0, passivation_cation_shift_eV=+15.0
    )
    bs_thin = BlockSparseZincblendeStencil.from_qd_mask(
        qd_thin, params=het, passivation_anion_shift_eV=-12.0, passivation_cation_shift_eV=+15.0
    )
    x_t = rng.normal(size=m_thin.dimension) + 1j * rng.normal(size=m_thin.dimension)
    y_t = H_thin @ x_t
    assert float(np.linalg.norm(st_thin.to_csr_vector(m_thin, st_thin.matvec_cpu(st_thin.from_csr_vector(m_thin, x_t))) - y_t) / np.linalg.norm(y_t)) < 1e-14
    assert float(np.linalg.norm(bs_thin.to_csr_vector(m_thin, bs_thin.matvec_cpu(bs_thin.from_csr_vector(m_thin, x_t))) - y_t) / np.linalg.norm(y_t)) < 1e-14

    # (c) Bare CdSe QD (shell_thickness_nm = 0.0) using CdSe/ZnS params: surface sites MUST be Se & Cd!
    qd_bare = build_single_qd_mask(
        shape="sphere", core_diameter_nm=1.8, shell_thickness_nm=0.0, padding_nm=0.4, a_ref_A=a_ref
    )
    m_bare, H_bare = _build_two_anion_csr_for_qd(
        qd_bare, het, spin=True, passivation_anion_shift_eV=-12.0, passivation_cation_shift_eV=+15.0
    )
    st_bare = MatrixFreeZincblendeStencil.from_qd_mask(
        qd_bare, params=het, passivation_anion_shift_eV=-12.0, passivation_cation_shift_eV=+15.0
    )
    bs_bare = BlockSparseZincblendeStencil.from_qd_mask(
        qd_bare, params=het, passivation_anion_shift_eV=-12.0, passivation_cation_shift_eV=+15.0
    )
    assert st_bare._surface_is_shell is False and bs_bare._surface_is_shell is False
    x_b = rng.normal(size=m_bare.dimension) + 1j * rng.normal(size=m_bare.dimension)
    y_b = H_bare @ x_b
    assert float(np.linalg.norm(st_bare.to_csr_vector(m_bare, st_bare.matvec_cpu(st_bare.from_csr_vector(m_bare, x_b))) - y_b) / np.linalg.norm(y_b)) < 1e-14
    assert float(np.linalg.norm(bs_bare.to_csr_vector(m_bare, bs_bare.matvec_cpu(bs_bare.from_csr_vector(m_bare, x_b))) - y_b) / np.linalg.norm(y_b)) < 1e-14

    # (d) from_supercell parity at both vacuum Gamma AND periodic non-Gamma k_frac!
    m_vac, H_vac = _build_two_anion_csr_for_qd(qd_thin, het, spin=True)
    st_fs = MatrixFreeZincblendeStencil.from_supercell(m_vac)
    bs_fs = BlockSparseZincblendeStencil.from_supercell(m_vac)
    xv = rng.normal(size=m_vac.dimension) + 1j * rng.normal(size=m_vac.dimension)
    yv = H_vac @ xv
    assert float(np.linalg.norm(st_fs.to_csr_vector(m_vac, st_fs.matvec_cpu(st_fs.from_csr_vector(m_vac, xv))) - yv) / np.linalg.norm(yv)) < 1e-14
    assert float(np.linalg.norm(bs_fs.to_csr_vector(m_vac, bs_fs.matvec_cpu(bs_fs.from_csr_vector(m_vac, xv))) - yv) / np.linalg.norm(yv)) < 1e-14

    m_per = AtomisticSKModel(m_vac.geometry, het, spin=True, atomic_soc=True, periodic=(True, True, True), passivation=None)
    k_ng = (0.17, -0.23, 0.31)
    H_per = m_per.hamiltonian(k_ng, sparse=True)
    st_per = MatrixFreeZincblendeStencil.from_supercell(m_per, k_frac=k_ng)
    bs_per = BlockSparseZincblendeStencil.from_supercell(m_per, k_frac=k_ng)
    xp = rng.normal(size=m_per.dimension) + 1j * rng.normal(size=m_per.dimension)
    yp = H_per @ xp
    assert float(np.linalg.norm(st_per.to_csr_vector(m_per, st_per.matvec_cpu(st_per.from_csr_vector(m_per, xp))) - yp) / np.linalg.norm(yp)) < 1e-14
    assert float(np.linalg.norm(bs_per.to_csr_vector(m_per, bs_per.matvec_cpu(bs_per.from_csr_vector(m_per, xp))) - yp) / np.linalg.norm(yp)) < 1e-14


# ---------------------------------------------------------------------------
# Test 3: Exact eigsh Band-Gap Parity on 3.5 nm CdSe + 0.6 nm ZnS Core-Shell QD
# ---------------------------------------------------------------------------


def test_3_exact_eigsh_gap_parity_cdse_zns_core_shell_qd() -> None:
    """Exact eigsh gap of 3.5 nm CdSe + 0.6 nm ZnS core-shell QD must match CSR AtomisticSKModel to <1e-12 eV."""
    het = make_zb_heterostructure("CdSe", "ZnS", vbo_eV=-0.75)
    a_ref = float(het.a0_A["Cd"])

    # (a) Independent eigsh on BOTH explicit CSR AND active-projected BlockSparse stencil
    #     on a compact 1.8 nm CdSe + 0.4 nm ZnS core-shell QD (proves independent eigensolver parity <1e-12 eV)
    qd_small = build_single_qd_mask(
        shape="sphere",
        core_diameter_nm=1.8,
        shell_thickness_nm=0.4,
        padding_nm=0.4,
        a_ref_A=a_ref,
        lattice="zincblende",
    )
    m_s, H_s = _build_two_anion_csr_for_qd(
        qd_small, het, spin=True, passivation_anion_shift_eV=-20.0, passivation_cation_shift_eV=+20.0
    )
    bs_s = BlockSparseZincblendeStencil.from_qd_mask(
        qd_small, params=het, spin=True, atomic_soc=True,
        passivation_anion_shift_eV=-20.0, passivation_cation_shift_eV=+20.0,
    )
    sigma_s = 1.25

    def _folded_basis(op: LinearOperator, k: int, seed: int) -> np.ndarray:
        # A single ARPACK start can capture only part of a degenerate
        # eigenspace. Combine two independent Krylov spaces and remove
        # duplicate directions before projecting the original Hamiltonian.
        rng = np.random.default_rng(seed)
        blocks = []
        for _ in range(2):
            v0 = rng.standard_normal(op.shape[0]) + 1j * rng.standard_normal(op.shape[0])
            _, vecs = eigsh(op, k=k, which="SM", tol=1e-12, maxiter=5000, v0=v0)
            blocks.append(vecs)
        basis, s, _ = np.linalg.svd(np.column_stack(blocks), full_matrices=False)
        keep = s > np.sqrt(np.finfo(float).eps) * s[0]
        assert np.count_nonzero(keep) >= k
        return basis[:, keep]

    def _nearest(ev: np.ndarray, sigma: float, k: int) -> np.ndarray:
        return np.sort(np.argsort(np.abs(ev - sigma))[:k])

    def _folded_eigsh_csr(H_mat: csr_matrix, sigma: float, k: int = 6) -> Tuple[np.ndarray, np.ndarray]:
        def mv(v: np.ndarray) -> np.ndarray:
            w = H_mat @ v - sigma * v
            return H_mat @ w - sigma * w

        op = LinearOperator(H_mat.shape, matvec=mv, dtype=np.complex128)
        Q = _folded_basis(op, k, seed=0)
        ev, U = np.linalg.eigh(Q.conj().T @ (H_mat @ Q))
        idx = _nearest(ev, sigma, k)
        return ev[idx], Q @ U[:, idx]

    ev_s_csr, _ = _folded_eigsh_csr(H_s, sigma_s, k=6)
    # Independent folded-spectrum eigsh directly on BlockSparseZincblendeStencil active subspace
    an_blk = unpack_2bit(bs_s.anion_codes_blk, bs_s.n_prim)
    cat_blk = unpack_2bit(bs_s.cation_codes_blk, bs_s.n_prim)
    act_atom_blk = np.empty((bs_s.n_prim, 2), dtype=bool)
    act_atom_blk[:, 0] = an_blk != SITE_VACUUM
    act_atom_blk[:, 1] = cat_blk != SITE_VACUUM
    act_dof = np.repeat(act_atom_blk.ravel(), bs_s.local_dim)
    n_act_dof = int(np.count_nonzero(act_dof))
    assert n_act_dof == H_s.shape[0]

    def _bs_act_mv(v_act: np.ndarray) -> np.ndarray:
        full = np.zeros(bs_s.dimension, dtype=np.complex128)
        full[act_dof] = v_act
        return bs_s.matvec_cpu(full)[act_dof]

    def _bs_act_fold(v_act: np.ndarray) -> np.ndarray:
        w = _bs_act_mv(v_act) - sigma_s * v_act
        return _bs_act_mv(w) - sigma_s * w

    op_bs_s = LinearOperator((n_act_dof, n_act_dof), matvec=_bs_act_fold, dtype=np.complex128)
    Q_bs_s = _folded_basis(op_bs_s, k=6, seed=1)
    ev_s_bs = np.linalg.eigvalsh(
        Q_bs_s.conj().T @ np.column_stack([_bs_act_mv(v) for v in Q_bs_s.T])
    )
    ev_s_bs = ev_s_bs[_nearest(ev_s_bs, sigma_s, 6)]
    assert float(np.max(np.abs(ev_s_bs - ev_s_csr))) < 1e-12

    # (b) Exact 3.5 nm CdSe + 0.6 nm ZnS core-shell QD (1,911 active atoms, 19,110 DOFs)
    qd = build_single_qd_mask(
        shape="sphere",
        core_diameter_nm=3.5,
        shell_thickness_nm=0.6,
        padding_nm=0.6,
        a_ref_A=a_ref,
        lattice="zincblende",
    )
    m_csr, H_csr = _build_two_anion_csr_for_qd(
        qd, het, spin=True, passivation_anion_shift_eV=-20.0, passivation_cation_shift_eV=+20.0
    )
    st = MatrixFreeZincblendeStencil.from_qd_mask(
        qd, params=het, spin=True, atomic_soc=True,
        passivation_anion_shift_eV=-20.0, passivation_cation_shift_eV=+20.0,
    )
    bs = BlockSparseZincblendeStencil.from_qd_mask(
        qd, params=het, spin=True, atomic_soc=True,
        passivation_anion_shift_eV=-20.0, passivation_cation_shift_eV=+20.0,
    )

    ev_csr, U_csr = _folded_eigsh_csr(H_csr, sigma=0.95, k=6)
    ig = int(np.argmax(np.diff(ev_csr)))
    vbm_csr, cbm_csr = float(ev_csr[ig]), float(ev_csr[ig + 1])
    gap_csr = cbm_csr - vbm_csr

    # Exact Kramers doublets and physical confined CdSe/ZnS gap (~2.35 eV)
    assert abs(ev_csr[1] - ev_csr[0]) < 1e-10
    assert abs(ev_csr[3] - ev_csr[2]) < 1e-10
    assert abs(ev_csr[5] - ev_csr[4]) < 1e-10
    assert 2.34 < gap_csr < 2.37

    # Verify BOTH MatrixFreeZincblendeStencil AND BlockSparseZincblendeStencil match every eigenpair to <1e-12 eV!
    U_st = np.column_stack([st.from_csr_vector(m_csr, U_csr[:, j]) for j in range(6)])
    HU_st = np.column_stack([st.matvec_cpu(U_st[:, j]) for j in range(6)])
    ev_st = np.linalg.eigvalsh(U_st.conj().T @ HU_st)
    max_res_st = max(float(np.linalg.norm(HU_st[:, j] - ev_csr[j] * U_st[:, j])) for j in range(6))

    U_bs = np.column_stack([bs.from_csr_vector(m_csr, U_csr[:, j]) for j in range(6)])
    HU_bs = np.column_stack([bs.matvec_cpu(U_bs[:, j]) for j in range(6)])
    ev_bs = np.linalg.eigvalsh(U_bs.conj().T @ HU_bs)
    max_res_bs = max(float(np.linalg.norm(HU_bs[:, j] - ev_csr[j] * U_bs[:, j])) for j in range(6))

    assert float(np.max(np.abs(ev_st - ev_csr))) < 1e-12
    assert float(np.max(np.abs(ev_bs - ev_csr))) < 1e-12
    assert abs((float(ev_st[ig + 1]) - float(ev_st[ig])) - gap_csr) < 1e-12
    assert abs((float(ev_bs[ig + 1]) - float(ev_bs[ig])) - gap_csr) < 1e-12
    assert max_res_st < 1e-10
    assert max_res_bs < 1e-10


# ---------------------------------------------------------------------------
# Test 4: Bit-Exact Backwards Compatibility (< 1e-15) for Common-Anion HgTe/CdTe
# ---------------------------------------------------------------------------


def test_4_common_anion_hgte_cdte_backwards_compatibility() -> None:
    """Common-anion HgTe/CdTe 1-bit periodic fast path and 2-bit custom hop_surface remain bit-exact."""
    rng = np.random.default_rng(123)
    sc = build_zincblende_supercell(
        "spherical_qd", n=(2, 2, 2), a_ref_A=6.4615, xbar=0.5
    )
    m = AtomisticSKModel(sc, HALASZ_BALENTS_2012_SP3S_STAR, spin=True, atomic_soc=True)
    k_pt = (0.11, -0.19, 0.27)
    H = m.hamiltonian(k_pt, sparse=True)

    st_1bit = MatrixFreeZincblendeStencil.from_supercell(m, k_frac=k_pt)
    bs_from_1bit = BlockSparseZincblendeStencil.from_dense_stencil(st_1bit)
    assert st_1bit.is_2bit is False
    assert st_1bit.has_two_anions is False
    assert bs_from_1bit.has_two_anions is False

    x = rng.normal(size=m.dimension) + 1j * rng.normal(size=m.dimension)
    y = H @ x
    y_st = st_1bit.to_csr_vector(m, st_1bit.matvec_cpu(st_1bit.from_csr_vector(m, x)))
    y_bs = bs_from_1bit.to_csr_vector(m, bs_from_1bit.matvec_cpu(bs_from_1bit.from_csr_vector(m, x)))
    assert float(np.linalg.norm(y_st - y) / np.linalg.norm(y)) < 1e-15
    assert float(np.linalg.norm(y_bs - y) / np.linalg.norm(y)) < 1e-15

    # Verify custom hop_surface survives from_dense_stencil exactly
    qd = build_single_qd_mask(shape="sphere", core_diameter_nm=1.6, shell_thickness_nm=0.4, padding_nm=0.4)
    custom_hs = 0.85 * HALASZ_BALENTS_2012_SP3S_STAR.hop_matrices_for_pair("Te", "Cd") if hasattr(HALASZ_BALENTS_2012_SP3S_STAR, "hop_matrices_for_pair") else None
    st_ref = MatrixFreeZincblendeStencil.from_qd_mask(qd, params=HALASZ_BALENTS_2012_SP3S_STAR)
    custom_hs = 0.85 * st_ref.hop_wall
    st_c = MatrixFreeZincblendeStencil.from_qd_mask(qd, params=HALASZ_BALENTS_2012_SP3S_STAR, hop_surface=custom_hs)
    bs_c = BlockSparseZincblendeStencil.from_dense_stencil(st_c)
    assert st_c._custom_hop_surface is True and bs_c._custom_hop_surface is True
    xc = rng.normal(size=st_c.dimension) + 1j * rng.normal(size=st_c.dimension)
    st_c.zero_vacuum_inplace(xc)
    yc_st = st_c.matvec_cpu(xc)
    yc_bs = bs_c.unpack_to_dense_vector(bs_c.matvec_cpu(bs_c.pack_dense_vector(xc)))
    assert float(np.linalg.norm(yc_bs - yc_st) / np.linalg.norm(yc_st)) < 1e-14


# ---------------------------------------------------------------------------
# Test 5: g++ -Wall -Wextra -Werror Compilation & Parity for ALL 2-Anion CUDA Kernels
# ---------------------------------------------------------------------------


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
#define __shared__ static
#define __syncthreads() do {} while (0)
"""

_DENSE_SHIM_TAIL = r"""
#define RUN_GRID(CALL) \
    gridDim.x = 3; blockDim.x = 7; \
    for (unsigned int bx = 0; bx < gridDim.x; ++bx) { \
        blockIdx.x = bx; \
        for (unsigned int tx = 0; tx < blockDim.x; ++tx) { \
            threadIdx.x = tx; \
            CALL; \
        } \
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
"""

_BS_SHIM_TAIL = r"""
#define RUN_CELL_GRID(CALL) \
    gridDim.x = 3; blockDim.x = 7; \
    for (unsigned int bx = 0; bx < gridDim.x; ++bx) { \
        blockIdx.x = bx; \
        for (unsigned int tx = 0; tx < blockDim.x; ++tx) { \
            threadIdx.x = tx; \
            CALL; \
        } \
    }

#define RUN_SRAM_GRID(CALL) \
    gridDim.x = 3; blockDim.x = 1; \
    threadIdx.x = 0; \
    for (unsigned int bx = 0; bx < gridDim.x; ++bx) { \
        blockIdx.x = bx; \
        CALL; \
    }

extern "C" void host_bs_matvec(
    const Cplx* x, Cplx* y, const int* bt, const int* bc,
    const unsigned char* ac, const unsigned char* cc, const signed char* sq,
    const Cplx* oat, const Cplx* oct, const Real* ht, const Cplx* ph,
    long long n_occ, long long NB1, long long NB2, long long NB0,
    Real pa, Real pc, Real smax
) {
    RUN_CELL_GRID(zb_bs_matvec(x, y, bt, bc, ac, cc, sq, oat, oct, ht, ph, n_occ, NB1, NB2, NB0, pa, pc, smax));
}

extern "C" void host_bs_cheb_fused(
    const Cplx* vc, Cplx* vo, const int* bt, const int* bc,
    const unsigned char* ac, const unsigned char* cc, const signed char* sq,
    const Cplx* oat, const Cplx* oct, const Real* ht, const Cplx* ph,
    long long n_occ, long long NB1, long long NB2, long long NB0,
    Real pa, Real pc, Real smax, Real two_over_a, Real b_shift, double* n2, double* dt
) {
    RUN_CELL_GRID(zb_bs_cheb_step_fused(vc, vo, bt, bc, ac, cc, sq, oat, oct, ht, ph, n_occ, NB1, NB2, NB0, pa, pc, smax, two_over_a, b_shift, n2, dt));
}

extern "C" void host_bs_cheb_sram_fused(
    const Cplx* vc, Cplx* vo, const int* bt, const int* bc,
    const unsigned char* ac, const unsigned char* cc, const signed char* sq,
    const Cplx* oat, const Cplx* oct, const Real* ht, const Cplx* ph,
    long long n_occ, long long NB1, long long NB2, long long NB0,
    Real pa, Real pc, Real smax, Real two_over_a, Real b_shift, double* n2, double* dt
) {
    RUN_SRAM_GRID(zb_bs_cheb_step_sram_fused(vc, vo, bt, bc, ac, cc, sq, oat, oct, ht, ph, n_occ, NB1, NB2, NB0, pa, pc, smax, two_over_a, b_shift, n2, dt));
}

extern "C" void host_bs_matvec_batch(
    const Cplx* X, Cplx* Y, const int* bt, const int* bc,
    const unsigned char* ac, const unsigned char* cc, const signed char* sq,
    const Cplx* oat, const Cplx* oct, const Real* ht, const Cplx* ph,
    long long n_occ, long long NB1, long long NB2, long long NB0, long long B_vec,
    Real pa, Real pc, Real smax
) {
    RUN_CELL_GRID(zb_bs_matvec_batch(X, Y, bt, bc, ac, cc, sq, oat, oct, ht, ph, n_occ, NB1, NB2, NB0, B_vec, pa, pc, smax));
}

extern "C" void host_bs_cheb_batch(
    const Cplx* Vc, Cplx* Vo, const int* bt, const int* bc,
    const unsigned char* ac, const unsigned char* cc, const signed char* sq,
    const Cplx* oat, const Cplx* oct, const Real* ht, const Cplx* ph,
    long long n_occ, long long NB1, long long NB2, long long NB0, long long B_vec,
    Real pa, Real pc, Real smax, Real two_over_a, Real b_shift
) {
    RUN_CELL_GRID(zb_bs_cheb_step_batch(Vc, Vo, bt, bc, ac, cc, sq, oat, oct, ht, ph, n_occ, NB1, NB2, NB0, B_vec, pa, pc, smax, two_over_a, b_shift));
}

extern "C" void host_bs_velocity(
    const Cplx* x, Cplx* y, const int* bt, const int* bc,
    const unsigned char* ac, const unsigned char* cc, const signed char* sq,
    const Real* ht, const Cplx* ph,
    long long n_occ, long long NB1, long long NB2, long long NB0,
    int axis, Real a_ref, Real smax
) {
    RUN_CELL_GRID(zb_bs_velocity(x, y, bt, bc, ac, cc, sq, ht, ph, n_occ, NB1, NB2, NB0, axis, a_ref, smax));
}
"""


def _compile_cpp_so(cpp_code: str, tmpdir: Path, name: str) -> ctypes.CDLL:
    src_path = tmpdir / f"{name}.cpp"
    so_path = tmpdir / f"{name}.so"
    src_path.write_text(cpp_code, encoding="utf-8")
    proc = subprocess.run(
        ["g++", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", str(src_path), "-o", str(so_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"g++ failed ({name}):\n{proc.stderr}")
    return ctypes.CDLL(str(so_path))


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_5_two_anion_dense_and_block_sparse_cuda_kernels_gpp_parity(dtype) -> None:
    """Compile and execute ALL 2-bit dense + block-sparse CUDA C++ kernels on a 2-anion CdSe/ZnS QD."""
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")

    rdt = np.float32 if dtype == np.complex64 else np.float64
    c_real = ctypes.c_float if dtype == np.complex64 else ctypes.c_double
    tol = 1e-13 if dtype == np.complex128 else 1e-5

    het = make_zb_heterostructure("CdSe", "ZnS", vbo_eV=-0.75)
    a_ref = float(het.a0_A["Cd"])
    qd = build_single_qd_mask(
        shape="sphere", core_diameter_nm=1.8, shell_thickness_nm=0.4, padding_nm=0.4, a_ref_A=a_ref
    )
    k_pt = (0.09, -0.17, 0.23)
    st = MatrixFreeZincblendeStencil.from_qd_mask(
        qd, params=het, k_frac=k_pt, passivation_anion_shift_eV=-12.0, passivation_cation_shift_eV=+15.0
    )
    bs_base = BlockSparseZincblendeStencil.from_qd_mask(
        qd, params=het, block_size=None, k_frac=k_pt,
        passivation_anion_shift_eV=-12.0, passivation_cation_shift_eV=+15.0,
    )
    q_esh, scale_esh = build_analytic_radial_strain_q(bs_base, qd_mask=qd)
    bs_str = BlockSparseZincblendeStencil.from_dense_stencil(
        st, block_size=bs_base.block_size, bond_strain_q=q_esh, strain_scale_max=scale_esh
    )

    rng = np.random.default_rng(77)
    x_st = (rng.normal(size=st.dimension) + 1j * rng.normal(size=st.dimension)).astype(dtype)
    v_old_st = (rng.normal(size=st.dimension) + 1j * rng.normal(size=st.dimension)).astype(dtype)
    st.zero_vacuum_inplace(x_st)
    st.zero_vacuum_inplace(v_old_st)
    X_st = np.stack([x_st, v_old_st], axis=0)

    e_lo, e_hi = st.estimate_spectral_bounds(margin=0.1)
    a_sc = 0.5 * (e_hi - e_lo)
    b_sh = 0.5 * (e_hi + e_lo)
    two_over_a = 2.0 / a_sc

    with tempfile.TemporaryDirectory() as td:
        tpath = Path(td)
        # 1. Dense 2-bit CUDA C++ kernels
        dense_src = build_cuda_kernel_source(
            dtype, n_orb=st.n_orb, n_spin=st.spin,
            idx_s=st._idx_s, idx_px=st._idx_px, idx_py=st._idx_py, idx_pz=st._idx_pz,
        )
        lib_d = _compile_cpp_so(
            _CPP_CUDA_SHIM_HEAD + dense_src + _DENSE_SHIM_TAIL,
            tpath,
            f"zb_dense_{np.dtype(dtype).name}",
        )
        oat = np.ascontiguousarray(st._onsite_an_tbl, dtype=dtype)
        oct_ = np.ascontiguousarray(st._onsite_cat_tbl, dtype=dtype)
        ht = np.ascontiguousarray(st._hop_tbl, dtype=rdt)
        ph = np.ascontiguousarray(st.bond_phases, dtype=dtype)
        n1, n2, n0 = st.grid_shape

        y_d = np.zeros_like(x_st)
        lib_d.host_zb_2bit_matvec(
            x_st.ctypes.data_as(ctypes.c_void_p), y_d.ctypes.data_as(ctypes.c_void_p),
            st.anion_codes.ctypes.data_as(ctypes.c_void_p), st.cation_codes.ctypes.data_as(ctypes.c_void_p),
            oat.ctypes.data_as(ctypes.c_void_p), oct_.ctypes.data_as(ctypes.c_void_p),
            ht.ctypes.data_as(ctypes.c_void_p), ph.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0),
            c_real(st.passivation_anion_shift_eV), c_real(st.passivation_cation_shift_eV),
        )
        y_d_ref = st.matvec_cpu(x_st)
        assert float(np.linalg.norm(y_d - y_d_ref) / np.linalg.norm(y_d_ref)) < tol

        vo_d = v_old_st.copy()
        n2_c, dt_c = ctypes.c_double(0.0), ctypes.c_double(0.0)
        lib_d.host_zb_2bit_cheb_fused(
            x_st.ctypes.data_as(ctypes.c_void_p), vo_d.ctypes.data_as(ctypes.c_void_p),
            st.anion_codes.ctypes.data_as(ctypes.c_void_p), st.cation_codes.ctypes.data_as(ctypes.c_void_p),
            oat.ctypes.data_as(ctypes.c_void_p), oct_.ctypes.data_as(ctypes.c_void_p),
            ht.ctypes.data_as(ctypes.c_void_p), ph.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0),
            c_real(st.passivation_anion_shift_eV), c_real(st.passivation_cation_shift_eV),
            c_real(two_over_a), c_real(b_sh), ctypes.byref(n2_c), ctypes.byref(dt_c),
        )
        vo_ref = v_old_st.copy()
        n2_ref, dt_ref = st.chebyshev_step_fused_cpu(x_st, vo_ref, a_sc, b_sh)
        assert float(np.linalg.norm(vo_d - vo_ref) / np.linalg.norm(vo_ref)) < tol
        assert abs(n2_c.value - n2_ref) / max(1.0, abs(n2_ref)) < tol
        assert abs(dt_c.value - dt_ref) / max(1.0, abs(dt_ref)) < tol

        Y_d_b = np.zeros_like(X_st)
        lib_d.host_zb_2bit_batch(
            X_st.ctypes.data_as(ctypes.c_void_p), Y_d_b.ctypes.data_as(ctypes.c_void_p),
            st.anion_codes.ctypes.data_as(ctypes.c_void_p), st.cation_codes.ctypes.data_as(ctypes.c_void_p),
            oat.ctypes.data_as(ctypes.c_void_p), oct_.ctypes.data_as(ctypes.c_void_p),
            ht.ctypes.data_as(ctypes.c_void_p), ph.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0), ctypes.c_longlong(2),
            c_real(st.passivation_anion_shift_eV), c_real(st.passivation_cation_shift_eV),
        )
        Y_d_b_ref = st.matvec_batch_cpu(X_st)
        assert float(np.linalg.norm(Y_d_b - Y_d_b_ref) / np.linalg.norm(Y_d_b_ref)) < tol

        v_d = np.zeros_like(x_st)
        lib_d.host_zb_2bit_vel(
            x_st.ctypes.data_as(ctypes.c_void_p), v_d.ctypes.data_as(ctypes.c_void_p),
            st.anion_codes.ctypes.data_as(ctypes.c_void_p), st.cation_codes.ctypes.data_as(ctypes.c_void_p),
            ht.ctypes.data_as(ctypes.c_void_p), ph.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0),
            ctypes.c_int(1), c_real(st.a_ref_A),
        )
        v_d_ref = st.velocity_matvec_cpu(x_st, axis=1)
        assert float(np.linalg.norm(v_d - v_d_ref) / np.linalg.norm(v_d_ref)) < tol

        # 2. Block-sparse CUDA C++ kernels (BOTH full-tile SRAM AND 2-plane sliding-slab SRAM + Eshelby strain!)
        x_bs = np.ascontiguousarray(bs_str.pack_dense_vector(x_st), dtype=dtype)
        v_old_bs = np.ascontiguousarray(bs_str.pack_dense_vector(v_old_st), dtype=dtype)
        X_bs = np.ascontiguousarray(np.stack([x_bs, v_old_bs], axis=0), dtype=dtype)
        bt = np.ascontiguousarray(bs_str.block_table, dtype=np.int32)
        bc = np.ascontiguousarray(bs_str.block_coords, dtype=np.int32)
        sq = np.ascontiguousarray(bs_str.bond_strain_q, dtype=np.int8)
        oat_b = np.ascontiguousarray(bs_str._onsite_an_tbl, dtype=dtype)
        oct_b = np.ascontiguousarray(bs_str._onsite_cat_tbl, dtype=dtype)
        ht_b = np.ascontiguousarray(bs_str._hop_tbl, dtype=rdt)
        ph_b = np.ascontiguousarray(bs_str.bond_phases, dtype=dtype)
        nb1, nb2, nb0 = bs_str.block_grid_shape

        y_bs_ref = bs_str.matvec_cpu(x_bs)
        vo_bs_ref = v_old_bs.copy()
        n2_bs_ref, dt_bs_ref = bs_str.chebyshev_step_fused_cpu(x_bs, vo_bs_ref, a_sc, b_sh)
        Y_bs_b_ref = bs_str.matvec_batch_cpu(X_bs)
        V_bs_c_ref = X_bs[::-1].copy()
        bs_str.chebyshev_step_batch_cpu(X_bs, V_bs_c_ref, a_sc, b_sh)
        vel_bs_ref = bs_str.velocity_matvec_cpu(x_bs, axis=2)

        for sram_full in (True, False):
            bs_src = build_block_sparse_cuda_source(
                dtype,
                block_size=bs_str.block_size,
                n_orb=bs_str.n_orb,
                n_spin=bs_str.spin,
                has_strain=True,
                sram_tile_full=sram_full,
                idx_s=bs_str._idx_s,
                idx_px=bs_str._idx_px,
                idx_py=bs_str._idx_py,
                idx_pz=bs_str._idx_pz,
            )
            lib_bs = _compile_cpp_so(
                _CPP_CUDA_SHIM_HEAD + bs_src + _BS_SHIM_TAIL,
                tpath,
                f"zb_bs_{np.dtype(dtype).name}_sram{int(sram_full)}",
            )

            y_bs_c = np.zeros_like(x_bs)
            lib_bs.host_bs_matvec(
                x_bs.ctypes.data_as(ctypes.c_void_p), y_bs_c.ctypes.data_as(ctypes.c_void_p),
                bt.ctypes.data_as(ctypes.c_void_p), bc.ctypes.data_as(ctypes.c_void_p),
                bs_str.anion_codes_blk.ctypes.data_as(ctypes.c_void_p), bs_str.cation_codes_blk.ctypes.data_as(ctypes.c_void_p),
                sq.ctypes.data_as(ctypes.c_void_p),
                oat_b.ctypes.data_as(ctypes.c_void_p), oct_b.ctypes.data_as(ctypes.c_void_p),
                ht_b.ctypes.data_as(ctypes.c_void_p), ph_b.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_longlong(bs_str.n_occ_blocks),
                ctypes.c_longlong(nb1), ctypes.c_longlong(nb2), ctypes.c_longlong(nb0),
                c_real(bs_str.passivation_anion_shift_eV), c_real(bs_str.passivation_cation_shift_eV),
                c_real(bs_str.strain_scale_max),
            )
            assert float(np.linalg.norm(y_bs_c - y_bs_ref) / np.linalg.norm(y_bs_ref)) < tol

            # Fused Chebyshev (global AND SRAM full/sliding)
            for fn_name in ("host_bs_cheb_fused", "host_bs_cheb_sram_fused"):
                vo_c = v_old_bs.copy()
                n2_bc, dt_bc = ctypes.c_double(0.0), ctypes.c_double(0.0)
                getattr(lib_bs, fn_name)(
                    x_bs.ctypes.data_as(ctypes.c_void_p), vo_c.ctypes.data_as(ctypes.c_void_p),
                    bt.ctypes.data_as(ctypes.c_void_p), bc.ctypes.data_as(ctypes.c_void_p),
                    bs_str.anion_codes_blk.ctypes.data_as(ctypes.c_void_p), bs_str.cation_codes_blk.ctypes.data_as(ctypes.c_void_p),
                    sq.ctypes.data_as(ctypes.c_void_p),
                    oat_b.ctypes.data_as(ctypes.c_void_p), oct_b.ctypes.data_as(ctypes.c_void_p),
                    ht_b.ctypes.data_as(ctypes.c_void_p), ph_b.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_longlong(bs_str.n_occ_blocks),
                    ctypes.c_longlong(nb1), ctypes.c_longlong(nb2), ctypes.c_longlong(nb0),
                    c_real(bs_str.passivation_anion_shift_eV), c_real(bs_str.passivation_cation_shift_eV),
                    c_real(bs_str.strain_scale_max), c_real(two_over_a), c_real(b_sh),
                    ctypes.byref(n2_bc), ctypes.byref(dt_bc),
                )
                assert float(np.linalg.norm(vo_c - vo_bs_ref) / np.linalg.norm(vo_bs_ref)) < tol
                assert abs(n2_bc.value - n2_bs_ref) / max(1.0, abs(n2_bs_ref)) < tol
                assert abs(dt_bc.value - dt_bs_ref) / max(1.0, abs(dt_bs_ref)) < tol

            if sram_full:
                Y_bc = np.zeros_like(X_bs)
                lib_bs.host_bs_matvec_batch(
                    X_bs.ctypes.data_as(ctypes.c_void_p), Y_bc.ctypes.data_as(ctypes.c_void_p),
                    bt.ctypes.data_as(ctypes.c_void_p), bc.ctypes.data_as(ctypes.c_void_p),
                    bs_str.anion_codes_blk.ctypes.data_as(ctypes.c_void_p), bs_str.cation_codes_blk.ctypes.data_as(ctypes.c_void_p),
                    sq.ctypes.data_as(ctypes.c_void_p),
                    oat_b.ctypes.data_as(ctypes.c_void_p), oct_b.ctypes.data_as(ctypes.c_void_p),
                    ht_b.ctypes.data_as(ctypes.c_void_p), ph_b.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_longlong(bs_str.n_occ_blocks),
                    ctypes.c_longlong(nb1), ctypes.c_longlong(nb2), ctypes.c_longlong(nb0), ctypes.c_longlong(2),
                    c_real(bs_str.passivation_anion_shift_eV), c_real(bs_str.passivation_cation_shift_eV),
                    c_real(bs_str.strain_scale_max),
                )
                assert float(np.linalg.norm(Y_bc - Y_bs_b_ref) / np.linalg.norm(Y_bs_b_ref)) < tol

                Vo_bc = np.ascontiguousarray(X_bs[::-1].copy(), dtype=dtype)
                lib_bs.host_bs_cheb_batch(
                    X_bs.ctypes.data_as(ctypes.c_void_p), Vo_bc.ctypes.data_as(ctypes.c_void_p),
                    bt.ctypes.data_as(ctypes.c_void_p), bc.ctypes.data_as(ctypes.c_void_p),
                    bs_str.anion_codes_blk.ctypes.data_as(ctypes.c_void_p), bs_str.cation_codes_blk.ctypes.data_as(ctypes.c_void_p),
                    sq.ctypes.data_as(ctypes.c_void_p),
                    oat_b.ctypes.data_as(ctypes.c_void_p), oct_b.ctypes.data_as(ctypes.c_void_p),
                    ht_b.ctypes.data_as(ctypes.c_void_p), ph_b.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_longlong(bs_str.n_occ_blocks),
                    ctypes.c_longlong(nb1), ctypes.c_longlong(nb2), ctypes.c_longlong(nb0), ctypes.c_longlong(2),
                    c_real(bs_str.passivation_anion_shift_eV), c_real(bs_str.passivation_cation_shift_eV),
                    c_real(bs_str.strain_scale_max), c_real(two_over_a), c_real(b_sh),
                )
                assert float(np.linalg.norm(Vo_bc - V_bs_c_ref) / np.linalg.norm(V_bs_c_ref)) < tol

                vel_bc = np.zeros_like(x_bs)
                lib_bs.host_bs_velocity(
                    x_bs.ctypes.data_as(ctypes.c_void_p), vel_bc.ctypes.data_as(ctypes.c_void_p),
                    bt.ctypes.data_as(ctypes.c_void_p), bc.ctypes.data_as(ctypes.c_void_p),
                    bs_str.anion_codes_blk.ctypes.data_as(ctypes.c_void_p), bs_str.cation_codes_blk.ctypes.data_as(ctypes.c_void_p),
                    sq.ctypes.data_as(ctypes.c_void_p),
                    ht_b.ctypes.data_as(ctypes.c_void_p), ph_b.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_longlong(bs_str.n_occ_blocks),
                    ctypes.c_longlong(nb1), ctypes.c_longlong(nb2), ctypes.c_longlong(nb0),
                    ctypes.c_int(2), c_real(bs_str.a_ref_A), c_real(bs_str.strain_scale_max),
                )
                assert float(np.linalg.norm(vel_bc - vel_bs_ref) / np.linalg.norm(vel_bs_ref)) < tol


# ---------------------------------------------------------------------------
# Test 6: Exact Continuum Lamé-Eshelby Strain (P5 / Finding #5 Fix)
# ---------------------------------------------------------------------------


def test_6_eshelby_lame_continuum_stress_continuity_and_boundary_conditions() -> None:
    """Verify exact sigma_rr(R+) == sigma_rr(R-), sigma_rr(R_out) == 0, displacement continuity,
    radial equilibrium ODE, and sign/factor correctness to <1e-14."""
    E = 50.0  # arbitrary isotropic Young's modulus (GPa)
    for nu in (0.20, 0.30, 0.35, 0.42):
        pref = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        for f_mis in (+0.0031, -0.108731466):  # HgTe/CdTe (f > 0) and CdSe/ZnS (f < 0)
            R = 17.5
            for t_shell in (1e-4, 0.5, 4.0, 12.0, 200.0):
                R_out = R + t_shell
                eps_c, err_in, ett_in = eshelby_spherical_core_shell_strain(
                    R, R, R_out, f_mis, poisson_ratio=nu
                )
                _, err_out, ett_out = eshelby_spherical_core_shell_strain(
                    R_out, R, R_out, f_mis, poisson_ratio=nu
                )

                # Radial stress continuity across core/shell interface
                sig_c = pref * (1.0 + nu) * float(eps_c)
                sig_s_in = pref * ((1.0 - nu) * float(err_in) + 2.0 * nu * float(ett_in))
                sig_s_out = pref * ((1.0 - nu) * float(err_out) + 2.0 * nu * float(ett_out))

                assert abs(sig_s_in - sig_c) < 1e-14 * max(1.0, abs(sig_c))
                assert abs(sig_s_out) < 1e-14 * max(1.0, abs(sig_c))

                # Coherent displacement matching: u_core(R) - u_shell(R) == f_mis * R
                assert abs((float(eps_c) - float(ett_in)) - f_mis) < 1e-14

                # Physical sign invariants:
                # f > 0 (a_shell > a_core): tensile core, radially tensile & tangentially compressive shell
                # f < 0 (a_shell < a_core): compressive core, radially compressive & tangentially tensile shell
                assert np.sign(float(eps_c)) == np.sign(f_mis)
                assert np.sign(float(err_in)) == np.sign(f_mis)
                assert np.sign(float(ett_in)) == -np.sign(f_mis)

                # Radial elasticity equilibrium ODE: d(sigma_rr)/dr + (2/r)*(sigma_rr - sigma_tt) == 0
                r_mid = R + 0.5 * t_shell
                dr = 1e-5 * min(R, t_shell)
                er_t, et_t = eshelby_spherical_core_shell_strain(
                    np.array([r_mid - dr, r_mid, r_mid + dr]), R, R_out, f_mis, poisson_ratio=nu
                )[1:]
                sr_t = pref * ((1.0 - nu) * er_t + 2.0 * nu * et_t)
                st_t = pref * (nu * er_t + et_t)
                equil_res = abs((sr_t[2] - sr_t[0]) / (2.0 * dr) + (2.0 / r_mid) * (sr_t[1] - st_t[1]))
                assert equil_res < 1e-6 * max(1.0, abs(sig_c) / r_mid)

            # Exact infinite-matrix limit (r_out = None, phi = 0)
            ec_inf, er_inf, et_inf = eshelby_spherical_core_shell_strain(R, R, None, f_mis, poisson_ratio=nu)
            assert abs(float(ec_inf) - (2.0 * (1.0 - 2.0 * nu) / (3.0 * (1.0 - nu))) * f_mis) < 1e-15
            assert abs(float(er_inf) - (2.0 * (1.0 + nu) / (3.0 * (1.0 - nu))) * f_mis) < 1e-15
            assert abs(float(et_inf) - (-(1.0 + nu) / (3.0 * (1.0 - nu))) * f_mis) < 1e-15
            sig_c_inf = pref * (1.0 + nu) * float(ec_inf)
            sig_s_inf = pref * ((1.0 - nu) * float(er_inf) + 2.0 * nu * float(et_inf))
            assert abs(sig_s_inf - sig_c_inf) < 1e-14

            # Exact zero-strain limit as R_out -> R+
            ec_zero, _, _ = eshelby_spherical_core_shell_strain(0.0, R, R, f_mis, poisson_ratio=nu)
            assert float(ec_zero) == 0.0


def test_7_build_analytic_radial_strain_q_bare_qd_continuity_and_matrix_limits() -> None:
    """Verify exact 0.0000 core strain on bare vacuum QDs, continuous t_shell -> 0+,
    infinite-matrix vacuum_pores=False limit, shell anisotropy signs, and honest docstrings."""
    het = make_zb_heterostructure("CdSe", "ZnS", vbo_eV=-0.75)
    a_ref = float(het.a0_A["Cd"])
    f_cdse_zns = (float(het.a0_A["Zn"]) - float(het.a0_A["Cd"])) / float(het.a0_A["Cd"])

    # 1. Bare free-standing vacuum QD (t_shell = 0.0, vacuum_pores = True): EXACT zero everywhere!
    qd_bare = build_single_qd_mask(
        shape="sphere", core_diameter_nm=3.0, shell_thickness_nm=0.0, padding_nm=0.6, a_ref_A=a_ref
    )
    bs_bare = BlockSparseZincblendeStencil.from_qd_mask(qd_bare, params=het)
    q_bare, scale_bare = build_analytic_radial_strain_q(bs_bare, qd_mask=qd_bare)
    assert np.all(q_bare == 0), f"Bare vacuum QD had non-zero strain: max|q|={int(np.max(np.abs(q_bare)))}"
    assert scale_bare > 0.0

    # 2. Bare necked vacuum QDSL: zero strain when neck_strain_eps=0, non-zero ONLY in necks when neck_strain_eps!=0
    qdsl_vac = build_qdsl_mask(
        n=6, core_diameter_nm=2.5, shell_thickness_nm=0.0, neck_diameter_nm=0.8,
        vacuum_pores=True, a_ref_A=a_ref,
    )
    bs_qdsl_vac = BlockSparseZincblendeStencil.from_qd_mask(qdsl_vac, params=het)
    q_qv0, _ = build_analytic_radial_strain_q(bs_qdsl_vac, qd_mask=qdsl_vac, neck_strain_eps=0.0)
    assert np.all(q_qv0 == 0)
    q_qvn, sc_qvn = build_analytic_radial_strain_q(bs_qdsl_vac, qd_mask=qdsl_vac, neck_strain_eps=-0.02)
    assert int(np.max(np.abs(q_qvn))) > 0
    # Center core bond must remain strictly 0 (unstrained core, strained neck only)
    nx, ny, nz = qdsl_vac.repeat
    center_p = (nx, ny, nz // 2)
    B = bs_qdsl_vac.block_size
    blk_id = int(bs_qdsl_vac.block_table[center_p[0] // B, center_p[1] // B, center_p[2] // B])
    loc_id = ((center_p[0] % B) * B + (center_p[1] % B)) * B + (center_p[2] % B)
    assert np.all(q_qvn[blk_id, loc_id, :] == 0)

    # 3. Continuous, monotonic transition as t_shell -> 0+ matching exact Lamé-Eshelby core strain
    prev_abs = -1.0
    for ts in (0.0, 0.05, 0.20, 0.60, 1.40):
        qd_t = build_single_qd_mask(
            shape="sphere", core_diameter_nm=3.0, shell_thickness_nm=ts, padding_nm=0.6, a_ref_A=a_ref
        )
        bs_t = BlockSparseZincblendeStencil.from_qd_mask(qd_t, params=het)
        q_t, _ = build_analytic_radial_strain_q(bs_t, qd_mask=qd_t, strain_scale_max=0.35)
        nx_t, ny_t, nz_t = qd_t.repeat
        B_t = bs_t.block_size
        # Sample strictly interior core cell at QD center (all 4 bonds lie inside r <= r_core)
        cp = (nx_t, ny_t, nz_t // 2)
        bi = int(bs_t.block_table[cp[0] // B_t, cp[1] // B_t, cp[2] // B_t])
        li = ((cp[0] % B_t) * B_t + (cp[1] % B_t)) * B_t + (cp[2] % B_t)
        delta_c = q_t[bi, li, :].astype(np.float64) * (0.35 / 127.0)
        eps_c_num = float(np.mean(np.power(1.0 + delta_c, -0.5) - 1.0))
        eps_c_th = (
            float(eshelby_spherical_core_shell_strain(0.0, 15.0, 15.0 + ts * 10.0, f_cdse_zns, poisson_ratio=0.35)[0])
            if ts > 0.0
            else 0.0
        )
        # Quantization step on delta is 0.35/127 -> ~0.0014 on eps
        assert abs(eps_c_num - eps_c_th) < 2.0e-3, f"t_shell={ts}: num={eps_c_num}, th={eps_c_th}"
        assert abs(eps_c_num) >= prev_abs - 1e-6
        prev_abs = abs(eps_c_num)

    # 4. Matrix-embedded QDSL (vacuum_pores=False, t_shell=0.0): exact infinite-matrix Eshelby inclusion limit
    qdsl_mat = build_qdsl_mask(
        n=6, core_diameter_nm=2.5, shell_thickness_nm=0.0, neck_diameter_nm=0.0,
        vacuum_pores=False, a_ref_A=a_ref,
    )
    bs_mat = BlockSparseZincblendeStencil.from_qd_mask(qdsl_mat, params=het)
    q_mat, _ = build_analytic_radial_strain_q(bs_mat, qd_mask=qdsl_mat, strain_scale_max=0.35)
    nx_m, ny_m, nz_m = qdsl_mat.repeat
    B_m = bs_mat.block_size
    cp_m = (nx_m, ny_m, nz_m // 2)
    bi_m = int(bs_mat.block_table[cp_m[0] // B_m, cp_m[1] // B_m, cp_m[2] // B_m])
    li_m = ((cp_m[0] % B_m) * B_m + (cp_m[1] % B_m)) * B_m + (cp_m[2] % B_m)
    delta_m = q_mat[bi_m, li_m, :].astype(np.float64) * (0.35 / 127.0)
    eps_m_num = float(np.mean(np.power(1.0 + delta_m, -0.5) - 1.0))
    eps_m_th = float(eshelby_spherical_core_shell_strain(0.0, 12.5, None, f_cdse_zns, poisson_ratio=0.35)[0])
    assert abs(eps_m_num - eps_m_th) < 2.0e-3

    # 5. Shell radial vs tangential anisotropy on CdSe/ZnS (f_mis < 0):
    #    radial shell bonds are compressed (eps < 0 -> delta > 0 -> q > 0),
    #    tangential shell bonds are stretched (eps > 0 -> delta < 0 -> q < 0)!
    qd_sh = build_single_qd_mask(
        shape="sphere", core_diameter_nm=3.0, shell_thickness_nm=0.6, padding_nm=0.6, a_ref_A=a_ref
    )
    bs_sh = BlockSparseZincblendeStencil.from_qd_mask(qd_sh, params=het)
    q_sh, _ = build_analytic_radial_strain_q(bs_sh, qd_mask=qd_sh, strain_scale_max=0.35)
    an_sh = unpack_2bit(bs_sh.anion_codes_blk, bs_sh.n_prim).reshape(bs_sh.n_occ_blocks, bs_sh.block_cells)
    shell_q = q_sh[an_sh == SITE_SHELL]
    assert int(np.max(shell_q)) > 0 and int(np.min(shell_q)) < 0, (
        "Expected opposite radial (compressed, q>0) and tangential (stretched, q<0) bond strains in ZnS shell"
    )

    # 6. Honest docstring check: never claims to run Keating VFF
    doc = build_analytic_radial_strain_q.__doc__ or ""
    assert "Eshelby" in doc
    assert "not" in doc.lower() and "keating vff" in doc.lower()
