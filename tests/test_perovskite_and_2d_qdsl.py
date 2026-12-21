"""Comprehensive Phase 2 (P9) tests: Cubic Pm-3m Perovskite cards/stencil + 2D Square & Honeycomb QDSLs."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
from scipy import sparse as sp
from scipy.sparse import linalg as spla

from kane3d.gpu_tb.chebfd_gpu import solve_chebfd
from kane3d.gpu_tb.kpm_and_chefsi import (
    MatrixFreeStencilProtocol,
    compute_kpm_dos,
    compute_kpm_multiregion_ldos,
    estimate_spectral_bounds_lanczos,
)
from kane3d.gpu_tb.kubo_optical_gpu import compute_kubo_optical_conductivity
from kane3d.gpu_tb.qd_geometries import (
    SUPPORTED_LATTICES,
    PerovskiteMaskResult,
    QDMaskResult,
    build_2d_qdsl_mask,
    build_perovskite_nanocube_mask,
    build_perovskite_superlattice_mask,
    build_qdsl_mask,
)
from kane3d.gpu_tb.stencil_cuda import (
    PRIMITIVE_BOND_DIRS,
    PRIMITIVE_BOND_OFFSETS,
    SITE_VACUUM,
    MatrixFreeZincblendeStencil,
    unpack_2bit,
)
from kane3d.gpu_tb.stencil_perovskite_cuda import (
    MatrixFreePerovskiteStencil,
    build_perovskite_cuda_kernel_source,
)
from kane3d.gpu_tb.stencil_rocksalt_cuda import (
    RS_NN_DIRS,
    RS_NN_OFFSETS,
    MatrixFreeRocksaltStencil,
)
from kane3d.hamiltonians.atomistic_sk import PAULI_MATRICES
from kane3d.hamiltonians.materials_library import (
    ALL_MATERIAL_CARDS,
    PEROVSKITE_CARDS,
    PerovskiteSKParams,
    get_material_card,
    get_perovskite_card,
    get_rocksalt_card,
    get_zb_card,
    list_material_cards,
    verify_bulk_bands,
)


# ---------------------------------------------------------------------------
# Helpers: Exact independent CSR assembly for 2-bit FCC stencils & 2D graph connectivity
# ---------------------------------------------------------------------------

def _explicit_zb_2bit_csr(stencil: MatrixFreeZincblendeStencil) -> sp.csr_matrix:
    """Build exact explicit CSR reference matrix for a 2-bit MatrixFreeZincblendeStencil."""
    n1, n2, n0 = stencil.grid_shape
    n_prim = stencil.n_prim
    ldim = stencil.local_dim
    dim = stencil.dimension
    assert stencil.anion_codes is not None and stencil.cation_codes is not None
    an_c = unpack_2bit(stencil.anion_codes, n_prim).reshape(n1, n2, n0)
    cat_c = unpack_2bit(stencil.cation_codes, n_prim).reshape(n1, n2, n0)

    rows, cols, vals = [], [], []

    def _add(i_atom: int, j_atom: int, blk: np.ndarray) -> None:
        rr, cc = np.nonzero(np.abs(blk) > 1e-15)
        if len(rr):
            rows.append(i_atom * ldim + rr)
            cols.append(j_atom * ldim + cc)
            vals.append(blk[rr, cc].astype(np.complex128))

    for p1 in range(n1):
        for p2 in range(n2):
            for p0 in range(n0):
                idx = (p1 * n2 + p2) * n0 + p0
                ac = int(an_c[p1, p2, p0])
                cc = int(cat_c[p1, p2, p0])
                if ac != SITE_VACUUM:
                    ons = stencil._onsite_an_tbl[ac - 1].copy()
                    for b in range(4):
                        dp1, dp2, dp0 = (int(v) for v in PRIMITIVE_BOND_OFFSETS[b])
                        q1, q2, q0 = (p1 + dp1) % n1, (p2 + dp2) % n2, (p0 + dp0) % n0
                        nb_cc = int(cat_c[q1, q2, q0])
                        if nb_cc == SITE_VACUUM:
                            if stencil.passivation_anion_shift_eV != 0.0:
                                assert stencil._sp3_proj_an_unit is not None
                                ons += stencil.passivation_anion_shift_eV * stencil._sp3_proj_an_unit[b]
                        else:
                            j_idx = (q1 * n2 + q2) * n0 + q0
                            blk = stencil.bond_phases[b] * stencil._hop_tbl_spin[ac - 1][nb_cc - 1][b]
                            _add(2 * idx, 2 * j_idx + 1, blk)
                    _add(2 * idx, 2 * idx, ons)
                if cc != SITE_VACUUM:
                    ons = stencil._onsite_cat_tbl[cc - 1].copy()
                    for b in range(4):
                        dp1, dp2, dp0 = (int(v) for v in PRIMITIVE_BOND_OFFSETS[b])
                        q1, q2, q0 = (p1 - dp1) % n1, (p2 - dp2) % n2, (p0 - dp0) % n0
                        nb_ac = int(an_c[q1, q2, q0])
                        if nb_ac == SITE_VACUUM:
                            if stencil.passivation_cation_shift_eV != 0.0:
                                assert stencil._sp3_proj_cat_unit is not None
                                ons += stencil.passivation_cation_shift_eV * stencil._sp3_proj_cat_unit[b]
                        else:
                            j_idx = (q1 * n2 + q2) * n0 + q0
                            blk = np.conj(stencil.bond_phases[b]) * stencil._hop_tbl_spin_T[nb_ac - 1][cc - 1][b]
                            _add(2 * idx + 1, 2 * j_idx, blk)
                    _add(2 * idx + 1, 2 * idx + 1, ons)

    return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(dim, dim)).tocsr()


def _explicit_rs_2bit_csr(stencil: MatrixFreeRocksaltStencil) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    """Build exact explicit CSR reference (H, v_x) for a 6-NN 2-bit MatrixFreeRocksaltStencil."""
    assert not stencil.has_nnn
    n1, n2, n0 = stencil.grid_shape
    n_prim = stencil.n_prim
    ldim = stencil.local_dim
    dim = stencil.dimension
    assert stencil.anion_codes is not None and stencil.cation_codes is not None
    an_c = unpack_2bit(stencil.anion_codes, n_prim).reshape(n1, n2, n0)
    cat_c = unpack_2bit(stencil.cation_codes, n_prim).reshape(n1, n2, n0)

    rows_h, cols_h, vals_h = [], [], []
    rows_v, cols_v, vals_v = [], [], []
    d_nn_x = (0.5 * stencil.a_ref_A) * RS_NN_DIRS[:, 0]

    def _add(target_r, target_c, target_v, i_atom: int, j_atom: int, blk: np.ndarray) -> None:
        rr, cc = np.nonzero(np.abs(blk) > 1e-15)
        if len(rr):
            target_r.append(i_atom * ldim + rr)
            target_c.append(j_atom * ldim + cc)
            target_v.append(blk[rr, cc].astype(np.complex128))

    for p1 in range(n1):
        for p2 in range(n2):
            for p0 in range(n0):
                idx = (p1 * n2 + p2) * n0 + p0
                ac = int(an_c[p1, p2, p0])
                cc = int(cat_c[p1, p2, p0])
                if ac != SITE_VACUUM:
                    ons = stencil._onsite_an_tbl[ac - 1].copy()
                    for b in range(6):
                        dp1, dp2, dp0 = (int(v) for v in RS_NN_OFFSETS[b])
                        q1, q2, q0 = (p1 + dp1) % n1, (p2 + dp2) % n2, (p0 + dp0) % n0
                        nb_cc = int(cat_c[q1, q2, q0])
                        if nb_cc == SITE_VACUUM:
                            if stencil.passivation_anion_shift_eV != 0.0:
                                assert stencil._octa_proj_an_unit is not None
                                ons += stencil.passivation_anion_shift_eV * stencil._octa_proj_an_unit[b]
                        else:
                            j_idx = (q1 * n2 + q2) * n0 + q0
                            blk = stencil.bond_phases[b] * stencil._hop_nn_spin[nb_cc - 1][b]
                            _add(rows_h, cols_h, vals_h, 2 * idx, 2 * j_idx + 1, blk)
                            if d_nn_x[b] != 0.0:
                                _add(rows_v, cols_v, vals_v, 2 * idx, 2 * j_idx + 1, (1j * d_nn_x[b]) * blk)
                    _add(rows_h, cols_h, vals_h, 2 * idx, 2 * idx, ons)
                if cc != SITE_VACUUM:
                    ons = stencil._onsite_cat_tbl[cc - 1].copy()
                    for b in range(6):
                        dp1, dp2, dp0 = (int(v) for v in RS_NN_OFFSETS[b])
                        q1, q2, q0 = (p1 - dp1) % n1, (p2 - dp2) % n2, (p0 - dp0) % n0
                        nb_ac = int(an_c[q1, q2, q0])
                        if nb_ac == SITE_VACUUM:
                            if stencil.passivation_cation_shift_eV != 0.0:
                                assert stencil._octa_proj_cat_unit is not None
                                ons += stencil.passivation_cation_shift_eV * stencil._octa_proj_cat_unit[b]
                        else:
                            j_idx = (q1 * n2 + q2) * n0 + q0
                            blk = np.conj(stencil.bond_phases[b]) * stencil._hop_nn_spin_T[cc - 1][b]
                            _add(rows_h, cols_h, vals_h, 2 * idx + 1, 2 * j_idx, blk)
                            if d_nn_x[b] != 0.0:
                                _add(rows_v, cols_v, vals_v, 2 * idx + 1, 2 * j_idx, (-1j * d_nn_x[b]) * blk)
                    _add(rows_h, cols_h, vals_h, 2 * idx + 1, 2 * idx + 1, ons)

    H_csr = sp.coo_matrix((np.concatenate(vals_h), (np.concatenate(rows_h), np.concatenate(cols_h))), shape=(dim, dim)).tocsr()
    V_csr = sp.coo_matrix((np.concatenate(vals_v), (np.concatenate(rows_v), np.concatenate(cols_v))), shape=(dim, dim)).tocsr()
    return H_csr, V_csr


def _check_2d_slab_connectivity(mask: QDMaskResult) -> Dict[str, int]:
    """Verify 2D slab periodic connectivity in (x, y) and count z-wrapping bonds via exact 1NN BFS."""
    n1, n2, n0 = mask.grid_shape
    nx, ny, nz = mask.repeat
    an_act = (unpack_2bit(mask.anion_codes, mask.n_prim) != SITE_VACUUM).reshape(n1, n2, n0)
    cat_act = (unpack_2bit(mask.cation_codes, mask.n_prim) != SITE_VACUUM).reshape(n1, n2, n0)
    offsets = PRIMITIVE_BOND_OFFSETS if mask.lattice == "zincblende" else RS_NN_OFFSETS
    Lz = nz * mask.a_ref_A

    # Build adjacency graph over active atoms (p1, p2, p0, alpha) and check z-boundary jumps
    z_boundary_bonds = 0
    adj: Dict[Tuple[int, int, int, int], list[Tuple[Tuple[int, int, int, int], Tuple[int, int]]]] = {}
    active_nodes = []
    for p1 in range(n1):
        for p2 in range(n2):
            for p0 in range(n0):
                if an_act[p1, p2, p0]:
                    active_nodes.append((p1, p2, p0, 0))
                    adj[(p1, p2, p0, 0)] = []
                if cat_act[p1, p2, p0]:
                    active_nodes.append((p1, p2, p0, 1))
                    adj[(p1, p2, p0, 1)] = []

    for p1, p2, p0, alpha in active_nodes:
        if alpha != 0:
            continue
        uz_a = (2 * p0 - p1 - p2) % (2 * nz)
        za = 0.5 * mask.a_ref_A * uz_a
        for b in range(len(offsets)):
            dp1, dp2, dp0 = (int(v) for v in offsets[b])
            q1, q2, q0 = (p1 + dp1) % n1, (p2 + dp2) % n2, (p0 + dp0) % n0
            if not cat_act[q1, q2, q0]:
                continue
            uz_c = (2 * q0 - q1 - q2) % (2 * nz)
            zc = (0.5 * uz_c + (0.25 if mask.lattice == "zincblende" else 0.0)) * mask.a_ref_A
            if abs(zc - za) > 0.5 * Lz:
                z_boundary_bonds += 1
            wx = 1 if (p1 + dp1 >= n1) else (-1 if (p1 + dp1 < 0) else 0)
            wy = 1 if (p2 + dp2 >= n2) else (-1 if (p2 + dp2 < 0) else 0)
            adj[(p1, p2, p0, 0)].append(((q1, q2, q0, 1), (wx, wy)))
            adj[(q1, q2, q0, 1)].append(((p1, p2, p0, 0), (-wx, -wy)))

    # BFS to count components and check periodic x/y percolation winding
    visited: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {}
    n_components = 0
    wraps_x = False
    wraps_y = False
    for start in active_nodes:
        if start in visited:
            continue
        n_components += 1
        visited[start] = (0, 0)
        q = deque([start])
        while q:
            u = q.popleft()
            ux, uy = visited[u]
            for v, (dx, dy) in adj[u]:
                nx_w, ny_w = ux + dx, uy + dy
                if v not in visited:
                    visited[v] = (nx_w, ny_w)
                    q.append(v)
                else:
                    vx, vy = visited[v]
                    if nx_w != vx:
                        wraps_x = True
                    if ny_w != vy:
                        wraps_y = True

    return {
        "n_active": len(active_nodes),
        "n_components": n_components,
        "z_boundary_bonds": z_boundary_bonds,
        "wraps_x": int(wraps_x),
        "wraps_y": int(wraps_y),
    }


# ---------------------------------------------------------------------------
# 1. Perovskite Cards (Nestoklon 2023) & Explicit has_soc Across All Cards
# ---------------------------------------------------------------------------

_PEROVSKITE_REFS = (
    ("CsPbBr3", 5.865, 2.3517, 1.4357, 0.2183, 0.1912),
    ("CsPbI3", 6.238, 1.6516, 1.2581, 0.1677, 0.1447),
    ("CsPbCl3", 5.610, 3.0906, 1.5255, 0.3143, 0.2495),
)


def test_perovskite_registry_and_has_soc_all_cards() -> None:
    assert set(PEROVSKITE_CARDS.keys()) == {"CsPbBr3", "CsPbI3", "CsPbCl3"}
    assert set(list_material_cards(lattice_type="perovskite_pm3m")) == {"CsPbBr3", "CsPbI3", "CsPbCl3"}
    for name in ("CsPbBr3", "CsPbI3", "CsPbCl3"):
        assert name in ALL_MATERIAL_CARDS
        card = get_perovskite_card(name)
        assert isinstance(card, PerovskiteSKParams)
        assert get_material_card(name.lower()) is card
        assert card.lattice_type == "perovskite_pm3m"
        assert card.basis == "sp3d5s_star"
        assert card.local_dim == 20
        assert card.doi == "10.1021/acs.nanolett.3c02349"
        assert "Nestoklon" in card.source
        assert card.has_soc is True

    # Explicit has_soc=False for spinless Sapra 2002 cards, True for all SOC cards!
    assert get_material_card("HgSe").has_soc is False
    assert get_material_card("CdSe_sapra2002").has_soc is False
    for name, card in ALL_MATERIAL_CARDS.items():
        expected_soc = name not in ("HgSe", "CdSe_sapra2002")
        assert card.has_soc is expected_soc, f"Card {name} expected has_soc={expected_soc}, got {card.has_soc}"


@pytest.mark.parametrize("name,a0,eg_ref,dso_ref,me_ref,mh_ref", _PEROVSKITE_REFS)
def test_perovskite_bulk_R_point_nestoklon2023(
    name: str,
    a0: float,
    eg_ref: float,
    dso_ref: float,
    me_ref: float,
    mh_ref: float,
) -> None:
    card = get_perovskite_card(name)
    assert card.a0_A == pytest.approx(a0, abs=1e-6)
    assert card.eg_eV == pytest.approx(eg_ref, abs=1e-4)
    assert card.delta_so_eV == pytest.approx(dso_ref, abs=1e-4)
    assert card.m_e_ref == pytest.approx(me_ref, abs=1e-4)
    assert card.m_h_ref == pytest.approx(mh_ref, abs=1e-4)

    H_R = card.bulk_band_structure((0.5, 0.5, 0.5))
    assert H_R.shape == (80, 80)
    assert float(np.max(np.abs(H_R - H_R.conj().T))) < 1e-15

    res = verify_bulk_bands(card)
    assert res["passed"] is True
    assert res["lattice_type"] == "perovskite_pm3m"
    assert res["band_edge_location"] == "R"
    assert res["has_soc"] is True
    assert res["hermitian_err_eV"] < 1e-15
    assert res["trs_err_eV"] < 1e-14
    assert res["kramers_err_eV"] < 1e-14
    assert abs(res["eg_eV"] - eg_ref) < 1e-3, f"{name} Eg(R)={res['eg_eV']} vs ref {eg_ref}"
    assert abs(res["delta_so_eV"] - dso_ref) < 1e-3, f"{name} Delta_SO={res['delta_so_eV']} vs ref {dso_ref}"
    assert abs(res["m_e_R"] - me_ref) < 1e-3
    assert abs(res["m_h_R"] - mh_ref) < 1e-3
    assert res["mass_isotropy_err_e"] < 1e-5
    assert res["mass_isotropy_err_h"] < 1e-5


def test_perovskite_dict_and_json_roundtrip(tmp_path: Path) -> None:
    for name in ("CsPbBr3", "CsPbI3", "CsPbCl3"):
        card = get_perovskite_card(name)
        rt_dict = PerovskiteSKParams.from_dict(card.to_dict())
        rt_str = PerovskiteSKParams.from_json(card.to_json())
        jpath = tmp_path / f"{name}.json"
        card.to_json(jpath)
        rt_file = PerovskiteSKParams.from_json(jpath)

        H_ref = card.bulk_band_structure((0.31, 0.43, 0.49))
        for rt in (rt_dict, rt_str, rt_file):
            assert float(np.max(np.abs(rt.bulk_band_structure((0.31, 0.43, 0.49)) - H_ref))) == 0.0
            assert rt.doi == card.doi
            assert rt.m_e_ref == card.m_e_ref
            assert rt.m_h_ref == card.m_h_ref
            assert rt.local_dim == 20
            assert rt.has_soc is True


# ---------------------------------------------------------------------------
# 2. MatrixFreePerovskiteStencil: Exact <1e-14 CSR Parity, Nanocubes & B=4
# ---------------------------------------------------------------------------

def test_perovskite_stencil_periodic_bulk_csr_parity_and_velocity() -> None:
    card = get_perovskite_card("CsPbBr3")

    # 1x1x1 bulk cell at R matches card.bulk_band_structure((0.5, 0.5, 0.5)) to machine precision
    st1 = MatrixFreePerovskiteStencil.from_bulk(1, card, k_frac=(0.5, 0.5, 0.5))
    assert isinstance(st1, MatrixFreeStencilProtocol)
    assert st1.n_active_bx3_atoms == 4
    assert st1.n_total_abx3_atoms == 5
    assert st1.box_equivalent_abx3_atoms == 5
    assert st1.n_active_dofs == 80
    assert st1.n_occ_stoichiometric == 26
    H1_csr = st1.to_explicit_csr().toarray()
    H1_bulk = card.bulk_band_structure((0.5, 0.5, 0.5))
    assert float(np.max(np.abs(H1_csr - H1_bulk))) < 1e-14

    # 2x2x2 bulk supercell at general k_frac: CSR parity for matvec, batched_matvec, velocity & FD dH/dk
    k_test = (0.17, 0.29, 0.41)
    st2 = MatrixFreePerovskiteStencil.from_bulk(2, card, k_frac=k_test)
    assert st2.n_active_bx3_atoms == 32
    assert st2.n_total_abx3_atoms == 40
    assert st2.box_equivalent_abx3_atoms == 40
    assert st2.n_active_dofs == 640
    assert st2.n_occ_stoichiometric == 8 * 26

    H2_csr = st2.to_explicit_csr()
    assert float(np.max(np.abs((H2_csr - H2_csr.conj().T).data))) < 1e-15 if (H2_csr - H2_csr.conj().T).nnz else True

    rng = np.random.default_rng(123)
    v = rng.normal(size=st2.dimension) + 1j * rng.normal(size=st2.dimension)
    v /= np.linalg.norm(v)
    y_mf = st2.matvec_cpu(v)
    y_csr = H2_csr.dot(v)
    assert float(np.max(np.abs(y_mf - y_csr))) < 1e-14

    V_batch = rng.normal(size=(4, st2.dimension)) + 1j * rng.normal(size=(4, st2.dimension))
    V_batch /= np.linalg.norm(V_batch, axis=1, keepdims=True)
    Y_batch_mf = st2.batched_matvec_cpu(V_batch)
    Y_batch_csr = np.vstack([H2_csr.dot(V_batch[b]) for b in range(4)])
    assert float(np.max(np.abs(Y_batch_mf - Y_batch_csr))) < 1e-14

    # Exact velocity CSR parity & finite-difference dH/dk_alpha parity along x, y, z
    dk_frac = 1e-6
    for ax in (0, 1, 2):
        V_csr = st2.velocity_csr(axis=ax)
        diff_vh = V_csr - V_csr.conj().T
        assert (float(np.max(np.abs(diff_vh.data))) if diff_vh.nnz else 0.0) < 1e-14
        yv_mf = st2.velocity_cpu(v, axis=ax)
        yv_csr = V_csr.dot(v)
        assert float(np.max(np.abs(yv_mf - yv_csr))) < 1e-14

        dk_vec = np.zeros(3, dtype=np.float64)
        dk_vec[ax] = dk_frac
        Hp = st2.to_explicit_csr(k_frac=np.asarray(k_test) + dk_vec)
        Hm = st2.to_explicit_csr(k_frac=np.asarray(k_test) - dk_vec)
        dk_cart = (2.0 * np.pi / (st2.repeat[ax] * st2.a_ref_A)) * dk_frac
        dH_fd = (Hp - Hm).dot(v) / (2.0 * dk_cart)
        assert float(np.max(np.abs(yv_mf - dH_fd))) < 1e-8

    # 2x2x2 supercell at Gamma folds R-point exactly: gap == bulk Eg(R), Kramers < 1e-14
    st2_g = MatrixFreePerovskiteStencil.from_bulk(2, card, k_frac=(0.0, 0.0, 0.0))
    ev_g = np.linalg.eigvalsh(st2_g.to_explicit_csr().toarray())
    kram_g = float(np.max(np.abs(ev_g[1::2] - ev_g[0::2]))) / max(1.0, float(np.max(np.abs(ev_g))))
    assert kram_g < 1e-14
    eg_2x2x2 = float(ev_g[st2_g.n_occ_stoichiometric] - ev_g[st2_g.n_occ_stoichiometric - 1])
    assert abs(eg_2x2x2 - verify_bulk_bands(card)["eg_eV"]) < 1e-13


def test_perovskite_nanocube_3x3x3_nestoklon2023_and_csr_parity() -> None:
    """Exact 3x3x3 Pb (2x2x2 uc) CsPbBr3 nanocube: Eg = 4.0885 eV, <1e-14 CSR parity & commutator."""
    nc = MatrixFreePerovskiteStencil.from_nanocube(3, "CsPbBr3", pad_cells=1, termination="pb_terminated")
    assert nc.grid_shape == (5, 5, 5)
    assert nc.n_active_B == 27
    assert nc.n_active_X == 54
    assert nc.n_active_bx3_atoms == 81
    assert nc.n_spectator_a_sites == 8
    assert nc.n_total_abx3_atoms == 89
    assert nc.box_equivalent_abx3_atoms == 5 * 5 * 5 * 5
    assert nc.n_active_dofs == 20 * 81
    assert nc.n_occ_stoichiometric == 2 * 27 + 8 * 54 == 486

    # Exact <1e-14 CSR parity on full padded vector (with vacuum zeros)
    H_full = nc.to_explicit_csr()
    diff_h = H_full - H_full.conj().T
    assert (float(np.max(np.abs(diff_h.data))) if diff_h.nnz else 0.0) < 1e-15

    rng = np.random.default_rng(77)
    v = rng.normal(size=nc.dimension) + 1j * rng.normal(size=nc.dimension)
    nc.zero_vacuum_inplace(v)
    v /= np.linalg.norm(v)
    assert float(np.max(np.abs(nc.matvec_cpu(v) - H_full.dot(v)))) < 1e-14

    V_b = rng.normal(size=(3, nc.dimension)) + 1j * rng.normal(size=(3, nc.dimension))
    nc.zero_vacuum_inplace(V_b)
    V_b /= np.linalg.norm(V_b, axis=1, keepdims=True)
    Y_b_mf = nc.batched_matvec_cpu(V_b)
    Y_b_csr = np.vstack([H_full.dot(V_b[i]) for i in range(3)])
    assert float(np.max(np.abs(Y_b_mf - Y_b_csr))) < 1e-14

    # Exact finite-nanocube commutator identity: v_alpha = i [H, r_alpha] to <1e-14!
    nx, ny, nz = nc.grid_shape
    a0 = nc.a_ref_A
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    basis_off = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]])
    coords = np.zeros((nx, ny, nz, 4, 3), dtype=np.float64)
    for sub in range(4):
        coords[..., sub, 0] = (ix + basis_off[sub, 0]) * a0
        coords[..., sub, 1] = (iy + basis_off[sub, 1]) * a0
        coords[..., sub, 2] = (iz + basis_off[sub, 2]) * a0
    for ax in (0, 1, 2):
        r_dof = np.repeat(coords[..., ax].ravel(), nc.local_dim)
        comm_v = 1j * (H_full.dot(r_dof * v) - r_dof * H_full.dot(v))
        vel_v = nc.velocity_cpu(v, axis=ax)
        assert float(np.max(np.abs(vel_v - comm_v))) < 1e-14

    # Exact band-edge spectrum via shift-invert Lanczos around bulk mid-gap: Eg = 4.0885 eV!
    H_act = nc.to_explicit_csr(active_only=True).tocsc()
    mid_gap = 0.5 * (0.0 + 2.3517)
    ev, _ = spla.eigsh(H_act, k=16, sigma=mid_gap, which="LM")
    ev = np.sort(ev)
    below = ev[ev < mid_gap]
    above = ev[ev >= mid_gap]
    homo, lumo = float(below[-1]), float(above[0])
    eg_nc = lumo - homo
    assert abs(homo - (-1.1999)) < 5e-4
    assert abs(lumo - 2.8885) < 5e-4
    assert abs(eg_nc - 4.0885) < 5e-4
    # Kramers degeneracy of HOMO and LUMO
    assert abs(float(below[-1] - below[-2])) < 1e-12
    assert abs(float(above[1] - above[0])) < 1e-12


@pytest.mark.parametrize(
    "material,termination,expected_eg_eV",
    [
        ("CsPbBr3", "pb_terminated", 4.0885),
        ("CsPbBr3", "x_terminated", 3.5670),
        ("CsPbBr3", "bx3_stoichiometric", 3.6906),
        ("CsPbI3", "pb_terminated", 3.4515),
    ],
)
def test_perovskite_nanocubes_zero_midgap_surface_states(
    material: str, termination: str, expected_eg_eV: float
) -> None:
    """CsPbBr3 & CsPbI3 {100} nanocubes in vacuum must have ZERO mid-gap surface states."""
    card = get_perovskite_card(material)
    bulk_info = verify_bulk_bands(card)
    vbm_bulk = float(bulk_info["points"]["R"]["vbm_eV"])
    cbm_bulk = float(bulk_info["points"]["R"]["cbm_eV"])
    mid_gap = 0.5 * (vbm_bulk + cbm_bulk)

    nc = MatrixFreePerovskiteStencil.from_nanocube(3, card, pad_cells=1, termination=termination)
    H_act = nc.to_explicit_csr(active_only=True).tocsc()
    ev, _ = spla.eigsh(H_act, k=16, sigma=mid_gap, which="LM")
    ev = np.sort(ev)

    in_bulk_gap = [float(e) for e in ev if (vbm_bulk + 0.005) < e < (cbm_bulk - 0.005)]
    assert len(in_bulk_gap) == 0, f"{material} ({termination}) has mid-gap surface states: {in_bulk_gap}"

    below = ev[ev < mid_gap]
    above = ev[ev >= mid_gap]
    eg_nc = float(above[0] - below[-1])
    assert eg_nc > float(bulk_info["eg_eV"]) + 0.5
    assert abs(eg_nc - expected_eg_eV) < 1e-3
    assert abs(float(below[-1] - below[-2])) < 1e-12
    assert abs(float(above[1] - above[0])) < 1e-12


def test_perovskite_block_sparse_b4_csr_parity_and_solver_integration() -> None:
    """Verify B=4 block-sparse void skipping, <1e-14 CSR parity, KPM/LDOS/ChebFD/Kubo & CUDA source."""
    # 2x2x2 superlattice of 3x3x3 cubes with gap=5 -> period=8, grid=16x16x16, 4x4x4 blocks -> 87.5% void!
    mask_sl = build_perovskite_superlattice_mask(
        n_cubes_per_axis=2,
        cube_n_pb=3,
        gap_cells=5,
        termination="pb_terminated",
        block_size=4,
    )
    assert isinstance(mask_sl, PerovskiteMaskResult)
    assert mask_sl.grid_shape == (16, 16, 16)

    k_pt = (0.13, 0.27, 0.39)
    st_dense = MatrixFreePerovskiteStencil.from_superlattice_mask(mask_sl, "CsPbBr3", block_size=None, k_frac=k_pt)
    st_bs = MatrixFreePerovskiteStencil.from_superlattice_mask(mask_sl, "CsPbBr3", block_size=4, k_frac=k_pt)
    assert isinstance(st_bs, MatrixFreeStencilProtocol)
    assert st_bs.is_block_sparse is True
    assert st_bs.block_size == 4
    assert st_bs.n_occ_blocks == 8
    assert st_bs.n_total_blocks == 64
    assert st_bs.void_block_fraction == pytest.approx(0.875, abs=1e-12)
    assert st_bs.n_active_bx3_atoms == st_dense.n_active_bx3_atoms == 8 * 81
    assert st_bs.n_total_abx3_atoms == st_dense.n_total_abx3_atoms == 8 * 89
    assert st_bs.box_equivalent_abx3_atoms == 5 * 16 * 16 * 16

    # Exact <1e-14 parity between B=4 block-sparse, dense stencil, and explicit CSR
    rng = np.random.default_rng(2026)
    v_dense = rng.normal(size=st_dense.dimension) + 1j * rng.normal(size=st_dense.dimension)
    st_dense.zero_vacuum_inplace(v_dense)
    v_dense /= np.linalg.norm(v_dense)
    v_bs = st_bs.pack_state_to_block_sparse(v_dense)

    y_dense = st_dense.matvec_cpu(v_dense)
    y_bs = st_bs.matvec_cpu(v_bs)
    assert float(np.max(np.abs(y_dense - st_bs.unpack_state_from_block_sparse(y_bs).ravel()))) < 1e-14

    H_bs_csr = st_bs.to_explicit_csr()
    diff_h = H_bs_csr - H_bs_csr.conj().T
    assert (float(np.max(np.abs(diff_h.data))) if diff_h.nnz else 0.0) < 1e-15
    assert float(np.max(np.abs(y_bs - H_bs_csr.dot(v_bs)))) < 1e-14

    # Batched matvec & velocity CSR parity on B=4 block-sparse stencil
    V_bs = rng.normal(size=(3, st_bs.dimension)) + 1j * rng.normal(size=(3, st_bs.dimension))
    st_bs.zero_vacuum_inplace(V_bs)
    V_bs /= np.linalg.norm(V_bs, axis=1, keepdims=True)
    Y_bs = st_bs.batched_matvec_cpu(V_bs)
    for b in range(3):
        assert float(np.max(np.abs(Y_bs[b] - H_bs_csr.dot(V_bs[b])))) < 1e-14
    for ax in (0, 1, 2):
        V_csr = st_bs.velocity_csr(axis=ax)
        assert float(np.max(np.abs(st_bs.velocity_cpu(v_bs, axis=ax) - V_csr.dot(v_bs)))) < 1e-14

    # Fused Chebyshev step parity
    v_old_ref = rng.normal(size=st_bs.dimension) + 1j * rng.normal(size=st_bs.dimension)
    st_bs.zero_vacuum_inplace(v_old_ref)
    v_old_ref /= np.linalg.norm(v_old_ref)
    a_sc, b_sh = 25.0, 5.0
    v_old_fused = v_old_ref.copy()
    n2, dot_re = st_bs.chebyshev_step_fused_cpu(v_bs, v_old_fused, a_sc, b_sh)
    expected_new = (2.0 / a_sc) * (H_bs_csr.dot(v_bs) - b_sh * v_bs) - v_old_ref
    assert float(np.max(np.abs(v_old_fused - expected_new))) < 1e-13
    assert abs(n2 - float(np.vdot(v_bs, v_bs).real)) < 1e-13
    assert abs(dot_re - float(np.vdot(v_bs, expected_new).real)) < 1e-13

    # Seamless solver integration on a small B=4 nanocube (4x4x4 box -> 1 occupied block)
    nc_b4 = MatrixFreePerovskiteStencil.from_nanocube(2, "CsPbBr3", pad_cells=1, block_size=4)
    lb = estimate_spectral_bounds_lanczos(nc_b4, n_steps=20, backend="cpu", dtype="c128", seed=5)
    assert lb[1] > lb[0]
    kpm = compute_kpm_dos(nc_b4, n_moments=48, n_random=2, backend="cpu", dtype="c128", seed=5)
    assert kpm.dos_normalized.size > 0 and np.all(np.isfinite(kpm.dos_normalized))
    ldos = compute_kpm_multiregion_ldos(
        nc_b4,
        {"active": nc_b4.active_atom_mask_cpu(), "surface": nc_b4.surface_atom_mask_cpu()},
        n_moments=32,
        n_random=1,
        backend="cpu",
        dtype="c128",
        seed=5,
    )
    assert set(ldos.keys()) == {"active", "surface"}
    cfd = solve_chebfd(
        nc_b4,
        e_window=(2.9, 3.6),
        subspace_dim=6,
        poly_degree=180,
        max_outer_iters=6,
        tol=1e-6,
        backend="cpu",
        filter_dtype="c128",
        ritz_dtype="c128",
        compute_dipoles=True,
        seed=5,
    )
    assert cfd.energies.size >= 2
    assert abs(float(cfd.energies[0]) - 3.2454) < 5e-4  # Exact 2x2x2 Pb CsPbBr3 LUMO = 3.2454 eV!
    kubo = compute_kubo_optical_conductivity(
        nc_b4,
        axis="x",
        fermi_eV=0.5,
        omega_eV=np.linspace(0.5, 6.0, 16),
        n_random=1,
        fermi_degree=32,
        n_time_steps=16,
        backend="cpu",
        dtype="c128",
        seed=5,
    )
    assert np.all(np.isfinite(kubo.sigma_re_S_m))

    # CUDA C++ kernel source verification (64-bit indexing + warp-shuffle fused reduction + B=4)
    src = st_bs.cuda_kernel_source("c64")
    for token in (
        "long long",
        "__shfl_down_sync",
        "#define BS 4",
        "#define USE_BLOCK_SPARSE 1",
        "pv_stencil_matvec",
        "pv_stencil_cheb_step_fused",
        "pv_stencil_matvec_batch",
        "pv_stencil_velocity",
    ):
        assert token in src
    assert "double2" in build_perovskite_cuda_kernel_source("c128", use_block_sparse=False)


def test_perovskite_large_scale_memory_accounting_128_and_288() -> None:
    """Verify transparent atom counts & B=4 VRAM footprint at 128^3 (10.5M) and 288^3 (119.4M ABX3)."""
    m128 = build_perovskite_superlattice_mask(
        n_cubes_per_axis=8, cube_n_pb=12, gap_cells=4, termination="pb_terminated", block_size=4
    )
    st128 = MatrixFreePerovskiteStencil.from_superlattice_mask(m128, "CsPbBr3", block_size=4)
    rep128 = st128.memory_report("c64")
    assert rep128["box_equivalent_abx3_atoms"] == 5 * (128 ** 3) == 10_485_760
    assert rep128["box_equivalent_bx3_atoms"] == 4 * (128 ** 3) == 8_388_608
    assert rep128["void_block_fraction"] > 0.50
    assert rep128["two_vector_kpm_gib"] < 2.0

    m288 = build_perovskite_superlattice_mask(
        n_cubes_per_axis=12, cube_n_pb=16, gap_cells=8, termination="pb_terminated", block_size=4
    )
    st288 = MatrixFreePerovskiteStencil.from_superlattice_mask(m288, "CsPbBr3", block_size=4)
    rep288 = st288.memory_report("c64")
    assert rep288["box_equivalent_abx3_atoms"] == 5 * (288 ** 3) == 119_439_360
    assert rep288["box_equivalent_bx3_atoms"] == 4 * (288 ** 3) == 95_551_488
    assert rep288["void_block_fraction"] > 0.65
    assert rep288["two_vector_kpm_gib"] < 12.0  # Fits easily on 1x L4 (24 GB) or 1x A100 (40/80 GB)!


# ---------------------------------------------------------------------------
# 3. 2D Square & Honeycomb QDSL Geometry Builders & <1e-14 Stencil CSR Parity
# ---------------------------------------------------------------------------

def test_supported_lattices_includes_perovskite() -> None:
    assert "perovskite_pm3m" in SUPPORTED_LATTICES
    assert "zincblende" in SUPPORTED_LATTICES
    assert "rocksalt" in SUPPORTED_LATTICES


def test_2d_square_qdsl_pbse_geometry_and_rocksalt_csr_parity() -> None:
    """2D square QDSL (Kalesaki 2013 PbSe): z vacuum slab, in-plane connectivity & <1e-14 RS CSR parity."""
    pbse = get_rocksalt_card("PbSe")
    mask_sq = build_qdsl_mask(
        geometry="square_2d",
        n=(4, 4, 4),
        core_diameter_nm=1.35,
        neck_diameter_nm=0.65,
        dot_shape="truncated_cube",
        truncation_q=0.45,
        a_ref_A=pbse.a0_A,
        lattice="rocksalt",
        neck_mode="legacy_cylinder",  # v2.1 fixture: 1.1 nm inter-dot gap bridged by cylinder rods
    )
    assert isinstance(mask_sq, QDMaskResult)
    assert mask_sq.metadata["qdsl_geometry"] == "square_2d"
    assert mask_sq.metadata["is_2d_slab"] is True
    assert mask_sq.metadata["coordination_number"] == 4
    assert mask_sq.metadata["has_z_vacuum_slab"] is True
    assert mask_sq.metadata["vacuum_slab_z_A"] > pbse.a0_A
    assert int(np.count_nonzero(mask_sq.region_mask("neck"))) > 0

    conn = _check_2d_slab_connectivity(mask_sq)
    assert conn["z_boundary_bonds"] == 0, "2D slab must have ZERO bonds across periodic z boundary!"
    assert conn["n_components"] == 1, f"Expected single connected 2D square QDSL, got {conn['n_components']}"
    assert conn["wraps_x"] == 1 and conn["wraps_y"] == 1

    # Exact <1e-14 CSR parity with MatrixFreeRocksaltStencil (PbSe sp3d5s*+SOC)
    st_rs = MatrixFreeRocksaltStencil.from_2bit_masks(
        mask_sq.repeat,
        mask_sq.anion_codes,
        mask_sq.cation_codes,
        params=pbse.to_gpu_stencil_params(),
        k_frac=(0.25, 0.15, 0.0),
        a_ref_A=pbse.a0_A,
        include_nnn=False,
    )
    H_csr, Vx_csr = _explicit_rs_2bit_csr(st_rs)
    diff_h = H_csr - H_csr.conj().T
    assert (float(np.max(np.abs(diff_h.data))) if diff_h.nnz else 0.0) < 1e-14

    rng = np.random.default_rng(314)
    v = rng.normal(size=st_rs.dimension) + 1j * rng.normal(size=st_rs.dimension)
    st_rs.zero_vacuum_inplace(v)
    v /= np.linalg.norm(v)
    assert float(np.max(np.abs(st_rs.matvec_cpu(v) - H_csr.dot(v)))) < 1e-14
    assert float(np.max(np.abs(st_rs.velocity_matvec_cpu(v, axis=0) - Vx_csr.dot(v)))) < 1e-14

    V_b = rng.normal(size=(2, st_rs.dimension)) + 1j * rng.normal(size=(2, st_rs.dimension))
    st_rs.zero_vacuum_inplace(V_b)
    V_b /= np.linalg.norm(V_b, axis=1, keepdims=True)
    Y_b = st_rs.matvec_batch_cpu(V_b)
    for i in range(2):
        assert float(np.max(np.abs(Y_b[i] - H_csr.dot(V_b[i])))) < 1e-14


@pytest.mark.parametrize(
    "hc_cell,n_rep,d_core_nm,d_neck_nm,buckling_nm",
    [
        ("orthorhombic_4dot", (8, 12, 4), 1.40, 0.85, 0.0),
        ("rectangular_2dot", (4, 4, 4), 1.15, 0.65, 0.0),
        ("rectangular_2dot", (4, 4, 4), 1.05, 0.65, 0.35),
    ],
)
def test_2d_honeycomb_qdsl_hgte_geometry_and_zb_csr_parity(
    hc_cell: str,
    n_rep: Tuple[int, int, int],
    d_core_nm: float,
    d_neck_nm: float,
    buckling_nm: float,
) -> None:
    """2D honeycomb QDSL (Kalesaki 2014 / Beugeling 2015 HgTe): z vacuum, 3-fold necks & <1e-14 ZB CSR parity."""
    hgte = get_zb_card("HgTe")
    a0 = hgte.a0_A["Hg"]
    mask_hc = build_2d_qdsl_mask(
        geometry="honeycomb_2d",
        honeycomb_cell=hc_cell,
        n=n_rep,
        core_diameter_nm=d_core_nm,
        neck_diameter_nm=d_neck_nm,
        dot_shape="truncated_cube",
        truncation_q=0.50,
        buckling_nm=buckling_nm,
        a_ref_A=a0,
        lattice="zincblende",
        neck_mode="legacy_cylinder",  # v2.1 fixture: unbridged gaps under rod-free epitaxial contact
    )
    assert mask_hc.metadata["qdsl_geometry"] == "honeycomb_2d"
    assert mask_hc.metadata["is_2d_slab"] is True
    assert mask_hc.metadata["coordination_number"] == 3
    assert mask_hc.metadata["n_dots"] == (4 if hc_cell == "orthorhombic_4dot" else 2)
    assert len(mask_hc.metadata["neck_segments_A"]) == (6 if hc_cell == "orthorhombic_4dot" else 3)
    assert mask_hc.metadata["has_z_vacuum_slab"] is True
    assert mask_hc.metadata["vacuum_slab_z_A"] > 0.5 * a0
    assert int(np.count_nonzero(mask_hc.region_mask("neck"))) > 0

    conn = _check_2d_slab_connectivity(mask_hc)
    assert conn["z_boundary_bonds"] == 0, "Honeycomb 2D slab must have ZERO bonds across periodic z boundary!"
    assert conn["n_components"] == 1, f"Expected single connected honeycomb QDSL, got {conn['n_components']}"
    assert conn["wraps_x"] == 1 and conn["wraps_y"] == 1

    # Exact <1e-14 CSR parity with MatrixFreeZincblendeStencil (HgTe sp3s*+SOC + ligand passivation)
    st_zb = MatrixFreeZincblendeStencil.from_2bit_masks(
        mask_hc.repeat,
        mask_hc.anion_codes,
        mask_hc.cation_codes,
        params=hgte,
        k_frac=(0.33, 0.33, 0.0),
        a_ref_A=a0,
        passivation_shift_eV=12.0,
    )
    H_csr = _explicit_zb_2bit_csr(st_zb)
    diff_h = H_csr - H_csr.conj().T
    assert (float(np.max(np.abs(diff_h.data))) if diff_h.nnz else 0.0) < 1e-14

    rng = np.random.default_rng(999)
    v = rng.normal(size=st_zb.dimension) + 1j * rng.normal(size=st_zb.dimension)
    st_zb.zero_vacuum_inplace(v)
    v /= np.linalg.norm(v)
    assert float(np.max(np.abs(st_zb.matvec_cpu(v) - H_csr.dot(v)))) < 1e-14

    # Also verify exact Kramers degeneracy and TRS on active subspace at Gamma for compact 2-dot cell
    if hc_cell == "rectangular_2dot" and buckling_nm == 0.0:
        st_zb_g = MatrixFreeZincblendeStencil.from_2bit_masks(
            mask_hc.repeat,
            mask_hc.anion_codes,
            mask_hc.cation_codes,
            params=hgte,
            k_frac=(0.0, 0.0, 0.0),
            a_ref_A=a0,
            passivation_shift_eV=12.0,
        )
        H_g = _explicit_zb_2bit_csr(st_zb_g)
        act_dofs = np.repeat(st_zb_g.active_atom_mask_cpu().ravel(), st_zb_g.local_dim)
        H_act = H_g[act_dofs][:, act_dofs].tocsc()
        ev, _ = spla.eigsh(H_act, k=10, sigma=0.05, which="LM")
        ev = np.sort(ev)
        kram = float(np.max(np.abs(ev[1::2] - ev[0::2])))
        assert kram < 1e-12
        # Exact sparse TRS check: U_tr @ H^* @ U_tr^H == H
        n_half = H_act.shape[0] // 2
        U_tr = sp.kron(sp.eye(n_half, format="csr"), sp.csr_matrix(-1j * PAULI_MATRICES[1]), format="csr")
        trs_diff = U_tr @ H_act.conj() @ U_tr.conj().T - H_act
        assert (float(np.max(np.abs(trs_diff.data))) if trs_diff.nnz else 0.0) < 1e-14
