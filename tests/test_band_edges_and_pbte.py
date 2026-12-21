"""Phase 1 v2.1 regression suite: stoichiometric band edges, TRIM Kramers guard,
PbTe sp3 passivation & CSR parity, Perovskite BX3 stoichiometry, and Brus exciton.

Covers:
- Exact stoichiometric electron counting across Zincblende (bipolar & monopolar),
  Rocksalt IV-VI (PbS, PbSe, PbTe), and Cubic Perovskite BX_3 (CsPbBr3 2x2x2 & 3x3x3).
- Stoichiometric interband 1S_h -> 1S_e recovery & 1S_e -> 1P_e intraband trap
  rejection via ``find_qd_band_edges_stoichiometric`` + ``verify_interband_edges``,
  including exact KPM valence-cliff bracketing on all 3 n=12 HgTe benchmarks
  (HgTe d=6.0 nm, HgTe/CdTe d=4.5+0.65 nm, HgTe QDSL d=5.4 nm) and full ChebFD
  verification (end-to-end on n=8 on CPU and on n=12 on GPU or KANE3D_RUN_SLOW_N12=1).
- Basis-aware ``recommended_rocksalt_passivation`` & scalar ``a0_A`` handling:
  PbTe d=3.0 nm surface weight drops from 56.5% to 10.6%/14.4% (<25%) with clean
  Kramers doublets and <1e-14 c128 CSR parity, while PbS and PbSe d=3.0 nm remain
  self-passivating (surf_wt < 36%, exact gaps preserved, <1e-14 CSR parity).
- Strict TRIM even-state-count & Kramers boundary-doublet guard, broken-TR
  rejection, Chebyshev overflow recovery, and c128 polish in ``solve_chebfd``.
- Exact analytic direct Coulomb and Brus (1984) dielectric polarization values
  in ``compute_brus_exciton_correction`` and ``MATERIAL_EPS_INF``.
"""
from __future__ import annotations

import math
import os
import types
from typing import Dict, Tuple

import numpy as np
import pytest
from scipy import linalg as sp_linalg
from scipy import sparse
from scipy.sparse.linalg import eigsh

from kane3d.gpu_tb.block_sparse_stencil import BlockSparseZincblendeStencil
from kane3d.gpu_tb.chebfd_gpu import (
    ChebFDResult,
    _kpm_idos_analytical,
    compute_state_orbital_character,
    find_qd_band_edges_stoichiometric,
    is_trim_k_point,
    solve_chebfd,
    stoichiometric_electron_count,
    verify_interband_edges,
)
from kane3d.gpu_tb.kpm_and_chefsi import (
    compute_kpm_dos,
    estimate_spectral_bounds_lanczos,
)
from kane3d.gpu_tb.qd_geometries import (
    atom_positions_A,
    build_qdsl_mask,
    build_single_qd_mask,
)
from kane3d.gpu_tb.stencil_cuda import (
    SITE_CORE,
    SITE_SURFACE,
    SITE_VACUUM,
    MatrixFreeZincblendeStencil,
    unpack_2bit,
)
from kane3d.gpu_tb.stencil_perovskite_cuda import MatrixFreePerovskiteStencil
from kane3d.gpu_tb.stencil_rocksalt_cuda import (
    MatrixFreeRocksaltStencil,
    _octahedral_sp_projector,
    _sk_block_from_channel_dict,
    recommended_rocksalt_passivation,
)
from kane3d.hamiltonians.atomistic_sk import HALASZ_BALENTS_2012_SP3S_STAR
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.observables.auger_and_exciton import (
    BRUS_COULOMB_PREFACTOR,
    MATERIAL_EPS_INF,
    compute_brus_exciton_correction,
)


def _run_slow_n12_hgte() -> bool:
    """Run full n=12 3-geometry HgTe ChebFD tests on operational GPU or when KANE3D_RUN_SLOW_N12=1."""
    if os.environ.get("KANE3D_RUN_SLOW_N12", "").strip().lower() in ("1", "true", "yes"):
        return True
    try:
        import cupy as cp  # type: ignore[import-not-found]
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return False
        probe = cp.zeros((1,), dtype=cp.float32)
        probe *= 1.0
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Helpers: independent dense/CSR builders & mock stencils for exact validation
# ---------------------------------------------------------------------------

def _build_independent_rocksalt_csr(stencil: MatrixFreeRocksaltStencil) -> sparse.csr_matrix:
    """Assemble exact complex128 CSR Hamiltonian directly from 6-NN/12-NNN geometry."""
    nx, ny, nz = stencil.repeat
    a = stencil.a_ref_A
    pos = atom_positions_A(stencil.repeat, a_ref_A=a, lattice="rocksalt").reshape(stencil.n_atoms, 3)
    assert stencil.anion_codes is not None and stencil.cation_codes is not None
    an_c = unpack_2bit(stencil.anion_codes, stencil.n_prim)
    cat_c = unpack_2bit(stencil.cation_codes, stencil.n_prim)
    codes = np.stack([an_c, cat_c], axis=-1).reshape(stencil.n_atoms)
    alphas = np.tile(np.array([0, 1], dtype=np.int32), stencil.n_prim)
    ldim = stencil.local_dim
    spin_eye = np.eye(stencil.spin, dtype=np.float64)
    k = np.asarray(stencil.k_frac, dtype=np.float64)
    two_rep = np.array([2.0 * nx, 2.0 * ny, 2.0 * nz], dtype=np.float64)
    nnn_sk = getattr(stencil.params, "nnn_sk", None)

    active_idx = np.flatnonzero(codes != SITE_VACUUM)
    rows, cols, data = [], [], []

    u_int = np.rint(2.0 * pos / a).astype(np.int64)
    mod_arr = np.array([2 * nx, 2 * ny, 2 * nz], dtype=np.int64)
    u_mod = np.mod(u_int, mod_arr)
    coord_to_idx: Dict[Tuple[int, int, int], int] = {
        (int(u_mod[i, 0]), int(u_mod[i, 1]), int(u_mod[i, 2])): i for i in range(stencil.n_atoms)
    }

    nn_dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    nnn_dirs = [
        (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
        (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
        (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
    ]

    def _add_blk(i_a: int, j_a: int, blk: np.ndarray) -> None:
        r0, c0 = i_a * ldim, j_a * ldim
        rr, cc = np.meshgrid(np.arange(r0, r0 + ldim), np.arange(c0, c0 + ldim), indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        data.append(blk.ravel())

    for i in active_idx:
        c_i = int(codes[i])
        ons = (stencil._onsite_an_tbl[c_i - 1] if alphas[i] == 0 else stencil._onsite_cat_tbl[c_i - 1]).copy()
        ui = u_mod[i]
        for du in nn_dirs:
            du_arr = np.array(du, dtype=np.int64)
            j = coord_to_idx[tuple(int(v) for v in np.mod(ui + du_arr, mod_arr))]
            u_dir = du_arr.astype(np.float64)
            if codes[j] == SITE_VACUUM:
                pass_e = stencil.passivation_anion_shift_eV if alphas[i] == 0 else stencil.passivation_cation_shift_eV
                if pass_e != 0.0:
                    ax = int(np.argmax(np.abs(u_dir)))
                    sig = +1 if u_dir[ax] > 0 else -1
                    ons += pass_e * _octahedral_sp_projector(stencil.orbitals, stencil.spin, ax, sig)
                continue
            if alphas[i] == 0 and alphas[j] == 1:
                cat_c_j = int(codes[j])
                cat_el = (
                    stencil.core_cation
                    if (cat_c_j == SITE_CORE or (cat_c_j == SITE_SURFACE and not stencil._surface_is_shell))
                    else stencil.barrier_cation
                )
                T_orb = _sk_block_from_channel_dict(stencil.orbitals, stencil.params.sk[cat_el], u_dir)
                du_cell = du_arr + np.array([1, 0, 0], dtype=np.int64)
                phase = np.exp(2j * np.pi * float(np.dot(k, du_cell / two_rep)))
                blk = phase * np.kron(T_orb, spin_eye)
                _add_blk(i, j, blk)
                _add_blk(j, i, blk.conj().T)
        _add_blk(i, i, ons)

        if stencil.has_nnn and nnn_sk is not None:
            for du in nnn_dirs:
                du_arr = np.array(du, dtype=np.int64)
                j = coord_to_idx[tuple(int(v) for v in np.mod(ui + du_arr, mod_arr))]
                if codes[j] == SITE_VACUUM:
                    continue
                u_dir = du_arr.astype(np.float64) / math.sqrt(2.0)
                phase = np.exp(2j * np.pi * float(np.dot(k, du_arr / two_rep)))
                el = stencil.anion if alphas[i] == 0 else stencil.core_cation
                T_orb = _sk_block_from_channel_dict(stencil.orbitals, nnn_sk[el], u_dir)
                _add_blk(i, j, phase * np.kron(T_orb, spin_eye))

    return sparse.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(stencil.dimension, stencil.dimension),
        dtype=np.complex128,
    ).tocsr()


def _exact_active_eigh_zb(stencil: BlockSparseZincblendeStencil) -> np.ndarray:
    """Exact dense eigenvalues on active DOFs of a small BlockSparseZincblendeStencil."""
    act_atoms = np.flatnonzero(stencil.active_atom_mask_cpu())
    ldim = stencil.local_dim
    act_dofs = (act_atoms[:, None] * ldim + np.arange(ldim)[None, :]).ravel()
    n_act = act_dofs.size
    H = np.empty((n_act, n_act), dtype=np.complex128)
    e_vec = np.zeros(stencil.dimension, dtype=np.complex128)
    for col, dof in enumerate(act_dofs):
        e_vec[dof] = 1.0
        H[:, col] = stencil.matvec_cpu(e_vec)[act_dofs]
        e_vec[dof] = 0.0
    H = 0.5 * (H + H.conj().T)
    return sp_linalg.eigvalsh(H)


class _DenseMockStencil:
    """Minimal Hermitian dense stencil for controlled TRIM Kramers & overflow tests."""

    has_gpu: bool = False

    def __init__(self, H: np.ndarray, *, k_frac: Tuple[float, float, float], spin: int = 2) -> None:
        self.H = np.asarray(H, dtype=np.complex128)
        self.dimension = int(self.H.shape[0])
        self.local_dim = int(spin)
        self.n_atoms = self.dimension // self.local_dim
        self.n_prim = max(1, self.n_atoms // 2)
        self.spin = int(spin)
        self.a_ref_A = 6.4615
        self.k_frac = tuple(float(v) for v in k_frac)

    def estimate_spectral_bounds(self) -> Tuple[float, float]:
        row_sums = np.sum(np.abs(self.H), axis=1)
        diag = np.real(np.diag(self.H))
        off = row_sums - np.abs(diag)
        return float(np.min(diag - off)), float(np.max(diag + off))

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        return (self.H @ np.asarray(x, dtype=np.complex128).reshape(-1)).astype(x.dtype, copy=False)

    def chebyshev_step_cpu(self, v_cur: np.ndarray, v_old: np.ndarray, a_scale: float, b_shift: float) -> None:
        hv = self.matvec_cpu(v_cur)
        np.copyto(v_old, (2.0 / float(a_scale)) * (hv - float(b_shift) * v_cur) - v_old)

    def bytes_per_matvec(self, dtype: object = np.complex64) -> int:
        return int(2 * self.dimension * np.dtype(dtype).itemsize)


# ---------------------------------------------------------------------------
# 1. Exact Stoichiometric Electron Counting Across ZB, Rocksalt, & Perovskite
# ---------------------------------------------------------------------------

@pytest.mark.loop1
def test_stoichiometric_electron_count_all_lattices_and_passivations() -> None:
    """Verify exact n_occ against full dense eigh on non-stoichiometric ZB, RS, and CsPbBr3."""
    # 1a. Zincblende non-stoichiometric HgTe d=2.2 nm (bipolar & monopolar passivation)
    card_hg = get_material_card("HgTe")
    m_hg = build_single_qd_mask(shape="sphere", core_diameter_nm=2.2, n=6, a_ref_A=6.4615, lattice="zincblende")
    st_bip = BlockSparseZincblendeStencil.from_qd_mask(
        m_hg, params=card_hg, passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0
    )
    n_occ_bip, det_bip = stoichiometric_electron_count(st_bip, return_details=True)
    assert det_bip["lattice"] == "zincblende"
    assert det_bip["n_active_anions"] != det_bip["n_active_cations"]  # genuinely non-stoichiometric!
    assert n_occ_bip == 8 * det_bip["n_active_anions"]
    ev_bip = _exact_active_eigh_zb(st_bip)
    assert ev_bip[n_occ_bip - 1] < -0.35
    assert ev_bip[n_occ_bip] > 0.35
    assert (ev_bip[n_occ_bip] - ev_bip[n_occ_bip - 1]) > 0.80

    # Monopolar positive passivation (+15, +15): n_occ = 2 * n_intact_bonds
    st_mono = BlockSparseZincblendeStencil.from_qd_mask(
        m_hg, params=card_hg, passivation_anion_shift_eV=+15.0, passivation_cation_shift_eV=+15.0
    )
    n_occ_mono, det_mono = stoichiometric_electron_count(st_mono, return_details=True)
    assert det_mono["n_intact_bonds"] is not None
    assert n_occ_mono == 2 * int(det_mono["n_intact_bonds"])
    ev_mono = _exact_active_eigh_zb(st_mono)
    assert ev_mono[n_occ_mono - 1] < -0.35
    assert ev_mono[n_occ_mono] > 0.25
    assert (ev_mono[n_occ_mono] - ev_mono[n_occ_mono - 1]) > 0.70

    # 1b. Rocksalt IV-VI non-stoichiometric PbTe d=1.5 nm (n=4): n_occ = 8*n_an + 2*n_cat
    card_pbte = get_material_card("PbTe")
    m_pbte = build_single_qd_mask(shape="sphere", core_diameter_nm=1.5, n=4, a_ref_A=card_pbte.a0_A, lattice="rocksalt")
    st_pbte = MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=(4, 4, 4),
        anion_codes=m_pbte.anion_codes,
        cation_codes=m_pbte.cation_codes,
        params=card_pbte.to_gpu_stencil_params(),
        a_ref_A=card_pbte.a0_A,
        include_nnn=True,
    )
    n_occ_rs, det_rs = stoichiometric_electron_count(st_pbte, return_details=True)
    assert det_rs["lattice"] == "rocksalt"
    assert det_rs["n_active_anions"] != det_rs["n_active_cations"]
    assert n_occ_rs == 8 * det_rs["n_active_anions"] + 2 * det_rs["n_active_cations"]
    H_csr = _build_independent_rocksalt_csr(st_pbte)
    act_atoms = np.flatnonzero(st_pbte.active_atom_mask_cpu())
    act_dofs = (act_atoms[:, None] * st_pbte.local_dim + np.arange(st_pbte.local_dim)[None, :]).ravel()
    ev_rs = sp_linalg.eigvalsh(H_csr[act_dofs][:, act_dofs].toarray())
    assert (ev_rs[n_occ_rs] - ev_rs[n_occ_rs - 1]) > 1.5

    # 1c. Real MatrixFreePerovskiteStencil pb_terminated nanocubes (2x2x2 and 3x3x3 CsPbBr3)
    for side, exp_b, exp_x, exp_nocc in [(2, 8, 12, 112), (3, 27, 54, 486)]:
        st_pv = MatrixFreePerovskiteStencil.from_nanocube(side, "CsPbBr3", termination="pb_terminated", pad_cells=1)
        n_occ_pv, det_pv = stoichiometric_electron_count(st_pv, return_details=True)
        assert det_pv["lattice"] == "perovskite"
        assert det_pv["n_active_cations"] == exp_b
        assert det_pv["n_active_anions"] == exp_x
        assert n_occ_pv == exp_nocc
        assert n_occ_pv == int(st_pv.n_occ_stoichiometric)


@pytest.mark.loop2
def test_perovskite_cspbbr3_2x2x2_and_3x3x3_stoichiometric_band_edges() -> None:
    """Verify CsPbBr3 2x2x2 (n_occ=112, Eg=5.3949 eV) and 3x3x3 (n_occ=486, Eg=4.0885 eV)."""
    for side, exp_nocc, exp_eg in [(2, 112, 5.3949), (3, 486, 4.0885)]:
        st_pv = MatrixFreePerovskiteStencil.from_nanocube(side, "CsPbBr3", termination="pb_terminated", pad_cells=1)
        res = find_qd_band_edges_stoichiometric(
            st_pv,
            backend="cpu",
            dtype="c64",
            ritz_dtype="c128",
            subspace_dim=12,
            max_outer_iters=7,
            tol=1e-6,
            kramers_tol=1e-5,
            kpm_moments=512,
            kpm_random=4,
            compute_dipoles=False,
            compute_ipr=True,
            seed=1729,
        )
        assert res["n_occ_stoichiometric"] == exp_nocc
        assert res["converged"] is True
        assert res["window_certified"] is True
        assert res["interband_verified"] is True
        assert res["kramers_eV"] <= 1e-10
        assert abs(res["gap_eV"] - exp_eg) < 2e-4, f"CsPbBr3 {side}^3: Eg={res['gap_eV']:.6f} vs {exp_eg:.4f}"
        # R-point orbital character: VBM is Br_p + Pb_s antibonding, CBM is Pb_p dominated
        assert (res["vbm_character"]["anion_p"] + res["vbm_character"]["cation_s"]) > 0.75
        assert res["cbm_character"]["cation_p"] > 0.85


# ---------------------------------------------------------------------------
# 2. HgTe Interband 1S_h -> 1S_e Recovery & 1S_e -> 1P_e Intraband Trap Guard
# ---------------------------------------------------------------------------

@pytest.mark.loop2
def test_hgte_stoichiometric_interband_recovery_trap_rejection_and_n12_bracketing() -> None:
    """Prove end-to-end HgTe interband recovery, 1S_e->1P_e trap rejection, and n=12 bracketing."""
    card_hg = get_material_card("HgTe")
    a0_hg = card_hg.a0_A[card_hg.cations[0]]

    # 2a. Full end-to-end ChebFD on HgTe d=2.2 nm (n=6): clean solve + forced 1S_e->1P_e trap shift
    m_small = build_single_qd_mask(shape="sphere", core_diameter_nm=2.2, n=6, a_ref_A=a0_hg, lattice="zincblende")
    st_small = BlockSparseZincblendeStencil.from_qd_mask(
        m_small, params=card_hg, passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0
    )
    res_clean = find_qd_band_edges_stoichiometric(
        st_small,
        backend="cpu",
        dtype="c64",
        ritz_dtype="c128",
        subspace_dim=12,
        max_outer_iters=7,
        tol=1e-6,
        kramers_tol=1e-5,
        kpm_moments=512,
        kpm_random=4,
        compute_dipoles=True,
        compute_ipr=True,
        seed=1729,
    )
    assert res_clean["converged"] is True
    assert res_clean["window_certified"] is True
    assert res_clean["interband_verified"] is True
    assert res_clean["kramers_eV"] <= 1e-10
    assert abs(res_clean["vbm_eV"] - (-0.556042)) < 1e-5
    assert abs(res_clean["cbm_eV"] - (+0.544756)) < 1e-5
    assert res_clean["vbm_character"]["anion_p"] > 0.50
    assert res_clean["vbm_character"]["cation_s"] < 0.25
    assert res_clean["cbm_character"]["cation_s"] > 0.25
    assert res_clean["dipole_1S_avg_eV2A2"] > 0.0

    # Force initial midpoint into the 1S_e -> 1P_e intraband gap and verify rejection + shift recovery
    trap_mid = float(res_clean["cbm_eV"]) + 0.25
    res_trap = find_qd_band_edges_stoichiometric(
        st_small,
        backend="cpu",
        dtype="c64",
        ritz_dtype="c128",
        subspace_dim=12,
        max_outer_iters=7,
        tol=1e-6,
        kramers_tol=1e-5,
        kpm_moments=512,
        kpm_random=4,
        compute_dipoles=False,
        compute_ipr=False,
        initial_e_mid_eV=trap_mid,
        seed=1729,
    )
    assert res_trap["intraband_trap_rejected"] is True
    assert res_trap["window_shifts"] >= 1
    assert res_trap["converged"] is True
    assert res_trap["interband_verified"] is True
    assert abs(res_trap["vbm_eV"] - res_clean["vbm_eV"]) < 1e-6
    assert abs(res_trap["cbm_eV"] - res_clean["cbm_eV"]) < 1e-6

    # Direct verify_interband_edges rejection on real 1S_e -> 1P_e eigenvectors of HgTe d=2.2 nm
    cbm_r = res_clean["cbm_result"]
    p_res = solve_chebfd(
        st_small,
        (float(res_clean["cbm_eV"]) + 0.25, float(res_clean["cbm_eV"]) + 0.65),
        subspace_dim=10,
        damping="lanczos",
        max_outer_iters=5,
        tol=1e-5,
        bounds=cbm_r.spectral_bounds,
        backend="cpu",
        filter_dtype="c64",
        ritz_dtype="c128",
        seed=1729,
    )
    assert p_res.n_states >= 2
    ver_intraband = verify_interband_edges(
        np.array([float(cbm_r.energies[0]), float(p_res.energies[0])], dtype=np.float64),
        np.column_stack([cbm_r.eigenvectors[:, 0], p_res.eigenvectors[:, 0]]),
        st_small,
        vbm_idx=0,
        cbm_idx=1,
    )
    assert ver_intraband["valid"] is False
    assert ver_intraband["reason"] == "intraband_cbm_as_vbm"
    assert ver_intraband["vbm_character"]["cation_s"] > 0.50

    # 2b. Verify all 3 real n=12 benchmark geometries (HgTe 6.0nm, HgTe/CdTe 4.5+0.65nm, HgTe QDSL 5.4nm):
    #     exact stoichiometric electron counts & KPM valence-cliff midpoint strictly inside true 1S_h->1S_e gap
    #     (whereas naive argmin(dos) falls above CBM into the 1S_e->1P_e intraband trap on all 3!).
    m_qd = build_single_qd_mask(shape="sphere", core_diameter_nm=6.0, n=12, a_ref_A=a0_hg, lattice="zincblende")
    st_qd = BlockSparseZincblendeStencil.from_qd_mask(
        m_qd, params=card_hg, passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0
    )
    m_cs = build_single_qd_mask(
        shape="sphere", core_diameter_nm=4.5, shell_thickness_nm=0.65, n=12, a_ref_A=6.4615, lattice="zincblende"
    )
    st_cs = BlockSparseZincblendeStencil.from_qd_mask(
        m_cs, params=HALASZ_BALENTS_2012_SP3S_STAR, passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0
    )
    m_sl = build_qdsl_mask(
        geometry="sc_necked",
        n=12,
        core_diameter_nm=5.4,
        neck_diameter_nm=0.0,
        vacuum_pores=True,
        a_ref_A=a0_hg,
        lattice="zincblende",
    )
    st_sl = BlockSparseZincblendeStencil.from_qd_mask(
        m_sl, params=card_hg, k_frac=(0.0, 0.0, 0.0), passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0
    )

    for label, st, exp_nocc, true_vbm, true_cbm in [
        ("HgTe_d6.0nm", st_qd, 13768, -0.1272683, +0.0484801),
        ("HgTe_CdTe_4.5+0.65nm", st_cs, 12040, -0.1789511, +0.0852532),
        ("HgTe_QDSL_5.4nm_Gamma", st_sl, 9640, -0.1481287, +0.0963371),
    ]:
        n_occ = stoichiometric_electron_count(st)
        assert n_occ == exp_nocc
        b = estimate_spectral_bounds_lanczos(st, n_steps=48, safety_pad_frac=0.04, backend="cpu", dtype="c64", seed=1729)
        e_grid = np.linspace(b[0], b[1], 4096)
        kpm = compute_kpm_dos(st, n_moments=512, n_random=4, e_grid=e_grid, bounds=b, backend="cpu", dtype="c64", seed=1729)
        dos = np.maximum(0.0, kpm.dos_normalized)
        idos = _kpm_idos_analytical(kpm.moments, e_grid, kpm.a_scale, kpm.b_shift, st.n_active_dofs)
        n_tol = max(24.0, 0.035 * float(st.n_active_dofs) / 2.0)
        sel = np.flatnonzero(np.abs(idos - float(n_occ)) <= n_tol)
        i_min = int(sel[int(np.argmin(dos[sel]))])
        # Old naive argmin(dos) lands above true CBM (inside 1S_e->1P_e trap!)
        assert float(e_grid[i_min]) > true_cbm, f"{label}: expected naive argmin > CBM"
        # New valence-cliff shift lands strictly inside the true interband gap (true_vbm < e_mid < true_cbm)!
        kpm_res = math.pi * float(kpm.a_scale) / 512.0
        e_floor = max(float(e_grid[sel[0]]), float(e_grid[i_min]) - 1.5 * kpm_res)
        i_mid = i_min
        while i_mid > int(sel[0]) and float(e_grid[i_mid - 1]) >= e_floor and float(dos[i_mid - 1]) <= 3.0 * float(dos[i_min]):
            i_mid -= 1
        e_mid = float(e_grid[i_mid])
        assert true_vbm < e_mid < true_cbm, f"{label}: e_mid={e_mid:+.4f} not in ({true_vbm:+.4f}, {true_cbm:+.4f})"


@pytest.mark.loop2
@pytest.mark.skipif(
    not _run_slow_n12_hgte(),
    reason="Full n=12 3-geometry HgTe ChebFD takes ~15 min on CPU (~10s on GPU); set KANE3D_RUN_SLOW_N12=1 to force on CPU.",
)
def test_hgte_n12_full_chebfd_three_benchmarks_exact() -> None:
    """Full n=12 ChebFD verification (<1e-5 eV) on HgTe 6.0nm, HgTe/CdTe 4.5+0.65nm, & HgTe QDSL 5.4nm."""
    card_hg = get_material_card("HgTe")
    a0_hg = card_hg.a0_A[card_hg.cations[0]]
    backend = "auto"

    m_qd = build_single_qd_mask(shape="sphere", core_diameter_nm=6.0, n=12, a_ref_A=a0_hg, lattice="zincblende")
    st_qd = BlockSparseZincblendeStencil.from_qd_mask(
        m_qd, params=card_hg, passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0
    )
    m_cs = build_single_qd_mask(
        shape="sphere", core_diameter_nm=4.5, shell_thickness_nm=0.65, n=12, a_ref_A=6.4615, lattice="zincblende"
    )
    st_cs = BlockSparseZincblendeStencil.from_qd_mask(
        m_cs, params=HALASZ_BALENTS_2012_SP3S_STAR, passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0
    )
    m_sl = build_qdsl_mask(
        geometry="sc_necked",
        n=12,
        core_diameter_nm=5.4,
        neck_diameter_nm=0.0,
        vacuum_pores=True,
        a_ref_A=a0_hg,
        lattice="zincblende",
    )
    st_sl = BlockSparseZincblendeStencil.from_qd_mask(
        m_sl, params=card_hg, k_frac=(0.0, 0.0, 0.0), passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0
    )

    for label, st, ref_vbm, ref_cbm in [
        ("HgTe_d6.0nm", st_qd, -0.1272683, +0.0484801),
        ("HgTe_CdTe_4.5+0.65nm", st_cs, -0.1789511, +0.0852532),
        ("HgTe_QDSL_5.4nm_Gamma", st_sl, -0.1481287, +0.0963371),
    ]:
        res = find_qd_band_edges_stoichiometric(
            st,
            backend=backend,
            dtype="c64",
            ritz_dtype="c128",
            subspace_dim=14,
            max_outer_iters=7,
            tol=1e-6,
            kramers_tol=1e-5,
            kpm_moments=512,
            kpm_random=4,
            compute_dipoles=True,
            compute_ipr=True,
            seed=1729,
        )
        assert res["converged"] is True, label
        assert res["window_certified"] is True, label
        assert res["interband_verified"] is True, label
        assert res["kramers_eV"] <= 1e-5, label
        assert abs(res["vbm_eV"] - ref_vbm) < 1e-5, label
        assert abs(res["cbm_eV"] - ref_cbm) < 1e-5, label
        assert res["vbm_character"]["anion_p"] > 0.50
        assert res["vbm_character"]["cation_s"] < 0.25
        assert res["cbm_character"]["cation_s"] > 0.25


# ---------------------------------------------------------------------------
# 3. PbTe Passivation Fix, CSR Parity (<1e-14), Scalar a0_A & PbS/PbSe
# ---------------------------------------------------------------------------

@pytest.mark.loop2
def test_pbte_passivation_and_pbs_pbse_self_passivation_and_csr_parity() -> None:
    """PbTe sp3 default (-4,+4) drops surf_wt 56.5% -> <25% with <1e-14 CSR parity; PbS/PbSe stay (0,0)."""
    card_pbte = get_material_card("PbTe")
    card_pbs = get_material_card("PbS")
    card_pbse = get_material_card("PbSe")

    # 3a. Basis-aware passivation helper contract
    assert recommended_rocksalt_passivation(card_pbte.to_gpu_stencil_params()) == (-4.0, +4.0)
    assert recommended_rocksalt_passivation(card_pbte) == (-4.0, +4.0)
    assert recommended_rocksalt_passivation(card_pbs.to_gpu_stencil_params()) == (0.0, 0.0)
    assert recommended_rocksalt_passivation(card_pbse.to_gpu_stencil_params()) == (0.0, 0.0)

    # 3b. Scalar float params.a0_A with a_ref_A=None (Wave S1-S3 fix)
    p_gpu = card_pbte.to_gpu_stencil_params()
    p_scalar = types.SimpleNamespace(**{k: getattr(p_gpu, k) for k in dir(p_gpu) if not k.startswith("_")})
    p_scalar.a0_A = float(card_pbte.a0_A)
    m_small = build_single_qd_mask(shape="sphere", core_diameter_nm=1.5, n=4, a_ref_A=card_pbte.a0_A, lattice="rocksalt")
    st_scalar = MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=(4, 4, 4),
        anion_codes=m_small.anion_codes,
        cation_codes=m_small.cation_codes,
        params=p_scalar,
        a_ref_A=None,
        include_nnn=True,
    )
    assert st_scalar.a_ref_A == pytest.approx(float(card_pbte.a0_A), rel=1e-15)
    assert (st_scalar.passivation_anion_shift_eV, st_scalar.passivation_cation_shift_eV) == (-4.0, +4.0)

    # 3c. PbTe d=3.0 nm (n=8): explicit unpassivated (0,0) vs automatic default (-4,+4)
    m_pbte = build_single_qd_mask(shape="sphere", core_diameter_nm=3.0, n=8, a_ref_A=card_pbte.a0_A, lattice="rocksalt")
    st_pbte_unpass = MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=(8, 8, 8),
        anion_codes=m_pbte.anion_codes,
        cation_codes=m_pbte.cation_codes,
        params=p_gpu,
        a_ref_A=card_pbte.a0_A,
        include_nnn=True,
        passivation_anion_shift_eV=0.0,
        passivation_cation_shift_eV=0.0,
    )
    assert (st_pbte_unpass.passivation_anion_shift_eV, st_pbte_unpass.passivation_cation_shift_eV) == (0.0, 0.0)

    st_pbte_def = MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=(8, 8, 8),
        anion_codes=m_pbte.anion_codes,
        cation_codes=m_pbte.cation_codes,
        params=p_gpu,
        a_ref_A=card_pbte.a0_A,
        include_nnn=True,
    )
    assert (st_pbte_def.passivation_anion_shift_eV, st_pbte_def.passivation_cation_shift_eV) == (-4.0, +4.0)

    # Exact c128 CSR parity (<1e-14) and Hermiticity on PbTe d=3.0 nm with default (-4,+4)
    H_def_csr = _build_independent_rocksalt_csr(st_pbte_def)
    rng = np.random.default_rng(2026)
    x_rand = rng.standard_normal(st_pbte_def.dimension) + 1j * rng.standard_normal(st_pbte_def.dimension)
    y_mf = st_pbte_def.matvec_cpu(x_rand)
    y_csr = H_def_csr @ x_rand
    rel_csr = float(np.linalg.norm(y_mf - y_csr) / np.linalg.norm(y_csr))
    assert rel_csr < 1e-14, f"PbTe default passivation CSR parity err = {rel_csr:.2e}"
    diff_h = H_def_csr - H_def_csr.getH()
    assert (float(np.max(np.abs(diff_h.data))) if diff_h.nnz else 0.0) < 1e-14

    # Exact active-subspace diagonalization on PbTe d=3.0 nm (n=8): (0,0) vs default (-4,+4)
    n_occ_pbte = stoichiometric_electron_count(st_pbte_def)
    act_atoms = np.flatnonzero(st_pbte_def.active_atom_mask_cpu())
    act_dofs = (act_atoms[:, None] * st_pbte_def.local_dim + np.arange(st_pbte_def.local_dim)[None, :]).ravel()

    H_unpass_csr = _build_independent_rocksalt_csr(st_pbte_unpass)
    ev_u, vec_u = sp_linalg.eigh(
        H_unpass_csr[act_dofs][:, act_dofs].toarray(),
        subset_by_index=(n_occ_pbte - 2, n_occ_pbte + 1),
        driver="evr",
    )
    full_u = np.zeros((st_pbte_unpass.dimension, 2), dtype=np.complex128)
    full_u[act_dofs, 0] = vec_u[:, 1]
    full_u[act_dofs, 1] = vec_u[:, 2]
    chars_u = compute_state_orbital_character(full_u, st_pbte_unpass)
    assert chars_u[0]["surface_weight"] > 0.55  # 56.5% surface pollution!
    assert chars_u[1]["surface_weight"] > 0.55
    assert abs((ev_u[2] - ev_u[1]) - 0.72058) < 1e-3

    ev_d, vec_d = sp_linalg.eigh(
        H_def_csr[act_dofs][:, act_dofs].toarray(),
        subset_by_index=(n_occ_pbte - 2, n_occ_pbte + 1),
        driver="evr",
    )
    full_d = np.zeros((st_pbte_def.dimension, 2), dtype=np.complex128)
    full_d[act_dofs, 0] = vec_d[:, 1]
    full_d[act_dofs, 1] = vec_d[:, 2]
    ver_d = verify_interband_edges(np.array([ev_d[1], ev_d[2]]), full_d, st_pbte_def, vbm_idx=0, cbm_idx=1)
    assert ver_d["valid"] is True
    assert abs(ev_d[1] - ev_d[0]) < 1e-10  # clean VBM Kramers doublet
    assert abs(ev_d[3] - ev_d[2]) < 1e-10  # clean CBM Kramers doublet
    assert ver_d["vbm_character"]["surface_weight"] < 0.25  # drops from 56.5% -> 10.6%!
    assert ver_d["cbm_character"]["surface_weight"] < 0.25  # drops from 56.5% -> 14.4%!
    assert abs(ev_d[1] - (-0.455963)) < 1e-5
    assert abs(ev_d[2] - 0.803049) < 1e-5
    assert abs((ev_d[2] - ev_d[1]) - 1.259012) < 1e-5

    # 3d. PbS & PbSe d=3.0 nm (n=8): remain self-passivating (0,0), CSR parity <1e-14,
    #     and exact active-subspace eigsh confirms surf_wt < 36%, Kramers doublets, and exact gaps!
    for mat, card, ref_vbm, ref_cbm in [
        ("PbS", card_pbs, -0.419920, +0.804528),
        ("PbSe", card_pbse, -0.447869, +0.632663),
    ]:
        m_rs = build_single_qd_mask(shape="sphere", core_diameter_nm=3.0, n=8, a_ref_A=card.a0_A, lattice="rocksalt")
        st_rs = MatrixFreeRocksaltStencil.from_2bit_masks(
            repeat=(8, 8, 8),
            anion_codes=m_rs.anion_codes,
            cation_codes=m_rs.cation_codes,
            params=card.to_gpu_stencil_params(),
            a_ref_A=card.a0_A,
            include_nnn=(card.nnn_sk is not None),
        )
        assert (st_rs.passivation_anion_shift_eV, st_rs.passivation_cation_shift_eV) == (0.0, 0.0)

        H_rs = _build_independent_rocksalt_csr(st_rs)
        xr = rng.standard_normal(st_rs.dimension) + 1j * rng.standard_normal(st_rs.dimension)
        err_rs = float(np.linalg.norm(st_rs.matvec_cpu(xr) - H_rs @ xr) / np.linalg.norm(H_rs @ xr))
        assert err_rs < 1e-14, f"{mat} CSR parity err = {err_rs:.2e}"

        act_a = np.flatnonzero(st_rs.active_atom_mask_cpu())
        act_d = (act_a[:, None] * st_rs.local_dim + np.arange(st_rs.local_dim)[None, :]).ravel()
        H_act = H_rs[act_d][:, act_d].tocsc()
        ev_v, vec_v = eigsh(H_act, k=4, sigma=ref_vbm + 0.02, which="LM")
        ev_c, vec_c = eigsh(H_act, k=4, sigma=ref_cbm - 0.02, which="LM")
        ov, oc = np.argsort(ev_v), np.argsort(ev_c)
        ev_v, vec_v = ev_v[ov], vec_v[:, ov]
        ev_c, vec_c = ev_c[oc], vec_c[:, oc]
        vbm_val, cbm_val = float(ev_v[-1]), float(ev_c[0])
        assert abs(ev_v[-1] - ev_v[-2]) < 1e-10  # VBM Kramers doublet
        assert abs(ev_c[1] - ev_c[0]) < 1e-10    # CBM Kramers doublet
        assert abs(vbm_val - ref_vbm) < 1e-5, f"{mat}: VBM={vbm_val:.6f} vs {ref_vbm:.6f}"
        assert abs(cbm_val - ref_cbm) < 1e-5, f"{mat}: CBM={cbm_val:.6f} vs {ref_cbm:.6f}"
        full_rs = np.zeros((st_rs.dimension, 2), dtype=np.complex128)
        full_rs[act_d, 0] = vec_v[:, -1]
        full_rs[act_d, 1] = vec_c[:, 0]
        # Verify stencil matvec residual < 1e-13 directly on full matrix-free operator
        assert float(np.linalg.norm(st_rs.matvec_cpu(full_rs[:, 0]) - vbm_val * full_rs[:, 0])) < 1e-12
        assert float(np.linalg.norm(st_rs.matvec_cpu(full_rs[:, 1]) - cbm_val * full_rs[:, 1])) < 1e-12
        ver_rs = verify_interband_edges(
            np.array([vbm_val, cbm_val]),
            full_rs,
            st_rs,
            vbm_idx=0,
            cbm_idx=1,
        )
        assert ver_rs["valid"] is True
        assert ver_rs["vbm_character"]["surface_weight"] < 0.36
        assert ver_rs["cbm_character"]["surface_weight"] < 0.36


# ---------------------------------------------------------------------------
# 4. TRIM Even-State-Count & Kramers Guard, Overflow Recovery & c128 Polish
# ---------------------------------------------------------------------------

@pytest.mark.loop1
def test_trim_kramers_even_count_guard_and_overflow_recovery() -> None:
    """Verify TRIM detection, boundary-sliced doublet dropping, broken-TR rejection, and overflow recovery."""
    # 4a. TRIM wavevector classifier
    for kf in (None, (0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.5, 0.5), (-0.5, 1.0, 0.5)):
        assert is_trim_k_point(kf) is True
    for kf in ((0.25, 0.0, 0.0), (0.1, 0.2, 0.3), (0.5, 0.125, 0.0)):
        assert is_trim_k_point(kf) is False

    # 4b. TRIM Kramers-degenerate Hermitian matrix with boundary cuts slicing doublets at e_lo and e_hi
    rng = np.random.default_rng(77)
    n_dim = 40
    base_e = np.linspace(-3.0, 3.0, n_dim // 2)
    e_diag = np.empty(n_dim, dtype=np.float64)
    e_diag[0::2] = base_e - 2e-9
    e_diag[1::2] = base_e + 2e-9
    A = rng.standard_normal((n_dim, n_dim)) + 1j * rng.standard_normal((n_dim, n_dim))
    Q_u, _ = np.linalg.qr(A)
    H_kram = Q_u @ np.diag(e_diag) @ Q_u.conj().T
    H_kram = 0.5 * (H_kram + H_kram.conj().T)

    st_trim = _DenseMockStencil(H_kram, k_frac=(0.5, 0.0, 0.0), spin=2)
    r_cut = solve_chebfd(
        st_trim,
        (float(base_e[8]), float(base_e[12])),
        subspace_dim=14,
        poly_degree=180,
        max_outer_iters=6,
        tol=1e-7,
        kramers_tol=1e-5,
        enforce_trim_kramers=True,
        backend="cpu",
        filter_dtype="c64",
        ritz_dtype="c128",
        seed=1729,
    )
    assert isinstance(r_cut, ChebFDResult)
    assert r_cut.is_trim_k_point is True
    assert r_cut.dropped_boundary_states == 2
    assert r_cut.n_states == 6
    assert r_cut.n_states % 2 == 0
    assert r_cut.kramers_max_splitting_eV <= 1e-5
    assert r_cut.converged is True
    assert r_cut.window_certified is True

    # 4c. Broken time-reversal (Zeeman-split non-Kramers spectrum) at TRIM MUST NOT certify
    e_zeeman = np.empty(n_dim, dtype=np.float64)
    e_zeeman[0::2] = base_e - 0.025
    e_zeeman[1::2] = base_e + 0.025
    H_zeeman = Q_u @ np.diag(e_zeeman) @ Q_u.conj().T
    H_zeeman = 0.5 * (H_zeeman + H_zeeman.conj().T)

    st_zeeman_trim = _DenseMockStencil(H_zeeman, k_frac=(0.0, 0.0, 0.0), spin=2)
    r_bad = solve_chebfd(
        st_zeeman_trim,
        (-0.5, 0.5),
        subspace_dim=12,
        poly_degree=180,
        max_outer_iters=4,
        tol=1e-6,
        kramers_tol=1e-5,
        enforce_trim_kramers=True,
        backend="cpu",
        filter_dtype="c64",
        ritz_dtype="c128",
        seed=1729,
    )
    assert r_bad.is_trim_k_point is True
    assert r_bad.kramers_max_splitting_eV > 0.01
    assert r_bad.converged is False
    assert r_bad.window_certified is False

    # Same broken-TR Hamiltonian at non-TRIM k-point (0.25, 0, 0) certifies cleanly
    st_zeeman_nontrim = _DenseMockStencil(H_zeeman, k_frac=(0.25, 0.0, 0.0), spin=2)
    r_nontrim = solve_chebfd(
        st_zeeman_nontrim,
        (-0.5, 0.5),
        subspace_dim=12,
        poly_degree=180,
        max_outer_iters=5,
        tol=1e-6,
        kramers_tol=1e-5,
        enforce_trim_kramers=True,
        backend="cpu",
        filter_dtype="c64",
        ritz_dtype="c128",
        seed=1729,
    )
    assert r_nontrim.is_trim_k_point is False
    assert r_nontrim.converged is True
    assert r_nontrim.window_certified is True

    # 4d. Under-bracketed spectral bounds trigger overflow recovery & still converge cleanly
    with np.errstate(over="ignore", invalid="ignore"):
        r_rec = solve_chebfd(
            st_trim,
            (-0.5, 0.5),
            subspace_dim=12,
            poly_degree=200,
            max_outer_iters=6,
            tol=1e-6,
            bounds=(-1.5, 1.5),
            backend="cpu",
            filter_dtype="c64",
            ritz_dtype="c128",
            seed=1729,
        )
    assert np.all(np.isfinite(r_rec.energies))
    assert r_rec.converged is True
    assert r_rec.window_certified is True
    assert r_rec.n_states % 2 == 0
    assert r_rec.kramers_max_splitting_eV <= 1e-5

    # 4e. Real zincblende 200_cage at TRIM X=(0.5,0,0) with Lanczos damping + c128 polish
    st_zb_x = MatrixFreeZincblendeStencil.from_morphology(
        "200_cage", n=2, xbar=0.25, k_frac=(0.5, 0.0, 0.0), params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    r_zb_x = solve_chebfd(
        st_zb_x,
        (-0.85, -0.55),
        subspace_dim=14,
        damping="lanczos",
        max_outer_iters=6,
        tol=1e-6,
        kramers_tol=1e-5,
        backend="cpu",
        filter_dtype="c64",
        ritz_dtype="c128",
        seed=1729,
    )
    assert r_zb_x.is_trim_k_point is True
    assert r_zb_x.converged is True
    assert r_zb_x.window_certified is True
    assert r_zb_x.n_states > 0 and r_zb_x.n_states % 2 == 0
    assert r_zb_x.kramers_max_splitting_eV < 1e-9
    assert r_zb_x.max_residual_eV <= 1e-6


# ---------------------------------------------------------------------------
# 5. Brus (1984) Exciton Binding & Dielectric Polarization Exact Analytic Tests
# ---------------------------------------------------------------------------

@pytest.mark.loop1
def test_brus_exciton_correction_exact_analytic_and_materials() -> None:
    """Verify exact direct Coulomb, Brus (1984) polarization limit, and MATERIAL_EPS_INF entries."""
    required_materials = ("HgTe", "CdTe", "CdSe", "InAs", "PbS", "PbSe", "PbTe", "CsPbBr3", "CsPbI3", "CsPbCl3")
    for mat in required_materials:
        assert mat in MATERIAL_EPS_INF
        assert math.isfinite(MATERIAL_EPS_INF[mat]) and MATERIAL_EPS_INF[mat] > 1.0

    # Exact direct Coulomb formula: 1.786 * (e^2 / (4 pi eps0)) / (eps_inf * R)
    e2_4pieps0_eV_nm = 1.439964547842567
    for d_nm, eps_inf in [(3.0, 14.0), (4.0, 6.2), (6.0, 33.0), (5.0, 17.2)]:
        R_nm = 0.5 * d_nm
        expected_coul = BRUS_COULOMB_PREFACTOR * e2_4pieps0_eV_nm / (eps_inf * R_nm)
        res = compute_brus_exciton_correction(d_nm, eps_inf, include_dielectric_polarization=False)
        assert abs(res["coulomb_binding_eV"] - expected_coul) / expected_coul < 1e-12
        assert res["coulomb_eV"] == res["coulomb_binding_eV"]
        assert res["polarization_self_energy_eV"] == 0.0
        assert res["net_shift_eV"] == pytest.approx(-expected_coul, rel=1e-12)
        assert res["radius_nm"] == pytest.approx(R_nm, rel=1e-15)

    # Dielectric polarization vanishes identically when eps_inf == eps_env
    res_matched = compute_brus_exciton_correction(
        4.0, 5.0, eps_env=5.0, include_dielectric_polarization=True
    )
    assert abs(res_matched["polarization_self_energy_eV"]) < 1e-14
    assert res_matched["net_shift_eV"] == pytest.approx(-res_matched["coulomb_binding_eV"], rel=1e-12)

    # Positive blueshift when eps_inf > eps_env, matching Brus (1984) Eq. (7) asymptotic limit
    res_high = compute_brus_exciton_correction(
        4.0, 1e6, eps_env=2.0, include_dielectric_polarization=True
    )
    asymp_coeff = res_high["polarization_self_energy_eV"] * (1e6 * 2.0) / e2_4pieps0_eV_nm
    assert abs(asymp_coeff - 0.933369) < 5e-4
    assert res_high["polarization_self_energy_eV"] > 0.0
    assert res_high["net_shift_eV"] == pytest.approx(
        res_high["polarization_self_energy_eV"] - res_high["coulomb_binding_eV"], rel=1e-12
    )

    res_cdse = compute_brus_exciton_correction(
        3.0, MATERIAL_EPS_INF["CdSe"], eps_env=2.0, include_dielectric_polarization=True
    )
    assert res_cdse["polarization_self_energy_eV"] > 0.0
    assert res_cdse["coulomb_binding_eV"] > 0.25

    with pytest.raises(ValueError):
        compute_brus_exciton_correction(0.0, 10.0)
    with pytest.raises(ValueError):
        compute_brus_exciton_correction(3.0, -1.0)
    with pytest.raises(ValueError):
        compute_brus_exciton_correction(3.0, 10.0, eps_env=0.0)
