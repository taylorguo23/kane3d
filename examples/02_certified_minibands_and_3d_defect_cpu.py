#!/usr/bin/env python3
"""Example 02 (CPU-first): Connectivity-Certified Path P1 Minibands & Path P3 3D Defect Cell.

Part A — Path P1 (Sparse Contact-Block Slicing & Sylvester LDL^H Certification):
  Evaluates a 4x4x4 rock-salt ``PbSe`` square superlattice via ``run_energy_diagram_mvp``,
  contrasting:
  - ``isolated_cluster`` (configured via ``neck_mode="ligand_gap"``, ``neck_diameter_nm=0.0``):
    periodic winding rank ``[0]``, zero cell-crossing bonds, flat discrete levels
    (valence & conduction bandwidths ``< 1e-9 meV``), and certified Sylvester counts.
  - ``epitaxial_contact`` (``neck_mode="epitaxial_contact"``, ``neck_diameter_nm=1.0``):
    periodic winding rank ``[2]``, ``197`` active atoms (``3,940`` spin-orbitals),
    dispersive valence (``113.35 meV``) and conduction (``96.02 meV``) minibands,
    and ``count_match == True`` across every sampled wavevector window certificate.

Part B — Path P3 (3D (2,2,2) Periodic Defect Superlattice & 6-Pivot Bordered Schur):
  Builds and solves the 3D ``grid_shape=(2, 2, 2)`` periodic CQD superlattice with a
  resonant mid-window neck-throat defect trap:
  - Certifies ``24`` distinct periodic image edges with ``periodic_winding_rank == 3``
    versus ``open_cube_winding_rank == 0`` on the ``12``-edge open-boundary cube control.
  - Quantifies the resonant mid-window neck-trap spectral shift against the clean torus.
  - Promotes the resonant neck-throat trap subspace and verifies 6-pivot bordered
    Wannier-Schur downfolding to machine-precision accuracy against full diagonalization.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
from scipy import linalg, sparse as sp

EXAMPLES_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLES_DIR.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import kane3d
from kane3d.hamiltonians.atomistic_sk import HALASZ_BALENTS_2012_SP3S_STAR
from kane3d.multiscale import (
    ResolventNSAOperator,
    SpinorCQDConfig,
    SpinorCQDSuperlattice,
    WannierPatchSuperlattice,
    build_spinor_cqd_chain_or_grid,
    extract_reference_spinor_wannier_patch,
    multi_pivot_bordered_schur,
    orthonormalize_overlapping_patches,
    verify_multipivot_against_reference,
    wigner_d_half,
)
from kane3d.solvers.energy_diagram_mvp import run_energy_diagram_mvp

DEFAULT_OUT_JSON = (
    EXAMPLES_DIR / "reference_outputs" / "ex02_certified_minibands_and_3d_defect.json"
)


def _rel_display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return path.name


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _pbse_4x4x4_config(*, neck_mode: str, neck_diameter_nm: float) -> Dict[str, Any]:
    return {
        "units": {"length": "nm", "energy": "eV"},
        "material": {"name": "PbSe", "include_nnn": False},
        "geometry": {
            "kind": "square_2d",
            "n": 4,
            "n_dots_xy": [1, 1],
            "core_diameter_nm": 1.9,
            "neck_diameter_nm": float(neck_diameter_nm),
            "neck_mode": str(neck_mode),
            "dot_shape": "truncated_cube",
            "truncation_q": 0.45,
            "facet_orientation": "[001]",
            "lattice": "rocksalt",
            "a_ref_A": 6.12,
            "padding_nm": 0.6,
            "vacuum_z_nm": 0.8,
        },
        "energy_reference": {"convention": "isolated_dot_midgap"},
        "solver": {
            "window_eV": [-0.60, 0.92],
            "sigma_eV": 0.16,
            "allow_shift_nudge": True,
        },
        "k_path": {
            "set": [
                {"label": "Gamma", "k_frac": [0.0, 0.0, 0.0]},
                {"label": "X", "k_frac": [0.5, 0.0, 0.0]},
                {"label": "M", "k_frac": [0.5, 0.5, 0.0]},
                {"label": "Gamma", "k_frac": [0.0, 0.0, 0.0]},
            ]
        },
        "refinement_grid_xy": {
            "set": [
                {"label": "Y_quarter", "k_frac": [0.0, 0.25]},
                {"label": "Y_edge", "k_frac": [0.0, 0.5]},
            ]
        },
        "uncertainty": {"model_uncertainty_eV": 0.0},
    }


def _solve_single_p1_case(args_tuple: Tuple[str, float]) -> Any:
    neck_mode, neck_d = args_tuple
    return run_energy_diagram_mvp(
        _pbse_4x4x4_config(neck_mode=neck_mode, neck_diameter_nm=neck_d)
    )


def _run_part_a_path_p1() -> Dict[str, Any]:
    t0 = time.perf_counter()
    tasks = [("ligand_gap", 0.0), ("epitaxial_contact", 1.0)]
    try:
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
            res_iso, res_epi = list(pool.map(_solve_single_p1_case, tasks))
    except Exception:
        res_iso, res_epi = [_solve_single_p1_case(t) for t in tasks]
    wall_s = time.perf_counter() - t0

    iso_cert = res_iso.periodic_graph_certificate
    epi_cert = res_epi.periodic_graph_certificate
    iso_win = res_iso.periodic_window_certificates
    epi_win = res_epi.periodic_window_certificates

    iso_vb_bw_meV = 1000.0 * float(res_iso.valence_bandwidth_eV or 0.0)
    iso_cb_bw_meV = 1000.0 * float(res_iso.conduction_bandwidth_eV or 0.0)
    epi_vb_bw_meV = 1000.0 * float(res_epi.valence_bandwidth_eV or 0.0)
    epi_cb_bw_meV = 1000.0 * float(res_epi.conduction_bandwidth_eV or 0.0)

    iso_counts_ok = all(bool(c["count_match"]) for c in iso_win) and bool(
        res_iso.isolated_window_certificate.count_match
    )
    epi_counts_ok = all(bool(c["count_match"]) for c in epi_win) and bool(
        res_epi.isolated_window_certificate.count_match
    )

    if list(iso_cert["periodic_winding_ranks"]) != [0]:
        raise AssertionError(
            f"Expected isolated_cluster winding rank [0], got {iso_cert['periodic_winding_ranks']}."
        )
    if max(iso_vb_bw_meV, iso_cb_bw_meV) >= 1.0e-9:
        raise AssertionError(
            f"Expected flat isolated_cluster levels (< 1e-9 meV), got VB={iso_vb_bw_meV:.3e} meV, CB={iso_cb_bw_meV:.3e} meV."
        )
    if list(epi_cert["periodic_winding_ranks"]) != [2]:
        raise AssertionError(
            f"Expected epitaxial_contact winding rank [2], got {epi_cert['periodic_winding_ranks']}."
        )
    if not (epi_vb_bw_meV > 50.0 and epi_cb_bw_meV > 50.0):
        raise AssertionError(
            f"Expected dispersive PbSe minibands (>50 meV), got VB={epi_vb_bw_meV:.2f} meV, CB={epi_cb_bw_meV:.2f} meV."
        )
    if not (iso_counts_ok and epi_counts_ok):
        raise AssertionError("Sylvester LDL^H window certificate count_match failed.")

    iso_max_res = max(float(c["max_residual_eV"]) for c in iso_win)
    epi_max_res = max(float(c["max_residual_eV"]) for c in epi_win)

    return {
        "material": "PbSe",
        "lattice": "rocksalt",
        "repeat_cell": [4, 4, 4],
        "core_diameter_nm": 1.9,
        "isolated_cluster": {
            "api_neck_mode": "ligand_gap",
            "neck_diameter_nm": 0.0,
            "active_atoms": int(iso_cert["active_atoms"]),
            "active_spin_orbitals": int(iso_cert["active_spin_orbitals"]),
            "periodic_winding_ranks": list(iso_cert["periodic_winding_ranks"]),
            "crossing_bond_count": int(iso_cert["crossing_bond_count"]),
            "direct_gap_eV": round(float(res_iso.direct_gap_eV or 0.0), 8),
            "valence_bandwidth_meV": iso_vb_bw_meV,
            "conduction_bandwidth_meV": iso_cb_bw_meV,
            "flat_band_lt_1e9_meV": bool(max(iso_vb_bw_meV, iso_cb_bw_meV) < 1.0e-9),
            "window_certificate_count": len(iso_win),
            "all_sylvester_counts_match": bool(iso_counts_ok),
            "max_residual_eV": iso_max_res,
        },
        "epitaxial_contact": {
            "api_neck_mode": "epitaxial_contact",
            "neck_diameter_nm": 1.0,
            "active_atoms": int(epi_cert["active_atoms"]),
            "active_spin_orbitals": int(epi_cert["active_spin_orbitals"]),
            "periodic_winding_ranks": list(epi_cert["periodic_winding_ranks"]),
            "crossing_bond_count": int(epi_cert["crossing_bond_count"]),
            "contact_spin_orbitals_B": len(epi_cert["contact_orbital_indices_B"]),
            "interior_spin_orbitals_I": len(epi_cert["interior_orbital_indices_I"]),
            "direct_gap_eV": round(float(res_epi.direct_gap_eV or 0.0), 8),
            "indirect_gap_eV": round(float(res_epi.indirect_gap_eV or 0.0), 8),
            "valence_bandwidth_meV": round(epi_vb_bw_meV, 6),
            "conduction_bandwidth_meV": round(epi_cb_bw_meV, 6),
            "gap_status": str(res_epi.gap_status),
            "window_certificate_count": len(epi_win),
            "all_sylvester_counts_match": bool(epi_counts_ok),
            "max_residual_eV": epi_max_res,
        },
        "wall_s": round(wall_s, 4),
    }


def _spinor_config_from_card(card: Any, *, n_core_sites: int = 12) -> SpinorCQDConfig:
    d = card.to_dict() if hasattr(card, "to_dict") else dict(card)
    anion = str(d["anion"])
    cat0 = str(list(d["cations"])[0])
    a0_A = float(d["a0_A"][cat0])
    e_s_cat = float(d["onsite"][cat0]["s"])
    e_p_an = float(d["onsite"][anion]["px"])
    soc_tot = float(d["soc"][anion]["p"]) + float(d["soc"][cat0]["p"])
    v_ss = abs(float(d["sk"][cat0]["s_s_sigma"]))
    v_sp = 0.5 * (
        abs(float(d["sk"][cat0]["s_p_sigma"])) + abs(float(d["sk"][cat0]["p_s_sigma"]))
    )
    v_pp = abs(float(d["sk"][cat0]["p_p_sigma"]))

    raw_gap = e_s_cat - e_p_an
    m_ref = float(np.clip(0.62 - 0.09 * (raw_gap + 1.52) - 0.06 * (soc_tot - 1.238), 0.45, 0.85))
    m_neck = float(np.clip(1.15 + 0.10 * (1.238 - soc_tot), 0.95, 1.45))
    t_s = float(np.clip(0.48 * (v_ss / 0.817) ** 0.35, 0.36, 0.64))
    t_p = float(np.clip(0.38 * (v_pp / 2.18) ** 0.35, 0.30, 0.52))
    t_sp = float(np.clip(0.34 * (v_sp / 1.224) ** 0.30, 0.25, 0.46))
    lam_r = float(np.clip(0.025 * (soc_tot / 1.238), 0.008, 0.045))
    mid_e0 = float(-0.085 + 0.028 * (raw_gap + 1.52) - 0.015 * (1.238 - soc_tot))

    return SpinorCQDConfig(
        n_core_sites=int(n_core_sites),
        site_spacing_A=float(0.7738 * a0_A),
        M_ref_eV=m_ref,
        t_s_eV=t_s,
        t_p_eV=t_p,
        t_sp_eV=t_sp,
        lambda_rashba_eV=lam_r,
        M_neck_eV=m_neck,
        midgap_E0_eV=mid_e0,
    )


def _cycle_space_periodic_winding_rank(
    h_csr: sp.csr_matrix,
    sl: SpinorCQDSuperlattice,
) -> int:
    """Compute exact topological cycle-space periodic winding rank ``rank([B, S]) - rank(B)``."""
    n_dots = int(np.prod(sl.grid_shape))
    ndim = len(sl.grid_shape)
    shifts = sl.edge_cell_shifts
    if shifts is None or shifts.shape != (int(sl.edge_src.size), ndim):
        return 0
    b_rows: List[np.ndarray] = []
    s_rows: List[np.ndarray] = []
    for e_i, (u_i, v_i) in enumerate(zip(sl.edge_src.tolist(), sl.edge_dst.tolist())):
        ndofs = sl.neck_dofs[e_i]
        udofs = sl.dot_core_dofs[int(u_i)]
        vdofs = sl.dot_core_dofs[int(v_i)]
        c_un = float(np.linalg.norm(h_csr[udofs, :][:, ndofs].toarray(), ord="fro"))
        c_nv = float(np.linalg.norm(h_csr[ndofs, :][:, vdofs].toarray(), ord="fro"))
        if c_un > 1.0e-12 and c_nv > 1.0e-12:
            row_b = np.zeros(n_dots, dtype=np.float64)
            row_b[int(u_i)] -= 1.0
            row_b[int(v_i)] += 1.0
            b_rows.append(row_b)
            s_rows.append(np.asarray(shifts[e_i], dtype=np.float64))
    if not b_rows:
        return 0
    b_mat = np.vstack(b_rows)
    s_mat = np.vstack(s_rows)
    return int(np.linalg.matrix_rank(np.hstack([b_mat, s_mat])) - np.linalg.matrix_rank(b_mat))


def _build_3d_defect_superlattice(
    dot_features: np.ndarray,
    neck_features: np.ndarray,
    *,
    grid_shape: Tuple[int, int, int],
    periodic: bool,
    retain_periodic_images: bool,
    phi_ref: np.ndarray,
    cfg: SpinorCQDConfig,
    n_modes: int = 4,
    resonant_trap_neck_idx: Optional[int] = None,
    resonant_trap_energy_eV: float = -0.085,
) -> Tuple[sp.csr_matrix, List[np.ndarray], List[np.ndarray], SpinorCQDSuperlattice]:
    sl = build_spinor_cqd_chain_or_grid(
        dot_features,
        neck_features,
        grid_shape=grid_shape,
        periodic=periodic,
        config=cfg,
        retain_periodic_images=retain_periodic_images,
    )
    h_full = sl.H_full.copy().tolil()
    n_qd = int(dot_features.shape[0])
    dim = int(h_full.shape[0])
    nc = int(cfg.n_core_sites)
    i2 = np.eye(2, dtype=np.complex128)

    phi_left_tail = phi_ref[0:8, :]
    phi_core_ref = phi_ref[8 : 8 + 4 * nc, :]
    phi_right_tail = phi_ref[8 + 4 * nc : 8 + 4 * nc + 8, :]

    inc_edges: List[List[Tuple[int, bool]]] = [[] for _ in range(n_qd)]
    for e_i in range(int(sl.edge_src.size)):
        u_q = int(sl.edge_src[e_i])
        v_q = int(sl.edge_dst[e_i])
        inc_edges[u_q].append((e_i, True))
        inc_edges[v_q].append((e_i, False))

    patch_modes: List[np.ndarray] = []
    patch_dofs: List[np.ndarray] = []
    for q in range(n_qd):
        ov = sl.dot_overlap_dofs[q]
        dof_pos = {int(g): idx for idx, g in enumerate(ov.tolist())}
        phi_q = np.zeros((ov.size, n_modes), dtype=np.complex128)
        core_pos = [dof_pos[int(g)] for g in sl.dot_core_dofs[q].tolist()]
        phi_q[core_pos, :] = phi_core_ref
        deg_q = max(1, len(inc_edges[q]))
        tail_scale = 1.0 / np.sqrt(max(1.0, 0.5 * float(deg_q)))
        for e_i, is_outgoing in inc_edges[q]:
            ndofs = sl.neck_dofs[e_i]
            npos = [dof_pos[int(g)] for g in ndofs.tolist()]
            u_rot = np.kron(i2, wigner_d_half(neck_features[e_i, 1:4], n_pairs=1))
            if is_outgoing:
                tail = phi_right_tail.copy()
                tail[4:8, :] = u_rot.conj().T @ tail[4:8, :]
            else:
                tail = phi_left_tail.copy()
                tail[0:4, :] = u_rot @ tail[0:4, :]
            phi_q[npos, :] += tail_scale * tail
        patch_modes.append(phi_q)
        patch_dofs.append(ov)

    p_global = orthonormalize_overlapping_patches(patch_modes, patch_dofs, dim)
    assert isinstance(p_global, np.ndarray)
    patch_projectors = [p_global[:, q * n_modes : (q + 1) * n_modes] for q in range(n_qd)]

    candidate_sinks: List[np.ndarray] = []
    for e_idx, neck_dofs in enumerate(sl.neck_dofs):
        if neck_dofs.size >= 2:
            if resonant_trap_neck_idx is not None and e_idx == int(resonant_trap_neck_idx):
                d0, d1 = int(neck_dofs[0]), int(neck_dofs[1])
                h_full[d0, d0] = float(resonant_trap_energy_eV)
                h_full[d1, d1] = float(resonant_trap_energy_eV)
            m_s = int(neck_dofs.size) - (int(neck_dofs.size) % 2)
            q_sink = np.zeros((dim, m_s), dtype=np.complex128)
            for c_i in range(m_s):
                q_sink[int(neck_dofs[c_i]), c_i] = 1.0
            candidate_sinks.append(q_sink)

    return h_full.tocsr(), patch_projectors, candidate_sinks, sl


def _run_part_b_path_p3() -> Dict[str, Any]:
    t0 = time.perf_counter()
    grid_shape: Tuple[int, int, int] = (2, 2, 2)
    n_dots = int(np.prod(grid_shape))
    n_modes = 4
    cfg = _spinor_config_from_card(HALASZ_BALENTS_2012_SP3S_STAR, n_core_sites=12)
    phi_ref, ref_sl, _ = extract_reference_spinor_wannier_patch(n_modes=n_modes, config=cfg)

    ref_ev = np.sort(linalg.eigvalsh(ref_sl.H_full.toarray()))
    mid = ref_ev.size // 2
    window_eV = (
        0.5 * float(ref_ev[mid - n_modes - 1] + ref_ev[mid - n_modes]),
        0.5 * float(ref_ev[mid + n_modes - 1] + ref_ev[mid + n_modes]),
    )

    e_src_per, _, _, _ = WannierPatchSuperlattice.build_grid_edges(
        grid_shape,
        periodic=True,
        retain_periodic_images=True,
        return_cell_shifts=True,
    )
    n_periodic_edges = int(e_src_per.size)
    trap_neck_idx = int(n_periodic_edges // 2)
    trap_energy_eV = 0.5 * (window_eV[0] + window_eV[1])

    dots_3d = np.zeros((n_dots, 3), dtype=np.float64)
    necks_3d = np.zeros((n_periodic_edges, 4), dtype=np.float64)
    necks_3d[trap_neck_idx, 0] = 0.55
    necks_3d[trap_neck_idx, 1:4] = np.array([0.48, -0.42, 0.52], dtype=np.float64)
    dots_3d[trap_neck_idx % n_dots, 0] = 0.06

    h_clean, _, _, sl_clean = _build_3d_defect_superlattice(
        dots_3d,
        necks_3d,
        grid_shape=grid_shape,
        periodic=True,
        retain_periodic_images=True,
        phi_ref=phi_ref,
        cfg=cfg,
        n_modes=n_modes,
        resonant_trap_neck_idx=None,
    )
    h_trap, patches_trap, sinks_trap, sl_trap = _build_3d_defect_superlattice(
        dots_3d,
        necks_3d,
        grid_shape=grid_shape,
        periodic=True,
        retain_periodic_images=True,
        phi_ref=phi_ref,
        cfg=cfg,
        n_modes=n_modes,
        resonant_trap_neck_idx=trap_neck_idx,
        resonant_trap_energy_eV=trap_energy_eV,
    )

    e_open_src, _, _ = WannierPatchSuperlattice.build_grid_edges(grid_shape, periodic=False)
    h_open, _, _, sl_open = _build_3d_defect_superlattice(
        dots_3d,
        np.zeros((int(e_open_src.size), 4), dtype=np.float64),
        grid_shape=grid_shape,
        periodic=False,
        retain_periodic_images=False,
        phi_ref=phi_ref,
        cfg=cfg,
        n_modes=n_modes,
        resonant_trap_neck_idx=None,
    )

    periodic_winding_rank = _cycle_space_periodic_winding_rank(h_trap, sl_trap)
    open_cube_winding_rank = _cycle_space_periodic_winding_rank(h_open, sl_open)

    if n_periodic_edges != 24:
        raise AssertionError(f"Expected 24 periodic image edges on (2,2,2), got {n_periodic_edges}.")
    if periodic_winding_rank != 3 or open_cube_winding_rank != 0:
        raise AssertionError(
            f"Expected periodic_winding_rank=3 and open_cube_winding_rank=0, "
            f"got ({periodic_winding_rank}, {open_cube_winding_rank})."
        )

    ev_clean = np.sort(linalg.eigvalsh(h_clean.toarray()))
    ev_trap = np.sort(linalg.eigvalsh(h_trap.toarray()))
    trap_spectral_shift_eV = float(np.max(np.abs(ev_trap - ev_clean)))
    if trap_spectral_shift_eV <= 0.05:
        raise AssertionError(
            f"Expected resonant mid-window neck-trap spectral shift > 50 meV, got {1000.0 * trap_spectral_shift_eV:.2f} meV."
        )

    # Three-branch Resolvent-NSA sink promotion + 6-pivot bordered Wannier-Schur downfolding
    pivots_6 = tuple(
        float(x)
        for x in np.linspace(
            window_eV[0] + 0.08 * (window_eV[1] - window_eV[0]),
            window_eV[1] - 0.08 * (window_eV[1] - window_eV[0]),
            6,
        )
    )
    nsa_op = ResolventNSAOperator(
        ef_eV=trap_energy_eV,
        top_k_sinks=1,
        resolvent_eta_eV=0.020,
        use_multi_pivot_branch3=True,
        pivots_eV=pivots_6,
        krylov_order=3,
        target_residual_eV=1.0e-8,
        dense_threshold=128,
    )
    nsa_res = nsa_op.build_effective_operator(
        h_trap,
        patches_trap,
        candidate_sink_projectors=sinks_trap,
        energy_window_eV=window_eV,
    )

    # Also run direct 6-pivot multi_pivot_bordered_schur on the active + promoted trap basis
    p_augmented, _ = linalg.qr(
        np.hstack([*patches_trap, sinks_trap[trap_neck_idx]]),
        mode="economic",
        check_finite=False,
    )
    mp_res = multi_pivot_bordered_schur(
        h_trap,
        p_augmented,
        pivots_eV=pivots_6,
        energy_window_eV=window_eV,
        krylov_order=3,
        max_krylov_order=6,
        target_residual_eV=1.0e-8,
        trs_tol=1.0e-12,
        check_trs=True,
        dense_threshold=128,
    )
    mp_ver = verify_multipivot_against_reference(
        mp_res,
        ev_trap,
        energy_window_eV=window_eV,
        ordered_error_tol_eV=1.0e-4,
        residual_tol_eV=1.0e-8,
    )

    if len(mp_res.pivots_eV) != 6:
        raise AssertionError(f"Expected 6 Schur pivots, got {len(mp_res.pivots_eV)}.")
    if not bool(mp_ver["count_match"]):
        raise AssertionError(f"6-pivot bordered Schur count_match failed: {mp_ver}")
    if float(mp_ver["ordered_error_meV"]) >= 1.0e-3:
        raise AssertionError(
            f"6-pivot bordered Schur ordered error {mp_ver['ordered_error_meV']:.3e} meV >= 1e-3 meV."
        )
    if trap_neck_idx not in list(nsa_res.promoted_sink_indices):
        raise AssertionError(
            f"Resolvent-NSA did not promote resonant trap neck {trap_neck_idx}: got {nsa_res.promoted_sink_indices}."
        )

    wall_s = time.perf_counter() - t0
    return {
        "grid_shape": list(sl_clean.grid_shape),
        "n_dots": int(n_dots),
        "periodic_image_edges": int(sl_trap.edge_src.size),
        "open_cube_edges": int(sl_open.edge_src.size),
        "full_hilbert_dimension": int(h_trap.shape[0]),
        "periodic_winding_rank": int(periodic_winding_rank),
        "open_cube_winding_rank": int(open_cube_winding_rank),
        "energy_window_eV": [round(window_eV[0], 6), round(window_eV[1], 6)],
        "resonant_trap_neck_idx": int(trap_neck_idx),
        "resonant_trap_energy_eV": round(float(trap_energy_eV), 6),
        "trap_spectral_shift_meV": round(1000.0 * trap_spectral_shift_eV, 4),
        "resolvent_nsa_promoted_sink_indices": [int(i) for i in nsa_res.promoted_sink_indices],
        "six_pivot_bordered_schur": {
            "n_pivots": len(mp_res.pivots_eV),
            "pivots_eV": [round(float(p), 6) for p in mp_res.pivots_eV],
            "krylov_order_used": int(mp_res.krylov_order_used),
            "active_plus_trap_modes": int(p_augmented.shape[1]),
            "bordered_subspace_dim": int(mp_res.W_bordered.shape[1]),
            "window_state_count": int(mp_ver["n_recovered"]),
            "count_match": bool(mp_ver["count_match"]),
            "max_ordered_error_meV": float(mp_ver["ordered_error_meV"]),
            "max_full_residual_eV": float(mp_res.max_full_residual_eV),
            "orthogonality_defect": float(mp_res.orthogonality_defect),
            "hermiticity_err_eV": float(mp_res.final_hermiticity_err),
            "trs_err_eV": float(mp_res.final_trs_err),
            "pole_intrusion_detected": bool(mp_res.remainder_diagnostic.pole_intrusion_detected),
        },
        "wall_s": round(wall_s, 4),
    }


def run_certified_minibands_and_3d_defect_example(
    *,
    out_json: Optional[Path] = DEFAULT_OUT_JSON,
) -> Dict[str, Any]:
    """Execute Example 02 (Path P1 + Path P3) on CPU and write deterministic JSON summary."""
    t_total0 = time.perf_counter()
    part_a = _run_part_a_path_p1()
    part_b = _run_part_b_path_p3()
    total_wall_s = time.perf_counter() - t_total0

    payload: Dict[str, Any] = {
        "example_id": "02_certified_minibands_and_3d_defect_cpu",
        "kane3d_version": kane3d.__version__,
        "execution_device": "cpu",
        "part_a_path_p1_pbse_4x4x4_minibands": part_a,
        "part_b_path_p3_3d_2x2x2_defect_superlattice": part_b,
        "total_wall_s": round(total_wall_s, 4),
    }

    iso = part_a["isolated_cluster"]
    epi = part_a["epitaxial_contact"]
    sch = part_b["six_pivot_bordered_schur"]

    print("=" * 78)
    print("kane3d Example 02 — Path P1 Certified Minibands & Path P3 3D Defect Cell (CPU)")
    print("=" * 78)
    print("[Part A: Path P1 — 4x4x4 Rock-Salt PbSe Square Superlattice]")
    print(
        f"  isolated_cluster  : atoms={iso['active_atoms']} ({iso['active_spin_orbitals']} orbs), "
        f"winding={iso['periodic_winding_ranks']}, BW_v={iso['valence_bandwidth_meV']:.2e} meV, "
        f"BW_c={iso['conduction_bandwidth_meV']:.2e} meV (<1e-9 meV)"
    )
    print(
        f"  epitaxial_contact : atoms={epi['active_atoms']} ({epi['active_spin_orbitals']} orbs), "
        f"winding={epi['periodic_winding_ranks']}, E_g={epi['direct_gap_eV']:.6f} eV, "
        f"BW_v={epi['valence_bandwidth_meV']:.2f} meV, BW_c={epi['conduction_bandwidth_meV']:.2f} meV"
    )
    print(
        f"  Sylvester LDL^H   : count_match={epi['all_sylvester_counts_match']} across "
        f"{epi['window_certificate_count']} window certificates (max_res={epi['max_residual_eV']:.2e} eV)"
    )
    print("[Part B: Path P3 — 3D (2,2,2) Periodic Defect Superlattice + 6-Pivot Schur]")
    print(
        f"  3D topology       : grid={part_b['grid_shape']}, edges={part_b['periodic_image_edges']} "
        f"(periodic winding={part_b['periodic_winding_rank']} vs open-cube={part_b['open_cube_winding_rank']})"
    )
    print(
        f"  Resonant trap     : neck_idx={part_b['resonant_trap_neck_idx']} @ {part_b['resonant_trap_energy_eV']:.4f} eV "
        f"-> spectral shift={part_b['trap_spectral_shift_meV']:.2f} meV "
        f"(NSA promoted={part_b['resolvent_nsa_promoted_sink_indices']})"
    )
    print(
        f"  6-pivot Schur     : dim={part_b['full_hilbert_dimension']} -> bordered={sch['bordered_subspace_dim']}, "
        f"count_match={sch['count_match']} ({sch['window_state_count']} states), "
        f"ordered_err={sch['max_ordered_error_meV']:.2e} meV, res={sch['max_full_residual_eV']:.2e} eV"
    )
    print(f"  Total CPU runtime : {total_wall_s:.2f} s")
    if out_json is not None:
        _atomic_write_json(out_json, payload)
        print(f"  Wrote JSON summary: {_rel_display_path(out_json)}")
    print("=" * 78)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help="Output JSON summary path (default: examples/reference_outputs/ex02_certified_minibands_and_3d_defect.json).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_certified_minibands_and_3d_defect_example(out_json=args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
