#!/usr/bin/env python3
"""Deterministically export CPU-verified WO-1/WO-2 manuscript data.

Run from the worktree root with the project virtualenv.  This script does not
use CUDA, Colab, or any network service.  It recomputes the numerical controls,
checks the archived receipts, and writes one canonical JSON artifact.
"""
from __future__ import annotations

import os

# Pin CPU execution before importing NumPy/SciPy.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import copy
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy import linalg, sparse
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests"),
                str(ROOT / "tests" / "gate0" / "gate0")]

from kane3d.gpu_tb.qd_geometries import (  # noqa: E402
    atom_positions_A,
    build_2d_qdsl_mask,
    build_commensurate_honeycomb_qdsl_mask,
    build_qdsl_mask,
    commensurate_honeycomb_repeat,
    crystal_to_slab_rotation_matrix,
)
from kane3d.gpu_tb.stencil_cuda import unpack_2bit  # noqa: E402
from kane3d.hamiltonians.atomistic_sk import (  # noqa: E402
    SP3D5S_STAR_ORBITALS,
    SP3S_STAR_ORBITALS,
)
from kane3d.hamiltonians.layer0_symmetry import (  # noqa: E402
    build_atomic_soc_for_orbitals,
    build_canonical_hopping_table_from_mask,
    wigner_d_bond_frame_batched,
    wigner_d_orbital,
    wigner_d_spin_orbital,
)
from kane3d.hamiltonians.materials_library import get_material_card  # noqa: E402
from kane3d.schema.crystal_contract import (  # noqa: E402
    RealizedCrystalSpec,
    certify_hopping_graph,
)
from kane3d.solvers.contact_slicing import (  # noqa: E402
    ContactBlockSystem,
    solve_contact_slicing,
)
from kane3d.solvers.energy_diagram_mvp import run_energy_diagram_mvp  # noqa: E402

# Reuse the reviewed reference implementations rather than copying their math.
from test_crystal_graph_and_symmetry import (  # noqa: E402
    _active_codes,
    _pbse_mask,
    _reference_pbse_csr,
    _trs_unitary,
)
from test_sparse_contact_slicing import (  # noqa: E402
    _build_gate0_system,
    _build_kalesaki_case,
    _direct_gap,
    _energy_config,
)

OUTPUT = ROOT / "benchmarks" / "results" / "core_solvers" / "connectivity_and_cbr_cpu_verified.json"
TRACK_A3 = ROOT / "tests" / "fixtures" / "track_a3_multimaterial_qd_and_chebfd.json"
STATUS_WO1 = Path(os.environ.get("KANE3D_STATUS_WO1", ROOT / "status" / "wo1_crystal_graph_and_layer0.json"))
STATUS_WO2 = Path(os.environ.get("KANE3D_STATUS_WO2", ROOT / "status" / "wo2_checkpoint_a_receipt.json"))
TRACK_A3_SHA256 = "3a1a1501e908a526ab387c1a7e17b4721f600d9cccbabbc5052821ac3d29123d"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _maxabs(a: np.ndarray) -> float:
    return float(np.max(np.abs(a), initial=0.0))


def _close(actual: float, expected: float, *, atol: float, rtol: float = 0.0) -> None:
    assert np.isclose(actual, expected, atol=atol, rtol=rtol), (actual, expected)


def _certificate_dict(cert: Any) -> dict[str, Any]:
    return cert.to_dict()


def _atom_geometry(mask: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return active codes, positions in nm, nearest-neighbor pairs and shifts."""
    codes = _active_codes(mask)
    ids = np.flatnonzero(codes)
    box_A = np.asarray(mask.repeat) * mask.a_ref_A
    xyz_A = atom_positions_A(mask.repeat, mask.a_ref_A, mask.lattice).reshape(-1, 3)[ids] % box_A
    xyz_A[np.isclose(xyz_A, box_A, atol=1e-9, rtol=0.0)] = 0.0
    spacing_A = mask.a_ref_A * (0.5 if mask.lattice == "rocksalt" else np.sqrt(3.0) / 4.0)
    pairs = cKDTree(xyz_A, boxsize=box_A).query_pairs(
        spacing_A * 1.000001, output_type="ndarray"
    )
    shifts = -np.rint((xyz_A[pairs[:, 1]] - xyz_A[pairs[:, 0]]) / box_A).astype(int)
    return codes, xyz_A / 10.0, pairs, shifts


def _graph_plot_data(mask: Any, cert: Any) -> dict[str, Any]:
    codes, xyz_nm, pairs, shifts = _atom_geometry(mask)
    crossing = np.flatnonzero(np.any(shifts != 0, axis=1))
    endpoints = []
    for pair_index in crossing:
        i, j = map(int, pairs[pair_index])
        endpoints.append({
            "atom_indices": [i, j],
            "endpoints_nm": [xyz_nm[i].tolist(), xyz_nm[j].tolist()],
            "cell_shift": shifts[pair_index].tolist(),
        })
    assert len(endpoints) == int(cert.crossing_bond_count)
    return {
        "coordinate_units": "nm",
        "projection_axes": [0, 1],
        "active_atoms": int(cert.active_atoms),
        "atom_coordinates_xy_nm": xyz_nm[:, :2].tolist(),
        "atom_coordinates_xyz_nm": xyz_nm.tolist(),
        "sublattice_codes": codes.tolist(),
        "crossing_bond_count": int(cert.crossing_bond_count),
        "crossing_bond_endpoints": endpoints,
        "box_lengths_nm": (np.asarray(mask.repeat) * mask.a_ref_A / 10.0).tolist(),
    }


def export_hgte() -> dict[str, Any]:
    rows = []
    for neck, expected_atoms in zip((0.0, 1.5, 2.5, 3.5), (2484, 2559, 2799, 3459)):
        mask = build_qdsl_mask(
            geometry="sc_necked", n=9, core_diameter_nm=5.4,
            neck_diameter_nm=neck, vacuum_pores=True, lattice="zincblende",
            a_ref_A=get_material_card("HgTe").a0_A["Hg"],
        )
        cert = certify_hopping_graph(mask, "HgTe")
        assert cert.active_atoms == expected_atoms
        assert cert.gauged_bloch_null_residual < 1e-12
        rows.append({
            "neck_diameter_nm": neck,
            "active_atoms": int(cert.active_atoms),
            "periodic_winding_ranks": list(cert.periodic_winding_ranks),
            "gauged_bloch_null_residual": float(cert.gauged_bloch_null_residual),
            "mask_sha256": cert.mask_sha256,
            "exposed_rod_length_nm": float(mask.metadata.get("exposed_rod_length_nm", 0.0)),
        })
    assert [r["periodic_winding_ranks"][0] for r in rows] == [0, 3, 3, 3]
    assert all(r["exposed_rod_length_nm"] == 0.0 for r in rows)
    return {
        "neck_diameters_nm": [r["neck_diameter_nm"] for r in rows],
        "active_atoms": [r["active_atoms"] for r in rows],
        "periodic_winding_ranks": [r["periodic_winding_ranks"][0] for r in rows],
        "periodic_winding_rank_tuples": [r["periodic_winding_ranks"] for r in rows],
        "max_gauged_bloch_null_residual": max(r["gauged_bloch_null_residual"] for r in rows),
        "cases": rows,
    }


def _energy_config_4x4x4() -> dict[str, Any]:
    config = _energy_config()
    config["geometry"].update(n=4, core_diameter_nm=1.9, neck_diameter_nm=1.0)
    config["k_path"]["set"] = [
        {"label": "Gamma", "k_frac": [0.0, 0.0, 0.0]},
        {"label": "X", "k_frac": [0.5, 0.0, 0.0]},
        {"label": "M", "k_frac": [0.5, 0.5, 0.0]},
        {"label": "Gamma", "k_frac": [0.0, 0.0, 0.0]},
    ]
    config["refinement_grid_xy"] = {"set": [
        {"label": "Y_quarter", "k_frac": [0.0, 0.25]},
        {"label": "Y_edge", "k_frac": [0.0, 0.5]},
    ]}
    return config


def _dense_pbse_edges(mask: Any, cert: Any, n_occ: int) -> dict[str, Any]:
    """Solve a dense Gamma-X-M-Gamma path using the certified contact solver."""
    table, _, _ = build_canonical_hopping_table_from_mask(
        mask, get_material_card("PbSe"),
        passivation_anion_shift_eV=0.0, passivation_cation_shift_eV=0.0,
    )
    system = ContactBlockSystem.from_table_and_certificate(
        table, cert, mask=mask, n_occ=n_occ
    )
    kpoints = []
    labels = []
    segments = ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.0))
    for segment_index in range(3):
        a = np.asarray(segments[segment_index])
        b = np.asarray(segments[segment_index + 1])
        for step in range(21):
            if segment_index and step == 0:
                continue
            xy = a + (b - a) * (step / 20.0)
            kpoints.append((float(xy[0]), float(xy[1]), 0.0))
            labels.append(("Gamma", "X", "M", "Gamma")[segment_index] if step in (0, 20)
                          else f"{('Gamma','X','M','Gamma')[segment_index]}->{('Gamma','X','M','Gamma')[segment_index+1]}:{step}/20")
    result = solve_contact_slicing(system, kpoints, (-0.60, 0.92), sigma_eV=0.16)
    assert result.all_counts_match
    assert result.max_residual_eV < 1e-8
    assert result.max_orthogonality_defect < 1e-8
    return {
        "path_labels": ["Gamma", "X", "M", "Gamma"],
        "segment_points": 21,
        "k_points_frac": kpoints,
        "point_labels": labels,
        "vbm_eV": [float(kr.edge_eigenvalues_eV[0]) for kr in result.k_results],
        "cbm_eV": [float(kr.edge_eigenvalues_eV[1]) for kr in result.k_results],
        "window_eigenvalues_eV": [kr.eigenvalues_eV.tolist() for kr in result.k_results],
        "window_certificates": [_certificate_dict(kr.certificate) for kr in result.k_results],
        "max_residual_eV": float(result.max_residual_eV),
        "max_orthogonality_defect": float(result.max_orthogonality_defect),
        "all_counts_match": bool(result.all_counts_match),
    }


def export_pbse(energy_result: Any) -> dict[str, Any]:
    cases: dict[str, Any] = {}
    masks: dict[str, Any] = {}
    for neck, expected_atoms, expected_occ, expected_ranks in (
        (0.0, 179, 910, (0,)), (1.0, 197, 994, (2,))
    ):
        mask = _pbse_mask(neck)
        masks[str(neck)] = mask
        cert = certify_hopping_graph(
            mask, basis_orbitals_per_atom=20, expected_rank=expected_ranks[0],
            require_single_component=(neck == 0.0), require_vacuum_isolation=True,
        )
        codes = _active_codes(mask)
        n_occ = int(8 * np.sum(codes[0::2] > 0) + 2 * np.sum(codes[1::2] > 0))
        edges = {
            label: linalg.eigvalsh(_reference_pbse_csr(mask, k).toarray())
            for label, k in (("Gamma", (0, 0, 0)), ("X", (0.5, 0, 0)), ("M", (0.5, 0.5, 0)))
        }
        cb_span = float((max(e[n_occ] for e in edges.values()) -
                         min(e[n_occ] for e in edges.values())) * 1000.0)
        vb_span = float((max(e[n_occ - 1] for e in edges.values()) -
                         min(e[n_occ - 1] for e in edges.values())) * 1000.0)
        assert cert.active_atoms == expected_atoms and n_occ == expected_occ
        assert cert.periodic_winding_ranks == expected_ranks
        assert cert.gauged_bloch_null_residual < 1e-12
        if neck == 0.0:
            assert cb_span < 1e-9 and vb_span < 1e-9
        else:
            _close(cb_span, 96.01509498, atol=5e-8)
            _close(vb_span, 113.35250494, atol=5e-8)
            assert cert.vacuum_axis_rank == 0 and cert.crossing_bond_count == 18
            assert len(cert.contact_orbital_indices_B) == 720
            assert len(cert.interior_orbital_indices_I) == 3220
        cases["neck_off" if neck == 0.0 else "neck_on"] = {
            "neck_diameter_nm": neck,
            "active_atoms": int(cert.active_atoms),
            "active_spin_orbitals": int(cert.active_spin_orbitals),
            "n_occ": n_occ,
            "periodic_winding_ranks": list(cert.periodic_winding_ranks),
            "vacuum_axis_rank": int(cert.vacuum_axis_rank),
            "crossing_bond_count": int(cert.crossing_bond_count),
            "contact_dim_B": len(cert.contact_orbital_indices_B),
            "interior_dim_I": len(cert.interior_orbital_indices_I),
            "cb_span_meV": cb_span,
            "vb_span_meV": vb_span,
            "gauged_bloch_null_residual": float(cert.gauged_bloch_null_residual),
            "certificate": _certificate_dict(cert),
            "band_edges_eV": {
                label: {"vbm": float(e[n_occ - 1]), "cbm": float(e[n_occ]),
                        "direct_gap": float(e[n_occ] - e[n_occ - 1])}
                for label, e in edges.items()
            },
            "band_edges_eV_Gamma_X_M_Gamma": [
                cases_edge for cases_edge in (
                    {"label": "Gamma", "vbm_eV": float(edges["Gamma"][n_occ - 1]),
                     "cbm_eV": float(edges["Gamma"][n_occ])},
                    {"label": "X", "vbm_eV": float(edges["X"][n_occ - 1]),
                     "cbm_eV": float(edges["X"][n_occ])},
                    {"label": "M", "vbm_eV": float(edges["M"][n_occ - 1]),
                     "cbm_eV": float(edges["M"][n_occ])},
                    {"label": "Gamma", "vbm_eV": float(edges["Gamma"][n_occ - 1]),
                     "cbm_eV": float(edges["Gamma"][n_occ])},
                )
            ],
            "plot_data": _graph_plot_data(mask, cert),
        }
    cert = certify_hopping_graph(
        masks["1.0"], basis_orbitals_per_atom=20, expected_rank=2,
        require_vacuum_isolation=True,
    )
    cases["neck_on"]["dense_Ek"] = _dense_pbse_edges(masks["1.0"], cert, 994)
    cases["neck_on"]["energy_diagram"] = {
        "config": _energy_config_4x4x4(),
        "isolated_level_count": int(len(energy_result.isolated_levels_eV)),
        "isolated_levels_eV": energy_result.isolated_levels_eV.tolist(),
        "isolated_raw_levels_eV": energy_result.isolated_raw_levels_eV.tolist(),
        "isolated_window_certificate": _certificate_dict(energy_result.isolated_window_certificate),
        "direct_gap_eV": float(energy_result.direct_gap_eV),
        "indirect_gap_eV": float(energy_result.indirect_gap_eV),
        "vbm_eV": float(energy_result.vbm_eV),
        "cbm_eV": float(energy_result.cbm_eV),
        "valence_bandwidth_eV": float(energy_result.valence_bandwidth_eV),
        "conduction_bandwidth_eV": float(energy_result.conduction_bandwidth_eV),
        "k_labels": list(energy_result.k_labels),
        "k_points_frac": energy_result.k_points_frac.tolist(),
        "periodic_bands_eV": [b.tolist() for b in energy_result.periodic_bands_eV],
        "window_certificate_count": len(energy_result.window_certificates),
        "window_certificates": [_certificate_dict(c) for c in energy_result.window_certificates],
        "coarse_to_fine_delta_eV": float(energy_result.k_refined_extrema["coarse_to_fine_delta_eV"]),
        "gap_uncertainty_eV": float(energy_result.gap_uncertainty_eV),
        "gap_status": energy_result.gap_status,
        "k_refined_extrema": energy_result.k_refined_extrema,
        "region_weights": energy_result.region_weights,
    }
    # Figure 1 uses the 14 isolated levels nearest the internal midgap.  Keep
    # the full certified window too, so the selection is explicit and auditable.
    all_iso = np.sort(np.asarray(energy_result.isolated_levels_eV))
    nearest = np.argsort(np.abs(all_iso), kind="stable")[:14]
    selected = np.sort(all_iso[nearest])
    cases["neck_off"]["energy_diagram"] = copy.deepcopy(cases["neck_on"]["energy_diagram"])
    cases["neck_off"]["energy_diagram"]["provenance_note"] = (
        "The isolated dot is independent of the periodic neck switch; these are the same run_energy_diagram_mvp certified isolated levels."
    )
    for key in ("neck_off", "neck_on"):
        cases[key]["energy_diagram"]["figure_isolated_14_levels_eV"] = selected.tolist()
        cases[key]["energy_diagram"]["figure_isolated_14_selection"] = "14 certified levels nearest the isolated-dot internal midgap"
    assert cases["neck_on"]["energy_diagram"]["window_certificate_count"] == 13
    assert len(selected) == 14
    _close(cases["neck_on"]["energy_diagram"]["direct_gap_eV"], 1.25008389, atol=5e-9)
    _close(cases["neck_on"]["energy_diagram"]["indirect_gap_eV"], 1.25008389, atol=5e-9)
    assert cases["neck_on"]["energy_diagram"]["coarse_to_fine_delta_eV"] == 0.0
    assert cases["neck_on"]["energy_diagram"]["gap_status"] == "resolved"
    unresolved_config = _energy_config_4x4x4()
    unresolved_config["uncertainty"]["model_uncertainty_eV"] = 10.0
    unresolved = run_energy_diagram_mvp(unresolved_config)
    assert unresolved.gap_status == "gap unresolved"
    cases["neck_on"]["energy_diagram"]["uncertainty_10eV_control"] = {
        "model_uncertainty_eV": 10.0,
        "gap_status": unresolved.gap_status,
        "gap_uncertainty_eV": float(unresolved.gap_uncertainty_eV),
    }
    return cases


def export_honeycomb() -> dict[str, Any]:
    card = get_material_card("PbSe")
    repeat = commensurate_honeycomb_repeat((3, 3), nz=6)
    assert repeat == (24, 42, 6)
    rows = {}
    for key, orientation, expected_atoms in (("001", "[001]", 20538), ("111_oriented", "<111>", 12294)):
        mask = build_commensurate_honeycomb_qdsl_mask(
            n=repeat, n_dots_xy=(3, 3), core_diameter_nm=2.8, neck_diameter_nm=1.2,
            dot_shape="truncated_cube", vacuum_z_nm=0.8, vacuum_pores=True,
            a_ref_A=card.a0_A, lattice="rocksalt", facet_orientation=orientation,
        )
        cert = certify_hopping_graph(
            mask, basis_orbitals_per_atom=20, expected_rank=2,
            require_single_component=True, require_vacuum_isolation=True, vacuum_axis=2,
        )
        rotation = crystal_to_slab_rotation_matrix(orientation)
        assert cert.active_atoms == expected_atoms
        assert cert.periodic_winding_ranks == (2,)
        assert cert.vacuum_axis_rank == 0 and cert.crossing_bonds_per_axis[2] == 0
        assert cert.gauged_bloch_null_residual < 1e-12
        _close(float(np.linalg.det(rotation)), 1.0, atol=1e-15)
        _, xyz_nm, _, _ = _atom_geometry(mask)
        row = {
            "orientation": orientation,
            "repeat": list(repeat),
            "active_atoms": int(cert.active_atoms),
            "periodic_winding_ranks": list(cert.periodic_winding_ranks),
            "vacuum_axis_rank": int(cert.vacuum_axis_rank),
            "z_crossing_bonds": int(cert.crossing_bonds_per_axis[2]),
            "det_R": float(np.linalg.det(rotation)),
            "rotation_matrix": rotation.tolist(),
            "gauged_bloch_null_residual": float(cert.gauged_bloch_null_residual),
            "axis_gauged_residuals_xyz": list(cert.axis_gauged_residuals_xyz),
            "mask_sha256": cert.mask_sha256,
            "in_plane_atom_coordinates_xy_nm": xyz_nm[:, :2].tolist(),
            "in_plane_atom_coordinates_xyz_nm": xyz_nm.tolist(),
        }
        rows[key] = row
    return {
        "honeycomb_24x42x6": rows,
        "coordinate_note": "Coordinates are in the slab frame after facet rotation; x,y are the in-plane projection used for Figure 2c.",
    }


def export_layer0() -> dict[str, Any]:
    rows = {}
    for name, orbitals in (("sp3s_star", SP3S_STAR_ORBITALS), ("sp3d5s_star", SP3D5S_STAR_ORBITALS)):
        m = 2 * len(orbitals)
        soc = build_atomic_soc_for_orbitals(orbitals, lambda_d_eV=0.37)
        ut = _trs_unitary(m)
        rng = np.random.default_rng(718)
        rotations = [rng.normal(size=3) * 0.63, np.array([0.0, 0.0, 1.93])]
        unitarity = []
        trs = []
        commutator = []
        for theta in rotations:
            for u in (wigner_d_spin_orbital(theta, orbitals),
                      wigner_d_spin_orbital(0.71, orbitals, bond_direction=(0.3, -0.4, 0.5))):
                unitarity.append(_maxabs(u.conj().T @ u - np.eye(m)))
                trs.append(_maxabs(ut @ u.conj() @ ut.conj().T - u))
                commutator.append(_maxabs(soc @ u - u @ soc))
        rows[name] = {
            "spin_orbital_dimension": m,
            "wigner_d_unitarity_defect": max(unitarity),
            "trs_defect": max(trs),
            "soc_commutator_max_eV": max(commutator),
            "wigner_d_unitarity_tolerance": 1e-13,
            "trs_tolerance": 1e-12,
            "soc_commutator_tolerance_eV": 1e-13,
        }
        assert max(unitarity) < 1e-13 and max(trs) < 1e-12 and max(commutator) < 1e-13
    mask = _pbse_mask(1.0)
    table, stencil, active = build_canonical_hopping_table_from_mask(mask, "PbSe")
    n = table.dimension
    x = np.random.default_rng(77).normal(size=n) + 1j * np.random.default_rng(78).normal(size=n)
    stencil.set_k_frac((0.17, 0.29, 0.41))
    full = np.zeros(stencil.dimension, complex)
    full[active] = x
    y = stencil.matvec_cpu(full)[active]
    parity = float(np.linalg.norm(table.assemble_csr((0.17, 0.29, 0.41)) @ x - y) / np.linalg.norm(y))
    assert parity < 1e-12
    overall_soc = max(r["soc_commutator_max_eV"] for r in rows.values())
    assert overall_soc < 1e-13
    return {
        "models": rows,
        "soc_commutator_max_eV": overall_soc,
        "archived_soc_commutator_max_eV": 9.2e-16,
        "soc_commutator_tolerance_eV": 1e-13,
        "csr_stencil_parity_max_rel_err": parity,
        "archived_csr_stencil_parity_max_rel_err": 4.9e-16,
        "csr_stencil_parity_tolerance": 1e-12,
        "parity_probe_k_frac": [0.17, 0.29, 0.41],
    }


def _coupling_sweep() -> dict[str, Any]:
    # Gate-0's reviewed coordinate-pair Hamiltonian and exact local subspace.
    from rings import K, sample

    H, C, B, I, n_occ = sample(1.0)
    T = H(K[0]) - C
    # The local 256-mode reference subspace is not tracked as an NPZ; recompute
    # it deterministically from the exact crossing-cut Hamiltonian C.
    local_e, local_v = linalg.eigh(
        C.toarray(order="F"), subset_by_index=[n_occ - 128, n_occ + 127],
        overwrite_a=True, check_finite=False,
    )
    lambda_values = [0.1 * i for i in range(1, 11)]
    rows = []
    for lam in lambda_values:
        edge_errors_16 = []
        edge_errors_240 = []
        leakage_16 = []
        leakage_240 = []
        exact_gamma = None
        # gate0/coupling.py evaluates the crossing-hopping sweep at Gamma.
        for k in K[:1]:
            h = C + lam * (H(k) - C)
            exact_e, exact_v = linalg.eigh(
                h.toarray(order="F"), subset_by_index=[n_occ - 10, n_occ + 9],
                overwrite_a=True, check_finite=False,
            )
            if k == K[0]:
                exact_gamma = exact_e
            for m, errors, leakage in ((16, edge_errors_16, leakage_16),
                                       (240, edge_errors_240, leakage_240)):
                j = 128 - m // 2
                P = local_v[:, j:j + m]
                reduced = np.diag(local_e[j:j + m]) + lam * (P.conj().T @ ((H(k) - C) @ P))
                approx = linalg.eigh(reduced, eigvals_only=True, check_finite=False)
                errors.append(float(np.max(np.abs(approx[m // 2 - 1:m // 2 + 1] - exact_e[9:11])) * 1000.0))
                # Mean leakage over the four occupation-edge states, matching
                # gate0/coupling.py's 2x2 Kramers-block construction.
                lost = 1.0 - (np.abs(P.conj().T @ exact_v[:, 8:12]) ** 2).sum(axis=0).reshape(2, 2).mean(axis=1)
                leakage.append(lost.tolist())
        # Path P1: exact contact-gauge CBR + Sylvester inertia at Gamma.
        system = ContactBlockSystem.from_callable(
            lambda k, lam=lam: C + lam * T,
            B, I, local_dim=20, n_occ=n_occ,
        )
        result = solve_contact_slicing(system, [K[0]], (-0.60, 0.92), sigma_eV=0.16)
        assert result.all_counts_match and result.max_residual_eV < 1e-8
        found = np.sort(result.k_results[0].eigenvalues_eV)
        expected = exact_gamma[(exact_gamma > -0.60) & (exact_gamma < 0.92)]
        assert found.shape == expected.shape
        ordered_error = float(np.max(np.abs(found - expected), initial=0.0))
        assert ordered_error < 1e-12
        cert = result.k_results[0].certificate
        rows.append({
            "lambda": lam,
            "static_m16_worst_band_edge_error_meV": max(edge_errors_16),
            "static_m16_leaked_wavefunction_norm_fraction": float(np.max(leakage_16)),
            "static_m16_leakage_by_k_and_edge": leakage_16,
            "static_m240_worst_edge_error_meV": max(edge_errors_240),
            "static_m240_leaked_wavefunction_norm_fraction": float(np.max(leakage_240)),
            "p1_sparse_cbr_ordered_error_eV": ordered_error,
            "p1_sparse_cbr_ordered_error_meV": ordered_error * 1000.0,
            "p1_root_count": int(found.size),
            "p1_certificate": _certificate_dict(cert),
            "p1_max_residual_eV": float(result.max_residual_eV),
            "p1_max_orthogonality_defect": float(result.max_orthogonality_defect),
            "p1_inertia_tuple": [int(cert.n_below_a), int(cert.n_below_sigma),
                                 int(cert.n_below_b), int(cert.expected_count),
                                 int(cert.found_count), bool(cert.count_match)],
        })
    print("coupling static trends (meV):", [r["static_m16_worst_band_edge_error_meV"] for r in rows], flush=True)
    print("coupling leakage trends:", [r["static_m16_leaked_wavefunction_norm_fraction"] for r in rows], flush=True)
    assert rows[0]["static_m16_worst_band_edge_error_meV"] < 0.2
    _close(rows[-1]["static_m16_worst_band_edge_error_meV"], 59.41953012020284, atol=1e-8)
    _close(rows[-1]["static_m240_worst_edge_error_meV"], 30.149628079326472, atol=1e-8)
    assert 0.09 < rows[-1]["static_m16_leaked_wavefunction_norm_fraction"] < 0.10
    return {
        "model": "Gate-0 crossing hopping H(k,lambda)=C+lambda*(H(k)-C), with C the crossing-cut Gamma Hamiltonian",
        "lambda_values": lambda_values,
        "mesh_k_frac": [list(K[0])],
        "sweep_note": "Gamma only, exactly as tests/gate0/gate0/coupling.py; worst means the larger VB/CB edge error.",
        "rows": rows,
        "m16_trend_meV": [r["static_m16_worst_band_edge_error_meV"] for r in rows],
        "m16_leakage_fraction": [r["static_m16_leaked_wavefunction_norm_fraction"] for r in rows],
        "m240_trend_meV": [r["static_m240_worst_edge_error_meV"] for r in rows],
        "p1_ordered_error_eV": [r["p1_sparse_cbr_ordered_error_eV"] for r in rows],
        "p1_max_ordered_error_eV": max(r["p1_sparse_cbr_ordered_error_eV"] for r in rows),
    }


def export_gate0_78() -> dict[str, Any]:
    gate0_dir = ROOT / "tests" / "gate0" / "gate0"
    evaluation = json.loads((gate0_dir / "evaluation.json").read_text())
    decisions = json.loads((gate0_dir / "decisions.json").read_text())
    mesh = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.173, 0.293, 0.0)]
    rows = []
    for key, neck in (("0.5", 0.5), ("1.0", 1.0)):
        system = _build_gate0_system(neck)
        result = solve_contact_slicing(system, mesh, (-0.60, 0.92), sigma_eV=0.16)
        refs = sorted(gate0_dir.glob(f"ref{neck}_*.npy"))
        assert len(refs) == len(result.k_results)
        for index, (path, kr) in enumerate(zip(refs, result.k_results), 1):
            reference = np.load(path, allow_pickle=False)
            expected = reference[(reference > -0.60) & (reference < 0.92)]
            found = np.sort(kr.eigenvalues_eV)
            assert found.shape == expected.shape
            error = float(np.max(np.abs(found - expected), initial=0.0))
            assert error < 1e-12 and kr.certificate.count_match
            rows.append({"case": key, "k_index": index, "k_frac": list(kr.k_frac),
                         "roots": int(found.size), "ordered_error_eV": error,
                         "max_residual_eV": float(kr.certificate.max_residual_eV),
                         "max_orthogonality_defect": float(kr.certificate.max_orthogonality_defect),
                         "reference_file": path.name, "eigenvalues_eV": found.tolist()})
    system = _build_gate0_system(1.0)
    identity = np.eye(system.contact_dim, dtype=np.complex128)
    from dataclasses import replace
    challenged = replace(system, assemble_H_BB=lambda k: system.assemble_H_BB(k) + 0.05 * identity)
    result = solve_contact_slicing(challenged, [(0.223, 0.109, 0.0)], (-0.60, 0.92), sigma_eV=0.16)
    refs = sorted((gate0_dir / "challenge").glob("ref1.0_*.npy"))
    assert len(refs) == 1
    reference = np.load(refs[0], allow_pickle=False)
    expected = reference[(reference > -0.60) & (reference < 0.92)]
    kr = result.k_results[0]
    found = np.sort(kr.eigenvalues_eV)
    assert found.shape == expected.shape
    error = float(np.max(np.abs(found - expected), initial=0.0))
    assert error < 1e-12 and kr.certificate.count_match
    rows.append({"case": "challenge", "k_index": 1, "k_frac": list(kr.k_frac),
                 "roots": int(found.size), "ordered_error_eV": error,
                 "max_residual_eV": float(kr.certificate.max_residual_eV),
                 "max_orthogonality_defect": float(kr.certificate.max_orthogonality_defect),
                 "reference_file": "challenge/ref1.0_1.npy", "eigenvalues_eV": found.tolist()})
    summary = {
        "total_roots": sum(r["roots"] for r in rows),
        "matched_roots": sum(r["roots"] for r in rows if r["ordered_error_eV"] < 1e-12),
        "root_partition": {"0.5": 40, "1.0": 30, "challenge": 8},
        "max_ordered_error_eV": max(r["ordered_error_eV"] for r in rows),
        "max_residual_eV": max(r["max_residual_eV"] for r in rows),
        "max_orthogonality_defect": max(r["max_orthogonality_defect"] for r in rows),
    }
    assert summary["total_roots"] == summary["matched_roots"] == 78
    _close(summary["max_ordered_error_eV"], 1.5298873279334657e-13, atol=2e-15, rtol=1e-6)
    _close(summary["max_residual_eV"], 3.213560003400459e-09, atol=1e-16, rtol=1e-6)
    _close(summary["max_orthogonality_defect"], 4.022252423383283e-14, atol=1e-18, rtol=1e-6)
    archived_errors = [c["max_error"] for key in ("0.5", "1.0") for c in evaluation[key]["block"]]
    archived_errors += [c["max_error"] for c in evaluation["challenge"]]
    _close(max(archived_errors), summary["max_ordered_error_eV"], atol=2e-15, rtol=1e-6)
    assert decisions["attempts"][-1]["total_levels"] == 78
    return {"summary": summary, "cases": rows,
            "archived_evaluation_sha256": _sha256(gate0_dir / "evaluation.json"),
            "archived_decisions_sha256": _sha256(gate0_dir / "decisions.json"),
            "archived_evaluation_max_ordered_error_eV": max(archived_errors),
            "decisions_block_attempt": decisions["attempts"][-1]}


def export_kalesaki() -> dict[str, Any]:
    rows = {}
    for n, core, neck, window, expected_pitch in (
        (7, 3.72, 1.50, (-0.305, 0.575), 4.284),
        (8, 4.32, 1.70, (-0.285, 0.560), 4.896),
    ):
        mask, cert, system, result, pitch = _build_kalesaki_case(n, core, neck, window)
        _close(float(pitch), expected_pitch, atol=1e-12)
        assert result.all_counts_match and result.max_residual_eV < 1e-8
        assert result.max_orthogonality_defect < 1e-8
        k_labels = ["Gamma", "0.25,0", "X", "M"]
        k_rows = []
        for label, kr in zip(k_labels, result.k_results):
            c = kr.certificate
            assert c.count_match
            k_rows.append({
                "label": label, "k_frac": list(kr.k_frac),
                "window_eigenvalues_eV": kr.eigenvalues_eV.tolist(),
                "edge_eigenvalues_eV": list(kr.edge_eigenvalues_eV),
                "inertia_tuple": [int(c.n_below_a), int(c.n_below_sigma), int(c.n_below_b),
                                  int(c.expected_count), int(c.found_count), bool(c.count_match)],
                "certificate": _certificate_dict(c),
            })
        gamma, intermediate, xpoint, mpoint = result.k_results
        gap_gamma, gap_m = _direct_gap(gamma), _direct_gap(mpoint)
        vbm_gamma, cbm_gamma = gamma.edge_eigenvalues_eV
        vbm_m, cbm_m = mpoint.edge_eigenvalues_eV
        splitting = min(abs(vbm_gamma - vbm_m), abs(cbm_gamma - cbm_m),
                        abs(vbm_gamma - xpoint.edge_eigenvalues_eV[0]),
                        abs(cbm_gamma - xpoint.edge_eigenvalues_eV[1]))
        expected_split = 24.761066 if n == 7 else 22.808427
        _close(splitting * 1000.0, expected_split, atol=5e-7)
        assert (gap_m < gap_gamma) is (n == 7)
        rows[f"n{n}"] = {
            "n": n, "core_nm": core, "neck_nm": neck, "truncation_q": 0.45,
            "pitch_nm": float(pitch), "window_eV": list(window),
            "active_atoms": int(cert.active_atoms), "n_occ": int(system.n_occ),
            "periodic_winding_ranks": list(cert.periodic_winding_ranks),
            "vacuum_axis_rank": int(cert.vacuum_axis_rank),
            "k_points": k_rows,
            "E_g_Gamma_eV": gap_gamma, "E_g_M_eV": gap_m,
            "Gamma_valley_splitting_meV": splitting * 1000.0,
            "valence_bandwidth_meV": float(
                (max(kr.edge_eigenvalues_eV[0] for kr in result.k_results) -
                 min(kr.edge_eigenvalues_eV[0] for kr in result.k_results)) * 1000.0),
            "conduction_bandwidth_meV": float(
                (max(kr.edge_eigenvalues_eV[1] for kr in result.k_results) -
                 min(kr.edge_eigenvalues_eV[1] for kr in result.k_results)) * 1000.0),
            "gap_M_lt_Gamma": bool(gap_m < gap_gamma),
            "max_residual_eV": float(result.max_residual_eV),
            "max_orthogonality_defect": float(result.max_orthogonality_defect),
            "all_counts_match": bool(result.all_counts_match),
        }
    return {"cases": rows, "parity_reversal_verified": True,
            "bandwidth_definition": "max minus min occupation-edge energy over Gamma, (0.25,0), X, M"}


def export_track_a3() -> dict[str, Any]:
    assert _sha256(TRACK_A3) == TRACK_A3_SHA256
    payload = json.loads(TRACK_A3.read_text())
    source = payload["multimaterial_qd_sizes"]
    by_key = {(r["material"], float(r["diameter_nm"])): r for r in source}
    diameters = [3.0, 4.5, 6.0, 8.0, 10.0]
    expected_atoms = [417, 1371, 3385, 8009, 15507]
    rows = []
    for diameter, atoms in zip(diameters, expected_atoms):
        twenty = by_key[("HgTe_sp3d5s_star", diameter)]
        ten = by_key[("HgTe", diameter)]
        assert twenty["qd_active_atoms"] == ten["qd_active_atoms"] == atoms
        g20, g10 = float(twenty["gap_eV"]), float(ten["gap_eV"])
        rows.append({
            "diameter_nm": diameter, "active_atoms": atoms,
            "sp3d5s_star_20band_gap_eV": g20,
            "sp3s_star_10band_gap_eV": g10,
            "gap_difference_eV": g20 - g10,
            "gap_difference_percent_of_10band": 100.0 * (g20 - g10) / g10,
            "sp3d5s_star_20band_vbm_eV": float(twenty["vbm_eV"]),
            "sp3d5s_star_20band_cbm_eV": float(twenty["cbm_eV"]),
            "sp3s_star_10band_vbm_eV": float(ten["vbm_eV"]),
            "sp3s_star_10band_cbm_eV": float(ten["cbm_eV"]),
        })
    assert all(abs(r["gap_difference_percent_of_10band"]) > 50.0 for r in rows)
    return {
        "source_file": str(TRACK_A3.relative_to(ROOT)),
        "source_sha256": TRACK_A3_SHA256,
        "diameters_nm": diameters,
        "active_atoms": expected_atoms,
        "sp3d5s_star_20band_gaps_eV": [r["sp3d5s_star_20band_gap_eV"] for r in rows],
        "sp3s_star_10band_gaps_eV": [r["sp3s_star_10band_gap_eV"] for r in rows],
        "gap_differences_eV": [r["gap_difference_eV"] for r in rows],
        "gap_differences_percent_of_10band": [r["gap_difference_percent_of_10band"] for r in rows],
        "rows": rows,
        "universal_4_percent_claim_status": "retired",
        "explanation": "Changing HgTe from sp3s* (10 spin-orbitals/atom) to sp3d5s* (20 spin-orbitals/atom) changes the QD gap by tens to hundreds of percent, not a universal 4 percent.",
    }


def _validate_receipts(output: dict[str, Any]) -> None:
    wo1 = json.loads(STATUS_WO1.read_text())["physical_invariants"]
    wo2 = json.loads(STATUS_WO2.read_text())["physics_metrics"]
    assert output["wo1_hgte_9cell"]["active_atoms"] == wo1["hgte_9cell_active_atoms"]
    assert output["wo1_pbse_4x4x4_neck_control"]["neck_on"]["contact_dim_B"] == wo1["pbse_4x4x4_neck_on_contact_orbitals_B"]
    assert output["wo1_honeycomb_and_symmetry"]["honeycomb_24x42x6"]["001"]["active_atoms"] == wo1["honeycomb_24x42x6_001_active_atoms"]
    assert output["wo1_honeycomb_and_symmetry"]["honeycomb_24x42x6"]["111_oriented"]["active_atoms"] == wo1["honeycomb_24x42x6_111_active_atoms"]
    archived = wo2["gate0_sparse_contact_slicing"]
    for key in ("total_roots", "matched_roots"):
        assert output["wo2_gate0_sweep_and_78_roots"]["gate0_78_roots"]["summary"][key] == archived[key]
    for n in (7, 8):
        old = wo2["kalesaki_2013_square_PbSe_q0_45"]["4.284_nm_n7" if n == 7 else "4.896_nm_n8"]
        new = output["wo2_kalesaki_2013_square_pbse"]["cases"][f"n{n}"]
        _close(new["E_g_Gamma_eV"], old["direct_gap_Gamma_eV"], atol=1e-12)
        _close(new["E_g_M_eV"], old["direct_gap_M_eV"], atol=1e-12)
        _close(new["Gamma_valley_splitting_meV"] / 1000.0, old["Gamma_valley_splitting_eV"], atol=1e-12)
        _close(new["max_residual_eV"], old["max_residual_eV"], atol=1e-15, rtol=1e-6)


def main() -> None:
    print("[1/7] HgTe 9-cell connectivity", flush=True)
    hgte = export_hgte()
    print("[2/7] PbSe neck-off/on spectra and energy diagram", flush=True)
    energy_result = run_energy_diagram_mvp(_energy_config_4x4x4())
    pbse = export_pbse(energy_result)
    print("[3/7] Honeycomb slabs and Figure 2c coordinates", flush=True)
    honeycomb = export_honeycomb()
    print("[4/7] Layer-0 symmetry and CSR/stencil parity", flush=True)
    layer0 = export_layer0()
    print("[5/7] Gate-0 10-point coupling sweep and P1 certificates", flush=True)
    coupling = _coupling_sweep()
    print("[6/7] Gate-0 78 roots and Kalesaki parity reversal", flush=True)
    gate0 = export_gate0_78()
    kalesaki = export_kalesaki()
    print("[7/7] Archived 10-band/20-band extraction and assertions", flush=True)
    track = export_track_a3()
    output = {
        "schema": "wo1_wo2_cpu_verified.v1",
        "compute_contract": {
            "device": "cpu", "gpu_used": False, "colab_jobs_launched": 0,
            "thread_env": {name: 1 for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "deterministic": True,
            "numpy_version": np.__version__,
        },
        "wo1_hgte_9cell": hgte,
        "wo1_pbse_4x4x4_neck_control": pbse,
        "wo1_honeycomb_and_symmetry": {
            "honeycomb_24x42x6": honeycomb["honeycomb_24x42x6"],
            "coordinate_note": honeycomb["coordinate_note"],
            "layer0_symmetry": layer0,
        },
        "wo2_gate0_sweep_and_78_roots": {
            "coupling_sweep": coupling,
            "gate0_78_roots": gate0,
        },
        "wo2_kalesaki_2013_square_pbse": kalesaki,
        "wo2_hgte_10band_vs_20band": track,
        "source_sha256": {
            "export_script": _sha256(Path(__file__)),
            "track_a3": TRACK_A3_SHA256,
            "wo1_receipt": _sha256(STATUS_WO1),
            "wo2_receipt": _sha256(STATUS_WO2),
            "wo1_reference_test": _sha256(ROOT / "tests" / "test_crystal_graph_and_symmetry.py"),
            "wo2_reference_test": _sha256(ROOT / "tests" / "test_sparse_contact_slicing.py"),
            "gate0_coupling": _sha256(ROOT / "tests" / "gate0" / "gate0" / "coupling.py"),
        },
    }
    _validate_receipts(output)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    OUTPUT.write_text(text, encoding="utf-8")
    # Verify the serialized artifact, not just the in-memory object.
    restored = json.loads(OUTPUT.read_text())
    # JSON canonicalization turns tuples into lists and integer mapping keys
    # into strings; compare canonical JSON rather than Python container types.
    assert json.dumps(restored, indent=2, sort_keys=True, allow_nan=False) + "\n" == text
    print(json.dumps({
        "output": str(OUTPUT),
        "sha256": _sha256(OUTPUT),
        "bytes": OUTPUT.stat().st_size,
        "key_summary": {
            "hgte_max_residual": hgte["max_gauged_bloch_null_residual"],
            "pbse_neck_on_gap_eV": pbse["neck_on"]["energy_diagram"]["direct_gap_eV"],
            "pbse_window_certificates": pbse["neck_on"]["energy_diagram"]["window_certificate_count"],
            "gate0_roots": gate0["summary"],
            "m16_error_meV_start_end": [coupling["rows"][0]["static_m16_worst_band_edge_error_meV"], coupling["rows"][-1]["static_m16_worst_band_edge_error_meV"]],
            "m16_leakage_start_end": [coupling["rows"][0]["static_m16_leaked_wavefunction_norm_fraction"], coupling["rows"][-1]["static_m16_leaked_wavefunction_norm_fraction"]],
            "kalesaki_valley_splitting_meV": [kalesaki["cases"][f"n{n}"]["Gamma_valley_splitting_meV"] for n in (7, 8)],
            "track_gap_difference_percent": track["gap_differences_percent_of_10band"],
        },
    }, indent=2, sort_keys=True), flush=True)


def verify_existing() -> None:
    """Recheck the canonical artifact without repeating expensive CPU solves."""
    text = OUTPUT.read_text(encoding="utf-8")
    payload = json.loads(text)
    assert json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n" == text
    assert payload["schema"] == "wo1_wo2_cpu_verified.v1"
    assert payload["source_sha256"]["export_script"] == _sha256(Path(__file__))
    _validate_receipts(payload)
    assert payload["wo1_hgte_9cell"]["active_atoms"] == [2484, 2559, 2799, 3459]
    assert payload["wo1_hgte_9cell"]["periodic_winding_ranks"] == [0, 3, 3, 3]
    assert payload["wo1_pbse_4x4x4_neck_control"]["neck_on"]["energy_diagram"]["window_certificate_count"] == 13
    assert payload["wo2_gate0_sweep_and_78_roots"]["gate0_78_roots"]["summary"]["matched_roots"] == 78
    print(json.dumps({"verification": "PASS", "output": str(OUTPUT),
                      "sha256": _sha256(OUTPUT), "bytes": OUTPUT.stat().st_size}, indent=2))


if __name__ == "__main__":
    if "--verify-existing" in sys.argv[1:]:
        verify_existing()
    else:
        main()
