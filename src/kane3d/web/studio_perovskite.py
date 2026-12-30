"""Bounded spin-orbit tight-binding solves for the displayed perovskite masks."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from kane3d.gpu_tb.qd_geometries import (
    build_perovskite_nanocube_mask,
    build_perovskite_superlattice_mask,
)
from kane3d.gpu_tb.stencil_perovskite_cuda import MatrixFreePerovskiteStencil
from kane3d.hamiltonians.materials_library import get_perovskite_card
from kane3d.web.studio_atom import _spectrum


def _mask(preset_id, params, card):
    if preset_id == "perovskite_cspbbr3_cube":
        edge = params.get("n_uc", 4)
        if edge not in range(2, 8):
            raise ValueError("Choose a cube with 2 to 7 Pb planes.")
        return build_perovskite_nanocube_mask(
            int(edge), pad_cells=1, a_ref_A=card.a0_A, block_size=4,
            termination=params.get("termination", "x_terminated"),
        )
    if preset_id != "perovskite_cspbbr3_sl":
        raise ValueError("Unsupported perovskite preset.")
    edge = params.get("cube_n_pb", 4)
    gap = params.get("gap_cells", 4)
    neck = params.get("neck_width_cells", 1)
    if (edge not in (3, 4) or gap not in (2, 3, 4) or neck not in (0, 1, 2)
            or params.get("n_cubes_per_axis", 2) != 2):
        raise ValueError("Use a 2×2×2 superlattice with 3–4 Pb planes, gap 2–4 and neck 0–2.")
    return build_perovskite_superlattice_mask(
        n_cubes_per_axis=2, cube_n_pb=int(edge), gap_cells=int(gap),
        neck_width_cells=int(neck), a_ref_A=card.a0_A, block_size=4,
        termination=params.get("termination", "pb_terminated"),
    )


def _density(stencil, levels, vectors, split, isolated_array):
    group = np.abs(levels - levels[split]) < 1e-7
    active = stencil.active_atom_mask_cpu()
    weights = (np.abs(vectors[:, group]) ** 2).reshape(active.sum(), -1).sum(axis=1) / group.sum()
    # Pb sits at integer cell coordinates. The three halides are offset by a/2
    # along x, y and z, respectively. Sum along z without smearing onto Cs.
    x, y, _, sub = np.nonzero(active)
    nx, ny = stencil.grid_shape[:2]
    image = np.zeros((2 * ny, 2 * nx))
    np.add.at(image, (2 * y + (sub == 2), 2 * x + (sub == 1)), weights)
    label = "mean xy projection along z"
    if isolated_array:
        # Disconnected copies are exactly degenerate. Average their symmetry-
        # related densities to avoid arbitrary weights from a partial eigenspace.
        tile = image.reshape(2, ny, 2, nx).mean(axis=(0, 2))
        image = np.tile(tile, (2, 2))
        label = "xy projection along z averaged over equivalent cubes"
    dx = stencil.a_ref_A / 20
    return {
        "label": f"{levels[split]:.5f} eV · {label} · probability per bin",
        "values": image.tolist(),
        "extent_nm": [-dx / 2, (2 * nx - 0.5) * dx, -dx / 2, (2 * ny - 0.5) * dx],
    }


def _transitions(stencil, levels, vectors, split):
    valence, conduction = vectors[:, :split], vectors[:, split:]
    weights = np.zeros((len(levels) - split, split))
    for axis in range(3):
        velocity = stencil.velocity_csr(axis=axis, active_only=True)
        weights += np.abs(conduction.conj().T @ (velocity @ valence)) ** 2 / 3
    lines = {}
    for (i, j), value in np.ndenumerate(weights):
        energy = round(float(levels[split + i] - levels[j]), 7)
        lines[energy] = lines.get(energy, 0.0) + float(value)
    return [{"energy_eV": energy, "strength": lines[energy]} for energy in sorted(lines)]


def solve_perovskite(
    preset_id: str, params: Mapping[str, Any], progress: Callable[[int, str], None],
) -> dict[str, Any]:
    """Solve the exact Pb and halide Hamiltonian at the supercell Γ point."""
    material = params.get("material", "CsPbBr3")
    card = get_perovskite_card(material)
    progress(8, "Building the Pb and halide site mask")
    mask = _mask(preset_id, params, card)
    # Keep the scene's block-aligned mask. Use Cartesian order for indexing
    # the active-only CSR and mapping eigenvectors back to their physical sites.
    stencil = MatrixFreePerovskiteStencil.from_superlattice_mask(mask, params=card, block_size=None)
    is_array = mask.geometry_kind == "perovskite_superlattice"
    progress(18, f"Assembling {stencil.n_active_dofs:,} spin orbitals with atomic SOC")
    with threadpool_limits(limits=1):
        h = stencil.to_explicit_csr(active_only=True).tocsc()
        if np.max(np.abs((h - h.getH()).data), initial=0.0) > 1e-10:
            raise ValueError("Perovskite Hamiltonian failed the Hermiticity check.")
        # Each bulk PbX3 cell contributes 2 + 3 × 8 electrons.
        bulk = np.linalg.eigvalsh(card.bulk_band_structure((0.5, 0.5, 0.5)))
        target = float(bulk[25:27].mean())
        progress(29, "Factoring the active-site Hamiltonian at Γ")
        levels, vectors, count = _spectrum(h, target, progress)
        progress(85, "Checking Γ eigenstates and stoichiometric occupation")
        residual = float(np.max(np.linalg.norm(h @ vectors - vectors * levels, axis=0)))
        split = int(np.searchsorted(levels, target))
        if not np.isfinite(residual) or residual > 1e-6 or split in (0, len(levels)):
            raise ValueError("Could not resolve both sides of the target to a residual of 1e-6 eV.")
        occupied = int(stencil.n_occ_stoichiometric)
        distance = min(target - levels[split - 1], levels[split] - target)
        assigned = count == occupied and distance > 10 * residual
        progress(90, "Projecting orbital probabilities along z")
        diagnostics = {
            "lattice": mask.lattice, "basis": card.basis, "atomic_soc": bool(stencil.atomic_soc),
            "active_atoms": mask.n_active_bx3_atoms, "active_dimension": h.shape[0],
            "target_eV": target, "max_residual_eV": residual, "termination": mask.termination,
            "stoichiometric_n_occ": occupied, "occupation_matched": bool(assigned),
            "levels_below_target": count if count is not None else "Unresolved",
        }
        notes = [
            "The orbital basis includes Pb and halides. Cs sites are spectators.",
            "The solver samples levels near the bulk R-point gap midpoint. "
            "Degenerate groups may be incomplete in this window.",
        ]
        if is_array:
            diagnostics["gap_cells"] = mask.metadata["gap_cells"]
            diagnostics["neck_width_cells"] = mask.metadata["neck_width_cells"]
            notes.append("The calculation uses Γ of the full periodic 2×2×2 cell. "
                         "A band minimum may occur elsewhere.")
            if mask.metadata["gap_cells"] != params.get("gap_cells", 4):
                notes.append(f"Block alignment gives an actual gap of {mask.metadata['gap_cells']} "
                             "cells, matching the displayed mask.")
        metrics = [
            {"label": "Active sites", "value": mask.n_active_bx3_atoms, "unit": ""},
            {"label": "Max residual", "value": residual, "unit": "eV"},
        ]
        shape = "2×2×2 superlattice at Γ" if is_array else "nanocube"
        result = {
            "model": "Slater-Koster tight binding with spin-orbit coupling",
            "title": f"{material} {shape}", "levels_eV": levels.tolist(),
            "density": _density(stencil, levels, vectors, split,
                                isolated_array=is_array and mask.metadata["neck_width_cells"] == 0),
            "metrics": metrics, "diagnostics": diagnostics, "notes": notes,
        }
        if assigned:
            progress(95, "Computing optical transitions in the solved window")
            metrics.insert(0, {"label": "Γ gap" if is_array else "Nanocube gap",
                               "value": float(levels[split] - levels[split - 1]), "unit": "eV"})
            result["transitions"] = _transitions(stencil, levels, vectors, split)
            notes.append("The gap uses stoichiometric filling. Transition weights sum polarization-"
                         "averaged |ℏv|² in (eV Å)² over the selected states, without exciton corrections.")
        else:
            notes.append("Occupation could not be verified. Only levels near the target are shown.")
        return result
