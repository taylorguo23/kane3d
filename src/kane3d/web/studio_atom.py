"""Bounded, active-site CPU eigensolves for the atomistic Studio presets."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu
from scipy.spatial import cKDTree

from kane3d.gpu_tb.block_sparse_rocksalt_stencil import BlockSparseRocksaltStencil
from kane3d.gpu_tb.block_sparse_stencil import (
    BlockSparseZincblendeStencil,
    build_analytic_radial_strain_q,
)
from kane3d.gpu_tb.chebfd_gpu import stoichiometric_electron_count
from kane3d.gpu_tb.qd_geometries import (
    atom_positions_A,
    auto_epitaxial_repeat,
    build_2d_qdsl_mask,
    build_qdsl_mask,
    build_single_qd_mask,
)
from kane3d.hamiltonians.atomistic_sk import bulk_primitive_hamiltonian
from kane3d.hamiltonians.materials_library import (
    bulk_rocksalt_hamiltonian,
    get_material_card,
    make_zb_heterostructure,
)
from kane3d.web.structure_scene import PRESET_SYSTEMS, _card_lattice_and_a0

_LIMITS = {
    "single_qd_hgte": 16_000,
    "core_shell_cdse_zns": 16_000,
    "qdsl_3d_necked": 8_192,
    "qdsl_2d_honeycomb": 16_000,
    "qdsl_2d_square": 10_000,
}


def _build(preset_id, params):
    material = params.get("pair") or params["material"]
    card = (
        make_zb_heterostructure(*material.split("/"))
        if "/" in material else get_material_card(material)
    )
    lat, a, _, _, dim = _card_lattice_and_a0(card)
    d = float(params["core_diameter_nm"])
    n = int(params.get("n", 6))
    if not (4 <= n <= 12 and 1 <= d <= 5):
        raise ValueError("Choose a Studio dot diameter and a box of 4 to 12 unit cells.")
    common = dict(core_diameter_nm=d, a_ref_A=a, lattice=lat, mark_surface_sites=True)
    if preset_id in ("single_qd_hgte", "core_shell_cdse_zns"):
        shell = float(params.get("shell_thickness_nm", 0.0))
        if d + 2 * shell >= n * a / 10:
            raise ValueError("Increase the box size n so the dot fits inside the vacuum cell.")
        mask = build_single_qd_mask(**common, shape=params["shape"], n=n, shell_thickness_nm=shell)
    elif preset_id == "qdsl_3d_necked":
        neck = float(params["neck_diameter_nm"])
        geom = params["geometry"]
        mode = params["neck_mode"]
        if mode == "epitaxial_contact":
            if geom == "sc_necked" and 0 < neck < d:
                n = auto_epitaxial_repeat(core_diameter_nm=d, neck_diameter_nm=neck, a_ref_A=a)
            else:
                mode = "legacy_cylinder"  # Match the fallback used by the scene.
        mask = build_qdsl_mask(
            **common, geometry=geom, n=n, neck_diameter_nm=neck,
            neck_mode=mode, vacuum_pores=params["vacuum_pores"],
        )
    elif preset_id in ("qdsl_2d_square", "qdsl_2d_honeycomb"):
        if not (0 <= params["neck_diameter_nm"] <= 2 and 0 <= params.get("buckling_nm", 0) <= 1):
            raise ValueError("Choose a neck diameter and buckling in the Studio control range.")
        mask = build_2d_qdsl_mask(
            **common, geometry="square_2d" if preset_id == "qdsl_2d_square" else "honeycomb_2d",
            neck_diameter_nm=float(params["neck_diameter_nm"]), dot_shape=params["dot_shape"],
            buckling_nm=float(params.get("buckling_nm", 0.0)), honeycomb_cell="orthorhombic_4dot",
        )
    else:
        raise ValueError("Unsupported atomistic preset.")

    size = mask.n_active_atoms * dim
    if size < 20:
        raise ValueError("Too few active orbitals for an atomistic solve.")
    limit = _LIMITS[preset_id]
    if size > limit:
        raise ValueError(
            f"{size:,} active orbitals exceed the {limit:,}-orbital CPU limit for this preset. "
            "Reduce the dot or shell size."
        )
    bs = 2 if all(s % 2 == 0 for s in mask.grid_shape) else 1
    if lat == "zincblende":
        # Bipolar dangling-bond shifts as in the Track A3 solver.
        st = BlockSparseZincblendeStencil.from_qd_mask(
            mask, params=card, block_size=bs,
            passivation_anion_shift_eV=-5.5 if material == "HgTe_sp3d5s_star" else -15.0,
            passivation_cation_shift_eV=15.0,
        )
        if preset_id == "core_shell_cdse_zns":
            st.set_bond_strain(*build_analytic_radial_strain_q(st, qd_mask=mask))
        bulk = bulk_primitive_hamiltonian(card, card.cations[0], (0.0, 0.0, 0.0))
        target = np.linalg.eigvalsh(bulk)[7:9].mean()
        if material == "HgTe" and not mask.has_vacuum:
            # Uniform inverted bulk: avoid factorization exactly at the Gamma touching.
            target += 0.001
    else:
        st = BlockSparseRocksaltStencil.from_qd_mask(
            mask, params=card, block_size=bs, include_nnn=card.nnn_sk is not None,
        )
        bulk = bulk_rocksalt_hamiltonian(card, (0.5, 0.5, 0.5))
        target = np.linalg.eigvalsh(bulk)[9:11].mean()
    return mask, st, float(target)


def _positions(mask, st, active):
    """Return active-site XYZ in the stencil's packed order."""
    xyz = atom_positions_A(mask.repeat, a_ref_A=mask.a_ref_A, lattice=mask.lattice)
    indices = np.arange(xyz.size // 3)
    packed = st.pack_dense_vector(np.repeat(indices, st.local_dim))[::st.local_dim]
    return xyz.reshape(-1, 3)[packed[active]]


def _matrix(mask, st, active, positions):
    """Extract sparse blocks by applying the actual Hamiltonian to grouped basis vectors.

    Two sites sharing an output row must have different colors. This allows all
    the orbitals of one color to be probed in one batched stencil application,
    without duplicating the SOC, strain or surface Hamiltonian here.
    """
    box = np.asarray(mask.metadata["box_A"])
    tree = cKDTree(positions % box, boxsize=box)
    radius = 0.71 if getattr(st, "has_nnn", False) else 0.51
    pattern = tree.sparse_distance_matrix(tree, radius * mask.a_ref_A, output_type="coo_matrix").tocsr()
    pattern.data.fill(1)
    conflicts = pattern.T.tocsr() @ pattern
    colors = np.full(len(active), -1)
    for site in np.argsort(-np.diff(conflicts.indptr)):
        neighbors = conflicts.indices[conflicts.indptr[site]:conflicts.indptr[site + 1]]
        used = set(colors[neighbors])
        colors[site] = next(c for c in range(len(used) + 1) if c not in used)

    local = st.local_dim
    blocks = np.empty((pattern.nnz, local, local), dtype=complex)
    rows, cols = pattern.nonzero()
    if mask.geometry_kind == "single_qd" and np.any(np.abs(positions[rows] - positions[cols]) > box / 2):
        raise ValueError("Increase the box size n to avoid bonds to a periodic image of the dot.")
    probes = np.zeros((local, st.n_atoms, local), dtype=complex)
    for c in range(colors.max() + 1):
        probes.fill(0)
        probes[:, active[colors == c]] = np.eye(local)[:, None, :]
        outputs = st.matvec_batch_cpu(probes.reshape(local, -1)).reshape(probes.shape)
        take = colors[cols] == c
        blocks[take] = outputs[:, active[rows[take]]].transpose(1, 2, 0)
    h = sparse.bsr_matrix((blocks, pattern.indices, pattern.indptr)).tocsc()
    h.eliminate_zeros()
    if np.max(np.abs((h - h.getH()).data), initial=0.0) > 1e-10:
        raise ValueError("Hamiltonian failed the Hermiticity check.")
    return h


def _spectrum(h, target, progress):
    """Solve on both sides of a bulk reference energy at the Gamma point."""
    shift = h - target * sparse.eye(h.shape[0], format="csc")
    # With symmetric permutations, no equilibration and no row pivoting,
    # U = D L^H. Sylvester's law gives the number of states below the shift.
    # Only use this numerical count if the pivots pass the checks below.
    lu = splu(
        shift, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0,
        options={"SymmetricMode": True, "Equil": False},
    )
    diag = lu.U.diagonal()
    trusted = (
        np.array_equal(lu.perm_r, lu.perm_c)
        and np.isfinite(diag).all()
        and np.all(np.abs(diag.imag) < 1e-6 * np.abs(diag.real))
        and np.min(np.abs(diag.real)) > 1e-12 * np.max(np.abs(diag.real))
    )
    count = int(np.count_nonzero(diag.real < 0)) if trusted else None
    inverse = LinearOperator(h.shape, matvec=lu.solve, dtype=complex)
    v0 = np.random.default_rng(42).normal(size=h.shape[0])
    solutions = []
    for side, pct, label in (("SA", 46, "below"), ("LA", 68, "above")):
        progress(pct, f"Solving for states {label} the bulk reference energy")
        _, v = eigsh(h, sigma=target, OPinv=inverse, which=side, k=4, tol=1e-10, maxiter=80, v0=v0)
        solutions.append(v)

    # Single-vector Krylov iterations may return part of a degenerate space.
    # At Gamma the real orbital basis has adjacent up/down spin pairs. Close
    # the computed space under i*sigma_y K and orthonormalize before projection.
    v = np.column_stack(solutions)
    partner = v.conj().reshape(-1, 2, v.shape[1])[:, ::-1].copy()
    partner[:, 1] *= -1
    q, singular, _ = np.linalg.svd(np.column_stack((v, partner.reshape(v.shape))), full_matrices=False)
    q = q[:, singular > 1e-6]
    levels, ritz = np.linalg.eigh(q.conj().T @ (h @ q))
    return levels, q @ ritz, count


def _transitions(st, levels, states, split):
    """Sum Cartesian-averaged |<c|dH/dk|v>|² for the computed states only."""
    lines = {}
    final = states[split:].conj()
    for i, initial in enumerate(states[:split]):
        strength = sum(
            np.abs(final @ st.velocity_matvec_cpu(initial, axis=axis)) ** 2 for axis in range(3)
        ) / 3
        for delta, value in zip(levels[split:] - levels[i], strength):
            energy = round(float(delta), 7)
            lines[energy] = lines.get(energy, 0.0) + float(value)
    return [{"energy_eV": energy, "strength": lines[energy]} for energy in sorted(lines)]


def solve_atom(
    preset_id: str, params: Mapping[str, Any], progress: Callable[[int, str], None],
) -> dict[str, Any]:
    """Return checked Gamma states of the displayed cell, independent of display tiling."""
    if preset_id not in _LIMITS:
        raise ValueError("Unsupported atomistic preset.")
    defaults = next(p["defaults"] for p in PRESET_SYSTEMS if p["id"] == preset_id)
    cfg = {**defaults, **params}
    progress(8, "Building atomic sites and spin-orbit coupling")
    mask, st, target = _build(preset_id, cfg)
    active = np.flatnonzero(st.active_atom_mask_cpu())
    xyz = _positions(mask, st, active)
    progress(18, f"Extracting the Hamiltonian for {len(active):,} active sites")
    h = _matrix(mask, st, active, xyz)
    progress(29, f"Factoring {h.shape[0]:,} spin orbitals at Gamma")
    levels, vectors, count = _spectrum(h, target, progress)
    progress(85, "Checking eigenstates against the original stencil")
    states = np.zeros((len(levels), st.n_atoms, st.local_dim), dtype=complex)
    states[:, active] = vectors.T.reshape(len(levels), -1, st.local_dim)
    states = states.reshape(len(levels), -1)
    residual = float(np.max(np.linalg.norm(st.matvec_batch_cpu(states) - levels[:, None] * states, axis=1)))
    split = int(np.searchsorted(levels, target))
    if not np.isfinite(residual) or residual > 1e-6 or split in (0, len(levels)):
        raise ValueError("Could not resolve both sides of the target to a residual of 1e-6 eV.")

    n_occ = stoichiometric_electron_count(st, lattice=mask.lattice)
    assigned = count == n_occ and min(target - levels[split - 1], levels[split] - target) > 10 * residual
    notes = ["One Gamma point per simulation cell. Display tiling does not change the spectrum."]
    diagnostics = {
        "lattice": mask.lattice, "basis": st.params.basis, "atomic_soc": bool(st.atomic_soc),
        "active_atoms": len(active), "active_dimension": h.shape[0],
        "target_eV": target, "max_residual_eV": residual, "has_vacuum": bool(mask.has_vacuum),
        "passivation_anion_eV": float(st.passivation_anion_shift_eV),
        "passivation_cation_eV": float(st.passivation_cation_shift_eV),
        "strain": "Radial Eshelby (int8 bonds)" if getattr(st, "has_strain", False) else "None",
        "stoichiometric_n_occ": n_occ, "levels_below_target": count if count is not None else "Unresolved",
        "occupation_matched": bool(assigned),
    }
    if preset_id == "qdsl_3d_necked":
        diagnostics.update(neck_mode=mask.metadata["neck_mode"], supercell_n=mask.repeat[0])
        notes.append("Nearby neck diameters can select the same lattice sites and give identical levels.")
        if cfg["neck_mode"] != mask.metadata["neck_mode"]:
            notes.append("The selected topology or neck size uses legacy cylinders, as in the scene.")
        if cfg["vacuum_pores"] and "/" in cfg["material"]:
            notes.append("Vacuum fills the pores. This cell contains no barrier material.")

    progress(91, "Projecting orbital weights onto the xy plane")
    group = np.abs(levels - levels[split]) < 1e-7
    weights = (np.abs(vectors[:, group]) ** 2).reshape(len(active), -1).sum(axis=1) / group.sum()
    lx, ly = np.asarray(mask.metadata["box_A"][:2]) / 10
    # A bin per quarter lattice step, centered on lattice coordinates.
    dx = mask.a_ref_A / 40
    extent = [-dx / 2, lx - dx / 2, -dx / 2, ly - dx / 2]
    image, _, _ = np.histogram2d(
        xyz[:, 1] / 10, xyz[:, 0] / 10, weights=weights,
        bins=(min(100, 4 * mask.repeat[1]), min(100, 4 * mask.repeat[0])),
        range=[extent[2:], extent[:2]],
    )
    metrics = [
        {"label": "Active sites", "value": len(active), "unit": ""},
        {"label": "Max residual", "value": residual, "unit": "eV"},
    ]
    material_label = cfg.get("pair", cfg.get("material"))
    if preset_id == "qdsl_3d_necked" and cfg["vacuum_pores"] and "/" in material_label:
        material_label = material_label.split("/")[0] + " in vacuum"
    result = {
        "model": "Slater-Koster tight binding with spin-orbit coupling",
        "title": f"{material_label} · Γ point",
        "levels_eV": levels.tolist(), "metrics": metrics, "diagnostics": diagnostics, "notes": notes,
        "density": {
            "values": image.tolist(), "extent_nm": list(map(float, extent)),
            "label": f"{levels[split]:.5f} eV · mean xy projection along z · probability per bin",
        },
    }
    if assigned:
        progress(95, "Computing optical matrix elements in the solved window")
        metrics.insert(0, {"label": "Gamma gap", "value": float(levels[split] - levels[split - 1]), "unit": "eV"})
        result["transitions"] = _transitions(st, levels, states, split)
        notes.append(
            "The Gamma gap uses stoichiometric filling. Transition weights sum polarization-averaged "
            "|ℏv|² in (eV Å)² over the computed states only. No exciton correction or broadening."
        )
    else:
        notes.append("The occupation check was inconclusive. Only levels near the bulk target are shown.")
    return result
