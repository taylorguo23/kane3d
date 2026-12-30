"""CPU density of states for the strained, disordered Studio supercells."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from kane3d.gpu_tb.block_sparse_stencil import (
    BlockSparseZincblendeStencil,
    build_analytic_radial_strain_q,
    resolve_block_size,
)
from kane3d.gpu_tb.kpm_and_chefsi import compute_kpm_dos, estimate_spectral_bounds_lanczos
from kane3d.gpu_tb.qd_geometries import QDMaskResult, build_disordered_cqd_supercrystal_mask
from kane3d.hamiltonians.materials_library import make_zb_heterostructure

_MOMENTS = 384
_PROBE_SEEDS = (1729, 1730)


def build_film_stencil(
    preset_id: str, cfg: Mapping[str, Any],
) -> tuple[QDMaskResult, BlockSparseZincblendeStencil]:
    """Build the scene's full periodic cell, including its quantized bond strain."""
    is_trap = preset_id == "trap_qd_supercrystal"
    if not is_trap and preset_id != "disordered_cqd_film":
        raise ValueError("Unsupported film preset.")
    n = int(cfg.get("n", 12 if is_trap else 16))
    dots = int(cfg.get("n_dots_per_axis", 3))
    if not 4 <= n <= 16 or not 2 <= dots <= 4:
        raise ValueError("Film runs support boxes of 4 to 16 cells and 2 to 4 dots per axis.")
    pair = cfg.get("pair", "HgTe/CdTe")
    if pair not in ("HgTe/CdTe", "CdSe/ZnS", "InAs/GaAs"):
        raise ValueError("Select a supported film material pair.")
    card = make_zb_heterostructure(*pair.split("/"))
    mask = build_disordered_cqd_supercrystal_mask(
        n=n, n_dots_per_axis=dots,
        core_diameter_nm=cfg.get("core_diameter_nm"),
        shell_thickness_nm=cfg.get("shell_thickness_nm", 0.25),
        neck_diameter_nm=cfg.get("neck_diameter_nm"),
        polydispersity_sigma=cfg["polydispersity_sigma"],
        neck_prob=cfg["neck_prob"],
        vacuum_pores=cfg["vacuum_pores"],
        trap_dot_scale=cfg["trap_dot_scale"] if is_trap else None,
        a_ref_A=card.a0_A[card.cations[0]],
        lattice="zincblende", mark_surface_sites=True, seed=cfg["seed"],
    )
    bs = resolve_block_size(mask.grid_shape, 4 if all(s % 4 == 0 for s in mask.grid_shape) else None)
    st = BlockSparseZincblendeStencil.from_qd_mask(mask, params=card, block_size=bs)
    if st.n_void_blocks == 0 and mask.has_vacuum and bs > 2:
        st = BlockSparseZincblendeStencil.from_qd_mask(mask, params=card, block_size=2)
    st.set_bond_strain(*build_analytic_radial_strain_q(
        st, qd_mask=mask, neck_strain_eps=0.004 if is_trap else 0.006,
    ))
    return mask, st


def solve_film(
    preset_id: str, params: Mapping[str, Any], progress: Callable[[int, str], None],
) -> dict[str, Any]:
    """Estimate the per-active-atom DOS of one disorder realization at Gamma."""
    from kane3d.web.structure_scene import PRESET_SYSTEMS

    if preset_id not in ("disordered_cqd_film", "trap_qd_supercrystal"):
        raise ValueError("Unsupported film preset.")
    defaults = next(p["defaults"] for p in PRESET_SYSTEMS if p["id"] == preset_id)
    cfg = {**defaults, **params}
    progress(8, "Building the disordered supercell and strained bonds")
    mask, st = build_film_stencil(preset_id, cfg)
    progress(16, f"Estimating spectral bounds on {st.n_active_atoms:,} active sites")
    bounds = estimate_spectral_bounds_lanczos(st, backend="cpu", dtype="c128", seed=1728)

    # Use the same spectral interval for both independent random-phase traces.
    # Separate calls give meaningful progress and a direct check of probe variation.
    traces = []
    for i, seed in enumerate(_PROBE_SEEDS):
        progress(25 + i * 34, f"Computing {_MOMENTS} Chebyshev moments for probe {i + 1} of 2")
        kpm = compute_kpm_dos(
            st, bounds=bounds, backend="cpu", dtype="c128",
            n_moments=_MOMENTS, n_random=1, seed=seed,
        )
        # For a normalized probe and a spectrum inside [-1, 1], |mu_n| <= 1.
        if not np.all(np.abs(kpm.moments) <= 1 + 1e-8) or not np.all(kpm.dos_per_atom >= 0):
            raise ValueError("The density of states failed the Chebyshev stability check.")
        traces.append(kpm.dos_per_atom)

    progress(94, "Checking integrated state count")
    energies = kpm.e_grid
    dos = np.mean(traces, axis=0)
    integral = float(np.trapezoid(dos, x=energies))
    if not np.isclose(integral, st.local_dim, rtol=1e-3):
        raise ValueError("The density of states failed the integrated state-count check.")
    difference = float(np.trapezoid(np.abs(traces[0] - traces[1]), x=energies)) / integral
    resolution = float(kpm.kpm_resolution_eV)
    is_trap = preset_id == "trap_qd_supercrystal"
    pair = cfg.get("pair", "HgTe/CdTe")
    diagnostics = {
        "backend": kpm.backend, "precision": kpm.dtype, "basis": st.params.basis,
        "active_atoms": st.n_active_atoms, "active_dimension": st.n_active_dofs,
        "block_size": st.block_size, "void_blocks": st.n_void_blocks,
        "atomic_soc": bool(st.atomic_soc), "strain": "Radial Eshelby (int8 bonds)",
        "neck_strain": 0.004 if is_trap else 0.006, "geometry_seed": int(cfg["seed"]),
        "open_necks": int(mask.metadata["n_necks_open"]),
        "total_necks": int(mask.metadata["n_necks_total"]),
        "moments": _MOMENTS, "probe_seeds": ", ".join(map(str, _PROBE_SEEDS)),
        "resolution_eV": resolution, "integrated_states_per_atom": integral,
        "relative_L1_probe_difference": difference,
    }
    notes = [
        "One periodic cell at Gamma with spin-orbit coupling and radial strain. "
        "The scene uses no added surface passivation shifts.",
        f"Jackson smoothing gives about {resolution:.3f} eV resolution. The two random probes "
        f"differ by {difference:.1%} in integrated absolute weight relative to their mean area.",
        "This calculation estimates the density of states. It does not resolve individual "
        "levels, a band gap or spatial localization.",
    ]
    if is_trap:
        diagnostics["trap_core_atoms"] = len(mask.trap_atom_indices)
    return {
        "model": "Kernel polynomial method (CPU)",
        "title": f"{pair} {'trap supercrystal' if is_trap else 'disordered film'} at Gamma",
        "metrics": [
            {"label": "Active sites", "value": st.n_active_atoms, "unit": ""},
            {"label": "KPM resolution", "value": resolution, "unit": "eV"},
            {"label": "Chebyshev moments", "value": _MOMENTS, "unit": ""},
        ],
        "notes": notes, "diagnostics": diagnostics,
        "dos": {
            "energy_eV": energies.tolist(), "values": dos.tolist(),
            "label": "Density of states per active atom (states/eV)",
        },
    }
