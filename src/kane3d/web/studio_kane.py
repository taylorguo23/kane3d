"""Single-worker, in-memory Kane calculation for the continuum Studio preset."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from kane3d.geometry.fields import generate_composition_field
from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8
from kane3d.materials.database import get_material_pair, list_presets
from kane3d.observables.optics import compute_optical_absorption, compute_spatial_localization
from kane3d.schema.spec import GeometrySpec, SolverSpec
from kane3d.solvers.pw_solvers import BandSolveResult, interpolate_k_path, solve_pw_dense_k
from kane3d.topology.invariants import compute_high_k_spurious_weight, compute_kramers_splitting


def _density(model: PlaneWaveKane8, gamma: BandSolveResult, index: int) -> dict[str, Any]:
    # Average a degenerate multiplet to remove the arbitrary choice of eigenbasis.
    members = np.flatnonzero(np.abs(gamma.energies - gamma.energies[index]) < 1e-8)
    loc = compute_spatial_localization(
        gamma.eigenvectors[:, members], model.n_vecs, model.comp_field.field_x,
        layout=model.layout, return_density=True,
    )
    probability = loc["density"].mean(axis=0)
    half = model.a_nm / 2
    step = model.a_nm / probability.shape[2]
    mid = probability.shape[2] // 2
    z = (mid + 0.5) * step - half
    # Cell-centered voxel probabilities -> probability per nm³, with y along rows.
    section = probability[:, :, mid].T / step**3
    states = f"levels {members[0] + 1}–{members[-1] + 1} mean" if len(members) > 1 else f"level {index + 1}"
    return {
        "label": f"Γ {states} · |ψ|² at z = {z:.3f} nm (nm⁻³)",
        "values": section.tolist(),
        "extent_nm": [-half, half, -half, half],
        "z_nm": z,
        "level_indices": members.tolist(),
        "energy_eV": float(gamma.energies[index]),
        "core_weight": float(loc["core_weight"].mean()),
    }


def _diagnostics(
    model: PlaneWaveKane8, path: list[BandSolveResult], spec: SolverSpec, notes: list[str],
) -> dict[str, Any]:
    """Apply the same fixed-basis numerical checks as the Kane CLI."""
    outer, fd = compute_high_k_spurious_weight(
        np.stack([r.eigenvectors for r in path]), model.n_vecs,
        np.stack([r.k_frac for r in path]), model.a_nm, fd_ref_N=8, layout=model.layout,
    )
    high_k = float(max(outer.max(), fd.max()))
    residual = float(np.max([r.residuals for r in path]))
    split = compute_kramers_splitting(path[0].energies)
    residual_limit = max(1e-5, 100 * spec.tol)
    split_limit = 1e-5
    if residual > residual_limit:
        notes.append(f"The maximum residual exceeds the {residual_limit:g} eV limit.")
    if split > split_limit:
        notes.append(f"The Γ Kramers splitting exceeds the {split_limit:g} eV limit.")
    if high_k >= spec.max_spurious_weight_gate:
        notes.append(
            f"The high-k weight reaches {high_k:.2%}, at or above the "
            f"{spec.max_spurious_weight_gate:.0%} limit. Check the plane-wave cutoff."
        )
    return {
        "backend": spec.backend,
        "precision": spec.precision,
        "basis_mode": model.basis_mode,
        "pw_cutoff_M": model.M,
        "n_pw": model.n_pw,
        "hamiltonian_dim": model.dim,
        "grid_n": model.comp_field.field_x.shape[0],
        "equilibrium_residual": float(model.strain_field.diagnostics["equilibrium_residual"]),
        "max_residual_eV": residual,
        "max_kramers_splitting_eV": split,
        "max_outer_weight": float(outer.max()),
        "max_fd_cutoff_weight": float(fd.max()),
        "max_spurious_weight": high_k,
        "residual_limit_eV": residual_limit,
        "kramers_limit_eV": split_limit,
        "spurious_weight_limit": spec.max_spurious_weight_gate,
        "loop2_passed": (
            residual <= residual_limit and split <= split_limit
            and high_k < spec.max_spurious_weight_gate
        ),
    }


def solve_kane(
    params: Mapping[str, Any], progress: Callable[[int, str], None],
) -> dict[str, Any]:
    """Solve the Studio geometry using the 14 nm example's numerical settings."""
    cutoff = params.get("pw_cutoff_M", 4)
    if cutoff not in (2, 3, 4):
        raise ValueError("Studio Kane runs require an integer pw_cutoff_M from 2 to 4.")
    preset = params.get("material_preset", "hgte_cdte_novik_2005")
    if preset not in list_presets():
        raise ValueError("Unknown Kane material_preset.")
    geometry = GeometrySpec(
        morphology=params.get("morphology", "200_cage"),
        a_nm=params.get("a_nm", 14.0),
        xbar=params.get("xbar", 0.25),
        w_inter_nm=params.get("w_inter_nm", 0.6),
        grid_n=48,  # Independent of the lower-resolution 3D preview.
    )
    spec = SolverSpec(
        pw_cutoff_M=int(cutoff), num_bands=16, sigma_eV=0.07, e_window_eV=(-0.25, 0.35),
        precision="c64_ritz128", workers=1, compute_device="cpu",
    )
    k_frac, k_dist, labels = interpolate_k_path(
        [(0, 0, 0), (0.5, 0, 0), (0.5, 0.5, 0), (0.5, 0.5, 0.5), (0, 0, 0)],
        labels=["Γ", "X", "M", "R", "Γ"], points_per_segment=4,
    )
    with threadpool_limits(limits=1):
        progress(5, "Building the 48³ composition grid and Eshelby strain field")
        model = PlaneWaveKane8(
            generate_composition_field(geometry), *get_material_pair(preset),
            M=spec.pw_cutoff_M, ordering=spec.ordering, include_strain=spec.include_strain,
            strain_mode=spec.strain_mode, include_bia=spec.include_bia,
        )
        path = []
        count = len(k_frac) - 1  # The closing Γ is identical to the first point.
        for i, k in enumerate(k_frac[:-1]):
            progress(10 + i * 78 // count, f"Solving wave vector {i + 1}/{count} {labels[i]}".strip())
            path.append(solve_pw_dense_k(
                model, k, num_bands=spec.num_bands, sigma=spec.sigma_eV,
                e_window=spec.e_window_eV, precision=spec.precision,
            ))
        gamma = path[0]
        levels = gamma.energies
        upper = int(np.searchsorted(levels, spec.sigma_eV))
        progress(88, "Checking residuals, Γ doublets and high-k weights")
        notes = []
        diagnostics = _diagnostics(model, path, spec, notes)
        metrics = []
        fermi = spec.sigma_eV
        if 0 < upper < len(levels):
            lo, hi = float(levels[upper - 1]), float(levels[upper])
            fermi = (lo + hi) / 2
            diagnostics["gap_gamma_eV"] = hi - lo
            metrics.append({"label": "Γ gap (70 meV target)", "value": hi - lo, "unit": "eV"})
        else:
            notes.append("The selected Γ levels do not bracket 70 meV. No gap can be reported.")

        progress(91, "Reconstructing the Γ probability density")
        density = _density(model, gamma, min(upper, len(levels) - 1))
        progress(95, "Computing Γ absorption from the analytic velocity operator")
        optics = compute_optical_absorption(
            levels, gamma.eigenvectors, *model.velocity_matrices(k_frac[0]),
            fermi_eV=fermi, cell_volume_nm3=model.a_nm**3,
            polarization=(1.0, 0.0, 0.0), broadening_eV=0.015,
        )

    diagnostics.update(
        sigma_eV=spec.sigma_eV, fermi_eV=fermi,
        n_allowed_transitions=len(optics["transitions"]),
    )
    metrics.extend([
        {"label": "Plane waves", "value": model.n_pw, "unit": ""},
        {"label": "Maximum residual", "value": diagnostics["max_residual_eV"], "unit": "eV"},
        {"label": "High-k weight", "value": 100 * diagnostics["max_spurious_weight"], "unit": "%"},
    ])
    warnings = list(notes)
    notes.extend([
        "The 16 levels nearest 70 meV are sorted independently at each k. "
        "The Γ spacing alone cannot establish a fundamental gap or basis convergence.",
        "Γ-only Kubo–Greenwood absorption uses x polarization at 0 K, 15 meV Gaussian "
        "broadening and refractive index 3.5. Only the selected levels contribute.",
    ])
    if model.basis_mode == "1d_z":
        notes.append("The quantum well uses plane waves along z and continuous in-plane momentum.")
    return {
        "model": "kane8_pw",
        "title": f"HgTe/CdTe · 8-band Kane · {model.comp_field.morphology} · M = {model.M}",
        "metrics": metrics,
        "levels_eV": levels.tolist(),
        "density": density,
        "diagnostics": diagnostics,
        "notes": notes,
        "warnings": warnings,
        "bands": {
            "k_labels": labels, "k_frac": k_frac.tolist(), "k_dist": k_dist.tolist(),
            "energies_eV": [r.energies.tolist() for r in [*path, gamma]],
        },
        "optics": {
            "label": "Γ absorption · x polarization (cm⁻¹)",
            "energy_eV": optics["photon_eV"].tolist(),
            "values": optics["alpha_cm1"].tolist(),
        },
    }
