#!/usr/bin/env python3
"""Example 01 (CPU-first): Continuum 8-Band Kane Strained HgTe/CdTe Quantum-Dot Cage.

Workflow:
1. Loads ``examples/configs/hgte_cdte_14nm_cage.yaml`` into a ``SimulationSpec``.
2. Audits Veprek-Steiger-Witzigmann Burt-Foreman directional ellipticity margins
   (``check_ellipticity``) on both ``HgTe`` core and ``CdTe`` barrier cards.
3. Solves 3D Fourier Khachaturyan-Eshelby anisotropic cubic elasticity
   (``solve_3d_eshelby_strain``) on the 14 nm ``{100}`` cage composition field.
4. Solves the spurious-free 3D plane-wave 8-band Kane Hamiltonian along
   ``Gamma -> X -> M -> R -> Gamma`` via ``solve_k_path`` (mixed-precision
   ``c64_ritz128`` with 1-step ``complex128`` Rayleigh-Ritz polish), verifying
   Kramers degeneracy ``< 1e-11 eV``, eigenresiduals, and high-k outer-shell weight.
5. Evaluates Gamma-point band character, 3D core/interface/wall localization,
   inversion parity, and analytic-velocity Kubo-Greenwood interband absorption.
6. Prints a physics summary table and writes a deterministic JSON artifact.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional, Sequence

for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np

EXAMPLES_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLES_DIR.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import kane3d
from kane3d.geometry.fields import generate_composition_field
from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8
from kane3d.materials.database import check_ellipticity, get_material_pair
from kane3d.mechanics.elasticity import solve_3d_eshelby_strain
from kane3d.observables.optics import (
    compute_optical_absorption,
    compute_spatial_localization,
    project_band_character,
)
from kane3d.schema.spec import SimulationSpec
from kane3d.solvers.pw_solvers import interpolate_k_path, solve_k_path
from kane3d.topology.invariants import (
    compute_high_k_spurious_weight,
    compute_inversion_parity_kane8,
)

DEFAULT_CONFIG_PATH = EXAMPLES_DIR / "configs" / "hgte_cdte_14nm_cage.yaml"
DEFAULT_OUT_JSON = EXAMPLES_DIR / "reference_outputs" / "ex01_kane8_strained_qd.json"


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


def _identify_fundamental_gap_at_gamma(
    energies_k0: np.ndarray,
    eigvecs_k0: np.ndarray,
    n_pw: int,
) -> Dict[str, Any]:
    """Locate VBM/CBM Kramers doublets straddling the midgap window [-0.08, +0.22] eV."""
    char = project_band_character(eigvecs_k0, n_pw)
    best_gap = -1.0
    best_idx = len(energies_k0) // 2 - 1
    for i in range(len(energies_k0) - 1):
        mid = 0.5 * float(energies_k0[i] + energies_k0[i + 1])
        if -0.08 <= mid <= 0.22:
            gap = float(energies_k0[i + 1] - energies_k0[i])
            if gap > best_gap:
                best_gap = gap
                best_idx = i
    vbm = float(energies_k0[best_idx])
    cbm = float(energies_k0[best_idx + 1])
    return {
        "vbm_band_index": int(best_idx),
        "cbm_band_index": int(best_idx + 1),
        "vbm_eV": round(vbm, 8),
        "cbm_eV": round(cbm, 8),
        "direct_gap_eV": round(cbm - vbm, 8),
        "direct_gap_meV": round(1000.0 * (cbm - vbm), 4),
        "vbm_gamma6_weight": round(float(char["gamma6"][best_idx]), 6),
        "cbm_gamma6_weight": round(float(char["gamma6"][best_idx + 1]), 6),
        "vbm_gamma8_hh_weight": round(float(char["gamma8_hh"][best_idx]), 6),
        "cbm_gamma8_hh_weight": round(float(char["gamma8_hh"][best_idx + 1]), 6),
    }


def run_continuum_kane8_example(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    m_cutoff: Optional[int] = None,
    workers: Optional[int] = None,
    out_json: Optional[Path] = DEFAULT_OUT_JSON,
) -> Dict[str, Any]:
    """Execute Example 01 continuum 8-band Kane strained QD workflow and return summary dict."""
    t_total0 = time.perf_counter()
    spec = SimulationSpec.from_file(config_path)
    effective_m = int(spec.solver.pw_cutoff_M if m_cutoff is None else m_cutoff)
    if effective_m < 1:
        raise ValueError(f"--m-cutoff must be >= 1, got {effective_m}.")
    effective_workers = int(spec.solver.workers if workers is None else workers)
    solver_spec = replace(spec.solver, pw_cutoff_M=effective_m, workers=effective_workers)

    # 1. Burt-Foreman directional ellipticity check on both endpoint materials
    core_mat, wall_mat = get_material_pair(spec.material_preset)
    ellipticity_summary: Dict[str, Any] = {}
    for role, mat in (("core", core_mat), ("wall", wall_mat)):
        rep = check_ellipticity(mat, ordering=solver_spec.ordering)
        if not rep.is_elliptic:
            raise AssertionError(
                f"Ellipticity check failed for {mat.name} ({role}): {rep.warnings}"
            )
        ellipticity_summary[role] = {
            "material_name": rep.material_name,
            "is_elliptic": bool(rep.is_elliptic),
            "conduction_curvature_1_plus_2F": round(float(rep.conduction_curvature), 6),
            "axial_hh_margin": round(float(rep.axial_hh_margin), 6),
            "axial_lh_margin": round(float(rep.axial_lh_margin), 6),
            "diag_111_margin": round(float(rep.diag_111_margin), 6),
            "burt_foreman_n_plus": round(float(rep.burt_foreman_n_plus), 6),
            "burt_foreman_n_minus": round(float(rep.burt_foreman_n_minus), 6),
            "min_principal_symbol_eig": round(float(rep.min_principal_symbol_eig), 6),
            "warnings": list(rep.warnings),
        }

    # 2. 3D composition field & 3D Fourier Khachaturyan-Eshelby anisotropic strain
    t_strain0 = time.perf_counter()
    comp_field = generate_composition_field(spec.geometry)
    strain_field = solve_3d_eshelby_strain(
        comp_field.field_x,
        a_nm=spec.geometry.a_nm,
        core_mat=core_mat,
        wall_mat=wall_mat,
        mode=solver_spec.strain_mode if solver_spec.include_strain else "none",
    )
    t_strain_s = time.perf_counter() - t_strain0
    eq_res = float(strain_field.diagnostics.get("equilibrium_residual", 0.0))
    if eq_res >= 1.0e-12:
        raise AssertionError(f"3D Eshelby mechanical equilibrium residual too large: {eq_res:.3e}")

    max_hydro_pct = 100.0 * float(np.max(np.abs(strain_field.trace)))
    max_tet_pct = 100.0 * float(np.max(np.abs(strain_field.biaxial_tetragonal)))
    max_shear_pct = 100.0 * float(strain_field.diagnostics.get("max_abs_shear_strain", 0.0))

    # 3. Spurious-free 3D plane-wave 8-band Kane Hamiltonian & k-path eigensolve
    k_frac, k_dist, k_labels = interpolate_k_path(
        spec.k_path_points,
        spec.k_path_labels,
        points_per_segment=spec.points_per_segment,
    )
    model = PlaneWaveKane8(
        comp_field,
        core_mat,
        wall_mat,
        M=effective_m,
        ordering=solver_spec.ordering,
        include_strain=solver_spec.include_strain,
        strain_mode=solver_spec.strain_mode,
        strain_field=strain_field,
        include_bia=solver_spec.include_bia,
    )
    t_solve0 = time.perf_counter()
    band_res = solve_k_path(model, k_frac, solver_spec, k_labels=k_labels, k_dist=k_dist)
    t_solve_s = time.perf_counter() - t_solve0

    # Verify Kramers degeneracy (< 1e-11 eV), eigenresiduals, and high-k spurious weight
    kramers_split_eV = float(band_res.kramers_max_split)
    max_res_eV = float(np.max(band_res.residuals))
    max_outer_shell_wt = float(np.max(band_res.high_k_weight))
    fd8_spurious_max = max(
        float(
            np.max(
                compute_high_k_spurious_weight(
                    band_res.eigenvectors[i],
                    model.n_vecs,
                    k_frac[i],
                    spec.geometry.a_nm,
                    fd_ref_N=8,
                )[1]
            )
        )
        for i in range(len(k_frac))
    )

    if kramers_split_eV >= 1.0e-11:
        raise AssertionError(
            f"Kramers degeneracy violation: max splitting {kramers_split_eV:.3e} eV >= 1e-11 eV."
        )
    if max_res_eV >= 1.0e-5:
        raise AssertionError(
            f"Eigenresidual gate failed: max ||H v - E v||_2 = {max_res_eV:.3e} eV >= 1e-5 eV."
        )
    if effective_m >= 4 and max_outer_shell_wt >= float(solver_spec.max_spurious_weight_gate):
        raise AssertionError(
            f"Loop-2 high-k outer-shell weight {max_outer_shell_wt:.4f} >= {solver_spec.max_spurious_weight_gate}."
        )

    # 4. Band gap, localization, inversion parity, and Gamma optical absorption
    gamma_gap = _identify_fundamental_gap_at_gamma(
        band_res.energies[0],
        band_res.eigenvectors[0],
        model.n_pw,
    )
    vbm_i = gamma_gap["vbm_band_index"]
    cbm_i = gamma_gap["cbm_band_index"]
    ind_vbm = float(np.max(band_res.energies[:, vbm_i]))
    ind_cbm = float(np.min(band_res.energies[:, cbm_i]))
    indirect_gap_eV = float(ind_cbm - ind_vbm)

    loc_gamma = compute_spatial_localization(
        band_res.eigenvectors[0],
        model.n_vecs,
        comp_field.field_x,
    )
    parity_gamma = compute_inversion_parity_kane8(
        band_res.eigenvectors[0],
        model.n_vecs,
        list(range(vbm_i + 1)),
        k_frac=(0.0, 0.0, 0.0),
    )

    photon_grid = np.linspace(0.05, 0.45, 161, dtype=np.float64)
    fermi_mid = 0.5 * (gamma_gap["vbm_eV"] + gamma_gap["cbm_eV"])
    vx, vy, vz = model.velocity_matrices((0.0, 0.0, 0.0))
    optics = compute_optical_absorption(
        band_res.energies[0],
        band_res.eigenvectors[0],
        vx,
        vy,
        vz,
        fermi_eV=fermi_mid,
        photon_eV_grid=photon_grid,
        broadening_eV=0.015,
        polarization=(1.0, 0.0, 0.0),
        cell_volume_nm3=float(spec.geometry.a_nm) ** 3,
    )
    alpha_arr = np.asarray(optics["alpha_cm1"], dtype=np.float64)
    pk_idx = int(np.argmax(alpha_arr))
    alpha_peak_cm1 = float(alpha_arr[pk_idx])
    alpha_peak_eV = float(photon_grid[pk_idx])

    total_wall_s = time.perf_counter() - t_total0

    summary: Dict[str, Any] = {
        "example_id": "01_continuum_kane8_strained_qd",
        "kane3d_version": kane3d.__version__,
        "config_file": _rel_display_path(config_path),
        "spec_name": spec.name,
        "material_preset": spec.material_preset,
        "geometry": {
            "morphology": spec.geometry.morphology,
            "a_nm": float(spec.geometry.a_nm),
            "xbar_target": float(spec.geometry.xbar),
            "xbar_realized": round(float(np.mean(comp_field.field_x)), 6),
            "w_inter_nm": float(spec.geometry.w_inter_nm),
            "grid_n": int(spec.geometry.grid_n),
        },
        "ellipticity": ellipticity_summary,
        "eshelby_strain_3d": {
            "mode": strain_field.mode,
            "lattice_mismatch_eps_m": round(
                float(strain_field.diagnostics.get("lattice_mismatch_eps_m", 0.0)), 6
            ),
            "zener_anisotropy": round(
                float(strain_field.diagnostics.get("zener_anisotropy", 0.0)), 6
            ),
            "equilibrium_residual": eq_res,
            "max_hydrostatic_trace_pct": round(max_hydro_pct, 4),
            "max_biaxial_tetragonal_pct": round(max_tet_pct, 4),
            "max_shear_strain_pct": round(max_shear_pct, 4),
            "solve_wall_s": round(t_strain_s, 4),
        },
        "plane_wave_kane8": {
            "ordering": solver_spec.ordering,
            "precision": solver_spec.precision,
            "pw_cutoff_M": int(effective_m),
            "n_plane_waves": int(model.n_pw),
            "hamiltonian_dim": int(model.dim),
            "n_k_points": int(len(k_frac)),
            "k_path_vertices": list(spec.k_path_labels),
            "num_bands": int(solver_spec.num_bands),
            "gamma_gap": gamma_gap,
            "indirect_gap_eV": round(indirect_gap_eV, 8),
            "indirect_gap_meV": round(1000.0 * indirect_gap_eV, 4),
            "vbm_localization_core_iface_wall": [
                round(float(loc_gamma["core_weight"][vbm_i]), 6),
                round(float(loc_gamma["interface_weight"][vbm_i]), 6),
                round(float(loc_gamma["wall_weight"][vbm_i]), 6),
            ],
            "cbm_localization_core_iface_wall": [
                round(float(loc_gamma["core_weight"][cbm_i]), 6),
                round(float(loc_gamma["interface_weight"][cbm_i]), 6),
                round(float(loc_gamma["wall_weight"][cbm_i]), 6),
            ],
            "gamma_inversion_parity_delta": int(parity_gamma["delta"]),
            "gamma_alpha_peak_cm1": round(alpha_peak_cm1, 2),
            "gamma_alpha_peak_eV": round(alpha_peak_eV, 6),
            "kramers_max_split_eV": kramers_split_eV,
            "max_residual_eV": max_res_eV,
            "max_outer_shell_high_k_weight": round(max_outer_shell_wt, 6),
            "max_fd8_spurious_weight": round(fd8_spurious_max, 6),
            "kramers_degeneracy_verified_lt_1e11_eV": bool(kramers_split_eV < 1.0e-11),
            "solve_wall_s": round(t_solve_s, 4),
        },
        "total_wall_s": round(total_wall_s, 4),
    }

    print("=" * 78)
    print("kane3d Example 01 — Continuum 8-Band Kane Strained 14 nm HgTe/CdTe {100} Cage")
    print("=" * 78)
    print(f"  Config YAML                : {_rel_display_path(config_path)}")
    print(
        f"  Burt-Foreman ellipticity   : core={core_mat.name} (min_eig={ellipticity_summary['core']['min_principal_symbol_eig']:.3f}), "
        f"wall={wall_mat.name} (min_eig={ellipticity_summary['wall']['min_principal_symbol_eig']:.3f})"
    )
    print(
        f"  3D Eshelby strain ({spec.geometry.grid_n}^3)  : max|Tr(eps)|={max_hydro_pct:.3f}%, "
        f"max|eps_tet|={max_tet_pct:.3f}%, div(sigma) res={eq_res:.2e}"
    )
    print(
        f"  Plane-wave basis           : M={effective_m} -> N_pw={model.n_pw}, dim={model.dim} "
        f"({len(k_frac)} k-pts along {'-'.join(spec.k_path_labels)})"
    )
    print(
        f"  Fundamental gap            : E_g(Gamma)={gamma_gap['direct_gap_meV']:.2f} meV, "
        f"E_g(indirect)={1000.0 * indirect_gap_eV:.2f} meV"
    )
    print(
        f"  Gamma core localization    : VBM={100.0 * loc_gamma['core_weight'][vbm_i]:.1f}% core, "
        f"CBM={100.0 * loc_gamma['core_weight'][cbm_i]:.1f}% core | parity delta={parity_gamma['delta']}"
    )
    print(
        f"  Gamma optical absorption   : alpha_peak={alpha_peak_cm1:,.1f} cm^-1 @ {1000.0 * alpha_peak_eV:.1f} meV"
    )
    print(
        f"  Numerical gates            : Kramers split={kramers_split_eV:.2e} eV (<1e-11), "
        f"max_res={max_res_eV:.2e} eV, outer-k={100.0 * max_outer_shell_wt:.2f}%"
    )
    print(f"  Wall-clock runtime         : {total_wall_s:.2f} s")
    if out_json is not None:
        _atomic_write_json(out_json, summary)
        print(f"  Wrote JSON summary         : {_rel_display_path(out_json)}")
    print("=" * 78)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to declarative YAML/JSON SimulationSpec (default: examples/configs/hgte_cdte_14nm_cage.yaml).",
    )
    parser.add_argument(
        "--m-cutoff",
        type=int,
        default=None,
        help="Override spherical plane-wave cutoff ||n|| <= M (default: value in YAML config, M=4).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Override k-point worker count (0 = auto-select physical cores).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help="Output JSON summary path (default: examples/reference_outputs/ex01_kane8_strained_qd.json).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_continuum_kane8_example(
        config_path=args.config,
        m_cutoff=args.m_cutoff,
        workers=args.workers,
        out_json=args.out_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
