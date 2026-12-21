"""Command-line interface for kane3d.

Subcommands
-----------
- ``kane3d run <spec.yaml|json> [--out DIR]``
- ``kane3d benchmark [--M 3|4] [--strain/--no-strain] [--precision ...] [--out DIR]``
- ``kane3d audit <bundle_dir>``
- ``kane3d presets``
- ``kane3d ui [--port 8501] [--host localhost]``
- ``kane3d studio [--host 127.0.0.1] [--port 8502] [--device auto|cpu|cuda:N] [--print-limits-only]``
- ``kane3d energy-diagram --config <yaml_path> --out-dir <dir> [--json]``
- ``kane3d predict-superlattice [--spec <yaml|json>] [--material HgTe|PbSe|PbS] [--out-json <path>] [--json]``
- ``kane3d audit-literature [--input <literature_20_extracted.json>] [--out-json <path>] [--handoff-json <path>] [--json]``

All heavy physics/solver modules are imported lazily inside each subcommand so
lightweight commands (``presets``, ``audit``) start instantaneously and the CLI
stays cleanly decoupled across package layers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _port_int(raw: str) -> int:
    """Parse a TCP port, rejecting values outside the 0..65535 range."""
    try:
        port = int(raw)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("port must be an integer in 0..65535") from None
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be an integer in 0..65535")
    return port


def _cmd_presets(args: argparse.Namespace) -> int:
    from kane3d.materials.database import (
        check_ellipticity,
        get_material_pair,
        list_presets,
    )

    ordering = getattr(args, "ordering", "burt_foreman")
    print(f"kane3d Built-In Material Presets & Ellipticity Audit (ordering={ordering})")
    print("=" * 108)
    header = (
        f"{'Preset':<26} {'Mat':<5} {'Eg(eV)':>7} {'Ev(eV)':>7} {'DSO':>5} "
        f"{'Ep':>5} {'1+2F':>6} {'g1-2g2':>7} {'g1-2g3':>7} {'MinEig':>7} {'Elliptic':<8}"
    )
    print(header)
    print("-" * 108)

    all_ok = True
    for preset_name in list_presets():
        core, wall = get_material_pair(preset_name)
        for role, mat in (("core", core), ("wall", wall)):
            rep = check_ellipticity(mat, ordering=ordering)
            all_ok = all_ok and rep.is_elliptic
            status = "PASS" if rep.is_elliptic else "FAIL"
            label = preset_name if role == "core" else ""
            print(
                f"{label:<26} {mat.name:<5} {mat.eg_eV:>7.3f} {mat.ev_eV:>7.3f} "
                f"{mat.delta_so_eV:>5.2f} {mat.ep_eV:>5.1f} "
                f"{rep.conduction_curvature:>6.2f} {rep.axial_hh_margin:>7.2f} "
                f"{rep.diag_111_margin:>7.2f} {rep.min_principal_symbol_eig:>7.2f} "
                f"{status:<8}"
            )
            if rep.warnings:
                for w in rep.warnings:
                    print(f"    WARNING: {w}")
        print(f"  Provenance: {core.source}  [DOI: {core.doi}]")
        print("-" * 108)

    return 0 if all_ok else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    from kane3d.io.bundle import audit_run_bundle

    report = audit_run_bundle(args.bundle_dir)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        print(f"kane3d Run Bundle Audit: {report['bundle_dir']}  [{status}]")
        print("-" * 72)
        print(f"  arrays.npz SHA-256 : {'PASS' if report['arrays_sha256_ok'] else 'FAIL'}")
        print(f"  manifest   SHA-256 : {'PASS' if report['manifest_sha256_ok'] else 'FAIL'}")
        checks = report.get("checks", {})
        res_c = checks.get("residual", {})
        kr_c = checks.get("kramers", {})
        sp_c = checks.get("spurious_weight", {})
        if res_c.get("value") is not None:
            print(
                f"  Loop-2 residual    : {res_c['value']:.3e} <= {res_c['limit']:.3e} "
                f"[{'PASS' if res_c['passed'] else 'FAIL'}]"
            )
        if kr_c.get("value_eV") is not None:
            print(
                f"  Loop-2 Kramers     : {kr_c['value_eV']:.3e} eV <= {kr_c['limit_eV']:.3e} eV "
                f"[{'PASS' if kr_c['passed'] else 'FAIL'}]"
            )
        if sp_c.get("value") is not None:
            print(
                f"  Loop-2 high-k      : {100.0 * sp_c['value']:.3f}% < {100.0 * sp_c['limit']:.2f}% "
                f"[{'PASS' if sp_c['passed'] else 'FAIL'}]"
            )
        if report["failures"]:
            print("  Failures:")
            for msg in report["failures"]:
                print(f"    - {msg}")
    return 0 if report["passed"] else 1


def _execute_simulation(spec: Any, out_dir: Optional[str] = None) -> Dict[str, Any]:
    """Run a SimulationSpec end-to-end with lazy backend imports."""
    from kane3d.geometry.fields import generate_composition_field
    from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8
    from kane3d.io.bundle import audit_run_bundle, save_run_bundle
    from kane3d.materials.database import get_material_pair
    from kane3d.observables.optics import (
        compute_dos,
        compute_optical_absorption,
        compute_spatial_localization,
        project_band_character,
    )
    from kane3d.solvers.pw_solvers import interpolate_k_path, solve_k_path
    from kane3d.topology.invariants import (
        compute_high_k_spurious_weight,
        compute_inversion_parity_kane8,
        compute_kramers_splitting,
    )

    t_start = time.perf_counter()
    core_mat, wall_mat = get_material_pair(spec.material_preset)
    comp_field = generate_composition_field(spec.geometry)

    t_build0 = time.perf_counter()
    model = PlaneWaveKane8(
        comp_field=comp_field,
        core_mat=core_mat,
        wall_mat=wall_mat,
        M=spec.solver.pw_cutoff_M,
        ordering=spec.solver.ordering,
        include_strain=spec.solver.include_strain,
        strain_mode=spec.solver.strain_mode,
        include_bia=spec.solver.include_bia,
    )
    t_build = time.perf_counter() - t_build0

    k_frac, k_dist, k_labels = interpolate_k_path(
        spec.k_path_points,
        labels=spec.k_path_labels,
        points_per_segment=spec.points_per_segment,
    )

    solve_res = solve_k_path(
        model,
        k_frac,
        spec.solver,
        k_labels=k_labels,
        k_dist=k_dist,
    )

    energies = solve_res.energies
    eigvecs = solve_res.eigenvectors
    n_k = energies.shape[0]

    # Observables & Loop-2 diagnostics
    band_char = project_band_character(eigvecs, model.n_pw, layout=model.layout)
    outer_w, fd_w = compute_high_k_spurious_weight(
        eigvecs,
        model.n_vecs,
        k_frac,
        model.a_nm,
        fd_ref_N=8,
        layout=model.layout,
    )
    max_outer = float(np.nanmax(outer_w)) if outer_w.size else 0.0
    max_fd = float(np.nanmax(fd_w)) if fd_w.size else 0.0
    max_spurious = max(max_outer, max_fd)
    max_res = float(np.nanmax(solve_res.residuals)) if solve_res.residuals.size else 0.0
    kramers_split = compute_kramers_splitting(energies[0]) if n_k > 0 else 0.0

    # Estimate VBM / CBM around sigma_eV at Gamma (index 0) and globally
    sigma = float(spec.solver.sigma_eV)
    e0 = energies[0][np.isfinite(energies[0])]
    below0 = e0[e0 < sigma]
    above0 = e0[e0 >= sigma]
    vbm_gamma = float(np.max(below0)) if below0.size else None
    cbm_gamma = float(np.min(above0)) if above0.size else None
    gap_gamma = (cbm_gamma - vbm_gamma) if (vbm_gamma is not None and cbm_gamma is not None) else None

    # Spatial localization at index 0
    loc0 = compute_spatial_localization(
        eigvecs[0],
        model.n_vecs,
        comp_field.field_x,
        layout=model.layout,
    )

    arrays_dict: Dict[str, np.ndarray] = {
        "energies_eV": energies,
        "k_frac": k_frac,
        "k_dist": k_dist,
        "residuals": solve_res.residuals,
        "n_vecs": model.n_vecs,
        "gamma6": band_char["gamma6"],
        "gamma8_hh": band_char["gamma8_hh"],
        "gamma8_lh": band_char["gamma8_lh"],
        "gamma8": band_char["gamma8"],
        "gamma7": band_char["gamma7"],
        "outer_shell_weight": outer_w,
        "fd8_cutoff_weight": fd_w,
        "core_weight_k0": loc0["core_weight"],
        "interface_weight_k0": loc0["interface_weight"],
        "wall_weight_k0": loc0["wall_weight"],
        "ipr_k0": loc0["ipr"],
        "localization_volume_fraction_k0": loc0["localization_volume_fraction"],
    }

    # DOS across resolved energy window
    valid_e = energies[np.isfinite(energies)]
    if valid_e.size > 0:
        e_grid = np.linspace(float(np.min(valid_e)) - 0.05, float(np.max(valid_e)) + 0.05, 250)
        dos_vals = compute_dos(valid_e.reshape(-1), e_grid, broadening_eV=0.01)
        arrays_dict["dos_energy_eV"] = e_grid
        arrays_dict["dos_eV_inv"] = dos_vals

    optics_summary: Optional[Dict[str, Any]] = None
    if spec.compute_optics and e0.size >= 2:
        vx, vy, vz = model.velocity_matrices(k_frac[0])
        fermi = (
            0.5 * (vbm_gamma + cbm_gamma)
            if (vbm_gamma is not None and cbm_gamma is not None)
            else sigma
        )
        n_valid0 = int(np.sum(np.isfinite(energies[0])))
        opt = compute_optical_absorption(
            energies[0, :n_valid0],
            eigvecs[0, :, :n_valid0],
            vx,
            vy,
            vz,
            fermi_eV=fermi,
            cell_volume_nm3=model.a_nm**3,
        )
        arrays_dict["optics_photon_eV"] = opt["photon_eV"]
        arrays_dict["optics_sigma_re_S_m"] = opt["sigma_re_S_m"]
        arrays_dict["optics_alpha_cm1"] = opt["alpha_cm1"]
        optics_summary = {
            "fermi_eV": float(fermi),
            "max_alpha_cm1": float(np.max(opt["alpha_cm1"])),
            "n_allowed_transitions": len(opt["transitions"]),
            "lowest_transition_eV": (
                opt["transitions"][0]["transition_eV"] if opt["transitions"] else None
            ),
        }

    topology_summary: Optional[Dict[str, Any]] = None
    if spec.compute_topology and np.allclose(k_frac[0], 0.0, atol=1e-12):
        occ_gamma = np.flatnonzero(energies[0] < sigma)
        if occ_gamma.size >= 2 and (occ_gamma.size % 2 == 0):
            par = compute_inversion_parity_kane8(
                eigvecs[0],
                model.n_vecs,
                occ_gamma,
                layout=model.layout,
            )
            topology_summary = {
                "gamma_occupied_window_states": int(occ_gamma.size),
                "gamma_delta": int(par["delta"]),
                "gamma_inversion_error": float(par["inversion_error"]),
                "gamma_pair_parities": par["pair_parities"].tolist(),
            }

    total_s = time.perf_counter() - t_start
    spurious_gate = float(spec.solver.max_spurious_weight_gate)
    base_res = 1e-5 if spec.solver.precision == "c64_ritz128" else 1e-6
    res_gate = max(base_res, 100.0 * float(spec.solver.tol))
    gate_passed = (
        (max_res <= res_gate)
        and (kramers_split <= 1e-5)
        and (max_spurious < spurious_gate)
    )
    gate_report = {
        "max_residual": max_res,
        "max_kramers_splitting_eV": kramers_split,
        "max_outer_weight": max_outer,
        "max_fd_cutoff_weight": max_fd,
        "max_spurious_weight": max_spurious,
        "thresholds": {
            "max_residual": res_gate,
            "max_kramers_splitting_eV": 1e-5,
            "max_spurious_weight": spurious_gate,
        },
        "passed": bool(gate_passed),
    }

    result_dict: Dict[str, Any] = {
        "name": spec.name,
        "n_pw": model.n_pw,
        "hamiltonian_dim": model.dim,
        "n_k": n_k,
        "k_labels": k_labels,
        "vbm_gamma_eV": vbm_gamma,
        "cbm_gamma_eV": cbm_gamma,
        "gap_gamma_eV": gap_gamma,
        "max_residual": max_res,
        "max_kramers_splitting_eV": kramers_split,
        "max_outer_weight": max_outer,
        "max_fd_cutoff_weight": max_fd,
        "max_spurious_weight": max_spurious,
        "optics": optics_summary,
        "topology": topology_summary,
        "timing": {
            "setup_s": t_build,
            "solve_s": solve_res.timing_s,
            "total_s": total_s,
        },
        "solver_info": solve_res.solver_info,
    }

    dest = out_dir if out_dir is not None else spec.output_dir
    bundle_audit = None
    if dest:
        save_run_bundle(
            dest,
            spec=spec,
            result_dict=result_dict,
            arrays_dict=arrays_dict,
            gate_report=gate_report,
        )
        bundle_audit = audit_run_bundle(dest)

    return {
        "result": result_dict,
        "gate_report": gate_report,
        "bundle_dir": str(dest) if dest else None,
        "bundle_audit": bundle_audit,
    }


def _print_run_summary(summary: Dict[str, Any]) -> None:
    res = summary["result"]
    gate = summary["gate_report"]
    timing = res["timing"]
    print(f"kane3d Run Complete: {res['name']}")
    print("=" * 72)
    print(f"  Basis / Dim        : {res['n_pw']} PWs -> dim = {res['hamiltonian_dim']}  (n_k = {res['n_k']})")
    if res["gap_gamma_eV"] is not None:
        print(
            f"  Gamma Gap          : {res['gap_gamma_eV']:.5f} eV "
            f"(VBM = {res['vbm_gamma_eV']:+.5f} eV, CBM = {res['cbm_gamma_eV']:+.5f} eV)"
        )
    print(
        f"  Timing             : setup={timing['setup_s']:.3f}s, "
        f"solve={timing['solve_s']:.3f}s, total={timing['total_s']:.3f}s"
    )
    print(
        f"  Loop-2 Gates       : residual={gate['max_residual']:.2e}, "
        f"Kramers={gate['max_kramers_splitting_eV']:.2e} eV, "
        f"high-k={100.0 * gate['max_spurious_weight']:.3f}% "
        f"[{'PASS' if gate['passed'] else 'FAIL'}]"
    )
    if res.get("optics"):
        opt = res["optics"]
        print(
            f"  Optics (Gamma)     : max alpha={opt['max_alpha_cm1']:.1f} cm^-1, "
            f"n_trans={opt['n_allowed_transitions']}, "
            f"lowest={opt['lowest_transition_eV']:.4f} eV"
            if opt["lowest_transition_eV"] is not None
            else f"  Optics (Gamma)     : max alpha={opt['max_alpha_cm1']:.1f} cm^-1"
        )
    if summary.get("bundle_dir"):
        aud = summary.get("bundle_audit") or {}
        print(
            f"  Bundle Saved       : {summary['bundle_dir']} "
            f"(audit={'PASS' if aud.get('passed') else 'FAIL'})"
        )


def _cmd_run(args: argparse.Namespace) -> int:
    from kane3d.schema.spec import SimulationSpec

    spec = SimulationSpec.from_file(args.spec)
    summary = _execute_simulation(spec, out_dir=args.out)
    _print_run_summary(summary)
    return 0 if summary["gate_report"]["passed"] else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from kane3d.schema.spec import GeometrySpec, SimulationSpec, SolverSpec

    strain_on = bool(args.strain)
    spec = SimulationSpec(
        name=f"benchmark_14nm_cage_M{args.M}_{'strained' if strain_on else 'unstrained'}",
        material_preset="hgte_cdte_novik_2005",
        geometry=GeometrySpec(
            morphology="200_cage",
            a_nm=14.0,
            xbar=0.25,
            w_inter_nm=0.6,
            lam=1.0,
            grid_n=48,
        ),
        solver=SolverSpec(
            backend="kane8_pw",
            ordering="burt_foreman",
            include_strain=strain_on,
            strain_mode="eshelby_3d" if strain_on else "none",
            include_bia=False,
            pw_cutoff_M=int(args.M),
            num_bands=16,
            sigma_eV=0.07,
            e_window_eV=(-0.25, 0.35),
            precision=args.precision,
            workers=0,
            tol=1e-8,
            max_spurious_weight_gate=0.02,
        ),
        k_path_labels=["G", "X", "M"],
        k_path_points=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]],
        points_per_segment=3,
        compute_optics=True,
        compute_topology=True,
        output_dir=args.out,
    )
    summary = _execute_simulation(spec, out_dir=args.out)
    _print_run_summary(summary)
    return 0 if summary["gate_report"]["passed"] else 1


def _result_value(result: Any, key: str, default: Any = None) -> Any:
    """Read a summary field from either a mapping or a result object."""
    if isinstance(result, dict):
        return result.get(key, default)
    return getattr(result, key, default)


def _energy_diagram_count_matches(result: Any) -> List[bool]:
    """Collect window-count certificates without importing solver classes."""
    matches: List[bool] = []
    seen: set[int] = set()

    def visit(value: Any) -> None:
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, dict):
            if "count_match" in value:
                matches.append(bool(value["count_match"]))
            for nested in value.values():
                visit(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                visit(nested)
        elif hasattr(value, "__dict__"):
            if hasattr(value, "count_match"):
                matches.append(bool(value.count_match))
            visit(vars(value))

    visit(result)
    return matches


def _energy_diagram_artifact_paths(result: Any) -> List[str]:
    """Collect exported artifact paths from nested solver summaries."""
    paths: List[str] = []
    seen: set[int] = set()

    def add_paths(key: str, value: Any) -> None:
        label = key.lower()
        is_artifact = "solver_path" not in label and any(
            marker in label
            for marker in ("path", "artifact", "file", "out_dir", "export", "json", "csv", "png", "svg", "pdf", "yaml")
        )
        if is_artifact:
            values = value if isinstance(value, (list, tuple)) else [value]
            paths.extend(str(item) for item in values if isinstance(item, (str, Path)))

    def visit(value: Any) -> None:
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, dict):
            for key, nested in value.items():
                add_paths(key, nested)
                visit(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                visit(nested)
        elif hasattr(value, "__dict__"):
            for key, nested in vars(value).items():
                add_paths(key, nested)
            visit(vars(value))

    visit(result)
    return list(dict.fromkeys(paths))


def _cmd_energy_diagram(args: argparse.Namespace) -> int:
    from kane3d.solvers.energy_diagram_mvp import run_energy_diagram_mvp

    try:
        res = run_energy_diagram_mvp(args.config, out_dir=args.out_dir)
    except (ValueError, FileNotFoundError) as exc:
        print(f"kane3d energy-diagram error: {exc}", file=sys.stderr)
        return 2

    count_matches = _energy_diagram_count_matches(res)
    certified = bool(count_matches) and all(count_matches)
    payload = res.to_dict() if hasattr(res, "to_dict") and callable(res.to_dict) else None
    solver_path = (
        payload.get("metadata", {}).get("solver", {}).get("periodic_path")
        if isinstance(payload, dict)
        else None
    ) or _result_value(res, "solver_path", "unknown")
    if solver_path == "unknown" and isinstance(payload, dict):
        wc = payload.get("window_certificates") or []
        if wc and isinstance(wc[0], dict):
            solver_path = wc[0].get("solver_path", "unknown")
    if args.json:
        print(json.dumps(payload if payload is not None else res, indent=2, sort_keys=True, default=str))
    else:
        print("kane3d Energy Diagram Complete")
        print("=" * 72)
        print(f"  gap_status       : {_result_value(res, 'gap_status', 'unknown')}")
        print(f"  indirect_gap_eV  : {_result_value(res, 'indirect_gap_eV')}")
        print(f"  direct_gap_eV    : {_result_value(res, 'direct_gap_eV')}")
        print(f"  solver_path      : {solver_path}")
        print(f"  certified        : {certified}")
        artifact_paths = _energy_diagram_artifact_paths(res)
        if artifact_paths:
            print("  exported artifacts:")
            for path in artifact_paths:
                print(f"    - {path}")
    return 0 if certified else 1


def _cmd_predict_superlattice(args: argparse.Namespace) -> int:
    from kane3d.solvers.cqd_superlattice_transport import (
        SuperlatticeQualitySpec,
        solve_cqd_superlattice_transport,
    )

    try:
        if args.spec is not None:
            base_dict = SuperlatticeQualitySpec.from_file(args.spec).to_dict()
        else:
            base_dict = {}

        override_map = {
            "material": args.material,
            "lattice_topology": args.topology,
            "core_diameter_nm": args.core_diameter_nm,
            "size_polydispersity_frac": args.polydispersity,
            "neck_diameter_nm": args.neck_diameter_nm,
            "ligand_length_nm": args.ligand_length_nm,
            "ligand_barrier_eV": args.ligand_barrier_ev,
            "broken_neck_fraction": args.broken_neck_fraction,
            "neck_width_disorder_frac": args.neck_disorder,
            "trap_density_cm3": args.trap_density_cm3,
            "trap_depth_from_cbm_frac": args.trap_depth_frac,
            "doping_cm3": args.doping_cm3,
            "kappa_matrix": args.kappa_matrix,
            "temperature_K": args.temperature_k,
            "scattering_time_fs": args.scattering_time_fs,
            "n_disorder_realizations": args.realizations,
            "n_k_twist": args.n_k_twist,
            "seed": args.seed,
        }
        for key, val in override_map.items():
            if val is not None:
                base_dict[key] = val
        if args.supercell is not None:
            base_dict["supercell_shape"] = tuple(int(x) for x in args.supercell)

        spec = SuperlatticeQualitySpec.from_dict(base_dict)
        report = solve_cqd_superlattice_transport(spec)
    except (ValueError, OSError, FileNotFoundError) as exc:
        print(f"kane3d predict-superlattice error: {exc}", file=sys.stderr)
        return 2

    handoff = report.to_cqd_ir_sim_handoff()
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if args.handoff_json:
        ho_p = Path(args.handoff_json)
        ho_p.parent.mkdir(parents=True, exist_ok=True)
        ho_p.write_text(
            json.dumps(handoff, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    if args.json:
        print(json.dumps(handoff, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(
            f"kane3d CQD Superlattice Prediction: {spec.material} ({spec.lattice_topology})"
        )
        print("=" * 76)
        print(
            f"  Geometry           : D={spec.core_diameter_nm:.2f} nm, "
            f"neck={spec.neck_diameter_nm:.2f} nm, pitch={report.pitch_nm:.3f} nm, "
            f"f_dot={report.dot_packing_fraction:.3f}"
        )
        print(
            f"  Band Structure     : Eg_eff={report.effective_gap_eV:.4f} eV "
            f"(Wc={1e3*report.conduction_miniband_width_eV:.1f} meV, "
            f"Wv={1e3*report.valence_miniband_width_eV:.1f} meV, "
            f"EF={report.fermi_level_eV:+.4f} eV)"
        )
        print(
            f"  Transport Regime   : {report.transport_regime} "
            f"(mu_eff={report.effective_mobility_cm2_Vs:.4g} cm^2/Vs, "
            f"sigma_DC={report.dc_conductivity_S_m:.4g} S/m, "
            f"theta_trap={report.trap_drift_factor:.3g})"
        )
        print(
            f"  IR Optoelectronics : lambda_c={report.cutoff_wavelength_um:.3f} um "
            f"(E50={report.cutoff_energy_50pct_eV:.4f} eV), "
            f"alpha_peak={report.peak_absorption_cm1:.1f} cm^-1, "
            f"E_U={report.urbach_energy_meV:.2f} meV"
        )
        print(
            f"  Conservation Gates : Peierls f-sum rel_err={report.peierls_f_sum.rel_err:.2e} "
            f"[{'PASS' if report.peierls_f_sum.passed else 'FAIL'}], "
            f"||H-H^H||={report.max_hermiticity_err_H_eV:.2e} eV"
        )
    return 0 if report.peierls_f_sum.passed else 1


def _cmd_audit_literature(args: argparse.Namespace) -> int:
    from kane3d.solvers.literature_envelope_audit import (
        load_literature_records,
        run_literature_audit_suite,
    )

    input_path = args.input or args.input_positional
    if not input_path:
        input_path = "benchmarks/results/quality_maps_and_audit/literature_20_extracted.json"

    try:
        records = load_literature_records(input_path)
        if args.paper_id:
            wanted = {p.strip() for p in args.paper_id}
            records = [r for r in records if r.paper_id in wanted]
            if not records:
                raise ValueError(f"No matching paper_id in {sorted(wanted)}")
        suite = run_literature_audit_suite(
            records,
            handoff_out_path=args.handoff_json,
            report_out_path=args.out_json,
        )
    except (ValueError, OSError, FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
        print(f"kane3d audit-literature error: {exc}", file=sys.stderr)
        return 2

    report = suite["report"]
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(
            f"kane3d Anti-Hero Literature Envelope Audit ({report['paper_count']} papers)  "
            f"[Monotonicity={'PASS' if report['all_envelopes_monotonic'] else 'FAIL'}]"
        )
        print("=" * 112)
        counts = report["classification_counts"]
        for cls_name, cnt in counts.items():
            print(f"  {cls_name:<38} : {cnt}")
        det_counts = report.get("detector_classification_counts") or {}
        active_det = {k: v for k, v in det_counts.items() if k != "NOT_A_DETECTOR_CLAIM" and v > 0}
        if active_det:
            print("-" * 112)
            for d_name, cnt in active_det.items():
                print(f"  [Detector] {d_name:<27} : {cnt}")
        print("-" * 112)
        hdr = (
            f"{'ID':<4} {'Year':>4} {'Mat':<5} {'Category':<23} "
            f"{'mu_rep':>8} {'[pess, nom, clean]':>26} {'D*_rep':>10} {'Verdict / Detector'}"
        )
        print(hdr)
        print("-" * 112)
        for row in report["summary_table"]:
            mu_r = f"{row['reported_mobility_cm2_Vs']:.3g}" if row["reported_mobility_cm2_Vs"] is not None else "-"
            if row["nominal_mobility_cm2_Vs"] is not None:
                env_s = (
                    f"[{row['pessimistic_mobility_cm2_Vs']:.2g}, "
                    f"{row['nominal_mobility_cm2_Vs']:.2g}, "
                    f"{row['clean_ceiling_mobility_cm2_Vs']:.3g}]"
                )
            else:
                env_s = "-"
            ds_r = f"{row['reported_d_star_jones']:.2e}" if row["reported_d_star_jones"] is not None else "-"
            det_cls = row.get("detector_classification")
            verdict_str = (
                f"{row['classification']} [{det_cls}]"
                if (det_cls and det_cls != "NOT_A_DETECTOR_CLAIM")
                else row["classification"]
            )
            print(
                f"{row['paper_id']:<4} {row['year']:>4} {row['material']:<5} {row['category']:<23} "
                f"{mu_r:>8} {env_s:>26} {ds_r:>10} {verdict_str}"
            )
        if args.out_json:
            print(f"\n  Audit report saved : {args.out_json}")
        if args.handoff_json:
            print(f"  Handoff batch saved: {args.handoff_json}")

    return 0 if bool(report["all_envelopes_monotonic"]) else 1


def _cmd_ui(args: argparse.Namespace) -> int:
    import importlib.util
    import subprocess

    missing = [pkg for pkg in ("streamlit", "plotly") if importlib.util.find_spec(pkg) is None]
    if missing:
        print(
            "kane3d ui requires optional web dependencies "
            f"({', '.join(missing)} not installed).\n"
            "Install them with:\n"
            "  pip install 'kane3d[web]'\n"
            "  # or with uv:\n"
            "  uv pip install -e '.[web]'",
            file=sys.stderr,
        )
        return 2

    app_path = Path(__file__).resolve().parent.parent / "web" / "app.py"
    if not app_path.is_file():
        print(f"kane3d ui error: web app entrypoint not found at {app_path}", file=sys.stderr)
        return 2

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(int(args.port)),
        "--server.address",
        str(args.host),
    ]
    if getattr(args, "headless", False):
        cmd.extend(["--server.headless", "true"])
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


def _cmd_studio(args: argparse.Namespace) -> int:
    from kane3d.web.studio_server import main as studio_server_main

    argv = [f"--host={args.host}", f"--port={args.port}", f"--device={args.device}"]
    if args.print_limits_only:
        argv.append("--print-limits-only")
    return int(studio_server_main(argv))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kane3d",
        description=(
            "kane3d: Spurious-free 3D 8-band Kane k·p (Burt-Foreman + 3D Pikus-Bir strain) "
            "and atomistic tight-binding engine."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # kane3d run <spec.yaml|json> [--out DIR]
    p_run = sub.add_parser("run", help="Run a declarative YAML/JSON simulation spec.")
    p_run.add_argument("spec", type=str, help="Path to YAML or JSON SimulationSpec file.")
    p_run.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output directory override for SHA-256 run bundle.",
    )
    p_run.set_defaults(func=_cmd_run)

    # kane3d benchmark [--M 3|4] [--strain/--no-strain]
    p_bench = sub.add_parser(
        "benchmark",
        help="Run the 14 nm {100} HgTe/CdTe cage Burt-Foreman benchmark.",
    )
    p_bench.add_argument(
        "--M",
        type=int,
        choices=(3, 4),
        default=4,
        help="Spherical plane-wave cutoff M (3 => 123 PWs, 4 => 257 PWs; default 4).",
    )
    p_bench.add_argument(
        "--strain",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable 3D Eshelby Pikus-Bir strain coupling (default: --strain).",
    )
    p_bench.add_argument(
        "--precision",
        type=str,
        choices=("c64_ritz128", "c128"),
        default="c64_ritz128",
        help="Dense eigensolver precision mode (default: c64_ritz128).",
    )
    p_bench.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output directory for saving a verified benchmark bundle.",
    )
    p_bench.set_defaults(func=_cmd_benchmark)

    # kane3d audit <bundle_dir>
    p_audit = sub.add_parser(
        "audit",
        help="Audit SHA-256 checksums and Loop-2 numerical gates of a saved run bundle.",
    )
    p_audit.add_argument("bundle_dir", type=str, help="Path to saved kane3d run bundle directory.")
    p_audit.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON audit report.",
    )
    p_audit.set_defaults(func=_cmd_audit)

    # kane3d presets
    p_presets = sub.add_parser(
        "presets",
        help="Print built-in DOI-cited material presets and Veprek-Steiger-Witzigmann ellipticity audit.",
    )
    p_presets.add_argument(
        "--ordering",
        type=str,
        choices=("burt_foreman", "symmetric"),
        default="burt_foreman",
        help="Operator ordering for Burt-Foreman coercivity audit (default: burt_foreman).",
    )
    p_presets.set_defaults(func=_cmd_presets)

    # kane3d ui [--port 8501] [--host localhost]
    p_ui = sub.add_parser(
        "ui",
        help="Launch the interactive bilingual (EN/中文) Streamlit + Plotly web workbench.",
    )
    p_ui.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Port for the Streamlit server (default: 8501).",
    )
    p_ui.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Bind address for the Streamlit server (default: localhost).",
    )
    p_ui.add_argument(
        "--headless",
        action="store_true",
        help="Run Streamlit in headless mode without auto-opening a browser window.",
    )
    p_ui.set_defaults(func=_cmd_ui)

    # kane3d studio [--host 127.0.0.1] [--port 8502] [--device auto|cpu|cuda:N]
    p_studio = sub.add_parser(
        "studio",
        help="Launch the local Studio HTTP server and hardware governor API.",
        description="Launch the local Studio HTTP server and hardware governor API.",
    )
    p_studio.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind address for the Studio server (default: 127.0.0.1).",
    )
    p_studio.add_argument(
        "--port",
        type=_port_int,
        default=8502,
        help="Port for the Studio server, in 0..65535 (default: 8502).",
    )
    p_studio.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto|cpu|cuda:N (default: auto).",
    )
    p_studio.add_argument(
        "--print-limits-only",
        action="store_true",
        help="Print probed hardware and simulation budget limits as JSON and exit.",
    )
    p_studio.set_defaults(func=_cmd_studio)

    # kane3d energy-diagram --config <yaml_path> --out-dir <dir> [--json]
    p_energy = sub.add_parser(
        "energy-diagram",
        help="Compute and export a certified band-energy diagram.",
    )
    p_energy.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the energy-diagram YAML configuration.",
    )
    p_energy.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Directory for exported energy-diagram artifacts.",
    )
    p_energy.add_argument(
        "--json",
        action="store_true",
        help="Emit the structured solver result as JSON.",
    )
    p_energy.set_defaults(func=_cmd_energy_diagram)

    # kane3d predict-superlattice [--spec <yaml|json>] [--material ...] [--json]
    p_cqd = sub.add_parser(
        "predict-superlattice",
        help="Predict disordered CQD superlattice DC electrical transport, IR absorption, and device handoff.",
    )
    p_cqd.add_argument(
        "--spec",
        type=str,
        default=None,
        help="Optional YAML or JSON SuperlatticeQualitySpec file.",
    )
    p_cqd.add_argument("--material", type=str, default=None, help="CQD material: HgTe, PbSe, or PbS.")
    p_cqd.add_argument(
        "--topology",
        type=str,
        default=None,
        help="Superlattice topology: square_2d, honeycomb_2d, or simple_cubic_3d.",
    )
    p_cqd.add_argument("--core-diameter-nm", type=float, default=None, help="Core QD diameter [nm].")
    p_cqd.add_argument("--polydispersity", type=float, default=None, help="Fractional size polydispersity sigma_D/D.")
    p_cqd.add_argument("--neck-diameter-nm", type=float, default=None, help="Epitaxial neck diameter [nm] (0 for pure ligand).")
    p_cqd.add_argument("--ligand-length-nm", type=float, default=None, help="Inter-dot ligand gap [nm].")
    p_cqd.add_argument("--ligand-barrier-ev", type=float, default=None, help="Ligand tunnel barrier height [eV].")
    p_cqd.add_argument("--broken-neck-fraction", type=float, default=None, help="Broken-neck bond fraction in [0, 1].")
    p_cqd.add_argument("--neck-disorder", type=float, default=None, help="Fractional neck-width disorder.")
    p_cqd.add_argument("--trap-density-cm3", type=float, default=None, help="Mid-gap trap density [cm^-3].")
    p_cqd.add_argument("--trap-depth-frac", type=float, default=None, help="Trap depth below CBM as fraction of gap.")
    p_cqd.add_argument("--doping-cm3", type=float, default=None, help="Net doping concentration [cm^-3] (+n, -p).")
    p_cqd.add_argument("--kappa-matrix", type=float, default=None, help="Ligand/matrix dielectric constant.")
    p_cqd.add_argument("--temperature-k", type=float, default=None, help="Operating temperature [K].")
    p_cqd.add_argument("--scattering-time-fs", type=float, default=None, help="Optional scattering time override [fs].")
    p_cqd.add_argument(
        "--supercell",
        type=int,
        nargs=3,
        default=None,
        metavar=("NX", "NY", "NZ"),
        help="Supercell repeat shape (Nx Ny Nz).",
    )
    p_cqd.add_argument("--realizations", type=int, default=None, help="Number of disorder realizations.")
    p_cqd.add_argument("--n-k-twist", type=int, default=None, help="Twist boundary condition grid per periodic axis.")
    p_cqd.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed.")
    p_cqd.add_argument("--out-json", type=str, default=None, help="Optional path to save full report JSON.")
    p_cqd.add_argument("--handoff-json", type=str, default=None, help="Optional path to save Wave 2 handoff JSON.")
    p_cqd.add_argument("--json", action="store_true", help="Print JSON handoff payload to stdout.")
    p_cqd.set_defaults(func=_cmd_predict_superlattice)

    # kane3d audit-literature [input] [--input <json>] [--out-json <path>] [--handoff-json <path>] [--json]
    p_lit = sub.add_parser(
        "audit-literature",
        help="Run zero-curve-fit anti-hero literature quality envelope + BLIP/Pecunia-2025 audit.",
    )
    p_lit.add_argument(
        "input_positional",
        nargs="?",
        default=None,
        help="Optional positional path to literature_20_extracted.json.",
    )
    p_lit.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to extracted literature JSON (default: benchmarks/results/quality_maps_and_audit/literature_20_extracted.json).",
    )
    p_lit.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional path to save full structured literature audit report JSON.",
    )
    p_lit.add_argument(
        "--handoff-json",
        type=str,
        default=None,
        help="Optional path to save cqd-ir-sim photodetector & 9-point operating batch JSON.",
    )
    p_lit.add_argument(
        "--paper-id",
        action="append",
        default=None,
        help="Optional paper_id filter (repeatable, e.g. --paper-id P07).",
    )
    p_lit.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON audit report to stdout.",
    )
    p_lit.set_defaults(func=_cmd_audit_literature)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ImportError as exc:
        print(f"kane3d error: required backend module not available: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
