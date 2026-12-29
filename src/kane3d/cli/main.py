"""Command-line interface for kane3d.

Subcommands
-----------
- ``kane3d run <spec.yaml|json> [--out DIR]``
- ``kane3d benchmark [--M 3|4] [--strain/--no-strain] [--precision ...] [--out DIR]``
- ``kane3d audit <bundle_dir>``
- ``kane3d gamma [--neck-nm 2.5] [--direction 1 1 1] [--out DIR]``
- ``kane3d presets``
- ``kane3d ui [--port 8501] [--host localhost] [--studio]``
- ``kane3d studio [--port 8502] [--host 127.0.0.1] [--no-browser] [--device auto|cpu|cuda:N] [--print-limits-only]``
- ``kane3d discover [--zone A0|A1|A2|A3|A4|all] [--refined] [--lz INT] [--dynamics ...] [--json] [--out PATH]``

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


def _port_int(value: str) -> int:
    port = int(value)
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be in 0..65535")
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

    import yaml

    try:
        spec = SimulationSpec.from_file(args.spec)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        print(f"Invalid simulation specification: {exc}", file=sys.stderr)
        return 2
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


def _cmd_studio(args: argparse.Namespace) -> int:
    from kane3d.system.hardware_governor import budget_for, probe_compute_device, profile_to_dict

    try:
        profile = probe_compute_device(args.device)
    except ValueError as exc:
        print(f"kane3d studio error: {exc}", file=sys.stderr)
        return 2
    if args.print_limits_only:
        print(json.dumps(profile_to_dict(profile, budget_for(profile)), indent=2))
        return 0

    from kane3d.web.studio_server import serve_studio

    return int(
        serve_studio(
            host=str(args.host),
            port=int(args.port),
            open_browser=not bool(getattr(args, "no_browser", False)),
            device=profile.requested,
        )
    )


def _cmd_ui(args: argparse.Namespace) -> int:
    if getattr(args, "studio", False):
        from kane3d.web.studio_server import serve_studio

        return int(
            serve_studio(
                host=str(args.host),
                port=int(args.port),
                open_browser=not bool(getattr(args, "headless", False)),
            )
        )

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


def _cmd_discover(args: argparse.Namespace) -> int:
    from dataclasses import asdict
    from kane3d import __version__
    from kane3d.discovery.oracle import verify_all_oracle_gates
    from kane3d.discovery import (
        MinimaxOptimizationBudget,
        challenge_oracle_anomaly,
        evaluate_3d_transverse_slab_crossover,
        evaluate_champion_mdl_law,
        evaluate_oracle_comparison,
        get_canonical_discovery_configs,
        simulate_q1_auger_phase_space_blockade,
        simulate_q2_hgte_meg_solid_survival,
        simulate_q3_q6_superlattice_phonons_and_cooling,
        simulate_q4_dyadic_polaronic_superabsorption,
        simulate_q5_floquet_topological_switching,
        simulate_q7_ligand_telegraph_1f_noise,
        simulate_q10_ferroelectric_domain_wall_conveyor,
    )

    if args.energy_grid_n <= 0:
        print("--energy-grid-n must be a positive integer", file=sys.stderr)
        return 2
    if args.refined and args.zone not in ("A0", "A2"):
        print("--refined requires --zone A0 (PbS) or --zone A2 (PbSe)", file=sys.stderr)
        return 2
    want_gpu = args.dynamics_backend == "gpu"
    if want_gpu:
        from kane3d.discovery.dynamics import _HAS_CUPY
        if args.dynamics in ("none", "slab_3d") or not _HAS_CUPY:
            print("GPU dynamics requires a working CuPy device and a supported Q probe.", file=sys.stderr)
            return 2
    cfgs = get_canonical_discovery_configs(lz=int(args.lz), seed=int(args.seed))
    zone_keys = ["A0", "A1", "A2", "A3", "A4"] if args.zone == "all" else [str(args.zone).upper()]
    fast_budget = MinimaxOptimizationBudget(
        de_popsize_total=10,
        de_maxiter=6,
        n_local_restarts=1,
        powell_maxiter=2,
        powell_maxfev=80,
        lbfgsb_maxiter=8,
        lbfgsb_maxfun=80,
    )

    zone_reports: List[Dict[str, Any]] = []
    all_gates_ok = True
    for zk in zone_keys:
        cfg = cfgs[zk]
        try:
            res = evaluate_oracle_comparison(
                cfg, tier=str(args.tier), energy_grid_n=args.energy_grid_n, refined=args.refined,
            )
        except (ValueError, ArithmeticError, MemoryError) as exc:
            print(f"Transport evaluation failed for {zk} ({exc})", file=sys.stderr)
            return 2
        extra = res.extra_observables
        mdl_eval = evaluate_champion_mdl_law(res, zk)
        try:
            verify_all_oracle_gates(
                unitarity_residual=res.unitarity_residual,
                hermiticity_residual=res.hermiticity_residual,
                kirchhoff_current_residual=res.kirchhoff_current_residual,
                monomer_limit_residual=res.monomer_limit_residual,
            )
            gates_ok = 0 <= extra["buttiker_probe_current_residual"] < 1.e-10
        except AssertionError:
            gates_ok = False
        all_gates_ok = all_gates_ok and gates_ok

        minimax_summary: Optional[Dict[str, Any]] = None
        if not args.skip_minimax and zk != "A0":
            adv = challenge_oracle_anomaly(
                res,
                tier=str(args.tier),
                seed=int(args.seed),
                budget=fast_budget,
            )
            cert = adv.recommended_certificate
            minimax_summary = {
                "protocol": cert.protocol_id,
                "sep_over_sigma": round(float(cert.sep_over_sigma), 3),
                "passed_3sigma_gate": bool(cert.passed_3sigma_gate),
                "naive_dc_sep_over_sigma": round(float(adv.naive_dc_certificate.sep_over_sigma), 3),
            }

        zone_reports.append(
            {
                "zone": zk,
                "material": cfg.material,
                "shape": [cfg.nx, cfg.ny, cfg.lz],
                "temperature_K": cfg.temperature_K,
                "config": asdict(cfg),
                "backend": extra["transport_backend"],
                "disorder_stream": extra["disorder_stream"],
                "hamiltonian_sha256": extra["hamiltonian_sha256"],
                "transport_model": extra["transport_model"],
                "grid_storage_dtype": extra["grid_storage_dtype"],
                "energy_grid_points": extra["energy_grid_points"],
                "energy_grid_n": extra["energy_grid_n"],
                "refined": extra["refined"],
                "energy_grid_mode": extra["energy_grid_mode"],
                "energy_rule_sha256": extra["energy_rule_sha256"],
                "refinement": extra["refinement"],
                "grid_convergence_checked": extra["grid_convergence_checked"],
                "conductance_definition": extra["conductance_definition"],
                "current_probe_model": extra["current_probe_model"],
                "trap_channel_model": extra["trap_channel_model"],
                "voltage_probe_fallback": extra["voltage_probe_fallback"],
                "integrated_probe_residual_eV": extra["integrated_probe_residual_eV"],
                "voltage_probe_iterations": extra["voltage_probe_iterations"],
                "voltage_probe_restart": extra["voltage_probe_restart"],
                "voltage_probe_relative_residual": extra["voltage_probe_relative_residual"],
                "voltage_probe_terminal_mismatch_eV": extra["voltage_probe_terminal_mismatch_eV"],
                "voltage_probe_conservation_defect": extra["voltage_probe_conservation_defect"],
                "probe_residual": extra["buttiker_probe_current_residual"],
                "hermiticity_residual": res.hermiticity_residual,
                "monomer_limit_residual": res.monomer_limit_residual,
                "quantum_j_dark_A_cm2": res.quantum_j_dark_A_cm2,
                "classical_j_dark_A_cm2": res.classical_j_dark_A_cm2,
                "quantum_absorption_int": res.quantum_absorption_int,
                "classical_absorption_int": res.classical_absorption_int,
                "prediction_audit": "not_assessed_single_case" if zk != "A0" else "not_applicable",
                "precision_policy": res.precision_policy,
                "quantum_conductance_G0": res.quantum_conductance_G0,
                "classical_conductance_G0": res.classical_conductance_G0,
                "quantum_fano_factor": res.quantum_fano_factor,
                "j_anomaly_score": res.j_anomaly_score,
                "unitarity_residual": res.unitarity_residual,
                "kirchhoff_residual": res.kirchhoff_current_residual,
                "conservation_gates_passed": gates_ok,
                "mdl_law": mdl_eval,
                "path_b_minimax": minimax_summary,
            }
        )

    dyn_mode = str(args.dynamics)
    dyn_reports: Dict[str, Any] = {}
    smoke_flag = bool(args.smoke)
    probes = {
        "q1_auger": simulate_q1_auger_phase_space_blockade,
        "q2_meg": simulate_q2_hgte_meg_solid_survival,
        "q3_q6_cooling": simulate_q3_q6_superlattice_phonons_and_cooling,
        "q4_superabsorption": simulate_q4_dyadic_polaronic_superabsorption,
        "q5_floquet": simulate_q5_floquet_topological_switching,
        "q7_1f_noise": simulate_q7_ligand_telegraph_1f_noise,
        "q10_conveyor": simulate_q10_ferroelectric_domain_wall_conveyor,
    }
    for key, probe in probes.items():
        if dyn_mode in (key, "all"):
            dyn_reports[key] = probe(smoke=smoke_flag, use_gpu=want_gpu)
    if dyn_mode in ("slab_3d", "all"):
        dyn_reports["slab_3d"] = evaluate_3d_transverse_slab_crossover(tier=str(args.tier), smoke=smoke_flag)

    conservation = {key: {name: bool(value) for name, value in row.items()
                          if name.endswith(("_gate_passed", "_gates_passed"))}
                    for key, row in dyn_reports.items()}
    zone_gates = all_gates_ok
    all_gates_ok = zone_gates and all(all(r.values()) for r in conservation.values())
    payload = {
        "schema": "kane3d.discovery.cli_report.v2",
        "zone_conservation_gates_passed": bool(zone_gates),
        "dynamics_conservation_checks": conservation,
        "dynamics_backend_requested": args.dynamics_backend,
        "dynamics_grid": ("smoke" if smoke_flag else "full") if dyn_reports else None,
        "version": __version__,
        "seed": int(args.seed),
        "scope": "refined" if args.refined else "screening",
        "refined": args.refined,
        "tier": str(args.tier),
        "all_conservation_gates_passed": bool(all_gates_ok),
        "zones": zone_reports,
        "dynamics": dyn_reports,
    }

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"kane3d quantum and classical {payload['scope']} (tier={args.tier}, L_z={args.lz})")
        if args.refined:
            print("CPU transport passed the conductance drift check. Holdout prediction is unaudited.")
        else:
            print("Transport uses NumPy/SciPy on CPU. Grid convergence and holdout prediction are unaudited.")
        print("=" * 104)
        print(
            f"{'Zone':<6} {'Mat':<8} {'T(K)':>5} {'G_Q (G0)':>12} {'G_C (G0)':>12} "
            f"{'J_anom':>10} {'MDL Pred':>10} {'Path-B':>12} {'Gates':<6}"
        )
        print("-" * 104)
        for zr in zone_reports:
            mdl_p = zr["mdl_law"].get("mdl_prediction", zr["mdl_law"].get("quantum_over_classical_conductance", 0.0))
            mm = zr["path_b_minimax"]
            mm_str = f"{mm['sep_over_sigma']:.1f} sigma" if mm is not None else "baseline"
            g_str = "PASS" if zr["conservation_gates_passed"] else "FAIL"
            print(
                f"{zr['zone']:<6} {zr['material']:<8} {zr['temperature_K']:>5.0f} "
                f"{zr['quantum_conductance_G0']:>12.3e} {zr['classical_conductance_G0']:>12.3e} "
                f"{zr['j_anomaly_score']:>10.3f} {float(mdl_p):>10.3f} {mm_str:>12} {g_str:<6}"
            )
        if dyn_reports:
            print("-" * 104)
            for key, row in dyn_reports.items():
                print(f"{key} [{row['backend']}]  {row['scope']}")
            print("The probes are illustrative models. Review each numerical check in the JSON report.")
        if args.out:
            print(f"Saved JSON report to: {args.out}")
    return 0 if all_gates_ok else 1


def _cmd_export_handoff(args: argparse.Namespace) -> int:
    from zipfile import BadZipFile
    from kane3d.solvers.atom_to_pixel_handoff import (
        ARRAY_KEYS, ATOM_TO_PIXEL_SCHEMA_VERSION, export_atom_to_pixel_handoff,
    )

    try:
        body = json.loads(args.input.read_text(encoding="utf-8"))
        if (not isinstance(body, dict) or
                body.get("schema_version", ATOM_TO_PIXEL_SCHEMA_VERSION) != ATOM_TO_PIXEL_SCHEMA_VERSION):
            raise ValueError("Expected atom-to-pixel v1 input sections")
        if args.arrays:
            with np.load(args.arrays, allow_pickle=False) as data:
                arrays = {k: data[k] for k in ARRAY_KEYS}
        else:
            arrays = {k: body["arrays"][k] for k in ARRAY_KEYS}
        manifest, archive = export_atom_to_pixel_handoff(
            args.out, args.stem, meta=body["meta"], optical_kubo_meta=body["optical_kubo"],
            transport_miniband=body["transport_miniband"], provenance=body["provenance"],
            vibrational_lines=body.get("vibrational", ()), **arrays,
        )
    except (KeyError, ValueError, TypeError, OSError, EOFError, BadZipFile) as exc:
        print(f"kane3d export-handoff: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"json": str(manifest), "npz": str(archive)}))
    return 0


def _cmd_paired(args: argparse.Namespace) -> int:
    from kane3d.discovery.paired import write_example
    from kane3d.discovery.oracle.valleys import ValleyControls

    try:
        report = write_example(
            args.out, material=args.material, lz=args.lz, nx=args.nx, ny=args.ny, seed=args.seed,
            controls=ValleyControls(leakage=args.leakage, probe_scale=args.probe_scale,
                                    splitting=args.splitting, intervalley_fraction=args.intervalley_fraction,
                                    phase_enabled=not args.disable_phase),
            paths=args.paths, stream=args.stream, refined=args.refined,
        )
    except (ValueError, OSError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print(f"kane3d paired: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "even_G_Q_G0": report["even"]["G_Q_G0"],
        "odd_G_Q_G0": report["odd"]["G_Q_G0"],
        "pair": report["pair"], "output": str(Path(args.out) / "pair.json"),
    }, indent=2, allow_nan=False))
    return 0 if report["pair"]["accepted"] else 1


def _cmd_gamma(args: argparse.Namespace) -> int:
    from kane3d.observables.gamma import gamma_response, save_gamma_example

    try:
        data = gamma_response(args.neck_nm, args.direction)
        if args.out is not None:
            save_gamma_example(data, args.out)
    except (ValueError, ArithmeticError, OSError) as exc:
        print(f"kane3d gamma: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(data, indent=2, allow_nan=False))
    return 0 if data["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    from kane3d import __version__

    parser = argparse.ArgumentParser(
        prog="kane3d",
        description=(
            "Kane3D models electronic states in semiconductor nanostructures and "
            "transport in disordered quantum-dot columns."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    from . import legacy
    sub = parser.add_subparsers(dest="command", required=True)
    for name in (*legacy.COMMANDS, "v1"):
        description = "Run a script or simulation with v1" if name == "v1" else "Run the original v1 command"
        sub.add_parser(name, help=description + " (separate v1 installation)")

    export = sub.add_parser("export-handoff", help="Validate and export an atom-to-pixel v1 JSON/NPZ bundle.")
    export.add_argument("--input", type=Path, required=True,
                        help="JSON sections: meta, optical_kubo, transport_miniband, provenance, optional vibrational.")
    export.add_argument("--arrays", type=Path, help="Input NPZ; otherwise use the JSON arrays object.")
    export.add_argument("--out", type=Path, required=True, help="Output directory")
    export.add_argument("--stem", default="atom_to_pixel", help="New filename stem for both files")
    export.set_defaults(func=_cmd_export_handoff)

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
    p_ui.add_argument(
        "--studio",
        action="store_true",
        help="Launch the zero-dependency Three.js kane3d Studio server instead of Streamlit.",
    )
    p_ui.set_defaults(func=_cmd_ui)

    # kane3d studio [--port 8502] [--host 127.0.0.1] [--no-browser]
    p_studio = sub.add_parser(
        "studio",
        help="Launch the zero-dependency Three.js kane3d Studio web backend.",
    )
    p_studio.add_argument(
        "--port",
        type=_port_int,
        default=8502,
        help="Port for the kane3d Studio HTTP server (default: 8502).",
    )
    p_studio.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind address for the kane3d Studio HTTP server (default: 127.0.0.1).",
    )
    p_studio.add_argument(
        "--no-browser",
        action="store_true",
        help="Start kane3d Studio without auto-opening a web browser tab.",
    )
    p_studio.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto | cpu | cuda | cuda:N (default: auto, the GPU with most free memory, else CPU).",
    )
    p_studio.add_argument(
        "--print-limits-only",
        action="store_true",
        help="Print the resolved compute device and simulation budget as JSON and exit without starting the server.",
    )
    p_studio.set_defaults(func=_cmd_studio)

    # kane3d discover [--zone A0|A1|A2|A3|A4|all]
    p_disc = sub.add_parser(
        "discover",
        help="Screen quantum and classical columns, archived MDL expressions and simulated minimax checks.",
    )
    p_disc.add_argument(
        "--zone",
        type=str,
        choices=("A0", "A1", "A2", "A3", "A4", "all"),
        default="A1",
        help="Preset (A0=PbS at 300 K, A1=HgTe neck at 77 K, A2=PbSe parity at 77 K, A3=HgTe Auger at 70 K, A4=CsPbBr3 collective absorption at 15 K, all).",
    )
    p_disc.add_argument("--lz", type=int, default=10, help="Column transport length L_z in QDs (default: 10).")
    p_disc.add_argument("--seed", type=int, default=101, help="Deterministic disorder seed (default: 101).")
    p_disc.add_argument(
        "--tier",
        type=str,
        default="cpu-ci",
        help="Precision policy for the CPU column calculation (default cpu-ci).",
    )
    p_disc.add_argument(
        "--skip-minimax",
        action="store_true",
        help="Skip Path-B minimax dirty-film protocol certification for fast single-column screening.",
    )
    p_disc.add_argument("--dynamics-backend", choices=("cpu", "gpu"), default="cpu",
                        help="Require CuPy for optional Q probes. Transport and slab solves use CPU.")
    p_disc.add_argument(
        "--dynamics",
        type=str,
        choices=(
            "none",
            "q1_auger",
            "q2_meg",
            "q3_q6_cooling",
            "q4_superabsorption",
            "q5_floquet",
            "q7_1f_noise",
            "q10_conveyor",
            "slab_3d",
            "all",
        ),
        default="none",
        help="Optional mesoscopic dynamical probe to execute (default: none).",
    )
    p_disc.add_argument(
        "--smoke",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use fast smoke grid sizes for optional --dynamics probes (default: --smoke; pass --no-smoke for larger illustrative grids).",
    )
    p_disc.add_argument("--energy-grid-n", type=int, default=48,
                        help="Base screening grid size. The default preserves historical spacing.")
    p_disc.add_argument("--refined", action="store_true",
                        help="Check conductance on successive resonance panels for A0 or A2. "
                             "The screening base is unused.")
    p_disc.add_argument("--json", action="store_true", help="Emit machine-readable JSON discovery report.")
    p_disc.add_argument("--out", type=str, default=None, help="Optional JSON output file path.")
    p_disc.set_defaults(func=_cmd_discover)

    paired = sub.add_parser("paired", help="Audit a matched PbSe or PbS pair on independent thermal grids.")
    paired.add_argument("--material", choices=("PbSe", "PbS"), default="PbSe")
    paired.add_argument("--nx", type=int, default=2)
    paired.add_argument("--ny", type=int, default=2)
    paired.add_argument("--lz", type=int, default=6)
    paired.add_argument("--seed", type=int, default=101)
    paired.add_argument("--stream", choices=("paired", "discover"), default="paired",
                        help="Use the paired PCG64 stream or reproduce the structural draws of discover.")
    paired.add_argument("--leakage", type=float, default=.045)
    paired.add_argument("--probe-scale", type=float, default=1.)
    paired.add_argument("--splitting", type=float, default=.08,
                        help="Valley-shift multiplier for site disorder.")
    paired.add_argument("--intervalley-fraction", type=float,
                        help="Override the thermal fraction of the shared reservoir linewidth (0 to 1).")
    paired.add_argument("--refined", action="store_true",
                        help="Also check both parities on resonance panels (1x1 or 2x2, "
                             "length 3–20, active probes); retain screening for comparison.")
    paired.add_argument("--paths", action="store_true",
                        help="Resolve transmitted weight by reservoir visits on the audited grid.")
    paired.add_argument("--disable-phase", action="store_true")
    paired.add_argument("--out", type=Path, required=True, help="A new or empty output directory")
    paired.set_defaults(func=_cmd_paired)

    gamma = sub.add_parser("gamma", help="Test projected HgTe gap slopes and optical polarization.")
    gamma.add_argument("--neck-nm", type=float, default=2.5, help="Neck diameter in nm (2.2, 2.4, 2.5, 2.8, 3.0, 3.2).")
    gamma.add_argument("--direction", type=float, nargs=3, metavar=("X","Y","Z"), default=(1.,1.,1.),
                       help="A nonzero direction in reciprocal-cell coordinates.")
    gamma.add_argument("--out", type=Path, help="Write a ray report and a separate meridian figure.")
    gamma.set_defaults(func=_cmd_gamma)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    from . import legacy
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in (*legacy.COMMANDS, "v1"):
        return legacy.run(argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ImportError as exc:
        print(f"kane3d error: required backend module not available: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
