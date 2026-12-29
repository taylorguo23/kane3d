#!/usr/bin/env python3
"""Audit the archived 2.4.0 files. Historical claims are superseded."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _archived_inputs(outputs_dir: Path) -> dict[str, Any]:
    manifest_p = outputs_dir / "neoai_discovery_manifest_sha256.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing discovery SHA-256 manifest: {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    files_meta = manifest.get("files", {})

    sha_failures: list[str] = []
    for fname, meta in sorted(files_meta.items()):
        fp = outputs_dir / fname
        if not fp.is_file():
            sha_failures.append(f"missing:{fname}")
            continue
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual_sha != meta["sha256"]:
            sha_failures.append(f"sha_mismatch:{fname}")

    atlas = json.loads((outputs_dir / "STAGE2_STAGE3_FINAL_DISCOVERY_ATLAS.json").read_text(encoding="utf-8"))
    tail = json.loads((outputs_dir / "stage2_phase1_million_tail_report.json").read_text(encoding="utf-8"))
    fss = json.loads((outputs_dir / "stage2_phase2_finite_size_scaling.json").read_text(encoding="utf-8"))
    dyn2 = json.loads((outputs_dir / "stage2_phase3_unknown_dynamics_q1_q4_q5_q7.json").read_text(encoding="utf-8"))
    q2 = json.loads((outputs_dir / "stage3_q2_hgte_meg_solid_survival.json").read_text(encoding="utf-8"))
    q36 = json.loads((outputs_dir / "stage3_q3_q6_superlattice_phonons_and_cooling.json").read_text(encoding="utf-8"))
    q10 = json.loads((outputs_dir / "stage3_q10_ferroelectric_domain_wall_conveyor.json").read_text(encoding="utf-8"))
    slab = json.loads((outputs_dir / "stage3_true_3d_transverse_slab_crossover.json").read_text(encoding="utf-8"))

    # D1: SHA-256 integrity of all 10 discovery artifacts
    d1_ok = len(sha_failures) == 0 and int(manifest.get("file_count", 0)) >= 10

    # D2: Global 19-round full-Schur + GPU tail conservation & c128 precision anchor
    d2_ok = (
        int(atlas["n_deep_rounds_pooled"]) >= 19
        and int(atlas["total_full_schur_2x2x20_evaluations"]) >= 145000
        and float(atlas["global_max_unitarity_residual"]) < 1.0e-10
        and float(atlas["global_max_ampere_c128_anchor_drift"]) < 1.0e-4
    )

    # D3: Zero-macro bare-primitive MDL laws across Zones A1..A4 passing blind L_z=20 OOD gates
    z_best = atlas["pareto_champion_mdl_laws_by_zone"]
    d3_ok = (
        set(z_best.keys()) == {"A1", "A2", "A3", "A4"}
        and all(float(v["ood_holdout_r2_log"]) >= 0.80 for v in z_best.values())
        and all(int(v["n_passing_rounds_for_zone"]) >= 15 for v in z_best.values())
    )

    # D4: 1.05M-column MC vs 16-level Crank-Nicolson AMS rare-tail + 1.57M-column Zone A0 PbS Ohmic control
    ams_regimes = [r for r in tail["regimes"] if r.get("ams_16level_4096p")]
    pbs_fss = next(r for r in fss["scaling_families"] if r["material"] == "PbS" and float(r["temperature_K"]) == 300.0)
    d4_ok = (
        int(tail["total_columns_screened"]) >= 1000000
        and len(ams_regimes) >= 1
        and all(float(r["ams_16level_4096p"]["crank_nicolson_cov_identity_defect"]) < 1.0e-13 for r in ams_regimes)
        and int(fss["total_columns_evaluated"]) >= 1500000
        and float(pbs_fss["ohmic_series_resistance_r2"]) > 0.9999
    )

    # D5: Path-B minimax dirty-film separability > 3 sigma across all 4 anomaly zones
    z_mm = atlas["peak_path_b_minimax_certificates_by_zone"]
    d5_ok = (
        set(z_mm.keys()) == {"A1", "A2", "A3", "A4"}
        and all(bool(v["passed_3sigma_gate"]) and float(v["sep_over_sigma"]) >= 15.0 for v in z_mm.values())
    )

    # D6: Stage-2/3 dynamical physics conservation gates (Q1..Q7, Q10) + 4x4x16 3D slab crossover
    d6_ok = (
        float(dyn2["q5_floquet_topological_switching"]["max_hermiticity_residual"]) < 1.0e-12
        and bool(dyn2["q7_ligand_residence_telegraph_1f_noise"]["models"][-1]["is_genuine_1_over_f_noise"])
        and bool(q2["conservation_gate_passed"])
        and float(q2["peak_iqe_point"]["internal_quantum_efficiency"]) > 1.80
        and bool(q36["hermiticity_gate_passed"])
        and bool(q10["unitarity_gate_passed"])
        and float(q10["critical_conveyor_velocity_nm_ps"]) >= 150.0
        and bool(slab["conservation_gates_passed"])
    )

    predicates = {
        "D1_sha256_manifest_integrity": d1_ok,
        "D2_19round_conservation_and_c128_anchor": d2_ok,
        "D3_bare_primitive_mdl_blind_ood_laws": d3_ok,
        "D4_million_column_ams_and_ohmic_fss": d4_ok,
        "D5_path_b_minimax_dirty_film_separability": d5_ok,
        "D6_dynamical_q1_to_q10_and_3d_slab_gates": d6_ok,
    }
    return {
        "archive_matches": all(predicates.values()),
        "predicates": predicates,
        "sha_failures": sha_failures,
    }


RETIRED = dict.fromkeys(("Q4", "Q5", "A2"), "SUPERSEDED_RETRACTED_V26")


def verify_discovery_outputs(outputs_dir: Path) -> dict[str, Any]:
    """An intact historical snapshot cannot certify the withdrawn claims."""
    return {**_archived_inputs(outputs_dir), "passed": False, "claim_status": dict(RETIRED)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outputs-dir", type=Path, default=REPO_ROOT / "benchmarks" / "neoai_discovery_outputs")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--allow-archived-v24", action="store_true", help="Check archived files and old predicates only")
    args = ap.parse_args(argv)
    for name, state in RETIRED.items():
        print(f"{name}: {state}")
    if not args.allow_archived_v24:
        print("No current claim can be certified from this archive.")
        return 2
    try:
        report = verify_discovery_outputs(args.outputs_dir)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f"Archive check failed ({exc})")
        return 1
    matched = report["archive_matches"]
    if not args.quiet:
        print("Historical archive matches" if matched else "Historical archive differs")
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
