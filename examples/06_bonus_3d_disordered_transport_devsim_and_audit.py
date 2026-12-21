#!/usr/bin/env python3
"""Bonus Example 06 (CPU): 3D Disordered Transport, cqd-ir-sim Handoff, & 20-Paper Audit.

Workflow:
1. Evaluates 3D simple-cubic disordered CQD superlattice transport & IR optics via
   ``solve_cqd_superlattice_transport`` on MWIR ``HgTe`` (``200 K``, ``D = 8.4 nm``)
   and SWIR ``PbS`` (``300 K``, ``D = 5.4 nm``), asserting Peierls lattice optical
   f-sum relative error ``< 1e-4`` and sparse Kirchhoff nodal KCL residual ``< 1e-13 A``.
2. Emits the structured ``cqd-ir-sim`` Tier-2 photodiode coupling payload with
   ``calibration_profile="literature_uncalibrated"`` and complete Pecunia-2025
   operating tuples ``(T, V, lambda_c, pitch, f_mod, Delta_f, FOV)`` plus exact SI
   Planck blackbody ``D*_BLIP`` limits.
3. Dynamically locates ``literature_20_extracted.json`` and executes the zero-curve-fit
   20-paper literature envelope & Pecunia-2025 / BLIP audit, verifying the exact
   ``5 / 1 / 7 / 4 / 3 / 0 / 0`` envelope classification breakdown and ``0``
   super-BLIP hemispherical (``180 deg``) unity-QE violations.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

EXAMPLES_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLES_DIR.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import kane3d
from kane3d.solvers.cqd_superlattice_transport import (
    SuperlatticeQualitySpec,
    SuperlatticeTransportReport,
    solve_cqd_superlattice_transport,
)
from kane3d.solvers.literature_envelope_audit import (
    compute_blip_detectivity_jones,
    load_literature_records,
    run_literature_audit_suite,
)

DEFAULT_OUT_JSON = EXAMPLES_DIR / "reference_outputs" / "ex06_transport_handoff_and_audit.json"

EXPECTED_ENVELOPE_COUNTS: Dict[str, int] = {
    "CONSISTENT_WITH_REPORTED_QUALITY": 5,
    "REQUIRES_UNSTATED_HIGH_QUALITY": 1,
    "UNTESTABLE_INSUFFICIENT_SPEC": 7,
    "THEORY_OR_REVIEW_REFERENCE": 4,
    "OUTSIDE_MODEL_DOMAIN": 3,
    "BELOW_PESSIMISTIC_ENVELOPE": 0,
    "EXCEEDS_CLEAN_CEILING": 0,
}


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


def locate_literature_20_json(explicit_path: Optional[Path] = None) -> Path:
    """Locate ``literature_20_extracted.json`` across v1.0.0 and legacy benchmark layouts."""
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Explicit --literature-json not found: {explicit_path}")
        return explicit_path

    candidates: List[Path] = [
        REPO_ROOT / "benchmarks" / "results" / "quality_maps_and_audit" / "literature_20_extracted.json",
        REPO_ROOT / "benchmarks" / "v250_wave2_outputs" / "literature_20_extracted.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    for found in sorted((REPO_ROOT / "benchmarks").rglob("literature_20_extracted.json")):
        if found.is_file():
            return found

    raise FileNotFoundError(
        "Could not locate literature_20_extracted.json under benchmarks/results/quality_maps_and_audit/ "
        "or benchmarks/v250_wave2_outputs/."
    )


def _build_tier2_photodiode_handoff_entry(
    platform_id: str,
    rep: SuperlatticeTransportReport,
    *,
    bias_V: float = -0.10,
    pixel_pitch_um: float = 15.0,
    modulation_freq_hz: float = 1000.0,
    noise_bandwidth_hz: float = 1.0,
    fov_deg: float = 60.0,
) -> Dict[str, Any]:
    if not rep.peierls_f_sum.passed or float(rep.peierls_f_sum.rel_err) >= 1.0e-4:
        raise AssertionError(
            f"{platform_id}: Peierls optical f-sum relative error {rep.peierls_f_sum.rel_err:.3e} >= 1e-4."
        )
    if float(rep.kirchhoff_max_kcl_residual_A) >= 1.0e-13:
        raise AssertionError(
            f"{platform_id}: Kirchhoff nodal KCL residual {rep.kirchhoff_max_kcl_residual_A:.3e} A >= 1e-13 A."
        )

    handoff = rep.to_cqd_ir_sim_handoff()
    lc_um = float(rep.cutoff_wavelength_um)
    alpha_c = max(float(rep.absorption_at_cutoff_cm1), 500.0)
    qe_500nm = float(min(0.95, max(0.02, 1.0 - math.exp(-alpha_c * 5.0e-5))))

    operating_tuple = {
        "temperature_K": float(rep.spec.temperature_K),
        "bias_V": float(bias_V),
        "cutoff_wavelength_um": round(lc_um, 4),
        "pixel_pitch_um": float(pixel_pitch_um),
        "modulation_freq_hz": float(modulation_freq_hz),
        "noise_bandwidth_hz": float(noise_bandwidth_hz),
        "fov_deg": float(fov_deg),
    }

    return {
        "platform_id": platform_id,
        "material": rep.spec.material,
        "lattice_topology": rep.spec.lattice_topology,
        "transport_regime": rep.transport_regime,
        "conservation_invariants": {
            "peierls_f_sum_passed": bool(rep.peierls_f_sum.passed),
            "peierls_f_sum_rel_err": float(rep.peierls_f_sum.rel_err),
            "kirchhoff_max_kcl_residual_A": float(rep.kirchhoff_max_kcl_residual_A),
            "kirchhoff_normalized_kcl_residual": float(rep.kirchhoff_normalized_kcl_residual),
            "kirchhoff_joule_vs_flux_rel_err": float(rep.kirchhoff_joule_vs_flux_rel_err),
            "charge_neutrality_satisfied": bool(rep.neutrality_satisfied),
        },
        "transport_and_optics_summary": {
            "pitch_nm": round(float(rep.pitch_nm), 4),
            "quasiparticle_gap_eV": round(float(rep.quasiparticle_gap_eV), 6),
            "optical_gap_eV": round(float(rep.optical_gap_eV), 6),
            "cutoff_wavelength_um": round(lc_um, 4),
            "effective_mobility_cm2_Vs": round(float(rep.effective_mobility_cm2_Vs), 6),
            "electron_mobility_cm2_Vs": round(float(rep.electron_mobility_cm2_Vs), 6),
            "hole_mobility_cm2_Vs": round(float(rep.hole_mobility_cm2_Vs), 6),
            "dc_conductivity_S_cm": round(0.01 * float(rep.dc_conductivity_S_m), 6),
            "peak_absorption_cm1": round(float(rep.peak_absorption_cm1), 2),
            "absorption_at_cutoff_cm1": round(float(rep.absorption_at_cutoff_cm1), 2),
            "urbach_energy_meV": (
                round(float(rep.urbach_energy_meV), 3) if rep.urbach_energy_meV is not None else None
            ),
        },
        "cqd_ir_sim_tier2_coupling": {
            "solver_tier": "tier2_devsim",
            "calibration_profile": "literature_uncalibrated",
            "operating_tuple": operating_tuple,
            "blip_reference_300K_background": {
                "thin_film_500nm_absorptance_qe": round(qe_500nm, 4),
                "d_star_blip_pv_fov60_500nm_qe_jones": compute_blip_detectivity_jones(
                    lc_um,
                    T_bg_K=300.0,
                    fov_deg=float(fov_deg),
                    quantum_efficiency=qe_500nm,
                    mode="photovoltaic",
                ),
                "d_star_blip_pv_hemispherical_180deg_unity_qe_jones": compute_blip_detectivity_jones(
                    lc_um,
                    T_bg_K=300.0,
                    fov_deg=180.0,
                    quantum_efficiency=1.0,
                    mode="photovoltaic",
                ),
            },
            "microscopic_handoff_payload": {
                "schema_version": handoff["schema_version"],
                "geometry_nm": handoff["geometry_nm"],
                "band_structure_eV": handoff["band_structure_eV"],
                "electrical_transport": handoff["electrical_transport"],
                "dielectric_and_ir_optics": {
                    k: v
                    for k, v in handoff["dielectric_and_ir_optics"].items()
                    if not isinstance(v, list)
                },
            },
        },
    }


def run_transport_handoff_and_audit_example(
    *,
    literature_json: Optional[Path] = None,
    out_json: Optional[Path] = DEFAULT_OUT_JSON,
) -> Dict[str, Any]:
    """Execute Bonus Example 06 end-to-end on CPU and write summary JSON."""
    t_total0 = time.perf_counter()

    # 1. 3D simple-cubic disordered CQD superlattice transport & cqd-ir-sim handoff
    t_tr0 = time.perf_counter()
    hgte_spec = SuperlatticeQualitySpec(
        material="HgTe",
        lattice_topology="simple_cubic_3d",
        core_diameter_nm=8.4,
        size_polydispersity_frac=0.05,
        neck_diameter_nm=round(0.44 * 8.4, 4),
        ligand_length_nm=0.45,
        ligand_barrier_eV=1.40,
        broken_neck_fraction=0.14,
        neck_width_disorder_frac=0.12,
        trap_density_cm3=1.0e16,
        doping_cm3=5.0e16,
        kappa_matrix=2.8,
        temperature_K=200.0,
        supercell_shape=(3, 3, 3),
        n_disorder_realizations=3,
        n_k_twist=2,
        seed=42,
    )
    pbs_spec = SuperlatticeQualitySpec(
        material="PbS",
        lattice_topology="simple_cubic_3d",
        core_diameter_nm=5.4,
        size_polydispersity_frac=0.05,
        neck_diameter_nm=round(0.44 * 5.4, 4),
        ligand_length_nm=0.45,
        ligand_barrier_eV=1.40,
        broken_neck_fraction=0.14,
        neck_width_disorder_frac=0.12,
        trap_density_cm3=1.0e16,
        doping_cm3=5.0e16,
        kappa_matrix=2.8,
        temperature_K=300.0,
        supercell_shape=(3, 3, 3),
        n_disorder_realizations=3,
        n_k_twist=2,
        seed=42,
    )

    hgte_rep = solve_cqd_superlattice_transport(hgte_spec)
    pbs_rep = solve_cqd_superlattice_transport(pbs_spec)
    hgte_entry = _build_tier2_photodiode_handoff_entry("HgTe_3D_MWIR_200K", hgte_rep)
    pbs_entry = _build_tier2_photodiode_handoff_entry("PbS_3D_SWIR_300K", pbs_rep)
    t_tr_s = time.perf_counter() - t_tr0

    # 2. Zero-curve-fit 20-paper literature envelope & Pecunia-2025 / BLIP audit
    t_aud0 = time.perf_counter()
    lit_path = locate_literature_20_json(literature_json)
    records = load_literature_records(lit_path)
    if len(records) != 20:
        raise AssertionError(f"Expected 20 literature records, got {len(records)}.")

    suite = run_literature_audit_suite(records)
    report = suite["report"]
    counts = report["classification_counts"]
    det_counts = report["detector_classification_counts"]

    for cls_key, exp_count in EXPECTED_ENVELOPE_COUNTS.items():
        got_count = int(counts.get(cls_key, -1))
        if got_count != exp_count:
            raise AssertionError(
                f"Literature envelope classification mismatch for {cls_key}: "
                f"expected {exp_count}, got {got_count} (all counts: {counts})."
            )

    if not bool(report["all_envelopes_monotonic"]):
        raise AssertionError("Expected monotonic pessimistic <= nominal <= clean envelopes across all 20 papers.")

    hemispherical_unity_qe_violations = sum(
        1
        for item in report["results"]
        if bool(item.get("pecunia_blip_check", {}).get("exceeds_hemispherical_180deg_unity_qe_blip", False))
    )
    if int(det_counts.get("DEMONSTRATED_PHYSICAL_BLIP_CONFLICT", 0)) != 0 or hemispherical_unity_qe_violations != 0:
        raise AssertionError(
            f"Expected 0 super-BLIP hemispherical unity-QE violations, got "
            f"DEMONSTRATED_PHYSICAL_BLIP_CONFLICT={det_counts.get('DEMONSTRATED_PHYSICAL_BLIP_CONFLICT')}, "
            f"exceeds_hemispherical_180deg_unity_qe_blip={hemispherical_unity_qe_violations}."
        )
    t_aud_s = time.perf_counter() - t_aud0
    total_wall_s = time.perf_counter() - t_total0

    breakdown_str = "/".join(
        str(counts[k])
        for k in (
            "CONSISTENT_WITH_REPORTED_QUALITY",
            "REQUIRES_UNSTATED_HIGH_QUALITY",
            "UNTESTABLE_INSUFFICIENT_SPEC",
            "THEORY_OR_REVIEW_REFERENCE",
            "OUTSIDE_MODEL_DOMAIN",
            "BELOW_PESSIMISTIC_ENVELOPE",
            "EXCEEDS_CLEAN_CEILING",
        )
    )

    payload: Dict[str, Any] = {
        "example_id": "06_bonus_3d_disordered_transport_devsim_and_audit",
        "kane3d_version": kane3d.__version__,
        "execution_device": "cpu",
        "disordered_3d_superlattice_transport_and_handoff": {
            "HgTe_3D_MWIR_200K": hgte_entry,
            "PbS_3D_SWIR_300K": pbs_entry,
            "wall_s": round(t_tr_s, 4),
        },
        "literature_20_zero_fit_audit": {
            "source_file": _rel_display_path(lit_path),
            "paper_count": int(report["paper_count"]),
            "all_envelopes_monotonic": bool(report["all_envelopes_monotonic"]),
            "classification_breakdown_5_1_7_4_3_0_0": breakdown_str,
            "classification_counts": dict(counts),
            "detector_classification_counts": dict(det_counts),
            "super_blip_hemispherical_180deg_unity_qe_violations": int(
                hemispherical_unity_qe_violations
            ),
            "ir_photodetector_handoff_claim_ids": list(
                report["cqd_ir_sim_handoff_summary"]["ir_photodetector_claim_ids"]
            ),
            "summary_table": list(report["summary_table"]),
            "wall_s": round(t_aud_s, 4),
        },
        "total_wall_s": round(total_wall_s, 4),
    }

    print("=" * 84)
    print("kane3d Bonus Example 06 — 3D Disordered Transport, cqd-ir-sim Handoff & 20-Paper Audit")
    print("=" * 84)
    for key, entry in (("HgTe (200 K, MWIR)", hgte_entry), ("PbS  (300 K, SWIR)", pbs_entry)):
        inv = entry["conservation_invariants"]
        tr = entry["transport_and_optics_summary"]
        op = entry["cqd_ir_sim_tier2_coupling"]["operating_tuple"]
        print(
            f"  {key} : mu_eff={tr['effective_mobility_cm2_Vs']:.4f} cm^2/Vs, "
            f"lambda_c={tr['cutoff_wavelength_um']:.3f} um, alpha_c={tr['absorption_at_cutoff_cm1']:,.0f} cm^-1 | "
            f"f-sum err={inv['peierls_f_sum_rel_err']:.2e} (<1e-4), KCL={inv['kirchhoff_max_kcl_residual_A']:.2e} A (<1e-13)"
        )
        print(
            f"    cqd-ir-sim Tier-2  : profile=literature_uncalibrated, "
            f"(T={op['temperature_K']:.0f} K, V={op['bias_V']:+.2f} V, lambda_c={op['cutoff_wavelength_um']:.3f} um, "
            f"pitch={op['pixel_pitch_um']:.0f} um, f_mod={op['modulation_freq_hz']:.0f} Hz, "
            f"Delta_f={op['noise_bandwidth_hz']:.0f} Hz, FOV={op['fov_deg']:.0f} deg)"
        )
    print(f"  Literature dataset   : {_rel_display_path(lit_path)} ({report['paper_count']} papers)")
    print(
        f"  Envelope breakdown   : {breakdown_str} "
        "(Consistent / Unstated-HQ / Insufficient-Spec / Theory-Review / Outside-Domain / Below-Pess / Exceeds-Clean)"
    )
    print(
        f"  Pecunia-2025 / BLIP  : {hemispherical_unity_qe_violations} hemispherical (180 deg) unity-QE super-BLIP violations | "
        f"monotonic={report['all_envelopes_monotonic']}"
    )
    print(f"  Total CPU runtime    : {total_wall_s:.2f} s")
    if out_json is not None:
        _atomic_write_json(out_json, payload)
        print(f"  Wrote JSON summary   : {_rel_display_path(out_json)}")
    print("=" * 84)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--literature-json",
        type=Path,
        default=None,
        help="Optional explicit path to literature_20_extracted.json.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help="Output JSON summary path (default: examples/reference_outputs/ex06_transport_handoff_and_audit.json).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_transport_handoff_and_audit_example(
        literature_json=args.literature_json,
        out_json=args.out_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
