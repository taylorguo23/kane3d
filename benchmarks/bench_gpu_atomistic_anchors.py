#!/usr/bin/env python3
"""GPU Atomistic Tight-Binding Anchor Benchmark (HgTe, PbSe, PbS) for kane3d v1.0.0.

Evaluates large epitaxially necked CQD superlattices on GPU (CuPy CUDA) or CPU (--smoke):
1. HgTe (10-band sp3s*+SOC zincblende, D=4.8 nm, n=(8,8,8), neck=2.2 nm, 31,810 spin-orbitals)
2. PbSe (20-band sp3d5s*+SOC rocksalt, D=5.7 nm, n=(10,10,10), neck=3.5 nm, 106,660 spin-orbitals)
3. PbS  (20-band sp3d5s*+SOC rocksalt, D=5.0 nm, n=(9,9,9), neck=2.5 nm, 79,900 spin-orbitals)

Computes certified hopping-graph invariants, region-projected KPM LDOS (dot center vs neck),
locked onset gaps, and GPU Kubo-Greenwood IR optical absorption spectra with incremental
JSON checkpointing, then records an honest parity cross-check against the mesoscopic
cqd_superlattice_transport engine.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

for _blas_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_env, "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kane3d.gpu_tb.kpm_and_chefsi import compute_region_projected_ldos
from kane3d.gpu_tb.qd_geometries import build_qdsl_mask
from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.schema.crystal_contract import (
    certify_hopping_graph,
    compute_material_card_sha256,
)
from kane3d.solvers.atomistic_optical_extractor import (
    build_atomistic_region_masks,
    compute_file_sha256,
    compute_provenance_sha256,
    evaluate_multik_batched_kubo_optics,
    extract_ldos_gap_and_subgap_metrics,
    find_midgap_fermi_eV,
    run_kubo_precision_parity_check,
    summarize_region_mask_counts,
)
from kane3d.solvers.cqd_superlattice_transport import (
    SuperlatticeQualitySpec,
    solve_cqd_superlattice_transport,
)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _cases_config(smoke: bool) -> List[Dict[str, Any]]:
    if smoke:
        return [
            {
                "material": "HgTe",
                "lattice": "zincblende",
                "geometry": "square_2d",
                "repeat": (4, 4, 4),
                "core_diameter_nm": 2.1,
                "neck_diameter_nm": 1.1,
                "dot_shape": "truncated_cube",
                "vacuum_z_nm": 0.45,
                "ef_window_eV": (-0.30, 0.30),
                "refractive_index": 3.2,
            },
            {
                "material": "PbSe",
                "lattice": "rocksalt",
                "geometry": "square_2d",
                "repeat": (4, 4, 4),
                "core_diameter_nm": 2.0,
                "neck_diameter_nm": 1.1,
                "dot_shape": "truncated_cube",
                "vacuum_z_nm": 0.45,
                "ef_window_eV": (-0.15, 0.45),
                "refractive_index": 3.6,
            },
            {
                "material": "PbS",
                "lattice": "rocksalt",
                "geometry": "square_2d",
                "repeat": (4, 4, 4),
                "core_diameter_nm": 2.0,
                "neck_diameter_nm": 1.1,
                "dot_shape": "truncated_cube",
                "vacuum_z_nm": 0.45,
                "ef_window_eV": (-0.10, 0.55),
                "refractive_index": 3.4,
            },
        ]
    return [
        {
            "material": "HgTe",
            "lattice": "zincblende",
            "geometry": "square_2d",
            "repeat": (8, 8, 8),
            "core_diameter_nm": 4.8,
            "neck_diameter_nm": 2.2,
            "dot_shape": "cube",
            "vacuum_z_nm": 0.35,
            "ef_window_eV": (-0.32, 0.25),
            "refractive_index": 3.3,
        },
        {
            "material": "PbSe",
            "lattice": "rocksalt",
            "geometry": "square_2d",
            "repeat": (10, 10, 10),
            "core_diameter_nm": 5.7,
            "neck_diameter_nm": 3.5,
            "dot_shape": "truncated_cube",
            "vacuum_z_nm": 0.90,
            "ef_window_eV": (-0.10, 0.38),
            "refractive_index": 3.7,
        },
        {
            "material": "PbS",
            "lattice": "rocksalt",
            "geometry": "square_2d",
            "repeat": (9, 9, 9),
            "core_diameter_nm": 5.0,
            "neck_diameter_nm": 2.5,
            "dot_shape": "truncated_cube",
            "vacuum_z_nm": 0.65,
            "ef_window_eV": (-0.05, 0.50),
            "refractive_index": 3.4,
        },
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("gpu", "cpu", "auto"), default="gpu")
    ap.add_argument("--smoke", action="store_true", help="Run fast CPU-safe smoke verification")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks/results/gpu_atomistic_anchors",
    )
    args = ap.parse_args()

    smoke = bool(args.smoke)
    backend = "cpu" if smoke else args.backend

    gpu_available = False
    dev_name = "CPU"
    cupy_ver = None
    total_vram_mb = 0.0
    cp = None

    if backend in ("gpu", "auto"):
        try:
            import cupy as _cp  # type: ignore[import-not-found]
            cp = _cp
            props = cp.cuda.runtime.getDeviceProperties(0)
            dev_name = props["name"].decode("utf-8") if isinstance(props["name"], bytes) else str(props["name"])
            cupy_ver = str(cp.__version__)
            total_vram_mb = round(float(props["totalGlobalMem"]) / (1024.0 * 1024.0), 2)
            gpu_available = True
            backend = "gpu"
        except Exception as exc:
            if args.backend == "gpu" and not smoke:
                raise RuntimeError(f"GPU backend requested (--backend gpu) but CuPy/CUDA unavailable: {exc}") from exc
            backend = "cpu"

    out_json = args.out_dir / "gpu_atomistic_anchors.json"
    t_bench0 = time.perf_counter()

    n_moments = 256 if smoke else 1536
    n_probes = 4 if smoke else 8
    k_pts = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)]
    k_wts = [0.5, 0.5]
    precision_dtype = "c128"

    kubo_n_subbatches = 2 if smoke else 4
    kubo_probes_per_subbatch_per_k = 2
    kubo_fermi_deg = 64 if smoke else None
    kubo_time_steps = 32 if smoke else None
    kubo_eta_eV = 0.08 if smoke else 0.06

    cases_cfg = _cases_config(smoke)
    card_hashes: Dict[str, str] = {}
    for c_item in cases_cfg:
        m_card = get_material_card(c_item["material"])
        card_hashes[c_item["material"]] = compute_material_card_sha256(m_card)

    code_hashes = {
        "bench_wave1_sha256": compute_file_sha256(Path(__file__)),
        "atomistic_optical_extractor_sha256": compute_file_sha256(
            SRC_DIR / "kane3d/solvers/atomistic_optical_extractor.py"
        ),
        "kubo_optical_gpu_sha256": compute_file_sha256(
            SRC_DIR / "kane3d/gpu_tb/kubo_optical_gpu.py"
        ),
        "kpm_and_chefsi_sha256": compute_file_sha256(
            SRC_DIR / "kane3d/gpu_tb/kpm_and_chefsi.py"
        ),
        "cqd_superlattice_transport_sha256": compute_file_sha256(
            SRC_DIR / "kane3d/solvers/cqd_superlattice_transport.py"
        ),
    }
    prov_manifest = {
        "schema_version": "kane3d.v250.wave1_gpu_atomistic_anchors.v2",
        "smoke_mode": smoke,
        "backend": backend,
        "precision_dtype": precision_dtype,
        "code_hashes": code_hashes,
        "material_card_sha256s": card_hashes,
        "cases_config": cases_cfg,
        "kpm_settings": {
            "n_moments": n_moments,
            "n_probes": n_probes,
            "kernel": "pos_kb2",
            "k_points": [list(k) for k in k_pts],
            "k_weights": k_wts,
            "seed": 20261217,
        },
        "kubo_settings": {
            "n_subbatches": kubo_n_subbatches,
            "probes_per_subbatch_per_k": kubo_probes_per_subbatch_per_k,
            "k_points": [list(k) for k in k_pts],
            "k_weights": k_wts,
            "fermi_degree": kubo_fermi_deg,
            "n_time_steps": kubo_time_steps,
            "broadening_eV": kubo_eta_eV,
            "seed": 1729,
        },
    }
    provenance_sha = compute_provenance_sha256(prov_manifest)
    parity_check = run_kubo_precision_parity_check(backend=backend, smoke=smoke)

    payload: Dict[str, Any] = {
        "schema_version": "kane3d.v250.wave1_gpu_atomistic_anchors.v2",
        "provenance_sha256": provenance_sha,
        "code_hashes": code_hashes,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "smoke_mode": smoke,
        "environment": {
            "backend_executed": backend,
            "precision_dtype": precision_dtype,
            "gpu_available": gpu_available,
            "device_name": dev_name,
            "cupy_version": cupy_ver,
            "total_vram_mb": total_vram_mb,
        },
        "kpm_settings": {
            "dtype": precision_dtype,
            "n_moments": n_moments,
            "n_probes": n_probes,
            "kernel": "pos_kb2",
            "k_points": [list(k) for k in k_pts],
            "k_weights": k_wts,
        },
        "kubo_settings": {
            "dtype": precision_dtype,
            "n_subbatches": kubo_n_subbatches,
            "probes_per_subbatch_per_k": kubo_probes_per_subbatch_per_k,
            "total_probe_k_evaluations": kubo_n_subbatches * len(k_pts) * kubo_probes_per_subbatch_per_k,
            "k_points": [list(k) for k in k_pts],
            "k_weights": k_wts,
            "fermi_degree": kubo_fermi_deg,
            "n_time_steps": kubo_time_steps,
            "broadening_eV": kubo_eta_eV,
        },
        "precision_and_convergence_parity": parity_check,
        "materials": {},
    }

    for cfg in cases_cfg:
        mat_name = cfg["material"]
        t_case0 = time.perf_counter()
        card = get_material_card(mat_name)
        card_sha = card_hashes[mat_name]

        raw_a0 = card.a0_A
        a0_A = float(raw_a0.get(mat_name, next(iter(raw_a0.values()))) if isinstance(raw_a0, dict) else raw_a0)

        mask = build_qdsl_mask(
            geometry=cfg["geometry"],
            n=cfg["repeat"],
            core_diameter_nm=cfg["core_diameter_nm"],
            neck_diameter_nm=cfg["neck_diameter_nm"],
            dot_shape=cfg["dot_shape"],
            truncation_q=0.45,
            neck_mode="epitaxial_contact",
            lattice=cfg["lattice"],
            a_ref_A=a0_A,
            vacuum_z_nm=cfg["vacuum_z_nm"],
            mark_surface_sites=True,
        )
        cert = certify_hopping_graph(
            mask,
            card,
            expected_periodic_winding_ranks=[2],
            require_vacuum_isolation=True,
        )

        if cfg["lattice"] == "zincblende":
            stencil: Any = MatrixFreeZincblendeStencil.from_2bit_masks(
                repeat=mask.repeat,
                anion_codes=mask.anion_codes,
                cation_codes=mask.cation_codes,
                params=card,  # type: ignore[arg-type]
                a_ref_A=mask.a_ref_A,
                k_frac=(0.0, 0.0, 0.0),
                passivation_anion_shift_eV=-15.0,
                passivation_cation_shift_eV=15.0,
            )
        else:
            stencil = MatrixFreeRocksaltStencil.from_2bit_masks(
                repeat=mask.repeat,
                anion_codes=mask.anion_codes,
                cation_codes=mask.cation_codes,
                params=card.to_gpu_stencil_params(),  # type: ignore[union-attr]
                a_ref_A=mask.a_ref_A,
                k_frac=(0.0, 0.0, 0.0),
                include_nnn=False,
                surface_anion_shift_eV=-0.30,
                surface_cation_shift_eV=0.30,
            )

        print(
            f"[Wave1 GPU Anchor] {mat_name}: {cert.active_atoms} active atoms, "
            f"{cert.active_spin_orbitals} spin-orbitals on {dev_name} (backend={backend}, dtype={precision_dtype})",
            flush=True,
        )

        reg_masks = build_atomistic_region_masks(
            mask,
            cfg["lattice"],
            core_diameter_nm=float(cfg["core_diameter_nm"]),
            neck_diameter_nm=float(cfg["neck_diameter_nm"]),
        )
        mask_summary = summarize_region_mask_counts(
            reg_masks,
            bridged_neck_superset=np.asarray(mask.region_mask("bridged_neck"), dtype=bool).ravel(),
        )
        e_grid = np.linspace(-2.2, 2.4, 921 if not smoke else 461, dtype=np.float64)
        ldos_res = compute_region_projected_ldos(
            stencil,
            reg_masks,
            n_moments=n_moments,
            n_probes=n_probes,
            probe_type="rademacher",
            kernel="pos_kb2",
            kernel_beta=6.0,
            e_grid=e_grid,
            bounds_method="lanczos",
            lanczos_steps=48,
            safety_pad_frac=0.02,
            k_points=k_pts,
            k_weights=k_wts,
            backend=backend,
            dtype=precision_dtype,
            seed=20261217,
        )

        ef_mid = find_midgap_fermi_eV(
            ldos_res["full"].e_grid,
            ldos_res["full"].ldos_per_atom,
            cfg["ef_window_eV"],
        )
        prelim_ldos = extract_ldos_gap_and_subgap_metrics(
            ldos_res,
            reg_masks,
            fermi_reference_eV=ef_mid,
            subgap_window_eV=(ef_mid - 0.10, ef_mid + 0.10),
        )
        sub_half = 0.30 * max(float(prelim_ldos["full_ldos_gap_eV"]), 0.25)
        ldos_metrics = extract_ldos_gap_and_subgap_metrics(
            ldos_res,
            reg_masks,
            fermi_reference_eV=ef_mid,
            subgap_window_eV=(ef_mid - sub_half, ef_mid + sub_half),
        )

        # Active superlattice 2D cell area [A^2] & explicit assumed slab thickness [A]
        lx_A = mask.repeat[0] * float(mask.a_ref_A)
        ly_A = mask.repeat[1] * float(mask.a_ref_A)
        lz_slab_A = max(10.0 * float(cfg["core_diameter_nm"]), lx_A * 0.85)
        atomistic_pitch_nm = 0.1 * lx_A

        omega_opt = np.linspace(0.08, 2.10, 120 if not smoke else 48, dtype=np.float64)
        kubo_eval = evaluate_multik_batched_kubo_optics(
            stencil,
            omega_eV=omega_opt,
            fermi_eV=ef_mid,
            temperature_K=300.0,
            broadening_eV=kubo_eta_eV,
            k_points=k_pts,
            k_weights=k_wts,
            n_subbatches=kubo_n_subbatches,
            probes_per_subbatch_per_k=kubo_probes_per_subbatch_per_k,
            fermi_degree=kubo_fermi_deg,
            n_time_steps=kubo_time_steps,
            bounds=ldos_res["full"].spectral_bounds,
            slab_area_A2=float(lx_A * ly_A),
            slab_thickness_A=float(lz_slab_A),
            refractive_index=float(cfg["refractive_index"]),
            gap_hint_eV=max(float(ldos_metrics["full_ldos_gap_eV"]), 0.25),
            backend=backend,
            dtype=precision_dtype,
            seed=1729,
        )

        # Matched-pitch & sheet-response comparison against mesoscopic cqd_superlattice_transport
        d_core_f = float(cfg["core_diameter_nm"])
        d_neck_f = float(cfg["neck_diameter_nm"])
        neck_rem = max(1.0 - d_neck_f / d_core_f, 1.0e-6)
        matched_lig_nm = max(0.0, (atomistic_pitch_nm - d_core_f) / neck_rem)
        meso_spec = SuperlatticeQualitySpec(
            material=mat_name,
            lattice_topology="square_2d",
            core_diameter_nm=d_core_f,
            neck_diameter_nm=d_neck_f,
            ligand_length_nm=matched_lig_nm,
            size_polydispersity_frac=0.0,
            broken_neck_fraction=0.0,
            neck_width_disorder_frac=0.0,
            trap_density_cm3=0.0,
            doping_cm3=0.0,
            supercell_shape=(3, 3, 1),
            n_disorder_realizations=1,
            n_k_twist=2,
            seed=42,
        )
        meso_rep = solve_cqd_superlattice_transport(meso_spec)
        meso_slab_thickness_nm = max(d_core_f + 0.2, float(meso_rep.pitch_nm))
        meso_peak_sigma_S_m = float(np.max(np.asarray(meso_rep.sigma_re_spectrum_S_m, dtype=np.float64)))
        meso_sheet_peak_screened_S = meso_peak_sigma_S_m * (meso_slab_thickness_nm * 1.0e-9)
        meso_sheet_peak_unscreened_S = meso_sheet_peak_screened_S / max(
            float(meso_rep.local_field_factor_sq), 1.0e-12
        )

        peak_vram_mb = max(
            float(ldos_res["full"].peak_vram_mb),
            float(kubo_eval["peak_vram_mb"]),
        )
        if cp is not None:
            pool_mb = float(cp.get_default_memory_pool().total_bytes()) / (1024.0 * 1024.0)
            peak_vram_mb = max(peak_vram_mb, pool_mb)

        wall_case_s = round(time.perf_counter() - t_case0, 3)
        atomistic_gap_eV = float(ldos_metrics["full_ldos_gap_eV"])
        dot_gap_eV = float(ldos_metrics["dot_center_gap_eV"])
        neck_gap_val = ldos_metrics["bridge_only_neck_gap_eV"]
        neck_se_val = ldos_metrics["bridge_only_neck_gap_se_eV"]
        stride_s = max(1, len(omega_opt) // 16)

        opt_onset_val = kubo_eval["optical_onset_50pct_eV"]
        opt_onset_se = kubo_eval["optical_onset_se_eV"]
        opt_peak_alpha = kubo_eval["optical_peak_alpha_cm1"]
        opt_peak_sheet_S = kubo_eval["optical_peak_sheet_conductance_S"]

        mat_entry: Dict[str, Any] = {
            "material_card_id": card.name,
            "card_sha256": card_sha,
            "case_provenance_sha256": compute_provenance_sha256(
                {
                    "parent_provenance_sha256": provenance_sha,
                    "material": mat_name,
                    "card_sha256": card_sha,
                    "mask_sha256": mask.mask_sha256,
                }
            ),
            "geometry": {
                "topology": cfg["geometry"],
                "dot_shape": cfg["dot_shape"],
                "repeat": list(cfg["repeat"]),
                "pitch_nm": round(atomistic_pitch_nm, 6),
                "core_diameter_nm": d_core_f,
                "neck_diameter_nm": d_neck_f,
                "vacuum_z_nm": float(cfg["vacuum_z_nm"]),
                "assumed_slab_thickness_nm": round(0.1 * lz_slab_A, 6),
                "active_atoms": int(cert.active_atoms),
                "active_spin_orbitals": int(cert.active_spin_orbitals),
                "periodic_winding_ranks": list(cert.periodic_winding_ranks),
                "region_atom_counts": mask_summary,
                "mask_sha256": mask.mask_sha256,
            },
            "kpm_ldos": {
                "dtype": precision_dtype,
                "fermi_reference_eV": round(ef_mid, 6),
                "kpm_effective_sigma_eV": round(float(ldos_metrics["kpm_effective_sigma_eV"]), 6),
                "gap_resolved": bool(ldos_metrics["gap_resolved"]),
                "gap_collapsed": bool(ldos_metrics["gap_collapsed"]),
                "full_ldos_gap_eV": round(atomistic_gap_eV, 6),
                "full_ldos_gap_se_eV": round(float(ldos_metrics["full_ldos_gap_se_eV"]), 6),
                "dot_center_gap_eV": round(dot_gap_eV, 6),
                "dot_center_gap_se_eV": round(float(ldos_metrics["dot_center_gap_se_eV"]), 6),
                "bridge_only_neck_gap_eV": (
                    round(float(neck_gap_val), 6) if neck_gap_val is not None else None
                ),
                "bridge_only_neck_gap_se_eV": (
                    round(float(neck_se_val), 6) if neck_se_val is not None else None
                ),
                "neck_gap_eV": (
                    round(float(neck_gap_val), 6) if neck_gap_val is not None else None
                ),
                "neck_gap_se_eV": (
                    round(float(neck_se_val), 6) if neck_se_val is not None else None
                ),
                "bridge_neck_minus_dot_contrast_meV": (
                    round(float(ldos_metrics["bridge_neck_minus_dot_contrast_meV"]), 2)
                    if ldos_metrics["bridge_neck_minus_dot_contrast_meV"] is not None
                    else None
                ),
                "bridge_neck_minus_dot_contrast_se_meV": (
                    round(float(ldos_metrics["bridge_neck_minus_dot_contrast_se_meV"]), 2)
                    if ldos_metrics["bridge_neck_minus_dot_contrast_se_meV"] is not None
                    else None
                ),
                "kpm_leakage_floor_states_per_atom": round(
                    float(ldos_metrics["kpm_leakage_floor_states_per_atom"]), 6
                ),
                "spectral_bounds_eV": [round(float(x), 4) for x in ldos_res["full"].spectral_bounds],
                "matvec_count": int(ldos_res["full"].matvec_count),
                "gpu_kernel_ms": round(float(ldos_res["full"].gpu_kernel_ms), 3),
                "elapsed_s": round(float(ldos_res["full"].elapsed_s), 3),
                "cpu_fallback": bool(ldos_res["full"].cpu_fallback),
            },
            "kubo_optics": {
                "dtype": precision_dtype,
                "resolved": bool(kubo_eval["resolved"]),
                "peak_positive_resolved": bool(kubo_eval["peak_positive_resolved"]),
                "resolution_status": str(kubo_eval["resolution_status"]),
                "k_points": kubo_eval["k_points"],
                "k_weights": kubo_eval["k_weights"],
                "n_subbatches": int(kubo_eval["n_subbatches"]),
                "probes_per_subbatch_per_k": int(kubo_eval["probes_per_subbatch_per_k"]),
                "total_probe_k_evaluations": int(kubo_eval["total_probe_k_evaluations"]),
                "assumed_slab_thickness_nm": round(float(kubo_eval["assumed_slab_thickness_nm"]), 6),
                "refractive_index": float(kubo_eval["refractive_index"]),
                "optical_onset_50pct_eV": (
                    round(float(opt_onset_val), 6) if opt_onset_val is not None else None
                ),
                "optical_onset_se_eV": (
                    round(float(opt_onset_se), 6) if opt_onset_se is not None else None
                ),
                "optical_cutoff_wavelength_um": (
                    round(float(kubo_eval["optical_cutoff_wavelength_um"]), 4)
                    if kubo_eval["optical_cutoff_wavelength_um"] is not None
                    else None
                ),
                "optical_peak_energy_eV": (
                    round(float(kubo_eval["optical_peak_energy_eV"]), 6)
                    if kubo_eval["optical_peak_energy_eV"] is not None
                    else None
                ),
                "optical_peak_alpha_cm1": (
                    round(float(opt_peak_alpha), 2) if opt_peak_alpha is not None else None
                ),
                "optical_peak_z_score": (
                    round(float(kubo_eval["optical_peak_z_score"]), 3)
                    if kubo_eval["optical_peak_z_score"] is not None
                    else None
                ),
                "optical_peak_sheet_conductance_S": (
                    float(f"{float(opt_peak_sheet_S):.6e}")
                    if opt_peak_sheet_S is not None
                    else None
                ),
                "optical_peak_sheet_conductance_se_S": (
                    float(f"{float(kubo_eval['optical_peak_sheet_conductance_se_S']):.6e}")
                    if kubo_eval["optical_peak_sheet_conductance_se_S"] is not None
                    else None
                ),
                "raw_min_alpha_cm1": round(float(kubo_eval["raw_min_alpha_cm1"]), 2),
                "raw_max_alpha_cm1": round(float(kubo_eval["raw_max_alpha_cm1"]), 2),
                "negative_sample_count": int(kubo_eval["negative_sample_count"]),
                "statistically_significant_negative_count_2sigma": int(
                    kubo_eval["statistically_significant_negative_count_2sigma"]
                ),
                "elapsed_s": round(float(kubo_eval["elapsed_s"]), 3),
                "omega_sample_eV": [round(float(x), 4) for x in kubo_eval["omega_eV"][::stride_s]],
                "alpha_signed_sample_cm1": [
                    round(float(x), 2) for x in kubo_eval["alpha_signed_cm1"][::stride_s]
                ],
                "alpha_se_sample_cm1": [
                    round(float(x), 2) for x in kubo_eval["alpha_se_cm1"][::stride_s]
                ],
                "sheet_conductance_sample_S": [
                    float(f"{float(x):.6e}") for x in kubo_eval["sheet_conductance_S"][::stride_s]
                ],
                "sheet_conductance_se_sample_S": [
                    float(f"{float(x):.6e}") for x in kubo_eval["sheet_conductance_se_S"][::stride_s]
                ],
            },
            "mesoscopic_parity_comparison": {
                "atomistic_pitch_nm": round(atomistic_pitch_nm, 6),
                "mesoscopic_pitch_nm": round(float(meso_rep.pitch_nm), 6),
                "pitch_mismatch_nm": round(atomistic_pitch_nm - float(meso_rep.pitch_nm), 6),
                "atomistic_assumed_slab_thickness_nm": round(0.1 * lz_slab_A, 6),
                "mesoscopic_slab_thickness_nm": round(meso_slab_thickness_nm, 6),
                "mesoscopic_single_dot_quasiparticle_gap_eV": round(
                    float(meso_rep.single_dot_quasiparticle_gap_eV), 6
                ),
                "mesoscopic_quasiparticle_gap_eV": round(float(meso_rep.quasiparticle_gap_eV), 6),
                "mesoscopic_optical_gap_with_exciton_eV": round(float(meso_rep.optical_gap_eV), 6),
                "mesoscopic_cutoff_50pct_eV": (
                    round(float(meso_rep.cutoff_energy_50pct_eV), 6)
                    if meso_rep.cutoff_energy_50pct_eV is not None
                    else None
                ),
                "mesoscopic_local_field_factor_sq": round(float(meso_rep.local_field_factor_sq), 6),
                "mesoscopic_peak_sheet_conductance_screened_S": float(
                    f"{meso_sheet_peak_screened_S:.6e}"
                ),
                "mesoscopic_peak_sheet_conductance_unscreened_S": float(
                    f"{meso_sheet_peak_unscreened_S:.6e}"
                ),
                "mesoscopic_peak_alpha_cm1": round(float(meso_rep.peak_absorption_cm1), 2),
                "mesoscopic_conduction_bw_meV": round(1000.0 * float(meso_rep.conduction_miniband_width_eV), 2),
                "mesoscopic_valence_bw_meV": round(1000.0 * float(meso_rep.valence_miniband_width_eV), 2),
                "single_particle_gap_diff_atomistic_ldos_minus_mesoscopic_qp_eV": round(
                    atomistic_gap_eV - float(meso_rep.quasiparticle_gap_eV), 6
                ),
                "optical_onset_diff_atomistic_kubo_minus_mesoscopic_cutoff_eV": (
                    round(float(opt_onset_val) - float(meso_rep.cutoff_energy_50pct_eV), 6)
                    if (opt_onset_val is not None and meso_rep.cutoff_energy_50pct_eV is not None)
                    else None
                ),
                "note": (
                    "Matched-pitch comparison separating slab-thickness-invariant 2D sheet conductance [S] "
                    "and single-particle quasiparticle gaps from Bruggeman local-field screening |F_LF|^2 "
                    "and screened intra-dot exciton binding."
                ),
            },
            "telemetry": {
                "wall_s": wall_case_s,
                "peak_vram_mb": round(peak_vram_mb, 3),
            },
        }
        payload["materials"][mat_name] = mat_entry
        payload["total_wall_s"] = round(time.perf_counter() - t_bench0, 3)
        _atomic_write_json(out_json, payload)

        onset_str = f"{opt_onset_val:.4f}" if opt_onset_val is not None else "unresolved"
        neck_str = f"{neck_gap_val:.4f}" if neck_gap_val is not None else "n/a"
        pk_str = f"{opt_peak_alpha:.1f}" if opt_peak_alpha is not None else "n/a"
        print(
            f"  -> {mat_name} done in {wall_case_s}s: LDOS gap={atomistic_gap_eV:.4f} eV "
            f"(dot={dot_gap_eV:.4f}, bridge_neck={neck_str}), "
            f"Kubo onset={onset_str} eV, "
            f"alpha_peak={pk_str} cm^-1, "
            f"meso_qp_gap={meso_rep.quasiparticle_gap_eV:.4f} eV",
            flush=True,
        )

        if hasattr(stencil, "free_gpu"):
            stencil.free_gpu()
        del stencil
        if cp is not None:
            cp.get_default_memory_pool().free_all_blocks()
        gc.collect()

    print(f"[Wave1 GPU Anchor] Wrote {out_json} (total_wall_s={payload['total_wall_s']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
