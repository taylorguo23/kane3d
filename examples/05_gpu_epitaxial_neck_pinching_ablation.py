#!/usr/bin/env python3
"""Example 05 (Colab GPU-Heavy): The Epitaxial Neck Pinching Problem (PbS / PbSe / HgTe).

Sweeps epitaxial neck-to-core fusion ratio across pinched (``0.30 D``), nominal
(``0.50 D`` for ``PbS``/``HgTe``, ``0.614 D`` for ``PbSe``), and wide over-fused
(``0.72 D``) 2D square superlattices on CUDA GPU (``77,660 -> 79,900 -> 88,700``
``sp3d5s*+SOC`` spin-orbitals for ``PbS``).

Extracts full-cell, dot-center, and true bridge-only neck ``Pos-KB2`` KPM LDOS gaps
alongside unclipped multi-k (``Gamma + X``) Kubo-Greenwood optical absorption to
demonstrate:
1. Quantum-confinement bridge-neck widening under neck pinching
   (``Delta E_bridge = E_bridge(0.30 D) - E_bridge(0.72 D) > 0``).
2. Systematic interband optical peak absorption enhancement as epitaxial necks widen.

Supports ``--mode auto|live-gpu|archived``, ``--material PbS|PbSe|HgTe`` (default ``PbS``),
and ``--out-json``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np

EXAMPLES_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLES_DIR.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import kane3d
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
    evaluate_multik_batched_kubo_optics,
    extract_ldos_gap_and_subgap_metrics,
    find_midgap_fermi_eV,
    plan_nominal_first_ablation_order,
    summarize_region_mask_counts,
)

DEFAULT_OUT_JSON = EXAMPLES_DIR / "reference_outputs" / "ex05_neck_pinching_colab_gpu.json"

MATERIAL_BASELINES: Dict[str, Dict[str, Any]] = {
    "PbS": {
        "material": "PbS",
        "lattice": "rocksalt",
        "repeat": (9, 9, 9),
        "core_diameter_nm": 5.0,
        "nominal_neck_ratio": 0.50,
        "dot_shape": "truncated_cube",
        "vacuum_z_nm": 0.65,
        "ef_window_eV": (-0.05, 0.50),
        "refractive_index": 3.4,
        "surface_shifts_eV": (-0.30, 0.30),
    },
    "PbSe": {
        "material": "PbSe",
        "lattice": "rocksalt",
        "repeat": (10, 10, 10),
        "core_diameter_nm": 5.7,
        "nominal_neck_ratio": round(3.5 / 5.7, 4),
        "dot_shape": "truncated_cube",
        "vacuum_z_nm": 0.90,
        "ef_window_eV": (-0.10, 0.38),
        "refractive_index": 3.7,
        "surface_shifts_eV": (-0.30, 0.30),
    },
    "HgTe": {
        "material": "HgTe",
        "lattice": "zincblende",
        "repeat": (8, 8, 8),
        "core_diameter_nm": 4.8,
        "nominal_neck_ratio": 0.50,
        "dot_shape": "cube",
        "vacuum_z_nm": 0.35,
        "ef_window_eV": (-0.32, 0.25),
        "refractive_index": 3.3,
        "surface_shifts_eV": (-15.0, 15.0),
    },
}

DISPLAY_CASE_ORDER: Tuple[str, ...] = (
    "neck_pinched_0p30D",
    "neck_nominal_clean",
    "neck_wide_0p72D",
)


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


def _probe_cuda_gpu() -> Tuple[bool, Optional[Any], Dict[str, Any]]:
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        return False, None, {
            "gpu_available": False,
            "device_name": "CPU (CUDA_VISIBLE_DEVICES='')",
            "cupy_version": None,
            "total_vram_mb": 0.0,
        }
    try:
        import cupy as cp  # type: ignore[import-not-found]

        if not bool(cp.cuda.is_available()):
            return False, None, {
                "gpu_available": False,
                "device_name": "CPU (cupy.cuda.is_available()=False)",
                "cupy_version": str(cp.__version__),
                "total_vram_mb": 0.0,
            }
        props = cp.cuda.runtime.getDeviceProperties(0)
        raw_name = props["name"]
        dev_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
        vram_mb = round(float(props["totalGlobalMem"]) / (1024.0 * 1024.0), 2)
        return True, cp, {
            "gpu_available": True,
            "device_name": dev_name,
            "cupy_version": str(cp.__version__),
            "total_vram_mb": vram_mb,
        }
    except Exception:
        return False, None, {
            "gpu_available": False,
            "device_name": "CPU",
            "cupy_version": None,
            "total_vram_mb": 0.0,
        }


def _neck_variants_for_material(mat_name: str) -> List[Dict[str, Any]]:
    nom_r = float(MATERIAL_BASELINES[mat_name]["nominal_neck_ratio"])
    raw = [
        {"case_id": "neck_nominal_clean", "neck_ratio": nom_r},
        {"case_id": "neck_pinched_0p30D", "neck_ratio": 0.30},
        {"case_id": "neck_wide_0p72D", "neck_ratio": 0.72},
    ]
    return plan_nominal_first_ablation_order(raw, nominal_case_id="neck_nominal_clean")


def _build_certified_neck_geometries(mat_name: str) -> Tuple[Any, str, Dict[str, Tuple[Any, Any, Dict[str, np.ndarray], Dict[str, Any]]]]:
    mcfg = MATERIAL_BASELINES[mat_name]
    card = get_material_card(mat_name)
    card_sha = compute_material_card_sha256(card)
    raw_a0 = card.a0_A
    a0_A = float(
        raw_a0.get(mat_name, next(iter(raw_a0.values())))
        if isinstance(raw_a0, dict)
        else raw_a0
    )
    d_core = float(mcfg["core_diameter_nm"])
    geoms: Dict[str, Tuple[Any, Any, Dict[str, np.ndarray], Dict[str, Any]]] = {}
    for var in _neck_variants_for_material(mat_name):
        cid = str(var["case_id"])
        d_neck = round(float(var["neck_ratio"]) * d_core, 4)
        mask = build_qdsl_mask(
            geometry="square_2d",
            n=mcfg["repeat"],
            core_diameter_nm=d_core,
            neck_diameter_nm=d_neck,
            dot_shape=mcfg["dot_shape"],
            truncation_q=0.45,
            neck_mode="epitaxial_contact",
            lattice=mcfg["lattice"],
            a_ref_A=a0_A,
            vacuum_z_nm=mcfg["vacuum_z_nm"],
            mark_surface_sites=True,
        )
        cert = certify_hopping_graph(
            mask,
            card,
            expected_periodic_winding_ranks=[2],
            require_vacuum_isolation=True,
        )
        reg_masks = build_atomistic_region_masks(
            mask,
            mcfg["lattice"],
            core_diameter_nm=d_core,
            neck_diameter_nm=d_neck,
        )
        counts = summarize_region_mask_counts(
            reg_masks,
            bridged_neck_superset=np.asarray(mask.region_mask("bridged_neck"), dtype=bool).ravel(),
        )
        geoms[cid] = (mask, cert, reg_masks, counts)
    return card, card_sha, geoms


def _verify_material_ablation(
    mat_name: str,
    mat_block: Mapping[str, Any],
    *,
    live_card_sha: str,
    live_geoms: Mapping[str, Tuple[Any, Any, Dict[str, np.ndarray], Dict[str, Any]]],
) -> None:
    if mat_block["card_sha256"] != live_card_sha:
        raise AssertionError(f"{mat_name} card_sha256 mismatch against live material card.")
    cases = mat_block["cases"]
    orbs_seq: List[int] = []
    peaks_seq: List[float] = []
    for cid in DISPLAY_CASE_ORDER:
        c = cases[cid]
        g = c["geometry"]
        kpm = c["kpm_ldos"]
        kubo = c["kubo_optics"]
        live_mask, live_cert, _, _ = live_geoms[cid]
        if g["mask_sha256"] != live_mask.mask_sha256:
            raise AssertionError(f"{mat_name}/{cid} mask_sha256 mismatch against live geometry.")
        if int(g["active_spin_orbitals"]) != int(live_cert.active_spin_orbitals):
            raise AssertionError(f"{mat_name}/{cid} spin-orbital count mismatch.")
        if list(g["periodic_winding_ranks"]) != [2]:
            raise AssertionError(f"{mat_name}/{cid} expected winding rank [2], got {g['periodic_winding_ranks']}.")
        if not bool(kpm["gap_resolved"]):
            raise AssertionError(f"{mat_name}/{cid} KPM LDOS gap was not resolved.")
        if not bool(kubo["peak_positive_resolved"]):
            raise AssertionError(f"{mat_name}/{cid} Kubo optical peak was not positively resolved.")
        orbs_seq.append(int(g["active_spin_orbitals"]))
        peaks_seq.append(float(kubo["optical_peak_alpha_cm1"]))

    if mat_name == "PbS" and orbs_seq != [77660, 79900, 88700]:
        raise AssertionError(f"Expected PbS spin-orbitals [77660, 79900, 88700], got {orbs_seq}.")
    if not (orbs_seq[0] < orbs_seq[1] < orbs_seq[2]):
        raise AssertionError(f"Expected strictly increasing spin-orbitals with neck width, got {orbs_seq}.")

    trends = mat_block["neck_pinching_trends"]
    if float(trends["delta_bridge_neck_gap_pinched_minus_wide_meV"]) <= 0.0:
        raise AssertionError(
            f"Expected quantum-confinement bridge-neck widening Delta E_bridge > 0 meV, "
            f"got {trends['delta_bridge_neck_gap_pinched_minus_wide_meV']} meV."
        )
    if float(trends["delta_full_gap_pinched_minus_wide_meV"]) <= 0.0:
        raise AssertionError(
            f"Expected full LDOS gap shift (pinched - wide) > 0 meV, "
            f"got {trends['delta_full_gap_pinched_minus_wide_meV']} meV."
        )
    if peaks_seq[2] <= peaks_seq[0]:
        raise AssertionError(
            f"Expected wider epitaxial necks to raise peak absorption: got {peaks_seq} cm^-1."
        )
    if mat_name in ("PbS", "PbSe") and not (peaks_seq[0] < peaks_seq[1] < peaks_seq[2]):
        raise AssertionError(
            f"Expected monotonic peak absorption rise across 0.30D -> nominal -> 0.72D for {mat_name}, got {peaks_seq}."
        )


def _print_summary(
    payload: Dict[str, Any],
    *,
    mat_name: str,
    mode_executed: str,
    out_path: Optional[Path],
) -> None:
    env = payload["environment"]
    mblock = payload["materials"][mat_name]
    cases = mblock["cases"]
    tr = mblock["neck_pinching_trends"]

    print("=" * 84)
    print(f"kane3d Example 05 — Epitaxial Neck Pinching Ablation ({mat_name}) [{mode_executed}]")
    print("=" * 84)
    print(
        f"  GPU / Environment : {env['device_name']} (VRAM={env['total_vram_mb']:.1f} MiB, "
        f"CuPy={env['cupy_version']}, dtype={env['precision_dtype']})"
    )
    print("  Neck Ratio | Spin-Orbitals | Full Gap (eV) | Bridge-Neck Gap (eV) | Peak alpha (cm^-1)")
    print("  " + "-" * 78)
    for cid in DISPLAY_CASE_ORDER:
        c = cases[cid]
        g = c["geometry"]
        kpm = c["kpm_ldos"]
        kub = c["kubo_optics"]
        print(
            f"  {g['neck_over_core_ratio']:8.3f} D | {g['active_spin_orbitals']:13,d} | "
            f"{kpm['full_ldos_gap_eV']:13.4f} | {kpm['bridge_only_neck_gap_eV']:20.4f} | "
            f"{kub['optical_peak_alpha_cm1']:18,.1f}"
        )
    print("  " + "-" * 78)
    print(
        f"  Confinement shift (0.30D - 0.72D) : Delta E_bridge = {tr['delta_bridge_neck_gap_pinched_minus_wide_meV']:+.2f} "
        f"+/- {tr['delta_bridge_neck_gap_se_meV']:.2f} meV | "
        f"Delta E_full = {tr['delta_full_gap_pinched_minus_wide_meV']:+.2f} meV"
    )
    print(
        f"  Optical peak rise (0.72D - 0.30D) : Delta alpha_peak = {tr['delta_peak_alpha_wide_minus_pinched_cm1']:+,.1f} cm^-1"
    )
    if out_path is not None:
        print(f"  JSON artifact                     : {_rel_display_path(out_path)}")
    print("=" * 84)


def run_neck_pinching_gpu_example(
    *,
    mode: str = "auto",
    material: str = "PbS",
    kpm_moments: int = 1536,
    kpm_probes: int = 8,
    kubo_batches: int = 2,
    kubo_probes_per_k: int = 1,
    kubo_broadening_eV: float = 0.10,
    fast: bool = False,
    archived_json: Path = DEFAULT_OUT_JSON,
    out_json: Optional[Path] = DEFAULT_OUT_JSON,
) -> Dict[str, Any]:
    """Execute Example 05 in ``auto``, ``live-gpu``, or ``archived`` mode."""
    if mode not in ("auto", "live-gpu", "archived"):
        raise ValueError(f"Unsupported --mode {mode!r}; expected 'auto', 'live-gpu', or 'archived'.")
    if material not in MATERIAL_BASELINES:
        raise ValueError(f"Unsupported --material {material!r}; expected one of {tuple(MATERIAL_BASELINES)}.")

    if fast:
        kubo_batches = 2
        kubo_probes_per_k = 1
        kubo_broadening_eV = max(float(kubo_broadening_eV), 0.12)

    card, card_sha, live_geoms = _build_certified_neck_geometries(material)
    gpu_ok, cp, gpu_env = _probe_cuda_gpu()
    if mode == "live-gpu" and not gpu_ok:
        raise RuntimeError(
            "CUDA GPU required for --mode live-gpu, but cupy.cuda.is_available() is False."
        )
    effective_mode = "live-gpu" if (mode == "live-gpu" or (mode == "auto" and gpu_ok)) else "archived"

    if effective_mode == "archived":
        if not archived_json.is_file():
            raise FileNotFoundError(
                f"Archived reference JSON not found at {archived_json}; run with --mode live-gpu on Colab L4."
            )
        payload = json.loads(archived_json.read_text(encoding="utf-8"))
        if material not in payload.get("materials", {}):
            raise KeyError(f"Material {material!r} not present in archived JSON {archived_json}.")
        _verify_material_ablation(
            material,
            payload["materials"][material],
            live_card_sha=card_sha,
            live_geoms=live_geoms,
        )
        payload["primary_material"] = material
        if out_json is not None and out_json.resolve() != archived_json.resolve():
            _atomic_write_json(out_json, payload)
        _print_summary(
            payload,
            mat_name=material,
            mode_executed=f"archived (CPU graph-verified; GPU device in archive: {payload['environment']['device_name']})",
            out_path=out_json,
        )
        return payload

    # --- LIVE CUDA GPU EXECUTION ---
    assert cp is not None
    mcfg = MATERIAL_BASELINES[material]
    t_mat0 = time.perf_counter()
    precision_dtype = "c128"
    k_pts = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)]
    k_wts = [0.5, 0.5]
    e_grid = np.linspace(-2.2, 2.4, 921, dtype=np.float64)
    omega_opt = np.linspace(0.08, 2.10, 120, dtype=np.float64)

    d_core = float(mcfg["core_diameter_nm"])
    shift_an, shift_cat = mcfg["surface_shifts_eV"]
    ordered_vars = _neck_variants_for_material(material)

    print(
        f"[Ex05 Live GPU] Detected {gpu_env['device_name']} "
        f"({gpu_env['total_vram_mb']:.1f} MiB VRAM, CuPy {gpu_env['cupy_version']}) — "
        f"sweeping 3 epitaxial neck ratios for {material}...",
        flush=True,
    )

    locked_ef: Optional[float] = None
    locked_sub_win: Optional[Tuple[float, float]] = None
    locked_opt_win: Optional[Tuple[float, float]] = None
    cases_dict: Dict[str, Dict[str, Any]] = {}
    peak_vram_mb = 0.0

    for var in ordered_vars:
        cid = str(var["case_id"])
        t_c0 = time.perf_counter()
        mask, cert, reg_masks, mask_counts = live_geoms[cid]
        d_neck = round(float(var["neck_ratio"]) * d_core, 4)

        if mcfg["lattice"] == "zincblende":
            stencil: Any = MatrixFreeZincblendeStencil.from_2bit_masks(
                repeat=mask.repeat,
                anion_codes=mask.anion_codes,
                cation_codes=mask.cation_codes,
                params=card,  # type: ignore[arg-type]
                a_ref_A=mask.a_ref_A,
                k_frac=(0.0, 0.0, 0.0),
                passivation_anion_shift_eV=float(shift_an),
                passivation_cation_shift_eV=float(shift_cat),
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
                surface_anion_shift_eV=float(shift_an),
                surface_cation_shift_eV=float(shift_cat),
            )

        try:
            ldos_res = compute_region_projected_ldos(
                stencil,
                reg_masks,
                n_moments=int(kpm_moments),
                n_probes=int(kpm_probes),
                probe_type="rademacher",
                kernel="pos_kb2",
                kernel_beta=6.0,
                e_grid=e_grid,
                bounds_method="lanczos",
                lanczos_steps=48,
                safety_pad_frac=0.02,
                k_points=k_pts,
                k_weights=k_wts,
                backend="gpu",
                dtype=precision_dtype,
                seed=20261217,
            )

            case_ef = find_midgap_fermi_eV(
                ldos_res["full"].e_grid,
                ldos_res["full"].ldos_per_atom,
                mcfg["ef_window_eV"],
            )
            if cid == "neck_nominal_clean":
                locked_ef = case_ef
                prelim = extract_ldos_gap_and_subgap_metrics(
                    ldos_res,
                    reg_masks,
                    fermi_reference_eV=locked_ef,
                    subgap_window_eV=(locked_ef - 0.10, locked_ef + 0.10),
                )
                clean_gap = float(prelim["full_ldos_gap_eV"])
                sub_half = 0.30 * max(clean_gap, 0.25)
                locked_sub_win = (locked_ef - sub_half, locked_ef + sub_half)
                locked_opt_win = (
                    max(float(omega_opt[0]), 0.35 * max(clean_gap, 0.25)),
                    min(float(omega_opt[-1]), max(clean_gap, 0.25) + 0.95),
                )

            assert locked_ef is not None and locked_sub_win is not None and locked_opt_win is not None
            ldos_metrics = extract_ldos_gap_and_subgap_metrics(
                ldos_res,
                reg_masks,
                fermi_reference_eV=locked_ef,
                subgap_window_eV=locked_sub_win,
            )

            lx_A = mask.repeat[0] * float(mask.a_ref_A)
            ly_A = mask.repeat[1] * float(mask.a_ref_A)
            lz_slab_A = max(10.0 * d_core, lx_A * 0.85)

            kubo_eval = evaluate_multik_batched_kubo_optics(
                stencil,
                omega_eV=omega_opt,
                fermi_eV=locked_ef,
                temperature_K=300.0,
                broadening_eV=float(kubo_broadening_eV),
                k_points=k_pts,
                k_weights=k_wts,
                n_subbatches=int(kubo_batches),
                probes_per_subbatch_per_k=int(kubo_probes_per_k),
                bounds=ldos_res["full"].spectral_bounds,
                slab_area_A2=float(lx_A * ly_A),
                slab_thickness_A=float(lz_slab_A),
                refractive_index=float(mcfg["refractive_index"]),
                search_window_eV=locked_opt_win,
                backend="gpu",
                dtype=precision_dtype,
                seed=1729,
            )

            case_vram = max(
                float(ldos_res["full"].peak_vram_mb),
                float(kubo_eval["peak_vram_mb"]),
                float(cp.get_default_memory_pool().total_bytes()) / (1024.0 * 1024.0),
            )
            peak_vram_mb = max(peak_vram_mb, case_vram)
        finally:
            if hasattr(stencil, "free_gpu"):
                stencil.free_gpu()
            del stencil
            cp.get_default_memory_pool().free_all_blocks()
            gc.collect()

        neck_g = ldos_metrics["bridge_only_neck_gap_eV"]
        neck_se = ldos_metrics["bridge_only_neck_gap_se_eV"]
        opt_on = kubo_eval["optical_onset_50pct_eV"]
        opt_se = kubo_eval["optical_onset_se_eV"]
        opt_pk = kubo_eval["optical_peak_alpha_cm1"]
        opt_sh = kubo_eval["optical_peak_sheet_conductance_S"]

        cases_dict[cid] = {
            "geometry": {
                "repeat": list(mcfg["repeat"]),
                "dot_shape": mcfg["dot_shape"],
                "pitch_nm": round(0.1 * lx_A, 6),
                "core_diameter_nm": d_core,
                "neck_diameter_nm": d_neck,
                "neck_over_core_ratio": round(d_neck / d_core, 4),
                "assumed_slab_thickness_nm": round(0.1 * lz_slab_A, 6),
                "active_atoms": int(cert.active_atoms),
                "active_spin_orbitals": int(cert.active_spin_orbitals),
                "periodic_winding_ranks": list(cert.periodic_winding_ranks),
                "region_atom_counts": mask_counts,
                "mask_sha256": mask.mask_sha256,
            },
            "kpm_ldos": {
                "dtype": precision_dtype,
                "fermi_reference_eV": round(float(locked_ef), 6),
                "gap_resolved": bool(ldos_metrics["gap_resolved"]),
                "full_ldos_gap_eV": round(float(ldos_metrics["full_ldos_gap_eV"]), 6),
                "full_ldos_gap_se_eV": round(float(ldos_metrics["full_ldos_gap_se_eV"]), 6),
                "dot_center_gap_eV": round(float(ldos_metrics["dot_center_gap_eV"]), 6),
                "dot_center_gap_se_eV": round(float(ldos_metrics["dot_center_gap_se_eV"]), 6),
                "bridge_only_neck_gap_eV": round(float(neck_g), 6) if neck_g is not None else None,
                "bridge_only_neck_gap_se_eV": round(float(neck_se), 6) if neck_se is not None else None,
                "bridge_neck_minus_dot_contrast_meV": (
                    round(float(ldos_metrics["bridge_neck_minus_dot_contrast_meV"]), 2)
                    if ldos_metrics["bridge_neck_minus_dot_contrast_meV"] is not None
                    else None
                ),
                "elapsed_s": round(float(ldos_res["full"].elapsed_s), 3),
                "cpu_fallback": bool(ldos_res["full"].cpu_fallback),
            },
            "kubo_optics": {
                "dtype": precision_dtype,
                "resolved": bool(kubo_eval["resolved"]),
                "peak_positive_resolved": bool(kubo_eval["peak_positive_resolved"]),
                "resolution_status": str(kubo_eval["resolution_status"]),
                "n_subbatches": int(kubo_eval["n_subbatches"]),
                "probes_per_subbatch_per_k": int(kubo_eval["probes_per_subbatch_per_k"]),
                "total_probe_k_evaluations": int(kubo_eval["total_probe_k_evaluations"]),
                "optical_onset_50pct_eV": round(float(opt_on), 6) if opt_on is not None else None,
                "optical_onset_se_eV": round(float(opt_se), 6) if opt_se is not None else None,
                "optical_cutoff_wavelength_um": (
                    round(float(kubo_eval["optical_cutoff_wavelength_um"]), 4)
                    if kubo_eval["optical_cutoff_wavelength_um"] is not None
                    else None
                ),
                "optical_peak_alpha_cm1": round(float(opt_pk), 2) if opt_pk is not None else None,
                "optical_peak_z_score": (
                    round(float(kubo_eval["optical_peak_z_score"]), 3)
                    if kubo_eval["optical_peak_z_score"] is not None
                    else None
                ),
                "optical_peak_sheet_conductance_S": (
                    float(f"{float(opt_sh):.6e}") if opt_sh is not None else None
                ),
                "statistically_significant_negative_count_2sigma": int(
                    kubo_eval["statistically_significant_negative_count_2sigma"]
                ),
                "elapsed_s": round(float(kubo_eval["elapsed_s"]), 3),
            },
            "wall_s": round(time.perf_counter() - t_c0, 3),
        }

    c_pin = cases_dict["neck_pinched_0p30D"]
    c_nom = cases_dict["neck_nominal_clean"]
    c_wid = cases_dict["neck_wide_0p72D"]

    eb_pin = float(c_pin["kpm_ldos"]["bridge_only_neck_gap_eV"])
    eb_wid = float(c_wid["kpm_ldos"]["bridge_only_neck_gap_eV"])
    eb_se = 1000.0 * math.hypot(
        float(c_pin["kpm_ldos"]["bridge_only_neck_gap_se_eV"]),
        float(c_wid["kpm_ldos"]["bridge_only_neck_gap_se_eV"]),
    )
    ef_pin = float(c_pin["kpm_ldos"]["full_ldos_gap_eV"])
    ef_wid = float(c_wid["kpm_ldos"]["full_ldos_gap_eV"])
    ef_se = 1000.0 * math.hypot(
        float(c_pin["kpm_ldos"]["full_ldos_gap_se_eV"]),
        float(c_wid["kpm_ldos"]["full_ldos_gap_se_eV"]),
    )

    mat_block = {
        "material": material,
        "material_card_id": card.name,
        "card_sha256": card_sha,
        "cases": {k: cases_dict[k] for k in DISPLAY_CASE_ORDER},
        "neck_pinching_trends": {
            "spin_orbitals_pinched_nominal_wide": [
                c_pin["geometry"]["active_spin_orbitals"],
                c_nom["geometry"]["active_spin_orbitals"],
                c_wid["geometry"]["active_spin_orbitals"],
            ],
            "delta_bridge_neck_gap_pinched_minus_wide_meV": round(1000.0 * (eb_pin - eb_wid), 2),
            "delta_bridge_neck_gap_se_meV": round(eb_se, 2),
            "delta_full_gap_pinched_minus_wide_meV": round(1000.0 * (ef_pin - ef_wid), 2),
            "delta_full_gap_se_meV": round(ef_se, 2),
            "peak_alpha_pinched_nominal_wide_cm1": [
                c_pin["kubo_optics"]["optical_peak_alpha_cm1"],
                c_nom["kubo_optics"]["optical_peak_alpha_cm1"],
                c_wid["kubo_optics"]["optical_peak_alpha_cm1"],
            ],
            "delta_peak_alpha_wide_minus_pinched_cm1": round(
                float(c_wid["kubo_optics"]["optical_peak_alpha_cm1"])
                - float(c_pin["kubo_optics"]["optical_peak_alpha_cm1"]),
                2,
            ),
        },
        "wall_s": round(time.perf_counter() - t_mat0, 3),
    }

    existing_materials: Dict[str, Any] = {}
    if archived_json.is_file():
        try:
            prev = json.loads(archived_json.read_text(encoding="utf-8"))
            if isinstance(prev.get("materials"), dict):
                existing_materials = dict(prev["materials"])
        except Exception:
            existing_materials = {}
    existing_materials[material] = mat_block

    payload: Dict[str, Any] = {
        "example_id": "05_gpu_epitaxial_neck_pinching_ablation",
        "kane3d_version": kane3d.__version__,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_material": material,
        "environment": {
            "backend_executed": "gpu",
            "precision_dtype": precision_dtype,
            "gpu_available": True,
            "device_name": gpu_env["device_name"],
            "cupy_version": gpu_env["cupy_version"],
            "total_vram_mb": gpu_env["total_vram_mb"],
        },
        "kpm_settings": {
            "dtype": precision_dtype,
            "kernel": "pos_kb2",
            "n_moments": int(kpm_moments),
            "n_probes": int(kpm_probes),
        },
        "kubo_settings": {
            "dtype": precision_dtype,
            "broadening_eV": float(kubo_broadening_eV),
            "n_subbatches": int(kubo_batches),
            "probes_per_subbatch_per_k": int(kubo_probes_per_k),
        },
        "materials": existing_materials,
        "telemetry": {
            "wall_s": mat_block["wall_s"],
            "peak_vram_mb": round(peak_vram_mb, 3),
        },
    }

    _verify_material_ablation(
        material,
        mat_block,
        live_card_sha=card_sha,
        live_geoms=live_geoms,
    )
    if out_json is not None:
        _atomic_write_json(out_json, payload)
    _print_summary(payload, mat_name=material, mode_executed="live-gpu", out_path=out_json)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("auto", "live-gpu", "archived"),
        default="auto",
        help="Execution mode: 'live-gpu' requires CUDA GPU, 'archived' validates pre-computed GPU JSON on CPU, 'auto' selects GPU if available.",
    )
    parser.add_argument(
        "--material",
        choices=("PbS", "PbSe", "HgTe"),
        default="PbS",
        help="Target CQD superlattice material family (default: PbS).",
    )
    parser.add_argument("--kpm-moments", type=int, default=1536, help="Chebyshev KPM moment order M (default: 1536).")
    parser.add_argument("--kpm-probes", type=int, default=8, help="Stochastic Rademacher probes R for KPM LDOS (default: 8).")
    parser.add_argument("--kubo-batches", type=int, default=2, help="Independent Brillouin-zone Kubo sub-batches (default: 2).")
    parser.add_argument("--kubo-probes-per-k", type=int, default=1, help="Random probes per sub-batch per k-point (default: 1).")
    parser.add_argument("--kubo-broadening-ev", type=float, default=0.10, help="Kubo Gaussian spectral broadening in eV (default: 0.10).")
    parser.add_argument("--fast", action="store_true", help="Fast Colab GPU profile (--kubo-batches 2 --kubo-probes-per-k 1 --kubo-broadening-ev 0.12).")
    parser.add_argument(
        "--archived-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help="Archived GPU reference JSON path for --mode archived.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help="Output JSON path (default: examples/reference_outputs/ex05_neck_pinching_colab_gpu.json).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_neck_pinching_gpu_example(
        mode=args.mode,
        material=args.material,
        kpm_moments=args.kpm_moments,
        kpm_probes=args.kpm_probes,
        kubo_batches=args.kubo_batches,
        kubo_probes_per_k=args.kubo_probes_per_k,
        kubo_broadening_eV=args.kubo_broadening_ev,
        fast=bool(args.fast),
        archived_json=args.archived_json,
        out_json=args.out_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
