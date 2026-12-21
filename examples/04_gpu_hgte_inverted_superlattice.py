#!/usr/bin/env python3
"""Example 04 (Colab GPU-Heavy): HgTe Inverted-Gap Superlattice & Passivation Collapse.

Models an ``8x8x8`` zincblende inverted-gap ``HgTe`` square quantum-dot superlattice
(``cube``, ``4.80 nm`` core, ``2.40 nm`` epitaxial neck -> ``3,237`` active atoms,
``32,370`` ``sp3s*+SOC`` spin-orbitals, certified periodic winding rank ``[2]``),
running CUDA ``complex128`` ``Pos-KB2`` KPM regional LDOS and multi-k Kubo-Greenwood
optical absorption side-by-side for:
1. ``passivated`` surface (``+-15 eV`` dangling-bond passivation): open LDOS bandgap
   (``~1.11 eV``) and resolved positive Kubo optical absorption peak (``>200,000 cm^-1``).
2. ``unpassivated_dangling`` surface (``0 eV`` surface shift): sub-gap surface-state
   flooding (``>40x`` the passivated analytical KPM kernel leakage floor, with
   ``>20x`` surface-to-core localization ratio), closing the full bandgap
   (``full_gap_resolved == False``).

Supports ``--mode auto|live-gpu|archived`` and ``--out-json``.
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
from typing import Any, Dict, Optional, Sequence, Tuple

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
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.schema.crystal_contract import (
    certify_hopping_graph,
    compute_material_card_sha256,
)
from kane3d.solvers.atomistic_optical_extractor import (
    build_atomistic_region_masks,
    compute_subgap_ldos_contrast,
    evaluate_multik_batched_kubo_optics,
    extract_ldos_gap_and_subgap_metrics,
    find_midgap_fermi_eV,
    summarize_region_mask_counts,
)

DEFAULT_OUT_JSON = EXAMPLES_DIR / "reference_outputs" / "ex04_hgte_superlattice_colab_gpu.json"

HGTE_SUPERLATTICE_CFG: Dict[str, Any] = {
    "material": "HgTe",
    "lattice": "zincblende",
    "geometry": "square_2d",
    "dot_shape": "cube",
    "truncation_q": 0.45,
    "repeat": (8, 8, 8),
    "core_diameter_nm": 4.80,
    "neck_diameter_nm": 2.40,
    "vacuum_z_nm": 0.35,
    "ef_window_eV": (-0.32, 0.25),
    "refractive_index": 3.3,
}

SURFACE_CASES: Tuple[Tuple[str, str, float, float], ...] = (
    ("passivated", "passivated", -15.0, 15.0),
    ("unpassivated_dangling", "unpassivated", 0.0, 0.0),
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


def _build_certified_hgte_geometry() -> Tuple[Any, Any, Any, Dict[str, np.ndarray], Dict[str, Any], str]:
    cfg = HGTE_SUPERLATTICE_CFG
    card = get_material_card(cfg["material"])
    card_sha = compute_material_card_sha256(card)
    raw_a0 = card.a0_A
    a0_A = float(raw_a0.get("Hg", next(iter(raw_a0.values()))) if isinstance(raw_a0, dict) else raw_a0)
    mask = build_qdsl_mask(
        geometry=cfg["geometry"],
        n=cfg["repeat"],
        core_diameter_nm=cfg["core_diameter_nm"],
        neck_diameter_nm=cfg["neck_diameter_nm"],
        dot_shape=cfg["dot_shape"],
        truncation_q=cfg["truncation_q"],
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
    return card, mask, cert, reg_masks, mask_summary, card_sha


def _verify_hgte_payload(
    payload: Dict[str, Any],
    *,
    live_cert: Any,
    live_mask: Any,
    live_card_sha: str,
) -> None:
    geom = payload["geometry"]
    cases = payload["cases"]
    comp = payload["passivation_collapse_comparison"]

    if int(geom["active_spin_orbitals"]) != int(live_cert.active_spin_orbitals):
        raise AssertionError("Archived vs live HgTe spin-orbital count mismatch.")
    if not (31800 <= int(geom["active_spin_orbitals"]) <= 32500):
        raise AssertionError(f"Expected ~31.8k-32.4k spin-orbitals, got {geom['active_spin_orbitals']}.")
    if geom["mask_sha256"] != live_mask.mask_sha256:
        raise AssertionError("Archived vs live HgTe mask_sha256 mismatch.")
    if payload["card_sha256"] != live_card_sha:
        raise AssertionError("Archived vs live HgTe card_sha256 mismatch.")
    if list(geom["periodic_winding_ranks"]) != [2]:
        raise AssertionError(f"Expected winding rank [2], got {geom['periodic_winding_ranks']}.")

    pass_ldos = cases["passivated"]["kpm_ldos"]
    pass_kubo = cases["passivated"]["kubo_optics"]
    unp_ldos = cases["unpassivated_dangling"]["kpm_ldos"]

    if not bool(pass_ldos["full_gap_resolved"]):
        raise AssertionError("Expected passivated HgTe full LDOS gap to be resolved.")
    if not (0.95 <= float(pass_ldos["full_ldos_gap_eV"]) <= 1.30):
        raise AssertionError(f"Expected passivated HgTe LDOS gap ~1.11 eV, got {pass_ldos['full_ldos_gap_eV']}.")
    if not (bool(pass_kubo["resolved"]) and float(pass_kubo["optical_peak_alpha_cm1"]) > 200000.0):
        raise AssertionError(
            f"Expected passivated HgTe Kubo optical peak > 200,000 cm^-1, got {pass_kubo.get('optical_peak_alpha_cm1')}."
        )

    if bool(unp_ldos["full_gap_resolved"]):
        raise AssertionError("Expected unpassivated dangling HgTe surface to collapse full_gap_resolved to False.")
    ratio_vs_leak = float(comp["unpassivated_subgap_over_passivated_kpm_leakage_floor"])
    if ratio_vs_leak <= 40.0:
        raise AssertionError(
            f"Expected unpassivated sub-gap flooding > 40x analytical KPM leakage floor, got {ratio_vs_leak:.2f}x."
        )


def _print_summary(payload: Dict[str, Any], *, mode_executed: str, out_path: Optional[Path]) -> None:
    env = payload["environment"]
    geom = payload["geometry"]
    p_ldos = payload["cases"]["passivated"]["kpm_ldos"]
    p_kubo = payload["cases"]["passivated"]["kubo_optics"]
    u_ldos = payload["cases"]["unpassivated_dangling"]["kpm_ldos"]
    u_kubo = payload["cases"]["unpassivated_dangling"]["kubo_optics"]
    comp = payload["passivation_collapse_comparison"]

    print("=" * 80)
    print(f"kane3d Example 04 — HgTe Inverted-Gap Superlattice & Passivation Collapse [{mode_executed}]")
    print("=" * 80)
    print(
        f"  GPU / Environment         : {env['device_name']} (VRAM={env['total_vram_mb']:.1f} MiB, "
        f"CuPy={env['cupy_version']}, dtype={env['precision_dtype']})"
    )
    print(
        f"  Certified geometry        : 8x8x8 zincblende cube (D={geom['core_diameter_nm']:.2f} nm, "
        f"d_neck={geom['neck_diameter_nm']:.2f} nm -> {geom['active_atoms']:,} atoms, "
        f"{geom['active_spin_orbitals']:,} spin-orbitals, winding={geom['periodic_winding_ranks']})"
    )
    print(
        f"  (a) Passivated (+-15 eV)  : full_gap_resolved={p_ldos['full_gap_resolved']}, "
        f"E_g={p_ldos['full_ldos_gap_eV']:.4f} eV (dot={p_ldos['dot_center_gap_eV']:.4f}, "
        f"bridge_neck={p_ldos['bridge_only_neck_gap_eV']:.4f} eV)"
    )
    print(
        f"      Kubo optics           : alpha_peak={p_kubo['optical_peak_alpha_cm1']:,.1f} cm^-1 "
        f"(z={p_kubo['optical_peak_z_score']:.2f}), onset_50%={p_kubo['optical_onset_50pct_eV']:.4f} eV"
    )
    print(
        f"  (b) Unpassivated (0 eV)   : full_gap_resolved={u_ldos['full_gap_resolved']} (COLLAPSED), "
        f"sub-gap LDOS={u_ldos['subgap_integrated_states_per_atom']:.5f} states/atom "
        f"(surf/core={u_ldos['surface_to_core_subgap_ratio']:.1f}x)"
    )
    print(
        f"      Sub-gap flooding      : {comp['unpassivated_subgap_over_passivated_kpm_leakage_floor']:.1f}x "
        f"analytical KPM leakage floor ({comp['passivated_kpm_leakage_floor_states_per_atom']:.6f} states/atom) | "
        f"alpha_peak={u_kubo['optical_peak_alpha_cm1']:,.1f} cm^-1"
    )
    if out_path is not None:
        print(f"  JSON artifact             : {_rel_display_path(out_path)}")
    print("=" * 80)


def run_hgte_gpu_example(
    *,
    mode: str = "auto",
    kpm_moments: int = 1536,
    kpm_probes: int = 8,
    kubo_batches: int = 2,
    kubo_probes_per_k: int = 2,
    kubo_broadening_eV: float = 0.06,
    fast: bool = False,
    archived_json: Path = DEFAULT_OUT_JSON,
    out_json: Optional[Path] = DEFAULT_OUT_JSON,
) -> Dict[str, Any]:
    """Execute Example 04 in ``auto``, ``live-gpu``, or ``archived`` mode."""
    if mode not in ("auto", "live-gpu", "archived"):
        raise ValueError(f"Unsupported --mode {mode!r}; expected 'auto', 'live-gpu', or 'archived'.")

    if fast:
        kubo_batches = 2
        kubo_probes_per_k = 1
        kubo_broadening_eV = max(float(kubo_broadening_eV), 0.08)

    card, mask, cert, reg_masks, mask_summary, card_sha = _build_certified_hgte_geometry()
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
        _verify_hgte_payload(
            payload,
            live_cert=cert,
            live_mask=mask,
            live_card_sha=card_sha,
        )
        if out_json is not None and out_json.resolve() != archived_json.resolve():
            _atomic_write_json(out_json, payload)
        _print_summary(
            payload,
            mode_executed=f"archived (CPU graph-verified; GPU device in archive: {payload['environment']['device_name']})",
            out_path=out_json,
        )
        return payload

    # --- LIVE CUDA GPU EXECUTION ---
    assert cp is not None
    cfg = HGTE_SUPERLATTICE_CFG
    t_total0 = time.perf_counter()
    precision_dtype = "c128"
    k_pts = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)]
    k_wts = [0.5, 0.5]
    e_grid = np.linspace(-2.2, 2.4, 921, dtype=np.float64)
    omega_opt = np.linspace(0.08, 2.10, 120, dtype=np.float64)

    lx_A = mask.repeat[0] * float(mask.a_ref_A)
    ly_A = mask.repeat[1] * float(mask.a_ref_A)
    d_core_f = float(cfg["core_diameter_nm"])
    d_neck_f = float(cfg["neck_diameter_nm"])
    lz_slab_A = max(10.0 * d_core_f, lx_A * 0.85)

    print(
        f"[Ex04 Live GPU] Detected {gpu_env['device_name']} "
        f"({gpu_env['total_vram_mb']:.1f} MiB VRAM, CuPy {gpu_env['cupy_version']}) — "
        f"evaluating passivated vs unpassivated HgTe ({cert.active_spin_orbitals:,} spin-orbitals)...",
        flush=True,
    )

    locked_ef: Optional[float] = None
    locked_sub_win: Optional[Tuple[float, float]] = None
    locked_opt_win: Optional[Tuple[float, float]] = None
    raw_ldos_by_case: Dict[str, Dict[str, Any]] = {}
    cases_out: Dict[str, Dict[str, Any]] = {}
    peak_vram_mb = 0.0

    for case_key, surf_mode, shift_an, shift_cat in SURFACE_CASES:
        t_c0 = time.perf_counter()
        stencil = MatrixFreeZincblendeStencil.from_2bit_masks(
            repeat=mask.repeat,
            anion_codes=mask.anion_codes,
            cation_codes=mask.cation_codes,
            params=card,  # type: ignore[arg-type]
            a_ref_A=mask.a_ref_A,
            k_frac=(0.0, 0.0, 0.0),
            passivation_anion_shift_eV=float(shift_an),
            passivation_cation_shift_eV=float(shift_cat),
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
                cfg["ef_window_eV"],
            )
            if case_key == "passivated":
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
            raw_ldos_by_case[case_key] = ldos_metrics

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
                refractive_index=float(cfg["refractive_index"]),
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
        neck_g_se = ldos_metrics["bridge_only_neck_gap_se_eV"]
        opt_on = kubo_eval["optical_onset_50pct_eV"]
        opt_se = kubo_eval["optical_onset_se_eV"]
        opt_pk = kubo_eval["optical_peak_alpha_cm1"]
        opt_sh = kubo_eval["optical_peak_sheet_conductance_S"]

        cases_out[case_key] = {
            "surface_mode": surf_mode,
            "surface_shifts_eV": [float(shift_an), float(shift_cat)],
            "kpm_ldos": {
                "dtype": precision_dtype,
                "fermi_reference_eV": round(float(locked_ef), 6),
                "case_intrinsic_midgap_eV": round(float(case_ef), 6),
                "kpm_effective_sigma_eV": round(float(ldos_metrics["kpm_effective_sigma_eV"]), 6),
                "full_gap_resolved": bool(ldos_metrics["gap_resolved"]),
                "gap_resolved": bool(ldos_metrics["gap_resolved"]),
                "gap_collapsed": bool(ldos_metrics["gap_collapsed"]),
                "full_ldos_gap_eV": round(float(ldos_metrics["full_ldos_gap_eV"]), 6),
                "full_ldos_gap_se_eV": round(float(ldos_metrics["full_ldos_gap_se_eV"]), 6),
                "dot_center_gap_eV": round(float(ldos_metrics["dot_center_gap_eV"]), 6),
                "dot_center_gap_se_eV": round(float(ldos_metrics["dot_center_gap_se_eV"]), 6),
                "bridge_only_neck_gap_eV": round(float(neck_g), 6) if neck_g is not None else None,
                "bridge_only_neck_gap_se_eV": round(float(neck_g_se), 6) if neck_g_se is not None else None,
                "subgap_window_eV": [round(locked_sub_win[0], 5), round(locked_sub_win[1], 5)],
                "subgap_integrated_states_per_atom": round(
                    float(ldos_metrics["subgap_integrated_states_per_atom"]), 6
                ),
                "subgap_integrated_se_states_per_atom": round(
                    float(ldos_metrics["subgap_integrated_se_states_per_atom"]), 6
                ),
                "kpm_leakage_floor_states_per_atom": round(
                    float(ldos_metrics["kpm_leakage_floor_states_per_atom"]), 6
                ),
                "surface_subgap_states_per_atom": (
                    round(float(ldos_metrics["surface_subgap_states_per_atom"]), 6)
                    if ldos_metrics["surface_subgap_states_per_atom"] is not None
                    else None
                ),
                "core_interior_subgap_states_per_atom": (
                    round(float(ldos_metrics["core_interior_subgap_states_per_atom"]), 6)
                    if ldos_metrics["core_interior_subgap_states_per_atom"] is not None
                    else None
                ),
                "surface_to_core_subgap_ratio": (
                    round(float(ldos_metrics["surface_to_core_subgap_ratio"]), 4)
                    if ldos_metrics["surface_to_core_subgap_ratio"] is not None
                    else None
                ),
                "matvec_count": int(ldos_res["full"].matvec_count),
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
                "optical_peak_energy_eV": (
                    round(float(kubo_eval["optical_peak_energy_eV"]), 6)
                    if kubo_eval["optical_peak_energy_eV"] is not None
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
                "optical_peak_sheet_conductance_se_S": (
                    float(f"{float(kubo_eval['optical_peak_sheet_conductance_se_S']):.6e}")
                    if kubo_eval["optical_peak_sheet_conductance_se_S"] is not None
                    else None
                ),
                "statistically_significant_negative_count_2sigma": int(
                    kubo_eval["statistically_significant_negative_count_2sigma"]
                ),
                "elapsed_s": round(float(kubo_eval["elapsed_s"]), 3),
            },
            "wall_s": round(time.perf_counter() - t_c0, 3),
        }

    contrast = compute_subgap_ldos_contrast(
        raw_ldos_by_case["unpassivated_dangling"],
        raw_ldos_by_case["passivated"],
    )
    pass_leak = max(float(raw_ldos_by_case["passivated"]["kpm_leakage_floor_states_per_atom"]), 1.0e-12)
    unp_sub = float(raw_ldos_by_case["unpassivated_dangling"]["subgap_integrated_states_per_atom"])

    payload = {
        "example_id": "04_gpu_hgte_inverted_superlattice",
        "kane3d_version": kane3d.__version__,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "material": "HgTe",
        "material_card_id": card.name,
        "card_sha256": card_sha,
        "environment": {
            "backend_executed": "gpu",
            "precision_dtype": precision_dtype,
            "gpu_available": True,
            "device_name": gpu_env["device_name"],
            "cupy_version": gpu_env["cupy_version"],
            "total_vram_mb": gpu_env["total_vram_mb"],
        },
        "geometry": {
            "topology": cfg["geometry"],
            "dot_shape": cfg["dot_shape"],
            "repeat": list(cfg["repeat"]),
            "pitch_nm": round(0.1 * lx_A, 6),
            "core_diameter_nm": d_core_f,
            "neck_diameter_nm": d_neck_f,
            "neck_over_core_ratio": round(d_neck_f / d_core_f, 4),
            "vacuum_z_nm": float(cfg["vacuum_z_nm"]),
            "assumed_slab_thickness_nm": round(0.1 * lz_slab_A, 6),
            "active_atoms": int(cert.active_atoms),
            "active_spin_orbitals": int(cert.active_spin_orbitals),
            "periodic_winding_ranks": list(cert.periodic_winding_ranks),
            "region_atom_counts": mask_summary,
            "mask_sha256": mask.mask_sha256,
        },
        "cases": cases_out,
        "passivation_collapse_comparison": {
            "passivated_full_gap_eV": cases_out["passivated"]["kpm_ldos"]["full_ldos_gap_eV"],
            "unpassivated_full_gap_resolved": cases_out["unpassivated_dangling"]["kpm_ldos"][
                "full_gap_resolved"
            ],
            "passivated_subgap_states_per_atom": cases_out["passivated"]["kpm_ldos"][
                "subgap_integrated_states_per_atom"
            ],
            "unpassivated_subgap_states_per_atom": cases_out["unpassivated_dangling"]["kpm_ldos"][
                "subgap_integrated_states_per_atom"
            ],
            "passivated_kpm_leakage_floor_states_per_atom": round(pass_leak, 6),
            "unpassivated_subgap_over_passivated_kpm_leakage_floor": round(unp_sub / pass_leak, 3),
            "subgap_contrast_report": contrast,
        },
        "telemetry": {
            "total_wall_s": round(time.perf_counter() - t_total0, 3),
            "peak_vram_mb": round(peak_vram_mb, 3),
        },
    }

    _verify_hgte_payload(
        payload,
        live_cert=cert,
        live_mask=mask,
        live_card_sha=card_sha,
    )
    if out_json is not None:
        _atomic_write_json(out_json, payload)
    _print_summary(payload, mode_executed="live-gpu", out_path=out_json)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("auto", "live-gpu", "archived"),
        default="auto",
        help="Execution mode: 'live-gpu' requires CUDA GPU, 'archived' validates pre-computed GPU JSON on CPU, 'auto' selects GPU if available.",
    )
    parser.add_argument("--kpm-moments", type=int, default=1536, help="Chebyshev KPM moment order M (default: 1536).")
    parser.add_argument("--kpm-probes", type=int, default=8, help="Stochastic Rademacher probes R for KPM LDOS (default: 8).")
    parser.add_argument("--kubo-batches", type=int, default=2, help="Independent Brillouin-zone Kubo sub-batches (default: 2).")
    parser.add_argument("--kubo-probes-per-k", type=int, default=2, help="Random probes per sub-batch per k-point (default: 2).")
    parser.add_argument("--kubo-broadening-ev", type=float, default=0.06, help="Kubo Gaussian spectral broadening in eV (default: 0.06).")
    parser.add_argument("--fast", action="store_true", help="Fast Colab GPU profile (--kubo-batches 2 --kubo-probes-per-k 1 --kubo-broadening-ev 0.08).")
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
        help="Output JSON path (default: examples/reference_outputs/ex04_hgte_superlattice_colab_gpu.json).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_hgte_gpu_example(
        mode=args.mode,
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
