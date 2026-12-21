#!/usr/bin/env python3
"""Example 03 (Colab GPU-Heavy): PbSe Rock-Salt Superlattice Regional LDOS & Kubo Optics.

Models an epitaxially necked 2D square rock-salt ``PbSe`` quantum-dot superlattice
(``truncated_cube``, ``10x10x10`` repeat cell, ``5.70 nm`` core, ``3.50 nm`` neck,
``0.90 nm`` z-vacuum -> ``5,333`` active atoms, ``106,660`` ``sp3d5s*+SOC`` spin-orbitals,
certified periodic winding rank ``[2]``).

Execution modes (``--mode``):
- ``live-gpu``: Verifies ``cupy.cuda.is_available()``, logs exact CUDA GPU device name
  & VRAM (``NVIDIA L4`` on Google Colab), executes matrix-free ``complex128`` ``Pos-KB2``
  Chebyshev KPM regional LDOS (full cell, disjoint dot-center, and true bridge-only neck
  masks) plus unclipped multi-k (``Gamma + X``) Kubo-Greenwood IR optical absorption,
  cross-checks matched-pitch mesoscopic transport parity, and writes JSON output.
- ``archived``: Replays and validates the pre-computed Colab GPU reference JSON while
  re-verifying the 3D mask SHA-256, hopping-graph winding-rank certificate, and disjoint
  dot/bridge-neck atom counts live on CPU (``CUDA_VISIBLE_DEVICES=""`` safe).
- ``auto`` (default): Runs ``live-gpu`` when a CUDA GPU is available, else ``archived``.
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
    summarize_region_mask_counts,
)
from kane3d.solvers.cqd_superlattice_transport import (
    SuperlatticeQualitySpec,
    solve_cqd_superlattice_transport,
)

DEFAULT_OUT_JSON = EXAMPLES_DIR / "reference_outputs" / "ex03_pbse_superlattice_colab_gpu.json"

PBSE_SUPERLATTICE_CFG: Dict[str, Any] = {
    "material": "PbSe",
    "lattice": "rocksalt",
    "geometry": "square_2d",
    "dot_shape": "truncated_cube",
    "truncation_q": 0.45,
    "repeat": (10, 10, 10),
    "core_diameter_nm": 5.70,
    "neck_diameter_nm": 3.50,
    "vacuum_z_nm": 0.90,
    "ef_window_eV": (-0.10, 0.38),
    "refractive_index": 3.7,
    "surface_anion_shift_eV": -0.30,
    "surface_cation_shift_eV": 0.30,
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


def _build_certified_pbse_geometry() -> Tuple[Any, Any, Any, Dict[str, np.ndarray], Dict[str, Any], str]:
    cfg = PBSE_SUPERLATTICE_CFG
    card = get_material_card(cfg["material"])
    card_sha = compute_material_card_sha256(card)
    raw_a0 = card.a0_A
    a0_A = float(
        raw_a0.get(cfg["material"], next(iter(raw_a0.values())))
        if isinstance(raw_a0, dict)
        else raw_a0
    )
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


def _verify_pbse_payload(
    payload: Dict[str, Any],
    *,
    live_cert: Any,
    live_mask: Any,
    live_card_sha: str,
    live_region_counts: Dict[str, Any],
) -> None:
    geom = payload["geometry"]
    kpm = payload["kpm_ldos"]
    kubo = payload["kubo_optics"]

    if int(geom["active_atoms"]) != 5333 or int(geom["active_spin_orbitals"]) != 106660:
        raise AssertionError(
            f"Expected 5,333 atoms / 106,660 spin-orbitals, got {geom['active_atoms']} / {geom['active_spin_orbitals']}."
        )
    if int(live_cert.active_atoms) != 5333 or int(live_cert.active_spin_orbitals) != 106660:
        raise AssertionError("Live CPU hopping-graph atom/orbital count mismatch.")
    if geom["mask_sha256"] != live_mask.mask_sha256:
        raise AssertionError(
            f"Archived mask_sha256 ({geom['mask_sha256']}) != live CPU mask ({live_mask.mask_sha256})."
        )
    if payload["card_sha256"] != live_card_sha:
        raise AssertionError(
            f"Archived card_sha256 ({payload['card_sha256']}) != live card ({live_card_sha})."
        )
    if list(geom["periodic_winding_ranks"]) != [2]:
        raise AssertionError(f"Expected winding rank [2], got {geom['periodic_winding_ranks']}.")
    if not (
        bool(live_region_counts["dot_and_bridge_neck_disjoint"])
        and bool(live_region_counts["bridge_neck_strictly_inside_epitaxial_bridge"])
    ):
        raise AssertionError("Disjoint dot-center / bridge-only neck region mask invariant failed.")

    if not bool(kpm["gap_resolved"]):
        raise AssertionError("Expected PbSe full KPM LDOS gap to be statistically resolved.")
    if not (0.85 <= float(kpm["full_ldos_gap_eV"]) <= 1.35):
        raise AssertionError(f"Unexpected PbSe full_ldos_gap_eV={kpm['full_ldos_gap_eV']}.")

    if not (bool(kubo["resolved"]) and bool(kubo["peak_positive_resolved"])):
        raise AssertionError(f"Kubo optical response not resolved: {kubo.get('resolution_status')}.")
    if float(kubo["optical_peak_alpha_cm1"]) <= 100000.0:
        raise AssertionError(
            f"Expected strong interband absorption peak > 100,000 cm^-1, got {kubo['optical_peak_alpha_cm1']}."
        )
    z_score = float(kubo["optical_peak_z_score"])
    if z_score <= 10.0:
        raise AssertionError(f"Expected Kubo optical peak z-score > 10, got {z_score:.3f}.")
    sig_neg = int(kubo["statistically_significant_negative_count_2sigma"])
    if sig_neg != 0:
        raise AssertionError(
            f"Expected 0 statistically significant (>2 sigma) negative absorption samples, got {sig_neg}."
        )


def _print_summary(payload: Dict[str, Any], *, mode_executed: str, out_path: Optional[Path]) -> None:
    env = payload["environment"]
    geom = payload["geometry"]
    rc = geom["region_atom_counts"]
    kpm = payload["kpm_ldos"]
    kubo = payload["kubo_optics"]
    meso = payload["mesoscopic_parity_comparison"]

    print("=" * 80)
    print(f"kane3d Example 03 — PbSe Rock-Salt Superlattice LDOS & Kubo Optics [{mode_executed}]")
    print("=" * 80)
    print(
        f"  GPU / Environment       : {env['device_name']} (VRAM={env['total_vram_mb']:.1f} MiB, "
        f"CuPy={env['cupy_version']}, dtype={env['precision_dtype']})"
    )
    print(
        f"  Certified geometry      : 10x10x10 truncated_cube (D={geom['core_diameter_nm']:.2f} nm, "
        f"d_neck={geom['neck_diameter_nm']:.2f} nm, pitch={geom['pitch_nm']:.2f} nm)"
    )
    print(
        f"  Hilbert space & graph   : {geom['active_atoms']:,} atoms -> {geom['active_spin_orbitals']:,} spin-orbitals, "
        f"winding={geom['periodic_winding_ranks']}"
    )
    print(
        f"  Disjoint region masks   : dot_center={rc['dot_center_atoms']} atoms, "
        f"bridge_only_neck={rc['bridge_only_neck_atoms']} atoms, surface={rc['surface_atoms']} atoms "
        f"(disjoint={rc['dot_and_bridge_neck_disjoint']})"
    )
    print(
        f"  Pos-KB2 KPM LDOS gaps   : full={kpm['full_ldos_gap_eV']:.4f} +/- {kpm['full_ldos_gap_se_eV']:.4f} eV | "
        f"dot={kpm['dot_center_gap_eV']:.4f} eV | bridge_neck={kpm['bridge_only_neck_gap_eV']:.4f} eV "
        f"({kpm['elapsed_s']:.2f} s)"
    )
    print(
        f"  Unclipped Kubo optics   : onset_50%={kubo['optical_onset_50pct_eV']:.4f} eV "
        f"(lambda_c={kubo['optical_cutoff_wavelength_um']:.4f} um), "
        f"alpha_peak={kubo['optical_peak_alpha_cm1']:,.1f} cm^-1 (z={kubo['optical_peak_z_score']:.2f})"
    )
    print(
        f"  Positivity & 2D sheet G : G_sheet_peak={kubo['optical_peak_sheet_conductance_S']:.3e} S, "
        f">2sigma negative samples={kubo['statistically_significant_negative_count_2sigma']} "
        f"({kubo['elapsed_s']:.2f} s)"
    )
    print(
        f"  Mesoscopic cross-check  : pitch_mismatch={meso['pitch_mismatch_nm']:.6f} nm, "
        f"meso E_g_qp={meso['mesoscopic_quasiparticle_gap_eV']:.4f} eV, "
        f"|F_LF|^2={meso['mesoscopic_local_field_factor_sq']:.4f}"
    )
    if out_path is not None:
        print(f"  JSON artifact           : {_rel_display_path(out_path)}")
    print("=" * 80)


def run_pbse_gpu_example(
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
    """Execute Example 03 in ``auto``, ``live-gpu``, or ``archived`` mode."""
    if mode not in ("auto", "live-gpu", "archived"):
        raise ValueError(f"Unsupported --mode {mode!r}; expected 'auto', 'live-gpu', or 'archived'.")

    if fast:
        kubo_batches = 2
        kubo_probes_per_k = 1
        kubo_broadening_eV = max(float(kubo_broadening_eV), 0.08)

    card, mask, cert, reg_masks, mask_summary, card_sha = _build_certified_pbse_geometry()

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
        _verify_pbse_payload(
            payload,
            live_cert=cert,
            live_mask=mask,
            live_card_sha=card_sha,
            live_region_counts=mask_summary,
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
    cfg = PBSE_SUPERLATTICE_CFG
    t_t0 = time.perf_counter()
    precision_dtype = "c128"
    k_pts = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)]
    k_wts = [0.5, 0.5]

    print(
        f"[Ex03 Live GPU] Detected {gpu_env['device_name']} "
        f"({gpu_env['total_vram_mb']:.1f} MiB VRAM, CuPy {gpu_env['cupy_version']}) — "
        f"building {cert.active_spin_orbitals:,}-orbital PbSe stencil...",
        flush=True,
    )

    stencil = MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=mask.repeat,
        anion_codes=mask.anion_codes,
        cation_codes=mask.cation_codes,
        params=card.to_gpu_stencil_params(),  # type: ignore[union-attr]
        a_ref_A=mask.a_ref_A,
        k_frac=(0.0, 0.0, 0.0),
        include_nnn=False,
        surface_anion_shift_eV=float(cfg["surface_anion_shift_eV"]),
        surface_cation_shift_eV=float(cfg["surface_cation_shift_eV"]),
    )

    try:
        e_grid = np.linspace(-2.2, 2.4, 921, dtype=np.float64)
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

        lx_A = mask.repeat[0] * float(mask.a_ref_A)
        ly_A = mask.repeat[1] * float(mask.a_ref_A)
        d_core_f = float(cfg["core_diameter_nm"])
        d_neck_f = float(cfg["neck_diameter_nm"])
        lz_slab_A = max(10.0 * d_core_f, lx_A * 0.85)
        atomistic_pitch_nm = 0.1 * lx_A

        omega_opt = np.linspace(0.08, 2.10, 120, dtype=np.float64)
        kubo_eval = evaluate_multik_batched_kubo_optics(
            stencil,
            omega_eV=omega_opt,
            fermi_eV=ef_mid,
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
            gap_hint_eV=max(float(ldos_metrics["full_ldos_gap_eV"]), 0.25),
            backend="gpu",
            dtype=precision_dtype,
            seed=1729,
        )

        peak_vram_mb = max(
            float(ldos_res["full"].peak_vram_mb),
            float(kubo_eval["peak_vram_mb"]),
            float(cp.get_default_memory_pool().total_bytes()) / (1024.0 * 1024.0),
        )
    finally:
        if hasattr(stencil, "free_gpu"):
            stencil.free_gpu()
        del stencil
        cp.get_default_memory_pool().free_all_blocks()
        gc.collect()

    # Matched-pitch mesoscopic parity check
    neck_rem = max(1.0 - d_neck_f / d_core_f, 1.0e-6)
    matched_lig_nm = max(0.0, (atomistic_pitch_nm - d_core_f) / neck_rem)
    meso_rep = solve_cqd_superlattice_transport(
        SuperlatticeQualitySpec(
            material="PbSe",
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
    )
    meso_slab_nm = max(d_core_f + 0.2, float(meso_rep.pitch_nm))
    meso_pk_sig = float(np.max(np.asarray(meso_rep.sigma_re_spectrum_S_m, dtype=np.float64)))
    meso_sheet_scr = meso_pk_sig * (meso_slab_nm * 1.0e-9)
    meso_sheet_unscr = meso_sheet_scr / max(float(meso_rep.local_field_factor_sq), 1.0e-12)

    stride_s = max(1, len(omega_opt) // 16)
    wall_s = round(time.perf_counter() - t_t0, 3)

    neck_gap_v = ldos_metrics["bridge_only_neck_gap_eV"]
    neck_se_v = ldos_metrics["bridge_only_neck_gap_se_eV"]
    opt_on_v = kubo_eval["optical_onset_50pct_eV"]
    opt_se_v = kubo_eval["optical_onset_se_eV"]
    opt_pk_v = kubo_eval["optical_peak_alpha_cm1"]
    opt_sh_v = kubo_eval["optical_peak_sheet_conductance_S"]

    payload = {
        "example_id": "03_gpu_pbse_rocksalt_superlattice",
        "kane3d_version": kane3d.__version__,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "material": "PbSe",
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
        "kpm_settings": {
            "dtype": precision_dtype,
            "kernel": "pos_kb2",
            "kernel_beta": 6.0,
            "n_moments": int(kpm_moments),
            "n_probes": int(kpm_probes),
            "k_points": [list(k) for k in k_pts],
            "k_weights": k_wts,
        },
        "kubo_settings": {
            "dtype": precision_dtype,
            "broadening_eV": float(kubo_broadening_eV),
            "n_subbatches": int(kubo_batches),
            "probes_per_subbatch_per_k": int(kubo_probes_per_k),
            "total_probe_k_evaluations": int(kubo_batches) * len(k_pts) * int(kubo_probes_per_k),
            "k_points": [list(k) for k in k_pts],
            "k_weights": k_wts,
        },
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
            "full_ldos_gap_eV": round(float(ldos_metrics["full_ldos_gap_eV"]), 6),
            "full_ldos_gap_se_eV": round(float(ldos_metrics["full_ldos_gap_se_eV"]), 6),
            "dot_center_gap_eV": round(float(ldos_metrics["dot_center_gap_eV"]), 6),
            "dot_center_gap_se_eV": round(float(ldos_metrics["dot_center_gap_se_eV"]), 6),
            "bridge_only_neck_gap_eV": round(float(neck_gap_v), 6) if neck_gap_v is not None else None,
            "bridge_only_neck_gap_se_eV": round(float(neck_se_v), 6) if neck_se_v is not None else None,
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
            "optical_onset_50pct_eV": round(float(opt_on_v), 6) if opt_on_v is not None else None,
            "optical_onset_se_eV": round(float(opt_se_v), 6) if opt_se_v is not None else None,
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
            "optical_peak_alpha_cm1": round(float(opt_pk_v), 2) if opt_pk_v is not None else None,
            "optical_peak_z_score": (
                round(float(kubo_eval["optical_peak_z_score"]), 3)
                if kubo_eval["optical_peak_z_score"] is not None
                else None
            ),
            "optical_peak_sheet_conductance_S": (
                float(f"{float(opt_sh_v):.6e}") if opt_sh_v is not None else None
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
        },
        "mesoscopic_parity_comparison": {
            "atomistic_pitch_nm": round(atomistic_pitch_nm, 6),
            "mesoscopic_pitch_nm": round(float(meso_rep.pitch_nm), 6),
            "pitch_mismatch_nm": round(atomistic_pitch_nm - float(meso_rep.pitch_nm), 6),
            "mesoscopic_quasiparticle_gap_eV": round(float(meso_rep.quasiparticle_gap_eV), 6),
            "mesoscopic_optical_gap_with_exciton_eV": round(float(meso_rep.optical_gap_eV), 6),
            "mesoscopic_local_field_factor_sq": round(float(meso_rep.local_field_factor_sq), 6),
            "mesoscopic_peak_sheet_conductance_screened_S": float(f"{meso_sheet_scr:.6e}"),
            "mesoscopic_peak_sheet_conductance_unscreened_S": float(f"{meso_sheet_unscr:.6e}"),
            "mesoscopic_conduction_bw_meV": round(
                1000.0 * float(meso_rep.conduction_miniband_width_eV), 2
            ),
            "mesoscopic_valence_bw_meV": round(
                1000.0 * float(meso_rep.valence_miniband_width_eV), 2
            ),
        },
        "telemetry": {
            "wall_s": wall_s,
            "peak_vram_mb": round(peak_vram_mb, 3),
        },
    }

    _verify_pbse_payload(
        payload,
        live_cert=cert,
        live_mask=mask,
        live_card_sha=card_sha,
        live_region_counts=mask_summary,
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
        help="Output JSON path (default: examples/reference_outputs/ex03_pbse_superlattice_colab_gpu.json).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_pbse_gpu_example(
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
