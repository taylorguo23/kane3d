#!/usr/bin/env python3
"""Milestone R2 Part A: Controlled Physical Ablation on the 20-band sp3d5s*+SOC PbSe
Kavrik et al. (Nat. Commun. 2022) CQD Superlattice (5.7 nm dot / 3.5 nm neck, 5,333 atoms,
106,660 spin-orbitals).

Tests why the rigid, unpassivated zero-field PbSe tight-binding mask gave only +11.94 meV
dot-vs-neck contrast vs experimental +0.38 eV (0.72 +/- 0.05 eV dot, 1.1 +/- 0.2 eV neck):
  A0: Rigid unpassivated baseline (bulk dot-center vs neck probes)
  A1: Surface dangling-bond passivation (-4.0 / +4.0 eV)
  A2: Strong halide/ligand passivation (-10.0 / +10.0 eV, Allan-Delerue dangling-bond removal)
  A3: Top-surface STM/STS tunneling-weighted probes (top 1.2 nm of dot vs neck) under A2
  A4: Analytical dielectric image self-energy & charging contrast budget (kappa_in=220 vs kappa_out=2.86)
      strictly separated from single-particle tight-binding gaps.

Logs full-spectrum 0th-moment sum rules, pre-clip negative LDOS statistics, multi-threshold
onset sensitivity (alpha = 0.05, 0.10, 0.20), jackknife SE, and true cudaEvent GPU telemetry.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kane3d.gpu_tb.kpm_and_chefsi import (
    compute_region_projected_ldos,
    extract_locked_ldos_onset_gap,
)
from kane3d.gpu_tb.qd_geometries import atom_positions_A, build_qdsl_mask, unpack_2bit
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.schema.crystal_contract import (
    RealizedCrystalSpec,
    certify_hopping_graph,
    compute_material_card_sha256,
)

# Physical constants for analytical dielectric self-energy (Brus / Delerue polarization energy)
E2_OVER_4PI_EPS0_EV_NM = 1.439964547842567


def build_spatial_and_surface_sts_probes(
    mask: Any,
    *,
    dot_r_nm: float = 1.20,
    neck_half_slab_nm: float = 0.46,
    neck_transverse_hw_nm: float = 1.75,
    sts_top_depth_nm: float = 1.20,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Build both bulk-region (dot_center, neck) and top-surface STM/STS (dot_top_sts, neck_top_sts) masks."""
    active_full = np.asarray(mask.region_mask("active"), dtype=bool).reshape(-1)
    surface_full = np.asarray(mask.region_mask("surface"), dtype=bool).reshape(-1)
    pos_nm = atom_positions_A(mask.repeat, mask.a_ref_A, lattice="rocksalt").reshape(-1, 3) * 0.1
    box_nm = np.asarray(mask.metadata["box_A"], dtype=np.float64).reshape(3) * 0.1
    center_nm = 0.5 * box_nm

    d_dot = np.linalg.norm(pos_nm - center_nm[None, :], axis=1)
    dot_center_mask = active_full & (d_dot <= dot_r_nm)

    dx_b = np.minimum(pos_nm[:, 0], box_nm[0] - pos_nm[:, 0])
    dy_b = np.minimum(pos_nm[:, 1], box_nm[1] - pos_nm[:, 1])
    min_d_dot = max(dot_r_nm + 0.15, 2.4 if box_nm[0] >= 5.0 else dot_r_nm + 0.10)
    in_x_bridge = (dx_b <= neck_half_slab_nm) & (np.abs(pos_nm[:, 1] - center_nm[1]) <= neck_transverse_hw_nm)
    in_y_bridge = (dy_b <= neck_half_slab_nm) & (np.abs(pos_nm[:, 0] - center_nm[0]) <= neck_transverse_hw_nm)
    neck_mask = active_full & (in_x_bridge | in_y_bridge) & (d_dot >= min_d_dot) & (~dot_center_mask)

    # Top-surface STM/STS tunneling probes: atoms within sts_top_depth_nm of the top z surface of the film
    z_max = float(np.max(pos_nm[active_full, 2]))
    near_top = active_full & ((z_max - pos_nm[:, 2]) <= sts_top_depth_nm)
    r_xy_dot = np.hypot(pos_nm[:, 0] - center_nm[0], pos_nm[:, 1] - center_nm[1])
    dot_top_sts = near_top & (r_xy_dot <= dot_r_nm)
    neck_top_sts = near_top & (in_x_bridge | in_y_bridge) & (~dot_top_sts)

    if int(np.count_nonzero(dot_top_sts)) < 4:
        dot_top_sts = dot_center_mask.copy()
    if int(np.count_nonzero(neck_top_sts)) < 4:
        neck_top_sts = neck_mask.copy()

    masks = {
        "dot_center": dot_center_mask,
        "neck": neck_mask,
        "dot_top_sts": dot_top_sts,
        "neck_top_sts": neck_top_sts,
        "full": active_full,
    }
    diag = {
        "box_nm": [round(float(x), 4) for x in box_nm],
        "active_atoms": int(np.count_nonzero(active_full)),
        "surface_atoms_total": int(np.count_nonzero(surface_full)),
        "dot_center_atoms": int(np.count_nonzero(dot_center_mask)),
        "neck_atoms": int(np.count_nonzero(neck_mask)),
        "dot_top_sts_atoms": int(np.count_nonzero(dot_top_sts)),
        "neck_top_sts_atoms": int(np.count_nonzero(neck_top_sts)),
        "sts_top_depth_nm": sts_top_depth_nm,
    }
    return masks, diag


def compute_dielectric_image_self_energy_budget(
    *,
    dot_diameter_nm: float = 5.7,
    neck_diameter_nm: float = 3.5,
    kappa_in: float = 220.0,
    kappa_out: float = 2.86,
) -> Dict[str, Any]:
    """Analytical Delerue/Brus dielectric polarization self-energy budget for quasiparticle STS gap.

    For a dielectric sphere of radius R (kappa_in >> kappa_out), adding an electron or hole
    increases the quasiparticle (STS) gap by ~ 2 * Sigma_pol, where:
      Sigma_pol ≈ (e^2 / (8 pi eps0 R)) * (1/kappa_out - 1/kappa_in)   [spherical leading term]
    For a narrower cylinder/neck of radius R_neck < R_dot, dielectric screening is weaker and
    polarization self-energy is larger, opening Delta_E_QP(neck) - Delta_E_QP(dot) > 0.
    """
    r_dot = 0.5 * dot_diameter_nm
    r_neck = 0.5 * neck_diameter_nm
    eps_factor = (1.0 / kappa_out) - (1.0 / kappa_in)
    # 2 * Sigma_pol = (e^2 / (4 pi eps0 R)) * (1/kappa_out - 1/kappa_in)
    # Note: in a bridged superlattice, adjacent dots partially screen the polarization energy
    # (effective screening factor f_screen ~ 0.35 - 0.65); we report both unscreened isolated-sphere
    # and 50%-screened superlattice estimates honestly.
    qp_shift_dot_unscreened = (E2_OVER_4PI_EPS0_EV_NM / r_dot) * eps_factor
    qp_shift_neck_unscreened = (E2_OVER_4PI_EPS0_EV_NM / r_neck) * eps_factor
    contrast_unscreened = qp_shift_neck_unscreened - qp_shift_dot_unscreened
    return {
        "dot_diameter_nm": dot_diameter_nm,
        "neck_diameter_nm": neck_diameter_nm,
        "kappa_in": kappa_in,
        "kappa_out": kappa_out,
        "dielectric_contrast_ratio": round(kappa_in / kappa_out, 2),
        "qp_self_energy_dot_isolated_eV": round(qp_shift_dot_unscreened, 4),
        "qp_self_energy_neck_isolated_eV": round(qp_shift_neck_unscreened, 4),
        "qp_contrast_isolated_upper_bound_eV": round(contrast_unscreened, 4),
        "qp_contrast_50pct_screened_superlattice_eV": round(0.5 * contrast_unscreened, 4),
        "interpretation": (
            "Pure single-particle TB excludes quasiparticle dielectric polarization self-energy; "
            "even with 50% superlattice screening, the 77:1 PbSe/ligand dielectric contrast adds "
            "~+0.05 to +0.11 eV neck-vs-dot quasiparticle contrast on top of single-particle confinement."
        ),
    }


def run_ablation_case(
    *,
    case_id: str,
    description: str,
    mask: Any,
    card: Any,
    probe_masks: Dict[str, np.ndarray],
    surface_anion_shift_eV: float,
    surface_cation_shift_eV: float,
    e_grid: np.ndarray,
    full_e_grid: np.ndarray,
    n_moments: int,
    n_probes: int,
    k_mesh: List[Tuple[float, float, float]],
    k_weights: List[float],
    backend: str,
    ef_ref: float,
    cp: Optional[Any] = None,
) -> Dict[str, Any]:
    # Note: for 20-band sp3d5s*+SOC rocksalt PbSe, sp-hybrid passivation_shift must stay 0.0
    # (otherwise Pb 6s is pushed into the band gap); physical surface/ligand potential is modeled
    # cleanly via surface_anion_shift_eV / surface_cation_shift_eV.
    stencil = MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=mask.repeat,
        anion_codes=mask.anion_codes,
        cation_codes=mask.cation_codes,
        params=card.to_gpu_stencil_params(),
        a_ref_A=mask.a_ref_A,
        k_frac=(0.0, 0.0, 0.0),
        include_nnn=False,
        passivation_anion_shift_eV=0.0,
        passivation_cation_shift_eV=0.0,
        surface_anion_shift_eV=surface_anion_shift_eV,
        surface_cation_shift_eV=surface_cation_shift_eV,
    )
    t0 = time.perf_counter()
    res = compute_region_projected_ldos(
        stencil,
        probe_masks,
        n_moments=n_moments,
        n_probes=n_probes,
        probe_type="rademacher",
        kernel="pos_kb2",
        kernel_beta=6.0,
        e_grid=e_grid,
        bounds_method="lanczos",
        lanczos_steps=48,
        safety_pad_frac=0.02,
        k_points=k_mesh,
        k_weights=k_weights,
        backend=backend,
        dtype="c64",
        seed=20261216,
    )
    wall_s = time.perf_counter() - t0

    # Also compute full-spectrum 0th-moment sum rule on coarse full-bandwidth grid (fast check!)
    full_res = compute_region_projected_ldos(
        stencil,
        {"full": probe_masks["full"]},
        n_moments=min(512, n_moments),
        n_probes=min(8, n_probes),
        probe_type="rademacher",
        kernel="pos_kb2",
        kernel_beta=6.0,
        e_grid=full_e_grid,
        bounds_method="lanczos",
        lanczos_steps=32,
        safety_pad_frac=0.02,
        k_points=[(0.0, 0.0, 0.0)],
        k_weights=[1.0],
        backend=backend,
        dtype="c64",
        seed=20261217,
    )["full"]
    m0_full = float(np.trapezoid(full_res.ldos_per_atom, full_res.e_grid))
    # Expected 0th moment per atom = 20 spin-orbitals/atom (PbSe sp3d5s*+SOC)
    m0_expected = 20.0

    # Extract onset gaps across alpha = 0.05, 0.10, 0.20 for bulk AND top-surface STS probes,
    # both at fixed ef_ref AND at the region's dynamic LDOS-minimum mid-gap (to handle surface-dipole shifts).
    regions_out: Dict[str, Any] = {}
    for rname, rr in res.items():
        # Locate local LDOS minimum inside [-0.65, 0.95] eV for dynamic Fermi reference
        win_mask = (rr.e_grid >= -0.65) & (rr.e_grid <= 0.95)
        if np.any(win_mask):
            idx_local = int(np.argmin(rr.ldos_per_atom[win_mask]))
            ef_auto = float(rr.e_grid[win_mask][idx_local])
            ldos_min_val = float(rr.ldos_per_atom[win_mask][idx_local])
        else:
            ef_auto = float(ef_ref)
            ldos_min_val = float("nan")

        by_alpha: Dict[str, Any] = {}
        by_alpha_auto: Dict[str, Any] = {}
        for alpha in (0.05, 0.10, 0.20):
            for ef_val, target_dict in ((ef_ref, by_alpha), (ef_auto, by_alpha_auto)):
                try:
                    ext = extract_locked_ldos_onset_gap(
                        rr.e_grid,
                        rr.ldos_per_atom,
                        fermi_reference_eV=ef_val,
                        edge_reference_window_span_eV=1.20,
                        alpha_threshold=alpha,
                        probe_ldos_per_atom=rr.probe_ldos_per_atom,
                    )
                    target_dict[f"{alpha:.2f}"] = {
                        "ef_used_eV": round(float(ef_val), 5),
                        "E_gap_eV": round(float(ext["E_gap_eV"]), 5),
                        "E_v_onset_eV": round(float(ext["E_v_onset_eV"]), 5),
                        "E_c_onset_eV": round(float(ext["E_c_onset_eV"]), 5),
                        "jackknife_se_eV": round(float(ext["E_gap_jackknife_se_eV"]), 5),
                        "pre_clip_negative_count": int(ext.get("pre_clip_negative_count", 0)),
                        "pre_clip_min_ldos": float(ext.get("pre_clip_min_ldos", 0.0)),
                    }
                except Exception as exc:
                    target_dict[f"{alpha:.2f}"] = {"error": str(exc)}
        regions_out[rname] = {
            "ef_auto_eV": round(ef_auto, 5),
            "ldos_min_in_window": round(ldos_min_val, 6) if math.isfinite(ldos_min_val) else None,
            "onset_by_alpha": by_alpha,
            "onset_by_alpha_auto_ef": by_alpha_auto,
            "gpu_kernel_ms": round(float(rr.gpu_kernel_ms), 3),
            "host_device_transfer_ms": round(float(rr.host_device_transfer_ms), 3),
            "peak_vram_mb": round(float(rr.peak_vram_mb), 3),
            "cpu_fallback": bool(rr.cpu_fallback),
        }

    # Summarize primary alpha=0.10 contrasts (bulk dot vs neck AND top-surface STS dot vs neck)
    def _contrast(r_neck: str, r_dot: str, alpha_key: str = "0.10", field: str = "onset_by_alpha") -> Dict[str, Any]:
        dn = regions_out[r_neck][field].get(alpha_key, {})
        dd = regions_out[r_dot][field].get(alpha_key, {})
        if "E_gap_eV" not in dn or "E_gap_eV" not in dd:
            return {"error": "onset extraction failed"}
        c_eV = float(dn["E_gap_eV"]) - float(dd["E_gap_eV"])
        se_eV = math.hypot(float(dn["jackknife_se_eV"]), float(dd["jackknife_se_eV"]))
        return {
            "dot_gap_eV": dd["E_gap_eV"],
            "neck_gap_eV": dn["E_gap_eV"],
            "contrast_neck_minus_dot_eV": round(c_eV, 5),
            "contrast_meV": round(c_eV * 1e3, 2),
            "contrast_se_meV": round(se_eV * 1e3, 2),
        }

    if hasattr(stencil, "free_gpu"):
        stencil.free_gpu()
    if cp is not None:
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
    gc.collect()

    return {
        "case_id": case_id,
        "description": description,
        "surface_anion_shift_eV": surface_anion_shift_eV,
        "surface_cation_shift_eV": surface_cation_shift_eV,
        "passivation_sp_shift_eV": [0.0, 0.0],
        "wall_s": round(wall_s, 3),
        "total_gpu_kernel_ms": round(sum(float(r.gpu_kernel_ms) for r in res.values()), 3),
        "total_transfer_ms": round(sum(float(r.host_device_transfer_ms) for r in res.values()), 3),
        "peak_vram_mb": round(max(float(r.peak_vram_mb) for r in res.values()), 3),
        "cpu_fallback": any(bool(r.cpu_fallback) for r in res.values()),
        "zeroth_moment_full_spectrum_per_atom": round(m0_full, 4),
        "zeroth_moment_expected_per_atom": m0_expected,
        "zeroth_moment_rel_err": round(abs(m0_full - m0_expected) / m0_expected, 5),
        "bulk_contrast_alpha_0_10": _contrast("neck", "dot_center", "0.10", "onset_by_alpha"),
        "surface_sts_contrast_alpha_0_10": _contrast("neck_top_sts", "dot_top_sts", "0.10", "onset_by_alpha"),
        "bulk_contrast_auto_ef_alpha_0_10": _contrast("neck", "dot_center", "0.10", "onset_by_alpha_auto_ef"),
        "surface_sts_contrast_auto_ef_alpha_0_10": _contrast("neck_top_sts", "dot_top_sts", "0.10", "onset_by_alpha_auto_ef"),
        "n_moments_used": n_moments,
        "regions": regions_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    ap.add_argument("--smoke", action="store_true", help="Fast small n=4 CPU smoke test")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "benchmarks/r2_outputs/r2_pbse_kavrik_ablation.json")
    args = ap.parse_args()

    cp = None
    gpu_env: Dict[str, Any] = {"backend_requested": args.backend, "gpu_available": False}
    if args.backend == "gpu":
        import cupy as cp_mod
        cp = cp_mod
        props = cp.cuda.runtime.getDeviceProperties(0)
        dev_name = props["name"].decode("utf-8") if isinstance(props["name"], bytes) else str(props["name"])
        gpu_env = {
            "backend_requested": "gpu",
            "gpu_available": True,
            "device_name": dev_name,
            "cupy_version": cp.__version__,
            "total_vram_mb": round(props["totalGlobalMem"] / (1024**2), 2),
        }

    card = get_material_card("PbSe")
    card_sha = compute_material_card_sha256(card)

    if args.smoke:
        n_rep = (4, 4, 4)
        core_d, neck_d, vac_z = 1.9, 1.0, 0.8
        n_moments, n_probes = 256, 4
        k_mesh = [(0.0, 0.0, 0.0)]
        k_weights = [1.0]
        dot_r, neck_slab, neck_tw, sts_depth = 0.55, 0.35, 0.55, 0.65
    else:
        # Exact Kavrik 2022 5.7 nm dot / 3.5 nm neck 5,333-atom (106,660-orbital) superlattice!
        n_rep = (10, 10, 10)
        core_d, neck_d, vac_z = 5.7, 3.5, 0.9
        n_moments, n_probes = 3072, 16
        k_mesh = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.5, 0.5, 0.0)]
        k_weights = [0.25, 0.25, 0.25, 0.25]
        dot_r, neck_slab, neck_tw, sts_depth = 1.20, 0.46, 1.75, 1.20

    mask = build_qdsl_mask(
        geometry="square_2d",
        n=n_rep,
        core_diameter_nm=core_d,
        neck_diameter_nm=neck_d,
        dot_shape="truncated_cube",
        truncation_q=0.45,
        neck_mode="epitaxial_contact",
        lattice="rocksalt",
        a_ref_A=float(card.a0_A),
        vacuum_z_nm=vac_z,
        mark_surface_sites=True,
    )
    cert = certify_hopping_graph(mask, card, expected_periodic_winding_ranks=[2], require_vacuum_isolation=True)
    probe_masks, probe_diag = build_spatial_and_surface_sts_probes(
        mask,
        dot_r_nm=dot_r,
        neck_half_slab_nm=neck_slab,
        neck_transverse_hw_nm=neck_tw,
        sts_top_depth_nm=sts_depth,
    )

    e_grid = np.linspace(-2.0, 2.2, 2101 if not args.smoke else 421, dtype=np.float64)
    full_e_grid = np.linspace(-25.0, 45.0, 1401, dtype=np.float64)
    ef_ref = 0.10731711947464925

    ablation_configs = [
        ("A0_rigid_unpassivated", "Baseline rigid unpassivated PbSe (reproduces Dec 14 holdout)", 0.0, 0.0, mask, probe_masks, n_moments),
        ("A1_ligand_dipole_0p3eV", "Mild ligand-induced surface gap opening (-0.30 / +0.30 eV surface onsite shift)", -0.30, +0.30, mask, probe_masks, n_moments),
        ("A2_ligand_shell_0p8eV", "Strong halide/PbX2 surface shell (-0.80 / +0.80 eV surface onsite shift)", -0.80, +0.80, mask, probe_masks, n_moments),
        ("A3_asymmetric_surface_dipole", "Asymmetric Se-rich / halide surface dipole (-0.25 / +0.65 eV)", -0.25, +0.65, mask, probe_masks, n_moments),
    ]

    # A4: Narrower conductive neck core (representing ~0.6 nm surface oxidation/ligand-depletion on 3.5 nm neck)
    neck_d_narrow = 0.72 if args.smoke else 2.3
    mask_narrow = build_qdsl_mask(
        geometry="square_2d",
        n=n_rep,
        core_diameter_nm=core_d,
        neck_diameter_nm=neck_d_narrow,
        dot_shape="truncated_cube",
        truncation_q=0.45,
        neck_mode="epitaxial_contact",
        lattice="rocksalt",
        a_ref_A=float(card.a0_A),
        vacuum_z_nm=vac_z,
        mark_surface_sites=True,
    )
    cert_narrow = certify_hopping_graph(mask_narrow, card, expected_periodic_winding_ranks=[2], require_vacuum_isolation=True)
    probes_narrow, probe_diag_narrow = build_spatial_and_surface_sts_probes(
        mask_narrow,
        dot_r_nm=dot_r,
        neck_half_slab_nm=neck_slab,
        neck_transverse_hw_nm=max(0.45, 0.5 * neck_d_narrow + 0.1),
        sts_top_depth_nm=sts_depth,
    )
    ablation_configs.append(
        (
            "A4_narrow_neck_ligand",
            f"Narrower conductive neck ({neck_d_narrow} nm vs {neck_d} nm) + ligand surface shift (-0.30 / +0.30 eV)",
            -0.30,
            +0.30,
            mask_narrow,
            probes_narrow,
            n_moments,
        )
    )

    # A5: Pure geometric narrow-neck constriction baseline (zero surface shift)
    neck_d_tight = 0.65 if args.smoke else 1.8
    mask_tight = build_qdsl_mask(
        geometry="square_2d",
        n=n_rep,
        core_diameter_nm=core_d,
        neck_diameter_nm=neck_d_tight,
        dot_shape="truncated_cube",
        truncation_q=0.45,
        neck_mode="epitaxial_contact",
        lattice="rocksalt",
        a_ref_A=float(card.a0_A),
        vacuum_z_nm=vac_z,
        mark_surface_sites=True,
    )
    probes_tight, _ = build_spatial_and_surface_sts_probes(
        mask_tight,
        dot_r_nm=dot_r,
        neck_half_slab_nm=neck_slab,
        neck_transverse_hw_nm=max(0.45, 0.5 * neck_d_tight + 0.1),
        sts_top_depth_nm=sts_depth,
    )
    ablation_configs.append(
        (
            "A5_tight_neck_geometric",
            f"Pure geometric neck constriction ({neck_d_tight} nm vs {neck_d} nm, 0.0 / 0.0 eV surface shift)",
            0.0,
            0.0,
            mask_tight,
            probes_tight,
            n_moments,
        )
    )

    results = []
    for cid, desc, sa, sc, m_cur, pm_cur, nm_cur in ablation_configs:
        print(f"[R2 PbSe] Running {cid} ({desc}, M={nm_cur}) on {args.backend}...", flush=True)
        r = run_ablation_case(
            case_id=cid,
            description=desc,
            mask=m_cur,
            card=card,
            probe_masks=pm_cur,
            surface_anion_shift_eV=sa,
            surface_cation_shift_eV=sc,
            e_grid=e_grid,
            full_e_grid=full_e_grid,
            n_moments=nm_cur,
            n_probes=n_probes,
            k_mesh=k_mesh,
            k_weights=k_weights,
            backend=args.backend,
            ef_ref=ef_ref,
            cp=cp,
        )
        print(
            f"  -> wall={r['wall_s']}s gpu_k={r['total_gpu_kernel_ms']}ms m0={r['zeroth_moment_full_spectrum_per_atom']}/20 "
            f"bulk={r['bulk_contrast_alpha_0_10']} auto={r['bulk_contrast_auto_ef_alpha_0_10']} sts_auto={r['surface_sts_contrast_auto_ef_alpha_0_10']}",
            flush=True,
        )
        results.append(r)

    payload = {
        "schema_version": "kane3d.r2.pbse_kavrik_physics_ablation.v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "smoke_mode": bool(args.smoke),
        "environment": gpu_env,
        "material_card_id": card.name,
        "card_sha256": card_sha,
        "geometry": {
            "repeat": list(n_rep),
            "core_diameter_nm": core_d,
            "neck_diameter_nm": neck_d,
            "vacuum_z_nm": vac_z,
            "active_atoms": int(cert.active_atoms),
            "active_spin_orbitals": int(cert.active_spin_orbitals),
            "periodic_winding_ranks": list(cert.periodic_winding_ranks),
            "min_neck_cross_section_atoms": int(cert.min_neck_cross_section_atoms),
            "mask_sha256": cert.mask_sha256,
        },
        "probe_diagnostics": probe_diag,
        "kpm_settings": {
            "n_moments": n_moments,
            "n_probes": n_probes,
            "kernel": "pos_kb2",
            "k_points": [list(k) for k in k_mesh],
        },
        "experimental_comparator_kavrik_2022": {
            "doi": "10.1038/s41467-022-34597-6",
            "dot_gap_eV": 0.72,
            "dot_gap_se_eV": 0.05,
            "neck_gap_eV": 1.10,
            "neck_gap_se_eV": 0.20,
            "contrast_neck_minus_dot_eV": 0.38,
        },
        "analytical_dielectric_image_self_energy": compute_dielectric_image_self_energy_budget(),
        "ablations": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R2 PbSe] Wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
