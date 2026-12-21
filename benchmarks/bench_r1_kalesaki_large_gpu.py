#!/usr/bin/env python3
"""Milestone R1 Part B: Kalesaki (2013) 4.28 nm PbSe (44,020 spin-orbitals) GPU ChebFD OF-RR Telemetry."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kane3d.gpu_tb.chebfd_gpu import solve_chebfd
from kane3d.gpu_tb.qd_geometries import build_qdsl_mask
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.schema.crystal_contract import certify_hopping_graph, compute_material_card_sha256


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "benchmarks/r1_outputs/r1_kalesaki_44k_gpu.json")
    args = ap.parse_args()

    import cupy as cp
    props = cp.cuda.runtime.getDeviceProperties(0)
    dev_name = props["name"].decode("utf-8") if isinstance(props["name"], bytes) else str(props["name"])

    card = get_material_card("PbSe")
    mask = build_qdsl_mask(
        geometry="square_2d",
        n=(8, 8, 8),
        core_diameter_nm=4.28,
        neck_diameter_nm=2.2,
        dot_shape="truncated_cube",
        truncation_q=0.45,
        neck_mode="epitaxial_contact",
        lattice="rocksalt",
        a_ref_A=float(card.a0_A),
        vacuum_z_nm=0.55,
        mark_surface_sites=True,
    )
    cert = certify_hopping_graph(mask, card, expected_periodic_winding_ranks=[2], require_vacuum_isolation=True)
    st = MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=mask.repeat,
        anion_codes=mask.anion_codes,
        cation_codes=mask.cation_codes,
        params=card.to_gpu_stencil_params(),
        a_ref_A=mask.a_ref_A,
        k_frac=(0.0, 0.0, 0.0),
        include_nnn=False,
    )
    print(f"[R1 Kalesaki 44k] Built certified 2D PbSe superlattice: {cert.active_atoms} atoms, {cert.active_spin_orbitals} spin-orbitals on {dev_name}", flush=True)

    runs = []
    for tag, k_pts in (("cold_2k", [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)]), ("warm_2k", [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)])):
        if tag == "cold_2k":
            if hasattr(st, "free_gpu"):
                st.free_gpu()
            cp.get_default_memory_pool().free_all_blocks()
            gc.collect()
        t0 = time.perf_counter()
        k_rows = []
        for ik, kp in enumerate(k_pts):
            res = solve_chebfd(
                st,
                (-0.45, 0.85),
                subspace_dim=20,
                poly_degree=280,
                max_outer_iters=6,
                tol=1e-5,
                k_frac=kp,
                polish_c128=False,
                allow_c128_filter_upgrade=False,
                backend="gpu",
                filter_dtype="c64",
                ritz_dtype="c128",
                rayleigh_ritz_mode="ofrr",
                seed=7700 + ik,
            )
            ev = np.asarray(res.energies, dtype=np.float64)
            k_rows.append({
                "k_frac": list(kp),
                "n_roots": int(ev.size),
                "energies_eV": [round(float(x), 6) for x in ev[:12]],
                "max_residual_eV": float(np.max(res.residuals)) if len(res.residuals) > 0 else 0.0,
                "gpu_kernel_ms": round(float(res.gpu_kernel_ms), 3),
                "host_device_transfer_ms": round(float(res.host_device_transfer_ms), 3),
                "peak_vram_mb": round(float(res.peak_vram_mb), 3),
                "cpu_fallback": bool(res.cpu_fallback),
                "ms_per_matvec": round(float(res.ms_per_matvec), 4),
            })
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        runs.append({"tag": tag, "wall_ms": wall_ms, "k_results": k_rows})
        print(f"  [{tag}] wall={wall_ms}ms k0_roots={k_rows[0]['n_roots']} max_res={k_rows[0]['max_residual_eV']:.2e} vram={k_rows[0]['peak_vram_mb']}MB ms/mv={k_rows[0]['ms_per_matvec']}", flush=True)

    payload: Dict[str, Any] = {
        "schema_version": "kane3d.r1.kalesaki_44k_gpu.v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device_name": dev_name,
        "cupy_version": cp.__version__,
        "material_card_id": card.name,
        "card_sha256": compute_material_card_sha256(card),
        "geometry": {
            "name": "Kalesaki_2013_4.28nm_PbSe_square_2d",
            "repeat": [8, 8, 8],
            "active_atoms": int(cert.active_atoms),
            "active_spin_orbitals": int(cert.active_spin_orbitals),
            "contact_dim_B": len(cert.contact_orbital_indices_B),
            "interior_dim_I": len(cert.interior_orbital_indices_I),
            "boundary_fraction": round(float(len(cert.contact_orbital_indices_B)) / float(cert.active_spin_orbitals), 4),
            "periodic_winding_ranks": list(cert.periodic_winding_ranks),
            "mask_sha256": cert.mask_sha256,
        },
        "runs": runs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R1 Kalesaki 44k] Wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
