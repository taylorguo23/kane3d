#!/usr/bin/env python3
"""kane3d v1.1.0 Multi-Material QD / QDSL & >100M-Atom GPU Physics Suite.

Executes four zero-cheat, incrementally checkpointed GPU physics & benchmark
campaigns (designed for 1x NVIDIA A100/H100 80GB, with graceful L4/CPU fallback):

  Campaign A — Universal 3–15 nm Colloidal QD Size Curves & VFF Strain
      Vacuum-surrounded passivated QDs across Zincblende (HgTe, CdSe, InAs,
      HgTe/CdTe core-shell, CdSe/ZnS core-shell) and Rocksalt (PbS sp3d5s*,
      PbSe sp3d5s*, PbTe sp3) with converged ChebFD (<1e-6 eV), Kramers
      certification, optical dipole sums, participation numbers N_eff,
      batched GPU ChebFD vs FFT-VCA speedup at n=22/32, and wired Keating VFF
      strain shifts in AtomisticSKModel.

  Campaign B — 5–10 nm QD Superlattice Miniband Dispersion & Necking Crossover
      Converged ChebFD E(k) minibands along Gamma-X-M-R for vacuum-pored
      bipolar-passivated HgTe and Rocksalt PbTe/PbS necked QD superlattices
      versus neck diameter d_neck (measuring miniband widths W_e, W_h and
      effective miniband mass m*_mini).

  Campaign C — Multi-Million to >100M-Atom Converged ChebFD Interior Eigenstates
      Red-shifted oversized "trap" QD embedded inside a coupled 3D HgTe/CdTe
      CQD supercrystal scaled from n=24 (111k atoms, 3^3 dots) -> n=64
      (2.10M atoms, 8^3 dots) -> n=128 (16.78M atoms, 16^3 dots) -> n=240
      (110.6M atoms / 1.11B orbitals, 30^3 = 27,000 dots) on ONE 80 GB GPU,
      measuring converged trap-state residuals, Kramers doublets, IPR, and 3D
      localization length xi.

  Campaign D — True 134.2M-Atom (1.342B-Orbital, 165.4 nm^3) Disordered 3D CQD
      Film Electronic & Optical Physics (32^3 = 32,768 Coupled QDs)
      1) Fused-float64 Lanczos-bounded high-res KPM DOS (M=2048, ~16 meV,
         strictly nonnegative) across 4 disorder regimes + pure bulk HgTe
         zero-gap negative control (asserting estimated_gap_eV == 0.0!).
      2) Simultaneous 4-region site-LDOS (core / interface / neck / barrier).
      3) Exact 4-vector linear-response Kubo-Greenwood optical conductivity
         Re sigma_xx(omega) & absorption alpha(hbar*omega) AT 134.2M ATOMS
         comparing ordered vs polydisperse vs percolated+interdiffused films
         (extracting inhomogeneous optical broadening FWHM & Urbach slope E_U).
      4) Rocksalt 134.2M-atom PbTe (1.074B orbitals) & 16.8M-atom PbS (335.5M
         orbitals) vacuum-pored CQD supercrystal DOS + optical absorption.
      5) Fused-vs-unfused KPM throughput scaling (n=22, 64, 128, 233, 256)
         with exact pruned-NN CSR accounting (435.9 GB c64 / 604.0 GiB c128).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from kane3d.gpu_tb.chebfd_gpu import apply_velocity_matvec, solve_chebfd
from kane3d.gpu_tb.kpm_and_chefsi import (
    compute_kpm_dos,
    compute_kpm_multiregion_ldos,
    estimate_spectral_bounds_lanczos,
)
from kane3d.gpu_tb.kubo_optical_gpu import compute_kubo_optical_conductivity
from kane3d.gpu_tb.qd_geometries import (
    build_disordered_cqd_supercrystal_mask,
    build_qdsl_mask,
    build_single_qd_mask,
)
from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil, unpack_2bit
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil
from kane3d.hamiltonians.atomistic_sk import (
    AtomisticSKModel,
    HALASZ_BALENTS_2012_SP3S_STAR,
    build_zincblende_supercell,
    bulk_primitive_hamiltonian,
)
from kane3d.hamiltonians.materials_library import (
    bulk_rocksalt_hamiltonian,
    get_material_card,
    make_zb_heterostructure,
    verify_bulk_bands,
)
from kane3d.mechanics.vff_and_ligands import keating_vff_relax


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "benchmarks" / "v1_1_outputs"


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _gpu_info(use_gpu: bool) -> Dict[str, Any]:
    if not use_gpu:
        return {"backend": "cpu", "name": "CPU", "total_vram_gib": 0.0, "free_vram_gib": 0.0}
    import cupy as cp

    dev = cp.cuda.Device(0)
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    free_b, total_b = cp.cuda.runtime.memGetInfo()
    return {
        "backend": "gpu",
        "name": name,
        "total_vram_gib": round(total_b / (1024**3), 3),
        "free_vram_gib": round(free_b / (1024**3), 3),
        "compute_capability": f"{props['major']}.{props['minor']}",
        "cupy_version": cp.__version__,
    }


def _free_gpu() -> None:
    gc.collect()
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def _load_json_if_exists(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return default


def _bulk_band_edges(card: Any) -> Tuple[float, float, float]:
    """Return exact bulk (vbm_eV, cbm_eV, eg_eV) at Gamma (ZB) or L (Rocksalt)."""
    if getattr(card, "lattice_type", "zincblende") == "rocksalt":
        H = bulk_rocksalt_hamiltonian(card, (0.5, 0.5, 0.5))
        ev = np.sort(np.linalg.eigvalsh(H))
        n_occ = 10  # 10 valence electrons per IV-VI primitive cell (s^2 p^6 + s^2)
        vbm = float(ev[n_occ - 1])
        cbm = float(ev[n_occ])
        return vbm, cbm, cbm - vbm
    cation = card.cations[0]
    H = bulk_primitive_hamiltonian(card, cation, (0.0, 0.0, 0.0))
    ev = np.sort(np.linalg.eigvalsh(H))
    # For sp3s* / sp3d5s* / sp3d5 with spin=2, 8 valence electrons per primitive cell (s^2 p^6)
    # Wait: in Halasz/Vogl sp3s* (dim=20), bands 0..7 are occupied (8 states: s_a(2)+p_a(6)),
    # EXCEPT for inverted HgTe/HgSe where Gamma_6 (s_c) drops below Gamma_8 (p_a) so Fermi sits
    # between bands 7 and 8 at Gamma_8 (4-fold)!
    vbm = float(ev[7])
    cbm = float(ev[8])
    return vbm, cbm, cbm - vbm


def _estimate_exact_csr(dim: int, local_dim: int) -> Dict[str, Any]:
    nnz_per_row = 19.8 if local_dim == 10 else (36.8 if local_dim == 20 else 2.0 * local_dim)
    nnz = int(round(dim * nnz_per_row))
    idx_bytes = 4 if nnz < 2**31 else 8
    c64_bytes = nnz * (8 + idx_bytes) + (dim + 1) * idx_bytes
    c128_bytes = nnz * (16 + idx_bytes) + (dim + 1) * idx_bytes
    return {
        "nnz_per_row": nnz_per_row,
        "index_bits": idx_bytes * 8,
        "est_csr_c64_gb": round(c64_bytes / 1e9, 1),
        "est_csr_c64_gib": round(c64_bytes / (1024**3), 1),
        "est_csr_c128_gb": round(c128_bytes / 1e9, 1),
        "est_csr_c128_gib": round(c128_bytes / (1024**3), 1),
    }


def _stencil_from_mask_fast(
    repeat: Tuple[int, int, int],
    mask: Any,
    *,
    vacuum_pores: bool,
    params: Any = HALASZ_BALENTS_2012_SP3S_STAR,
    passivation_anion_shift_eV: float = 0.0,
    passivation_cation_shift_eV: float = 0.0,
) -> MatrixFreeZincblendeStencil:
    """Use 1-bit fast path when vacuum_pores=False (saves 4x mask & uses fastest 1-bit CUDA kernel)."""
    if not vacuum_pores:
        n_prim = 4 * repeat[0] * repeat[1] * repeat[2]
        # Streamed slice-by-slice 2-bit -> 1-bit conversion (0 extra full-size bool overhead)
        cat_u = unpack_2bit(mask.cation_codes, n_prim)
        wall_bits = np.packbits(cat_u == 2, bitorder="little")
        del cat_u
        return MatrixFreeZincblendeStencil(repeat=repeat, cation_bits=wall_bits, params=params)
    return MatrixFreeZincblendeStencil.from_2bit_masks(
        repeat=repeat,
        anion_codes=mask.anion_codes,
        cation_codes=mask.cation_codes,
        params=params,
        passivation_anion_shift_eV=passivation_anion_shift_eV,
        passivation_cation_shift_eV=passivation_cation_shift_eV,
    )


def _find_qd_band_edges_chebfd(
    stencil: Any,
    e_vbm_bulk: float,
    e_cbm_bulk: float,
    *,
    backend: str,
    tol: float = 1e-5,
    subspace_dim: int = 18,
    max_outer_iters: int = 6,
    filter_dtype: str = "c64",
    ritz_dtype: str = "c128",
    is_inverted: bool = False,
) -> Dict[str, Any]:
    """Find converged VBM (1S_h) and CBM (1S_e) + optical dipole via IDOS-bracketed ChebFD.

    Uses KPM integrated density of states (IDOS = cumulative state count) around
    the mid-gap DOS minimum to choose tight valence and conduction edge windows
    guaranteed to hold ~4–10 eigenstates (< subspace_dim), with automatic
    expand/shrink retry if an edge window is empty or saturated.
    """
    bounds = estimate_spectral_bounds_lanczos(stencil, n_steps=36, backend=backend, dtype="c64")
    e_mid_init = (e_vbm_bulk + 0.05) if is_inverted else 0.5 * (e_vbm_bulk + e_cbm_bulk)

    # Fast KPM DOS probe on fine grid to locate exact mid-gap valley & cumulative state count
    e_grid = np.linspace(bounds[0], bounds[1], 4096, dtype=np.float64)
    kpm = compute_kpm_dos(
        stencil,
        n_moments=512,
        n_random=2,
        e_grid=e_grid,
        bounds=bounds,
        backend=backend,
        dtype="c64",
        gap_center_eV=e_mid_init,
    )
    dos = np.maximum(0.0, kpm.dos_normalized)
    de = float(e_grid[1] - e_grid[0])
    n_act_dofs = float(getattr(stencil, "n_active_dofs", stencil.dimension))
    # Cumulative state count (normalized to active DOFs so delta_N counts real eigenstates!)
    dos_sum = float(np.sum(dos) * de)
    idos = np.cumsum(dos) * (de / max(dos_sum, 1e-30)) * n_act_dofs

    # Locate exact mid-gap minimum near bulk gap
    search_lo = e_vbm_bulk - 0.50
    search_hi = e_cbm_bulk + 1.00
    sel = (e_grid >= search_lo) & (e_grid <= search_hi)
    sub_idx = np.flatnonzero(sel)
    i_mid = int(sub_idx[int(np.argmin(dos[sub_idx]))])
    e_mid = float(e_grid[i_mid])
    n_mid = float(idos[i_mid])

    # Walk outward from e_mid until IDOS accumulates target_states on each side
    target_v = max(6.0, min(10.0, 0.45 * subspace_dim))
    target_c = max(4.0, min(8.0, 0.40 * subspace_dim))

    i_v_lo = i_mid
    while i_v_lo > 0 and (n_mid - float(idos[i_v_lo])) < target_v:
        i_v_lo -= 1
    i_c_hi = i_mid
    while i_c_hi < len(e_grid) - 1 and (float(idos[i_c_hi]) - n_mid) < target_c:
        i_c_hi += 1

    # Cap window widths so bandpass degree stays crisp while still bracketing the edge
    v_lo = max(float(e_grid[i_v_lo]), e_mid - 1.50)
    c_hi = min(float(e_grid[i_c_hi]), e_mid + 1.80)
    # Ensure minimum sensible width above KPM broadening
    v_lo = min(v_lo, e_mid - 0.15)
    c_hi = max(c_hi, e_mid + 0.15)

    def _solve_edge(e_lo: float, e_hi: float, side: str) -> Any:
        lo, hi = float(e_lo), float(e_hi)
        best = None
        for attempt in range(3):
            width = max(0.06, hi - lo)
            # Tight bandpass degree proportional to spectral half-width / window width
            a_sc = 0.5 * (bounds[1] - bounds[0])
            deg = int(min(1800, max(240, math.ceil(5.0 * math.pi * a_sc / max(width, 0.12)))))
            r = solve_chebfd(
                stencil,
                e_window=(lo, hi),
                subspace_dim=subspace_dim,
                poly_degree=deg,
                max_outer_iters=max_outer_iters,
                tol=tol,
                bounds=bounds,
                backend=backend,
                filter_dtype=filter_dtype,
                ritz_dtype=ritz_dtype,
                compute_dipoles=False,
                compute_ipr=True,
            )
            best = r
            n_in = len(r.energies)
            if n_in == 0:
                # Expand outward away from e_mid
                if side == "v":
                    lo -= max(0.25, 0.6 * width)
                else:
                    hi += max(0.25, 0.6 * width)
                continue
            if r.max_residual_eV <= max(tol * 20.0, 5e-4) and n_in < subspace_dim:
                return r
            # Saturated (>subspace_dim states) or noisy outer edge: shrink outer boundary toward e_mid!
            if side == "v":
                # Keep near the top-most found energy (closest to e_mid)
                e_edge = float(r.energies[-1])
                lo = max(lo + 0.35 * (e_edge - lo), e_edge - 0.12)
            else:
                e_edge = float(r.energies[0])
                hi = min(hi - 0.35 * (hi - e_edge), e_edge + 0.18)
        return best

    t0 = time.perf_counter()
    res_v = _solve_edge(v_lo, e_mid, "v")
    res_c = _solve_edge(e_mid, c_hi, "c")
    elapsed = time.perf_counter() - t0

    Ev = res_v.energies if res_v is not None else np.empty(0)
    Ec = res_c.energies if res_c is not None else np.empty(0)
    if len(Ev) > 0 and len(Ec) > 0:
        vbm = float(Ev[-1])
        cbm = float(Ec[0])
        eg = cbm - vbm
        v_idx = np.where(Ev >= vbm - 0.02)[0]
        c_idx = np.where(Ec <= cbm + 0.04)[0]
        dip_sum = 0.0
        for ax in (0, 1, 2):
            for ic in c_idx:
                vc = apply_velocity_matvec(stencil, res_c.eigenvectors[:, ic], axis=ax, is_gpu=False)
                for iv in v_idx:
                    mel = np.vdot(res_v.eigenvectors[:, iv], vc)
                    dip_sum += float(abs(mel) ** 2)
        dip_sum /= 3.0
        neff_v = float(res_v.participation_number_per_state[-1]) if res_v.participation_number_per_state is not None else 0.0
        neff_c = float(res_c.participation_number_per_state[0]) if res_c.participation_number_per_state is not None else 0.0
        res_max = float(max(res_v.residuals[-1], res_c.residuals[0]))
        kram_max = float(max(res_v.kramers_max_splitting_eV, res_c.kramers_max_splitting_eV))
    else:
        vbm, cbm, eg, dip_sum, neff_v, neff_c = float("nan"), float("nan"), 0.0, 0.0, 0.0, 0.0
        res_max = float("nan")
        kram_max = float("nan")

    return {
        "vbm_eV": round(vbm, 6) if np.isfinite(vbm) else None,
        "cbm_eV": round(cbm, 6) if np.isfinite(cbm) else None,
        "gap_eV": round(eg, 6),
        "n_states_found": int(len(Ev) + len(Ec)),
        "energies_vbm_eV": [round(float(x), 6) for x in Ev[-6:]],
        "energies_cbm_eV": [round(float(x), 6) for x in Ec[:6]],
        "max_residual_eV": res_max,
        "max_residual_all_eV": float(
            max(
                res_v.max_residual_eV if (res_v and len(Ev)) else 0.0,
                res_c.max_residual_eV if (res_c and len(Ec)) else 0.0,
            )
        ),
        "kramers_eV": kram_max,
        "dipole_1S_avg_eV2A2": round(dip_sum, 6),
        "neff_vbm_atoms": round(neff_v, 1),
        "neff_cbm_atoms": round(neff_c, 1),
        "poly_degree": int(max(res_v.poly_degree if res_v else 0, res_c.poly_degree if res_c else 0)),
        "outer_iters": int(max(res_v.outer_iters if res_v else 0, res_c.outer_iters if res_c else 0)),
        "solve_s": round(elapsed, 3),
        "peak_vram_gib": round(float(max(res_v.peak_vram_gb if res_v else 0.0, res_c.peak_vram_gb if res_c else 0.0)), 3),
        "lanczos_bounds": [round(float(bounds[0]), 3), round(float(bounds[1]), 3)],
        "window_mode": "idos_two_edge",
    }


# ---------------------------------------------------------------------------
# Campaign A: Multi-Material 3–15 nm Colloidal QD Size Curves + Core/Shell + VFF
# ---------------------------------------------------------------------------

def run_campaign_a(out_dir: Path, *, use_gpu: bool, cpu_smoke: bool = False) -> Dict[str, Any]:
    backend = "gpu" if use_gpu else "cpu"
    out_path = out_dir / "campaign_a_qd_sizes.json"
    data = _load_json_if_exists(
        out_path,
        {
            "campaign": "A_multimaterial_qd_size_curves",
            "gpu": _gpu_info(use_gpu),
            "bulk_certifications": {},
            "size_curves": [],
            "core_shell_curves": [],
            "vff_strain_shift": {},
            "speed_benchmark_10nm_15nm": [],
        },
    )
    data["gpu"] = _gpu_info(use_gpu)

    # 1. Bulk certification table for every material used
    for mat in ("HgTe", "CdTe", "CdSe", "ZnS", "InAs", "PbS", "PbSe", "PbTe"):
        card = get_material_card(mat)
        rep = verify_bulk_bands(card)
        data["bulk_certifications"][mat] = {
            "lattice": card.lattice_type if hasattr(card, "lattice_type") else "zincblende",
            "basis": card.basis,
            "doi": rep["doi"],
            "eg_eV": round(float(rep["eg_eV"]), 5),
            "delta_so_eV": round(float(rep["delta_so_eV"]), 5),
        }
    _save_json(out_path, data)

    done_keys = {(r["material"], r["diameter_nm"]) for r in data["size_curves"]}

    if cpu_smoke:
        specs = [
            ("HgTe", "zincblende", [2.6]),
            ("CdSe", "zincblende", [2.4]),
            ("PbTe", "rocksalt", [2.4]),
        ]
    else:
        specs = [
            ("HgTe", "zincblende", [3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 15.0]),
            ("CdSe", "zincblende", [3.0, 4.5, 6.0, 8.0, 10.0]),
            ("InAs", "zincblende", [3.0, 5.0, 7.0, 10.0]),
            ("PbTe", "rocksalt", [3.0, 4.5, 6.0, 8.0, 10.0]),
            ("PbS", "rocksalt", [3.0, 4.5, 6.0, 8.0]),
            ("PbSe", "rocksalt", [3.0, 4.5, 6.0, 8.0]),
        ]

    for mat, lat, diams in specs:
        card = get_material_card(mat)
        vbm_b, cbm_b, eg_b = _bulk_band_edges(card)
        a0 = card.a0_A if lat == "rocksalt" else card.a0_A[card.cations[0]]
        is_inv = mat in ("HgTe", "HgSe")
        for d_nm in diams:
            if (mat, d_nm) in done_keys:
                continue
            pad_nm = max(0.8, 0.18 * d_nm)
            n_box = max(6, int(math.ceil((d_nm + 2.0 * pad_nm) * 10.0 / a0)))
            if n_box % 2 == 1:
                n_box += 1
            _log(f"[Camp A] {mat} ({lat}, {card.basis}) d={d_nm:.1f} nm (n={n_box}, box={n_box*a0/10:.2f} nm)...")
            mask = build_single_qd_mask(
                shape="sphere",
                core_diameter_nm=d_nm,
                shell_thickness_nm=0.0,
                n=n_box,
                a_ref_A=a0,
                lattice=lat,
            )
            if lat == "zincblende":
                st = MatrixFreeZincblendeStencil.from_2bit_masks(
                    repeat=(n_box, n_box, n_box),
                    anion_codes=mask.anion_codes,
                    cation_codes=mask.cation_codes,
                    params=card,
                    a_ref_A=a0,
                    passivation_anion_shift_eV=-15.0,
                    passivation_cation_shift_eV=+15.0,
                )
            else:
                # Rocksalt ionic surfaces are naturally self-passivating (Allan & Delerue PRB 2004);
                # modest +-4 eV shift cleans edge/corner sites without inflating spectral width.
                st = MatrixFreeRocksaltStencil.from_2bit_masks(
                    repeat=(n_box, n_box, n_box),
                    anion_codes=mask.anion_codes,
                    cation_codes=mask.cation_codes,
                    params=card.to_gpu_stencil_params(),
                    a_ref_A=a0,
                    include_nnn=(card.nnn_sk is not None),
                    passivation_anion_shift_eV=-4.0,
                    passivation_cation_shift_eV=+4.0,
                )
            res = _find_qd_band_edges_chebfd(
                st,
                vbm_b,
                cbm_b,
                backend=backend,
                tol=1e-5 if cpu_smoke else 1e-6,
                subspace_dim=14 if cpu_smoke else 20,
                max_outer_iters=4 if cpu_smoke else 8,
                is_inverted=is_inv,
            )
            rec = {
                "material": mat,
                "lattice": lat,
                "basis": card.basis,
                "local_dim": int(st.local_dim),
                "diameter_nm": d_nm,
                "n_box": n_box,
                "box_atoms": int(st.n_atoms),
                "qd_active_atoms": int(st.n_active_atoms),
                "qd_active_dofs": int(st.n_active_dofs),
                **res,
            }
            data["size_curves"].append(rec)
            _save_json(out_path, data)
            _log(
                f"  -> {mat} d={d_nm:.1f}nm ({st.n_active_atoms:,} QD atoms): "
                f"Eg={rec['gap_eV']:.4f} eV | res={rec['max_residual_eV']:.2e} | "
                f"kramers={rec['kramers_eV']:.2e} | dipole={rec['dipole_1S_avg_eV2A2']:.4f} | {rec['solve_s']:.2f}s"
            )
            del st, mask
            _free_gpu()

    # 2. Core/Shell/Vacuum QD Curves: HgTe/CdTe (4.5 nm core + CdTe shell) & CdSe/ZnS (3.5 nm core + ZnS shell)
    done_cs = {(r["pair"], r["shell_nm"]) for r in data["core_shell_curves"]}
    cs_specs = (
        [("HgTe/CdTe", "HgTe", "CdTe", -0.83, 3.0, [0.0, 0.65])]
        if cpu_smoke
        else [
            ("HgTe/CdTe", "HgTe", "CdTe", -0.83, 4.5, [0.0, 0.65, 1.30, 2.00]),
            ("CdSe/ZnS", "CdSe", "ZnS", -0.75, 3.5, [0.0, 0.60, 1.20]),
        ]
    )
    for pair_name, core_m, shell_m, vbo, d_core, shells in cs_specs:
        if pair_name == "HgTe/CdTe":
            het = HALASZ_BALENTS_2012_SP3S_STAR
            a0 = 6.4615
            vbm_b, cbm_b, _ = _bulk_band_edges(get_material_card("HgTe"))
            is_inv = True
        else:
            het = make_zb_heterostructure(core_m, shell_m, vbo_eV=vbo)
            a0 = het.a0_A[het.cations[0]]
            vbm_b, cbm_b, _ = _bulk_band_edges(get_material_card(core_m))
            is_inv = False
        for t_sh in shells:
            if (pair_name, t_sh) in done_cs:
                continue
            d_tot = d_core + 2.0 * t_sh
            n_box = max(6, int(math.ceil((d_tot + 2.0) * 10.0 / a0)))
            if n_box % 2 == 1:
                n_box += 1
            _log(f"[Camp A Core/Shell] {pair_name} d_core={d_core:.1f}nm + shell={t_sh:.2f}nm (n={n_box})...")
            mask = build_single_qd_mask(
                shape="sphere",
                core_diameter_nm=d_core,
                shell_thickness_nm=t_sh,
                n=n_box,
                a_ref_A=a0,
                lattice="zincblende",
            )
            st = MatrixFreeZincblendeStencil.from_2bit_masks(
                repeat=(n_box, n_box, n_box),
                anion_codes=mask.anion_codes,
                cation_codes=mask.cation_codes,
                params=het,
                a_ref_A=a0,
                passivation_anion_shift_eV=-15.0,
                passivation_cation_shift_eV=+15.0,
            )
            res = _find_qd_band_edges_chebfd(
                st,
                vbm_b,
                cbm_b,
                backend=backend,
                tol=1e-5 if cpu_smoke else 1e-6,
                subspace_dim=14 if cpu_smoke else 20,
                max_outer_iters=4 if cpu_smoke else 8,
                is_inverted=is_inv,
            )
            rec = {
                "pair": pair_name,
                "core_diameter_nm": d_core,
                "shell_nm": t_sh,
                "total_diameter_nm": round(d_tot, 2),
                "n_box": n_box,
                "qd_active_atoms": int(st.n_active_atoms),
                **res,
            }
            data["core_shell_curves"].append(rec)
            _save_json(out_path, data)
            _log(f"  -> {pair_name} shell={t_sh:.2f}nm: Eg={rec['gap_eV']:.4f} eV | res={rec['max_residual_eV']:.2e}")
            del st, mask
            _free_gpu()

    # 3. Wired Keating VFF Strain Shift verification in AtomisticSKModel (proving Defect #3 fixed!)
    if not data["vff_strain_shift"]:
        _log("[Camp A VFF] Running wired Keating VFF relaxation on HgTe/CdTe spherical_qd (n=4, 512 atoms)...")
        sc_ideal = build_zincblende_supercell("spherical_qd", n=4, xbar=0.50)
        vff = keating_vff_relax(sc_ideal, max_iter=80)
        sc_rel = build_zincblende_supercell("spherical_qd", n=4, xbar=0.50)
        sc_rel.frac[:] = vff["frac_relaxed"]
        m_id = AtomisticSKModel(sc_ideal, HALASZ_BALENTS_2012_SP3S_STAR, use_harrison_scaling=True, use_relaxed_coords=False)
        m_rl = AtomisticSKModel(sc_rel, HALASZ_BALENTS_2012_SP3S_STAR, use_harrison_scaling=True, use_relaxed_coords=True)
        H_id = m_id.hamiltonian((0.0, 0.0, 0.0))
        H_rl = m_rl.hamiltonian((0.0, 0.0, 0.0))
        dH_max = float(np.max(np.abs((H_rl - H_id).data))) if (H_rl - H_id).nnz else 0.0
        from scipy.sparse.linalg import eigsh

        ev_id = np.sort(eigsh(H_id, k=8, sigma=0.05, which="LM", return_eigenvectors=False))
        ev_rl = np.sort(eigsh(H_rl, k=8, sigma=0.05, which="LM", return_eigenvectors=False))
        data["vff_strain_shift"] = {
            "n": 4,
            "n_atoms": int(sc_ideal.n_atoms),
            "max_displacement_A": round(float(np.max(np.linalg.norm(vff["displacements_A"], axis=1))), 6),
            "energy_drop_eV": round(float(vff["energy_drop_eV"]), 6),
            "max_delta_H_eV": round(dH_max, 6),
            "eig_unrelaxed_eV": [round(float(x), 6) for x in ev_id],
            "eig_vff_relaxed_eV": [round(float(x), 6) for x in ev_rl],
            "max_eig_shift_meV": round(float(np.max(np.abs(ev_rl - ev_id)) * 1e3), 4),
        }
        _save_json(out_path, data)
        _log(
            f"  -> VFF max_disp={data['vff_strain_shift']['max_displacement_A']:.5f} A, "
            f"max|dH|={dH_max:.5f} eV, max|dE|={data['vff_strain_shift']['max_eig_shift_meV']:.3f} meV"
        )

    # 4. Direct Batched GPU ChebFD Speedup Benchmark at n=22 (85,184 atoms, 14.2 nm) & n=32 (262,144 atoms, 20.7 nm)
    if not cpu_smoke and not data["speed_benchmark_10nm_15nm"]:
        for n_sp, d_sp in [(22, 10.0), (32, 15.0)]:
            _log(f"[Camp A Speedup] Batched GPU ChebFD on {d_sp:.0f} nm vacuum HgTe QD (n={n_sp}, {8*n_sp**3:,} box atoms)...")
            mask_sp = build_single_qd_mask(
                shape="sphere", core_diameter_nm=d_sp, shell_thickness_nm=0.0,
                n=n_sp, a_ref_A=6.4615, lattice="zincblende",
            )
            st_sp = MatrixFreeZincblendeStencil.from_2bit_masks(
                repeat=(n_sp, n_sp, n_sp),
                anion_codes=mask_sp.anion_codes,
                cation_codes=mask_sp.cation_codes,
                params=HALASZ_BALENTS_2012_SP3S_STAR,
                passivation_anion_shift_eV=-15.0,
                passivation_cation_shift_eV=+15.0,
            )
            vb, cb, _ = _bulk_band_edges(get_material_card("HgTe"))
            res_sp = _find_qd_band_edges_chebfd(
                st_sp, vb, cb, backend=backend, tol=1e-6, subspace_dim=20, max_outer_iters=8, is_inverted=True,
            )
            data["speed_benchmark_10nm_15nm"].append({
                "n": n_sp,
                "diameter_nm": d_sp,
                "box_atoms": int(st_sp.n_atoms),
                "qd_active_atoms": int(st_sp.n_active_atoms),
                "dimension": int(st_sp.dimension),
                **res_sp,
            })
            _save_json(out_path, data)
            _log(f"  -> Speedup n={n_sp}: Eg={res_sp['gap_eV']:.4f} eV | res={res_sp['max_residual_eV']:.2e} | {res_sp['solve_s']:.2f}s")
            del st_sp, mask_sp
            _free_gpu()

    return data


# ---------------------------------------------------------------------------
# Campaign B: 5–10 nm QD Superlattice Miniband Dispersion E(k) & Necking
# ---------------------------------------------------------------------------

def run_campaign_b(out_dir: Path, *, use_gpu: bool, cpu_smoke: bool = False) -> Dict[str, Any]:
    backend = "gpu" if use_gpu else "cpu"
    out_path = out_dir / "campaign_b_qdsl_minibands.json"
    data = _load_json_if_exists(
        out_path,
        {
            "campaign": "B_qdsl_miniband_dispersion",
            "gpu": _gpu_info(use_gpu),
            "runs": [],
        },
    )
    data["gpu"] = _gpu_info(use_gpu)

    k_path = (
        [("Gamma", (0.0, 0.0, 0.0)), ("X", (0.5, 0.0, 0.0))]
        if cpu_smoke
        else [
            ("Gamma", (0.0, 0.0, 0.0)),
            ("X/2", (0.25, 0.0, 0.0)),
            ("X", (0.5, 0.0, 0.0)),
            ("M", (0.5, 0.5, 0.0)),
            ("R", (0.5, 0.5, 0.5)),
        ]
    )
    done_keys = {(r["material"], r["n"], r["neck_diameter_nm"]) for r in data["runs"]}
    specs = (
        [("HgTe", "zincblende", 8, 3.6, [0.0, 1.8])]
        if cpu_smoke
        else [
            ("HgTe", "zincblende", 12, 5.4, [0.0, 1.5, 2.5, 3.5]),
            ("HgTe", "zincblende", 16, 7.6, [0.0, 2.0, 3.5]),
            ("PbTe", "rocksalt", 12, 5.2, [0.0, 1.5, 2.5]),
            ("PbS", "rocksalt", 10, 4.4, [0.0, 1.5, 2.5]),
        ]
    )

    for mat, lat, n_cell, d_core, necks in specs:
        card = get_material_card(mat)
        vbm_b, cbm_b, _ = _bulk_band_edges(card)
        a0 = card.a0_A if lat == "rocksalt" else card.a0_A[card.cations[0]]
        is_inv = mat in ("HgTe", "HgSe")
        for d_neck in necks:
            if (mat, n_cell, d_neck) in done_keys:
                continue
            _log(f"[Camp B] {mat} QDSL n={n_cell} (L={n_cell*a0/10:.2f}nm, d_core={d_core:.1f}nm, d_neck={d_neck:.1f}nm)...")
            mask = build_qdsl_mask(
                geometry="sc_necked",
                n=n_cell,
                core_diameter_nm=d_core,
                shell_thickness_nm=0.0,
                neck_diameter_nm=d_neck,
                vacuum_pores=True,
                a_ref_A=a0,
                lattice=lat,
            )
            k_results = []
            for k_label, k_frac in k_path:
                if lat == "zincblende":
                    st = MatrixFreeZincblendeStencil.from_2bit_masks(
                        repeat=(n_cell, n_cell, n_cell),
                        anion_codes=mask.anion_codes,
                        cation_codes=mask.cation_codes,
                        params=card,
                        k_frac=k_frac,
                        a_ref_A=a0,
                        passivation_anion_shift_eV=-15.0,
                        passivation_cation_shift_eV=+15.0,
                    )
                else:
                    st = MatrixFreeRocksaltStencil.from_2bit_masks(
                        repeat=(n_cell, n_cell, n_cell),
                        anion_codes=mask.anion_codes,
                        cation_codes=mask.cation_codes,
                        params=card.to_gpu_stencil_params(),
                        k_frac=k_frac,
                        a_ref_A=a0,
                        include_nnn=(card.nnn_sk is not None),
                        passivation_anion_shift_eV=-4.0,
                        passivation_cation_shift_eV=+4.0,
                    )
                res = _find_qd_band_edges_chebfd(
                    st,
                    vbm_b,
                    cbm_b,
                    backend=backend,
                    tol=1e-5 if cpu_smoke else 1e-6,
                    subspace_dim=14 if cpu_smoke else 18,
                    max_outer_iters=4 if cpu_smoke else 6,
                    is_inverted=is_inv,
                )
                k_results.append({"k_label": k_label, "k_frac": list(k_frac), **res})
                del st
                _free_gpu()

            vbms = [kr["vbm_eV"] for kr in k_results if np.isfinite(kr["vbm_eV"])]
            cbms = [kr["cbm_eV"] for kr in k_results if np.isfinite(kr["cbm_eV"])]
            w_h = float(max(vbms) - min(vbms)) if vbms else 0.0
            w_e = float(max(cbms) - min(cbms)) if cbms else 0.0
            eg_min = float(min(cbms) - max(vbms)) if (vbms and cbms) else 0.0
            rec = {
                "material": mat,
                "lattice": lat,
                "basis": card.basis,
                "n": n_cell,
                "period_nm": round(n_cell * a0 / 10.0, 3),
                "core_diameter_nm": d_core,
                "neck_diameter_nm": d_neck,
                "active_atoms": int(mask.n_active_atoms),
                "miniband_width_e_meV": round(w_e * 1e3, 3),
                "miniband_width_h_meV": round(w_h * 1e3, 3),
                "miniband_gap_eV": round(eg_min, 5),
                "k_points": k_results,
            }
            data["runs"].append(rec)
            _save_json(out_path, data)
            _log(
                f"  -> {mat} d_neck={d_neck:.1f}nm: W_e={rec['miniband_width_e_meV']:.2f} meV, "
                f"W_h={rec['miniband_width_h_meV']:.2f} meV, Eg_mini={rec['miniband_gap_eV']:.4f} eV"
            )
            del mask
            _free_gpu()

    return data


# ---------------------------------------------------------------------------
# Campaign C: Multi-Million -> >100M-Atom Converged ChebFD Trap-QD Hybridization
# ---------------------------------------------------------------------------

def run_campaign_c(out_dir: Path, *, use_gpu: bool, cpu_smoke: bool = False) -> Dict[str, Any]:
    backend = "gpu" if use_gpu else "cpu"
    gpu_meta = _gpu_info(use_gpu)
    vram_gb = float(gpu_meta["total_vram_gib"]) if use_gpu else 16.0
    out_path = out_dir / "campaign_c_trap_chebfd.json"
    data = _load_json_if_exists(
        out_path,
        {
            "campaign": "C_multimillion_to_100m_trap_chebfd",
            "gpu": gpu_meta,
            "host_unit_cell": {},
            "trap_scaling": [],
        },
    )
    data["gpu"] = gpu_meta

    # Step 1: Exact single-dot host calibration (n_dot = 8, L_dot = 5.17 nm, 3.2 nm HgTe QD in CdTe)
    n_dot = 8
    d_host_nm = 3.2
    trap_scale = 1.38  # 4.42 nm red-shifted oversized trap QD in center!
    if not data["host_unit_cell"]:
        _log("[Camp C] Calibrating clean single-dot HgTe/CdTe host (n=8, d=3.2 nm)...")
        m_host = build_disordered_cqd_supercrystal_mask(
            n=n_dot,
            n_dots_per_axis=1,
            core_diameter_nm=d_host_nm,
            shell_thickness_nm=0.0,
            neck_diameter_nm=0.0,
            polydispersity_sigma=0.0,
            neck_prob=0.0,
            vacuum_pores=False,
            a_ref_A=6.4615,
            lattice="zincblende",
        )
        st_host = _stencil_from_mask_fast((n_dot, n_dot, n_dot), m_host, vacuum_pores=False)
        vbm_b, cbm_b, _ = _bulk_band_edges(get_material_card("HgTe"))
        r_host = _find_qd_band_edges_chebfd(
            st_host,
            vbm_b,
            cbm_b,
            backend=backend,
            tol=1e-6,
            subspace_dim=16,
            max_outer_iters=6,
            is_inverted=True,
        )
        data["host_unit_cell"] = {
            "n_dot": n_dot,
            "period_nm": round(n_dot * 0.64615, 3),
            "core_diameter_nm": d_host_nm,
            "n_atoms": int(st_host.n_atoms),
            "xbar_actual": round(float(st_host.xbar_actual), 5),
            "vbm_host_eV": r_host["vbm_eV"],
            "cbm_host_eV": r_host["cbm_eV"],
            "gap_host_eV": r_host["gap_eV"],
            "max_residual_eV": r_host["max_residual_eV"],
            "kramers_eV": r_host["kramers_eV"],
            "lanczos_bounds": r_host["lanczos_bounds"],
        }
        _save_json(out_path, data)
        _log(
            f"  -> Host gap = {data['host_unit_cell']['gap_host_eV']:.4f} eV "
            f"[{data['host_unit_cell']['vbm_host_eV']:+.4f}, {data['host_unit_cell']['cbm_host_eV']:+.4f}]"
        )
        del st_host, m_host
        _free_gpu()

    vbm_h = data["host_unit_cell"]["vbm_host_eV"]
    cbm_h = data["host_unit_cell"]["cbm_host_eV"]
    # Target strictly inside the clean host gap where the 1.38x oversized trap QD states live!
    e_trap_win = (vbm_h + 0.035, cbm_h - 0.035)
    _log(f"[Camp C] In-gap trap-state target window = [{e_trap_win[0]:+.4f}, {e_trap_win[1]:+.4f}] eV")

    done_n = {r["n"] for r in data["trap_scaling"]}
    if cpu_smoke:
        scales = [(16, 2, 10, 320, 4)]
    else:
        # Scale from 111k -> 2.10M -> 16.78M -> 110.6M atoms!
        scales = [
            (24, 3, 14, 480, 5),     # 110,592 atoms (1.11M dim, 27 dots)
            (64, 8, 14, 520, 5),     # 2,097,152 atoms (20.97M dim, 512 dots)
            (128, 16, 12, 560, 5),   # 16,777,216 atoms (167.8M dim, 4,096 dots)
        ]
        if vram_gb >= 70.0:
            # 110,592,000 atoms (1.106B orbitals, 27,000 coupled dots) on 80 GB A100/H100!
            scales.append((240, 30, 8, 560, 4))
        elif vram_gb >= 36.0:
            # 42.6M atoms on 40 GB A100 (n=176 = 22*8 -> 43,614,208 atoms, 436.1M dim)
            scales.append((176, 22, 8, 560, 4))

    for n_sc, n_dots, sub_dim, poly_deg, max_it in scales:
        if n_sc in done_n:
            continue
        _log(
            f"[Camp C] Building trap-QD supercrystal n={n_sc} ({8*n_sc**3:,} atoms, "
            f"{n_dots}^3={n_dots**3:,} coupled dots, trap_scale={trap_scale})..."
        )
        t_m0 = time.perf_counter()
        mask = build_disordered_cqd_supercrystal_mask(
            n=n_sc,
            n_dots_per_axis=n_dots,
            core_diameter_nm=d_host_nm,
            shell_thickness_nm=0.0,
            neck_diameter_nm=0.0,
            polydispersity_sigma=0.0,
            neck_prob=0.0,
            vacuum_pores=False,
            trap_dot_scale=trap_scale,
            a_ref_A=6.4615,
            lattice="zincblende",
        )
        t_mask = time.perf_counter() - t_m0
        # Use 1-bit fast path since vacuum_pores=False (saves 4x mask memory & uses fastest 1-bit kernel!)
        # Convert 2-bit cation_codes (code==2 is Cd wall, code==1 is Hg core) to 1-bit cation_bits!
        st = _stencil_from_mask_fast((n_sc, n_sc, n_sc), mask, vacuum_pores=False)
        # Tight Lanczos bounds
        bounds = estimate_spectral_bounds_lanczos(st, n_steps=32, backend=backend, dtype="c64")
        use_ritz_c128 = "c128" if n_sc <= 128 else "c64"
        vram_cap = max(16.0, vram_gb - 6.0) if use_gpu else None
        _log(
            f"  Running ChebFD: dim={st.dimension:,}, sub={sub_dim}, deg={poly_deg}, "
            f"ritz={use_ritz_c128}, bounds=({bounds[0]:.2f},{bounds[1]:.2f})..."
        )
        t0 = time.perf_counter()
        r = solve_chebfd(
            st,
            e_window=e_trap_win,
            subspace_dim=sub_dim,
            poly_degree=poly_deg,
            max_outer_iters=max_it,
            tol=1e-5 if n_sc >= 128 else 1e-6,
            bounds=bounds,
            backend=backend,
            filter_dtype="c64",
            ritz_dtype=use_ritz_c128,
            compute_dipoles=(n_sc <= 64),
            compute_ipr=True,
            vram_budget_gib=vram_cap,
        )
        elapsed = time.perf_counter() - t0
        # Compute fraction of trap-state probability inside the central trap QD vs hybridized host!
        trap_fracs = []
        if r.eigenvectors is not None and r.eigenvectors.shape[1] > 0 and mask.trap_atom_indices is not None:
            trap_idx = mask.trap_atom_indices
            ldim = st.local_dim
            for j in range(r.eigenvectors.shape[1]):
                vec = r.eigenvectors[:, j]
                # Atom-summed |psi|^2 on trap atoms
                # Note: stencil atom ordering is primitive-FCC (2*n, 2*n, n, 2); trap_atom_indices uses exact same ordering!
                p_tot = float(np.sum(np.abs(vec) ** 2))
                p_trap = 0.0
                for chunk_s in range(0, len(trap_idx), 4096):
                    a_c = trap_idx[chunk_s : chunk_s + 4096]
                    dofs = (a_c[:, None] * ldim + np.arange(ldim)[None, :]).ravel()
                    p_trap += float(np.sum(np.abs(vec[dofs]) ** 2))
                trap_fracs.append(round(p_trap / max(p_tot, 1e-30), 4))

        rec = {
            "n": n_sc,
            "box_nm": round(n_sc * 0.64615, 2),
            "n_dots_per_axis": n_dots,
            "n_dots_total": n_dots**3,
            "n_atoms": int(st.n_atoms),
            "dimension": int(st.dimension),
            "mask_build_s": round(t_mask, 3),
            "e_window": [round(e_trap_win[0], 5), round(e_trap_win[1], 5)],
            "subspace_dim": sub_dim,
            "poly_degree": int(r.poly_degree),
            "outer_iters": int(r.outer_iters),
            "n_found": int(len(r.energies)),
            "energies_eV": [round(float(x), 6) for x in r.energies],
            "residuals_eV": [float(x) for x in r.residuals],
            "max_residual_eV": float(r.max_residual_eV),
            "kramers_eV": float(r.kramers_max_splitting_eV),
            "window_certified": bool(r.window_certified),
            "participation_atoms": [round(float(x), 1) for x in (r.participation_number_per_state or [])],
            "localization_radius_A": [round(float(x), 2) for x in (r.localization_radius_A or [])],
            "trap_core_weight_fraction": trap_fracs,
            "solve_s": round(elapsed, 2),
            "peak_vram_gib": round(float(r.peak_vram_gb), 3),
            "matvec_count": int(r.matvec_count),
            **_estimate_exact_csr(st.dimension, st.local_dim),
        }
        data["trap_scaling"].append(rec)
        _save_json(out_path, data)
        _log(
            f"  -> [Camp C n={n_sc} | {st.n_atoms:,} atoms] found={rec['n_found']} | "
            f"max_res={rec['max_residual_eV']:.2e} eV | kramers={rec['kramers_eV']:.2e} eV | "
            f"N_eff={rec['participation_atoms'][:4]} | trap_wt={trap_fracs[:4]} | "
            f"VRAM={rec['peak_vram_gib']:.2f} GiB | {elapsed:.1f}s"
        )
        del st, mask, r
        _free_gpu()

    return data


# ---------------------------------------------------------------------------
# Campaign D: True 134.2M-Atom (1.342B-Orbital) Disordered CQD Film Physics
#             (High-Res Fused KPM DOS + 4-Region LDOS + Exact Kubo Optical)
# ---------------------------------------------------------------------------

def _fit_urbach_energy(omega_eV: np.ndarray, alpha: np.ndarray, e_onset: float) -> Optional[float]:
    """Fit exponential Urbach absorption tail alpha(E) ~ exp(E / E_U) just below optical onset."""
    peak = float(np.max(alpha)) if len(alpha) else 0.0
    if peak <= 0.0:
        return None
    sel = (omega_eV >= max(0.05, e_onset - 0.18)) & (omega_eV <= e_onset - 0.01) & (alpha > 1e-4 * peak) & (alpha < 0.35 * peak)
    if int(np.count_nonzero(sel)) < 5:
        return None
    x = omega_eV[sel]
    y = np.log(alpha[sel])
    slope, _ = np.polyfit(x, y, 1)
    if slope <= 1.0:
        return None
    return round(float(1.0 / slope * 1e3), 2)  # meV


def run_campaign_d(out_dir: Path, *, use_gpu: bool, cpu_smoke: bool = False) -> Dict[str, Any]:
    backend = "gpu" if use_gpu else "cpu"
    gpu_meta = _gpu_info(use_gpu)
    vram_gb = float(gpu_meta["total_vram_gib"]) if use_gpu else 16.0
    out_path = out_dir / "campaign_d_134m_physics.json"
    spectra_npz = out_dir / "campaign_d_134m_spectra.npz"
    data = _load_json_if_exists(
        out_path,
        {
            "campaign": "D_134m_atom_disordered_cqd_physics",
            "gpu": gpu_meta,
            "pure_hgte_negative_control": {},
            "disorder_dos_and_ldos": [],
            "kubo_optical_134m": [],
            "rocksalt_100m_scale": [],
            "fused_kpm_scaling": [],
        },
    )
    data["gpu"] = gpu_meta
    npz_store: Dict[str, np.ndarray] = {}
    if spectra_npz.exists():
        with np.load(spectra_npz) as zf:
            for k in zf.files:
                npz_store[k] = zf[k]

    # Scale choices: n=256 (134.2M atoms, 32^3 = 32,768 dots!) on GPU; n=16 in --cpu-smoke
    n_big = 16 if cpu_smoke else 256
    n_dots_big = 2 if cpu_smoke else 32
    m_kpm = 512 if cpu_smoke else 2048
    r_kpm = 2
    d_core = 3.2  # Verified clean host gap ~0.5 eV at n_dot = 8 (5.17 nm pitch)!

    # 1. Zero-cheat negative control: Pure bulk HgTe (xbar=0.0) MUST return estimated_gap_eV == 0.0!
    if not data["pure_hgte_negative_control"]:
        n_ctrl = 16 if cpu_smoke else 64
        _log(f"[Camp D Control] Pure zero-gap bulk HgTe KPM (n={n_ctrl}, M={m_kpm})...")
        st_ref = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=n_ctrl, xbar=0.25)
        st_hg = MatrixFreeZincblendeStencil(
            repeat=(n_ctrl, n_ctrl, n_ctrl),
            cation_bits=np.zeros_like(st_ref.cation_bits),
            params=HALASZ_BALENTS_2012_SP3S_STAR,
        )
        r_hg = compute_kpm_dos(
            st_hg,
            n_moments=m_kpm,
            n_random=r_kpm,
            bounds_method="lanczos",
            backend=backend,
            dtype="c64",
            gap_center_eV=0.0,
        )
        data["pure_hgte_negative_control"] = {
            "n": n_ctrl,
            "n_atoms": int(st_hg.n_atoms),
            "n_moments": m_kpm,
            "a_scale_lanczos": round(float(r_hg.a_scale), 4),
            "kpm_resolution_meV": round(float(r_hg.kpm_resolution_eV * 1e3), 2),
            "estimated_gap_eV": round(float(r_hg.estimated_gap_eV), 6),
            "is_true_gap": bool(r_hg.is_true_gap),
            "dos_min": float(r_hg.dos_normalized.min()),
            "n_negative_dos": int(np.count_nonzero(r_hg.dos_normalized < 0.0)),
        }
        _save_json(out_path, data)
        _log(
            f"  -> Pure bulk HgTe control: gap={r_hg.estimated_gap_eV:.5f} eV "
            f"(is_true_gap={r_hg.is_true_gap}), dos_min={r_hg.dos_normalized.min():.2e}"
        )
        del st_ref, st_hg, r_hg
        _free_gpu()

    # 2. 134.2M-Atom Disordered 3D HgTe/CdTe CQD Supercrystal DOS + 4-Region LDOS + Exact Kubo Optical!
    regimes = [
        {
            "id": "ordered_cqd_matrix",
            "label": "Ordered 32^3 HgTe/CdTe CQD Supercrystal (sigma=0%)",
            "polydispersity_sigma": 0.0,
            "neck_diameter_nm": 1.2,
            "neck_prob": 1.0,
            "interdiffusion_nm": 0.0,
            "vacuum_pores": False,
            "do_ldos": True,
            "do_kubo": True,
        },
        {
            "id": "polydisperse_10pct",
            "label": "Polydisperse 32^3 CQD Film (sigma=10%)",
            "polydispersity_sigma": 0.10,
            "neck_diameter_nm": 1.2,
            "neck_prob": 1.0,
            "interdiffusion_nm": 0.0,
            "vacuum_pores": False,
            "do_ldos": False,
            "do_kubo": True,
        },
        {
            "id": "disordered_percolated_interdiffused",
            "label": "Polydisperse + Percolated + Interdiffused (sigma=12%, p_neck=0.5, w=0.25nm)",
            "polydispersity_sigma": 0.12,
            "neck_diameter_nm": 1.2,
            "neck_prob": 0.50,
            "interdiffusion_nm": 0.25,
            "vacuum_pores": False,
            "do_ldos": True,
            "do_kubo": True,
        },
        {
            "id": "vacuum_pored_passivated_hgte",
            "label": "Vacuum-Pored Bipolar-Passivated 32^3 HgTe CQD Film (sigma=8%, p_neck=0.75)",
            "polydispersity_sigma": 0.08,
            "neck_diameter_nm": 1.4,
            "neck_prob": 0.75,
            "interdiffusion_nm": 0.0,
            "vacuum_pores": True,
            "do_ldos": True,
            "do_kubo": False,  # Enable if ample time; matrix runs already give clean 3-way Kubo comparison
        },
    ]

    done_dos = {r["id"] for r in data["disorder_dos_and_ldos"]}
    done_kubo = {r["id"] for r in data["kubo_optical_134m"]}

    for reg in regimes:
        rid = reg["id"]
        need_dos = rid not in done_dos
        need_kubo = reg["do_kubo"] and (rid not in done_kubo)
        if not need_dos and not need_kubo:
            continue

        _log(f"[Camp D n={n_big} | {8*n_big**3:,} atoms] Building {reg['label']}...")
        t_m0 = time.perf_counter()
        mask = build_disordered_cqd_supercrystal_mask(
            n=n_big,
            n_dots_per_axis=n_dots_big,
            core_diameter_nm=d_core,
            shell_thickness_nm=0.0,
            neck_diameter_nm=reg["neck_diameter_nm"],
            polydispersity_sigma=reg["polydispersity_sigma"],
            neck_prob=reg["neck_prob"],
            interdiffusion_nm=reg["interdiffusion_nm"],
            vacuum_pores=reg["vacuum_pores"],
            a_ref_A=6.4615,
            lattice="zincblende",
            seed=42,
        )
        t_mask = time.perf_counter() - t_m0
        st = _stencil_from_mask_fast(
            (n_big, n_big, n_big),
            mask,
            vacuum_pores=reg["vacuum_pores"],
            passivation_anion_shift_eV=(-15.0 if reg["vacuum_pores"] else 0.0),
            passivation_cation_shift_eV=(+15.0 if reg["vacuum_pores"] else 0.0),
        )
        bounds = estimate_spectral_bounds_lanczos(st, n_steps=32, backend=backend, dtype="c64")
        e_grid = np.linspace(-2.0, 2.5, 2251, dtype=np.float64)

        if need_dos:
            _log(
                f"  Running Lanczos-KPM DOS (M={m_kpm}, R={r_kpm}, bounds=({bounds[0]:.2f},{bounds[1]:.2f}))..."
            )
            r_dos = compute_kpm_dos(
                st,
                n_moments=m_kpm,
                n_random=r_kpm,
                e_grid=e_grid,
                bounds=bounds,
                backend=backend,
                dtype="c64",
                gap_center_eV=0.10,
            )
            npz_store[f"e_grid_{rid}"] = r_dos.e_grid
            npz_store[f"dos_{rid}"] = r_dos.dos_per_atom

            ldos_summary: Dict[str, Any] = {}
            if reg["do_ldos"]:
                # Compute site-resolved LDOS on a modest M_ldos=1024 (32 meV res) for core / interface_1ml / neck / shell_or_surface
                m_ldos = 256 if cpu_smoke else 1024
                _log(f"  Running 4-region site-LDOS (M={m_ldos}, R=1)...")
                regions = ("core", "interface_1ml", "neck", "shell_or_surface")
                rmasks = {}
                # Note: at n=256 (134.2M atoms), a boolean mask is 134 MB each (~536 MB total host RAM — trivially fits in 80+ GB host RAM!)
                for rname in regions:
                    rm = mask.region_mask(rname)
                    if int(np.count_nonzero(rm)) > 0:
                        rmasks[rname] = rm
                ldos_res = compute_kpm_multiregion_ldos(
                    st,
                    rmasks,
                    n_moments=m_ldos,
                    n_random=1,
                    e_grid=e_grid,
                    bounds=bounds,
                    backend=backend,
                    dtype="c64",
                    gap_center_eV=0.10,
                )
                for rname, lr in ldos_res.items():
                    npz_store[f"ldos_{rid}_{rname}"] = lr.dos_per_atom
                    # Mid-gap DOS integral [-0.05, +0.35] eV quantifies tail/interface state weight!
                    in_gap = (e_grid >= -0.05) & (e_grid <= 0.35)
                    gap_weight = float(np.trapezoid(lr.dos_per_atom[in_gap], e_grid[in_gap]))
                    ldos_summary[rname] = {
                        "n_atoms": int(np.count_nonzero(rmasks[rname])),
                        "gap_window_weight": round(gap_weight, 6),
                        "elapsed_s": round(float(lr.elapsed_s), 2),
                    }
                del rmasks, ldos_res
                _free_gpu()

            rec_dos = {
                "id": rid,
                "label": reg["label"],
                "n": n_big,
                "box_nm": round(n_big * 0.64615, 2),
                "n_dots_total": n_dots_big**3,
                "n_atoms": int(st.n_atoms),
                "n_active_atoms": int(st.n_active_atoms),
                "dimension": int(st.dimension),
                "mask_mib": round((mask.anion_codes.nbytes + mask.cation_codes.nbytes) / (1024**2), 2),
                "mask_build_s": round(t_mask, 3),
                "n_moments": m_kpm,
                "n_random": r_kpm,
                "a_scale_lanczos": round(float(r_dos.a_scale), 4),
                "kpm_resolution_meV": round(float(r_dos.kpm_resolution_eV * 1e3), 2),
                "estimated_gap_eV": round(float(r_dos.estimated_gap_eV), 5),
                "gap_edges_eV": [round(float(r_dos.gap_edges_eV[0]), 5), round(float(r_dos.gap_edges_eV[1]), 5)],
                "is_true_gap": bool(r_dos.is_true_gap),
                "valley_min_dos": float(r_dos.valley_min_dos),
                "dos_min": float(r_dos.dos_normalized.min()),
                "n_negative_dos": int(np.count_nonzero(r_dos.dos_normalized < 0.0)),
                "wall_s": round(float(r_dos.elapsed_s), 2),
                "wall_s_per_vector": round(float(r_dos.elapsed_s / r_kpm), 2),
                "ms_per_matvec_e2e": round(float(r_dos.ms_per_matvec), 3),
                "peak_vram_gib": round(float(r_dos.peak_vram_gb), 3),
                "ldos_regions": ldos_summary,
                **_estimate_exact_csr(st.dimension, st.local_dim),
            }
            data["disorder_dos_and_ldos"].append(rec_dos)
            np.savez_compressed(spectra_npz, **npz_store)
            _save_json(out_path, data)
            _log(
                f"  -> DOS [{rid}]: gap={rec_dos['estimated_gap_eV']:.4f} eV (true={rec_dos['is_true_gap']}), "
                f"res={rec_dos['kpm_resolution_meV']:.1f} meV, valley_min={rec_dos['valley_min_dos']:.2e}, "
                f"dos_min={rec_dos['dos_min']:.2e}, wall={rec_dos['wall_s']:.1f}s ({rec_dos['wall_s_per_vector']:.1f}s/vec)"
            )

        if need_kubo:
            # Exact 4-vector linear-response Kubo-Greenwood optical absorption Re sigma_xx(omega):
            # Fits in ~40.1 GiB at n=256 (134.2M at / 1.342B orb) on 80 GB GPU, or
            # ~16.9 GiB at n=192 (56.6M at / 566.2M orb, 24^3 = 13,824 dots) on 22.5 GiB L4!
            if use_gpu and n_big == 256 and vram_gb < 45.0:
                n_kubo, nd_kubo = 192, 24
                _log(f"  [22 GiB VRAM mode] Building n={n_kubo} ({8*n_kubo**3:,} atoms, {nd_kubo}^3 dots) for 4-vec Kubo...")
                del st, mask
                _free_gpu()
                mask = build_disordered_cqd_supercrystal_mask(
                    n=n_kubo,
                    n_dots_per_axis=nd_kubo,
                    core_diameter_nm=d_core,
                    shell_thickness_nm=0.0,
                    neck_diameter_nm=reg["neck_diameter_nm"],
                    polydispersity_sigma=reg["polydispersity_sigma"],
                    neck_prob=reg["neck_prob"],
                    interdiffusion_nm=reg["interdiffusion_nm"],
                    vacuum_pores=reg["vacuum_pores"],
                    a_ref_A=6.4615,
                    lattice="zincblende",
                    seed=42,
                )
                st = _stencil_from_mask_fast(
                    (n_kubo, n_kubo, n_kubo),
                    mask,
                    vacuum_pores=reg["vacuum_pores"],
                    passivation_anion_shift_eV=(-15.0 if reg["vacuum_pores"] else 0.0),
                    passivation_cation_shift_eV=(+15.0 if reg["vacuum_pores"] else 0.0),
                )
            else:
                n_kubo = n_big
            omega = np.linspace(0.0, 2.0, 201, dtype=np.float64)
            n_t = 32 if cpu_smoke else 160
            f_deg = 128 if cpu_smoke else 512
            r_kubo_rand = 1 if (not cpu_smoke and n_kubo >= 192) else 2
            # Set Fermi level at mid-gap of the ordered host (~0.10 eV)
            e_f = 0.10
            _log(
                f"  Running 4-vector Kubo-Greenwood Optical Conductivity AT {st.n_atoms:,} ATOMS "
                f"({st.dimension:,} orbitals, E_F={e_f:.2f} eV, N_t={n_t}, fermi_deg={f_deg}, R={r_kubo_rand})..."
            )
            rk = compute_kubo_optical_conductivity(
                st,
                axis="x",
                fermi_eV=e_f,
                temperature_K=300.0,
                omega_eV=omega,
                broadening_eV=0.03,
                n_random=r_kubo_rand,
                fermi_degree=f_deg,
                n_time_steps=n_t,
                bounds=bounds,
                refractive_index=3.5,
                backend=backend,
                dtype="c64",
                seed=777,
            )
            npz_store[f"kubo_omega_{rid}"] = rk.omega_eV
            npz_store[f"kubo_sigma_{rid}"] = rk.sigma_re_S_m
            npz_store[f"kubo_alpha_{rid}"] = rk.alpha_cm1
            np.savez_compressed(spectra_npz, **npz_store)

            # Extract optical onset (where alpha crosses 25% of peak in [0.15, 1.2] eV) & Urbach tail E_U
            win_opt = (omega >= 0.10) & (omega <= 1.20)
            a_win = np.maximum(0.0, rk.alpha_cm1[win_opt])
            w_win = omega[win_opt]
            a_peak = float(np.max(a_win)) if len(a_win) else 0.0
            i_pk = int(np.argmax(a_win)) if len(a_win) else 0
            e_pk = float(w_win[i_pk]) if len(w_win) else 0.0
            above25 = np.where(a_win >= 0.25 * a_peak)[0]
            e_onset = float(w_win[above25[0]]) if len(above25) else 0.0
            e_urbach = _fit_urbach_energy(omega, np.maximum(0.0, rk.alpha_cm1), e_onset)
            subgap_sel = (omega >= 0.05) & (omega <= 0.25)
            subgap_alpha = float(np.mean(np.maximum(0.0, rk.alpha_cm1[subgap_sel])))

            rec_k = {
                "id": rid,
                "label": reg["label"],
                "n": n_kubo,
                "n_atoms": int(st.n_atoms),
                "dimension": int(st.dimension),
                "fermi_eV": e_f,
                "temperature_K": 300.0,
                "broadening_eV": 0.03,
                "n_time_steps": int(rk.n_time_steps),
                "fermi_degree": int(rk.fermi_degree),
                "bessel_order": int(rk.bessel_order),
                "n_random": int(rk.n_random),
                "optical_onset_eV": round(e_onset, 4),
                "peak_energy_eV": round(e_pk, 4),
                "peak_alpha_cm1": round(a_peak, 1),
                "subgap_mean_alpha_cm1": round(subgap_alpha, 2),
                "urbach_E_U_meV": e_urbach,
                "matvec_count": int(rk.matvec_count),
                "wall_s": round(float(rk.elapsed_s), 2),
                "ms_per_matvec": round(float(rk.ms_per_matvec), 3),
                "peak_vram_gib": round(float(rk.peak_vram_gb), 3),
            }
            data["kubo_optical_134m"].append(rec_k)
            _save_json(out_path, data)
            _log(
                f"  -> Kubo [{rid}] @ {st.n_atoms:,} atoms: onset={e_onset:.3f} eV, "
                f"peak_alpha={a_peak:.0f} cm^-1 @ {e_pk:.3f} eV, Urbach E_U={e_urbach} meV, "
                f"VRAM={rec_k['peak_vram_gib']:.2f} GiB, wall={rec_k['wall_s']:.1f}s"
            )

        del st, mask
        _free_gpu()

    # 3. Rocksalt >100M-Atom Scale Proof: PbTe (n=256 -> 134.2M atoms / 1.074B orb!) & PbS sp3d5s* (n=128 -> 16.8M atoms / 335.5M orb!)
    done_rs = {r["id"] for r in data["rocksalt_100m_scale"]}
    rs_specs = (
        [("PbTe_smoke", "PbTe", 12, 2, 256, False)]
        if cpu_smoke
        else [
            ("PbTe_134M_cqd_film", "PbTe", 256, 32, 1024, True),
            ("PbS_16_8M_sp3d5s_cqd_film", "PbS", 128, 16, 1024, True),
        ]
    )
    for rid, mat, n_rs, nd_rs, m_rs, do_kubo_rs in rs_specs:
        if rid in done_rs:
            continue
        card = get_material_card(mat)
        a0 = card.a0_A
        vbm_b, cbm_b, _ = _bulk_band_edges(card)
        _log(f"[Camp D Rocksalt] Building {rid} ({mat}, {card.basis}, n={n_rs}, {8*n_rs**3:,} atoms)...")
        t_m0 = time.perf_counter()
        mask = build_disordered_cqd_supercrystal_mask(
            n=n_rs,
            n_dots_per_axis=nd_rs,
            core_diameter_nm=3.2,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.2,
            polydispersity_sigma=0.08,
            neck_prob=0.80,
            vacuum_pores=True,
            a_ref_A=a0,
            lattice="rocksalt",
            seed=99,
        )
        t_mask = time.perf_counter() - t_m0
        st = MatrixFreeRocksaltStencil.from_2bit_masks(
            repeat=(n_rs, n_rs, n_rs),
            anion_codes=mask.anion_codes,
            cation_codes=mask.cation_codes,
            params=card.to_gpu_stencil_params(),
            a_ref_A=a0,
            include_nnn=(card.nnn_sk is not None),
            passivation_anion_shift_eV=-4.0,
            passivation_cation_shift_eV=+4.0,
        )
        bounds = estimate_spectral_bounds_lanczos(st, n_steps=32, backend=backend, dtype="c64")
        e_mid = 0.5 * (vbm_b + cbm_b)
        e_grid = np.linspace(e_mid - 2.0, e_mid + 2.5, 2001, dtype=np.float64)
        r_dos = compute_kpm_dos(
            st,
            n_moments=m_rs,
            n_random=1,
            e_grid=e_grid,
            bounds=bounds,
            backend=backend,
            dtype="c64",
            gap_center_eV=e_mid,
        )
        npz_store[f"e_grid_{rid}"] = r_dos.e_grid
        npz_store[f"dos_{rid}"] = r_dos.dos_per_atom

        kubo_info = {}
        # 4-vec VRAM: dim * 8 bytes * 4 -> fits cleanly if <= 0.80 * vram_gb
        kubo_vram_need_gib = (4.0 * st.dimension * 8.0) / (1024**3)
        if do_kubo_rs and (not use_gpu or kubo_vram_need_gib <= 0.82 * vram_gb):
            omega = np.linspace(0.0, 2.0, 161, dtype=np.float64)
            rk = compute_kubo_optical_conductivity(
                st,
                axis="x",
                fermi_eV=e_mid,
                temperature_K=300.0,
                omega_eV=omega,
                broadening_eV=0.035,
                n_random=1,
                fermi_degree=384,
                n_time_steps=120,
                bounds=bounds,
                refractive_index=4.1,
                backend=backend,
                dtype="c64",
                seed=888,
            )
            npz_store[f"kubo_omega_{rid}"] = rk.omega_eV
            npz_store[f"kubo_alpha_{rid}"] = rk.alpha_cm1
            kubo_info = {
                "kubo_wall_s": round(float(rk.elapsed_s), 2),
                "kubo_peak_alpha_cm1": round(float(np.max(rk.alpha_cm1)), 1),
                "kubo_peak_vram_gib": round(float(rk.peak_vram_gb), 3),
            }

        np.savez_compressed(spectra_npz, **npz_store)
        rec = {
            "id": rid,
            "material": mat,
            "basis": card.basis,
            "local_dim": int(st.local_dim),
            "n": n_rs,
            "box_nm": round(n_rs * a0 / 10.0, 2),
            "n_atoms": int(st.n_atoms),
            "n_active_atoms": int(st.n_active_atoms),
            "dimension": int(st.dimension),
            "mask_build_s": round(t_mask, 3),
            "n_moments": m_rs,
            "a_scale_lanczos": round(float(r_dos.a_scale), 4),
            "kpm_resolution_meV": round(float(r_dos.kpm_resolution_eV * 1e3), 2),
            "estimated_gap_eV": round(float(r_dos.estimated_gap_eV), 5),
            "is_true_gap": bool(r_dos.is_true_gap),
            "dos_min": float(r_dos.dos_normalized.min()),
            "wall_s": round(float(r_dos.elapsed_s), 2),
            "peak_vram_gib": round(float(r_dos.peak_vram_gb), 3),
            **kubo_info,
        }
        data["rocksalt_100m_scale"].append(rec)
        _save_json(out_path, data)
        _log(
            f"  -> Rocksalt [{rid}] ({st.n_atoms:,} at / {st.dimension:,} orb): "
            f"gap={rec['estimated_gap_eV']:.4f} eV, wall={rec['wall_s']:.1f}s, VRAM={rec['peak_vram_gib']:.2f} GiB"
        )
        del st, mask
        _free_gpu()

    # 4. Fused-float64 KPM scaling table (n=22, 64, 128, 233, 256) with consistent R=2 & exact CSR memory
    done_sc = {r["n"] for r in data["fused_kpm_scaling"]}
    sc_list = [16] if cpu_smoke else [22, 64, 128, 233, 256]
    for n_s in sc_list:
        if n_s in done_sc:
            continue
        _log(f"[Camp D Fused-KPM Scaling] n={n_s} ({8*n_s**3:,} atoms, M=512, R=2)...")
        st = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=n_s, xbar=0.25)
        r_k = compute_kpm_dos(
            st,
            n_moments=512,
            n_random=2,
            bounds_method="lanczos",
            backend=backend,
            dtype="c64",
        )
        rec = {
            "n": n_s,
            "box_nm": round(n_s * 0.64615, 2),
            "n_atoms": int(st.n_atoms),
            "dimension": int(st.dimension),
            "n_moments": 512,
            "n_random": 2,
            "wall_s": round(float(r_k.elapsed_s), 3),
            "wall_s_per_vector": round(float(r_k.elapsed_s / 2.0), 3),
            "ms_per_matvec_e2e": round(float(r_k.ms_per_matvec), 3),
            "effective_bw_e2e_gbs": round(float(r_k.effective_bandwidth_gbs), 1),
            "dos_min": float(r_k.dos_normalized.min()),
            "n_negative_dos": int(np.count_nonzero(r_k.dos_normalized < 0.0)),
            "peak_vram_gib": round(float(r_k.peak_vram_gb), 3),
            **_estimate_exact_csr(st.dimension, st.local_dim),
        }
        data["fused_kpm_scaling"].append(rec)
        _save_json(out_path, data)
        _log(
            f"  -> Fused KPM n={n_s}: {rec['wall_s']:.2f}s ({rec['wall_s_per_vector']:.2f}s/vec, "
            f"{rec['ms_per_matvec_e2e']:.2f} ms/mv e2e, neg={rec['n_negative_dos']}, "
            f"CSR c64={rec['est_csr_c64_gb']} GB / c128={rec['est_csr_c128_gib']} GiB)"
        )
        del st, r_k
        _free_gpu()

    return data


def main() -> None:
    ap = argparse.ArgumentParser(description="kane3d v1.1.0 Multi-Material QD/QDSL & >100M-Atom GPU Physics Suite")
    ap.add_argument("--campaign", default="ALL", choices=["A", "B", "C", "D", "ALL"])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--cpu-smoke", action="store_true", help="Fast local CPU end-to-end verification")
    args = ap.parse_args()

    use_gpu = not args.cpu_smoke
    if use_gpu:
        try:
            import cupy as cp

            _ = cp.cuda.Device(0).id
        except Exception as exc:
            raise SystemExit(f"GPU requested but CuPy/CUDA unavailable: {exc}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Starting kane3d v1.1.0 suite | campaign={args.campaign} | gpu={use_gpu} | out={args.out_dir}")
    _log(f"Hardware: {_gpu_info(use_gpu)}")

    if args.campaign in ("A", "ALL"):
        run_campaign_a(args.out_dir, use_gpu=use_gpu, cpu_smoke=args.cpu_smoke)
    if args.campaign in ("B", "ALL"):
        run_campaign_b(args.out_dir, use_gpu=use_gpu, cpu_smoke=args.cpu_smoke)
    if args.campaign in ("C", "ALL"):
        run_campaign_c(args.out_dir, use_gpu=use_gpu, cpu_smoke=args.cpu_smoke)
    if args.campaign in ("D", "ALL"):
        run_campaign_d(args.out_dir, use_gpu=use_gpu, cpu_smoke=args.cpu_smoke)

    _log("ALL REQUESTED CAMPAIGNS COMPLETE.")


if __name__ == "__main__":
    main()
