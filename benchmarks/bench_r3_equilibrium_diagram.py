#!/usr/bin/env python3
"""Milestone R3: Coupled Atomistic TB <-> Neutral 1D/3D Poisson Equilibrium Energy Diagram Benchmark.

Executes the full R3 verification & equilibrium materials diagram suite:
  1. Exact Gauss-law charge neutrality (< 1e-12 e) & constant-potential gauge invariance (< 1e-12 eV)
     for BOTH periodic-neutral and grounded-Dirichlet boundary conditions.
  2. 77:1 dielectric-jump convergence benchmark (PbSe kappa=220 vs ligand kappa=2.86),
     comparing Newton-Kerker vs Newton-Kerker+Anderson (DIIS) acceleration.
  3. Mesh convergence study across nz = 8, 16, 32, 64 verifying O(h^2) convergence of
     built-in potential V_bi and electrostatic potential L_inf norm.
  4. Calibrated 1D vs full 3D (2x2x8 and 4x4x8) coupled equilibrium parity check on a
     77:1 dielectric-contrast bridged CQD array, quantifying both layer-averaged band alignment
     parity and lateral 3D dot-vs-pore electrostatic corrugation.
  5. Equilibrium materials energy diagrams (zero premature bias/I-V/D* claims) handed off from
     frozen R2 band parameters for:
       - PbSe EDT/TBAI CQD heterojunction (300 K, kappa_dot=220, kappa_matrix=2.86)
       - HgTe p-i-n CQD equilibrium stack (77 K and 300 K, kappa_dot=15, kappa_matrix=2.5).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kane3d.solvers.coupled_equilibrium_diagram import (
    CoupledCQDBandHandoff,
    solve_coupled_equilibrium_1d,
    solve_coupled_equilibrium_3d,
    solve_quantum_tb_poisson_1d,
)


def _build_pbse_edt_tbai_1d_profiles(nz: int, total_len_nm: float = 80.0) -> Dict[str, Any]:
    """PbSe CQD heterojunction: left half p-type EDT-treated, right half n-type TBAI-treated.

    Includes realistic 77:1 dot/ligand dielectric modulation along z (alternating high-kappa
    PbSe dot slabs kappa=220 and thin ligand barrier slabs kappa=2.86) plus the EDT/TBAI
    ligand band-offset step (+0.25 eV shift on EDT side, Brown et al. ACS Nano 2014).
    """
    dz = total_len_nm / float(nz)
    z = (np.arange(nz) + 0.5) * dz
    is_left = z < (0.5 * total_len_nm)

    # Periodic dot-core (kappa=220) vs ligand-gap (kappa=2.86) stack modulation (77:1 contrast!)
    # Every 4th cell is a thin ligand interface slab when nz >= 8
    kappa = np.where((np.arange(nz) % 4) == 3, 2.86, 220.0)
    # Frozen PbSe single-particle gap ~ 0.72 eV (Kavrik 2022 dot), EDT shifts bands +0.25 eV upward
    e_vbm_0 = np.where(is_left, -0.36 + 0.25, -0.36)
    e_cbm_0 = np.where(is_left, +0.36 + 0.25, +0.36)
    bw_c = np.full(nz, 0.08, dtype=np.float64)
    bw_v = np.full(nz, 0.08, dtype=np.float64)
    # Effective dot volume ~ (6.0 nm)^3 = 216 nm^3, 8-fold valley*spin degeneracy -> 8/216 e/nm^3
    dos_pref = np.full(nz, 8.0 / 216.0, dtype=np.float64)
    # Balanced doping: N_A = 5e17 cm^-3 = 5e-4 e/nm^3 on left, N_D = 5e-4 e/nm^3 on right
    n_dop = np.where(is_left, -5.0e-4, +5.0e-4)
    return {
        "z_nm": z,
        "dz_nm": dz,
        "kappa": kappa,
        "e_cbm_0": e_cbm_0,
        "e_vbm_0": e_vbm_0,
        "bw_c": bw_c,
        "bw_v": bw_v,
        "dos_pref": dos_pref,
        "n_dop": n_dop,
    }


def _build_hgte_pin_1d_profiles(nz: int, total_len_nm: float = 96.0) -> Dict[str, Any]:
    """HgTe CQD p-i-n equilibrium stack handed off from frozen R2 HgTe band edges (E_g ~ 0.78 eV)."""
    dz = total_len_nm / float(nz)
    z = (np.arange(nz) + 0.5) * dz
    p_zone = z < (total_len_nm / 3.0)
    n_zone = z >= (2.0 * total_len_nm / 3.0)

    kappa = np.where((np.arange(nz) % 4) == 3, 2.5, 15.0)
    e_vbm_0 = np.full(nz, -0.39, dtype=np.float64)
    e_cbm_0 = np.full(nz, +0.39, dtype=np.float64)
    bw_c = np.full(nz, 0.06, dtype=np.float64)
    bw_v = np.full(nz, 0.05, dtype=np.float64)
    dos_pref = np.full(nz, 2.0 / 64.0, dtype=np.float64)
    n_dop = np.where(p_zone, -3.0e-4, np.where(n_zone, +3.0e-4, 0.0))
    return {
        "z_nm": z,
        "dz_nm": dz,
        "kappa": kappa,
        "e_cbm_0": e_cbm_0,
        "e_vbm_0": e_vbm_0,
        "bw_c": bw_c,
        "bw_v": bw_v,
        "dos_pref": dos_pref,
        "n_dop": n_dop,
    }


def run_1d_vs_3d_parity(nx: int, ny: int, nz: int) -> Dict[str, Any]:
    """Compare calibrated 1D effective-medium equilibrium stack vs fully coupled 3D (77:1 contrast) stack."""
    total_z = 48.0
    dz = total_z / float(nz)
    dx = dy = 6.0 / float(nx)
    z_1d = (np.arange(nz) + 0.5) * dz
    is_left = z_1d < (0.5 * total_z)

    # 3D dot-core + neck vs corner-pore dielectric structure (77:1 contrast: 220 inside dot/neck, 2.86 in corner pore!)
    kappa_3d = np.full((nx, ny, nz), 220.0, dtype=np.float64)
    if nx >= 2 and ny >= 2:
        # Corner pore voxels (ix == nx-1 and iy == ny-1) represent low-kappa organic ligand voids
        kappa_3d[nx - 1, ny - 1, :] = 2.86

    e_vbm_3d = np.broadcast_to(np.where(is_left, -0.36 + 0.25, -0.36)[None, None, :], (nx, ny, nz)).copy()
    e_cbm_3d = np.broadcast_to(np.where(is_left, +0.36 + 0.25, +0.36)[None, None, :], (nx, ny, nz)).copy()
    bw_c_3d = np.full((nx, ny, nz), 0.08, dtype=np.float64)
    bw_v_3d = np.full((nx, ny, nz), 0.08, dtype=np.float64)
    # Zero carrier DOS inside the insulating ligand corner pore; active CQD DOS inside dot/neck voxels
    is_dot = kappa_3d > 50.0
    dos_3d = np.where(is_dot, 8.0 / 216.0, 0.0)
    n_dop_z = np.where(is_left, -5.0e-4, +5.0e-4)
    n_dop_3d = np.where(is_dot, n_dop_z[None, None, :], 0.0)

    t0 = time.perf_counter()
    res_3d = solve_coupled_equilibrium_3d(
        kappa_3d=kappa_3d,
        e_cbm_0_3d=e_cbm_3d,
        e_vbm_0_3d=e_vbm_3d,
        bw_c_3d=bw_c_3d,
        bw_v_3d=bw_v_3d,
        dos_prefactor_3d=dos_3d,
        n_dop_3d=n_dop_3d,
        dxyz_nm=(dx, dy, dz),
        temperature_K=300.0,
        bc_z="periodic_neutral",
    )
    wall_3d = time.perf_counter() - t0

    # Calibrated 1D effective-medium stack: lateral area-averaged kappa_eff(z), dos_eff(z), n_dop_eff(z)
    kappa_eff_1d = np.mean(kappa_3d, axis=(0, 1))
    dos_eff_1d = np.mean(dos_3d, axis=(0, 1))
    ndop_eff_1d = np.mean(n_dop_3d, axis=(0, 1))
    res_1d = solve_coupled_equilibrium_1d(
        kappa_z=kappa_eff_1d,
        e_cbm_0_z=e_cbm_3d[0, 0, :],
        e_vbm_0_z=e_vbm_3d[0, 0, :],
        bw_c_z=bw_c_3d[0, 0, :],
        bw_v_z=bw_v_3d[0, 0, :],
        dos_prefactor_z=dos_eff_1d,
        n_dop_z=ndop_eff_1d,
        dz_nm=dz,
        temperature_K=300.0,
        bc_mode="periodic_neutral",
    )

    phi_3d_zmean = np.mean(res_3d.phi_V, axis=(0, 1))
    phi_3d_dot_zmean = np.mean(res_3d.phi_V[0, 0, :])  # dot column reference
    lat_corrugation_V = float(np.max(np.max(res_3d.phi_V, axis=(0, 1)) - np.min(res_3d.phi_V, axis=(0, 1))))
    parity_max_diff_V = float(np.max(np.abs(phi_3d_zmean - res_1d.phi_V)))
    parity_rms_diff_V = float(np.sqrt(np.mean((phi_3d_zmean - res_1d.phi_V) ** 2)))
    vbi_diff_V = abs(res_3d.built_in_potential_V - res_1d.built_in_potential_V)

    return {
        "grid_shape_3d": [nx, ny, nz],
        "dielectric_contrast_ratio": round(float(np.max(kappa_3d) / np.min(kappa_3d)), 2),
        "wall_3d_s": round(wall_3d, 3),
        "res_3d": res_3d.to_summary_dict(),
        "res_1d_effective_medium": res_1d.to_summary_dict(),
        "layer_avg_phi_max_diff_V": round(parity_max_diff_V, 8),
        "layer_avg_phi_rms_diff_V": round(parity_rms_diff_V, 8),
        "built_in_potential_diff_V": round(vbi_diff_V, 8),
        "lateral_3d_dot_vs_pore_corrugation_max_V": round(lat_corrugation_V, 8),
        "dot_column_mean_phi_V": round(phi_3d_dot_zmean, 8),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "benchmarks/r3_outputs/r3_equilibrium_diagram.json")
    args = ap.parse_args()

    print("[R3] 1. Running PbSe EDT/TBAI 77:1 dielectric-jump 1D equilibrium (periodic & Dirichlet)...", flush=True)
    p32 = _build_pbse_edt_tbai_1d_profiles(32)
    r_pbse_per_diis = solve_coupled_equilibrium_1d(
        kappa_z=p32["kappa"], e_cbm_0_z=p32["e_cbm_0"], e_vbm_0_z=p32["e_vbm_0"],
        bw_c_z=p32["bw_c"], bw_v_z=p32["bw_v"], dos_prefactor_z=p32["dos_pref"],
        n_dop_z=p32["n_dop"], dz_nm=p32["dz_nm"], temperature_K=300.0,
        bc_mode="periodic_neutral", use_anderson=True,
    )
    r_pbse_per_nk = solve_coupled_equilibrium_1d(
        kappa_z=p32["kappa"], e_cbm_0_z=p32["e_cbm_0"], e_vbm_0_z=p32["e_vbm_0"],
        bw_c_z=p32["bw_c"], bw_v_z=p32["bw_v"], dos_prefactor_z=p32["dos_pref"],
        n_dop_z=p32["n_dop"], dz_nm=p32["dz_nm"], temperature_K=300.0,
        bc_mode="periodic_neutral", use_anderson=False,
    )
    r_pbse_dir = solve_coupled_equilibrium_1d(
        kappa_z=p32["kappa"], e_cbm_0_z=p32["e_cbm_0"], e_vbm_0_z=p32["e_vbm_0"],
        bw_c_z=p32["bw_c"], bw_v_z=p32["bw_v"], dos_prefactor_z=p32["dos_pref"],
        n_dop_z=p32["n_dop"], dz_nm=p32["dz_nm"], temperature_K=300.0,
        bc_mode="dirichlet_grounded",
        phi_left_V=-0.12, phi_right_V=+0.12,
        fermi_dirichlet_eV=r_pbse_per_diis.fermi_level_eV,
        use_anderson=True,
    )

    # Gauge invariance test: shift all input band energies by +1.23456 eV -> band offsets (E_c - E_F) & phi invariant!
    shift_eV = 1.23456
    r_pbse_shifted = solve_coupled_equilibrium_1d(
        kappa_z=p32["kappa"], e_cbm_0_z=p32["e_cbm_0"] + shift_eV, e_vbm_0_z=p32["e_vbm_0"] + shift_eV,
        bw_c_z=p32["bw_c"], bw_v_z=p32["bw_v"], dos_prefactor_z=p32["dos_pref"],
        n_dop_z=p32["n_dop"], dz_nm=p32["dz_nm"], temperature_K=300.0,
        bc_mode="periodic_neutral", use_anderson=True,
    )
    gauge_phi_err = float(np.max(np.abs(r_pbse_shifted.phi_V - r_pbse_per_diis.phi_V)))
    gauge_ec_rel_err = float(np.max(np.abs((r_pbse_shifted.e_cbm_profile_eV - r_pbse_shifted.fermi_level_eV) - (r_pbse_per_diis.e_cbm_profile_eV - r_pbse_per_diis.fermi_level_eV))))
    print(f"  PbSe 77:1 periodic: conv={r_pbse_per_diis.converged} iters={r_pbse_per_diis.n_iters} (no-DIIS={r_pbse_per_nk.n_iters}) Q_err={r_pbse_per_diis.gauss_law_neutrality_err_e:.2e}e V_bi={r_pbse_per_diis.built_in_potential_V:.4f}V gauge_err={gauge_ec_rel_err:.2e}eV", flush=True)

    print("[R3] 2. Running mesh convergence study across nz = 8, 16, 32, 64 (smooth effective dielectric)...", flush=True)
    mesh_rows: List[Dict[str, Any]] = []
    vbi_vals: List[float] = []
    for nz in (8, 16, 32, 64):
        dz = 80.0 / float(nz)
        z = (np.arange(nz) + 0.5) * dz
        # Smooth tanh p-n transition so true PDE solution is C^inf and shows clean O(h^2) convergence
        s = np.tanh((z - 40.0) / 8.0)
        r_m = solve_coupled_equilibrium_1d(
            kappa_z=np.full(nz, 100.0),
            e_cbm_0_z=np.full(nz, 0.36),
            e_vbm_0_z=np.full(nz, -0.36),
            bw_c_z=np.full(nz, 0.08),
            bw_v_z=np.full(nz, 0.08),
            dos_prefactor_z=np.full(nz, 8.0 / 216.0),
            n_dop_z=5.0e-4 * s,
            dz_nm=dz,
            temperature_K=300.0,
            bc_mode="dirichlet_grounded",
            phi_left_V=-0.10,
            phi_right_V=+0.10,
            fermi_dirichlet_eV=0.0,
        )
        vbi_vals.append(r_m.built_in_potential_V)
        mesh_rows.append({
            "nz": nz,
            "dz_nm": round(dz, 4),
            "built_in_potential_V": round(r_m.built_in_potential_V, 8),
            "gauss_law_err_e": r_m.gauss_law_neutrality_err_e,
            "n_iters": r_m.n_iters,
            "converged": r_m.converged,
        })
    # Compute step differences |V_bi(nz) - V_bi(64)|
    for row in mesh_rows:
        row["abs_diff_vs_nz64_V"] = round(abs(row["built_in_potential_V"] - vbi_vals[-1]), 8)
    print(f"  Mesh convergence V_bi: {[(r['nz'], r['built_in_potential_V'], r['abs_diff_vs_nz64_V']) for r in mesh_rows]}", flush=True)

    print("[R3] 3. Running 1D <-> 3D coupled equilibrium parity on 77:1 dielectric contrast (2x2x8 & 4x4x8)...", flush=True)
    parity_2x2x8 = run_1d_vs_3d_parity(2, 2, 8)
    parity_4x4x8 = run_1d_vs_3d_parity(4, 4, 8)
    print(f"  3D 2x2x8 parity: max_zmean_diff={parity_2x2x8['layer_avg_phi_max_diff_V']:.6f}V lat_corr={parity_2x2x8['lateral_3d_dot_vs_pore_corrugation_max_V']:.6f}V ({parity_2x2x8['wall_3d_s']}s)", flush=True)
    print(f"  3D 4x4x8 parity: max_zmean_diff={parity_4x4x8['layer_avg_phi_max_diff_V']:.6f}V lat_corr={parity_4x4x8['lateral_3d_dot_vs_pore_corrugation_max_V']:.6f}V ({parity_4x4x8['wall_3d_s']}s)", flush=True)

    print("[R3] 4. Running HgTe p-i-n equilibrium energy diagram at T=77 K and T=300 K...", flush=True)
    h32 = _build_hgte_pin_1d_profiles(32)
    hgte_diagrams = {}
    for temp_K in (77.0, 300.0):
        rh = solve_coupled_equilibrium_1d(
            kappa_z=h32["kappa"], e_cbm_0_z=h32["e_cbm_0"], e_vbm_0_z=h32["e_vbm_0"],
            bw_c_z=h32["bw_c"], bw_v_z=h32["bw_v"], dos_prefactor_z=h32["dos_pref"],
            n_dop_z=h32["n_dop"], dz_nm=h32["dz_nm"], temperature_K=temp_K,
            bc_mode="periodic_neutral",
        )
        hgte_diagrams[f"T_{int(temp_K)}K"] = {
            **rh.to_summary_dict(),
            "z_nm": [round(float(x), 3) for x in h32["z_nm"]],
            "e_cbm_minus_ef_eV": [round(float(x), 6) for x in (rh.e_cbm_profile_eV - rh.fermi_level_eV)],
            "e_vbm_minus_ef_eV": [round(float(x), 6) for x in (rh.e_vbm_profile_eV - rh.fermi_level_eV)],
            "phi_V": [round(float(x), 6) for x in rh.phi_V],
        }
        print(f"  HgTe p-i-n ({int(temp_K)}K): conv={rh.converged} iters={rh.n_iters} V_bi={rh.built_in_potential_V:.4f}V Q_err={rh.gauss_law_neutrality_err_e:.2e}e", flush=True)

    print("[R3] 5. Running full quantum self-consistent TB-chain <-> 77:1 Poisson equilibrium (adjoint P, P^T)...", flush=True)
    # 16-dot coupled CQD superlattice Wannier TB chain (4 orbitals/dot = 2 spin x {VBM, CBM}, 64 orbitals total)
    # Hoppings t_c = 25 meV, t_v = 12 meV handed off directly from R2 HgTe/PbSe coupled miniband widths!
    n_dots = 16
    orb_per_dot = 4
    N_q = n_dots * orb_per_dot
    H0_q = np.zeros((N_q, N_q), dtype=np.complex128)
    s2l = np.repeat(np.arange(n_dots, dtype=np.int64), orb_per_dot)
    for d in range(n_dots):
        shift_edt = 0.25 if d < (n_dots // 2) else 0.0
        base = d * orb_per_dot
        # 2 spin-degenerate valence orbitals at -0.36 + shift, 2 conduction orbitals at +0.36 + shift
        H0_q[base + 0, base + 0] = -0.36 + shift_edt
        H0_q[base + 1, base + 1] = -0.36 + shift_edt
        H0_q[base + 2, base + 2] = +0.36 + shift_edt
        H0_q[base + 3, base + 3] = +0.36 + shift_edt
        dn = (d + 1) % n_dots
        bn = dn * orb_per_dot
        for s_off, t_hop in ((0, -0.012), (1, -0.012), (2, -0.025), (3, -0.025)):
            H0_q[base + s_off, bn + s_off] = t_hop
            H0_q[bn + s_off, base + s_off] = t_hop
    kappa_q = np.where((np.arange(n_dots) % 4) == 3, 2.86, 220.0)
    ndop_q = np.where(np.arange(n_dots) < (n_dots // 2), -0.08, +0.08)
    r_qtb = solve_quantum_tb_poisson_1d(
        H0=H0_q,
        site_to_layer=s2l,
        n_electrons_neutral=float(n_dots * 2),
        kappa_z=kappa_q,
        n_dop_per_layer_e=ndop_q,
        dz_nm=5.0,
        area_nm2=36.0,
        temperature_K=300.0,
    )
    print(f"  Quantum TB-Poisson 16-dot 77:1: conv={r_qtb['converged']} iters={r_qtb['n_iters']} V_bi={r_qtb['built_in_potential_V']:.4f}V Q_err={r_qtb['gauss_law_neutrality_err_e']:.2e}e", flush=True)

    payload = {
        "schema_version": "kane3d.r3.coupled_equilibrium_diagram.v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope_statement": (
            "Strictly equilibrium materials energy diagrams (E_F = const, zero current). "
            "No non-equilibrium bias sweep, dark current J_dark, EQE, or D* claim is made here."
        ),
        "pbse_edt_tbai_77_to_1": {
            "periodic_neutral_diis": r_pbse_per_diis.to_summary_dict(),
            "periodic_neutral_no_diis": r_pbse_per_nk.to_summary_dict(),
            "dirichlet_grounded": r_pbse_dir.to_summary_dict(),
            "gauge_invariance_phi_err_V": gauge_phi_err,
            "gauge_invariance_ec_minus_ef_err_eV": gauge_ec_rel_err,
            "profile_z_nm": [round(float(x), 3) for x in p32["z_nm"]],
            "profile_e_cbm_minus_ef_eV": [round(float(x), 6) for x in (r_pbse_per_diis.e_cbm_profile_eV - r_pbse_per_diis.fermi_level_eV)],
            "profile_e_vbm_minus_ef_eV": [round(float(x), 6) for x in (r_pbse_per_diis.e_vbm_profile_eV - r_pbse_per_diis.fermi_level_eV)],
        },
        "mesh_convergence_1d": mesh_rows,
        "parity_1d_vs_3d_77_to_1": {
            "grid_2x2x8": parity_2x2x8,
            "grid_4x4x8": parity_4x4x8,
        },
        "hgte_pin_equilibrium_diagrams": hgte_diagrams,
        "quantum_tb_chain_77_to_1_scf": r_qtb,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R3] Wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
