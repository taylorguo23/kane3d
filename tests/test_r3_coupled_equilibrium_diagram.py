"""Unit & physics regression tests for Milestone R3 coupled 1D/3D TB-Poisson equilibrium solver."""
from __future__ import annotations

import numpy as np
import pytest

from kane3d.solvers.coupled_equilibrium_diagram import (
    build_variable_epsilon_poisson_1d,
    build_variable_epsilon_poisson_3d,
    solve_coupled_equilibrium_1d,
    solve_coupled_equilibrium_3d,
    solve_quantum_tb_poisson_1d,
)


def test_r3_periodic_gauss_neutrality_and_gauge_invariance_77_to_1():
    nz = 24
    dz = 3.0
    kappa = np.where((np.arange(nz) % 4) == 3, 2.86, 220.0)
    is_left = np.arange(nz) < (nz // 2)
    ec0 = np.where(is_left, 0.61, 0.36)
    ev0 = np.where(is_left, -0.11, -0.36)
    bw = np.full(nz, 0.08)
    dos = np.full(nz, 8.0 / 216.0)
    ndop = np.where(is_left, -5e-4, +5e-4)

    r0 = solve_coupled_equilibrium_1d(
        kappa_z=kappa, e_cbm_0_z=ec0, e_vbm_0_z=ev0,
        bw_c_z=bw, bw_v_z=bw, dos_prefactor_z=dos, n_dop_z=ndop,
        dz_nm=dz, temperature_K=300.0, bc_mode="periodic_neutral",
    )
    assert r0.converged
    assert r0.gauss_law_neutrality_err_e < 1e-12
    assert abs(float(np.mean(r0.phi_V))) < 1e-12
    assert r0.built_in_potential_V > 0.15

    # Shift energy reference by +2.5 eV -> phi and (E_c - E_F) must be invariant to < 1e-11
    r1 = solve_coupled_equilibrium_1d(
        kappa_z=kappa, e_cbm_0_z=ec0 + 2.5, e_vbm_0_z=ev0 + 2.5,
        bw_c_z=bw, bw_v_z=bw, dos_prefactor_z=dos, n_dop_z=ndop,
        dz_nm=dz, temperature_K=300.0, bc_mode="periodic_neutral",
    )
    assert r1.converged
    assert np.max(np.abs(r1.phi_V - r0.phi_V)) < 1e-10
    assert np.max(np.abs((r1.e_cbm_profile_eV - r1.fermi_level_eV) - (r0.e_cbm_profile_eV - r0.fermi_level_eV))) < 1e-10


def test_r3_dirichlet_grounded_gauss_flux_balance():
    nz = 16
    dz = 4.0
    kappa = np.where((np.arange(nz) % 4) == 3, 2.5, 15.0)
    is_left = np.arange(nz) < (nz // 2)
    r = solve_coupled_equilibrium_1d(
        kappa_z=kappa,
        e_cbm_0_z=np.full(nz, 0.39),
        e_vbm_0_z=np.full(nz, -0.39),
        bw_c_z=np.full(nz, 0.06),
        bw_v_z=np.full(nz, 0.05),
        dos_prefactor_z=np.full(nz, 2.0 / 64.0),
        n_dop_z=np.where(is_left, -3e-4, +3e-4),
        dz_nm=dz,
        temperature_K=77.0,
        bc_mode="dirichlet_grounded",
        phi_left_V=-0.15,
        phi_right_V=+0.15,
        fermi_dirichlet_eV=0.0,
    )
    assert r.converged
    assert r.gauss_law_neutrality_err_e < 1e-10
    assert r.phi_V[0] < 0.0 and r.phi_V[-1] > 0.0


def test_r3_1d_3d_exact_uniform_lateral_identity_and_77_to_1_parity():
    # When 3D stack is laterally uniform, 3D and 1D solutions MUST agree to machine precision!
    nx, ny, nz = 2, 2, 8
    dz = 5.0
    is_left = np.arange(nz) < (nz // 2)
    k1 = np.where((np.arange(nz) % 4) == 3, 2.86, 220.0)
    ec1 = np.where(is_left, 0.55, 0.36)
    ev1 = np.where(is_left, -0.17, -0.36)
    bw1 = np.full(nz, 0.08)
    dos1 = np.full(nz, 8.0 / 216.0)
    nd1 = np.where(is_left, -5e-4, +5e-4)

    r1 = solve_coupled_equilibrium_1d(
        kappa_z=k1, e_cbm_0_z=ec1, e_vbm_0_z=ev1,
        bw_c_z=bw1, bw_v_z=bw1, dos_prefactor_z=dos1, n_dop_z=nd1,
        dz_nm=dz, temperature_K=300.0, bc_mode="periodic_neutral",
    )
    r3 = solve_coupled_equilibrium_3d(
        kappa_3d=np.broadcast_to(k1[None, None, :], (nx, ny, nz)).copy(),
        e_cbm_0_3d=np.broadcast_to(ec1[None, None, :], (nx, ny, nz)).copy(),
        e_vbm_0_3d=np.broadcast_to(ev1[None, None, :], (nx, ny, nz)).copy(),
        bw_c_3d=np.broadcast_to(bw1[None, None, :], (nx, ny, nz)).copy(),
        bw_v_3d=np.broadcast_to(bw1[None, None, :], (nx, ny, nz)).copy(),
        dos_prefactor_3d=np.broadcast_to(dos1[None, None, :], (nx, ny, nz)).copy(),
        n_dop_3d=np.broadcast_to(nd1[None, None, :], (nx, ny, nz)).copy(),
        dxyz_nm=(3.0, 3.0, dz),
        temperature_K=300.0,
        bc_z="periodic_neutral",
    )
    assert r3.converged
    assert r3.gauss_law_neutrality_err_e < 1e-11
    assert np.max(np.abs(np.mean(r3.phi_V, axis=(0, 1)) - r1.phi_V)) < 1e-9
    assert np.max(np.max(r3.phi_V, axis=(0, 1)) - np.min(r3.phi_V, axis=(0, 1))) < 1e-11


def test_r3_poisson_operators_symmetric_psd():
    A1 = build_variable_epsilon_poisson_1d(np.array([220.0, 2.86, 220.0, 2.86]), 2.0, bc_mode="periodic_neutral").toarray()
    assert np.max(np.abs(A1 - A1.T)) < 1e-14
    assert np.min(np.linalg.eigvalsh(A1)) > -1e-13

    k3 = np.full((2, 2, 4), 220.0)
    k3[1, 1, :] = 2.86
    A3 = build_variable_epsilon_poisson_3d(k3, (2.0, 2.0, 2.0), bc_z="periodic_neutral").toarray()
    assert np.max(np.abs(A3 - A3.T)) < 1e-14
    assert np.min(np.linalg.eigvalsh(A3)) > -1e-13


def test_r3_quantum_tb_poisson_1d_adjoint_neutrality_77_to_1():
    n_dots = 8
    N = n_dots * 2
    H0 = np.zeros((N, N), dtype=np.complex128)
    s2l = np.repeat(np.arange(n_dots, dtype=np.int64), 2)
    for d in range(n_dots):
        sh = 0.20 if d < 4 else 0.0
        H0[2 * d, 2 * d] = -0.35 + sh
        H0[2 * d + 1, 2 * d + 1] = +0.35 + sh
        dn = (d + 1) % n_dots
        H0[2 * d, 2 * dn] = H0[2 * dn, 2 * d] = -0.015
        H0[2 * d + 1, 2 * dn + 1] = H0[2 * dn + 1, 2 * d + 1] = -0.025
    kappa = np.where((np.arange(n_dots) % 4) == 3, 2.86, 220.0)
    ndop = np.where(np.arange(n_dots) < 4, -0.05, +0.05)
    r = solve_quantum_tb_poisson_1d(
        H0=H0, site_to_layer=s2l, n_electrons_neutral=float(n_dots),
        kappa_z=kappa, n_dop_per_layer_e=ndop, dz_nm=5.0, area_nm2=36.0, temperature_K=300.0,
    )
    assert r["converged"]
    assert r["gauss_law_neutrality_err_e"] < 1e-12
    assert 0.02 < r["built_in_potential_V"] < 0.25
