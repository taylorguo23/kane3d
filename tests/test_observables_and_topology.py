"""Unit and physics verification tests for kane3d observables, topology, I/O bundles, and CLI.

All core tests are decoupled from specific eigensolvers (operating on analytic
tight-binding models such as Qi-Wu-Zhang and synthetic plane-wave eigenstates),
running fast under pytest Loop-1 / Loop-2 gates.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from kane3d.cli.main import main as cli_main
from kane3d.io.bundle import audit_run_bundle, load_run_bundle, save_run_bundle
from kane3d.observables.optics import (
    ALPHA_FROM_SIGMA_CM1,
    SIGMA_PREFACTOR_S_M,
    compute_dos,
    compute_optical_absorption,
    compute_spatial_localization,
    project_band_character,
)
from kane3d.schema.spec import SimulationSpec
from kane3d.topology.invariants import (
    apply_inversion_operator_kane8,
    build_inversion_operator_kane8,
    compute_berry_curvature_2d,
    compute_high_k_spurious_weight,
    compute_inversion_parity_kane8,
    compute_kramers_splitting,
    compute_wilson_loop,
    compute_wilson_loop_spectrum,
    fu_kane_z2_from_trims,
)


# ---------------------------------------------------------------------------
# Helpers: Qi-Wu-Zhang (QWZ) 2-band Chern insulator model & random unitaries
# ---------------------------------------------------------------------------

def _qwz_eigenvectors_2d(m: float, n_k: int = 20) -> np.ndarray:
    """Return eigenvectors of H_QWZ(kx, ky) = sin(kx) sx + sin(ky) sy + (m + cos kx + cos ky) sz."""
    ks = np.linspace(0.0, 2.0 * math.pi, n_k, endpoint=False)
    vecs = np.zeros((n_k, n_k, 2, 2), dtype=np.complex128)
    for i, kx in enumerate(ks):
        for j, ky in enumerate(ks):
            dx = math.sin(kx)
            dy = math.sin(ky)
            dz = m + math.cos(kx) + math.cos(ky)
            h = np.array([[dz, dx - 1j * dy], [dx + 1j * dy, -dz]], dtype=np.complex128)
            _, v = np.linalg.eigh(h)
            vecs[i, j] = v
    return vecs


def _random_unitary(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a Haar-like random unitary matrix in U(n)."""
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    phases = d / np.where(np.abs(d) > 0.0, np.abs(d), 1.0)
    return q * phases[None, :]


def _cubic_n_vecs(M: int) -> np.ndarray:
    rng = np.arange(-M, M + 1, dtype=np.int64)
    gx, gy, gz = np.meshgrid(rng, rng, rng, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)


# ---------------------------------------------------------------------------
# 1. Band character projection & 3D spatial localization
# ---------------------------------------------------------------------------

@pytest.mark.loop1
@pytest.mark.parametrize("layout", ["pw_major", "band_major"])
def test_project_band_character_sums_to_one(layout: str) -> None:
    rng = np.random.default_rng(42)
    n_k, n_pw, n_bands = 4, 27, 12
    raw = rng.normal(size=(n_k, 8 * n_pw, n_bands)) + 1j * rng.normal(
        size=(n_k, 8 * n_pw, n_bands)
    )
    # Normalize each state
    raw /= np.linalg.norm(raw, axis=-2, keepdims=True)

    proj = project_band_character(raw, n_pw=n_pw, layout=layout)
    expected_keys = {"gamma6", "gamma8_hh", "gamma8_lh", "gamma8", "gamma7"}
    assert set(proj.keys()) == expected_keys
    for arr in proj.values():
        assert arr.shape == (n_k, n_bands)
        assert np.all(arr >= 0.0) and np.all(arr <= 1.0 + 1e-15)

    np.testing.assert_allclose(proj["gamma8"], proj["gamma8_hh"] + proj["gamma8_lh"], atol=1e-15)
    total = proj["gamma6"] + proj["gamma8"] + proj["gamma7"]
    np.testing.assert_allclose(total, np.ones((n_k, n_bands)), atol=1e-14)

    # Pure basis state verification (indices 0,1 -> gamma6; 2,5 -> HH; 3,4 -> LH; 6,7 -> gamma7)
    pure = np.zeros((8 * n_pw, 4), dtype=np.complex128)
    if layout == "pw_major":
        pure[0 * 8 + 1, 0] = 1.0  # Gamma6 (-1/2)
        pure[3 * 8 + 2, 1] = 1.0  # Gamma8 HH (+3/2)
        pure[5 * 8 + 4, 2] = 1.0  # Gamma8 LH (-1/2)
        pure[2 * 8 + 6, 3] = 1.0  # Gamma7 (+1/2)
    else:
        pure[1 * n_pw + 0, 0] = 1.0
        pure[2 * n_pw + 3, 1] = 1.0
        pure[4 * n_pw + 5, 2] = 1.0
        pure[6 * n_pw + 2, 3] = 1.0

    p_pure = project_band_character(pure, n_pw=n_pw, layout=layout)
    np.testing.assert_allclose(p_pure["gamma6"], [1.0, 0.0, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(p_pure["gamma8_hh"], [0.0, 1.0, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(p_pure["gamma8_lh"], [0.0, 0.0, 1.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(p_pure["gamma7"], [0.0, 0.0, 0.0, 1.0], atol=1e-15)


@pytest.mark.loop1
def test_compute_spatial_localization_uniform_and_core_bound() -> None:
    M = 2
    n_vecs = _cubic_n_vecs(M)
    n_pw = len(n_vecs)
    N = 16
    # Cell-centered cubic core (x=0 inside |r_i| < 0.3*a) surrounded by wall (x=1)
    c = (np.arange(N) + 0.5) / N - 0.5
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    in_core = (np.abs(X) < 0.30) & (np.abs(Y) < 0.30) & (np.abs(Z) < 0.30)
    field_x = np.where(in_core, 0.0, 1.0)

    # State 0: uniform G=0 plane wave -> IPR == 1, loc_vol_frac == 1
    # State 1: Gaussian-weighted superposition peaked at r=0 (core center)
    vecs = np.zeros((n_pw, 8, 2), dtype=np.complex128)
    g0 = int(np.flatnonzero(np.all(n_vecs == 0, axis=1))[0])
    vecs[g0, 0, 0] = 1.0

    gauss_c = np.exp(-0.35 * np.sum(n_vecs**2, axis=1))
    gauss_c /= np.linalg.norm(gauss_c)
    vecs[:, 0, 1] = gauss_c

    loc = compute_spatial_localization(
        vecs.reshape(8 * n_pw, 2),
        n_vecs,
        field_x,
        layout="pw_major",
        grid_origin="centered",
    )

    total_w = loc["core_weight"] + loc["interface_weight"] + loc["wall_weight"]
    np.testing.assert_allclose(total_w, [1.0, 1.0], atol=1e-14)
    np.testing.assert_allclose(loc["ipr"][0], 1.0, atol=1e-13)
    np.testing.assert_allclose(loc["localization_volume_fraction"][0], 1.0, atol=1e-13)
    np.testing.assert_allclose(loc["core_weight"][0], float(np.mean(in_core)), atol=1e-13)

    # Core-peaked state should reside overwhelmingly in the core with smaller volume fraction
    assert loc["core_weight"][1] > 0.85
    assert loc["wall_weight"][1] < 0.15
    assert loc["ipr"][1] > 2.0
    assert 0.0 < loc["localization_volume_fraction"][1] < 0.5


# ---------------------------------------------------------------------------
# 2. Optical absorption & DOS
# ---------------------------------------------------------------------------

@pytest.mark.loop1
def test_optical_absorption_two_level_analytic_and_hermiticity() -> None:
    energies = np.array([-0.10, +0.20], dtype=np.float64)
    delta_e = 0.30
    eigvecs = np.eye(2, dtype=np.complex128)
    v0 = 0.85 + 0.25j  # eV * nm
    vx = np.array([[0.0, v0], [np.conj(v0), 0.0]], dtype=np.complex128)
    vy = np.zeros((2, 2), dtype=np.complex128)
    vz = np.zeros((2, 2), dtype=np.complex128)

    broadening = 0.015
    volume = 125.0  # nm^3
    n_r = 3.5
    grid = np.linspace(0.0, 0.8, 1601)

    res = compute_optical_absorption(
        energies,
        eigvecs,
        vx,
        vy,
        vz,
        fermi_eV=0.0,
        photon_eV_grid=grid,
        broadening_eV=broadening,
        polarization=(1.0, 0.0, 0.0),
        cell_volume_nm3=volume,
        include_intraband=False,
        refractive_index=n_r,
    )

    # Positivity
    assert np.all(res["sigma_re_S_m"] >= 0.0)
    assert np.all(res["alpha_cm1"] >= 0.0)
    assert np.all(res["joint_dos_eV_inv"] >= 0.0)

    # Dipole Hermiticity (real linear polarization)
    np.testing.assert_allclose(res["dipole_matrix"], res["dipole_matrix"].conj().T, atol=1e-15)
    np.testing.assert_allclose(res["oscillator_strength"], res["oscillator_strength"].T, atol=1e-15)
    np.testing.assert_allclose(res["oscillator_strength"][0, 1], abs(v0) ** 2, atol=1e-15)

    # Exact peak at hbar*omega == delta_e
    peak_idx = int(np.argmax(res["sigma_re_S_m"]))
    assert abs(grid[peak_idx] - delta_e) < 1e-12
    expected_peak_sigma = (
        (SIGMA_PREFACTOR_S_M / volume)
        * (abs(v0) ** 2 / delta_e)
        / (math.sqrt(2.0 * math.pi) * broadening)
    )
    np.testing.assert_allclose(res["sigma_re_S_m"][peak_idx], expected_peak_sigma, rtol=1e-12)
    np.testing.assert_allclose(
        res["alpha_cm1"][peak_idx],
        (ALPHA_FROM_SIGMA_CM1 / n_r) * expected_peak_sigma,
        rtol=1e-12,
    )

    # f-sum integral check
    integral_sigma = float(np.trapezoid(res["sigma_re_S_m"], grid))
    expected_integral = (SIGMA_PREFACTOR_S_M / volume) * (abs(v0) ** 2 / delta_e)
    np.testing.assert_allclose(integral_sigma, expected_integral, rtol=1e-6)

    # Dipole-allowed transition table contains exact 0 -> 1 entry
    assert len(res["transitions"]) == 1
    tr = res["transitions"][0]
    assert tr["initial_band"] == 0 and tr["final_band"] == 1
    np.testing.assert_allclose(tr["transition_eV"], delta_e, atol=1e-15)

    # Duck-typed callable velocity operators give identical output
    res_call = compute_optical_absorption(
        energies,
        eigvecs,
        lambda psi: vx @ psi,
        lambda psi: vy @ psi,
        lambda psi: vz @ psi,
        fermi_eV=0.0,
        photon_eV_grid=grid,
        broadening_eV=broadening,
        polarization=(1.0, 0.0, 0.0),
        cell_volume_nm3=volume,
        refractive_index=n_r,
    )
    np.testing.assert_allclose(res_call["sigma_re_S_m"], res["sigma_re_S_m"], atol=1e-14)

    # Intraband Drude response for doped state sitting at Fermi level
    vx_metal = np.array([[0.7, 0.0], [0.0, 0.7]], dtype=np.complex128)
    res_intra = compute_optical_absorption(
        np.array([0.0, 0.5]),
        eigvecs,
        vx_metal,
        vy,
        vz,
        fermi_eV=0.0,
        photon_eV_grid=grid,
        broadening_eV=0.02,
        cell_volume_nm3=volume,
        include_intraband=True,
    )
    assert res_intra["sigma_intraband_S_m"][0] > 0.0
    assert res_intra["sigma_intraband_S_m"][0] > res_intra["sigma_intraband_S_m"][-1]


@pytest.mark.loop1
def test_compute_dos_integrates_to_band_count() -> None:
    energies = np.array([[-0.2, 0.1, 0.4], [-0.15, 0.15, 0.35]], dtype=np.float64)
    grid = np.linspace(-1.0, 1.0, 2001)
    dos = compute_dos(energies, grid, broadening_eV=0.02)
    assert np.all(dos >= 0.0)
    integral = float(np.trapezoid(dos, grid))
    np.testing.assert_allclose(integral, 3.0, rtol=1e-6)


# ---------------------------------------------------------------------------
# 3. Fukui-Hatsugai-Suzuki Berry curvature & quantized Chern number on QWZ
# ---------------------------------------------------------------------------

@pytest.mark.loop1
@pytest.mark.parametrize("m,expected_chern", [(-1.0, -1), (+1.0, +1), (+3.0, 0)])
def test_fhs_berry_curvature_and_chern_qwz(m: float, expected_chern: int) -> None:
    n_k = 20
    vecs = _qwz_eigenvectors_2d(m, n_k=n_k)
    dk = 2.0 * math.pi / n_k
    omega, chern = compute_berry_curvature_2d(vecs, occupied_indices=[0], area_element=dk * dk)

    assert omega.shape == (n_k, n_k)
    np.testing.assert_allclose(chern, float(expected_chern), atol=1e-12)
    # Consistency between Berry curvature integral and Chern number
    np.testing.assert_allclose(np.sum(omega) * (dk * dk) / (2.0 * math.pi), chern, atol=1e-13)

    # Gauge invariance under random U(1) phase rotation at every k-point
    rng = np.random.default_rng(100 + int(m * 10))
    phases = np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(n_k, n_k, 1, 2)))
    omega_rot, chern_rot = compute_berry_curvature_2d(
        vecs * phases, occupied_indices=[0], area_element=dk * dk
    )
    np.testing.assert_allclose(omega_rot, omega, atol=1e-13)
    np.testing.assert_allclose(chern_rot, chern, atol=1e-13)


@pytest.mark.loop1
def test_fhs_multiband_nonabelian_gauge_invariance() -> None:
    """Block-diagonal doubled QWZ (C = -1 + (-1) = -2) under arbitrary random U(2) rotations."""
    n_k = 16
    v1 = _qwz_eigenvectors_2d(-1.0, n_k=n_k)
    # Build 4-band stacked eigenvectors with bands 0, 1 occupied (each C = -1 -> total C = -2)
    vecs = np.zeros((n_k, n_k, 4, 4), dtype=np.complex128)
    vecs[:, :, 0:2, 0] = v1[:, :, :, 0]
    vecs[:, :, 2:4, 1] = v1[:, :, :, 0]
    vecs[:, :, 0:2, 2] = v1[:, :, :, 1]
    vecs[:, :, 2:4, 3] = v1[:, :, :, 1]

    rng = np.random.default_rng(7)
    vecs_rot = vecs.copy()
    for i in range(n_k):
        for j in range(n_k):
            u2 = _random_unitary(2, rng)
            vecs_rot[i, j, :, 0:2] = vecs[i, j, :, 0:2] @ u2

    omega_0, chern_0 = compute_berry_curvature_2d(vecs, occupied_indices=[0, 1])
    omega_r, chern_r = compute_berry_curvature_2d(vecs_rot, occupied_indices=[0, 1])
    np.testing.assert_allclose(chern_0, -2.0, atol=1e-12)
    np.testing.assert_allclose(chern_r, -2.0, atol=1e-12)
    np.testing.assert_allclose(omega_r, omega_0, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. Non-Abelian Wilson loop WCC gauge invariance & QWZ spectral flow
# ---------------------------------------------------------------------------

@pytest.mark.loop1
def test_wilson_loop_gauge_invariance_and_unitarity() -> None:
    rng = np.random.default_rng(2026)
    n_k, n_dim, n_occ = 18, 6, 2
    # Construct a smooth closed loop of non-centrosymmetric 6x6 Hermitian Hamiltonians
    ks = np.linspace(0.0, 2.0 * math.pi, n_k, endpoint=False)
    h0 = rng.normal(size=(n_dim, n_dim)) + 1j * rng.normal(size=(n_dim, n_dim))
    h0 = 0.5 * (h0 + h0.conj().T)
    h1 = rng.normal(size=(n_dim, n_dim)) + 1j * rng.normal(size=(n_dim, n_dim))
    h1 = 0.5 * (h1 + h1.conj().T)
    h2 = rng.normal(size=(n_dim, n_dim)) + 1j * rng.normal(size=(n_dim, n_dim))
    h2 = 0.5 * (h2 + h2.conj().T)

    # Shift lower 2 diagonal entries down to guarantee a clean spectral gap around the loop
    gap_shift = np.diag([-6.0, -5.5, 2.0, 3.0, 4.0, 5.0])
    loop_vecs = np.zeros((n_k, n_dim, n_dim), dtype=np.complex128)
    for j, k in enumerate(ks):
        hk = gap_shift + 0.4 * h0 + 0.3 * math.cos(k) * h1 + 0.3 * math.sin(k) * h2
        _, v = np.linalg.eigh(hk)
        loop_vecs[j] = v

    theta_ref, w_ref = compute_wilson_loop(loop_vecs, occupied_indices=[0, 1], return_matrix=True)
    # Check unitarity of W and WCC range (-pi, pi]
    np.testing.assert_allclose(w_ref.conj().T @ w_ref, np.eye(n_occ), atol=1e-14)
    assert np.all(theta_ref > -math.pi) and np.all(theta_ref <= math.pi)

    # Apply independent random U(2) gauge rotation at EVERY k-point along the loop
    loop_rot = loop_vecs.copy()
    for j in range(n_k):
        loop_rot[j, :, :n_occ] = loop_vecs[j, :, :n_occ] @ _random_unitary(n_occ, rng)

    theta_rot = compute_wilson_loop(loop_rot, occupied_indices=[0, 1])
    np.testing.assert_allclose(theta_rot, theta_ref, atol=1e-13)


@pytest.mark.loop1
@pytest.mark.parametrize("m,expected_winding", [(-1.0, -1), (+1.0, +1), (+3.0, 0)])
def test_wilson_loop_qwz_spectral_flow_winding(m: float, expected_winding: int) -> None:
    vecs = _qwz_eigenvectors_2d(m, n_k=24)
    wcc_curves, winding = compute_wilson_loop_spectrum(vecs, occupied_indices=[0], loop_axis=0)
    assert wcc_curves.shape == (24, 1)
    assert np.all(wcc_curves > -math.pi) and np.all(wcc_curves <= math.pi)
    np.testing.assert_allclose(winding, float(expected_winding), atol=1e-12)


# ---------------------------------------------------------------------------
# 5. 8-band Kane inversion operator, Fu-Kane Z2, Kramers, and high-k gate
# ---------------------------------------------------------------------------

@pytest.mark.loop1
@pytest.mark.parametrize("layout", ["pw_major", "band_major"])
def test_kane8_inversion_operator_and_parity_eigenvalues(layout: str) -> None:
    n_vecs = _cubic_n_vecs(M=1)  # 27 inversion-symmetric PWs
    n_pw = len(n_vecs)
    i_mat = build_inversion_operator_kane8(n_vecs, layout=layout)

    # Exact involution I^2 = I and Hermiticity I^H = I
    np.testing.assert_allclose(i_mat, i_mat.conj().T, atol=1e-15)
    np.testing.assert_allclose(i_mat @ i_mat, np.eye(8 * n_pw), atol=1e-15)

    # Action matches dense matrix multiplication
    rng = np.random.default_rng(99)
    probe = rng.normal(size=(8 * n_pw, 5)) + 1j * rng.normal(size=(8 * n_pw, 5))
    np.testing.assert_allclose(
        apply_inversion_operator_kane8(probe, n_vecs, layout=layout),
        i_mat @ probe,
        atol=1e-15,
    )

    # Build exact trivial vs band-inverted Kramers doublets at Gamma (G=0 plane wave):
    #   Gamma6 (indices 0,1): even parity +1
    #   Gamma8 HH (indices 2,5): odd parity -1
    #   Gamma8 LH (indices 3,4): odd parity -1
    g0 = int(np.flatnonzero(np.all(n_vecs == 0, axis=1))[0])
    evecs = np.zeros((8 * n_pw, 6), dtype=np.complex128)
    orb_map = [0, 1, 2, 5, 3, 4]  # pairs: (g6+,g6-), (hh+,hh-), (lh+,lh-)
    for col, orb in enumerate(orb_map):
        idx = g0 * 8 + orb if layout == "pw_major" else orb * n_pw + g0
        evecs[idx, col] = 1.0

    # Trivial ordering: 2 occupied Kramers pairs are both p-like (HH & LH -> parities -1, -1 -> delta = +1)
    res_triv = compute_inversion_parity_kane8(evecs, n_vecs, [2, 3, 4, 5], layout=layout)
    assert res_triv["inversion_error"] < 1e-14
    assert res_triv["delta"] == +1
    np.testing.assert_array_equal(res_triv["pair_parities"], [-1, -1])

    # Inverted ordering: Gamma6 (+1) drops below Fermi level, replacing LH (-1) -> (+1, -1) -> delta = -1
    # Even under arbitrary random U(4) unitary mixing inside the 4D occupied subspace!
    u4 = _random_unitary(4, rng)
    inv_evecs = evecs.copy()
    inv_evecs[:, :4] = evecs[:, :4] @ u4
    res_inv = compute_inversion_parity_kane8(inv_evecs, n_vecs, [0, 1, 2, 3], layout=layout)
    assert res_inv["inversion_error"] < 1e-14
    assert res_inv["delta"] == -1
    assert res_inv["n_plus_pairs"] == 1 and res_inv["n_minus_pairs"] == 1


@pytest.mark.loop1
def test_fu_kane_z2_strong_and_weak_invariants() -> None:
    all_plus = {(n1, n2, n3): +1 for n1 in (0, 1) for n2 in (0, 1) for n3 in (0, 1)}
    assert fu_kane_z2_from_trims(all_plus) == (0, 0, 0, 0)

    # Single band inversion at Gamma -> strong 3D TI (1; 0, 0, 0)
    strong_gamma = dict(all_plus)
    strong_gamma[(0, 0, 0)] = -1
    assert fu_kane_z2_from_trims(strong_gamma) == (1, 0, 0, 0)

    # Cubic shorthand {"G", "X", "M", "R"} with inversion at Gamma
    assert fu_kane_z2_from_trims({"G": -1, "X": +1, "M": +1, "R": +1}) == (1, 0, 0, 0)

    # Inversion at R = (0.5, 0.5, 0.5) -> (1; 1, 1, 1)
    strong_r = {(0.5 * n1, 0.5 * n2, 0.5 * n3): +1 for n1 in (0, 1) for n2 in (0, 1) for n3 in (0, 1)}
    strong_r[(0.5, 0.5, 0.5)] = -1
    assert fu_kane_z2_from_trims(strong_r) == (1, 1, 1, 1)

    # Weak TI stacked along z: inversions at Gamma=(0,0,0) and Z=(0,0,1) -> (0; 0, 0, 1)
    weak_z = dict(all_plus)
    weak_z[(0, 0, 0)] = -1
    weak_z[(0, 0, 1)] = -1
    assert fu_kane_z2_from_trims(weak_z) == (0, 0, 0, 1)

    # (2, 2, 2) ndarray input
    arr = np.ones((2, 2, 2), dtype=int)
    arr[0, 0, 0] = -1
    assert fu_kane_z2_from_trims(arr) == (1, 0, 0, 0)


@pytest.mark.loop1
def test_kramers_splitting_and_high_k_spurious_weight() -> None:
    # Exact Kramers doublets vs deliberately split pair
    e_deg = np.array([-0.1, -0.1, 0.2, 0.2, 0.5, 0.5])
    assert compute_kramers_splitting(e_deg) == 0.0
    e_split = np.array([-0.1, -0.0995, 0.2, 0.2001])
    np.testing.assert_allclose(compute_kramers_splitting(e_split), 5e-4, atol=1e-15)

    # High-k spurious weight on M=4 cubic PW grid (fd_ref_N=8 => cutoff |n_i + k_i| >= 3.0)
    n_vecs = _cubic_n_vecs(M=4)
    n_pw = len(n_vecs)
    vecs = np.zeros((n_pw, 8, 2), dtype=np.complex128)
    g0 = int(np.flatnonzero(np.all(n_vecs == 0, axis=1))[0])
    g_outer = int(np.flatnonzero((n_vecs[:, 0] == 4) & (n_vecs[:, 1] == 0) & (n_vecs[:, 2] == 0))[0])
    vecs[g0, 0, 0] = 1.0       # Clean low-k envelope mode
    vecs[g_outer, 0, 1] = 1.0  # Pure high-k outer-shell / FD-Nyquist mode

    outer_w, fd_w = compute_high_k_spurious_weight(
        vecs.reshape(8 * n_pw, 2),
        n_vecs,
        k_frac=np.array([0.0, 0.0, 0.0]),
        a_nm=14.0,
        fd_ref_N=8,
        layout="pw_major",
    )
    np.testing.assert_allclose(outer_w, [0.0, 1.0], atol=1e-15)
    np.testing.assert_allclose(fd_w, [0.0, 1.0], atol=1e-15)


# ---------------------------------------------------------------------------
# 6. Run bundle save -> load -> SHA-256 audit & tamper detection
# ---------------------------------------------------------------------------

@pytest.mark.loop2
def test_run_bundle_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    spec = SimulationSpec(name="test_bundle_run")
    energies = np.array([[-0.0315, -0.0315, 0.1664, 0.1664]], dtype=np.float64)
    arrays = {"energies_eV": energies, "k_frac": np.array([[0.0, 0.0, 0.0]])}
    result = {
        "gap_gamma_eV": 0.1979,
        "timing": {"total_s": 0.42},
        "max_residual": 1.2e-12,
        "max_kramers_splitting_eV": 3.0e-15,
        "max_spurious_weight": 0.0015,  # 0.15% < 2%
    }

    bdir = save_run_bundle(tmp_path / "run_ok", spec, result, arrays_dict=arrays)
    assert (bdir / "manifest.json").is_file()
    assert (bdir / "arrays.npz").is_file()

    loaded = load_run_bundle(bdir)
    assert isinstance(loaded["spec"], SimulationSpec)
    assert loaded["spec"].name == "test_bundle_run"
    assert loaded["manifest"]["material_provenance"]["core"]["doi"] == "10.1103/PhysRevB.72.035321"
    np.testing.assert_allclose(loaded["arrays"]["energies_eV"], energies)

    audit_ok = audit_run_bundle(bdir)
    assert audit_ok["passed"] is True
    assert audit_ok["integrity_ok"] is True
    assert audit_ok["loop2_gates_ok"] is True
    assert cli_main(["audit", str(bdir)]) == 0

    # Tamper with arrays.npz -> audit MUST detect SHA-256 mismatch
    tampered_arrays = tmp_path / "run_tampered_npz"
    save_run_bundle(tampered_arrays, spec, result, arrays_dict=arrays)
    with (tampered_arrays / "arrays.npz").open("ab") as fh:
        fh.write(b"TAMPER")
    audit_bad_npz = audit_run_bundle(tampered_arrays)
    assert audit_bad_npz["passed"] is False
    assert audit_bad_npz["arrays_sha256_ok"] is False
    assert audit_bad_npz["integrity_ok"] is False
    assert cli_main(["audit", str(tampered_arrays)]) == 1

    # Tamper with manifest.json -> audit MUST detect manifest SHA-256 mismatch
    tampered_manifest = tmp_path / "run_tampered_manifest"
    save_run_bundle(tampered_manifest, spec, result, arrays_dict=arrays)
    mpath = tampered_manifest / "manifest.json"
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    mdata["result"]["gap_gamma_eV"] = 9.999
    mpath.write_text(json.dumps(mdata, indent=2), encoding="utf-8")
    audit_bad_man = audit_run_bundle(tampered_manifest)
    assert audit_bad_man["passed"] is False
    assert audit_bad_man["manifest_sha256_ok"] is False

    # Untampered bundle that violates Loop-2 <2% spurious gate -> fails Loop-2 audit
    bad_gate_dir = tmp_path / "run_spurious_fail"
    bad_res = dict(result, max_spurious_weight=0.05)  # 5% >= 2%
    save_run_bundle(bad_gate_dir, spec, bad_res, arrays_dict=arrays)
    audit_gate_fail = audit_run_bundle(bad_gate_dir)
    assert audit_gate_fail["integrity_ok"] is True
    assert audit_gate_fail["loop2_gates_ok"] is False
    assert audit_gate_fail["passed"] is False


# ---------------------------------------------------------------------------
# 7. CLI presets smoke test
# ---------------------------------------------------------------------------

@pytest.mark.loop1
def test_cli_presets_exit_zero(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["presets"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "hgte_cdte_novik_2005" in captured.out
    assert "hgte_cdte_beugeling_2026" in captured.out
    assert "PASS" in captured.out

    # Also test via actual console entrypoint / module invocation
    proc = subprocess.run(
        [sys.executable, "-m", "kane3d.cli.main", "presets"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "10.1103/PhysRevB.72.035321" in proc.stdout
