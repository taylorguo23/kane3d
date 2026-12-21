"""Verification suite for Track B2:
1. Self-consistent 3D FFT & variable-kappa Poisson-Schrödinger electrostatics (incl. 10,164-QD superlattice)
2. Tamper-evident kane3d.bundle.v2 CQD transport bundle exporter & verifier
3. Hybrid Quantics Tensor Train (QTT) + Sparse Defect potential operator (N = 2^16 = 65,536)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from kane3d.electrostatics import (
    CM3_PER_NM3,
    EPS0_E_PER_V_NM,
    NM3_PER_CM3,
    PoissonSchrodingerResult,
    build_cqd_superlattice_hamiltonian,
    compute_dot_charging_energy_eV,
    debye_screening_length_nm,
    solve_poisson_3d_fft,
    solve_poisson_3d_variable_eps,
    solve_self_consistent_poisson_schrodinger,
)
from kane3d.io import (
    TRANSPORT_BUNDLE_SCHEMA_VERSION,
    VerificationError,
    default_time_reversal_unitary,
    export_cqd_transport_bundle,
    load_cqd_transport_bundle,
    verify_cqd_transport_bundle,
)
from kane3d.multiscale.qtt_hybrid import (
    HybridQTTSparsePotential,
    make_gate_strain_potential,
    make_two_scale_cqd_potential,
    qtt_compress_1d,
    qtt_eval_at,
    qtt_reconstruct_1d,
)


# ---------------------------------------------------------------------------
# 1. Self-Consistent 3D FFT Poisson-Schrödinger Electrostatics Tests
# ---------------------------------------------------------------------------

def test_poisson_3d_fft_exact_sinusoidal_analytical() -> None:
    """3D spectral FFT Poisson matches multi-mode analytical sinusoidal solution to < 1e-13."""
    nx, ny, nz = 24, 20, 18
    hx, hy, hz = 4.8, 5.2, 6.0
    x = np.arange(nx, dtype=np.float64) * hx
    y = np.arange(ny, dtype=np.float64) * hy
    z = np.arange(nz, dtype=np.float64) * hz
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    kx1 = 2.0 * math.pi * 2.0 / (nx * hx)
    ky1 = 2.0 * math.pi * 1.0 / (ny * hy)
    kz1 = 2.0 * math.pi * 3.0 / (nz * hz)
    kx2 = 2.0 * math.pi * 3.0 / (nx * hx)
    kz2 = 2.0 * math.pi * 2.0 / (nz * hz)

    kappa = 14.2
    phi_mean = -0.175
    mode1 = 0.30 * np.cos(kx1 * X + 0.2) * np.sin(ky1 * Y - 0.1) * np.cos(kz1 * Z + 0.4)
    mode2 = -0.18 * np.sin(kx2 * X) * np.cos(kz2 * Z)
    phi_exact = phi_mean + mode1 + mode2

    rho = EPS0_E_PER_V_NM * kappa * (
        (kx1**2 + ky1**2 + kz1**2) * mode1 + (kx2**2 + kz2**2) * mode2
    )
    phi_num = solve_poisson_3d_fft(rho, (hx, hy, hz), kappa=kappa, phi_mean_V=phi_mean, bc="periodic")

    max_err = float(np.max(np.abs(phi_num - phi_exact)))
    assert max_err < 1e-13, f"3D sinusoidal Poisson error {max_err:.3e} >= 1e-13"
    assert abs(float(np.mean(phi_num)) - phi_mean) < 1e-14


def test_poisson_3d_fft_dirichlet_z_gauss_law() -> None:
    """Dirichlet-z FFT/DST solver obeys exact discrete Gauss's law at top & bottom gates."""
    nx, ny, nz = 8, 8, 24
    hx, hy, hz = 5.0, 5.0, 4.0
    kappa = 11.0
    v_bot, v_top = -0.30, 0.45

    rng = np.random.default_rng(7)
    rho = 1.5e-4 * (1.0 + 0.4 * rng.standard_normal((nx, ny, nz)))
    phi = solve_poisson_3d_fft(
        rho,
        (hx, hy, hz),
        kappa=kappa,
        bc="dirichlet_z",
        phi_z_bc_V=(v_bot, v_top),
    )

    # Exact cell-centered discrete Gauss flux jump across z=0 and z=Lz:
    # eps0*kappa * [E_z(Lz) - E_z(0)] = sum_k rho_k * h_z  (averaged over periodic x,y)
    ez_bot = -2.0 * (phi[:, :, 0] - v_bot) / hz
    ez_top = -2.0 * (v_top - phi[:, :, -1]) / hz
    flux_jump = EPS0_E_PER_V_NM * kappa * float(np.mean(ez_top - ez_bot))
    sheet_charge = float(np.mean(np.sum(rho, axis=2) * hz))
    assert abs(flux_jump - sheet_charge) < 1e-13


def test_poisson_3d_variable_eps_spectral_and_fv_parity() -> None:
    """Variable-kappa PCG matches smooth analytical solution (<1e-12) and handles 5x dot/ligand contrast."""
    nx, ny, nz = 20, 18, 16
    hx, hy, hz = 5.0, 5.0, 5.0
    x = np.arange(nx, dtype=np.float64) * hx
    y = np.arange(ny, dtype=np.float64) * hy
    z = np.arange(nz, dtype=np.float64) * hz
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    kx = 2.0 * math.pi / (nx * hx)
    ky = 2.0 * math.pi / (ny * hy)
    kz = 2.0 * math.pi / (nz * hz)

    # Smooth variable-dielectric analytical benchmark:
    # kappa(r) = 10 + 4*cos(kx*x), phi(r) = cos(kx*x)*cos(ky*y) + 0.5*sin(kz*z)
    kap_smooth = 10.0 + 4.0 * np.cos(kx * X)
    dkap_dx = -4.0 * kx * np.sin(kx * X)
    phi_exact = np.cos(kx * X) * np.cos(ky * Y) + 0.5 * np.sin(kz * Z)
    dphi_dx = -kx * np.sin(kx * X) * np.cos(ky * Y)
    neg_lap_phi = (kx**2 + ky**2) * np.cos(kx * X) * np.cos(ky * Y) + (kz**2) * 0.5 * np.sin(kz * Z)
    rho_smooth = EPS0_E_PER_V_NM * (kap_smooth * neg_lap_phi - dkap_dx * dphi_dx)

    phi_var, info = solve_poisson_3d_variable_eps(
        rho_smooth,
        (hx, hy, hz),
        kap_smooth,
        discretization="spectral",
        tol=1e-13,
        return_info=True,
    )
    assert info["converged"] is True
    assert info["iterations"] <= 20
    assert float(np.max(np.abs(phi_var - phi_exact))) < 1e-12

    # Sharp 5x dielectric contrast: high-kappa HgTe core (15.0) in low-kappa ligand barrier (3.0)
    cx, cy, cz = 0.5 * nx * hx, 0.5 * ny * hy, 0.5 * nz * hz
    dist2 = (X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2
    kap_sharp = np.where(dist2 <= (22.0**2), 15.0, 3.0)
    rho_dip = 1.0e-3 * np.sin(kx * X) * np.cos(kz * Z)

    phi_fv, info_fv = solve_poisson_3d_variable_eps(
        rho_dip,
        (hx, hy, hz),
        kap_sharp,
        bc="periodic",
        discretization="fv",
        tol=1e-11,
        return_info=True,
    )
    assert info_fv["converged"] is True
    assert info_fv["rel_residual"] < 1e-11
    assert abs(float(np.mean(phi_fv))) < 1e-14

    # Gated Dirichlet-z variable-kappa solve (uniform-kappa parity check)
    kap_uni = np.full((nx, ny, nz), 12.0)
    phi_dir_fft = solve_poisson_3d_fft(rho_dip, (hx, hy, hz), kappa=12.0, bc="dirichlet_z", phi_z_bc_V=(-0.2, 0.4))
    phi_dir_fv, info_dir = solve_poisson_3d_variable_eps(
        rho_dip,
        (hx, hy, hz),
        kap_uni,
        bc="dirichlet_z",
        phi_z_bc_V=(-0.2, 0.4),
        discretization="fv",
        tol=1e-12,
        return_info=True,
    )
    assert info_dir["converged"] is True
    # Exact 1D z-profile (uniform in x, y) agrees to machine precision between FFT/DST and FV
    rho_1d = np.broadcast_to((1e-3 * np.sin(kz * z))[None, None, :], (nx, ny, nz))
    p_fft_1d = solve_poisson_3d_fft(rho_1d, (hx, hy, hz), kappa=12.0, bc="dirichlet_z", phi_z_bc_V=(-0.2, 0.4))
    p_fv_1d = solve_poisson_3d_variable_eps(
        rho_1d, (hx, hy, hz), kap_uni, bc="dirichlet_z", phi_z_bc_V=(-0.2, 0.4), discretization="fv", tol=1e-13
    )
    assert float(np.max(np.abs(p_fft_1d - p_fv_1d))) < 1e-12
    assert float(np.max(np.abs(phi_dir_fv - phi_dir_fft))) < 1e-3


def test_poisson_schrodinger_exact_vs_chebyshev_probing_parity() -> None:
    """Deterministic Chebyshev probing matches exact diagonalization (<1e-6 V) & global charge neutrality."""
    shape = (4, 4, 4)
    H = build_cqd_superlattice_hamiltonian(
        shape,
        valence_eV=-0.20,
        conduction_eV=0.20,
        t_val_eV=0.020,
        t_cond_eV=-0.030,
        t_inter_eV=0.008,
        disorder_eV=0.015,
        bc="dirichlet_z",
        seed=11,
    )
    res_ex = solve_self_consistent_poisson_schrodinger(
        H,
        shape,
        spacing_nm=5.5,
        kappa=12.0,
        temperature_K=300.0,
        doping_cm3=2.0e17,
        bc="dirichlet_z",
        phi_z_bc_V=(-0.20, 0.30),
        method="exact",
        tol_V=1e-8,
        max_iter=25,
    )
    res_ch = solve_self_consistent_poisson_schrodinger(
        H,
        shape,
        spacing_nm=5.5,
        kappa=12.0,
        temperature_K=300.0,
        doping_cm3=2.0e17,
        bc="dirichlet_z",
        phi_z_bc_V=(-0.20, 0.30),
        method="chebyshev_probing",
        tol_V=1e-8,
        max_iter=25,
    )

    assert res_ex.converged and res_ch.converged
    assert float(np.max(np.abs(res_ex.phi_V - res_ch.phi_V))) < 1e-6
    assert abs(res_ex.ef_eV - res_ch.ef_eV) < 1e-6
    assert abs(res_ex.net_charge_e) < 1e-10
    assert abs(res_ch.net_charge_e) < 1e-10


def test_poisson_schrodinger_screening_length_vs_kappa() -> None:
    """Self-consistent screening length scales rigorously as lambda_scr ~ sqrt(kappa) and obeys Debye physics."""
    shape = (24, 4, 4)
    hx = 5.0
    H = build_cqd_superlattice_hamiltonian(
        shape,
        valence_eV=-0.22,
        conduction_eV=0.22,
        t_val_eV=0.010,
        t_cond_eV=-0.012,
        t_inter_eV=0.004,
        bc="periodic",
    )
    x = np.arange(shape[0], dtype=np.float64) * hx
    k0 = 2.0 * math.pi / (shape[0] * hx)
    n0_cm3 = 1.0e17
    amp_cm3 = 5.0e14
    doping = n0_cm3 + amp_cm3 * np.cos(k0 * x)[:, None, None] * np.ones(shape, dtype=np.float64)

    scaled_ratios = []
    for kap in (4.0, 9.0, 16.0, 25.0):
        res = solve_self_consistent_poisson_schrodinger(
            H,
            shape,
            spacing_nm=hx,
            kappa=kap,
            temperature_K=300.0,
            doping_cm3=doping,
            bc="periodic",
            tol_V=1e-9,
            max_iter=25,
        )
        assert res.converged is True
        assert abs(res.net_charge_e) < 1e-10

        phi_1d = res.phi_V.mean(axis=(1, 2))
        phi_amp = float(2.0 * np.mean(phi_1d * np.cos(k0 * x)))
        phi_bare = (amp_cm3 * NM3_PER_CM3) / (EPS0_E_PER_V_NM * kap * k0 * k0)
        assert 0.0 < phi_amp < phi_bare  # Genuine dielectric + carrier screening
        inv_lam2 = (k0 * k0) * (phi_bare / phi_amp - 1.0)
        lam_num = 1.0 / math.sqrt(inv_lam2)
        lam_debye = debye_screening_length_nm(n0_cm3, 300.0, kap)

        # In weakly degenerate regime, Fermi-Dirac screening length sits closely above Boltzmann Debye length
        assert 0.95 * lam_debye <= lam_num <= 1.25 * lam_debye
        scaled_ratios.append(lam_num / math.sqrt(kap))

    # Exact sqrt(kappa) scaling across a 6.25x dielectric range
    rel_spread = (max(scaled_ratios) - min(scaled_ratios)) / float(np.mean(scaled_ratios))
    assert rel_spread < 1e-4, f"lambda_scr / sqrt(kappa) spread {rel_spread:.3e} >= 1e-4"


def test_poisson_schrodinger_variable_kappa_and_charging_energy() -> None:
    """Variable-kappa(r) + onsite dot charging energy U_c converges cleanly and suppresses charge piling."""
    shape = (6, 6, 6)
    H = build_cqd_superlattice_hamiltonian(
        shape,
        valence_eV=-0.18,
        conduction_eV=0.18,
        t_val_eV=0.015,
        t_cond_eV=-0.025,
        t_inter_eV=0.005,
        bc="dirichlet_z",
    )
    # Alternating high-kappa dot core layers and lower-kappa barrier layers
    z_idx = np.arange(shape[2])[None, None, :]
    kappa_3d = np.where((z_idx % 2) == 0, 15.0, 6.0) * np.ones(shape, dtype=np.float64)

    u_c = compute_dot_charging_energy_eV(radius_nm=2.5, kappa_eff=10.5)
    assert 0.05 < float(u_c) < 0.06  # ~54.9 meV for R=2.5 nm, kappa=10.5

    res_no_uc = solve_self_consistent_poisson_schrodinger(
        H,
        shape,
        spacing_nm=5.5,
        kappa=kappa_3d,
        temperature_K=300.0,
        doping_cm3=2.0e17,
        bc="dirichlet_z",
        phi_z_bc_V=(-0.25, 0.35),
        charging_energy_eV=0.0,
        tol_V=1e-6,
        max_iter=25,
    )
    res_with_uc = solve_self_consistent_poisson_schrodinger(
        H,
        shape,
        spacing_nm=5.5,
        kappa=kappa_3d,
        temperature_K=300.0,
        doping_cm3=2.0e17,
        bc="dirichlet_z",
        phi_z_bc_V=(-0.25, 0.35),
        dot_radius_nm=2.5,
        tol_V=1e-6,
        max_iter=25,
    )
    assert res_no_uc.converged and res_with_uc.converged
    assert res_with_uc.diagnostics["variable_kappa"] is True
    assert res_with_uc.diagnostics["has_charging_energy"] is True
    # Onsite Coulomb repulsion U_c physically reduces peak electron accumulation near positive gate
    assert float(np.max(res_with_uc.n_electron_cm3)) < float(np.max(res_no_uc.n_electron_cm3))


def test_poisson_schrodinger_gated_10164_qd_superlattice() -> None:
    """Gated 10,164-QD (22x22x21, 10^8-atom-equivalent) superlattice converges <1e-6 V in <10 s on CPU."""
    shape = (22, 22, 21)
    assert shape[0] * shape[1] * shape[2] == 10_164

    H = build_cqd_superlattice_hamiltonian(
        shape,
        valence_eV=-0.20,
        conduction_eV=0.20,
        t_val_eV=0.020,
        t_cond_eV=-0.030,
        t_inter_eV=0.008,
        disorder_eV=0.010,
        bc="dirichlet_z",
        seed=42,
    )
    doping_cm3 = 2.0e17
    res = solve_self_consistent_poisson_schrodinger(
        H,
        shape,
        spacing_nm=5.5,
        kappa=12.0,
        temperature_K=300.0,
        doping_cm3=doping_cm3,
        bc="dirichlet_z",
        phi_z_bc_V=(-0.25, 0.35),
        dot_radius_nm=2.5,
        tol_V=1e-6,
        max_iter=20,
    )

    assert isinstance(res, PoissonSchrodingerResult)
    assert res.phi_V.shape == shape
    assert res.n_electron_cm3.shape == shape
    assert res.p_hole_cm3.shape == shape
    assert res.converged is True
    assert res.n_iterations < 20
    assert res.residual_history[-1] < 1e-6
    assert res.elapsed_s < 10.0, f"10,164-QD SCF took {res.elapsed_s:.2f} s >= 10.0 s"
    assert abs(res.net_charge_e) < 1e-8

    # Independent Poisson self-consistency check on returned densities
    rho_check = (res.p_hole_cm3 - res.n_electron_cm3 + doping_cm3) * NM3_PER_CM3
    phi_recheck = solve_poisson_3d_fft(
        rho_check,
        spacing_nm=5.5,
        kappa=12.0,
        bc="dirichlet_z",
        phi_z_bc_V=(-0.25, 0.35),
    )
    assert float(np.max(np.abs(phi_recheck - res.phi_V))) < 1e-6

    # Physical polarity check: electrons accumulate near positive top gate, holes near negative bottom gate
    assert float(res.n_electron_cm3[:, :, -1].mean()) > float(res.n_electron_cm3[:, :, 0].mean())
    assert float(res.p_hole_cm3[:, :, 0].mean()) > float(res.p_hole_cm3[:, :, -1].mean())


# ---------------------------------------------------------------------------
# 2. Standardized Tamper-Evident Transport Bundle v2 Tests
# ---------------------------------------------------------------------------

def _make_spinful_kramers_block(rng: np.random.Generator, n_orb: int = 4, scale: float = 0.2) -> np.ndarray:
    """Construct a random Hermitian, strictly spinful Kramers-symmetric (Theta H Theta^-1 = H) block."""
    U_tr = default_time_reversal_unitary(n_orb)
    A = scale * (rng.standard_normal((n_orb, n_orb)) + 1j * rng.standard_normal((n_orb, n_orb)))
    H = 0.5 * (A + A.conj().T)
    H = 0.5 * (H + U_tr @ H.conj() @ U_tr.conj().T)
    return 0.5 * (H + H.conj().T)


def _make_spinful_trs_odd_velocity(rng: np.random.Generator, n_orb: int = 4, scale: float = 0.5) -> np.ndarray:
    """Construct a Hermitian, TRS-odd (Theta v Theta^-1 = -v) velocity matrix."""
    U_tr = default_time_reversal_unitary(n_orb)
    A = scale * (rng.standard_normal((n_orb, n_orb)) + 1j * rng.standard_normal((n_orb, n_orb)))
    V = 0.5 * (A + A.conj().T)
    V = 0.5 * (V - U_tr @ V.conj() @ U_tr.conj().T)
    return 0.5 * (V + V.conj().T)


def _build_synthetic_transport_payload(seed: int = 101) -> dict:
    rng = np.random.default_rng(seed)
    grid_shape = (2, 2, 2)
    n_dots = 8
    n_orb = 4
    U_tr = default_time_reversal_unitary(n_orb)

    H_onsite = np.stack([_make_spinful_kramers_block(rng, n_orb=n_orb, scale=0.3) for _ in range(n_dots)], axis=0)

    # Directed reciprocal neighbor pairs (p -> q) and (q -> p) along x, y, z
    src_list, dst_list, shift_list, T_list = [], [], [], []
    idx_3d = np.arange(n_dots, dtype=np.int64).reshape(grid_shape)
    for axis in range(3):
        for p_idx in range(n_dots):
            ix, iy, iz = np.unravel_index(p_idx, grid_shape)
            nxt = [ix, iy, iz]
            shift = [0, 0, 0]
            nxt[axis] += 1
            if nxt[axis] == grid_shape[axis]:
                nxt[axis] = 0
                shift[axis] = 1
            q_idx = int(idx_3d[tuple(nxt)])

            # Arbitrary complex TRS-even coupling block T_pq, plus exact adjoint T_qp = T_pq^H
            raw = 0.03 * (rng.standard_normal((n_orb, n_orb)) + 1j * rng.standard_normal((n_orb, n_orb)))
            T_pq = 0.5 * (raw + U_tr @ raw.conj() @ U_tr.conj().T)
            T_qp = T_pq.conj().T

            src_list.extend([p_idx, q_idx])
            dst_list.extend([q_idx, p_idx])
            shift_list.extend([shift, [-shift[0], -shift[1], -shift[2]]])
            T_list.extend([T_pq, T_qp])

    v_eff = np.stack(
        [
            np.stack([_make_spinful_trs_odd_velocity(rng, n_orb=n_orb) for _ in range(n_dots)], axis=0)
            for _ in range(3)
        ],
        axis=0,
    )
    U_charging = np.full(n_dots, float(compute_dot_charging_energy_eV(2.5, 11.0)), dtype=np.float64)
    phi_3d = rng.normal(0.0, 0.05, size=grid_shape)

    return {
        "H_onsite": H_onsite,
        "edge_src": np.asarray(src_list, dtype=np.int64),
        "edge_dst": np.asarray(dst_list, dtype=np.int64),
        "edge_shift": np.asarray(shift_list, dtype=np.int64),
        "T_coupling": np.stack(T_list, axis=0),
        "v_eff": v_eff,
        "U_charging_eV": U_charging,
        "phi_electrostatic_V": phi_3d,
        "grid_shape": grid_shape,
    }


def test_transport_bundle_v2_export_verify_and_load(tmp_path: Path) -> None:
    """Export, SHA-256 + Hermiticity + Kramers verification, and round-trip loading of kane3d.bundle.v2."""
    payload = _build_synthetic_transport_payload(seed=101)
    out_dir = tmp_path / "cqd_transport_v2"

    bundle_path = export_cqd_transport_bundle(
        out_dir,
        H_onsite=payload["H_onsite"],
        edge_src=payload["edge_src"],
        edge_dst=payload["edge_dst"],
        edge_shift=payload["edge_shift"],
        T_coupling=payload["T_coupling"],
        v_eff=payload["v_eff"],
        U_charging_eV=payload["U_charging_eV"],
        phi_electrostatic_V=payload["phi_electrostatic_V"],
        grid_shape=payload["grid_shape"],
        spinful=True,
        parameter_card_doi="10.1103/PhysRevB.72.195325",
        material_system="HgTe/CdTe 3D CQD superlattice",
        downfolding_mae_eV=1.8e-4,
        bulk_kramers_error_eV=2.1e-15,
        electrostatics_provenance={"converged": True, "max_residual_V": 4.2e-7, "temperature_K": 300.0},
    )

    assert (bundle_path / "transport_arrays.npz").is_file()
    assert (bundle_path / "metadata.json").is_file()
    assert (bundle_path / "manifest_sha256.json").is_file()

    report = verify_cqd_transport_bundle(bundle_path, raise_on_error=True)
    assert report.passed is True
    assert report.schema_version == TRANSPORT_BUNDLE_SCHEMA_VERSION == "kane3d.bundle.v2"
    assert report.sha256_ok is True
    assert report.hermiticity_ok is True
    assert report.kramers_ok is True
    assert report.max_hermiticity_error < 1e-12
    assert report.max_coupling_adjoint_error < 1e-12
    assert report.max_velocity_hermiticity_error < 1e-12
    assert report.max_kramers_error < 1e-11
    assert report.max_trs_operator_error < 1e-11

    loaded = load_cqd_transport_bundle(bundle_path, verify=True)
    assert loaded["schema_version"] == "kane3d.bundle.v2"
    assert loaded["metadata"]["provenance"]["parameter_card_doi"] == "10.1103/PhysRevB.72.195325"
    assert loaded["metadata"]["provenance"]["downfolding_mae_eV"] == pytest.approx(1.8e-4)
    np.testing.assert_allclose(loaded["arrays"]["H_onsite"], payload["H_onsite"], atol=0.0)
    np.testing.assert_allclose(loaded["arrays"]["T_coupling"], payload["T_coupling"], atol=0.0)
    np.testing.assert_allclose(loaded["arrays"]["v_eff"], payload["v_eff"], atol=0.0)
    np.testing.assert_allclose(loaded["arrays"]["phi_electrostatic_V"], payload["phi_electrostatic_V"], atol=0.0)


@pytest.mark.parametrize("target_file", ["transport_arrays.npz", "metadata.json", "manifest_sha256.json"])
def test_transport_bundle_v2_single_byte_tamper_detection(tmp_path: Path, target_file: str) -> None:
    """Mutating a single byte in ANY bundle file MUST immediately fail verification."""
    payload = _build_synthetic_transport_payload(seed=202)
    out_dir = tmp_path / f"tamper_{target_file.replace('.', '_')}"
    export_cqd_transport_bundle(
        out_dir,
        H_onsite=payload["H_onsite"],
        edge_src=payload["edge_src"],
        edge_dst=payload["edge_dst"],
        edge_shift=payload["edge_shift"],
        T_coupling=payload["T_coupling"],
        v_eff=payload["v_eff"],
        U_charging_eV=payload["U_charging_eV"],
        phi_electrostatic_V=payload["phi_electrostatic_V"],
        spinful=True,
        parameter_card_doi="10.1103/PhysRevB.72.195325",
    )
    assert verify_cqd_transport_bundle(out_dir).passed is True

    # Flip 1 byte near the middle of the target file
    fpath = out_dir / target_file
    raw = bytearray(fpath.read_bytes())
    mid = len(raw) // 2
    raw[mid] ^= 0x01
    fpath.write_bytes(bytes(raw))

    res = verify_cqd_transport_bundle(out_dir, raise_on_error=False)
    assert res.passed is False
    assert res.sha256_ok is False
    assert len(res.failures) >= 1

    with pytest.raises(VerificationError):
        verify_cqd_transport_bundle(out_dir, raise_on_error=True)


def test_transport_bundle_v2_rejects_broken_hermiticity_and_kramers(tmp_path: Path) -> None:
    """Verifier catches broken Hermiticity (>1e-12) and broken Kramers symmetry (>1e-11) even with valid SHA-256."""
    # Case A: Non-Hermitian onsite perturbation (1e-9)
    p_nonherm = _build_synthetic_transport_payload(seed=303)
    p_nonherm["H_onsite"][0, 0, 1] += 1.0e-9
    d_nonherm = tmp_path / "nonherm"
    export_cqd_transport_bundle(
        d_nonherm,
        H_onsite=p_nonherm["H_onsite"],
        edge_src=p_nonherm["edge_src"],
        edge_dst=p_nonherm["edge_dst"],
        edge_shift=p_nonherm["edge_shift"],
        T_coupling=p_nonherm["T_coupling"],
        U_charging_eV=p_nonherm["U_charging_eV"],
        phi_electrostatic_V=p_nonherm["phi_electrostatic_V"],
        spinful=True,
    )
    r_nonherm = verify_cqd_transport_bundle(d_nonherm)
    assert r_nonherm.sha256_ok is True
    assert r_nonherm.hermiticity_ok is False
    assert r_nonherm.passed is False
    with pytest.raises(VerificationError):
        verify_cqd_transport_bundle(d_nonherm, raise_on_error=True)

    # Case B: Hermitian Zeeman perturbation (1e-8 * sigma_z) breaking Kramers symmetry
    p_zeeman = _build_synthetic_transport_payload(seed=404)
    zeeman = np.kron(np.eye(2), np.diag([1.0e-8, -1.0e-8]))
    p_zeeman["H_onsite"][0] = p_zeeman["H_onsite"][0] + zeeman
    d_zeeman = tmp_path / "zeeman"
    export_cqd_transport_bundle(
        d_zeeman,
        H_onsite=p_zeeman["H_onsite"],
        edge_src=p_zeeman["edge_src"],
        edge_dst=p_zeeman["edge_dst"],
        edge_shift=p_zeeman["edge_shift"],
        T_coupling=p_zeeman["T_coupling"],
        U_charging_eV=p_zeeman["U_charging_eV"],
        phi_electrostatic_V=p_zeeman["phi_electrostatic_V"],
        spinful=True,
    )
    r_zeeman = verify_cqd_transport_bundle(d_zeeman)
    assert r_zeeman.sha256_ok is True
    assert r_zeeman.hermiticity_ok is True
    assert r_zeeman.kramers_ok is False
    assert r_zeeman.passed is False
    with pytest.raises(VerificationError):
        verify_cqd_transport_bundle(d_zeeman, raise_on_error=True)

    # Case C: Broken reciprocal coupling adjoint (T_qp != T_pq^H)
    p_adj = _build_synthetic_transport_payload(seed=505)
    p_adj["T_coupling"][1, 0, 0] += 1.0e-9
    d_adj = tmp_path / "broken_adj"
    export_cqd_transport_bundle(
        d_adj,
        H_onsite=p_adj["H_onsite"],
        edge_src=p_adj["edge_src"],
        edge_dst=p_adj["edge_dst"],
        edge_shift=p_adj["edge_shift"],
        T_coupling=p_adj["T_coupling"],
        U_charging_eV=p_adj["U_charging_eV"],
        phi_electrostatic_V=p_adj["phi_electrostatic_V"],
        spinful=True,
    )
    r_adj = verify_cqd_transport_bundle(d_adj)
    assert r_adj.sha256_ok is True
    assert r_adj.hermiticity_ok is False
    assert r_adj.passed is False


# ---------------------------------------------------------------------------
# 3. Hybrid Quantics Tensor Train (QTT) + Sparse Defect Operator Tests
# ---------------------------------------------------------------------------

def test_qtt_four_regimes_on_n_65536() -> None:
    """Explicitly verify all 4 QTT & Hybrid QTT+Sparse regimes on N = 2^16 = 65,536."""
    N = 1 << 16  # 65,536
    rng = np.random.default_rng(2026)

    # Regime 1: Clean two-scale CQD superlattice potential
    v_cqd = make_two_scale_cqd_potential(N, dot_period=64, super_period=2048)
    qtt_1 = qtt_compress_1d(v_cqd, tol=1e-10, max_rank=64)
    assert qtt_1.max_bond_dim <= 12
    assert qtt_1.compression_ratio > 50.0
    assert qtt_1.rel_error < 1e-8
    np.testing.assert_allclose(qtt_reconstruct_1d(qtt_1.cores), v_cqd, rtol=1e-8, atol=1e-9)

    # Regime 2: Smooth electrostatic gate + continuum strain gradient
    v_gate_strain = make_gate_strain_potential(N, gate_bias_eV=0.35, strain_amp_eV=0.12)
    qtt_2 = qtt_compress_1d(v_gate_strain, tol=1e-10, max_rank=64)
    assert qtt_2.max_bond_dim <= 14
    assert qtt_2.compression_ratio > 40.0
    assert qtt_2.rel_error < 1e-8
    np.testing.assert_allclose(qtt_reconstruct_1d(qtt_2.cores), v_gate_strain, rtol=1e-8, atol=1e-9)

    # Regime 3: Uncorrelated white noise -> bond dimension blows up to max_rank (>= 64)
    v_noise = rng.normal(0.0, 1.0, size=N)
    qtt_3 = qtt_compress_1d(v_noise, tol=1e-10, max_rank=64)
    assert qtt_3.max_bond_dim >= 64
    assert qtt_3.rel_error > 0.5  # Incompressible white noise

    # Regime 4: Hybrid QTT background + 1% sparse neck defects
    v_bg = v_cqd + v_gate_strain
    n_defects = int(0.01 * N)  # 655 defects (~1%)
    defect_idx = np.sort(rng.choice(N, size=n_defects, replace=False))
    defect_vals = rng.normal(0.35, 0.12, size=n_defects)
    v_total = v_bg.copy()
    v_total[defect_idx] += defect_vals

    # Confirm naive pure QTT suffers bond-dimension explosion on the 1% defects
    qtt_4_naive = qtt_compress_1d(v_total, tol=1e-10, max_rank=64)
    assert qtt_4_naive.max_bond_dim >= 64
    assert qtt_4_naive.compression_ratio < 5.0

    # 4a. Hybrid construction from explicit components
    hybrid_comp = HybridQTTSparsePotential.from_components(
        v_bg, defect_idx, defect_vals, tol=1e-10, max_rank=64
    )
    assert hybrid_comp.max_bond_dim <= 14
    assert hybrid_comp.compression_ratio > 20.0
    assert hybrid_comp.rel_error < 1e-8
    np.testing.assert_allclose(hybrid_comp.reconstruct(), v_total, rtol=1e-8, atol=1e-9)

    # 4b. Blind auto-decomposition from raw v_total without providing defect locations
    hybrid_auto = HybridQTTSparsePotential.from_total_potential(v_total, tol=1e-10, max_rank=64)
    assert hybrid_auto.max_bond_dim <= 14
    assert hybrid_auto.compression_ratio > 20.0
    assert hybrid_auto.rel_error < 1e-8
    np.testing.assert_allclose(hybrid_auto.reconstruct(), v_total, rtol=1e-8, atol=1e-9)


def test_qtt_operator_apply_eval_and_linear_operator() -> None:
    """Verify V|psi> application (1D & 2D complex spinors), O(L r^2) eval_at, and LinearOperator."""
    N = 1 << 12  # 4,096
    rng = np.random.default_rng(77)
    v_bg = make_two_scale_cqd_potential(N, dot_period=32, super_period=512) + make_gate_strain_potential(N)
    def_idx = rng.choice(N, size=40, replace=False)
    def_vals = rng.normal(0.4, 0.1, size=40)
    v_exact = v_bg.copy()
    v_exact[def_idx] += def_vals

    op = HybridQTTSparsePotential.from_components(v_bg, def_idx, def_vals, tol=1e-11, max_rank=64)

    # 1D complex wavefunction
    psi_1d = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    np.testing.assert_allclose(op.apply(psi_1d), v_exact * psi_1d, rtol=1e-9, atol=1e-10)

    # 2D multi-column spinor block
    psi_2d = rng.standard_normal((N, 4)) + 1j * rng.standard_normal((N, 4))
    np.testing.assert_allclose(op.apply(psi_2d), v_exact[:, None] * psi_2d, rtol=1e-9, atol=1e-10)

    # SciPy LinearOperator compatibility
    linop = op.as_linear_operator(dtype=np.complex128)
    np.testing.assert_allclose(linop @ psi_1d, v_exact * psi_1d, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(linop @ psi_2d, v_exact[:, None] * psi_2d, rtol=1e-9, atol=1e-10)

    # Direct O(L r^2) point queries at clean + defect indices without full reconstruction
    probe_idx = np.concatenate([def_idx[:10], np.array([0, 17, 1024, N - 1], dtype=np.int64)])
    np.testing.assert_allclose(op.eval_at(probe_idx), v_exact[probe_idx], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(qtt_eval_at(op.qtt_background, probe_idx), v_bg[probe_idx], rtol=1e-9, atol=1e-10)
