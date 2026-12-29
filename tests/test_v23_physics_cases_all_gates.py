"""Automated Loop 1-3 regression tests encoding all 26 physics invariants."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import scipy.linalg as la

from kane3d.gpu_tb import kubo_hutchpp as kh
from kane3d.physics_cases._compat import evaluate_c1_toroidal_bond_sdf_nm, resolve_rod_free_outer_diameter_nm
from kane3d.physics_cases.case1_hgte_fet_coherence import (
    CSRVelocityStencilAdapter,
    build_10mode_hgte_qdsl_operators,
    build_nyquist_safe_energy_grid,
    convolve_pchip_full_spectrum,
    find_unwrapped_spanning_backbone_dots,
    joint_10mode_rotation,
    run_case1_hgte_fet_suite,
)
from kane3d.physics_cases.case2_pbs_thermal_crossover import (
    RocksaltThermalSpec,
    build_irreducible_k_star,
    evaluate_pbs_thermal_card,
    run_case2_pbs_thermal_suite,
)
from kane3d.physics_cases.case3_perovskite_collective_optics import (
    analyze_collective_eigenmodes,
    build_collective_perovskite_hamiltonian,
    extract_j1_bright_triplet_from_spinor_velocities,
    run_case3_perovskite_collective_suite,
    simulate_4level_triplet_superfluorescence_ifrk4,
)
from kane3d.physics_cases.checkpoint_io import AtomicSweepCheckpoint, deterministic_point_rng


def test_c1_chebyshev_adapter_no_double_swap() -> None:
    """Regression test for Finding C1: single-copy chebyshev_step_cpu matches exact dense Kubo-Bastin."""
    grid = (3, 2, 2)  # nx=3 >= 3 avoids L=2 periodic cancellation
    vol_A3 = float(np.prod(grid)) * (52.0 ** 3)
    H, V, _ = build_10mode_hgte_qdsl_operators(grid, pitch_nm=5.2, periodic=(True, True, True))
    adapter = CSRVelocityStencilAdapter(H, V, grid, vol_A3, local_dim=10)

    ref = kh.exact_kubo_bastin_dc_dense(
        H.toarray(), V[0].toarray(), fermi_eV=0.16, temperature_K=0.0, broadening_eV=0.025, cell_volume_A3=vol_A3
    )
    got = kh.compute_kubo_bastin_dc(
        adapter,
        axis="x",
        fermi_eV=0.16,
        temperature_K=0.0,
        broadening_eV=0.025,
        bounds=adapter.estimate_spectral_bounds(),
        cell_volume_A3=vol_A3,
        exact_full_trace=True,
        dtype="c128",
        backend="cpu",
    )
    rel_err = abs(got.sigma_dc_S_m - ref.sigma_dc_S_m) / max(ref.sigma_dc_S_m, 1e-30)
    assert rel_err < 1e-7, f"Adapter Chebyshev parity failed: rel_err={rel_err}"


def test_b2_10mode_rotation_trs_and_nyquist_pchip() -> None:
    """Regression test for Findings B2-1, B2-2, and B2-3."""
    # 1. Joint 10-mode orbital+spin rotation commutes with spin-1/2 TRS T = (I_5 (x) (-i sigma_y)) K
    u_rot = joint_10mode_rotation(np.array([0.31, -0.44, 0.27]))
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    u_trs = np.kron(np.eye(5), -1j * sy)
    trs_comm_err = float(np.max(np.abs(u_trs @ u_rot.conj() - u_rot @ u_trs)))
    assert trs_comm_err < 1e-14

    # 2. Nyquist-safe grid & full-domain PCHIP preserves mid-gap thermally activated conductivity (zero 1e-35 collapse)
    eta = 0.008
    ek = build_nyquist_safe_energy_grid(-0.40, 0.40, eta, pad_eV=0.20)
    assert float(ek[1] - ek[0]) <= 0.5 * (eta / np.sqrt(2.0)) + 1e-9
    sig_k = 100.0 * (np.exp(-0.5 * ((ek - 0.20) / eta) ** 2) + np.exp(-0.5 * ((ek + 0.20) / eta) ** 2))
    midgap_120K = float(convolve_pchip_full_spectrum(ek, sig_k, np.array([0.0]), 120.0)[0])
    assert midgap_120K > 1e-9, f"Mid-gap thermal activation truncated prematurely: {midgap_120K}"

    # 3. Disconnected dimers with zero spanning cluster yield empty backbone
    edges_dimers = [(0, 1, 0, 0), (2, 3, 0, 0)]  # gap between x=1 and x=2 in (4,1,1)
    bb = find_unwrapped_spanning_backbone_dots((4, 1, 1), edges_dimers, transport_axis=0)
    assert bb.size == 0


def test_b1_pbs_jacobian_and_irred_k_stars() -> None:
    """Regression test for Findings B1-1, B1-3, and F-A1."""
    spec = RocksaltThermalSpec()
    st_te = evaluate_pbs_thermal_card(300.0, spec, include_fan_dw=False)
    st_full = evaluate_pbs_thermal_card(300.0, spec, include_fan_dw=True)
    assert st_te["eg_L_te_only_eV"] > 0.29397 + 0.05  # Positive Poddubny Wills-Harrison thermal dilation
    applied = st_full["eg_L_full_eV"] - st_te["eg_L_te_only_eV"]
    assert abs(applied - st_full["fan_dw_target_eV"]) < 1.5e-3  # 100% Jacobian-normalized transfer

    k_oh, w_oh = build_irreducible_k_star(7, "Oh")
    k_d2h, w_d2h = build_irreducible_k_star(7, "D2h")
    assert len(k_oh) == 20 and abs(float(np.sum(w_oh)) - 1.0) < 1e-14
    assert len(k_d2h) == 64 and abs(float(np.sum(w_d2h)) - 1.0) < 1e-14


def test_b3_perovskite_hermitian_greens_and_4level_blockade() -> None:
    """Regression test for Findings B3-2 and B3-3."""
    # Complex chiral/elliptical dipoles still yield strictly Hermitian PSD Gamma_rad via .conj()
    gx, gy, gz = np.meshgrid([0.0, 9.5], [0.0, 9.5], [0.0, 9.5], indexing="ij")
    pos = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])  # N=8 > 3 (above 4-level unpolarized Dicke threshold)
    chiral_triad = 0.72 * np.array(
        [
            [1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0), 0.0],
            [1.0 / np.sqrt(2.0), -1j / np.sqrt(2.0), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.complex128,
    )
    real_triad = 0.72 * np.eye(3, dtype=np.complex128)
    dips = np.broadcast_to(chiral_triad, (8, 3, 3)).copy()
    ops = build_collective_perovskite_hamiltonian(pos, np.full((8, 3), 2.406), dips)
    ops_real = build_collective_perovskite_hamiltonian(pos, np.full((8, 3), 2.406), np.broadcast_to(real_triad, (8, 3, 3)).copy())
    G = ops["hbar_Gamma_rad"]
    assert float(np.max(np.abs(G - G.conj().T))) < 1e-15
    assert float(np.min(la.eigvalsh(G))) >= -1e-14

    eig = analyze_collective_eigenmodes(ops, dips, 2.406)
    assert eig["dipole_sum_rule_rel_err"] < 1e-13

    # Both chiral and Cartesian unpolarized 4-level SF enforce 1.0 exciton/NC, gauge invariance, and burst amplification
    sf_unpol = simulate_4level_triplet_superfluorescence_ifrk4(ops, temperature_K=6.0, polarization="unpolarized", t_max_ps=260.0)
    sf_real = simulate_4level_triplet_superfluorescence_ifrk4(ops_real, temperature_K=6.0, polarization="unpolarized", t_max_ps=260.0)
    assert abs(sf_unpol["initial_excitons_per_active_nc"] - 1.0) < 1e-12
    assert sf_unpol["i_peak_over_i0"] > 1.005
    assert abs(sf_unpol["i_peak_over_i0"] - sf_real["i_peak_over_i0"]) < 1e-4
    assert sf_unpol["photon_conservation_rel_err"] < 1e-3


def test_fa6_atomic_checkpoint_and_coordinate_rng_determinism() -> None:
    """Regression test for Finding F-A6 & C4."""
    _, l_rod = resolve_rod_free_outer_diameter_nm(5.2, 1.4)
    assert l_rod == 0.0
    _, meta_sdf = evaluate_c1_toroidal_bond_sdf_nm(
        np.zeros((5, 3)), np.array([-2.6, 0.0, 0.0]), np.array([2.6, 0.0, 0.0]), 2.75, 0.70
    )
    assert meta_sdf["exposed_rod_length_nm"] == 0.0

    r1 = deterministic_point_rng(123, 1, 7).normal(size=5)
    r2 = deterministic_point_rng(123, 1, 7).normal(size=5)
    assert np.array_equal(r1, r2)

    with tempfile.TemporaryDirectory() as tmp:
        ck = AtomicSweepCheckpoint(Path(tmp) / "test.ckpt.npz", spec_sha256="abc123")
        ck.save({"next_index": 5}, {"phi_km1": np.ones(4), "phi_km2": np.zeros(4)})
        meta, arrs = ck.load()  # type: ignore
        assert meta["next_index"] == 5 and np.allclose(arrs["phi_km1"], 1.0)


def test_end_to_end_smoke_suites_pass_all_gates() -> None:
    """End-to-end L2 smoke execution across Cases 1, 2, and 3."""
    with tempfile.TemporaryDirectory() as tmp:
        r1 = run_case1_hgte_fet_suite("cpu-ci", out_dir=tmp)
        r2 = run_case2_pbs_thermal_suite("cpu-ci", out_dir=tmp)
        r3 = run_case3_perovskite_collective_suite("cpu-ci", out_dir=tmp)
        assert r1["loop_gates"]["all_passed"]
        assert r2["loop_gates"]["all_passed"]
        assert r3["loop_gates"]["all_passed"]
