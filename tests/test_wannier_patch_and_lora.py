"""Verification suite for Track B1: Overlapping Periodic Wannier-Patch Schur Downfolder,
SU(2) x T-Equivariant Quaternion LoRA Dimer Surrogate, KV-Cache Core Reuse, and 10^4-QD Scaling.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg, sparse as sp

from kane3d.multiscale import (
    CachedSchurCoreBank,
    DimerTrainingSample,
    EquivariantLoRADimerSurrogate,
    SpinorCQDConfig,
    WannierPatchSuperlattice,
    apply_time_reversal,
    build_atomistic_necked_chain,
    build_spinor_cqd_chain_or_grid,
    build_synthetic_quaternion_dimer_dataset,
    check_cut_bond_boundary_weight,
    downfold_spinor_dimer,
    downfold_spinor_monomer,
    downfold_spinor_superlattice_local,
    extract_reference_spinor_wannier_patch,
    hermiticity_error,
    kramers_paired_svd,
    kramers_splitting,
    orthonormalize_overlapping_patches,
    pack_quaternion_general,
    pack_quaternion_hermitian,
    pack_quaternion_trs_odd_hermitian,
    project_quaternion,
    project_quaternion_hermitian,
    project_quaternion_trs_odd,
    safe_eigsh_kramers,
    schur_downfold_cluster,
    symplectic_j_matrix,
    trs_error,
    unpack_quaternion_general,
    unpack_quaternion_hermitian,
    unpack_quaternion_trs_odd_hermitian,
    wigner_d_half,
)


# ---------------------------------------------------------------------------
# Unit Tests: Exact Symplectic, Quaternion, and Dual-Path Schur Invariants
# ---------------------------------------------------------------------------

def test_quaternion_and_kramers_svd_exact_invariants() -> None:
    """Verify exact T^2 = -I, Kramers-paired SVD (<1e-14), quaternion bijections, and dense/sparse Schur parity."""
    rng = np.random.default_rng(123)
    m = 8
    r = m // 2

    # 1. T^2 = -I and exact quaternion pack/unpack bijections
    v = rng.standard_normal((12, 3)) + 1j * rng.standard_normal((12, 3))
    assert np.max(np.abs(apply_time_reversal(apply_time_reversal(v)) + v)) < 1e-15

    raw = rng.standard_normal((5, m, m)) + 1j * rng.standard_normal((5, m, m))
    H_qh = project_quaternion_hermitian(raw)
    assert hermiticity_error(H_qh) < 1e-15
    assert trs_error(H_qh, parity=1) < 1e-15
    assert np.max(np.abs(unpack_quaternion_hermitian(pack_quaternion_hermitian(H_qh), r) - H_qh)) < 1e-15

    T_qg = project_quaternion(raw)
    assert trs_error(T_qg, parity=1) < 1e-15
    assert np.max(np.abs(unpack_quaternion_general(pack_quaternion_general(T_qg), r, r) - T_qg)) < 1e-15

    V_odd = project_quaternion_trs_odd(raw)
    assert hermiticity_error(V_odd) < 1e-15
    assert trs_error(V_odd, parity=-1) < 1e-15
    assert np.max(np.abs(unpack_quaternion_trs_odd_hermitian(pack_quaternion_trs_odd_hermitian(V_odd), r) - V_odd)) < 1e-15

    # 2. Kramers-paired SVD exact orthonormality & T Phi = Phi J_m (<1e-14)
    D = 40
    H_rand = project_quaternion_hermitian(rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D)))
    _, evecs = linalg.eigh(H_rand)
    patch = np.arange(0, 24, dtype=np.int64)
    Phi, diag = kramers_paired_svd(evecs[:, :12], patch, n_modes=8, return_diagnostics=True)
    J8 = symplectic_j_matrix(8)
    assert diag["orthonormality_err"] < 1e-14
    assert diag["trs_pairing_err"] < 1e-14
    assert np.max(np.abs(Phi.conj().T @ Phi - np.eye(8))) < 1e-14
    assert np.max(np.abs(apply_time_reversal(Phi) - Phi @ J8)) < 1e-14

    # 3. Dense QR vs Sparse Green's-LU Schur downfolding parity (<1e-13)
    P_full = np.zeros((D, 8), dtype=np.complex128)
    P_full[patch, :] = Phi
    V_op = sp.csr_matrix(project_quaternion_trs_odd(rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D))))
    E0 = 0.05
    res_dense = schur_downfold_cluster(H_rand, P_full, E0, velocity_ops=[V_op], dense_threshold=1000)
    res_sparse = schur_downfold_cluster(sp.csr_matrix(H_rand), P_full, E0, velocity_ops=[V_op], dense_threshold=0)
    assert res_dense.solver_path == "dense_qr"
    assert res_sparse.solver_path in ("sparse_greens_lu", "sparse_bordered_lu")
    assert np.max(np.abs(res_dense.H_eff - res_sparse.H_eff)) < 1e-13
    assert res_dense.V_eff is not None and res_sparse.V_eff is not None
    assert np.max(np.abs(res_dense.V_eff[0] - res_sparse.V_eff[0])) < 1e-13


# ---------------------------------------------------------------------------
# Test 1: Loop-2 Disjoint Cut-Bond Falsification vs Overlapping Wannier-Patch
# ---------------------------------------------------------------------------

def test_1_loop2_cut_bond_falsification_and_14dot_schur_accuracy() -> None:
    """Loop-2 falsification: disjoint cut-bond fails (>5% guard + gap collapse),
    while overlapping periodic Wannier-patch + local cluster Schur achieves <2.5 meV MAE
    and <1e-12 eV Kramers splitting on a disordered 14-dot spinor CQD superlattice.
    """
    cfg = SpinorCQDConfig()
    m = 4
    Phi_ref, ref_sl, psi_ref_active = extract_reference_spinor_wannier_patch(n_modes=m, config=cfg)

    # Verify reference periodic 2-dot Wannier patch satisfies <1e-14 Kramers & orthonormality
    J_m = symplectic_j_matrix(m)
    assert np.max(np.abs(Phi_ref.conj().T @ Phi_ref - np.eye(m))) < 1e-14
    assert np.max(np.abs(apply_time_reversal(Phi_ref) - Phi_ref @ J_m)) < 1e-14

    # Loop-2 Falsification Guard on the periodic 2-dot reference cell:
    # (a) Disjoint core-only patches sever covalent neck bonds => cut_bond_weight > 0.05 => REJECTED!
    disj_res = check_cut_bond_boundary_weight(
        ref_sl.H_full, psi_ref_active, ref_sl.dot_core_dofs, threshold=0.05, raise_on_reject=False
    )
    assert disj_res.rejected is True
    assert disj_res.cut_bond_weight > 0.05
    assert disj_res.n_cut_bonds > 0
    with pytest.raises(ValueError, match="REJECTED"):
        check_cut_bond_boundary_weight(
            ref_sl.H_full, psi_ref_active, ref_sl.dot_core_dofs, threshold=0.05, raise_on_reject=True
        )

    # (b) Overlapping periodic Wannier patches cover all covalent neck bonds => PASSED!
    ov_res = check_cut_bond_boundary_weight(
        ref_sl.H_full, psi_ref_active, ref_sl.dot_overlap_dofs, threshold=0.05, raise_on_reject=True
    )
    assert ov_res.rejected is False
    assert ov_res.cut_bond_weight <= 0.05
    assert ov_res.n_cut_bonds == 0

    # Build disordered 14-dot spinor CQD superlattice (with dR, eps, dip, w_neck, and 3D tilt!)
    rng = np.random.default_rng(42)
    N = 14
    dot_params = np.column_stack(
        [
            rng.uniform(-0.04, 0.04, size=N),    # delta_R
            rng.uniform(-0.02, 0.02, size=N),    # eps (eV)
            rng.uniform(-0.025, 0.025, size=N),  # delta_dip (eV)
        ]
    )
    neck_params = np.column_stack(
        [
            rng.uniform(-0.18, 0.18, size=N),        # w_neck
            rng.uniform(-0.25, 0.25, size=(N, 3)),   # 3D theta_tilt (rad)
        ]
    )
    sl_full = build_spinor_cqd_chain_or_grid(dot_params, neck_params, grid_shape=(N,), periodic=True, config=cfg)

    # Exact global diagonalization of the 14-dot superlattice
    ev_full_all, vec_full_all = linalg.eigh(sl_full.H_full.toarray())
    idx_ex = np.argsort(np.abs(ev_full_all - cfg.midgap_E0_eV))[: N * m]
    idx_ex = idx_ex[np.argsort(ev_full_all[idx_ex])]
    ev_exact = ev_full_all[idx_ex]
    psi_full_active = vec_full_all[:, idx_ex]

    # Verify Loop-2 guard on the full 14-dot superlattice as well
    disj_14 = check_cut_bond_boundary_weight(
        sl_full.H_full, psi_full_active, sl_full.dot_core_dofs, threshold=0.05, raise_on_reject=False
    )
    assert disj_14.rejected is True and disj_14.cut_bond_weight > 0.05
    ov_14 = check_cut_bond_boundary_weight(
        sl_full.H_full, psi_full_active, sl_full.dot_overlap_dofs, threshold=0.05, raise_on_reject=True
    )
    assert ov_14.rejected is False and ov_14.cut_bond_weight == 0.0

    # Disjoint isolated-QD core-only projection: collapses miniband dispersion and distorts gap!
    sl_iso = build_spinor_cqd_chain_or_grid(np.zeros((1, 3)), np.zeros((0, 4)), grid_shape=(1,), periodic=False, config=cfg)
    ev_iso, vec_iso = linalg.eigh(sl_iso.H_full.toarray())
    idx_iso = np.argsort(np.abs(ev_iso - cfg.midgap_E0_eV))[:m]
    phi_iso = kramers_paired_svd(vec_iso[:, idx_iso], np.arange(sl_iso.H_full.shape[0], dtype=np.int64), m)
    B_disj = np.zeros((sl_full.H_full.shape[0], N * m), dtype=np.complex128)
    for q in range(N):
        B_disj[sl_full.dot_core_dofs[q], q * m : (q + 1) * m] = phi_iso
    H_disj = B_disj.conj().T @ (sl_full.H_full @ B_disj)
    ev_disj = linalg.eigvalsh(0.5 * (H_disj + H_disj.conj().T))

    disj_mae_meV = float(np.mean(np.abs(ev_disj - ev_exact))) * 1e3
    exact_gap_meV = float(ev_exact[N * m // 2] - ev_exact[N * m // 2 - 1]) * 1e3
    disj_gap_meV = float(ev_disj[N * m // 2] - ev_disj[N * m // 2 - 1]) * 1e3
    assert disj_mae_meV > 8.0, f"Expected disjoint projection to fail badly, got {disj_mae_meV:.2f} meV."
    assert abs(disj_gap_meV - exact_gap_meV) > 40.0, "Expected disjoint projection to severely distort miniband gap."

    # Overlapping periodic Wannier-patch + O(N_QD) local 2-dot dimer Schur downfolding (ZERO global inverse!)
    sl_dimer_eff = downfold_spinor_superlattice_local(sl_full, Phi_ref, cluster_mode="dimer", include_velocity=True)
    sym_dimer = sl_dimer_eff.validate_symmetries()
    assert sym_dimer["hermiticity_err"] < 1e-14
    assert sym_dimer["trs_err"] < 1e-14
    ev_dimer = sl_dimer_eff.eigenvalues(E0=cfg.midgap_E0_eV)
    dimer_mae_meV = float(np.mean(np.abs(ev_dimer - ev_exact))) * 1e3
    dimer_kramers = kramers_splitting(ev_dimer)

    # Also verify local 3-dot trimer Schur downfolding (includes NNN virtual super-exchange)
    sl_trimer_eff = downfold_spinor_superlattice_local(sl_full, Phi_ref, cluster_mode="trimer", include_velocity=False)
    ev_trimer = sl_trimer_eff.eigenvalues(E0=cfg.midgap_E0_eV)
    trimer_mae_meV = float(np.mean(np.abs(ev_trimer - ev_exact))) * 1e3
    trimer_kramers = kramers_splitting(ev_trimer)

    print(
        f"\n[Test 1] Disjoint cut_bond_weight={disj_14.cut_bond_weight:.3f}, MAE={disj_mae_meV:.2f} meV, "
        f"gap_err={abs(disj_gap_meV - exact_gap_meV):.1f} meV | "
        f"Overlapping Dimer Schur MAE={dimer_mae_meV:.3f} meV (Kramers={dimer_kramers:.2e} eV) | "
        f"Overlapping Trimer Schur MAE={trimer_mae_meV:.3f} meV (Kramers={trimer_kramers:.2e} eV)"
    )
    assert dimer_mae_meV < 2.5
    assert dimer_kramers < 1e-12
    assert trimer_mae_meV < 0.5
    assert trimer_kramers < 1e-12


# ---------------------------------------------------------------------------
# Test 2: Real 3D Atomistic sp3s*+SOC HgTe/CdTe Necked Dimer Downfolding
# ---------------------------------------------------------------------------

def test_2_real_3d_atomistic_sp3s_star_soc_downfolding() -> None:
    """Downfold a real 3D AtomisticSKModel necked HgTe/CdTe dimer (sp3s*+SOC, 10 spin-orbitals/atom)
    via kramers_paired_svd + schur_downfold_cluster; verify Hermiticity (<1e-14), Kramers (<1e-12 eV),
    band-edge accuracy (<5 meV), and optical dipole parity.
    """
    chain = build_atomistic_necked_chain(
        n_dots=2,
        n_x_per_dot=4,
        n_xy=2,
        dot_radius_frac=0.34,
        neck_radius_frac=0.16,
        patch_half_width_dots=0.68,
    )
    assert chain.model.local_dim == 10  # sp3s* + atomic SOC
    assert chain.model.dimension == 2560

    # Verify exact Hermiticity and TRS on microscopic AtomisticSKModel H and Peierls velocities
    assert hermiticity_error(chain.H_gamma) < 1e-14
    assert trs_error(chain.H_gamma, parity=1) < 1e-14
    for v_op in chain.velocity_ops:
        assert hermiticity_error(v_op) < 1e-14
        assert trs_error(v_op, parity=-1) < 1e-14

    E0 = -0.095
    evals_ref, evecs_ref = safe_eigsh_kramers(chain.H_gamma, k=16, sigma=E0)
    # Complete 2-dot VBM + CBM minibands (8 states = 2 valence doublets + 2 conduction doublets, m=4/dot)
    m = 4
    psi_active = evecs_ref[:, 8:16]

    # Loop-2 check: core-only disjoint patches cut covalent neck bonds -> REJECTED;
    # overlapping 3D patches cover all neck bonds -> PASSED!
    disj_at = check_cut_bond_boundary_weight(
        chain.H_gamma, psi_active, chain.dot_core_dofs, threshold=0.05, raise_on_reject=False
    )
    assert disj_at.rejected is True and disj_at.cut_bond_weight > 0.05
    ov_at = check_cut_bond_boundary_weight(
        chain.H_gamma, psi_active, chain.dot_overlap_dofs, threshold=0.05, raise_on_reject=True
    )
    assert ov_at.rejected is False and ov_at.cut_bond_weight == 0.0

    # Extract strictly Kramers-paired 3D Wannier patch modes for Dot 0 and Dot 1
    Phi0, d0 = kramers_paired_svd(psi_active, chain.dot_overlap_dofs[0], n_modes=m, return_diagnostics=True)
    Phi1, d1 = kramers_paired_svd(psi_active, chain.dot_overlap_dofs[1], n_modes=m, return_diagnostics=True)
    assert d0["orthonormality_err"] < 1e-14 and d0["trs_pairing_err"] < 1e-14
    assert d1["orthonormality_err"] < 1e-14 and d1["trs_pairing_err"] < 1e-14

    P, p_diag = orthonormalize_overlapping_patches(
        [Phi0, Phi1], chain.dot_overlap_dofs, chain.model.dimension, return_diagnostics=True
    )
    assert p_diag["orthonormality_err"] < 1e-13
    assert p_diag["trs_pairing_err"] < 1e-13
    assert float(np.min(linalg.svdvals(P.conj().T @ psi_active))) > 0.99

    # Apply realistic electrostatic + dipole disorder across the 3D atomistic HgTe/CdTe dimer
    fx = chain.geometry.frac[:, 0]
    v_dis_atom = 0.025 * np.sin(2.0 * np.pi * fx) + 0.012 * np.cos(4.0 * np.pi * fx)
    H_dis = (chain.H_gamma + sp.diags(np.repeat(v_dis_atom, 10).astype(np.complex128), format="csr")).tocsr()

    ev_ex_all, vec_ex_all = safe_eigsh_kramers(H_dis, k=16, sigma=E0)
    ev_exact = ev_ex_all[8:16]
    vec_exact = vec_ex_all[:, 8:16]

    # Schur downfold via sparse LU path (D=2560 > dense_threshold=1200)
    res = schur_downfold_cluster(H_dis, P, E0, velocity_ops=chain.velocity_ops, trs_tol=1e-12)
    assert res.solver_path in ("sparse_greens_lu", "sparse_bordered_lu")
    assert res.raw_trs_err < 1e-12
    assert res.final_hermiticity_err < 1e-14
    assert res.final_trs_err < 1e-14
    assert res.V_eff is not None
    for v_eff in res.V_eff:
        assert hermiticity_error(v_eff) < 1e-14
        assert trs_error(v_eff, parity=-1) < 1e-14

    ev_eff, vec_eff = linalg.eigh(res.H_eff)
    mae_meV = float(np.mean(np.abs(ev_eff - ev_exact))) * 1e3
    max_meV = float(np.max(np.abs(ev_eff - ev_exact))) * 1e3
    kramers_eV = kramers_splitting(ev_eff)

    # Optical dipole parity (VBM doublet [2:4] -> CBM doublet [4:6])
    # Verify exact tetragonal polarization selection rules: Vx ~ 0 (HH->CB), Vy == Vz!
    osc_exact = []
    osc_eff = []
    for ax in range(3):
        M_ex = vec_exact[:, 2:4].conj().T @ (chain.velocity_ops[ax] @ vec_exact[:, 4:6])
        M_ef = vec_eff[:, 2:4].conj().T @ (res.V_eff[ax] @ vec_eff[:, 4:6])
        osc_exact.append(float(np.sum(np.abs(M_ex) ** 2)))
        osc_eff.append(float(np.sum(np.abs(M_ef) ** 2)))

    # Also check dressed velocity optical dipole parity
    res_dressed = schur_downfold_cluster(H_dis, P, E0, velocity_ops=chain.velocity_ops, dressed_velocity=True)
    assert res_dressed.V_eff is not None
    osc_dressed = [
        float(np.sum(np.abs(vec_eff[:, 2:4].conj().T @ (res_dressed.V_eff[ax] @ vec_eff[:, 4:6])) ** 2))
        for ax in range(3)
    ]

    rel_err_y = abs(osc_eff[1] - osc_exact[1]) / osc_exact[1]
    rel_err_dressed_y = abs(osc_dressed[1] - osc_exact[1]) / osc_exact[1]
    print(
        f"\n[Test 2] Real 3D Atomistic sp3s*+SOC (D=2560 -> 8): MAE={mae_meV:.3f} meV, max={max_meV:.3f} meV, "
        f"Kramers={kramers_eV:.2e} eV | VBM->CBM dipole Vy: exact={osc_exact[1]:.3f}, "
        f"Z^1/2 P^H V P Z^1/2={osc_eff[1]:.3f} ({rel_err_y:.1%}), dressed={osc_dressed[1]:.3f} ({rel_err_dressed_y:.1%})"
    )
    assert mae_meV < 5.0
    assert kramers_eV < 1e-12
    assert osc_exact[0] < 1e-6 and osc_eff[0] < 1e-6  # Exact HH->CB selection rule along neck axis
    assert abs(osc_eff[1] - osc_eff[2]) < 1e-10       # Exact tetragonal Vy == Vz parity
    assert rel_err_y < 0.20
    assert rel_err_dressed_y < 0.05


# ---------------------------------------------------------------------------
# Test 3: EquivariantLoRADimerSurrogate + KV-Cache + MoE on 14-Dot Superlattices
# ---------------------------------------------------------------------------

def test_3_equivariant_lora_surrogate_and_kv_cache_on_14dot_superlattices() -> None:
    """Train EquivariantLoRADimerSurrogate on 40 disordered spinor dimers, evaluate on
    held-out disordered 14-dot superlattices with nonzero 3D rotational tilt, verify
    <2.5 meV MAE, <1e-13 eV Kramers splitting, explicit LoRA factor identity, KV-Cache
    hit-rate & accuracy, and MoE exact-Schur anomaly routing.
    """
    cfg = SpinorCQDConfig()
    m = 4
    Phi_ref, _, _ = extract_reference_spinor_wannier_patch(n_modes=m, config=cfg)

    # Generate 40 disordered Schur-downfolded 2-dot spinor training dimers (with 3D tilt!)
    rng_train = np.random.default_rng(101)
    n_train = 40
    train_samples: list[DimerTrainingSample] = []
    for _ in range(n_train):
        dp = np.array([rng_train.uniform(-0.045, 0.045), rng_train.uniform(-0.025, 0.025), rng_train.uniform(-0.03, 0.03)])
        dq = np.array([rng_train.uniform(-0.045, 0.045), rng_train.uniform(-0.025, 0.025), rng_train.uniform(-0.03, 0.03)])
        nk = np.array([rng_train.uniform(-0.20, 0.20), *rng_train.uniform(-0.30, 0.30, size=3)])

        res_mp = downfold_spinor_monomer(dp, Phi_ref, cfg, include_velocity=True)
        res_mq = downfold_spinor_monomer(dq, Phi_ref, cfg, include_velocity=True)
        res_d = downfold_spinor_dimer(dp, dq, nk, Phi_ref, cfg, include_velocity=True)
        assert res_mp.V_eff is not None and res_mq.V_eff is not None and res_d.V_eff is not None
        train_samples.append(
            DimerTrainingSample(
                dot_p_feat=dp,
                dot_q_feat=dq,
                neck_feat=nk,
                H_dimer=res_d.H_eff,
                H_mono_p=res_mp.H_eff,
                H_mono_q=res_mq.H_eff,
                V_dimer=np.stack(res_d.V_eff, axis=0),
                V_mono_p=np.stack(res_mp.V_eff, axis=0),
                V_mono_q=np.stack(res_mq.V_eff, axis=0),
            )
        )

    surrogate = EquivariantLoRADimerSurrogate(
        n_modes=m,
        lora_rank=2,
        poly_degree=2,
        use_kv_cache=True,
        kv_quant_steps=(0.008, 0.006, 0.008),
        compensate_electrostatic_residual=True,
    )
    surrogate.fit(train_samples, prepopulate_cache=True)

    # Verify explicit LoRA factorization identities:
    # H_on = H_0 + U Lambda U^H and T_canon = T_0 + A B^H
    test_x = np.array([[0.02, -0.01, 0.015], [-0.03, 0.012, -0.01]])
    H0, U_b, lam_b = surrogate.core_model.predict_lora_factors(test_x)
    H_from_factors = H0[None, :, :] + np.einsum("nik,nk,njk->nij", U_b, lam_b, U_b.conj())
    H_pred = surrogate.core_model.predict(test_x)
    assert np.max(np.abs(H_from_factors - H_pred)) < 1e-14
    assert hermiticity_error(H_from_factors) < 1e-14
    assert trs_error(H_from_factors, parity=1) < 1e-14

    # Verify exact T_pq = (T_0 + A B^H) R(theta_tilt) factorization & SU(2)xT equivariance at large 3D tilt!
    large_tilt_nk = np.array([[0.08, 0.60, -0.75, 0.85]])  # > 70 deg 3D rotation axis
    _, _, T_rot = surrogate.predict_dimer(test_x[0:1], test_x[1:2], large_tilt_nk)
    assert trs_error(T_rot[0], parity=1) < 1e-14
    # Build 2-dot dimer Hamiltonian at large unseen 3D tilt and verify exact Kramers degeneracy <1e-14 eV
    H_2d = np.block([[H_pred[0], T_rot[0]], [T_rot[0].conj().T, H_pred[1]]])
    assert kramers_splitting(linalg.eigvalsh(H_2d)) < 1e-14

    # Evaluate on 3 held-out disordered 14-dot superlattices with nonzero 3D rotational tilt!
    rng_eval = np.random.default_rng(2026)
    N = 14
    direct_maes: list[float] = []
    cached_maes: list[float] = []
    max_kramers = 0.0

    for trial in range(3):
        dp_test = np.column_stack(
            [
                rng_eval.uniform(-0.04, 0.04, size=N),
                rng_eval.uniform(-0.02, 0.02, size=N),
                rng_eval.uniform(-0.025, 0.025, size=N),
            ]
        )
        nk_test = np.column_stack(
            [
                rng_eval.uniform(-0.18, 0.18, size=N),
                rng_eval.uniform(-0.28, 0.28, size=(N, 3)),  # Nonzero 3D rotational tilt!
            ]
        )
        assert np.all(np.linalg.norm(nk_test[:, 1:4], axis=1) > 0.01)

        sl_exact = build_spinor_cqd_chain_or_grid(dp_test, nk_test, grid_shape=(N,), periodic=True, config=cfg)
        ev_all = linalg.eigvalsh(sl_exact.H_full.toarray())
        idx_act = np.argsort(np.abs(ev_all - cfg.midgap_E0_eV))[: N * m]
        ev_exact = np.sort(ev_all[idx_act])

        # Direct batched LoRA inference (no cache)
        res_direct = surrogate.assemble_superlattice_csr(
            dp_test, grid_shape=(N,), neck_features=nk_test, periodic=True, compute_velocity=True, use_cache=False
        )
        assert hermiticity_error(res_direct.H_csr) < 1e-14
        assert trs_error(res_direct.H_csr, parity=1) < 1e-14
        assert res_direct.velocity_csr is not None
        for v_csr in res_direct.velocity_csr:
            assert hermiticity_error(v_csr) < 1e-14
            assert trs_error(v_csr, parity=-1) < 1e-14

        ev_direct = linalg.eigvalsh(res_direct.H_csr.toarray())
        mae_direct = float(np.mean(np.abs(ev_direct - ev_exact))) * 1e3
        ks_direct = kramers_splitting(ev_direct)
        direct_maes.append(mae_direct)
        max_kramers = max(max_kramers, ks_direct)

        # Cached KV-Cache inference
        res_cached = surrogate.assemble_superlattice_csr(
            dp_test, grid_shape=(N,), neck_features=nk_test, periodic=True, compute_velocity=True, use_cache=True
        )
        ev_cached = linalg.eigvalsh(res_cached.H_csr.toarray())
        mae_cached = float(np.mean(np.abs(ev_cached - ev_exact))) * 1e3
        ks_cached = kramers_splitting(ev_cached)
        cached_maes.append(mae_cached)
        max_kramers = max(max_kramers, ks_cached)

    # Second pass over an ensemble with recurring core tokens verifies high KV-Cache hit rate!
    surrogate.core_bank.reset_stats()
    res_reuse = surrogate.assemble_superlattice_csr(
        dp_test, grid_shape=(N,), neck_features=nk_test, periodic=True, compute_velocity=False, use_cache=True
    )
    assert res_reuse.routing_stats.cache_hit_rate == 1.0

    # Test MoE anomaly routing: inject 1 anomalous core (5 sigma) & 1 defective neck -> routed to exact Schur!
    dp_anom = dp_test.copy()
    dp_anom[3, 0] = 0.20  # extreme dot size outlier (> 5 sigma)
    nk_anom = nk_test.copy()
    nk_anom[5, 0] = -0.85  # pinched/defective neck outlier

    def _exact_core_cb(cf: np.ndarray):
        Hs = np.stack([downfold_spinor_monomer(row, Phi_ref, cfg, include_velocity=False).H_eff for row in cf], axis=0)
        return Hs, None

    def _exact_dimer_cb(dp_b: np.ndarray, dq_b: np.ndarray, nk_b: np.ndarray):
        dHl, dHr, Tpq = [], [], []
        for p_f, q_f, n_f in zip(dp_b, dq_b, nk_b):
            mp = downfold_spinor_monomer(p_f, Phi_ref, cfg, include_velocity=False).H_eff
            mq = downfold_spinor_monomer(q_f, Phi_ref, cfg, include_velocity=False).H_eff
            dm = downfold_spinor_dimer(p_f, q_f, n_f, Phi_ref, cfg, include_velocity=False).H_eff
            dHl.append(dm[:m, :m] - mp)
            dHr.append(dm[m:, m:] - mq)
            Tpq.append(dm[:m, m:])
        return np.stack(dHl), np.stack(dHr), np.stack(Tpq), None, None, None

    res_moe = surrogate.assemble_superlattice_csr(
        dp_anom,
        grid_shape=(N,),
        neck_features=nk_anom,
        periodic=True,
        compute_velocity=False,
        use_cache=True,
        exact_core_evaluator=_exact_core_cb,
        exact_dimer_evaluator=_exact_dimer_cb,
    )
    assert res_moe.routing_stats.n_core_exact_routed >= 1
    assert res_moe.routing_stats.n_edge_exact_routed >= 2
    assert hermiticity_error(res_moe.H_csr) < 1e-14
    assert trs_error(res_moe.H_csr, parity=1) < 1e-14

    mean_direct_mae = float(np.mean(direct_maes))
    mean_cached_mae = float(np.mean(cached_maes))
    print(
        f"\n[Test 3] Held-out 14-dot LoRA MAE={mean_direct_mae:.3f} meV (max={max(direct_maes):.3f} meV), "
        f"KV-Cache MAE={mean_cached_mae:.3f} meV (reuse hit_rate={res_reuse.routing_stats.cache_hit_rate:.1%}), "
        f"Kramers={max_kramers:.2e} eV | MoE exact-routed: cores={res_moe.routing_stats.n_core_exact_routed}, "
        f"edges={res_moe.routing_stats.n_edge_exact_routed}"
    )
    assert max(direct_maes) < 2.5
    assert max(cached_maes) < 2.5
    assert max_kramers < 1e-13


# ---------------------------------------------------------------------------
# Test 4: 10,000-QD (10^8-Atom-Equivalent!) Superlattice Scale Benchmark
# ---------------------------------------------------------------------------

def test_4_ten_thousand_qd_superlattice_scale_benchmark() -> None:
    """Assemble a 10,000-QD (20x20x25, m=16 -> D_eff = 160,000) disordered 3D CQD
    superlattice CSR matrix + velocity CSR operators (Vx, Vy, Vz) via
    EquivariantLoRADimerSurrogate.assemble_superlattice_csr; assert time < 5 s,
    exact Hermiticity < 1e-13, and exact TRS < 1e-13.
    """
    m = 16
    lora_rank = 4
    grid_shape = (20, 20, 25)
    n_qd = int(np.prod(grid_shape))  # 10,000 QDs -> ~10^8 atoms equivalent!
    assert n_qd == 10_000

    # Fit m=16, rank-4 quaternion LoRA surrogate on structured m=16 dimer dataset
    samples_16 = build_synthetic_quaternion_dimer_dataset(n_samples=24, n_modes=m, include_velocity=True, seed=7)
    surrogate = EquivariantLoRADimerSurrogate(
        n_modes=m,
        lora_rank=lora_rank,
        poly_degree=2,
        use_kv_cache=True,
        kv_quant_steps=(0.008, 0.005, 0.008),
    )
    surrogate.fit(samples_16, prepopulate_cache=True)

    # Disordered 10,000-QD 5-feature array: [delta_R, eps, w_neck, theta_tilt, delta_dip]
    rng = np.random.default_rng(777)
    dot_features_10k = np.column_stack(
        [
            rng.normal(0.0, 0.015, size=n_qd).clip(-0.04, 0.04),   # delta_R
            rng.normal(0.0, 0.008, size=n_qd).clip(-0.02, 0.02),   # eps (eV)
            rng.normal(0.0, 0.08, size=n_qd).clip(-0.20, 0.20),    # w_neck
            rng.normal(0.0, 0.12, size=n_qd).clip(-0.30, 0.30),    # theta_tilt (rad)
            rng.normal(0.0, 0.010, size=n_qd).clip(-0.025, 0.025), # delta_dip (eV)
        ]
    )

    res = surrogate.assemble_superlattice_csr(
        dot_features_10k,
        grid_shape=grid_shape,
        periodic=True,
        compute_velocity=True,
        use_cache=True,
    )

    assert res.n_qd == 10_000
    assert res.n_edges == 30_000
    assert res.H_csr.shape == (160_000, 160_000)
    assert isinstance(res.H_csr, sp.csr_matrix)
    assert res.velocity_csr is not None
    assert len(res.velocity_csr) == 3
    for v_csr in res.velocity_csr:
        assert v_csr.shape == (160_000, 160_000)
        assert isinstance(v_csr, sp.csr_matrix)

    # Verify exact Hermiticity (<1e-13) and exact TRS (<1e-13) on the 160,000 x 160,000 CSR matrix!
    h_err = hermiticity_error(res.H_csr, metric="max")
    t_err = trs_error(res.H_csr, parity=1, metric="max")
    vx_h_err = hermiticity_error(res.velocity_csr[0], metric="max")
    vx_t_err = trs_error(res.velocity_csr[0], parity=-1, metric="max")

    print(
        f"\n[Test 4] 10,000-QD (20x20x25, m=16 -> D_eff={res.H_csr.shape[0]:,}, nnz={res.H_csr.nnz:,}): "
        f"total={res.assembly_time_s:.3f}s (lora={res.lora_inference_time_s:.3f}s, bsr->csr={res.bsr_to_csr_time_s:.3f}s), "
        f"KV-Cache hit_rate={res.routing_stats.cache_hit_rate:.1%} (bank={res.routing_stats.bank_size}), "
        f"herm_err={h_err:.2e}, trs_err={t_err:.2e}, Vx_trs_odd_err={vx_t_err:.2e}"
    )

    assert res.assembly_time_s < 5.0
    assert h_err < 1e-13
    assert t_err < 1e-13
    assert vx_h_err < 1e-13
    assert vx_t_err < 1e-13
    assert res.routing_stats.cache_hit_rate > 0.85
