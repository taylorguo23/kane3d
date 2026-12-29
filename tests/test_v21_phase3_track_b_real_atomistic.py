"""Phase 3B (P7) Verification Suite: Real 3D Atomistic Wannier-Patch LoRA Dataset,
Live Exact Schur MoE Routing, True Atom-Equivalent Accounting, Blind QTT+Sparse
Decomposition (Zero Oracle + Citation Hygiene), and Real 3D Sub-Array Bundle v2 Export.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import linalg

from kane3d.electrostatics import solve_self_consistent_poisson_schrodinger
from kane3d.io.transport_export import (
    export_cqd_transport_bundle,
    extract_supercrystal_subarray_for_bundle,
    load_cqd_transport_bundle,
    verify_cqd_transport_bundle,
)
from kane3d.multiscale.lora_dimer_tb import (
    EquivariantLoRADimerSurrogate,
    build_atomistic_wannier_dimer_dataset,
    compute_supercrystal_atom_equivalent,
    estimate_atoms_per_dot,
    make_atomistic_moe_evaluators,
)
from kane3d.multiscale.qtt_hybrid import (
    HybridQTTSparsePotential,
    make_gate_strain_potential,
    make_two_scale_cqd_potential,
)
from kane3d.multiscale.wannier_patch import (
    hermiticity_error,
    kramers_splitting,
    trs_error,
)


@pytest.fixture(scope="module")
def atomistic_dimer_dataset_m4():
    """Shared real 3D sp3s*+SOC HgTe/CdTe Wannier-patch dimer dataset (12 samples, m=4)."""
    return build_atomistic_wannier_dimer_dataset(
        n_samples=12,
        n_modes=4,
        seed=42,
        include_velocity=True,
        return_context=True,
    )


def test_atomistic_wannier_dimer_dataset_lora_mae_and_live_moe(atomistic_dimer_dataset_m4) -> None:
    """Real 3D sp3s*+SOC HgTe/CdTe Wannier-patch dimers train LoRA to <5 meV MAE
    with exact TRS (<1e-14) and run genuine live exact-Schur MoE fallback routing.
    """
    samples, ctx = atomistic_dimer_dataset_m4
    assert len(samples) == 12
    diag = ctx.diagnostics
    assert diag["local_dim"] == 10  # sp3s* + atomic SOC
    assert diag["n_atoms"] == 256
    assert diag["dimension"] == 2560
    assert diag["disjoint_rejected"] is True
    assert diag["disjoint_cut_bond_weight"] > 0.05
    assert diag["overlap_cut_bond_weight"] == 0.0
    assert diag["overlap_n_cut_bonds"] == 0
    assert diag["ref_schur_mae_meV"] < 2.0
    assert diag["ref_band_edge_mae_meV"] < 0.5
    assert diag["ref_kramers_eV"] < 1e-13

    # Verify every downfolded real 3D atomistic sample satisfies exact symmetry invariants
    for s in samples:
        assert s.H_dimer.shape == (8, 8)
        assert s.H_mono_p.shape == (4, 4)
        assert s.H_mono_q.shape == (4, 4)
        assert hermiticity_error(s.H_dimer) < 1e-14
        assert trs_error(s.H_dimer, parity=1) < 1e-14
        assert hermiticity_error(s.H_mono_p) < 1e-14
        assert trs_error(s.H_mono_p, parity=1) < 1e-14
        assert s.V_dimer is not None and s.V_dimer.shape == (3, 8, 8)
        for ax in range(3):
            assert hermiticity_error(s.V_dimer[ax]) < 1e-14
            assert trs_error(s.V_dimer[ax], parity=-1) < 1e-14

    # Train SU(2) x T-equivariant quaternion LoRA on the 12 real 3D atomistic dimers
    surrogate = EquivariantLoRADimerSurrogate(
        n_modes=4,
        lora_rank=2,
        poly_degree=2,
        anomaly_threshold=3.0,
        use_kv_cache=True,
        kv_quant_steps=(0.006, 0.005, 0.006),
    )
    surrogate.fit(samples, prepopulate_cache=True)

    # Evaluate on 4 unseen held-out real 3D atomistic dimers with nonzero 3D rotational tilt
    rng_eval = np.random.default_rng(2026)
    heldout_eig_maes_meV: list[float] = []
    heldout_blk_maes_meV: list[float] = []
    max_trs = 0.0
    max_herm = 0.0
    max_kramers = 0.0
    for _ in range(4):
        dp = np.array([rng_eval.uniform(-0.04, 0.04), rng_eval.uniform(-0.02, 0.02), rng_eval.uniform(-0.025, 0.025)])
        dq = np.array([rng_eval.uniform(-0.04, 0.04), rng_eval.uniform(-0.02, 0.02), rng_eval.uniform(-0.025, 0.025)])
        nk = np.array([rng_eval.uniform(-0.20, 0.20), *rng_eval.uniform(-0.25, 0.25, size=3)])

        rd_true = ctx.downfold_dimer(dp, dq, nk, include_velocity=False)
        Hp = surrogate.predict_monomer(dp, use_cache=False)[0]
        Hq = surrogate.predict_monomer(dq, use_cache=False)[0]
        dHl, dHr, Tpq = surrogate.predict_dimer(dp, dq, nk, return_velocity=False)
        H_pred = np.block([[Hp + dHl[0], Tpq[0]], [Tpq[0].conj().T, Hq + dHr[0]]])

        ev_true = linalg.eigvalsh(rd_true.H_eff)
        ev_pred = linalg.eigvalsh(H_pred)
        heldout_eig_maes_meV.append(float(np.mean(np.abs(ev_pred - ev_true))) * 1e3)
        heldout_blk_maes_meV.append(float(np.mean(np.abs(H_pred - rd_true.H_eff))) * 1e3)
        max_herm = max(max_herm, hermiticity_error(H_pred))
        max_trs = max(max_trs, trs_error(H_pred, parity=1))
        max_kramers = max(max_kramers, kramers_splitting(ev_pred))

    mean_eig_mae = float(np.mean(heldout_eig_maes_meV))
    assert mean_eig_mae < 5.0, f"Atomistic LoRA held-out MAE {mean_eig_mae:.3f} meV >= 5.0 meV"
    assert max(heldout_eig_maes_meV) < 5.0
    assert max_herm < 1e-14
    assert max_trs < 1e-14
    assert max_kramers < 1e-13

    # Wire real live exact 3D atomistic Schur MoE fallback evaluators on a 4x4x4 supercrystal
    exact_core_cb, exact_dimer_cb = make_atomistic_moe_evaluators(
        context=ctx,
        include_velocity=True,
        cache_monomers=True,
    )
    grid_shape = (4, 4, 4)
    n_qd = 64
    rng_sc = np.random.default_rng(77)
    dot_feats = np.column_stack(
        [
            rng_sc.normal(0.0, 0.012, size=n_qd).clip(-0.035, 0.035),
            rng_sc.normal(0.0, 0.006, size=n_qd).clip(-0.018, 0.018),
            rng_sc.normal(0.0, 0.06, size=n_qd).clip(-0.15, 0.15),
            rng_sc.normal(0.0, 0.08, size=n_qd).clip(-0.20, 0.20),
            rng_sc.normal(0.0, 0.008, size=n_qd).clip(-0.02, 0.02),
        ]
    )
    # Inject 2 anomalous dots (oversized strained dot + strong bias outlier -> > 5 sigma!)
    dot_feats[5, 0] = 0.22
    dot_feats[42, 1] = 0.12

    # Inject 2 defective pinched necks explicitly via defect_edge_mask as well
    n_edges_444 = 3 * 4 * 4 * 3  # 144 open-BC 3D nearest-neighbor edges
    defect_edges = np.zeros(n_edges_444, dtype=bool)
    defect_edges[10] = True
    defect_edges[75] = True

    asm = surrogate.assemble_superlattice_csr(
        dot_feats,
        grid_shape=grid_shape,
        periodic=False,
        compute_velocity=True,
        use_cache=True,
        exact_core_evaluator=exact_core_cb,
        exact_dimer_evaluator=exact_dimer_cb,
        defect_edge_mask=defect_edges,
    )

    stats = asm.routing_stats
    assert stats.n_core_exact_routed >= 2
    assert stats.n_moe_exact_dots == stats.n_core_exact_routed >= 2
    assert stats.n_edge_exact_routed >= 8  # 2 anomalous dots' incident necks + 2 explicit defective necks
    assert stats.n_moe_exact_edges == stats.n_edge_exact_routed >= 8
    assert exact_core_cb.stats["n_core_evals"] >= 2
    assert exact_dimer_cb.stats["n_dimer_solves"] >= 8

    h_err = hermiticity_error(asm.H_csr, metric="max")
    t_err = trs_error(asm.H_csr, parity=1, metric="max")
    assert h_err < 1e-14
    assert t_err < 1e-14
    assert asm.velocity_csr is not None
    for v_csr in asm.velocity_csr:
        assert hermiticity_error(v_csr, metric="max") < 1e-14
        assert trs_error(v_csr, parity=-1, metric="max") < 1e-14

    print(
        f"\n[P7 Atomistic LoRA + MoE] held-out eig MAE={mean_eig_mae:.3f} meV "
        f"(max={max(heldout_eig_maes_meV):.3f} meV), blk MAE={np.mean(heldout_blk_maes_meV):.3f} meV, "
        f"TRS={t_err:.2e}, Herm={h_err:.2e}, MoE exact dots={stats.n_moe_exact_dots}, "
        f"MoE exact edges={stats.n_moe_exact_edges}, live Schur solves={exact_dimer_cb.stats['n_dimer_solves']}"
    )


def test_atomistic_wannier_alloy_and_higher_modes() -> None:
    """Verify alloyed Hg_{1-x}Cd_xTe cores widen the gap and support higher mode counts (n_modes=8)."""
    _, ctx_pure = build_atomistic_wannier_dimer_dataset(
        n_samples=4,
        n_modes=8,
        seed=11,
        include_velocity=False,
        core_alloy_cd_frac=0.0,
        return_context=True,
    )
    samples_alloy, ctx_alloy = build_atomistic_wannier_dimer_dataset(
        n_samples=6,
        n_modes=8,
        seed=11,
        include_velocity=False,
        core_alloy_cd_frac=0.10,
        return_context=True,
    )
    assert len(samples_alloy) == 6
    assert samples_alloy[0].H_dimer.shape == (16, 16)
    assert ctx_alloy.diagnostics["overlap_cut_bond_weight"] == 0.0
    assert ctx_alloy.diagnostics["ref_band_edge_mae_meV"] < 1.0
    assert ctx_alloy.gap_eV > ctx_pure.gap_eV  # Adding Cd widens the Hg_{1-x}Cd_xTe confinement gap
    for s in samples_alloy:
        assert hermiticity_error(s.H_dimer) < 1e-14
        assert trs_error(s.H_dimer, parity=1) < 1e-14


def test_atom_equivalent_accounting_matches_crystal_density() -> None:
    """True active atom-equivalent accounting from dot_radius_nm and a0_A avoids 10,000 atoms/dot inflation."""
    per_dot_3nm = estimate_atoms_per_dot(3.0, a0_A=6.4615)
    assert per_dot_3nm == 3354
    assert 3300 <= per_dot_3nm <= 3450

    acc_10k = compute_supercrystal_atom_equivalent(10_000, dot_radius_nm=3.0, a0_A=6.4615, spacing_nm=8.0)
    assert acc_10k["atoms_per_dot"] == 3354
    assert acc_10k["active_atom_equivalent"] == 33_540_000
    assert acc_10k["active_atom_equivalent"] < 40_000_000
    assert acc_10k["box_atom_equivalent"] > acc_10k["active_atom_equivalent"]
    assert 0.20 < acc_10k["packing_fraction"] < 0.25

    acc_10164 = compute_supercrystal_atom_equivalent(10_164, dot_radius_nm=3.0, a0_A=6.4615, spacing_nm=8.0)
    assert acc_10164["active_atom_equivalent"] == 10_164 * 3354 == 34_090_056


def test_blind_qtt_zero_oracle_and_citation_hygiene() -> None:
    """Verify arXiv:2607.00991 is removed from qtt_hybrid.py and blind from_total_potential
    achieves >= 25x byte compression (>= 20x scalar) and < 1e-9 rel error with zero oracle inputs.
    """
    qtt_path = Path(__file__).resolve().parents[1] / "src" / "kane3d" / "multiscale" / "qtt_hybrid.py"
    qtt_src = qtt_path.read_text(encoding="utf-8")
    assert "2607.00991" not in qtt_src
    assert "TensorBinding" not in qtt_src
    assert "Oseledets" in qtt_src
    assert "Khoromskij" in qtt_src

    N = 1 << 16  # 65,536
    rng = np.random.default_rng(777)
    v_2s = make_two_scale_cqd_potential(N, dot_period=64, super_period=2048)
    v_gs = make_gate_strain_potential(N, gate_bias_eV=0.35, strain_amp_eV=0.12)

    regimes = [
        ("two_scale_zero_mean_defects", v_2s, 0.0, 0.50),
        ("two_scale_plus_gate_strain_shifted_defects", v_2s + v_gs, 0.35, 0.12),
    ]
    for label, v_bg, mu, sig in regimes:
        n_def = int(0.01 * N)  # 655 discrete defects (1%)
        def_idx = rng.choice(N, size=n_def, replace=False)
        def_val = rng.normal(mu, sig, size=n_def)
        v_total = v_bg.copy()
        v_total[def_idx] += def_val

        # Strictly blind call: no defect_mask, no v_bg, no oracle inputs
        hyb = HybridQTTSparsePotential.from_total_potential(v_total, tol=1e-10, max_rank=64)
        print(
            f"\n[P7 Blind QTT {label}] bond={hyb.max_bond_dim}, n_def={hyb.n_defects}/{n_def}, "
            f"scalar_comp={hyb.compression_ratio:.2f}x, byte_comp={hyb.byte_compression_ratio:.2f}x, "
            f"rel_err={hyb.rel_error:.3e}"
        )
        assert hyb.max_bond_dim <= 14
        assert hyb.compression_ratio >= 20.0
        assert hyb.byte_compression_ratio >= 25.0
        assert hyb.rel_error < 1e-9
        assert hyb.rel_error < 1e-8
        np.testing.assert_allclose(hyb.reconstruct(), v_total, rtol=1e-8, atol=1e-9)


def test_extract_supercrystal_subarray_and_verify_real_bundle_v2(
    tmp_path: Path,
    atomistic_dimer_dataset_m4,
) -> None:
    """Slice genuine 3x3x3 and 4x4x4 sub-arrays directly from an atomistic-LoRA assembled
    3D supercrystal + 3D Poisson potential and pass strict tamper-evident bundle v2 verification.
    """
    samples, ctx = atomistic_dimer_dataset_m4
    surrogate = EquivariantLoRADimerSurrogate(
        n_modes=4,
        lora_rank=2,
        poly_degree=2,
        use_kv_cache=True,
    )
    surrogate.fit(samples, prepopulate_cache=True)

    parent_grid = (5, 5, 5)
    n_qd = 125
    rng = np.random.default_rng(314)
    dot_feats = np.column_stack(
        [
            rng.normal(0.0, 0.015, size=n_qd).clip(-0.04, 0.04),
            rng.normal(0.0, 0.008, size=n_qd).clip(-0.02, 0.02),
            rng.normal(0.0, 0.08, size=n_qd).clip(-0.18, 0.18),
            rng.normal(0.0, 0.12, size=n_qd).clip(-0.25, 0.25),
            rng.normal(0.0, 0.010, size=n_qd).clip(-0.025, 0.025),
        ]
    )
    asm = surrogate.assemble_superlattice_csr(
        dot_feats,
        grid_shape=parent_grid,
        periodic=(True, True, False),
        compute_velocity=True,
        use_cache=True,
    )

    # Real 3D self-consistent Poisson-Schrodinger potential on the exact same 5x5x5 supercrystal
    ps_res = solve_self_consistent_poisson_schrodinger(
        asm.H_csr,
        grid_shape=parent_grid,
        spacing_nm=8.0,
        kappa=12.0,
        temperature_K=300.0,
        doping_cm3=2.0e17,
        bc="dirichlet_z",
        phi_z_bc_V=(-0.25, 0.35),
        n_orb_per_dot=4,
        n_val_per_dot=2,
        dot_radius_nm=3.0,
        tol_V=1e-6,
        max_iter=25,
    )
    assert ps_res.converged is True

    for sub_shape, expected_edges in [((3, 3, 3), 108), ((4, 4, 4), 288)]:
        n_sub = int(np.prod(sub_shape))
        sub = extract_supercrystal_subarray_for_bundle(
            asm,
            grid_shape=parent_grid,
            sub_shape=sub_shape,
            phi_3d=ps_res.phi_V,
            spacing_nm=8.0,
        )

        H_on = sub["H_onsite"]
        T_c = sub["T_coupling"]
        phi_s = sub["phi_electrostatic_V"]
        assert H_on.shape == (n_sub, 4, 4)
        assert T_c.shape == (expected_edges, 4, 4)
        assert sub["edge_src"].shape == (expected_edges,)
        assert sub["edge_dst"].shape == (expected_edges,)
        assert phi_s.shape == sub_shape
        assert "v_eff" in sub and sub["v_eff"].shape == (expected_edges, 3, 4, 4)

        # Prove blocks are REAL non-diagonal assembled blocks (not hardcoded diag([0,0,0.5,0.5]))
        offdiag_mask = ~np.eye(4, dtype=bool)
        assert float(np.max(np.abs(H_on[:, offdiag_mask]))) > 1e-4
        assert float(np.max(np.abs(T_c[:, offdiag_mask]))) > 1e-4
        assert float(np.max(np.abs(H_on[0] - H_on[1]))) > 1e-4
        dummy_diag = np.diag([0.0, 0.0, 0.5, 0.5]).astype(np.complex128)
        assert float(np.max(np.abs(H_on[0] - dummy_diag))) > 1e-2

        # Bit-exact parity with parent assembly's onsite blocks and 3D Poisson slice
        sx, sy, sz = sub_shape
        parent_idx = np.arange(n_qd).reshape(parent_grid)[:sx, :sy, :sz].ravel()
        np.testing.assert_array_equal(H_on, asm.superlattice.onsite_blocks[parent_idx])
        np.testing.assert_array_equal(phi_s, ps_res.phi_V[:sx, :sy, :sz])
        assert float(phi_s[:, :, -1].mean()) > float(phi_s[:, :, 0].mean())

        # Export & strictly verify kane3d.bundle.v2 (SHA-256 + Hermiticity <1e-13 + Kramers <1e-12)
        bdir = tmp_path / f"real_bundle_{sx}x{sy}x{sz}"
        export_cqd_transport_bundle(
            bdir,
            **sub,
            parameter_card_doi=ctx.diagnostics["parameter_card_doi"],
            material_system="HgTe/CdTe 3D Atomistic Wannier-LoRA CQD Supercrystal",
            downfolding_mae_eV=ctx.diagnostics["ref_schur_mae_meV"] * 1e-3,
            extra_metadata={"from_real_downfolded_array": True, "n_dots_exported": n_sub},
        )
        rep = verify_cqd_transport_bundle(
            bdir,
            hermiticity_tol=1e-13,
            kramers_tol=1e-12,
            raise_on_error=True,
        )
        assert rep.passed is True
        assert rep.sha256_ok is True
        assert rep.hermiticity_ok is True
        assert rep.kramers_ok is True
        assert rep.max_hermiticity_error < 1e-13
        assert rep.max_coupling_adjoint_error < 1e-13
        assert rep.max_velocity_hermiticity_error < 1e-13
        assert rep.max_kramers_error < 1e-12
        assert rep.max_trs_operator_error < 1e-12

        loaded = load_cqd_transport_bundle(bdir, verify=True, hermiticity_tol=1e-13, kramers_tol=1e-12)
        np.testing.assert_array_equal(loaded["arrays"]["H_onsite"], H_on)
        np.testing.assert_array_equal(loaded["arrays"]["T_coupling"], T_c)
        print(
            f"\n[P7 Real Bundle {sx}x{sy}x{sz}] n_dots={n_sub}, n_edges={expected_edges}, "
            f"herm={rep.max_hermiticity_error:.2e}, adj={rep.max_coupling_adjoint_error:.2e}, "
            f"kramers={rep.max_kramers_error:.2e}, trs={rep.max_trs_operator_error:.2e}"
        )
