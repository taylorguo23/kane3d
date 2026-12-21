"""WO-4 conditional multiscale, conformal decoding, pruning and backend tests."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pytest
from scipy import fft as sp_fft
from scipy import linalg, sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kane3d.electrostatics.poisson_3d import (  # noqa: E402
    EPS0_E_PER_V_NM,
    PoissonBackendMetadata,
    _dst2_ortho_xp,
    _idst2_ortho_xp,
    solve_poisson_3d_fft,
    solve_poisson_3d_variable_eps,
    solve_self_consistent_poisson_schrodinger,
)
from kane3d.hamiltonians.materials_library import get_material_card  # noqa: E402
from kane3d.multiscale import (  # noqa: E402
    LEARNED_STAGE_ACTIVE,
    LEARNED_STAGE_PRUNED,
    ConformalSpeculativeDecoder,
    ConformalSpeculativeGateConfig,
    DimerTrainingSample,
    EquivariantLoRADimerSurrogate,
    MultipoleElectrostaticCoupling,
    PathP3MultiscaleRouter,
    ResolventNSAOperator,
    VerifiableOracleActiveLearner,
    apply_time_reversal,
    compute_learned_breakeven,
    compute_resolvent_remainder_diagnostic,
    hermiticity_error,
    multi_pivot_bordered_schur,
    project_quaternion,
    project_quaternion_hermitian,
    schur_downfold_cluster,
    symmetrize_hermitian_trs,
    trs_error,
    verify_multipivot_against_reference,
)
from kane3d.multiscale.wannier_patch import (  # noqa: E402
    MultiPivotBorderedSchur,
    wigner_d_bond_frame_batched,
)
from kane3d.schema.crystal_contract import compute_material_card_sha256  # noqa: E402


def _load(relpath: str, name: str):
    target = ROOT / relpath
    sys.path.insert(0, str(target.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, target)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(target.parent))


@pytest.fixture(scope="module")
def gate0_cell():
    rings = _load("tests/gate0/gate0/rings.py", "_wo4_test_rings")
    H_fn, C_open, _, _, n_occ = rings.sample(1.0)
    H = H_fn([0.0, 0.0, 0.0]).tocsc()
    _, V = linalg.eigh(
        C_open.toarray(order="F"), subset_by_index=[n_occ - 8, n_occ + 7],
        overwrite_a=True, check_finite=False,
    )
    cols = []
    for u in V.T:
        if cols:
            S = np.column_stack(cols)
            u -= S @ (S.conj().T @ u)
        nrm = np.linalg.norm(u)
        if nrm > 1e-7:
            u /= nrm
            cols.extend((u, apply_time_reversal(u)))
    P = np.column_stack(cols)
    ref = np.load(ROOT / "tests/gate0/gate0/ref1.0_1.npy")
    return H, P, ref


def test_gate0_multipivot_recovers_both_edges_and_symmetries(gate0_cell):
    H, P, ref = gate0_cell
    assert H.shape == (3940, 3940) and P.shape == (3940, 16)
    window = (-0.60, 0.92)
    ref_win = ref[(ref > window[0]) & (ref < window[1])]
    assert ref_win.size == 12
    single = schur_downfold_cluster(H, P, -0.4259426358006768, check_trs=True)
    sp_ev = linalg.eigvalsh(single.H_eff)
    sp_win = sp_ev[(sp_ev > window[0]) & (sp_ev < window[1])]
    assert sp_win.size == 14
    assert abs(sp_ev[8] - ref_win[6]) > 0.140
    # Position commutator is Hermitian and odd under antiunitary time reversal.
    x = sp.diags(np.repeat(np.arange(H.shape[0] // 2) % 197, 2).astype(float), format="csc")
    velocity = (1j * (x @ H - H @ x)).tocsc()
    result = MultiPivotBorderedSchur(krylov_order=3).downfold(
        H, P, energy_window_eV=window, velocity_ops=(velocity,),
    )
    verification = verify_multipivot_against_reference(
        result, ref, energy_window_eV=window, ordered_error_tol_eV=1e-3,
    )
    assert verification["count_match"] and verification["n_recovered"] == 12
    assert verification["within_tolerance"] and verification["ordered_error_meV"] < 1.0
    eff_win = linalg.eigvalsh(result.H_eff)
    eff_win = eff_win[(eff_win > window[0]) & (eff_win < window[1])]
    assert eff_win.size == 12
    assert np.max(np.abs(eff_win - ref_win)) < 1e-3
    assert result.H_eff.shape == (16, 16)
    assert result.remainder_diagnostic.remainder_bound_eV < result.remainder_diagnostic.single_pivot_remainder_bound_eV
    assert np.isfinite(result.remainder_diagnostic.remainder_bound_eV)
    assert result.remainder_diagnostic.coupling_norm_2_eV > 1.0
    assert not result.remainder_diagnostic.pole_intrusion_detected
    assert result.max_full_residual_eV < 1e-8
    assert np.all(result.window_residuals_eV < 1e-8)
    assert result.orthogonality_defect < 1e-12
    assert hermiticity_error(result.H_eff) < 1e-13
    assert trs_error(result.H_eff) < 1e-12
    assert result.final_hermiticity_err < 1e-13 and result.final_trs_err < 1e-12
    assert result.V_eff is not None
    assert hermiticity_error(result.V_eff[0]) < 1e-13
    assert trs_error(result.V_eff[0], parity=-1) < 1e-12


def test_resolvent_remainder_guard_and_validation():
    diag = compute_resolvent_remainder_diagnostic(1.0, 1.4, [-0.5, 0.5], [-0.5, 0.5], [2.0, 2.0])
    assert diag.remainder_bound_eV < diag.single_pivot_remainder_bound_eV
    assert not diag.pole_intrusion_detected and diag.to_dict()["remainder_bound_finite"]
    intruded = compute_resolvent_remainder_diagnostic(1.0, 1.0, [-0.1, 0.1], [0.0], [0.1])
    assert np.isinf(intruded.remainder_bound_eV) and intruded.pole_intrusion_detected
    with pytest.raises(ValueError):
        compute_resolvent_remainder_diagnostic(1, 1, [0], [], [])
    with pytest.raises(ValueError):
        MultiPivotBorderedSchur(pivots_eV=[])


def _nsa_system():
    energies = np.array([-0.40, -0.40, 0.50, 0.50, 2.0, 2.0, 3.0, 3.0, 0.10, 0.10])
    H = np.diag(energies).astype(complex)
    # Hermitian, Kramers-preserving patch/complement and trap couplings.
    for a, b, t in ((0, 4, 0.06), (2, 6, 0.04), (0, 8, 0.03), (2, 8, 0.02)):
        H[a, b] = H[b, a] = t
        H[a + 1, b + 1] = H[b + 1, a + 1] = t
    P0 = np.eye(10, dtype=complex)[:, :2]
    P1 = np.eye(10, dtype=complex)[:, 2:4]
    far = np.eye(10, dtype=complex)[:, 6:8]
    resonant = np.eye(10, dtype=complex)[:, 8:10]
    return H, [P0, P1], [resonant, far]


def test_nsa_branch1_bond_frame_covariance():
    H, patches, _ = _nsa_system()
    theta = np.array([[0.23, -0.17, 0.31]])
    U = wigner_d_bond_frame_batched(theta, n_modes=2, enforce_representation_closure=True)[0]
    P = np.hstack(patches)
    reference = P.conj().T @ H @ P
    out = ResolventNSAOperator(top_k_sinks=0, pivots_eV=(-0.4, 0.5), krylov_order=3).build_effective_operator(
        H, patches, covalent_edges=[(0, 1)], bond_theta_vecs=theta, bond_directions=[[1, 0, 0]],
        energy_window_eV=(-0.6, 0.8),
    )
    np.testing.assert_allclose(out.H_branch1_covalent[:2, 2:], reference[:2, 2:] @ U, atol=1e-14)
    np.testing.assert_allclose(out.H_branch1_covalent[2:, :2], out.H_branch1_covalent[:2, 2:].conj().T, atol=1e-14)
    assert np.isclose(linalg.norm(out.H_branch1_covalent[:2, 2:]), linalg.norm(reference[:2, 2:]), atol=1e-14)
    assert hermiticity_error(out.H_branch1_covalent) < 1e-13
    assert trs_error(out.H_branch1_covalent) < 1e-12


def test_nsa_branch2_promotes_resonant_doublet_and_branch3_electrostatics():
    H, patches, sinks = _nsa_system()
    window = (-0.6, 0.8)
    ref = linalg.eigvalsh(H)
    ref = ref[(ref > window[0]) & (ref < window[1])]
    op = ResolventNSAOperator(ef_eV=0.0, top_k_sinks=1, pivots_eV=(-0.4, 0.5), krylov_order=3)
    scores = op.compute_sink_score_matrix(
        [p.conj().T @ H @ p for p in patches], [q.conj().T @ H @ q for q in sinks],
        [[p.conj().T @ H @ q for q in sinks] for p in patches], ef_eV=0.0,
    )
    assert scores.shape == (2, 2) and np.argmax(scores.max(axis=0)) == 0
    out = op.build_effective_operator(H, patches, candidate_sink_projectors=sinks, energy_window_eV=window)
    assert out.promoted_sink_indices == (0,)
    assert out.sink_rankings[0].sink_index == 0 and out.sink_rankings[0].promoted
    assert out.sink_rankings[0].max_resolvent_score > out.sink_rankings[1].max_resolvent_score
    assert out.window_eigenvalues_eV.size == ref.size == 6
    assert np.max(np.abs(np.sort(out.window_eigenvalues_eV) - ref)) < 1e-3
    missed = ResolventNSAOperator(ef_eV=0.0, top_k_sinks=0, pivots_eV=(-0.4,), krylov_order=1, use_multi_pivot_branch3=False).build_effective_operator(
        H, patches, candidate_sink_projectors=sinks, energy_window_eV=window,
    )
    assert missed.window_eigenvalues_eV.size == 4
    assert missed.window_eigenvalues_eV.size < out.window_eigenvalues_eV.size
    assert out.hermiticity_err < 1e-13 and out.trs_err < 1e-12
    assert np.max(np.abs(out.Sigma_branch3_coarse - (out.H_eff - out.H_branch2_with_sinks))) < 1e-12

    multipole = MultipoleElectrostaticCoupling(np.array([[0., 0., 0.], [2., 0., 0.]]), kappa_eff=10., dot_radii_nm=np.array([1., 1.2]))
    charges = np.array([0.2, -0.1])
    dipoles = np.array([[0.03, 0., 0.], [0., 0.02, 0.]])
    expected_shifts, _ = multipole.compute_patch_potentials_eV(charges, dipoles)
    charged = op.build_effective_operator(
        H, patches, candidate_sink_projectors=sinks, energy_window_eV=window,
        multipole_coupling=multipole, patch_net_charges_e=charges, patch_dipoles_e_nm=dipoles,
    )
    np.testing.assert_allclose(charged.V_branch3_multipole[:2, :2], expected_shifts[0] * np.eye(2), atol=1e-14)
    np.testing.assert_allclose(charged.V_branch3_multipole[2:4, 2:4], expected_shifts[1] * np.eye(2), atol=1e-14)
    np.testing.assert_allclose(charged.H_eff, charged.H_eff.conj().T, atol=1e-14)
    assert charged.hermiticity_err < 1e-13 and charged.trs_err < 1e-12


def _linear_oracle_factory(seed=19, card="a" * 64):
    rng = np.random.default_rng(seed)
    m = 4
    def qh(scale):
        return scale * project_quaternion_hermitian(rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m)))
    def qg(scale):
        return scale * project_quaternion(rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m)))
    H0 = np.diag(np.repeat([-0.3, 0.3], 2)).astype(complex)
    hp = [qh(0.04) for _ in range(3)]
    tq = [qg(0.01) for _ in range(7)]
    def mono(d):
        return H0 + sum(float(d[i]) * hp[i] for i in range(3))
    def sample(dp, dq, nk):
        Hd = np.zeros((8, 8), complex)
        Hd[:4, :4], Hd[4:, 4:] = mono(dp), mono(dq)
        T = sum(float(x) * c for x, c in zip(np.r_[nk, dp[0] + dq[0], dp[1], dq[1]], tq))
        Hd[:4, 4:], Hd[4:, :4] = T, T.conj().T
        return DimerTrainingSample(np.array(dp), np.array(dq), np.array(nk), Hd, mono(dp), mono(dq), card_sha256=card)
    def core_eval(dots):
        dots = np.atleast_2d(dots)
        return np.stack([mono(d) for d in dots]), None
    def dimer_eval(dp, dq, nk):
        dp, dq, nk = np.atleast_2d(dp), np.atleast_2d(dq), np.atleast_2d(nk)
        out = [sample(a, b, c) for a, b, c in zip(dp, dq, nk)]
        return (np.stack([s.H_dimer[:4, :4] - s.H_mono_p for s in out]),
                np.stack([s.H_dimer[4:, 4:] - s.H_mono_q for s in out]),
                np.stack([s.H_dimer[:4, 4:] for s in out]), None, None, None)
    return sample, core_eval, dimer_eval


@pytest.fixture(scope="module")
def trained_decoder():
    sample, core_eval, dimer_eval = _linear_oracle_factory()
    rng = np.random.default_rng(71)
    def draw(n, neck_scale=0.2):
        return [sample(rng.uniform(-0.04, 0.04, 3), rng.uniform(-0.04, 0.04, 3), rng.uniform(-neck_scale, neck_scale, 4)) for _ in range(n)]
    training = draw(36)
    surrogate = EquivariantLoRADimerSurrogate(n_modes=4, card_sha256="a" * 64, use_kv_cache=False)
    surrogate.fit(training)
    # Insufficient calibration sample count (12 < ceil(0.95 / 0.05) = 19) must abstain (conformal_q_ == +inf)
    under_cal_decoder = ConformalSpeculativeDecoder(surrogate, ConformalSpeculativeGateConfig(alpha=0.05, conformal_error_tol_eV=8.5e-3))
    under_cal_decoder.calibrate(draw(12))
    assert not np.isfinite(under_cal_decoder.conformal_q_)
    assert under_cal_decoder.calibration_diagnostics_["abstain_insufficient_calibration_n"] is True
    # Verify actual assembly abstains 100% across BOTH monomers (cores) AND dimers (edges)
    abstain_out = under_cal_decoder.assemble_superlattice_conformal(
        np.zeros((3, 3)),
        query_card_sha256="a" * 64,
        neck_features=np.zeros((3, 4)),
        edges=(np.array([0, 1, 2]), np.array([1, 2, 0]), None),
        exact_core_evaluator=core_eval,
        exact_dimer_evaluator=dimer_eval,
        compute_velocity=False,
    )
    assert abstain_out.gate_stats.n_core_speculative_accepted == 0
    assert abstain_out.gate_stats.n_edge_speculative_accepted == 0
    assert abstain_out.gate_stats.core_fallback_rate == 1.0 and abstain_out.gate_stats.edge_fallback_rate == 1.0
    decoder = ConformalSpeculativeDecoder(surrogate, ConformalSpeculativeGateConfig(alpha=0.05, conformal_error_tol_eV=8.5e-3))
    decoder.calibrate(draw(24))
    assert np.isfinite(decoder.conformal_q_)
    assert decoder.calibration_diagnostics_["abstain_insufficient_calibration_n"] is False
    return decoder, draw


@pytest.mark.parametrize("query_card", [None, "b" * 64])
def test_conformal_foreign_or_missing_card_forces_full_oracle(trained_decoder, query_card):
    decoder, draw = trained_decoder
    _, core_eval, dimer_eval = _linear_oracle_factory()
    dots = np.zeros((3, 3))
    necks = np.zeros((3, 4))
    edges = (np.array([0, 1, 2]), np.array([1, 2, 0]), None)
    out = decoder.assemble_superlattice_conformal(
        dots, query_card_sha256=query_card, neck_features=necks, edges=edges,
        exact_core_evaluator=core_eval, exact_dimer_evaluator=dimer_eval, compute_velocity=False,
    )
    stats = out.gate_stats
    assert stats.foreign_card_detected and stats.core_fallback_rate == 1.0
    assert stats.edge_fallback_rate == 1.0 and stats.foreign_card_fallback_rate == 1.0
    assert stats.n_core_oracle_fallback == 3 and stats.n_edge_oracle_fallback == 3
    assert stats.n_core_speculative_accepted == stats.n_edge_speculative_accepted == 0
    with pytest.raises(RuntimeError, match="silent extrapolation forbidden"):
        decoder.assemble_superlattice_conformal(dots, query_card_sha256=query_card, neck_features=necks, edges=edges, compute_velocity=False)
    with pytest.raises(RuntimeError, match="exact_dimer_evaluator"):
        decoder.assemble_superlattice_conformal(dots, query_card_sha256=query_card, neck_features=necks, edges=edges, exact_core_evaluator=core_eval, compute_velocity=False)
    bad_necks = necks.copy()
    bad_necks[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        decoder.assemble_superlattice_conformal(dots, query_card_sha256="a" * 64, neck_features=bad_necks, edges=edges, exact_core_evaluator=core_eval, exact_dimer_evaluator=dimer_eval, compute_velocity=False)
    with pytest.raises(ValueError, match="finite"):
        decoder.assemble_superlattice_conformal(np.array([[0.0, 0.0, np.nan, 0.0, 0.02]]), query_card_sha256="a" * 64, exact_core_evaluator=core_eval, exact_dimer_evaluator=dimer_eval, compute_velocity=False)
    # Hamiltonian-only surrogate (has_velocity=False) with velocity-enabled Oracle + compute_velocity=True
    # must preserve Oracle velocities on fallback instead of returning None
    v_core = lambda x: (np.zeros((len(x), 4, 4), complex), np.ones((3, len(x), 4, 4), complex) * 0.1)
    v_dim = lambda a, b, c: (
        np.zeros((len(a), 4, 4), complex), np.zeros((len(a), 4, 4), complex), np.zeros((len(a), 4, 4), complex),
        np.zeros((3, len(a), 4, 4), complex), np.zeros((3, len(a), 4, 4), complex), np.ones((3, len(a), 4, 4), complex) * 0.2j,
    )
    wide_dec = ConformalSpeculativeDecoder(decoder.surrogate, ConformalSpeculativeGateConfig(conformal_error_tol_eV=1.0))
    wide_dec.calibrate(draw(24))
    no_vel = wide_dec.assemble_superlattice_conformal(
        np.zeros((2, 3)), query_card_sha256="a" * 64, grid_shape=(2, 1, 1),
        exact_core_evaluator=v_core, exact_dimer_evaluator=v_dim, compute_velocity=False, oracle_has_velocity=True,
    )
    assert no_vel.gate_stats.n_conformal_bound_edge_fallback == 0 and no_vel.gate_stats.n_velocity_capability_edge_fallback == 0
    vel_fb = wide_dec.assemble_superlattice_conformal(
        np.zeros((2, 3)), query_card_sha256="a" * 64, grid_shape=(2, 1, 1),
        exact_core_evaluator=v_core, exact_dimer_evaluator=v_dim, compute_velocity=True, oracle_has_velocity=True,
    )
    assert vel_fb.assembly.velocity_csr is not None and len(vel_fb.assembly.velocity_csr) == 3
    assert all(v_m.nnz > 0 for v_m in vel_fb.assembly.velocity_csr)
    assert vel_fb.gate_stats.n_velocity_capability_edge_fallback == 1
    assert vel_fb.gate_stats.n_conformal_bound_edge_fallback == 0
    # 64-bit overflow and fractional edge indices or grid_shape must be rejected before int32 narrowing
    with pytest.raises(ValueError, match="out of bounds"):
        decoder.assemble_superlattice_conformal(
            np.zeros((2, 3)), query_card_sha256="a" * 64,
            edges=(np.array([4294967296], dtype=np.int64), np.array([1], dtype=np.int64), None),
            exact_core_evaluator=core_eval, exact_dimer_evaluator=dimer_eval, compute_velocity=False,
        )
    with pytest.raises(ValueError, match="integer"):
        decoder.assemble_superlattice_conformal(
            np.zeros((2, 3)), query_card_sha256="a" * 64,
            edges=(np.array([-0.25]), np.array([1.0]), None),
            exact_core_evaluator=core_eval, exact_dimer_evaluator=dimer_eval, compute_velocity=False,
        )
    with pytest.raises(ValueError, match="integers"):
        decoder.assemble_superlattice_conformal(
            np.zeros((2, 3)), query_card_sha256="a" * 64, grid_shape=(2.5, 1),
            exact_core_evaluator=core_eval, exact_dimer_evaluator=dimer_eval, compute_velocity=False,
        )


def test_conformal_s1_s2_s3_accuracy_and_ood_fallback(trained_decoder):
    decoder, draw = trained_decoder
    _, core_eval, dimer_eval = _linear_oracle_factory()
    rng = np.random.default_rng(88)
    errors = {}
    for label, card, neck_scale in (("S1", "a" * 64, 0.2), ("S2", "a" * 64, 1.8), ("S3", "b" * 64, 0.2)):
        dots = rng.uniform(-0.04, 0.04, (3, 3))
        necks = rng.uniform(-neck_scale, neck_scale, (3, 4))
        if label == "S2":
            necks[1, 0], necks[1, 1:4] = 0.9, np.array([0.8, -0.7, 0.6])
            dots[1, 0] = 0.25
        edges = (np.array([0, 1, 2]), np.array([1, 2, 0]), None)
        out = decoder.assemble_superlattice_conformal(
            dots, query_card_sha256=card, neck_features=necks, edges=edges, exact_core_evaluator=core_eval,
            exact_dimer_evaluator=dimer_eval, compute_velocity=False,
        )
        exact = decoder.assemble_superlattice_conformal(
            dots, query_card_sha256="b" * 64, neck_features=necks, edges=edges, exact_core_evaluator=core_eval,
            exact_dimer_evaluator=dimer_eval, compute_velocity=False,
        )
        got = linalg.eigvalsh(out.assembly.H_csr.toarray())
        ref = linalg.eigvalsh(exact.assembly.H_csr.toarray())
        errors[label] = np.max(np.abs(got - ref))
        assert hermiticity_error(out.assembly.H_csr.toarray()) < 1e-13
        assert trs_error(out.assembly.H_csr.toarray()) < 1e-12
        if label == "S2":
            assert out.gate_stats.n_ood_feature_edge_fallback > 0
            assert out.gate_stats.edge_fallback_rate > 0
        if label == "S3":
            assert out.gate_stats.foreign_card_fallback_rate == 1.0
    assert max(errors.values()) <= 5e-3


def test_material_card_provenance_inas_cdte_and_alloy():
    trained = compute_material_card_sha256(get_material_card("HgTe"))
    for material in ("InAs", "CdTe"):
        assert compute_material_card_sha256(get_material_card(material)) != trained
    params = get_material_card("HgTe").to_dict()
    assert compute_material_card_sha256(params) != compute_material_card_sha256({**params, "core_alloy_cd_frac": 0.2})


def test_active_learning_monotonic_and_oracle_rejection():
    sample, _, _ = _linear_oracle_factory(seed=23)
    rng = np.random.default_rng(107)
    pool = [(rng.uniform(-0.04, 0.04, 3), rng.uniform(-0.04, 0.04, 3), rng.uniform(-0.2, 0.2, 4)) for _ in range(32)]
    validation = [sample(rng.uniform(-0.04, 0.04, 3), rng.uniform(-0.04, 0.04, 3), rng.uniform(-0.2, 0.2, 4)) for _ in range(12)]
    learner = VerifiableOracleActiveLearner(n_initial=6, n_rounds=3, batch_size=4, surrogate_kwargs={"card_sha256": "a" * 64, "use_kv_cache": False})
    result = learner.run(pool, lambda a, b, c: sample(a, b, c), validation)
    curve = result.learning_curve
    assert len(curve) == 4 and curve[-1].n_train > curve[0].n_train
    assert result.oracle_queries_total == 18
    assert np.all(np.diff([r.val_mae_fro_eV for r in curve]) <= 1e-12)
    assert curve[-1].val_mae_fro_eV < curve[0].val_mae_fro_eV
    good = sample(np.zeros(3), np.zeros(3), np.zeros(4))
    bad_h = good.H_dimer.copy(); bad_h[0, 1] += 1e-3
    bad_t = good.H_dimer.copy(); bad_t[0, 0] += 1e-3
    for bad in (bad_h, bad_t):
        sample_bad = DimerTrainingSample(good.dot_p_feat, good.dot_q_feat, good.neck_feat, bad, good.H_mono_p, good.H_mono_q)
        with pytest.raises(ValueError, match="Oracle H_dimer violated"):
            learner._verify_oracle_sample(sample_bad)


def _competition_run(identifier, error=1e-6, reference_s=2.0, verified_s=1.0):
    return {
        "id": identifier, "contract_sha256": "c" * 64, "evidence_sha256": "e" * 64,
        "mechanism": "test", "falsifier": "test",
        "cases": {"locked": {"count_match": True, "ordered_error_eV": error, "residual_eV": 1e-10,
                              "orthogonality": 1e-12, "domain_pass": True, "physics_pass": True,
                              "reference_s": reference_s, "verified_s": verified_s,
                              "reference_memory": 1000, "peak_memory": 500}},
    }


def test_competition_and_honest_breakeven_pruning():
    competition = _load("tests/gate0/gate0/competition.py", "_wo4_test_competition")
    baseline = _competition_run("baseline")
    candidate = _competition_run("candidate")
    assert competition.compare([baseline], budget=4)["action"] == "INDEPENDENT_REVIEW_ONLY"
    assert competition.compare([baseline, candidate], budget=4)["action"] == "ROLL_BACK_AND_REPROPOSE"
    failed = compute_learned_breakeven(cold_investment_s=10, deterministic_per_query_s=1, learned_marginal_per_query_s=0.5, workload_queries=5)
    assert failed.n_break_even_queries == 20 and failed.learned_stage_status == LEARNED_STAGE_PRUNED
    passed = compute_learned_breakeven(cold_investment_s=10, deterministic_per_query_s=1, learned_marginal_per_query_s=0.5, workload_queries=21, competition_action="INDEPENDENT_REVIEW_ONLY")
    assert passed.learned_stage_status == LEARNED_STAGE_ACTIVE
    assert passed.amortized_learned_total_s < passed.deterministic_total_s
    blocked = compute_learned_breakeven(cold_investment_s=1, deterministic_per_query_s=1, learned_marginal_per_query_s=0, workload_queries=100, competition_action="REVISE_BASIS_OR_SOLVER")
    assert blocked.learned_stage_status == LEARNED_STAGE_PRUNED
    no_savings = compute_learned_breakeven(cold_investment_s=1, deterministic_per_query_s=1, learned_marginal_per_query_s=1, workload_queries=100)
    assert no_savings.n_break_even_queries is None and no_savings.learned_stage_status == LEARNED_STAGE_PRUNED


def test_router_default_and_explicit_opt_in(monkeypatch):
    import kane3d.multiscale.lora_dimer_tb as lora
    calls = {"core": 0, "dimer": 0}
    def core(x):
        calls["core"] += 1
        return np.zeros((len(x), 2, 2), complex), None
    def dimer(a, b, c):
        calls["dimer"] += 1
        z = np.zeros((len(a), 2, 2), complex)
        return z, z, z, None, None, None
    monkeypatch.setattr(lora, "make_atomistic_moe_evaluators", lambda **kwargs: (core, dimer))
    class Decoder:
        def assemble_superlattice_conformal(self, dots, **kwargs):
            return SimpleNamespace(assembly=SimpleNamespace(H_csr=sp.eye(2 * len(dots), format="csr"), velocity_csr=None, superlattice=None), gate_stats=SimpleNamespace())
    ctx = SimpleNamespace(n_modes=2, card_sha256="f" * 64, include_velocity=False)
    router = PathP3MultiscaleRouter(ctx, conformal_decoder=Decoder(), enable_learned_surrogate=False)
    first = router.assemble(np.zeros((2, 3)), compute_velocity=False)
    second = router.assemble(np.zeros((2, 3)), compute_velocity=False)
    assert first.executed_route == second.executed_route == "deterministic_multipivot_schur_nsa"
    assert first.learned_stage_status == LEARNED_STAGE_PRUNED and first.conformal_gate_stats is None
    np.testing.assert_array_equal(first.H_csr.toarray(), second.H_csr.toarray())
    opted = router.assemble(np.zeros((2, 3)), enable_learned_override=True)
    assert opted.executed_route == "conformal_speculative_t0_g1" and opted.conformal_gate_stats is not None
    assert calls["core"] >= 2 and calls["dimer"] >= 2
    # Missing hash (explicit None) and unregistered foreign hash must be rejected (zero silent substitution)
    with pytest.raises(ValueError, match="Missing material card provenance"):
        router.assemble(np.zeros((2, 3)), query_card_sha256=None, enable_learned_override=True)
    with pytest.raises(ValueError, match="no registered Oracle context"):
        router.assemble(np.zeros((2, 3)), query_card_sha256="e" * 64, compute_velocity=False)
    # Registered foreign context must dispatch to its own distinct evaluators
    def make_ctx_evals(context, **kwargs):
        val = 0.25 if str(context.card_sha256).startswith("e") else -0.15
        def c_ev(x):
            return np.broadcast_to(val * np.eye(2, dtype=complex), (len(x), 2, 2)).copy(), None
        def d_ev(a, b, c):
            z = np.zeros((len(a), 2, 2), complex)
            return z, z, z, None, None, None
        return c_ev, d_ev
    monkeypatch.setattr(lora, "make_atomistic_moe_evaluators", make_ctx_evals)
    ctx_foreign = SimpleNamespace(n_modes=2, card_sha256="e" * 64, include_velocity=False)
    router2 = PathP3MultiscaleRouter(ctx, foreign_oracle_contexts={"e" * 64: ctx_foreign})
    h_base = router2.assemble(np.zeros((2, 3)), query_card_sha256="f" * 64).H_csr.toarray()
    h_for = router2.assemble(np.zeros((2, 3)), query_card_sha256="e" * 64).H_csr.toarray()
    assert not np.allclose(h_base, h_for)


def test_sparse_uncoupled_complement_intruder_and_material_holdout_physics():
    # Uncoupled sparse complement Kramers doublets (R_P == 0, d == 1e-4 eV) on BOTH
    # negative (-0.0999 eV) AND positive (+0.0999 eV) sides must trigger pole intrusion symmetrically
    D = 20
    for intr_e in (-0.10 + 1e-4, +0.10 - 1e-4, 0.0, +0.24):
        diag = np.repeat(np.linspace(-2.0, 2.0, D // 2), 2)
        diag[:2] = -0.10
        diag[2:4] = 0.10
        diag[10:12] = intr_e
        H_sp = sp.diags(diag.astype(complex), format="csc")
        P_sp = np.eye(D, 4, dtype=complex)
        mp_intr = MultiPivotBorderedSchur(pivots_eV=(-0.10, 0.10), dense_threshold=8).downfold(
            H_sp, P_sp, energy_window_eV=(-0.25, 0.25)
        )
        assert mp_intr.remainder_diagnostic.pole_intrusion_detected is True
        assert not np.isfinite(mp_intr.remainder_diagnostic.remainder_bound_eV)
        from kane3d.multiscale import AtomisticWannierDimerContext
        with pytest.raises(RuntimeError, match="failed certification"):
            AtomisticWannierDimerContext._multipivot_to_schur_result(mp_intr)

    # Sparse single-pivot ResolventNSAOperator above dense_threshold must also reject complement intruders
    diag_nsa = np.repeat(np.linspace(-2.0, 2.0, D // 2), 2)
    diag_nsa[:2] = -0.10
    diag_nsa[2:4] = 0.10
    diag_nsa[10:12] = 0.01  # Intruder doublet inside (-0.25, 0.25)
    H_nsa_sp = sp.diags(diag_nsa.astype(complex), format="csc")
    p_nsa = [np.eye(D, dtype=complex)[:, :2], np.eye(D, dtype=complex)[:, 2:4]]
    nsa_sp_out = ResolventNSAOperator(
        ef_eV=0.0, top_k_sinks=0, pivots_eV=(-0.10,), use_multi_pivot_branch3=False, dense_threshold=8
    ).build_effective_operator(H_nsa_sp, p_nsa, energy_window_eV=(-0.25, 0.25))
    assert nsa_sp_out.remainder_diagnostic.pole_intrusion_detected is True
    assert not np.isfinite(nsa_sp_out.remainder_diagnostic.remainder_bound_eV)

    # 6D Kramers-paired coupled control: remainder bound must use original-projection P coupling (> 0)
    H6 = np.diag([-0.08, -0.08, 0.08, 0.08, 1.50, 1.50]).astype(complex)
    H6[0, 4] = H6[4, 0] = 0.20
    H6[1, 5] = H6[5, 1] = 0.20
    P6 = np.eye(6, 4, dtype=complex)
    mp6 = MultiPivotBorderedSchur(pivots_eV=(-0.05, 0.05), krylov_order=2).downfold(
        H6, P6, energy_window_eV=(-0.20, 0.20)
    )
    assert np.isclose(mp6.remainder_diagnostic.coupling_norm_2_eV, 0.20, atol=1e-12)
    assert mp6.remainder_diagnostic.remainder_bound_eV > 7.5e-5

    # NaN residual and TRS-violating symmetry errors must be rejected by _multipivot_to_schur_result
    import dataclasses as _dc
    mp_nan = _dc.replace(mp6, max_full_residual_eV=float("nan"))
    with pytest.raises(RuntimeError, match="failed certification"):
        AtomisticWannierDimerContext._multipivot_to_schur_result(mp_nan)
    mp_bad_trs = _dc.replace(mp6, final_trs_err=0.18)
    with pytest.raises(RuntimeError, match="failed certification"):
        AtomisticWannierDimerContext._multipivot_to_schur_result(mp_bad_trs)
    ver_nan = verify_multipivot_against_reference(mp_nan, linalg.eigvalsh(H6), energy_window_eV=(-0.20, 0.20))
    assert ver_nan["residual_pass"] is False and ver_nan["within_tolerance"] is False

    # _verify_oracle_sample must reject NaN Hamiltonians
    from kane3d.multiscale import DimerTrainingSample, VerifiableOracleActiveLearner
    nan_h = np.full((8, 8), np.nan, dtype=complex)
    nan_samp = DimerTrainingSample(
        dot_p_feat=np.zeros(3), dot_q_feat=np.zeros(3), neck_feat=np.zeros(4),
        H_dimer=nan_h, H_mono_p=np.zeros((4, 4), complex), H_mono_q=np.zeros((4, 4), complex),
    )
    with pytest.raises(ValueError, match="non-finite"):
        VerifiableOracleActiveLearner(n_modes=4)._verify_oracle_sample(nan_samp)

    # Real AtomisticWannierDimerContext(n_modes=2) must initialize PathP3MultiscaleRouter cleanly
    # AND single-dot deterministic routing with compute_velocity=True must preserve onsite velocities
    real_ctx2 = AtomisticWannierDimerContext(n_modes=2, n_x_per_dot=4, n_xy=2, include_velocity=True, use_multi_pivot_schur=True)
    real_router2 = PathP3MultiscaleRouter(real_ctx2)
    assert real_router2.oracle_context.n_modes == 2
    single_dot_vel = real_router2.assemble(np.array([[0.0, 0.0, 0.02]]), compute_velocity=True)
    assert single_dot_vel.velocity_csr is not None and len(single_dot_vel.velocity_csr) == 3

    # Non-finite NaN/Inf query features (including 5-col unified neck cols on single dot)
    # and inconsistent grid_shape must be rejected by both conformal decoder and router
    with pytest.raises(ValueError, match="finite"):
        real_router2.assemble(np.array([[np.nan, 0.0, 0.0]]), compute_velocity=False)
    with pytest.raises(ValueError, match="finite"):
        real_router2.assemble(np.array([[0.0, 0.0, np.nan, 0.0, 0.02]]), compute_velocity=False)
    with pytest.raises(ValueError, match="grid_shape"):
        real_router2.assemble(np.zeros((2, 3)), grid_shape=(1, 1, 1), compute_velocity=False)

    # Changing material_card alone in _FullSpaceMultiscaleHoldoutSystem must alter H_full physically
    import importlib.util as _ilu
    spec_b = _ilu.spec_from_file_location("_wo4_bench_mod", ROOT / "benchmarks/bench_3d_multiscale_defect.py")
    assert spec_b is not None and spec_b.loader is not None
    mod_b = _ilu.module_from_spec(spec_b)
    spec_b.loader.exec_module(mod_b)
    sys_hgte = mod_b._FullSpaceMultiscaleHoldoutSystem(material_card=get_material_card("HgTe"), n_core_sites=8)
    sys_inas = mod_b._FullSpaceMultiscaleHoldoutSystem(material_card=get_material_card("InAs"), n_core_sites=8)
    H_hg, *_ = sys_hgte.build_full_superlattice_and_patches(np.zeros((3, 3)), np.zeros((3, 4)))
    H_in, *_ = sys_inas.build_full_superlattice_and_patches(np.zeros((3, 3)), np.zeros((3, 4)))
    assert linalg.norm((H_hg - H_in).toarray()) > 0.1


def test_breakeven_json_schema_and_metrics():
    path = ROOT / "benchmarks/results/core_solvers/multiscale_3d_defect_breakeven.json"
    data = json.loads(path.read_text())
    assert data["schema_version"] == "v2.4-wo4-multiscale-t0-breakeven"
    assert data["execution_environment"] == "cpu_deterministic_zero_colab_cu" and data["colab_cu_spent"] == 0
    ctrl = data["strong_necking_gate0_control"]
    assert ctrl["full_dimension"] == 3940 and ctrl["active_modes_m"] == 16
    assert ctrl["reference_window_count"] == ctrl["multi_pivot_bordered_schur"]["window_count"] == 12
    assert ctrl["single_pivot_valence_control"]["window_count"] == 14
    assert ctrl["single_pivot_valence_control"]["opposite_conduction_edge_err_meV"] > 140
    assert ctrl["multi_pivot_bordered_schur"]["max_ordered_error_meV"] < 1
    assert ctrl["multi_pivot_bordered_schur"]["contracted_16x16_max_ordered_error_meV"] < 1
    g0c = data["gate0c_multiscale_competition_and_pruning"]
    for label in ("S1_ID", "S2_OOD_STRONG_NECK", "S3_FOREIGN_CARD"):
        for family in ("deterministic_multipivot_schur_nsa", "learned_t0_g1_g3_cold_charged"):
            case = g0c[family]["holdouts"][label]
            assert case["count_match"] and case["physics_pass"] and case["domain_pass"]
            assert case["max_ordered_error_meV" if family.startswith("deterministic") else "full_3d_max_ordered_error_meV"] < 5
    assert g0c["learned_stage_status"] == LEARNED_STAGE_PRUNED
    assert g0c["breakeven_mixed_holdout_workload"]["learned_stage_status"] == LEARNED_STAGE_PRUNED
    assert g0c["production_router_default"]["executed_route"] == "deterministic_multipivot_schur_nsa"
    assert g0c["deterministic_multipivot_schur_nsa"]["gate0c_standalone_result"]["action"] == "INDEPENDENT_REVIEW_ONLY"
    audit = data["poisson_3d_dirichlet_z_backend_audit"]
    for key in ("fft_dirichlet_z_use_gpu_true", "variable_eps_dirichlet_z_use_gpu_true"):
        assert audit[key]["executed_backend"] == "cpu" and audit[key]["cpu_fallback"] is True
    assert audit["scf_dirichlet_z_use_gpu_true"]["executed_backend"] == "cpu"


def _assert_backend(info, requested_gpu):
    assert info["executed_backend"] == "cpu" and info["boundary_condition"] == "dirichlet_z"
    assert info["cpu_fallback"] is requested_gpu
    assert info["requested_backend"] == ("gpu_cupy" if requested_gpu else "cpu")


def _assert_harmonic_dirichlet(phi, v_bot, v_top, tol=1e-10):
    # Cell-centred FV/DST values extrapolate exactly to the two boundary planes.
    np.testing.assert_allclose(1.5 * phi[..., 0] - 0.5 * phi[..., 1], v_bot, atol=tol)
    np.testing.assert_allclose(1.5 * phi[..., -1] - 0.5 * phi[..., -2], v_top, atol=tol)
    z = (np.arange(phi.shape[-1]) + 0.5) / phi.shape[-1]
    np.testing.assert_allclose(phi, np.broadcast_to((v_bot + (v_top - v_bot) * z)[None, None, :], phi.shape), atol=tol)


def test_dst_idst_parity_and_poisson_backends():
    rng = np.random.default_rng(1337)
    rho = rng.normal(0, 1e-3, (8, 8, 10))
    kappa = 8 + 4 * np.sin(np.linspace(0, np.pi, 10))[None, None, :] * np.ones(rho.shape)
    rhs = np.fft.rfft2(rho, axes=(0, 1))
    for xp in (np,):
        got = _dst2_ortho_xp(rhs, axis=2, xp=xp)
        ref = sp_fft.dst(rhs.real, type=2, axis=2, norm="ortho") + 1j * sp_fft.dst(rhs.imag, type=2, axis=2, norm="ortho")
        assert np.max(np.abs(got - ref)) < 1e-10
        inv = _idst2_ortho_xp(got, axis=2, xp=xp)
        inv_ref = sp_fft.idst(ref.real, type=2, axis=2, norm="ortho") + 1j * sp_fft.idst(ref.imag, type=2, axis=2, norm="ortho")
        assert np.max(np.abs(inv - inv_ref)) < 1e-10 and np.max(np.abs(inv - rhs)) < 1e-10
    outputs = {}
    for gpu in (False, True):
        phi, info = solve_poisson_3d_fft(rho, 2.5, 10., bc="dirichlet_z", phi_z_bc_V=(-0.15, 0.25), use_gpu=gpu, return_info=True)
        _assert_backend(info, gpu); assert info["converged"]
        var, var_info = solve_poisson_3d_variable_eps(rho, 2.5, kappa, bc="dirichlet_z", phi_z_bc_V=(-0.15, 0.25), use_gpu=gpu, return_info=True)
        _assert_backend(var_info, gpu); assert var_info["converged"] and var_info["rel_residual"] < 1e-10
        outputs[gpu] = (phi, var)
    np.testing.assert_allclose(outputs[False][0], outputs[True][0], atol=1e-14)
    np.testing.assert_allclose(outputs[False][1], outputs[True][1], atol=1e-14)
    # Independent harmonic manufactured solution: Gauss residual and both exact boundaries.
    zero = np.zeros_like(rho)
    for gpu in (False, True):
        phi, info = solve_poisson_3d_fft(zero, 2.5, bc="dirichlet_z", phi_z_bc_V=(-0.2, 0.3), use_gpu=gpu, return_info=True)
        _assert_harmonic_dirichlet(phi, -0.2, 0.3)
        var, info = solve_poisson_3d_variable_eps(zero, 2.5, np.full_like(rho, 10.), bc="dirichlet_z", phi_z_bc_V=(-0.2, 0.3), use_gpu=gpu, return_info=True)
        _assert_harmonic_dirichlet(var, -0.2, 0.3)


def test_self_consistent_backend_and_harmonic_gauss_residual(monkeypatch):
    # Force honest CPU fallback even on a CUDA-capable host.
    import kane3d.electrostatics.poisson_3d as poisson
    monkeypatch.setattr(poisson, "_try_import_cupy", lambda: None)
    shape = (3, 3, 4)
    H = sp.diags(10.0 + np.arange(np.prod(shape)) * 0.01, format="csr")
    for gpu in (False, True):
        result = solve_self_consistent_poisson_schrodinger(
            H, shape, 4.0, kappa=10., bc="dirichlet_z", phi_z_bc_V=(-0.08, 0.08),
            doping_cm3=0., ef_eV=0., fix_ef=True, n_orb_per_dot=1, n_val_per_dot=0,
            use_gpu=gpu, max_iter=8, method="exact",
        )
        assert result.converged
        assert result.executed_backend == "cpu" and result.cpu_fallback is gpu
        assert result.boundary_condition == "dirichlet_z"
        assert result.diagnostics["poisson_executed_backend"] == "cpu"
        assert result.diagnostics["quantum_executed_backend"] == "cpu"
        _assert_harmonic_dirichlet(np.asarray(result.phi_V), -0.08, 0.08, tol=2e-6)
        # Zero-charge manufactured solution has zero discrete Gauss residual.
        assert np.max(np.abs(result.n_electron_cm3)) < 1e-140 and np.max(np.abs(result.p_hole_cm3)) < 1e-140


def test_file_has_no_embargo_markers():
    text = Path(__file__).read_text()
    for pattern in (r"\b#?G[1-9]\d?[A-D]\b", r"\b202[5-9]\s*[-–—]\s*P\s*\d+\b", r"\b202[5-9]\s*[-–— ]+\s*NSFC\b", r"\bMF[-_ ]?\d{2}\b"):
        assert re.search(pattern, text) is None
