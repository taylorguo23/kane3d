"""Unit and integration tests for Path A Quantum-Anomaly Explorer & Bare-Primitive MDL Distiller."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kane3d.discovery.audit.ast_and_param_veto import (
    audit_column_config,
    audit_mdl_law,
    audit_oracle_comparison_result,
    scan_embargo_and_quarantine_text,
)
from kane3d.discovery.hunter import (
    DIM_E,
    DIM_L,
    DIM_ONE,
    AnomalyExplorer,
    AntiCheatMacroViolationError,
    BarePrimitiveMDLDistiller,
    DimensionalMismatchError,
    compute_multiscale_closure_residual,
    default_feature_catalog,
    distill_mdl_laws,
    evaluate_node,
    extract_typed_features,
    make_const,
    make_op,
    make_var,
    parse_and_verify_bare_expression,
    partition_train_and_ood_holdout,
    verify_physical_boundary_limits,
)
from kane3d.discovery.oracle import evaluate_oracle_comparison
from kane3d.discovery.runner.checkpoint import AtomicGenerationCheckpoint
from kane3d.discovery.schemas import (
    ALLOWED_BARE_PRIMITIVES,
    BANNED_AST_MACROS,
    ColumnDisorderConfig,
    OracleComparisonResult,
)


def _fast_synthetic_oracle(cfg: ColumnDisorderConfig, tier: str = "cpu-ci") -> OracleComparisonResult:
    """Fast deterministic analytical test oracle obeying <1e-12 conservation gates for rapid CI unit tests."""
    nr = float(cfg.neck_ratio)
    p_int = float(cfg.p_intact)
    t_neck = 0.08 * ((nr / 0.50) ** 2) * p_int
    w_band = 4.0 * t_neck
    kt = 8.617333262145e-5 * float(cfg.temperature_K)
    sig = float(cfg.sigma_e_eV)
    pi_dis = sig / max(w_band, 1.0e-6)
    pi_pol = 2.0 * float(cfg.polaron_reorg_eV) / max(w_band, 1.0e-6)
    n_dots = float(cfg.nx * cfg.ny * cfg.lz)
    rank_m = int(cfg.collective_boson_rank_m)
    n_coh = 1.0 + 0.65 * n_dots * (rank_m / (1.0 + rank_m + pi_dis)) if rank_m > 0 else 1.0
    pi_coop = (n_coh * 0.004 * rank_m) / max(kt + 0.25 * sig, 1.0e-5)

    g_c = max(1.0e-9, 0.12 * (t_neck / max(kt + sig, 1.0e-4)) * (p_int ** 2))
    if int(cfg.biplane_step_parity) == 1 and cfg.material in ("PbSe", "PbS"):
        # Zone A2 destructive multi-valley Fano antiresonance
        g_q = g_c / (1.0 + 28.0 * (w_band / max(kt + sig, 1.0e-4)))
        f_q, f_c = 0.96, 0.35
    else:
        # Zone A1 Kramers / resonant throat-trap bridge enhancement
        bridge_gain = 1.0 + 35.0 * float(cfg.throat_trap_fraction) * (w_band / max(kt + sig, 1.0e-4))
        g_q = g_c * bridge_gain
        f_q, f_c = 0.28, 0.92

    a_c = 1.0 * n_dots
    a_q = a_c * (1.0 + pi_coop / (1.0 + 0.2 * pi_dis))
    auger_supp = 1.0 + 24.0 * (w_band / max(kt + sig, 1.0e-4))
    ratio_g = g_q / max(g_c, 1.0e-30)
    j_anom = max(
        abs(g_q - g_c) / max(min(g_q, g_c), 1.0e-12),
        abs(a_q - a_c) / max(min(a_q, a_c), 1.0e-9),
    )

    return OracleComparisonResult(
        config=cfg,
        tier=tier,
        precision_policy="c64_f64_accum",
        quantum_conductance_G0=g_q,
        quantum_j_dark_A_cm2=g_q * 1.0e-2,
        quantum_fano_factor=f_q,
        quantum_absorption_int=a_q,
        classical_conductance_G0=g_c,
        classical_j_dark_A_cm2=g_c * 1.0e-2,
        classical_fano_factor=f_c,
        classical_absorption_int=a_c,
        conductance_ratio_q_over_c=ratio_g,
        fano_divergence=abs(f_q - f_c),
        j_anomaly_score=j_anom,
        stiff_pi={
            "Pi_dis": pi_dis,
            "Pi_pol": pi_pol,
            "Pi_C": 0.04 / max(w_band, 1.0e-5),
            "Pi_coop": pi_coop,
            "Pi_loss": 0.05 / max(pi_coop, 1.0e-3),
            "Pi_perc": (p_int - 0.5) * (cfg.lz ** 0.75),
            "Pi_shunt": float(cfg.throat_trap_fraction + cfg.unpassivated_surface_fraction),
        },
        unitarity_residual=1.0e-14,
        hermiticity_residual=1.0e-15,
        kirchhoff_current_residual=1.0e-14,
        monomer_limit_residual=1.0e-15,
        extra_observables={
            "n_coh": n_coh,
            "eta_superradiant": 1.0 + 4.0 * pi_coop,
            "auger_suppression_ratio_c_over_q": auger_supp,
            "miniband_width_1se_eV": w_band,
        },
    )


def test_strict_anti_cheat_macro_and_fitted_float_veto() -> None:
    """Every banned textbook macro, fitted float constant, and >15-node bloat must fail closed."""
    for macro in BANNED_AST_MACROS:
        with pytest.raises(AntiCheatMacroViolationError):
            parse_and_verify_bare_expression(f"{macro}(Pi_dis)")

    # Fitted real-valued magic constants are strictly vetoed
    with pytest.raises(AntiCheatMacroViolationError):
        parse_and_verify_bare_expression("add(1.3742, Pi_dis)")

    # Non-bare mathematical function names are strictly vetoed
    with pytest.raises(AntiCheatMacroViolationError):
        parse_and_verify_bare_expression("tanh(Pi_dis)")

    # > 15 primitive bloat is strictly vetoed
    bloated = "Pi_dis"
    for _ in range(16):
        bloated = f"add(1, {bloated})"
    with pytest.raises(AntiCheatMacroViolationError):
        parse_and_verify_bare_expression(bloated)


def test_dimensional_type_algebra_and_moment_primitives() -> None:
    """Verify exact [1], [E], [L], [T] typing across add, div, exp, log, sqrt, mean, var, quantile."""
    # Adding mismatched units [E] + [L] or [E] + [1] must raise DimensionalMismatchError
    with pytest.raises(DimensionalMismatchError):
        parse_and_verify_bare_expression("add(kT_eV, dot_diameter_nm)")
    with pytest.raises(DimensionalMismatchError):
        parse_and_verify_bare_expression("add(W_eV, Pi_dis)")

    # Transcendental exp / log require dimensionless [1] argument
    with pytest.raises(DimensionalMismatchError):
        parse_and_verify_bare_expression("exp(kT_eV)")
    with pytest.raises(DimensionalMismatchError):
        parse_and_verify_bare_expression("log(dot_diameter_nm)")

    # sqrt([E]) has fractional half-power and must be rejected
    with pytest.raises(DimensionalMismatchError):
        parse_and_verify_bare_expression("sqrt(kT_eV)")

    # Valid composite dimensional reductions:
    # 1) sqrt(var([E])) -> sqrt([E^2]) -> [E]
    node_std_e = parse_and_verify_bare_expression(
        "sqrt(var(delta_E_saddle_eV))",
        expected_dimension="[E]",
    )
    assert node_std_e.dimension == DIM_E

    # 2) quantile([E], [1]) / ([E] + [E]) -> [1]
    node_ratio = parse_and_verify_bare_expression(
        "div(quantile(delta_E_saddle_eV, div(1, 2)), add(kT_eV, sigma_e_eV))",
        expected_dimension="[1]",
    )
    assert node_ratio.dimension == DIM_ONE
    assert set(node_ratio.primitives_used()).issubset(set(ALLOWED_BARE_PRIMITIVES))

    # 3) Length expression [L]
    node_len = parse_and_verify_bare_expression(
        "add(d_neck_nm, mul(neck_ratio, dot_diameter_nm))",
        expected_dimension="[L]",
    )
    assert node_len.dimension == DIM_L


def test_multiscale_closure_and_boundary_limits() -> None:
    """Verify 2x step-b == step-b^2 renormalization semigroup closure and single-emitter limits."""
    cat = default_feature_catalog()
    p_var = make_var("p_intact", cat)
    two = make_const(2)
    four = make_op("add", two, two)

    two_step_rg = make_op("scale_step", make_op("scale_step", p_var, two), two)
    direct_b2_rg = make_op("scale_step", p_var, four)

    cfg = ColumnDisorderConfig(
        material="CsPbBr3",
        nx=2,
        ny=2,
        lz=8,
        dot_diameter_nm=9.0,
        neck_ratio=0.40,
        sigma_e_eV=0.015,
        p_intact=0.85,
        polaron_reorg_eV=0.030,
        collective_boson_rank_m=3,
        seed=11,
    )
    row = extract_typed_features(_fast_synthetic_oracle(cfg))
    val_2x = float(evaluate_node(two_step_rg, row))
    val_b2 = float(evaluate_node(direct_b2_rg, row))
    assert abs(val_2x - val_b2) < 1.0e-14

    # Valid Zone A4 superabsorption law: 1 + Pi_coop / (1 + Pi_dis) -> 1 when Pi_coop -> 0
    valid_a4 = parse_and_verify_bare_expression("add(1, div(Pi_coop, add(1, Pi_dis)))")
    ok_valid, reasons_valid = verify_physical_boundary_limits(
        valid_a4,
        [row],
        zone="A4",
        target_observable="absorption_ratio_q_over_c",
    )
    assert ok_valid, f"Unexpected boundary failure: {reasons_valid}"
    assert compute_multiscale_closure_residual(valid_a4, [row]) < 1.0e-12

    # Invalid Zone A4 law that vanishes instead of approaching 1 at Pi_coop -> 0 must be rejected
    bad_a4 = parse_and_verify_bare_expression("div(Pi_coop, add(1, Pi_dis))")
    ok_bad, _ = verify_physical_boundary_limits(
        bad_a4,
        [row],
        zone="A4",
        target_observable="absorption_ratio_q_over_c",
    )
    assert not ok_bad


def test_explorer_checkpoint_resume_bit_identical(tmp_path: Path) -> None:
    """Interrupting mid-sweep and resuming from `.ckpt.npz` must produce bit-identical state & history."""
    ckpt_path = tmp_path / "zone_A2_resume.ckpt.npz"

    # 1. Full uninterrupted 3-generation sweep
    exp_full = AnomalyExplorer(
        zone="A2",
        tier="cpu-ci",
        oracle_fn=_fast_synthetic_oracle,
        population_size=6,
        base_seed=20261222,
    )
    full_history = exp_full.run(n_generations=3)

    # 2. Interrupted sweep after generation 1, saved to atomic .ckpt.npz
    exp_part1 = AnomalyExplorer(
        zone="A2",
        tier="cpu-ci",
        oracle_fn=_fast_synthetic_oracle,
        population_size=6,
        base_seed=20261222,
    )
    part1_history = exp_part1.run(
        n_generations=3,
        ckpt_path=ckpt_path,
        resume=False,
        interrupt_after_generation=1,
    )
    assert len(part1_history) == 6
    assert ckpt_path.exists()

    # Confirm AtomicGenerationCheckpoint loads with allow_pickle=False
    ckpt_reader = AtomicGenerationCheckpoint(
        ckpt_path,
        spec_sha256="dummy",
    )
    with np.load(ckpt_path, allow_pickle=False) as raw_npz:
        assert "cma_mean" in raw_npz.files
        assert "cma_cov" in raw_npz.files
    _ = ckpt_reader

    # 3. Resume from .ckpt.npz in a fresh explorer instance to generation 3
    exp_resumed = AnomalyExplorer(
        zone="A2",
        tier="cpu-ci",
        oracle_fn=_fast_synthetic_oracle,
        population_size=6,
        base_seed=20261222,
    )
    resumed_history = exp_resumed.run(
        n_generations=3,
        ckpt_path=ckpt_path,
        resume=True,
    )

    assert len(resumed_history) == len(full_history) == 18
    for r_full, r_res in zip(full_history, resumed_history):
        assert r_full.to_dict() == r_res.to_dict()

    for key, arr_full in exp_full.to_checkpoint_arrays().items():
        arr_res = exp_resumed.to_checkpoint_arrays()[key]
        assert np.array_equal(arr_full, arr_res), f"Checkpoint state drift in {key}"


def test_seeded_proposals_ignore_eigenvector_sign_and_degenerate_basis(monkeypatch):
    explorer = AnomalyExplorer(
        zone="A2", tier="cpu-ci", oracle_fn=_fast_synthetic_oracle,
        population_size=5, base_seed=20261222,
    )
    explorer.step_generation()
    # A repeated eigenvalue admits infinitely many valid orthonormal bases.
    n = explorer.cma_cov.shape[0]
    explorer.cma_cov = np.diag([0.75, 0.75, *np.linspace(1.0, 2.0, n - 2)])
    expected = explorer._propose_generation_latents(1)
    original = np.linalg.eigh

    def alternate_basis(matrix):
        values, vectors = original(matrix)
        if matrix.shape == (n, n):
            vectors[:, :2] = vectors[:, :2] @ np.array([[0.6, -0.8], [0.8, 0.6]])
            vectors[:, -1] *= -1.0
        return values, vectors

    monkeypatch.setattr(np.linalg, "eigh", alternate_basis)
    np.testing.assert_allclose(explorer._propose_generation_latents(1), expected, rtol=0, atol=1e-13)


def test_legacy_checkpoint_keeps_original_sampling_convention():
    explorer = AnomalyExplorer(zone="A2", tier="cpu-ci", oracle_fn=_fast_synthetic_oracle)
    state = explorer.to_checkpoint_arrays()
    assert state.pop("cma_sampler_version").item() == 2
    explorer.load_checkpoint_arrays(state)
    assert explorer.to_checkpoint_arrays()["cma_sampler_version"].item() == 1
    with pytest.raises(ValueError, match="sampler version"):
        explorer.load_checkpoint_arrays({**state, "cma_sampler_version": np.array([99])})


def test_a2_narrow_beam_recovers_a_valid_seed_without_holdout_selection(monkeypatch):
    """Reduced Windows regression with one large suppression outlier."""
    from kane3d.discovery.hunter.mdl_distiller import ZONE_CANDIDATE_VARIABLES

    monkeypatch.setitem(ZONE_CANDIDATE_VARIABLES, "A2", ("neck_ratio",))
    samples = [
        (0.55887, 8.755), (0.63388, 3.477), (0.46499, 4.757),
        (0.58202, 1.607), (0.41699, 266.020), (0.56170, 1.973),
    ]
    train = []
    for neck, suppression in samples:
        cfg = ColumnDisorderConfig("PbSe", 2, 2, 8, 6.0, neck, 0.02, 0.95)
        row = _fast_synthetic_oracle(cfg)
        row.quantum_conductance_G0 = 1.0
        row.classical_conductance_G0 = suppression
        train.append(row)
    distiller = BarePrimitiveMDLDistiller(beam_width_per_dim=4, evolutionary_generations=0)
    holdout = [
        _fast_synthetic_oracle(ColumnDisorderConfig(
            "PbS", 2, 2, 10, 6.0, neck, 0.02, 0.95, biplane_step_parity=1,
        ))
        for neck in (0.34, 0.39, 0.56, 0.63)
    ]
    law = distiller.distill_zone_law("A2", train, holdout[:2])
    swapped = distiller.distill_zone_law("A2", train, holdout[-2:])
    assert law.expression_str == swapped.expression_str
    assert law.ood_median_rel_err != swapped.ood_median_rel_err
    assert law.train_r2_log >= 0.0
    assert law.macro_free_verified and law.multiscale_closure_residual <= 1e-9


def test_live_oracle_anomaly_discovery_and_mdl_audit_compliance() -> None:
    """End-to-end integration against live `@quantum-oracle` and `@lit-auditor` veto checks."""
    # Explore Zone A2 (PbSe / PbS step-parity Fano antiresonance) on live Quantum vs Classical Oracle
    exp_a2 = AnomalyExplorer(
        zone="A2",
        tier="cpu-ci",
        oracle_fn=evaluate_oracle_comparison,
        population_size=5,
        base_seed=20261222,
        respect_tier_shape=False,
        max_column_shape_override=(2, 2, 10),
    )
    results_a2 = exp_a2.run(n_generations=2)
    assert len(results_a2) == 10

    # Every proposed ColumnDisorderConfig must obey zero-fit literature envelopes
    for res in results_a2:
        cfg_verdict = audit_column_config(res.config)
        assert cfg_verdict.passed, f"Config out of zero-fit bounds: {cfg_verdict.violations}"

    passing_results = [r for r in results_a2 if audit_oracle_comparison_result(r).passed]
    assert passing_results, "Expected passing <1e-10 conservation-gate results from live oracle"
    best_a2 = max(passing_results, key=lambda r: r.j_anomaly_score)
    assert best_a2.j_anomaly_score > 10.0, (
        f"Expected >10x quantum-vs-classical divergence in Zone A2, got {best_a2.j_anomaly_score:.3f}"
    )

    # Distill macro-free bare-primitive MDL law with OOD card_sha256 holdout (PbSe vs PbS)
    train_set, holdout_set = partition_train_and_ood_holdout(passing_results)
    distiller = BarePrimitiveMDLDistiller(seed=20261222, evolutionary_generations=10, population_size=24)
    law_a2 = distiller.distill_zone_law(
        zone="A2",
        train_results=train_set,
        holdout_results=holdout_set,
    )

    law_verdict = audit_mdl_law(law_a2)
    assert law_verdict.passed, f"MDL law failed @lit-auditor veto check: {law_verdict.violations}"
    assert 1 <= law_a2.primitive_count <= 15
    assert law_a2.macro_free_verified is True
    assert law_a2.multiscale_closure_residual < 1.0e-9
    assert len(law_a2.breakdown_boundaries) >= 2

    # Verify top-level batch distiller entrypoint consumed by scripts/run_neoai_campaign.py
    batch_laws = distill_mdl_laws([r.to_dict() for r in passing_results], seed=20261222)
    assert len(batch_laws) >= 1
    assert all(audit_mdl_law(lw).passed for lw in batch_laws)


def test_owned_files_embargo_clean() -> None:
    """Ensure zero embargoed or quarantined identifiers appear in owned hunter files."""
    repo_root = Path(__file__).resolve().parents[1]
    owned_paths = [
        repo_root / "src" / "kane3d" / "discovery" / "hunter" / "__init__.py",
        repo_root / "src" / "kane3d" / "discovery" / "hunter" / "explorer.py",
        repo_root / "src" / "kane3d" / "discovery" / "hunter" / "mdl_distiller.py",
        repo_root / "tests" / "test_discovery_hunter_and_mdl.py",
    ]
    artifact_json = repo_root / "artifacts" / "path_a_anomalies_and_mdl_laws.json"
    if artifact_json.exists():
        owned_paths.append(artifact_json)

    for p in owned_paths:
        verdict = scan_embargo_and_quarantine_text(p.read_text(encoding="utf-8"), source_label=str(p))
        assert verdict.passed, f"Embargo scan violation in {p}: {verdict.violations}"


def test_seed_pool_enumerates_bare_self_products_for_quadratic_cooperative_scaling() -> None:
    """Bottom-up seed synthesis must include i == j self-products mul(x, x) and add(1, mul(x, x))."""
    cfg_base = ColumnDisorderConfig(
        material="CsPbBr3",
        nx=2,
        ny=2,
        lz=8,
        dot_diameter_nm=10.5,
        neck_ratio=0.34,
        sigma_e_eV=0.022,
        p_intact=0.92,
        polaron_reorg_eV=0.055,
        collective_boson_rank_m=4,
        seed=17,
    )
    train_res = []
    holdout_res = []
    for lz_v in (6, 8, 12, 16, 20):
        for rank_m in (0, 2, 4, 6):
            c_pt = ColumnDisorderConfig(**{**cfg_base.to_dict(), "lz": lz_v, "collective_boson_rank_m": rank_m})
            r_pt = _fast_synthetic_oracle(c_pt)
            pi_coop = 0.0 if rank_m == 0 else (0.55 * rank_m * ((lz_v / 6.0) ** 0.65))
            r_pt.stiff_pi["Pi_coop"] = pi_coop
            r_pt.classical_absorption_int = 1.0
            r_pt.quantum_absorption_int = min(24.0, 1.0 + pi_coop * pi_coop)
            if lz_v < 20:
                train_res.append(r_pt)
            else:
                holdout_res.append(r_pt)

    distiller = BarePrimitiveMDLDistiller(seed=20262270, evolutionary_generations=6, population_size=32)
    law = distiller.distill_zone_law("A4", train_res, holdout_res)
    assert audit_mdl_law(law, require_ood_predictive=True).passed
    assert law.ood_holdout_r2_log >= 0.50
    assert law.ood_median_rel_err <= 0.50

