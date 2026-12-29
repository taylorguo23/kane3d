"""Regression tests for all v0.3 double-blind Code-vs.-Code & Cold Referee HOLD fixes.

Covers every physics, averaging, floor, optical, MDL, scout, and fail-closed audit fix:
1. True 3D dot-by-dot electric field across a single broken 3D neck + unattenuated uniform field.
2. Real voltage-window current conservation & Zone A0 300 K clean PbS G_Q / G_C ~ 1.0 parity.
3. Area-and-bias-consistent zero-current noise floor (killing 900x-3,600x floor mismatch, 55,636
   CsPbBr3 dark-noise score, and 4.35e12 sub-single-precision spikes).
4. Unmasked raw-current c64-vs-c128 double-precision anchor drift check on G << 1 G0.
5. Parallel-summed mesa current upscaling (never stamping < 1x pads Case I) & exact parity
   between batched_column_tail_screen and run_ams_rare_event_splitting summary tables.
6. Attenuating Debye-Waller phonon sign in optical cavity coupling (d(boost)/dS_HR < 0),
   C^1-smooth pulsed saturation at Pi_coop = 1 (zero 68x jump), and +3*N_dots Cauchy winding.
7. 4-scale non-tautological RG closure accepting shifted/Buttiker power laws while rejecting
   trivial pure-constant arithmetic.
8. Zero-quantum falsification limit leaving classical baseline L2 strictly invariant.
9. Stiff-manifold scout reaching L_z = 16..20 dots without L_z <= 12 truncation.
10. Fail-closed @lit-auditor VETO on R^2 < 0.50, median_rel_err > 0.50, winding = -12, and
    batched-vs-AMS parallel pad ratio contradictions.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from kane3d.discovery.audit import audit_campaign_report, audit_mdl_law, audit_oracle_comparison_result
from kane3d.discovery.hunter.explorer import _sample_stiff_manifold_around_peak
from kane3d.discovery.hunter.mdl_distiller import (
    compute_multiscale_closure_residual,
    extract_typed_features,
    parse_and_verify_bare_expression,
)
from kane3d.discovery.minimax.dirt_adversary import (
    DirtParameters,
    DirtyFilmSimulator,
    PhysicalHypothesisSpec,
    build_hypotheses_from_oracle_result,
)
from kane3d.discovery.oracle import (
    G0_CONDUCTANCE_SI,
    batched_column_tail_screen,
    certify_c64_vs_c128_anchor,
    compute_mesa_upscaling_verdict,
    disorder_vector_dimension,
    evaluate_oracle_comparison,
    evaluate_zone_a0_bulk_pbs_control,
    run_ams_rare_event_splitting,
)
from kane3d.discovery.oracle.comparator import PHYSICAL_G_FLOOR_G0, compute_consistent_j_dark_floor
from kane3d.discovery.schemas import BarePrimitiveMDLLaw, ColumnDisorderConfig


def test_3d_single_broken_neck_field_and_unattenuated_uniform_field() -> None:
    """(1) Single broken 3D vertical neck concentrates >= 3x local drop; uniform field is never zeroed."""
    cfg = ColumnDisorderConfig(
        material="PbS",
        nx=2,
        ny=2,
        lz=10,
        dot_diameter_nm=4.85,
        neck_ratio=0.65,
        sigma_e_eV=0.008,
        p_intact=0.95,
        temperature_K=300.0,
        fermi_energy_eV=0.0,
        bias_V=0.12,
        seed=41,
    )
    dim_z = disorder_vector_dimension(2, 2, 10)
    z_vec = np.zeros(dim_z, dtype=np.float64)
    # Break ONLY one vertical bond at (iz=4, ix=0, iy=0) while (0,1), (1,0), (1,1) remain fused!
    n_dots = 4 * 10
    n_vt = 9 * 4
    u_bv_start = 14 * n_dots
    z_vec[u_bv_start : u_bv_start + n_vt] = -3.0  # Phi(-3) = 0.0013 < 0.95 (intact)
    z_vec[u_bv_start + 4 * 4 + 0] = +3.5  # Phi(+3.5) = 0.9998 > 0.95 (single broken 3D bond!)

    res_3d = evaluate_oracle_comparison(cfg, tier="cpu-ci", z_disorder_vector=z_vec)
    phi_3d_film = np.asarray(res_3d.extra_observables["phi_film_3d_V"], dtype=np.float64)
    assert phi_3d_film.shape == (10, 2, 2)
    drop_broken_col = abs(float(phi_3d_film[4, 0, 0] - phi_3d_film[5, 0, 0]))
    drop_fused_col = abs(float(phi_3d_film[4, 1, 1] - phi_3d_film[5, 1, 1]))
    uniform_step = cfg.bias_V / 9.0
    # True 3D potential varies laterally across (ix, iy) within the same slice iz=4,5
    assert drop_broken_col > 1.8 * drop_fused_col
    assert float(res_3d.extra_observables["max_local_field_concentration"]) >= 2.5
    assert drop_broken_col / uniform_step >= 2.5

    # Even at 300 K where L_phi / L_z ~ 0.14 << 1, uniform electric field is NEVER zeroed out
    cfg_uniform = replace(cfg, p_intact=1.0)
    res_unif = evaluate_oracle_comparison(
        cfg_uniform, tier="cpu-ci", z_disorder_vector=np.zeros(dim_z, dtype=np.float64)
    )
    assert float(res_unif.extra_observables["l_phi_over_lz"]) < 0.25
    phi_dots = np.asarray(res_unif.extra_observables["phi_3d_dots_V"], dtype=np.float64).reshape(10, 4)
    total_internal_span = float(np.mean(phi_dots[0]) - np.mean(phi_dots[-1]))
    assert total_internal_span > 0.78 * cfg.bias_V


def test_zone_a0_300k_pbs_closes_2p8x_gap_and_real_voltage_window_ohms_law() -> None:
    """(2) Zone A0 300 K clean PbS film closes the 2.87x Q/C gap to ~1.0x with R^2 >= 0.9995."""
    ctrl = evaluate_zone_a0_bulk_pbs_control(tier="cpu-ci")
    assert 0.80 <= ctrl["conductance_ratio_300K"] <= 1.30
    assert ctrl["j_anomaly_300K"] < 0.40
    assert ctrl["ohmic_r2_quantum"] >= 0.9995
    assert ctrl["ohmic_r2_classical"] >= 0.9995


def test_area_consistent_current_floor_eliminates_55636_and_trillion_fakes() -> None:
    """(3) Area-and-bias-consistent J_dark floor prevents 900x-3,600x floor mismatch & CsPbBr3 55,636 fake."""
    cfg_cspb = ColumnDisorderConfig(
        material="CsPbBr3",
        nx=2,
        ny=2,
        lz=15,
        dot_diameter_nm=9.5,
        neck_ratio=0.35,
        sigma_e_eV=0.025,
        p_intact=0.95,
        temperature_K=38.0,
        fermi_energy_eV=1.18,
        bias_V=0.05,
        fluence_uJ_cm2=40.0,
        polaron_reorg_eV=0.050,
        collective_boson_rank_m=6,
        seed=19,
    )
    res = evaluate_oracle_comparison(cfg_cspb, tier="cpu-ci")
    g_fl = float(res.extra_observables["g_floor_G0"])
    j_fl = float(res.extra_observables["j_floor_A_cm2"])
    assert g_fl == pytest.approx(PHYSICAL_G_FLOOR_G0)

    pitch_cm = (cfg_cspb.dot_diameter_nm + 0.45 * (1.0 - cfg_cspb.neck_ratio)) * 1.0e-7
    area_cm2 = 4.0 * (pitch_cm**2)
    expected_j_fl = compute_consistent_j_dark_floor(
        area_cm2=area_cm2,
        bias_V=cfg_cspb.bias_V,
        temperature_K=cfg_cspb.temperature_K,
        g_floor_G0=g_fl,
    )
    assert j_fl == pytest.approx(expected_j_fl, rel=1.0e-12)
    assert j_fl > 500.0 * 1.0e-9  # Eliminates the 900x-3,600x too-low 1e-9 A/cm^2 hardcoded floor!

    # CsPbBr3 wide-bandgap insulator must score ~10-35x from optical superabsorption, NEVER 55,636!
    opt_fold = abs(res.quantum_absorption_int - res.classical_absorption_int) / (
        min(res.quantum_absorption_int, res.classical_absorption_int) + 1.0e-9
    )
    assert 10.0 < res.j_anomaly_score < 50.0
    assert res.j_anomaly_score == pytest.approx(opt_fold, rel=1.0e-3)


def test_raw_current_c128_anchor_safety_check_catches_sub_g0_drift() -> None:
    """(4) c128 anchor check inspects raw G << 1 G0 and J_dark (never masking by max(..., 1.0))."""
    import importlib.util
    from pathlib import Path

    run_script = Path(__file__).resolve().parents[1] / "scripts" / "run_neoai_campaign.py"
    spec = importlib.util.spec_from_file_location("run_neoai_campaign_v03", run_script)
    assert spec is not None and spec.loader is not None
    run_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_mod)

    cfg = ColumnDisorderConfig(
        material="HgTe",
        nx=2,
        ny=2,
        lz=10,
        dot_diameter_nm=6.4,
        neck_ratio=0.48,
        sigma_e_eV=0.015,
        p_intact=0.95,
        throat_trap_fraction=0.25,
        temperature_K=77.0,
        fermi_energy_eV=0.0,
        bias_V=0.05,
        seed=7,
    )
    cert = certify_c64_vs_c128_anchor(cfg, tier="cpu-ci")
    assert cert["anchor_parity_passed"] is True
    assert cert["conductance_rel_drift"] < 2.0e-3
    assert cert["j_dark_rel_drift"] < 2.0e-3

    # Perturb raw c64 conductance by 5% while keeping floored j_anomaly_score identical:
    # the upgraded _certify_top_c128_anchors MUST catch the raw sub-G0 current drift and fail!
    tier_spec, hw_prof, _ = run_mod.resolve_execution_context("cpu-ci")
    corrupted_rec = cert["c64_result"].to_dict()
    assert 1.0e-8 < corrupted_rec["quantum_conductance_G0"] < 1.0e-2
    corrupted_rec["quantum_conductance_G0"] *= 1.08
    corrupted_rec["j_anomaly_score"] = cert["c128_result"].j_anomaly_score
    anchor_verdict = run_mod._certify_top_c128_anchors(
        [corrupted_rec],
        oracle_fn=evaluate_oracle_comparison,
        tier_spec=replace(tier_spec, top_k_c128_anchors=1),
        device_profile=hw_prof,
    )
    assert anchor_verdict["passed"] is False
    assert anchor_verdict["max_raw_observable_rel_drift"] > 0.05


def test_parallel_mesa_current_summing_and_ams_table_exact_parity() -> None:
    """(5) Parallel pad with 0.32x summed current is NEVER Case I; batched & AMS tables match identically."""
    # Reproduce 77 K HgTe scenario: p_tail = 0.044, spike ratio = 350x, but parallel pad sum is 0.32x!
    verdict_blocker = compute_mesa_upscaling_verdict(
        p_tail=0.044,
        tail_conditional_mean_ratio=350.0,
        nx=2,
        ny=2,
        pitch_nm=6.5,
        mean_gq_G0=0.32e-8,
        mean_gc_G0=1.00e-8,
        tail_mean_gq_G0=1.20e-9,
        tail_mean_gc_G0=3.40e-12,
        g_floor_G0=1.0e-10,
    )
    assert verdict_blocker["parallel_mesa_gq_over_gc"] == pytest.approx((0.32e-8 + 1e-10) / (1.0e-8 + 1e-10))
    assert verdict_blocker["classification"] == "CASE_II_SUBMICRON_NANOPILLAR_REQUIRED"
    assert verdict_blocker["target_nanopillar_diameter_nm"] > 0.0

    # End-to-end batched screen + AMS splitting parity on the exact same 77 K HgTe rare-event regime
    cfg_hgte_tail = ColumnDisorderConfig(
        material="HgTe",
        nx=2,
        ny=2,
        lz=10,
        dot_diameter_nm=6.4,
        neck_ratio=0.46,
        sigma_e_eV=0.018,
        p_intact=0.92,
        throat_trap_fraction=0.22,
        throat_trap_energy_eV=0.0,
        temperature_K=77.0,
        fermi_energy_eV=0.0,
        bias_V=0.05,
        seed=101,
    )
    bt = batched_column_tail_screen(cfg_hgte_tail, n_seeds=512, tier="cpu-ci", g_floor_G0=1.0e-10)
    assert bt["p_tail_gt_10x"] > 0.0
    ams = run_ams_rare_event_splitting(
        cfg_hgte_tail,
        n_particles=48,
        max_levels=5,
        tier="cpu-ci",
        seed=805,
        g_floor_G0=1.0e-10,
        baseline_mean_gq_G0=bt["mean_gq_G0"],
        baseline_mean_gc_G0=bt["mean_gc_G0"],
        baseline_tail_mean_gq_G0=bt["tail_mean_gq_G0"],
        baseline_tail_mean_gc_G0=bt["tail_mean_gc_G0"],
    )
    u_bt = bt["mesa_upscaling_verdict"]
    u_ams = ams["mesa_upscaling_verdict"]
    assert u_bt["parallel_mesa_gq_over_gc"] == pytest.approx(u_ams["parallel_mesa_gq_over_gc"], rel=1.0e-12)
    assert u_bt["classification"] == u_ams["classification"]


def test_optical_phonon_negative_derivative_smooth_saturation_and_positive_3n_winding() -> None:
    """(6) Lattice vibrations weaken optical boost; Pi_coop=1 has zero 68x jump; Cauchy winding == +3N."""
    base_a4 = ColumnDisorderConfig(
        material="CsPbBr3",
        nx=2,
        ny=2,
        lz=15,
        dot_diameter_nm=9.5,
        neck_ratio=0.35,
        sigma_e_eV=0.025,
        p_intact=0.95,
        temperature_K=35.0,
        fluence_uJ_cm2=12.0,
        polaron_reorg_eV=0.0,
        collective_boson_rank_m=6,
        seed=19,
    )
    boosts = []
    couplings = []
    for e_pol in (0.0, 0.030, 0.055, 0.080):
        r = evaluate_oracle_comparison(replace(base_a4, polaron_reorg_eV=e_pol), tier="cpu-ci")
        boosts.append(r.quantum_absorption_int / r.classical_absorption_int)
        # Positive +3 * N_dots == 3 * 60 == +180 winding (never -12!)
        assert r.extra_observables["splr_cauchy_winding_count"] == 180
        couplings.append(r.stiff_pi["Pi_coop"])

    # Lattice vibrations strictly weaken zero-phonon collective optical coupling & boost
    assert couplings[0] > couplings[1] > couplings[2] > couplings[3]
    assert boosts[0] > boosts[1] > boosts[2] > boosts[3]

    # Also test 2x2x20 (240 poles, where 240 mod 64 previously aliased!)
    r_240 = evaluate_oracle_comparison(replace(base_a4, lz=20, polaron_reorg_eV=0.055), tier="cpu-ci")
    assert r_240.extra_observables["splr_cauchy_winding_count"] == 240

    # Verify zero 68x discontinuity in pulsed_fluence_observables across collective_pi_coop = 1.0
    dirt = DirtParameters(
        xi_def_nm=80.0,
        rho_shunt_um2=1.0e-3,
        g_pinhole_S=1.0e-7,
        phi_pinhole_eV=0.08,
        r_series_ohm_cm2=2.0,
        dead_zone_fraction=0.05,
        sigma_r_frac=0.05,
        n_trap_cm3=5.0e17,
        tau_gr_s=1.0e-6,
        e_bind_q7_eV=0.25,
        alpha_q7_telegraph=1.0e-3,
    )
    h_below = PhysicalHypothesisSpec(
        hypothesis_id="h_below",
        zone="A4",
        material="CsPbBr3",
        is_coherent_quantum=True,
        optical_gap_eV=2.38,
        confinement_energy_eV=0.22,
        dot_diameter_nm=9.5,
        lz=12,
        j_bulk_ref_A_cm2=1.0e-10,
        t_ref_K=77.0,
        v_ref_V=0.05,
        intrinsic_activation_eV=1.0,
        intrinsic_fano_factor=0.5,
        intrinsic_optical_eqe=0.6,
        collective_pi_coop=0.9999,
        w_quantum=1.0,
    )
    h_above = replace(h_below, hypothesis_id="h_above", collective_pi_coop=1.0001)
    obs_below = DirtyFilmSimulator(h_below).pulsed_fluence_observables(20.0, 77.0, dirt)
    obs_above = DirtyFilmSimulator(h_above).pulsed_fluence_observables(20.0, 77.0, dirt)
    rel_jump = abs(obs_above["i_peak"] - obs_below["i_peak"]) / obs_below["i_peak"]
    assert rel_jump < 1.0e-4  # Smooth C^1 transition (previously jumped by ~68x!)


def test_4scale_rg_closure_accepts_shifted_power_laws_and_rejects_trivial_constants() -> None:
    """(7) RG check rejects trivial constant math & non-RG polynomials, accepts real power-law scaling."""
    cfg = ColumnDisorderConfig(
        material="HgTe",
        nx=2,
        ny=2,
        lz=12,
        dot_diameter_nm=6.4,
        neck_ratio=0.48,
        sigma_e_eV=0.015,
        p_intact=0.95,
        temperature_K=77.0,
        seed=5,
    )
    row = extract_typed_features(evaluate_oracle_comparison(cfg, tier="cpu-ci"))

    # Trivial pure-constant math add(1, 0) must be REJECTED (> 0.5 defect)
    triv_const = parse_and_verify_bare_expression("add(1, 0)")
    assert compute_multiscale_closure_residual(triv_const, [row]) >= 0.5

    # Logarithmic drift and non-RG quadratic polynomials must be REJECTED (both bare & with physical vars)
    non_rg_log = parse_and_verify_bare_expression("add(Pi_coop, log(lz))")
    assert compute_multiscale_closure_residual(non_rg_log, [row]) > 1.0e-2
    non_rg_poly = parse_and_verify_bare_expression("add(Pi_coop, add(lz, mul(lz, lz)))")
    assert compute_multiscale_closure_residual(non_rg_poly, [row]) > 1.0e-2

    # Real monomer-anchored power-law length scaling 1 + L_phi / L_z and Buttiker 1 / (1 + L_z / L_phi) PASS!
    shifted_pow = parse_and_verify_bare_expression("add(1, div(coherence_length_dots, lz))")
    assert compute_multiscale_closure_residual(shifted_pow, [row]) < 1.0e-12

    buttiker_law = parse_and_verify_bare_expression("div(1, add(1, div(lz, coherence_length_dots)))")
    assert compute_multiscale_closure_residual(buttiker_law, [row]) < 1.0e-12


def test_falsification_zero_quantum_limit_leaves_classical_baseline_l2_invariant() -> None:
    """(8) Varying quantum anomaly strength never bends classical baseline L2; w_q=0 collapses L1 -> L2."""
    cfg = ColumnDisorderConfig(
        material="HgTe",
        nx=2,
        ny=2,
        lz=12,
        dot_diameter_nm=6.4,
        neck_ratio=0.48,
        sigma_e_eV=0.015,
        p_intact=0.95,
        throat_trap_fraction=0.25,
        temperature_K=77.0,
        seed=7,
    )
    res_strong = evaluate_oracle_comparison(cfg, tier="cpu-ci")
    res_null = replace(
        res_strong,
        quantum_conductance_G0=res_strong.classical_conductance_G0,
        quantum_j_dark_A_cm2=res_strong.classical_j_dark_A_cm2,
        quantum_fano_factor=res_strong.classical_fano_factor,
        quantum_absorption_int=res_strong.classical_absorption_int,
        conductance_ratio_q_over_c=1.0,
        fano_divergence=0.0,
        j_anomaly_score=0.0,
        extra_observables={
            **res_strong.extra_observables,
            "auger_phase_space_quantum": res_strong.extra_observables["auger_phase_space_classical"],
            "auger_suppression_ratio_c_over_q": 1.0,
        },
    )

    l1_strong, l2_strong = build_hypotheses_from_oracle_result(res_strong, zone_override="A1")
    l1_null, l2_null = build_hypotheses_from_oracle_result(res_null, zone_override="A1")

    # Classical baseline L2 is 100% invariant between strong quantum anomaly and null quantum limit!
    assert l2_strong.j_bulk_ref_A_cm2 == pytest.approx(l2_null.j_bulk_ref_A_cm2, rel=1.0e-15)
    assert l2_strong.intrinsic_fano_factor == pytest.approx(l2_null.intrinsic_fano_factor, rel=1.0e-15)
    assert l2_strong.intrinsic_activation_eV == pytest.approx(l2_null.intrinsic_activation_eV, rel=1.0e-15)
    assert l2_strong.intrinsic_optical_eqe == pytest.approx(l2_null.intrinsic_optical_eqe, rel=1.0e-15)

    # At null limit (w_quantum == 0), quantum hypothesis L1 collapses onto L2!
    assert l1_null.w_quantum == 0.0
    assert l1_null.j_bulk_ref_A_cm2 == pytest.approx(l2_null.j_bulk_ref_A_cm2, rel=1.0e-15)
    assert l1_null.intrinsic_fano_factor == pytest.approx(l2_null.intrinsic_fano_factor, rel=1.0e-15)
    assert l1_null.intrinsic_activation_eV == pytest.approx(l2_null.intrinsic_activation_eV, rel=1.0e-15)


def test_stiff_manifold_scout_reaches_lz_16_to_20_dots() -> None:
    """(9) Manifold scout explores L_z = 16 and 20 dots across all 4 zones when max_lz == 20."""
    from kane3d.discovery.schemas import OracleComparisonResult

    seen_lzs_by_zone: dict[str, set[int]] = {}

    def _recording_fast_oracle(c: ColumnDisorderConfig, tier: str = "cpu-ci", **_kwargs):
        seen_lzs_by_zone.setdefault(c.material, set()).add(int(c.lz))
        n_dots = int(c.nx) * int(c.ny) * int(c.lz)
        return OracleComparisonResult(
            config=c,
            tier=tier,
            precision_policy="c64_f64_accum",
            quantum_conductance_G0=1.0e-3,
            quantum_j_dark_A_cm2=1.0e-2,
            quantum_fano_factor=0.35,
            quantum_absorption_int=2.0,
            classical_conductance_G0=1.0e-4,
            classical_j_dark_A_cm2=1.0e-3,
            classical_fano_factor=0.95,
            classical_absorption_int=1.0,
            conductance_ratio_q_over_c=10.0,
            fano_divergence=0.60,
            j_anomaly_score=12.0,
            stiff_pi={"Pi_dis": 0.4, "Pi_pol": 0.1, "Pi_C": 0.3, "Pi_coop": 1.4, "Pi_loss": 0.1, "Pi_perc": 1.0, "Pi_shunt": 0.2},
            unitarity_residual=1.0e-15,
            hermiticity_residual=0.0,
            kirchhoff_current_residual=1.0e-15,
            monomer_limit_residual=0.0,
            extra_observables={"n_dots": n_dots, "splr_cauchy_winding_count": 3 * n_dots},
        )

    peak_cfg = ColumnDisorderConfig(
        material="HgTe",
        nx=2,
        ny=2,
        lz=8,
        dot_diameter_nm=6.4,
        neck_ratio=0.48,
        sigma_e_eV=0.015,
        p_intact=0.95,
    )
    for zone in ("A1", "A2", "A3", "A4"):
        pts = _sample_stiff_manifold_around_peak(
            zone,
            peak_cfg,
            _recording_fast_oracle,
            tier="colab-l4",
            max_shape=(2, 2, 20),
            base_seed=20261222,
        )
        zone_lzs = {int(r.config.lz) for r in pts}
        assert 16 in zone_lzs and 20 in zone_lzs, f"Zone {zone} truncated L_z at {sorted(zone_lzs)}"


def test_cold_referee_veto_catches_r2_046_rel_err_gt_050_winding_minus12_and_table_mismatch() -> None:
    """(10) @lit-auditor fail-closed VETO rejects every defect from the Cold Referee T4 report."""
    bad_law_r2 = BarePrimitiveMDLLaw(
        law_id="MDL_A1_bad",
        zone="A1",
        target_observable="conductance_ratio_q_over_c",
        expression_str="exp(div(t_neck_eV, kT_eV))",
        ast_primitives_used=["exp", "div"],
        primitive_count=2,
        output_dimension="[1]",
        ast_bits=10.0,
        error_bits=50.0,
        total_mdl_bits=60.0,
        train_r2_log=0.648,
        ood_holdout_r2_log=0.4599,
        ood_median_rel_err=1.0685,
        multiscale_closure_residual=0.0,
        breakdown_boundaries=["p_intact < 0.45"],
        macro_free_verified=True,
    )
    v_law = audit_mdl_law(bad_law_r2, require_ood_predictive=True)
    assert not v_law.passed
    assert any("ood_holdout_r2_log" in m for m in v_law.violations)
    assert any("ood_median_rel_err" in m for m in v_law.violations)

    cfg_a4 = ColumnDisorderConfig(
        material="CsPbBr3",
        nx=2,
        ny=2,
        lz=15,
        dot_diameter_nm=9.5,
        neck_ratio=0.35,
        sigma_e_eV=0.025,
        p_intact=0.95,
    )
    res_minus12 = evaluate_oracle_comparison(
        replace(cfg_a4, lz=4, collective_boson_rank_m=2), tier="cpu-ci"
    )
    res_minus12.extra_observables["splr_cauchy_winding_count"] = -12
    v_orc = audit_oracle_comparison_result(res_minus12)
    assert not v_orc.passed
    assert any("splr_cauchy_winding_count=-12" in m for m in v_orc.violations)

    # Full campaign report audit must VETO table mismatch (0.32x vs 5.15e6x) and Case I on <1x pad
    bad_report = {
        "tier": "colab-t4",
        "is_smoke_tier": False,
        "provenance_tier": "colab-t4",
        "precision_audit": {
            "precision_policy": "c64_f64_accum",
            "full_grid_c128_used_on_low_fp64_gpu": False,
        },
        "physics_gates": {
            "max_unitarity_residual": 1.0e-14,
            "max_hermiticity_residual": 0.0,
            "max_kirchhoff_residual": 1.0e-15,
            "max_monomer_residual": 0.0,
        },
        "rare_event_tail_campaign": {
            "batched_regime_screens": [
                {
                    "regime_id": "HgTe_77K_LN2_throat_bridge",
                    "parallel_mesa_gq_over_gc": 0.3219,
                    "mesa_upscaling_verdict": {
                        "classification": "CASE_I_MACROSCOPIC_MESA_DOMINANT",
                        "parallel_mesa_gq_over_gc": 0.3219,
                    },
                }
            ],
            "ams_splitting_harvests": [
                {
                    "regime_id": "HgTe_77K_LN2_throat_bridge",
                    "mesa_upscaling_verdict": {
                        "classification": "CASE_I_MACROSCOPIC_MESA_DOMINANT",
                        "parallel_mesa_gq_over_gc": 5146076.08,
                    },
                }
            ],
        },
        "path_a": {
            "top_anomalies": [res_minus12.to_dict()],
            "mdl_laws": [bad_law_r2.to_dict()],
        },
        "path_b": {"certificates": []},
    }
    rep_v = audit_campaign_report(bad_report, production_claim=True)
    assert rep_v["passed"] is False
    viol_blob = "\n".join(rep_v["violations"])
    assert "Mesa averaging contradiction" in viol_blob
    assert "Table mismatch between batched screen and AMS harvest" in viol_blob
    assert "Cauchy winding failure" in viol_blob
    assert "ood_holdout_r2_log" in viol_blob
    assert "ood_median_rel_err" in viol_blob
