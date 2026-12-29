"""Comprehensive v0.2 physics calibration, Zone A0 control, and batched/AMS rare-event tests.

Verifies all mandatory v0.2 pre-device discovery gates:
1. Zone A0 clean ``10 x 10 x 0.1 um^3`` (``20``-dot) fused ``PbS`` control: pitch-vs-hopping
   effective mass cancellation, phonon-limited drift mobilities ``mu(150 K) in [580, 680]`` and
   ``mu(300 K) in [250, 310] cm^2/(V*s)``, straight-line Ohm's law ``R^2 >= 0.9995`` across
   ``V in [0.01, 0.20] V``, and ``J_anomaly(300 K) < 4.0``.
2. Intrinsic phonon vs defect scattering separation + current-conserving Buttiker virtual
   phonon-dephasing probes (``< 1e-12`` multi-terminal S-matrix unitarity, ``< 1e-14`` net probe
   current, ``77 K -> 300 K`` thermal dephasing fade to ``< 4x``, and zero fake ``10^12x``
   sub-gap elastic-insulator-vs-hopping artifacts).
3. Self-consistent local slice-to-slice electrostatic impedance division ``phi_z`` concentrating
   ``>= 3x`` local electric field / voltage drop across a broken neck gap.
4. Matrix-direct collective optical Green's resolvent frequency integration (zero ``sa_gain`` or
   ``* 120`` shortcuts in ``comparator.py``) plus microscopic rare-event ``extra_observables``.
5. Batched ``4,096``-seed CuPy/NumPy screener (``c64`` grids + ``f64`` accumulation, Ada/Turing/Pascal
   ``c128`` ban, ``5x5`` & ``10x10 um^2`` mesa upscaling Cases I/II/III) + measure-preserving
   Crank-Nicolson Adaptive Multilevel Splitting (AMS) harvesting ``50-200`` rare realizations.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kane3d.discovery.oracle import (
    GATE_TOLERANCE,
    PrecisionPolicyViolationError,
    batched_column_tail_screen,
    compute_mesa_upscaling_verdict,
    evaluate_oracle_comparison,
    evaluate_zone_a0_bulk_pbs_control,
    run_ams_rare_event_splitting,
    verify_all_oracle_gates,
)
from kane3d.discovery.schemas import ColumnDisorderConfig


def test_zone_a0_clean_bulk_pbs_control_mobility_ohms_law_and_null_anomaly() -> None:
    """Verify Zone A0 10x10x0.1 um^3 fused PbS mobilities (150K & 300K), Ohm's R^2, and J_anom < 4."""
    ctrl = evaluate_zone_a0_bulk_pbs_control(
        neck_ratio=0.65,
        dot_diameter_nm=4.8425,
        lz=20,
        lateral_mesa_side_um=10.0,
        biases_V=(0.01, 0.05, 0.10, 0.15, 0.20),
        tier="cpu-ci",
    )

    assert ctrl["dimensions_um"][0] == pytest.approx(10.0)
    assert ctrl["dimensions_um"][1] == pytest.approx(10.0)
    assert ctrl["dimensions_um"][2] == pytest.approx(0.10, abs=0.005)
    assert ctrl["lz_dots"] == 20
    assert 8.0 <= ctrl["pitch_over_bulk_a0"] <= 9.0
    assert 0.065 <= ctrl["m_sl_over_m0_150K"] <= 0.095
    assert 0.065 <= ctrl["m_sl_over_m0_300K"] <= 0.095

    # Phonon-limited drift mobility windows: 580-680 at 150 K, 250-310 at 300 K
    assert 580.0 <= ctrl["mobility_150K_cm2_Vs"] <= 680.0
    assert 250.0 <= ctrl["mobility_300K_cm2_Vs"] <= 310.0

    # Straight-line Ohm's law across V in [0.01, 0.20] V
    assert ctrl["ohmic_r2_quantum"] >= 0.9995
    assert ctrl["ohmic_r2_classical"] >= 0.9995
    assert ctrl["ohmic_r2"] >= 0.9995

    # Clean bulk-like negative control must have O(1) null anomaly < 4.0 at 300 K
    assert ctrl["j_anomaly_300K"] < 4.0
    assert ctrl["max_j_anomaly_300K_sweep"] < 4.0
    assert 0.35 <= ctrl["conductance_ratio_300K"] <= 3.5


def test_thermal_dephasing_fade_77k_to_300k_and_zero_subgap_false_positives() -> None:
    """Verify Buttiker thermal dephasing fades quantum anomalies to <4x at 300K & kills sub-gap fakes."""
    # 1. Zone A1 HgTe resonant Kramers / throat-trap column: >10x at 77 K -> <4x at 300 K
    cfg_a1_77 = ColumnDisorderConfig(
        material="HgTe",
        nx=2,
        ny=2,
        lz=14,
        dot_diameter_nm=6.4,
        neck_ratio=0.48,
        sigma_e_eV=0.015,
        p_intact=0.92,
        throat_trap_fraction=0.35,
        throat_trap_energy_eV=0.0,
        unpassivated_surface_fraction=0.15,
        temperature_K=77.0,
        fermi_energy_eV=0.0,
        bias_V=0.05,
        seed=7,
    )
    r_77 = evaluate_oracle_comparison(cfg_a1_77, tier="cpu-ci")
    r_300 = evaluate_oracle_comparison(replace(cfg_a1_77, temperature_K=300.0), tier="cpu-ci")

    assert 5.0 <= r_77.extra_observables["coherence_length_dots"] <= 12.0
    assert 0.8 <= r_300.extra_observables["coherence_length_dots"] <= 2.2
    assert 5.0 <= r_300.extra_observables["coherence_length_nm"] <= 12.5

    assert r_77.unitarity_residual < 1.0e-12
    assert r_300.unitarity_residual < 1.0e-12
    assert r_77.extra_observables["buttiker_probe_current_residual"] < 1.0e-14
    assert r_300.extra_observables["buttiker_probe_current_residual"] < 1.0e-14

    assert r_77.conductance_ratio_q_over_c > 10.0
    assert r_77.j_anomaly_score > 10.0
    assert r_300.conductance_ratio_q_over_c < 4.0
    assert r_300.j_anomaly_score < 4.0

    # 2. Zone A2 PbSe odd biplane step parity: >10x suppression at 77 K -> <4x at 300 K
    cfg_a2_77 = ColumnDisorderConfig(
        material="PbSe",
        nx=2,
        ny=2,
        lz=12,
        dot_diameter_nm=5.8,
        neck_ratio=0.55,
        sigma_e_eV=0.008,
        p_intact=1.0,
        biplane_step_parity=1,
        temperature_K=77.0,
        fermi_energy_eV=0.25,
        bias_V=0.04,
        seed=11,
    )
    ra2_77 = evaluate_oracle_comparison(cfg_a2_77, tier="cpu-ci")
    ra2_300 = evaluate_oracle_comparison(replace(cfg_a2_77, temperature_K=300.0), tier="cpu-ci")
    assert ra2_77.j_anomaly_score > 10.0
    assert ra2_300.j_anomaly_score < 4.0

    # 3. Trap-free sub-gap disordered columns at 200 K & 300 K: ZERO fake 10^12x elastic-insulator fakes!
    for mat, d_nm, sig_e, seed in [
        ("PbS", 4.84, 0.040, 5),
        ("PbSe", 5.60, 0.045, 12),
        ("HgTe", 6.20, 0.035, 9),
    ]:
        for temp_k in (200.0, 300.0):
            cfg_subgap = ColumnDisorderConfig(
                material=mat,
                nx=1,
                ny=1,
                lz=14,
                dot_diameter_nm=d_nm,
                neck_ratio=0.50,
                sigma_e_eV=sig_e,
                p_intact=1.0,
                throat_trap_fraction=0.0,
                temperature_K=temp_k,
                fermi_energy_eV=0.0,
                bias_V=0.05,
                seed=seed,
            )
            r_sg = evaluate_oracle_comparison(cfg_subgap, tier="cpu-ci")
            verify_all_oracle_gates(
                unitarity_residual=r_sg.unitarity_residual,
                hermiticity_residual=r_sg.hermiticity_residual,
                kirchhoff_current_residual=r_sg.kirchhoff_current_residual,
                monomer_limit_residual=r_sg.monomer_limit_residual,
            )
            assert 0.25 <= r_sg.conductance_ratio_q_over_c <= 4.0
            assert r_sg.j_anomaly_score < 4.0


def test_self_consistent_local_voltage_drop_concentration_across_broken_neck() -> None:
    """Verify >= 3x local electric-field / voltage-drop concentration across a broken neck slice gap."""
    cfg_base = ColumnDisorderConfig(
        material="PbS",
        nx=2,
        ny=2,
        lz=10,
        dot_diameter_nm=4.8425,
        neck_ratio=0.65,
        sigma_e_eV=0.010,
        p_intact=1.0,
        temperature_K=150.0,
        fermi_energy_eV=0.0,
        bias_V=0.12,
        seed=17,
    )
    res_fused = evaluate_oracle_comparison(cfg_base, tier="cpu-ci")
    res_broken = evaluate_oracle_comparison(cfg_base, tier="cpu-ci", broken_slice_gaps=[4])

    conc_fused = float(res_fused.extra_observables["max_local_field_concentration"])
    conc_broken = float(res_broken.extra_observables["max_local_field_concentration"])
    assert 1.0 <= conc_fused < 1.30
    assert conc_broken >= 3.0

    phi_broken = np.asarray(res_broken.extra_observables["phi_z_V"], dtype=np.float64)
    drops_broken = np.asarray(res_broken.extra_observables["slice_voltage_drops_V"], dtype=np.float64)
    assert phi_broken[0] == pytest.approx(+0.5 * cfg_base.bias_V, abs=1.0e-12)
    assert phi_broken[-1] == pytest.approx(-0.5 * cfg_base.bias_V, abs=1.0e-12)
    mean_drop = float(np.mean(drops_broken))
    assert float(drops_broken[4] / mean_drop) >= 3.0

    # Also verify natural 1D broken-neck seed (p_intact < 1.0) concentrates >= 3x voltage automatically
    cfg_1d_broken = ColumnDisorderConfig(
        material="HgTe",
        nx=1,
        ny=1,
        lz=12,
        dot_diameter_nm=6.4,
        neck_ratio=0.50,
        sigma_e_eV=0.020,
        p_intact=0.80,
        temperature_K=77.0,
        bias_V=0.10,
        seed=3,
    )
    res_1d = evaluate_oracle_comparison(cfg_1d_broken, tier="cpu-ci")
    assert res_1d.quantum_conductance_G0 == 0.0
    assert float(res_1d.extra_observables["max_local_field_concentration"]) >= 3.0
    verify_all_oracle_gates(
        unitarity_residual=res_broken.unitarity_residual,
        hermiticity_residual=res_broken.hermiticity_residual,
        kirchhoff_current_residual=res_broken.kirchhoff_current_residual,
        monomer_limit_residual=res_broken.monomer_limit_residual,
    )


def test_matrix_direct_zone_a4_optical_resolvent_and_rare_event_features() -> None:
    """Verify matrix-direct non-Hermitian Green's resolvent superabsorption (zero sa_gain / * 120)."""
    comp_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "kane3d" / "discovery"
        / "oracle"
        / "comparator.py"
    )
    comp_source = comp_path.read_text(encoding="utf-8")
    assert "sa_gain" not in comp_source
    assert "* 120" not in comp_source
    assert "*120" not in comp_source

    cfg_a4 = ColumnDisorderConfig(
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
        polaron_reorg_eV=0.055,
        collective_boson_rank_m=6,
        seed=19,
    )
    res = evaluate_oracle_comparison(cfg_a4, tier="colab-a100")
    verify_all_oracle_gates(
        unitarity_residual=res.unitarity_residual,
        hermiticity_residual=res.hermiticity_residual,
        kirchhoff_current_residual=res.kirchhoff_current_residual,
        monomer_limit_residual=res.monomer_limit_residual,
    )

    abs_ratio = res.quantum_absorption_int / res.classical_absorption_int
    assert 10.0 < abs_ratio < 35.0
    assert res.stiff_pi["Pi_dis"] > 1.0
    assert res.stiff_pi["Pi_coop"] > 1.0
    assert res.extra_observables["trk_sum_rule_residual"] < 1.0e-11
    assert res.extra_observables["splr_mdl_det_residual"] < 1.0e-11

    # Verify mandatory v0.2 microscopic rare-event structural features in extra_observables
    for feat_key in (
        "max_local_field_concentration",
        "min_resonant_trap_detuning_over_hyb",
        "coherence_length_dots",
        "l_phi_over_lz",
    ):
        assert feat_key in res.extra_observables
        val = float(res.extra_observables[feat_key])
        assert np.isfinite(val) and val >= 0.0


def test_batched_4096_screener_roofline_precision_and_mesa_upscaling_ledger() -> None:
    """Verify 4,096-seed batched GPU/CPU screener, c128 ban on Ada/Turing/Pascal, and mesa verdicts."""
    # 1. Room-temperature 300 K screen (4,096 seeds): O(1) median, zero >10x false positives
    cfg_300 = ColumnDisorderConfig(
        material="HgTe",
        nx=1,
        ny=1,
        lz=16,
        dot_diameter_nm=6.4,
        neck_ratio=0.46,
        sigma_e_eV=0.025,
        p_intact=0.98,
        throat_trap_fraction=0.22,
        throat_trap_energy_eV=0.0,
        temperature_K=300.0,
        fermi_energy_eV=0.0,
        bias_V=0.04,
        seed=101,
    )
    scr_300 = batched_column_tail_screen(cfg_300, n_seeds=4096, tier="local-rtx4060-smoke")
    assert scr_300["grid_storage_dtype"] == "complex64"
    assert scr_300["precision_policy"] == "c64_f64_accum"
    assert scr_300["max_conservation_residual"] < GATE_TOLERANCE
    assert 0.20 <= scr_300["median_gq_over_gc"] <= 2.50
    assert scr_300["p_tail_gt_10x"] == 0.0
    assert scr_300["mesa_upscaling_verdict"]["classification"] == "CASE_III_SINGLE_PARTICLE_NO_GO"
    if scr_300["backend"].startswith("cupy"):
        assert scr_300["elapsed_seconds"] < 2.0

    # Enforce strict ban on full-grid complex128 across Ada/Turing/Pascal tiers
    for gpu_tier in ("local-rtx4060-smoke", "colab-t4", "colab-l4"):
        with pytest.raises(PrecisionPolicyViolationError):
            batched_column_tail_screen(
                cfg_300, n_seeds=64, tier=gpu_tier, requested_grid_dtype="complex128"
            )
        with pytest.raises(PrecisionPolicyViolationError):
            batched_column_tail_screen(
                cfg_300, n_seeds=64, tier=gpu_tier, force_full_grid_c128=True
            )

    # 2. Cryogenic 77 K screen + GPU-vs-CPU (cpu-ci) numerical parity
    cfg_77 = replace(cfg_300, temperature_K=77.0)
    scr_gpu = batched_column_tail_screen(cfg_77, n_seeds=1024, tier="local-rtx4060-smoke")
    scr_cpu = batched_column_tail_screen(cfg_77, n_seeds=1024, tier="cpu-ci")
    assert scr_cpu["backend"] == "numpy-vectorized-f64"
    assert scr_gpu["max_conservation_residual"] < GATE_TOLERANCE
    assert scr_cpu["max_conservation_residual"] < GATE_TOLERANCE
    assert abs(scr_gpu["p_tail_gt_10x"] - scr_cpu["p_tail_gt_10x"]) <= 1.0e-3
    assert 0.0 < scr_gpu["p_tail_gt_10x"] < 0.05
    assert scr_gpu["cvar_998_gq_over_gc"] > 10.0

    # 3. Verify all 3 classifications of compute_mesa_upscaling_verdict across 5x5 & 10x10 um^2 mesas
    v_case1 = compute_mesa_upscaling_verdict(0.025, 30.0, nx=2, ny=2, pitch_nm=6.5)
    assert v_case1["classification"] == "CASE_I_MACROSCOPIC_MESA_DOMINANT"
    assert v_case1["excess_current_dominance_m_mesa"] == pytest.approx(0.75)
    assert "5x5_um2" in v_case1["mesas"] and "10x10_um2" in v_case1["mesas"]
    assert v_case1["mesas"]["10x10_um2"]["n_parallel_columns"] == pytest.approx(
        4.0 * v_case1["mesas"]["5x5_um2"]["n_parallel_columns"]
    )

    v_case2 = compute_mesa_upscaling_verdict(0.002, 25.0, nx=2, ny=2, pitch_nm=6.5)
    assert v_case2["classification"] == "CASE_II_SUBMICRON_NANOPILLAR_REQUIRED"
    assert 20.0 < v_case2["target_nanopillar_diameter_nm"] < 1000.0

    v_case3 = compute_mesa_upscaling_verdict(0.0, 0.0, nx=2, ny=2, pitch_nm=6.5)
    assert v_case3["classification"] == "CASE_III_SINGLE_PARTICLE_NO_GO"


def test_ams_crank_nicolson_measure_preserving_rare_event_splitting() -> None:
    """Verify AMS Crank-Nicolson rare-event engine harvests 50-200 realizations & unbiased p_tail_ams."""
    cfg_rare = ColumnDisorderConfig(
        material="HgTe",
        nx=1,
        ny=1,
        lz=16,
        dot_diameter_nm=6.4,
        neck_ratio=0.46,
        sigma_e_eV=0.025,
        p_intact=0.98,
        throat_trap_fraction=0.22,
        throat_trap_energy_eV=0.0,
        temperature_K=77.0,
        fermi_energy_eV=0.0,
        bias_V=0.04,
        seed=101,
    )
    mc_ref = batched_column_tail_screen(cfg_rare, n_seeds=4096, tier="local-rtx4060-smoke")
    ams = run_ams_rare_event_splitting(
        cfg_rare,
        n_particles=256,
        max_levels=8,
        target_ratio=10.0,
        tier="local-rtx4060-smoke",
        seed=2026,
    )

    # Exact Crank-Nicolson Gaussian measure preservation
    assert ams["crank_nicolson_cov_identity_defect"] < 1.0e-14
    assert abs(ams["crank_nicolson_empirical_mean"]) < 0.05
    assert 0.95 < ams["crank_nicolson_empirical_std"] < 1.05

    # Genuine rare-event harvest count (50-200) and unbiased AMS tail probability agreement with 4096-MC
    assert 50 <= ams["n_harvested"] <= 200
    assert all(r > 10.0 for r in ams["harvested_ratios"])
    assert 0.25 * mc_ref["p_tail_gt_10x"] <= ams["p_tail_ams"] <= 4.0 * mc_ref["p_tail_gt_10x"]
    assert ams["max_conservation_residual"] < GATE_TOLERANCE
    assert len(ams["certified_top_results"]) >= 1
