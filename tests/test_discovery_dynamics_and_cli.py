"""Tests for kane3d.discovery.dynamics (Q1..Q7, Q10, 3D slab crossover), CLI `kane3d discover`, and D1..D6 predicates."""

from __future__ import annotations

import json
from pathlib import Path

from kane3d.cli.main import main as cli_main
from kane3d.discovery import (
    CHAMPION_BARE_MDL_LAWS,
    evaluate_3d_transverse_slab_crossover,
    evaluate_champion_mdl_law,
    evaluate_oracle_comparison,
    get_canonical_discovery_configs,
    simulate_q1_auger_phase_space_blockade,
    simulate_q2_hgte_meg_solid_survival,
    simulate_q3_q6_superlattice_phonons_and_cooling,
    simulate_q4_dyadic_polaronic_superabsorption,
    simulate_q5_floquet_topological_switching,
    simulate_q7_ligand_telegraph_1f_noise,
    simulate_q10_ferroelectric_domain_wall_conveyor,
)


def test_champion_mdl_laws_and_canonical_zones() -> None:
    cfgs = get_canonical_discovery_configs(lz=8, seed=101)
    assert set(cfgs.keys()) == {"A0", "A1", "A2", "A3", "A4"}
    for zk in ("A1", "A2", "A3", "A4"):
        assert zk in CHAMPION_BARE_MDL_LAWS
        res = evaluate_oracle_comparison(cfgs[zk], tier="cpu-ci")
        assert res.unitarity_residual < 1.0e-10
        assert res.kirchhoff_current_residual < 1.0e-10
        mdl_rep = evaluate_champion_mdl_law(res, zk)
        assert mdl_rep["has_mdl_law"] is True
        assert mdl_rep["mdl_prediction"] > 0.0


def test_dynamics_q1_q2_q3_q6_q4_q5_q7_q10_smoke_conservation() -> None:
    q1 = simulate_q1_auger_phase_space_blockade(smoke=True)
    low = [r["bulk_to_lattice_proxy_ratio"] for r in q1["grid_records"] if r["temperature_K"] <= 150]
    assert max(low) == q1["max_proxy_ratio_at_or_below_150K"]
    for r in q1["grid_records"]:
        assert r["phase_space_standard_error_per_eV"] > 0.
        assert r["phase_space_per_eV"] > 0.
        assert r["bulk_to_lattice_proxy_ratio"] == r["bulk_proxy_per_eV"] / r["phase_space_per_eV"]

    q2 = simulate_q2_hgte_meg_solid_survival(smoke=True)
    assert q2["conservation_gate_passed"] is True
    assert q2["max_exact_probability_error"] < 1.e-12
    for r in q2["sweep_table"]:
        p = r["branch_probabilities"]
        assert 0 <= min(p) <= max(p) <= 1
        assert r["internal_quantum_efficiency"] == round(2*p[1] + p[2], 5)
        if r["hv_over_eg0"] <= 2.:
            assert abs(p[1]) < 1.e-14

    q36 = simulate_q3_q6_superlattice_phonons_and_cooling(smoke=True)
    assert q36["hermiticity_gate_passed"] is True
    hgte_cool = next(
        r for r in q36["intraband_hot_carrier_cooling_comparison"] if r["material"] == "HgTe_inverted" and r["neck_ratio"] == 0.52
    )
    cdte_cool = next(
        r for r in q36["intraband_hot_carrier_cooling_comparison"] if r["material"] == "CdTe_normal" and r["neck_ratio"] == 0.52
    )
    assert hgte_cool["tau_total_cooling_ps"] > 3.0 * cdte_cool["tau_total_cooling_ps"]

    q4 = simulate_q4_dyadic_polaronic_superabsorption(smoke=True)
    assert q4["max_relative_residual"] < 5.e-11
    assert q4["max_relative_balance_error"] < 5.e-10
    assert "max_superabsorption_gain" not in q4

    q5 = simulate_q5_floquet_topological_switching(smoke=True)
    assert q5["max_hermiticity_residual"] < 1.0e-12
    assert q5["max_sambe_spectrum_error_eV"] < 1.e-11
    assert q5["driven_topology"] == "not_evaluated"
    assert q5["n_drive_off_controls"] == 5

    q7 = simulate_q7_ligand_telegraph_1f_noise(smoke=True)
    broad = q7["models"][-1]
    assert 0.70 <= broad["simulation"]["exponent_alpha"] <= 1.40
    for row in q7["models"]:
        assert abs(row["simulation"]["exponent_alpha"] - row["analytic_mean_spectrum"]["exponent_alpha"]) < .09
        assert row["relative_band_power_error"] < .10
        assert "is_genuine_1_over_f_noise" not in row

    q10 = simulate_q10_ferroelectric_domain_wall_conveyor(smoke=True)
    assert q10["unitarity_gate_passed"] is True
    assert q10["velocity_sweep"][0]["forward_conveyor_capture_fraction"] > .99
    assert q10["max_sampled_half_capture_speed_nm_ps"] == max(
        r["effective_v_wall_nm_ps"] for r in q10["velocity_sweep"] if r["forward_conveyor_capture_fraction"] >= .5
    )


def test_3d_slab_crossover_and_cli_discover_subcommand(tmp_path: Path) -> None:
    slab = evaluate_3d_transverse_slab_crossover(tier="cpu-ci", smoke=True)
    assert slab["conservation_gates_passed"] is True
    assert len(slab["stacks"]) == 3

    out_json = tmp_path / "discover_a1.json"
    rc = cli_main(
        [
            "discover",
            "--zone",
            "A1",
            "--lz",
            "8",
            "--dynamics",
            "q2_meg",
            "--smoke",
            "--json",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["all_conservation_gates_passed"] is True
    assert rep["zones"][0]["zone"] == "A1"
    assert rep["zones"][0]["path_b_minimax"]["passed_3sigma_gate"] is True
    assert rep["dynamics"]["q2_meg"]["backend"] == "numpy-scipy"
    assert rep["dynamics_conservation_checks"]["q2_meg"] == {"conservation_gate_passed": True}
