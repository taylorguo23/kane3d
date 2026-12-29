"""Automated physics, conservation, roofline-precision, and discovery-zone gate tests for Oracle Q vs C.

Verifies all mandatory `< 1e-10` physical invariants and hardware roofline contracts:
1. Unitarity (`|R(E) + T(E) - N_ch| < 1e-10` and S-matrix column isometry) across all 4 materials
   and `1x1xL_z` / `2x2xL_z` (`L_z <= 20`) disordered columns.
2. Hermiticity (`||H - H^H||_F < 1e-10`) at `B = 0` (Kramers-paired) and `B != 0` (Peierls + Zeeman).
3. Classical Kirchhoff current conservation (`|I_in - I_out| < 1e-10` and interior `|div J| < 1e-10`)
   across ultra-high-contrast disorder networks (`> 10^200` dynamic range) and sub-percolation graphs.
4. Monomer decoupling limit (`t_neck -> 0`): exact zero DC transport in both Oracles and `< 1e-10`
   optical equivalence with classical independent-emitter Beer-Lambert absorption at `M = 0`.
5. 5-tier hardware roofline precision enforcement (`c64_f64_accum` banning full-grid `c128` on
   Ada/Turing/Pascal tiers; `c128_exact_anchor` parity on `cpu-ci` and `colab-a100`).
6. Sparse-Plus-Low-Rank Matrix Determinant Lemma factorization (`< 1e-12`), Cauchy contour winding
   additivity, TRK dipole oscillator-strength sum rule, 7 stiff-manifold coordinates (`Pi_*`),
   `RealizedCrystalSpec` contract round-trip, and genuine `> 10x` quantum-vs.-classical divergence
   across Priority Zones A1, A2, A3, and A4.
"""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from kane3d.discovery.oracle import (
    ADA_TURING_PASCAL_TIERS,
    C128_ANCHOR_TIERS,
    GATE_TOLERANCE,
    OracleComparator,
    PrecisionPolicyViolationError,
    certify_c64_vs_c128_anchor,
    column_config_to_realized_crystal_spec,
    compare_quantum_classical,
    compute_auger_phase_space_index,
    compute_conjugate_observables_sweep,
    evaluate_oracle_comparison,
    evaluate_splr_determinant_and_cauchy_winding,
    resolve_oracle_precision_policy,
    verify_all_oracle_gates,
)
from kane3d.discovery.schemas import VALID_TIERS, ColumnDisorderConfig

EXPECTED_STIFF_PI_KEYS = {
    "Pi_dis",
    "Pi_pol",
    "Pi_C",
    "Pi_coop",
    "Pi_loss",
    "Pi_perc",
    "Pi_shunt",
}


@pytest.mark.parametrize("material,diameter_nm", [
    ("HgTe", 6.4),
    ("PbSe", 5.8),
    ("PbS", 4.8),
    ("CsPbBr3", 9.2),
])
@pytest.mark.parametrize("nx,ny,lz", [
    (1, 1, 8),
    (2, 2, 12),
])
def test_conservation_unitarity_hermiticity_kirchhoff_across_materials(
    material: str,
    diameter_nm: float,
    nx: int,
    ny: int,
    lz: int,
) -> None:
    """All 4 conservation residuals must pass `< 1e-10` across all target materials & geometries."""
    cfg = ColumnDisorderConfig(
        material=material,
        nx=nx,
        ny=ny,
        lz=lz,
        dot_diameter_nm=diameter_nm,
        neck_ratio=0.50,
        sigma_e_eV=0.015,
        p_intact=0.92,
        throat_trap_fraction=0.20,
        throat_trap_energy_eV=0.0,
        unpassivated_surface_fraction=0.15,
        biplane_step_parity=1 if material in ("PbSe", "PbS") else 0,
        temperature_K=77.0,
        fermi_energy_eV=0.0,
        bias_V=0.05,
        magnetic_field_T=0.5 if nx == 2 else 0.0,
        fluence_uJ_cm2=2.0,
        polaron_reorg_eV=0.015,
        collective_boson_rank_m=3 if material == "CsPbBr3" else 0,
        seed=42,
    )
    res = evaluate_oracle_comparison(cfg, tier="cpu-ci")

    assert res.unitarity_residual < GATE_TOLERANCE
    assert res.hermiticity_residual < GATE_TOLERANCE
    assert res.kirchhoff_current_residual < GATE_TOLERANCE
    assert res.monomer_limit_residual < GATE_TOLERANCE
    verify_all_oracle_gates(
        unitarity_residual=res.unitarity_residual,
        hermiticity_residual=res.hermiticity_residual,
        kirchhoff_current_residual=res.kirchhoff_current_residual,
        monomer_limit_residual=res.monomer_limit_residual,
    )

    assert set(res.stiff_pi.keys()) == EXPECTED_STIFF_PI_KEYS
    for k, val in res.stiff_pi.items():
        assert np.isfinite(val), f"Non-finite stiff coordinate {k}={val}"

    # At B = 0 on SU(2) spinor models, Kramers degeneracy holds to machine precision
    if cfg.magnetic_field_T == 0.0 and material in ("HgTe", "CsPbBr3"):
        assert res.extra_observables["kramers_degeneracy_residual"] < GATE_TOLERANCE


def test_ultrastiff_multiscale_kirchhoff_and_subpercolation_gates() -> None:
    """Verify `< 1e-10` Kirchhoff conservation across extreme Arrhenius ratios & broken backbones."""
    # 1. Exact regression point from live 72-point sweep (1D PbSe with partial trap resonance)
    cfg_pbse_1d = ColumnDisorderConfig(
        material="PbSe",
        nx=1,
        ny=1,
        lz=7,
        dot_diameter_nm=4.56698,
        neck_ratio=0.58689,
        sigma_e_eV=0.0211,
        p_intact=0.98789,
        throat_trap_fraction=0.1452,
        throat_trap_energy_eV=-0.04384,
        unpassivated_surface_fraction=0.09515,
        biplane_step_parity=0,
        temperature_K=125.8,
        fermi_energy_eV=0.229646,
        bias_V=0.08635,
        magnetic_field_T=1.0815,
        fluence_uJ_cm2=6.5317,
        polaron_reorg_eV=0.014733,
        collective_boson_rank_m=0,
        seed=1270524348,
    )
    res_1d = evaluate_oracle_comparison(cfg_pbse_1d, tier="cpu-ci")
    assert res_1d.kirchhoff_current_residual < GATE_TOLERANCE

    # 2. Extreme cryogenic wide-gap 2x2x20 CsPbBr3 network (> 10^200 conductance ratio)
    cfg_cryo = ColumnDisorderConfig(
        material="CsPbBr3",
        nx=2,
        ny=2,
        lz=20,
        dot_diameter_nm=9.0,
        neck_ratio=0.48,
        sigma_e_eV=0.022,
        p_intact=0.90,
        throat_trap_fraction=0.25,
        throat_trap_energy_eV=0.0,
        temperature_K=25.0,
        fermi_energy_eV=0.0,
        bias_V=0.05,
        seed=7,
    )
    res_cryo = evaluate_oracle_comparison(cfg_cryo, tier="local-rtx4060-smoke")
    assert res_cryo.kirchhoff_current_residual < GATE_TOLERANCE
    assert res_cryo.unitarity_residual < GATE_TOLERANCE

    # 3. Sub-percolation broken chain (p_intact = 0.15 on 1x1x16 -> disconnected backbone)
    cfg_subperc = replace(cfg_pbse_1d, lz=16, p_intact=0.15, seed=99)
    res_sub = evaluate_oracle_comparison(cfg_subperc, tier="cpu-ci")
    assert res_sub.quantum_conductance_G0 == 0.0
    assert res_sub.classical_conductance_G0 == 0.0
    assert res_sub.kirchhoff_current_residual == 0.0


@pytest.mark.parametrize("material", ["HgTe", "PbSe", "PbS", "CsPbBr3"])
def test_monomer_decoupling_limit_t_neck_to_zero(material: str) -> None:
    """In the monomer limit (`neck_ratio = 0.0` or `p_intact = 0.0`), transport vanishes and Q == C optics."""
    cfg_mono = ColumnDisorderConfig(
        material=material,
        nx=2,
        ny=2,
        lz=6,
        dot_diameter_nm=6.5,
        neck_ratio=0.0,
        sigma_e_eV=0.020,
        p_intact=0.0,
        temperature_K=77.0,
        bias_V=0.05,
        collective_boson_rank_m=0,
        seed=13,
    )
    res = compare_quantum_classical(cfg_mono, tier="cpu-ci")
    assert res.quantum_conductance_G0 < GATE_TOLERANCE
    assert res.classical_conductance_G0 < GATE_TOLERANCE
    assert res.quantum_j_dark_A_cm2 < GATE_TOLERANCE
    assert res.classical_j_dark_A_cm2 < GATE_TOLERANCE
    rel_opt = abs(res.quantum_absorption_int - res.classical_absorption_int) / max(
        res.classical_absorption_int, 1.0e-30
    )
    assert rel_opt < GATE_TOLERANCE
    assert res.monomer_limit_residual < GATE_TOLERANCE
    assert res.j_anomaly_score < GATE_TOLERANCE


def test_five_tier_roofline_precision_policies_and_c128_ban() -> None:
    """Enforce `c64` + `f64` accum on Ada/Turing/Pascal (banning `c128`) and `c128` anchor on CPU/A100."""
    cfg = ColumnDisorderConfig(
        material="HgTe",
        nx=2,
        ny=2,
        lz=10,
        dot_diameter_nm=6.4,
        neck_ratio=0.52,
        sigma_e_eV=0.015,
        p_intact=0.95,
        throat_trap_fraction=0.30,
        throat_trap_energy_eV=0.0,
        temperature_K=77.0,
        seed=21,
    )

    for tier in VALID_TIERS:
        res = evaluate_oracle_comparison(cfg, tier=tier)
        verify_all_oracle_gates(
            unitarity_residual=res.unitarity_residual,
            hermiticity_residual=res.hermiticity_residual,
            kirchhoff_current_residual=res.kirchhoff_current_residual,
            monomer_limit_residual=res.monomer_limit_residual,
        )
        if tier in ADA_TURING_PASCAL_TIERS:
            assert res.precision_policy == "c64_f64_accum"
            assert res.extra_observables["grid_storage_dtype"] == "complex64"
            with pytest.raises(PrecisionPolicyViolationError):
                resolve_oracle_precision_policy(tier, force_full_grid_c128=True)
            with pytest.raises(PrecisionPolicyViolationError):
                evaluate_oracle_comparison(cfg, tier=tier, dtype="complex128")
        if tier in C128_ANCHOR_TIERS:
            assert res.precision_policy == "c128_exact_anchor"
            assert res.extra_observables["grid_storage_dtype"] == "complex128"

    # Provenance watermarking check
    r_smoke = evaluate_oracle_comparison(cfg, tier="local-rtx4060-smoke")
    r_prod = evaluate_oracle_comparison(cfg, tier="colab-l4")
    assert r_smoke.extra_observables["provenance_tier"] == "SMOKE_PREVIEW"
    assert r_prod.extra_observables["provenance_tier"] == "colab-l4"

    # c64 vs c128 anchor certification parity on colab-a100
    anchor = certify_c64_vs_c128_anchor(cfg, tier="colab-a100")
    assert anchor["anchor_parity_passed"] is True
    assert anchor["conductance_rel_drift"] < 1.0e-3


def test_splr_matrix_determinant_lemma_and_cauchy_winding_exactness() -> None:
    """Verify Spec Section 3.1 `det L(z) = det A_short(z) * det D_M(z)` and Cauchy winding."""
    rng = np.random.default_rng(2026)
    dim_n, rank_m = 18, 4
    h_short = rng.normal(0.0, 0.25, size=(dim_n, dim_n)) + 1j * rng.normal(0.0, 0.1, size=(dim_n, dim_n))
    h_short = 0.5 * (h_short + h_short.conj().T) - 0.08j * np.eye(dim_n)
    q_mat = rng.normal(0.0, 0.15, size=(dim_n, rank_m)) + 1j * rng.normal(0.0, 0.15, size=(dim_n, rank_m))
    p_mat = rng.normal(0.0, 0.15, size=(dim_n, rank_m)) + 1j * rng.normal(0.0, 0.15, size=(dim_n, rank_m))
    g_field = np.diag(np.array([0.8 - 0.2j, 1.1 - 0.1j, 0.6 - 0.3j, 0.9 - 0.15j]))

    h_eff = h_short - q_mat @ (g_field @ p_mat.conj().T)
    eigs_full = np.linalg.eigvals(h_eff)
    eigs_short = np.linalg.eigvals(h_short)

    center = 0.05 - 0.10j
    radius = 0.42
    # Ensure contour avoids eigenvalues cleanly
    assert np.min(np.abs(np.abs(eigs_full - center) - radius)) > 1.0e-2
    assert np.min(np.abs(np.abs(eigs_short - center) - radius)) > 1.0e-2

    expected_full = int(np.sum(np.abs(eigs_full - center) < radius))
    expected_short = int(np.sum(np.abs(eigs_short - center) < radius))

    cert = evaluate_splr_determinant_and_cauchy_winding(
        a_short_fn=lambda z: z * np.eye(dim_n, dtype=np.complex128) - h_short,
        q_mat=q_mat,
        p_mat=p_mat,
        g_field_fn=lambda _z: g_field,
        contour_center=center,
        contour_radius=radius,
        n_contour_pts=256,
    )
    assert cert["mdl_determinant_rel_err"] < 1.0e-12
    assert cert["winding_total"] == expected_full
    assert cert["winding_short"] == expected_short
    assert cert["winding_additivity_exact"] is True
    assert cert["winding_integer_defect"] < 1.0e-12


def test_four_priority_discovery_zones_and_determinism() -> None:
    """Verify reproducible >10x quantum-vs.-classical surprises across Zones A1, A2, A3, and A4."""
    # Zone A1: HgTe 2x2x14 Kramers / resonant throat-trap bridge (>10x dark conductance boost)
    cfg_a1 = ColumnDisorderConfig(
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
    r_a1 = evaluate_oracle_comparison(cfg_a1, tier="colab-l4")
    assert r_a1.j_anomaly_score > 10.0
    assert r_a1.conductance_ratio_q_over_c > 10.0

    # Zone A2: PbSe 2x2x12 odd biplane step parity valley Fano antiresonance
    cfg_a2_even = ColumnDisorderConfig(
        material="PbSe",
        nx=2,
        ny=2,
        lz=12,
        dot_diameter_nm=5.8,
        neck_ratio=0.55,
        sigma_e_eV=0.008,
        p_intact=1.0,
        biplane_step_parity=0,
        temperature_K=77.0,
        fermi_energy_eV=0.25,
        bias_V=0.04,
        seed=11,
    )
    cfg_a2_odd = replace(cfg_a2_even, biplane_step_parity=1)
    r_even = evaluate_oracle_comparison(cfg_a2_even, tier="colab-l4")
    r_odd = evaluate_oracle_comparison(cfg_a2_odd, tier="colab-l4")
    # Isolated-dimer Oracle C is blind to unitary valley step parity, while Oracle Q drops >10x
    assert abs(r_even.classical_conductance_G0 - r_odd.classical_conductance_G0) < 1.0e-12
    assert r_even.quantum_conductance_G0 / max(r_odd.quantum_conductance_G0, 1.0e-30) > 10.0
    assert r_odd.j_anomaly_score > 10.0
    # Optical dipole absorption remains preserved within 5%
    assert 0.95 < (r_odd.quantum_absorption_int / r_odd.classical_absorption_int) < 1.05

    # Zone A3: HgTe superlattice 1S_e - 1P_e minigap Auger phase-space blockade (>10x suppression)
    aug = compute_auger_phase_space_index("HgTe", dot_diameter_nm=6.4, neck_ratio=0.44, temperature_K=77.0)
    assert aug["is_phase_space_blockaded"] is True
    assert aug["auger_suppression_ratio_c_over_q"] > 10.0

    # Zone A4: CsPbBr3 polaronic collective superabsorption (Pi_coop > 1 surviving Pi_dis > 1)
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
    r_a4 = evaluate_oracle_comparison(cfg_a4, tier="colab-a100")
    assert r_a4.stiff_pi["Pi_dis"] > 1.0
    assert r_a4.stiff_pi["Pi_coop"] > 1.0
    assert (r_a4.quantum_absorption_int / r_a4.classical_absorption_int) > 10.0
    assert r_a4.j_anomaly_score > 10.0
    assert r_a4.extra_observables["splr_mdl_det_residual"] < 1.0e-11
    assert r_a4.extra_observables["trk_sum_rule_residual"] < 1.0e-11

    # Bit-identical coordinate-hashed determinism & RealizedCrystalSpec / OracleComparator round-trip
    comp = OracleComparator(tier="colab-l4")
    r_a2_repeat = comp(cfg_a2_odd)
    assert r_a2_repeat.to_dict() == r_odd.to_dict()

    spec = column_config_to_realized_crystal_spec(cfg_a1)
    r_from_spec = evaluate_oracle_comparison(spec, tier="cpu-ci")
    assert r_from_spec.unitarity_residual < GATE_TOLERANCE

    conj = compute_conjugate_observables_sweep(
        cfg_a4,
        temperatures_K=(35.0, 77.0),
        biases_V=(0.02, 0.05),
        fluences_uJ_cm2=(1.0, 8.0),
        tier="cpu-ci",
    )
    assert len(conj["peak_intensity_quantum_vs_Phi"]) == 2
    assert conj["peak_intensity_quantum_vs_Phi"][1] > conj["peak_intensity_quantum_vs_Phi"][0]
