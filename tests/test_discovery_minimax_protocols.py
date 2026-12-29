"""Unit and physics-invariance test suite for Path B Minimax Protocols & Dirt Adversary.

Verifies:
1. 100% zero-fit pre-registered A_phys & sigma_meas synchronization with kane3d.discovery.audit.lit_envelopes
   and Pecunia-2025 thermodynamic BLIP compliance across all material platforms.
2. Failure of naive single-mesa DC J_dark(V) measurements (Delta_sep < 3 * sigma_meas) due to
   extrinsic Schottky pinhole, drying-crack, dead-zone, and series-resistance mimicry.
3. Protocol B1 (Multi-Mesa Weibull Lower-Envelope Scaling across [5^2, 200^2] um^2): Poisson
   survival exp(-rho_eff * A_pix) bimodal splitting, empirical 64-mesa Monte Carlo parity, and
   > 3*sigma_meas discrimination against pinhole shunts.
4. Protocol B2 (Same-Pixel Conjugate-Observable Invariants): machine-precision algebraic cancellation
   of frozen dead-zone/area factors across local Arrhenius slope, shot/1/f Fano noise S_I/(2eI),
   and van Roosbroeck-Shockley absorption-EL reciprocity, plus Dynamic Q7 ligand residence-time
   telegraph noise discrimination.
5. Protocol B3 (Single-Spot Pump-Fluence Scaling Invariant): machine-precision dead-zone invariance
   of log-derivative cooperative slope d ln I_peak / d ln Phi and Dicke delay scaling, defeating
   classical saturable-trap bleaching + Auger adversaries in Zone A4.
6. Combined B1+B2 certification across Zones A1-A3 & Q7, grid-resolution anti-inflation invariance,
   coordinate-hashed .ckpt.npz resume determinism, live Path A Oracle Q vs Oracle C challenge, and
   @lit-auditor fail-closed audit_minimax_certificate + embargo tree scan PASS.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from kane3d.discovery.audit.ast_and_param_veto import (
    audit_minimax_certificate,
    audit_pecunia_2025_detector_claim,
    scan_embargo_and_quarantine_tree,
)
from kane3d.discovery.audit.lit_envelopes import (
    ADMISSIBLE_DIRT_BOUNDS,
    PROTOCOL_SIGMA_MEAS,
)
from kane3d.discovery.minimax import (
    CANONICAL_DIRT_KEYS,
    DirtParameters,
    DirtSpaceCodec,
    DirtyFilmSimulator,
    MinimaxOptimizationBudget,
    NaiveSingleMesaDCProtocol,
    PathBMinimaxCampaignRunner,
    ProtocolB1B2Combined,
    ProtocolB1WeibullMesa,
    ProtocolB2ConjugatePixel,
    ProtocolB3FluenceScaling,
    canonical_zone_hypothesis_pair,
    certify_minimax_protocols,
    challenge_hypothesis_pair,
    challenge_oracle_anomaly,
    compute_minimax_separability,
    resolve_admissible_dirt_bounds,
    resolve_protocol_sigma_meas,
    verify_dirt_within_bounds,
)
from kane3d.discovery.oracle import evaluate_oracle_comparison
from kane3d.discovery.schemas import ColumnDisorderConfig


FAST_CI_BUDGET = MinimaxOptimizationBudget(
    de_popsize_total=10,
    de_maxiter=6,
    n_local_restarts=1,
    powell_maxiter=2,
    powell_maxfev=110,
    lbfgsb_maxiter=10,
    lbfgsb_maxfun=120,
)


def test_preregistered_a_phys_and_codec_sync_with_lit_auditor() -> None:
    """Verify A_phys bounds and protocol sigma_meas match @lit-auditor's pre-registered tables."""
    bounds = resolve_admissible_dirt_bounds()
    assert set(bounds.keys()) == set(CANONICAL_DIRT_KEYS)
    for k, (lo, hi) in bounds.items():
        assert k in ADMISSIBLE_DIRT_BOUNDS
        ref_pair = ADMISSIBLE_DIRT_BOUNDS[k]
        ref_lo, ref_hi = getattr(ref_pair, "bounds", ref_pair)
        assert np.isclose(lo, ref_lo, rtol=1e-12, atol=1e-15)
        assert np.isclose(hi, ref_hi, rtol=1e-12, atol=1e-15)

    for pid, ref_sigma in PROTOCOL_SIGMA_MEAS.items():
        assert np.isclose(resolve_protocol_sigma_meas(pid), ref_sigma, rtol=1e-12, atol=1e-15)

    codec = DirtSpaceCodec(bounds)
    rng = np.random.default_rng(20261222)
    for _ in range(16):
        u = rng.uniform(0.0, 1.0, size=codec.dim)
        params, raw_dict = codec.decode_unit(u)
        ok, violations = verify_dirt_within_bounds(raw_dict, bounds)
        assert ok, f"Codec produced out-of-bounds dirt: {violations}"
        u_round = codec.encode_params(params)
        assert np.allclose(u, u_round, atol=1e-11)


def test_pecunia_2025_blip_compliance_across_dirt_envelopes() -> None:
    """Verify modeled detector claims obey 300 K thermodynamic BLIP ceilings across A_phys."""
    bounds = resolve_admissible_dirt_bounds()
    codec = DirtSpaceCodec(bounds)
    rng = np.random.default_rng(137)

    for zone in ("A1", "A2", "A3", "A4", "Q7"):
        l1, l2 = canonical_zone_hypothesis_pair(zone)
        for hyp in (l1, l2):
            sim = DirtyFilmSimulator(hyp)
            for _ in range(6):
                dirt, _ = codec.decode_unit(rng.uniform(0.0, 1.0, size=codec.dim))
                res = sim.audit_pecunia_2025_blip(dirt)
                assert res.passed, f"Internal BLIP audit failed: {res.violation_tags}"
                assert 0.0 < res.eqe <= 1.0
                assert res.modeled_dstar_jones <= res.blip_dstar_jones * (1.0 + 1e-9)
                verdict = audit_pecunia_2025_detector_claim(res.detector_claim_tuple)
                assert verdict.passed, f"@lit-auditor Pecunia-2025 vetoed: {verdict.violations}"


def test_naive_single_mesa_dc_fails_3sigma_under_adversarial_pinholes() -> None:
    """Mandatory proof: naive single-mesa DC J_dark(V) FAILS (< 3*sigma_meas) across anomalies."""
    naive_proto = NaiveSingleMesaDCProtocol(mesa_area_um2=10000.0)

    for zone in ("A1", "A2", "A3", "Q7"):
        l1, l2 = canonical_zone_hypothesis_pair(zone)
        cert = compute_minimax_separability(
            protocol=naive_proto,
            hypothesis_l1=l1,
            hypothesis_l2=l2,
            target_anomaly_id=f"naive_fail_{zone}",
            seed=42,
            budget=FAST_CI_BUDGET,
        )
        assert cert.sep_over_sigma < 3.0, (
            f"Naive single-mesa DC unexpectedly passed 3-sigma on {zone}: "
            f"sep/sigma={cert.sep_over_sigma:.3f}"
        )
        assert cert.passed_3sigma_gate is False
        assert cert.zero_posthoc_fit_verified is True
        # @lit-auditor veto must pass structural checks when require_3sigma_pass=False,
        # and VETO when require_3sigma_pass=True!
        v_struct = audit_minimax_certificate(cert, require_3sigma_pass=False, require_full_preregistered_box=True)
        assert v_struct.passed, f"Structural audit failed: {v_struct.violations}"
        v_strict = audit_minimax_certificate(cert, require_3sigma_pass=True)
        assert not v_strict.passed


def test_protocol_b1_weibull_lower_envelope_bimodal_split_and_3sigma_pass() -> None:
    """Verify B1 exposes the 5 um shunt-free lower envelope and matches empirical 64-mesa wafers."""
    l1, l2 = canonical_zone_hypothesis_pair("A1")
    b1 = ProtocolB1WeibullMesa(n_mesas_per_area=256)
    shunted_dirt = DirtParameters(
        xi_def_nm=90.0,
        rho_shunt_um2=4.0e-3,  # survival on 25 um^2 is exp(-0.10) = 90.5%; on 10^4 um^2 is exp(-40) ~ 0
        g_pinhole_S=3.5e-7,
        phi_pinhole_eV=0.04,
        r_series_ohm_cm2=1.0,
        dead_zone_fraction=0.05,
        sigma_r_frac=0.05,
    )
    sim_c = DirtyFilmSimulator(l2)
    q10_5um, _ = b1._area_mixture_quantiles_dex(sim_c, 77.0, 0.10, shunted_dirt, 25.0)
    q10_15um, q90_15um = b1._area_mixture_quantiles_dex(sim_c, 77.0, 0.10, shunted_dirt, 225.0)
    q10_100um, _ = b1._area_mixture_quantiles_dex(sim_c, 77.0, 0.10, shunted_dirt, 10000.0)

    # Clean intrinsic classical floor at k=0 shunts
    j_clean, _, _ = sim_c.solve_mesa_j_dark(77.0, 0.10, shunted_dirt, 25.0, pinhole_count_k=0.0)
    clean_dex = np.log10(j_clean)
    assert abs(q10_5um - clean_dex) < 0.08, "5 um lower envelope must lock onto shunt-free k=0 branch"
    assert (q10_100um - q10_5um) > 0.80, "Large 100 um mesas must shift upward due to k >> 1 pinholes"
    assert (q90_15um - q10_15um) > 0.80, "Intermediate 15 um mesas must split bimodally (q90 - q10)"

    # Cross-check smooth CDF quantiles against discrete empirical Monte Carlo wafer mesas
    rng = np.random.default_rng(777)
    emp = b1.sample_empirical_wafer_mesas(l2, shunted_dirt, rng)
    emp_q10_5um = float(np.quantile(emp[25.0], 0.10))
    assert abs(emp_q10_5um - q10_5um) < 0.06

    # Adversarial minimax certification on Zone A1
    cert_b1 = compute_minimax_separability(
        protocol=ProtocolB1WeibullMesa(),
        hypothesis_l1=l1,
        hypothesis_l2=l2,
        target_anomaly_id="zone_a1_b1_test",
        seed=42,
        budget=FAST_CI_BUDGET,
    )
    assert cert_b1.passed_3sigma_gate is True
    assert cert_b1.sep_over_sigma > 3.0
    verdict = audit_minimax_certificate(cert_b1, require_3sigma_pass=True, require_full_preregistered_box=True)
    assert verdict.passed, f"B1 certificate vetoed: {verdict.violations}"


def test_protocol_b2_exact_algebraic_dead_zone_cancellation_and_q7_discrimination() -> None:
    """Verify B2 algebraically cancels frozen dead-zone area loss to <1e-13 and separates Dynamic Q7."""
    l1_a2, _ = canonical_zone_hypothesis_pair("A2")
    b2 = ProtocolB2ConjugatePixel(pixel_area_um2=25.0, pinhole_screened=True)

    base_dirt = DirtParameters(dead_zone_fraction=0.0)
    cracked_dirt = DirtParameters(dead_zone_fraction=0.44)
    inv_clean = b2.compute_raw_invariants(l1_a2, base_dirt)
    inv_cracked = b2.compute_raw_invariants(l1_a2, cracked_dirt)

    for key in (
        "arrhenius_eV",
        "arrhenius_over_eopt",
        "urbach_over_eopt",
        "hf_fano_plateau",
        "q7_lf_telegraph_signature",
        "vrs_reciprocity_log10_ratio",
    ):
        max_diff = float(np.max(np.abs(inv_clean[key] - inv_cracked[key])))
        assert max_diff < 1e-13, f"Invariant {key} failed exact dead-zone cancellation: diff={max_diff}"

    # Verify Dynamic Q7 ligand residence-time telegraph noise vs static coherent quantum bridge
    l1_q7, l2_q7 = canonical_zone_hypothesis_pair("Q7")
    sim_q7 = DirtyFilmSimulator(l2_q7)
    q7_dirt = DirtParameters(e_bind_q7_eV=0.28, alpha_q7_telegraph=2.5e-3)
    # At 77 K, tau_res ~ 10^-12 * exp(0.28 / 0.00663) >> 1 s (frozen out above 30 Hz, shot-limited F ~ 1)
    # At 260 K, tau_res ~ 10^-12 * exp(0.28 / 0.0224) ~ 0.27 us -> strong low-f 1/f excess!
    f_77 = sim_q7.effective_fano_noise_spectrum([10.0, 100000.0], 77.0, 0.10, q7_dirt, 25.0)
    f_260 = sim_q7.effective_fano_noise_spectrum([10.0, 100000.0], 260.0, 0.10, q7_dirt, 25.0)
    assert (f_260[0] - f_260[1]) > 10.0 * max(f_77[0] - f_77[1], 1e-9)

    cert_q7 = compute_minimax_separability(
        protocol=b2,
        hypothesis_l1=l1_q7,
        hypothesis_l2=l2_q7,
        target_anomaly_id="dynamic_q7_ligand_vs_bridge",
        seed=42,
        budget=FAST_CI_BUDGET,
    )
    assert cert_q7.passed_3sigma_gate is True
    assert cert_q7.sep_over_sigma > 3.0
    assert audit_minimax_certificate(cert_q7, require_3sigma_pass=True, require_full_preregistered_box=True).passed


def test_combined_b1_b2_protocol_certifies_zones_a1_a2_a3_and_exposes_a3_b1_limit() -> None:
    """Verify B1_B2_combined achieves > 3*sigma_meas across A1, A2, and A3 (where B1 alone fails)."""
    for zone in ("A1", "A2"):
        l1, l2 = canonical_zone_hypothesis_pair(zone)
        cert = compute_minimax_separability(
            protocol=ProtocolB1B2Combined(),
            hypothesis_l1=l1,
            hypothesis_l2=l2,
            target_anomaly_id=f"combined_{zone}",
            seed=42,
            budget=FAST_CI_BUDGET,
        )
        assert cert.passed_3sigma_gate is True
        assert cert.sep_over_sigma > 3.0
        verdict = audit_minimax_certificate(cert, require_3sigma_pass=True, require_full_preregistered_box=True)
        assert verdict.passed, f"{zone} vetoed: {verdict.violations}"

    # Zone A3 (Dynamic Q1 Auger blockade): B1 alone fails (< 3 sigma) due to bulk SRH traps,
    # whereas B1_B2_combined succeeds (> 3 sigma) via Arrhenius + vRS EL reciprocity!
    l1_a3, l2_a3 = canonical_zone_hypothesis_pair("A3")
    rep_a3 = challenge_hypothesis_pair(
        hypothesis_l1=l1_a3,
        hypothesis_l2=l2_a3,
        target_anomaly_id="zone_a3_q1_auger",
        seed=42,
        budget=FAST_CI_BUDGET,
    )
    assert rep_a3.naive_dc_certificate.passed_3sigma_gate is False
    assert rep_a3.b1_certificate is not None and rep_a3.b1_certificate.sep_over_sigma < 3.0
    assert rep_a3.recommended_certificate.passed_3sigma_gate is True
    assert rep_a3.recommended_certificate.sep_over_sigma > 3.0
    assert audit_minimax_certificate(
        rep_a3.recommended_certificate,
        require_3sigma_pass=True,
        require_full_preregistered_box=True,
    ).passed


def test_protocol_b3_fluence_scaling_dead_zone_invariance_and_zone_a4_certification() -> None:
    """Verify B3 cancels static crack dead-zones to <1e-13 and defeats saturable-trap bleaching."""
    l1_a4, l2_a4 = canonical_zone_hypothesis_pair("A4")
    b3 = ProtocolB3FluenceScaling()

    d_zero = DirtParameters(dead_zone_fraction=0.0, sigma_r_frac=0.04, n_trap_cm3=2.0e15)
    d_heavy = DirtParameters(dead_zone_fraction=0.45, sigma_r_frac=0.04, n_trap_cm3=2.0e15)
    s_zero = b3.compute_raw_log_slopes(l1_a4, d_zero)
    s_heavy = b3.compute_raw_log_slopes(l1_a4, d_heavy)

    for k in ("d_ln_ipeak_d_ln_phi", "d_ln_tau_d_ln_phi", "d_ln_yrad_d_ln_phi"):
        assert float(np.max(np.abs(s_zero[k] - s_heavy[k]))) < 1e-13

    # Cooperative ignition window exhibits superlinear peak slope (> 1.6 -> 2) AND negative delay slope (< -0.4)
    assert float(np.max(s_zero["d_ln_ipeak_d_ln_phi"])) > 1.65
    assert float(np.min(s_zero["d_ln_tau_d_ln_phi"])) < -0.45

    cert_b3 = compute_minimax_separability(
        protocol=b3,
        hypothesis_l1=l1_a4,
        hypothesis_l2=l2_a4,
        target_anomaly_id="zone_a4_collective_superabsorption",
        seed=42,
        budget=FAST_CI_BUDGET,
    )
    assert cert_b3.passed_3sigma_gate is True
    assert cert_b3.sep_over_sigma > 3.0
    assert audit_minimax_certificate(cert_b3, require_3sigma_pass=True, require_full_preregistered_box=True).passed


def test_grid_anti_inflation_ckpt_resume_live_oracle_and_embargo_clean() -> None:
    """Verify anti-oversampling normalization, bit-identical .ckpt.npz resume, and live Oracle integration."""
    l1, l2 = canonical_zone_hypothesis_pair("A4")
    dirt = DirtParameters()
    b3_coarse = ProtocolB3FluenceScaling(fluences_uJ_cm2=np.geomspace(0.2, 12.0, 5))
    b3_dense = ProtocolB3FluenceScaling(fluences_uJ_cm2=np.geomspace(0.2, 12.0, 41))
    snr_coarse = float(
        np.linalg.norm(b3_coarse.evaluate_observables(l1, dirt) - b3_coarse.evaluate_observables(l2, dirt))
        / b3_coarse.sigma_meas
    )
    snr_dense = float(
        np.linalg.norm(b3_dense.evaluate_observables(l1, dirt) - b3_dense.evaluate_observables(l2, dirt))
        / b3_dense.sigma_meas
    )
    # 10x finer fluence grid must NOT inflate SNR by sqrt(10) ~ 3.16x
    assert abs(snr_dense - snr_coarse) / max(snr_coarse, 1e-6) < 0.15

    # Preemption-proof checkpoint round-trip determinism
    runner_full = PathBMinimaxCampaignRunner(
        zones=("A1", "A4"),
        tier="cpu-ci",
        seed=99,
        budget=FAST_CI_BUDGET,
    )
    runner_full.step_next_zone()
    ckpt_arrays = runner_full.to_checkpoint_arrays()
    certs_full = runner_full.run_all()

    runner_resumed = PathBMinimaxCampaignRunner.from_checkpoint_arrays(
        ckpt_arrays,
        zones=("A1", "A4"),
        tier="cpu-ci",
        budget=FAST_CI_BUDGET,
    )
    certs_resumed = runner_resumed.run_all()
    assert len(certs_full) == len(certs_resumed) == 2
    for c_a, c_b in zip(certs_full, certs_resumed, strict=True):
        assert c_a.delta_sep == c_b.delta_sep
        assert c_a.worst_case_dirt_a1 == c_b.worst_case_dirt_a1
        assert c_a.worst_case_dirt_a2 == c_b.worst_case_dirt_a2

    # Live integration with @quantum-oracle's evaluate_oracle_comparison (Zone A2 odd parity antiresonance)
    live_cfg = ColumnDisorderConfig(
        material="PbSe",
        nx=1,
        ny=1,
        lz=8,
        dot_diameter_nm=6.4,
        neck_ratio=0.51,
        sigma_e_eV=0.020,
        p_intact=0.92,
        biplane_step_parity=1,
        temperature_K=125.0,
        fermi_energy_eV=0.33,
        bias_V=0.09,
        seed=2026,
        card_sha256="3a1beaa429cb27415da96d5396a376e62fa9dd922be721044b9e588e0558ec67",
    )
    oracle_res = evaluate_oracle_comparison(live_cfg, tier="cpu-ci")
    assert oracle_res.j_anomaly_score > 10.0
    live_report = challenge_oracle_anomaly(
        oracle_res,
        tier="cpu-ci",
        seed=42,
        budget=FAST_CI_BUDGET,
    )
    assert live_report.naive_dc_certificate.passed_3sigma_gate is False
    assert live_report.recommended_certificate.passed_3sigma_gate is True
    assert live_report.recommended_certificate.sep_over_sigma > 3.0

    # Verify scripts/run_neoai_campaign.py hook certify_minimax_protocols accepts serialized dict records
    serialized_rec = oracle_res.to_dict()
    serialized_rec["zone"] = "A2"
    hook_certs = certify_minimax_protocols(
        anomalies=[serialized_rec],
        seed=42,
        budget=FAST_CI_BUDGET,
    )
    assert len(hook_certs) == 1
    assert hook_certs[0].passed_3sigma_gate is True
    assert audit_minimax_certificate(hook_certs[0], require_3sigma_pass=True).passed

    # Static embargo & quarantine scan on all owned minimax files
    repo_root = Path(__file__).resolve().parents[1]
    for rel_target in ("src/kane3d/discovery/minimax", "tests/test_discovery_minimax_protocols.py"):
        emb = scan_embargo_and_quarantine_tree(repo_root / rel_target)
        assert emb.passed, f"Embargo scan violation in {rel_target}: {emb.violations}"
