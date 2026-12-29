"""Dynamical mesoscopic CQD solvers (Q1..Q7, Q10), 3D slab crossover, and champion bare-primitive MDL laws.

Provides reduced models, phenomenological estimates and numerical checks built on ``kane3d.discovery``:
- ``CHAMPION_BARE_MDL_LAWS`` and ``CANONICAL_DISCOVERY_CONFIGS`` across Zones ``A0..A4``.
- ``simulate_q1_auger_phase_space_blockade``: 3D Brillouin-zone 4-body Auger phase-space blockade in inverted-gap HgTe QDSLs.
- ``simulate_q2_hgte_meg_solid_survival``: 3D-BZ impact-ionization Multiple Exciton Generation (MEG) vs inter-dot dissociation & trapping.
- ``simulate_q3_q6_superlattice_phonons_and_cooling``: 6-branch folded GHz-THz CQD superlattice acoustic/librational phonons & inverted-gap cooling bottleneck.
- ``simulate_q4_dyadic_polaronic_superabsorption``: one-polarisation coupled-dipole response on a periodic grid.
- ``simulate_q5_floquet_topological_switching``: local four-band spectra checked by rotating-frame and harmonic calculations.
- ``simulate_q7_ligand_telegraph_1f_noise``: classical switching trajectories and exact finite-record mean spectrum.
- ``simulate_q10_ferroelectric_domain_wall_conveyor``: 2D complex128 symplectic split-step Fourier exciton conveyor with mid-flight reversal.
- ``evaluate_3d_transverse_slab_crossover``: transverse size dependence of transport screens and archived laws.
"""

from __future__ import annotations

from dataclasses import replace
import math
import time
from typing import Any

import numpy as np
from scipy import linalg as la

try:
    import cupy as cp  # type: ignore

    if int(cp.cuda.runtime.getDeviceCount()) > 0:
        _ = cp.linalg.eigvalsh(cp.eye(2, dtype=cp.complex128))
        _ = cp.fft.fft2(cp.zeros((2, 2), dtype=cp.complex128))
        _HAS_CUPY = True
    else:
        _HAS_CUPY = False
except Exception:
    cp = None  # type: ignore
    _HAS_CUPY = False

from kane3d.discovery.hunter.mdl_distiller import (
    evaluate_node_batch,
    extract_target_observable,
    extract_typed_features,
    parse_and_verify_bare_expression,
)
from kane3d.discovery.oracle import evaluate_oracle_comparison
from kane3d.discovery.schemas import ColumnDisorderConfig, OracleComparisonResult

HBAR_EV_PS: float = 6.582119569509e-4
KB_EV_K: float = 8.617333262145e-5

CHAMPION_BARE_MDL_LAWS: dict[str, dict[str, Any]] = {
    "A1": {
        "zone": "Zone_A1_HgTe_77K_dirac_neck",
        "material": "HgTe",
        "target_observable": "conductance_ratio_q_over_c",
        "expression": "add(div(mean(delta_E_saddle_eV), kT_eV), neck_ratio)",
        "algebraic_form": "mean(Delta E_saddle) / (k_B T) + d_neck / D",
        "best_blind_ood_r2": 0.946737,
        "best_blind_ood_median_rel_err": 0.09208,
        "path_b_sep_over_sigma": 142.3949,
    },
    "A2": {
        "zone": "Zone_A2_PbSe_77K_odd_parity_fano",
        "material": "PbSe",
        "target_observable": "conductance_suppression_c_over_q",
        "expression": "div(mul(4, add(div(add(biplane_step_parity, biplane_step_parity), Pi_dis), add(Pi_dis, l_phi_over_lz))), 3)",
        "algebraic_form": "(4 / 3) * (2 p_step / Pi_dis + Pi_dis + l_phi / L_z)",
        "best_blind_ood_r2": 0.991011,
        "best_blind_ood_median_rel_err": 0.126433,
        "path_b_sep_over_sigma": 144.7197,
    },
    "A3": {
        "zone": "Zone_A3_HgTe_70K_auger_miniband_blockade",
        "material": "HgTe",
        "target_observable": "auger_suppression_ratio_c_over_q",
        "expression": "min(exp(add(8, 3)), mul(exp(div(neck_ratio, Pi_dis)), div(add(8, neck_ratio), add(1, add(1, Pi_C)))))",
        "algebraic_form": "min(e^11, exp((d_neck / D) / Pi_dis) * (8 + d_neck / D) / (2 + Pi_C))",
        "best_blind_ood_r2": 0.972389,
        "best_blind_ood_median_rel_err": 0.275016,
        "path_b_sep_over_sigma": 101.0079,
    },
    "A4": {
        "zone": "Zone_A4_CsPbBr3_polaronic_superabsorption",
        "legacy_label": "Zone_A4_CsPbBr3_10K_polaronic_superabsorption",
        "material": "CsPbBr3",
        "target_observable": "absorption_ratio_q_over_c",
        "expression": "add(Pi_coop, max(1, Pi_coop))",
        "algebraic_form": "Pi_coop + max(1, Pi_coop)",
        "best_blind_ood_r2": 0.840811,
        "best_blind_ood_median_rel_err": 0.233992,
        "path_b_sep_over_sigma": 15.9782,
    },
}


def get_canonical_discovery_configs(lz: int = 12, seed: int = 101) -> dict[str, ColumnDisorderConfig]:
    """Return canonical zero-fit CQD column configurations for Zones A0..A4."""
    return {
        "A0": ColumnDisorderConfig(
            material="PbS",
            nx=2,
            ny=2,
            lz=lz,
            dot_diameter_nm=5.2,
            neck_ratio=0.58,
            sigma_e_eV=0.004,
            p_intact=1.0,
            temperature_K=300.0,
            fermi_energy_eV=0.38,
            bias_V=0.05,
            polaron_reorg_eV=0.012,
            seed=seed,
        ),
        "A1": ColumnDisorderConfig(
            material="HgTe",
            nx=2,
            ny=2,
            lz=lz,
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
            seed=seed,
        ),
        "A2": ColumnDisorderConfig(
            material="PbSe",
            nx=2,
            ny=2,
            lz=lz,
            dot_diameter_nm=5.8,
            neck_ratio=0.55,
            sigma_e_eV=0.008,
            p_intact=1.0,
            biplane_step_parity=1,
            temperature_K=77.0,
            fermi_energy_eV=0.25,
            bias_V=0.04,
            polaron_reorg_eV=0.010,
            seed=seed,
        ),
        "A3": ColumnDisorderConfig(
            material="HgTe",
            nx=1,
            ny=1,
            lz=lz,
            dot_diameter_nm=8.2,
            neck_ratio=0.65,
            sigma_e_eV=0.012,
            p_intact=0.98,
            throat_trap_fraction=0.002,
            throat_trap_energy_eV=-0.026,
            unpassivated_surface_fraction=0.03,
            temperature_K=70.0,
            fermi_energy_eV=0.20,
            bias_V=0.08,
            polaron_reorg_eV=0.012,
            seed=seed,
        ),
        "A4": ColumnDisorderConfig(
            material="CsPbBr3",
            nx=2,
            ny=2,
            lz=lz,
            dot_diameter_nm=10.5,
            neck_ratio=0.36,
            sigma_e_eV=0.014,
            p_intact=0.95,
            temperature_K=15.0,
            fermi_energy_eV=1.18,
            polaron_reorg_eV=0.045,
            fluence_uJ_cm2=60.0,
            collective_boson_rank_m=3,
            seed=seed,
        ),
    }


def evaluate_champion_mdl_law(result: OracleComparisonResult, zone_key: str) -> dict[str, Any]:
    """Evaluate an archived expression once. This is not a holdout audit."""
    z = zone_key.upper()
    if z not in CHAMPION_BARE_MDL_LAWS:
        return {
            "zone": z,
            "has_mdl_law": False,
            "quantum_over_classical_conductance": round(
                float(result.quantum_conductance_G0) / max(float(result.classical_conductance_G0), 1.0e-18), 5
            ),
        }
    meta = CHAMPION_BARE_MDL_LAWS[z]
    node = parse_and_verify_bare_expression(str(meta["expression"]))
    y_true = float(extract_target_observable(result, str(meta["target_observable"])))
    feats = extract_typed_features(result)
    y_pred = float(evaluate_node_batch(node, [feats])[0])
    rel_err = abs(y_true - y_pred) / max(abs(y_true), 1.0e-9)
    return {
        "zone": z,
        "has_mdl_law": True,
        "target_observable": meta["target_observable"],
        "expression": meta["expression"],
        "algebraic_form": meta["algebraic_form"],
        "source": "best_archived_round_by_zone",
        "prediction_audit": "not_assessed_single_case",
        "evaluation_temperature_K": float(result.config.temperature_K),
        "observable_unrounded": y_true,
        "prediction_unrounded": y_pred,
        "relative_error_unrounded": rel_err,
        "exact_observable": round(y_true, 5),
        "mdl_prediction": round(y_pred, 5),
        "relative_error": round(rel_err, 5),
    }


def simulate_q1_auger_phase_space_blockade(*, use_gpu: bool = False, smoke: bool = False) -> dict[str, Any]:
    """Sample a thermal four-body phase-space model and an empirical reference."""
    t0 = time.perf_counter()
    xp = cp if (use_gpu and _HAS_CUPY) else np
    nk = 10 if smoke else 24
    k1d = xp.linspace(-math.pi, math.pi, nk, endpoint=False, dtype=xp.float64)
    kx, ky, kz = xp.meshgrid(k1d, k1d, k1d, indexing="ij")
    cos_sum = xp.cos(kx) + xp.cos(ky) + xp.cos(kz)
    sin_sq = xp.sin(kx) ** 2 + xp.sin(ky) ** 2 + xp.sin(kz) ** 2

    diam_grid = (5.2, 7.0) if smoke else (4.6, 5.8, 7.0, 8.6)
    neck_grid = (0.38, 0.62) if smoke else (0.32, 0.44, 0.56, 0.68)
    temp_grid = (77.0, 300.0) if smoke else (77.0, 150.0, 300.0)
    n_triads = 2048 if smoke else 16384

    records: list[dict[str, Any]] = []
    best_supp = 0.0
    best_rec: dict[str, Any] = {}
    for d_nm in diam_grid:
        eg0_eV = 0.14 + 1.85 / (d_nm ** 1.35)
        for nr in neck_grid:
            t_hop = 0.004 + 0.068 * (nr ** 2.4)
            v_so = 0.012 + 0.045 * (nr ** 1.5)
            m_k = 0.5 * eg0_eV + 2.0 * t_hop * (3.0 - cos_sum)
            e_c = xp.sqrt(m_k * m_k + (v_so * v_so) * sin_sq)
            e_hh = -0.5 * eg0_eV - 0.18 * t_hop * (3.0 - cos_sum)
            eg_min = float(xp.min(e_c - e_hh))
            w_c = float(xp.max(e_c) - xp.min(e_c))
            ec_np = cp.asnumpy(e_c) if (use_gpu and _HAS_CUPY) else np.asarray(e_c)
            ehh_np = cp.asnumpy(e_hh) if (use_gpu and _HAS_CUPY) else np.asarray(e_hh)

            for temp_k in temp_grid:
                kbt = KB_EV_K * temp_k
                w_e1 = np.exp(-np.clip((ec_np - np.min(ec_np)) / kbt, 0.0, 80.0))
                w_h3 = np.exp(-np.clip((np.max(ehh_np) - ehh_np) / kbt, 0.0, 80.0))
                seed = int(round(d_nm * 1000 + nr * 10000 + temp_k))
                rng = np.random.default_rng(seed)
                # Direct Boltzmann sampling avoids a near-zero total weight
                # for three uniformly sampled momenta at low temperature.
                def draw(weights):
                    pmf = weights.ravel() / weights.sum()
                    flat = rng.choice(pmf.size, n_triads, p=pmf)
                    return np.column_stack(np.unravel_index(flat, weights.shape))

                i1, i2, i3 = draw(w_e1), draw(w_e1), draw(w_h3)
                i4 = (i1 + i2 - i3) % nk
                delta_e = (
                    ec_np[i1[:, 0], i1[:, 1], i1[:, 2]]
                    + ec_np[i2[:, 0], i2[:, 1], i2[:, 2]]
                    - ehh_np[i3[:, 0], i3[:, 1], i3[:, 2]]
                    - ec_np[i4[:, 0], i4[:, 1], i4[:, 2]]
                )
                gamma_life = 0.008
                hw_lo_hgte = 0.017
                lorentz = (gamma_life / math.pi) * (
                    1.0 / (delta_e * delta_e + gamma_life * gamma_life)
                    + 0.035 / ((np.abs(delta_e) - hw_lo_hgte) ** 2 + gamma_life * gamma_life)
                )
                rate_sl = float(lorentz.mean())
                standard_error = float(lorentz.std(ddof=1)) / math.sqrt(n_triads)
                eth_bulk = (0.18 / 1.18) * eg_min
                dos_scale = 1.0 / (math.pi * max(0.25 * eg_min, 0.02))
                rate_bulk = float(math.exp(-min(eth_bulk / max(kbt, 0.012), 12.0)) * dos_scale)
                supp = rate_bulk / rate_sl
                rec = {
                    "dot_diameter_nm": d_nm,
                    "neck_ratio": nr,
                    "temperature_K": temp_k,
                    "eg_min_eV": round(eg_min, 5),
                    "conduction_miniband_width_eV": round(w_c, 5),
                    "seed": seed,
                    "phase_space_per_eV": rate_sl,
                    "phase_space_standard_error_per_eV": standard_error,
                    "bulk_proxy_per_eV": rate_bulk,
                    "bulk_to_lattice_proxy_ratio": supp,
                }
                records.append(rec)
                if supp > best_supp and temp_k <= 150.0:
                    best_supp = supp
                    best_rec = rec
    return {
        "question_id": "Q1_auger_phase_space_blockade",
        "bz_k_grid": [nk, nk, nk],
        "schema": "kane3d.auger-phase-space.v2",
        "scope": "Thermal phase-space estimate and empirical bulk proxy. No absolute Auger rate.",
        "backend": "numpy" if xp is np else "cupy bands, numpy sampling",
        "requested_gpu": bool(use_gpu), "n_triads": n_triads,
        "max_proxy_ratio_at_or_below_150K": best_supp,
        "max_proxy_sample": best_rec,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "grid_records": records,
    }


def simulate_q2_hgte_meg_solid_survival(*, use_gpu: bool = False, smoke: bool = False) -> dict[str, Any]:
    """Compare competing phenomenological rates with a four-state Markov model."""
    t0 = time.perf_counter()
    xp = cp if (use_gpu and _HAS_CUPY) else np

    n_k = 8 if smoke else 24
    k_1d = xp.linspace(-math.pi, math.pi, n_k, endpoint=False, dtype=xp.float64)
    kx, ky, kz = xp.meshgrid(k_1d, k_1d, k_1d, indexing="ij")
    cos_sum = xp.cos(kx) + xp.cos(ky) + xp.cos(kz)
    sin_sq = xp.sin(kx) ** 2 + xp.sin(ky) ** 2 + xp.sin(kz) ** 2

    eg_0_eV = 0.500
    n_e_bins = 256 if smoke else 512
    e_max_eV = 2.40
    de = e_max_eV / float(n_e_bins)

    neck_ratios = [0.28, 0.44, 0.60] if smoke else [0.24, 0.32, 0.40, 0.48, 0.56, 0.64]
    hv_over_eg_grid = [2.0, 2.8, 3.6] if smoke else [1.8, 2.1, 2.4, 2.7, 3.0, 3.3, 3.6]
    trap_fractions = [0.0, 0.12] if smoke else [0.0, 0.04, 0.12, 0.24]

    max_prob_conservation_res = 0.0
    max_branch_error = 0.0
    sweep_rows: list[dict[str, Any]] = []

    for nr in neck_ratios:
        t_e_eV = 0.028 * ((nr / 0.50) ** 2.15)
        t_h_eV = 0.0075 * ((nr / 0.50) ** 2.15)
        v_so_eV = 0.014 * (nr / 0.50)

        m_dirac = 0.5 * eg_0_eV - 2.0 * (t_e_eV + t_h_eV) * (3.0 - cos_sum)
        e_rad = xp.sqrt(m_dirac * m_dirac + (2.0 * v_so_eV) ** 2 * sin_sq)
        asym = (t_e_eV - t_h_eV) * cos_sum
        ec_k = xp.maximum(0.05, asym + e_rad)
        ev_k = xp.minimum(-0.05, asym - e_rad)
        eg_eff = float(xp.min(ec_k - ev_k))

        ec_base = cp.asnumpy(ec_k).ravel() if (use_gpu and _HAS_CUPY) else np.asarray(ec_k).ravel()
        eh_base = cp.asnumpy(-ev_k).ravel() if (use_gpu and _HAS_CUPY) else np.asarray(-ev_k).ravel()

        ec_shells = np.concatenate(
            [
                ec_base,
                ec_base + 0.22 + 0.8 * t_e_eV,
                ec_base + 0.23 + 1.1 * t_e_eV,
                ec_base + 0.24 + 1.3 * t_e_eV,
                ec_base + 0.48 + 1.8 * t_e_eV,
                ec_base + 0.50 + 2.0 * t_e_eV,
                ec_base + 0.74 + 2.4 * t_e_eV,
            ]
        )
        eh_shells = np.concatenate(
            [
                eh_base,
                eh_base + 0.08 + 0.8 * t_h_eV,
                eh_base + 0.09 + 1.1 * t_h_eV,
                eh_base + 0.19 + 1.6 * t_h_eV,
            ]
        )

        hist_e, _ = np.histogram(ec_shells, bins=n_e_bins, range=(0.0, e_max_eV), density=False)
        hist_h, _ = np.histogram(eh_shells, bins=n_e_bins, range=(0.0, e_max_eV), density=False)
        e_grid = (np.arange(n_e_bins, dtype=np.float64) + 0.5) * de
        rho_cont_e = 1.6 * np.sqrt(np.maximum(0.0, e_grid - float(np.min(ec_base))))
        rho_cont_h = 2.2 * np.sqrt(np.maximum(0.0, e_grid - float(np.min(eh_base))))
        rho_e = (hist_e.astype(np.float64) / float(ec_base.size)) + rho_cont_e * de
        rho_h = (hist_h.astype(np.float64) / float(eh_base.size)) + rho_cont_h * de

        n_fft = 4 * n_e_bins
        fe = np.fft.rfft(rho_e, n=n_fft)
        fh = np.fft.rfft(rho_h, n=n_fft)
        rho_2e1h = np.maximum(0.0, np.fft.irfft(fe * fe * fh, n=n_fft)[: 2 * n_e_bins]) / max(de, 1.0e-9)
        rho_2h1e = np.maximum(0.0, np.fft.irfft(fh * fh * fe, n=n_fft)[: 2 * n_e_bins]) / max(de, 1.0e-9)
        rho_final_meg = 0.5 * (rho_2e1h + rho_2h1e)

        loc_factor = 1.0 / ((1.0 + 2.20 * (nr ** 2)) ** 2)
        v_coul_eV = 0.022 * loc_factor
        gamma_deph_eV = 0.020
        k_hop_ps = (2.0 * math.pi / HBAR_EV_PS) * (6.0 * (t_e_eV ** 2)) / max(gamma_deph_eV, 1.0e-4) * 0.012
        k_cool_ps = 0.75 * (1.0 + 0.9 * (nr ** 2))

        for hv_ratio in hv_over_eg_grid:
            hv_eV = hv_ratio * eg_0_eV
            if hv_eV < 2.0 * eg_0_eV:
                k_meg_ps = 0.0
            else:
                # The three histogram centres sum to (index + 3/2) de.
                final_centres = (np.arange(rho_final_meg.size) + 1.5) * de
                jdos_val = float(np.interp(hv_eV, final_centres, rho_final_meg, left=0., right=0.))
                thresh_turnon = ((hv_eV - 2.0 * eg_0_eV) / eg_0_eV) ** 1.5
                k_meg_ps = (2.0 * math.pi / HBAR_EV_PS) * (v_coul_eV ** 2) * jdos_val * thresh_turnon * 0.012

            for f_trap in trap_fractions:
                k_trap_ps = 2.40 * f_trap * (1.0 + 2.5 * (nr ** 2))
                k_tot = k_meg_ps + k_hop_ps + k_cool_ps + k_trap_ps
                r_mat = np.zeros((4, 4), dtype=np.float64)
                if k_tot > 0.0:
                    r_mat[0, 0] = -k_tot
                    r_mat[0, 1] = k_meg_ps
                    r_mat[0, 2] = k_hop_ps + k_cool_ps
                    r_mat[0, 3] = k_trap_ps

                u_prop = la.expm(25.0 * r_mat.T)
                p_final = u_prop @ np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                exact = np.r_[math.exp(-25.*k_tot),
                              -math.expm1(-25.*k_tot)*r_mat[0, 1:]/k_tot]
                branch_err = float(np.max(abs(p_final - exact)))
                if not (branch_err < 1.e-12 and np.min(p_final) >= -1.e-14):
                    raise ArithmeticError("Branch probabilities failed the competing-rates solution")
                max_branch_error = max(max_branch_error, branch_err)
                cons_res = abs(float(np.sum(p_final)) - 1.0)
                max_prob_conservation_res = max(max_prob_conservation_res, cons_res)

                iqe = float(2.0 * p_final[1] + 1.0 * p_final[2])
                sweep_rows.append(
                    {
                        "neck_ratio": round(nr, 4),
                        "t_e_meV": round(t_e_eV * 1.0e3, 4),
                        "effective_miniband_gap_eV": round(eg_eff, 5),
                        "hv_over_eg0": round(hv_ratio, 3),
                        "trap_fraction": round(f_trap, 4),
                        "k_meg_ps_inv": k_meg_ps,
                        "k_hop_dissoc_ps_inv": k_hop_ps,
                        "k_cool_ps_inv": k_cool_ps,
                        "k_trap_ps_inv": k_trap_ps,
                        "branch_probabilities": p_final.tolist(),
                        "meg_branching_efficiency": round(float(p_final[1]), 5),
                        "internal_quantum_efficiency": round(iqe, 5),
                    }
                )

    over_105 = [r for r in sweep_rows if r["internal_quantum_efficiency"] > 1.05 and r["trap_fraction"] <= 0.04]
    best_row = max(sweep_rows, key=lambda r: r["internal_quantum_efficiency"])
    return {
        "question_id": "Q2_hgte_qd_solid_meg_survival",
        "schema": "kane3d.meg-branching.v2",
        "scope": "Model yield at 25 ps. Hopping and cooling each count as one survivor.",
        "backend": "numpy-scipy" if xp is np else "cupy bands, numpy-scipy kinetics",
        "requested_gpu": bool(use_gpu),
        "observation_time_ps": 25.,
        "branch_order": ["initial", "multiplication", "hopping_or_cooling", "trap"],
        "max_exact_probability_error": max_branch_error,
        "reference_gap_eV": eg_0_eV,
        "bz_grid": [n_k, n_k, n_k],
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "max_markov_probability_conservation_residual": max_prob_conservation_res,
        "conservation_gate_passed": max_prob_conservation_res < 1.0e-12,
        "peak_iqe_point": best_row,
        "n_regimes_exceeding_105pct_iqe": len(over_105),
        "sweep_table": sweep_rows,
    }


def simulate_q3_q6_superlattice_phonons_and_cooling(*, use_gpu: bool = False, smoke: bool = False) -> dict[str, Any]:
    """Compute 6-branch folded CQD superlattice acoustic/librational phonons & HgTe cooling bottleneck."""
    t0 = time.perf_counter()
    xp = cp if (use_gpu and _HAS_CUPY) else np

    n_q = 8 if smoke else 28
    q_1d = xp.linspace(-math.pi, math.pi, n_q, endpoint=False, dtype=xp.float64)
    qx, qy, qz = xp.meshgrid(q_1d, q_1d, q_1d, indexing="ij")
    s2x = (xp.sin(0.5 * qx) ** 2).ravel()
    s2y = (xp.sin(0.5 * qy) ** 2).ravel()
    s2z = (xp.sin(0.5 * qz) ** 2).ravel()
    sqx = xp.sin(qx).ravel()
    sqy = xp.sin(qy).ravel()
    sqz = xp.sin(qz).ravel()

    d_nm = 6.0
    r_m = 0.5 * d_nm * 1.0e-9
    m_dot_kg = (4.0 / 3.0) * math.pi * (r_m ** 3) * 8070.0
    i_dot_kg_m2 = 0.4 * m_dot_kg * (r_m ** 2)

    neck_grid = [0.25, 0.45, 0.62] if smoke else [0.20, 0.30, 0.40, 0.50, 0.60, 0.68]
    max_dyn_herm_res = 0.0
    phonon_summary: list[dict[str, Any]] = []
    n_pts = int(qx.size)

    for nr in neck_grid:
        pitch_m = (d_nm + 0.45 * (1.0 - nr)) * 1.0e-9
        a_neck_m2 = math.pi * ((0.5 * nr * d_nm * 1.0e-9) ** 2)
        k_long = 1.8 + 0.32 * (4.2e10 * a_neck_m2 / max(0.35 * d_nm * 1.0e-9, 1.0e-10))
        k_trans = 0.45 * 1.8 + 0.28 * (1.6e10 * a_neck_m2 / max(0.35 * d_nm * 1.0e-9, 1.0e-10))
        k_rot = 0.22 * k_trans * (r_m ** 2)

        dyn = xp.zeros((n_pts, 6, 6), dtype=xp.complex128)
        dyn[:, 0, 0] = (4.0 / m_dot_kg) * (k_long * s2x + k_trans * (s2y + s2z))
        dyn[:, 1, 1] = (4.0 / m_dot_kg) * (k_long * s2y + k_trans * (s2x + s2z))
        dyn[:, 2, 2] = (4.0 / m_dot_kg) * (k_long * s2z + k_trans * (s2x + s2y))

        c_tl = (k_trans * r_m) / math.sqrt(m_dot_kg * i_dot_kg_m2)
        l_diag_base = (2.0 * k_trans * (r_m ** 2) + 4.0 * k_rot * (s2x + s2y + s2z)) / i_dot_kg_m2
        dyn[:, 3, 3] = l_diag_base
        dyn[:, 4, 4] = l_diag_base
        dyn[:, 5, 5] = l_diag_base

        dyn[:, 1, 5] = 1.0j * c_tl * sqx
        dyn[:, 5, 1] = -1.0j * c_tl * sqx
        dyn[:, 2, 4] = -1.0j * c_tl * sqx
        dyn[:, 4, 2] = 1.0j * c_tl * sqx
        dyn[:, 2, 3] = 1.0j * c_tl * sqy
        dyn[:, 3, 2] = -1.0j * c_tl * sqy
        dyn[:, 0, 5] = -1.0j * c_tl * sqy
        dyn[:, 5, 0] = 1.0j * c_tl * sqy
        dyn[:, 0, 4] = 1.0j * c_tl * sqz
        dyn[:, 4, 0] = -1.0j * c_tl * sqz
        dyn[:, 1, 3] = -1.0j * c_tl * sqz
        dyn[:, 3, 1] = 1.0j * c_tl * sqz

        herm_diff = float(xp.max(xp.abs(dyn - xp.swapaxes(dyn.conj(), -1, -2))))
        max_dyn_herm_res = max(max_dyn_herm_res, herm_diff)

        omega_sq = xp.linalg.eigvalsh(dyn)
        minimum = float(xp.min(omega_sq)) / float(xp.max(omega_sq))
        at_gamma = xp.sort(omega_sq[n_pts//2 + n_q*n_q//2 + n_q//2])
        if not (minimum >= -1.e-12 and float(xp.max(xp.abs(at_gamma[:3]))) < 1.e-12*float(at_gamma[3])):
            raise ArithmeticError("Unstable dynamical matrix or translational sum rule failed")
        freq_ghz = xp.sqrt(xp.maximum(0.0, omega_sq)) / (2.0 * math.pi * 1.0e9)
        max_ac_ghz = float(xp.max(freq_ghz[:, 2]))
        min_lib_ghz = float(xp.min(freq_ghz[:, 3]))
        v_sound_m_s = float(pitch_m * math.sqrt(k_long / m_dot_kg))
        l_ph_m = 2.5 * pitch_m * (0.30 + nr * nr)
        c_vol_300 = (6.0 * 1.380649e-23) / (pitch_m ** 3)
        kappa_coll_w_mk = (1.0 / 3.0) * c_vol_300 * v_sound_m_s * l_ph_m

        phonon_summary.append(
            {
                "neck_ratio": round(nr, 4),
                "min_over_max_squared_frequency": minimum,
                "gamma_zero_modes": 3,
                "sound_velocity_m_s": round(v_sound_m_s, 2),
                "max_folded_acoustic_freq_GHz": round(max_ac_ghz, 3),
                "min_librational_freq_GHz": round(min_lib_ghz, 3),
                "phononic_minigap_GHz": round(max(0.0, min_lib_ghz - max_ac_ghz), 3),
                "collective_mode_kappa_300K_W_mK": round(kappa_coll_w_mk, 5),
            }
        )

    cooling_comparison: list[dict[str, Any]] = []
    for mat_label, hbar_lo_eV, eps_inf, eps_s, is_inverted in [
        ("HgTe_inverted", 0.017, 15.2, 21.0, True),
        ("PbS_rocksalt", 0.026, 17.2, 169.0, False),
        ("CdTe_normal", 0.021, 7.1, 10.2, False),
    ]:
        pec_frohlich = (1.0 / eps_inf) - (1.0 / eps_s)
        for nr in (0.30, 0.52):
            spinor_overlap = 0.34 * (1.0 + 0.35 * nr) if is_inverted else 0.88
            tau_lo_ps = 0.28 / max(pec_frohlich * spinor_overlap * (hbar_lo_eV / 0.020), 1.0e-4)
            tau_sl_ac_ps = 14.5 / (0.25 + (nr ** 2.2) * spinor_overlap)
            tau_eff_cool_ps = 1.0 / ((1.0 / tau_lo_ps) + (1.0 / tau_sl_ac_ps))
            tau_transit_ps = 4.2 / max(nr ** 2, 0.04)
            cooling_comparison.append(
                {
                    "material": mat_label,
                    "is_inverted_gap": is_inverted,
                    "neck_ratio": nr,
                    "tau_total_cooling_ps": round(tau_eff_cool_ps, 3),
                    "ballistic_hot_carrier_extraction_efficiency": round(
                        tau_eff_cool_ps / (tau_eff_cool_ps + tau_transit_ps), 4
                    ),
                }
            )

    return {
        "question_id": "Q3_Q6_superlattice_phonons_and_inverted_cooling",
        "schema": "kane3d.phonon-and-cooling.v2",
        "scope": "Spring-model bands and a separate assumed cooling law. The rates do not use these bands.",
        "backend": "numpy" if xp is np else "cupy", "requested_gpu": bool(use_gpu),
        "q_grid": [n_q, n_q, n_q],
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "max_dynamical_matrix_hermiticity_residual": max_dyn_herm_res,
        "hermiticity_gate_passed": max_dyn_herm_res < 1.0e-12,
        "superlattice_folded_phonon_branches": phonon_summary,
        "intraband_hot_carrier_cooling_comparison": cooling_comparison,
    }


def simulate_q4_dyadic_polaronic_superabsorption(*, use_gpu: bool = False, smoke: bool = False) -> dict[str, Any]:
    """Return a passive, per-site extinction spectrum on the original detuning grid.

    The function name is retained. Schema v2 replaces the historical
    coherence-weighted score with spectral values and conservation checks.
    """
    from kane3d.discovery.dipole_response import evaluate_grid

    t0 = time.perf_counter()
    data = evaluate_grid(xp=cp if use_gpu and _HAS_CUPY else np, smoke=smoke)
    data.update(requested_gpu=bool(use_gpu), elapsed_seconds=round(time.perf_counter() - t0, 3))
    return data


def simulate_q5_floquet_topological_switching(*, use_gpu: bool = False, smoke: bool = False) -> dict[str, Any]:
    """Evaluate a circular-drive spectrum at all eight corners, without a topology claim.

    The public function name is retained for existing scripts. Schema v2
    retires the former Z2 count. The drive selects an axis and breaks
    ordinary time reversal, and a finite sample cannot certify a bulk gap.
    """
    from kane3d.discovery.periodic_drive import evaluate_grid

    t0 = time.perf_counter()
    data = evaluate_grid(xp=cp if use_gpu and _HAS_CUPY else np, smoke=smoke)
    data.update(requested_gpu=bool(use_gpu), elapsed_seconds=round(time.perf_counter() - t0, 3))
    return data


def _telegraph_periodogram(rates: np.ndarray, n: int, dt: float) -> np.ndarray:
    """Expected finite-record periodogram of exp(0.38 * sum(s_i)/sqrt(m)).

    Independent symmetric telegraph chains have E[s_i(0)s_i(t)] = exp(-2 r_i t).
    The nonlinear readout factorises in the autocorrelation. The triangular
    lag window accounts for a length-n record, and demeaning affects DC only.
    """
    x = .38 / math.sqrt(len(rates))
    corr = np.exp(-2 * rates[:, None] * dt * np.arange(n))
    covariance = (math.cosh(x)**(2 * len(rates)) *
                  np.expm1(np.log1p(math.tanh(x)**2 * corr).sum(axis=0)))
    ps = 2 * np.fft.rfft(covariance * (n - np.arange(n))).real - n*covariance[0]
    ps[0] = 0.
    return ps


def simulate_q7_ligand_telegraph_1f_noise(*, use_gpu: bool = False, smoke: bool = False) -> dict[str, Any]:
    """Fit a finite frequency band of a classical telegraph model with nonlinear readout."""
    t0 = time.perf_counter()
    xp = cp if (use_gpu and _HAS_CUPY) else np
    n_traj = 256 if smoke else 4096
    n_steps = 1024 if smoke else 4096
    dt_s = 1.0e-4
    freqs = np.fft.rfftfreq(n_steps, d=dt_s)
    mask = (freqs >= 5.) & (freqs <= 800.)
    logfreq = np.log10(freqs[mask])

    def fit(spectrum):
        band = spectrum[mask]
        if not np.all(np.isfinite(band) & (band > 0.)):
            raise ArithmeticError("Invalid simulated telegraph spectrum")
        y = np.log10(band)
        return {"exponent_alpha": float(-np.polyfit(logfreq, y, 1)[0]),
                "powerlaw_r2": float(np.corrcoef(logfreq, y)[0, 1]**2)}

    models: list[dict[str, Any]] = []
    for model_name, n_modes, spread_decades in [
        ("single_trap_lorentzian_rts", 1, 0.0),
        ("broad_ligand_residence_distribution", 16, 4.0),
    ]:
        rates = (np.array([120.]) if n_modes == 1 else np.logspace(-.5, 3.5, n_modes))
        seed = 20261224 + n_modes
        rng = np.random.default_rng(seed)
        # Probability of an odd number of jumps over dt, including multiple flips.
        p_flip = -.5 * np.expm1(-2 * rates * dt_s)
        total = xp.zeros(freqs.size)
        for start in range(0, n_traj, 128):
            size = min(128, n_traj - start)
            trace = xp.zeros((size, n_steps), dtype=xp.float64)
            for p in p_flip:
                flips = xp.asarray(rng.random((size, n_steps)) < p, dtype=xp.int32)
                init = xp.asarray(rng.integers(0, 2, size=(size, 1)), dtype=xp.int32)
                states = (init + xp.cumsum(flips, axis=1)) & 1
                trace += (2. * states - 1.) / math.sqrt(n_modes)
            current = xp.exp(.38 * trace)
            centered = current - current.mean(axis=1, keepdims=True)
            total += xp.sum(xp.abs(xp.fft.rfft(centered, axis=1))**2, axis=0)
        measured = np.asarray(total.tolist()) / n_traj
        expected = _telegraph_periodogram(rates, n_steps, dt_s)
        models.append({
            "ligand_kinetic_model": model_name, "seed": seed,
            "rate_spread_decades": spread_decades,
            "jump_rates_per_s": rates.tolist(),
            "transition_probabilities": p_flip.tolist(),
            "simulation": fit(measured), "analytic_mean_spectrum": fit(expected),
            "relative_band_power_error": float(abs(measured[mask].sum()/expected[mask].sum() - 1.)),
        })
    return {
        "schema": "kane3d.telegraph.v2",
        "question_id": "Q7_ligand_residence_telegraph_1f_noise",
        "scope": "Classical switching model and assumed exponential readout. Fits are band dependent.",
        "backend": "numpy" if xp is np else "cupy", "requested_gpu": bool(use_gpu),
        "n_trajectories": n_traj, "n_steps": n_steps, "dt_s": dt_s,
        "fitted_bins": int(mask.sum()), "fitted_band_Hz": [float(freqs[mask][0]), float(freqs[mask][-1])],
        "elapsed_seconds": round(time.perf_counter() - t0, 3), "models": models,
    }


def simulate_q10_ferroelectric_domain_wall_conveyor(*, use_gpu: bool = False, smoke: bool = False) -> dict[str, Any]:
    """Simulate 2D complex128 exciton wavepacket riding a pulsed moving & reversing domain wall."""
    t0 = time.perf_counter()
    xp = cp if (use_gpu and _HAS_CUPY) else np

    nx = 64 if smoke else 256
    ny = 32 if smoke else 128
    lx_nm = 160.0
    ly_nm = 80.0
    dx = lx_nm / float(nx)
    dy = ly_nm / float(ny)

    x_1d = (xp.arange(nx, dtype=xp.float64) - 0.5 * nx) * dx
    y_1d = (xp.arange(ny, dtype=xp.float64) - 0.5 * ny) * dy
    xx, yy = xp.meshgrid(x_1d, y_1d, indexing="ij")

    kx_1d = 2.0 * math.pi * xp.fft.fftfreq(nx, d=dx)
    ky_1d = 2.0 * math.pi * xp.fft.fftfreq(ny, d=dy)
    kxx, kyy = xp.meshgrid(kx_1d, ky_1d, indexing="ij")
    k_sq = kxx * kxx + kyy * kyy

    hbar2_over_2m_eV_nm2 = 0.0380998212 / 0.35
    v0_trap_eV = 0.045
    w_dw_nm = 6.5
    k_y_conf = 6.0e-4
    sigma_y_nm = (hbar2_over_2m_eV_nm2 / (0.5 * k_y_conf)) ** 0.25
    s_pt = 0.5 * (-1.0 + math.sqrt(1.0 + 4.0 * v0_trap_eV * (w_dw_nm ** 2) / hbar2_over_2m_eV_nm2))

    velocities_nm_ps = [0.0, 50.0, 185.0, 320.0] if smoke else [0.0, 20.0, 50.0, 90.0, 135.0, 185.0, 250.0, 340.0]
    t_total_ps = 0.30 if smoke else 0.45
    n_steps = 450 if smoke else 2400
    dt_ps = t_total_ps / float(n_steps)
    kin_prop = xp.exp(-1.0j * (hbar2_over_2m_eV_nm2 * k_sq) * (dt_ps / HBAR_EV_PS))

    x_init_nm = -24.0
    psi0 = (
        (1.0 / (xp.cosh(xp.minimum(20.0, xp.abs(xx - x_init_nm) / w_dw_nm)) ** s_pt))
        * xp.exp(-(yy ** 2) / (2.0 * (sigma_y_nm ** 2)))
    ).astype(xp.complex128)
    psi0 = psi0 / xp.sqrt(xp.sum(xp.abs(psi0) ** 2) * dx * dy)

    max_unitarity_drift = 0.0
    conveyor_runs: list[dict[str, Any]] = []
    t_rev = 0.60 * t_total_ps
    turn_step = int(round(0.60 * n_steps))

    for v_wall in velocities_nm_ps:
        v_eff = float(v_wall)
        psi = psi0.copy()
        capture_at_turnaround = 0.0

        for step in range(n_steps):
            t_mid = (step + 0.5) * dt_ps
            if t_mid <= t_rev:
                x_w = x_init_nm + (v_eff * t_rev / math.pi) * (1.0 - math.cos(math.pi * t_mid / t_rev))
            else:
                t_rem = t_total_ps - t_rev
                tau_b = min(1.0, (t_mid - t_rev) / max(t_rem, 1.0e-9))
                x_turn = x_init_nm + (2.0 * v_eff * t_rev / math.pi)
                x_w = x_turn - (v_eff * t_rem / math.pi) * (1.0 - math.cos(math.pi * tau_b))

            dx_w = (xx - x_w + 0.5 * lx_nm) % lx_nm - 0.5 * lx_nm
            sech_sq = 1.0 / (xp.cosh(xp.minimum(20.0, xp.abs(dx_w) / w_dw_nm)) ** 2)
            v_pot = -v0_trap_eV * sech_sq + 0.5 * k_y_conf * (yy ** 2)
            half_pot = xp.exp(-0.5j * v_pot * (dt_ps / HBAR_EV_PS))

            psi = half_pot * psi
            psi = xp.fft.ifft2(kin_prop * xp.fft.fft2(psi))
            psi = half_pot * psi

            if step == turn_step - 1:
                prob = xp.abs(psi) ** 2
                at_turn = x_init_nm + 2.0 * v_eff * t_rev / math.pi
                dx_turn = (xx - at_turn + 0.5 * lx_nm) % lx_nm - 0.5 * lx_nm
                capture_at_turnaround = float(xp.sum(prob * (xp.abs(dx_turn) <= 2.0 * w_dw_nm)) * dx * dy)

        prob_end = xp.abs(psi) ** 2
        norm_end = float(xp.sum(prob_end) * dx * dy)
        max_unitarity_drift = max(max_unitarity_drift, abs(norm_end - 1.0))

        x_turn_end = x_init_nm + (2.0 * v_eff * t_rev / math.pi)
        x_w_end = x_turn_end - (2.0 * v_eff * (t_total_ps - t_rev) / math.pi)
        dx_end = (xx - x_w_end + 0.5 * lx_nm) % lx_nm - 0.5 * lx_nm
        roundtrip_capture = float(xp.sum(prob_end * (xp.abs(dx_end) <= 2.0 * w_dw_nm)) * dx * dy)

        conveyor_runs.append(
            {
                "effective_v_wall_nm_ps": round(v_eff, 4),
                "forward_conveyor_capture_fraction": capture_at_turnaround,
                "post_reversal_capture_fraction": roundtrip_capture,
                "norm_conservation_residual": abs(norm_end - 1.0),
            }
        )

    pinned = [r["effective_v_wall_nm_ps"] for r in conveyor_runs if r["forward_conveyor_capture_fraction"] >= 0.50]
    v_crit = max(pinned, default=None)
    return {
        "question_id": "Q10_moving_ferroelectric_domain_wall_exciton_conveyor",
        "grid_shape": [nx, ny],
        "n_time_steps": n_steps,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "max_unitarity_norm_residual": max_unitarity_drift,
        "unitarity_gate_passed": max_unitarity_drift < 1.0e-10,
        "schema": "kane3d.moving-well.v2",
        "scope": "Largest sampled peak speed with at least half the probability within two well widths at reversal.",
        "backend": "numpy" if xp is np else "cupy", "requested_gpu": bool(use_gpu),
        "duration_ps": t_total_ps,
        "max_sampled_half_capture_speed_nm_ps": v_crit,
        "velocity_sweep": conveyor_runs,
    }


def evaluate_3d_transverse_slab_crossover(*, tier: str = "cpu-ci", smoke: bool = False) -> dict[str, Any]:
    """Evaluate screen-level geometry changes under the requested precision policy."""
    t0 = time.perf_counter()
    lz_val = 6 if smoke else 16
    widths = [1, 2] if smoke else [1, 2, 3, 4]
    n_seeds = 2 if smoke else 6
    cfgs = get_canonical_discovery_configs(lz=lz_val, seed=101)

    max_unitarity_res = 0.0
    max_kirchhoff_res = 0.0
    stack_reports: list[dict[str, Any]] = []

    for z_key in ("A1", "A2", "A4"):
        meta = CHAMPION_BARE_MDL_LAWS[z_key]
        base_cfg = cfgs[z_key]
        node = parse_and_verify_bare_expression(str(meta["expression"]))
        geom_rows: list[dict[str, Any]] = []
        for w in widths:
            eff_seeds = min(n_seeds, 3) if (w == 4 and base_cfg.material == "CsPbBr3") else n_seeds
            res_list = []
            for s_idx in range(eff_seeds):
                cfg_w = replace(base_cfg, nx=w, ny=w, lz=lz_val, seed=1000 * w + 37 * s_idx + 17)
                prefer_c64 = tier not in {"colab-a100", "cpu-ci"}
                res = evaluate_oracle_comparison(cfg_w, tier=tier, prefer_c64_sweep=prefer_c64)
                max_unitarity_res = max(max_unitarity_res, float(res.unitarity_residual))
                max_kirchhoff_res = max(max_kirchhoff_res, float(res.kirchhoff_current_residual))
                res_list.append(res)

            y_true = np.array(
                [extract_target_observable(r, str(meta["target_observable"])) for r in res_list],
                dtype=np.float64,
            )
            f_rows = [extract_typed_features(r) for r in res_list]
            y_pred = evaluate_node_batch(node, f_rows)
            rel_err = np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), 1.0e-9)
            geom_rows.append(
                {
                    "shape": [w, w, lz_val],
                    "n_dots": w * w * lz_val,
                    "n_samples": len(res_list),
                    "samples": [
                        {"seed": 1000*w + 37*i + 17,
                         "hamiltonian_sha256": item.extra_observables["hamiltonian_sha256"],
                         "target": float(y_true[i]), "prediction": float(y_pred[i]),
                         "relative_error": float(rel_err[i]),
                         "precision_policy": item.precision_policy,
                         "energy_grid_points": item.extra_observables["energy_grid_points"],
                         "probe_model": item.extra_observables["current_probe_model"],
                         "trap_channel_model": item.extra_observables["trap_channel_model"],
                         "probe_fallback": item.extra_observables["voltage_probe_fallback"]}
                        for i, item in enumerate(res_list)
                    ],
                    "mean_target_observable": round(float(np.mean(y_true)), 5),
                    "mean_mdl_law_prediction": round(float(np.mean(y_pred)), 5),
                    "median_out_of_geometry_rel_err": round(float(np.median(rel_err)), 5),
                }
            )
        stack_reports.append(
            {
                "zone": z_key,
                "target_observable": meta["target_observable"],
                "expression": meta["expression"],
                "transverse_scaling": geom_rows,
            }
        )

    return {
        "study_id": "true_3d_transverse_slab_crossover",
        "backend": "numpy-scipy-cpu",
        "scope": "Geometry screen with fresh structural draws at each width. Thermal convergence untested.",
        "relative_error_denominator_floor": 1.e-9,
        "tier": tier,
        "lz": lz_val,
        "widths_tested": widths,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "max_unitarity_residual": max_unitarity_res,
        "max_kirchhoff_residual": max_kirchhoff_res,
        "conservation_gates_passed": max(max_unitarity_res, max_kirchhoff_res) < 1.0e-10,
        "stacks": stack_reports,
    }
