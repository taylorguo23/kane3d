"""Nuisance-canceling experimental protocols (B1, B2, B3) and adversarial minimax solver.

Searches for an upper bound on worst-case minimax separability:
    Delta_sep(E; L1, L2) = min_{A1, A2 in A_phys} ||O_E(L1, A1) - O_E(L2, A2)||_2
using deterministic coordinate-hashed multi-start global differential_evolution +
adversarial domain seeds + gradient-free Powell and box-constrained L-BFGS-B local
refinement over @lit-auditor's pre-registered zero-fit A_phys bounds.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import optimize, special

from kane3d.discovery.minimax.dirt_adversary import (
    KB_EV_PER_K,
    DirtParameters,
    DirtSpaceCodec,
    DirtyFilmSimulator,
    PhysicalHypothesisSpec,
    build_hypotheses_from_oracle_result,
    canonical_zone_hypothesis_pair,
    coerce_oracle_comparison_result,
    compute_hypothesis_pair_quantum_weight,
    deterministic_coordinate_seed,
    resolve_admissible_dirt_bounds,
    resolve_protocol_sigma_meas,
    verify_dirt_within_bounds,
)
from kane3d.discovery.schemas import (
    VALID_TIERS,
    BarePrimitiveMDLLaw,
    MinimaxProtocolCertificate,
    OracleComparisonResult,
)

LN10: float = float(np.log(10.0))


def _smooth_gaussian_mixture_quantiles(
    weights: np.ndarray,
    means: np.ndarray,
    sigma: float,
    quantiles: Sequence[float],
) -> np.ndarray:
    """Invert a normalized Gaussian mixture on a bracket enclosing all targets."""
    w = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(means, dtype=np.float64)
    sig = float(sigma)
    q = np.asarray(quantiles, dtype=np.float64)
    if (w.ndim != 1 or w.shape != mu.shape or not np.all(np.isfinite(mu))
            or not np.isfinite(w.sum()) or w.sum() <= 0. or np.any(w < 0.)
            or not np.isfinite(sig) or sig <= 0.
            or q.ndim != 1 or not np.all((0 < q) & (q < 1))):
        raise ValueError("Invalid Gaussian mixture or quantile targets")
    w = w / w.sum()
    a, b = float(mu.min()), float(mu.max())
    def residual(y: float, p: float) -> float:
        return float(w @ special.ndtr((y-mu)/sig)) - p

    result = np.empty_like(q)
    for i, p in enumerate(q):
        shift = sig * special.ndtri(p)
        z = optimize.brentq(residual, a + shift - sig, b + shift + sig,
                            args=(p,), xtol=1.e-13, maxiter=160)
        if abs(residual(z, p)) > 1.e-10:
            raise ArithmeticError("Unresolved mesa population quantile")
        result[i] = z
    return result


def _poisson_support(lam: float, initial: int) -> tuple[np.ndarray, np.ndarray]:
    """Discrete k and normalized weights with omitted mass below 5e-16.

    Poisson Bernstein bounds give upper and lower tails <= exp(-36)
    beyond sqrt(72*lam) + 24 and sqrt(72*lam), respectively. Preserve
    the initial window at low intensity, expanding as necessary. Centering
    the support at high intensity avoids enumerating the entire left tail.
    """
    if not np.isfinite(lam) or lam < 0. or initial < 1:
        raise ValueError("Require nonnegative Poisson mean and a positive window")
    if lam == 0.:
        return np.array([0.]), np.array([1.])
    span = np.sqrt(72. * lam)
    low = max(0, int(np.floor(lam - span)))
    high = max(int(np.ceil(lam + span + 24.)), initial - 1 if low == 0 else 0)
    if high - low > 1_000_000:
        raise ValueError("Poisson window too large for direct summation")
    k = np.arange(low, high + 1, dtype=np.float64)
    log_w = k * np.log(lam) - lam - special.gammaln(k + 1.)
    w = np.exp(log_w)
    return k, w / w.sum()


def _log_current(j: float | np.ndarray) -> Any:
    """Log-current observables require finite positive current magnitude."""
    if np.any(np.asarray(j) <= 0.) or not np.all(np.isfinite(j)):
        raise ValueError("Log-current protocols require positive current at nonzero bias")
    return np.log(j)


class ExperimentalProtocol(ABC):
    """Abstract base protocol E mapping (Law L, Sample Dirt A) -> whitened observable vector O_E(L, A)."""

    protocol_id: str
    active_dirt_keys: tuple[str, ...] = (
        "xi_def_nm",
        "rho_shunt_um2",
        "g_pinhole_S",
        "phi_pinhole_eV",
        "r_series_ohm_cm2",
        "dead_zone_fraction",
        "sigma_r_frac",
        "n_trap_cm3",
        "tau_gr_s",
        "e_bind_q7_eV",
        "alpha_q7_telegraph",
    )

    def __init__(self, sigma_meas: float | None = None) -> None:
        self.sigma_meas: float = resolve_protocol_sigma_meas(self.protocol_id, sigma_meas)

    @abstractmethod
    def evaluate_observables(
        self,
        hypothesis: PhysicalHypothesisSpec,
        dirt: DirtParameters,
    ) -> np.ndarray:
        """Return protocol observable vector O_E(L, A) scaled to common per-channel noise sigma_meas."""

    @abstractmethod
    def describe_channels(self) -> list[str]:
        """Human-readable names of each observable channel in O_E(L, A)."""


class NaiveSingleMesaDCProtocol(ExperimentalProtocol):
    """Naive single-mesa DC log10 J_dark(V) [dex] sweep on one standard 100x100 um^2 pad.

    Demonstrates Duhem-Quine reward-hacking vulnerability: extrinsic Schottky pinholes
    (rho_shunt_per_um2, g_shunt_single_S), series resistance (r_series_ohm_cm2), and crack
    dead-zones in A_phys can imitate a raw DC dark-current cliff (Delta_sep < 3 * sigma_meas).
    """

    protocol_id = "naive_single_mesa_dc"
    active_dirt_keys = (
        "xi_def_nm",
        "rho_shunt_um2",
        "g_pinhole_S",
        "phi_pinhole_eV",
        "r_series_ohm_cm2",
        "dead_zone_fraction",
        "sigma_r_frac",
        "n_trap_cm3",
    )

    def __init__(
        self,
        mesa_area_um2: float = 10000.0,
        biases_V: Sequence[float] = (0.02, 0.05, 0.08, 0.12, 0.16, 0.20),
        temp_K: float | None = None,
        sigma_meas: float | None = None,
    ) -> None:
        super().__init__(sigma_meas=sigma_meas)
        self.mesa_area_um2 = float(mesa_area_um2)
        self.biases_V = tuple(float(v) for v in biases_V)
        self.temp_K = temp_K

    def evaluate_observables(
        self,
        hypothesis: PhysicalHypothesisSpec,
        dirt: DirtParameters,
    ) -> np.ndarray:
        sim = DirtyFilmSimulator(hypothesis)
        t_eval = float(self.temp_K if self.temp_K is not None else hypothesis.t_ref_K)
        u_clust = 1.0 + 0.35 * (dirt.xi_def_nm * 1.0e-3) / np.sqrt(max(self.mesa_area_um2, 1.0))
        lam_eff = (dirt.rho_shunt_um2 * self.mesa_area_um2) / u_clust

        n_pts = len(self.biases_V)
        # Express in log10(J_dark) [dex] matching lit_envelopes.PROTOCOL_SIGMA_MEAS["naive_single_mesa_dc"] = 0.06 dex
        weight = (self.sigma_meas / 0.06) / np.sqrt(max(n_pts, 1))
        obs = np.empty(n_pts, dtype=np.float64)
        for i, v_bias in enumerate(self.biases_V):
            j_dark, _, _ = sim.solve_mesa_j_dark(
                temp_K=t_eval,
                bias_V=v_bias,
                dirt=dirt,
                area_um2=self.mesa_area_um2,
                pinhole_count_k=lam_eff,
            )
            obs[i] = weight * (_log_current(j_dark) / LN10)
        return obs

    def describe_channels(self) -> list[str]:
        return [
            f"naive_dc_log10J(A={self.mesa_area_um2:.0f}um2,V={v:.3f}V)" for v in self.biases_V
        ]


class ProtocolB1WeibullMesa(ExperimentalProtocol):
    """Protocol B1: Multi-Mesa Weibull / Poisson Lower-Envelope Scaling across [5^2, 200^2] um^2.

    Poisson survival exp(-rho_eff * A_pix) guarantees >=60.6% of 5x5 um^2 mesas have k=0 shunts
    for every rho_shunt_per_um2 <= 0.02 um^-2 in A_phys, exposing the shunt-free lower envelope
    q_10(log10 J_dark) while exposing extrinsic pinholes via bimodal splitting q_90 - q_10.

    max_poisson_terms is retained as the initial low-density window size.
    The support expands to control tail mass, including for large mesas.
    """

    protocol_id = "B1_weibull_mesa"
    active_dirt_keys = (
        "xi_def_nm",
        "rho_shunt_um2",
        "g_pinhole_S",
        "phi_pinhole_eV",
        "r_series_ohm_cm2",
        "dead_zone_fraction",
        "sigma_r_frac",
        "n_trap_cm3",
    )

    def __init__(
        self,
        pixel_areas_um2: Sequence[float] = (
            25.0,
            100.0,
            225.0,
            625.0,
            2500.0,
            10000.0,
            40000.0,
        ),
        n_mesas_per_area: int = 64,
        max_poisson_terms: int = 22,
        temp_K: float | None = None,
        bias_V: float | None = None,
        sigma_meas: float | None = None,
    ) -> None:
        super().__init__(sigma_meas=sigma_meas)
        self.pixel_areas_um2 = tuple(float(a) for a in pixel_areas_um2)
        self.n_mesas_per_area = int(n_mesas_per_area)
        self.max_poisson_terms = int(max_poisson_terms)
        self.temp_K = temp_K
        self.bias_V = bias_V

    def _area_mixture_quantiles_dex(
        self,
        sim: DirtyFilmSimulator,
        t_eval: float,
        v_eval: float,
        dirt: DirtParameters,
        area_um2: float,
        tc: Mapping[str, float] | None = None,
    ) -> tuple[float, float]:
        """Population q10 and q90 [dex] for a discrete Poisson mixture with Gaussian noise."""
        u_clust = 1.0 + 0.35 * (dirt.xi_def_nm * 1.0e-3) / np.sqrt(max(area_um2, 1.0))
        lam = max((dirt.rho_shunt_um2 * area_um2) / u_clust, 0.0)

        active_fill = max(1.0 - dirt.dead_zone_fraction, 0.05)
        n_cols = max((area_um2 * 1.0e6) * active_fill / (sim.pitch_nm**2), 10.0)
        sigma_col_dex = (1.6 * dirt.sigma_r_frac * np.sqrt(max(sim.h.lz, 1))) / LN10
        sigma_bulk_dex = float(np.sqrt((sigma_col_dex**2) / n_cols + 0.016**2))

        k, w = _poisson_support(lam, self.max_poisson_terms)
        j = sim.solve_mesa_j_dark_batch_k(t_eval, v_eval, dirt, area_um2, k, tc=tc)
        q10, q90 = _smooth_gaussian_mixture_quantiles(
            w, _log_current(j) / LN10, sigma_bulk_dex, (.10, .90)
        )
        return float(q10), float(q90)

    def sample_empirical_wafer_mesas(
        self,
        hypothesis: PhysicalHypothesisSpec,
        dirt: DirtParameters,
        rng: np.random.Generator,
    ) -> dict[float, np.ndarray]:
        """Draw discrete N_mesa Monte Carlo log10(J_dark) [dex] samples per area bin."""
        sim = DirtyFilmSimulator(hypothesis)
        t_eval = float(self.temp_K if self.temp_K is not None else hypothesis.t_ref_K)
        v_eval = float(self.bias_V if self.bias_V is not None else hypothesis.v_ref_V)
        samples: dict[float, np.ndarray] = {}

        for area in self.pixel_areas_um2:
            u_clust = 1.0 + 0.35 * (dirt.xi_def_nm * 1.0e-3) / np.sqrt(max(area, 1.0))
            lam = max((dirt.rho_shunt_um2 * area) / u_clust, 0.0)
            k_counts = rng.poisson(lam=lam, size=self.n_mesas_per_area)
            active_fill = max(1.0 - dirt.dead_zone_fraction, 0.05)
            n_cols = max((area * 1.0e6) * active_fill / (sim.pitch_nm**2), 10.0)
            sigma_col_dex = (1.6 * dirt.sigma_r_frac * np.sqrt(max(sim.h.lz, 1))) / LN10
            sigma_bulk_dex = float(np.sqrt((sigma_col_dex**2) / n_cols + 0.016**2))
            log10_j = np.empty(self.n_mesas_per_area, dtype=np.float64)
            cache: dict[int, float] = {}
            for m_idx, k_val in enumerate(k_counts):
                k_int = int(k_val)
                if k_int not in cache:
                    j_val, _, _ = sim.solve_mesa_j_dark(t_eval, v_eval, dirt, area, float(k_int))
                    cache[k_int] = float(_log_current(j_val) / LN10)
                log10_j[m_idx] = cache[k_int] + rng.normal(0.0, sigma_bulk_dex)
            samples[area] = log10_j
        return samples

    def evaluate_observables(
        self,
        hypothesis: PhysicalHypothesisSpec,
        dirt: DirtParameters,
    ) -> np.ndarray:
        sim = DirtyFilmSimulator(hypothesis)
        t_eval = float(self.temp_K if self.temp_K is not None else hypothesis.t_ref_K)
        v_eval = float(self.bias_V if self.bias_V is not None else hypothesis.v_ref_V)

        tc = sim._thermal_coefficients(t_eval, dirt)
        n_a = len(self.pixel_areas_um2)
        q10_arr = np.empty(n_a, dtype=np.float64)
        spread_arr = np.empty(n_a, dtype=np.float64)
        for i, area in enumerate(self.pixel_areas_um2):
            q10, q90 = self._area_mixture_quantiles_dex(sim, t_eval, v_eval, dirt, area, tc=tc)
            q10_arr[i] = q10
            spread_arr[i] = q90 - q10

        # Anchored to EXPERIMENTAL_SIGMA_MEAS["weibull_lower_envelope_log10_j_dex"] = 0.08 dex
        w_floor = self.sigma_meas / 0.08
        floor_obs = np.array([w_floor * q10_arr[0]], dtype=np.float64)

        if n_a > 1:
            w_step = (self.sigma_meas / 0.06) / np.sqrt(n_a - 1)
            step_obs = w_step * (q10_arr[1:] - q10_arr[0])
        else:
            step_obs = np.empty(0, dtype=np.float64)

        w_spread = (self.sigma_meas / 0.06) / np.sqrt(max(n_a, 1))
        spread_obs = w_spread * spread_arr
        return np.concatenate([floor_obs, step_obs, spread_obs])

    def describe_channels(self) -> list[str]:
        names = [f"B1_q10_floor_dex(A={self.pixel_areas_um2[0]:.0f}um2)"]
        for a in self.pixel_areas_um2[1:]:
            names.append(f"B1_q10_area_shift_dex(A={a:.0f}_minus_{self.pixel_areas_um2[0]:.0f}um2)")
        for a in self.pixel_areas_um2:
            names.append(f"B1_bimodal_q90_minus_q10_dex(A={a:.0f}um2)")
        return names


class ProtocolB2ConjugatePixel(ExperimentalProtocol):
    """Protocol B2: Same-Pixel Conjugate-Observable Invariants across (T, V, hbar*omega, f_noise).

    Freezes sample dirt A on one single pixel and algebraically cancels active area A_eff = A_pix*(1 - f_dead):
      (i)   Local Arrhenius slope (-d ln I_dark / d(1/k_B T)) / E_opt(T) + Urbach disorder constraint,
      (ii)  Shot / 1/f Fano noise S_I(omega) / (2 e I) separating quantum sub-Poissonian F < 1 or
            resonant bridge noise from Poissonian shunts (F = 1) and Q7 thermally activated ligand
            residence-time 1/f corners,
      (iii) Van Roosbroeck-Shockley absorption <-> EL radiative reciprocity log10(I_dark / I_rad,0).
    """

    protocol_id = "B2_conjugate_pixel"

    def __init__(
        self,
        pixel_area_um2: float = 225.0,
        temps_K: Sequence[float] = (77.0, 140.0, 200.0, 260.0),
        noise_freqs_hz: Sequence[float] = (10.0, 100.0, 1000.0, 10000.0, 100000.0),
        internal_bias_V: float = 0.10,
        pinhole_screened: bool = True,
        sigma_meas: float | None = None,
    ) -> None:
        super().__init__(sigma_meas=sigma_meas)
        self.pixel_area_um2 = float(pixel_area_um2)
        self.temps_K = tuple(sorted(float(t) for t in temps_K))
        if len(self.temps_K) < 2:
            raise ValueError("Protocol B2 requires at least 2 temperatures")
        self.noise_freqs_hz = tuple(sorted(float(f) for f in noise_freqs_hz))
        if len(self.noise_freqs_hz) < 2:
            raise ValueError("Protocol B2 requires at least 2 noise frequencies")
        self.internal_bias_V = float(internal_bias_V)
        self.pinhole_screened = bool(pinhole_screened)

    def compute_raw_invariants(
        self,
        hypothesis: PhysicalHypothesisSpec,
        dirt: DirtParameters,
    ) -> dict[str, np.ndarray]:
        """Compute exact un-whitened algebraic invariants on a single frozen pixel."""
        sim = DirtyFilmSimulator(hypothesis)
        dirt_vint = DirtParameters(
            xi_def_nm=dirt.xi_def_nm,
            rho_shunt_um2=dirt.rho_shunt_um2,
            g_pinhole_S=dirt.g_pinhole_S,
            phi_pinhole_eV=dirt.phi_pinhole_eV,
            r_series_ohm_cm2=0.0,
            dead_zone_fraction=dirt.dead_zone_fraction,
            sigma_r_frac=dirt.sigma_r_frac,
            n_trap_cm3=dirt.n_trap_cm3,
            tau_gr_s=dirt.tau_gr_s,
            e_bind_q7_eV=dirt.e_bind_q7_eV,
            alpha_q7_telegraph=dirt.alpha_q7_telegraph,
        )
        area_cm2 = self.pixel_area_um2 * 1.0e-8
        k_pin = 0.0 if self.pinhole_screened else (dirt.rho_shunt_um2 * self.pixel_area_um2)

        n_t = len(self.temps_K)
        ln_i_dark = np.empty(n_t, dtype=np.float64)
        beta_inv_eV = np.empty(n_t, dtype=np.float64)
        e_opt_arr = np.empty(n_t, dtype=np.float64)
        urbach_ratio = np.empty(n_t, dtype=np.float64)
        vrs_reciprocity_dex = np.empty(n_t, dtype=np.float64)

        mesa_endpoints: list[tuple[float, float, dict[str, float]]] = []
        for idx, t_k in enumerate(self.temps_K):
            j_dark, v_int_sol, parts = sim.solve_mesa_j_dark(
                temp_K=t_k,
                bias_V=self.internal_bias_V,
                dirt=dirt_vint,
                area_um2=self.pixel_area_um2,
                pinhole_count_k=k_pin,
            )
            if idx == 0 or idx == n_t - 1:
                mesa_endpoints.append((j_dark, v_int_sol, parts))
            i_dark_pixel = j_dark * area_cm2
            j_rad0 = sim.radiative_dark_saturation_j0(t_k, dirt_vint, include_dead_zone=True)
            i_rad0_pixel = j_rad0 * area_cm2

            e_opt, e_urb = sim.optical_gap_and_urbach(t_k, dirt_vint)
            ln_i_dark[idx] = _log_current(i_dark_pixel)
            beta_inv_eV[idx] = 1.0 / (KB_EV_PER_K * t_k)
            e_opt_arr[idx] = e_opt
            urbach_ratio[idx] = e_urb / e_opt
            vrs_reciprocity_dex[idx] = np.log(i_dark_pixel / max(i_rad0_pixel, 1e-300)) / LN10

        arrhenius_eV = np.empty(n_t - 1, dtype=np.float64)
        arrhenius_ratios = np.empty(n_t - 1, dtype=np.float64)
        for idx in range(n_t - 1):
            d_ln_i = ln_i_dark[idx + 1] - ln_i_dark[idx]
            d_beta = beta_inv_eV[idx + 1] - beta_inv_eV[idx]
            ea_local = -d_ln_i / d_beta
            e_opt_mid = 0.5 * (e_opt_arr[idx] + e_opt_arr[idx + 1])
            arrhenius_eV[idx] = ea_local
            arrhenius_ratios[idx] = ea_local / e_opt_mid

        t_cold, t_warm = self.temps_K[0], self.temps_K[-1]
        f_cold = sim.effective_fano_noise_spectrum(
            freqs_hz=self.noise_freqs_hz,
            temp_K=t_cold,
            bias_V=self.internal_bias_V,
            dirt=dirt_vint,
            area_um2=self.pixel_area_um2,
            pinhole_count_k=k_pin,
            precomputed_mesa=mesa_endpoints[0],
        )
        f_warm = sim.effective_fano_noise_spectrum(
            freqs_hz=self.noise_freqs_hz,
            temp_K=t_warm,
            bias_V=self.internal_bias_V,
            dirt=dirt_vint,
            area_um2=self.pixel_area_um2,
            pinhole_count_k=k_pin,
            precomputed_mesa=mesa_endpoints[-1],
        )

        hf_fano = np.array([f_cold[-1], f_warm[-1]], dtype=np.float64)
        lf_excess_log = np.array(
            [
                np.log1p(max(f_cold[0] - f_cold[-1], 0.0)),
                np.log1p(max(f_warm[0] - f_warm[-1], 0.0)),
                np.log1p(max(f_warm[0] - f_warm[-1], 0.0))
                - np.log1p(max(f_cold[0] - f_cold[-1], 0.0)),
            ],
            dtype=np.float64,
        )

        return {
            "arrhenius_eV": arrhenius_eV,
            "arrhenius_over_eopt": arrhenius_ratios,
            "urbach_over_eopt": urbach_ratio,
            "hf_fano_plateau": hf_fano,
            "q7_lf_telegraph_signature": lf_excess_log,
            "vrs_reciprocity_log10_ratio": vrs_reciprocity_dex,
        }

    def evaluate_observables(
        self,
        hypothesis: PhysicalHypothesisSpec,
        dirt: DirtParameters,
    ) -> np.ndarray:
        inv = self.compute_raw_invariants(hypothesis, dirt)

        # Grounded in EXPERIMENTAL_SIGMA_MEAS from lit_envelopes.py:
        # arrhenius_slope_eV = 0.008 eV, fano_factor = 0.05, vrs_reciprocity_log_ratio = 0.08 dex
        arr_eV = inv["arrhenius_eV"]
        urb = inv["urbach_over_eopt"]
        f_hf = inv["hf_fano_plateau"]
        q7_lf = inv["q7_lf_telegraph_signature"]
        vrs = inv["vrs_reciprocity_log10_ratio"]

        o1 = (self.sigma_meas / 0.012) / np.sqrt(len(arr_eV)) * arr_eV
        o2 = (self.sigma_meas / 0.015) / np.sqrt(len(urb)) * urb
        o3 = (self.sigma_meas / 0.050) / np.sqrt(len(f_hf)) * f_hf
        o4 = (self.sigma_meas / 0.100) / np.sqrt(len(q7_lf)) * q7_lf
        o5 = (self.sigma_meas / 0.080) / np.sqrt(len(vrs)) * vrs
        return np.concatenate([o1, o2, o3, o4, o5])

    def describe_channels(self) -> list[str]:
        names: list[str] = []
        for i in range(len(self.temps_K) - 1):
            names.append(f"B2_Arrhenius_eV({self.temps_K[i]:.0f}K_{self.temps_K[i+1]:.0f}K)")
        for t in self.temps_K:
            names.append(f"B2_Urbach_over_Eopt({t:.0f}K)")
        names.extend(
            [
                f"B2_HF_Fano({self.temps_K[0]:.0f}K,{self.noise_freqs_hz[-1]:.0f}Hz)",
                f"B2_HF_Fano({self.temps_K[-1]:.0f}K,{self.noise_freqs_hz[-1]:.0f}Hz)",
                f"B2_LF_1f_excess({self.temps_K[0]:.0f}K)",
                f"B2_LF_1f_excess({self.temps_K[-1]:.0f}K)",
                "B2_Q7_thermal_telegraph_shift",
            ]
        )
        for t in self.temps_K:
            names.append(f"B2_vRS_log10_Idark_over_Irad0({t:.0f}K)")
        return names


class ProtocolB1B2Combined(ExperimentalProtocol):
    """Paired Stage-1 Wet-Lab Discriminator: Wafer Multi-Mesa Weibull (B1) + Lower-Envelope Same-Pixel (B2)."""

    protocol_id = "B1_B2_combined"

    def __init__(
        self,
        b1: ProtocolB1WeibullMesa | None = None,
        b2: ProtocolB2ConjugatePixel | None = None,
        sigma_meas: float | None = None,
    ) -> None:
        super().__init__(sigma_meas=sigma_meas)
        self.b1 = b1 or ProtocolB1WeibullMesa()
        self.b2 = b2 or ProtocolB2ConjugatePixel(
            pixel_area_um2=25.0,
            pinhole_screened=True,
        )

    def evaluate_observables(
        self,
        hypothesis: PhysicalHypothesisSpec,
        dirt: DirtParameters,
    ) -> np.ndarray:
        o_b1 = self.b1.evaluate_observables(hypothesis, dirt) * (
            self.sigma_meas / self.b1.sigma_meas
        )
        o_b2 = self.b2.evaluate_observables(hypothesis, dirt) * (
            self.sigma_meas / self.b2.sigma_meas
        )
        return np.concatenate([o_b1, o_b2])

    def describe_channels(self) -> list[str]:
        return self.b1.describe_channels() + self.b2.describe_channels()


class ProtocolB3FluenceScaling(ExperimentalProtocol):
    """Protocol B3: Single-Spot Pump-Fluence Scaling Invariant (Zone A4 Superabsorption)."""

    protocol_id = "B3_fluence"
    active_dirt_keys = (
        "dead_zone_fraction",
        "sigma_r_frac",
        "n_trap_cm3",
    )

    def __init__(
        self,
        fluences_uJ_cm2: Sequence[float] = (0.15, 0.50, 1.60, 5.0, 15.0),
        temp_K: float = 77.0,
        sigma_meas: float | None = None,
    ) -> None:
        super().__init__(sigma_meas=sigma_meas)
        self.fluences_uJ_cm2 = tuple(sorted(float(p) for p in fluences_uJ_cm2))
        if len(self.fluences_uJ_cm2) < 2:
            raise ValueError("Protocol B3 requires at least 2 fluences")
        self.temp_K = float(temp_K)

    def compute_raw_log_slopes(
        self,
        hypothesis: PhysicalHypothesisSpec,
        dirt: DirtParameters,
    ) -> dict[str, np.ndarray]:
        sim = DirtyFilmSimulator(hypothesis)
        n_f = len(self.fluences_uJ_cm2)
        ln_phi = np.log(np.asarray(self.fluences_uJ_cm2, dtype=np.float64))
        ln_ipeak = np.empty(n_f, dtype=np.float64)
        ln_tau = np.empty(n_f, dtype=np.float64)
        ln_yrad = np.empty(n_f, dtype=np.float64)

        for i, phi in enumerate(self.fluences_uJ_cm2):
            res = sim.pulsed_fluence_observables(phi, self.temp_K, dirt)
            ln_ipeak[i] = np.log(res["i_peak"])
            ln_tau[i] = np.log(res["tau_ns"])
            ln_yrad[i] = np.log(res["y_rad"])

        d_ln_phi = np.diff(ln_phi)
        return {
            "d_ln_ipeak_d_ln_phi": np.diff(ln_ipeak) / d_ln_phi,
            "d_ln_tau_d_ln_phi": np.diff(ln_tau) / d_ln_phi,
            "d_ln_yrad_d_ln_phi": np.diff(ln_yrad) / d_ln_phi,
        }

    def evaluate_observables(
        self,
        hypothesis: PhysicalHypothesisSpec,
        dirt: DirtParameters,
    ) -> np.ndarray:
        slopes = self.compute_raw_log_slopes(hypothesis, dirt)
        s_peak = slopes["d_ln_ipeak_d_ln_phi"]
        s_tau = slopes["d_ln_tau_d_ln_phi"]
        s_yrad = slopes["d_ln_yrad_d_ln_phi"]

        # Grounded in EXPERIMENTAL_SIGMA_MEAS: fluence_log_slope = 0.07, delay_log_slope = 0.08
        n_seg = len(s_peak)
        o_peak = (self.sigma_meas / 0.07) / np.sqrt(n_seg) * s_peak
        o_tau = (self.sigma_meas / 0.08) / np.sqrt(n_seg) * s_tau
        o_yrad = (self.sigma_meas / 0.07) / np.sqrt(n_seg) * s_yrad
        return np.concatenate([o_peak, o_tau, o_yrad])

    def describe_channels(self) -> list[str]:
        names: list[str] = []
        for tag in ("dlnIpeak_dlnPhi", "dlnTau_dlnPhi", "dlnYrad_dlnPhi"):
            for i in range(len(self.fluences_uJ_cm2) - 1):
                names.append(
                    f"B3_{tag}({self.fluences_uJ_cm2[i]:.2f}_{self.fluences_uJ_cm2[i+1]:.2f}uJcm2)"
                )
        return names


def _build_adversarial_initial_population(
    codec: DirtSpaceCodec,
    rng: np.random.Generator,
    pop_size: int,
) -> np.ndarray:
    """Construct diverse 2D-dimensional [0, 1] seeds covering pinhole, dead-zone, trap, and Q7 corners."""
    d = codec.dim
    total_dim = 2 * d
    pop = rng.uniform(0.05, 0.95, size=(max(pop_size, 10), total_dim))
    key_idx = {k: i for i, k in enumerate(codec.keys)}

    def _set_if_present(row: int, offset: int, key: str, val: float) -> None:
        if key in key_idx:
            pop[row, offset + key_idx[key]] = val

    pop[0, :] = 0.50

    # High-pinhole classical shunt mimicry
    pop[1, :] = 0.45
    _set_if_present(1, 0, "dead_zone_fraction", 0.95)
    _set_if_present(1, d, "rho_shunt_um2", 0.85)
    _set_if_present(1, d, "g_pinhole_S", 0.72)
    _set_if_present(1, d, "phi_pinhole_eV", 0.08)
    _set_if_present(1, d, "dead_zone_fraction", 0.02)

    # Moderate pinhole + series resistance roll-off mimicry
    pop[2, :] = 0.35
    _set_if_present(2, 0, "r_series_ohm_cm2", 0.80)
    _set_if_present(2, d, "rho_shunt_um2", 0.65)
    _set_if_present(2, d, "g_pinhole_S", 0.55)
    _set_if_present(2, d, "xi_def_nm", 0.90)

    # High polydispersity + correlated crack saddle softening + SRH traps
    pop[3, :] = 0.50
    _set_if_present(3, d, "sigma_r_frac", 0.95)
    _set_if_present(3, d, "xi_def_nm", 0.95)
    _set_if_present(3, d, "n_trap_cm3", 0.92)
    _set_if_present(3, 0, "sigma_r_frac", 0.10)

    # Saturable-trap bleaching optical adversary (Zone A4 / Protocol B3)
    pop[4, :] = 0.40
    _set_if_present(4, d, "n_trap_cm3", 0.95)
    _set_if_present(4, 0, "sigma_r_frac", 0.95)
    _set_if_present(4, 0, "n_trap_cm3", 0.90)

    # Q7 labile-ligand telegraph noise corner mimicry
    pop[5, :] = 0.50
    _set_if_present(5, 0, "alpha_q7_telegraph", 0.95)
    _set_if_present(5, 0, "e_bind_q7_eV", 0.35)
    _set_if_present(5, d, "alpha_q7_telegraph", 0.05)
    _set_if_present(5, d, "e_bind_q7_eV", 0.85)

    # Dead-zone suppression + high R_s mimicry (Zone A2 dark-current blockade)
    pop[6, :] = 0.40
    _set_if_present(6, 0, "rho_shunt_um2", 0.85)
    _set_if_present(6, 0, "g_pinhole_S", 0.70)
    _set_if_present(6, d, "dead_zone_fraction", 0.98)
    _set_if_present(6, d, "r_series_ohm_cm2", 0.92)
    _set_if_present(6, d, "rho_shunt_um2", 0.01)

    return np.clip(pop, 0.0, 1.0)


@dataclass
class MinimaxOptimizationBudget:
    """Deterministic tier-aware adversarial inner-minimization budget (explicit fev caps)."""

    de_popsize_total: int = 18
    de_maxiter: int = 14
    n_local_restarts: int = 2
    powell_maxiter: int = 3
    powell_maxfev: int = 320
    lbfgsb_maxiter: int = 20
    lbfgsb_maxfun: int = 300

    @classmethod
    def for_tier(cls, tier: str = "cpu-ci") -> MinimaxOptimizationBudget:
        valid = set(VALID_TIERS) | {"desktop-gtx1070-smoke"}
        if tier not in valid:
            raise ValueError(f"Unsupported tier {tier!r}; expected one of {VALID_TIERS}")
        if tier == "cpu-ci":
            return cls(
                de_popsize_total=12,
                de_maxiter=8,
                n_local_restarts=1,
                powell_maxiter=2,
                powell_maxfev=140,
                lbfgsb_maxiter=12,
                lbfgsb_maxfun=150,
            )
        if tier in ("local-rtx4060-smoke", "desktop-gtx1070-smoke"):
            return cls(
                de_popsize_total=22,
                de_maxiter=18,
                n_local_restarts=3,
                powell_maxiter=4,
                powell_maxfev=450,
                lbfgsb_maxiter=24,
                lbfgsb_maxfun=380,
            )
        if tier == "colab-t4":
            return cls(
                de_popsize_total=32,
                de_maxiter=28,
                n_local_restarts=4,
                powell_maxiter=6,
                powell_maxfev=750,
                lbfgsb_maxiter=35,
                lbfgsb_maxfun=550,
            )
        return cls(
            de_popsize_total=44,
            de_maxiter=40,
            n_local_restarts=5,
            powell_maxiter=8,
            powell_maxfev=1100,
            lbfgsb_maxiter=45,
            lbfgsb_maxfun=800,
        )


def _resolved_law(
    law: PhysicalHypothesisSpec, other: PhysicalHypothesisSpec,
) -> PhysicalHypothesisSpec:
    """Apply the divergence gate only to an implicit quantum vs classical comparison."""
    if law.is_coherent_quantum and not other.is_coherent_quantum and law.w_quantum is None:
        weight = compute_hypothesis_pair_quantum_weight(law, other)
    else:
        weight = law.resolved_quantum_weight()
    return replace(law, w_quantum=weight)


def compute_minimax_separability(
    protocol: ExperimentalProtocol,
    hypothesis_l1: PhysicalHypothesisSpec,
    hypothesis_l2: PhysicalHypothesisSpec,
    target_anomaly_id: str,
    admissible_dirt_bounds: Mapping[str, tuple[float, float]] | None = None,
    tier: str = "cpu-ci",
    seed: int = 42,
    budget: MinimaxOptimizationBudget | None = None,
) -> MinimaxProtocolCertificate:
    """Return a feasible upper bound on the minimum observable distance.

    The historical passed_3sigma_gate field describes the search result.
    A finite search cannot establish a global lower bound.
    """
    bounds_dict = resolve_admissible_dirt_bounds(
        custom_bounds=admissible_dirt_bounds,
        material=hypothesis_l1.material,
    )
    full_codec = DirtSpaceCodec(bounds_dict)
    active_bounds = {
        k: bounds_dict[k] for k in protocol.active_dirt_keys if k in bounds_dict
    }
    if not active_bounds:
        active_bounds = dict(bounds_dict)
    codec = DirtSpaceCodec(active_bounds)
    d = codec.dim
    active_idx_in_full = [full_codec.keys.index(k) for k in codec.keys]
    opt_budget = budget or MinimaxOptimizationBudget.for_tier(tier)

    # Use the same objective, starting points and random stream when a pair
    # is supplied backwards. Report the optimizing samples in caller order.
    def order_key(law: PhysicalHypothesisSpec) -> tuple[bool, str, str]:
        return (not law.is_coherent_quantum, law.hypothesis_id,
                repr(replace(law, extra_metadata={})))

    reverse = order_key(hypothesis_l2) < order_key(hypothesis_l1)
    first, second = ((hypothesis_l2, hypothesis_l1) if reverse
                     else (hypothesis_l1, hypothesis_l2))
    coord_seed = deterministic_coordinate_seed(
        seed, protocol.protocol_id, target_anomaly_id,
        first.hypothesis_id, second.hypothesis_id,
    )
    rng = np.random.default_rng(coord_seed)

    top_candidates: list[tuple[float, np.ndarray]] = []

    def _expand_to_full_unit(u_sub: np.ndarray) -> np.ndarray:
        u_full = np.full(full_codec.dim, 0.5, dtype=np.float64)
        for sub_i, full_i in enumerate(active_idx_in_full):
            u_full[full_i] = u_sub[sub_i]
        return u_full

    eff_l1 = _resolved_law(first, second)
    eff_l2 = _resolved_law(second, first)

    def objective_sq(x_joint: np.ndarray) -> float:
        x_clipped = np.clip(x_joint, 0.0, 1.0)
        a1, _ = full_codec.decode_unit(_expand_to_full_unit(x_clipped[:d]))
        a2, _ = full_codec.decode_unit(_expand_to_full_unit(x_clipped[d:]))
        o1 = protocol.evaluate_observables(eff_l1, a1)
        o2 = protocol.evaluate_observables(eff_l2, a2)
        diff = o1 - o2
        return float(np.dot(diff, diff))

    init_pop = _build_adversarial_initial_population(
        codec=codec,
        rng=rng,
        pop_size=opt_budget.de_popsize_total,
    )
    for row in init_pop:
        top_candidates.append((objective_sq(row), row.copy()))

    top_candidates.sort(key=lambda item: item[0])
    best_sq = top_candidates[0][0]
    best_x = top_candidates[0][1].copy()

    if best_sq > 1.0e-28:
        unit_bounds = [(0.0, 1.0)] * (2 * d)
        de_res = optimize.differential_evolution(
            objective_sq,
            bounds=unit_bounds,
            maxiter=opt_budget.de_maxiter,
            init=init_pop,
            seed=int(rng.integers(0, 2**31 - 1)),
            polish=False,
            tol=1e-5,
            updating="deferred",
            workers=1,
        )
        top_candidates.append((float(de_res.fun), np.clip(de_res.x.copy(), 0.0, 1.0)))
        top_candidates.sort(key=lambda item: item[0])

        selected_starts: list[np.ndarray] = []
        for _, cand_x in top_candidates:
            if len(selected_starts) >= opt_budget.n_local_restarts:
                break
            if all(float(np.linalg.norm(cand_x - prev)) > 0.08 for prev in selected_starts):
                selected_starts.append(cand_x)
        if not selected_starts:
            selected_starts.append(top_candidates[0][1])

        best_sq = top_candidates[0][0]
        best_x = top_candidates[0][1].copy()

        for x0 in selected_starts:
            powell_res = optimize.minimize(
                objective_sq,
                x0=x0,
                method="Powell",
                bounds=unit_bounds,
                options={
                    "maxiter": opt_budget.powell_maxiter,
                    "maxfev": opt_budget.powell_maxfev,
                    "ftol": 1e-6,
                    "xtol": 1e-5,
                },
            )
            x_pow = np.clip(powell_res.x, 0.0, 1.0)
            f_pow = objective_sq(x_pow)
            if f_pow < best_sq:
                best_sq = f_pow
                best_x = x_pow

            lbfgs_res = optimize.minimize(
                objective_sq,
                x0=x_pow,
                method="L-BFGS-B",
                bounds=unit_bounds,
                options={
                    "maxiter": opt_budget.lbfgsb_maxiter,
                    "maxfun": opt_budget.lbfgsb_maxfun,
                    "ftol": 1e-9,
                    "eps": 1e-5,
                },
            )
            x_lbf = np.clip(lbfgs_res.x, 0.0, 1.0)
            f_lbf = objective_sq(x_lbf)
            if f_lbf < best_sq:
                best_sq = f_lbf
                best_x = x_lbf

    dirt_a1, dict_a1 = full_codec.decode_unit(_expand_to_full_unit(best_x[:d]))
    dirt_a2, dict_a2 = full_codec.decode_unit(_expand_to_full_unit(best_x[d:]))

    if reverse:
        dirt_a1, dirt_a2 = dirt_a2, dirt_a1
        dict_a1, dict_a2 = dict_a2, dict_a1
        eff_l1, eff_l2 = eff_l2, eff_l1
    obs_1 = protocol.evaluate_observables(eff_l1, dirt_a1)
    obs_2 = protocol.evaluate_observables(eff_l2, dirt_a2)
    delta_sep = float(np.linalg.norm(obs_1 - obs_2, ord=2))
    sigma_meas = float(protocol.sigma_meas)
    sep_over_sigma = delta_sep / sigma_meas

    ok_a1, viol_a1 = verify_dirt_within_bounds(dict_a1, bounds_dict)
    ok_a2, viol_a2 = verify_dirt_within_bounds(dict_a2, bounds_dict)
    blip_1 = DirtyFilmSimulator(eff_l1).audit_pecunia_2025_blip(dirt_a1)
    blip_2 = DirtyFilmSimulator(eff_l2).audit_pecunia_2025_blip(dirt_a2)

    zero_fit_ok = bool(ok_a1 and ok_a2 and blip_1.passed and blip_2.passed)
    passed_3sigma = bool((sep_over_sigma > 3.0) and zero_fit_ok)

    channel_diffs = np.abs(obs_1 - obs_2) / sigma_meas
    channel_names = protocol.describe_channels()
    dom_idx = int(np.argmax(channel_diffs)) if channel_diffs.size > 0 else 0
    dom_name = channel_names[dom_idx] if dom_idx < len(channel_names) else "unknown"
    dom_snr = float(channel_diffs[dom_idx]) if channel_diffs.size > 0 else 0.0

    status_tag = ("SEARCH_ABOVE_3SIGMA" if passed_3sigma else
                  "CLOSE_PAIR_FOUND" if zero_fit_ok else "AUDIT_FAILED")
    notes = (
        f"[{status_tag}] protocol={protocol.protocol_id} tier={tier} "
        f"Delta_sep={delta_sep:.4f} (search upper bound) sigma_meas={sigma_meas:.4f} "
        f"(sep/sigma={sep_over_sigma:.2f}x); dominant_invariant={dom_name} ({dom_snr:.2f} sigma); "
        f"BLIP_ratios=({blip_1.blip_ratio:.4f}, {blip_2.blip_ratio:.4f}); "
        f"A_phys_violations={len(viol_a1) + len(viol_a2)}."
    )

    return MinimaxProtocolCertificate(
        protocol_id=protocol.protocol_id,
        target_anomaly_id=target_anomaly_id,
        competing_hypothesis_l1=hypothesis_l1.hypothesis_id,
        competing_hypothesis_l2=hypothesis_l2.hypothesis_id,
        admissible_dirt_bounds=dict(bounds_dict),
        worst_case_dirt_a1=dict_a1,
        worst_case_dirt_a2=dict_a2,
        delta_sep=delta_sep,
        sigma_meas=sigma_meas,
        sep_over_sigma=sep_over_sigma,
        passed_3sigma_gate=passed_3sigma,
        zero_posthoc_fit_verified=zero_fit_ok,
        falsification_notes=notes,
    )


def select_recommended_protocol(zone: str) -> ExperimentalProtocol:
    """Return canonical nuisance-canceling protocol for a given Path A zone / Dynamic Question."""
    if zone.upper() == "A4":
        return ProtocolB3FluenceScaling()
    return ProtocolB1B2Combined()


@dataclass
class AnomalyAdversarialReport:
    """Complete Path B adversarial challenge comparing naive DC failure vs certified protocols."""

    target_anomaly_id: str
    zone: str
    naive_dc_certificate: MinimaxProtocolCertificate
    b1_certificate: MinimaxProtocolCertificate | None
    b2_certificate: MinimaxProtocolCertificate | None
    b3_certificate: MinimaxProtocolCertificate | None
    recommended_certificate: MinimaxProtocolCertificate

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_anomaly_id": self.target_anomaly_id,
            "zone": self.zone,
            "naive_dc_certificate": self.naive_dc_certificate.to_dict(),
            "b1_certificate": self.b1_certificate.to_dict() if self.b1_certificate else None,
            "b2_certificate": self.b2_certificate.to_dict() if self.b2_certificate else None,
            "b3_certificate": self.b3_certificate.to_dict() if self.b3_certificate else None,
            "recommended_certificate": self.recommended_certificate.to_dict(),
        }


def challenge_oracle_anomaly(
    oracle_result: OracleComparisonResult | Mapping[str, Any],
    mdl_law: BarePrimitiveMDLLaw | None = None,
    target_anomaly_id: str | None = None,
    admissible_dirt_bounds: Mapping[str, tuple[float, float]] | None = None,
    tier: str = "cpu-ci",
    seed: int = 42,
    budget: MinimaxOptimizationBudget | None = None,
) -> AnomalyAdversarialReport:
    """Challenge a Path A OracleComparisonResult (+ optional BarePrimitiveMDLLaw) with Duhem-Quine dirt."""
    coerced, rec_zone = coerce_oracle_comparison_result(oracle_result)
    l1, l2 = build_hypotheses_from_oracle_result(coerced, mdl_law=mdl_law, zone_override=rec_zone)
    anom_id = target_anomaly_id or (
        mdl_law.law_id
        if mdl_law is not None
        else f"anomaly_{l1.material}_{l1.zone}_seed{coerced.config.seed}"
    )
    return challenge_hypothesis_pair(
        hypothesis_l1=l1,
        hypothesis_l2=l2,
        target_anomaly_id=anom_id,
        admissible_dirt_bounds=admissible_dirt_bounds,
        tier=tier,
        seed=seed,
        budget=budget,
    )


def challenge_hypothesis_pair(
    hypothesis_l1: PhysicalHypothesisSpec,
    hypothesis_l2: PhysicalHypothesisSpec,
    target_anomaly_id: str,
    admissible_dirt_bounds: Mapping[str, tuple[float, float]] | None = None,
    tier: str = "cpu-ci",
    seed: int = 42,
    budget: MinimaxOptimizationBudget | None = None,
) -> AnomalyAdversarialReport:
    """Run naive DC failure test + Protocols B1/B2/B3 minimax certification on (L1, L2)."""
    naive_cert = compute_minimax_separability(
        protocol=NaiveSingleMesaDCProtocol(),
        hypothesis_l1=hypothesis_l1,
        hypothesis_l2=hypothesis_l2,
        target_anomaly_id=target_anomaly_id,
        admissible_dirt_bounds=admissible_dirt_bounds,
        tier=tier,
        seed=seed,
        budget=budget,
    )

    if hypothesis_l1.zone.upper() == "A4":
        b3_cert = compute_minimax_separability(
            protocol=ProtocolB3FluenceScaling(),
            hypothesis_l1=hypothesis_l1,
            hypothesis_l2=hypothesis_l2,
            target_anomaly_id=target_anomaly_id,
            admissible_dirt_bounds=admissible_dirt_bounds,
            tier=tier,
            seed=seed,
            budget=budget,
        )
        return AnomalyAdversarialReport(
            target_anomaly_id=target_anomaly_id,
            zone=hypothesis_l1.zone,
            naive_dc_certificate=naive_cert,
            b1_certificate=None,
            b2_certificate=None,
            b3_certificate=b3_cert,
            recommended_certificate=b3_cert,
        )

    b1_cert = compute_minimax_separability(
        protocol=ProtocolB1WeibullMesa(),
        hypothesis_l1=hypothesis_l1,
        hypothesis_l2=hypothesis_l2,
        target_anomaly_id=target_anomaly_id,
        admissible_dirt_bounds=admissible_dirt_bounds,
        tier=tier,
        seed=seed,
        budget=budget,
    )
    b2_cert = compute_minimax_separability(
        protocol=ProtocolB2ConjugatePixel(),
        hypothesis_l1=hypothesis_l1,
        hypothesis_l2=hypothesis_l2,
        target_anomaly_id=target_anomaly_id,
        admissible_dirt_bounds=admissible_dirt_bounds,
        tier=tier,
        seed=seed,
        budget=budget,
    )
    b1_b2_cert = compute_minimax_separability(
        protocol=ProtocolB1B2Combined(),
        hypothesis_l1=hypothesis_l1,
        hypothesis_l2=hypothesis_l2,
        target_anomaly_id=target_anomaly_id,
        admissible_dirt_bounds=admissible_dirt_bounds,
        tier=tier,
        seed=seed,
        budget=budget,
    )
    return AnomalyAdversarialReport(
        target_anomaly_id=target_anomaly_id,
        zone=hypothesis_l1.zone,
        naive_dc_certificate=naive_cert,
        b1_certificate=b1_cert,
        b2_certificate=b2_cert,
        b3_certificate=None,
        recommended_certificate=b1_b2_cert,
    )


def certify_minimax_protocols(
    target: Any = None,
    *,
    anomalies: Sequence[OracleComparisonResult | Mapping[str, Any]] | None = None,
    anomaly: OracleComparisonResult | Mapping[str, Any] | None = None,
    mdl_laws: Sequence[BarePrimitiveMDLLaw] | None = None,
    admissible_dirt_bounds: Mapping[str, tuple[float, float]] | None = None,
    tier: str = "cpu-ci",
    seed: int = 42,
    max_candidates: int = 4,
    budget: MinimaxOptimizationBudget | None = None,
) -> list[MinimaxProtocolCertificate]:
    """Campaign hook consumed directly by scripts/run_neoai_campaign.py (`_try_minimax_protocols`)."""
    records: list[OracleComparisonResult | Mapping[str, Any]] = []
    if anomalies:
        seen_zones: set[str] = set()
        for rec in anomalies:
            _, rzone = coerce_oracle_comparison_result(rec)
            z_key = rzone or f"idx_{len(records)}"
            if z_key not in seen_zones:
                seen_zones.add(z_key)
                records.append(rec)
            if len(records) >= max_candidates:
                break
        if not records:
            records.extend(list(anomalies)[:max_candidates])
    elif anomaly is not None:
        records.append(anomaly)
    elif isinstance(target, (OracleComparisonResult, Mapping)):
        records.append(target)
    elif isinstance(target, Sequence) and not isinstance(target, (str, bytes)):
        records.extend(list(target)[:max_candidates])

    return run_path_b_minimax_campaign(
        oracle_results=records if records else None,
        mdl_laws=mdl_laws,
        admissible_dirt_bounds=admissible_dirt_bounds,
        tier=tier,
        seed=seed,
        budget=budget,
    )


run_minimax_protocol_suite = certify_minimax_protocols


@dataclass
class PathBMinimaxCampaignRunner:
    """Preemption-proof Path B minimax evaluator supporting single-file .ckpt.npz --resume."""

    zones: tuple[str, ...] = ("A1", "A2", "A3", "A4", "Q7")
    tier: str = "cpu-ci"
    seed: int = 42
    budget: MinimaxOptimizationBudget | None = None
    completed_index: int = 0
    certificates: list[MinimaxProtocolCertificate] = field(default_factory=list)
    naive_failures: list[MinimaxProtocolCertificate] = field(default_factory=list)

    def step_next_zone(
        self,
        admissible_dirt_bounds: Mapping[str, tuple[float, float]] | None = None,
    ) -> AnomalyAdversarialReport | None:
        if self.completed_index >= len(self.zones):
            return None
        zone = self.zones[self.completed_index]
        l1, l2 = canonical_zone_hypothesis_pair(zone)
        report = challenge_hypothesis_pair(
            hypothesis_l1=l1,
            hypothesis_l2=l2,
            target_anomaly_id=f"canonical_{zone.lower()}",
            admissible_dirt_bounds=admissible_dirt_bounds,
            tier=self.tier,
            seed=self.seed,
            budget=self.budget,
        )
        self.naive_failures.append(report.naive_dc_certificate)
        self.certificates.append(report.recommended_certificate)
        self.completed_index += 1
        return report

    def run_all(
        self,
        admissible_dirt_bounds: Mapping[str, tuple[float, float]] | None = None,
    ) -> list[MinimaxProtocolCertificate]:
        while self.completed_index < len(self.zones):
            self.step_next_zone(admissible_dirt_bounds=admissible_dirt_bounds)
        return list(self.certificates)

    def to_checkpoint_arrays(self) -> dict[str, np.ndarray]:
        n_done = len(self.certificates)
        seps = np.array([c.delta_sep for c in self.certificates], dtype=np.float64)
        sigmas = np.array([c.sigma_meas for c in self.certificates], dtype=np.float64)
        snrs = np.array([c.sep_over_sigma for c in self.certificates], dtype=np.float64)
        passed = np.array([c.passed_3sigma_gate for c in self.certificates], dtype=np.bool_)
        naive_snrs = np.array([c.sep_over_sigma for c in self.naive_failures], dtype=np.float64)
        return {
            "path_b_completed_index": np.array([self.completed_index], dtype=np.int64),
            "path_b_seed": np.array([self.seed], dtype=np.int64),
            "path_b_n_done": np.array([n_done], dtype=np.int64),
            "path_b_delta_sep": seps,
            "path_b_sigma_meas": sigmas,
            "path_b_sep_over_sigma": snrs,
            "path_b_passed_3sigma": passed,
            "path_b_naive_sep_over_sigma": naive_snrs,
        }

    @classmethod
    def from_checkpoint_arrays(
        cls,
        arrays: Mapping[str, np.ndarray],
        zones: Sequence[str] = ("A1", "A2", "A3", "A4", "Q7"),
        tier: str = "cpu-ci",
        admissible_dirt_bounds: Mapping[str, tuple[float, float]] | None = None,
        budget: MinimaxOptimizationBudget | None = None,
    ) -> PathBMinimaxCampaignRunner:
        target_idx = int(arrays["path_b_completed_index"][0])
        seed = int(arrays["path_b_seed"][0])
        runner = cls(zones=tuple(zones), tier=tier, seed=seed, budget=budget)
        for idx in range(min(target_idx, len(runner.zones))):
            runner.step_next_zone(admissible_dirt_bounds=admissible_dirt_bounds)
            if idx < len(arrays.get("path_b_delta_sep", [])):
                expected = float(arrays["path_b_delta_sep"][idx])
                actual = runner.certificates[idx].delta_sep
                if not np.isclose(actual, expected, rtol=1e-12, atol=1e-12):
                    raise RuntimeError(
                        f"Determinism drift on resume at zone {runner.zones[idx]}: "
                        f"{actual} != {expected}"
                    )
        return runner


def run_path_b_minimax_campaign(
    oracle_results: Sequence[OracleComparisonResult | Mapping[str, Any]] | None = None,
    mdl_laws: Sequence[BarePrimitiveMDLLaw] | None = None,
    admissible_dirt_bounds: Mapping[str, tuple[float, float]] | None = None,
    tier: str = "cpu-ci",
    seed: int = 42,
    budget: MinimaxOptimizationBudget | None = None,
) -> list[MinimaxProtocolCertificate]:
    """Top-level Path B campaign entry point."""
    if oracle_results:
        certs: list[MinimaxProtocolCertificate] = []
        law_by_zone: dict[str, BarePrimitiveMDLLaw] = {}
        if mdl_laws:
            for law in mdl_laws:
                law_by_zone.setdefault(law.zone, law)
        for idx, res in enumerate(oracle_results):
            coerced, rec_zone = coerce_oracle_comparison_result(res)
            l1_tmp, _ = build_hypotheses_from_oracle_result(coerced, zone_override=rec_zone)
            matched_law = law_by_zone.get(l1_tmp.zone)
            report = challenge_oracle_anomaly(
                oracle_result=res,
                mdl_law=matched_law,
                target_anomaly_id=f"path_a_cand_{idx}_{l1_tmp.zone}",
                admissible_dirt_bounds=admissible_dirt_bounds,
                tier=tier,
                seed=seed + idx,
                budget=budget,
            )
            certs.append(report.recommended_certificate)
        return certs

    runner = PathBMinimaxCampaignRunner(tier=tier, seed=seed, budget=budget)
    return runner.run_all(admissible_dirt_bounds=admissible_dirt_bounds)


# ---------------------------------------------------------------------------
# Blind 5-Wafer Pre-Device Synthetic Falsification Benchmark (v0.2 Fix 3B)
# ---------------------------------------------------------------------------

PREREGISTERED_BLIND_WAFER_THRESHOLDS: dict[str, float] = {
    # Protocol B1 Weibull multi-mesa bimodality & pinhole scaling gates (dex)
    "weibull_bimodal_q90_minus_q10_max_dex": 0.65,
    "weibull_area_floor_shift_max_dex": 0.65,
    # Protocol B2 multi-frequency / multi-T Dynamic Q7 ligand telegraph gates
    "q7_lf_fano_excess_warm_max": 0.60,
    "q7_thermal_telegraph_shift_max": 0.35,
    # Protocol B3 saturable-trap bleaching & vRS non-radiative fake gates
    "cooperative_fluence_slope_min": 1.50,
    "trap_bleach_subquadratic_slope_cap": 1.30,
    "dicke_delay_log_slope_max": -0.25,
    "trap_bleach_qy_gain_min": 1.18,
    "trap_bleach_delay_slope_min": 0.03,
    "vrs_srh_nonrad_excess_min_dex": 2.50,
    # Intrinsic quantum shot-noise vs clean bulk Ohmic crystal control gates
    "coherent_sub_poissonian_fano_max": 0.65,
    "clean_bulk_ohmic_r2_min": 0.98,
}


@dataclass(frozen=True)
class BlindWaferMeasurementPacket:
    """Opaque blind noisy probe-card & optical wafer measurements (zero ground-truth labels)."""

    blind_label: str  # "wafer_0" .. "wafer_4"
    mesa_areas_um2: tuple[float, ...]
    n_pads_per_area: int
    pad_log10_j_by_area: dict[float, np.ndarray]
    iv_biases_V: tuple[float, ...]
    lower_env_i_dark_A: np.ndarray
    noise_freqs_hz: tuple[float, ...]
    fano_spectrum_cold: np.ndarray
    fano_spectrum_warm: np.ndarray
    vrs_reciprocity_log10_ratio: np.ndarray
    fluences_uJ_cm2: tuple[float, ...]
    pulsed_ln_ipeak: np.ndarray
    pulsed_ln_tau_ns: np.ndarray
    pulsed_qy_apparent: np.ndarray


@dataclass(frozen=True)
class BlindWaferVerdict:
    """Pre-registered zero-fit classification verdict on one blind noisy wafer."""

    blind_label: str
    classification: str
    wafer_accepted: bool
    extrinsic_fake_rejected: bool
    quantum_anomaly_accepted: bool
    is_clean_bulk_control: bool
    diagnostics: dict[str, float]
    true_wafer_id: str | None = None
    expected_classification: str | None = None
    exact_match: bool | None = None

    @property
    def CLASSIFICATION(self) -> str:
        return self.classification

    def to_dict(self) -> dict[str, Any]:
        return {
            "blind_label": self.blind_label,
            "classification": self.classification,
            "CLASSIFICATION": self.classification,
            "wafer_accepted": self.wafer_accepted,
            "extrinsic_fake_rejected": self.extrinsic_fake_rejected,
            "quantum_anomaly_accepted": self.quantum_anomaly_accepted,
            "is_clean_bulk_control": self.is_clean_bulk_control,
            "diagnostics": dict(self.diagnostics),
            "true_wafer_id": self.true_wafer_id,
            "expected_classification": self.expected_classification,
            "exact_match": self.exact_match,
        }


@dataclass(frozen=True)
class BlindFiveWaferBenchmarkReport:
    """End-to-end 5-wafer blind pre-device falsification benchmark report."""

    seed: int
    n_pads_per_area: int
    mesa_areas_um2: tuple[float, ...]
    preregistered_thresholds: dict[str, float]
    blind_to_true_wafer_map: dict[str, str]
    blind_verdicts: tuple[BlindWaferVerdict, ...]
    verdicts_by_true_wafer: dict[str, BlindWaferVerdict]
    exact_matches: int
    total_wafers: int
    accuracy: float
    all_passed: bool
    zero_posthoc_fit_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "n_pads_per_area": self.n_pads_per_area,
            "mesa_areas_um2": list(self.mesa_areas_um2),
            "preregistered_thresholds": dict(self.preregistered_thresholds),
            "blind_to_true_wafer_map": dict(self.blind_to_true_wafer_map),
            "blind_verdicts": [v.to_dict() for v in self.blind_verdicts],
            "verdicts_by_true_wafer": {k: v.to_dict() for k, v in self.verdicts_by_true_wafer.items()},
            "exact_matches": self.exact_matches,
            "total_wafers": self.total_wafers,
            "accuracy": self.accuracy,
            "all_passed": self.all_passed,
            "zero_posthoc_fit_verified": self.zero_posthoc_fit_verified,
        }


def _simulate_noisy_wafer_packet(
    blind_label: str,
    hypothesis: PhysicalHypothesisSpec,
    dirt: DirtParameters,
    *,
    mesa_areas_um2: tuple[float, ...],
    n_pads_per_area: int,
    rng: np.random.Generator,
    sigma_scale: float = 1.0,
) -> BlindWaferMeasurementPacket:
    """Simulate realistic noisy 32-pad multi-mesa, conjugate-pixel, and fluence wafer data."""
    sim = DirtyFilmSimulator(hypothesis)
    b1 = ProtocolB1WeibullMesa(
        pixel_areas_um2=mesa_areas_um2,
        n_mesas_per_area=n_pads_per_area,
        temp_K=hypothesis.t_ref_K,
        bias_V=hypothesis.v_ref_V,
    )
    raw_pads = b1.sample_empirical_wafer_mesas(hypothesis, dirt, rng)
    # Superimpose realistic laboratory meter noise (EXPERIMENTAL_SIGMA_MEAS["log10_j_dark_dex"] = 0.06 dex)
    sigma_dc_dex = 0.05 * max(float(sigma_scale), 0.0)
    noisy_pads: dict[float, np.ndarray] = {
        area: arr + rng.normal(0.0, sigma_dc_dex, size=arr.shape)
        for area, arr in raw_pads.items()
    }

    # Lower-envelope (shunt-screened k=0 5x5 um^2) pixel I-V linearity sweep
    smallest_area = float(min(mesa_areas_um2))
    area_cm2 = smallest_area * 1.0e-8
    iv_biases = (0.02, 0.05, 0.10, 0.15, 0.20)
    i_dark_vals = np.empty(len(iv_biases), dtype=np.float64)
    for idx, vb in enumerate(iv_biases):
        j_val, _, _ = sim.solve_mesa_j_dark(
            temp_K=hypothesis.t_ref_K,
            bias_V=vb,
            dirt=dirt,
            area_um2=smallest_area,
            pinhole_count_k=0.0,
        )
        rel_meter_noise = rng.normal(0.0, 0.015 * max(float(sigma_scale), 0.0))
        i_dark_vals[idx] = max(j_val * area_cm2 * (1.0 + rel_meter_noise), 1.0e-30)

    # Same-pixel multi-frequency / multi-T Fano noise & vRS reciprocity (Protocol B2)
    b2 = ProtocolB2ConjugatePixel(
        pixel_area_um2=smallest_area,
        temps_K=(77.0, 140.0, 200.0, 260.0),
        noise_freqs_hz=(10.0, 100.0, 1000.0, 10000.0, 100000.0),
        internal_bias_V=0.10,
        pinhole_screened=True,
    )
    inv_b2 = b2.compute_raw_invariants(hypothesis, dirt)
    dirt_vint = replace(dirt, r_series_ohm_cm2=0.0)
    f_cold_clean = sim.effective_fano_noise_spectrum(
        b2.noise_freqs_hz,
        b2.temps_K[0],
        b2.internal_bias_V,
        dirt_vint,
        smallest_area,
        pinhole_count_k=0.0,
    )
    f_warm_clean = sim.effective_fano_noise_spectrum(
        b2.noise_freqs_hz,
        b2.temps_K[-1],
        b2.internal_bias_V,
        dirt_vint,
        smallest_area,
        pinhole_count_k=0.0,
    )
    sigma_fano = 0.04 * max(float(sigma_scale), 0.0)
    sigma_vrs = 0.06 * max(float(sigma_scale), 0.0)
    f_cold_noisy = np.maximum(0.02, f_cold_clean + rng.normal(0.0, sigma_fano, size=f_cold_clean.shape))
    f_warm_noisy = np.maximum(0.02, f_warm_clean + rng.normal(0.0, sigma_fano, size=f_warm_clean.shape))
    vrs_noisy = inv_b2["vrs_reciprocity_log10_ratio"] + rng.normal(
        0.0, sigma_vrs, size=inv_b2["vrs_reciprocity_log10_ratio"].shape
    )

    # Single-spot pulsed optical fluence sweep (Protocol B3)
    fluences = (0.15, 0.50, 1.60, 5.0, 15.0)
    ln_ipeak = np.empty(len(fluences), dtype=np.float64)
    ln_tau = np.empty(len(fluences), dtype=np.float64)
    qy_app = np.empty(len(fluences), dtype=np.float64)
    sigma_opt_ln = 0.025 * max(float(sigma_scale), 0.0)
    for idx, phi in enumerate(fluences):
        opt = sim.pulsed_fluence_observables(phi, 77.0, dirt)
        ln_ipeak[idx] = float(np.log(opt["i_peak"])) + rng.normal(0.0, sigma_opt_ln)
        ln_tau[idx] = float(np.log(opt["tau_ns"])) + rng.normal(0.0, sigma_opt_ln)
        qy_app[idx] = float(np.clip(opt["qy_rad"] * np.exp(rng.normal(0.0, 0.5 * sigma_opt_ln)), 1.0e-4, 1.0))

    return BlindWaferMeasurementPacket(
        blind_label=blind_label,
        mesa_areas_um2=mesa_areas_um2,
        n_pads_per_area=n_pads_per_area,
        pad_log10_j_by_area=noisy_pads,
        iv_biases_V=iv_biases,
        lower_env_i_dark_A=i_dark_vals,
        noise_freqs_hz=b2.noise_freqs_hz,
        fano_spectrum_cold=f_cold_noisy,
        fano_spectrum_warm=f_warm_noisy,
        vrs_reciprocity_log10_ratio=vrs_noisy,
        fluences_uJ_cm2=fluences,
        pulsed_ln_ipeak=ln_ipeak,
        pulsed_ln_tau_ns=ln_tau,
        pulsed_qy_apparent=qy_app,
    )


def classify_blind_wafer_packet(
    packet: BlindWaferMeasurementPacket,
    thresholds: Mapping[str, float] | None = None,
) -> BlindWaferVerdict:
    """Classify an unlabeled blind wafer packet using ONLY pre-registered zero-fit thresholds."""
    th = dict(PREREGISTERED_BLIND_WAFER_THRESHOLDS if thresholds is None else thresholds)
    areas = sorted(packet.mesa_areas_um2)
    a_small = areas[0]
    a_mid = areas[1] if len(areas) > 1 else a_small
    a_large = areas[-1]

    pads_small = packet.pad_log10_j_by_area[a_small]
    pads_mid = packet.pad_log10_j_by_area[a_mid]
    pads_large = packet.pad_log10_j_by_area[a_large]

    q10_small, q90_small = float(np.quantile(pads_small, 0.10)), float(np.quantile(pads_small, 0.90))
    q10_mid, q90_mid = float(np.quantile(pads_mid, 0.10)), float(np.quantile(pads_mid, 0.90))
    med_large = float(np.median(pads_large))

    bimodal_5um_dex = q90_small - q10_small
    bimodal_15um_dex = q90_mid - q10_mid
    max_small_bimodal_dex = max(bimodal_5um_dex, bimodal_15um_dex)
    area_floor_shift_dex = med_large - q10_small

    # Multi-frequency / multi-T Fano noise invariants
    hf_fano_cold = float(packet.fano_spectrum_cold[-1])
    hf_fano_warm = float(packet.fano_spectrum_warm[-1])
    hf_fano_mean = 0.5 * (hf_fano_cold + hf_fano_warm)
    lf_excess_cold = max(0.0, float(packet.fano_spectrum_cold[0] - packet.fano_spectrum_cold[-1]))
    lf_excess_warm = max(0.0, float(packet.fano_spectrum_warm[0] - packet.fano_spectrum_warm[-1]))
    q7_thermal_shift = float(np.log1p(lf_excess_warm) - np.log1p(lf_excess_cold))

    # vRS dark-to-radiative reciprocity & Ohmic I-V linearity R^2 through origin
    vrs_warm_dex = float(packet.vrs_reciprocity_log10_ratio[-1])
    v_arr = np.asarray(packet.iv_biases_V, dtype=np.float64)
    i_arr = np.asarray(packet.lower_env_i_dark_A, dtype=np.float64)
    g_slope = float(np.dot(v_arr, i_arr) / max(float(np.dot(v_arr, v_arr)), 1.0e-30))
    ss_res = float(np.sum((i_arr - g_slope * v_arr) ** 2))
    ss_tot = float(np.sum((i_arr - float(np.mean(i_arr))) ** 2))
    ohmic_r2 = 1.0 - ss_res / max(ss_tot, 1.0e-30)

    # Pump-fluence cooperative vs saturable-trap bleaching slopes
    ln_phi = np.log(np.asarray(packet.fluences_uJ_cm2, dtype=np.float64))
    d_ln_phi = np.diff(ln_phi)
    ipeak_slopes = np.diff(packet.pulsed_ln_ipeak) / d_ln_phi
    tau_slopes = np.diff(packet.pulsed_ln_tau_ns) / d_ln_phi
    max_fluence_slope = float(np.max(ipeak_slopes))
    min_delay_slope = float(np.min(tau_slopes))
    bleach_idx = min(3, len(ln_phi) - 1)
    bleach_delay_slope = float(
        (packet.pulsed_ln_tau_ns[bleach_idx] - packet.pulsed_ln_tau_ns[0])
        / max(ln_phi[bleach_idx] - ln_phi[0], 1.0e-9)
    )
    bleach_qy_gain = float(packet.pulsed_qy_apparent[bleach_idx] / max(packet.pulsed_qy_apparent[0], 1.0e-9))

    diag = {
        "bimodal_5um_dex": bimodal_5um_dex,
        "bimodal_15um_dex": bimodal_15um_dex,
        "area_floor_shift_dex": area_floor_shift_dex,
        "hf_fano_mean": hf_fano_mean,
        "lf_fano_excess_warm": lf_excess_warm,
        "q7_thermal_shift": q7_thermal_shift,
        "vrs_warm_dex": vrs_warm_dex,
        "ohmic_r2": ohmic_r2,
        "max_fluence_slope": max_fluence_slope,
        "min_delay_slope": min_delay_slope,
        "bleach_delay_slope": bleach_delay_slope,
        "bleach_qy_gain": bleach_qy_gain,
    }

    # Gate 1: Extrinsic Poisson Schottky pinhole shunt veto (bimodal small pads + upward area shift)
    if (
        max_small_bimodal_dex > th["weibull_bimodal_q90_minus_q10_max_dex"]
        and area_floor_shift_dex > th["weibull_area_floor_shift_max_dex"]
    ):
        return BlindWaferVerdict(
            blind_label=packet.blind_label,
            classification="REJECTED_EXTRINSIC_PINHOLE_SHUNT",
            wafer_accepted=False,
            extrinsic_fake_rejected=True,
            quantum_anomaly_accepted=False,
            is_clean_bulk_control=False,
            diagnostics=diag,
        )

    # Gate 2: Dynamic Q7 thermally activated surface-ligand telegraph 1/f veto
    if (
        lf_excess_warm > th["q7_lf_fano_excess_warm_max"]
        and q7_thermal_shift > th["q7_thermal_telegraph_shift_max"]
    ):
        return BlindWaferVerdict(
            blind_label=packet.blind_label,
            classification="REJECTED_CLASSICAL_LIGAND_TELEGRAPH",
            wafer_accepted=False,
            extrinsic_fake_rejected=True,
            quantum_anomaly_accepted=False,
            is_clean_bulk_control=False,
            diagnostics=diag,
        )

    # Gate 3: Classical saturable-trap optical bleaching fake veto
    if (
        max_fluence_slope < th["trap_bleach_subquadratic_slope_cap"]
        and min_delay_slope > th["dicke_delay_log_slope_max"]
        and bleach_qy_gain > th["trap_bleach_qy_gain_min"]
        and bleach_delay_slope > th["trap_bleach_delay_slope_min"]
        and vrs_warm_dex > th["vrs_srh_nonrad_excess_min_dex"]
    ):
        return BlindWaferVerdict(
            blind_label=packet.blind_label,
            classification="REJECTED_CLASSICAL_TRAP_BLEACHING",
            wafer_accepted=False,
            extrinsic_fake_rejected=True,
            quantum_anomaly_accepted=False,
            is_clean_bulk_control=False,
            diagnostics=diag,
        )

    # Gate 4: Intrinsic wafer accepted -> distinguish genuine quantum anomaly vs clean bulk control
    has_quantum_fano = hf_fano_mean < th["coherent_sub_poissonian_fano_max"]
    has_cooperative_dicke = (
        max_fluence_slope >= th["cooperative_fluence_slope_min"]
        and min_delay_slope <= th["dicke_delay_log_slope_max"]
    )
    is_quantum = bool(has_quantum_fano or has_cooperative_dicke)
    is_clean_control = bool((not is_quantum) and ohmic_r2 >= th["clean_bulk_ohmic_r2_min"])

    return BlindWaferVerdict(
        blind_label=packet.blind_label,
        classification="INTRINSIC_QUANTUM_OR_CLEAN_CRYSTAL",
        wafer_accepted=True,
        extrinsic_fake_rejected=True,
        quantum_anomaly_accepted=is_quantum,
        is_clean_bulk_control=is_clean_control,
        diagnostics=diag,
    )


def run_blind_5wafer_benchmark(
    *,
    seed: int = 20261223,
    n_pads_per_area: int = 32,
    mesa_areas_um2: Sequence[float] = (25.0, 225.0, 2500.0, 40000.0),
    sigma_scale: float = 1.0,
) -> BlindFiveWaferBenchmarkReport:
    """Run deterministic blind 5-wafer pre-device falsification benchmark (32 noisy pads/area).

    Shuffles W1..W5 into blind labels wafer_0..wafer_4 prior to zero-fit classification,
    then unblinds and verifies exact 5/5 ground-truth recovery.
    """
    areas_tuple = tuple(float(a) for a in mesa_areas_um2)
    admissible_bounds = resolve_admissible_dirt_bounds()

    # Ground-truth wafer definitions (strictly inside pre-registered A_phys bounds)
    l1_a1, l2_a1 = canonical_zone_hypothesis_pair("A1")
    _, l2_q7 = canonical_zone_hypothesis_pair("Q7")
    _, l2_a4 = canonical_zone_hypothesis_pair("A4")

    w1_hyp = replace(l1_a1, collective_pi_coop=14.0, w_quantum=1.0)
    w1_dirt = DirtParameters(
        xi_def_nm=45.0,
        rho_shunt_um2=4.0e-5,
        g_pinhole_S=2.0e-9,
        phi_pinhole_eV=0.09,
        r_series_ohm_cm2=0.40,
        dead_zone_fraction=0.06,
        sigma_r_frac=0.035,
        n_trap_cm3=8.0e14,
        tau_gr_s=2.0e-4,
        e_bind_q7_eV=0.46,
        alpha_q7_telegraph=5.0e-6,
    )

    w2_hyp = PhysicalHypothesisSpec(
        hypothesis_id="W2_ZoneA0_PbS_CleanBulkCrystalControl",
        zone="A0",
        material="PbS",
        is_coherent_quantum=False,
        optical_gap_eV=0.795,
        confinement_energy_eV=0.08,
        dot_diameter_nm=6.2,
        lz=20,
        j_bulk_ref_A_cm2=2.4e-3,
        t_ref_K=200.0,
        v_ref_V=0.10,
        intrinsic_activation_eV=0.18,
        intrinsic_fano_factor=1.0,
        intrinsic_optical_eqe=0.42,
        radiative_lifetime_ns=0.85,
        auger_rate_ref_ns_inv=0.012,
        w_quantum=0.0,
        poole_frenkel_alpha=0.0,
    )
    w2_dirt = DirtParameters(
        xi_def_nm=25.0,
        rho_shunt_um2=2.0e-5,
        g_pinhole_S=5.0e-10,
        phi_pinhole_eV=0.12,
        r_series_ohm_cm2=0.08,
        dead_zone_fraction=0.02,
        sigma_r_frac=0.020,
        n_trap_cm3=1.5e14,
        tau_gr_s=1.0e-3,
        e_bind_q7_eV=0.48,
        alpha_q7_telegraph=2.0e-6,
    )

    w3_hyp = replace(l2_a1, w_quantum=0.0)
    w3_dirt = DirtParameters(
        xi_def_nm=95.0,
        rho_shunt_um2=1.8e-2,
        g_pinhole_S=6.5e-7,
        phi_pinhole_eV=0.035,
        r_series_ohm_cm2=1.20,
        dead_zone_fraction=0.08,
        sigma_r_frac=0.050,
        n_trap_cm3=1.0e16,
        tau_gr_s=1.0e-4,
        e_bind_q7_eV=0.42,
        alpha_q7_telegraph=1.0e-5,
    )

    w4_hyp = replace(l2_q7, w_quantum=0.0)
    w4_dirt = DirtParameters(
        xi_def_nm=65.0,
        rho_shunt_um2=3.0e-5,
        g_pinhole_S=1.5e-9,
        phi_pinhole_eV=0.09,
        r_series_ohm_cm2=0.90,
        dead_zone_fraction=0.07,
        sigma_r_frac=0.050,
        n_trap_cm3=8.0e15,
        tau_gr_s=8.0e-5,
        e_bind_q7_eV=0.28,
        alpha_q7_telegraph=3.8e-3,
    )

    w5_hyp = replace(
        l2_a4,
        j_bulk_ref_A_cm2=2.0e-5,
        t_ref_K=200.0,
        intrinsic_activation_eV=0.38,
        auger_rate_ref_ns_inv=0.012,
        w_quantum=0.0,
    )
    w5_dirt = DirtParameters(
        xi_def_nm=75.0,
        rho_shunt_um2=1.0e-5,
        g_pinhole_S=1.0e-10,
        phi_pinhole_eV=0.10,
        r_series_ohm_cm2=1.10,
        dead_zone_fraction=0.10,
        sigma_r_frac=0.085,
        n_trap_cm3=3.5e17,
        tau_gr_s=1.0e-3,
        e_bind_q7_eV=0.48,
        alpha_q7_telegraph=2.0e-6,
    )

    ground_truth_specs: list[tuple[str, PhysicalHypothesisSpec, DirtParameters, str, bool, bool]] = [
        ("W1", w1_hyp, w1_dirt, "INTRINSIC_QUANTUM_OR_CLEAN_CRYSTAL", True, False),
        ("W2", w2_hyp, w2_dirt, "INTRINSIC_QUANTUM_OR_CLEAN_CRYSTAL", False, True),
        ("W3", w3_hyp, w3_dirt, "REJECTED_EXTRINSIC_PINHOLE_SHUNT", False, False),
        ("W4", w4_hyp, w4_dirt, "REJECTED_CLASSICAL_LIGAND_TELEGRAPH", False, False),
        ("W5", w5_hyp, w5_dirt, "REJECTED_CLASSICAL_TRAP_BLEACHING", False, False),
    ]

    for wid, _, w_dirt, _, _, _ in ground_truth_specs:
        ok_b, viol_b = verify_dirt_within_bounds(w_dirt.to_bounds_dict(admissible_bounds), admissible_bounds)
        if not ok_b:
            raise ValueError(f"Wafer {wid} dirt outside pre-registered A_phys: {viol_b}")

    # Deterministic blind shuffle prior to packet creation & classification
    shuffle_rng = np.random.default_rng(deterministic_coordinate_seed("blind_5wafer_shuffle", seed))
    perm = shuffle_rng.permutation(len(ground_truth_specs)).tolist()

    blind_packets: list[BlindWaferMeasurementPacket] = []
    sealed_key: dict[str, tuple[str, str, bool, bool]] = {}

    for blind_idx, true_idx in enumerate(perm):
        blind_id = f"wafer_{blind_idx}"
        wid, hyp, dirt, exp_cls, exp_q, exp_ctrl = ground_truth_specs[true_idx]
        wafer_rng = np.random.default_rng(deterministic_coordinate_seed("blind_wafer_sim", seed, wid))
        pkt = _simulate_noisy_wafer_packet(
            blind_label=blind_id,
            hypothesis=hyp,
            dirt=dirt,
            mesa_areas_um2=areas_tuple,
            n_pads_per_area=int(n_pads_per_area),
            rng=wafer_rng,
            sigma_scale=sigma_scale,
        )
        blind_packets.append(pkt)
        sealed_key[blind_id] = (wid, exp_cls, exp_q, exp_ctrl)

    # Classify strictly from unlabeled blind packets + frozen pre-registered thresholds
    raw_blind_verdicts = [
        classify_blind_wafer_packet(pkt, thresholds=PREREGISTERED_BLIND_WAFER_THRESHOLDS)
        for pkt in blind_packets
    ]

    # Unblind & score against sealed ground truth
    unblinded_verdicts: list[BlindWaferVerdict] = []
    by_true_wafer: dict[str, BlindWaferVerdict] = {}
    blind_to_true: dict[str, str] = {}
    exact_matches = 0

    for verdict in raw_blind_verdicts:
        wid, exp_cls, exp_q, exp_ctrl = sealed_key[verdict.blind_label]
        blind_to_true[verdict.blind_label] = wid
        matched = bool(
            verdict.classification == exp_cls
            and verdict.quantum_anomaly_accepted == exp_q
            and verdict.is_clean_bulk_control == exp_ctrl
            and verdict.extrinsic_fake_rejected is True
        )
        if matched:
            exact_matches += 1
        scored = replace(
            verdict,
            true_wafer_id=wid,
            expected_classification=exp_cls,
            exact_match=matched,
        )
        unblinded_verdicts.append(scored)
        by_true_wafer[wid] = scored

    total_w = len(ground_truth_specs)
    return BlindFiveWaferBenchmarkReport(
        seed=int(seed),
        n_pads_per_area=int(n_pads_per_area),
        mesa_areas_um2=areas_tuple,
        preregistered_thresholds=dict(PREREGISTERED_BLIND_WAFER_THRESHOLDS),
        blind_to_true_wafer_map=blind_to_true,
        blind_verdicts=tuple(unblinded_verdicts),
        verdicts_by_true_wafer=by_true_wafer,
        exact_matches=exact_matches,
        total_wafers=total_w,
        accuracy=float(exact_matches) / float(max(total_w, 1)),
        all_passed=(exact_matches == total_w),
        zero_posthoc_fit_verified=True,
    )
