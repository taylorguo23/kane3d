"""Duhem-Quine dirty-film adversary, Q7 ligand-telegraph dynamics, and Pecunia-2025 BLIP guards.

Implements zero-fit mesoscopic film disorder and device parasitics A in A_phys attempting to
imitate or mask Path A quantum anomalies without post-hoc parameter fitting:
  - Correlated drying cracks (xi_def_nm) and weakest-link saddle clustering,
  - Poisson-distributed Schottky pinholes / vertical micro-shunts (rho_shunt_um2, g_pinhole_S, phi_pinhole_eV),
  - Contact & sheet series resistance (r_series_ohm_cm2) and crack-isolated dead-zone loss (dead_zone_fraction),
  - Size polydispersity (sigma_r_frac) and static inhomogeneous Bassler / Urbach broadening,
  - Classical trap-assisted generation-recombination (n_trap_cm3, tau_gr_s) vs.
    Dynamic Q7 thermally activated surface-ligand binding/unbinding residence-time telegraph
    (1/f Lorentzian superposition: e_bind_q7_eV, alpha_q7_telegraph) noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib
from typing import Any, Mapping

import numpy as np
from scipy import integrate

from kane3d.discovery.schemas import (
    BarePrimitiveMDLLaw,
    ColumnDisorderConfig,
    OracleComparisonResult,
)

# Exact CODATA-2018 SI / eV constants
E_CHARGE_C: float = 1.602176634e-19
KB_J_PER_K: float = 1.380649e-23
KB_EV_PER_K: float = KB_J_PER_K / E_CHARGE_C
H_PLANCK_J_S: float = 6.62607015e-34
HBAR_J_S: float = H_PLANCK_J_S / (2.0 * np.pi)
C_LIGHT_M_S: float = 299792458.0
G0_SIEMENS: float = 2.0 * (E_CHARGE_C**2) / H_PLANCK_J_S

# Exact 11 pre-registered A_phys nuisance coordinates matching kane3d.discovery.audit.lit_envelopes
CANONICAL_DIRT_KEYS: tuple[str, ...] = (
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

DEFAULT_ADMISSIBLE_DIRT_BOUNDS: dict[str, tuple[float, float]] = {
    "xi_def_nm": (15.0, 450.0),
    "rho_shunt_um2": (1.0e-5, 2.0e-2),
    "g_pinhole_S": (1.0e-10, 2.0e-6),
    "phi_pinhole_eV": (0.015, 0.160),
    "r_series_ohm_cm2": (0.05, 50.0),
    "dead_zone_fraction": (0.0, 0.45),
    "sigma_r_frac": (0.015, 0.140),
    "n_trap_cm3": (1.0e14, 1.0e18),
    "tau_gr_s": (1.0e-6, 1.0e-2),
    "e_bind_q7_eV": (0.18, 0.55),
    "alpha_q7_telegraph": (1.0e-6, 5.0e-3),
}

DEFAULT_PROTOCOL_SIGMA_MEAS: dict[str, float] = {
    "naive_single_mesa_dc": 0.15,
    "B1_weibull_mesa": 0.12,
    "B2_conjugate_pixel": 0.10,
    "B1_B2_combined": 0.10,
    "B3_fluence": 0.10,
}

_DIRT_KEY_ALIASES: dict[str, str] = {
    "xi_def_nm": "xi_def_nm",
    "xi_def": "xi_def_nm",
    "rho_shunt_um2": "rho_shunt_um2",
    "rho_shunt_per_um2": "rho_shunt_um2",
    "rho_shunt": "rho_shunt_um2",
    "g_pinhole_S": "g_pinhole_S",
    "g_shunt_single_S": "g_pinhole_S",
    "phi_pinhole_eV": "phi_pinhole_eV",
    "trap_energy_offset_eV": "phi_pinhole_eV",
    "r_series_ohm_cm2": "r_series_ohm_cm2",
    "r_s_ohm_cm2": "r_series_ohm_cm2",
    "dead_zone_fraction": "dead_zone_fraction",
    "f_dead": "dead_zone_fraction",
    "sigma_r_frac": "sigma_r_frac",
    "sigma_R": "sigma_r_frac",
    "n_trap_cm3": "n_trap_cm3",
    "tau_gr_s": "tau_gr_s",
    "e_bind_q7_eV": "e_bind_q7_eV",
    "alpha_q7_telegraph": "alpha_q7_telegraph",
    "hooge_alpha_1f": "alpha_q7_telegraph",
}

_GH_RAW_X, _GH_RAW_W = np.polynomial.hermite.hermgauss(15)
_GH_Z: np.ndarray = np.sqrt(2.0) * _GH_RAW_X
_GH_PROB_W: np.ndarray = _GH_RAW_W / np.sqrt(np.pi)


def deterministic_coordinate_seed(*tokens: Any) -> int:
    """Coordinate-hashed SHA-256 deterministic 32-bit seed (preemption/resume invariant)."""
    payload = ":".join(str(t) for t in tokens).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def resolve_admissible_dirt_bounds(
    custom_bounds: Mapping[str, tuple[float, float]] | None = None,
    material: str | None = None,
) -> dict[str, tuple[float, float]]:
    """Resolve pre-registered zero-fit A_phys bounds directly from @lit-auditor's lit_envelopes."""
    del material
    if custom_bounds is not None:
        out: dict[str, tuple[float, float]] = {}
        for raw_k, pair in custom_bounds.items():
            lo, hi = float(pair[0]), float(pair[1])
            if lo > hi or not (np.isfinite(lo) and np.isfinite(hi)):
                raise ValueError(f"Invalid dirt bound for {raw_k!r}: ({lo}, {hi})")
            out[str(raw_k)] = (lo, hi)
        return out

    try:
        lit_mod = importlib.import_module("kane3d.discovery.audit.lit_envelopes")
        getter = getattr(lit_mod, "get_admissible_dirt_bounds_dict", None)
        if callable(getter):
            full_dict = dict(getter())
            filtered = {k: (float(v[0]), float(v[1])) for k, v in full_dict.items() if k in _DIRT_KEY_ALIASES}
            if filtered:
                return filtered
        for attr_name in ("ADMISSIBLE_DIRT_BOUNDS", "ADMISSIBLE_DIRT_SPECS"):
            raw_specs = getattr(lit_mod, attr_name, None)
            if isinstance(raw_specs, Mapping):
                extracted: dict[str, tuple[float, float]] = {}
                for k, item in raw_specs.items():
                    if k in _DIRT_KEY_ALIASES:
                        b = getattr(item, "bounds", item)
                        extracted[str(k)] = (float(b[0]), float(b[1]))
                if extracted:
                    return extracted
    except ImportError:
        pass

    return dict(DEFAULT_ADMISSIBLE_DIRT_BOUNDS)


def resolve_protocol_sigma_meas(
    protocol_id: str,
    override_sigma: float | None = None,
) -> float:
    """Resolve realistic experimental 1-sigma measurement noise floor from lit_envelopes."""
    if override_sigma is not None:
        if override_sigma <= 0.0 or not np.isfinite(override_sigma):
            raise ValueError(f"sigma_meas must be positive and finite, got {override_sigma}")
        return float(override_sigma)

    try:
        lit_mod = importlib.import_module("kane3d.discovery.audit.lit_envelopes")
        getter = getattr(lit_mod, "get_protocol_sigma_meas", None)
        if callable(getter):
            return float(getter(protocol_id))
        table = getattr(lit_mod, "PROTOCOL_SIGMA_MEAS", None)
        if isinstance(table, Mapping) and protocol_id in table:
            return float(table[protocol_id])
    except (ImportError, KeyError, TypeError, ValueError):
        pass

    return float(DEFAULT_PROTOCOL_SIGMA_MEAS.get(protocol_id, 0.10))


@dataclass(frozen=True)
class DirtParameters:
    """Concrete realization A in A_phys of mesoscopic CQD sample disorder and parasitics."""

    xi_def_nm: float = 80.0
    rho_shunt_um2: float = 1.0e-3
    g_pinhole_S: float = 1.0e-8
    phi_pinhole_eV: float = 0.055
    r_series_ohm_cm2: float = 1.5
    dead_zone_fraction: float = 0.10
    sigma_r_frac: float = 0.055
    n_trap_cm3: float = 1.0e16
    tau_gr_s: float = 1.0e-4
    e_bind_q7_eV: float = 0.34
    alpha_q7_telegraph: float = 1.0e-4

    @classmethod
    def from_mapping(cls, values: Mapping[str, float]) -> DirtParameters:
        kwargs: dict[str, float] = {}
        for raw_k, raw_v in values.items():
            canon = _DIRT_KEY_ALIASES.get(str(raw_k))
            if canon is not None:
                kwargs[canon] = float(raw_v)
        return cls(**kwargs)

    def to_bounds_dict(
        self,
        bounds_template: Mapping[str, tuple[float, float]] | None = None,
    ) -> dict[str, float]:
        """Export dirt dictionary matching exact keys and clipping of admissible_dirt_bounds."""
        canonical_map: dict[str, float] = {
            "xi_def_nm": float(self.xi_def_nm),
            "rho_shunt_um2": float(self.rho_shunt_um2),
            "g_pinhole_S": float(self.g_pinhole_S),
            "phi_pinhole_eV": float(self.phi_pinhole_eV),
            "r_series_ohm_cm2": float(self.r_series_ohm_cm2),
            "dead_zone_fraction": float(self.dead_zone_fraction),
            "sigma_r_frac": float(self.sigma_r_frac),
            "n_trap_cm3": float(self.n_trap_cm3),
            "tau_gr_s": float(self.tau_gr_s),
            "e_bind_q7_eV": float(self.e_bind_q7_eV),
            "alpha_q7_telegraph": float(self.alpha_q7_telegraph),
        }
        if bounds_template is None:
            return canonical_map
        out: dict[str, float] = {}
        for key, (lo, hi) in bounds_template.items():
            canon = _DIRT_KEY_ALIASES.get(key, key)
            val = canonical_map.get(canon, 0.5 * (lo + hi))
            out[key] = float(np.clip(val, lo, hi))
        return out


class DirtSpaceCodec:
    """Bijective unit-hypercube [0, 1]^D <-> A_phys codec with log-scaling on multi-decade axes."""

    def __init__(self, bounds: Mapping[str, tuple[float, float]]) -> None:
        self.keys: tuple[str, ...] = tuple(bounds.keys())
        self.bounds: dict[str, tuple[float, float]] = {
            k: (float(bounds[k][0]), float(bounds[k][1])) for k in self.keys
        }
        self._is_log: np.ndarray = np.array(
            [
                (self.bounds[k][0] > 0.0) and (self.bounds[k][1] / self.bounds[k][0] >= 50.0)
                for k in self.keys
            ],
            dtype=bool,
        )
        self._lo: np.ndarray = np.array([self.bounds[k][0] for k in self.keys], dtype=np.float64)
        self._hi: np.ndarray = np.array([self.bounds[k][1] for k in self.keys], dtype=np.float64)
        self._log_lo: np.ndarray = np.where(
            self._is_log, np.log(np.maximum(self._lo, 1e-300)), 0.0
        )
        self._log_hi: np.ndarray = np.where(
            self._is_log, np.log(np.maximum(self._hi, 1e-300)), 0.0
        )

    @property
    def dim(self) -> int:
        return len(self.keys)

    def decode_unit(self, u: np.ndarray) -> tuple[DirtParameters, dict[str, float]]:
        u_clipped = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        vals = np.where(
            self._is_log,
            np.exp(self._log_lo + u_clipped * (self._log_hi - self._log_lo)),
            self._lo + u_clipped * (self._hi - self._lo),
        )
        vals = np.clip(vals, self._lo, self._hi)
        raw_dict = {k: float(v) for k, v in zip(self.keys, vals, strict=True)}
        return DirtParameters.from_mapping(raw_dict), raw_dict

    def encode_params(self, dirt: DirtParameters | Mapping[str, float]) -> np.ndarray:
        mapping = (
            dirt.to_bounds_dict(self.bounds)
            if isinstance(dirt, DirtParameters)
            else dict(dirt)
        )
        u = np.zeros(self.dim, dtype=np.float64)
        for idx, k in enumerate(self.keys):
            lo, hi = self._lo[idx], self._hi[idx]
            if hi <= lo:
                u[idx] = 0.5
                continue
            val = float(np.clip(mapping.get(k, 0.5 * (lo + hi)), lo, hi))
            if self._is_log[idx]:
                u[idx] = (np.log(val) - self._log_lo[idx]) / (self._log_hi[idx] - self._log_lo[idx])
            else:
                u[idx] = (val - lo) / (hi - lo)
        return np.clip(u, 0.0, 1.0)


def verify_dirt_within_bounds(
    dirt_dict: Mapping[str, float],
    admissible_bounds: Mapping[str, tuple[float, float]],
    tol: float = 1e-12,
) -> tuple[bool, list[str]]:
    """Verify every dirt coordinate in dirt_dict lies strictly inside pre-registered A_phys."""
    violations: list[str] = []
    for key, (lo, hi) in admissible_bounds.items():
        if key not in dirt_dict:
            violations.append(f"missing_dirt_key:{key}")
            continue
        val = float(dirt_dict[key])
        scale_tol = tol * max(1.0, abs(hi))
        if not np.isfinite(val) or val < lo - scale_tol or val > hi + scale_tol:
            violations.append(f"out_of_bounds:{key}={val:.6g} not in [{lo:.6g}, {hi:.6g}]")
    return (len(violations) == 0), violations


def compute_blip_dstar_jones(
    cutoff_wavelength_um: float,
    eqe: float = 1.0,
    fov_half_angle_deg: float = 90.0,
    background_temp_K: float = 300.0,
    mode: str = "PV",
) -> float:
    """Exact dimensionless Planck integral for Pecunia-2025 thermodynamic BLIP ceiling (Jones)."""
    if cutoff_wavelength_um <= 0.0 or eqe <= 0.0:
        return 0.0
    try:
        lit_mod = importlib.import_module("kane3d.discovery.audit.lit_envelopes")
        blip_fn = getattr(lit_mod, "compute_blip_detectivity_jones", None)
        if callable(blip_fn):
            lit_mode = (
                "photoconductive" if mode.upper() in ("PC", "PHOTOCONDUCTIVE") else "photovoltaic"
            )
            val = blip_fn(
                cutoff_um=float(cutoff_wavelength_um),
                T_bg_K=float(background_temp_K),
                fov_deg=float(2.0 * np.clip(fov_half_angle_deg, 0.1, 90.0)),
                quantum_efficiency=float(np.clip(eqe, 1e-6, 1.0)),
                mode=lit_mode,
            )
            return float(val or 0.0)
    except ImportError:
        pass

    sin_theta = float(np.sin(np.deg2rad(np.clip(fov_half_angle_deg, 0.1, 90.0))))
    lam_c_m = cutoff_wavelength_um * 1.0e-6
    x_c = (H_PLANCK_J_S * C_LIGHT_M_S) / (lam_c_m * KB_J_PER_K * background_temp_K)
    if x_c > 500.0:
        integral_x = (x_c**2 + 2.0 * x_c + 2.0) * np.exp(-x_c)
    else:
        integral_x, _ = integrate.quad(
            lambda x: (x * x) * np.exp(-x) / (1.0 - np.exp(-x)),
            x_c,
            np.inf,
            epsabs=1e-12,
            epsrel=1e-10,
        )
    phi_bg_2pi = (
        2.0
        * np.pi
        * ((KB_J_PER_K * background_temp_K) ** 3)
        / ((H_PLANCK_J_S**3) * (C_LIGHT_M_S**2))
    ) * integral_x
    phi_bg = max(phi_bg_2pi * (sin_theta**2), 1e-30)
    if mode.upper() in ("PC", "PHOTOCONDUCTIVE"):
        dstar_m = (lam_c_m / (2.0 * H_PLANCK_J_S * C_LIGHT_M_S)) * np.sqrt(eqe / phi_bg)
    else:
        dstar_m = (lam_c_m / (H_PLANCK_J_S * C_LIGHT_M_S)) * np.sqrt(eqe / (2.0 * phi_bg))
    return float(dstar_m * 100.0)


@dataclass(frozen=True)
class Pecunia2025AuditResult:
    """Result of Pecunia-2025 thermodynamic BLIP & operating-tuple anti-cheat check."""

    passed: bool
    modeled_dstar_jones: float
    blip_dstar_jones: float
    blip_ratio: float
    eqe: float
    detector_claim_tuple: dict[str, Any] = field(default_factory=dict)
    violation_tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class PhysicalHypothesisSpec:
    """Microscopic competing physical law L (Oracle Q, Oracle C, Dynamic Q1/Q7, or MDL law)."""

    hypothesis_id: str
    zone: str  # "A1", "A2", "A3", "A4", "Q7"
    material: str  # "HgTe", "PbSe", "PbS", "CsPbBr3"
    is_coherent_quantum: bool
    optical_gap_eV: float
    confinement_energy_eV: float
    dot_diameter_nm: float
    lz: int
    j_bulk_ref_A_cm2: float
    t_ref_K: float
    v_ref_V: float
    intrinsic_activation_eV: float
    intrinsic_fano_factor: float
    intrinsic_optical_eqe: float
    nonlinear_tunnel_beta: float = 0.0
    auger_suppression_factor: float = 1.0
    q7_ligand_activity: float = 1.0
    collective_pi_coop: float = 0.0
    radiative_lifetime_ns: float = 1.2
    auger_rate_ref_ns_inv: float = 0.08
    w_quantum: float | None = None
    poole_frenkel_alpha: float | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def resolved_quantum_weight(self) -> float:
        """Continuous solver-divergence weight in [0.0, 1.0] gating coherent quantum disorder response."""
        if not self.is_coherent_quantum:
            return 0.0
        if self.w_quantum is None:
            return 1.0
        return float(np.clip(self.w_quantum, 0.0, 1.0))

    def resolved_poole_frenkel_alpha(self) -> float:
        """Classical field-assisted hopping curvature (0.0 for clean Zone A0 bulk Ohmic control)."""
        if self.poole_frenkel_alpha is not None:
            return float(max(0.0, self.poole_frenkel_alpha))
        return 0.0 if self.zone.upper() == "A0" else 0.45


_MATERIAL_DEFAULTS: dict[str, dict[str, float]] = {
    "HgTe": {"gap_eV": 0.325, "conf_eV": 0.28, "d_nm": 6.4, "eqe": 0.45},
    "PbSe": {"gap_eV": 0.580, "conf_eV": 0.31, "d_nm": 5.7, "eqe": 0.42},
    "PbS": {"gap_eV": 0.795, "conf_eV": 0.42, "d_nm": 5.0, "eqe": 0.35},
    "CsPbBr3": {"gap_eV": 2.380, "conf_eV": 0.22, "d_nm": 9.5, "eqe": 0.62},
}


class DirtyFilmSimulator:
    """Deterministic zero-fit forward model O(L, A) combining microscopic law L and sample dirt A."""

    def __init__(self, hypothesis: PhysicalHypothesisSpec) -> None:
        self.h = hypothesis
        self.pitch_nm = self.h.dot_diameter_nm + 0.45
        self.w_quantum: float = self.h.resolved_quantum_weight()
        self.pf_alpha: float = self.h.resolved_poole_frenkel_alpha()

    def optical_gap_and_urbach(self, temp_K: float, dirt: DirtParameters) -> tuple[float, float]:
        """Effective optical onset E_opt(T, sigma_R) and Urbach tail width E_U(T, sigma_R) in eV."""
        dt = temp_K - self.h.t_ref_K
        thermal_shift = (
            1.8e-4 * dt if self.h.material in ("HgTe", "PbSe", "PbS") else 4.0e-5 * dt
        )
        sigma_inhom = 2.0 * self.h.confinement_energy_eV * dirt.sigma_r_frac
        e_opt = max(
            0.08,
            self.h.optical_gap_eV + thermal_shift - (sigma_inhom**2) / (2.0 * 0.25),
        )
        kbt = KB_EV_PER_K * max(temp_K, 4.0)
        e_urbach = float(np.sqrt(kbt * kbt + (0.65 * sigma_inhom) ** 2))
        return float(e_opt), e_urbach

    def _thermal_coefficients(
        self,
        temp_K: float,
        dirt: DirtParameters,
    ) -> dict[str, float]:
        """Precompute voltage- and area-independent thermal coefficients at (temp_K, dirt)."""
        kbt = KB_EV_PER_K * max(temp_K, 4.0)
        kbt_ref = KB_EV_PER_K * max(self.h.t_ref_K, 4.0)
        v_ref = max(abs(self.h.v_ref_V), 1e-4)

        sigma_inhom = 2.0 * self.h.confinement_energy_eV * dirt.sigma_r_frac
        u_xi = min(1.5, dirt.xi_def_nm / max(self.h.lz * self.pitch_nm, 5.0))
        w_q = self.w_quantum
        c_saddle = 0.42 + w_q * (0.08 - 0.42)
        c_bassler = 0.55 + w_q * (0.15 - 0.55)
        e_act_floor = 0.035 + w_q * (0.004 - 0.035)
        saddle_softening = c_saddle * sigma_inhom * np.sqrt(u_xi)
        bassler_shift = (
            c_bassler
            * (sigma_inhom**2)
            / (2.0 * (kbt + sigma_inhom + 1e-4))
        )
        e_act_eff = max(
            e_act_floor,
            self.h.intrinsic_activation_eV - bassler_shift - saddle_softening,
        )
        arrhenius_factor = float(
            np.exp(np.clip(-e_act_eff * (1.0 / kbt - 1.0 / kbt_ref), -45.0, 35.0))
        )
        e_opt, _ = self.optical_gap_and_urbach(temp_K, dirt)
        trap_scale = dirt.n_trap_cm3 / 1.0e16
        srh_prefac = 1.8e-3 * trap_scale * float(np.exp(np.clip(-e_opt / (2.0 * kbt), -60.0, 0.0)))

        j_rad0_bare = self.radiative_dark_saturation_j0(temp_K, dirt, include_dead_zone=False)
        auger_mult = 18.0 / max(self.h.auger_suppression_factor, 0.05)
        auger_rad_prefac = j_rad0_bare * (1.0 + auger_mult)

        pin_therm = float(
            np.exp(
                np.clip(-dirt.phi_pinhole_eV * (1.0 / kbt - 1.0 / kbt_ref), -35.0, 20.0)
            )
        )
        return {
            "kbt": kbt,
            "v_ref": v_ref,
            "j_ch_prefac": self.h.j_bulk_ref_A_cm2 * arrhenius_factor,
            "srh_prefac": srh_prefac,
            "auger_rad_prefac": auger_rad_prefac,
            "pin_prefac": dirt.g_pinhole_S * pin_therm,
        }

    def _mesa_response(
        self,
        v: np.ndarray,
        tc: Mapping[str, float],
        active: float,
        count_per_cm2: np.ndarray,
    ) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
        """Return the four nonnegative branches and their summed dJ/d|V_int|."""
        vr = tc["v_ref"]
        x = v / vr
        w = self.w_quantum
        pf = self.pf_alpha
        # Differentiate x*(1-alpha + alpha*sqrt(x)) without division by v.
        root = pf * np.sqrt(x)
        channel = (1.0-w) * x * (1.0-pf+root)
        slope = (1.0-w) * (1.0-pf+1.5*root) / vr
        if w > 0.0:
            beta = self.h.nonlinear_tunnel_beta
            tunnel = w * np.exp(beta * (v-vr))
            channel += tunnel * x
            slope += tunnel * (1.0+beta*v) / vr

        ch = active * tc["j_ch_prefac"]
        srh = active * tc["srh_prefac"]
        rad = active * tc["auger_rad_prefac"]
        vs = 2.0 * tc["kbt"] + .015
        va = max(tc["kbt"], .001)
        fs, fa = np.tanh(v/vs), np.tanh(v/va)
        pin = count_per_cm2 * tc["pin_prefac"]
        field = 1.25 * np.sqrt(v/.10)
        currents = (ch*channel, srh*fs, rad*fa, pin*v*(1.0+field))
        dj = (ch*slope + srh*(1.0-fs*fs)/vs + rad*(1.0-fa*fa)/va
              + pin*(1.0+1.5*field))
        return currents, dj

    def _eval_j_from_coeffs(
        self,
        v_in: float | np.ndarray,
        tc: Mapping[str, float],
    ) -> tuple[Any, Any, Any, Any]:
        """Evaluate unscaled branches and current per pinhole at |V_int|."""
        currents, _ = self._mesa_response(np.abs(v_in), tc, 1., np.asarray(1.))
        return currents[0], currents[1], currents[2], currents[3]

    def _solve_mesa(
        self,
        bias_V: float,
        dirt: DirtParameters,
        area_um2: float,
        counts: np.ndarray,
        tc: Mapping[str, float],
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
        """Bracket on [0, |V|]. Accept only solutions with a small circuit residual."""
        applied = abs(float(bias_V))
        if not np.isfinite(area_um2) or area_um2 <= 0 or not np.isfinite(applied):
            raise ValueError("Require a positive finite area and a finite bias")
        k = np.asarray(counts, dtype=np.float64)
        if np.any(k < 0) or not np.all(np.isfinite(k)):
            raise ValueError("Pinhole counts must be finite and nonnegative")
        active = max(1.0-dirt.dead_zone_fraction, .05)
        rs = max(dirt.r_series_ohm_cm2, 0.0)
        density = k / (area_um2 * 1.e-8)
        lo = np.zeros_like(k)
        hi = np.full_like(k, applied)
        v = hi
        for _ in range(96):
            parts, dj = self._mesa_response(v, tc, active, density)
            j = sum(parts)
            f = v + rs*j - applied
            done = np.abs(f) <= 1.e-13 * applied
            if np.all(done):
                if not np.all(np.isfinite(j)) or np.any(j < 0.):
                    raise ArithmeticError("Invalid mesa current")
                return j, v, parts
            # Freeze converged entries. Moving them to a bracket midpoint after
            # Newton converges corrupts k-dependent quantiles.
            hi = np.where(f > 0., v, hi)
            lo = np.where(f < 0., v, lo)
            proposal = v - f / (1.0 + rs*dj)
            safe = (proposal > lo) & (proposal < hi)
            v = np.where(done, v, np.where(safe, proposal, (lo+hi)*.5))
        raise ArithmeticError("Mesa current failed the series-resistance closure check")

    def solve_mesa_j_dark_batch_k(
        self,
        temp_K: float,
        bias_V: float,
        dirt: DirtParameters,
        area_um2: float,
        pinhole_counts: np.ndarray,
        tc: Mapping[str, float] | None = None,
    ) -> np.ndarray:
        """Return dark current magnitude (A/cm²) for each pinhole count."""
        coeffs = tc if tc is not None else self._thermal_coefficients(temp_K, dirt)
        j, _, _ = self._solve_mesa(bias_V, dirt, area_um2, pinhole_counts, coeffs)
        return np.asarray(j, dtype=np.float64)

    def solve_mesa_j_dark(
        self,
        temp_K: float,
        bias_V: float,
        dirt: DirtParameters,
        area_um2: float,
        pinhole_count_k: float,
    ) -> tuple[float, float, dict[str, float]]:
        """Solve |V_int| + J_total(|V_int|) R_s A = |V|, returning magnitudes."""
        tc = self._thermal_coefficients(temp_K, dirt)
        j, v, branches = self._solve_mesa(
            bias_V, dirt, area_um2, np.asarray(pinhole_count_k), tc
        )
        parts = {
            "j_channel_A_cm2": float(branches[0]),
            "j_srh_A_cm2": float(branches[1]),
            "j_auger_rad_A_cm2": float(branches[2]),
            "j_pinhole_A_cm2": float(branches[3]),
            "v_internal_V": float(v),
        }
        return float(j), float(v), parts

    def radiative_dark_saturation_j0(
        self,
        temp_K: float,
        dirt: DirtParameters,
        include_dead_zone: bool = True,
    ) -> float:
        """Van Roosbroeck-Shockley radiative dark-saturation current density J_rad,0(T) (A/cm^2)."""
        e_opt, e_urbach = self.optical_gap_and_urbach(temp_K, dirt)
        kbt = KB_EV_PER_K * max(temp_K, 4.0)
        active_fill = (1.0 - dirt.dead_zone_fraction) if include_dead_zone else 1.0
        eqe_peak = np.clip(self.h.intrinsic_optical_eqe, 1e-4, 1.0)

        e_min = max(0.04, e_opt - 4.0 * e_urbach)
        e_max = e_opt + max(18.0 * kbt, 0.40)
        e_grid = np.linspace(e_min, e_max, 72)
        absorptance = eqe_peak / (
            1.0 + np.exp(np.clip(-(e_grid - e_opt) / max(e_urbach, 1e-4), -40.0, 40.0))
        )
        x_grid = np.clip(e_grid / kbt, 1e-3, 650.0)
        boltz = np.exp(-x_grid) / np.maximum(1.0 - np.exp(-x_grid), 1e-30)

        prefac_m2_s = (E_CHARGE_C**3) / (
            4.0 * (np.pi**2) * (HBAR_J_S**3) * (C_LIGHT_M_S**2)
        )
        integrand = prefac_m2_s * absorptance * (e_grid**2) * boltz
        photon_flux_m2_s = float(np.trapezoid(integrand, e_grid))
        j_rad_a_cm2 = active_fill * E_CHARGE_C * photon_flux_m2_s * 1.0e-4
        return float(max(j_rad_a_cm2, 1e-300))

    def effective_fano_noise_spectrum(
        self,
        freqs_hz: np.ndarray | list[float] | tuple[float, ...],
        temp_K: float,
        bias_V: float,
        dirt: DirtParameters,
        area_um2: float,
        pinhole_count_k: float = 0.0,
        precomputed_mesa: tuple[float, float, Mapping[str, float]] | None = None,
    ) -> np.ndarray:
        """Vectorized effective Fano noise spectrum F_eff(f, T, V) = S_I(2*pi*f) / (2 * e * I)."""
        if precomputed_mesa is not None:
            j_tot, v_int, parts = precomputed_mesa
        else:
            j_tot, v_int, parts = self.solve_mesa_j_dark(
                temp_K=temp_K,
                bias_V=bias_V,
                dirt=dirt,
                area_um2=area_um2,
                pinhole_count_k=pinhole_count_k,
            )
        area_cm2 = max(area_um2 * 1.0e-8, 1.0e-12)
        active_fill = max(1.0 - dirt.dead_zone_fraction, 0.05)
        i_tot = max(j_tot * area_cm2, 1e-300)

        w_ch = parts["j_channel_A_cm2"] / j_tot
        w_other = max(0.0, 1.0 - w_ch)
        f_shot_micro = w_ch * self.h.intrinsic_fano_factor + w_other * 1.0
        v_drop_frac = np.clip((abs(bias_V) - v_int) / max(abs(bias_V), 1e-7), 0.0, 0.92)
        f_shot = f_shot_micro * ((1.0 - 0.55 * v_drop_frac) ** 2)

        kbt = KB_EV_PER_K * max(temp_K, 4.0)
        u_th = max(abs(v_int), 1e-6) / (2.0 * kbt)
        coth_factor = float(1.0 / np.tanh(min(u_th, 25.0)))
        f_shot_th = f_shot * coth_factor

        n_parallel = max((area_um2 * 1.0e6) * active_fill / (self.pitch_nm**2), 1.0)
        n_dots = n_parallel * max(self.h.lz, 1)
        f_arr = np.maximum(np.asarray(freqs_hz, dtype=np.float64), 1e-3)
        omega = 2.0 * np.pi * f_arr

        trap_frac = min(dirt.n_trap_cm3 / 1.0e18, 1.0)
        s_rel_gr = (0.04 * trap_frac / n_dots) * (
            4.0 * dirt.tau_gr_s / (1.0 + (omega * dirt.tau_gr_s) ** 2)
        )

        tau_0 = 1.0e-12
        sigma_b_eV = 0.055
        eb_nodes = np.maximum(0.05, dirt.e_bind_q7_eV + sigma_b_eV * _GH_Z)
        tau_nodes = tau_0 * np.exp(np.clip(eb_nodes / kbt, 0.0, 85.0))
        lorentz_mat = (4.0 * tau_nodes[None, :]) / (
            1.0 + (omega[:, None] * tau_nodes[None, :]) ** 2
        )
        s_rel_q7 = (
            dirt.alpha_q7_telegraph * self.h.q7_ligand_activity / n_dots
        ) * (lorentz_mat @ _GH_PROB_W)

        i_bulk = max((j_tot - parts["j_pinhole_A_cm2"]) * area_cm2, 0.0)
        s_excess = (i_bulk**2) * (s_rel_gr + s_rel_q7)
        return np.asarray(f_shot_th + s_excess / (2.0 * E_CHARGE_C * i_tot), dtype=np.float64)

    def effective_fano_noise(
        self,
        freq_hz: float,
        temp_K: float,
        bias_V: float,
        dirt: DirtParameters,
        area_um2: float,
        pinhole_count_k: float = 0.0,
    ) -> float:
        """Area-canceling effective Fano noise ratio F_eff(f, T, V) = S_I(2*pi*f) / (2 * e * I)."""
        return float(
            self.effective_fano_noise_spectrum(
                freqs_hz=np.array([freq_hz], dtype=np.float64),
                temp_K=temp_K,
                bias_V=bias_V,
                dirt=dirt,
                area_um2=area_um2,
                pinhole_count_k=pinhole_count_k,
            )[0]
        )

    def pulsed_fluence_observables(
        self,
        fluence_uJ_cm2: float,
        temp_K: float,
        dirt: DirtParameters,
    ) -> dict[str, float]:
        """Single-spot pulsed optical response (peak burst intensity, delay/decay time, radiative yield)."""
        phi = max(float(fluence_uJ_cm2), 1e-5)
        active_fill = max(1.0 - dirt.dead_zone_fraction, 0.05)
        sigma_inhom_meV = 2000.0 * self.h.confinement_energy_eV * dirt.sigma_r_frac
        gamma_rad = 1.0 / max(self.h.radiative_lifetime_ns, 0.05)

        trap_ratio = dirt.n_trap_cm3 / 1.0e16
        gamma_nr0 = 0.22 * np.sqrt(max(trap_ratio, 1e-4))
        phi_bleach = 0.65 * np.sqrt(max(trap_ratio, 0.05))
        gamma_nr_eff = gamma_nr0 / (1.0 + phi / phi_bleach)

        phi_sat = 22.0
        n_exc = (phi / 1.0) / (1.0 + phi / phi_sat)
        gamma_auger = (
            self.h.auger_rate_ref_ns_inv / max(self.h.auger_suppression_factor, 0.1)
        ) * (n_exc**1.35)

        qy_c = gamma_rad / (gamma_rad + gamma_nr_eff + gamma_auger)
        gate_factor = qy_c / (0.35 + 0.65 * qy_c)
        i_peak_c = active_fill * n_exc * gamma_rad * gate_factor
        tau_delay_c = 1.0 / max(gamma_rad + gamma_nr_eff + gamma_auger, 1e-4)

        w_q = self.w_quantum
        coop_excess = w_q * max(0.0, self.h.collective_pi_coop - 1.0)
        if coop_excess > 0.0:
            dephasing_damp = 1.0 / (
                1.0 + (sigma_inhom_meV / 65.0) ** 2 + (temp_K / 180.0) ** 2
            )
            n_coh_eff = coop_excess * dephasing_damp * n_exc
            lock_weight = (n_coh_eff**2) / (1.0 + (n_coh_eff**2))
            gamma_rad_eff = gamma_rad * (1.0 + 0.85 * lock_weight * n_coh_eff)
            qy_q = gamma_rad_eff / (gamma_rad_eff + gamma_nr_eff + gamma_auger)
            gate_factor_q = qy_q / (0.35 + 0.65 * qy_q)
            coop_gain = 1.0 + 1.85 * lock_weight * n_coh_eff
            # Smooth C^1 transition at collective_pi_coop -> 1.0 (eliminates the 68x gate_factor jump!)
            i_peak_q = active_fill * n_exc * gamma_rad * gate_factor_q * coop_gain
            tau_sr = (
                self.h.radiative_lifetime_ns
                * np.log(2.7182818 + 1.5 * n_coh_eff)
                / (
                    1.0
                    + 1.45 * n_coh_eff
                    + 0.25 * (gamma_nr_eff + gamma_auger) / gamma_rad
                )
            )
            blend_sr = n_coh_eff / (1.0 + n_coh_eff)
            tau_delay_q = (1.0 - blend_sr) * tau_delay_c + blend_sr * tau_sr
            i_peak = (1.0 - w_q) * i_peak_c + w_q * i_peak_q
            tau_delay_ns = (1.0 - w_q) * tau_delay_c + w_q * tau_delay_q
            qy_rad = (1.0 - w_q) * qy_c + w_q * qy_q
        else:
            i_peak = i_peak_c
            tau_delay_ns = tau_delay_c
            qy_rad = qy_c

        y_integrated = active_fill * n_exc * qy_rad
        return {
            "i_peak": float(max(i_peak, 1e-18)),
            "tau_ns": float(max(tau_delay_ns, 1e-5)),
            "y_rad": float(max(y_integrated, 1e-18)),
            "qy_rad": float(np.clip(qy_rad, 0.0, 1.0)),
        }

    def audit_pecunia_2025_blip(
        self,
        dirt: DirtParameters,
        area_um2: float = 225.0,
        fov_half_angle_deg: float = 30.0,
        bandwidth_hz: float = 1.0,
        noise_freq_hz: float = 1000.0,
        background_temp_K: float = 300.0,
    ) -> Pecunia2025AuditResult:
        """Verify complete operating tuple, passive EQE <= 1, and full-PSD D* <= D*_BLIP."""
        violations: list[str] = []
        if fov_half_angle_deg <= 0.0 or fov_half_angle_deg > 90.0:
            violations.append("invalid_fov_half_angle_deg")
        if bandwidth_hz <= 0.0:
            violations.append("invalid_bandwidth_hz")

        e_opt, _ = self.optical_gap_and_urbach(self.h.t_ref_K, dirt)
        cutoff_um = (H_PLANCK_J_S * C_LIGHT_M_S / (e_opt * E_CHARGE_C)) * 1.0e6
        active_fill = max(1.0 - dirt.dead_zone_fraction, 0.0)
        eqe_eff = float(self.h.intrinsic_optical_eqe * active_fill)

        if eqe_eff <= 0.0 or eqe_eff > 1.0 + 1e-12:
            violations.append("eqe_exceeds_unity_without_gain")

        blip_dstar = compute_blip_dstar_jones(
            cutoff_wavelength_um=cutoff_um,
            eqe=min(max(eqe_eff, 1e-6), 1.0),
            fov_half_angle_deg=fov_half_angle_deg,
            background_temp_K=background_temp_K,
            mode="PV",
        )

        area_cm2 = max(area_um2 * 1.0e-8, 1e-12)
        lam_pin = dirt.rho_shunt_um2 * area_um2
        j_dark, _, _ = self.solve_mesa_j_dark(
            temp_K=self.h.t_ref_K,
            bias_V=self.h.v_ref_V,
            dirt=dirt,
            area_um2=area_um2,
            pinhole_count_k=lam_pin,
        )
        i_dark = j_dark * area_cm2
        f_eff = self.effective_fano_noise(
            freq_hz=noise_freq_hz,
            temp_K=self.h.t_ref_K,
            bias_V=self.h.v_ref_V,
            dirt=dirt,
            area_um2=area_um2,
            pinhole_count_k=lam_pin,
        )
        s_i_dark = 2.0 * E_CHARGE_C * i_dark * max(f_eff, 0.0)

        responsivity_A_W = E_CHARGE_C * eqe_eff / (e_opt * E_CHARGE_C)
        if blip_dstar > 0.0 and eqe_eff > 0.0:
            s_i_bg = ((responsivity_A_W * np.sqrt(area_cm2)) / blip_dstar) ** 2
        else:
            s_i_bg = 0.0

        s_i_total = max(s_i_dark + s_i_bg, 1e-40)
        dstar_modeled = (
            responsivity_A_W
            * np.sqrt(area_cm2 * bandwidth_hz)
            / np.sqrt(s_i_total * bandwidth_hz)
        )
        blip_ratio = dstar_modeled / max(blip_dstar, 1e-30) if blip_dstar > 0.0 else 1.0
        if blip_dstar > 0.0 and dstar_modeled > blip_dstar * (1.0 + 1e-9):
            violations.append("super_blip_thermodynamic_violation")

        claim_tuple: dict[str, Any] = {
            "claim_id": f"pecunia_check_{self.h.hypothesis_id}",
            "temperature_K": float(self.h.t_ref_K),
            "bias_V": float(self.h.v_ref_V),
            "cutoff_um": float(cutoff_um),
            "fov_deg": float(2.0 * fov_half_angle_deg),
            "modulation_freq_hz": float(noise_freq_hz),
            "noise_bandwidth_hz": float(bandwidth_hz),
            "device_area_cm2": float(area_cm2),
            "mode": "photovoltaic",
            "reported_d_star_jones": float(dstar_modeled),
            "eqe": float(eqe_eff),
            "has_internal_gain": False,
            "gain_factor": 1.0,
            "noise_measured_directly": True,
            "unmeasured_noise_psd_shortcut": False,
            "non_simultaneous_condition_splicing": False,
        }

        return Pecunia2025AuditResult(
            passed=(len(violations) == 0),
            modeled_dstar_jones=float(dstar_modeled),
            blip_dstar_jones=float(blip_dstar),
            blip_ratio=float(blip_ratio),
            eqe=eqe_eff,
            detector_claim_tuple=claim_tuple,
            violation_tags=tuple(violations),
        )


def coerce_oracle_comparison_result(
    record: OracleComparisonResult | Mapping[str, Any],
) -> tuple[OracleComparisonResult, str | None]:
    """Coerce an OracleComparisonResult or serialized dict record (+ optional zone tag)."""
    if isinstance(record, OracleComparisonResult):
        return record, None
    raw = dict(record)
    zone_tag = str(raw["zone"]) if "zone" in raw and raw["zone"] is not None else None
    cfg_raw = raw["config"]
    cfg = cfg_raw if isinstance(cfg_raw, ColumnDisorderConfig) else ColumnDisorderConfig(**cfg_raw)
    res = OracleComparisonResult(
        config=cfg,
        tier=str(raw.get("tier", "cpu-ci")),
        precision_policy=str(raw.get("precision_policy", "c64+f64_accum")),
        quantum_conductance_G0=float(raw["quantum_conductance_G0"]),
        quantum_j_dark_A_cm2=float(raw["quantum_j_dark_A_cm2"]),
        quantum_fano_factor=float(raw["quantum_fano_factor"]),
        quantum_absorption_int=float(raw["quantum_absorption_int"]),
        classical_conductance_G0=float(raw["classical_conductance_G0"]),
        classical_j_dark_A_cm2=float(raw["classical_j_dark_A_cm2"]),
        classical_fano_factor=float(raw["classical_fano_factor"]),
        classical_absorption_int=float(raw["classical_absorption_int"]),
        conductance_ratio_q_over_c=float(raw["conductance_ratio_q_over_c"]),
        fano_divergence=float(raw["fano_divergence"]),
        j_anomaly_score=float(raw["j_anomaly_score"]),
        stiff_pi=dict(raw.get("stiff_pi", {})),
        unitarity_residual=float(raw.get("unitarity_residual", 0.0)),
        hermiticity_residual=float(raw.get("hermiticity_residual", 0.0)),
        kirchhoff_current_residual=float(raw.get("kirchhoff_current_residual", 0.0)),
        monomer_limit_residual=float(raw.get("monomer_limit_residual", 0.0)),
        extra_observables=dict(raw.get("extra_observables", {})),
    )
    return res, zone_tag


def compute_oracle_quantum_divergence_weight(
    result: OracleComparisonResult | Mapping[str, Any],
) -> float:
    """Compute continuous solver-divergence weight w_quantum in [0.0, 1.0] from Oracle Q vs Oracle C.

    Returns exact 0.0 whenever Oracle Q and Oracle C observables are identical
    (G_Q == G_C, J_Q == J_C, F_Q == F_C, A_Q == A_C, and zero anomaly divergence).
    """
    coerced, _ = coerce_oracle_comparison_result(result)
    g_q = max(abs(float(coerced.quantum_conductance_G0)), 1.0e-30)
    g_c = max(abs(float(coerced.classical_conductance_G0)), 1.0e-30)
    d_ln_g = abs(float(np.log(g_q / g_c)))

    j_q = max(abs(float(coerced.quantum_j_dark_A_cm2)), 1.0e-30)
    j_c = max(abs(float(coerced.classical_j_dark_A_cm2)), 1.0e-30)
    d_ln_j = abs(float(np.log(j_q / j_c)))

    d_fano = abs(float(coerced.quantum_fano_factor) - float(coerced.classical_fano_factor))

    a_q = max(abs(float(coerced.quantum_absorption_int)), 1.0e-30)
    a_c = max(abs(float(coerced.classical_absorption_int)), 1.0e-30)
    d_ln_a = abs(float(np.log(a_q / a_c)))

    extra = coerced.extra_observables or {}
    if "auger_phase_space_quantum" in extra and "auger_phase_space_classical" in extra:
        aps_q = max(abs(float(extra["auger_phase_space_quantum"])), 1.0e-30)
        aps_c = max(abs(float(extra["auger_phase_space_classical"])), 1.0e-30)
        auger_ratio = aps_c / aps_q
    elif "auger_suppression_ratio_c_over_q" in extra:
        auger_ratio = max(float(extra["auger_suppression_ratio_c_over_q"]), 1.0e-30)
    elif "auger_suppression_factor" in extra:
        auger_ratio = max(float(extra["auger_suppression_factor"]), 1.0e-30)
    else:
        auger_ratio = 1.0

    primary_div = max(d_ln_g, d_ln_j, d_fano, d_ln_a)
    if primary_div <= 1.0e-12 and float(coerced.j_anomaly_score) <= 1.0e-12:
        return 0.0

    d_ln_auger = abs(float(np.log(max(auger_ratio, 1.0e-30))))
    raw_div_sq = (
        (d_ln_g / 0.45) ** 2
        + (d_ln_j / 0.45) ** 2
        + (d_fano / 0.15) ** 2
        + (d_ln_a / 0.35) ** 2
        + (d_ln_auger / 0.45) ** 2
    )
    if raw_div_sq <= 1.0e-26:
        return 0.0
    return float(np.clip(1.0 - np.exp(-raw_div_sq), 0.0, 1.0))


def compute_hypothesis_pair_quantum_weight(
    l1: PhysicalHypothesisSpec,
    l2: PhysicalHypothesisSpec,
) -> float:
    """Derive continuous w_quantum in [0.0, 1.0] from intrinsic observable differences between L1 and L2."""
    if not l1.is_coherent_quantum:
        return 0.0
    if l1.w_quantum is not None:
        return float(np.clip(l1.w_quantum, 0.0, 1.0))

    d_ln_j = abs(float(np.log(max(l1.j_bulk_ref_A_cm2, 1.0e-30) / max(l2.j_bulk_ref_A_cm2, 1.0e-30))))
    d_ea = abs(float(l1.intrinsic_activation_eV) - float(l2.intrinsic_activation_eV))
    d_fano = abs(float(l1.intrinsic_fano_factor) - float(l2.intrinsic_fano_factor))
    d_eqe = abs(float(l1.intrinsic_optical_eqe) - float(l2.intrinsic_optical_eqe))
    d_ln_auger = abs(
        float(np.log(max(l1.auger_suppression_factor, 1.0e-30) / max(l2.auger_suppression_factor, 1.0e-30)))
    )
    d_coop = abs(float(l1.collective_pi_coop) - float(l2.collective_pi_coop))
    d_q7 = abs(float(np.log(max(l1.q7_ligand_activity, 1.0e-30) / max(l2.q7_ligand_activity, 1.0e-30))))

    raw_div_sq = (
        (d_ln_j / 0.45) ** 2
        + (d_ea / 0.03) ** 2
        + (d_fano / 0.15) ** 2
        + (d_eqe / 0.10) ** 2
        + (d_ln_auger / 0.45) ** 2
        + (d_coop / 1.50) ** 2
        + (d_q7 / 0.45) ** 2
    )
    if raw_div_sq <= 1.0e-26:
        return 0.0
    return float(np.clip(1.0 - np.exp(-raw_div_sq), 0.0, 1.0))


def build_hypotheses_from_oracle_result(
    result: OracleComparisonResult | Mapping[str, Any],
    mdl_law: BarePrimitiveMDLLaw | None = None,
    zone_override: str | None = None,
) -> tuple[PhysicalHypothesisSpec, PhysicalHypothesisSpec]:
    """Build matched (L1_quantum_anomaly, L2_classical_null) pair directly from Path A OracleComparisonResult."""
    coerced, record_zone = coerce_oracle_comparison_result(result)
    cfg: ColumnDisorderConfig = coerced.config
    mat = cfg.material if cfg.material in _MATERIAL_DEFAULTS else "HgTe"
    mdef = _MATERIAL_DEFAULTS[mat]
    zone = (
        zone_override
        or record_zone
        or (
            mdl_law.zone
            if mdl_law is not None
            else _infer_zone_from_config(cfg, coerced.extra_observables)
        )
    )

    w_quantum = compute_oracle_quantum_divergence_weight(coerced)
    t_ref = float(max(cfg.temperature_K, 10.0))
    v_ref = float(max(abs(cfg.bias_V), 0.02))
    extra = coerced.extra_observables
    gap_eV = float(extra.get("optical_gap_eV", mdef["gap_eV"]))
    conf_eV = float(extra.get("confinement_energy_eV", mdef["conf_eV"]))

    j_q_raw = float(max(abs(coerced.quantum_j_dark_A_cm2), 1e-12))
    j_c = float(max(abs(coerced.classical_j_dark_A_cm2), 1e-12))
    # Strictly preserve the classical baseline L2 independent of w_quantum;
    # as w_quantum -> 0, bend ONLY the quantum candidate L1 smoothly onto L2!
    j_q = float(np.exp(np.log(j_c) + w_quantum * (np.log(j_q_raw) - np.log(j_c))))
    f_q_clip = float(np.clip(coerced.quantum_fano_factor, 0.02, 4.5))
    f_c_clip = float(np.clip(coerced.classical_fano_factor, 0.02, 4.5))
    f_c_eff = f_c_clip
    f_q_eff = float(f_c_eff + w_quantum * (f_q_clip - f_c_eff))

    abs_ratio = float(
        max(coerced.quantum_absorption_int, 1e-9) / max(coerced.classical_absorption_int, 1e-9)
    )
    eqe_c = float(np.clip(mdef["eqe"], 0.05, 0.90))
    eqe_q_target = float(np.clip(eqe_c * min(max(abs_ratio, 0.5), 1.5), 0.05, 0.95))
    eqe_q = float(eqe_c + w_quantum * (eqe_q_target - eqe_c))

    ea_q_raw = extra.get("arrhenius_activation_q_eV", extra.get("quantum_activation_eV"))
    ea_c_raw = extra.get("arrhenius_activation_c_eV", extra.get("classical_activation_eV"))

    if zone == "A1":
        ea_q_target = float(ea_q_raw) if ea_q_raw is not None else 0.028
        ea_c_base = float(ea_c_raw) if ea_c_raw is not None else 0.46 * gap_eV
        auger_q = 1.0
        pi_coop_q = 0.0
    elif zone == "A2":
        ea_q_target = float(ea_q_raw) if ea_q_raw is not None else 0.78 * gap_eV
        ea_c_base = float(ea_c_raw) if ea_c_raw is not None else 0.42 * gap_eV
        auger_q = 1.0
        pi_coop_q = 0.0
    elif zone == "A3":
        ea_q_target = float(ea_q_raw) if ea_q_raw is not None else 0.88 * gap_eV
        ea_c_base = float(ea_c_raw) if ea_c_raw is not None else 0.48 * gap_eV
        auger_raw = float(
            max(
                extra.get("auger_suppression_ratio_c_over_q", 0.0),
                extra.get("auger_suppression_factor", 0.0),
                coerced.j_anomaly_score,
            )
        )
        auger_q = float(1.0 + w_quantum * max(0.0, auger_raw - 1.0))
        pi_coop_q = 0.0
    elif zone == "A4":
        ea_q_target = float(ea_q_raw) if ea_q_raw is not None else 0.45 * gap_eV
        ea_c_base = float(ea_c_raw) if ea_c_raw is not None else 0.45 * gap_eV
        auger_q = 1.0
        pi_coop_raw = float(
            max(
                coerced.stiff_pi.get("Pi_coop", 0.0),
                extra.get("n_coh", 0.0),
                extra.get("eta_superradiant", 0.0),
                abs_ratio,
            )
        )
        pi_coop_q = float(w_quantum * pi_coop_raw)
    else:
        ea_q_target = float(ea_q_raw) if ea_q_raw is not None else 0.45 * gap_eV
        ea_c_base = float(ea_c_raw) if ea_c_raw is not None else 0.45 * gap_eV
        auger_q = 1.0
        pi_coop_q = 0.0

    ea_c_eff = float(max(ea_c_base, 0.04))
    ea_q_eff = float(ea_c_eff + w_quantum * (max(ea_q_target, 0.005) - ea_c_eff))
    beta_target = 1.8 if zone == "A1" else (0.0 if zone == "A0" else 0.4)
    beta_q_eff = float(w_quantum * beta_target)

    law_tag = f"_{mdl_law.law_id}" if mdl_law is not None else ""
    l1 = PhysicalHypothesisSpec(
        hypothesis_id=f"OracleQ_{mat}_{zone}{law_tag}",
        zone=zone,
        material=mat,
        is_coherent_quantum=True,
        optical_gap_eV=gap_eV,
        confinement_energy_eV=conf_eV,
        dot_diameter_nm=float(cfg.dot_diameter_nm),
        lz=int(cfg.lz),
        j_bulk_ref_A_cm2=j_q,
        t_ref_K=t_ref,
        v_ref_V=v_ref,
        intrinsic_activation_eV=ea_q_eff,
        intrinsic_fano_factor=f_q_eff,
        intrinsic_optical_eqe=eqe_q,
        nonlinear_tunnel_beta=beta_q_eff,
        auger_suppression_factor=max(auger_q, 1.0),
        q7_ligand_activity=1.0,
        collective_pi_coop=pi_coop_q,
        w_quantum=w_quantum,
        extra_metadata={
            "j_anomaly_score": float(coerced.j_anomaly_score),
            "w_quantum": w_quantum,
        },
    )
    l2 = PhysicalHypothesisSpec(
        hypothesis_id=f"OracleC_DirtyFilm_{mat}_{zone}",
        zone=zone,
        material=mat,
        is_coherent_quantum=False,
        optical_gap_eV=gap_eV,
        confinement_energy_eV=conf_eV,
        dot_diameter_nm=float(cfg.dot_diameter_nm),
        lz=int(cfg.lz),
        j_bulk_ref_A_cm2=j_c,
        t_ref_K=t_ref,
        v_ref_V=v_ref,
        intrinsic_activation_eV=ea_c_eff,
        intrinsic_fano_factor=f_c_eff,
        intrinsic_optical_eqe=eqe_c,
        nonlinear_tunnel_beta=0.0,
        auger_suppression_factor=1.0,
        q7_ligand_activity=1.0,
        collective_pi_coop=0.0,
        w_quantum=0.0,
    )
    return l1, l2


def _infer_zone_from_config(cfg: ColumnDisorderConfig, extra: Mapping[str, Any]) -> str:
    if cfg.collective_boson_rank_m > 0 or cfg.material == "CsPbBr3":
        return "A4"
    if bool(extra.get("auger_is_blockaded", False)) or float(
        extra.get("auger_suppression_ratio_c_over_q", 1.0)
    ) >= 8.0:
        return "A3"
    if cfg.biplane_step_parity != 0 and cfg.material in ("PbSe", "PbS"):
        return "A2"
    return "A1"


def canonical_zone_hypothesis_pair(
    zone: str,
) -> tuple[PhysicalHypothesisSpec, PhysicalHypothesisSpec]:
    """Zero-fit canonical (L1, L2) benchmark pairs across Zones A1-A4 and Dynamic Q7."""
    z = zone.upper()
    if z == "A1":
        l1 = PhysicalHypothesisSpec(
            hypothesis_id="L1_ZoneA1_HgTe_KramersResonantBridge",
            zone="A1",
            material="HgTe",
            is_coherent_quantum=True,
            optical_gap_eV=0.325,
            confinement_energy_eV=0.28,
            dot_diameter_nm=6.4,
            lz=20,
            j_bulk_ref_A_cm2=2.8e-5,
            t_ref_K=77.0,
            v_ref_V=0.10,
            intrinsic_activation_eV=0.026,
            intrinsic_fano_factor=0.26,
            intrinsic_optical_eqe=0.46,
            nonlinear_tunnel_beta=1.9,
        )
        l2 = PhysicalHypothesisSpec(
            hypothesis_id="L2_ZoneA1_ClassicalKirchhoff_Plus_Dirt",
            zone="A1",
            material="HgTe",
            is_coherent_quantum=False,
            optical_gap_eV=0.325,
            confinement_energy_eV=0.28,
            dot_diameter_nm=6.4,
            lz=20,
            j_bulk_ref_A_cm2=1.05e-6,
            t_ref_K=77.0,
            v_ref_V=0.10,
            intrinsic_activation_eV=0.148,
            intrinsic_fano_factor=1.0,
            intrinsic_optical_eqe=0.45,
        )
        return l1, l2

    if z == "A2":
        l1 = PhysicalHypothesisSpec(
            hypothesis_id="L1_ZoneA2_PbSe_ValleyFanoAntiresonance",
            zone="A2",
            material="PbSe",
            is_coherent_quantum=True,
            optical_gap_eV=0.580,
            confinement_energy_eV=0.31,
            dot_diameter_nm=5.7,
            lz=16,
            j_bulk_ref_A_cm2=4.2e-8,
            t_ref_K=150.0,
            v_ref_V=0.10,
            intrinsic_activation_eV=0.45,
            intrinsic_fano_factor=0.34,
            intrinsic_optical_eqe=0.44,
            nonlinear_tunnel_beta=0.35,
        )
        l2 = PhysicalHypothesisSpec(
            hypothesis_id="L2_ZoneA2_ClassicalRockSaltHopping_Plus_Dirt",
            zone="A2",
            material="PbSe",
            is_coherent_quantum=False,
            optical_gap_eV=0.580,
            confinement_energy_eV=0.31,
            dot_diameter_nm=5.7,
            lz=16,
            j_bulk_ref_A_cm2=7.6e-7,
            t_ref_K=150.0,
            v_ref_V=0.10,
            intrinsic_activation_eV=0.23,
            intrinsic_fano_factor=1.0,
            intrinsic_optical_eqe=0.44,
        )
        return l1, l2

    if z == "A3":
        l1 = PhysicalHypothesisSpec(
            hypothesis_id="L1_ZoneA3_Q1_HgTe_MinibandAugerBlockade",
            zone="A3",
            material="HgTe",
            is_coherent_quantum=True,
            optical_gap_eV=0.325,
            confinement_energy_eV=0.28,
            dot_diameter_nm=8.4,
            lz=20,
            j_bulk_ref_A_cm2=8.5e-5,
            t_ref_K=200.0,
            v_ref_V=0.10,
            intrinsic_activation_eV=0.285,
            intrinsic_fano_factor=0.42,
            intrinsic_optical_eqe=0.48,
            auger_suppression_factor=16.0,
        )
        l2 = PhysicalHypothesisSpec(
            hypothesis_id="L2_ZoneA3_BulkGapLawAuger_Plus_Dirt",
            zone="A3",
            material="HgTe",
            is_coherent_quantum=False,
            optical_gap_eV=0.325,
            confinement_energy_eV=0.28,
            dot_diameter_nm=8.4,
            lz=20,
            j_bulk_ref_A_cm2=1.45e-3,
            t_ref_K=200.0,
            v_ref_V=0.10,
            intrinsic_activation_eV=0.155,
            intrinsic_fano_factor=1.0,
            intrinsic_optical_eqe=0.48,
            auger_suppression_factor=1.0,
        )
        return l1, l2

    if z == "A4":
        l1 = PhysicalHypothesisSpec(
            hypothesis_id="L1_ZoneA4_CsPbBr3_CollectiveSuperabsorption",
            zone="A4",
            material="CsPbBr3",
            is_coherent_quantum=True,
            optical_gap_eV=2.38,
            confinement_energy_eV=0.22,
            dot_diameter_nm=9.5,
            lz=12,
            j_bulk_ref_A_cm2=1.0e-10,
            t_ref_K=77.0,
            v_ref_V=0.10,
            intrinsic_activation_eV=1.05,
            intrinsic_fano_factor=0.50,
            intrinsic_optical_eqe=0.65,
            collective_pi_coop=14.0,
            radiative_lifetime_ns=1.1,
            auger_rate_ref_ns_inv=0.05,
        )
        l2 = PhysicalHypothesisSpec(
            hypothesis_id="L2_ZoneA4_ClassicalBeerLambert_SaturableTraps",
            zone="A4",
            material="CsPbBr3",
            is_coherent_quantum=False,
            optical_gap_eV=2.38,
            confinement_energy_eV=0.22,
            dot_diameter_nm=9.5,
            lz=12,
            j_bulk_ref_A_cm2=1.0e-10,
            t_ref_K=77.0,
            v_ref_V=0.10,
            intrinsic_activation_eV=1.05,
            intrinsic_fano_factor=1.0,
            intrinsic_optical_eqe=0.62,
            collective_pi_coop=0.0,
            radiative_lifetime_ns=1.1,
            auger_rate_ref_ns_inv=0.05,
        )
        return l1, l2

    if z == "Q7":
        l1 = PhysicalHypothesisSpec(
            hypothesis_id="L1_StaticQuantumBridge_PassivatedShell",
            zone="Q7",
            material="HgTe",
            is_coherent_quantum=True,
            optical_gap_eV=0.325,
            confinement_energy_eV=0.28,
            dot_diameter_nm=6.4,
            lz=20,
            j_bulk_ref_A_cm2=2.2e-5,
            t_ref_K=77.0,
            v_ref_V=0.10,
            intrinsic_activation_eV=0.032,
            intrinsic_fano_factor=0.25,
            intrinsic_optical_eqe=0.45,
            q7_ligand_activity=0.02,
        )
        l2 = PhysicalHypothesisSpec(
            hypothesis_id="L2_DynamicQ7_LabileLigandResidenceTelegraph",
            zone="Q7",
            material="HgTe",
            is_coherent_quantum=False,
            optical_gap_eV=0.325,
            confinement_energy_eV=0.28,
            dot_diameter_nm=6.4,
            lz=20,
            j_bulk_ref_A_cm2=2.2e-5,
            t_ref_K=77.0,
            v_ref_V=0.10,
            intrinsic_activation_eV=0.145,
            intrinsic_fano_factor=1.0,
            intrinsic_optical_eqe=0.45,
            q7_ligand_activity=35.0,
        )
        return l1, l2

    raise ValueError(f"Unknown canonical zone {zone!r}; expected one of A1, A2, A3, A4, Q7")
