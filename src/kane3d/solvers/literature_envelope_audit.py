"""Zero-Fit Literature Envelope Audit Engine & Pecunia-2025 / BLIP Validator (v1.0.0).

Evaluates published CQD superlattice transport, coupled-film transport, and infrared
photodetector claims across HgTe, PbSe, and PbS WITHOUT curve-fitting to headline numbers.

Core physical principles:
1. Exact Planck blackbody background-limited specific detectivity ``D*_BLIP`` in Jones
   (cm Hz^{1/2} / W) for photovoltaic (generation shot noise) and photoconductive
   (generation-recombination noise) modes as a function of cutoff wavelength ``lambda_c``,
   background temperature ``T_bg_K``, full-cone field-of-view ``fov_deg``, and quantum
   efficiency ``quantum_efficiency``.
2. Pecunia-2025 photodetector characterization completeness & anti-splicing checks
   (flagging super-BLIP claims, thin-film absorptance BLIP violations under unstated FOV,
   gain-inflated ``EQE > 100%``, shot-noise-only inferred ``D*``, and missing ``T``,
   bias ``V``, ``FOV``, modulation frequency ``f``, or noise bandwidth).
3. Three explicit, zero-curve-fit material-quality scenarios run through the frozen
   Wave 1 ``solve_cqd_superlattice_transport`` engine using Common Random Numbers (CRN):
   - ``pessimistic_disorder``: realistic unstated ensemble disorder (``sigma_D >= 8%``,
     elevated broken-neck fraction, ``N_t = 1e17 cm^-3``)
   - ``nominal_reported``: exact reported ``(D, sigma_D, d_neck / L_lig, topology, T)``
     with standard defaults for omitted knobs (``sigma_D = 5%``, ``N_t = 1e16 cm^-3``)
   - ``clean_single_grain_ceiling``: idealized single-grain quality (``sigma_D = 1.5%``,
     ``p_broken = 0``, ``N_t = 1e14 cm^-3``, well-screened matrix)
4. Clean JSON device-simulation handoff batch generation (``cqd-ir-sim`` Tier-2 schema)
   with zero sibling-project imports.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np

from kane3d import __version__ as KANE3D_VERSION
from kane3d.solvers.cqd_superlattice_transport import (
    C_LIGHT_M_S,
    E_CHARGE_C,
    H_PLANCK_SI,
    HC_EV_UM,
    KB_EV_K,
    KB_SI,
    SUPPORTED_CQD_MATERIALS,
    SuperlatticeQualitySpec,
    SuperlatticeTransportReport,
    _compute_pitch_and_packing_detailed,
    _single_dot_energies_detailed,
    get_cqd_material_baseline,
    solve_cqd_superlattice_transport,
)

# Exact CODATA 2018 SI constants (zero hbar/eV roundoff drift)
C_LIGHT_M_PER_S = 299792458.0
H_PLANCK_J_S = H_PLANCK_SI
KB_J_K = KB_SI
BLIP_MAX_FLOAT64_XC = 700.0

VALID_PAPER_CATEGORIES: Tuple[str, ...] = (
    "superlattice_transport",
    "coupled_film_transport",
    "ir_photodetector",
    "theory_or_review",
)
VALID_PAPER_MATERIALS: Tuple[str, ...] = (
    "HgTe",
    "PbSe",
    "PbS",
    "multi",
    "other",
)
AUDIT_CLASSIFICATIONS: Tuple[str, ...] = (
    "CONSISTENT_WITH_REPORTED_QUALITY",
    "BELOW_PESSIMISTIC_ENVELOPE",
    "REQUIRES_UNSTATED_HIGH_QUALITY",
    "EXCEEDS_CLEAN_CEILING",
    "UNTESTABLE_INSUFFICIENT_SPEC",
    "OUTSIDE_MODEL_DOMAIN",
    "THEORY_OR_REVIEW_REFERENCE",
)
DETECTOR_AUDIT_CLASSIFICATIONS: Tuple[str, ...] = (
    "NOT_A_DETECTOR_CLAIM",
    "MEASURED_NOISE_WITH_METADATA_GAPS",
    "GAIN_AMPLIFIED_EQE_AND_METADATA_CAVEAT",
    "MODELED_OR_SHOT_NOISE_DSTAR_SHORTCUT",
    "NON_SIMULTANEOUS_CONDITION_SPLICING_RISK",
    "DEMONSTRATED_PHYSICAL_BLIP_CONFLICT",
)
SCENARIO_ORDER: Tuple[str, ...] = (
    "pessimistic_disorder",
    "nominal_reported",
    "clean_single_grain_ceiling",
)
ENSEMBLE_UNCERTAINTY_SEEDS: Tuple[int, ...] = (0, 1, 3, 42, 123)

REQUIRED_QUALITY_KEYS: Tuple[str, ...] = (
    "core_diameter_nm",
    "size_polydispersity_frac",
    "lattice_topology",
    "neck_diameter_nm",
    "ligand_or_passivation",
    "ligand_length_nm",
    "broken_neck_or_defect_notes",
    "doping_or_carrier_density",
    "temperature_K",
    "bias_V",
    "fov_deg",
    "modulation_freq_hz",
)
REQUIRED_METRIC_KEYS: Tuple[str, ...] = (
    "mobility_cm2_Vs",
    "conductivity_S_cm",
    "optical_gap_eV",
    "cutoff_um",
    "urbach_meV",
    "alpha_cm1",
    "j_dark_A_cm2",
    "eqe_pct",
    "r0a_ohm_cm2",
    "d_star_jones",
)


def _require_pos_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return fval


def _ln_bose_einstein_x2_tail_integral(x_c: float) -> float:
    """Return ln(integral_{x_c}^{inf} x^2 / (exp(x) - 1) dx) across all x_c > 0."""
    if x_c <= 0.0 or not math.isfinite(x_c):
        raise ValueError(f"Dimensionless cutoff x_c must be finite and > 0, got {x_c!r}")
    if x_c >= BLIP_MAX_FLOAT64_XC:
        # Exact m=1 asymptotic log-tail: exp(-x_c) * (x_c^2 + 2*x_c + 2) * (1 + O(exp(-x_c)))
        return -x_c + math.log(x_c * x_c + 2.0 * x_c + 2.0)
    val = _bose_einstein_x2_tail_integral(x_c)
    if val > 0.0:
        return math.log(val)
    return -x_c + math.log(x_c * x_c + 2.0 * x_c + 2.0)


def _bose_einstein_x2_tail_integral(x_c: float) -> float:
    """Evaluate integral_{x_c}^{inf} x^2 / (exp(x) - 1) dx to double precision.

    Uses exact polylogarithmic expansion for x_c >= 0.05 and Gauss-Legendre +
    2*zeta(3) complement for ultra-small x_c in (0, 0.05).
    """
    if x_c <= 0.0 or not math.isfinite(x_c):
        raise ValueError(f"Dimensionless cutoff x_c must be finite and > 0, got {x_c!r}")
    if x_c >= BLIP_MAX_FLOAT64_XC:
        return 0.0
    if x_c >= 0.05:
        total = 0.0
        max_terms = max(64, int(math.ceil(45.0 / x_c)) + 16)
        for m in range(1, max_terms + 1):
            mx = m * x_c
            if mx > 705.0:
                break
            inv_m = 1.0 / float(m)
            term = math.exp(-mx) * (
                (x_c * x_c) * inv_m + 2.0 * x_c * (inv_m * inv_m) + 2.0 * (inv_m ** 3)
            )
            total += term
            if term <= 1.0e-16 * max(total, 1.0e-300):
                break
        return float(total)

    # 2 * zeta(3) - integral_0^{x_c} x^2 / expm1(x) dx
    two_zeta3 = 2.4041138063191885
    nodes, weights = np.polynomial.legendre.leggauss(32)
    half = 0.5 * x_c
    pts = half * (nodes + 1.0)
    vals = (pts * pts) / np.expm1(pts)
    sub = float(half * np.sum(weights * vals))
    return max(0.0, two_zeta3 - sub)


def compute_blackbody_photon_flux_detailed(
    cutoff_um: float,
    T_bg_K: float = 300.0,
    fov_deg: float = 180.0,
) -> Dict[str, Any]:
    """Compute exact CODATA-2018 SI Planck photon irradiance with log-domain thermal-floor status."""
    lam_um = _require_pos_finite("cutoff_um", cutoff_um)
    t_bg = _require_pos_finite("T_bg_K", T_bg_K)
    if isinstance(fov_deg, bool) or not isinstance(fov_deg, (int, float, np.number)):
        raise ValueError(f"fov_deg must be a finite number in (0, 180], got {fov_deg!r}")
    fov = float(fov_deg)
    if not math.isfinite(fov) or fov <= 0.0 or fov > 180.0:
        raise ValueError(f"fov_deg must be in (0, 180], got {fov_deg!r}")

    lam_m = lam_um * 1.0e-6
    x_c = (H_PLANCK_SI * C_LIGHT_M_PER_S) / (lam_m * KB_SI * t_bg)
    sin_half_sq = math.sin(math.radians(0.5 * fov)) ** 2
    ln_prefactor_cm2_s = (
        math.log(1.0e-4 * 2.0 * math.pi)
        + 3.0 * math.log(KB_SI * t_bg)
        - 3.0 * math.log(H_PLANCK_SI)
        - 2.0 * math.log(C_LIGHT_M_PER_S)
        + math.log(sin_half_sq)
    )
    ln_tail = _ln_bose_einstein_x2_tail_integral(x_c)
    ln_phi_cm2_s = ln_prefactor_cm2_s + ln_tail
    log10_phi = float(ln_phi_cm2_s / math.log(10.0))

    if x_c >= BLIP_MAX_FLOAT64_XC:
        return {
            "photon_flux_cm2_s": None,
            "log10_photon_flux_cm2_s": log10_phi,
            "x_c": float(x_c),
            "status": "beyond_float64_thermal_floor",
        }

    tail_int = _bose_einstein_x2_tail_integral(x_c)
    prefactor_m2_s = (
        2.0
        * math.pi
        * ((KB_SI * t_bg) ** 3)
        / ((H_PLANCK_SI ** 3) * (C_LIGHT_M_PER_S ** 2))
    )
    phi_cm2_s = float(1.0e-4 * prefactor_m2_s * sin_half_sq * tail_int)
    if phi_cm2_s <= 0.0 or not math.isfinite(phi_cm2_s):
        return {
            "photon_flux_cm2_s": None,
            "log10_photon_flux_cm2_s": log10_phi,
            "x_c": float(x_c),
            "status": "beyond_float64_thermal_floor",
        }
    return {
        "photon_flux_cm2_s": phi_cm2_s,
        "log10_photon_flux_cm2_s": log10_phi,
        "x_c": float(x_c),
        "status": "ok",
    }


def compute_blackbody_photon_flux_cm2_s(
    cutoff_um: float,
    T_bg_K: float = 300.0,
    fov_deg: float = 180.0,
) -> float:
    """Compute incident Planck blackbody photon irradiance [photons / (cm^2 s)] for lambda <= cutoff_um."""
    det = compute_blackbody_photon_flux_detailed(cutoff_um, T_bg_K=T_bg_K, fov_deg=fov_deg)
    return 0.0 if det["photon_flux_cm2_s"] is None else float(det["photon_flux_cm2_s"])


def compute_blip_detectivity_detailed(
    cutoff_um: float,
    T_bg_K: float = 300.0,
    fov_deg: float = 180.0,
    quantum_efficiency: float = 1.0,
    mode: str = "photovoltaic",
    *,
    signal_wavelength_um: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute exact SI step-cutoff BLIP detectivity with separate signal wavelength & finite JSON status."""
    lam_cut_um = _require_pos_finite("cutoff_um", cutoff_um)
    if signal_wavelength_um is None:
        lam_sig_um = lam_cut_um
    else:
        lam_sig_um = _require_pos_finite("signal_wavelength_um", signal_wavelength_um)
        if lam_sig_um > lam_cut_um * (1.0 + 1.0e-12):
            raise ValueError(
                f"signal_wavelength_um ({lam_sig_um}) cannot exceed step-response cutoff_um ({lam_cut_um})"
            )
        lam_sig_um = min(lam_sig_um, lam_cut_um)

    if isinstance(quantum_efficiency, bool) or not isinstance(
        quantum_efficiency, (int, float, np.number)
    ):
        raise ValueError("quantum_efficiency must be a finite float in (0, 1]")
    eta = float(quantum_efficiency)
    if not math.isfinite(eta) or eta <= 0.0 or eta > 1.0:
        raise ValueError(
            f"Primary quantum_efficiency for BLIP must lie in (0, 1], got {quantum_efficiency!r}"
        )
    if not isinstance(mode, str):
        raise ValueError("mode must be 'photovoltaic' or 'photoconductive'")
    norm_mode = mode.strip().lower()
    if norm_mode not in ("photovoltaic", "photoconductive"):
        raise ValueError(
            f"Unsupported detector mode {mode!r}; expected 'photovoltaic' or 'photoconductive'."
        )

    flux_det = compute_blackbody_photon_flux_detailed(lam_cut_um, T_bg_K=T_bg_K, fov_deg=fov_deg)
    noise_factor = 2.0 if norm_mode == "photovoltaic" else 4.0
    lam_sig_m = lam_sig_um * 1.0e-6
    ln_d_star = (
        math.log(lam_sig_m / (H_PLANCK_SI * C_LIGHT_M_PER_S))
        + 0.5 * math.log(eta / noise_factor)
        - 0.5 * (flux_det["log10_photon_flux_cm2_s"] * math.log(10.0))
    )
    log10_d_star = float(ln_d_star / math.log(10.0))

    phi_val = flux_det["photon_flux_cm2_s"]
    if flux_det["status"] != "ok" or phi_val is None or phi_val <= 0.0:
        return {
            "d_star_blip_jones": None,
            "log10_d_star_blip_jones": log10_d_star,
            "photon_flux_cm2_s": None,
            "log10_photon_flux_cm2_s": flux_det["log10_photon_flux_cm2_s"],
            "x_c": flux_det["x_c"],
            "cutoff_um": lam_cut_um,
            "signal_wavelength_um": lam_sig_um,
            "T_bg_K": float(T_bg_K),
            "fov_deg": float(fov_deg),
            "quantum_efficiency": eta,
            "mode": norm_mode,
            "status": "beyond_float64_thermal_floor",
        }

    d_star_jones = (lam_sig_m / (H_PLANCK_SI * C_LIGHT_M_PER_S)) * math.sqrt(
        eta / (noise_factor * phi_val)
    )
    if not math.isfinite(d_star_jones):
        return {
            "d_star_blip_jones": None,
            "log10_d_star_blip_jones": log10_d_star,
            "photon_flux_cm2_s": None,
            "log10_photon_flux_cm2_s": flux_det["log10_photon_flux_cm2_s"],
            "x_c": flux_det["x_c"],
            "cutoff_um": lam_cut_um,
            "signal_wavelength_um": lam_sig_um,
            "T_bg_K": float(T_bg_K),
            "fov_deg": float(fov_deg),
            "quantum_efficiency": eta,
            "mode": norm_mode,
            "status": "beyond_float64_thermal_floor",
        }

    return {
        "d_star_blip_jones": float(d_star_jones),
        "log10_d_star_blip_jones": log10_d_star,
        "photon_flux_cm2_s": phi_val,
        "log10_photon_flux_cm2_s": flux_det["log10_photon_flux_cm2_s"],
        "x_c": flux_det["x_c"],
        "cutoff_um": lam_cut_um,
        "signal_wavelength_um": lam_sig_um,
        "T_bg_K": float(T_bg_K),
        "fov_deg": float(fov_deg),
        "quantum_efficiency": eta,
        "mode": norm_mode,
        "status": "ok",
    }


def compute_blip_detectivity_jones(
    cutoff_um: float,
    T_bg_K: float = 300.0,
    fov_deg: float = 180.0,
    quantum_efficiency: float = 1.0,
    mode: str = "photovoltaic",
    *,
    signal_wavelength_um: Optional[float] = None,
) -> Optional[float]:
    """Compute exact background-limited specific detectivity D*_BLIP in Jones (cm Hz^{1/2} / W).

    Returns finite ``float`` across the double-precision Planck domain ``x_c < 700`` and
    strictly JSON-safe ``None`` (never ``inf``) when ``x_c >= 700``; see
    ``compute_blip_detectivity_detailed`` for log-domain values and status metadata.
    """
    det = compute_blip_detectivity_detailed(
        cutoff_um,
        T_bg_K=T_bg_K,
        fov_deg=fov_deg,
        quantum_efficiency=quantum_efficiency,
        mode=mode,
        signal_wavelength_um=signal_wavelength_um,
    )
    return det["d_star_blip_jones"]


@dataclass(frozen=True)
class LiteraturePaperRecord:
    """Grounded literature record extracted from an approved primary paper text."""

    paper_id: str
    year: int
    journal: str
    title: str
    authors_short: str
    doi: Optional[str]
    category: str
    material: str
    reported_quality: Dict[str, Any]
    omitted_quality_knobs: Tuple[str, ...]
    reported_metrics: Dict[str, Any]
    evidence_quotes: Tuple[Dict[str, Any], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.paper_id, str) or not self.paper_id.strip():
            raise ValueError("paper_id must be a non-empty string")
        if isinstance(self.year, bool) or not isinstance(self.year, int) or not (1950 <= self.year <= 2100):
            raise ValueError(f"year must be an integer in [1950, 2100], got {self.year!r}")
        for attr in ("journal", "title", "authors_short"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{attr} must be a non-empty string")
        if self.doi is not None and (not isinstance(self.doi, str) or not self.doi.strip()):
            raise ValueError("doi must be None or a non-empty string")
        if self.category not in VALID_PAPER_CATEGORIES:
            raise ValueError(
                f"Invalid category {self.category!r}; expected one of {VALID_PAPER_CATEGORIES}"
            )
        if self.material not in VALID_PAPER_MATERIALS:
            raise ValueError(
                f"Invalid material {self.material!r}; expected one of {VALID_PAPER_MATERIALS}"
            )
        if not isinstance(self.reported_quality, dict):
            raise ValueError("reported_quality must be a dict")
        missing_q = [k for k in REQUIRED_QUALITY_KEYS if k not in self.reported_quality]
        if missing_q:
            raise ValueError(f"{self.paper_id}: reported_quality missing required keys {missing_q}")

        if not isinstance(self.reported_metrics, dict):
            raise ValueError("reported_metrics must be a dict")
        missing_m = [k for k in REQUIRED_METRIC_KEYS if k not in self.reported_metrics]
        if missing_m:
            raise ValueError(f"{self.paper_id}: reported_metrics missing required keys {missing_m}")

        # Ensure all numeric entries are finite
        for sec_name, sec in (("reported_quality", self.reported_quality), ("reported_metrics", self.reported_metrics)):
            for k, v in sec.items():
                if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
                    if not math.isfinite(float(v)):
                        raise ValueError(f"{self.paper_id}: non-finite number in {sec_name}.{k}: {v!r}")

        object.__setattr__(self, "omitted_quality_knobs", tuple(str(x) for x in self.omitted_quality_knobs))
        quotes_tup = tuple(dict(q) for q in self.evidence_quotes)
        if len(quotes_tup) == 0:
            raise ValueError(f"{self.paper_id}: evidence_quotes must contain at least one grounded quote")
        for q in quotes_tup:
            if not isinstance(q.get("field"), str) or not isinstance(q.get("quote"), str) or not q["quote"].strip():
                raise ValueError(f"{self.paper_id}: invalid evidence quote entry {q!r}")
            if isinstance(q.get("page"), bool) or not isinstance(q.get("page"), int) or q["page"] < 1:
                raise ValueError(f"{self.paper_id}: evidence quote page must be int >= 1, got {q.get('page')!r}")
        object.__setattr__(self, "evidence_quotes", quotes_tup)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "year": self.year,
            "journal": self.journal,
            "title": self.title,
            "authors_short": self.authors_short,
            "doi": self.doi,
            "category": self.category,
            "material": self.material,
            "reported_quality": dict(self.reported_quality),
            "omitted_quality_knobs": list(self.omitted_quality_knobs),
            "reported_metrics": dict(self.reported_metrics),
            "evidence_quotes": [dict(q) for q in self.evidence_quotes],
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "LiteraturePaperRecord":
        if not isinstance(raw, dict):
            raise ValueError("LiteraturePaperRecord.from_dict expects a dict")
        return cls(
            paper_id=raw["paper_id"],
            year=int(raw["year"]),
            journal=raw["journal"],
            title=raw["title"],
            authors_short=raw["authors_short"],
            doi=raw.get("doi"),
            category=raw["category"],
            material=raw["material"],
            reported_quality=dict(raw["reported_quality"]),
            omitted_quality_knobs=tuple(raw.get("omitted_quality_knobs", ())),
            reported_metrics=dict(raw["reported_metrics"]),
            evidence_quotes=tuple(raw.get("evidence_quotes", ())),
        )


def load_literature_records(path: str | Path) -> List[LiteraturePaperRecord]:
    """Load and schema-validate a JSON collection of LiteraturePaperRecord items."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    raw_list = data["papers"] if isinstance(data, dict) and "papers" in data else data
    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError(f"Expected non-empty 'papers' list in {p}")
    return [LiteraturePaperRecord.from_dict(item) for item in raw_list]


def infer_core_diameter_from_optical_gap_nm(
    material: str,
    target_gap_eV: float,
    temperature_K: float = 300.0,
    *,
    observable: str = "optical_gap",
) -> float:
    """Invert single-dot quantum confinement E_gap(D, T) via bisection without silent clipping.

    Raises ``ValueError`` cleanly when ``target_gap_eV`` lies outside the reachable single-dot
    confinement domain ``[1.6, 40.0]`` nm for the specified material and temperature.
    """
    mat = get_cqd_material_baseline(material)
    eg_tgt = _require_pos_finite("target_gap_eV", target_gap_eV)
    t_k = _require_pos_finite("temperature_K", temperature_K)
    if observable == "optical_gap":
        gap_key = "raw_opt_gap_eV"
    elif observable == "quasiparticle_gap":
        gap_key = "raw_qp_gap_eV"
    else:
        raise ValueError(
            f"Unsupported observable {observable!r}; expected 'optical_gap' or 'quasiparticle_gap'."
        )

    lo, hi = 1.6, 40.0
    eg_at_lo = float(_single_dot_energies_detailed(mat, lo, t_k)[gap_key])
    eg_at_hi = max(0.020, float(_single_dot_energies_detailed(mat, hi, t_k)[gap_key]))
    if eg_tgt > eg_at_lo or eg_tgt < eg_at_hi:
        raise ValueError(
            f"Unreachable {observable} target {eg_tgt:.4f} eV for {mat.name} at {t_k:.1f} K: "
            f"supported [1.6, 40.0] nm single-dot range spans [{eg_at_hi:.4f}, {eg_at_lo:.4f}] eV."
        )

    for _ in range(64):
        mid = 0.5 * (lo + hi)
        eg_mid = float(_single_dot_energies_detailed(mat, mid, t_k)[gap_key])
        if eg_mid > eg_tgt:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


_WAVELENGTH_UNIT_TO_UM: Dict[str, float] = {
    "nm": 1.0e-3,
    "nanometer": 1.0e-3,
    "nanometers": 1.0e-3,
    "nanometre": 1.0e-3,
    "nanometres": 1.0e-3,
    "um": 1.0,
    "μm": 1.0,
    "µm": 1.0,
    "micron": 1.0,
    "microns": 1.0,
    "micrometer": 1.0,
    "micrometers": 1.0,
    "micrometre": 1.0,
    "micrometres": 1.0,
    "mm": 1.0e3,
    "millimeter": 1.0e3,
    "millimeters": 1.0e3,
}

_WL_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*[-\s]?"
    r"(nm|nanomet(?:er|re)s?|um|μm|µm|microns?|micromet(?:er|re)s?|mm|millimeters?)\b",
    re.IGNORECASE,
)


def _convert_wavelength_match_to_ir_um(num_str: str, unit_str: str) -> Optional[float]:
    """Convert a parsed wavelength token strictly by physical SI unit; reject out-of-band mm."""
    scale = _WAVELENGTH_UNIT_TO_UM.get(unit_str.strip().lower())
    if scale is None:
        return None
    val = float(num_str.replace(",", "")) * scale
    if 0.35 <= val <= 35.0:
        return round(val, 4)
    return None


def _extract_signal_and_cutoff_wavelengths_um(
    record: LiteraturePaperRecord,
) -> Dict[str, Any]:
    """Extract separate signal/peak wavelength and cutoff wavelength without conflating units."""
    rm = record.reported_metrics
    notes = rm.get("measurement_notes") or ""

    lam_cut: Optional[float] = (
        round(float(rm["cutoff_um"]), 4) if rm.get("cutoff_um") is not None else None
    )
    lam_sig: Optional[float] = (
        round(float(rm["signal_wavelength_um"]), 4)
        if rm.get("signal_wavelength_um") is not None
        else None
    )
    cut_source: Optional[str] = "reported_cutoff_um" if lam_cut is not None else None
    sig_source: Optional[str] = "reported_signal_wavelength_um" if lam_sig is not None else None

    # Check notes for explicit cutoff phrases when cutoff_um is omitted
    if lam_cut is None:
        for pat in (
            r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*[-\s]?"
            r"(nm|nanomet(?:er|re)s?|um|μm|µm|microns?|micromet(?:er|re)s?)\s+cut[- ]?off",
            r"cut[- ]?off(?:\s+wavelength)?\s+(?:of\s+|is\s+|around\s+|at\s+)"
            r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*[-\s]?"
            r"(nm|nanomet(?:er|re)s?|um|μm|µm|microns?|micromet(?:er|re)s?)\b",
        ):
            m_c = re.search(pat, notes, flags=re.IGNORECASE)
            if m_c:
                cand = _convert_wavelength_match_to_ir_um(m_c.group(1), m_c.group(2))
                if cand is not None:
                    lam_cut = cand
                    cut_source = "notes_explicit_cutoff"
                    break

    if lam_cut is None and rm.get("optical_gap_eV") is not None and float(rm["optical_gap_eV"]) > 0.0:
        cand_eg = HC_EV_UM / float(rm["optical_gap_eV"])
        if 0.35 <= cand_eg <= 35.0:
            lam_cut = round(cand_eg, 4)
            cut_source = "converted_from_reported_optical_gap_eV"

    # Check notes for explicit signal / laser / excitation / exciton-peak wavelength
    if lam_sig is None:
        sig_patterns = (
            r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*[-\s]?"
            r"(nm|nanomet(?:er|re)s?|um|μm|µm|microns?|micromet(?:er|re)s?)\s+"
            r"(?:laser(?:\s+diode)?|illumination|excitation|monochromat\w*)",
            r"(?:headline\s+[^;]{0,75}?|selected\s+(?:peak\s+)?d\*[^;]{0,75}?|"
            r"peak\s+d\*[^;]{0,75}?|d\*\s*(?:=|is|of)\s*[^;]{0,75}?)"
            r"(?:at|for)\s+(?:the\s+excitonic\s+peak\s*\(\s*)?"
            r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*[-\s]?"
            r"(nm|nanomet(?:er|re)s?|um|μm|µm|microns?|micromet(?:er|re)s?)\b",
            r"exciton(?:ic)?\s+peaks?\s+(?:at\s+|\(\s*)"
            r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*[-\s]?"
            r"(nm|nanomet(?:er|re)s?|um|μm|µm|microns?|micromet(?:er|re)s?)\b",
        )
        for pat in sig_patterns:
            m_s = re.search(pat, notes, flags=re.IGNORECASE)
            if m_s:
                cand = _convert_wavelength_match_to_ir_um(m_s.group(1), m_s.group(2))
                if cand is not None:
                    lam_sig = cand
                    sig_source = "notes_signal_or_peak_wavelength"
                    break

    return {
        "lambda_signal_um": lam_sig,
        "lambda_cutoff_um": lam_cut,
        "signal_source": sig_source,
        "cutoff_source": cut_source,
    }


def _extract_secondary_wavelength_hint_um(record: LiteraturePaperRecord) -> Optional[float]:
    """Return cutoff_um if available, else signal/exciton-peak wavelength [um] (never mm)."""
    info = _extract_signal_and_cutoff_wavelengths_um(record)
    if info["lambda_cutoff_um"] is not None:
        return float(info["lambda_cutoff_um"])
    if info["lambda_signal_um"] is not None:
        return float(info["lambda_signal_um"])
    return None


def _canonicalize_unicode_decimal_digits(text: str) -> str:
    """Canonicalize every Unicode decimal digit (category Nd) to ASCII '0'..'9'.

    Ensures regex matching, zero detection, exponent bounds, and exact Fraction/float
    parsing operate on one canonical numeric alphabet across all scripts.
    """
    out: List[str] = []
    for ch in text:
        if "0" <= ch <= "9":
            out.append(ch)
        elif unicodedata.category(ch) == "Nd":
            out.append(str(unicodedata.decimal(ch)))
        else:
            out.append(ch)
    return "".join(out)


_SI_FRAC_SCALE: Dict[str, Fraction] = {
    "": Fraction(1, 1),
    "G": Fraction(10**9, 1),
    "M": Fraction(10**6, 1),
    "mega": Fraction(10**6, 1),
    "k": Fraction(10**3, 1),
    "K": Fraction(10**3, 1),
    "kilo": Fraction(10**3, 1),
    "m": Fraction(1, 10**3),
    "milli": Fraction(1, 10**3),
    "u": Fraction(1, 10**6),
    "µ": Fraction(1, 10**6),
    "μ": Fraction(1, 10**6),
    "micro": Fraction(1, 10**6),
    "n": Fraction(1, 10**9),
    "nano": Fraction(1, 10**9),
    "p": Fraction(1, 10**12),
    "pico": Fraction(1, 10**12),
}

_STRICT_ASCII_SCI_FULL_RE = re.compile(
    r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$"
)


def _parse_exact_frac(raw_num: str, prefix: str = "") -> Optional[Fraction]:
    """Exact infinite-precision rational parser on one canonical numeric alphabet."""
    cleaned = _canonicalize_unicode_decimal_digits(re.sub(r"\s+", "", raw_num))
    if not _STRICT_ASCII_SCI_FULL_RE.match(cleaned):
        return None
    parts = re.split(r"[eE]", cleaned, maxsplit=1)
    mantissa = parts[0]
    exp_val = 0
    if len(parts) == 2:
        try:
            exp_val = int(parts[1])
        except ValueError:
            return None
    has_nonzero_digit = any(ch in "123456789" for ch in mantissa)
    if not has_nonzero_digit:
        return Fraction(0, 1)
    if abs(exp_val) > 1000:
        return None
    scale = _SI_FRAC_SCALE.get(prefix)
    if scale is None:
        return None
    try:
        return Fraction(cleaned) * scale
    except (ValueError, ZeroDivisionError):
        return None


_VOLTAGE_TOKEN_RE = re.compile(
    r"(?<!\^)(?<![A-Za-z0-9./])([+-]?\s*(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
    r"(?:\s*-\s*|\s*)(mega|kilo|milli|micro|nano|pico|M|k|m|u|µ|μ|n|p)?(volts?|v)\b"
    r"(?!\s*(?:\^|[-⁻]?[0-9]|/s))",
    re.IGNORECASE,
)
_NON_POINT_BIAS_PRE_RE = re.compile(
    r"(?:"
    r"[<>≤≥≠≪≫≲≳~≈±]|!=|\+/-"
    r"|\b(?:above|below|over|exceeding|exceeds?|greater\s+than|more\s+than|"
    r"higher\s+than|larger\s+than|less\s+than|lower\s+than|smaller\s+than|"
    r"fewer\s+than|beyond|past|up\s+to|down\s+to|at\s+least|at\s+most|strictly|"
    r"between|across|from|ranging(?:\s+from)?|within|outside|except(?:\s+at)?|"
    r"other\s+than|not\s+at|never\s+at|excluding)\b"
    r"|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\s*(?:(?:mega|kilo|milli|micro|nano|pico|M|k|m|u|µ|μ|n|p)?\s*(?:volts?|v)\s*)?(?:to|through|thru|-)"
    r")\s*$",
    re.IGNORECASE,
)
_NON_POINT_BIAS_POST_RE = re.compile(
    r"^\s*(?:to|through|thru)\s*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\s*"
    r"(?:mega|kilo|milli|micro|nano|pico|M|k|m|u|µ|μ|n|p)?\s*(?:volts?|v)\b",
    re.IGNORECASE,
)
_DSTAR_VAL_RE = re.compile(
    r"(?<![A-Za-z0-9.])([0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]+))?"
    r"(?:\s*(?:×|x|\*)\s*10\s*(?:\^)?\s*([+-]?[0-9]+))?"
    r"\s*(?:jones|cm\s*[·⋅*]?\s*hz\s*(?:\^?\s*(?:1/2|0\.5)|½)\s*/\s*w|cm\s*[·⋅*]?\s*hz\s*(?:\^?\s*(?:1/2|0\.5)|½)\s*w\s*(?:\^?\s*-1|⁻¹))\b",
    re.IGNORECASE,
)
_NON_POINT_DSTAR_PRE_RE = re.compile(
    r"(?:[<>≤≥≠≪≫≲≳]|!=|\b(?:above|below|over|exceeding|exceeds?|greater\s+than|more\s+than|"
    r"higher\s+than|larger\s+than|less\s+than|lower\s+than|smaller\s+than|beyond|past|"
    r"up\s+to|down\s+to|at\s+least|at\s+most|strictly|between)\b)\s*$",
    re.IGNORECASE,
)


_EQE_ERRBAR_RE = re.compile(
    r"\b[0-9]+(?:\.[0-9]*)?\s*(?:\+/-|±)\s*[0-9]+(?:\.[0-9]*)?\s*%"
)
_BOUND_OR_RANGE_ANYWHERE_RE = re.compile(
    r"[<>≤≥≠≪≫≲≳~≈±]|!=|\+/-"
    r"|\b(?:above|below|over|exceeding|exceeds?|greater\s+than|more\s+than|"
    r"higher\s+than|larger\s+than|less\s+than|lower\s+than|smaller\s+than|"
    r"fewer\s+than|beyond|past|up\s+to|down\s+to|at\s+least|at\s+most|strictly|"
    r"between|across|ranging(?:\s+from)?|within|outside|except(?:\s+at)?|"
    r"other\s+than|not\s+at|never\s+at|excluding)\b"
    r"|\bfrom\s+[^\s;,]+(?:\s+[^\s;,]+){0,3}\s+to\b",
    re.IGNORECASE,
)
_EQE_VAL_RE = re.compile(
    r"(?<![A-Za-z0-9.])([0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]+))?"
    r"(?:\s*(?:\+/-|±)\s*(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+))?\s*%",
    re.IGNORECASE,
)


def _has_fpa_bound_or_range(text: str) -> bool:
    """Return True if an FPA observation clause contains ANY strict bound, inequality, or range qualifier."""
    stripped = _EQE_ERRBAR_RE.sub(" ", text)
    return bool(_BOUND_OR_RANGE_ANYWHERE_RE.search(stripped))


def _parse_dstar_match_exact_jones(m: re.Match[str]) -> Optional[Fraction]:
    mant = m.group(1)
    exp1 = int(m.group(2)) if m.group(2) else 0
    exp2 = int(m.group(3)) if m.group(3) else 0
    total_exp = exp1 + exp2
    if abs(total_exp) > 300:
        return None
    val = _parse_exact_frac(f"{mant}e{total_exp}")
    return val if (val is not None and val > 0) else None


def _parse_eqe_match_exact_pct(m: re.Match[str]) -> Optional[Fraction]:
    mant = m.group(1)
    exp1 = int(m.group(2)) if m.group(2) else 0
    if abs(exp1) > 100:
        return None
    val = _parse_exact_frac(f"{mant}e{exp1}" if exp1 else mant)
    return val if (val is not None and val >= 0) else None


def _parse_dstar_match_jones(m: re.Match[str]) -> Optional[float]:
    val_f = _parse_dstar_match_exact_jones(m)
    if val_f is None:
        return None
    try:
        val = float(val_f)
    except OverflowError:
        return None
    return float(val) if math.isfinite(val) and val > 0.0 else None


def _normalize_minus(text: str) -> str:
    return (
        _canonicalize_unicode_decimal_digits(text)
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("\u2010", "-")
        .replace("\u2011", "-")
        .replace("\u2012", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2015", "-")
    )


def _extract_point_voltages_exact_V(text: str) -> Tuple[List[Fraction], bool]:
    """Extract exact signed rational point-measurement voltages [V] without greedy tolerance merging."""
    norm = _normalize_minus(text)
    vals: List[Fraction] = []
    seen: set[Fraction] = set()
    has_non_point = False
    for m in _VOLTAGE_TOKEN_RE.finditer(norm):
        pre = norm[: m.start()]
        post = norm[m.end() :]
        if (
            _NON_POINT_BIAS_PRE_RE.search(pre)
            or _NON_POINT_BIAS_POST_RE.search(post)
            or (m.group(1).lstrip().startswith("-") and re.search(r"[0-9]\s*$", pre))
        ):
            has_non_point = True
            continue
        pref = m.group(2) or ""
        v_exact = _parse_exact_frac(m.group(1), pref if pref in ("M", "m") else pref.lower())
        if v_exact is None:
            has_non_point = True
            continue
        if v_exact not in seen:
            seen.add(v_exact)
            vals.append(v_exact)
    for m_zb in re.finditer(r"\bzero[- ]bias\b", norm, flags=re.IGNORECASE):
        pre = norm[: m_zb.start()]
        if _NON_POINT_BIAS_PRE_RE.search(pre):
            has_non_point = True
            continue
        z = Fraction(0, 1)
        if z not in seen:
            seen.add(z)
            vals.append(z)
    return vals, has_non_point


def _extract_point_voltage_tokens_V(text: str) -> Tuple[List[float], bool]:
    """Extract point-measurement voltages in SI Volts and flag any strict-bound/range voltage."""
    exact_vs, has_non_point = _extract_point_voltages_exact_V(text)
    return [float(v) for v in exact_vs], has_non_point


def _extract_voltage_tokens_V(text: str) -> List[float]:
    """Extract voltage values normalized to SI Volts (1000 mV == 1 V, 500-mV == 0.5 V, 5e-1 V == 0.5 V, 'zero bias' == 0.0 V)."""
    norm = _normalize_minus(text)
    vals: List[float] = []
    for m in _VOLTAGE_TOKEN_RE.finditer(norm):
        raw_num = float(re.sub(r"\s+", "", m.group(1)))
        pref = m.group(2) or ""
        scale = _si_prefix_scale(pref if pref in ("M", "m") else pref.lower())
        v_val = raw_num * scale
        if math.isfinite(v_val) and all(abs(v_val - prev) > 1.0e-9 for prev in vals):
            vals.append(round(v_val, 9))
    if re.search(r"\bzero[- ]bias\b", norm, flags=re.IGNORECASE):
        if all(abs(0.0 - prev) > 1.0e-9 for prev in vals):
            vals.append(0.0)
    return vals


_DARK_OBS_RE = re.compile(r"\bdark[-\s]+current\b|\bj_?dark\b|\bj_d\b", re.IGNORECASE)
_DSTAR_OBS_RE = re.compile(
    r"d\*\s*[=≈~]?|\bdetectivity\b|\bnoise\s+(?:current|spectral\s+density|spectra|voltage)\b",
    re.IGNORECASE,
)
_EQE_OBS_RE = re.compile(r"\beqe\b|\bquantum\s+efficiency\b|\bresponsivity\b", re.IGNORECASE)
_SPECTRA_ONLY_RE = re.compile(r"\bspectra\b", re.IGNORECASE)
_SECONDARY_PBS_SUBSTUDY_RE = re.compile(r"\bpbs[-–]i\s+absorber\b|\bpbs[-–]ldp\b", re.IGNORECASE)


def _append_unique_voltages(dst: List[float], values: Sequence[float]) -> None:
    for v in values:
        fv = float(v)
        if all(abs(fv - p) > 1.0e-9 for p in dst):
            dst.append(fv)


def _extract_bias_roles_V(
    notes: str,
    *,
    is_fpa_primary_claim: bool = False,
) -> Dict[str, List[float]]:
    """Extract per-observable biases [V] separating dark current, EQE/responsivity, and D*/noise."""
    norm_notes = re.sub(
        r"\b(?:fig|figs|eq|eqs|ref|refs|supplementary|vs|al|approx|viz|cf|etc)\.\s*|\b(?:i\.e\.|e\.g\.)\s*",
        " ",
        _normalize_minus(notes),
        flags=re.IGNORECASE,
    )
    raw_sentences = [
        s.strip()
        for s in re.split(
            r"\.(?!\d)(?:\s+|$)",
            re.sub(r"[\r\n]+", " ", norm_notes),
        )
        if s.strip()
    ]
    _FPA_TOKEN_PAT = (
        r"\b(?:fpa|fpas|focal[-\s]+plane[-\s]+arrays?|imaging[-\s]+arrays?|imagers?)"
        r"(?:[-\s]+(?:owned|attributable|specific|measured))?\b"
    )
    _FPA_EXCLUSION_RE = re.compile(
        rf"\b(?:rather\s+than|instead\s+of|other\s+than|as\s+opposed\s+to|in\s+contrast\s+to|"
        rf"apart\s+from|aside\s+from|away\s+from|unlike|except(?:\s+for)?|excluding|"
        rf"unrelated\s+to|separate\s+from|distinct\s+from|independent\s+of|versus|vs\.?|"
        rf"compared\s+(?:to|with)|comparison\s+(?:to|with))\b[^.;]*{_FPA_TOKEN_PAT}"
        rf"|\bnon[-\s]*(?:fpa|imager)\b"
        rf"|\b(?:not|never|no|neither|nor)\b[^.;]*{_FPA_TOKEN_PAT}"
        rf"|\b\w+n['’]t\b[^.;]*{_FPA_TOKEN_PAT}"
        rf"|{_FPA_TOKEN_PAT}[^.;]*\b(?:was|were|is|are|did|does|do|can|could|should|will|would)\s+not\b"
        rf"|{_FPA_TOKEN_PAT}[^.;]*\b\w+n['’]t\b",
        re.IGNORECASE,
    )
    _OWNERSHIP_UNCERTAINTY_OR_REASSIGN_RE = re.compile(
        r"\b(?:provisional\w*|tentativ\w*|uncertain\w*|unresolv\w*|ambig\w*|pending|preliminar\w*|"
        r"unconfirm\w*|unverif\w*|unsubstantiat\w*|disput\w*|questionab\w*|doubt\w*|speculativ\w*|"
        r"assum\w*|hypothetical\w*|unassign\w*|unattribut\w*|reassign\w*|relabel\w*|transfer\w*|reallocate\w*|"
        r"reside\w*\s+with|moved\b|shifted\b|handed\s+to|custodianship|reclassif\w*|ownership|provenance|"
        r"attribution|attributable|not\s+(?:unambiguous\w*|necessarily))\b",
        re.IGNORECASE,
    )
    _BENIGN_FPA_META_CL_RE = re.compile(
        r"^(?:"
        r"noise/d\*:\s+noise\s+was\s+measured\s+with\s+a\s+spectrum\s+analyzer,\s+"
        r"but\s+the\s+single[- ]pixel\s+detectivity\s+in\s+(?:fig\.?\s*)?2e\s+"
        r"explicitly\s+includes\s+calculated\s+johnson\s+noise\s+and\s+shot\s+noise;\s+"
        r"the\s+fpa\s+noise\s+voltage\s+includes\s+detector,\s+roic\s+and\s+wiring\s+noise"
        r"|this\s+is\s+not\s+a\s+measured[- ]noise[- ]spectral[- ]density[- ]only\s+d\*\s+"
        r"and\s+not\s+a\s+shot[- ]noise[- ]only\s+calculation"
        r"|blackbody\s+temperature\s*:\s*[+-]?\d+(?:\.\d+)?\s*(?:°\s*[cf]|k)"
        r"|fov\s*:\s*not\s+reported"
        r"|noise\s+bandwidth\s*:\s*not\s+explicitly\s+reported;\s*\d+(?:\.\d+)?\s*[mkmg]?hz\s+"
        r"is\s+the\s+modulation\s+frequency\s+used\s+for\s+response[- ]speed\s+measurements,\s+"
        r"not\s+a\s+stated\s+noise\s+bandwidth"
        r"|room\s+temperature\s+is\s+not\s+assigned\s+a\s+fabricated\s+numerical\s+kelvin\s+value"
        r")$",
        re.IGNORECASE,
    )
    _FPA_DOC_SAFE_EQE_DSTAR_TOKENS = frozenset(
        {
            "the", "a", "an", "for", "of", "in", "on", "at", "under", "to", "by", "with", "and",
            "is", "was", "were", "are", "about", "above", "also", "reports", "reported", "selected",
            "primary", "text", "fpa", "fpas", "focal", "plane", "array", "arrays", "imager", "imagers",
            "planar", "p", "n", "junction", "eqe", "quantum", "efficiency", "responsivity",
            "d", "detectivity", "jones", "cutoff", "room", "temperature", "zero", "bias", "volt", "volts",
            "single", "pixel", "detectors", "detector", "theoretical", "noise", "um", "nm",
        }
    )

    def _has_balanced_parens(text_chunk: str) -> bool:
        depth = 0
        for ch in text_chunk:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return False
        return depth == 0

    def _is_benign_fpa_doc_sentence(raw_s: str) -> bool:
        """Closed-world sentence classifier for is_fpa_primary_claim documents.

        Only strictly verified benign dark-current, clean single-pixel comparator, clean EQE/D*,
        or exact P18 metadata-disclosure sentences may coexist with an affirmative FPA dark-current
        attribution. Any unrecognized caveat, retraction, reattribution, malformed number, or
        unknown prose sentence forces fail-closed abstention.
        """
        s_norm = _normalize_separators(raw_s).strip()
        if not s_norm:
            return True
        if any(unicodedata.category(ch) == "Cf" for ch in raw_s):
            return False
        if not _has_balanced_parens(s_norm):
            return False
        if _FPA_EXCLUSION_RE.search(s_norm) or _OWNERSHIP_UNCERTAINTY_OR_REASSIGN_RE.search(s_norm):
            return False
        if _BENIGN_FPA_META_CL_RE.match(s_norm):
            return True
        # Reject malformed European decimal commas, dot thousands separators, middle-dot units, A/m2, spaced 'm V'
        if re.search(
            r"\d,\d|\d\.\d{3}\b|[·⋅]|(?<![A-Za-z])a\s*/\s*m\s*(?:\^?2|²)\b|\b\d+(?:\.\d+)?\s*m\s+v\b",
            s_norm,
            re.IGNORECASE,
        ):
            return False
        has_dark_s = bool(_DARK_OBS_RE.search(s_norm) or _DARK_VAL_RE.search(s_norm))
        has_eqe_or_dstar_s = bool(_EQE_OBS_RE.search(s_norm) or _DSTAR_OBS_RE.search(s_norm))
        # Case 1: Clean dark-current sentence (either clean FPA/selected OR clean single-pixel comparator)
        if has_dark_s and not has_eqe_or_dstar_s:
            if ";" in s_norm:
                return False
            if re.search(r"\bsingle[-\s]*pixel\b", s_norm, re.IGNORECASE) and not re.search(_FPA_TOKEN_PAT, s_norm, re.IGNORECASE):
                rem = _DARK_VAL_RE.sub(" ", s_norm)
                rem = _VOLTAGE_TOKEN_RE.sub(" ", rem)
                rem = re.sub(r"\bsingle[-\s]*pixel\b", " ", rem, flags=re.IGNORECASE)
                if not re.fullmatch(r"[A-Za-z \t.,()]*", rem):
                    return False
                sp_words = re.findall(r"[A-Za-z]+", rem.lower())
                sp_allowed = _FPA_DARK_SAFE_TOKENS | {"detector", "detectors"}
                return all(w in sp_allowed for w in sp_words) and bool(_DARK_VAL_RE.search(s_norm)) and bool(_extract_voltage_tokens_V(s_norm))
            return _is_clean_fpa_dark_part(s_norm) and not bool(_DARK_NEGATED_RE.search(s_norm))
        # Case 2: Clean EQE / D* sentence (must contain ONLY known EQE/D* vocabulary, zero dark-current leakage)
        if has_eqe_or_dstar_s and not has_dark_s:
            # Reject heading colons (e.g. 'FPA Noise/D* : 100 mV') and any strict bound/range anywhere in FPA clauses
            if ":" in s_norm or re.search(r"\bnoise\s*/\s*d\*\s*:", s_norm, re.IGNORECASE):
                return False
            for sp in s_norm.split(";"):
                sp_strip = sp.strip()
                if not sp_strip:
                    continue
                sp_is_single_pixel_only = bool(
                    re.search(r"\bsingle[-\s]*pixel\b", sp_strip, re.IGNORECASE)
                    and not re.search(_FPA_TOKEN_PAT, sp_strip, re.IGNORECASE)
                )
                if not sp_is_single_pixel_only:
                    if _has_fpa_bound_or_range(sp_strip):
                        return False
                    _, has_np_v = _extract_point_voltages_exact_V(sp_strip)
                    if has_np_v:
                        return False
            rem = _VOLTAGE_TOKEN_RE.sub(" ", s_norm)
            rem = re.sub(r"\b[0-9]+(?:\.[0-9]+)?\s*(?:\+/-|±)\s*[0-9]+(?:\.[0-9]+)?\s*%", " ", rem)
            rem = re.sub(r"\b[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\s*(?:%|(?:um|µm|μm|nm|jones)\b)", " ", rem, flags=re.IGNORECASE)
            rem = re.sub(r"\b[0-9]+(?:\.[0-9]+)?[-\s]*um\b", " ", rem, flags=re.IGNORECASE)
            rem = re.sub(r"\bzero[-\s]*bias\b|\bsingle[-\s]*pixel\b|\bp[-\s]?n\b|d\*", " ", rem, flags=re.IGNORECASE)
            if not re.fullmatch(r"[A-Za-z \t.,;()/%+*-]*", rem):
                return False
            words = re.findall(r"[A-Za-z]+", rem.lower())
            return all(w in _FPA_DOC_SAFE_EQE_DSTAR_TOKENS for w in words)
        return False
    _DARK_CONTINUATION_RE = re.compile(
        r"^(?:however|but|yet|although|though|whereas|while|instead|rather|conversely|actually|specifically|"
        r"in\s+fact|note(?:\s+that)?|except|only|correction|clarification|it|they|this|that|these|those)\b"
        r"|\b(?:the\s+)?(?:latter|former|first|second|third|above|preceding)\s+"
        r"(?:value|values|current|currents|dark\s+current|measurement|measurements|number|numbers|figure|figures|data|point|points|result|results)?\b"
        r"|\b(?:this|that|these|those)\s+"
        r"(?:value|values|current|currents|dark\s+current|measurement|measurements|number|numbers|figure|figures|data|point|points|result|results)\b"
        r"|^(?:the\s+)?(?:\d+(?:\.\d+)?\s*(?:m?v|microa/mm2|a/cm2|na/cm2|ma/cm2)\s+)?"
        r"(?:value|values|current|currents|measurement|measurements|number|numbers|figure|figures|reading|readings|result|results)\b",
        re.IGNORECASE,
    )
    _INDEP_NON_DARK_CLAIM_RE = re.compile(
        r"^(?:fpa\s+|primary\s+|the\s+(?:selected\s+|fpa\s+)?|headline\s+)?"
        r"(?:eqe|quantum\s+efficiency|responsivity|d\*|detectivity|fov|field\s+of\s+view|blackbody|noise\s+bandwidth|"
        r"noise/d\*|room\s+temperature|ambient\s+stability|bandwidth|cutoff)\b",
        re.IGNORECASE,
    )
    # Merge immediate anaphoric/adversative/corrective continuation sentences onto preceding dark-current
    # sentences BEFORE splitting clauses or observables (e.g. ". However, the latter value was measured for...").
    sentences: List[str] = []
    for raw_s in raw_sentences:
        s_clean = re.sub(r"\s+", " ", raw_s).strip()
        if (
            sentences
            and _DARK_OBS_RE.search(sentences[-1])
            and not _INDEP_NON_DARK_CLAIM_RE.match(s_clean)
            and not (_EQE_OBS_RE.search(s_clean) or _DSTAR_OBS_RE.search(s_clean))
            and (
                _DARK_CONTINUATION_RE.search(s_clean)
                or _FPA_EXCLUSION_RE.search(s_clean)
            )
        ):
            sentences[-1] = sentences[-1] + "; " + s_clean
        else:
            sentences.append(s_clean)

    j_dark_biases: List[float] = []
    fpa_j_dark_biases: List[float] = []
    selected_j_dark_biases: List[float] = []
    dark_current_entries: List[Dict[str, Any]] = []
    fpa_dstar_entries: List[Dict[str, Any]] = []
    fpa_eqe_entries: List[Dict[str, Any]] = []
    non_fpa_eqe_entries: List[Dict[str, Any]] = []
    dstar_biases: List[float] = []
    eqe_biases: List[float] = []
    fpa_dstar_biases: List[float] = []
    fpa_eqe_biases: List[float] = []
    general_biases: List[float] = []

    _OTHER_DEVICE_SCOPE_RE = re.compile(
        r"\b(?:different|other|another|separate|secondary|auxiliary|reference|control|companion|"
        r"discrete|individual|standalone|benchmark|alternate|alternative|witness|bench|test|"
        r"comparator|surrogate|proxy|shadow|"
        r"quartz|glass|silicon|ceramic|packaging|dummy|blank|mock)[-\s]+"
        r"(?:(?:single[-\s]*pixel|planar|test|validation|comparison|ir|swir|mwir|cqd|qd)[-\s]+)*"
        r"(?:(?:photo)?detectors?|devices?|pixels?|(?:photo)?diodes?|samples?|cells?|sensors?|"
        r"arrays?|imagers?|elements?|units?|chips?|films?|structures?|prototypes?|benchmarks?|"
        r"coupons?|substrates?|wafers?|layers?|articles?|dies?|modules?|fixtures?|rigs?|boards?|packages?)\b"
        r"|\b(?:witness\s+sample|reference\s+coupon|quartz\s+coupon|glass\s+substrate|packaging\s+layer)\b",
        re.IGNORECASE,
    )
    _SELECTED_DARK_RE = re.compile(r"\b(?:selected|reported|primary)\s+dark\s+current\b", re.IGNORECASE)
    _DARK_NEGATED_RE = re.compile(
        r"\b(?:not|never|no|neither|nor|unmeasured|unreported|unknown|absent|missing|without|cannot|"
        r"inapplicable|unapplicable|excludes?|excluded|excluding|fails?|failed|failing|invalid|"
        r"retracted|contradicted|incompatible|unverified|unconfirmed|"
        r"provisional\w*|tentativ\w*|uncertain\w*|unresolv\w*|ambig\w*|pending|preliminar\w*|"
        r"unsubstantiat\w*|disput\w*|questionab\w*|doubt\w*|speculativ\w*|assum\w*|hypothetical\w*|"
        r"unassign\w*|unattribut\w*|reassign\w*|transfer\w*|reallocate\w*|only)\b"
        r"|\b\w+n['’]t\b",
        re.IGNORECASE,
    )
    _FPA_DARK_SAFE_TOKENS = frozenset(
        {
            "the", "a", "an", "for", "of", "in", "on", "at", "under", "to", "by", "with", "and",
            "is", "was", "were", "are", "be", "been", "has", "have", "had",
            "measured", "recorded", "reported", "determined", "observed", "stated",
            "about", "approximately", "roughly", "around", "converted", "equivalent",
            "selected", "primary", "dark", "current", "density", "jdark", "jd",
            "fpa", "fpas", "focal", "plane", "array", "arrays", "imaging", "imager", "imagers",
            "planar", "p", "n", "junction", "bias", "volt", "volts", "zero", "room",
            "temperature", "value", "values", "level", "levels", "reverse", "forward",
            "modulation", "frequency", "chopper", "rate",
        }
    )

    def _is_clean_fpa_dark_part(part_text: str) -> bool:
        """Closed-world token allowlist for affirmative FPA/selected dark-current attribution."""
        if not is_fpa_primary_claim:
            return True
        if _has_fpa_bound_or_range(part_text):
            return False
        _, has_np_v = _extract_point_voltages_exact_V(part_text)
        if has_np_v:
            return False
        rem = _DARK_VAL_RE.sub(" ", part_text)
        rem = _VOLTAGE_TOKEN_RE.sub(" ", rem)
        rem = re.sub(r"\bzero[-\s]*bias\b", " ", rem, flags=re.IGNORECASE)
        # Use the SINGLE canonical exact rational temperature parser so any unparsed
        # temperature qualifier (e.g. '77 k' or unsupported units) remains in `rem` and fails closed!
        _, rem, t_nf = _extract_clause_temperatures_exact_K(rem)
        if t_nf:
            return False
        rem = re.sub(
            r"(?<![A-Za-z0-9.+-])[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\s*[mkMG]?hz\b",
            " ",
            rem,
            flags=re.IGNORECASE,
        )
        rem = re.sub(r"\bp[-\s]?n\b", "p n", rem, flags=re.IGNORECASE)
        if not re.fullmatch(r"[A-Za-z \t.,;:()=/+-]*", rem):
            return False
        words = re.findall(r"[A-Za-z]+", rem.lower())
        return all(w in _FPA_DARK_SAFE_TOKENS for w in words)
    _DARK_VAL_RE = re.compile(
        r"(?<![A-Za-z0-9.])((?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*[-]?\s*"
        r"(micro|milli|nano|pico|µ|μ|u|m|n|p)?\s*a\s*/\s*(mm|cm)\s*(?:\^?2|²)\b",
        re.IGNORECASE,
    )

    def _parse_dark_current_exact_A_cm2(m_val: re.Match[str]) -> Optional[Fraction]:
        prefix_raw = m_val.group(2) or ""
        prefix = prefix_raw if prefix_raw in ("M", "m") else prefix_raw.lower()
        area = m_val.group(3).lower()
        num_f = _parse_exact_frac(m_val.group(1), prefix)
        if num_f is None or num_f <= 0:
            return None
        area_scale = Fraction(100, 1) if area == "mm" else Fraction(1, 1)
        return num_f * area_scale

    def _parse_dark_current_match_A_cm2(m_val: re.Match[str]) -> Optional[float]:
        val_f = _parse_dark_current_exact_A_cm2(m_val)
        if val_f is None:
            return None
        try:
            val = float(val_f)
        except OverflowError:
            return None
        return float(val) if math.isfinite(val) and val > 0.0 else None

    def _dedup_dark_values(vals: Sequence[float]) -> List[float]:
        uniq: List[float] = []
        for v in vals:
            if not any(abs(v - u) <= max(1.0e-15, 1.0e-6 * abs(u)) for u in uniq):
                uniq.append(float(v))
        return uniq

    def _normalize_separators(text: str) -> str:
        # Normalize via NFKC, canonicalize Unicode Nd digits to ASCII '0'..'9',
        # strip all Unicode format/invisible chars (incl. U+00AD soft hyphen, ZWSP, BOM),
        # normalize all Unicode dash punctuation (category Pd) and minus sign to ASCII '-', and collapse spaces.
        out = _canonicalize_unicode_decimal_digits(unicodedata.normalize("NFKC", text))
        chars: List[str] = []
        for ch in out:
            cat = unicodedata.category(ch)
            if cat == "Cf":
                continue
            if cat == "Pd" or ch == "\u2212":
                chars.append("-")
            elif cat.startswith("Z"):
                chars.append(" ")
            else:
                chars.append(ch)
        return "".join(chars)

    def _infer_dark_scope(
        text: str,
        *,
        fallback_scope: str,
    ) -> str:
        norm = _normalize_separators(text)
        has_sp = bool(re.search(r"\bsingle[-\s]*pixel\b", norm, re.IGNORECASE))
        has_other = bool(_OTHER_DEVICE_SCOPE_RE.search(norm))
        has_fpa = bool(re.search(_FPA_TOKEN_PAT, norm, re.IGNORECASE))
        # Fail closed when a single sub-part excludes FPA or mixes FPA with single-pixel or another device
        # (e.g. "single-pixel dark current ... for comparison with the FPA" or "rather than the FPA").
        if _FPA_EXCLUSION_RE.search(norm) or (has_fpa and (has_sp or has_other)):
            return "ambiguous"
        if has_sp:
            return "single_pixel"
        if has_other:
            return "other_device"
        if has_fpa:
            return "fpa"
        if _SELECTED_DARK_RE.search(norm):
            return "selected"
        # Explicit non-FPA ownership attribution (e.g. "belongs to the quartz coupon" without mentioning FPA)
        if re.search(
            r"\b(?:belongs?\s+to|pertains?\s+to|attributed\s+to|measured\s+(?:for|on)|(?:is|was|are|were)\s+for)\s+"
            r"(?:the\s+|an?\s+)?(?!(?:selected|reported|primary|fpa|imager|focal|room|zero|reverse|forward|\d))",
            norm,
            re.IGNORECASE,
        ):
            return "other_device"
        return fallback_scope

    def _extract_dark_current_entries_for_segment(
        seg_text: str,
        seg_voltages: Sequence[float],
        *,
        clause_default_scope: str,
        inherited_exact_voltages: Sequence[Fraction] = (),
        inherited_has_bound: bool = False,
    ) -> List[Dict[str, Any]]:
        """Extract scope- and polarity-bound (scope, affirmative, j_dark_A_cm2, biases_exact_V) entries; fail closed on ambiguity."""
        seg_norm = _normalize_separators(seg_text)
        all_exact_vals = [
            v for v in (_parse_dark_current_exact_A_cm2(m) for m in _DARK_VAL_RE.finditer(seg_norm))
            if v is not None
        ]
        uniq_exact_vals = list(dict.fromkeys(all_exact_vals))
        uniq_all_vals = [float(v) for v in uniq_exact_vals]
        local_v_exact, local_has_np_v = _extract_point_voltages_exact_V(seg_norm)
        v_all_exact = list(dict.fromkeys(list(local_v_exact) + list(inherited_exact_voltages)))
        seg_has_np_v = local_has_np_v or inherited_has_bound
        v_all = [float(v) for v in v_all_exact] if v_all_exact else [float(v) for v in seg_voltages]

        has_mixed_device_words = bool(
            _FPA_EXCLUSION_RE.search(seg_norm)
            or (
                re.search(_FPA_TOKEN_PAT, seg_norm, re.IGNORECASE)
                and (
                    re.search(r"\bsingle[-\s]*pixel\b", seg_norm, re.IGNORECASE)
                    or _OTHER_DEVICE_SCOPE_RE.search(seg_norm)
                )
            )
        )

        # Closed-world sentence-level fail-closed invariant: NEVER extract an affirmative FPA dark-current
        # binding from a sentence that mixes FPA with single-pixel or another device.
        if has_mixed_device_words:
            return [
                {
                    "scope": "ambiguous",
                    "affirmative": True,
                    "j_dark_A_cm2": None,
                    "j_dark_exact_A_cm2": None,
                    "veto_j_dark_values_A_cm2": list(uniq_all_vals),
                    "veto_j_dark_exact_A_cm2": list(uniq_exact_vals),
                    "biases_V": v_all,
                    "biases_exact_V": list(v_all_exact),
                    "ambiguous": True,
                }
            ]

        # Single exact numerical dark-current value with <=1 exact signed bias and no mixed device scopes:
        if len(uniq_exact_vals) <= 1 and len(v_all_exact) <= 1 and not seg_has_np_v:
            is_neg = bool(_DARK_NEGATED_RE.search(seg_norm))
            d_scope = _infer_dark_scope(seg_norm, fallback_scope=clause_default_scope)
            clean_fpa = True
            if d_scope in ("fpa", "selected") and not is_neg:
                clean_fpa = _is_clean_fpa_dark_part(seg_norm)
            is_ambig = (d_scope == "ambiguous") or (not clean_fpa)
            return [
                {
                    "scope": "ambiguous" if is_ambig else d_scope,
                    "affirmative": not is_neg,
                    "j_dark_A_cm2": None if (is_neg or is_ambig) else (uniq_all_vals[0] if uniq_all_vals else None),
                    "j_dark_exact_A_cm2": None if (is_neg or is_ambig) else (uniq_exact_vals[0] if uniq_exact_vals else None),
                    "veto_j_dark_values_A_cm2": list(uniq_all_vals),
                    "veto_j_dark_exact_A_cm2": list(uniq_exact_vals),
                    "biases_V": v_all,
                    "biases_exact_V": list(v_all_exact),
                    "ambiguous": is_ambig,
                }
            ]

        # Split coordinated sub-parts and evaluate scope, polarity, exact value, and exact point bias per sub-part.
        sub_parts = [
            p.strip()
            for p in re.split(r"\s*(?:,\s*and\s+|\band\b|,)\s*", seg_norm, flags=re.IGNORECASE)
            if p.strip()
        ]
        entries: List[Dict[str, Any]] = []
        running_scope = clause_default_scope
        ambiguous_split = False
        accounted_exact_vals: List[Fraction] = []
        for part in sub_parts:
            part_scope = _infer_dark_scope(part, fallback_scope=running_scope)
            running_scope = part_scope
            part_neg = bool(_DARK_NEGATED_RE.search(part))
            part_is_ambig = part_scope == "ambiguous"
            p_vals_exact = list(
                dict.fromkeys(
                    v for v in (_parse_dark_current_exact_A_cm2(m) for m in _DARK_VAL_RE.finditer(part))
                    if v is not None
                )
            )
            p_vs_exact, p_has_np_v = _extract_point_voltages_exact_V(part)
            if p_has_np_v:
                ambiguous_split = True
                break
            if not p_vals_exact and not p_vs_exact:
                if entries and (
                    part_scope in ("single_pixel", "other_device", "ambiguous")
                    or part_neg
                    or bool(re.search(r"\b(?:rather\s+than|instead\s+of|compared\s+(?:to|with)|comparison|versus|vs\.?)\b", part, re.IGNORECASE))
                ):
                    entries[-1]["ambiguous"] = True
                    if entries[-1].get("j_dark_exact_A_cm2") is not None:
                        entries[-1]["veto_j_dark_exact_A_cm2"] = list(entries[-1].get("veto_j_dark_exact_A_cm2", ())) + [entries[-1]["j_dark_exact_A_cm2"]]
                    if entries[-1].get("j_dark_A_cm2") is not None:
                        entries[-1]["veto_j_dark_values_A_cm2"] = list(entries[-1].get("veto_j_dark_values_A_cm2", ())) + [entries[-1]["j_dark_A_cm2"]]
                    entries[-1]["j_dark_A_cm2"] = None
                    entries[-1]["j_dark_exact_A_cm2"] = None
                    if part_scope in ("single_pixel", "other_device", "ambiguous"):
                        entries[-1]["scope"] = part_scope
                elif part_neg and _DARK_OBS_RE.search(part):
                    entries.append(
                        {
                            "scope": part_scope,
                            "affirmative": False,
                            "j_dark_A_cm2": None,
                            "j_dark_exact_A_cm2": None,
                            "biases_V": [],
                            "biases_exact_V": [],
                            "ambiguous": part_is_ambig,
                        }
                    )
                continue
            if (
                len(p_vals_exact) == 1
                and len(p_vs_exact) == 0
                and entries
                and entries[-1].get("j_dark_exact_A_cm2") is not None
                and p_vals_exact[0] == entries[-1]["j_dark_exact_A_cm2"]
            ):
                if part_neg or part_is_ambig or part_scope != entries[-1]["scope"]:
                    entries[-1]["ambiguous"] = True
                    entries[-1]["veto_j_dark_exact_A_cm2"] = list(entries[-1].get("veto_j_dark_exact_A_cm2", ())) + [p_vals_exact[0]]
                    entries[-1]["veto_j_dark_values_A_cm2"] = list(entries[-1].get("veto_j_dark_values_A_cm2", ())) + [float(p_vals_exact[0])]
                    entries[-1]["j_dark_A_cm2"] = None
                    entries[-1]["j_dark_exact_A_cm2"] = None
                accounted_exact_vals.append(p_vals_exact[0])
                continue
            if len(p_vals_exact) == 1 and len(p_vs_exact) == 1:
                accounted_exact_vals.append(p_vals_exact[0])
                clean_part = True
                if part_scope in ("fpa", "selected") and not part_neg and not part_is_ambig:
                    clean_part = _is_clean_fpa_dark_part(part)
                p_ambig = part_is_ambig or (not clean_part)
                entries.append(
                    {
                        "scope": "ambiguous" if p_ambig else part_scope,
                        "affirmative": not part_neg,
                        "j_dark_A_cm2": None if (part_neg or p_ambig) else float(p_vals_exact[0]),
                        "j_dark_exact_A_cm2": None if (part_neg or p_ambig) else p_vals_exact[0],
                        "veto_j_dark_values_A_cm2": [float(p_vals_exact[0])],
                        "veto_j_dark_exact_A_cm2": [p_vals_exact[0]],
                        "biases_V": [float(p_vs_exact[0])],
                        "biases_exact_V": [p_vs_exact[0]],
                        "ambiguous": p_ambig,
                    }
                )
            elif len(p_vals_exact) == 0 and len(p_vs_exact) == 1 and (part_neg or len(uniq_exact_vals) == 0):
                entries.append(
                    {
                        "scope": part_scope,
                        "affirmative": not part_neg,
                        "j_dark_A_cm2": None,
                        "j_dark_exact_A_cm2": None,
                        "biases_V": [float(p_vs_exact[0])],
                        "biases_exact_V": [p_vs_exact[0]],
                        "ambiguous": part_is_ambig,
                    }
                )
            else:
                ambiguous_split = True
                break

        if entries and not ambiguous_split:
            uniq_acc = set(accounted_exact_vals)
            if len(uniq_exact_vals) == 0 or len(uniq_acc) >= len(uniq_exact_vals) or any(not e["affirmative"] for e in entries):
                return entries

        # Ambiguous multi-value / multi-bias association -> fail closed (abstain)
        d_scope = _infer_dark_scope(seg_norm, fallback_scope=clause_default_scope)
        return [
            {
                "scope": d_scope,
                "affirmative": True,
                "j_dark_A_cm2": None,
                "j_dark_exact_A_cm2": None,
                "veto_j_dark_values_A_cm2": list(uniq_all_vals),
                "veto_j_dark_exact_A_cm2": list(uniq_exact_vals),
                "biases_V": v_all,
                "biases_exact_V": list(v_all_exact),
                "ambiguous": True,
            }
        ]

    def _assign_segment_voltages(
        seg_text: str,
        seg_voltages: Sequence[float],
        *,
        clause_is_fpa: bool,
        clause_is_single_pixel_only: bool,
        clause_is_other_device: bool,
        sentence_mixed_device: bool = False,
        sentence_excluded_or_uncertain: bool = False,
        inherited_exact_voltages: Sequence[Fraction] = (),
        inherited_has_bound: bool = False,
        inherited_ambiguous_bias: bool = False,
    ) -> None:
        seg_text = _normalize_separators(seg_text)
        seg_lc = seg_text.lower()
        seg_has_fpa_pat = bool(re.search(_FPA_TOKEN_PAT, seg_text, re.IGNORECASE))
        seg_has_sp_pat = bool(re.search(r"\bsingle[-\s]*pixel\b", seg_lc))
        seg_single_pixel_only = (
            seg_has_sp_pat and not seg_has_fpa_pat
        ) or clause_is_single_pixel_only
        seg_other_device = bool(_OTHER_DEVICE_SCOPE_RE.search(seg_text)) or clause_is_other_device
        seg_is_fpa = (
            (seg_has_fpa_pat or clause_is_fpa)
            and not seg_has_sp_pat
            and not seg_single_pixel_only
            and not seg_other_device
            and not (is_fpa_primary_claim and inherited_ambiguous_bias and not clause_is_fpa)
        )

        has_dark = bool(_DARK_OBS_RE.search(seg_text) or _DARK_VAL_RE.search(seg_text))
        has_eqe = bool(_EQE_OBS_RE.search(seg_text))
        has_dstar = bool(_DSTAR_OBS_RE.search(seg_text)) or (
            bool(_SPECTRA_ONLY_RE.search(seg_text)) and not has_eqe and not has_dark
        )

        if has_dark:
            if sentence_mixed_device:
                seg_veto_exact = list(
                    dict.fromkeys(
                        v for v in (_parse_dark_current_exact_A_cm2(m) for m in _DARK_VAL_RE.finditer(seg_text))
                        if v is not None
                    )
                )
                seg_v_exact, _ = _extract_point_voltages_exact_V(seg_text)
                comb_v_exact = list(dict.fromkeys(list(seg_v_exact) + list(inherited_exact_voltages)))
                dark_current_entries.append(
                    {
                        "scope": "ambiguous",
                        "affirmative": True,
                        "j_dark_A_cm2": None,
                        "j_dark_exact_A_cm2": None,
                        "veto_j_dark_values_A_cm2": [float(v) for v in seg_veto_exact],
                        "veto_j_dark_exact_A_cm2": seg_veto_exact,
                        "biases_V": [float(v) for v in comb_v_exact] if comb_v_exact else [float(v) for v in seg_voltages],
                        "biases_exact_V": comb_v_exact,
                        "ambiguous": True,
                    }
                )
            else:
                if clause_is_single_pixel_only:
                    default_scope = "single_pixel"
                elif clause_is_other_device and not clause_is_fpa:
                    default_scope = "other_device"
                elif clause_is_fpa:
                    default_scope = "fpa"
                elif _SELECTED_DARK_RE.search(seg_text):
                    default_scope = "selected"
                else:
                    default_scope = "unscoped"
                seg_entries = _extract_dark_current_entries_for_segment(
                    seg_text,
                    seg_voltages,
                    clause_default_scope=default_scope,
                    inherited_exact_voltages=inherited_exact_voltages,
                    inherited_has_bound=inherited_has_bound or inherited_ambiguous_bias,
                )
                dark_current_entries.extend(seg_entries)
                for ent in seg_entries:
                    if ent["affirmative"] and not ent["ambiguous"] and ent["biases_V"]:
                        _append_unique_voltages(j_dark_biases, ent["biases_V"])
                        if ent["scope"] == "selected":
                            _append_unique_voltages(selected_j_dark_biases, ent["biases_V"])
                        if ent["scope"] in ("fpa", "selected", "unscoped"):
                            _append_unique_voltages(fpa_j_dark_biases, ent["biases_V"])
        if not seg_voltages and not inherited_exact_voltages and not (is_fpa_primary_claim and (has_eqe or has_dstar)):
            return
        seg_excluded_or_negated = bool(
            sentence_excluded_or_uncertain
            or _FPA_EXCLUSION_RE.search(seg_text)
            or _OWNERSHIP_UNCERTAINTY_OR_REASSIGN_RE.search(seg_text)
            or _DARK_NEGATED_RE.search(seg_text)
            or re.search(r"\bnoise\s*/\s*d\*\s*:", seg_text, re.IGNORECASE)
        )
        # For FPA primary claims, only collect FPA D* / EQE observations from affirmative, clean,
        # point-bias, device-scoped measurement clauses (never from headings, strict bounds, or retracted text).
        seg_clean_fpa_claim_obs = (not is_fpa_primary_claim) or _is_benign_fpa_doc_sentence(seg_text)
        local_point_exact, local_has_non_point_v = _extract_point_voltages_exact_V(seg_text)
        seg_point_exact = list(dict.fromkeys(list(local_point_exact) + list(inherited_exact_voltages)))
        seg_has_bound_or_range = (
            _has_fpa_bound_or_range(seg_text)
            or local_has_non_point_v
            or inherited_has_bound
            or inherited_ambiguous_bias
        )

        if has_eqe and not seg_excluded_or_negated:
            if not is_fpa_primary_claim:
                if seg_voltages:
                    _append_unique_voltages(eqe_biases, seg_voltages)
                    if seg_is_fpa:
                        _append_unique_voltages(fpa_eqe_biases, seg_voltages)
            elif seg_is_fpa and not seg_single_pixel_only and not seg_other_device:
                raw_eqe_matches = list(_EQE_VAL_RE.finditer(seg_text))
                if not seg_clean_fpa_claim_obs or seg_has_bound_or_range or ":" in seg_text:
                    for em in raw_eqe_matches:
                        ev_ex = _parse_eqe_match_exact_pct(em)
                        fpa_eqe_entries.append(
                            {
                                "scope": "fpa",
                                "affirmative": True,
                                "eqe_exact_pct": ev_ex,
                                "biases_exact_V": [],
                                "biases_V": [],
                                "ambiguous": True,
                            }
                        )
                elif raw_eqe_matches:
                    sub_e_parts = (
                        [
                            p.strip()
                            for p in re.split(r"\s*(?:,\s*and\s+|\band\b|,)\s*", seg_text, flags=re.IGNORECASE)
                            if p.strip()
                        ]
                        if (len(raw_eqe_matches) > 1 or len(local_point_exact) > 1)
                        else [seg_text]
                    )
                    running_e_scope = "fpa"
                    parsed_e_entries: List[Dict[str, Any]] = []
                    ambig_e_split = False
                    for ep in sub_e_parts:
                        ep_lc = ep.lower()
                        ep_sp = bool(re.search(r"\bsingle[-\s]*pixel\b", ep_lc))
                        ep_other = bool(_OTHER_DEVICE_SCOPE_RE.search(ep))
                        ep_fpa = bool(re.search(_FPA_TOKEN_PAT, ep, re.IGNORECASE))
                        if ep_fpa and (ep_sp or ep_other):
                            ambig_e_split = True
                            break
                        if ep_sp:
                            ep_scope = "single_pixel"
                        elif ep_other:
                            ep_scope = "other_device"
                        elif ep_fpa:
                            ep_scope = "fpa"
                        else:
                            ep_scope = running_e_scope
                        running_e_scope = ep_scope
                        ep_e_matches = list(_EQE_VAL_RE.finditer(ep))
                        ep_local_ex, ep_has_np = _extract_point_voltages_exact_V(ep)
                        ep_pvs_ex = list(dict.fromkeys(list(ep_local_ex) + list(inherited_exact_voltages)))
                        if ep_scope != "fpa":
                            for em in ep_e_matches:
                                ev_ex = _parse_eqe_match_exact_pct(em)
                                if ev_ex is not None:
                                    non_fpa_eqe_entries.append(
                                        {
                                            "scope": ep_scope,
                                            "affirmative": True,
                                            "eqe_exact_pct": ev_ex,
                                            "biases_exact_V": list(ep_pvs_ex),
                                            "biases_V": [float(v) for v in ep_pvs_ex],
                                            "ambiguous": False,
                                        }
                                    )
                            continue
                        ep_has_bound = _has_fpa_bound_or_range(ep) or ep_has_np or inherited_has_bound or inherited_ambiguous_bias
                        if not ep_e_matches and not ep_local_ex and not ep_has_bound:
                            continue
                        if len(ep_e_matches) == 1:
                            em = ep_e_matches[0]
                            e_val_ex = _parse_eqe_match_exact_pct(em)
                            if e_val_ex is None or ep_has_bound or len(ep_pvs_ex) > 1:
                                parsed_e_entries.append(
                                    {
                                        "scope": "fpa",
                                        "affirmative": True,
                                        "eqe_exact_pct": e_val_ex,
                                        "biases_exact_V": [],
                                        "biases_V": [],
                                        "ambiguous": True,
                                    }
                                )
                            else:
                                parsed_e_entries.append(
                                    {
                                        "scope": "fpa",
                                        "affirmative": True,
                                        "eqe_exact_pct": e_val_ex,
                                        "biases_exact_V": list(ep_pvs_ex),
                                        "biases_V": [float(v) for v in ep_pvs_ex],
                                        "ambiguous": False,
                                    }
                                )
                        else:
                            ambig_e_split = True
                            break
                    if (
                        not ambig_e_split
                        and len(parsed_e_entries) > 1
                        and any(bool(ee["biases_exact_V"]) for ee in parsed_e_entries)
                        and any(not ee["biases_exact_V"] for ee in parsed_e_entries)
                    ):
                        ambig_e_split = True
                    if ambig_e_split:
                        for em in raw_eqe_matches:
                            fpa_eqe_entries.append(
                                {
                                    "scope": "fpa",
                                    "affirmative": True,
                                    "eqe_exact_pct": _parse_eqe_match_exact_pct(em),
                                    "biases_exact_V": [],
                                    "biases_V": [],
                                    "ambiguous": True,
                                }
                            )
                    else:
                        fpa_eqe_entries.extend(parsed_e_entries)
                        for ee in parsed_e_entries:
                            if not ee["ambiguous"] and ee["biases_V"]:
                                _append_unique_voltages(eqe_biases, ee["biases_V"])
                                _append_unique_voltages(fpa_eqe_biases, ee["biases_V"])
            else:
                raw_non_fpa_eqe_matches = list(_EQE_VAL_RE.finditer(seg_text))
                seg_has_fpa_tok = bool(re.search(_FPA_TOKEN_PAT, seg_text, re.IGNORECASE))
                non_fpa_is_ambig = bool(
                    inherited_ambiguous_bias
                    or len(raw_non_fpa_eqe_matches) > 1
                    or seg_has_fpa_tok
                    or (not seg_single_pixel_only and not seg_other_device)
                )
                non_fpa_scope = (
                    "ambiguous"
                    if non_fpa_is_ambig
                    else ("single_pixel" if seg_single_pixel_only else "other_device")
                )
                for em in raw_non_fpa_eqe_matches:
                    ev_ex = _parse_eqe_match_exact_pct(em)
                    if ev_ex is not None:
                        non_fpa_eqe_entries.append(
                            {
                                "scope": non_fpa_scope,
                                "affirmative": True,
                                "eqe_exact_pct": ev_ex,
                                "biases_exact_V": list(seg_point_exact),
                                "biases_V": [float(v) for v in seg_point_exact],
                                "ambiguous": non_fpa_is_ambig,
                            }
                        )

        if has_dstar and not seg_excluded_or_negated:
            if not is_fpa_primary_claim:
                if seg_voltages:
                    _append_unique_voltages(dstar_biases, seg_voltages)
                    if seg_is_fpa:
                        _append_unique_voltages(fpa_dstar_biases, seg_voltages)
            elif seg_is_fpa and not seg_single_pixel_only and not seg_other_device and ":" not in seg_text:
                raw_d_matches = list(_DSTAR_VAL_RE.finditer(seg_text))
                if raw_d_matches:
                    if not seg_clean_fpa_claim_obs or seg_has_bound_or_range:
                        for dm in raw_d_matches:
                            dv_ex = _parse_dstar_match_exact_jones(dm)
                            fpa_dstar_entries.append(
                                {
                                    "scope": "fpa",
                                    "affirmative": True,
                                    "d_star_exact_jones": dv_ex,
                                    "d_star_jones": float(dv_ex) if dv_ex is not None else None,
                                    "biases_exact_V": [],
                                    "biases_V": [],
                                    "ambiguous": True,
                                }
                            )
                    else:
                        # Bind (device=fpa, observable=D*, exact Jones value, exact point bias) within one affirmative observation.
                        sub_d_parts = (
                            [
                                p.strip()
                                for p in re.split(r"\s*(?:,\s*and\s+|\band\b|,)\s*", seg_text, flags=re.IGNORECASE)
                                if p.strip()
                            ]
                            if (len(raw_d_matches) > 1 or len(local_point_exact) > 1)
                            else [seg_text]
                        )
                        running_d_scope = "fpa"
                        parsed_d_entries: List[Dict[str, Any]] = []
                        ambig_d_split = False
                        for dp in sub_d_parts:
                            dp_lc = dp.lower()
                            dp_sp = bool(re.search(r"\bsingle[-\s]*pixel\b", dp_lc))
                            dp_other = bool(_OTHER_DEVICE_SCOPE_RE.search(dp))
                            dp_fpa = bool(re.search(_FPA_TOKEN_PAT, dp, re.IGNORECASE))
                            if dp_fpa and (dp_sp or dp_other):
                                ambig_d_split = True
                                break
                            if dp_sp:
                                dp_scope = "single_pixel"
                            elif dp_other:
                                dp_scope = "other_device"
                            elif dp_fpa:
                                dp_scope = "fpa"
                            else:
                                dp_scope = running_d_scope
                            running_d_scope = dp_scope
                            if dp_scope != "fpa":
                                continue
                            dp_d_matches = list(_DSTAR_VAL_RE.finditer(dp))
                            dp_local_ex, dp_has_np = _extract_point_voltages_exact_V(dp)
                            dp_pvs_ex = list(dict.fromkeys(list(dp_local_ex) + list(inherited_exact_voltages)))
                            dp_has_bound = _has_fpa_bound_or_range(dp) or dp_has_np or inherited_has_bound or inherited_ambiguous_bias
                            if not dp_d_matches and not dp_local_ex and not dp_has_bound:
                                continue
                            if len(dp_d_matches) == 1:
                                dm = dp_d_matches[0]
                                d_val_ex = _parse_dstar_match_exact_jones(dm)
                                if d_val_ex is None or dp_has_bound or len(dp_pvs_ex) > 1:
                                    parsed_d_entries.append(
                                        {
                                            "scope": "fpa",
                                            "affirmative": True,
                                            "d_star_exact_jones": d_val_ex,
                                            "d_star_jones": float(d_val_ex) if d_val_ex is not None else None,
                                            "biases_exact_V": [],
                                            "biases_V": [],
                                            "ambiguous": True,
                                        }
                                    )
                                else:
                                    parsed_d_entries.append(
                                        {
                                            "scope": "fpa",
                                            "affirmative": True,
                                            "d_star_exact_jones": d_val_ex,
                                            "d_star_jones": float(d_val_ex),
                                            "biases_exact_V": list(dp_pvs_ex),
                                            "biases_V": [float(v) for v in dp_pvs_ex],
                                            "ambiguous": False,
                                        }
                                    )
                            else:
                                ambig_d_split = True
                                break
                        if (
                            not ambig_d_split
                            and len(parsed_d_entries) > 1
                            and any(bool(de["biases_exact_V"]) for de in parsed_d_entries)
                            and any(not de["biases_exact_V"] for de in parsed_d_entries)
                        ):
                            ambig_d_split = True
                        if ambig_d_split:
                            for dm in raw_d_matches:
                                dv_ex = _parse_dstar_match_exact_jones(dm)
                                fpa_dstar_entries.append(
                                    {
                                        "scope": "fpa",
                                        "affirmative": True,
                                        "d_star_exact_jones": dv_ex,
                                        "d_star_jones": float(dv_ex) if dv_ex is not None else None,
                                        "biases_exact_V": [],
                                        "biases_V": [],
                                        "ambiguous": True,
                                    }
                                )
                        else:
                            fpa_dstar_entries.extend(parsed_d_entries)
                            for de in parsed_d_entries:
                                if not de["ambiguous"] and de["biases_V"]:
                                    _append_unique_voltages(dstar_biases, de["biases_V"])
                                    _append_unique_voltages(fpa_dstar_biases, de["biases_V"])
            elif re.search(_FPA_TOKEN_PAT, seg_text, re.IGNORECASE):
                for dm in _DSTAR_VAL_RE.finditer(seg_text):
                    dv_ex = _parse_dstar_match_exact_jones(dm)
                    fpa_dstar_entries.append(
                        {
                            "scope": "fpa",
                            "affirmative": True,
                            "d_star_exact_jones": dv_ex,
                            "d_star_jones": float(dv_ex) if dv_ex is not None else None,
                            "biases_exact_V": [],
                            "biases_V": [],
                            "ambiguous": True,
                        }
                    )

    if is_fpa_primary_claim:
        if any(not _is_benign_fpa_doc_sentence(s) for s in raw_sentences):
            dark_current_entries.append(
                {
                    "scope": "ambiguous",
                    "affirmative": False,
                    "j_dark_A_cm2": None,
                    "biases_V": [],
                    "ambiguous": True,
                }
            )
        # Exact rational operating-point temperature consistency guard between FPA dark current and FPA EQE/D*:
        # prevents a 77 K (or any mismatched-temperature) dark current from supplying a thermal-shot limit!
        fpa_dark_temps_exact_K: List[Optional[Fraction]] = []
        fpa_claim_temps_exact_K: List[Fraction] = []
        for s_raw in raw_sentences:
            s_n = _normalize_separators(s_raw).strip()
            if not s_n or _BENIGN_FPA_META_CL_RE.match(s_n):
                continue
            s_temps, _, s_tnf = _extract_clause_temperatures_exact_K(s_n)
            if s_tnf:
                fpa_dark_temps_exact_K.append(None)
            elif s_temps:
                s_has_dark = bool(_DARK_OBS_RE.search(s_n) or _DARK_VAL_RE.search(s_n))
                s_has_claim = bool(_EQE_OBS_RE.search(s_n) or _DSTAR_OBS_RE.search(s_n))
                if s_has_dark and not s_has_claim:
                    fpa_dark_temps_exact_K.extend(s_temps)
                elif s_has_claim and not s_has_dark:
                    fpa_claim_temps_exact_K.extend(s_temps)
        if (
            len(set(fpa_claim_temps_exact_K)) > 1
            or (
                fpa_dark_temps_exact_K
                and (
                    any(t is None for t in fpa_dark_temps_exact_K)
                    or len({t for t in fpa_dark_temps_exact_K if t is not None}) > 1
                    or (
                        fpa_claim_temps_exact_K
                        and any(td != tc for td in fpa_dark_temps_exact_K if td is not None for tc in fpa_claim_temps_exact_K)
                    )
                    or (not fpa_claim_temps_exact_K)
                )
            )
        ):
            dark_current_entries.append(
                {
                    "scope": "ambiguous",
                    "affirmative": False,
                    "j_dark_A_cm2": None,
                    "biases_V": [],
                    "ambiguous": True,
                }
            )

    for raw_sent in sentences:
        sent_norm = _normalize_separators(raw_sent.strip())
        if not sent_norm:
            continue
        # Establish mixed-device ownership ambiguity OR explicit FPA exclusion/retraction on the UNSPLIT
        # sentence before any clause (;, however, whereas, while) or observable (and, ,) splitting!
        sent_has_fpa = bool(re.search(_FPA_TOKEN_PAT, sent_norm, re.IGNORECASE))
        sent_has_dark = bool(_DARK_OBS_RE.search(sent_norm) or _DARK_VAL_RE.search(sent_norm))
        sent_fpa_excluded = bool(_FPA_EXCLUSION_RE.search(sent_norm))
        sent_uncertain_owner = bool(_OWNERSHIP_UNCERTAINTY_OR_REASSIGN_RE.search(sent_norm))
        sent_mixed_device = bool(
            sent_fpa_excluded
            or (
                sent_has_fpa
                and (
                    re.search(r"\bsingle[-\s]*pixel\b", sent_norm, re.IGNORECASE)
                    or _OTHER_DEVICE_SCOPE_RE.search(sent_norm)
                )
            )
            or (
                sent_has_dark
                and (sent_has_fpa or _SELECTED_DARK_RE.search(sent_norm))
                and (
                    sent_uncertain_owner
                    or (
                        bool(re.search(r";|\b(?:however|whereas|while|although|though|but)\b", sent_norm, re.IGNORECASE))
                        and bool(_DARK_NEGATED_RE.search(sent_norm))
                    )
                )
            )
        )
        # Document-wide non-adjacent FPA dark-current retraction guard (e.g., an intervening EQE/D* sentence
        # followed by "Note that the 500 mV dark current / latter value was not measured for the FPA." —
        # fires even when the same sentence mentions EQE/D* in an aside like "consistent with the EQE datum"!).
        if (
            is_fpa_primary_claim
            and (sent_fpa_excluded or sent_uncertain_owner)
            and not _BENIGN_FPA_META_CL_RE.match(sent_norm)
        ):
            sent_veto_vals = _dedup_dark_values(
                [
                    v for v in (_parse_dark_current_match_A_cm2(m) for m in _DARK_VAL_RE.finditer(sent_norm))
                    if v is not None
                ]
            )
            dark_current_entries.append(
                {
                    "scope": "ambiguous",
                    "affirmative": False,
                    "j_dark_A_cm2": None,
                    "veto_j_dark_values_A_cm2": sent_veto_vals,
                    "biases_V": _extract_voltage_tokens_V(sent_norm),
                    "ambiguous": True,
                }
            )
            if not sent_has_dark and not _EQE_OBS_RE.search(sent_norm) and not _DSTAR_OBS_RE.search(sent_norm):
                continue
        elif (
            sent_fpa_excluded
            and not sent_has_dark
            and not _EQE_OBS_RE.search(sent_norm)
            and not _DSTAR_OBS_RE.search(sent_norm)
        ):
            dark_current_entries.append(
                {
                    "scope": "ambiguous",
                    "affirmative": False,
                    "j_dark_A_cm2": None,
                    "biases_V": _extract_voltage_tokens_V(sent_norm),
                    "ambiguous": True,
                }
            )
            continue
        sub_clauses = re.split(
            r";+|\b(?:however|whereas|while|although|though)\b",
            raw_sent,
            flags=re.IGNORECASE,
        )
        for raw_cl in sub_clauses:
            cl = _normalize_separators(raw_cl.strip())
            if not cl:
                continue
            # Do not let a secondary PbS-LDP validation substudy sentence pollute primary device biases
            if _SECONDARY_PBS_SUBSTUDY_RE.search(cl):
                continue
            v_list = _extract_voltage_tokens_V(cl)
            has_dark_cl = bool(_DARK_OBS_RE.search(cl) or _DARK_VAL_RE.search(cl))
            has_eqe_cl = bool(_EQE_OBS_RE.search(cl))
            has_dstar_cl = bool(_DSTAR_OBS_RE.search(cl)) or (
                bool(_SPECTRA_ONLY_RE.search(cl)) and not has_eqe_cl and not has_dark_cl
            )
            # Per-clause FPA retraction / ownership uncertainty / reassignment guard:
            # catches semicolon/whereas/while compounds ("The reported current value was not measured for the FPA;
            # the EQE datum is unaffected") AND non-dark reassignment sentences ("The aforementioned number now
            # resides with the auxiliary diode" / "Ownership of that reading was transferred to the bench photodiode")!
            if (
                is_fpa_primary_claim
                and not has_dark_cl
                and not has_eqe_cl
                and not has_dstar_cl
                and (
                    _FPA_EXCLUSION_RE.search(cl)
                    or _OWNERSHIP_UNCERTAINTY_OR_REASSIGN_RE.search(cl)
                    or (
                        not _BENIGN_FPA_META_CL_RE.match(cl)
                        and (
                            _OTHER_DEVICE_SCOPE_RE.search(cl)
                            or re.search(
                                r"\b(?:coupon|substrate|witness|(?:photo)?diodes?|single[-\s]*pixel|bench|auxiliary|comparator|surrogate|chips?|pixels?)\b",
                                cl,
                                re.IGNORECASE,
                            )
                        )
                    )
                )
            ):
                dark_current_entries.append(
                    {
                        "scope": "ambiguous",
                        "affirmative": False,
                        "j_dark_A_cm2": None,
                        "biases_V": [float(v) for v in v_list],
                        "ambiguous": True,
                    }
                )
                continue
            if not v_list and not has_dark_cl and not (is_fpa_primary_claim and (has_eqe_cl or has_dstar_cl)):
                continue

            cl_lc = cl.lower()
            cl_has_fpa_pat = bool(re.search(_FPA_TOKEN_PAT, cl, re.IGNORECASE))
            is_single_pixel_only = bool(re.search(r"\bsingle[-\s]*pixel\b", cl_lc)) and not cl_has_fpa_pat
            is_other_device = bool(_OTHER_DEVICE_SCOPE_RE.search(cl))
            is_fpa_cl = cl_has_fpa_pat and not sent_fpa_excluded

            n_obs_classes = int(has_dark_cl) + int(has_eqe_cl) + int(has_dstar_cl)

            if n_obs_classes == 0:
                if is_fpa_primary_claim and v_list and not is_fpa_cl:
                    dark_current_entries.append(
                        {
                            "scope": "single_pixel" if is_single_pixel_only else "other_device",
                            "affirmative": True,
                            "j_dark_A_cm2": None,
                            "biases_V": [float(v) for v in v_list],
                            "ambiguous": False,
                        }
                    )
                elif v_list and not (is_fpa_primary_claim and (is_single_pixel_only or is_other_device)):
                    _append_unique_voltages(general_biases, v_list)
                continue

            _CHILD_SLOT_RE = re.compile(r"\x04CHILD_(\d+)\x04")

            def _chunk_has_obs(text_chunk: str) -> bool:
                return bool(
                    _DARK_OBS_RE.search(text_chunk)
                    or _DARK_VAL_RE.search(text_chunk)
                    or _EQE_OBS_RE.search(text_chunk)
                    or _DSTAR_OBS_RE.search(text_chunk)
                    or _SPECTRA_ONLY_RE.search(text_chunk)
                    or _CHILD_SLOT_RE.search(text_chunk)
                )

            def _extract_top_level_obs_parens(src: str) -> Tuple[str, List[str]]:
                """Lift every top-level balanced '(...)' containing an observable BEFORE any lead/split scan.

                Leaves an explicit positional placeholder '\x04CHILD_<k>\x04' in depth0_skeleton_text so
                subsequent conjunct qualifiers (e.g. 'and, for the FPA, EQE is 25%') can NEVER back-propagate
                into the enclosing lead or onto an earlier child!
                """
                out_parts: List[str] = []
                children: List[str] = []
                i_c = 0
                n_c = len(src)
                while i_c < n_c:
                    if src[i_c] == "(":
                        depth = 1
                        j_c = i_c + 1
                        while j_c < n_c and depth > 0:
                            if src[j_c] == "(":
                                depth += 1
                            elif src[j_c] == ")":
                                depth -= 1
                            j_c += 1
                        if depth == 0:
                            inner = src[i_c + 1 : j_c - 1].strip()
                            if _chunk_has_obs(inner):
                                child_idx = len(children)
                                children.append(inner)
                                out_parts.append(f" \x04CHILD_{child_idx}\x04 ")
                            else:
                                out_parts.append(src[i_c:j_c])
                            i_c = j_c
                            continue
                    out_parts.append(src[i_c])
                    i_c += 1
                return "".join(out_parts), children

            cl_unbalanced_parens = is_fpa_primary_claim and (
                not _has_balanced_parens(raw_sent) or not _has_balanced_parens(cl)
            )
            if cl_unbalanced_parens:
                is_fpa_cl = False

            _cl_has_obs_paren = bool(_extract_top_level_obs_parens(cl)[1])
            _cl_obs_token_count = (
                len(list(_EQE_OBS_RE.finditer(cl))) + len(list(_DSTAR_OBS_RE.finditer(cl)))
            )

            _cl_eqe_fpa_start = len(fpa_eqe_entries)
            _cl_eqe_non_fpa_start = len(non_fpa_eqe_entries)

            def _record_unclaimed_clause_pcts() -> None:
                """Fail-closed conservation invariant: track exact multiplicity of '%' occurrences in active FPA clauses."""
                if (
                    not is_fpa_primary_claim
                    or _BENIGN_FPA_META_CL_RE.match(cl)
                    or sent_fpa_excluded
                    or sent_uncertain_owner
                    or cl_unbalanced_parens
                ):
                    return
                cl_pct_vals = [
                    v
                    for v in (_parse_eqe_match_exact_pct(m) for m in _EQE_VAL_RE.finditer(cl))
                    if v is not None
                ]
                if not cl_pct_vals:
                    return
                from collections import Counter

                cl_counts = Counter(cl_pct_vals)
                rec_counts: Counter[Fraction] = Counter()
                for e in fpa_eqe_entries[_cl_eqe_fpa_start:]:
                    ev = e.get("eqe_exact_pct")
                    if ev is not None:
                        rec_counts[ev] += 1
                for e in non_fpa_eqe_entries[_cl_eqe_non_fpa_start:]:
                    ev = e.get("eqe_exact_pct")
                    if ev is not None:
                        rec_counts[ev] += 1
                for pct_v, need_n in cl_counts.items():
                    deficit = need_n - rec_counts.get(pct_v, 0)
                    for _ in range(max(0, deficit)):
                        non_fpa_eqe_entries.append(
                            {
                                "scope": "ambiguous",
                                "affirmative": True,
                                "eqe_exact_pct": pct_v,
                                "biases_exact_V": [],
                                "biases_V": [],
                                "ambiguous": True,
                            }
                        )

            if n_obs_classes == 1 and not (
                is_fpa_primary_claim and not has_dark_cl and (_cl_has_obs_paren or _cl_obs_token_count >= 2)
            ):
                _assign_segment_voltages(
                    cl,
                    v_list,
                    clause_is_fpa=is_fpa_cl,
                    clause_is_single_pixel_only=is_single_pixel_only,
                    clause_is_other_device=is_other_device,
                    sentence_mixed_device=sent_mixed_device,
                    sentence_excluded_or_uncertain=(
                        sent_fpa_excluded or sent_uncertain_owner or cl_unbalanced_parens
                    ),
                )
                _record_unclaimed_clause_pcts()
                continue

            def _resolve_device_scope_label(text_chunk: str) -> Optional[str]:
                t_norm = _normalize_separators(text_chunk)
                has_sp = bool(re.search(r"\bsingle[-\s]*pixel\b", t_norm, re.IGNORECASE))
                has_other = bool(_OTHER_DEVICE_SCOPE_RE.search(t_norm))
                has_fpa = bool(re.search(_FPA_TOKEN_PAT, t_norm, re.IGNORECASE))
                if has_fpa and (has_sp or has_other):
                    return "ambiguous"
                if has_sp:
                    return "single_pixel"
                if has_other:
                    return "other_device"
                if has_fpa:
                    return "fpa"
                return None

            def _is_forward_qualifier_piece(text_chunk: str) -> bool:
                """Return True if a non-observable modifier piece introduces a new scoped/conditioned observable."""
                t_strip = text_chunk.strip()
                if not t_strip:
                    return False
                if _resolve_device_scope_label(t_strip) is not None:
                    return True
                if (
                    _FPA_EXCLUSION_RE.search(t_strip)
                    or _OWNERSHIP_UNCERTAINTY_OR_REASSIGN_RE.search(t_strip)
                    or _DARK_NEGATED_RE.search(t_strip)
                ):
                    return True
                return bool(
                    re.match(
                        r"^(?:for|at|in|on|under|above|below|over|beyond|between|from|within|outside|"
                        r"except|excluding|unlike|not|never|with|without)\b",
                        t_strip,
                        re.IGNORECASE,
                    )
                )

            _PREDICATE_VERB_RE = re.compile(
                r"\b(?:is|was|are|were|reaches?|reaching|equals?|reports?|reported|"
                r"shows?|showed|shown|measured|exhibits?|exhibited|achieves?|achieved|"
                r"yields?|yielded|gives?|gave|has|have|had)\b|[=:]",
                re.IGNORECASE,
            )
            _PLURAL_SHARED_PRED_RE = re.compile(r"\b(?:are|were)\b", re.IGNORECASE)

            def _has_measurement_value(text_chunk: str) -> bool:
                """True if text_chunk contains an observable measurement value (ignoring operating-point numerals like '500 mV')."""
                return bool(
                    _DARK_VAL_RE.search(text_chunk)
                    or _DSTAR_VAL_RE.search(text_chunk)
                    or _EQE_VAL_RE.search(text_chunk)
                )

            def _is_valueless_subject_text(text_chunk: str) -> bool:
                """True for a verbless, measurement-value-free subject chunk (may carry local point biases like 'at 500 mV' or '(500 mV)')."""
                if _has_measurement_value(text_chunk):
                    return False
                if _PREDICATE_VERB_RE.search(text_chunk):
                    return False
                return True

            def _is_bare_coord_np(seg_text: str) -> bool:
                """True ONLY for a valueless, verbless, digit-free bare observable noun phrase at the current span depth."""
                if _CHILD_SLOT_RE.search(seg_text):
                    return False
                if re.search(r"[0-9]", seg_text):
                    return False
                if _PREDICATE_VERB_RE.search(seg_text):
                    return False
                return True

            def _parse_scoped_span(
                span_text: str,
                *,
                enclosing_scope: Optional[str],
                enclosing_excluded: bool,
                enclosing_v: Sequence[float],
                enclosing_exact: Sequence[Fraction],
                enclosing_bound: bool,
                is_root: bool,
                inherited_predicate_tail: Optional[str] = None,
                enclosing_sibling_has_voltage: bool = False,
                enclosing_direct_scope: Optional[str] = None,
            ) -> None:
                # Step 1 (DEPTH-PURE, ORDER-PRESERVING): lift balanced observable child parentheticals
                # while keeping positional '\x04CHILD_<k>\x04' placeholders so later conjuncts can NEVER
                # back-propagate their device qualifiers into this depth's lead or onto earlier children!
                own_text, child_parens = _extract_top_level_obs_parens(span_text)

                # Step 2: compute THIS depth's pre-observable lead strictly from own_text tokens BEFORE
                # the first observable OR child placeholder at this depth.
                leading_shared_v: List[float] = list(enclosing_v)
                leading_shared_exact: List[Fraction] = list(enclosing_exact)
                leading_shared_has_bound = bool(enclosing_bound)
                leading_context_chunks: List[str] = []

                obs_starts = [
                    m.start()
                    for rx in (
                        _DARK_OBS_RE,
                        _DARK_VAL_RE,
                        _EQE_OBS_RE,
                        _DSTAR_OBS_RE,
                        _SPECTRA_ONLY_RE,
                        _CHILD_SLOT_RE,
                    )
                    for m in (rx.search(own_text),)
                    if m is not None
                ]
                span_for_split = own_text
                if obs_starts:
                    first_obs_pos = min(obs_starts)
                    lead_prefix = own_text[:first_obs_pos]
                    lead_v_matches = list(_VOLTAGE_TOKEN_RE.finditer(_normalize_minus(lead_prefix)))
                    lead_zb_matches = list(re.finditer(r"\bzero[- ]bias\b", _normalize_minus(lead_prefix), re.IGNORECASE))
                    lead_ends = [m.end() for m in lead_v_matches] + [m.end() for m in lead_zb_matches]
                    if lead_ends:
                        cut_pos = max(lead_ends)
                        lead_cond = lead_prefix[:cut_pos].strip(" ,")
                        if lead_cond:
                            leading_context_chunks.append(lead_cond)
                            _append_unique_voltages(leading_shared_v, _extract_voltage_tokens_V(lead_cond))
                            p_ex, p_np = _extract_point_voltages_exact_V(lead_cond)
                            for vx in p_ex:
                                if vx not in leading_shared_exact:
                                    leading_shared_exact.append(vx)
                            if p_np or _has_fpa_bound_or_range(lead_cond):
                                leading_shared_has_bound = True
                        span_for_split = own_text[cut_pos:].lstrip(" ,")

                # Step 3: split span_for_split (guaranteed free of child inner text, keeping child slots!)
                # on spaced dashes, then Level-1 conjunctions, then Level-2 commas.
                obs_segments: List[str] = []
                if span_for_split.strip(" ,"):
                    cl_for_conj = re.sub(
                        r"(?<!\bp)\s+-\s+(?!n\b|[0-9]*\s*(?:m?v|um|nm|%))",
                        " , and ",
                        span_for_split,
                        flags=re.IGNORECASE,
                    )
                    raw_conjuncts = [
                        c.strip(" ,")
                        for c in re.split(
                            r"\s*(?:,\s*)?\b(?:and|while|whereas|but|yet)\b(?:\s*,)?\s*",
                            cl_for_conj,
                            flags=re.IGNORECASE,
                        )
                        if c.strip(" ,")
                    ]
                    conj_has_obs = [_chunk_has_obs(c) for c in raw_conjuncts]
                    pending_conj_prefixes: List[str] = []

                    for c_idx, conj in enumerate(raw_conjuncts):
                        has_later_obs_conj = any(conj_has_obs[c_idx + 1 :])
                        if not conj_has_obs[c_idx]:
                            if not obs_segments:
                                leading_context_chunks.append(conj)
                                _append_unique_voltages(leading_shared_v, _extract_voltage_tokens_V(conj))
                                p_ex, p_np = _extract_point_voltages_exact_V(conj)
                                for vx in p_ex:
                                    if vx not in leading_shared_exact:
                                        leading_shared_exact.append(vx)
                                if p_np or _has_fpa_bound_or_range(conj):
                                    leading_shared_has_bound = True
                            elif has_later_obs_conj and _is_forward_qualifier_piece(conj):
                                pending_conj_prefixes.append(conj)
                            else:
                                obs_segments[-1] = obs_segments[-1] + " and " + conj
                            continue

                        comma_pieces = [p.strip() for p in conj.split(",") if p.strip()]
                        piece_has_obs = [_chunk_has_obs(p) for p in comma_pieces]
                        conj_obs_emitted = False
                        pending_local_prefixes: List[str] = list(pending_conj_prefixes)
                        pending_conj_prefixes.clear()

                        for p_idx, piece in enumerate(comma_pieces):
                            if piece_has_obs[p_idx]:
                                if pending_local_prefixes:
                                    seg_full = ", ".join(pending_local_prefixes) + ", " + piece
                                    pending_local_prefixes.clear()
                                else:
                                    seg_full = piece
                                obs_segments.append(seg_full)
                                conj_obs_emitted = True
                            elif not obs_segments and not conj_obs_emitted and not pending_local_prefixes:
                                leading_context_chunks.append(piece)
                                _append_unique_voltages(leading_shared_v, _extract_voltage_tokens_V(piece))
                                p_ex, p_np = _extract_point_voltages_exact_V(piece)
                                for vx in p_ex:
                                    if vx not in leading_shared_exact:
                                        leading_shared_exact.append(vx)
                                if p_np or _has_fpa_bound_or_range(piece):
                                    leading_shared_has_bound = True
                            elif not conj_obs_emitted:
                                pending_local_prefixes.append(piece)
                            elif any(piece_has_obs[p_idx + 1 :]) and _is_forward_qualifier_piece(piece):
                                pending_local_prefixes.append(piece)
                            else:
                                obs_segments[-1] = obs_segments[-1] + ", " + piece

                        if pending_local_prefixes:
                            if obs_segments:
                                obs_segments[-1] = obs_segments[-1] + ", " + ", ".join(pending_local_prefixes)
                            else:
                                for p_rem in pending_local_prefixes:
                                    leading_context_chunks.append(p_rem)

                leading_context_text = " ".join(leading_context_chunks)
                local_lead_scope = _resolve_device_scope_label(leading_context_text) if leading_context_text else None
                local_lead_excluded = bool(
                    leading_context_text
                    and (
                        _FPA_EXCLUSION_RE.search(leading_context_text)
                        or _OWNERSHIP_UNCERTAINTY_OR_REASSIGN_RE.search(leading_context_text)
                        or _DARK_NEGATED_RE.search(leading_context_text)
                    )
                )
                eff_span_excluded = bool(
                    enclosing_excluded
                    or local_lead_excluded
                    or (is_fpa_primary_claim and not _has_balanced_parens(span_text))
                )

                # Separate child placeholders from real observable text per segment while preserving exact order!
                seg_clean_texts: List[str] = []
                seg_child_ids: List[List[int]] = []
                for seg_raw in obs_segments:
                    cids = [int(m.group(1)) for m in _CHILD_SLOT_RE.finditer(seg_raw)]
                    cleaned = re.sub(r"\s+", " ", _CHILD_SLOT_RE.sub(" ", seg_raw)).strip(" ,")
                    seg_clean_texts.append(cleaned)
                    seg_child_ids.append(cids)

                # Inside a non-root parenthetical, if any segment explicitly introduces a non-FPA scope and the
                # parenthetical itself had no explicit lead, prevent bare siblings inside that parenthetical from
                # silently inheriting an outer 'fpa' scope.
                span_has_non_fpa = any(
                    _resolve_device_scope_label(seg_t) in ("single_pixel", "other_device", "ambiguous")
                    for seg_t in seg_clean_texts
                    if seg_t
                )
                eff_direct_scope: Optional[str] = enclosing_direct_scope
                if (
                    is_fpa_primary_claim
                    and eff_direct_scope is not None
                    and local_lead_scope is not None
                    and local_lead_scope != eff_direct_scope
                ):
                    eff_direct_scope = "ambiguous"
                if is_fpa_primary_claim and eff_direct_scope == "ambiguous":
                    eff_span_lead_scope: Optional[str] = "ambiguous"
                elif local_lead_scope is not None:
                    eff_span_lead_scope = local_lead_scope
                elif (not is_root) and span_has_non_fpa:
                    eff_span_lead_scope = "ambiguous"
                else:
                    eff_span_lead_scope = enclosing_scope

                # Identify real (non-empty observable) segments vs child-slot-only segments
                seg_has_real_obs = [
                    bool(
                        _DARK_OBS_RE.search(st)
                        or _DARK_VAL_RE.search(st)
                        or _EQE_OBS_RE.search(st)
                        or _DSTAR_OBS_RE.search(st)
                        or _SPECTRA_ONLY_RE.search(st)
                    )
                    for st in seg_clean_texts
                ]
                seg_is_bare_np = [
                    seg_has_real_obs[i] and _is_bare_coord_np(seg_clean_texts[i])
                    for i in range(len(obs_segments))
                ]
                seg_is_valueless_subj = [
                    (
                        seg_has_real_obs[i]
                        and not seg_child_ids[i]
                        and _is_valueless_subject_text(seg_clean_texts[i])
                    )
                    or (
                        not seg_has_real_obs[i]
                        and len(seg_child_ids[i]) == 1
                        and _is_valueless_subject_text(seg_clean_texts[i])
                        and _is_valueless_subject_text(child_parens[seg_child_ids[i][0]])
                    )
                    for i in range(len(obs_segments))
                ]

                # Precompute shared plural predicate tails for contiguous valueless observable subject chains
                # (handling bare NPs, point-qualified subjects like 'FPA EQE at 500 mV' / 'FPA EQE (500 mV)',
                # parenthesized subjects like '(EQE)' / '(FPA EQE)' / '(Single-pixel EQE)', and parenthesized
                # predicate hosts like '(FPA EQE) and (FPA D*) are 10% and 3e10 Jones at 500 mV').
                seg_plural_tail: List[Optional[str]] = [None] * len(obs_segments)
                seg_child_after_override: List[Optional[str]] = [None] * len(obs_segments)
                seg_is_plural_host_with_eqe_subj: List[bool] = [False] * len(obs_segments)
                for k_pl in range(len(obs_segments)):
                    if seg_has_real_obs[k_pl]:
                        m_pl = _PLURAL_SHARED_PRED_RE.search(seg_clean_texts[k_pl])
                        if not m_pl:
                            continue
                        tail_txt = seg_clean_texts[k_pl][m_pl.start() :]
                        j_np = k_pl - 1
                        while j_np >= 0 and seg_is_valueless_subj[j_np]:
                            seg_plural_tail[j_np] = tail_txt
                            if _EQE_OBS_RE.search(seg_clean_texts[j_np]) or any(
                                _EQE_OBS_RE.search(child_parens[c]) for c in seg_child_ids[j_np]
                            ):
                                seg_is_plural_host_with_eqe_subj[k_pl] = True
                            j_np -= 1
                    elif len(seg_child_ids[k_pl]) == 1:
                        c0 = seg_child_ids[k_pl][0]
                        if not _is_valueless_subject_text(child_parens[c0]):
                            continue
                        sp_k = _CHILD_SLOT_RE.split(obs_segments[k_pl])
                        aft_k = sp_k[2].strip(" ,") if len(sp_k) >= 3 else ""
                        if not aft_k:
                            continue
                        m_pl = _PLURAL_SHARED_PRED_RE.search(aft_k)
                        if m_pl:
                            tail_txt = aft_k[m_pl.start() :]
                            seg_plural_tail[k_pl] = tail_txt
                            seg_child_after_override[k_pl] = aft_k[: m_pl.start()].strip(" ,")
                            j_np = k_pl - 1
                            while j_np >= 0 and seg_is_valueless_subj[j_np]:
                                seg_plural_tail[j_np] = tail_txt
                                if _EQE_OBS_RE.search(seg_clean_texts[j_np]) or any(
                                    _EQE_OBS_RE.search(child_parens[c]) for c in seg_child_ids[j_np]
                                ):
                                    seg_is_plural_host_with_eqe_subj[k_pl] = True
                                j_np -= 1
                        else:
                            m_pr = _PREDICATE_VERB_RE.search(aft_k)
                            if m_pr:
                                seg_plural_tail[k_pl] = aft_k[m_pr.start() :]
                                seg_child_after_override[k_pl] = aft_k[: m_pr.start()].strip(" ,")
                            elif _has_measurement_value(aft_k):
                                seg_plural_tail[k_pl] = aft_k
                                seg_child_after_override[k_pl] = ""

                # Propagate an enclosing predicate tail down to nested valueless subjects (e.g. '(EQE)',
                # '((FPA EQE at 500 mV))', or '(EQE and D*) are 10% and 3e10 Jones').
                if (
                    inherited_predicate_tail is not None
                    and obs_segments
                    and all(seg_is_valueless_subj)
                    and (len(obs_segments) == 1 or bool(_PLURAL_SHARED_PRED_RE.search(inherited_predicate_tail)))
                ):
                    for idx_inh in range(len(obs_segments)):
                        if seg_plural_tail[idx_inh] is None:
                            seg_plural_tail[idx_inh] = inherited_predicate_tail

                seg_v_lists = [_extract_voltage_tokens_V(st) for st in seg_clean_texts]
                seg_exact_info = [_extract_point_voltages_exact_V(st) for st in seg_clean_texts]
                seg_exact_lists = [info[0] for info in seg_exact_info]
                seg_bound_flags = [
                    info[1] or _has_fpa_bound_or_range(st)
                    for st, info in zip(seg_clean_texts, seg_exact_info)
                ]
                seg_has_any_voltage = [
                    bool(
                        seg_v_lists[i]
                        or seg_exact_lists[i]
                        or seg_bound_flags[i]
                        or any(
                            _extract_voltage_tokens_V(child_parens[c])
                            or _has_fpa_bound_or_range(child_parens[c])
                            for c in seg_child_ids[i]
                        )
                    )
                    for i in range(len(obs_segments))
                ]
                np_coord_scope: Optional[str] = None
                first_real_obs_idx = next((i for i, flag in enumerate(seg_has_real_obs) if flag), -1)
                visited_children: set[int] = set()

                for idx_s in range(len(obs_segments)):
                    seg = seg_clean_texts[idx_s]
                    cids = seg_child_ids[idx_s]

                    if seg_has_real_obs[idx_s]:
                        own_scope = _resolve_device_scope_label(seg)
                        seg_obs_class_count = (
                            int(bool(_DARK_OBS_RE.search(seg) or _DARK_VAL_RE.search(seg)))
                            + int(bool(_EQE_OBS_RE.search(seg)))
                            + int(bool(_DSTAR_OBS_RE.search(seg)))
                        )
                        if is_fpa_primary_claim and seg_obs_class_count >= 2 and own_scope is not None:
                            eff_scope: Optional[str] = "ambiguous"
                        elif is_fpa_primary_claim and eff_direct_scope == "ambiguous":
                            eff_scope = "ambiguous"
                        elif (
                            is_fpa_primary_claim
                            and eff_direct_scope is not None
                            and own_scope is not None
                            and own_scope != eff_direct_scope
                        ):
                            eff_scope = "ambiguous"
                        elif (
                            idx_s == first_real_obs_idx
                            and local_lead_scope is not None
                            and own_scope is not None
                            and own_scope != local_lead_scope
                        ):
                            eff_scope = "ambiguous"
                        elif own_scope is not None:
                            eff_scope = own_scope
                        elif (
                            idx_s > 0
                            and local_lead_scope is None
                            and seg_is_bare_np[idx_s - 1]
                            and np_coord_scope is not None
                            and bool(_PLURAL_SHARED_PRED_RE.search(seg))
                        ):
                            eff_scope = np_coord_scope
                        else:
                            eff_scope = eff_span_lead_scope
                        np_coord_scope = eff_scope if seg_is_bare_np[idx_s] else None

                        seg_excluded = bool(
                            _FPA_EXCLUSION_RE.search(seg)
                            or _OWNERSHIP_UNCERTAINTY_OR_REASSIGN_RE.search(seg)
                            or eff_span_excluded
                        )
                        if is_fpa_primary_claim:
                            seg_clause_is_fpa = (
                                (eff_scope == "fpa")
                                and not sent_fpa_excluded
                                and not seg_excluded
                            )
                            seg_clause_is_sp = eff_scope == "single_pixel"
                            seg_clause_is_other = eff_scope == "other_device"
                        else:
                            seg_clause_is_fpa = is_fpa_cl
                            seg_clause_is_sp = is_single_pixel_only
                            seg_clause_is_other = is_other_device

                        # If this is a valueless observable subject in a plural predicate chain (or nested
                        # inside a parenthesized subject), attach ONLY the shared predicate tail ('are 10%
                        # and 3e10 Jones [at 500 mV]') while preserving this subject's own local point bias!
                        seg_for_assign = seg
                        sv = list(seg_v_lists[idx_s])
                        inh_exact: List[Fraction] = list(leading_shared_exact)
                        inh_bound = bool(leading_shared_has_bound)
                        inh_ambig_bias = bool(is_fpa_primary_claim and eff_scope == "ambiguous")
                        if seg_plural_tail[idx_s] is not None:
                            tail_s = seg_plural_tail[idx_s]
                            seg_for_assign = f"{seg} {tail_s}"
                            tail_v = _extract_voltage_tokens_V(tail_s)
                            _, tail_np = _extract_point_voltages_exact_V(tail_s)
                            if tail_v:
                                _append_unique_voltages(sv, tail_v)
                            if tail_np or _has_fpa_bound_or_range(tail_s):
                                inh_bound = True
                        other_sib_has_v = bool(
                            enclosing_sibling_has_voltage
                            or any(
                                (i != idx_s) and seg_has_any_voltage[i]
                                for i in range(len(obs_segments))
                            )
                            or any(
                                _extract_voltage_tokens_V(child_parens[c])
                                or _has_fpa_bound_or_range(child_parens[c])
                                for c in cids
                            )
                        )
                        if not sv:
                            if leading_shared_v or leading_shared_exact:
                                sv = list(leading_shared_v)
                            elif is_fpa_primary_claim and other_sib_has_v and seg_clause_is_fpa:
                                inh_ambig_bias = True

                        _assign_segment_voltages(
                            seg_for_assign,
                            sv,
                            clause_is_fpa=seg_clause_is_fpa,
                            clause_is_single_pixel_only=seg_clause_is_sp,
                            clause_is_other_device=seg_clause_is_other,
                            sentence_mixed_device=sent_mixed_device,
                            sentence_excluded_or_uncertain=(
                                sent_fpa_excluded or sent_uncertain_owner or seg_excluded
                            ),
                            inherited_exact_voltages=inh_exact,
                            inherited_has_bound=inh_bound,
                            inherited_ambiguous_bias=inh_ambig_bias,
                        )
                        # Per-segment unowned-% guard: if a non-EQE segment itself (before plural tail attachment)
                        # contains a '%' value and is NOT a plural host serving a preceding EQE subject, flag it
                        # directly as ambiguous so an unrelated comparator's '%' elsewhere can NEVER mask it!
                        if (
                            is_fpa_primary_claim
                            and not _EQE_OBS_RE.search(seg)
                            and not seg_is_plural_host_with_eqe_subj[idx_s]
                            and not (sent_fpa_excluded or sent_uncertain_owner or seg_excluded)
                            and not _BENIGN_FPA_META_CL_RE.match(seg)
                        ):
                            for m_stray_pct in _EQE_VAL_RE.finditer(seg):
                                stray_v = _parse_eqe_match_exact_pct(m_stray_pct)
                                if stray_v is not None:
                                    non_fpa_eqe_entries.append(
                                        {
                                            "scope": "ambiguous",
                                            "affirmative": True,
                                            "eqe_exact_pct": stray_v,
                                            "biases_exact_V": [],
                                            "biases_V": [],
                                            "ambiguous": True,
                                        }
                                    )
                    else:
                        np_coord_scope = None
                        if (
                            is_fpa_primary_claim
                            and seg_plural_tail[idx_s] is None
                            and not (sent_fpa_excluded or sent_uncertain_owner or eff_span_excluded)
                            and not _BENIGN_FPA_META_CL_RE.match(seg)
                        ):
                            for m_stray_pct in _EQE_VAL_RE.finditer(seg):
                                stray_v = _parse_eqe_match_exact_pct(m_stray_pct)
                                if stray_v is not None:
                                    non_fpa_eqe_entries.append(
                                        {
                                            "scope": "ambiguous",
                                            "affirmative": True,
                                            "eqe_exact_pct": stray_v,
                                            "biases_exact_V": [],
                                            "biases_V": [],
                                            "ambiguous": True,
                                        }
                                    )

                    # Recurse into each child parenthetical attached at THIS segment's boundary in exact
                    # left-to-right positional order so an intervening qualifier between two unseparated
                    # children (e.g. '(D* is 3e10 Jones) for the FPA (EQE is 25%)') can NEVER back-propagate
                    # onto the earlier child or grant affirmative ownership across an unseparated boundary!
                    if cids:
                        seg_raw_cur = obs_segments[idx_s]
                        slot_parts = _CHILD_SLOT_RE.split(seg_raw_cur)
                        # slot_parts = [text_before_c0, cid0_str, text_between_c0_c1, cid1_str, ..., text_after_last]
                        for m_idx, cid in enumerate(cids):
                            before_txt = slot_parts[2 * m_idx].strip(" ,")
                            after_txt = slot_parts[2 * m_idx + 2].strip(" ,")
                            if (
                                len(cids) == 1
                                and not seg_has_real_obs[idx_s]
                                and seg_child_after_override[idx_s] is not None
                            ):
                                after_txt = seg_child_after_override[idx_s]
                            child_enc_scope = eff_span_lead_scope
                            child_direct_scope = eff_direct_scope
                            if (
                                idx_s == 0
                                and m_idx == 0
                                and not _chunk_has_obs(before_txt)
                                and local_lead_scope is not None
                            ):
                                if child_direct_scope is not None and local_lead_scope != child_direct_scope:
                                    child_direct_scope = "ambiguous"
                                else:
                                    child_direct_scope = local_lead_scope
                            child_enc_excl = eff_span_excluded
                            child_enc_v = list(leading_shared_v)
                            child_enc_exact = list(leading_shared_exact)
                            child_enc_bound = bool(leading_shared_has_bound)
                            child_pred_tail = (
                                seg_plural_tail[idx_s]
                                if (len(cids) == 1 and not seg_has_real_obs[idx_s])
                                else None
                            )

                            # Text strictly BEFORE this child slot scopes this child ONLY if it is a pure
                            # qualifier (not a parent real observable) and NOT sandwiched after a prior child!
                            if m_idx == 0 and before_txt and not _chunk_has_obs(before_txt):
                                slot_sc = _resolve_device_scope_label(before_txt)
                                if slot_sc is not None:
                                    child_enc_scope = slot_sc
                                    if child_direct_scope is not None and slot_sc != child_direct_scope:
                                        child_direct_scope = "ambiguous"
                                    else:
                                        child_direct_scope = slot_sc
                                if (
                                    _FPA_EXCLUSION_RE.search(before_txt)
                                    or _OWNERSHIP_UNCERTAINTY_OR_REASSIGN_RE.search(before_txt)
                                    or _DARK_NEGATED_RE.search(before_txt)
                                ):
                                    child_enc_excl = True
                                _append_unique_voltages(child_enc_v, _extract_voltage_tokens_V(before_txt))
                                s_ex, s_np = _extract_point_voltages_exact_V(before_txt)
                                for vx in s_ex:
                                    if vx not in child_enc_exact:
                                        child_enc_exact.append(vx)
                                if s_np or _has_fpa_bound_or_range(before_txt):
                                    child_enc_bound = True
                            elif m_idx > 0 and before_txt:
                                # Unseparated qualifier sandwiched between child m_idx-1 and child m_idx
                                # (even if an unparenthesized observable also appears in the same segment!):
                                # ownership is syntactically ambiguous without a comma/conjunction -> fail closed!
                                if (
                                    _resolve_device_scope_label(before_txt) is not None
                                    or _FPA_EXCLUSION_RE.search(before_txt)
                                    or _OWNERSHIP_UNCERTAINTY_OR_REASSIGN_RE.search(before_txt)
                                    or _DARK_NEGATED_RE.search(before_txt)
                                    or _extract_voltage_tokens_V(before_txt)
                                    or _has_fpa_bound_or_range(before_txt)
                                ):
                                    child_enc_scope = "ambiguous"
                                    child_direct_scope = "ambiguous"
                                    child_enc_bound = True

                            # Likewise, if an unseparated qualifier follows THIS child before another
                            # child in the same segment, never let it override this child AND mark
                            # ownership ambiguous if it conflicts with or introduces a device/bias qualifier!
                            if m_idx + 1 < len(cids) and after_txt:
                                if (
                                    _resolve_device_scope_label(after_txt) is not None
                                    or _FPA_EXCLUSION_RE.search(after_txt)
                                    or _OWNERSHIP_UNCERTAINTY_OR_REASSIGN_RE.search(after_txt)
                                    or _DARK_NEGATED_RE.search(after_txt)
                                    or _extract_voltage_tokens_V(after_txt)
                                    or _has_fpa_bound_or_range(after_txt)
                                ):
                                    child_enc_scope = "ambiguous"
                                    child_direct_scope = "ambiguous"
                                    child_enc_bound = True
                            elif m_idx + 1 == len(cids) and after_txt and not _chunk_has_obs(after_txt):
                                # Pure trailing qualifier strictly AFTER the last child (no next child)
                                aft_sc = _resolve_device_scope_label(after_txt)
                                if aft_sc is not None:
                                    if child_enc_scope is not None and aft_sc != child_enc_scope:
                                        child_enc_scope = "ambiguous"
                                    else:
                                        child_enc_scope = aft_sc
                                    if child_direct_scope is not None and aft_sc != child_direct_scope:
                                        child_direct_scope = "ambiguous"
                                    else:
                                        child_direct_scope = aft_sc
                                if (
                                    _FPA_EXCLUSION_RE.search(after_txt)
                                    or _OWNERSHIP_UNCERTAINTY_OR_REASSIGN_RE.search(after_txt)
                                    or _DARK_NEGATED_RE.search(after_txt)
                                ):
                                    child_enc_excl = True
                                _append_unique_voltages(child_enc_v, _extract_voltage_tokens_V(after_txt))
                                a_ex, a_np = _extract_point_voltages_exact_V(after_txt)
                                for vx in a_ex:
                                    if vx not in child_enc_exact:
                                        child_enc_exact.append(vx)
                                if a_np or _has_fpa_bound_or_range(after_txt):
                                    child_enc_bound = True

                            visited_children.add(cid)
                            child_other_sib_v = bool(
                                enclosing_sibling_has_voltage
                                or any(
                                    (i != idx_s) and seg_has_any_voltage[i]
                                    for i in range(len(obs_segments))
                                )
                                or (
                                    seg_has_real_obs[idx_s]
                                    and (
                                        seg_v_lists[idx_s]
                                        or seg_exact_lists[idx_s]
                                        or seg_bound_flags[idx_s]
                                    )
                                )
                                or any(
                                    (c2 != cid)
                                    and (
                                        _extract_voltage_tokens_V(child_parens[c2])
                                        or _has_fpa_bound_or_range(child_parens[c2])
                                    )
                                    for c2 in cids
                                )
                            )
                            _parse_scoped_span(
                                child_parens[cid],
                                enclosing_scope=child_enc_scope,
                                enclosing_excluded=child_enc_excl,
                                enclosing_v=child_enc_v,
                                enclosing_exact=child_enc_exact,
                                enclosing_bound=child_enc_bound,
                                is_root=False,
                                inherited_predicate_tail=child_pred_tail,
                                enclosing_sibling_has_voltage=child_other_sib_v,
                                enclosing_direct_scope=child_direct_scope,
                            )

                # Safety fallback if any child placeholder was somehow not visited
                for cid, child_inner in enumerate(child_parens):
                    if cid not in visited_children:
                        _parse_scoped_span(
                            child_inner,
                            enclosing_scope=eff_span_lead_scope,
                            enclosing_excluded=eff_span_excluded,
                            enclosing_v=leading_shared_v,
                            enclosing_exact=leading_shared_exact,
                            enclosing_bound=leading_shared_has_bound,
                            is_root=False,
                        )

            _parse_scoped_span(
                cl,
                enclosing_scope=None,
                enclosing_excluded=cl_unbalanced_parens,
                enclosing_v=(),
                enclosing_exact=(),
                enclosing_bound=False,
                is_root=True,
                inherited_predicate_tail=None,
            )
            _record_unclaimed_clause_pcts()

    return {
        "j_dark_biases_V": j_dark_biases,
        "fpa_j_dark_biases_V": fpa_j_dark_biases,
        "selected_j_dark_biases_V": selected_j_dark_biases,
        "dark_current_entries": dark_current_entries,
        "fpa_dstar_entries": fpa_dstar_entries,
        "fpa_eqe_entries": fpa_eqe_entries,
        "non_fpa_eqe_entries": non_fpa_eqe_entries,
        "dstar_biases_V": dstar_biases,
        "eqe_biases_V": eqe_biases,
        "fpa_dstar_biases_V": fpa_dstar_biases,
        "fpa_eqe_biases_V": fpa_eqe_biases,
        "fpa_claim_biases_V": list(fpa_dstar_biases),
        "general_biases_V": general_biases,
    }


def _strip_negated_spans(clause_lc: str) -> str:
    """Remove negated phrases within a clause so negated controls do not false-trigger flags."""
    cleaned = re.sub(
        r"\b(?:rather\s+than|instead\s+of|without(?:\s+using|\s+relying\s+on|\s+assuming)?)\b[^;]*",
        " ",
        clause_lc,
    )
    cleaned = re.sub(
        r"\b(?:is\s+not|was\s+not|are\s+not|were\s+not|not|never|no|neither)\b[^;,]*",
        " ",
        cleaned,
    )
    return cleaned


_MODELED_NOISE_PATTERNS: Tuple[str, ...] = (
    r"using\s+the\s+(?:shot[- ]noise[- ]limited\s+|shot[- ]noise\s+)?(?:equation|formula|expression|relation)\s*:?\s*d\*\s*=",
    r"d\*\s*=\s*[^;]*(?:2\s*[eq]\s*j_?d|\(\s*2\s*[eq]\s*j)",
    r"\bshot[- ]noise[- ]?(?:based|only|inferred|calculated|computed|derived|estimated|estimate|assumed|modeled|modelled|shortcut)\b",
    r"\bshot[- ]noise[- ]limited\s+(?:d\*\s*|detectivity\s*)?(?:estimate|estimated|calculation|calculated|formula|equation|approximation)\b",
    r"(?:calculated|computed|estimated|inferred|derived)\s+(?:from|using|via)\s+(?:measured\s+dark\s+current\s+(?:using|via)\s+)?(?:the\s+)?(?:dark[- ]current\s+)?(?:poisson\s+)?(?:shot[- ]noise|theoretical\s+noise|johnson\s+(?:and|plus|\+)\s+shot\s+noise)",
    r"\bincludes\s+calculated\s+johnson\s+noise\s+and\s+shot\s+noise\b",
    r"\bunder\s+theoretical\s+noise\b",
    r"\btheoretical\s+(?:shot|thermal|johnson)[- ]noise\s+(?:d\*|detectivity|estimate|limit)\b",
)


def _classify_noise_and_condition_provenance(
    notes: str,
    *,
    is_fpa_primary_claim: bool = False,
    bias_v: Optional[float] = None,
    j_dark_present: bool = False,
) -> Dict[str, Any]:
    """Clause-level negation- and paraphrase-aware detector provenance classifier."""
    norm_notes = re.sub(r"\b(?:fig|figs|eq|eqs|ref|refs|supplementary|vs|al|approx)\.\s*", "fig ", notes.lower())
    raw_clauses = re.split(
        r";+|\.(?!\d)(?:\s+|$)|\b(?:however|whereas|while)\b",
        norm_notes,
    )
    primary_shot_calc = False
    comparator_shot_calc = False
    photoconductive_gain_mentioned = False
    freq_caption_ambiguity = False
    explicit_splicing = False

    for raw_cl in raw_clauses:
        cl = raw_cl.strip()
        if not cl:
            continue
        pos_cl = _strip_negated_spans(cl)

        if re.search(
            r"\bphotoconductive\s+gains?\b|\bgain[- ]enhanced\b|\bgain\s+of\s+(?:the\s+)?order\s+of\s+[\d,]+"
            r"|\blarge\s+photoconductive\s+gain\b",
            pos_cl,
        ):
            photoconductive_gain_mentioned = True

        if re.search(
            r"frequency\s+assignment\s+is\s+internally\s+inconsistent|"
            r"caption\s+specifies\s+\d+(?:\.\d+)?\s*hz[^.;]*main[- ]text[^.;]*says\s+\d+(?:\.\d+)?\s*hz",
            pos_cl,
        ):
            freq_caption_ambiguity = True

        if re.search(
            r"\bspliced\s+across\s+incompatible\b|\bnon[- ]simultaneous\s+bias\b|"
            r"\bcombines\s+responsivity\s+at\s+one\s+bias\s+with\s+noise\s+at\s+another\b",
            pos_cl,
        ):
            explicit_splicing = True

        matched_shot = any(re.search(pat, pos_cl) for pat in _MODELED_NOISE_PATTERNS)
        if matched_shot:
            # If the primary headline claim is an FPA and this clause explicitly scopes to single-pixel,
            # record it on the single-pixel comparator rather than the FPA primary claim.
            if is_fpa_primary_claim and ("single-pixel" in cl or "single pixel" in cl) and "fpa" not in cl:
                comparator_shot_calc = True
            else:
                primary_shot_calc = True

    # Detect bias mismatch when shot-noise D* at bias_v uses dark current measured at a different bias
    notes_lc = notes.lower()
    bias_mismatch_spliced = False
    bias_roles = _extract_bias_roles_V(notes, is_fpa_primary_claim=is_fpa_primary_claim)
    jd_biases = bias_roles["j_dark_biases_V"]
    ds_biases = bias_roles["dstar_biases_V"]
    if j_dark_present and primary_shot_calc and jd_biases:
        ref_biases = ds_biases if ds_biases else ([float(bias_v)] if bias_v is not None else [])
        if ref_biases and all(abs(jb - rb) > 1.0e-6 for jb in jd_biases for rb in ref_biases):
            bias_mismatch_spliced = True

    spliced_flag = bool(explicit_splicing or bias_mismatch_spliced)
    if primary_shot_calc:
        noise_method = "modeled_or_shot_noise_equation"
    elif "johnson-noise limited" in notes_lc or "johnson noise of pds" in notes_lc:
        noise_method = "measured_psd_johnson_limited"
    elif "1/f-limited" in notes_lc or "1/f limited" in notes_lc:
        noise_method = "measured_psd_1_over_f_limited"
    elif is_fpa_primary_claim and ("roic" in notes_lc or "pixel noise" in notes_lc):
        noise_method = "measured_fpa_roic_and_detector_noise"
    elif any(
        tok in notes_lc
        for tok in (
            "measured noise",
            "spectrum analyzer",
            "signal analyzer",
            "lock-in",
            "noise current",
            "i_n=",
        )
    ):
        noise_method = "measured_noise_spectral_density"
    else:
        noise_method = "unspecified_noise_method"

    return {
        "shot_or_calc_noise": primary_shot_calc,
        "comparator_single_pixel_shot_or_calc_noise": comparator_shot_calc,
        "photoconductive_gain_mentioned": photoconductive_gain_mentioned,
        "frequency_or_condition_ambiguity": freq_caption_ambiguity,
        "spliced_conditions": spliced_flag,
        "noise_method": noise_method,
    }


def _determine_detector_mode(
    title_lc: str,
    notes_lc: str,
    bias_v: Optional[float],
    eqe_pct: Optional[float],
    r0a_ohm_cm2: Optional[float],
) -> str:
    if (
        "photodiode" in title_lc
        or "p-n junction" in title_lc
        or (r0a_ohm_cm2 is not None)
        or (bias_v is not None and float(bias_v) <= 0.0)
    ):
        return "photovoltaic"
    if (
        "photoconduct" in title_lc
        or "photoconductive gain" in notes_lc
        or (eqe_pct is not None and float(eqe_pct) > 100.0)
        or (bias_v is not None and float(bias_v) >= 1.0)
    ):
        return "photoconductive"
    return "photovoltaic"


_NOISE_BW_VETO_RE = re.compile(
    r"\b(?:unknown|unreported|unspecified|omitted|missing|absent|unclear|unstated|unmeasured|"
    r"assumed|assuming|assumption|presum\w*|hypothetical\w*|imaginary|illustrati\w*|"
    r"sensitivity\s+scenario|scenario\s+only|placeholder|imputed|fabricated|"
    r"simulation|simulated|model(?:ed|led)|restrict\w*|draft|setting\w*|nominal|"
    r"provisional\w*|tentativ\w*|uncertain\w*|unresolv\w*|ambig\w*|estimat\w*|inferred|deriv\w*|"
    r"bound\w*|upper|lower|ceiling|floor|threshold|solely|only|"
    r"different\s+(?:device|detector|sample|pixel|operating|bias|temp\w*|condition)|"
    r"other\s+(?:device|detector|sample|operating|bias|temp\w*|condition)|"
    r"another\s+(?:device|detector|sample|operating|bias|temp\w*|condition)|"
    r"separate\s+(?:device|detector|sample|pixel|operating|bias|temp\w*|condition)|"
    r"not|never|no|neither|nor|without|cannot|rather\s+than|instead\s+of|except|excludes?|excluded|excluding|"
    r"false|invalid|fails?|failed|failing|inapplicable|unapplicable|non[-\s]*applicable|"
    r"incompatible|inconsistent|mismatch\w*|contradict\w*|retract\w*|disqualif\w*|unverified|unconfirmed|untested|outside)\b"
    r"|\b\w+n['’]t\b",
    re.IGNORECASE,
)
_NOISE_BW_AFFIRMATIVE_RE = re.compile(
    r"\b(?:explicit(?:ly)?\s+)?(?:measured|determined)\s+"
    r"(?:(?:effective|equivalent|integration|lock[- ]in|detector)\s+)?"
    r"noise\s+bandwidth\b"
    r"|\bnoise\s+bandwidth\s+(?:was\s+|is\s+|were\s+)?(?:explicitly\s+)?(?:measured|determined)\b"
    r"|\b(?:explicit(?:ly)?\s+)?(?:measured|determined)\s+enbw\b",
    re.IGNORECASE,
)
_SCI_NUM_PAT = r"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
_MODULATION_HZ_STRIP_RE = re.compile(
    rf"\b(?:modulation|chopper|chopping|optical\s+modulation|light\s+modulation|3[- ]?db)\s+"
    rf"(?:frequency|rate|speed)?\s*(?:was\s+|is\s+|of\s+|set\s+to\s+|at\s+|=)?\s*{_SCI_NUM_PAT}\s*[-\s]?(?:m|k|M|G)?hz\b"
    rf"|(?<![A-Za-z0-9.+-]){_SCI_NUM_PAT}\s*[-\s]?(?:m|k|M|G)?hz\s+(?:modulation|chopper|chopping|optical\s+modulation|light\s+modulation)\b",
    re.IGNORECASE,
)
_SIGNED_HZ_TOKEN_RE = re.compile(
    rf"(?<![A-Za-z0-9.+-])([+-]?\s*(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*[-\s]?(?:m|k|M|G)?hz\b",
    re.IGNORECASE,
)
_CLAUSE_TEMP_K_RE = re.compile(
    rf"(?<![A-Za-z0-9.+-]){_SCI_NUM_PAT}\s*(?:(?:°|deg(?:rees?)?)\s*)?(m|u|µ|μ|n|p|k|M)?K\b"
)
_CLAUSE_TEMP_KELVIN_RE = re.compile(
    rf"(?<![A-Za-z0-9.+-]){_SCI_NUM_PAT}\s*(?:(?:°|deg(?:rees?)?)\s*)?(milli|micro|nano|pico|kilo|mega|m|u|µ|μ|n|p|k)?\s*kelvins?\b",
    re.IGNORECASE,
)
_CLAUSE_TEMP_C_RE = re.compile(
    rf"(?<![A-Za-z0-9.+-]){_SCI_NUM_PAT}\s*(?:(?:°|deg(?:rees?)?)\s*(?:C|celsius|centigrade)|celsius|centigrade)\b",
    re.IGNORECASE,
)
_CLAUSE_TEMP_F_RE = re.compile(
    rf"(?<![A-Za-z0-9.+-]){_SCI_NUM_PAT}\s*(?:(?:°|deg(?:rees?)?)\s*(?:F|fahrenheit)|fahrenheit)\b",
    re.IGNORECASE,
)
_CLAUSE_VOLT_SCI_RE = re.compile(
    rf"(?<![A-Za-z0-9.+-]){_SCI_NUM_PAT}\s*(mega|kilo|milli|micro|nano|pico|M|k|m|u|µ|μ|n|p)?\s*(?:volts?|v)\b",
    re.IGNORECASE,
)


def _si_prefix_scale(pref: str) -> float:
    return {
        "": 1.0,
        "M": 1.0e6,
        "mega": 1.0e6,
        "k": 1.0e3,
        "K": 1.0e3,
        "kilo": 1.0e3,
        "m": 1.0e-3,
        "milli": 1.0e-3,
        "u": 1.0e-6,
        "µ": 1.0e-6,
        "μ": 1.0e-6,
        "micro": 1.0e-6,
        "n": 1.0e-9,
        "nano": 1.0e-9,
        "p": 1.0e-12,
        "pico": 1.0e-12,
    }.get(pref, 1.0)


def _extract_clause_temperatures_exact_K(cl: str) -> Tuple[List[Fraction], str, bool]:
    """Single canonical infinite-precision rational temperature parser across K, Kelvin, °C, °F, RT, LN2, LHe."""
    temps: List[Fraction] = []
    has_invalid = False
    rem = _canonicalize_unicode_decimal_digits(cl)
    for m in _CLAUSE_TEMP_K_RE.finditer(rem):
        t_f = _parse_exact_frac(m.group(1), m.group(2) or "")
        if t_f is None:
            has_invalid = True
        else:
            temps.append(t_f)
    rem = _CLAUSE_TEMP_K_RE.sub(" ", rem)
    for m in _CLAUSE_TEMP_KELVIN_RE.finditer(rem):
        p = m.group(2) or ""
        t_f = _parse_exact_frac(m.group(1), p if p in ("M", "m") else p.lower())
        if t_f is None:
            has_invalid = True
        else:
            temps.append(t_f)
    rem = _CLAUSE_TEMP_KELVIN_RE.sub(" ", rem)
    for m in _CLAUSE_TEMP_C_RE.finditer(rem):
        c_f = _parse_exact_frac(m.group(1))
        if c_f is None:
            has_invalid = True
        else:
            temps.append(c_f + Fraction(27315, 100))
    rem = _CLAUSE_TEMP_C_RE.sub(" ", rem)
    for m in _CLAUSE_TEMP_F_RE.finditer(rem):
        f_f = _parse_exact_frac(m.group(1))
        if f_f is None:
            has_invalid = True
        else:
            temps.append((f_f - 32) * Fraction(5, 9) + Fraction(27315, 100))
    rem = _CLAUSE_TEMP_F_RE.sub(" ", rem)
    if re.search(r"\broom[-\s]*temperature\b", rem, re.IGNORECASE) or re.search(r"\bRT\b", rem):
        temps.append(Fraction(300, 1))
        rem = re.sub(r"\broom[-\s]*temperature\b", " ", rem, flags=re.IGNORECASE)
        rem = re.sub(r"\bRT\b", " ", rem)
    if re.search(r"\bliquid[-\s]*nitrogen\b|\bLN2\b", rem, re.IGNORECASE):
        temps.append(Fraction(77, 1))
        rem = re.sub(r"\bliquid[-\s]*nitrogen\b|\bLN2\b", " ", rem, flags=re.IGNORECASE)
    if re.search(r"\bliquid[-\s]*helium\b|\bLHe\b", rem, re.IGNORECASE):
        temps.append(Fraction(21, 5))
        rem = re.sub(r"\bliquid[-\s]*helium\b|\bLHe\b", " ", rem, flags=re.IGNORECASE)
    return temps, rem, has_invalid


def _extract_clause_temperatures_K(cl: str) -> Tuple[List[float], str, bool]:
    exact_temps, rem, has_invalid = _extract_clause_temperatures_exact_K(cl)
    temps: List[float] = []
    has_nonfinite = has_invalid
    for t_f in exact_temps:
        try:
            t_val = float(t_f)
        except OverflowError:
            has_nonfinite = True
            continue
        if not math.isfinite(t_val):
            has_nonfinite = True
        else:
            temps.append(t_val)
    return temps, rem, has_nonfinite


def _extract_clause_voltages_V_extended(cl: str) -> Tuple[List[float], str, bool, bool]:
    """Consume each voltage span once; flag nonfinite overflows and qualitative/polarity bias phrases."""
    vs: List[float] = []
    has_nonfinite = False
    for m in _CLAUSE_VOLT_SCI_RE.finditer(cl):
        val = float(m.group(1))
        pref = m.group(2) or ""
        scale = _si_prefix_scale(pref if pref in ("M", "m") else pref.lower())
        v_conv = val * scale
        if not math.isfinite(v_conv):
            has_nonfinite = True
        else:
            vs.append(v_conv)
    rem = _CLAUSE_VOLT_SCI_RE.sub(" ", cl)
    has_nonzero_qual = bool(
        re.search(
            r"\b(?:non[-\s]*zero|finite|reverse\w*|forward\w*|positive\w*|negative\w*|applied|external|dc)\s*[-]?\s*"
            r"(?:bias\w*|volt\w*|potential\w*|polarit\w*)\b"
            r"|\b(?:reverse|forward)[-\s]*bias\w*\b"
            r"|\bnon[-\s]*zero\b",
            rem,
            re.IGNORECASE,
        )
    )
    if not has_nonzero_qual and re.search(
        r"(?<!non-)(?<!non )(?<!non)\b(?:zero[-\s]*bias|unbiased|short[-\s]*circuit)\b",
        rem,
        re.IGNORECASE,
    ):
        vs.append(0.0)
        rem = re.sub(
            r"(?<!non-)(?<!non )(?<!non)\b(?:zero[-\s]*bias|unbiased|short[-\s]*circuit)\b",
            " ",
            rem,
            flags=re.IGNORECASE,
        )
    return vs, rem, has_nonfinite, has_nonzero_qual


def _has_affirmative_measured_noise_bandwidth(
    notes: str,
    *,
    temperature_K: Optional[float] = None,
    bias_V: Optional[float] = None,
    fov_deg: Optional[float] = None,
    lambda_cutoff_um: Optional[float] = None,
    eqe_pct: Optional[float] = None,
) -> bool:
    """Return True iff notes contain an unambiguous, closed-world, exact-Decimal operating-point-matched measured noise bandwidth > 0 Hz."""
    if not notes or not notes.strip():
        return False
    # Reject adversarial invisible/bidi formatting characters (Unicode category Cf, e.g. U+202E, U+200B, U+00AD).
    if any(unicodedata.category(ch) == "Cf" for ch in notes):
        return False
    raw_nfkc = _canonicalize_unicode_decimal_digits(unicodedata.normalize("NFKC", notes))
    norm_chars: List[str] = []
    for ch in raw_nfkc:
        cat = unicodedata.category(ch)
        if cat == "Pd" or ch == "\u2212":
            norm_chars.append("-")
        elif cat.startswith("Z"):
            norm_chars.append(" ")
        else:
            norm_chars.append(ch)
    norm_n = re.sub(r"[\r\n]+", " ", "".join(norm_chars))
    norm_n = re.sub(r"\s+", " ", _normalize_minus(norm_n)).strip()

    # Reject any veto, negation, uncertainty, simulation, inequality, approximation, or qualitative T/V shorthand
    # anywhere in the document!
    if _NOISE_BW_VETO_RE.search(norm_n):
        return False
    if re.search(
        r"[<>≤≥≠≪≫≲≳~≈]|!=|"
        r"\b(?:above|below|over|exceeding|exceeds?|greater\s+than|more\s+than|higher\s+than|"
        r"larger\s+than|less\s+than|lower\s+than|smaller\s+than|fewer\s+than|beyond|past|"
        r"up\s+to|down\s+to|at\s+least|at\s+most|strictly|between|ranging|range|interval|"
        r"apart\s+from|aside\s+from|away\s+from|other\s+than|unlike|versus|vs\.?|"
        r"compared\s+(?:to|with)|room[-\s]*temp\w*|\brt\b|zero[-\s]*bias|unbiased|short[-\s]*circuit|"
        r"cryo\w*|cooled|cooling|cold\w*|heat\w*|warm\w*|elevat\w*|ambient|reverse\w*|forward\w*|"
        r"positive\w*|negative\w*|non[-\s]*zero|nonzero|biased|chopper|modulation|rise[-\s]*time|"
        r"fall[-\s]*time|response[-\s]*speed|3[-\s]*db|pending|awaits?|calibration|acquisition|"
        r"draft|simulation\w*|model\w*|assum\w*|invalid\w*|exclusiv\w*|non[-\s]*measured)\b",
        norm_n,
        re.IGNORECASE,
    ):
        return False

    def _float_to_exact_frac(val: float) -> Optional[Fraction]:
        if not math.isfinite(val):
            return None
        return Fraction(str(val))

    # Require a direct grammatical measured noise bandwidth assertion with an explicit numeric Hz value!
    _DIRECT_MEASURED_BW_RE = re.compile(
        rf"\b(?:(?:the\s+)?(?:explicit(?:ly)?\s+)?measured\s+(?:(?:effective|equivalent|integration|detector)\s+)?noise\s+bandwidth(?:\s+(?:was|is))?|"
        rf"(?:the\s+)?noise\s+bandwidth\s+(?:was|is)\s+(?:explicitly\s+)?measured(?:\s+(?:at|as))?)\s+"
        rf"{_SCI_NUM_PAT}\s*(m|k|M|G)?hz\b",
        re.IGNORECASE,
    )
    direct_matches = list(_DIRECT_MEASURED_BW_RE.finditer(norm_n))
    if len(direct_matches) != 1:
        return False
    bw_pref = direct_matches[0].group(2) or ""
    bw_hz = _parse_exact_frac(
        direct_matches[0].group(1),
        bw_pref if bw_pref in ("M", "m", "G") else bw_pref.lower(),
    )
    if bw_hz is None or bw_hz <= 0:
        return False

    # Allow literal "under <numeric bias voltage>" ONLY when followed immediately by a numeric voltage
    doc_prep = re.sub(
        rf"\bunder\s+(?={_SCI_NUM_PAT}\s*(?:mega|kilo|milli|micro|nano|pico|M|k|m|u|µ|μ|n|p)?\s*(?:volts?|v)\b)",
        "at ",
        norm_n,
        flags=re.IGNORECASE,
    )
    rem = doc_prep

    # 1) Exact infinite-precision Fraction temperature extraction (K, Kelvin, C, F) across ENTIRE document
    doc_temps: List[Fraction] = []
    for m in _CLAUSE_TEMP_K_RE.finditer(rem):
        t_f = _parse_exact_frac(m.group(1), m.group(2) or "")
        if t_f is None:
            return False
        doc_temps.append(t_f)
    rem = _CLAUSE_TEMP_K_RE.sub(" ", rem)
    for m in _CLAUSE_TEMP_KELVIN_RE.finditer(rem):
        p = m.group(2) or ""
        t_f = _parse_exact_frac(m.group(1), p if p in ("M", "m") else p.lower())
        if t_f is None:
            return False
        doc_temps.append(t_f)
    rem = _CLAUSE_TEMP_KELVIN_RE.sub(" ", rem)
    for m in _CLAUSE_TEMP_C_RE.finditer(rem):
        c_f = _parse_exact_frac(m.group(1))
        if c_f is None:
            return False
        doc_temps.append(c_f + Fraction(27315, 100))
    rem = _CLAUSE_TEMP_C_RE.sub(" ", rem)
    for m in _CLAUSE_TEMP_F_RE.finditer(rem):
        f_f = _parse_exact_frac(m.group(1))
        if f_f is None:
            return False
        doc_temps.append((f_f - 32) * Fraction(5, 9) + Fraction(27315, 100))
    rem = _CLAUSE_TEMP_F_RE.sub(" ", rem)

    if temperature_K is not None:
        exp_t = _float_to_exact_frac(float(temperature_K))
        if exp_t is None or any(t_f != exp_t for t_f in doc_temps):
            return False
    if len(set(doc_temps)) > 1:
        return False

    # 2) Exact signed infinite-precision Fraction voltage extraction across ENTIRE document
    doc_vs: List[Fraction] = []
    for m in _CLAUSE_VOLT_SCI_RE.finditer(rem):
        p = m.group(2) or ""
        v_f = _parse_exact_frac(m.group(1), p if p in ("M", "m") else p.lower())
        if v_f is None:
            return False
        doc_vs.append(v_f)
    rem = _CLAUSE_VOLT_SCI_RE.sub(" ", rem)

    if bias_V is not None:
        exp_v = _float_to_exact_frac(float(bias_V))
        if exp_v is None or any(v_f != exp_v for v_f in doc_vs):
            return False
    if len(set(doc_vs)) > 1:
        return False

    # 3) Exact infinite-precision Fraction Hz extraction across ENTIRE document
    all_hz_vals: List[Fraction] = []
    hz_re = re.compile(rf"(?<![A-Za-z0-9.+-]){_SCI_NUM_PAT}\s*(m|k|M|G)?hz\b", re.IGNORECASE)
    for m in hz_re.finditer(rem):
        p_raw = m.group(2) or ""
        v_hz = _parse_exact_frac(m.group(1), p_raw if p_raw in ("M", "m", "G") else p_raw.lower())
        if v_hz is None or v_hz <= 0:
            return False
        all_hz_vals.append(v_hz)
    if len(all_hz_vals) != 1 or all_hz_vals[0] != bw_hz:
        return False
    rem = hz_re.sub(" ", rem)

    # 4) Exact infinite-precision Fraction keyword-bound metadata verification BEFORE stripping (cutoff, FOV, EQE)
    cutoff_re = re.compile(rf"\bcutoff\s+{_SCI_NUM_PAT}\s*(um|µm|μm|nm)\b", re.IGNORECASE)
    doc_cutoffs: List[Fraction] = []
    for m in cutoff_re.finditer(rem):
        c_raw = _parse_exact_frac(m.group(1))
        if c_raw is None or c_raw <= 0:
            return False
        unit = m.group(2).lower()
        c_um = (c_raw / 1000) if unit == "nm" else c_raw
        doc_cutoffs.append(c_um)
    if lambda_cutoff_um is not None:
        exp_c = _float_to_exact_frac(float(lambda_cutoff_um))
        if exp_c is None or any(c_f != exp_c for c_f in doc_cutoffs):
            return False
    if len(set(doc_cutoffs)) > 1:
        return False
    rem = cutoff_re.sub(" ", rem)

    fov_re = re.compile(rf"\b(?:fov|field\s+of\s+view)\s+{_SCI_NUM_PAT}\s*(?:degrees?|deg)\b", re.IGNORECASE)
    doc_fovs: List[Fraction] = []
    for m in fov_re.finditer(rem):
        f_val = _parse_exact_frac(m.group(1))
        if f_val is None or f_val <= 0:
            return False
        doc_fovs.append(f_val)
    if fov_deg is not None:
        exp_f = _float_to_exact_frac(float(fov_deg))
        if exp_f is None or any(f_f != exp_f for f_f in doc_fovs):
            return False
    if len(set(doc_fovs)) > 1:
        return False
    rem = fov_re.sub(" ", rem)

    eqe_re = re.compile(rf"\b(?:eqe|quantum\s+efficiency)\s+{_SCI_NUM_PAT}\s*%", re.IGNORECASE)
    doc_eqes: List[Fraction] = []
    for m in eqe_re.finditer(rem):
        e_val = _parse_exact_frac(m.group(1))
        if e_val is None or e_val < 0:
            return False
        doc_eqes.append(e_val)
    if eqe_pct is not None:
        exp_e = _float_to_exact_frac(float(eqe_pct))
        if exp_e is None or any(e_f != exp_e for e_f in doc_eqes):
            return False
    if len(set(doc_eqes)) > 1:
        return False
    rem = eqe_re.sub(" ", rem)

    # Complete-consumption DOCUMENT-WIDE closed-world character + word allowlist!
    if not re.fullmatch(r"[A-Za-z \t.,;:()]*", rem):
        return False
    _BW_DOC_SAFE_TOKENS = frozenset(
        {
            "the", "a", "an", "and", "at", "in", "for", "of", "by", "on", "as",
            "is", "was", "were", "explicit", "explicitly", "measured", "determined",
            "noise", "bandwidth", "primary",
        }
    )
    rem_words = re.findall(r"[A-Za-z]+", rem.lower())
    if any(w not in _BW_DOC_SAFE_TOKENS for w in rem_words):
        return False
    return True


def _evaluate_detector_claim_metrics(
    *,
    title: str,
    notes: str,
    omitted_quality_knobs: Sequence[str],
    temperature_K: Optional[float],
    bias_V: Optional[float],
    fov_deg: Optional[float],
    freq_hz: Optional[float],
    freq_is_speed_test_only: bool,
    lambda_signal_um: Optional[float],
    lambda_cutoff_um: Optional[float],
    d_star_jones: Optional[float],
    eqe_pct: Optional[float],
    j_dark_A_cm2: Optional[float],
    j_dark_matched_bias: bool,
    r0a_ohm_cm2: Optional[float],
    r0a_matched_bias: bool,
    is_fpa_primary_claim: bool = False,
    separate_gain_eqe_reported: Optional[float] = None,
    eqe_bias_mismatched: bool = False,
    nominal_report: Optional[SuperlatticeTransportReport] = None,
    T_bg_K: float = 300.0,
) -> Dict[str, Any]:
    """Evaluate exact SI BLIP, FOV sensitivity, matched-bias thermal-shot & checklist for ONE claim."""
    notes_lc = notes.lower()
    title_lc = title.lower()
    effective_eqe_for_mode = eqe_pct if eqe_pct is not None else separate_gain_eqe_reported
    det_mode = _determine_detector_mode(
        title_lc, notes_lc, bias_V, effective_eqe_for_mode, r0a_ohm_cm2
    )

    prov = _classify_noise_and_condition_provenance(
        notes,
        is_fpa_primary_claim=is_fpa_primary_claim,
        bias_v=bias_V,
        j_dark_present=(j_dark_A_cm2 is not None),
    )

    # Effective background integration cutoff without conflating signal & cutoff fields
    model_lc = (
        round(float(nominal_report.cutoff_wavelength_um), 4)
        if (nominal_report is not None and nominal_report.cutoff_wavelength_um is not None)
        else None
    )
    cutoff_is_peak_proxy = False
    if lambda_cutoff_um is not None and lambda_cutoff_um > 0.0:
        cutoff_um_used: Optional[float] = float(lambda_cutoff_um)
    elif lambda_signal_um is not None and lambda_signal_um > 0.0:
        cutoff_um_used = max(float(lambda_signal_um), model_lc) if model_lc is not None else float(lambda_signal_um)
        cutoff_is_peak_proxy = True
    else:
        cutoff_um_used = model_lc

    sig_for_blip: Optional[float] = None
    if cutoff_um_used is not None:
        if lambda_signal_um is not None and 0.0 < float(lambda_signal_um) <= cutoff_um_used:
            sig_for_blip = float(lambda_signal_um)
        else:
            sig_for_blip = cutoff_um_used

    fov_explicit = fov_deg is not None
    fov_used = float(fov_deg) if fov_explicit else 180.0

    # Assumed primary QE scenario (<= 1.0; gain-amplified EQE > 100% is NEVER a primary QE)
    if eqe_pct is not None and 0.0 < float(eqe_pct) <= 100.0:
        thin_film_qe = float(eqe_pct) / 100.0
        qe_scenario_source = "reported_primary_eqe"
    elif nominal_report is not None:
        alpha_edge = max(float(nominal_report.absorption_at_cutoff_cm1), 1500.0)
        thin_film_qe = float(np.clip(1.0 - math.exp(-alpha_edge * 4.0e-5), 0.05, 0.85))
        qe_scenario_source = "assumed_400nm_beer_lambert_scenario"
    else:
        thin_film_qe = 0.25
        qe_scenario_source = "canonical_0p25_thin_film_scenario"

    blip_status = "not_evaluated"
    blip_unity: Optional[float] = None
    blip_thin_film: Optional[float] = None
    blip_matched_primary_qe: Optional[float] = None
    fov_sensitivity: Dict[str, Any] = {}
    if cutoff_um_used is not None and cutoff_um_used > 0.0:
        det_u = compute_blip_detectivity_detailed(
            cutoff_um_used,
            T_bg_K=T_bg_K,
            fov_deg=fov_used,
            quantum_efficiency=1.0,
            mode=det_mode,
            signal_wavelength_um=sig_for_blip,
        )
        det_tf = compute_blip_detectivity_detailed(
            cutoff_um_used,
            T_bg_K=T_bg_K,
            fov_deg=180.0,
            quantum_efficiency=thin_film_qe,
            mode=det_mode,
            signal_wavelength_um=sig_for_blip,
        )
        det_matched_qe = compute_blip_detectivity_detailed(
            cutoff_um_used,
            T_bg_K=T_bg_K,
            fov_deg=fov_used,
            quantum_efficiency=thin_film_qe,
            mode=det_mode,
            signal_wavelength_um=sig_for_blip,
        )
        blip_unity = det_u["d_star_blip_jones"]
        blip_thin_film = det_tf["d_star_blip_jones"]
        blip_matched_primary_qe = det_matched_qe["d_star_blip_jones"]
        blip_status = det_u["status"]

        for fov_sc in (60.0, 180.0):
            u_sc = compute_blip_detectivity_detailed(
                cutoff_um_used,
                T_bg_K=T_bg_K,
                fov_deg=fov_sc,
                quantum_efficiency=1.0,
                mode=det_mode,
                signal_wavelength_um=sig_for_blip,
            )
            tf_sc = compute_blip_detectivity_detailed(
                cutoff_um_used,
                T_bg_K=T_bg_K,
                fov_deg=fov_sc,
                quantum_efficiency=thin_film_qe,
                mode=det_mode,
                signal_wavelength_um=sig_for_blip,
            )
            fov_sensitivity[f"fov_{int(fov_sc)}deg"] = {
                "fov_deg": fov_sc,
                "d_star_blip_unity_qe_jones": u_sc["d_star_blip_jones"],
                "d_star_blip_assumed_qe_jones": tf_sc["d_star_blip_jones"],
                "log10_d_star_blip_unity_qe_jones": u_sc["log10_d_star_blip_jones"],
                "status": u_sc["status"],
            }

    # Matched-condition thermal Johnson / dark-current shot-noise internal estimate
    t_dev = float(temperature_K) if temperature_K is not None else 300.0
    thermal_shot_ceiling: Optional[float] = None
    lam_resp_um = lambda_signal_um if (lambda_signal_um is not None and lambda_signal_um > 0.0) else cutoff_um_used
    use_jdark = (
        j_dark_A_cm2 is not None
        and j_dark_matched_bias
        and (not eqe_bias_mismatched)
        and abs(float(j_dark_A_cm2)) > 0.0
    )
    use_r0a = (
        r0a_ohm_cm2 is not None
        and r0a_matched_bias
        and (not eqe_bias_mismatched)
        and float(r0a_ohm_cm2) > 0.0
    )
    if lam_resp_um is not None and (use_jdark or use_r0a):
        resp_A_W = thin_film_qe * E_CHARGE_C * (lam_resp_um * 1.0e-6) / (H_PLANCK_SI * C_LIGHT_M_PER_S)
        in2_A2_cm2_Hz = 0.0
        if use_jdark:
            in2_A2_cm2_Hz += 2.0 * E_CHARGE_C * abs(float(j_dark_A_cm2))
        if use_r0a:
            in2_A2_cm2_Hz += (4.0 * KB_SI * t_dev) / float(r0a_ohm_cm2)
        if in2_A2_cm2_Hz > 0.0:
            thermal_shot_ceiling = float(resp_A_W / math.sqrt(in2_A2_cm2_Hz))

    # Internal metadata completeness checklist (NOT an external Pecunia pass/fail test)
    affirmative_noise_bw = _has_affirmative_measured_noise_bandwidth(
        notes,
        temperature_K=temperature_K,
        bias_V=bias_V,
        fov_deg=fov_deg,
        lambda_cutoff_um=lambda_cutoff_um,
        eqe_pct=eqe_pct,
    )
    missing_knobs: List[str] = []
    if temperature_K is None:
        missing_knobs.append("temperature_K")
    if bias_V is None:
        missing_knobs.append("bias_V")
    if not fov_explicit:
        missing_knobs.append("fov_deg")
    if freq_hz is None or freq_is_speed_test_only:
        missing_knobs.append("modulation_freq_hz")
    if (
        "noise_bandwidth_hz" in omitted_quality_knobs
        or freq_is_speed_test_only
        or (not affirmative_noise_bw)
    ):
        missing_knobs.append("noise_bandwidth_hz")
    primary_eqe_val = eqe_pct if eqe_pct is not None else separate_gain_eqe_reported
    if primary_eqe_val is None or float(primary_eqe_val) > 100.0:
        missing_knobs.append("primary_unity_bounded_eqe_pct")
    if j_dark_A_cm2 is None and not (bias_V is not None and abs(float(bias_V)) <= 1.0e-12 and r0a_ohm_cm2 is not None):
        missing_knobs.append("j_dark_A_cm2")

    gain_inflated_eqe = bool(
        (eqe_pct is not None and float(eqe_pct) > 100.0)
        or (separate_gain_eqe_reported is not None and float(separate_gain_eqe_reported) > 100.0)
    )
    shot_or_calc_noise = bool(prov["shot_or_calc_noise"])
    spliced_conditions = bool(prov["spliced_conditions"])
    freq_ambiguity = bool(prov["frequency_or_condition_ambiguity"])
    gain_reported = bool(gain_inflated_eqe or prov["photoconductive_gain_mentioned"])

    # Demonstrated physical BLIP conflict requires ALL operating conditions explicitly reported & matched:
    # measured cutoff (never peak-proxy), explicit FOV, temperature, primary unity-bounded QE, and
    # affirmative measured noise bandwidth (never inferred from mere absence in omitted_quality_knobs).
    cutoff_explicit_measured = bool(
        (lambda_cutoff_um is not None)
        and (float(lambda_cutoff_um) > 0.0)
        and (not cutoff_is_peak_proxy)
    )
    temp_explicit = temperature_K is not None
    primary_qe_explicit = bool(
        eqe_pct is not None
        and (0.0 < float(eqe_pct) <= 100.0)
        and (qe_scenario_source == "reported_primary_eqe")
        and (not eqe_bias_mismatched)
    )
    noise_bw_explicit = bool(affirmative_noise_bw and ("noise_bandwidth_hz" not in missing_knobs))
    all_blip_conditions_explicit_and_matched = bool(
        cutoff_explicit_measured
        and fov_explicit
        and temp_explicit
        and primary_qe_explicit
        and noise_bw_explicit
        and (not spliced_conditions)
        and (not shot_or_calc_noise)
    )

    exceeds_hemispherical_unity = bool(
        d_star_jones is not None and blip_unity is not None and float(d_star_jones) > blip_unity
    )
    fov60_u = fov_sensitivity.get("fov_60deg", {}).get("d_star_blip_unity_qe_jones")
    exceeds_60deg_unity = bool(
        d_star_jones is not None and fov60_u is not None and float(d_star_jones) > fov60_u
    )
    exceeds_matched_primary_qe_blip = bool(
        d_star_jones is not None
        and blip_matched_primary_qe is not None
        and float(d_star_jones) > blip_matched_primary_qe
    )
    exceeds_unity_blip = bool(
        exceeds_hemispherical_unity and fov_explicit and cutoff_explicit_measured
    )
    exceeds_thin_blip = bool(
        d_star_jones is not None
        and blip_thin_film is not None
        and not fov_explicit
        and float(d_star_jones) > blip_thin_film
    )
    demonstrated_blip_conflict = bool(
        all_blip_conditions_explicit_and_matched
        and (exceeds_unity_blip or exceeds_matched_primary_qe_blip)
    )
    conditional_blip_exceedance = bool(
        (not all_blip_conditions_explicit_and_matched)
        and (
            exceeds_hemispherical_unity
            or exceeds_60deg_unity
            or exceeds_thin_blip
            or exceeds_matched_primary_qe_blip
        )
    )

    risk_flags: List[str] = []
    if exceeds_unity_blip:
        risk_flags.append("SUPER_BLIP_UNITY_QE_VIOLATION")
    elif exceeds_hemispherical_unity and not fov_explicit:
        risk_flags.append("EXCEEDS_180DEG_UNITY_BLIP_BUT_WITHIN_NARROW_FOV_SENSITIVITY")
    if exceeds_thin_blip:
        risk_flags.append("OMITTED_FOV_AND_ASSUMED_QE_SENSITIVITY_CAVEAT")
    if conditional_blip_exceedance:
        risk_flags.append("CONDITIONAL_BLIP_SENSITIVITY_CAVEAT")
    if gain_inflated_eqe:
        risk_flags.append("GAIN_INFLATED_EQE_OVER_100PCT")
    elif gain_reported:
        risk_flags.append("PHOTOCONDUCTIVE_GAIN_AMPLIFICATION_REPORTED")
    if shot_or_calc_noise:
        risk_flags.append("SHOT_OR_CALCULATED_NOISE_DSTAR_ESTIMATE")
    if prov["comparator_single_pixel_shot_or_calc_noise"]:
        risk_flags.append("SEPARATE_SINGLE_PIXEL_COMPARATOR_USES_MODELED_NOISE")
    if spliced_conditions:
        risk_flags.append("NON_SIMULTANEOUS_BIAS_OR_CONDITION_SPLICING")
    if freq_ambiguity:
        risk_flags.append("CAPTION_VS_TEXT_MODULATION_FREQUENCY_AMBIGUITY")
    if not fov_explicit:
        risk_flags.append("MISSING_DETECTOR_FOV")
    if "noise_bandwidth_hz" in missing_knobs:
        risk_flags.append("MISSING_EXPLICIT_NOISE_BANDWIDTH")

    if demonstrated_blip_conflict:
        det_cls = "DEMONSTRATED_PHYSICAL_BLIP_CONFLICT"
    elif spliced_conditions:
        det_cls = "NON_SIMULTANEOUS_CONDITION_SPLICING_RISK"
    elif shot_or_calc_noise:
        det_cls = "MODELED_OR_SHOT_NOISE_DSTAR_SHORTCUT"
    elif gain_inflated_eqe:
        det_cls = "GAIN_AMPLIFIED_EQE_AND_METADATA_CAVEAT"
    else:
        det_cls = "MEASURED_NOISE_WITH_METADATA_GAPS"

    total_required_checks = 8
    missing_count = min(
        total_required_checks, len(missing_knobs) + (1 if shot_or_calc_noise else 0)
    )
    completeness = round(max(0.0, 1.0 - float(missing_count) / float(total_required_checks)), 4)

    return {
        "evaluated": True,
        "is_photodetector_claim": True,
        "detector_classification": det_cls,
        "checklist_kind": "internal_metadata_completeness_checklist",
        "checklist_disclaimer": (
            "Internal equal-weight 8-item metadata completeness score; "
            "not an external Pecunia-2025 compliance pass/fail."
        ),
        "internal_metadata_completeness_score": completeness,
        "missing_metadata_knobs": missing_knobs,
        "pecunia_completeness_score": completeness,
        "missing_pecunia_knobs": missing_knobs,
        "lambda_signal_um": lambda_signal_um,
        "lambda_cutoff_um": lambda_cutoff_um,
        "cutoff_um_used": cutoff_um_used,
        "cutoff_is_signal_peak_proxy": cutoff_is_peak_proxy,
        "blip_calculation_status": blip_status,
        "detector_mode": det_mode,
        "noise_method": prov["noise_method"],
        "d_star_reported_jones": float(d_star_jones) if d_star_jones is not None else None,
        "d_star_blip_unity_qe_jones": blip_unity,
        "d_star_blip_thin_film_qe_jones": blip_thin_film,
        "d_star_thermal_shot_limit_jones": thermal_shot_ceiling,
        "thin_film_qe_assumed": round(thin_film_qe, 4),
        "qe_scenario_source": qe_scenario_source,
        "fov_sensitivity_scenarios": fov_sensitivity,
        "exceeds_unity_qe_blip": exceeds_unity_blip,
        "exceeds_hemispherical_180deg_unity_qe_blip": exceeds_hemispherical_unity,
        "exceeds_thin_film_blip": exceeds_thin_blip,
        "gain_inflated_eqe_flag": gain_inflated_eqe,
        "photoconductive_gain_reported_flag": gain_reported,
        "shot_noise_or_theoretical_noise_flag": shot_or_calc_noise,
        "comparator_single_pixel_theoretical_noise_flag": bool(
            prov["comparator_single_pixel_shot_or_calc_noise"]
        ),
        "frequency_or_condition_ambiguity_flag": freq_ambiguity,
        "spliced_conditions_flag": spliced_conditions,
        "risk_flags": risk_flags,
    }


def extract_paper_claims(record: LiteraturePaperRecord) -> List[Dict[str, Any]]:
    """Decompose a LiteraturePaperRecord into per-device / per-condition keyed claims.

    Every claim carries the explicit 11-tuple ``claim_key``:
    ``(paper_id, device_id, material, geometry, measurement_type, temperature_K, bias_V,
       freq_hz, lambda_signal_um, lambda_cutoff_um, noise_method)``.
    """
    rq = record.reported_quality
    rm = record.reported_metrics
    notes = rm.get("measurement_notes") or ""
    notes_lc = notes.lower()
    title_lc = record.title.lower()
    wl_info = _extract_signal_and_cutoff_wavelengths_um(record)

    claims: List[Dict[str, Any]] = []

    # Determine actual primary material string when record.material == "other"
    primary_mat = record.material
    if record.material == "other":
        lig_and_notes = ((rq.get("ligand_or_passivation") or "") + " " + notes)
        if re.search(r"\bInAs\b", lig_and_notes):
            primary_mat = "InAs"
        elif re.search(r"\bSi\s+NCs?\b|\bSi\s+nanocrystals?\b", lig_and_notes):
            primary_mat = "Si"

    # 1. Transport / Local-Spectroscopy / Theory claim when non-detector or dual-claim
    has_transport_or_film_claim = (
        record.category in ("superlattice_transport", "coupled_film_transport")
        or rm.get("mobility_cm2_Vs") is not None
        or rm.get("conductivity_S_cm") is not None
    )
    if record.category == "theory_or_review":
        claims.append(
            {
                "claim_id": f"{record.paper_id}::theory_or_review_primary",
                "claim_domain": "theory_or_review",
                "in_cqd_model_domain": primary_mat in SUPPORTED_CQD_MATERIALS,
                "claim_key": {
                    "paper_id": record.paper_id,
                    "device_id": "theory_or_review_reference",
                    "material": primary_mat,
                    "geometry": rq.get("lattice_topology") or "unspecified",
                    "measurement_type": "theory_or_review",
                    "temperature_K": rq.get("temperature_K"),
                    "bias_V": rq.get("bias_V"),
                    "freq_hz": rq.get("modulation_freq_hz"),
                    "lambda_signal_um": wl_info["lambda_signal_um"],
                    "lambda_cutoff_um": wl_info["lambda_cutoff_um"],
                    "noise_method": None,
                },
                "core_diameter_nm_override": rq.get("core_diameter_nm"),
                "reported_claim_metrics": {
                    "mobility_cm2_Vs": rm.get("mobility_cm2_Vs"),
                    "optical_gap_eV": rm.get("optical_gap_eV"),
                },
            }
        )
    elif has_transport_or_film_claim:
        is_local_sts = ("stm/sts" in notes_lc or "sts gives average qd and neck bandgaps" in notes_lc)
        m_type = (
            "local_sts_and_eels_spectroscopy"
            if is_local_sts
            else (
                "fet_or_hall_transport"
                if rm.get("mobility_cm2_Vs") is not None
                else "structural_or_qualitative_transport"
            )
        )
        # Do not attach a separate detector's bias/chopper frequency to a transport claim (e.g. P07)
        tr_bias = rq.get("bias_V")
        tr_freq = rq.get("modulation_freq_hz")
        if record.category == "ir_photodetector":
            tr_bias = None
            tr_freq = None
        elif rm.get("d_star_jones") is not None:
            if any("photocurrent" in (q.get("quote") or "").lower() for q in record.evidence_quotes if q.get("field") == "bias_V"):
                tr_bias = None
            if any("blackbody" in (q.get("quote") or "").lower() or "chopper" in (q.get("quote") or "").lower() for q in record.evidence_quotes if q.get("field") == "modulation_freq_hz"):
                tr_freq = None

        claims.append(
            {
                "claim_id": f"{record.paper_id}::transport_primary",
                "claim_domain": "local_spectroscopy" if is_local_sts else "transport",
                "in_cqd_model_domain": primary_mat in SUPPORTED_CQD_MATERIALS,
                "claim_key": {
                    "paper_id": record.paper_id,
                    "device_id": "transport_primary_device",
                    "material": primary_mat,
                    "geometry": (rq.get("lattice_topology") or "coupled_cqd_film")[:96],
                    "measurement_type": m_type,
                    "temperature_K": rq.get("temperature_K"),
                    "bias_V": tr_bias,
                    "freq_hz": tr_freq,
                    "lambda_signal_um": None,
                    "lambda_cutoff_um": None,
                    "noise_method": None,
                },
                "core_diameter_nm_override": rq.get("core_diameter_nm"),
                "reported_claim_metrics": {
                    "mobility_cm2_Vs": rm.get("mobility_cm2_Vs"),
                    "electron_mobility_cm2_Vs": rm.get("electron_mobility_cm2_Vs"),
                    "hole_mobility_cm2_Vs": rm.get("hole_mobility_cm2_Vs"),
                    "conductivity_S_cm": rm.get("conductivity_S_cm"),
                    "optical_gap_eV": rm.get("optical_gap_eV") if not is_local_sts else None,
                    "sts_qd_bandgap_eV": rm.get("optical_gap_eV") if is_local_sts else None,
                },
            }
        )

    # 2. Photodetector claims (NEVER bypassed by record.category!)
    is_detector_paper = (record.category == "ir_photodetector") or (rm.get("d_star_jones") is not None)
    if not is_detector_paper:
        return claims

    is_fpa_primary = ("focal plane array" in title_lc or "for the fpa" in notes_lc)
    freq_is_speed_only = bool(
        re.search(
            r"modulation\s+frequency\s+used\s+for\s+response[- ]speed\s+measurements,\s*not\s+a\s+stated\s+noise\s+bandwidth",
            notes_lc,
        )
    )

    # Detect separate detector diameter & temperature in dual-claim transport+detector papers (e.g. P07 9.0 nm at 80 K)
    # with sentence-level context tracking so anaphoric follow-ups ("Its dots were 9 nm...") bind to detector context
    # and transport diameters / pixel dimensions in um never leak into the detector dot diameter.
    det_diam = rq.get("core_diameter_nm")
    det_temp = rq.get("temperature_K")
    det_mu_e: Optional[float] = None
    has_transport_cue_in_notes = bool(
        re.search(r"\b(?:transport|fet|fets|transistors?|hall|field[- ]effect)\b", notes, flags=re.IGNORECASE)
    )
    if (record.category != "ir_photodetector" or has_transport_cue_in_notes) and rm.get("d_star_jones") is not None:
        norm_det_n = re.sub(
            r"\b(?:fig|figs|eq|eqs|ref|refs|supplementary|vs|al|approx)\.\s*",
            "fig ",
            _normalize_minus(notes),
            flags=re.IGNORECASE,
        )
        ordered_sents = [
            cl.strip()
            for cl in re.split(r";+|\.(?!\d)(?:\s+|$)|\n+", norm_det_n)
            if cl.strip()
        ]
        det_clauses: List[str] = []
        active_ctx = "unknown"
        for sent in ordered_sents:
            has_det_cue = bool(
                re.search(
                    r"\b(?:photodetector|detector|photodiode|photoconductor|photocurrent|photoresponse|"
                    r"detectivity|responsivity|imager|fpa)\w*\b|d\*\s*[=≈~]?|\bjones\b",
                    sent,
                    flags=re.IGNORECASE,
                )
            )
            has_tr_cue = bool(
                re.search(
                    r"\b(?:transport|fet|fets|transistor|transistors|hall|field[- ]effect|gate[- ]dielectric)\b",
                    sent,
                    flags=re.IGNORECASE,
                )
            )
            has_tr_metric_only = (not has_det_cue) and bool(
                re.search(r"\bmobilit(?:y|ies)\b|\bconductivit(?:y|ies)\b|\bsheet\s+conductance\b", sent, re.IGNORECASE)
            )
            is_anaphoric_continuation = bool(
                re.search(
                    r"\b(?:its|their|the|these|those|this)\s+(?:dots?|qds?|ncs?|nanocrystals?|quantum\s+dots?|"
                    r"particles?|active\s+layer|device|detector|film|pixels?)\b"
                    r"|\b(?:they|it)\s+(?:were|was|had|have|has|used|compris\w*|consist\w*)\b"
                    r"|\b(?:dot|qd|nc|core|nanocrystal)\s+(?:diameter|size)\b",
                    sent,
                    flags=re.IGNORECASE,
                )
            )
            if has_det_cue and not has_tr_cue:
                active_ctx = "detector"
                det_clauses.append(sent)
            elif has_tr_cue and not has_det_cue:
                active_ctx = "transport"
            elif has_det_cue and has_tr_cue:
                for sub_s in re.split(r",|\bwhile\b|\bwhereas\b", sent, flags=re.IGNORECASE):
                    if re.search(
                        r"\b(?:photodetector|detector|photodiode|photoconductor|photocurrent|detectivity|responsivity)\w*\b"
                        r"|d\*\s*[=≈~]?|\bjones\b",
                        sub_s,
                        flags=re.IGNORECASE,
                    ):
                        det_clauses.append(sub_s.strip())
                active_ctx = "detector"
            else:
                if active_ctx == "detector" and is_anaphoric_continuation and not has_tr_metric_only:
                    det_clauses.append(sent)
                elif has_tr_metric_only:
                    active_ctx = "transport"

        for d_cl in det_clauses:
            for m_nm in re.finditer(
                r"(?<![A-Za-z0-9.µμ])(\d+(?:\.\d+)?)\s*(?:(?:±|\+/-)\s*\d+(?:\.\d+)?\s*)?[-\s]?nm\b"
                r"(?!\s*[-\s]?(?:nanogap|channel|gap|thick\w*|film|layer|electrode|contact|laser|pitch|spacing|interdot|wavelength|excitation))",
                d_cl,
                flags=re.IGNORECASE,
            ):
                cand_nm = float(m_nm.group(1))
                if 1.5 <= cand_nm <= 40.0:
                    det_diam = cand_nm
                    break
            for m_tk in re.finditer(
                r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*k\b",
                d_cl,
                flags=re.IGNORECASE,
            ):
                cand_tk = float(m_tk.group(1))
                if 1.0 <= cand_tk <= 600.0:
                    det_temp = cand_tk
                    break
        if record.category != "ir_photodetector":
            m_dmu = re.search(r"(?:mu_e|μ_?e)\s*[=≈~]\s*(\d+(?:\.\d+)?)", notes, flags=re.IGNORECASE)
            if m_dmu:
                det_mu_e = float(m_dmu.group(1))

    # Detect room-temperature (including "RT" and explicit 290-305 K) gain-amplified EQE vs cooled D* (e.g. P17 200 K).
    # Never fall back to full notes or unrelated ambient/electronics sentences when EQE has local temperature evidence.
    eqe_raw = rm.get("eqe_pct")
    room_temp_gain_eqe_split = False
    rt_gain_temp_K = 300.0
    if (
        eqe_raw is not None
        and float(eqe_raw) > 100.0
        and det_temp is not None
        and float(det_temp) < 270.0
    ):
        norm_n = re.sub(
            r"\b(?:fig|figs|eq|eqs|ref|refs|supplementary|vs|al|approx)\.\s*",
            "fig ",
            _normalize_minus(notes),
            flags=re.IGNORECASE,
        )
        all_note_sents = [
            cl.strip()
            for cl in re.split(r";+|\.(?!\d)(?:\s+|$)|\n+", norm_n)
            if cl.strip()
        ]
        eqe_clauses: List[str] = []
        for idx_sent, s_txt in enumerate(all_note_sents):
            is_eqe_s = bool(
                re.search(
                    r"\b(?:eqe|quantum\s+efficiency|responsivity)\b|ka/w|\ba/w\b|\bphotocurrent\s+gain\b",
                    s_txt,
                    flags=re.IGNORECASE,
                )
            )
            if is_eqe_s:
                eqe_clauses.append(s_txt)
                has_local_t = bool(
                    re.search(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?\s*(?:k|°?\s*c)\b|\broom[- ]temperature\b|\brt\b", s_txt, re.IGNORECASE)
                )
                if not has_local_t and idx_sent + 1 < len(all_note_sents):
                    nxt = all_note_sents[idx_sent + 1]
                    if re.search(r"^(?:it|this(?:\s+eqe|\s+responsivity)?)\s+(?:was|is)\b", nxt, re.IGNORECASE):
                        eqe_clauses.append(nxt)

        local_eqe_matches_det_temp = False
        candidate_rt_temp: Optional[float] = None
        for sp_txt in eqe_clauses:
            sp_lc = sp_txt.lower()
            if re.search(r"\belectronics\b|\bblackbody\b", sp_lc) and not re.search(r"\beqe\b|\bresponsivity\b", sp_lc):
                continue
            local_kelvins = [
                float(mk.group(1))
                for mk in re.finditer(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*k\b", sp_txt, flags=re.IGNORECASE)
                if 1.0 <= float(mk.group(1)) <= 600.0
            ]
            if any(abs(tk - float(det_temp)) <= 1.0 for tk in local_kelvins):
                local_eqe_matches_det_temp = True
                break
            rt_kelvins = [tk for tk in local_kelvins if 290.0 <= tk <= 305.0]
            if rt_kelvins:
                candidate_rt_temp = float(rt_kelvins[0])
            elif (
                "room temperature" in sp_lc
                or "room-temperature" in sp_lc
                or re.search(r"\brt\b", sp_lc)
                or re.search(r"(?<![A-Za-z0-9.])2[0-9](?:\.\d+)?\s*°?\s*c\b", sp_lc)
            ):
                candidate_rt_temp = 300.0

        if (not local_eqe_matches_det_temp) and (candidate_rt_temp is not None):
            room_temp_gain_eqe_split = True
            rt_gain_temp_K = float(candidate_rt_temp)

    primary_eqe = None if room_temp_gain_eqe_split else eqe_raw
    separate_gain_eqe = (
        float(eqe_raw) if (room_temp_gain_eqe_split and eqe_raw is not None) else None
    )

    # Unit-invariant (V & mV, 1000 mV == 1 V) per-observable bias role extraction & condition matching
    det_bias = rq.get("bias_V")
    j_dark_val = rm.get("j_dark_A_cm2")
    r0a_val = rm.get("r0a_ohm_cm2")
    bias_roles = _extract_bias_roles_V(notes, is_fpa_primary_claim=is_fpa_primary)
    jd_biases = bias_roles["j_dark_biases_V"]
    ds_biases = bias_roles["dstar_biases_V"]
    eqe_biases = bias_roles["eqe_biases_V"]
    fpa_dstar_biases = bias_roles["fpa_dstar_biases_V"]
    fpa_eqe_biases = bias_roles["fpa_eqe_biases_V"]
    general_biases = bias_roles["general_biases_V"]

    quote_biases_zero = any(
        abs(vq) <= 1.0e-9
        for q in record.evidence_quotes
        for vq in _extract_voltage_tokens_V(q.get("quote") or "")
    )
    zero_bias_noise_split = bool(
        det_bias is not None
        and float(det_bias) < 0.0
        and r0a_val is not None
        and (any(abs(vd) <= 1.0e-9 for vd in ds_biases) or quote_biases_zero)
    )

    # Primary D* bias MUST come from D*/detectivity (or shared setup), NEVER from EQE or dark current!
    # Matched dark-current bias requires BOTH an affirmatively parsed J_dark bias AND an affirmatively parsed D* bias.
    fpa_unmatched_dark_bias_split = False
    primary_det_bias_exact: Optional[Fraction] = None
    if zero_bias_noise_split:
        primary_det_bias: Optional[float] = 0.0
        primary_det_bias_exact = Fraction(0, 1)
        primary_j_dark: Optional[float] = None
        j_dark_bias_matched = False
    elif is_fpa_primary:
        dark_entries = bias_roles.get("dark_current_entries", [])
        fpa_dstar_entries = bias_roles.get("fpa_dstar_entries", [])
        target_dstar_val = rm.get("d_star_jones")

        # Permutation-invariant, exact-rational value-bound join on the selected primary D* value:
        # zero greedy deduplication; requires exactly one unique signed exact SI bias per selected D*.
        resolved_fpa_dstar_bias_exact: Optional[Fraction] = None
        if fpa_dstar_entries:
            if target_dstar_val is not None and math.isfinite(float(target_dstar_val)) and float(target_dstar_val) > 0.0:
                td_exact = Fraction(str(float(target_dstar_val)))
                matching_d_entries = [
                    e for e in fpa_dstar_entries
                    if e.get("d_star_exact_jones") is not None
                    and e["d_star_exact_jones"] == td_exact
                ]
            else:
                matching_d_entries = list(fpa_dstar_entries)

            if matching_d_entries and not any(bool(e.get("ambiguous")) for e in matching_d_entries):
                matched_d_biases_exact: set[Fraction] = set()
                for e in matching_d_entries:
                    for vb in e.get("biases_exact_V", ()):
                        matched_d_biases_exact.add(vb)
                if len(matched_d_biases_exact) == 1:
                    resolved_fpa_dstar_bias_exact = next(iter(matched_d_biases_exact))

        if resolved_fpa_dstar_bias_exact is not None:
            primary_det_bias_exact = resolved_fpa_dstar_bias_exact
            primary_det_bias = float(resolved_fpa_dstar_bias_exact)
            # Bind device, affirmative status, exact dark-current value, and exact signed SI bias together.
            def _bias_matches(entry: Dict[str, Any]) -> bool:
                eb_exact = entry.get("biases_exact_V")
                if eb_exact is not None:
                    return primary_det_bias_exact in eb_exact
                return any(
                    Fraction(str(float(jb))) == primary_det_bias_exact
                    for jb in entry.get("biases_V", ())
                    if math.isfinite(float(jb))
                )

            non_fpa_claimed_exact: List[Fraction] = [
                e["j_dark_exact_A_cm2"]
                for e in dark_entries
                if e.get("scope") in ("single_pixel", "other_device")
                and e.get("affirmative")
                and e.get("j_dark_exact_A_cm2") is not None
            ]
            j_dark_val_exact = (
                Fraction(str(float(j_dark_val)))
                if (j_dark_val is not None and math.isfinite(float(j_dark_val)))
                else None
            )
            j_dark_claimed_by_other_device = bool(
                j_dark_val_exact is not None
                and any(v == j_dark_val_exact for v in non_fpa_claimed_exact)
            )
            fpa_entries = [e for e in dark_entries if e.get("scope") == "fpa"]
            fpa_negated = any(
                (not e.get("affirmative")) and (not e.get("biases_exact_V") and not e.get("biases_V") or _bias_matches(e))
                for e in fpa_entries
            )
            matched_fpa_aff = [e for e in fpa_entries if e.get("affirmative") and _bias_matches(e)]
            sel_entries = [e for e in dark_entries if e.get("scope") == "selected"]
            matched_sel_aff = [e for e in sel_entries if e.get("affirmative") and _bias_matches(e)]

            def _resolve_entries_value(entries: Sequence[Dict[str, Any]]) -> Tuple[Optional[float], Optional[Fraction], bool]:
                if not entries or any(bool(e.get("ambiguous")) for e in entries):
                    return None, None, False
                parsed_exact: set[Fraction] = set()
                for e in entries:
                    ev_ex = e.get("j_dark_exact_A_cm2")
                    if ev_ex is not None:
                        parsed_exact.add(ev_ex)
                if len(parsed_exact) > 1:
                    # Contradictory exact dark-current values at the same operating bias -> fail closed
                    return None, None, False
                if len(parsed_exact) == 1:
                    v_ex = next(iter(parsed_exact))
                    return float(v_ex), v_ex, True
                if j_dark_val_exact is not None and not j_dark_claimed_by_other_device:
                    return float(j_dark_val), j_dark_val_exact, True
                return None, None, False

            primary_j_dark = None
            j_dark_bias_matched = False
            any_ambig_at_bias = any(
                bool(e.get("ambiguous")) and ((not e.get("biases_exact_V") and not e.get("biases_V")) or _bias_matches(e))
                for e in dark_entries
            )
            if fpa_negated or any_ambig_at_bias:
                primary_j_dark = None
                j_dark_bias_matched = False
            else:
                cand_val: Optional[float] = None
                cand_exact: Optional[Fraction] = None
                cand_ok = False
                winning_entries: List[Dict[str, Any]] = []
                if matched_fpa_aff:
                    winning_entries = list(matched_fpa_aff)
                    cand_val, cand_exact, cand_ok = _resolve_entries_value(matched_fpa_aff)
                elif not fpa_entries and sel_entries and matched_sel_aff:
                    winning_entries = list(matched_sel_aff)
                    cand_val, cand_exact, cand_ok = _resolve_entries_value(matched_sel_aff)

                if cand_ok and cand_exact is not None:
                    win_ids = {id(e) for e in winning_entries}
                    other_entries = [
                        e for e in dark_entries
                        if id(e) not in win_ids and e.get("scope") != "fpa"
                    ]

                    def _entry_cites_exact_value(entry: Dict[str, Any], target_ex: Fraction) -> bool:
                        ev_ex = entry.get("j_dark_exact_A_cm2")
                        if ev_ex is not None and ev_ex == target_ex:
                            return True
                        return any(
                            vv == target_ex
                            for vv in entry.get("veto_j_dark_exact_A_cm2", ())
                            if vv is not None
                        )

                    conflicting_other_owner = any(
                        _entry_cites_exact_value(e, cand_exact)
                        or (
                            _bias_matches(e)
                            and e.get("j_dark_exact_A_cm2") is None
                            and e.get("j_dark_A_cm2") is None
                        )
                        for e in other_entries
                    )
                    if conflicting_other_owner:
                        cand_val, cand_ok = None, False
                primary_j_dark, j_dark_bias_matched = cand_val, cand_ok
            fpa_unmatched_dark_bias_split = bool(j_dark_val is not None and not j_dark_bias_matched)
        else:
            bias_from_non_dstar = bool(
                jd_biases
                or eqe_biases
                or fpa_eqe_biases
                or any(
                    ("dark current" in (q.get("quote") or "").lower() or "eqe" in (q.get("quote") or "").lower())
                    and "detectivity" not in (q.get("quote") or "").lower()
                    and "d*" not in (q.get("quote") or "").lower()
                    for q in record.evidence_quotes
                    if "bias_v" in (q.get("field") or "").lower()
                )
            )
            if bias_from_non_dstar:
                primary_det_bias = None
                primary_j_dark = None
                j_dark_bias_matched = False
                fpa_unmatched_dark_bias_split = j_dark_val is not None
            else:
                primary_det_bias = det_bias
                j_dark_bias_matched = bool(
                    j_dark_val is not None
                    and primary_det_bias is not None
                    and jd_biases
                    and any(abs(jb - float(primary_det_bias)) <= 1.0e-6 for jb in jd_biases)
                )
                primary_j_dark = j_dark_val if j_dark_bias_matched else None
                fpa_unmatched_dark_bias_split = bool(j_dark_val is not None and not j_dark_bias_matched)
    else:
        if ds_biases:
            if det_bias is not None and any(abs(float(det_bias) - db) <= 1.0e-6 for db in ds_biases):
                primary_det_bias = float(det_bias)
            else:
                primary_det_bias = float(ds_biases[0])
        else:
            det_bias_from_other_obs_only = bool(
                det_bias is not None
                and not general_biases
                and (
                    (jd_biases and any(abs(float(det_bias) - jb) <= 1.0e-6 for jb in jd_biases))
                    or (eqe_biases and any(abs(float(det_bias) - eb) <= 1.0e-6 for eb in eqe_biases))
                )
                and not any(
                    tok in (q.get("quote") or "").lower()
                    for q in record.evidence_quotes
                    if "bias_v" in (q.get("field") or "").lower()
                    for tok in ("d*", "detectivity", "photocurrent", "noise")
                )
            )
            primary_det_bias = None if det_bias_from_other_obs_only else det_bias
        primary_j_dark = j_dark_val
        j_dark_bias_matched = bool(
            primary_j_dark is not None
            and primary_det_bias is not None
            and jd_biases
            and any(abs(jb - float(primary_det_bias)) <= 1.0e-6 for jb in jd_biases)
        )

    if is_fpa_primary:
        fpa_eqe_entries = bias_roles.get("fpa_eqe_entries", [])
        non_fpa_eqe_entries = bias_roles.get("non_fpa_eqe_entries", [])
        te_exact = (
            Fraction(str(float(primary_eqe)))
            if (primary_eqe is not None and math.isfinite(float(primary_eqe)) and float(primary_eqe) >= 0.0)
            else None
        )
        has_ambig_non_fpa_eqe = any(
            bool(e.get("ambiguous")) or e.get("scope") == "ambiguous"
            for e in non_fpa_eqe_entries
        )
        if fpa_eqe_entries:
            if te_exact is not None:
                matching_eqe_entries = [
                    e for e in fpa_eqe_entries
                    if e.get("eqe_exact_pct") is not None
                    and e["eqe_exact_pct"] == te_exact
                ]
                conflicting_eqe_at_bias = bool(
                    primary_det_bias_exact is not None
                    and any(
                        e.get("eqe_exact_pct") is not None
                        and e["eqe_exact_pct"] != te_exact
                        and primary_det_bias_exact in e.get("biases_exact_V", ())
                        for e in fpa_eqe_entries
                    )
                )
                conflicting_unbiased_eqe = any(
                    e.get("eqe_exact_pct") is not None
                    and e["eqe_exact_pct"] != te_exact
                    and not e.get("biases_exact_V")
                    for e in fpa_eqe_entries
                )
            else:
                matching_eqe_entries = list(fpa_eqe_entries)
                conflicting_eqe_at_bias = False
                conflicting_unbiased_eqe = False

            if (
                has_ambig_non_fpa_eqe
                or conflicting_eqe_at_bias
                or conflicting_unbiased_eqe
                or not matching_eqe_entries
                or any(bool(e.get("ambiguous")) for e in matching_eqe_entries)
            ):
                eqe_bias_mismatched = True
            else:
                matched_eqe_biases_exact: set[Fraction] = set()
                for e in matching_eqe_entries:
                    for vb in e.get("biases_exact_V", ()):
                        matched_eqe_biases_exact.add(vb)
                if not matched_eqe_biases_exact:
                    eqe_bias_mismatched = False
                elif primary_det_bias_exact is None:
                    eqe_bias_mismatched = True
                else:
                    eqe_bias_mismatched = matched_eqe_biases_exact != {primary_det_bias_exact}
        elif non_fpa_eqe_entries and (
            has_ambig_non_fpa_eqe
            or (
                te_exact is not None
                and any(e.get("eqe_exact_pct") == te_exact for e in non_fpa_eqe_entries)
            )
        ):
            # Target EQE is explicitly attributed to a non-FPA device OR an unresolved/ambiguous %
            # appeared with no affirmative FPA EQE entry -> abstain instead of using structured EQE.
            eqe_bias_mismatched = True
        else:
            eqe_bias_mismatched = False
    else:
        eqe_bias_mismatched = bool(
            eqe_biases
            and (
                primary_det_bias is None
                or all(abs(eb - float(primary_det_bias)) > 1.0e-6 for eb in eqe_biases)
            )
        )

    r0a_bias_matched = (primary_det_bias is None) or (abs(float(primary_det_bias)) <= 1.0e-12)

    prov_primary = _classify_noise_and_condition_provenance(
        notes,
        is_fpa_primary_claim=is_fpa_primary,
        bias_v=primary_det_bias,
        j_dark_present=(primary_j_dark is not None),
    )

    det_device_id = (
        "planar_pn_FPA_primary"
        if is_fpa_primary
        else (
            f"photodetector_{det_diam:.1f}nm"
            if (record.category != "ir_photodetector" and det_diam is not None)
            else f"photodetector_{primary_mat}_primary"
        )
    )
    det_freq = None if freq_is_speed_only else rq.get("modulation_freq_hz")

    claims.append(
        {
            "claim_id": f"{record.paper_id}::detector_primary",
            "claim_domain": "photodetector",
            "is_primary_detector_claim": True,
            "in_cqd_model_domain": primary_mat in SUPPORTED_CQD_MATERIALS,
            "claim_key": {
                "paper_id": record.paper_id,
                "device_id": det_device_id,
                "material": primary_mat,
                "geometry": (
                    "focal_plane_array_planar_pn"
                    if is_fpa_primary
                    else ("vertical_photodiode" if r0a_val is not None or (primary_det_bias is not None and float(primary_det_bias) <= 0.0) else "planar_photoconductor")
                ),
                "measurement_type": "specific_detectivity",
                "temperature_K": det_temp,
                "bias_V": primary_det_bias,
                "freq_hz": det_freq,
                "lambda_signal_um": wl_info["lambda_signal_um"],
                "lambda_cutoff_um": wl_info["lambda_cutoff_um"],
                "noise_method": prov_primary["noise_method"],
            },
            "core_diameter_nm_override": det_diam,
            "temperature_K_override": det_temp,
            "fov_deg": rq.get("fov_deg"),
            "freq_is_speed_test_only": freq_is_speed_only,
            "speed_test_modulation_freq_hz": rq.get("modulation_freq_hz") if freq_is_speed_only else None,
            "separate_gain_eqe_reported": separate_gain_eqe,
            "eqe_bias_mismatched": eqe_bias_mismatched,
            "j_dark_matched_bias": j_dark_bias_matched,
            "r0a_matched_bias": r0a_bias_matched,
            "is_fpa_primary_claim": is_fpa_primary,
            "claim_notes": notes,
            "reported_claim_metrics": {
                "d_star_jones": rm.get("d_star_jones"),
                "eqe_pct": primary_eqe,
                "j_dark_A_cm2": primary_j_dark,
                "r0a_ohm_cm2": r0a_val if r0a_bias_matched else None,
                "electron_mobility_cm2_Vs": det_mu_e,
            },
        }
    )

    # Optional secondary split claims (zero cross-condition mixing):
    if (
        room_temp_gain_eqe_split
        and eqe_raw is not None
    ):
        claims.append(
            {
                "claim_id": f"{record.paper_id}::gain_eqe_room_temp",
                "claim_domain": "photodetector_gain_responsivity",
                "is_primary_detector_claim": False,
                "in_cqd_model_domain": primary_mat in SUPPORTED_CQD_MATERIALS,
                "claim_key": {
                    "paper_id": record.paper_id,
                    "device_id": f"photodetector_{primary_mat}_room_temp_gain",
                    "material": primary_mat,
                    "geometry": "planar_photoconductor",
                    "measurement_type": "gain_amplified_eqe_responsivity",
                    "temperature_K": rt_gain_temp_K,
                    "bias_V": rq.get("bias_V"),
                    "freq_hz": None,
                    "lambda_signal_um": wl_info["lambda_signal_um"],
                    "lambda_cutoff_um": wl_info["lambda_cutoff_um"],
                    "noise_method": None,
                },
                "reported_claim_metrics": {
                    "eqe_pct": float(eqe_raw),
                    "d_star_jones": None,
                },
            }
        )

    if is_fpa_primary and prov_primary["comparator_single_pixel_shot_or_calc_noise"]:
        m_sp = re.search(
            r"above\s+(\d+(?:\.\d+)?e\d+)\s*jones\s+for\s+single[- ]pixel",
            notes_lc,
        )
        sp_dstar = float(m_sp.group(1)) if m_sp else None
        sp_notes = "Single-pixel detector comparator under theoretical noise; includes calculated Johnson noise and shot noise."
        claims.append(
            {
                "claim_id": f"{record.paper_id}::detector_single_pixel_comparator",
                "claim_domain": "photodetector",
                "is_primary_detector_claim": False,
                "in_cqd_model_domain": primary_mat in SUPPORTED_CQD_MATERIALS,
                "claim_key": {
                    "paper_id": record.paper_id,
                    "device_id": "single_pixel_planar_pn_Fig2E",
                    "material": primary_mat,
                    "geometry": "single_pixel_planar_pn",
                    "measurement_type": "single_pixel_theoretical_noise_detectivity",
                    "temperature_K": rq.get("temperature_K"),
                    "bias_V": None,
                    "freq_hz": None,
                    "lambda_signal_um": None,
                    "lambda_cutoff_um": wl_info["lambda_cutoff_um"],
                    "noise_method": "modeled_or_shot_noise_equation",
                },
                "core_diameter_nm_override": det_diam,
                "temperature_K_override": rq.get("temperature_K"),
                "fov_deg": rq.get("fov_deg"),
                "freq_is_speed_test_only": False,
                "separate_gain_eqe_reported": None,
                "j_dark_matched_bias": False,
                "r0a_matched_bias": False,
                "is_fpa_primary_claim": False,
                "claim_notes": sp_notes,
                "reported_claim_metrics": {
                    "d_star_jones": sp_dstar,
                    "eqe_pct": None,
                    "j_dark_A_cm2": None,
                    "r0a_ohm_cm2": None,
                },
            }
        )

    if (zero_bias_noise_split or fpa_unmatched_dark_bias_split) and j_dark_val is not None:
        dark_claim_bias = jd_biases[0] if jd_biases else det_bias
        dark_claim_id = (
            f"{record.paper_id}::dark_current_reverse_bias"
            if zero_bias_noise_split
            else f"{record.paper_id}::dark_current_detector_bias"
        )
        claims.append(
            {
                "claim_id": dark_claim_id,
                "claim_domain": "photodetector_dark_current",
                "is_primary_detector_claim": False,
                "in_cqd_model_domain": primary_mat in SUPPORTED_CQD_MATERIALS,
                "claim_key": {
                    "paper_id": record.paper_id,
                    "device_id": f"photodiode_{primary_mat}_reverse_bias" if zero_bias_noise_split else f"detector_{primary_mat}_dark_current",
                    "material": primary_mat,
                    "geometry": "vertical_photodiode" if zero_bias_noise_split else "single_pixel_planar_pn",
                    "measurement_type": "reverse_bias_dark_current" if zero_bias_noise_split else "detector_dark_current",
                    "temperature_K": rq.get("temperature_K"),
                    "bias_V": dark_claim_bias,
                    "freq_hz": None,
                    "lambda_signal_um": wl_info["lambda_signal_um"],
                    "lambda_cutoff_um": wl_info["lambda_cutoff_um"],
                    "noise_method": None,
                },
                "reported_claim_metrics": {
                    "j_dark_A_cm2": float(j_dark_val),
                    "d_star_jones": None,
                },
            }
        )

    # Secondary target-CQD substudy on an out-of-domain primary paper (e.g. P20 PbS-I / PbS-LDP at -0.1 V / -100 mV)
    if record.material == "other":
        norm_notes_sub = re.sub(
            r"\b(?:fig|figs|eq|eqs|ref|refs|supplementary|vs|al|approx)\.\s*",
            "fig ",
            _normalize_minus(notes),
            flags=re.IGNORECASE,
        )
        pbs_clauses = [
            cl.strip()
            for cl in re.split(r";+|\.(?!\d)(?:\s+|$)|\n+", norm_notes_sub)
            if cl.strip()
            and re.search(r"\bpbs(?:[- ](?:i|ldp|hdp|cqd|qd))?\b", cl, flags=re.IGNORECASE)
            and re.search(r"(?:d\*|\bdetectivity\b).*?\bjones\b", cl, flags=re.IGNORECASE)
        ]
        for pbs_cl in pbs_clauses:
            # Remove trailing parenthetical comparator (e.g. "(up from 3.8e11 Jones for PbS-HDP)") when extracting LDP headline D*
            pbs_cl_main = re.sub(r"\(\s*(?:up|down|compared|vs\.?|versus)\s+[^)]*\)", "", pbs_cl, flags=re.IGNORECASE)
            m_dstar_pbs = re.search(
                r"(?:(?:shot[- ]noise[- ]?(?:calculated|estimated|derived|limited|computed|inferred|based|modeled|modelled)\s+)?"
                r"(?:d\*|\bdetectivity\b))\s*(?:=|≈|~|is|of|reaches|reaching|:)?\s*(\d+(?:\.\d+)?e[+-]?\d+)\s*jones",
                pbs_cl_main,
                flags=re.IGNORECASE,
            )
            if not m_dstar_pbs:
                continue
            pbs_dstar = float(m_dstar_pbs.group(1))

            pbs_jd: Optional[float] = None
            m_jd_acm2 = re.search(r"\(?(\d+(?:\.\d+)?e[+-]?\d+)\s*a/cm\^?2\)?", pbs_cl, flags=re.IGNORECASE)
            if m_jd_acm2:
                pbs_jd = float(m_jd_acm2.group(1))
            else:
                m_jd_macm2 = re.search(r"(\d+(?:\.\d+)?e[+-]?\d+)\s*ma/cm\^?2", pbs_cl, flags=re.IGNORECASE)
                if m_jd_macm2:
                    pbs_jd = float(m_jd_macm2.group(1)) * 1.0e-3

            # Extract bias(es) inside the PbS substudy clause, checking dark vs D* bias separately if multiple exist
            pbs_v_tokens = _extract_voltage_tokens_V(pbs_cl)
            pbs_ds_bias: Optional[float] = None
            pbs_jd_bias: Optional[float] = None
            if len(pbs_v_tokens) == 1:
                pbs_ds_bias = pbs_v_tokens[0]
                if pbs_jd is not None and _DARK_OBS_RE.search(pbs_cl):
                    pbs_jd_bias = pbs_v_tokens[0]
            elif len(pbs_v_tokens) >= 2:
                for sub_p in re.split(r",|\band\b", pbs_cl, flags=re.IGNORECASE):
                    sv_p = _extract_voltage_tokens_V(sub_p)
                    if not sv_p:
                        continue
                    if _DARK_OBS_RE.search(sub_p) and pbs_jd_bias is None:
                        pbs_jd_bias = sv_p[0]
                    if re.search(r"d\*|\bdetectivity\b", sub_p, re.IGNORECASE) and pbs_ds_bias is None:
                        pbs_ds_bias = sv_p[0]
                if pbs_ds_bias is None:
                    pbs_ds_bias = pbs_v_tokens[-1]

            pbs_bias_matched = bool(
                pbs_jd is not None
                and pbs_jd_bias is not None
                and pbs_ds_bias is not None
                and abs(pbs_jd_bias - pbs_ds_bias) <= 1.0e-6
            )
            pbs_prov = _classify_noise_and_condition_provenance(
                pbs_cl,
                is_fpa_primary_claim=False,
                bias_v=pbs_ds_bias,
                j_dark_present=(pbs_jd is not None),
            )
            pbs_noise_method = pbs_prov["noise_method"]
            noise_desc = (
                "shot-noise-calculated"
                if pbs_noise_method == "modeled_or_shot_noise_equation"
                else "reported"
            )
            jd_desc = f"with dark current {pbs_jd:.2e} A/cm^2 and " if pbs_jd is not None else "with "
            bias_desc = f"at {pbs_ds_bias} V " if pbs_ds_bias is not None else ""
            pbs_notes = (
                f"Secondary PbS-I / PbS-LDP photodetector validation substudy {bias_desc}"
                f"{jd_desc}{noise_desc} D* = {pbs_dstar:.2e} Jones."
            )
            claims.append(
                {
                    "claim_id": f"{record.paper_id}::substudy_PbS_LDP",
                    "claim_domain": "photodetector",
                    "is_primary_detector_claim": False,
                    "is_target_cqd_substudy": True,
                    "in_cqd_model_domain": True,
                    "claim_key": {
                        "paper_id": record.paper_id,
                        "device_id": "PbS_I_absorber_PbS_LDP_HTL_substudy",
                        "material": "PbS",
                        "geometry": "vertical_photodiode",
                        "measurement_type": "specific_detectivity",
                        "temperature_K": rq.get("temperature_K"),
                        "bias_V": pbs_ds_bias,
                        "freq_hz": None,
                        "lambda_signal_um": None,
                        "lambda_cutoff_um": None,
                        "noise_method": pbs_noise_method,
                    },
                    "core_diameter_nm_override": None,
                    "temperature_K_override": rq.get("temperature_K"),
                    "fov_deg": None,
                    "freq_is_speed_test_only": False,
                    "separate_gain_eqe_reported": None,
                    "eqe_bias_mismatched": False,
                    "j_dark_matched_bias": pbs_bias_matched,
                    "r0a_matched_bias": False,
                    "is_fpa_primary_claim": False,
                    "claim_notes": pbs_notes,
                    "reported_claim_metrics": {
                        "d_star_jones": pbs_dstar,
                        "eqe_pct": None,
                        "j_dark_A_cm2": pbs_jd,
                        "r0a_ohm_cm2": None,
                    },
                }
            )
            break

    return claims


def evaluate_pecunia_2025_and_blip(
    record: LiteraturePaperRecord,
    *,
    nominal_report: Optional[SuperlatticeTransportReport] = None,
    T_bg_K: float = 300.0,
) -> Dict[str, Any]:
    """Run exact CODATA-2018 SI Planck BLIP & internal metadata/provenance audit on a record's primary detector claim."""
    rm = record.reported_metrics
    d_star_rep = rm.get("d_star_jones")
    is_detector = (record.category == "ir_photodetector") or (d_star_rep is not None)
    if not is_detector:
        return {
            "evaluated": False,
            "is_photodetector_claim": False,
            "detector_classification": "NOT_A_DETECTOR_CLAIM",
            "checklist_kind": "internal_metadata_completeness_checklist",
            "checklist_disclaimer": (
                "Internal equal-weight 8-item metadata completeness score; "
                "not an external Pecunia-2025 compliance pass/fail."
            ),
            "internal_metadata_completeness_score": 1.0,
            "missing_metadata_knobs": [],
            "pecunia_completeness_score": 1.0,
            "missing_pecunia_knobs": [],
            "lambda_signal_um": None,
            "lambda_cutoff_um": None,
            "cutoff_um_used": None,
            "cutoff_is_signal_peak_proxy": False,
            "blip_calculation_status": "not_evaluated",
            "detector_mode": None,
            "noise_method": None,
            "d_star_reported_jones": None,
            "d_star_blip_unity_qe_jones": None,
            "d_star_blip_thin_film_qe_jones": None,
            "d_star_thermal_shot_limit_jones": None,
            "thin_film_qe_assumed": None,
            "qe_scenario_source": None,
            "fov_sensitivity_scenarios": {},
            "exceeds_unity_qe_blip": False,
            "exceeds_hemispherical_180deg_unity_qe_blip": False,
            "exceeds_thin_film_blip": False,
            "gain_inflated_eqe_flag": False,
            "photoconductive_gain_reported_flag": False,
            "shot_noise_or_theoretical_noise_flag": False,
            "comparator_single_pixel_theoretical_noise_flag": False,
            "frequency_or_condition_ambiguity_flag": False,
            "spliced_conditions_flag": False,
            "risk_flags": [],
        }

    claims = extract_paper_claims(record)
    det_claims = [c for c in claims if c["claim_domain"] == "photodetector"]
    primary_claim = next(
        (c for c in det_claims if c.get("is_primary_detector_claim")), det_claims[0]
    )
    ck = primary_claim["claim_key"]
    cm = primary_claim["reported_claim_metrics"]

    # Guard against cross-device spec mismatch (e.g. P07 13.1 nm transport nominal_report vs 9.0 nm detector claim)
    eff_nom_rep = nominal_report
    claim_diam = primary_claim.get("core_diameter_nm_override")
    if (
        eff_nom_rep is not None
        and claim_diam is not None
        and abs(float(eff_nom_rep.spec.core_diameter_nm) - float(claim_diam)) > 1.0e-3
    ):
        det_temp = float(primary_claim.get("temperature_K_override") or eff_nom_rep.spec.temperature_K)
        det_spec = SuperlatticeQualitySpec(
            material=eff_nom_rep.spec.material,
            lattice_topology=eff_nom_rep.spec.lattice_topology,
            core_diameter_nm=float(claim_diam),
            size_polydispersity_frac=eff_nom_rep.spec.size_polydispersity_frac,
            neck_diameter_nm=0.0,
            ligand_length_nm=eff_nom_rep.spec.ligand_length_nm,
            ligand_barrier_eV=eff_nom_rep.spec.ligand_barrier_eV,
            broken_neck_fraction=0.0,
            neck_width_disorder_frac=0.0,
            trap_density_cm3=eff_nom_rep.spec.trap_density_cm3,
            doping_cm3=eff_nom_rep.spec.doping_cm3,
            kappa_matrix=eff_nom_rep.spec.kappa_matrix,
            temperature_K=det_temp,
            supercell_shape=eff_nom_rep.spec.supercell_shape,
            n_disorder_realizations=eff_nom_rep.spec.n_disorder_realizations,
            n_k_twist=eff_nom_rep.spec.n_k_twist,
            seed=eff_nom_rep.spec.seed,
        )
        eff_nom_rep = solve_cqd_superlattice_transport(det_spec)

    if not primary_claim["in_cqd_model_domain"]:
        eff_nom_rep = None

    return _evaluate_detector_claim_metrics(
        title=record.title,
        notes=primary_claim["claim_notes"],
        omitted_quality_knobs=record.omitted_quality_knobs,
        temperature_K=ck["temperature_K"],
        bias_V=ck["bias_V"],
        fov_deg=primary_claim["fov_deg"],
        freq_hz=ck["freq_hz"],
        freq_is_speed_test_only=bool(primary_claim["freq_is_speed_test_only"]),
        lambda_signal_um=ck["lambda_signal_um"],
        lambda_cutoff_um=ck["lambda_cutoff_um"],
        d_star_jones=cm["d_star_jones"],
        eqe_pct=cm["eqe_pct"],
        j_dark_A_cm2=cm["j_dark_A_cm2"],
        j_dark_matched_bias=bool(primary_claim["j_dark_matched_bias"]),
        r0a_ohm_cm2=cm["r0a_ohm_cm2"],
        r0a_matched_bias=bool(primary_claim["r0a_matched_bias"]),
        is_fpa_primary_claim=bool(primary_claim["is_fpa_primary_claim"]),
        separate_gain_eqe_reported=primary_claim["separate_gain_eqe_reported"],
        eqe_bias_mismatched=bool(primary_claim.get("eqe_bias_mismatched", False)),
        nominal_report=eff_nom_rep,
        T_bg_K=T_bg_K,
    )


_MASKED_OUTCOME_METRIC_KEYS: Tuple[str, ...] = (
    "mobility_cm2_Vs",
    "electron_mobility_cm2_Vs",
    "hole_mobility_cm2_Vs",
    "mobility_std_cm2_Vs",
    "conductivity_S_cm",
    "urbach_meV",
    "alpha_cm1",
    "j_dark_A_cm2",
    "eqe_pct",
    "r0a_ohm_cm2",
    "d_star_jones",
)


def _mask_record_for_target_blind_specs(record: LiteraturePaperRecord) -> LiteraturePaperRecord:
    """Return a target-blind copy of ``record`` with all tested outcome metrics masked to ``None``.

    When ``core_diameter_nm`` is explicitly reported in ``reported_quality``, optical outcome fields
    (``optical_gap_eV``, ``cutoff_um``, ``signal_wavelength_um``, and ``measurement_notes``) are
    also masked so zero outcome information can influence ``SuperlatticeQualitySpec`` construction.
    """
    rq = dict(record.reported_quality)
    masked_rm = dict(record.reported_metrics)
    for k in _MASKED_OUTCOME_METRIC_KEYS:
        if k in masked_rm:
            masked_rm[k] = None
    if rq.get("core_diameter_nm") is not None:
        masked_rm["optical_gap_eV"] = None
        masked_rm["cutoff_um"] = None
        if "signal_wavelength_um" in masked_rm:
            masked_rm["signal_wavelength_um"] = None
        masked_rm["measurement_notes"] = ""
    return LiteraturePaperRecord(
        paper_id=record.paper_id,
        year=record.year,
        journal=record.journal,
        title=record.title,
        authors_short=record.authors_short,
        doi=record.doi,
        category=record.category,
        material=record.material,
        reported_quality=rq,
        omitted_quality_knobs=record.omitted_quality_knobs,
        reported_metrics=masked_rm,
        evidence_quotes=record.evidence_quotes,
    )


def _parse_doping_and_filling_metadata(
    dop_text: str,
    *,
    mat_name: str,
    topo: str,
    d_nm: float,
    neck_nom: float,
    lig_nom: float,
) -> Dict[str, Any]:
    """Resolve carrier polarity, volumetric doping, and per-dot filling strictly from reported_quality."""
    mat_base = get_cqd_material_baseline(mat_name)
    manifold_cap = int(mat_base.total_degeneracy)
    dop_lc = (dop_text or "").lower()

    # Compute nominal single-dot cell area and volume matching cqd_superlattice_transport
    probe_spec = SuperlatticeQualitySpec(
        material=mat_name,
        lattice_topology=topo,
        core_diameter_nm=d_nm,
        neck_diameter_nm=neck_nom,
        ligand_length_nm=lig_nom,
    )
    pitch_nm, vol_per_dot_nm3, _, _, _ = _compute_pitch_and_packing_detailed(probe_spec)
    vol_per_dot_cm3 = vol_per_dot_nm3 * 1.0e-21
    if topo == "honeycomb_2d":
        area_per_dot_cm2 = 0.75 * math.sqrt(3.0) * ((pitch_nm * 1.0e-7) ** 2)
    else:
        area_per_dot_cm2 = (pitch_nm * 1.0e-7) ** 2

    # Polarity strictly from reported_quality (never from reported_metrics!)
    has_ambipolar = "ambipolar" in dop_lc
    has_ntype = bool(
        re.search(
            r"\bn[- ]type\b|\bn[- ]doped\b|\belectrons?\s*(?:/|per)\s*(?:dot|qd|nanocrystal)\b"
            r"|\belectron\s+density\b|\bfree[- ]electron\b",
            dop_lc,
        )
    )
    has_ptype = bool(
        re.search(
            r"\bp[- ]type\b|\bp[- ]doped\b|\bholes?\s*(?:/|per)\s*(?:dot|qd|nanocrystal)\b"
            r"|\bhole\s+density\b",
            dop_lc,
        )
    )
    if has_ptype and not has_ntype and not has_ambipolar:
        polarity = "p_type"
        sign = -1.0
        trap_species = "donor"
        trap_depth = 0.65
    else:
        polarity = (
            "ambipolar_n_reference"
            if has_ambipolar
            else ("n_type" if has_ntype else "unspecified_n_reference")
        )
        sign = 1.0
        trap_species = "acceptor"
        trap_depth = 0.35

    # Extract explicit electrons/holes per dot (ranges and single values)
    fill_values: List[float] = []
    for m_rng in re.finditer(
        r"(\d+(?:\.\d+)?)\s*[–—-]\s*(\d+(?:\.\d+)?)\s*(?:electrons?|holes?|e)\s*(?:/|per\s+)(?:dot|qd|nanocrystal)",
        dop_lc,
    ):
        fill_values.extend([float(m_rng.group(1)), float(m_rng.group(2))])
    for m_single in re.finditer(
        r"(?<![–—\-\d])(\d+(?:\.\d+)?)\s*(?:electrons?|holes?|e)\s*(?:/|per\s+)(?:dot|qd|nanocrystal)",
        dop_lc,
    ):
        fill_values.append(float(m_single.group(1)))

    # Extract 3D carrier concentrations [cm^-3]
    cm3_values: List[float] = []
    for m_c3 in re.finditer(
        r"(\d+(?:\.\d+)?)\s*[×x]\s*10\^?(\d+)\s*cm[-−^]*3",
        dop_text,
    ):
        cm3_values.append(float(m_c3.group(1)) * (10.0 ** int(m_c3.group(2))))
    if not cm3_values:
        for m_p3 in re.finditer(r"(?:~|≈)?\s*10\^?(\d+)\s*cm[-−^]*3", dop_text):
            exp_val = int(m_p3.group(1))
            if 10 <= exp_val <= 23:
                cm3_values.append(10.0 ** exp_val)

    # Extract 2D sheet carrier densities [cm^-2]
    cm2_values: List[float] = []
    for m_c2 in re.finditer(
        r"(?:\(\s*)?(\d+(?:\.\d+)?)(?:\s*(?:±|\+/-)\s*\d+(?:\.\d+)?)?(?:\s*\))?\s*[×x]\s*10\^?(\d+)\s*cm[-−^]*2",
        dop_text,
    ):
        cm2_values.append(float(m_c2.group(1)) * (10.0 ** int(m_c2.group(2))))
    for m_p2 in re.finditer(r"(?:~|≈)\s*10\^?(\d+)\s*cm[-−^]*2", dop_text):
        exp_val = int(m_p2.group(1))
        if 10 <= exp_val <= 17:
            cm2_values.append(10.0 ** exp_val)

    doping_source = "canonical_1e17_cm3_default"
    if cm3_values:
        # When both free residual and total dopant densities are stated (e.g. P08 1e12 free vs 1e16 total),
        # SuperlatticeQualitySpec.doping_cm3 represents total dopant dose before trap compensation.
        if "total" in dop_lc and "free" in dop_lc and len(cm3_values) >= 2:
            dop_mag = float(max(cm3_values))
        else:
            dop_mag = float(cm3_values[0])
        doping_source = "reported_volumetric_cm3"
        if not fill_values:
            fill_values.append(dop_mag * vol_per_dot_cm3)
    elif cm2_values:
        n_2d = float(cm2_values[0])
        fill_from_2d = n_2d * area_per_dot_cm2
        fill_values.append(fill_from_2d)
        dop_mag = fill_from_2d / vol_per_dot_cm3
        doping_source = "converted_from_reported_sheet_density_cm2"
    elif fill_values:
        rep_fill = float(0.5 * (min(fill_values) + max(fill_values)))
        dop_mag = rep_fill / vol_per_dot_cm3
        doping_source = "converted_from_reported_carriers_per_dot"
    else:
        dop_mag = 1.0e17

    fill_min = min(fill_values) if fill_values else (dop_mag * vol_per_dot_cm3)
    fill_max = max(fill_values) if fill_values else (dop_mag * vol_per_dot_cm3)
    exceeds_manifold = bool(fill_max > float(manifold_cap) + 1.0e-9)

    return {
        "carrier_polarity": polarity,
        "ambipolar_flag": has_ambipolar,
        "doping_cm3": float(sign * dop_mag),
        "doping_source": doping_source,
        "trap_species": trap_species,
        "trap_depth_from_cbm_frac": trap_depth,
        "implied_filling_min_e_per_dot": round(float(fill_min), 4),
        "implied_filling_max_e_per_dot": round(float(fill_max), 4),
        "single_manifold_capacity_e_per_dot": manifold_cap,
        "exceeds_single_manifold_capacity": exceeds_manifold,
    }


def _resolve_primary_topology(topo_raw_text: Optional[str]) -> Tuple[str, Optional[str], bool]:
    """Select superlattice topology from the primary structural clause without secondary EELS leakage."""
    topo_raw = (topo_raw_text or "").strip().lower()
    if not topo_raw:
        return "simple_cubic_3d", None, False

    primary_clause = topo_raw.split(";")[0].strip()
    if "honeycomb" in primary_clause:
        return "honeycomb_2d", None, False
    if any(tok in primary_clause for tok in ("3d", "simple-cubic", "simple cubic", "bcc", "close-packed", "randomly packed", "dense films")):
        return "simple_cubic_3d", None, False
    if "hexagonal" in primary_clause and not any(
        tok in primary_clause for tok in ("square", "quasi-square", "pseudohexagonal")
    ):
        return (
            "square_2d",
            "planar_2d_hexagonal_6_neighbor_outside_supported_square_honeycomb_cubic_topologies",
            True,
        )
    if any(tok in primary_clause for tok in ("square", "2d", "quasi-2d", "monolayer")):
        return "square_2d", None, False
    if "honeycomb" in topo_raw:
        return "honeycomb_2d", None, False
    return "simple_cubic_3d", None, False


def _resolve_audit_material_and_specs(
    record: LiteraturePaperRecord,
) -> Tuple[Optional[str], Dict[str, SuperlatticeQualitySpec], Dict[str, Any]]:
    """Construct target-blind 3-scenario specs from reported_quality + pre-registered domain rules."""
    blind_rec = _mask_record_for_target_blind_specs(record)
    rq = blind_rec.reported_quality
    rm_blind = blind_rec.reported_metrics

    if blind_rec.material not in SUPPORTED_CQD_MATERIALS:
        is_theory = blind_rec.category == "theory_or_review"
        return (
            None,
            {},
            {
                "audited_material": None,
                "target_blind_inputs_enforced": True,
                "conditional_optical_inversion": False,
                "self_validation_disabled_observables": [],
                "outside_model_domain": not is_theory,
                "domain_violation_reasons": (
                    []
                    if is_theory
                    else [f"primary_material_{blind_rec.material}_outside_supported_{SUPPORTED_CQD_MATERIALS}"]
                ),
                "reason": f"Material {blind_rec.material!r} outside {SUPPORTED_CQD_MATERIALS}",
            },
        )

    mat = blind_rec.material
    t_k = float(rq["temperature_K"]) if rq.get("temperature_K") is not None else 300.0

    # Determine core diameter without transport fitting; reject unreachable optical inversions cleanly
    conditional_optical_inversion = False
    disabled_observables: List[str] = []
    domain_violations: List[str] = []

    if rq.get("core_diameter_nm") is not None:
        d_nm = float(rq["core_diameter_nm"])
        d_source = "reported_directly"
        # Flag when core_diameter_nm is explicitly documented as an atomistic simulation input rather than measured mean
        orig_notes_lc = (record.reported_metrics.get("measurement_notes") or "").lower()
        if "not an independently stated experimental mean" in orig_notes_lc:
            d_source = "simulation_parameter_proxy_not_experimental_mean"
    else:
        lam_hint = _extract_secondary_wavelength_hint_um(blind_rec)
        try:
            if rm_blind.get("optical_gap_eV") is not None and float(rm_blind["optical_gap_eV"]) > 0.0:
                d_nm = infer_core_diameter_from_optical_gap_nm(
                    mat, float(rm_blind["optical_gap_eV"]), t_k, observable="optical_gap"
                )
                d_source = "conditional_inversion_from_reported_optical_gap"
                conditional_optical_inversion = True
                disabled_observables = ["optical_gap_eV", "cutoff_um"]
            elif lam_hint is not None:
                d_nm = infer_core_diameter_from_optical_gap_nm(
                    mat, HC_EV_UM / lam_hint, t_k, observable="optical_gap"
                )
                d_source = f"conditional_inversion_from_wavelength_{lam_hint:.2f}um"
                conditional_optical_inversion = True
                disabled_observables = ["optical_gap_eV", "cutoff_um"]
            else:
                d_nm = 6.0 if mat in ("HgTe", "PbSe") else 5.0
                d_source = "canonical_material_default"
        except ValueError as exc:
            return (
                None,
                {},
                {
                    "audited_material": None,
                    "target_blind_inputs_enforced": True,
                    "conditional_optical_inversion": True,
                    "self_validation_disabled_observables": ["optical_gap_eV", "cutoff_um"],
                    "outside_model_domain": True,
                    "domain_violation_reasons": [f"unreachable_optical_confinement_inversion: {exc}"],
                    "reason": str(exc),
                },
            )

    topo, topo_domain_note, unsupported_hex_topo = _resolve_primary_topology(
        rq.get("lattice_topology")
    )
    if unsupported_hex_topo and blind_rec.category != "theory_or_review":
        domain_violations.append(str(topo_domain_note))
    supercell = (3, 3, 3) if topo == "simple_cubic_3d" else (3, 3, 1)

    lig_text = (
        (rq.get("ligand_or_passivation") or "")
        + " "
        + (rq.get("broken_neck_or_defect_notes") or "")
        + " "
        + blind_rec.title
    ).lower()

    explicitly_unfused = any(
        phrase in lig_text
        for phrase in ("impeding the fusion", "suppresses fusion", "no mild sintering", "randomly packed")
    )
    is_necked = (not explicitly_unfused) and (
        rq.get("neck_diameter_nm") is not None
        or blind_rec.category == "superlattice_transport"
        or any(
            phrase in lig_text
            for phrase in (
                "oriented attachment",
                "connected by atomic bonds",
                "atomically coherent",
                "epitaxially",
                "broader necks",
                "partial particle merging",
                "honeycomb",
            )
        )
    )

    poly_nom = (
        max(0.015, float(rq["size_polydispersity_frac"]))
        if rq.get("size_polydispersity_frac") is not None
        else 0.05
    )
    poly_pess = min(0.45, max(0.08, 1.35 * poly_nom))
    poly_clean = 0.015

    if is_necked:
        neck_nom = (
            float(rq["neck_diameter_nm"])
            if rq.get("neck_diameter_nm") is not None
            else round(0.45 * d_nm, 4)
        )
        neck_nom = min(neck_nom, 0.85 * d_nm)
        neck_pess = round(0.72 * neck_nom, 4)
        neck_clean = round(min(0.72 * d_nm, max(neck_nom, 1.12 * neck_nom, 0.56 * d_nm)), 4)
        lig_pess, lig_nom, lig_clean = 0.60, 0.45, 0.35
        bar_pess, bar_nom, bar_clean = 1.60, 1.40, 1.20
    else:
        neck_pess = neck_nom = neck_clean = 0.0
        if rq.get("ligand_length_nm") is not None:
            lig_nom = max(0.28, float(rq["ligand_length_nm"]))
        elif any(k in lig_text for k in ("hydrazine", "hgcl2", "mercaptoethanol", "thiolate", "iodide")):
            lig_nom = 0.38
        else:
            lig_nom = 0.55
        lig_pess = max(0.65, round(lig_nom + 0.22, 4))
        lig_clean = min(0.28, lig_nom)
        bar_pess, bar_nom, bar_clean = 1.70, 1.35, 0.85

    defect_lc = (rq.get("broken_neck_or_defect_notes") or "").lower()
    if is_necked:
        if "20%" in defect_lc or "80% connectivity" in defect_lc:
            brk_nom = 0.20
        elif "2.6±0.7 necks" in defect_lc:
            brk_nom = 0.35
        else:
            brk_nom = 0.12
        brk_pess = min(0.55, max(0.35, round(brk_nom + 0.18, 4)))
        brk_clean = 0.0
    else:
        brk_pess = brk_nom = brk_clean = 0.0

    dop_info = _parse_doping_and_filling_metadata(
        rq.get("doping_or_carrier_density") or "",
        mat_name=mat,
        topo=topo,
        d_nm=d_nm,
        neck_nom=neck_nom,
        lig_nom=lig_nom,
    )
    if dop_info["exceeds_single_manifold_capacity"] and blind_rec.category != "theory_or_review":
        domain_violations.append(
            f"carrier_filling_up_to_{dop_info['implied_filling_max_e_per_dot']:.2f}_e_per_dot_"
            f"exceeds_single_manifold_capacity_{dop_info['single_manifold_capacity_e_per_dot']}_e_per_dot"
        )

    doping_cm3 = (
        1.0e17
        if (blind_rec.category == "theory_or_review" and dop_info["exceeds_single_manifold_capacity"])
        else float(dop_info["doping_cm3"])
    )
    tr_species = str(dop_info["trap_species"])
    tr_depth = float(dop_info["trap_depth_from_cbm_frac"])
    kap_nom = 3.2 if any(k in lig_text for k in ("ionic-liquid", "emim", "ion-gel")) else 2.8

    meta = {
        "audited_material": None if domain_violations else mat,
        "target_blind_inputs_enforced": True,
        "conditional_optical_inversion": conditional_optical_inversion,
        "self_validation_disabled_observables": disabled_observables,
        "outside_model_domain": bool(domain_violations),
        "domain_violation_reasons": domain_violations,
        "core_diameter_nm_used": d_nm,
        "core_diameter_source": d_source,
        "topology_used": topo,
        "topology_approximation_note": topo_domain_note,
        "coupling_mechanism": "epitaxial_necked" if is_necked else "ligand_bridged",
        "temperature_K_used": t_k,
        "carrier_polarity_from_quality_metadata": dop_info["carrier_polarity"],
        "ambipolar_metadata_flag": dop_info["ambipolar_flag"],
        "doping_cm3_used": doping_cm3,
        "doping_source": dop_info["doping_source"],
        "implied_filling_min_e_per_dot": dop_info["implied_filling_min_e_per_dot"],
        "implied_filling_max_e_per_dot": dop_info["implied_filling_max_e_per_dot"],
        "single_manifold_capacity_e_per_dot": dop_info["single_manifold_capacity_e_per_dot"],
        "substudy_note": None,
    }

    if domain_violations:
        return None, {}, meta

    specs = {
        "pessimistic_disorder": SuperlatticeQualitySpec(
            material=mat,
            lattice_topology=topo,
            core_diameter_nm=d_nm,
            size_polydispersity_frac=poly_pess,
            neck_diameter_nm=neck_pess,
            ligand_length_nm=lig_pess,
            ligand_barrier_eV=bar_pess,
            broken_neck_fraction=brk_pess,
            neck_width_disorder_frac=0.25 if is_necked else 0.0,
            trap_density_cm3=1.0e17,
            trap_depth_from_cbm_frac=tr_depth,
            trap_species=tr_species,
            doping_cm3=doping_cm3,
            kappa_matrix=2.2,
            temperature_K=t_k,
            supercell_shape=supercell,
            n_disorder_realizations=3,
            n_k_twist=2,
            seed=42,
        ),
        "nominal_reported": SuperlatticeQualitySpec(
            material=mat,
            lattice_topology=topo,
            core_diameter_nm=d_nm,
            size_polydispersity_frac=poly_nom,
            neck_diameter_nm=neck_nom,
            ligand_length_nm=lig_nom,
            ligand_barrier_eV=bar_nom,
            broken_neck_fraction=brk_nom,
            neck_width_disorder_frac=0.12 if is_necked else 0.0,
            trap_density_cm3=1.0e16,
            trap_depth_from_cbm_frac=tr_depth,
            trap_species=tr_species,
            doping_cm3=doping_cm3,
            kappa_matrix=kap_nom,
            temperature_K=t_k,
            supercell_shape=supercell,
            n_disorder_realizations=3,
            n_k_twist=2,
            seed=42,
        ),
        "clean_single_grain_ceiling": SuperlatticeQualitySpec(
            material=mat,
            lattice_topology=topo,
            core_diameter_nm=d_nm,
            size_polydispersity_frac=poly_clean,
            neck_diameter_nm=neck_clean,
            ligand_length_nm=lig_clean,
            ligand_barrier_eV=bar_clean,
            broken_neck_fraction=brk_clean,
            neck_width_disorder_frac=0.02 if is_necked else 0.0,
            trap_density_cm3=1.0e14,
            trap_depth_from_cbm_frac=tr_depth,
            trap_species=tr_species,
            doping_cm3=doping_cm3,
            kappa_matrix=4.5,
            temperature_K=t_k,
            supercell_shape=supercell,
            n_disorder_realizations=3,
            n_k_twist=2,
            seed=42,
        ),
    }
    return mat, specs, meta


def _is_transport_report_diagnostically_valid(rep: SuperlatticeTransportReport) -> bool:
    """Fail-closed diagnostic gate on Wave 3A + Kirchhoff conservation transport invariants."""
    return bool(
        (not rep.out_of_domain)
        and rep.neutrality_satisfied
        and (not rep.band_overlap_or_inversion)
        and rep.f_sum_converged
        and rep.peierls_f_sum.passed
        and math.isfinite(rep.dc_conductivity_S_m)
        and math.isfinite(rep.effective_mobility_cm2_Vs)
        and math.isfinite(rep.kirchhoff_max_kcl_residual_A)
        and math.isfinite(rep.kirchhoff_normalized_kcl_residual)
        and (rep.kirchhoff_normalized_kcl_residual <= 1.0e-5)
        and math.isfinite(rep.kirchhoff_joule_vs_flux_rel_err)
        and (rep.kirchhoff_joule_vs_flux_rel_err <= 1.0e-4)
        and ("kirchhoff_nonfinite_diagnostic" not in rep.validity_flags)
        and ("kirchhoff_kcl_nonconserving" not in rep.validity_flags)
        and ("kirchhoff_joule_flux_mismatch" not in rep.validity_flags)
    )


def _solve_transport_with_twist_convergence(
    spec: SuperlatticeQualitySpec,
    *,
    max_k_twist: int = 6,
) -> SuperlatticeTransportReport:
    """Solve CQD transport, refining n_k_twist if bare/production Peierls f-sum is under-resolved.

    Never weakens fail-closed gating: out-of-domain, neutrality, band-inversion, or persistent
    f-sum failures are preserved unmodified so callers fail closed.
    """
    rep = solve_cqd_superlattice_transport(spec)
    if _is_transport_report_diagnostically_valid(rep):
        return rep
    if rep.out_of_domain or (not rep.neutrality_satisfied) or rep.band_overlap_or_inversion:
        return rep
    for n_tw in (4, max_k_twist):
        if n_tw <= spec.n_k_twist:
            continue
        rep = solve_cqd_superlattice_transport(replace(spec, n_k_twist=int(n_tw)))
        if _is_transport_report_diagnostically_valid(rep):
            return rep
        if rep.out_of_domain or (not rep.neutrality_satisfied) or rep.band_overlap_or_inversion:
            return rep
    return rep


def _summarize_transport_report(rep: SuperlatticeTransportReport) -> Dict[str, Any]:
    diag_valid = _is_transport_report_diagnostically_valid(rep)
    return {
        "valid_envelope_bound": diag_valid,
        "effective_mobility_cm2_Vs": (
            round(rep.effective_mobility_cm2_Vs, 6) if math.isfinite(rep.effective_mobility_cm2_Vs) else None
        ),
        "electron_mobility_cm2_Vs": (
            round(rep.electron_mobility_cm2_Vs, 6) if math.isfinite(rep.electron_mobility_cm2_Vs) else None
        ),
        "hole_mobility_cm2_Vs": (
            round(rep.hole_mobility_cm2_Vs, 6) if math.isfinite(rep.hole_mobility_cm2_Vs) else None
        ),
        "dc_conductivity_S_cm": (
            round(0.01 * rep.dc_conductivity_S_m, 6) if math.isfinite(rep.dc_conductivity_S_m) else None
        ),
        "single_dot_gap_eV": round(rep.single_dot_gap_eV, 6),
        "single_dot_quasiparticle_gap_eV": round(rep.single_dot_quasiparticle_gap_eV, 6),
        "single_dot_optical_gap_eV": round(rep.single_dot_optical_gap_eV, 6),
        "quasiparticle_gap_eV": round(rep.quasiparticle_gap_eV, 6),
        "optical_gap_eV": round(rep.optical_gap_eV, 6),
        "effective_gap_eV": round(rep.effective_gap_eV, 6),
        "conduction_miniband_width_meV": round(1000.0 * rep.conduction_miniband_width_eV, 3),
        "valence_miniband_width_meV": round(1000.0 * rep.valence_miniband_width_eV, 3),
        "coulomb_charging_energy_meV": round(1000.0 * rep.coulomb_charging_energy_eV, 3),
        "cutoff_wavelength_um": (
            round(rep.cutoff_wavelength_um, 4) if rep.cutoff_wavelength_um is not None else None
        ),
        "urbach_energy_meV": (
            round(rep.urbach_energy_meV, 3) if rep.urbach_energy_meV is not None else None
        ),
        "peak_absorption_cm1": round(rep.peak_absorption_cm1, 2),
        "absorption_at_cutoff_cm1": round(rep.absorption_at_cutoff_cm1, 2),
        "transport_regime": rep.transport_regime,
        "delocalization_fraction": round(rep.delocalization_fraction, 4),
        "trap_drift_factor": round(rep.trap_drift_factor, 6),
        "neutrality_satisfied": bool(rep.neutrality_satisfied),
        "f_sum_converged": bool(rep.f_sum_converged),
        "out_of_domain": bool(rep.out_of_domain),
        "band_overlap_or_inversion": bool(rep.band_overlap_or_inversion),
        "validity_flags": list(rep.validity_flags),
        "peierls_f_sum_rel_err": float(rep.peierls_f_sum.rel_err),
        "peierls_f_sum_passed": bool(rep.peierls_f_sum.passed),
        "quality_spec": rep.spec.to_dict(),
    }


def _fit_arrhenius_activation_meV(
    temps_K: Sequence[float],
    sigmas_S_m: Sequence[float],
) -> Tuple[float, float]:
    """Extract Arrhenius slope E_a = -k_B * d(ln sigma) / d(1/T) [meV] and R^2."""
    t_arr = np.asarray(temps_K, dtype=np.float64)
    inv_t = 1.0 / t_arr
    ln_sig = np.log(np.maximum(np.asarray(sigmas_S_m, dtype=np.float64), 1.0e-300))
    slope, intercept = np.polyfit(inv_t, ln_sig, 1)
    pred = slope * inv_t + intercept
    ss_res = float(np.sum((ln_sig - pred) ** 2))
    ss_tot = float(np.sum((ln_sig - float(np.mean(ln_sig))) ** 2))
    r2 = 1.0 if ss_tot <= 1.0e-24 else max(0.0, 1.0 - ss_res / ss_tot)
    ea_meV = float(-1000.0 * KB_EV_K * slope)
    return round(ea_meV, 2), round(r2, 6)


def _build_theory_or_review_comparison(
    record: LiteraturePaperRecord,
    reports: Dict[str, SuperlatticeTransportReport],
) -> Dict[str, Any]:
    """Data-driven comparison of theory/review papers against computed kane3d metrics (zero hardcoded agreement prose)."""
    notes = record.reported_metrics.get("measurement_notes") or ""
    if record.material == "HgTe" and "honeycomb" in (record.reported_quality.get("lattice_topology") or "").lower():
        # Sample below AND above d/D = 0.30 (0.15, 0.25, 0.35, 0.45, 0.55)
        d0 = float(record.reported_quality.get("core_diameter_nm") or 5.0)
        ratios = (0.15, 0.25, 0.35, 0.45, 0.55)
        sweep: Dict[str, Dict[str, Any]] = {}
        wc_vals: List[float] = []
        qp_gaps: List[float] = []
        opt_gaps: List[float] = []
        for ratio in ratios:
            sp_r = SuperlatticeQualitySpec(
                material="HgTe",
                lattice_topology="honeycomb_2d",
                core_diameter_nm=d0,
                size_polydispersity_frac=0.0,
                neck_diameter_nm=round(ratio * d0, 4),
                ligand_length_nm=0.25,
                broken_neck_fraction=0.0,
                neck_width_disorder_frac=0.0,
                trap_density_cm3=0.0,
                doping_cm3=1.0e16,
                kappa_matrix=14.0,
                temperature_K=300.0,
                supercell_shape=(2, 2, 1),
                n_disorder_realizations=1,
                n_k_twist=3,
                seed=42,
            )
            rep_r = solve_cqd_superlattice_transport(sp_r)
            wc_meV = round(1000.0 * rep_r.conduction_miniband_width_eV, 2)
            qp_eV = round(rep_r.quasiparticle_gap_eV, 4)
            opt_eV = round(rep_r.optical_gap_eV, 4)
            tc_meV = round(1000.0 * rep_r.t_c_nominal_eV, 2)
            wc_vals.append(wc_meV)
            qp_gaps.append(qp_eV)
            opt_gaps.append(opt_eV)
            sweep[f"d_over_D_{ratio:.2f}"] = {
                "d_over_D": ratio,
                "quasiparticle_gap_eV": qp_eV,
                "optical_gap_eV": opt_eV,
                "effective_gap_eV": round(rep_r.effective_gap_eV, 4),
                "conduction_miniband_width_meV": wc_meV,
                "t_c_nominal_meV": tc_meV,
                "validity_flags": list(rep_r.validity_flags),
            }

        ref_gap_eV = float(record.reported_metrics.get("optical_gap_eV") or 0.40)
        gap_tol_eV = 0.10
        qp_min, qp_max = min(qp_gaps), max(qp_gaps)
        opt_min, opt_max = min(opt_gaps), max(opt_gaps)
        wc_below_max = max(wc_vals[0], wc_vals[1])
        wc_above_min, wc_above_max = min(wc_vals[2:]), max(wc_vals[2:])
        gap_residual_min_eV = min(abs(g - ref_gap_eV) for g in qp_gaps)
        gap_within_tol = bool(gap_residual_min_eV <= gap_tol_eV)
        sharp_threshold_observed = bool(wc_below_max < 5.0 and wc_above_min >= 15.0)
        monotonic_wc_growth = all(
            wc_vals[i] <= wc_vals[i + 1] + 1.0e-9 for i in range(len(wc_vals) - 1)
        )

        gap_status_text = (
            f"within +/-{gap_tol_eV:.2f} eV of the {ref_gap_eV:.2f} eV atomistic reference"
            if gap_within_tol
            else f"outside the +/-{gap_tol_eV:.2f} eV tolerance around the {ref_gap_eV:.2f} eV atomistic trivial gap (min residual {gap_residual_min_eV:.4f} eV)"
        )
        onset_status_text = (
            f"exhibits a sharp bandwidth threshold near d/D = 0.30 (<= {wc_below_max:.2f} meV below 0.30 vs {wc_above_min:.2f}-{wc_above_max:.2f} meV above 0.30)"
            if sharp_threshold_observed
            else f"increases smoothly with neck ratio from {wc_vals[0]:.2f}-{wc_vals[1]:.2f} meV below d/D = 0.30 to {wc_vals[2]:.2f}-{wc_vals[-1]:.2f} meV for d/D = 0.35-0.55 (no sharp zero-coupling cutoff at d/D = 0.30)"
        )
        soc_caveat = (
            "A 2-band scalar (1S_e/1S_h) mesoscopic model lacks multi-orbital p-manifold degrees of "
            "freedom and intrinsic spin-orbit coupling, and therefore cannot verify multi-orbital SOC "
            "topological band inversions or QSHE gaps."
        )

        return {
            "comparison_type": "data_driven_honeycomb_neck_ratio_sweep",
            "quantitative_validation_performed": True,
            "quantitative_agreement_established": bool(gap_within_tol and sharp_threshold_observed),
            "soc_topological_verification_available": False,
            "sampled_d_over_D_ratios": list(ratios),
            "reference_atomistic_trivial_gap_eV": ref_gap_eV,
            "gap_tolerance_eV": gap_tol_eV,
            "gap_within_tolerance": gap_within_tol,
            "sharp_onset_at_0p30_observed": sharp_threshold_observed,
            "monotonic_bandwidth_vs_neck_ratio": monotonic_wc_growth,
            "kane3d_honeycomb_predictions": sweep,
            "model_scope_limitation": soc_caveat,
            "agreement_assessment": (
                f"For D={d0:.1f} nm HgTe honeycomb across d/D in {list(ratios)}, kane3d 1S_e conduction "
                f"miniband width {onset_status_text}; computed quasiparticle gap spans "
                f"{qp_min:.4f}-{qp_max:.4f} eV (optical gap {opt_min:.4f}-{opt_max:.4f} eV), which is "
                f"{gap_status_text}. {soc_caveat}"
            ),
        }

    if record.material == "PbS" and "nom" in reports and "pess" in reports:
        nom = reports["nom"]
        pess = reports["pess"]
        temps_K = (220.0, 250.0, 280.0, 305.0, 330.0)
        # Narrow photon grid since Arrhenius slope depends exclusively on DC transport
        fast_grid = np.linspace(0.5, 1.5, 32, dtype=np.float64)
        sig_nom_T: List[float] = []
        sig_pess_T: List[float] = []
        for tk in temps_K:
            sp_n_t = replace(nom.spec, temperature_K=float(tk))
            sp_p_t = replace(pess.spec, temperature_K=float(tk))
            sig_nom_T.append(
                float(solve_cqd_superlattice_transport(sp_n_t, photon_energy_grid_eV=fast_grid).dc_conductivity_S_m)
            )
            sig_pess_T.append(
                float(solve_cqd_superlattice_transport(sp_p_t, photon_energy_grid_eV=fast_grid).dc_conductivity_S_m)
            )

        ea_nom_meV, r2_nom = _fit_arrhenius_activation_meV(temps_K, sig_nom_T)
        ea_pess_meV, r2_pess = _fit_arrhenius_activation_meV(temps_K, sig_pess_T)
        pub_lo, pub_hi = 70.0, 150.0
        nom_in_range = bool(pub_lo <= ea_nom_meV <= pub_hi)
        pess_in_range = bool(pub_lo <= ea_pess_meV <= pub_hi)
        span_lo, span_hi = min(ea_nom_meV, ea_pess_meV), max(ea_nom_meV, ea_pess_meV)
        overlaps_published = bool(max(span_lo, pub_lo) <= min(span_hi, pub_hi))

        if nom_in_range and pess_in_range:
            overlap_text = f"both lie within the published {pub_lo:.0f}-{pub_hi:.0f} meV TOF activation range"
        elif overlaps_published:
            which = "nominal" if nom_in_range else ("pessimistic" if pess_in_range else "interpolated envelope")
            overlap_text = (
                f"partially overlaps the published {pub_lo:.0f}-{pub_hi:.0f} meV TOF range "
                f"({which} inside or spanning [{pub_lo:.0f}, {pub_hi:.0f}] meV; full scenario span {span_lo:.2f}-{span_hi:.2f} meV)"
            )
        else:
            overlap_text = (
                f"lies outside the published {pub_lo:.0f}-{pub_hi:.0f} meV TOF activation range "
                f"(computed span {span_lo:.2f}-{span_hi:.2f} meV)"
            )

        return {
            "comparison_type": "multi_temperature_arrhenius_hopping_activation",
            "quantitative_validation_performed": True,
            "quantitative_agreement_established": bool(nom_in_range and pess_in_range),
            "partial_range_overlap": overlaps_published,
            "arrhenius_temperatures_K": list(temps_K),
            "nominal_dc_conductivity_S_m": [round(x, 8) for x in sig_nom_T],
            "pessimistic_dc_conductivity_S_m": [round(x, 8) for x in sig_pess_T],
            "ea_nominal_arrhenius_meV": ea_nom_meV,
            "ea_pessimistic_arrhenius_meV": ea_pess_meV,
            "arrhenius_r2_nominal": r2_nom,
            "arrhenius_r2_pessimistic": r2_pess,
            "published_tof_activation_range_meV": [pub_lo, pub_hi],
            "nominal_within_published_range": nom_in_range,
            "pessimistic_within_published_range": pess_in_range,
            "kane3d_nominal_trap_drift_factor": round(nom.trap_drift_factor, 4),
            "agreement_assessment": (
                f"Multi-temperature Arrhenius fit E_a = -k_B d(ln sigma)/d(1/T) across {int(temps_K[0])}-{int(temps_K[-1])} K "
                f"yields E_a(nominal) = {ea_nom_meV:.2f} meV (R^2 = {r2_nom:.4f}) and "
                f"E_a(pessimistic) = {ea_pess_meV:.2f} meV (R^2 = {r2_pess:.4f}), which {overlap_text}."
            ),
        }

    if record.material == "multi":
        return {
            "comparison_type": "contextual_review_taxonomy_reference",
            "quantitative_validation_performed": False,
            "quantitative_agreement_established": False,
            "kane3d_supported_regimes": [
                "coherent_miniband",
                "weak_localization_crossover",
                "percolative_hopping",
                "trap_pinned_insulator",
            ],
            "agreement_assessment": (
                "Contextual review article spanning multiple materials and cited studies; "
                "no single-device quantitative model validation is performed."
            ),
        }

    return {
        "comparison_type": "out_of_family_contextual_reference",
        "quantitative_validation_performed": False,
        "quantitative_agreement_established": False,
        "material_reported": record.material,
        "notes": notes[:260],
        "agreement_assessment": (
            f"Out-of-family contextual reference ({record.material!r} outside target HgTe/PbSe/PbS family); "
            "no quantitative kane3d validation is claimed."
        ),
    }


def _extract_reported_mobility_std_cm2_Vs(record: LiteraturePaperRecord) -> float:
    """Extract stated +/- experimental mobility uncertainty after target-blind specs are frozen."""
    rm = record.reported_metrics
    if rm.get("mobility_std_cm2_Vs") is not None:
        val = float(rm["mobility_std_cm2_Vs"])
        return max(0.0, val) if math.isfinite(val) else 0.0
    mu_rep = rm.get("mobility_cm2_Vs")
    if mu_rep is None:
        return 0.0
    mu_target = float(mu_rep)
    texts = [rm.get("measurement_notes") or ""]
    for q in record.evidence_quotes:
        if "mobility" in (q.get("field") or "").lower() or "cm2" in (q.get("quote") or "").lower():
            texts.append(q.get("quote") or "")
    for txt in texts:
        for m in re.finditer(
            r"(\d+(?:\.\d+)?)\s*(?:±|\+/-)\s*(\d+(?:\.\d+)?)\s*cm\^?2",
            txt,
            flags=re.IGNORECASE,
        ):
            if abs(float(m.group(1)) - mu_target) <= 1.0e-6:
                return float(m.group(2))
    return 0.0


def _build_detector_claim_cqd_specs(
    record: LiteraturePaperRecord,
    claim: Dict[str, Any],
    base_specs: Dict[str, SuperlatticeQualitySpec],
) -> Dict[str, SuperlatticeQualitySpec]:
    """Construct dedicated 3-scenario CQD specs for a detector claim without cross-device/material mixing."""
    ck = claim["claim_key"]
    c_mat = ck["material"]
    if c_mat not in SUPPORTED_CQD_MATERIALS:
        return {}

    c_diam = claim.get("core_diameter_nm_override")
    c_temp = float(claim.get("temperature_K_override") or record.reported_quality.get("temperature_K") or 300.0)

    # Reuse paper's target-blind base_specs only if material, diameter, and temperature match
    if base_specs:
        nom_sp = base_specs["nominal_reported"]
        same_mat = nom_sp.material == c_mat
        same_diam = (c_diam is None) or (abs(nom_sp.core_diameter_nm - float(c_diam)) <= 1.0e-3)
        same_temp = abs(nom_sp.temperature_K - c_temp) <= 1.0e-3
        if same_mat and same_diam and same_temp:
            return base_specs
        if same_mat and c_diam is not None:
            d_use = float(c_diam)
            return {
                sc_name: replace(
                    sp,
                    core_diameter_nm=d_use,
                    neck_diameter_nm=(
                        round(sp.neck_diameter_nm * (d_use / nom_sp.core_diameter_nm), 4)
                        if sp.neck_diameter_nm > 0.0
                        else 0.0
                    ),
                    temperature_K=c_temp,
                )
                for sc_name, sp in base_specs.items()
            }

    # Independent secondary target-CQD detector substudy (e.g. P20 PbS-I / PbS-LDP on primary InAs paper):
    # use canonical SWIR PbS parameters (never InAs wavelength or InAs metrics!)
    d_sub = float(c_diam) if c_diam is not None else (6.0 if c_mat in ("HgTe", "PbSe") else 5.0)
    return {
        "pessimistic_disorder": SuperlatticeQualitySpec(
            material=c_mat,
            lattice_topology="simple_cubic_3d",
            core_diameter_nm=d_sub,
            size_polydispersity_frac=0.08,
            neck_diameter_nm=0.0,
            ligand_length_nm=0.65,
            ligand_barrier_eV=1.70,
            broken_neck_fraction=0.0,
            neck_width_disorder_frac=0.0,
            trap_density_cm3=1.0e17,
            doping_cm3=1.0e17,
            kappa_matrix=2.2,
            temperature_K=c_temp,
            supercell_shape=(3, 3, 3),
            n_disorder_realizations=3,
            n_k_twist=2,
            seed=42,
        ),
        "nominal_reported": SuperlatticeQualitySpec(
            material=c_mat,
            lattice_topology="simple_cubic_3d",
            core_diameter_nm=d_sub,
            size_polydispersity_frac=0.05,
            neck_diameter_nm=0.0,
            ligand_length_nm=0.38,
            ligand_barrier_eV=1.35,
            broken_neck_fraction=0.0,
            neck_width_disorder_frac=0.0,
            trap_density_cm3=1.0e16,
            doping_cm3=1.0e17,
            kappa_matrix=2.8,
            temperature_K=c_temp,
            supercell_shape=(3, 3, 3),
            n_disorder_realizations=3,
            n_k_twist=2,
            seed=42,
        ),
        "clean_single_grain_ceiling": SuperlatticeQualitySpec(
            material=c_mat,
            lattice_topology="simple_cubic_3d",
            core_diameter_nm=d_sub,
            size_polydispersity_frac=0.015,
            neck_diameter_nm=0.0,
            ligand_length_nm=0.28,
            ligand_barrier_eV=0.85,
            broken_neck_fraction=0.0,
            neck_width_disorder_frac=0.0,
            trap_density_cm3=1.0e14,
            doping_cm3=1.0e17,
            kappa_matrix=4.5,
            temperature_K=c_temp,
            supercell_shape=(3, 3, 3),
            n_disorder_realizations=3,
            n_k_twist=2,
            seed=42,
        ),
    }


@dataclass(frozen=True)
class AntiHeroAuditResult:
    """Transparent anti-hero physics audit result for one literature paper."""

    paper_id: str
    year: int
    journal: str
    title: str
    authors_short: str
    doi: Optional[str]
    category: str
    material: str
    audited_material: Optional[str]
    classification: str
    reported_metrics: Dict[str, Any]
    omitted_quality_knobs: Tuple[str, ...]
    scenario_metadata: Dict[str, Any]
    envelopes: Dict[str, Dict[str, Any]]
    envelope_monotonicity_ok: bool
    pecunia_blip_check: Dict[str, Any]
    quality_gap_analysis: Dict[str, Any]
    theory_comparison: Optional[Dict[str, Any]]
    rationale: str
    detector_classification: str = "NOT_A_DETECTOR_CLAIM"
    claims: Tuple[Dict[str, Any], ...] = ()
    uncertainty_analysis: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.classification not in AUDIT_CLASSIFICATIONS:
            raise ValueError(
                f"Invalid classification {self.classification!r}; expected one of {AUDIT_CLASSIFICATIONS}"
            )
        if self.detector_classification not in DETECTOR_AUDIT_CLASSIFICATIONS:
            raise ValueError(
                f"Invalid detector_classification {self.detector_classification!r}; "
                f"expected one of {DETECTOR_AUDIT_CLASSIFICATIONS}"
            )

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["omitted_quality_knobs"] = list(self.omitted_quality_knobs)
        payload["claims"] = [dict(c) for c in self.claims]
        json.dumps(payload, allow_nan=False)
        return payload


def audit_literature_paper(
    record: LiteraturePaperRecord,
    *,
    _return_raw_reports: bool = False,
    _return_claim_handoff_reports: bool = False,
) -> (
    AntiHeroAuditResult
    | Tuple[AntiHeroAuditResult, Dict[str, SuperlatticeTransportReport]]
    | Tuple[
        AntiHeroAuditResult,
        Dict[str, SuperlatticeTransportReport],
        List[Tuple[Dict[str, Any], Dict[str, SuperlatticeTransportReport]]],
    ]
):
    """Audit a LiteraturePaperRecord against target-blind physical envelopes and per-claim BLIP gates."""
    if not isinstance(record, LiteraturePaperRecord):
        raise ValueError("record must be a LiteraturePaperRecord instance")

    aud_mat, specs, meta = _resolve_audit_material_and_specs(record)
    raw_reports: Dict[str, SuperlatticeTransportReport] = {}
    envelopes: Dict[str, Dict[str, Any]] = {}
    mono_ok = True
    diag_all_valid = True
    failed_diag_scenarios: List[str] = []

    if aud_mat is not None:
        for sc_name in SCENARIO_ORDER:
            rep = _solve_transport_with_twist_convergence(specs[sc_name])
            raw_reports[sc_name] = rep
            env_summary = _summarize_transport_report(rep)
            envelopes[sc_name] = env_summary
            if not env_summary["valid_envelope_bound"]:
                diag_all_valid = False
                failed_diag_scenarios.append(sc_name)

        mu_p = raw_reports["pessimistic_disorder"].effective_mobility_cm2_Vs
        mu_n = raw_reports["nominal_reported"].effective_mobility_cm2_Vs
        mu_c = raw_reports["clean_single_grain_ceiling"].effective_mobility_cm2_Vs
        mono_ok = bool(
            diag_all_valid
            and (mu_p <= mu_n + 1.0e-12)
            and (mu_n <= mu_c + 1.0e-12)
        )

    # Evaluate per-device / per-condition claims independently
    raw_claims = extract_paper_claims(record)
    evaluated_claims: List[Dict[str, Any]] = []
    claim_handoff_bundles: List[Tuple[Dict[str, Any], Dict[str, SuperlatticeTransportReport]]] = []
    primary_pecunia: Optional[Dict[str, Any]] = None

    for cl in raw_claims:
        cl_out = {
            "claim_id": cl["claim_id"],
            "claim_domain": cl["claim_domain"],
            "in_cqd_model_domain": bool(cl["in_cqd_model_domain"]),
            "claim_key": dict(cl["claim_key"]),
            "reported_claim_metrics": dict(cl["reported_claim_metrics"]),
        }
        if cl["claim_domain"] == "photodetector":
            det_specs = _build_detector_claim_cqd_specs(record, cl, specs)
            det_reps: Dict[str, SuperlatticeTransportReport] = {}
            if det_specs:
                if (
                    raw_reports
                    and det_specs["nominal_reported"] == specs.get("nominal_reported")
                ):
                    det_reps = dict(raw_reports)
                else:
                    det_reps = {
                        sc_name: _solve_transport_with_twist_convergence(det_specs[sc_name])
                        for sc_name in SCENARIO_ORDER
                    }
            det_nom = det_reps.get("nominal_reported")
            ck = cl["claim_key"]
            cm = cl["reported_claim_metrics"]
            det_audit = _evaluate_detector_claim_metrics(
                title=record.title,
                notes=cl["claim_notes"],
                omitted_quality_knobs=record.omitted_quality_knobs,
                temperature_K=ck["temperature_K"],
                bias_V=ck["bias_V"],
                fov_deg=cl["fov_deg"],
                freq_hz=ck["freq_hz"],
                freq_is_speed_test_only=bool(cl["freq_is_speed_test_only"]),
                lambda_signal_um=ck["lambda_signal_um"],
                lambda_cutoff_um=ck["lambda_cutoff_um"],
                d_star_jones=cm["d_star_jones"],
                eqe_pct=cm["eqe_pct"],
                j_dark_A_cm2=cm["j_dark_A_cm2"],
                j_dark_matched_bias=bool(cl["j_dark_matched_bias"]),
                r0a_ohm_cm2=cm["r0a_ohm_cm2"],
                r0a_matched_bias=bool(cl["r0a_matched_bias"]),
                is_fpa_primary_claim=bool(cl["is_fpa_primary_claim"]),
                separate_gain_eqe_reported=cl["separate_gain_eqe_reported"],
                eqe_bias_mismatched=bool(cl.get("eqe_bias_mismatched", False)),
                nominal_report=det_nom,
            )
            cl_out["detector_audit"] = det_audit
            cl_out["claim_verdict"] = (
                det_audit["detector_classification"]
                if cl["in_cqd_model_domain"]
                else "OUTSIDE_MODEL_DOMAIN"
            )
            if cl.get("is_primary_detector_claim"):
                primary_pecunia = det_audit
            if (
                cl["in_cqd_model_domain"]
                and (cl.get("is_primary_detector_claim") or cl.get("is_target_cqd_substudy"))
                and det_reps
                and all(_is_transport_report_diagnostically_valid(r) for r in det_reps.values())
            ):
                claim_handoff_bundles.append((cl_out, det_reps))
        evaluated_claims.append(cl_out)

    nom_rep = raw_reports.get("nominal_reported")
    pecunia = (
        primary_pecunia
        if primary_pecunia is not None
        else evaluate_pecunia_2025_and_blip(record, nominal_report=nom_rep)
    )
    det_classification = str(pecunia.get("detector_classification", "NOT_A_DETECTOR_CLAIM"))

    rm = record.reported_metrics
    mu_rep = rm.get("mobility_cm2_Vs")
    sig_rep = rm.get("conductivity_S_cm")
    eg_rep = rm.get("optical_gap_eV")
    notes_lc = (rm.get("measurement_notes") or "").lower()
    is_local_sts = ("stm/sts" in notes_lc or "sts gives average qd and neck bandgaps" in notes_lc)

    # Transport-relevant omitted knobs only (never pollute transport gaps with detector fov_deg)
    transport_omitted_knobs = [
        k
        for k in (
            "core_diameter_nm",
            "size_polydispersity_frac",
            "lattice_topology",
            "neck_diameter_nm",
            "ligand_length_nm",
            "broken_neck_fraction",
            "trap_density_cm3",
            "doping_or_carrier_density",
            "temperature_K",
        )
        if k in record.omitted_quality_knobs
    ]

    quality_gap: Dict[str, Any] = {
        "reported_mobility_cm2_Vs": mu_rep,
        "nominal_mobility_cm2_Vs": (
            round(nom_rep.effective_mobility_cm2_Vs, 6)
            if (nom_rep is not None and diag_all_valid)
            else None
        ),
        "clean_ceiling_mobility_cm2_Vs": (
            round(raw_reports["clean_single_grain_ceiling"].effective_mobility_cm2_Vs, 6)
            if ("clean_single_grain_ceiling" in raw_reports and diag_all_valid)
            else None
        ),
        "pessimistic_mobility_cm2_Vs": (
            round(raw_reports["pessimistic_disorder"].effective_mobility_cm2_Vs, 6)
            if ("pessimistic_disorder" in raw_reports and diag_all_valid)
            else None
        ),
        "mobility_ratio_vs_nominal": None,
        "mobility_ratio_vs_clean_ceiling": None,
        "envelope_zone": None,
        "transport_diagnostics_valid": diag_all_valid,
        "failed_diagnostic_scenarios": failed_diag_scenarios,
        "required_unstated_knobs": [],
    }

    if is_local_sts and nom_rep is not None:
        m_neck_sts = re.search(r"0\.7\s+and\s+(\d+(?:\.\d+)?)\s*ev", notes_lc)
        quality_gap["local_spectroscopy_observable_separation"] = {
            "observable_type": "local_multilayer_sts_quasiparticle_ldos",
            "reported_sts_qd_bandgap_eV": float(eg_rep) if eg_rep is not None else None,
            "reported_sts_neck_bandgap_eV": float(m_neck_sts.group(1)) if m_neck_sts else None,
            "model_3d_superlattice_quasiparticle_gap_eV": round(nom_rep.quasiparticle_gap_eV, 6),
            "model_3d_film_optical_gap_eV": round(nom_rep.optical_gap_eV, 6),
            "model_single_dot_quasiparticle_gap_eV": round(nom_rep.single_dot_quasiparticle_gap_eV, 6),
            "comparable_to_film_optical_gap": False,
        }

    uncertainty_info: Dict[str, Any] = {
        "evaluated": False,
        "reported_mobility_cm2_Vs": mu_rep,
        "reported_mobility_std_cm2_Vs": _extract_reported_mobility_std_cm2_Vs(record),
        "ensemble_seeds": [],
        "relative_model_discretization_uncertainty": 0.10,
    }

    theory_comp: Optional[Dict[str, Any]] = None
    short_reports = (
        {
            "pess": raw_reports["pessimistic_disorder"],
            "nom": raw_reports["nominal_reported"],
            "clean": raw_reports["clean_single_grain_ceiling"],
        }
        if (aud_mat is not None and diag_all_valid)
        else {}
    )

    # Pure physics, domain, and diagnostic rule-based verdict assignment (zero paper_id hardcoding)
    if record.category == "theory_or_review":
        classification = "THEORY_OR_REVIEW_REFERENCE"
        theory_comp = _build_theory_or_review_comparison(record, short_reports)
        rationale = str(theory_comp["agreement_assessment"])
    elif meta.get("outside_model_domain"):
        classification = "OUTSIDE_MODEL_DOMAIN"
        quality_gap["envelope_zone"] = "OUTSIDE_MODEL_DOMAIN"
        reasons_txt = "; ".join(meta.get("domain_violation_reasons") or [meta.get("reason", "outside domain")])
        sub_claims = [c["claim_id"] for c in evaluated_claims if c["claim_domain"] == "photodetector" and c["in_cqd_model_domain"]]
        sub_suffix = (
            f" Secondary in-domain CQD detector claim(s) {sub_claims} evaluated separately without cross-material contamination."
            if sub_claims
            else ""
        )
        rationale = f"Outside mesoscopic single-manifold CQD model domain ({reasons_txt}).{sub_suffix}"
    elif aud_mat is not None and not diag_all_valid:
        any_ood_or_neut = any(
            raw_reports[sc].out_of_domain
            or (not raw_reports[sc].neutrality_satisfied)
            or raw_reports[sc].band_overlap_or_inversion
            for sc in failed_diag_scenarios
        )
        classification = "OUTSIDE_MODEL_DOMAIN" if any_ood_or_neut else "UNTESTABLE_INSUFFICIENT_SPEC"
        quality_gap["envelope_zone"] = "INVALID_TRANSPORT_DIAGNOSTICS_FAIL_CLOSED"
        rationale = (
            f"Failed closed on Wave 3A transport diagnostics in scenarios {failed_diag_scenarios}; "
            "invalid scenarios are excluded from envelope bounds."
        )
    elif aud_mat is not None and nom_rep is not None:
        mu_p_val = raw_reports["pessimistic_disorder"].effective_mobility_cm2_Vs
        mu_n_val = nom_rep.effective_mobility_cm2_Vs
        mu_c_val = raw_reports["clean_single_grain_ceiling"].effective_mobility_cm2_Vs

        if mu_rep is not None:
            mu_val = float(mu_rep)
            sigma_exp = uncertainty_info["reported_mobility_std_cm2_Vs"]
            quality_gap["mobility_ratio_vs_nominal"] = round(mu_val / max(mu_n_val, 1.0e-12), 4)
            quality_gap["mobility_ratio_vs_clean_ceiling"] = round(mu_val / max(mu_c_val, 1.0e-12), 4)

            # Multi-seed ensemble spread across ENSEMBLE_UNCERTAINTY_SEEDS
            seed_mus: Dict[str, List[float]] = {sc: [] for sc in SCENARIO_ORDER}
            seed_diag_ok = True
            for sd in ENSEMBLE_UNCERTAINTY_SEEDS:
                for sc_name in SCENARIO_ORDER:
                    if sd == specs[sc_name].seed:
                        rep_sd = raw_reports[sc_name]
                    else:
                        rep_sd = _solve_transport_with_twist_convergence(
                            replace(specs[sc_name], seed=int(sd))
                        )
                    if not _is_transport_report_diagnostically_valid(rep_sd):
                        seed_diag_ok = False
                    else:
                        seed_mus[sc_name].append(float(rep_sd.effective_mobility_cm2_Vs))

            if not seed_diag_ok or any(len(v) == 0 for v in seed_mus.values()):
                mono_ok = False
                classification = "UNTESTABLE_INSUFFICIENT_SPEC"
                quality_gap["envelope_zone"] = "INVALID_ENSEMBLE_SEED_DIAGNOSTICS_FAIL_CLOSED"
                rationale = "Failed closed: one or more ensemble uncertainty seeds failed transport diagnostics."
            else:
                p_arr = np.asarray(seed_mus["pessimistic_disorder"], dtype=np.float64)
                n_arr = np.asarray(seed_mus["nominal_reported"], dtype=np.float64)
                c_arr = np.asarray(seed_mus["clean_single_grain_ceiling"], dtype=np.float64)

                p_mean, p_std = float(np.mean(p_arr)), (float(np.std(p_arr, ddof=1)) if p_arr.size > 1 else 0.0)
                n_mean, n_std = float(np.mean(n_arr)), (float(np.std(n_arr, ddof=1)) if n_arr.size > 1 else 0.0)
                c_mean, c_std = float(np.mean(c_arr)), (float(np.std(c_arr, ddof=1)) if c_arr.size > 1 else 0.0)
                rel_mod = 0.10

                p_model_sigma = math.sqrt(p_std * p_std + (rel_mod * p_mean) ** 2)
                n_comb_sigma = math.sqrt(sigma_exp * sigma_exp + n_std * n_std + (rel_mod * n_mean) ** 2)
                c_comb_sigma = math.sqrt(sigma_exp * sigma_exp + c_std * c_std + (rel_mod * c_mean) ** 2)

                pess_lower = max(0.0, min(float(np.min(p_arr)), p_mean - p_model_sigma))
                nom_upper = max(float(np.max(n_arr)), n_mean + n_comb_sigma)
                clean_upper = max(float(np.max(c_arr)), c_mean + c_comb_sigma)

                uncertainty_info = {
                    "evaluated": True,
                    "reported_mobility_cm2_Vs": mu_val,
                    "reported_mobility_std_cm2_Vs": round(sigma_exp, 6),
                    "ensemble_seeds": list(ENSEMBLE_UNCERTAINTY_SEEDS),
                    "relative_model_discretization_uncertainty": rel_mod,
                    "pessimistic_seed_mean_cm2_Vs": round(p_mean, 6),
                    "pessimistic_seed_std_cm2_Vs": round(p_std, 6),
                    "pessimistic_seed_min_max_cm2_Vs": [round(float(np.min(p_arr)), 6), round(float(np.max(p_arr)), 6)],
                    "nominal_seed_mean_cm2_Vs": round(n_mean, 6),
                    "nominal_seed_std_cm2_Vs": round(n_std, 6),
                    "nominal_seed_min_max_cm2_Vs": [round(float(np.min(n_arr)), 6), round(float(np.max(n_arr)), 6)],
                    "clean_ceiling_seed_mean_cm2_Vs": round(c_mean, 6),
                    "clean_ceiling_seed_std_cm2_Vs": round(c_std, 6),
                    "clean_ceiling_seed_min_max_cm2_Vs": [round(float(np.min(c_arr)), 6), round(float(np.max(c_arr)), 6)],
                    "pessimistic_lower_decision_bound_cm2_Vs": round(pess_lower, 6),
                    "nominal_upper_decision_bound_cm2_Vs": round(nom_upper, 6),
                    "clean_ceiling_upper_decision_bound_cm2_Vs": round(clean_upper, 6),
                }

                exp_str = f"{mu_val:.3g} +/- {sigma_exp:.3g}" if sigma_exp > 0.0 else f"{mu_val:.3g}"
                if mu_val + sigma_exp < pess_lower:
                    classification = "BELOW_PESSIMISTIC_ENVELOPE"
                    quality_gap["envelope_zone"] = "BELOW_PESSIMISTIC_ENVELOPE"
                    rationale = (
                        f"Reported mobility ({exp_str} cm^2/Vs) lies strictly below the pessimistic disorder "
                        f"lower uncertainty bound ({pess_lower:.3g} cm^2/Vs; seed-42 pessimistic = {mu_p_val:.3g} cm^2/Vs), "
                        "indicating additional unmodeled contact, grain-boundary, or extrinsic transport bottlenecks."
                    )
                elif mu_val <= nom_upper:
                    classification = "CONSISTENT_WITH_REPORTED_QUALITY"
                    quality_gap["envelope_zone"] = "WITHIN_PESSIMISTIC_TO_NOMINAL_UNCERTAINTY_ENVELOPE"
                    rationale = (
                        f"Reported mobility ({exp_str} cm^2/Vs) is scenario-compatible with the target-blind "
                        f"pessimistic-to-nominal uncertainty envelope [{pess_lower:.3g}, {nom_upper:.3g}] cm^2/Vs "
                        f"(nominal multi-seed mean {n_mean:.3g} +/- {n_std:.3g} cm^2/Vs, clean ceiling {mu_c_val:.3g} cm^2/Vs)."
                    )
                elif mu_val <= clean_upper:
                    classification = "REQUIRES_UNSTATED_HIGH_QUALITY"
                    quality_gap["envelope_zone"] = "ABOVE_NOMINAL_WITHIN_CLEAN_CEILING"
                    req_knobs = [
                        k
                        for k in (
                            "size_polydispersity_frac",
                            "neck_diameter_nm",
                            "trap_density_cm3",
                            "broken_neck_fraction",
                            "temperature_K",
                        )
                        if k in record.omitted_quality_knobs
                    ]
                    if not req_knobs:
                        req_knobs.append("sub_1e15_cm3_surface_trap_passivation")
                    quality_gap["required_unstated_knobs"] = req_knobs
                    rationale = (
                        f"Reported mobility ({exp_str} cm^2/Vs) exceeds the nominal uncertainty upper bound "
                        f"({nom_upper:.3g} cm^2/Vs; nominal mean {n_mean:.3g} cm^2/Vs) while remaining within "
                        f"the clean single-grain ceiling ({clean_upper:.3g} cm^2/Vs); requires higher-than-nominal "
                        f"unstated quality on: {', '.join(req_knobs)}."
                    )
                else:
                    classification = "EXCEEDS_CLEAN_CEILING"
                    quality_gap["envelope_zone"] = "EXCEEDS_CLEAN_CEILING"
                    quality_gap["required_unstated_knobs"] = transport_omitted_knobs
                    rationale = (
                        f"Reported mobility ({exp_str} cm^2/Vs) exceeds even the idealized clean single-grain "
                        f"ceiling upper uncertainty bound ({clean_upper:.3g} cm^2/Vs; clean mean {c_mean:.3g} cm^2/Vs)."
                    )
        elif sig_rep is not None:
            sig_val = float(sig_rep)
            sig_p = 0.01 * raw_reports["pessimistic_disorder"].dc_conductivity_S_m
            sig_n = 0.01 * nom_rep.dc_conductivity_S_m
            sig_c = 0.01 * raw_reports["clean_single_grain_ceiling"].dc_conductivity_S_m
            if sig_val < 0.90 * sig_p:
                classification = "BELOW_PESSIMISTIC_ENVELOPE"
                quality_gap["envelope_zone"] = "BELOW_PESSIMISTIC_ENVELOPE"
                rationale = f"Reported DC conductivity ({sig_val:.3g} S/cm) lies below pessimistic bound ({sig_p:.3g} S/cm)."
            elif sig_val <= 1.15 * sig_n:
                classification = "CONSISTENT_WITH_REPORTED_QUALITY"
                quality_gap["envelope_zone"] = "WITHIN_PESSIMISTIC_TO_NOMINAL_UNCERTAINTY_ENVELOPE"
                rationale = f"Reported DC conductivity ({sig_val:.3g} S/cm) lies within [{sig_p:.3g}, {sig_n:.3g}] S/cm."
            elif sig_val <= 1.15 * sig_c:
                classification = "REQUIRES_UNSTATED_HIGH_QUALITY"
                quality_gap["envelope_zone"] = "ABOVE_NOMINAL_WITHIN_CLEAN_CEILING"
                quality_gap["required_unstated_knobs"] = transport_omitted_knobs
                rationale = f"Reported DC conductivity ({sig_val:.3g} S/cm) lies between nominal ({sig_n:.3g}) and clean ceiling ({sig_c:.3g}) S/cm."
            else:
                classification = "EXCEEDS_CLEAN_CEILING"
                quality_gap["envelope_zone"] = "EXCEEDS_CLEAN_CEILING"
                rationale = f"Reported DC conductivity ({sig_val:.3g} S/cm) exceeds clean ceiling ({sig_c:.3g} S/cm)."
        else:
            classification = "UNTESTABLE_INSUFFICIENT_SPEC"
            quality_gap["envelope_zone"] = "NO_DIRECT_NON_CIRCULAR_TRANSPORT_TARGET"
            quality_gap["required_unstated_knobs"] = transport_omitted_knobs
            if is_local_sts:
                rationale = (
                    f"No transport mobility/conductivity metric reported; local multilayer 3D STS dot/neck "
                    f"quasiparticle LDOS gaps ({eg_rep} / 1.1 eV) are separated from 3D superlattice "
                    f"quasiparticle gap ({nom_rep.quasiparticle_gap_eV:.4f} eV) and film optical gap "
                    f"({nom_rep.optical_gap_eV:.4f} eV)."
                )
            elif meta.get("conditional_optical_inversion"):
                rationale = (
                    f"No direct transport mobility/conductivity reported (core diameter conditionally inverted "
                    f"from optical data; circular self-validation on optical gap/cutoff disabled). "
                    f"Detector classification: {det_classification}."
                )
            else:
                rationale = (
                    f"No direct quantitative mobility or conductivity reported to test against target-blind "
                    f"envelope [{mu_p_val:.3g}, {mu_n_val:.3g}, {mu_c_val:.3g}] cm^2/Vs."
                )
    else:
        classification = "UNTESTABLE_INSUFFICIENT_SPEC"
        quality_gap["envelope_zone"] = "INSUFFICIENT_TARGET_SPEC"
        rationale = "Insufficient target-material quality specification to construct a mesoscopic envelope."

    # Attach transport verdict back onto any transport claim entry
    for cl_out in evaluated_claims:
        if cl_out["claim_domain"] in ("transport", "local_spectroscopy", "theory_or_review"):
            cl_out["claim_verdict"] = classification

    result = AntiHeroAuditResult(
        paper_id=record.paper_id,
        year=record.year,
        journal=record.journal,
        title=record.title,
        authors_short=record.authors_short,
        doi=record.doi,
        category=record.category,
        material=record.material,
        audited_material=aud_mat,
        classification=classification,
        reported_metrics=dict(record.reported_metrics),
        omitted_quality_knobs=record.omitted_quality_knobs,
        scenario_metadata=meta,
        envelopes=envelopes,
        envelope_monotonicity_ok=mono_ok,
        pecunia_blip_check=pecunia,
        quality_gap_analysis=quality_gap,
        theory_comparison=theory_comp,
        rationale=rationale,
        detector_classification=det_classification,
        claims=tuple(evaluated_claims),
        uncertainty_analysis=uncertainty_info,
    )
    if _return_claim_handoff_reports:
        return result, raw_reports, claim_handoff_bundles
    if _return_raw_reports:
        return result, raw_reports
    return result


def _build_representative_9_operating_points() -> List[Dict[str, Any]]:
    """Generate 9 canonical worse / typical / clean operating points across HgTe, PbSe, PbS for cqd-ir-sim."""
    platforms = [
        {
            "platform_id": "HgTe_MWIR_200K",
            "material": "HgTe",
            "core_diameter_nm": 8.4,
            "temperature_K": 200.0,
            "topology": "simple_cubic_3d",
            "band_label": "MWIR (3-5 um)",
        },
        {
            "platform_id": "PbSe_SWIR_MWIR_300K",
            "material": "PbSe",
            "core_diameter_nm": 6.5,
            "temperature_K": 300.0,
            "topology": "simple_cubic_3d",
            "band_label": "eSWIR/MWIR (1.7-2.2 um)",
        },
        {
            "platform_id": "PbS_SWIR_300K",
            "material": "PbS",
            "core_diameter_nm": 5.4,
            "temperature_K": 300.0,
            "topology": "simple_cubic_3d",
            "band_label": "SWIR (1.3-1.6 um)",
        },
    ]
    tiers = [
        (
            "worse_disorder",
            {
                "size_polydispersity_frac": 0.10,
                "neck_ratio": 0.25,
                "ligand_length_nm": 0.65,
                "ligand_barrier_eV": 1.65,
                "broken_neck_fraction": 0.42,
                "neck_width_disorder_frac": 0.25,
                "trap_density_cm3": 1.0e17,
                "kappa_matrix": 2.2,
            },
        ),
        (
            "typical_nominal",
            {
                "size_polydispersity_frac": 0.05,
                "neck_ratio": 0.44,
                "ligand_length_nm": 0.45,
                "ligand_barrier_eV": 1.40,
                "broken_neck_fraction": 0.14,
                "neck_width_disorder_frac": 0.12,
                "trap_density_cm3": 1.0e16,
                "kappa_matrix": 2.8,
            },
        ),
        (
            "clean_ceiling",
            {
                "size_polydispersity_frac": 0.015,
                "neck_ratio": 0.62,
                "ligand_length_nm": 0.32,
                "ligand_barrier_eV": 1.15,
                "broken_neck_fraction": 0.0,
                "neck_width_disorder_frac": 0.02,
                "trap_density_cm3": 1.0e14,
                "kappa_matrix": 4.5,
            },
        ),
    ]

    points: List[Dict[str, Any]] = []
    for plat in platforms:
        d_core = float(plat["core_diameter_nm"])
        for tier_name, t_cfg in tiers:
            spec = SuperlatticeQualitySpec(
                material=str(plat["material"]),
                lattice_topology=str(plat["topology"]),
                core_diameter_nm=d_core,
                size_polydispersity_frac=float(t_cfg["size_polydispersity_frac"]),
                neck_diameter_nm=round(float(t_cfg["neck_ratio"]) * d_core, 4),
                ligand_length_nm=float(t_cfg["ligand_length_nm"]),
                ligand_barrier_eV=float(t_cfg["ligand_barrier_eV"]),
                broken_neck_fraction=float(t_cfg["broken_neck_fraction"]),
                neck_width_disorder_frac=float(t_cfg["neck_width_disorder_frac"]),
                trap_density_cm3=float(t_cfg["trap_density_cm3"]),
                doping_cm3=5.0e16,
                kappa_matrix=float(t_cfg["kappa_matrix"]),
                temperature_K=float(plat["temperature_K"]),
                supercell_shape=(3, 3, 3),
                n_disorder_realizations=3,
                n_k_twist=2,
                seed=42,
            )
            rep = solve_cqd_superlattice_transport(spec)
            lc = float(rep.cutoff_wavelength_um)
            alpha_c = max(float(rep.absorption_at_cutoff_cm1), 500.0)
            qe_500nm = float(np.clip(1.0 - math.exp(-alpha_c * 5.0e-5), 0.02, 0.95))
            points.append(
                {
                    "operating_point_id": f"{plat['platform_id']}__{tier_name}",
                    "platform_id": plat["platform_id"],
                    "spectral_band": plat["band_label"],
                    "quality_tier": tier_name,
                    "blip_reference_300K_bg": {
                        "cutoff_wavelength_um": round(lc, 4),
                        "thin_film_500nm_absorptance_qe": round(qe_500nm, 4),
                        "d_star_blip_pv_unity_qe_jones": compute_blip_detectivity_jones(
                            lc, T_bg_K=300.0, fov_deg=180.0, quantum_efficiency=1.0, mode="photovoltaic"
                        ),
                        "d_star_blip_pv_500nm_film_jones": compute_blip_detectivity_jones(
                            lc, T_bg_K=300.0, fov_deg=180.0, quantum_efficiency=qe_500nm, mode="photovoltaic"
                        ),
                        "d_star_blip_pc_500nm_film_jones": compute_blip_detectivity_jones(
                            lc, T_bg_K=300.0, fov_deg=180.0, quantum_efficiency=qe_500nm, mode="photoconductive"
                        ),
                    },
                    "cqd_ir_sim_handoff": rep.to_cqd_ir_sim_handoff(),
                }
            )
    return points


def run_literature_audit_suite(
    records: Sequence[LiteraturePaperRecord],
    *,
    handoff_out_path: Optional[str | Path] = None,
    report_out_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Audit all LiteraturePaperRecord entries and emit structured report + per-claim cqd-ir-sim handoff batch."""
    if not records:
        raise ValueError("run_literature_audit_suite requires at least one LiteraturePaperRecord")

    audit_results: List[AntiHeroAuditResult] = []
    detector_paper_handoffs: List[Dict[str, Any]] = []
    verdict_counts: Dict[str, int] = {k: 0 for k in AUDIT_CLASSIFICATIONS}
    detector_verdict_counts: Dict[str, int] = {k: 0 for k in DETECTOR_AUDIT_CLASSIFICATIONS}

    for rec in records:
        res_triple = audit_literature_paper(rec, _return_claim_handoff_reports=True)
        assert isinstance(res_triple, tuple) and len(res_triple) == 3
        aud_res, _raw_reps, claim_bundles = res_triple
        audit_results.append(aud_res)
        verdict_counts[aud_res.classification] += 1
        detector_verdict_counts[aud_res.detector_classification] += 1

        for cl_out, det_reps in claim_bundles:
            scen_handoffs = {
                sc_name: det_reps[sc_name].to_cqd_ir_sim_handoff()
                for sc_name in SCENARIO_ORDER
                if sc_name in det_reps
            }
            ck = cl_out["claim_key"]
            detector_paper_handoffs.append(
                {
                    "paper_id": rec.paper_id,
                    "claim_id": cl_out["claim_id"],
                    "claim_key": dict(ck),
                    "year": rec.year,
                    "authors_short": rec.authors_short,
                    "title": rec.title,
                    "reported_primary_material": rec.material,
                    "audited_cqd_material": ck["material"],
                    "audit_classification": aud_res.classification,
                    "detector_classification": cl_out["claim_verdict"],
                    "claim_operating_conditions": {
                        "device_id": ck["device_id"],
                        "geometry": ck["geometry"],
                        "temperature_K": ck["temperature_K"],
                        "bias_V": ck["bias_V"],
                        "freq_hz": ck["freq_hz"],
                        "lambda_signal_um": ck["lambda_signal_um"],
                        "lambda_cutoff_um": ck["lambda_cutoff_um"],
                        "noise_method": ck["noise_method"],
                    },
                    "reported_device_metrics": dict(cl_out["reported_claim_metrics"]),
                    "pecunia_blip_check": dict(cl_out["detector_audit"]),
                    "scenario_handoffs": scen_handoffs,
                }
            )

    summary_table: List[Dict[str, Any]] = []
    for r in audit_results:
        nom_env = r.envelopes.get("nominal_reported", {})
        pess_env = r.envelopes.get("pessimistic_disorder", {})
        clean_env = r.envelopes.get("clean_single_grain_ceiling", {})
        summary_table.append(
            {
                "paper_id": r.paper_id,
                "year": r.year,
                "authors_short": r.authors_short,
                "material": r.material,
                "audited_material": r.audited_material,
                "category": r.category,
                "classification": r.classification,
                "detector_classification": r.detector_classification,
                "reported_mobility_cm2_Vs": r.reported_metrics.get("mobility_cm2_Vs"),
                "reported_mobility_std_cm2_Vs": r.uncertainty_analysis.get("reported_mobility_std_cm2_Vs"),
                "pessimistic_mobility_cm2_Vs": pess_env.get("effective_mobility_cm2_Vs"),
                "nominal_mobility_cm2_Vs": nom_env.get("effective_mobility_cm2_Vs"),
                "clean_ceiling_mobility_cm2_Vs": clean_env.get("effective_mobility_cm2_Vs"),
                "reported_d_star_jones": r.pecunia_blip_check.get("d_star_reported_jones"),
                "d_star_blip_thin_film_qe_jones": r.pecunia_blip_check.get("d_star_blip_thin_film_qe_jones"),
                "d_star_blip_unity_qe_jones": r.pecunia_blip_check.get("d_star_blip_unity_qe_jones"),
                "envelope_monotonicity_ok": r.envelope_monotonicity_ok,
                "omitted_knob_count": len(r.omitted_quality_knobs),
            }
        )

    rep_9_points = _build_representative_9_operating_points()
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    handoff_batch = {
        "schema_version": "kane3d.cqd_ir_sim_handoff_batch.v1.0.0",
        "kane3d_version": str(KANE3D_VERSION),
        "timestamp_utc": ts_utc,
        "sibling_imports_used": False,
        "ir_photodetector_paper_count": len(detector_paper_handoffs),
        "representative_operating_point_count": len(rep_9_points),
        "ir_photodetector_papers": detector_paper_handoffs,
        "representative_superlattice_operating_points": rep_9_points,
    }

    report_payload = {
        "schema_version": "kane3d.literature_envelope_audit_report.v1.0.0",
        "kane3d_version": str(KANE3D_VERSION),
        "timestamp_utc": ts_utc,
        "paper_count": len(audit_results),
        "all_envelopes_monotonic": all(r.envelope_monotonicity_ok for r in audit_results),
        "classification_counts": verdict_counts,
        "detector_classification_counts": detector_verdict_counts,
        "summary_table": summary_table,
        "results": [r.to_dict() for r in audit_results],
        "cqd_ir_sim_handoff_summary": {
            "ir_photodetector_paper_ids": [d["paper_id"] for d in detector_paper_handoffs],
            "ir_photodetector_claim_ids": [d["claim_id"] for d in detector_paper_handoffs],
            "representative_operating_point_ids": [p["operating_point_id"] for p in rep_9_points],
        },
    }

    json.dumps(report_payload, allow_nan=False)
    json.dumps(handoff_batch, allow_nan=False)

    if handoff_out_path is not None:
        hp = Path(handoff_out_path)
        hp.parent.mkdir(parents=True, exist_ok=True)
        tmp_h = hp.with_suffix(".json.tmp")
        tmp_h.write_text(json.dumps(handoff_batch, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        tmp_h.replace(hp)

    if report_out_path is not None:
        rp = Path(report_out_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        tmp_r = rp.with_suffix(".json.tmp")
        tmp_r.write_text(json.dumps(report_payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        tmp_r.replace(rp)

    return {
        "report": report_payload,
        "handoff_batch": handoff_batch,
    }


__all__ = [
    "VALID_PAPER_CATEGORIES",
    "VALID_PAPER_MATERIALS",
    "AUDIT_CLASSIFICATIONS",
    "DETECTOR_AUDIT_CLASSIFICATIONS",
    "SCENARIO_ORDER",
    "ENSEMBLE_UNCERTAINTY_SEEDS",
    "LiteraturePaperRecord",
    "AntiHeroAuditResult",
    "compute_blackbody_photon_flux_detailed",
    "compute_blackbody_photon_flux_cm2_s",
    "compute_blip_detectivity_detailed",
    "compute_blip_detectivity_jones",
    "infer_core_diameter_from_optical_gap_nm",
    "extract_paper_claims",
    "evaluate_pecunia_2025_and_blip",
    "load_literature_records",
    "audit_literature_paper",
    "run_literature_audit_suite",
]
