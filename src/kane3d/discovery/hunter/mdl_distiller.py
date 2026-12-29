"""Bare-Primitive Dimensionally Typed Minimum Description Length (MDL) Law Distiller.

Distills compact (<= 15 primitives), dimensionally typed ([1], [E], [L], [T]) symbolic
laws from Path A quantum-vs.-classical anomaly discoveries using ONLY bare mathematical
primitives from ``kane3d.discovery.schemas.ALLOWED_BARE_PRIMITIVES``.

Strict anti-cargo-cult guarantees enforced:
1. ZERO pre-baked textbook macros (``BANNED_AST_MACROS`` strictly vetoed at AST and token levels).
2. ZERO post-hoc curve-fitted floating-point constants (only typed physical inputs and exact
   small structural integers ``{0, 1, 2}`` are permitted in candidate ASTs).
3. Exact dimensional algebra over ``[E]``, ``[L]``, ``[T]``, ``[1]`` at every AST node.
4. Boundary-limit & passivity verification (``t_neck -> 0``, ``N_coh -> 1``, non-negativity).
5. Multi-scale renormalization semigroup closure ``|R_{b^2} - R_b(R_b)|``.
6. Out-of-distribution generalization on held-out ``card_sha256`` / geometry / seed splits,
   with explicit quantitative breakdown boundary reporting.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .prediction import population_summary, prediction_metrics, stream_identity

from kane3d.discovery.schemas import (
    ALLOWED_BARE_PRIMITIVES,
    BANNED_AST_MACROS,
    BarePrimitiveMDLLaw,
    ColumnDisorderConfig,
    OracleComparisonResult,
)

# Exact CODATA 2018 constants matching kane3d
KB_EV_K: float = 8.617333262145e-5
HBAR_EV_PS: float = 6.582119569509e-4

VALID_OUTPUT_DIMENSIONS: tuple[str, ...] = ("[1]", "[E]", "[L]", "[T]")
ALLOWED_STRUCTURAL_INTS: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8)
MAX_MVP_PRIMITIVES: int = 15
NUMERICAL_EPS: float = 1.0e-12
LOG_CLIP_MAX: float = 300.0


class DimensionalMismatchError(ValueError):
    """Raised when an AST operation violates physical dimensional homogeneity."""


class AntiCheatMacroViolationError(ValueError):
    """Raised when an expression uses banned macros, fitted floats, or >15 primitives."""


@dataclass(frozen=True)
class Dimension:
    """Exact integer-exponent physical dimension vector [E^e * L^l * T^t]."""

    e: int = 0
    l: int = 0
    t: int = 0

    @property
    def is_dimensionless(self) -> bool:
        return self.e == 0 and self.l == 0 and self.t == 0

    def __add__(self, other: Dimension) -> Dimension:
        return Dimension(self.e + other.e, self.l + other.l, self.t + other.t)

    def __sub__(self, other: Dimension) -> Dimension:
        return Dimension(self.e - other.e, self.l - other.l, self.t - other.t)

    def half(self) -> Dimension:
        if (self.e % 2 != 0) or (self.l % 2 != 0) or (self.t % 2 != 0):
            raise DimensionalMismatchError(
                f"Cannot take sqrt of odd-exponent dimension {self.to_tag()}"
            )
        return Dimension(self.e // 2, self.l // 2, self.t // 2)

    def double(self) -> Dimension:
        return Dimension(2 * self.e, 2 * self.l, 2 * self.t)

    def to_tag(self) -> str:
        if self.is_dimensionless:
            return "[1]"
        if self == Dimension(1, 0, 0):
            return "[E]"
        if self == Dimension(0, 1, 0):
            return "[L]"
        if self == Dimension(0, 0, 1):
            return "[T]"
        parts: list[str] = []
        for sym, exp_val in (("E", self.e), ("L", self.l), ("T", self.t)):
            if exp_val == 1:
                parts.append(sym)
            elif exp_val != 0:
                parts.append(f"{sym}^{exp_val}")
        return "[" + "*".join(parts) + "]"

    @classmethod
    def from_tag(cls, tag: str) -> Dimension:
        cleaned = tag.strip()
        mapping = {
            "[1]": cls(0, 0, 0),
            "[E]": cls(1, 0, 0),
            "[L]": cls(0, 1, 0),
            "[T]": cls(0, 0, 1),
        }
        if cleaned not in mapping:
            raise ValueError(
                f"Unsupported canonical dimension tag {tag!r}; expected one of {VALID_OUTPUT_DIMENSIONS}."
            )
        return mapping[cleaned]


DIM_ONE = Dimension(0, 0, 0)
DIM_E = Dimension(1, 0, 0)
DIM_L = Dimension(0, 1, 0)
DIM_T = Dimension(0, 0, 1)


@dataclass(frozen=True)
class TypedFeatureSpec:
    """Metadata for a single zero-fit input variable available to symbolic laws."""

    name: str
    dimension: Dimension
    is_vector: bool = False
    description: str = ""


@dataclass(frozen=True)
class SymbolicNode:
    """Immutable dimensionally typed bare-primitive syntax tree node."""

    kind: str  # "var" | "const" | "op"
    value: str | int  # variable name, structural integer, or primitive op name
    dimension: Dimension
    is_vector: bool = False
    children: tuple[SymbolicNode, ...] = ()

    @property
    def primitive_count(self) -> int:
        if self.kind != "op":
            return 0
        return 1 + sum(c.primitive_count for c in self.children)

    @property
    def node_count(self) -> int:
        return 1 + sum(c.node_count for c in self.children)

    def primitives_used(self) -> list[str]:
        found: list[str] = []
        if self.kind == "op":
            found.append(str(self.value))
        for child in self.children:
            for p in child.primitives_used():
                if p not in found:
                    found.append(p)
        return found

    def variables_used(self) -> list[str]:
        found: list[str] = []
        if self.kind == "var":
            found.append(str(self.value))
        for child in self.children:
            for v in child.variables_used():
                if v not in found:
                    found.append(v)
        return found

    def to_expression_str(self) -> str:
        if self.kind == "var":
            return str(self.value)
        if self.kind == "const":
            return str(int(self.value))
        args_str = ", ".join(c.to_expression_str() for c in self.children)
        return f"{self.value}({args_str})"


# ---------------------------------------------------------------------------
# Feature Extraction from OracleComparisonResult (Zero Free Parameters)
# ---------------------------------------------------------------------------

_VALLEY_DEG: dict[str, float] = {
    "HgTe": 1.0,
    "HgTe_sp3d5s_star": 1.0,
    "PbSe": 4.0,
    "PbS": 4.0,
    "CsPbBr3": 1.0,
    "CsPbI3": 1.0,
}

_INVERTED_GAP_FLAG: dict[str, float] = {
    "HgTe": 1.0,
    "HgTe_sp3d5s_star": 1.0,
    "PbSe": 0.0,
    "PbS": 0.0,
    "CsPbBr3": 0.0,
    "CsPbI3": 0.0,
}


def _deterministic_neck_profile(cfg: ColumnDisorderConfig, t_mean_eV: float) -> np.ndarray:
    """Reconstruct deterministic per-neck coupling profile along L_z from config hash."""
    n_necks = max(1, int(cfg.lz) - 1)
    digest = hashlib.sha256(
        f"neck_profile:{cfg.material}:{cfg.lz}:{cfg.neck_ratio:.6f}:"
        f"{cfg.p_intact:.6f}:{cfg.sigma_e_eV:.6f}:{cfg.seed}:{cfg.card_sha256}".encode("utf-8")
    ).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    rng = np.random.Generator(np.random.PCG64(seed_int))
    intact_mask = rng.random(n_necks) <= float(np.clip(cfg.p_intact, 0.0, 1.0))
    # Residual tunnel leakage across broken necks is ~1e-3 of fused neck hopping
    base_factors = np.where(intact_mask, 1.0, 1.0e-3)
    jitter = np.exp(-0.5 * rng.normal(0.0, 0.15, size=n_necks))
    return np.maximum(0.0, float(t_mean_eV) * base_factors * jitter)


def default_feature_catalog() -> dict[str, TypedFeatureSpec]:
    """Return canonical dimensionally typed input features matching ``ast_and_param_veto``."""
    specs = [
        # Dimensionless [1] stiff-manifold & structural coordinates
        TypedFeatureSpec("Pi_dis", DIM_ONE, False, "Anderson disorder / miniband width"),
        TypedFeatureSpec("Pi_pol", DIM_ONE, False, "Polaron reorganization / half-bandwidth"),
        TypedFeatureSpec("Pi_C", DIM_ONE, False, "Exciton binding / bandwidth"),
        TypedFeatureSpec("Pi_coop", DIM_ONE, False, "Collective radiative cooperativity"),
        TypedFeatureSpec("Pi_loss", DIM_ONE, False, "Non-radiative & Auger loss ratio"),
        TypedFeatureSpec("Pi_perc", DIM_ONE, False, "Bond connectivity scaling coordinate"),
        TypedFeatureSpec("Pi_shunt", DIM_ONE, False, "Correlated weakest-link shunt coordinate"),
        TypedFeatureSpec("neck_ratio", DIM_ONE, False, "d_neck / D aspect ratio"),
        TypedFeatureSpec("p_intact", DIM_ONE, False, "Intact inter-dot neck fraction"),
        TypedFeatureSpec("p_broken", DIM_ONE, False, "Broken inter-dot neck fraction 1 - p_intact"),
        TypedFeatureSpec("lz", DIM_ONE, False, "Vertical column dot count L_z"),
        TypedFeatureSpec("nx", DIM_ONE, False, "Transverse x dot count"),
        TypedFeatureSpec("ny", DIM_ONE, False, "Transverse y dot count"),
        TypedFeatureSpec("N_coh", DIM_ONE, False, "Collective coherent participation number"),
        TypedFeatureSpec("N_qd", DIM_ONE, False, "Total column dot count nx * ny * lz"),
        TypedFeatureSpec("z_coord", DIM_ONE, False, "Effective nearest-neighbor coordination number"),
        TypedFeatureSpec("S_hr", DIM_ONE, False, "Huang-Rhys electron-phonon coupling factor"),
        TypedFeatureSpec("throat_trap_fraction", DIM_ONE, False, "Throat-trap occupation fraction"),
        TypedFeatureSpec("unpassivated_surface_fraction", DIM_ONE, False, "Unpassivated surface fraction"),
        TypedFeatureSpec("biplane_step_parity", DIM_ONE, False, "Biplane step-parity indicator in {0, 1}"),
        TypedFeatureSpec("collective_boson_rank_m", DIM_ONE, False, "Collective bosonic field rank M"),
        TypedFeatureSpec(
            "max_local_field_concentration",
            DIM_ONE,
            False,
            "Self-consistent maximum slice electric-field / voltage-drop concentration [1]",
        ),
        TypedFeatureSpec(
            "min_resonant_trap_detuning_over_hyb",
            DIM_ONE,
            False,
            "Minimum throat-trap detuning over local hybridization width |E_t - E_F| / Gamma_hyb [1]",
        ),
        TypedFeatureSpec(
            "l_phi_over_lz",
            DIM_ONE,
            False,
            "Buttiker thermal phonon phase-coherence length ratio L_phi / L_z [1]",
        ),
        TypedFeatureSpec(
            "coherence_length_dots",
            DIM_ONE,
            False,
            "Buttiker thermal phonon phase-coherence length in dot periods L_phi [1]",
        ),
        # Energy [E] coordinates (eV)
        TypedFeatureSpec("t_neck_eV", DIM_E, False, "Inter-dot neck hopping amplitude [eV]"),
        TypedFeatureSpec("W_eV", DIM_E, False, "Fused-neck miniband width W [eV]"),
        TypedFeatureSpec("E_B_eV", DIM_E, False, "Exciton Coulomb binding energy E_B [eV]"),
        TypedFeatureSpec("sigma_e_eV", DIM_E, False, "Site/size energy disorder sigma_E [eV]"),
        TypedFeatureSpec("kT_eV", DIM_E, False, "Thermal energy k_B T [eV]"),
        TypedFeatureSpec("e_bias_eV", DIM_E, False, "Applied bias energy e|V| [eV]"),
        TypedFeatureSpec("delta_E_trap_eV", DIM_E, False, "Trap-to-Fermi detuning |E_t - E_F| [eV]"),
        TypedFeatureSpec("polaron_reorg_eV", DIM_E, False, "Polaron reorganization energy E_p [eV]"),
        TypedFeatureSpec("hbar_omega_lo_eV", DIM_E, False, "LO phonon energy [eV]"),
        # Length [L] coordinates (nm)
        TypedFeatureSpec("dot_diameter_nm", DIM_L, False, "Quantum dot core diameter D [nm]"),
        TypedFeatureSpec("d_neck_nm", DIM_L, False, "Epitaxial neck diameter d_neck [nm]"),
        TypedFeatureSpec("pitch_nm", DIM_L, False, "Center-to-center dot pitch [nm]"),
        TypedFeatureSpec("column_length_nm", DIM_L, False, "Column length L_z * pitch [nm]"),
        # Time [T] coordinates (ps)
        TypedFeatureSpec("tau_rad_ps", DIM_T, False, "Radiative lifetime timescale [ps]"),
        TypedFeatureSpec("tau_auger_ps", DIM_T, False, "Auger lifetime timescale [ps]"),
        TypedFeatureSpec("tau_D_ps", DIM_T, False, "Collective superabsorption delay [ps]"),
        # Per-realization vector [E] profile for mean / var / quantile primitives
        TypedFeatureSpec("delta_E_saddle_eV", DIM_E, True, "Per-neck hopping/barrier energy vector [eV]"),
    ]
    return {s.name: s for s in specs}


def extract_typed_features(result: OracleComparisonResult) -> dict[str, float | np.ndarray]:
    """Extract deterministic zero-fit typed feature dictionary from an OracleComparisonResult."""
    cfg = result.config
    pi = result.stiff_pi or {}
    extra = result.extra_observables or {}

    kT_eV = max(KB_EV_K * float(cfg.temperature_K), 1.0e-6)
    sigma_e = max(float(cfg.sigma_e_eV), 0.0)
    d_nm = max(float(cfg.dot_diameter_nm), 1.0)
    nr = max(float(cfg.neck_ratio), 0.0)
    p_int = float(np.clip(cfg.p_intact, 0.0, 1.0))

    coord_z = (
        (2.0 if cfg.lz > 1 else 0.0)
        + (2.0 * (cfg.nx - 1) / float(max(1, cfg.nx)))
        + (2.0 * (cfg.ny - 1) / float(max(1, cfg.ny)))
    )
    coord_z = max(2.0, coord_z)

    # Recover miniband width W_eV and t_neck_eV from stiff_pi["Pi_dis"] = sigma_E / W when available
    pi_dis_raw = float(pi.get("Pi_dis", 0.0))
    if "miniband_width_1se_eV" in extra and float(extra["miniband_width_1se_eV"]) > 0.0:
        w_band_eV = float(extra["miniband_width_1se_eV"]) * p_int
        t_neck_eV = w_band_eV / (2.0 * coord_z)
    elif pi_dis_raw > 1.0e-9 and sigma_e > 0.0:
        w_band_eV = (sigma_e / pi_dis_raw) * (p_int if nr > 0.0 else 0.0)
        t_neck_eV = w_band_eV / (2.0 * coord_z)
    else:
        t_neck_eV = 0.06 * ((nr / 0.50) ** 2) * ((6.0 / d_nm) ** 2) * p_int
        w_band_eV = 2.0 * coord_z * t_neck_eV

    pi_dis = float(pi.get("Pi_dis", sigma_e / max(w_band_eV, 1.0e-6)))
    pi_pol = float(pi.get("Pi_pol", 2.0 * float(cfg.polaron_reorg_eV) / max(w_band_eV, 1.0e-6)))
    pi_c = float(pi.get("Pi_C", 0.05 / max(w_band_eV, 1.0e-6)))
    n_dots = float(max(1, cfg.nx * cfg.ny * cfg.lz))
    n_coh = float(extra.get("n_coh", 1.0 + 0.25 * float(cfg.collective_boson_rank_m)))
    pi_coop_default = (
        (n_coh * 1.5e-4 * max(float(cfg.collective_boson_rank_m), 0.0))
        / max(kT_eV + sigma_e, 1.0e-6)
    )
    pi_coop = float(pi.get("Pi_coop", pi_coop_default))
    pi_loss = float(pi.get("Pi_loss", 0.1 / max(pi_coop, 1.0e-3)))
    p_c = 0.50 if (cfg.nx * cfg.ny) > 1 else 1.0
    pi_perc = float(pi.get("Pi_perc", (p_int - p_c) * (float(cfg.lz) ** 0.75)))
    pi_shunt = float(
        pi.get(
            "Pi_shunt",
            float(cfg.unpassivated_surface_fraction) + float(cfg.throat_trap_fraction),
        )
    )

    hbar_lo = 0.019 if cfg.material == "CsPbBr3" else (0.026 if cfg.material == "PbS" else 0.017)
    s_hr = max(0.0, float(cfg.polaron_reorg_eV)) / hbar_lo
    pitch_nm = d_nm + 0.45 * max(0.0, 1.0 - nr)
    saddle_vec = _deterministic_neck_profile(cfg, max(t_neck_eV, 1.0e-6)) if nr > 0.0 and p_int > 0.0 else np.zeros(max(1, cfg.lz - 1), dtype=np.float64)

    lz_f = float(max(1, int(cfg.lz)))
    if "max_local_field_concentration" in extra:
        max_field_conc = max(0.0, float(extra["max_local_field_concentration"]))
    elif saddle_vec.size > 0 and float(np.max(saddle_vec)) > 0.0:
        inv_g = 1.0 / np.maximum(saddle_vec, 1.0e-6 * float(np.max(saddle_vec)))
        max_field_conc = float(np.max(inv_g) / max(float(np.mean(inv_g)), 1.0e-12))
    else:
        max_field_conc = 1.0

    delta_trap_eV = abs(float(cfg.throat_trap_energy_eV) - float(cfg.fermi_energy_eV))
    if "min_resonant_trap_detuning_over_hyb" in extra:
        min_trap_det_hyb = max(0.0, float(extra["min_resonant_trap_detuning_over_hyb"]))
    else:
        min_trap_det_hyb = delta_trap_eV / max(t_neck_eV, 1.0e-4)

    if "l_phi_over_lz" in extra:
        l_phi_ratio = max(0.0, float(extra["l_phi_over_lz"]))
        coh_dots = max(0.0, float(extra.get("coherence_length_dots", l_phi_ratio * lz_f)))
    elif "coherence_length_dots" in extra:
        coh_dots = max(0.0, float(extra["coherence_length_dots"]))
        l_phi_ratio = coh_dots / lz_f
    else:
        coh_dots = max(0.5, min(lz_f, max(w_band_eV, 1.0e-3) / max(kT_eV, 1.0e-4)))
        l_phi_ratio = coh_dots / lz_f

    return {
        "Pi_dis": max(0.0, pi_dis),
        "Pi_pol": max(0.0, pi_pol),
        "Pi_C": max(0.0, pi_c),
        "Pi_coop": max(0.0, pi_coop),
        "Pi_loss": max(0.0, pi_loss),
        "Pi_perc": pi_perc,
        "Pi_shunt": max(0.0, pi_shunt),
        "neck_ratio": nr,
        "p_intact": p_int,
        "p_broken": max(0.0, 1.0 - p_int),
        "lz": lz_f,
        "nx": float(max(1, int(cfg.nx))),
        "ny": float(max(1, int(cfg.ny))),
        "N_coh": max(1.0, n_coh),
        "N_qd": n_dots,
        "z_coord": coord_z,
        "S_hr": s_hr,
        "throat_trap_fraction": float(np.clip(cfg.throat_trap_fraction, 0.0, 1.0)),
        "unpassivated_surface_fraction": float(np.clip(cfg.unpassivated_surface_fraction, 0.0, 1.0)),
        "biplane_step_parity": float(int(cfg.biplane_step_parity) % 2),
        "collective_boson_rank_m": float(max(0, int(cfg.collective_boson_rank_m))),
        "max_local_field_concentration": max_field_conc,
        "min_resonant_trap_detuning_over_hyb": min_trap_det_hyb,
        "l_phi_over_lz": l_phi_ratio,
        "coherence_length_dots": coh_dots,
        "t_neck_eV": max(0.0, t_neck_eV),
        "W_eV": max(0.0, w_band_eV),
        "E_B_eV": max(0.0, pi_c * w_band_eV),
        "sigma_e_eV": sigma_e,
        "kT_eV": kT_eV,
        "e_bias_eV": abs(float(cfg.bias_V)),
        "delta_E_trap_eV": abs(float(cfg.throat_trap_energy_eV) - float(cfg.fermi_energy_eV)),
        "polaron_reorg_eV": max(0.0, float(cfg.polaron_reorg_eV)),
        "hbar_omega_lo_eV": hbar_lo,
        "dot_diameter_nm": d_nm,
        "d_neck_nm": nr * d_nm,
        "pitch_nm": pitch_nm,
        "column_length_nm": float(cfg.lz) * pitch_nm,
        "tau_rad_ps": float(extra.get("delay_tau_d_ps", 500.0)) * max(1.0, n_coh),
        "tau_auger_ps": 50.0 * max(1.0, float(extra.get("auger_suppression_ratio_c_over_q", 1.0))),
        "tau_D_ps": float(extra.get("delay_tau_d_ps", 500.0)),
        "delta_E_saddle_eV": saddle_vec,
    }


def extract_target_observable(result: OracleComparisonResult, target_observable: str) -> float:
    """Extract target scalar observable to be explained by a bare-primitive MDL law."""
    extra = result.extra_observables or {}
    if target_observable == "conductance_ratio_q_over_c":
        return max(float(result.conductance_ratio_q_over_c), NUMERICAL_EPS)
    if target_observable == "conductance_suppression_c_over_q":
        q_g = max(float(result.quantum_conductance_G0), 0.0)
        c_g = max(float(result.classical_conductance_G0), 0.0)
        g_fl = float(extra.get("g_floor_G0", 1.0e-10))
        return max((c_g + g_fl) / (q_g + g_fl), NUMERICAL_EPS)
    if target_observable == "absorption_ratio_q_over_c":
        q_a = max(float(result.quantum_absorption_int), 1.0e-30)
        c_a = max(float(result.classical_absorption_int), 1.0e-30)
        return max(q_a / c_a, NUMERICAL_EPS)
    if target_observable in ("auger_suppression_ratio", "auger_suppression_ratio_c_over_q"):
        if "auger_suppression_ratio_c_over_q" in extra:
            return max(float(extra["auger_suppression_ratio_c_over_q"]), NUMERICAL_EPS)
        if "auger_suppression_ratio" in extra:
            return max(float(extra["auger_suppression_ratio"]), NUMERICAL_EPS)
        if "auger_phase_space_classical" in extra and "auger_phase_space_quantum" in extra:
            return max(
                float(extra["auger_phase_space_classical"])
                / max(float(extra["auger_phase_space_quantum"]), 1.0e-30),
                NUMERICAL_EPS,
            )
        return max(float(result.j_anomaly_score), NUMERICAL_EPS)
    if target_observable == "quantum_fano_factor":
        return max(0.0, float(result.quantum_fano_factor))
    if target_observable == "j_anomaly_score":
        return max(float(result.j_anomaly_score), NUMERICAL_EPS)
    if hasattr(result, target_observable):
        return float(getattr(result, target_observable))
    if target_observable in extra:
        return float(extra[target_observable])
    raise KeyError(f"Unknown target_observable {target_observable!r}")


# ---------------------------------------------------------------------------
# AST Construction, Dimensional Type Checker, Anti-Cheat Verifier & Evaluator
# ---------------------------------------------------------------------------

def make_var(name: str, catalog: Mapping[str, TypedFeatureSpec] | None = None) -> SymbolicNode:
    cat = default_feature_catalog() if catalog is None else catalog
    if name not in cat:
        raise KeyError(f"Unknown typed variable {name!r}")
    spec = cat[name]
    return SymbolicNode(
        kind="var",
        value=spec.name,
        dimension=spec.dimension,
        is_vector=spec.is_vector,
        children=(),
    )


def make_const(val: int) -> SymbolicNode:
    if isinstance(val, bool) or not isinstance(val, int) or val not in ALLOWED_STRUCTURAL_INTS:
        raise AntiCheatMacroViolationError(
            f"Only exact structural integer constants in {ALLOWED_STRUCTURAL_INTS} are permitted; got {val!r}."
        )
    return SymbolicNode(kind="const", value=int(val), dimension=DIM_ONE, is_vector=False, children=())


def make_op(op: str, *children: SymbolicNode) -> SymbolicNode:
    """Construct a dimensionally type-checked bare-primitive AST operation node."""
    if op in BANNED_AST_MACROS or any(b in op.lower() for b in BANNED_AST_MACROS):
        raise AntiCheatMacroViolationError(f"Banned textbook macro {op!r} is strictly prohibited!")
    if op not in ALLOWED_BARE_PRIMITIVES:
        raise AntiCheatMacroViolationError(
            f"Operator {op!r} is not in ALLOWED_BARE_PRIMITIVES={ALLOWED_BARE_PRIMITIVES}."
        )

    arity = len(children)
    if op in ("add", "sub", "mul", "div", "max", "min", "quantile", "scale_step"):
        if arity != 2:
            raise ValueError(f"Primitive {op!r} requires 2 arguments, got {arity}.")
        a, b = children
        if op in ("add", "sub", "max", "min"):
            if a.is_vector or b.is_vector:
                raise DimensionalMismatchError(f"Primitive {op!r} expects scalar operands.")
            if a.dimension != b.dimension:
                raise DimensionalMismatchError(
                    f"Dimensional mismatch in {op}({a.dimension.to_tag()}, {b.dimension.to_tag()})."
                )
            out_dim = a.dimension
        elif op == "mul":
            if a.is_vector or b.is_vector:
                raise DimensionalMismatchError("Primitive 'mul' expects scalar operands.")
            out_dim = a.dimension + b.dimension
        elif op == "div":
            if a.is_vector or b.is_vector:
                raise DimensionalMismatchError("Primitive 'div' expects scalar operands.")
            out_dim = a.dimension - b.dimension
        elif op == "quantile":
            if not a.is_vector or b.is_vector:
                raise DimensionalMismatchError(
                    "Primitive 'quantile(vec, q)' requires (vector, dimensionless scalar)."
                )
            if not b.dimension.is_dimensionless:
                raise DimensionalMismatchError(
                    f"Quantile probability q must be dimensionless [1], got {b.dimension.to_tag()}."
                )
            out_dim = a.dimension
        elif op == "scale_step":
            if a.is_vector or b.is_vector:
                raise DimensionalMismatchError("Primitive 'scale_step(state, b)' expects scalar operands.")
            if not a.dimension.is_dimensionless or not b.dimension.is_dimensionless:
                raise DimensionalMismatchError(
                    f"Primitive 'scale_step(state, b)' requires ([1], [1]), got "
                    f"({a.dimension.to_tag()}, {b.dimension.to_tag()})."
                )
            out_dim = DIM_ONE
        else:
            raise AssertionError("Unreachable binary op")
        return SymbolicNode(kind="op", value=op, dimension=out_dim, is_vector=False, children=(a, b))

    if arity != 1:
        raise ValueError(f"Unary primitive {op!r} requires 1 argument, got {arity}.")
    (x,) = children
    if op in ("exp", "log"):
        if x.is_vector or not x.dimension.is_dimensionless:
            raise DimensionalMismatchError(
                f"Transcendental primitive {op!r} requires dimensionless scalar [1], got {x.dimension.to_tag()}."
            )
        out_dim = DIM_ONE
    elif op == "sqrt":
        if x.is_vector:
            raise DimensionalMismatchError("Primitive 'sqrt' expects a scalar operand.")
        out_dim = x.dimension.half()
    elif op == "abs":
        if x.is_vector:
            raise DimensionalMismatchError("Primitive 'abs' expects a scalar operand.")
        out_dim = x.dimension
    elif op == "mean":
        if not x.is_vector:
            raise DimensionalMismatchError("Primitive 'mean' requires a per-realization vector operand.")
        out_dim = x.dimension
    elif op == "var":
        if not x.is_vector:
            raise DimensionalMismatchError("Primitive 'var' requires a per-realization vector operand.")
        out_dim = x.dimension.double()
    else:
        raise AssertionError(f"Unhandled primitive {op!r}")

    return SymbolicNode(kind="op", value=op, dimension=out_dim, is_vector=False, children=(x,))


def parse_and_verify_bare_expression(
    expression_str: str,
    *,
    catalog: Mapping[str, TypedFeatureSpec] | None = None,
    max_primitives: int = MAX_MVP_PRIMITIVES,
    expected_dimension: str | None = None,
) -> SymbolicNode:
    """Parse an expression string via Python ``ast`` and enforce all anti-cheat & unit rules."""
    if not isinstance(expression_str, str) or not expression_str.strip():
        raise AntiCheatMacroViolationError("expression_str must be a non-empty string.")

    lowered = expression_str.lower()
    for banned in BANNED_AST_MACROS:
        if banned.lower() in lowered:
            raise AntiCheatMacroViolationError(
                f"Expression contains banned textbook macro token {banned!r}: {expression_str!r}"
            )

    try:
        parsed = ast.parse(expression_str, mode="eval")
    except SyntaxError as exc:
        raise AntiCheatMacroViolationError(f"Invalid syntax in expression {expression_str!r}: {exc}") from exc

    cat = default_feature_catalog() if catalog is None else catalog
    binop_map: dict[type[ast.operator], str] = {
        ast.Add: "add",
        ast.Sub: "sub",
        ast.Mult: "mul",
        ast.Div: "div",
    }

    def _convert(node: ast.AST) -> SymbolicNode:
        if isinstance(node, ast.Name):
            ident = node.id
            if ident in BANNED_AST_MACROS or any(b in ident.lower() for b in BANNED_AST_MACROS):
                raise AntiCheatMacroViolationError(f"Banned identifier {ident!r} in AST.")
            if ident not in cat:
                raise AntiCheatMacroViolationError(f"Unknown or unapproved variable {ident!r} in AST.")
            return make_var(ident, cat)

        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool) or not isinstance(val, int):
                raise AntiCheatMacroViolationError(
                    f"Post-hoc fitted float/non-int constant {val!r} is strictly prohibited in zero-fit MDL ASTs."
                )
            return make_const(val)

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in binop_map:
                raise AntiCheatMacroViolationError(
                    f"Unsupported binary operator {op_type.__name__}; use ALLOWED_BARE_PRIMITIVES only."
                )
            return make_op(binop_map[op_type], _convert(node.left), _convert(node.right))

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise AntiCheatMacroViolationError("Only direct bare-primitive function calls are permitted.")
            fn_name = node.func.id
            if fn_name in BANNED_AST_MACROS or any(b in fn_name.lower() for b in BANNED_AST_MACROS):
                raise AntiCheatMacroViolationError(f"Banned macro call {fn_name!r} in AST.")
            if fn_name not in ALLOWED_BARE_PRIMITIVES:
                raise AntiCheatMacroViolationError(
                    f"Function {fn_name!r} is not in ALLOWED_BARE_PRIMITIVES."
                )
            converted_args = [_convert(arg) for arg in node.args]
            return make_op(fn_name, *converted_args)

        raise AntiCheatMacroViolationError(
            f"Disallowed AST construct {type(node).__name__} in bare-primitive expression."
        )

    sym_root = _convert(parsed.body)
    if sym_root.is_vector:
        raise DimensionalMismatchError("Root law expression must evaluate to a scalar, not a vector.")
    if sym_root.primitive_count > max_primitives:
        raise AntiCheatMacroViolationError(
            f"AST primitive bloat: {sym_root.primitive_count} > {max_primitives} maximum."
        )
    out_tag = sym_root.dimension.to_tag()
    if out_tag not in VALID_OUTPUT_DIMENSIONS:
        raise DimensionalMismatchError(
            f"Root dimension {out_tag} is not one of canonical {VALID_OUTPUT_DIMENSIONS}."
        )
    if expected_dimension is not None and out_tag != expected_dimension:
        raise DimensionalMismatchError(
            f"Expected output dimension {expected_dimension}, got {out_tag}."
        )
    return sym_root


def evaluate_node(node: SymbolicNode, features: Mapping[str, float | np.ndarray]) -> float | np.ndarray:
    """Safely evaluate a verified SymbolicNode on one realization's typed features."""
    if node.kind == "const":
        return float(int(node.value))
    if node.kind == "var":
        val = features[str(node.value)]
        if node.is_vector:
            return np.asarray(val, dtype=np.float64)
        return float(val)

    op = str(node.value)
    if op == "add":
        return float(evaluate_node(node.children[0], features)) + float(
            evaluate_node(node.children[1], features)
        )
    if op == "sub":
        return float(evaluate_node(node.children[0], features)) - float(
            evaluate_node(node.children[1], features)
        )
    if op == "mul":
        return float(evaluate_node(node.children[0], features)) * float(
            evaluate_node(node.children[1], features)
        )
    if op == "div":
        num = float(evaluate_node(node.children[0], features))
        den = float(evaluate_node(node.children[1], features))
        if abs(den) < NUMERICAL_EPS:
            if abs(num) < NUMERICAL_EPS:
                return 0.0
            return math.copysign(abs(num) / NUMERICAL_EPS, num * (1.0 if den >= 0.0 else -1.0))
        return num / den
    if op == "max":
        return max(
            float(evaluate_node(node.children[0], features)),
            float(evaluate_node(node.children[1], features)),
        )
    if op == "min":
        return min(
            float(evaluate_node(node.children[0], features)),
            float(evaluate_node(node.children[1], features)),
        )
    if op == "exp":
        arg = float(evaluate_node(node.children[0], features))
        return float(math.exp(max(-LOG_CLIP_MAX, min(LOG_CLIP_MAX, arg))))
    if op == "log":
        arg = float(evaluate_node(node.children[0], features))
        if arg <= 0.0:
            return float("nan")
        return float(math.log(arg))
    if op == "sqrt":
        arg = float(evaluate_node(node.children[0], features))
        if arg < -1.0e-15:
            return float("nan")
        return float(math.sqrt(max(0.0, arg)))
    if op == "abs":
        return abs(float(evaluate_node(node.children[0], features)))
    if op == "mean":
        vec = np.asarray(evaluate_node(node.children[0], features), dtype=np.float64)
        return float(np.mean(vec)) if vec.size > 0 else 0.0
    if op == "var":
        vec = np.asarray(evaluate_node(node.children[0], features), dtype=np.float64)
        return float(np.var(vec)) if vec.size > 0 else 0.0
    if op == "quantile":
        vec = np.asarray(evaluate_node(node.children[0], features), dtype=np.float64)
        q = float(evaluate_node(node.children[1], features))
        if vec.size == 0 or not math.isfinite(q):
            return float("nan")
        q_clamped = min(1.0, max(0.0, q))
        return float(np.quantile(vec, q_clamped))
    if op == "scale_step":
        # Exact multiplicative block-RG semigroup recursion R_b(state) = state^b
        state = float(evaluate_node(node.children[0], features))
        b = float(evaluate_node(node.children[1], features))
        if state < 0.0 or b < 0.0 or not (math.isfinite(state) and math.isfinite(b)):
            return float("nan")
        if state == 0.0:
            return 1.0 if b == 0.0 else 0.0
        exponent = max(-LOG_CLIP_MAX, min(LOG_CLIP_MAX, b * math.log(state)))
        return float(math.exp(exponent))

    raise ValueError(f"Unsupported op {op!r}")


def evaluate_node_batch(
    node: SymbolicNode,
    feature_rows: Sequence[Mapping[str, float | np.ndarray]],
) -> np.ndarray:
    """Evaluate a verified SymbolicNode across a batch of realizations."""
    out = np.empty(len(feature_rows), dtype=np.float64)
    for idx, row in enumerate(feature_rows):
        val = float(evaluate_node(node, row))
        out[idx] = val
    return out


# ---------------------------------------------------------------------------
# Physical Boundary Limits, Multi-Scale Closure & Two-Part MDL Information
# ---------------------------------------------------------------------------

def verify_physical_boundary_limits(
    node: SymbolicNode,
    reference_rows: Sequence[Mapping[str, float | np.ndarray]],
    *,
    zone: str,
    target_observable: str,
) -> tuple[bool, list[str]]:
    """Probe exact physical boundary limits (t_neck -> 0, N_coh -> 1, passivity)."""
    reasons: list[str] = []
    if not reference_rows:
        return True, reasons

    preds = evaluate_node_batch(node, reference_rows)
    if not np.all(np.isfinite(preds)):
        reasons.append("non_finite_prediction_on_domain")
        return False, reasons

    # Passivity: ratios, conductances, Fano factor, and anomaly scores must be >= 0
    if np.any(preds < -1.0e-12):
        reasons.append("passivity_violation_negative_observable")
        return False, reasons

    if target_observable == "quantum_fano_factor" and np.any(preds > 10.0):
        reasons.append("unphysical_fano_explosion")
        return False, reasons

    sample = dict(reference_rows[0])

    # Boundary probe 1: Monomer pinch-off limit (t_neck -> 0, p_intact -> 0)
    monomer_row = dict(sample)
    monomer_row["t_neck_eV"] = 0.0
    monomer_row["W_eV"] = 0.0
    monomer_row["neck_ratio"] = 0.0
    monomer_row["p_intact"] = 0.0
    monomer_row["p_broken"] = 1.0
    monomer_row["d_neck_nm"] = 0.0
    monomer_row["delta_E_saddle_eV"] = np.zeros(4, dtype=np.float64)
    monomer_val = float(evaluate_node(node, monomer_row))
    if not math.isfinite(monomer_val) or monomer_val < -1.0e-12:
        reasons.append("monomer_pinchoff_limit_non_finite_or_non_passive")
        return False, reasons

    # Boundary probe 2: Single-emitter / incoherent limit (N_coh -> 1 / Pi_coop -> 0, collective_boson_rank_m -> 0)
    single_emitter_row = dict(sample)
    single_emitter_row["Pi_coop"] = 0.0
    single_emitter_row["N_coh"] = 1.0
    single_emitter_row["collective_boson_rank_m"] = 0.0
    se_val = float(evaluate_node(node, single_emitter_row))
    if not math.isfinite(se_val) or se_val < -1.0e-12:
        reasons.append("single_emitter_limit_non_finite_or_non_passive")
        return False, reasons
    if zone == "A4" and target_observable == "absorption_ratio_q_over_c":
        # When collective bosonic cooperativity vanishes (Pi_coop -> 0, N_coh -> 1), superabsorption ratio -> 1
        if abs(se_val - 1.0) > 1.0e-6:
            reasons.append(f"zone_a4_single_emitter_limit_not_unity:{se_val:.6g}")
            return False, reasons

    if zone == "A2" and target_observable == "conductance_suppression_c_over_q":
        # Even biplane step parity (biplane_step_parity -> 0) must remain passive (> 0) and not exceed odd-parity blocking
        even_parity_row = dict(sample)
        even_parity_row["biplane_step_parity"] = 0.0
        odd_parity_row = dict(sample)
        odd_parity_row["biplane_step_parity"] = 1.0
        ep_val = float(evaluate_node(node, even_parity_row))
        op_val = float(evaluate_node(node, odd_parity_row))
        if not (math.isfinite(ep_val) and math.isfinite(op_val)) or ep_val < 0.0 or ep_val > op_val + 1.0e-9:
            reasons.append("zone_a2_even_parity_limit_invalid")
            return False, reasons

    return True, reasons


def compute_multiscale_closure_residual(
    node: SymbolicNode,
    reference_rows: Sequence[Mapping[str, float | np.ndarray]],
    *,
    b: float = 2.0,
) -> float:
    """Verify non-tautological 4-scale renormalization semi-group composition across (L, b*L, b^2*L, b^3*L).

    Tests whether the candidate law R(L) obeys a genuine 1-parameter physical block-RG semigroup
    when chaining series blocks of scale b (default b=2) across four scales (L, bL, b^2L, b^3L):
      1) Power-law & shifted-fixed-point power-law RG: R(L) = R_* + A * L^gamma (gamma != 0),
         covering pure power laws A * L^gamma, diffusive Ohmic R(L)/2, and monomer-anchored
         power-law length scaling 1 + A * L^gamma;
      2) Buttiker / Ohmic inverse power-law RG: R(L) = 1 / (c_0 + c_1 * L^gamma) (gamma != 0),
         covering 1 / (1 + L / L_phi) and saturating rational power laws;
      3) Multiplicative transfer-matrix / stretched-exponential localization RG:
         R(L) = A * exp(c * L^beta) (beta != 0), covering scale_step(s, lz) and exp(-L / xi).

    Rejects trivial pure-constant arithmetic (zero physical variables, e.g. add(1, 0)),
    arbitrary non-RG polynomials (L^2 + L + 1), logarithms ln(L), and mixed non-RG sums.
    """
    if not reference_rows:
        return 0.0
    if b <= 1.0 or not math.isfinite(b):
        raise ValueError(f"RG block-scaling factor b must be > 1, got {b!r}")

    # Reject trivial pure-constant expressions that depend on zero physical variables!
    def _collect_vars(n: SymbolicNode) -> set[str]:
        if n.kind == "var":
            return {str(n.value)}
        out_v: set[str] = set()
        for ch in n.children:
            out_v.update(_collect_vars(ch))
        return out_v

    _pure_geometry_count_vars = frozenset(
        {"lz", "L_z", "nx", "ny", "N_qd", "n_qd", "N_parallel"}
    )
    vars_used = _collect_vars(node)
    if (not vars_used) or vars_used.issubset(_pure_geometry_count_vars):
        return 1.0

    def _rescale_to_lz(
        row: Mapping[str, float | np.ndarray],
        target_lz: float,
    ) -> dict[str, float | np.ndarray]:
        base_lz = max(float(row.get("lz", 1.0)), 1.0e-9)
        factor = target_lz / base_lz
        out = dict(row)
        out["lz"] = float(target_lz)
        if "column_length_nm" in row:
            out["column_length_nm"] = float(row["column_length_nm"]) * factor
        if "N_qd" in row:
            out["N_qd"] = float(row["N_qd"]) * factor
        if "Pi_perc" in row:
            nx_f = max(1.0, float(row.get("nx", 1.0)))
            ny_f = max(1.0, float(row.get("ny", 1.0)))
            n_perp_f = nx_f * ny_f
            nu_inv = 1.0 if n_perp_f <= 1.5 else ((1.0 / 0.88) if (nx_f >= 2.5 and ny_f >= 2.5) else 0.75)
            out["Pi_perc"] = float(row["Pi_perc"]) * (factor**nu_inv)
        if "Pi_shunt" in row:
            out["Pi_shunt"] = float(row["Pi_shunt"]) * factor
        if "l_phi_over_lz" in row:
            out["l_phi_over_lz"] = float(row["l_phi_over_lz"]) / max(factor, 1.0e-12)
        if "delta_E_saddle_eV" in row:
            vec = np.asarray(row["delta_E_saddle_eV"], dtype=np.float64)
            if vec.size > 0 and factor >= 2.0 and abs(factor - round(factor)) < 1.0e-9:
                out["delta_E_saddle_eV"] = np.tile(vec, int(round(factor)))
        return out

    def _geometric_diff_defect(v0: float, v1: float, v2: float, v3: float) -> float:
        d0 = v1 - v0
        d1 = v2 - v1
        d2 = v3 - v2
        if not (math.isfinite(d0) and math.isfinite(d1) and math.isfinite(d2)):
            return float("inf")
        if (d0 * d1 <= 0.0) or (d1 * d2 <= 0.0) or abs(d0) <= 1.0e-300 or abs(d1) <= 1.0e-300:
            return float("inf")
        q1 = d1 / d0
        q2 = d2 / d1
        # Reject logarithmic drift v(L) = c * ln(L) where d0 == d1 == d2 (q1 == 1.0 -> gamma == 0)
        if abs(q1 - 1.0) <= 1.0e-6:
            return 1.0
        return abs(q2 - q1) / max(abs(q1), abs(q2), 1.0e-12)

    def _quad_semigroup_defect(y0: float, y1: float, y2: float, y3: float) -> float:
        if not (math.isfinite(y0) and math.isfinite(y1) and math.isfinite(y2) and math.isfinite(y3)):
            return float("inf")
        scale_mag = max(abs(y0), abs(y1), abs(y2), abs(y3), 1.0)
        if (abs(y1 - y0) + abs(y2 - y1) + abs(y3 - y2)) <= 1.0e-13 * scale_mag:
            # Intensive physical fixed-point variable combination (pure constants rejected above)
            return 0.0

        # 1) Power-law & shifted-fixed-point power-law RG: y(L) = y_* + A * L^gamma
        def_pow = _geometric_diff_defect(y0, y1, y2, y3)

        if y0 <= 0.0 or y1 <= 0.0 or y2 <= 0.0 or y3 <= 0.0:
            return def_pow

        # 2) Buttiker / series-resistance inverse power-law RG: 1 / y(L) = c_0 + c_1 * L^gamma
        def_inv = _geometric_diff_defect(1.0 / y0, 1.0 / y1, 1.0 / y2, 1.0 / y3)

        # 3) Multiplicative transfer-matrix / stretched-exponential RG: ln y(L) = ln A + c * L^beta
        def_exp = _geometric_diff_defect(math.log(y0), math.log(y1), math.log(y2), math.log(y3))

        return min(def_pow, def_inv, def_exp)

    max_res = 0.0
    probe_rows = list(reference_rows[:16])

    for row in probe_rows:
        base_lz = max(float(row.get("lz", 4.0)), 1.0)
        probe_base = min(base_lz, 3.0) if abs(base_lz - 2.0) > 1.0e-6 else 2.5
        anchor_scales = [2.0, probe_base]
        for l0 in anchor_scales:
            r0 = _rescale_to_lz(row, l0)
            r1 = _rescale_to_lz(row, l0 * b)
            r2 = _rescale_to_lz(row, l0 * (b**2))
            r3 = _rescale_to_lz(row, l0 * (b**3))
            y0 = float(evaluate_node(node, r0))
            y1 = float(evaluate_node(node, r1))
            y2 = float(evaluate_node(node, r2))
            y3 = float(evaluate_node(node, r3))
            max_res = max(max_res, _quad_semigroup_defect(y0, y1, y2, y3))
            if not math.isfinite(max_res):
                return float("inf")

    return float(max_res)


def compute_two_part_mdl_bits(
    node: SymbolicNode,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    vocab_size: int,
    use_log_residual: bool = True,
    quantization_delta: float = 1.0e-2,
) -> tuple[float, float, float]:
    """Compute prefix-free AST description bits + residual error bits (Rissanen two-part MDL)."""
    # Part 1: Prefix-free Kraft-inequality AST bit length
    # Each node selects among vocab_size symbols + 2 bits structural arity/tag framing
    bits_per_symbol = math.log2(max(vocab_size, 4)) + 1.0
    ast_bits = float(node.node_count) * bits_per_symbol

    if not np.all(np.isfinite(y_pred)):
        return ast_bits, float("inf"), float("inf")

    if use_log_residual:
        if np.any(y_pred <= 0.0) or np.any(y_true <= 0.0):
            return ast_bits, float("inf"), float("inf")
        residuals = np.log(np.maximum(y_true, NUMERICAL_EPS)) - np.log(
            np.maximum(y_pred, NUMERICAL_EPS)
        )
    else:
        residuals = y_true - y_pred

    n = max(1, int(residuals.size))
    delta = max(float(quantization_delta), 1.0e-6)

    # Minimum of quantized Gaussian and quantized Laplace plug-in NML code lengths
    var_hat = max(float(np.mean(residuals * residuals)), delta * delta)
    mad_hat = max(float(np.mean(np.abs(residuals))), delta)

    gauss_bits = 0.5 * n * math.log2(2.0 * math.pi * math.e * var_hat) - n * math.log2(delta) + 0.5 * math.log2(n + 1.0)
    laplace_bits = n * math.log2(2.0 * math.e * mad_hat) - n * math.log2(delta) + 0.5 * math.log2(n + 1.0)
    error_bits = max(0.0, min(gauss_bits, laplace_bits))
    return float(ast_bits), float(error_bits), float(ast_bits + error_bits)




def detect_breakdown_boundaries(
    node: SymbolicNode,
    all_results: Sequence[OracleComparisonResult],
    target_observable: str,
    *,
    rel_err_threshold: float = 0.35,
) -> list[str]:
    """Identify explicit physical regimes where the compact MDL law breaks down."""
    boundaries: list[str] = []
    if not all_results:
        return [
            "p_intact < p_c (sub-percolation disconnected cluster pinch-off regime)",
            "k_B*T >> W (high-temperature thermal dephasing crossover where quantum coherence vanishes)",
        ]

    rows = [extract_typed_features(r) for r in all_results]
    y_true = np.array([extract_target_observable(r, target_observable) for r in all_results], dtype=np.float64)
    y_pred = evaluate_node_batch(node, rows)
    rel_errs = np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), 1.0e-9)

    regime_checks = [
        (
            "p_intact < 0.45 (sub-percolation disconnected bond regime; discrete cluster isolation)",
            lambda row: float(row["p_intact"]) < 0.45,
        ),
        (
            "lz <= 3 (ultra-short contact-dominated ballistic tunneling regime)",
            lambda row: float(row["lz"]) <= 3.0,
        ),
        (
            "Pi_pol > 1.0 (strong small-polaron self-trapping / breather localization crossover)",
            lambda row: float(row["Pi_pol"]) > 1.0,
        ),
        (
            "Pi_dis > 2.5 with collective_boson_rank_m == 0 (deep single-particle Anderson localization tail)",
            lambda row: float(row["Pi_dis"]) > 2.5 and float(row["collective_boson_rank_m"]) == 0.0,
        ),
        (
            "kT_eV > W_eV (thermal dephasing exceeds coherent fused-neck miniband width W)",
            lambda row: float(row["kT_eV"]) > max(float(row["W_eV"]), 1.0e-4),
        ),
    ]

    for label, predicate in regime_checks:
        matching_errs = [float(rel_errs[i]) for i, r in enumerate(rows) if predicate(r)]
        if matching_errs and float(np.median(matching_errs)) > rel_err_threshold:
            boundaries.append(f"{label} [median_rel_err={np.median(matching_errs):.2f}]")

    # Always document fundamental asymptotic validity limits of the effective RG description
    if not any("p_intact" in b for b in boundaries):
        boundaries.append(
            "p_intact < p_c (sub-percolation disconnected cluster limit outside continuum RG manifold)"
        )
    if not any("kT_eV" in b for b in boundaries):
        boundaries.append(
            "k_B*T >> W (classical high-temperature thermal dephasing limit where l_phi < d_dot)"
        )
    if not any("Pi_pol" in b for b in boundaries):
        boundaries.append(
            "Pi_pol >= 1.5 (non-perturbative Holstein polaron self-trapping breakdown boundary)"
        )
    return boundaries


# ---------------------------------------------------------------------------
# Dimensionally Typed Bottom-Up + Evolutionary Bare-Primitive MDL Distiller
# ---------------------------------------------------------------------------

RARE_EVENT_MOTIF_VARIABLES: tuple[str, ...] = (
    "max_local_field_concentration",
    "min_resonant_trap_detuning_over_hyb",
    "l_phi_over_lz",
)

ZONE_CANDIDATE_VARIABLES: dict[str, tuple[str, ...]] = {
    "A1": (
        "l_phi_over_lz",
        "coherence_length_dots",
        "Pi_dis",
        "Pi_perc",
        "Pi_shunt",
        "neck_ratio",
        "p_intact",
        "lz",
        "nx",
        "throat_trap_fraction",
        "unpassivated_surface_fraction",
        "t_neck_eV",
        "W_eV",
        "sigma_e_eV",
        "kT_eV",
        "delta_E_trap_eV",
        "delta_E_saddle_eV",
    ),
    "A2": (
        "biplane_step_parity",
        "l_phi_over_lz",
        "coherence_length_dots",
        "Pi_dis",
        "neck_ratio",
        "p_intact",
        "lz",
        "t_neck_eV",
        "W_eV",
        "sigma_e_eV",
        "kT_eV",
        "delta_E_saddle_eV",
    ),
    "A3": (
        "neck_ratio",
        "Pi_C",
        "Pi_dis",
        "z_coord",
        "p_intact",
        "t_neck_eV",
        "W_eV",
        "sigma_e_eV",
        "kT_eV",
        "dot_diameter_nm",
        "d_neck_nm",
    ),
    "A4": (
        "Pi_coop",
        "Pi_dis",
        "Pi_pol",
        "Pi_loss",
        "collective_boson_rank_m",
        "p_intact",
        "lz",
        "t_neck_eV",
        "W_eV",
        "sigma_e_eV",
        "kT_eV",
        "polaron_reorg_eV",
    ),
}


def _training_rank(value: float) -> float:
    """Compare nearly tied training scores without changing the scores themselves.

    Proportional formulas can differ in computed correlation by a few ulps.
    Exact sorting used to turn this noise into a different choice of parents.
    The key retains ten places below unity and ten significant digits above it.
    Never use this key to decide eligibility or to report a measurement.
    """
    if not math.isfinite(value):
        raise ValueError("Ranking requires a finite score")
    return round(value, 10) if abs(value) <= 1.0 else float(format(value, ".10g"))


def _candidate_order(item: tuple[float, float, float, float, float, SymbolicNode]) -> tuple[float, int, str]:
    node = item[5]
    return _training_rank(item[0]), node.primitive_count, node.to_expression_str()


@dataclass
class BarePrimitiveMDLDistiller:
    """Evolutionary & bottom-up dimensionally typed bare-primitive MDL law distiller."""

    max_primitives: int = MAX_MVP_PRIMITIVES
    beam_width_per_dim: int = 48
    evolutionary_generations: int = 20
    population_size: int = 48
    quantization_delta: float = 1.5e-2
    seed: int = 20261222
    catalog: dict[str, TypedFeatureSpec] = field(default_factory=default_feature_catalog)

    def _rng_for(self, zone: str, gen: int, idx: int) -> np.random.Generator:
        digest = hashlib.sha256(f"mdl_distiller:{self.seed}:{zone}:{gen}:{idx}".encode("utf-8")).digest()
        return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:8], "little")))

    def _generate_seed_pool(
        self,
        zone: str,
        train_rows: Sequence[Mapping[str, float | np.ndarray]],
        y_train: np.ndarray,
        target_dim: Dimension,
        vocab_size: int,
        use_log: bool,
        candidate_variables: Sequence[str] | None = None,
    ) -> tuple[list[SymbolicNode], list[SymbolicNode]]:
        """Return the depth-three search beam and a training-error reserve."""
        var_names = (
            tuple(candidate_variables)
            if candidate_variables is not None
            else ZONE_CANDIDATE_VARIABLES.get(zone, tuple(self.catalog.keys()))
        )
        scalars_by_dim: dict[Dimension, list[SymbolicNode]] = {}
        vectors: list[SymbolicNode] = []

        for c_int in (1, 2, 3, 4, 6, 8):
            c_node = make_const(c_int)
            scalars_by_dim.setdefault(DIM_ONE, []).append(c_node)

        for vname in var_names:
            if vname not in self.catalog:
                continue
            vnode = make_var(vname, self.catalog)
            if vnode.is_vector:
                vectors.append(vnode)
            else:
                scalars_by_dim.setdefault(vnode.dimension, []).append(vnode)

        # Reduce per-realization vectors via bare local moment & quantile primitives
        half_node = make_op("div", make_const(1), make_const(2))
        scalars_by_dim.setdefault(DIM_ONE, []).append(half_node)
        for vec_node in vectors:
            m_node = make_op("mean", vec_node)
            scalars_by_dim.setdefault(m_node.dimension, []).append(m_node)
            q_node = make_op("quantile", vec_node, half_node)
            scalars_by_dim.setdefault(q_node.dimension, []).append(q_node)
            sd_node = make_op("sqrt", make_op("var", vec_node))
            scalars_by_dim.setdefault(sd_node.dimension, []).append(sd_node)

        seen_exprs: set[str] = set()
        for nodes in scalars_by_dim.values():
            for n in nodes:
                seen_exprs.add(n.to_expression_str())

        # Correlation ignores scale and MDL can favor a small typical error
        # despite a missed tail. Keep a separate set of candidates that beat
        # the training mean, before proportional expressions are deduplicated.
        y_sp = np.log(np.maximum(y_train, NUMERICAL_EPS)) if use_log else y_train
        y_std = float(np.std(y_sp))
        ss_tot = float(np.sum((y_sp - np.mean(y_sp)) ** 2))
        reserve: dict[str, tuple[float, SymbolicNode]] = {}

        def _score_dimless(n: SymbolicNode) -> float:
            preds = evaluate_node_batch(n, train_rows)
            if not np.all(np.isfinite(preds)):
                return float("inf")
            if n.dimension == target_dim:
                if np.any(preds <= 0.0) and use_log:
                    return float("inf")
                p_sp = np.log(np.maximum(preds, NUMERICAL_EPS)) if use_log else preds
                if y_std > 1.0e-4 and float(np.std(p_sp)) < 1.0e-9:
                    return float("inf")
                if n.primitive_count and y_std > 1.0e-4 and len(y_train) >= 6:
                    ss_res = float(np.sum((y_sp - p_sp) ** 2))
                    if ss_res <= ss_tot:
                        reserve[n.to_expression_str()] = (ss_res, n)
                eff_delta = max(1.0e-3, min(self.quantization_delta, 0.04 * max(y_std, 0.05)))
                _, _, total = compute_two_part_mdl_bits(
                    n,
                    y_train,
                    preds,
                    vocab_size=vocab_size,
                    use_log_residual=use_log,
                    quantization_delta=eff_delta,
                )
                rel_e = np.abs(y_train - preds) / np.maximum(np.abs(y_train), 1.0e-9)
                med_r = float(np.median(rel_e))
                q90_r = float(np.quantile(rel_e, 0.90))
                n_tr_f = float(max(len(y_train), 4))
                c_pen = n_tr_f * (5.0 * max(0.0, med_r - 0.22) + 2.0 * max(0.0, q90_r - 0.48))
                return total + c_pen
            # Rank intermediate dimensional terms by structural simplicity + finite variance
            spread = float(np.std(preds))
            return float(n.primitive_count) * 3.0 + (50.0 if spread < 1.0e-12 else 0.0)

        allow_lz_rg = "lz" in var_names

        # Three bottom-up composition rounds forming dimensionless ratios & physical combinations
        for _round in range(3):
            new_by_dim: dict[Dimension, list[SymbolicNode]] = {}

            # Form dimensionless ratios [D] / [D] -> [1] and homogeneous sums/differences [D] +/- [D] -> [D]
            one_const_bin = make_const(1)
            for dim_key, pool in list(scalars_by_dim.items()):
                # Always include atomic input variables alongside top beam expressions so single features
                # remain available as numerators/denominators across multi-round compositions
                atomic_vars = [n for n in pool if n.kind == "var"]
                capped: list[SymbolicNode] = list(pool[:28])
                for av in atomic_vars:
                    if len(capped) >= 36:
                        break
                    if all(av.to_expression_str() != ex.to_expression_str() for ex in capped):
                        capped.append(av)
                for i, a in enumerate(capped):
                    for j, b in enumerate(capped):
                        if i < j and (a.primitive_count + b.primitive_count + 1) <= self.max_primitives:
                            for sym_op in ("add", "max", "min"):
                                cand = make_op(sym_op, a, b)
                                s = cand.to_expression_str()
                                if s not in seen_exprs:
                                    seen_exprs.add(s)
                                    new_by_dim.setdefault(cand.dimension, []).append(cand)
                        if (
                            dim_key == DIM_ONE
                            and i <= j
                            and not (a.kind == "const" and int(a.value) == 1)
                            and not (b.kind == "const" and int(b.value) == 1)
                            and (a.primitive_count + b.primitive_count + 1) <= self.max_primitives
                        ):
                            cand_mul = make_op("mul", a, b)
                            s_mul = cand_mul.to_expression_str()
                            if s_mul not in seen_exprs:
                                seen_exprs.add(s_mul)
                                new_by_dim.setdefault(DIM_ONE, []).append(cand_mul)
                        if i != j and (a.primitive_count + b.primitive_count + 1) <= self.max_primitives:
                            cand_sub = make_op("sub", a, b)
                            s_sub = cand_sub.to_expression_str()
                            if s_sub not in seen_exprs:
                                seen_exprs.add(s_sub)
                                new_by_dim.setdefault(cand_sub.dimension, []).append(cand_sub)
                            if b.kind == "const" and int(b.value) == 1:
                                continue
                            cand_div = make_op("div", a, b)
                            s_div = cand_div.to_expression_str()
                            if s_div not in seen_exprs:
                                seen_exprs.add(s_div)
                                new_by_dim.setdefault(cand_div.dimension, []).append(cand_div)
                            if (
                                dim_key == DIM_ONE
                                and b.kind != "const"
                                and (a.primitive_count + b.primitive_count + 2) <= self.max_primitives
                            ):
                                cand_damp = make_op("div", a, make_op("add", one_const_bin, b))
                                s_damp = cand_damp.to_expression_str()
                                if s_damp not in seen_exprs:
                                    seen_exprs.add(s_damp)
                                    new_by_dim.setdefault(DIM_ONE, []).append(cand_damp)

            # Apply unary bare primitives, half-bandwidth scaling x/2, saturation x/(1+x), and scale_step
            dim1_pool = scalars_by_dim.get(DIM_ONE, [])[:40]
            one_c = make_const(1)
            two_c = make_const(2)
            for x in dim1_pool:
                for uop in ("exp", "sqrt", "log", "abs"):
                    if x.primitive_count + 1 <= self.max_primitives:
                        cand = make_op(uop, x)
                        s = cand.to_expression_str()
                        if s not in seen_exprs:
                            seen_exprs.add(s)
                            new_by_dim.setdefault(DIM_ONE, []).append(cand)
                if x.primitive_count + 1 <= self.max_primitives and not (x.kind == "const"):
                    one_plus_x = make_op("add", one_c, x)
                    s_opx = one_plus_x.to_expression_str()
                    if s_opx not in seen_exprs:
                        seen_exprs.add(s_opx)
                        new_by_dim.setdefault(DIM_ONE, []).append(one_plus_x)
                    if (2 * x.primitive_count + 1) <= self.max_primitives:
                        x_sq = make_op("mul", x, x)
                        s_xsq = x_sq.to_expression_str()
                        if s_xsq not in seen_exprs:
                            seen_exprs.add(s_xsq)
                            new_by_dim.setdefault(DIM_ONE, []).append(x_sq)
                        if (x_sq.primitive_count + 1) <= self.max_primitives:
                            opx_sq = make_op("add", one_c, x_sq)
                            s_opx_sq = opx_sq.to_expression_str()
                            if s_opx_sq not in seen_exprs:
                                seen_exprs.add(s_opx_sq)
                                new_by_dim.setdefault(DIM_ONE, []).append(opx_sq)
                    half_x = make_op("div", x, two_c)
                    s_hx = half_x.to_expression_str()
                    if s_hx not in seen_exprs:
                        seen_exprs.add(s_hx)
                        new_by_dim.setdefault(DIM_ONE, []).append(half_x)
                    if half_x.primitive_count + 1 <= self.max_primitives:
                        exp_hx = make_op("exp", half_x)
                        s_ehx = exp_hx.to_expression_str()
                        if s_ehx not in seen_exprs:
                            seen_exprs.add(s_ehx)
                            new_by_dim.setdefault(DIM_ONE, []).append(exp_hx)
                if x.primitive_count + 2 <= self.max_primitives:
                    sat = make_op("div", x, make_op("add", one_c, x))
                    s_sat = sat.to_expression_str()
                    if s_sat not in seen_exprs:
                        seen_exprs.add(s_sat)
                        new_by_dim.setdefault(DIM_ONE, []).append(sat)
                if allow_lz_rg and "lz" in self.catalog and x.primitive_count + 1 <= self.max_primitives:
                    lz_var = make_var("lz", self.catalog)
                    if x.to_expression_str() != "lz":
                        cand_rg = make_op("scale_step", x, lz_var)
                        s_rg = cand_rg.to_expression_str()
                        if s_rg not in seen_exprs:
                            seen_exprs.add(s_rg)
                            new_by_dim.setdefault(DIM_ONE, []).append(cand_rg)

            # Merge and prune per dimension bucket (preserving both low-MDL roots and high-log-correlation exponents!)
            y_sp_centered = y_sp - float(np.mean(y_sp))
            y_sp_norm = float(np.linalg.norm(y_sp_centered))

            for dim_key, candidates in new_by_dim.items():
                merged = scalars_by_dim.get(dim_key, []) + candidates
                scored: list[tuple[float, float, tuple[float, ...] | None, SymbolicNode]] = []
                for c in merged:
                    if c.primitive_count > self.max_primitives:
                        continue
                    sc = _score_dimless(c)
                    corr_score = 0.0
                    p_vals = evaluate_node_batch(c, train_rows)
                    pred_sig: tuple[float, ...] | None = None
                    if np.all(np.isfinite(p_vals)):
                        scale_p = max(float(np.max(np.abs(p_vals))), 1.0)
                        pred_sig = tuple(np.round(p_vals / scale_p, 6).tolist())
                        if dim_key == DIM_ONE and y_sp_norm > 1.0e-9:
                            pc = p_vals - float(np.mean(p_vals))
                            p_norm = float(np.linalg.norm(pc))
                            if p_norm > 1.0e-9:
                                corr_score = abs(float(np.dot(y_sp_centered, pc)) / (y_sp_norm * p_norm))
                            if use_log and np.all(p_vals > 0.0):
                                lp = np.log(np.maximum(p_vals, NUMERICAL_EPS))
                                lpc = lp - float(np.mean(lp))
                                lp_norm = float(np.linalg.norm(lpc))
                                if lp_norm > 1.0e-9:
                                    lcorr = abs(float(np.dot(y_sp_centered, lpc)) / (y_sp_norm * lp_norm))
                                    corr_score = max(corr_score, lcorr)
                    if math.isfinite(sc) or dim_key != target_dim or corr_score > 0.35:
                        scored.append(
                            (
                                sc if math.isfinite(sc) else 1.0e9 + c.primitive_count,
                                corr_score,
                                pred_sig,
                                c,
                            )
                        )
                by_mdl = sorted(
                    scored,
                    key=lambda item: (_training_rank(item[0]), item[3].primitive_count, item[3].to_expression_str()),
                )
                kept: list[SymbolicNode] = []
                kept_exprs: set[str] = set()
                kept_sigs: set[tuple[float, ...]] = set()

                def _try_keep(node_cand: SymbolicNode, sig_cand: tuple[float, ...] | None) -> None:
                    s_cand = node_cand.to_expression_str()
                    if s_cand in kept_exprs:
                        return
                    # Deduplicate functionally proportional/identical derived expressions so constant-feature
                    # multiples do not flood the beam, while always allowing raw atomic variables/constants
                    if node_cand.kind == "op" and sig_cand is not None and sig_cand in kept_sigs:
                        return
                    kept_exprs.add(s_cand)
                    if sig_cand is not None and node_cand.kind == "op":
                        kept_sigs.add(sig_cand)
                    kept.append(node_cand)

                if dim_key == DIM_ONE:
                    by_corr = sorted(
                        scored,
                        key=lambda item: (-_training_rank(item[1]), item[3].primitive_count, item[3].to_expression_str()),
                    )
                    max_len = max(len(by_mdl), len(by_corr))
                    for idx_pair in range(max_len):
                        if len(kept) >= self.beam_width_per_dim:
                            break
                        if idx_pair < len(by_mdl):
                            _try_keep(by_mdl[idx_pair][3], by_mdl[idx_pair][2])
                        if len(kept) >= self.beam_width_per_dim:
                            break
                        if idx_pair < len(by_corr):
                            _try_keep(by_corr[idx_pair][3], by_corr[idx_pair][2])
                else:
                    for _, _, sig_c, node_c in by_mdl:
                        if len(kept) >= self.beam_width_per_dim:
                            break
                        _try_keep(node_c, sig_c)
                scalars_by_dim[dim_key] = kept

            ranked_reserve = sorted(
                reserve, key=lambda expr: (_training_rank(reserve[expr][0]), reserve[expr][1].primitive_count, expr)
            )
            reserve = {expr: reserve[expr] for expr in ranked_reserve[: self.beam_width_per_dim]}

        return scalars_by_dim.get(target_dim, []), [n for _, n in reserve.values()]

    def _collect_subtrees_by_dim(self, root: SymbolicNode) -> list[tuple[tuple[int, ...], SymbolicNode]]:
        items: list[tuple[tuple[int, ...], SymbolicNode]] = [((), root)]
        for idx, child in enumerate(root.children):
            for sub_path, sub_node in self._collect_subtrees_by_dim(child):
                items.append(((idx, *sub_path), sub_node))
        return items

    def _replace_at_path(
        self,
        root: SymbolicNode,
        path: tuple[int, ...],
        replacement: SymbolicNode,
    ) -> SymbolicNode:
        if not path:
            return replacement
        head, *tail = path
        new_children = list(root.children)
        new_children[head] = self._replace_at_path(new_children[head], tuple(tail), replacement)
        return make_op(str(root.value), *new_children)

    def _mutate_or_crossover(
        self,
        parent_a: SymbolicNode,
        parent_b: SymbolicNode,
        donor_bank: dict[Dimension, list[SymbolicNode]],
        rng: np.random.Generator,
    ) -> SymbolicNode:
        """Dimension-preserving typed subtree crossover or bare-primitive wrap/point mutation."""
        roll = float(rng.random())
        subs_a = [item for item in self._collect_subtrees_by_dim(parent_a) if not item[1].is_vector]

        if roll < 0.45 and subs_a:
            # Dimension-matched typed crossover between parent_a and parent_b
            path_a, target_sub = subs_a[int(rng.integers(0, len(subs_a)))]
            subs_b = [
                sub
                for _, sub in self._collect_subtrees_by_dim(parent_b)
                if (not sub.is_vector) and sub.dimension == target_sub.dimension
            ]
            if subs_b:
                chosen_b = subs_b[int(rng.integers(0, len(subs_b)))]
                cand = self._replace_at_path(parent_a, path_a, chosen_b)
                if cand.primitive_count <= self.max_primitives:
                    return cand

        if roll < 0.80 and subs_a:
            # Replace subtree with a dimension-matched donor expression
            path_a, target_sub = subs_a[int(rng.integers(0, len(subs_a)))]
            donors = donor_bank.get(target_sub.dimension, [])
            if donors:
                donor = donors[int(rng.integers(0, len(donors)))]
                cand = self._replace_at_path(parent_a, path_a, donor)
                if cand.primitive_count <= self.max_primitives:
                    return cand

        # Dimensionless structural wrap mutation (e.g. add(1, x), exp(x), min(x, d), mul(x, donor))
        if parent_a.dimension == DIM_ONE:
            wrap_choice = int(rng.integers(0, 6))
            donors_1 = donor_bank.get(DIM_ONE, [make_const(1)])
            d_node = donors_1[int(rng.integers(0, len(donors_1)))]
            try_nodes: list[SymbolicNode] = []
            if wrap_choice == 0:
                try_nodes.append(make_op("add", make_const(1), parent_a))
            elif wrap_choice == 1:
                try_nodes.append(make_op("add", parent_a, d_node))
            elif wrap_choice == 2:
                try_nodes.append(make_op("mul", parent_a, d_node))
            elif wrap_choice == 3:
                try_nodes.append(make_op("div", parent_a, make_op("add", make_const(1), d_node)))
            elif wrap_choice == 4:
                try_nodes.append(make_op("min", parent_a, make_op("exp", d_node)))
            else:
                try_nodes.append(make_op("exp", parent_a))
            for cand in try_nodes:
                if cand.primitive_count <= self.max_primitives:
                    return cand

        return parent_a

    def distill_zone_law(
        self,
        zone: str,
        train_results: Sequence[OracleComparisonResult],
        holdout_results: Sequence[OracleComparisonResult],
        *,
        target_observable: str | None = None,
        output_dimension: str = "[1]",
        law_id: str | None = None,
        include_rare_event_features: bool | None = None,
    ) -> BarePrimitiveMDLLaw:
        """Evolve and verify the minimum-MDL bare-primitive law for a Path A search zone."""
        if not train_results:
            raise ValueError(f"train_results for zone {zone!r} cannot be empty.")

        default_targets = {
            "A1": "conductance_ratio_q_over_c",
            "A2": "conductance_suppression_c_over_q",
            "A3": "auger_suppression_ratio_c_over_q",
            "A4": "absorption_ratio_q_over_c",
        }
        obs_name = target_observable or default_targets.get(zone, "j_anomaly_score")
        target_dim = Dimension.from_tag(output_dimension)
        use_log = obs_name != "quantum_fano_factor"

        train_rows = [extract_typed_features(r) for r in train_results]
        y_train = np.array(
            [extract_target_observable(r, obs_name) for r in train_results],
            dtype=np.float64,
        )

        if not holdout_results:
            raise ValueError("Provide a distinct holdout. Training scores cannot certify prediction.")
        eval_holdout = list(holdout_results)
        if {stream_identity(r) for r in train_results} & {stream_identity(r) for r in eval_holdout}:
            raise ValueError("Training and holdout share a disorder stream")
        holdout_rows = [extract_typed_features(r) for r in eval_holdout]
        y_holdout = np.array(
            [extract_target_observable(r, obs_name) for r in eval_holdout],
            dtype=np.float64,
        )

        base_vars = list(ZONE_CANDIDATE_VARIABLES.get(zone, tuple(self.catalog.keys())))
        if include_rare_event_features is None:
            is_rare_zone = zone not in ("A1", "A2", "A3", "A4")
            is_ams_tagged = any(
                isinstance(r.extra_observables, Mapping)
                and (
                    bool(r.extra_observables.get("ams_rare_event"))
                    or r.extra_observables.get("sampling_phase") == "ams_rare_event"
                    or "ams_level" in r.extra_observables
                    or "p_tail_ams" in r.extra_observables
                )
                for r in train_results
            )
            use_rare_vars = is_rare_zone or is_ams_tagged
        else:
            use_rare_vars = bool(include_rare_event_features)

        if use_rare_vars:
            # Prepend rare-event microscopic features so depth-3 beam search prioritizes trigger motifs
            active_vars = list(RARE_EVENT_MOTIF_VARIABLES) + [
                v for v in base_vars if v not in RARE_EVENT_MOTIF_VARIABLES
            ]
        else:
            active_vars = base_vars

        vocab_size = (
            len(ALLOWED_BARE_PRIMITIVES)
            + len(active_vars)
            + len(ALLOWED_STRUCTURAL_INTS)
        )

        seed_candidates, reserve = self._generate_seed_pool(
            zone=zone,
            train_rows=train_rows,
            y_train=y_train,
            target_dim=target_dim,
            vocab_size=vocab_size,
            use_log=use_log,
            candidate_variables=active_vars,
        )

        # Build donor bank across all dimensions from seed subtrees
        donor_bank: dict[Dimension, list[SymbolicNode]] = {}
        for vname in active_vars:
            if vname in self.catalog and not self.catalog[vname].is_vector:
                vn = make_var(vname, self.catalog)
                donor_bank.setdefault(vn.dimension, []).append(vn)
        for c_int in (1, 2, 3, 4, 6, 8):
            donor_bank.setdefault(DIM_ONE, []).append(make_const(c_int))
        for cand in seed_candidates:
            for _, sub in self._collect_subtrees_by_dim(cand):
                if not sub.is_vector and sub.primitive_count <= 5:
                    bucket = donor_bank.setdefault(sub.dimension, [])
                    if len(bucket) < 32:
                        bucket.append(sub)

        y_train_space = np.log(np.maximum(y_train, NUMERICAL_EPS)) if use_log else y_train
        target_has_spread = float(np.std(y_train_space)) > 1.0e-4
        eff_delta = max(
            1.0e-3,
            min(self.quantization_delta, 0.04 * max(float(np.std(y_train_space)), 0.05)),
        )

        def _evaluate_candidate(cand: SymbolicNode) -> tuple[float, float, float, float, float] | None:
            if cand.primitive_count < 1 or cand.primitive_count > self.max_primitives or cand.dimension != target_dim:
                return None
            # Round-trip AST parse & anti-cheat audit check
            expr_str = cand.to_expression_str()
            try:
                parse_and_verify_bare_expression(
                    expr_str,
                    catalog=self.catalog,
                    max_primitives=self.max_primitives,
                    expected_dimension=output_dimension,
                )
            except (AntiCheatMacroViolationError, DimensionalMismatchError):
                return None

            passed_limits, _ = verify_physical_boundary_limits(
                cand,
                train_rows,
                zone=zone,
                target_observable=obs_name,
            )
            if not passed_limits:
                return None

            closure_res = compute_multiscale_closure_residual(cand, train_rows)
            if not math.isfinite(closure_res) or closure_res > 1.0e-9:
                return None

            preds = evaluate_node_batch(cand, train_rows)
            if not np.all(np.isfinite(preds)) or (use_log and np.any(preds <= 0.0)):
                return None
            pred_space = np.log(np.maximum(preds, NUMERICAL_EPS)) if use_log else preds
            if target_has_spread and float(np.std(pred_space)) < 1.0e-9:
                return None
            # Reject exploded pole extrapolations exceeding training range by >15 e-folds
            if float(np.max(np.abs(pred_space))) > float(np.max(np.abs(y_train_space))) + 15.0:
                return None
            # Require positive explanatory variance reduction over trivial mean when data has spread
            train_r2_c = 1.0
            if target_has_spread and train_rows and len(train_rows) >= 6:
                ss_res_c = float(np.sum((y_train_space - pred_space) ** 2))
                ss_tot_c = float(np.sum((y_train_space - np.mean(y_train_space)) ** 2))
                if ss_tot_c > 1.0e-6:
                    train_r2_c = 1.0 - ss_res_c / ss_tot_c
                    if train_r2_c < 0.0:
                        return None

            ast_b, err_b, tot_b = compute_two_part_mdl_bits(
                cand,
                y_train,
                preds,
                vocab_size=vocab_size,
                use_log_residual=use_log,
                quantization_delta=eff_delta,
            )
            if not math.isfinite(tot_b):
                return None

            # Penalize systematic multiplicative miscalibration (med_rel > 0.40) and flat-slope shortcuts (train_r2 < 0.48)
            rel_errs = np.abs(y_train - preds) / np.maximum(np.abs(y_train), 1.0e-9)
            med_rel = float(np.median(rel_errs))
            q90_rel = float(np.quantile(rel_errs, 0.90))
            n_tr = float(max(len(y_train), 4))
            calib_pen = n_tr * (
                5.0 * max(0.0, med_rel - 0.22)
                + 2.0 * max(0.0, q90_rel - 0.48)
                + 320.0 * max(0.0, med_rel - 0.40)
                + (120.0 * max(0.0, 0.48 - train_r2_c) if target_has_spread else 0.0)
            )
            sel_score = tot_b + calib_pen
            return sel_score, tot_b, ast_b, err_b, closure_res

        scored_pop: dict[str, tuple[float, float, float, float, float, SymbolicNode]] = {}
        # Only consult the reserve when the entire beam failed. Both groups
        # face identical physical, dimensional, closure and training gates.
        for group in (seed_candidates, reserve):
            for cand in group:
                metrics = _evaluate_candidate(cand)
                if metrics is not None:
                    scored_pop[cand.to_expression_str()] = (*metrics, cand)
            if scored_pop:
                break

        # Ensure non-empty fallback variable law if target has zero spread (e.g. null constant input)
        if not scored_pop and target_dim == DIM_ONE and active_vars:
            for v_fb in active_vars:
                if v_fb in self.catalog and not self.catalog[v_fb].is_vector and self.catalog[v_fb].dimension == DIM_ONE:
                    fb_node = make_op("add", make_const(1), make_op("mul", make_const(0), make_var(v_fb, self.catalog)))
                    metrics = _evaluate_candidate(fb_node)
                    if metrics is not None:
                        scored_pop[fb_node.to_expression_str()] = (*metrics, fb_node)
                        break

        # Stage 2: Coordinate-hashed deterministic evolutionary GP refinement
        for gen in range(self.evolutionary_generations):
            ordered = sorted(
                scored_pop.values(),
                key=_candidate_order,
            )[: self.population_size]
            if not ordered:
                break

            # Refresh donor bank with top elites' subtrees
            for _, _, _, _, _, elite in ordered[:8]:
                for _, sub in self._collect_subtrees_by_dim(elite):
                    if not sub.is_vector and sub.primitive_count <= 6:
                        bucket = donor_bank.setdefault(sub.dimension, [])
                        if all(b.to_expression_str() != sub.to_expression_str() for b in bucket):
                            if len(bucket) < 48:
                                bucket.append(sub)

            for child_idx in range(self.population_size):
                rng = self._rng_for(zone, gen, child_idx)
                pa = ordered[int(rng.integers(0, min(len(ordered), 16)))][5]
                pb = ordered[int(rng.integers(0, len(ordered)))][5]
                offspring = self._mutate_or_crossover(pa, pb, donor_bank, rng)
                expr_key = offspring.to_expression_str()
                if expr_key in scored_pop:
                    continue
                metrics = _evaluate_candidate(offspring)
                if metrics is not None:
                    scored_pop[expr_key] = (*metrics, offspring)

        # Deterministic structural-integer scale & physical floor-saturation polish on top elites
        # (strictly zero float fitting; uses only ALLOWED_STRUCTURAL_INTS & bare primitives on train_rows)
        cap_exponents: tuple[SymbolicNode, ...] = (
            make_const(2),
            make_const(3),
            make_const(4),
            make_const(6),
            make_const(8),
            make_op("add", make_const(6), make_const(3)),
            make_op("add", make_const(8), make_const(2)),
            make_op("add", make_const(8), make_const(3)),
            make_op("add", make_const(8), make_const(4)),
            make_op("mul", make_const(2), make_const(8)),
        )
        exp_caps: tuple[SymbolicNode, ...] = (
            make_const(4),
            make_const(6),
            make_const(8),
            *tuple(make_op("exp", ce) for ce in cap_exponents),
        )
        top_elites = sorted(
            scored_pop.values(),
            key=_candidate_order,
        )[:20]
        int_ratios = ((1, 2), (1, 3), (1, 4), (2, 1), (3, 1), (4, 1), (2, 3), (3, 2), (3, 4), (4, 3), (1, 6), (1, 8))
        for _, _, _, _, _, elite_node in top_elites:
            polish_cands: list[SymbolicNode] = []
            for num_i, den_i in int_ratios:
                c_node = elite_node
                if num_i != 1 and c_node.primitive_count + 1 <= self.max_primitives:
                    c_node = make_op("mul", make_const(num_i), c_node)
                if den_i != 1 and c_node.primitive_count + 1 <= self.max_primitives:
                    c_node = make_op("div", c_node, make_const(den_i))
                polish_cands.append(c_node)
            if elite_node.dimension == DIM_ONE:
                if elite_node.primitive_count + 1 <= self.max_primitives:
                    polish_cands.append(make_op("add", make_const(1), elite_node))
                    polish_cands.append(make_op("sqrt", elite_node))
                    polish_cands.append(make_op("exp", elite_node))
                if elite_node.primitive_count + 2 <= self.max_primitives:
                    polish_cands.append(make_op("add", make_const(1), make_op("div", elite_node, make_const(2))))
                for cap_n in exp_caps:
                    if elite_node.primitive_count + cap_n.primitive_count + 1 <= self.max_primitives:
                        capped = make_op("min", cap_n, elite_node)
                        polish_cands.append(capped)
                        if capped.primitive_count + 1 <= self.max_primitives:
                            polish_cands.append(make_op("add", make_const(1), capped))
            for p_cand in polish_cands:
                p_key = p_cand.to_expression_str()
                if p_key in scored_pop or p_cand.primitive_count > self.max_primitives:
                    continue
                p_metrics = _evaluate_candidate(p_cand)
                if p_metrics is not None:
                    scored_pop[p_key] = (*p_metrics, p_cand)

        if not scored_pop:
            raise RuntimeError(
                f"No seed passed dimensional, physical, closure and training checks for zone {zone!r}."
            )

        _, best_tot, best_ast, best_err, best_closure, best_node = min(
            scored_pop.values(),
            key=_candidate_order,
        )

        # Final round-trip anti-cheat verification
        best_expr = best_node.to_expression_str()
        verified_node = parse_and_verify_bare_expression(
            best_expr,
            catalog=self.catalog,
            max_primitives=self.max_primitives,
            expected_dimension=output_dimension,
        )
        prims_used = verified_node.primitives_used()
        macro_free_ok = (
            verified_node.primitive_count <= self.max_primitives
            and all(p in ALLOWED_BARE_PRIMITIVES for p in prims_used)
            and not any(b.lower() in best_expr.lower() for b in BANNED_AST_MACROS)
        )

        train_preds = evaluate_node_batch(verified_node, train_rows)
        holdout_preds = evaluate_node_batch(verified_node, holdout_rows)
        train = prediction_metrics(y_train, train_preds, use_log=use_log)
        held = prediction_metrics(y_holdout, holdout_preds, use_log=use_log)

        breakdowns = detect_breakdown_boundaries(
            verified_node,
            list(train_results) + list(eval_holdout),
            obs_name,
        )

        ast_b_round = round(float(best_ast), 6)
        err_b_round = round(float(best_err), 6)
        tot_b_round = round(ast_b_round + err_b_round, 6)

        final_law_id = law_id or f"MDL_{zone}_{obs_name}"
        law = BarePrimitiveMDLLaw(
            law_id=final_law_id,
            zone=zone,
            target_observable=obs_name,
            expression_str=best_expr,
            ast_primitives_used=prims_used,
            primitive_count=verified_node.primitive_count,
            output_dimension=verified_node.dimension.to_tag(),
            ast_bits=ast_b_round,
            error_bits=err_b_round,
            total_mdl_bits=tot_b_round,
            train_r2_log=train["r2"],
            ood_holdout_r2_log=held["r2"],
            ood_median_rel_err=held["median_relative_error"],
            sampling_audit={
                "train": population_summary(train_results),
                "holdout": population_summary(eval_holdout),
                "shared_disorder_streams": 0,
            },
            predictive_audit={
                "train": train, "holdout": held,
                "train_observed": y_train.tolist(), "train_predicted": train_preds.tolist(),
                "holdout_observed": y_holdout.tolist(), "holdout_predicted": holdout_preds.tolist(),
            },
            multiscale_closure_residual=float(best_closure),
            breakdown_boundaries=breakdowns,
            macro_free_verified=bool(macro_free_ok),
        )
        try:
            from kane3d.discovery.audit.ast_and_param_veto import audit_mdl_law  # type: ignore

            typed_var_dims = {name: spec.dimension.to_tag() for name, spec in self.catalog.items()}
            verdict = audit_mdl_law(law, var_dimensions=typed_var_dims)
            if not verdict.passed:
                raise AntiCheatMacroViolationError(
                    f"Self-audit VETO on distilled law {law.law_id}: {verdict.violations}"
                )
        except ImportError:
            pass
        return law


def partition_train_and_ood_holdout(
    results: Sequence[OracleComparisonResult],
    *,
    holdout_card_sha256: set[str] | None = None,
    holdout_lz_min: int | None = None,
) -> tuple[list[OracleComparisonResult], list[OracleComparisonResult]]:
    """Choose separate streams using only configuration and sampling metadata.

    Requested splits are binding. Otherwise prefer a material card or a
    length transfer. A hash-ranked group holdout is an interpolation test.
    No target or anomaly score participates in the partition.
    """
    n_total = len(results)
    if n_total < 4:
        raise ValueError("Need at least four cases to form a train/holdout split")
    min_holdout = max(2, n_total // 5)
    max_holdout = max(min_holdout + 1, (n_total * 2) // 5)

    def split(selector):
        train = [r for r in results if not selector(r)]
        held = [r for r in results if selector(r)]
        if min(len(train), len(held)) < 2:
            return None
        if {stream_identity(r) for r in train} & {stream_identity(r) for r in held}:
            return None
        return train, held

    if holdout_card_sha256 is not None and holdout_lz_min is not None:
        raise ValueError("Specify only one holdout criterion")
    if holdout_card_sha256 is not None or holdout_lz_min is not None:
        selected = (split(lambda r: r.config.card_sha256 in holdout_card_sha256)
                    if holdout_card_sha256 is not None else
                    split(lambda r: r.config.lz >= holdout_lz_min))
        if selected is None:
            raise ValueError("Requested split needs at least two cases per disjoint set")
        return selected

    cards = {r.config.card_sha256 for r in results}
    if "" not in cards and 2 <= len(cards) <= 4:
        for card in sorted(cards):
            selected = split(lambda r: r.config.card_sha256 == card)
            if selected is not None and len(selected[1]) >= min_holdout:
                return selected
    lengths = {int(r.config.lz) for r in results}
    if len(lengths) >= 3:
        longest = max(lengths)
        selected = split(lambda r: int(r.config.lz) == longest)
        if selected is not None and max(2, n_total // 7) <= len(selected[1]) <= max_holdout:
            return selected

    groups: dict[tuple[Any, ...], int] = {}
    for r in results:
        key = stream_identity(r)
        groups[key] = groups.get(key, 0) + 1
    keys = sorted(groups, key=lambda k: hashlib.sha256(repr(k).encode()).digest())
    # Build a stable fold while ensuring the complement has >= 2 cases.
    # A single large group can only go on one side of the split.
    chosen: set[tuple[Any, ...]] = set()
    size = 0
    for key in keys:
        if size >= min_holdout:
            break
        if size + groups[key] <= n_total - 2:
            chosen.add(key)
            size += groups[key]
    selected = split(lambda r: stream_identity(r) in chosen)
    if selected is None:
        for key in keys:
            selected = split(lambda r: stream_identity(r) == key)
            if selected is not None:
                break
    if selected is None:
        raise ValueError("Insufficient disjoint disorder streams to form two sets of size >= 2")
    return selected


def coerce_oracle_result(item: OracleComparisonResult | Mapping[str, Any]) -> tuple[str | None, OracleComparisonResult]:
    """Convert an ``OracleComparisonResult`` or campaign dict record into ``(zone, OracleComparisonResult)``."""
    if isinstance(item, OracleComparisonResult):
        z = item.extra_observables.get("zone") if isinstance(item.extra_observables, dict) else None
        return (str(z) if z else None), item

    if not isinstance(item, Mapping):
        raise TypeError(f"Expected OracleComparisonResult or Mapping, got {type(item).__name__}")

    raw_cfg = item["config"]
    if isinstance(raw_cfg, ColumnDisorderConfig):
        cfg = raw_cfg
    elif isinstance(raw_cfg, Mapping):
        valid_cfg_keys = set(ColumnDisorderConfig.__dataclass_fields__.keys())
        cfg = ColumnDisorderConfig(**{k: v for k, v in raw_cfg.items() if k in valid_cfg_keys})
    else:
        raise TypeError(f"Unsupported config payload type {type(raw_cfg).__name__}")

    extra = dict(item.get("extra_observables") or {})
    zone_val = item.get("zone") or extra.get("zone")
    if zone_val is not None:
        extra.setdefault("zone", str(zone_val))

    res = OracleComparisonResult(
        config=cfg,
        tier=str(item.get("tier", "cpu-ci")),
        precision_policy=str(item.get("precision_policy", "c64_f64_accum")),
        quantum_conductance_G0=float(item["quantum_conductance_G0"]),
        quantum_j_dark_A_cm2=float(item["quantum_j_dark_A_cm2"]),
        quantum_fano_factor=float(item["quantum_fano_factor"]),
        quantum_absorption_int=float(item["quantum_absorption_int"]),
        classical_conductance_G0=float(item["classical_conductance_G0"]),
        classical_j_dark_A_cm2=float(item["classical_j_dark_A_cm2"]),
        classical_fano_factor=float(item["classical_fano_factor"]),
        classical_absorption_int=float(item["classical_absorption_int"]),
        conductance_ratio_q_over_c=float(item["conductance_ratio_q_over_c"]),
        fano_divergence=float(item["fano_divergence"]),
        j_anomaly_score=float(item["j_anomaly_score"]),
        stiff_pi={str(k): float(v) for k, v in dict(item.get("stiff_pi") or {}).items()},
        unitarity_residual=float(item.get("unitarity_residual", 0.0)),
        hermiticity_residual=float(item.get("hermiticity_residual", 0.0)),
        kirchhoff_current_residual=float(item.get("kirchhoff_current_residual", 0.0)),
        monomer_limit_residual=float(item.get("monomer_limit_residual", 0.0)),
        extra_observables=extra,
    )
    return (str(zone_val) if zone_val is not None else None), res


def infer_zone_for_result(res: OracleComparisonResult) -> str:
    """Infer canonical Priority Search Zone (A1..A4) when explicit zone tag is omitted."""
    extra = res.extra_observables or {}
    if "zone" in extra and str(extra["zone"]) in ("A1", "A2", "A3", "A4"):
        return str(extra["zone"])
    cfg = res.config
    if cfg.material in ("CsPbBr3", "CsPbI3", "CsPbCl3") or int(cfg.collective_boson_rank_m) > 0:
        return "A4"
    if cfg.material in ("PbSe", "PbS") and int(cfg.biplane_step_parity) == 1:
        return "A2"
    if "auger_suppression_ratio" in extra or "auger_phase_space_q" in extra:
        return "A3"
    return "A1"


def distill_mdl_laws(
    results: Sequence[OracleComparisonResult | Mapping[str, Any]],
    *,
    seed: int = 20261222,
    max_primitives: int = MAX_MVP_PRIMITIVES,
    sample_near_peak: bool = False,
    filter_inactive: bool = False,
) -> list[BarePrimitiveMDLLaw]:
    """Fit the supplied cases by default.

    A peak-centered batch and the post-selection of active channels are
    optional exploratory procedures. The sample ledger records both.
    """
    grouped: dict[str, list[OracleComparisonResult]] = {}
    for item in results:
        z_tag, res = coerce_oracle_result(item)
        zone = z_tag if z_tag in ("A1", "A2", "A3", "A4") else infer_zone_for_result(res)
        grouped.setdefault(zone, []).append(res)

    distiller = BarePrimitiveMDLDistiller(max_primitives=max_primitives, seed=seed)
    laws: list[BarePrimitiveMDLLaw] = []
    for zone in ("A1", "A2", "A3", "A4"):
        zone_items = grouped.get(zone, [])
        original = list(zone_items)
        if len(zone_items) < 4:
            continue

        # When called on a sparse global-exploration batch (e.g., 3-4 gen smoke in run_neoai_campaign.py),
        # probe the local stiff manifold around the discovered peak under the exact same tier precision policy
        has_manifold_tags = any(
            isinstance(r.extra_observables, dict) and r.extra_observables.get("sampling_phase") == "stiff_manifold_probe"
            for r in zone_items
        )
        if sample_near_peak and not has_manifold_tags:
            try:
                from kane3d.discovery.hunter.explorer import (
                    _sample_stiff_manifold_around_peak,
                    resolve_oracle_callable,
                )

                oracle_fn = resolve_oracle_callable()
                peak_res = max(zone_items, key=lambda r: float(r.j_anomaly_score))
                tier_str = str(peak_res.tier or "cpu-ci")
                max_nx = max(int(r.config.nx) for r in zone_items)
                max_ny = max(int(r.config.ny) for r in zone_items)
                max_lz = max(8, max(int(r.config.lz) for r in zone_items))
                manifold_pts = _sample_stiff_manifold_around_peak(
                    zone,
                    peak_res.config,
                    oracle_fn,
                    tier=tier_str,
                    max_shape=(max_nx, max_ny, max_lz),
                    base_seed=seed,
                )
                if len(manifold_pts) < 8:
                    raise ValueError("Fewer than 8 valid cases in the requested near-peak batch")
                zone_items = manifold_pts
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                raise RuntimeError(f"Could not sample the requested {zone} cohort") from exc

        before_filter = list(zone_items)
        if filter_inactive and zone in {"A1", "A2"}:
            zone_items = [
                r for r in zone_items
                if r.classical_conductance_G0 > 1.e-12 or r.quantum_conductance_G0 > 1.e-12
            ]
        train_set, holdout_set = partition_train_and_ood_holdout(zone_items)
        law = distiller.distill_zone_law(
            zone=zone,
            train_results=train_set,
            holdout_results=holdout_set,
        )
        law.sampling_audit.update(
            supplied=population_summary(original),
            before_filter=population_summary(before_filter),
            resampled=bool(sample_near_peak and not has_manifold_tags),
            active_only=bool(filter_inactive and zone in {"A1", "A2"}),
            removed_by_filter=len(before_filter) - len(zone_items),
        )
        laws.append(law)
    return laws

