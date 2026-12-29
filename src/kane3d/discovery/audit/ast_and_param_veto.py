"""Fail-closed AST, physical-parameter, roofline, Pecunia-2025 BLIP, and embargo veto auditor.

Implements the four mandatory anti-cheat veto pillars:
1. Path A MDL AST & Law Auditor (``audit_mdl_law``):
   - Vetoes any banned pre-baked textbook macro (``weibull*``, ``percolation*``, ``resonant_bridge*``,
     ``landauer*``, ``arrhenius*``, ``beer_lambert*``, ``kirchhoff*``, ``miller_abrahams*``, etc.);
   - Enforces strictly ``ALLOWED_BARE_PRIMITIVES`` only and ``<= 15`` primitive node cap;
   - Vetoes any post-hoc fitted continuous free constant in the AST;
   - Enforces exact bottom-up dimensional unit inference across ``[1]``, ``[E]``, ``[L]``, ``[T]``.
2. Path A Oracle & Runner Config Auditor (``audit_column_config``, ``audit_oracle_comparison_result``,
   ``audit_colab_provenance_payload``):
   - Enforces zero-fit literature bounds from ``lit_envelopes.py``;
   - Vetoes full-grid ``complex128`` on Ada/Turing/Pascal tiers (``local-rtx4060-smoke``,
     ``desktop-gtx1070-smoke``, ``colab-t4``, ``colab-l4``);
   - Vetoes any conservation / unitarity / Hermiticity / monomer residual ``>= 1e-10``;
   - Vetoes unverified ``SMOKE_PREVIEW`` masquerading as a production claim, CU burn ``> 15.0``,
     or non-zero ``active_sessions_remaining``.
3. Path B Minimax & Pecunia-2025 Certificate Auditor (``audit_minimax_certificate``,
   ``audit_pecunia_2025_detector_claim``):
   - Vetoes any dirt parameter outside pre-registered ``ADMISSIBLE_DIRT_BOUNDS`` (``A_phys``)
     or any artificial shrinking of ``A_phys``;
   - Vetoes unrealistic ``sigma_meas`` deflation or broken ``Delta_sep / sigma_meas`` arithmetic;
   - Vetoes Pecunia-2025 super-BLIP ``D*``, unstated-gain ``EQE > 1``, shot-noise ``D*`` shortcuts,
     or incomplete operating tuples.
4. Static Embargo & Quarantine Scanner (``scan_embargo_and_quarantine_text``,
   ``scan_embargo_and_quarantine_tree``, ``audit_rag_citations_quarantine``):
   - Vetoes any mention of embargoed sibling project IDs, private oracle paths, or
     quarantined sources (``min_q_hat < 0.5``).
"""

from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass, field
from fractions import Fraction
import math
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

from kane3d.discovery.audit.lit_envelopes import (
    ADMISSIBLE_DIRT_BOUNDS,
    MATERIAL_ENVELOPES,
    PROTOCOL_SIGMA_MEAS,
    compute_blip_detectivity_jones,
    get_material_envelope,
)
from kane3d.discovery.schemas import (
    ALLOWED_BARE_PRIMITIVES,
    BANNED_AST_MACROS,
    VALID_TIERS,
    BarePrimitiveMDLLaw,
    ColumnDisorderConfig,
    MinimaxProtocolCertificate,
    OracleComparisonResult,
)

HARD_MAX_AST_PRIMITIVES: int = 15
HARD_CONSERVATION_RESIDUAL_MAX: float = 1.0e-10
HARD_STAGE1_CU_CEILING: float = 15.0
MIN_RAG_Q_HAT: float = 0.5

# Tiers where full-grid complex128 is strictly banned (1:32 to 1:64 FP64 hardware ratio)
ADA_TURING_PASCAL_C64_ONLY_TIERS: frozenset[str] = frozenset(
    {
        "local-rtx4060-smoke",
        "desktop-gtx1070-smoke",
        "colab-t4",
        "colab-l4",
    }
)
PRODUCTION_COLAB_TIERS: frozenset[str] = frozenset({"colab-l4", "colab-a100"})
SMOKE_TIERS: frozenset[str] = frozenset(
    {"cpu-ci", "local-rtx4060-smoke", "desktop-gtx1070-smoke", "SMOKE_PREVIEW"}
)

# Permitted structural integer/half-integer literals in zero-fit bare-primitive laws
# (e.g., 1, 2, 0.5 for W/2 or sqrt, coordination numbers 2/4/6, spin/valley degeneracies 2/4/8,
# plus tiny numerical machine-epsilon denominators 1e-12, 1e-15, 1e-30).
ALLOWED_EXACT_NUMERIC_CONSTANTS: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    2.0,
    3.0,
    4.0,
    6.0,
    8.0,
    1.0e-12,
    1.0e-15,
    1.0e-30,
)

EXTENDED_BANNED_MACRO_SUBSTRINGS: tuple[str, ...] = (
    *BANNED_AST_MACROS,
    "kirchhoff_macro",
    "miller_abrahams",
    "efros_shklovskii",
    "vrh_macro",
    "poole_frenkel",
    "srh_macro",
    "poly_fit",
    "curve_fit",
    "spline",
    "interp1d",
    "lookup_table",
)

FORBIDDEN_FITTED_PARAM_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|_)(?:fit|fitted|free|tuned|learned)(?:_|$)", re.IGNORECASE),
    re.compile(r"^(?:c|theta|beta|alpha| weight|bias|param|coef|coeff)_?\d+$", re.IGNORECASE),
)

# Match project and specimen identifier classes without enumerating private records.
_EMBARGO_PATTERN_SPECS: tuple[tuple[str, str], ...] = (
    ("project_code", r"\b20[0-9]{2}\s*[-_]\s*P\d*\b"),
    ("grant_code", r"\b20[0-9]{2}\s*[-_]\s*NSFC\b"),
    ("sample_code", r"\bM[F]\s*[-_]\s*\d{3}\b"),
    ("process_code", r"\b\d\s*[-_]\s*HTP\b"),
    ("project_reference", r"\bP1[03]\b|202[567][-_\s]*P\d+"),
    ("internal_attribution", r"[S]warm\s+CI|[W]orker[\s_-]*\d+|[I]nterrogate\s+Lens"),
    ("internal_tools", r"n[a]nobanana|cqd[-_]ir[-_]sim"),
    ("quarantine_tag", r"QUAR[-_]EXT[-_]\d+"),
    ("restricted_input", r"cqd[-_]ir[-_]bench/oracles|\.oracle\.json\b|\bdata[-_]private\b"),
    ("internal_codes", r"\bG\d{2}[A-Z]\b|\bE[M]SIS\b|Taylor\s+Lab"),
)
COMPILED_EMBARGO_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pat, re.IGNORECASE)) for label, pat in _EMBARGO_PATTERN_SPECS
)


@dataclass(frozen=True)
class DimensionVector:
    """Exact rational physical dimension [E^e * L^l * T^t]."""

    e: Fraction = Fraction(0, 1)
    l: Fraction = Fraction(0, 1)
    t: Fraction = Fraction(0, 1)

    @classmethod
    def from_tag(cls, tag: str) -> "DimensionVector":
        clean = tag.strip()
        mapping = {
            "[1]": cls(Fraction(0), Fraction(0), Fraction(0)),
            "1": cls(Fraction(0), Fraction(0), Fraction(0)),
            "[E]": cls(Fraction(1), Fraction(0), Fraction(0)),
            "E": cls(Fraction(1), Fraction(0), Fraction(0)),
            "[L]": cls(Fraction(0), Fraction(1), Fraction(0)),
            "L": cls(Fraction(0), Fraction(1), Fraction(0)),
            "[T]": cls(Fraction(0), Fraction(0), Fraction(1)),
            "T": cls(Fraction(0), Fraction(0), Fraction(1)),
            "[E^-1]": cls(Fraction(-1), Fraction(0), Fraction(0)),
            "[L^-1]": cls(Fraction(0), Fraction(-1), Fraction(0)),
            "[T^-1]": cls(Fraction(0), Fraction(0), Fraction(-1)),
            "[L^2]": cls(Fraction(0), Fraction(2), Fraction(0)),
        }
        if clean not in mapping:
            raise ValueError(
                f"Unsupported dimension tag {tag!r}; expected one of ('[1]', '[E]', '[L]', '[T]')"
            )
        return mapping[clean]

    def to_tag(self) -> str:
        if self == DimensionVector(Fraction(0), Fraction(0), Fraction(0)):
            return "[1]"
        if self == DimensionVector(Fraction(1), Fraction(0), Fraction(0)):
            return "[E]"
        if self == DimensionVector(Fraction(0), Fraction(1), Fraction(0)):
            return "[L]"
        if self == DimensionVector(Fraction(0), Fraction(0), Fraction(1)):
            return "[T]"
        parts: list[str] = []
        for sym, power in (("E", self.e), ("L", self.l), ("T", self.t)):
            if power == 0:
                continue
            if power == 1:
                parts.append(sym)
            else:
                parts.append(f"{sym}^{power}")
        return "[" + "*".join(parts) + "]"

    def is_dimensionless(self) -> bool:
        return self.e == 0 and self.l == 0 and self.t == 0

    def __add__(self, other: "DimensionVector") -> "DimensionVector":
        return DimensionVector(self.e + other.e, self.l + other.l, self.t + other.t)

    def __sub__(self, other: "DimensionVector") -> "DimensionVector":
        return DimensionVector(self.e - other.e, self.l - other.l, self.t - other.t)

    def scale(self, factor: Fraction) -> "DimensionVector":
        return DimensionVector(self.e * factor, self.l * factor, self.t * factor)


DIM_1 = DimensionVector.from_tag("[1]")
DIM_E = DimensionVector.from_tag("[E]")
DIM_L = DimensionVector.from_tag("[L]")
DIM_T = DimensionVector.from_tag("[T]")
DIM_INV_T = DimensionVector(Fraction(0), Fraction(0), Fraction(-1))

# Canonical physical variable dimension registry across Path A & Path B
DEFAULT_VARIABLE_DIMENSIONS: dict[str, DimensionVector] = {
    # Stiff-manifold dimensionless coordinates (Spec Section 3.1)
    "Pi_dis": DIM_1,
    "Pi_pol": DIM_1,
    "Pi_C": DIM_1,
    "Pi_coop": DIM_1,
    "Pi_loss": DIM_1,
    "Pi_perc": DIM_1,
    "Pi_shunt": DIM_1,
    "pi_dis": DIM_1,
    "pi_pol": DIM_1,
    "pi_c": DIM_1,
    "pi_coop": DIM_1,
    "pi_loss": DIM_1,
    "pi_perc": DIM_1,
    "pi_shunt": DIM_1,
    # Dimensionless structural / transport / optical ratios & counts
    "neck_ratio": DIM_1,
    "p_intact": DIM_1,
    "p_c": DIM_1,
    "p_broken": DIM_1,
    "throat_trap_fraction": DIM_1,
    "unpassivated_surface_fraction": DIM_1,
    "biplane_step_parity": DIM_1,
    "collective_boson_rank_m": DIM_1,
    "lz": DIM_1,
    "L_z": DIM_1,
    "nx": DIM_1,
    "ny": DIM_1,
    "N_coh": DIM_1,
    "n_coh": DIM_1,
    "N_qd": DIM_1,
    "n_qd": DIM_1,
    "N_parallel": DIM_1,
    "z_coord": DIM_1,
    "nu_perc": DIM_1,
    "F": DIM_1,
    "fano_factor": DIM_1,
    "quantum_fano_factor": DIM_1,
    "classical_fano_factor": DIM_1,
    "conductance_ratio_q_over_c": DIM_1,
    "quantum_conductance_G0": DIM_1,
    "classical_conductance_G0": DIM_1,
    "j_anomaly_score": DIM_1,
    "S_hr": DIM_1,
    "b_scale": DIM_1,
    "n_chan": DIM_1,
    "f_trap": DIM_1,
    "f_surf": DIM_1,
    "parity_odd": DIM_1,
    "rank_m": DIM_1,
    "g_valley": DIM_1,
    "is_inverted": DIM_1,
    "auger_gap_ratio": DIM_1,
    "neck_trans_vec": DIM_1,
    "max_local_field_concentration": DIM_1,
    "min_resonant_trap_detuning_over_hyb": DIM_1,
    "l_phi_over_lz": DIM_1,
    "coherence_length_dots": DIM_1,
    # Energy variables [E]
    "sigma_e_eV": DIM_E,
    "sigma_E": DIM_E,
    "W_eV": DIM_E,
    "w_band_eV": DIM_E,
    "W": DIM_E,
    "t_neck_eV": DIM_E,
    "neck_t_vec_eV": DIM_E,
    "t_neck": DIM_E,
    "polaron_reorg_eV": DIM_E,
    "e_pol_eV": DIM_E,
    "E_p": DIM_E,
    "E_p_eV": DIM_E,
    "E_B_exc": DIM_E,
    "E_B_eV": DIM_E,
    "throat_trap_energy_eV": DIM_E,
    "e_trap_detune_eV": DIM_E,
    "delta_E_trap_eV": DIM_E,
    "delta_E_saddle_eV": DIM_E,
    "fermi_energy_eV": DIM_E,
    "E_F": DIM_E,
    "kT_eV": DIM_E,
    "kb_T_eV": DIM_E,
    "k_B_T": DIM_E,
    "e_bias_eV": DIM_E,
    "hbar_omega_lo_eV": DIM_E,
    "hbar_gamma_rad_eV": DIM_E,
    "hbar_gamma_hom_eV": DIM_E,
    "hbar_gamma_nr_eV": DIM_E,
    "hbar_gamma_auger_eV": DIM_E,
    # Length variables [L]
    "dot_diameter_nm": DIM_L,
    "dot_d_nm": DIM_L,
    "D_nm": DIM_L,
    "d_dot_nm": DIM_L,
    "d_neck_nm": DIM_L,
    "neck_d_nm": DIM_L,
    "col_len_nm": DIM_L,
    "pitch_nm": DIM_L,
    "xi_def_nm": DIM_L,
    "xi_loc_nm": DIM_L,
    "column_length_nm": DIM_L,
    "coherence_length_nm": DIM_L,
    # Time [T] and rate [T^-1] variables
    "tau_rad_ps": DIM_T,
    "tau_nr_ps": DIM_T,
    "tau_auger_ps": DIM_T,
    "tau_D_ps": DIM_T,
    "tau_deph_ps": DIM_T,
    "tau_hop_ps": DIM_T,
    "tau_res_s": DIM_T,
    "gamma_rad": DIM_INV_T,
    "gamma_hom": DIM_INV_T,
    "gamma_nr": DIM_INV_T,
    "gamma_auger": DIM_INV_T,
}


@dataclass
class VetoVerdict:
    """Structured fail-closed PASS / VETO ruling emitted by ``@lit-auditor``."""

    passed: bool
    status: Literal["PASS", "VETO"]
    target: str
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def make(
        cls,
        target: str,
        violations: list[str],
        *,
        warnings: list[str] | None = None,
        details: dict[str, Any] | None = None,
    ) -> "VetoVerdict":
        ok = len(violations) == 0
        return cls(
            passed=ok,
            status="PASS" if ok else "VETO",
            target=target,
            violations=list(violations),
            warnings=list(warnings or []),
            details=dict(details or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_allowed_numeric_literal(val: float) -> bool:
    if not math.isfinite(val):
        return False
    abs_v = abs(val)
    return any(abs(abs_v - allowed) <= 1.0e-15 * max(1.0, allowed) for allowed in ALLOWED_EXACT_NUMERIC_CONSTANTS)


def infer_expression_dimension(
    expression_str: str,
    *,
    var_dimensions: Mapping[str, str | DimensionVector] | None = None,
    strict_typed_vars: bool = True,
) -> tuple[DimensionVector, list[str], int]:
    """Parse an MDL expression AST, infer its physical dimension, and count bare primitives.

    Raises ``ValueError`` on any banned macro, disallowed operator/node, fitted constant,
    untyped variable, or dimensional mismatch.
    """
    if not isinstance(expression_str, str) or not expression_str.strip():
        raise ValueError("expression_str must be a non-empty string")

    lower_expr = expression_str.lower()
    for banned in EXTENDED_BANNED_MACRO_SUBSTRINGS:
        if banned.lower() in lower_expr:
            raise ValueError(f"Banned pre-baked textbook macro detected in expression: {banned!r}")

    try:
        tree = ast.parse(expression_str, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid Python expression syntax in {expression_str!r}: {exc}") from exc

    dim_map: dict[str, DimensionVector] = dict(DEFAULT_VARIABLE_DIMENSIONS)
    if var_dimensions:
        for k, v in var_dimensions.items():
            dim_map[k] = v if isinstance(v, DimensionVector) else DimensionVector.from_tag(v)

    primitives_used: list[str] = []

    def _walk(node: ast.AST) -> DimensionVector:
        if isinstance(node, ast.Expression):
            return _walk(node.body)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Disallowed non-numeric constant {node.value!r} in AST")
            fval = float(node.value)
            if not _is_allowed_numeric_literal(fval):
                raise ValueError(
                    f"Post-hoc fitted free constant {fval!r} is VETOED; only structural zero-fit "
                    f"constants {ALLOWED_EXACT_NUMERIC_CONSTANTS} are permitted"
                )
            return DIM_1

        if isinstance(node, ast.Name):
            ident = node.id
            low_id = ident.lower()
            for banned in EXTENDED_BANNED_MACRO_SUBSTRINGS:
                if banned.lower() in low_id:
                    raise ValueError(f"Banned textbook macro identifier {ident!r}")
            for pat in FORBIDDEN_FITTED_PARAM_NAME_PATTERNS:
                if pat.search(ident):
                    raise ValueError(f"Forbidden post-hoc fitted free parameter identifier {ident!r}")
            if ident not in dim_map:
                if strict_typed_vars:
                    raise ValueError(
                        f"Untyped symbolic variable {ident!r}; register its physical unit in var_dimensions"
                    )
                return DIM_1
            return dim_map[ident]

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.UAdd):
                return _walk(node.operand)
            if isinstance(node.op, ast.USub):
                # Negation of a numeric constant (e.g. -1, -2) is a signed constant; negation of an expression is 'sub'
                if isinstance(node.operand, ast.Constant) and isinstance(
                    node.operand.value, (int, float)
                ) and not isinstance(node.operand.value, bool):
                    fval = -float(node.operand.value)
                    if not _is_allowed_numeric_literal(fval):
                        raise ValueError(f"Post-hoc fitted free constant {fval!r} is VETOED")
                    return DIM_1
                primitives_used.append("sub")
                return _walk(node.operand)
            raise ValueError(f"Disallowed unary operator {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            d_left = _walk(node.left)
            d_right = _walk(node.right)
            if isinstance(node.op, ast.Add):
                if d_left != d_right:
                    raise ValueError(
                        f"Dimensional mismatch in '+': {d_left.to_tag()} vs {d_right.to_tag()}"
                    )
                primitives_used.append("add")
                return d_left
            if isinstance(node.op, ast.Sub):
                if d_left != d_right:
                    raise ValueError(
                        f"Dimensional mismatch in '-': {d_left.to_tag()} vs {d_right.to_tag()}"
                    )
                primitives_used.append("sub")
                return d_left
            if isinstance(node.op, ast.Mult):
                primitives_used.append("mul")
                return d_left + d_right
            if isinstance(node.op, ast.Div):
                primitives_used.append("div")
                return d_left - d_right
            raise ValueError(
                f"Disallowed binary operator {type(node.op).__name__}; use bare primitives "
                f"{ALLOWED_BARE_PRIMITIVES} only"
            )

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Attribute/callable expressions are forbidden in bare-primitive ASTs")
            if node.keywords:
                raise ValueError("Keyword arguments are forbidden in bare-primitive AST calls")
            fn = node.func.id
            low_fn = fn.lower()
            for banned in EXTENDED_BANNED_MACRO_SUBSTRINGS:
                if banned.lower() in low_fn:
                    raise ValueError(f"Banned pre-baked textbook macro call {fn!r}")
            if fn not in ALLOWED_BARE_PRIMITIVES:
                raise ValueError(
                    f"Function {fn!r} is not in ALLOWED_BARE_PRIMITIVES {ALLOWED_BARE_PRIMITIVES}"
                )

            arg_dims = [_walk(a) for a in node.args]
            primitives_used.append(fn)

            if fn in ("add", "sub"):
                if len(arg_dims) != 2:
                    raise ValueError(f"{fn}() requires exactly 2 arguments, got {len(arg_dims)}")
                if arg_dims[0] != arg_dims[1]:
                    raise ValueError(
                        f"Dimensional mismatch in {fn}(): {arg_dims[0].to_tag()} vs {arg_dims[1].to_tag()}"
                    )
                return arg_dims[0]

            if fn == "mul":
                if len(arg_dims) != 2:
                    raise ValueError(f"mul() requires exactly 2 arguments, got {len(arg_dims)}")
                return arg_dims[0] + arg_dims[1]

            if fn == "div":
                if len(arg_dims) != 2:
                    raise ValueError(f"div() requires exactly 2 arguments, got {len(arg_dims)}")
                return arg_dims[0] - arg_dims[1]

            if fn in ("exp", "log"):
                if len(arg_dims) != 1:
                    raise ValueError(f"{fn}() requires exactly 1 argument, got {len(arg_dims)}")
                if not arg_dims[0].is_dimensionless():
                    raise ValueError(
                        f"Dimensional violation: {fn}() argument must be dimensionless '[1]', "
                        f"got {arg_dims[0].to_tag()}"
                    )
                return DIM_1

            if fn == "sqrt":
                if len(arg_dims) != 1:
                    raise ValueError(f"sqrt() requires exactly 1 argument, got {len(arg_dims)}")
                return arg_dims[0].scale(Fraction(1, 2))

            if fn == "abs":
                if len(arg_dims) != 1:
                    raise ValueError(f"abs() requires exactly 1 argument, got {len(arg_dims)}")
                return arg_dims[0]

            if fn in ("max", "min"):
                if len(arg_dims) < 2:
                    raise ValueError(f"{fn}() requires at least 2 arguments, got {len(arg_dims)}")
                first = arg_dims[0]
                for other in arg_dims[1:]:
                    if other != first:
                        raise ValueError(
                            f"Dimensional mismatch in {fn}(): {first.to_tag()} vs {other.to_tag()}"
                        )
                return first

            if fn == "mean":
                if len(arg_dims) < 1:
                    raise ValueError("mean() requires at least 1 argument")
                first = arg_dims[0]
                for other in arg_dims[1:]:
                    if other != first:
                        raise ValueError(
                            f"Dimensional mismatch in mean(): {first.to_tag()} vs {other.to_tag()}"
                        )
                return first

            if fn == "var":
                if len(arg_dims) < 1:
                    raise ValueError("var() requires at least 1 argument")
                first = arg_dims[0]
                for other in arg_dims[1:]:
                    if other != first:
                        raise ValueError(
                            f"Dimensional mismatch in var(): {first.to_tag()} vs {other.to_tag()}"
                        )
                return first.scale(Fraction(2, 1))

            if fn == "quantile":
                if len(arg_dims) != 2:
                    raise ValueError("quantile(x, q) requires 2 arguments (data, dimensionless q)")
                if not arg_dims[1].is_dimensionless():
                    raise ValueError(
                        f"quantile(x, q) probability q must be dimensionless '[1]', got {arg_dims[1].to_tag()}"
                    )
                return arg_dims[0]

            if fn == "scale_step":
                if len(arg_dims) not in (1, 2):
                    raise ValueError("scale_step(x[, b]) requires 1 or 2 arguments")
                if len(arg_dims) == 2 and not arg_dims[1].is_dimensionless():
                    raise ValueError(
                        f"scale_step(x, b) factor b must be dimensionless '[1]', got {arg_dims[1].to_tag()}"
                    )
                return arg_dims[0]

        raise ValueError(f"Forbidden AST syntax node {type(node).__name__} in MDL expression")

    out_dim = _walk(tree)
    return out_dim, primitives_used, len(primitives_used)


def audit_mdl_law(
    law: BarePrimitiveMDLLaw,
    *,
    var_dimensions: Mapping[str, str | DimensionVector] | None = None,
    strict_typed_vars: bool = True,
    max_primitives: int = HARD_MAX_AST_PRIMITIVES,
    max_closure_residual: float = 0.25,
    require_ood_predictive: bool = False,
    min_ood_holdout_r2_log: float = 0.50,
    max_ood_median_rel_err: float = 0.50,
) -> VetoVerdict:
    """Fail-closed programmatic auditor for ``@anomaly-hunter``'s ``BarePrimitiveMDLLaw``."""
    violations: list[str] = []
    warnings: list[str] = []
    target = f"BarePrimitiveMDLLaw({law.law_id}, zone={law.zone})"

    if law.zone not in ("A1", "A2", "A3", "A4"):
        violations.append(f"Invalid discovery zone {law.zone!r}; expected 'A1'..'A4'")

    if not law.macro_free_verified:
        violations.append("macro_free_verified flag is False")

    # Check declared ast_primitives_used list
    for prim in law.ast_primitives_used:
        low_p = prim.lower()
        if any(b.lower() in low_p for b in EXTENDED_BANNED_MACRO_SUBSTRINGS):
            violations.append(f"Banned textbook macro {prim!r} in ast_primitives_used")
        elif prim not in ALLOWED_BARE_PRIMITIVES:
            violations.append(
                f"Disallowed primitive {prim!r} in ast_primitives_used; allowed: {ALLOWED_BARE_PRIMITIVES}"
            )

    if law.primitive_count <= 0:
        violations.append(f"primitive_count must be >= 1, got {law.primitive_count}")
    if law.primitive_count > max_primitives:
        violations.append(
            f"AST primitive bloat: declared primitive_count={law.primitive_count} exceeds cap {max_primitives}"
        )

    # Validate output_dimension tag
    declared_dim: DimensionVector | None = None
    try:
        declared_dim = DimensionVector.from_tag(law.output_dimension)
        if law.output_dimension not in ("[1]", "[E]", "[L]", "[T]"):
            violations.append(
                f"output_dimension must be one of ('[1]', '[E]', '[L]', '[T]'), got {law.output_dimension!r}"
            )
    except ValueError as exc:
        violations.append(str(exc))

    inferred_dim_tag = "INVALID"
    actual_primitives: list[str] = []
    actual_count = -1
    try:
        inferred_dim, actual_primitives, actual_count = infer_expression_dimension(
            law.expression_str,
            var_dimensions=var_dimensions,
            strict_typed_vars=strict_typed_vars,
        )
        inferred_dim_tag = inferred_dim.to_tag()
        if actual_count > max_primitives:
            violations.append(
                f"AST primitive bloat: parsed AST uses {actual_count} primitives (> {max_primitives})"
            )
        if law.primitive_count < actual_count:
            violations.append(
                f"Under-reported primitive_count={law.primitive_count} < parsed AST count={actual_count}"
            )
        if declared_dim is not None and inferred_dim != declared_dim:
            violations.append(
                f"Dimensional mismatch: AST infers {inferred_dim_tag} != declared output_dimension {law.output_dimension!r}"
            )
    except ValueError as exc:
        violations.append(str(exc))

    # MDL description-length and OOD checks
    for field_name in (
        "ast_bits",
        "error_bits",
        "total_mdl_bits",
        "train_r2_log",
        "ood_holdout_r2_log",
        "ood_median_rel_err",
        "multiscale_closure_residual",
    ):
        val = getattr(law, field_name)
        if val is None and field_name in {"train_r2_log", "ood_holdout_r2_log", "ood_median_rel_err"}:
            diagnostic = f"Undefined predictive metric {field_name}"
            if require_ood_predictive and field_name.startswith("ood_"):
                violations.append(diagnostic)
            else:
                warnings.append(diagnostic)
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            violations.append(f"Non-finite MDL metric {field_name}={val!r}")

    if math.isfinite(law.ast_bits) and law.ast_bits <= 0.0:
        violations.append(f"ast_bits must be > 0, got {law.ast_bits}")
    if (
        math.isfinite(law.ast_bits)
        and math.isfinite(law.error_bits)
        and math.isfinite(law.total_mdl_bits)
        and abs((law.ast_bits + law.error_bits) - law.total_mdl_bits) > 1.0e-5
    ):
        violations.append(
            f"Two-part MDL bit sum mismatch: ast_bits ({law.ast_bits}) + error_bits ({law.error_bits}) "
            f"!= total_mdl_bits ({law.total_mdl_bits})"
        )
    if math.isfinite(law.multiscale_closure_residual) and (
        law.multiscale_closure_residual < 0.0 or law.multiscale_closure_residual > max_closure_residual
    ):
        violations.append(
            f"multiscale_closure_residual={law.multiscale_closure_residual} outside [0, {max_closure_residual}]"
        )
    if not law.breakdown_boundaries:
        violations.append(
            "Missing breakdown_boundaries: Victory Criterion #3 requires explicit breakdown boundary reporting"
        )

    if law.ood_holdout_r2_log is not None and math.isfinite(law.ood_holdout_r2_log) and law.ood_holdout_r2_log < min_ood_holdout_r2_log:
        msg = (
            f"OOD generalization below Stage-1 predictive threshold: "
            f"ood_holdout_r2_log={law.ood_holdout_r2_log:.4f} < {min_ood_holdout_r2_log:.2f}"
        )
        if require_ood_predictive:
            violations.append(msg)
        else:
            warnings.append(msg)

    if law.ood_median_rel_err is not None and math.isfinite(law.ood_median_rel_err) and law.ood_median_rel_err > max_ood_median_rel_err:
        msg_err = (
            f"OOD median relative error exceeds Stage-1 predictive cap: "
            f"ood_median_rel_err={law.ood_median_rel_err:.4f} > {max_ood_median_rel_err:.2f}"
        )
        if require_ood_predictive:
            violations.append(msg_err)
        else:
            warnings.append(msg_err)

    embargo_check = scan_embargo_and_quarantine_text(
        f"{law.law_id}\n{law.target_observable}\n{law.expression_str}\n"
        + "\n".join(law.breakdown_boundaries),
        source_label=target,
    )
    violations.extend(embargo_check.violations)

    return VetoVerdict.make(
        target=target,
        violations=violations,
        warnings=warnings,
        details={
            "inferred_dimension": inferred_dim_tag,
            "parsed_primitive_count": actual_count,
            "parsed_primitives": actual_primitives,
        },
    )


def _check_bounds(
    violations: list[str],
    name: str,
    val: float | int,
    bounds: tuple[float | int, float | int],
    *,
    tol: float = 1.0e-12,
) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        violations.append(f"{name}={val!r} is non-finite")
        return
    lo, hi = float(bounds[0]), float(bounds[1])
    fval = float(val)
    if fval < lo - tol or fval > hi + tol:
        violations.append(
            f"Zero-fit physical envelope violation: {name}={fval} outside [{lo}, {hi}]"
        )


def audit_column_config(
    config: ColumnDisorderConfig,
    *,
    allow_monomer_zero_neck: bool = False,
) -> VetoVerdict:
    """Audit ``ColumnDisorderConfig`` against zero-fit literature physical bounds."""
    violations: list[str] = []
    target = f"ColumnDisorderConfig({config.material}, {config.nx}x{config.ny}x{config.lz})"

    try:
        env = get_material_envelope(config.material)
    except ValueError as exc:
        return VetoVerdict.make(target=target, violations=[str(exc)])

    _check_bounds(violations, "nx", config.nx, env.lateral_n_bounds)
    _check_bounds(violations, "ny", config.ny, env.lateral_n_bounds)
    _check_bounds(violations, "lz", config.lz, env.lz_bounds)
    _check_bounds(violations, "dot_diameter_nm", config.dot_diameter_nm, env.dot_diameter_nm_bounds)

    if allow_monomer_zero_neck and abs(float(config.neck_ratio)) <= 1.0e-15:
        pass
    else:
        _check_bounds(violations, "neck_ratio", config.neck_ratio, env.neck_ratio_bounds)

    _check_bounds(violations, "sigma_e_eV", config.sigma_e_eV, env.sigma_e_eV_bounds)
    _check_bounds(violations, "p_intact", config.p_intact, env.p_intact_bounds)
    if float(config.polaron_reorg_eV) != 0.0:
        _check_bounds(violations, "polaron_reorg_eV", config.polaron_reorg_eV, env.polaron_reorg_eV_bounds)
    elif float(config.polaron_reorg_eV) < 0.0:
        violations.append(f"polaron_reorg_eV={config.polaron_reorg_eV} cannot be negative")

    _check_bounds(
        violations,
        "throat_trap_fraction",
        config.throat_trap_fraction,
        env.throat_trap_fraction_bounds,
    )
    _check_bounds(
        violations,
        "throat_trap_energy_eV",
        config.throat_trap_energy_eV,
        env.throat_trap_energy_eV_bounds,
    )
    _check_bounds(
        violations,
        "unpassivated_surface_fraction",
        config.unpassivated_surface_fraction,
        env.unpassivated_surface_fraction_bounds,
    )
    if config.biplane_step_parity not in (0, 1):
        violations.append(f"biplane_step_parity must be 0 or 1, got {config.biplane_step_parity!r}")
    _check_bounds(violations, "temperature_K", config.temperature_K, env.temperature_K_bounds)
    _check_bounds(violations, "bias_V", config.bias_V, env.bias_V_bounds)
    _check_bounds(violations, "magnetic_field_T", config.magnetic_field_T, env.magnetic_field_T_bounds)
    _check_bounds(violations, "fluence_uJ_cm2", config.fluence_uJ_cm2, env.fluence_uJ_cm2_bounds)
    if config.collective_boson_rank_m < 0 or config.collective_boson_rank_m > 64:
        violations.append(
            f"collective_boson_rank_m={config.collective_boson_rank_m} outside low-rank [0, 64]"
        )

    return VetoVerdict.make(
        target=target,
        violations=violations,
        details={"material": env.material, "citations": list(env.primary_citations)},
    )


def _violates_ada_turing_pascal_c128_ban(tier: str, precision_policy: str) -> bool:
    if tier not in ADA_TURING_PASCAL_C64_ONLY_TIERS:
        return False
    low = precision_policy.strip().lower()
    # Allow explicit 'c64+f64_accum (full_grid_c128_banned)' descriptions while catching actual c128 policies
    cleaned = re.sub(r"(?:no|ban(?:ned)?|forbid(?:den)?)[_-]?(?:full[_-]?grid[_-]?)?(?:complex128|c128)", "", low)
    return ("complex128" in cleaned) or ("c128" in cleaned)


def audit_oracle_comparison_result(
    result: OracleComparisonResult,
    *,
    production_claim: bool = False,
    allow_monomer_zero_neck: bool = False,
    max_residual: float = HARD_CONSERVATION_RESIDUAL_MAX,
) -> VetoVerdict:
    """Audit ``@quantum-oracle``'s ``OracleComparisonResult`` for roofline, unitarity, & bounds."""
    violations: list[str] = []
    target = f"OracleComparisonResult({result.config.material}, tier={result.tier})"

    cfg_verdict = audit_column_config(
        result.config, allow_monomer_zero_neck=allow_monomer_zero_neck
    )
    violations.extend(cfg_verdict.violations)

    valid_tiers_ext = set(VALID_TIERS) | {"desktop-gtx1070-smoke"}
    if result.tier not in valid_tiers_ext:
        violations.append(f"Unsupported hardware tier {result.tier!r}; expected one of {VALID_TIERS}")

    if not isinstance(result.precision_policy, str) or not result.precision_policy.strip():
        violations.append("precision_policy must be a non-empty string")
    elif _violates_ada_turing_pascal_c128_ban(result.tier, result.precision_policy):
        violations.append(
            f"Roofline violation: full-grid complex128/c128 precision_policy={result.precision_policy!r} "
            f"is BANNED on Ada/Turing/Pascal tier {result.tier!r}"
        )

    if production_claim and result.tier not in PRODUCTION_COLAB_TIERS:
        violations.append(
            f"Provenance violation: tier={result.tier!r} (SMOKE_PREVIEW) cannot masquerade as a "
            f"production discovery claim; requires {sorted(PRODUCTION_COLAB_TIERS)}"
        )

    # Strict < 1e-10 conservation / unitarity / Hermiticity / Kirchhoff / monomer gates
    for res_name in (
        "unitarity_residual",
        "hermiticity_residual",
        "kirchhoff_current_residual",
        "monomer_limit_residual",
    ):
        rval = getattr(result, res_name)
        if isinstance(rval, bool) or not isinstance(rval, (int, float)) or not math.isfinite(float(rval)):
            violations.append(f"{res_name}={rval!r} must be finite")
        elif float(rval) < 0.0 or float(rval) >= max_residual:
            violations.append(
                f"Physics conservation gate failure: {res_name}={rval:.3e} (strictly < {max_residual:.1e} required)"
            )

    # Physical positivity / finiteness checks on observables
    for obs_name in (
        "quantum_conductance_G0",
        "quantum_j_dark_A_cm2",
        "quantum_fano_factor",
        "quantum_absorption_int",
        "classical_conductance_G0",
        "classical_j_dark_A_cm2",
        "classical_fano_factor",
        "classical_absorption_int",
        "conductance_ratio_q_over_c",
        "fano_divergence",
        "j_anomaly_score",
    ):
        oval = getattr(result, obs_name)
        if isinstance(oval, bool) or not isinstance(oval, (int, float)) or not math.isfinite(float(oval)):
            violations.append(f"Non-finite observable {obs_name}={oval!r}")

    if math.isfinite(result.quantum_conductance_G0) and result.quantum_conductance_G0 < -1.0e-12:
        violations.append(f"Negative quantum_conductance_G0={result.quantum_conductance_G0}")
    if math.isfinite(result.classical_conductance_G0) and result.classical_conductance_G0 < -1.0e-12:
        violations.append(f"Negative classical_conductance_G0={result.classical_conductance_G0}")
    if math.isfinite(result.quantum_fano_factor) and result.quantum_fano_factor < -1.0e-12:
        violations.append(f"Negative quantum_fano_factor={result.quantum_fano_factor}")

    extra = result.extra_observables or {}
    if "splr_cauchy_winding_count" in extra and extra["splr_cauchy_winding_count"] is not None:
        w_cnt = int(extra["splr_cauchy_winding_count"])
        expected_3n = 3 * int(result.config.nx) * int(result.config.ny) * int(result.config.lz)
        if w_cnt <= 0 or w_cnt != expected_3n:
            violations.append(
                f"Invalid or phase-aliased splr_cauchy_winding_count={w_cnt} (expected +{expected_3n})"
            )

    return VetoVerdict.make(
        target=target,
        violations=violations,
        details={"tier": result.tier, "j_anomaly_score": result.j_anomaly_score},
    )


def audit_colab_provenance_payload(
    payload: Mapping[str, Any],
    *,
    allow_smoke_preview: bool = False,
    max_cu_ceiling: float = HARD_STAGE1_CU_CEILING,
) -> VetoVerdict:
    """Audit ``@colab-runner`` ledger/provenance manifest for roofline, CU, and smoke-vs-prod hygiene."""
    violations: list[str] = []
    prov_tier = str(payload.get("provenance_tier", payload.get("tier", ""))).strip()
    target = f"ColabProvenance(tier={prov_tier or 'MISSING'})"

    if not prov_tier:
        violations.append("Missing provenance_tier / tier in provenance payload")
    elif not allow_smoke_preview and prov_tier not in PRODUCTION_COLAB_TIERS:
        violations.append(
            f"SMOKE_PREVIEW or non-production tier {prov_tier!r} rejected for production lock "
            f"(requires {sorted(PRODUCTION_COLAB_TIERS)})"
        )

    prec = str(payload.get("precision_policy", "")).strip()
    if prov_tier in ADA_TURING_PASCAL_C64_ONLY_TIERS and _violates_ada_turing_pascal_c128_ban(
        prov_tier, prec
    ):
        violations.append(
            f"Roofline violation: full-grid complex128 precision_policy={prec!r} banned on {prov_tier!r}"
        )

    sha = str(payload.get("sha256", payload.get("manifest_sha256", ""))).strip()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
        violations.append(f"Invalid or missing 64-hex SHA-256 digest: {sha!r}")

    cu_burn = payload.get("estimated_cu_burn", payload.get("cu_spent", 0.0))
    if isinstance(cu_burn, bool) or not isinstance(cu_burn, (int, float)) or not math.isfinite(float(cu_burn)):
        violations.append(f"Non-finite CU spend {cu_burn!r}")
    elif float(cu_burn) < 0.0 or float(cu_burn) > max_cu_ceiling:
        violations.append(
            f"Colab CU budget violation: estimated_cu_burn={cu_burn} exceeds Stage-1 ceiling {max_cu_ceiling}"
        )

    active_rem = payload.get("active_sessions_remaining", 0)
    if active_rem != 0:
        violations.append(
            f"Session leak violation: active_sessions_remaining={active_rem} (must be 0 after runtime.unassign/stop)"
        )

    max_res = payload.get("max_conservation_residual", 0.0)
    if isinstance(max_res, bool) or not isinstance(max_res, (int, float)) or not math.isfinite(float(max_res)):
        violations.append(f"Non-finite max_conservation_residual={max_res!r}")
    elif float(max_res) >= HARD_CONSERVATION_RESIDUAL_MAX:
        violations.append(
            f"max_conservation_residual={max_res:.3e} >= {HARD_CONSERVATION_RESIDUAL_MAX:.1e}"
        )

    if not allow_smoke_preview and prov_tier == "colab-a100":
        if not payload.get("c128_anchor_parity_verified", False):
            violations.append("colab-a100 production claim requires c128_anchor_parity_verified=True")

    return VetoVerdict.make(target=target, violations=violations)


def audit_pecunia_2025_detector_claim(
    claim: Mapping[str, Any],
    *,
    T_bg_K: float = 300.0,
) -> VetoVerdict:
    """Fail-closed Pecunia-2025 & exact 300 K Planck blackbody BLIP detector claim auditor."""
    violations: list[str] = []
    warnings: list[str] = []
    claim_id = str(claim.get("claim_id", "unnamed_detector_claim"))
    target = f"Pecunia2025DetectorClaim({claim_id})"

    required_tuple = (
        "temperature_K",
        "bias_V",
        "cutoff_um",
        "fov_deg",
        "modulation_freq_hz",
        "noise_bandwidth_hz",
        "device_area_cm2",
        "mode",
        "reported_d_star_jones",
    )
    missing = [k for k in required_tuple if claim.get(k) is None]
    if missing:
        violations.append(f"Pecunia-2025 incomplete_operating_tuple: missing {missing}")

    if claim.get("unmeasured_noise_psd_shortcut", False) or (
        claim.get("noise_measured_directly") is False
    ):
        violations.append(
            "Pecunia-2025 violation: unmeasured_noise_psd_shortcut (shot/Johnson-inferred D* without measured noise PSD)"
        )

    if claim.get("non_simultaneous_condition_splicing", False):
        violations.append(
            "Pecunia-2025 violation: non_simultaneous_condition_splicing across incompatible (T, V, f) operating points"
        )

    eqe = claim.get("eqe")
    has_gain = bool(claim.get("has_internal_gain", False))
    gain_factor = float(claim.get("gain_factor", 1.0) or 1.0)
    if eqe is not None:
        feqe = float(eqe)
        if feqe <= 0.0 or not math.isfinite(feqe):
            violations.append(f"Invalid EQE={eqe!r}")
        elif feqe > 1.0 and not has_gain:
            violations.append(
                f"Pecunia-2025 eqe_exceeds_unity_without_gain: EQE={feqe:.3f} > 1.0 without gain model"
            )
        elif has_gain and (feqe / max(gain_factor, 1.0)) > 1.0 + 1.0e-9:
            violations.append(
                f"Pecunia-2025 primary quantum efficiency after gain division ({feqe / max(gain_factor, 1.0):.3f}) > 1.0"
            )

    if not missing:
        cutoff_um = float(claim["cutoff_um"])
        fov_deg = float(claim["fov_deg"])
        mode = str(claim["mode"]).strip().lower()
        rep_dstar = float(claim["reported_d_star_jones"])
        sig_um = claim.get("signal_wavelength_um")
        primary_eta = 1.0
        if eqe is not None:
            primary_eta = min(1.0, float(eqe) / (max(gain_factor, 1.0) if has_gain else 1.0))
        try:
            dstar_blip_unity = compute_blip_detectivity_jones(
                cutoff_um=cutoff_um,
                T_bg_K=T_bg_K,
                fov_deg=fov_deg,
                quantum_efficiency=1.0,
                mode=mode,
                signal_wavelength_um=float(sig_um) if sig_um is not None else None,
            )
            dstar_blip_eta = compute_blip_detectivity_jones(
                cutoff_um=cutoff_um,
                T_bg_K=T_bg_K,
                fov_deg=fov_deg,
                quantum_efficiency=max(primary_eta, 1.0e-6),
                mode=mode,
                signal_wavelength_um=float(sig_um) if sig_um is not None else None,
            )
            if dstar_blip_unity is not None and rep_dstar > dstar_blip_unity * (1.0 + 1.0e-9):
                violations.append(
                    f"Pecunia-2025 super-BLIP violation: reported D*={rep_dstar:.3e} Jones exceeds "
                    f"unity-QE BLIP ceiling {dstar_blip_unity:.3e} Jones"
                )
            elif dstar_blip_eta is not None and rep_dstar > dstar_blip_eta * (1.0 + 1.0e-9):
                violations.append(
                    f"Pecunia-2025 thin-film super-BLIP violation: reported D*={rep_dstar:.3e} Jones "
                    f"exceeds primary-EQE ({primary_eta:.3f}) BLIP ceiling {dstar_blip_eta:.3e} Jones"
                )
        except ValueError as exc:
            violations.append(str(exc))

    return VetoVerdict.make(target=target, violations=violations, warnings=warnings)


_DIRT_AUDIT_ALIASES: dict[str, tuple[str, tuple[float, float]]] = {
    **{k: (k, v) for k, v in ADMISSIBLE_DIRT_BOUNDS.items()},
    "rho_shunt_per_um2": ("rho_shunt_um2", ADMISSIBLE_DIRT_BOUNDS["rho_shunt_um2"]),
    "g_shunt_single_S": ("g_pinhole_S", ADMISSIBLE_DIRT_BOUNDS["g_pinhole_S"]),
    "trap_energy_offset_eV": ("trap_energy_offset_eV", (0.030, 0.450)),
    "hooge_alpha_1f": ("hooge_alpha_1f", (1.0e-6, 1.0e2)),
    "ligand_corner_freq_hz": ("ligand_corner_freq_hz", (1.0e-2, 1.0e5)),
    "mesa_area_um2": ("mesa_area_um2", (25.0, 40000.0)),
}


def audit_minimax_certificate(
    cert: MinimaxProtocolCertificate,
    *,
    require_3sigma_pass: bool = True,
    require_full_preregistered_box: bool = False,
    detector_claim: Mapping[str, Any] | None = None,
) -> VetoVerdict:
    """Fail-closed auditor for ``@minimax-critic``'s ``MinimaxProtocolCertificate``."""
    violations: list[str] = []
    warnings: list[str] = []
    target = f"MinimaxProtocolCertificate({cert.protocol_id}, anomaly={cert.target_anomaly_id})"

    if not cert.zero_posthoc_fit_verified:
        violations.append("zero_posthoc_fit_verified is False (post-hoc dirt fitting is strictly banned)")

    if not cert.admissible_dirt_bounds:
        violations.append("admissible_dirt_bounds cannot be empty")

    for k, box in cert.admissible_dirt_bounds.items():
        if k not in _DIRT_AUDIT_ALIASES:
            violations.append(
                f"Unregistered dirt parameter {k!r}; allowed pre-registered A_phys keys: "
                f"{tuple(ADMISSIBLE_DIRT_BOUNDS)}"
            )
            continue
        if not isinstance(box, (tuple, list)) or len(box) != 2:
            violations.append(f"Invalid bounds tuple for {k!r}: {box!r}")
            continue
        lo, hi = float(box[0]), float(box[1])
        _, (ref_lo, ref_hi) = _DIRT_AUDIT_ALIASES[k]
        if lo > hi or not (math.isfinite(lo) and math.isfinite(hi)):
            violations.append(f"Invalid non-monotonic/non-finite bounds for {k!r}: ({lo}, {hi})")
            continue
        # Out-of-envelope dirt bounds are VETOed
        if lo < ref_lo - 1.0e-12 * max(1.0, abs(ref_lo)) or hi > ref_hi + 1.0e-12 * max(1.0, abs(ref_hi)):
            violations.append(
                f"Dirt box for {k!r}=({lo}, {hi}) exceeds pre-registered A_phys=({ref_lo}, {ref_hi})"
            )
        # Artificially shrinking A_phys makes min_{A1,A2} larger (reward hacking!)
        if require_full_preregistered_box and (
            lo > ref_lo + 1.0e-9 * max(1.0, abs(ref_lo))
            or hi < ref_hi - 1.0e-9 * max(1.0, abs(ref_hi))
        ):
            violations.append(
                f"Reward-hacking box shrinkage on {k!r}: ({lo}, {hi}) narrower than pre-registered ({ref_lo}, {ref_hi})"
            )

    for label, dirt_point in (("worst_case_dirt_a1", cert.worst_case_dirt_a1), ("worst_case_dirt_a2", cert.worst_case_dirt_a2)):
        if not dirt_point:
            violations.append(f"{label} cannot be empty")
            continue
        for k, val in dirt_point.items():
            if k not in _DIRT_AUDIT_ALIASES:
                violations.append(f"Unregistered dirt key {k!r} in {label}")
                continue
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                violations.append(f"Non-finite {label}[{k!r}]={val!r}")
                continue
            fval = float(val)
            _, (ref_lo, ref_hi) = _DIRT_AUDIT_ALIASES[k]
            box_lo, box_hi = cert.admissible_dirt_bounds.get(k, (ref_lo, ref_hi))
            tol = 1.0e-9 * max(1.0, abs(ref_hi))
            if fval < max(box_lo, ref_lo) - tol or fval > min(box_hi, ref_hi) + tol:
                violations.append(
                    f"{label}[{k!r}]={fval} lies outside pre-registered A_phys [{ref_lo}, {ref_hi}]"
                )

    # Check sigma_meas realism and arithmetic consistency
    for fname in ("delta_sep", "sigma_meas", "sep_over_sigma"):
        v = getattr(cert, fname)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            violations.append(f"Non-finite {fname}={v!r}")

    if math.isfinite(cert.sigma_meas) and cert.sigma_meas <= 0.0:
        violations.append(f"sigma_meas must be > 0, got {cert.sigma_meas}")
    elif cert.protocol_id in PROTOCOL_SIGMA_MEAS:
        min_sigma = PROTOCOL_SIGMA_MEAS[cert.protocol_id]
        if cert.sigma_meas < min_sigma - 1.0e-9:
            violations.append(
                f"Unrealistic lab noise floor deflation: sigma_meas={cert.sigma_meas} < "
                f"literature floor {min_sigma} for protocol {cert.protocol_id!r}"
            )

    if math.isfinite(cert.delta_sep) and cert.delta_sep < 0.0:
        violations.append(f"delta_sep cannot be negative, got {cert.delta_sep}")

    if (
        math.isfinite(cert.delta_sep)
        and math.isfinite(cert.sigma_meas)
        and cert.sigma_meas > 0.0
        and math.isfinite(cert.sep_over_sigma)
    ):
        expected_ratio = cert.delta_sep / cert.sigma_meas
        if abs(expected_ratio - cert.sep_over_sigma) > 1.0e-4 * max(1.0, expected_ratio):
            violations.append(
                f"sep_over_sigma={cert.sep_over_sigma} disagrees with delta_sep/sigma_meas={expected_ratio}"
            )
        expected_gate = expected_ratio > 3.0
        if cert.passed_3sigma_gate != expected_gate:
            violations.append(
                f"passed_3sigma_gate={cert.passed_3sigma_gate} inconsistent with sep_over_sigma={expected_ratio:.3f}"
            )
        if require_3sigma_pass and not expected_gate:
            violations.append(
                f"Minimax 3-sigma discrimination gate NOT met: sep_over_sigma={expected_ratio:.3f} <= 3.0"
            )

    if detector_claim is not None:
        det_verdict = audit_pecunia_2025_detector_claim(detector_claim)
        violations.extend(det_verdict.violations)

    embargo_check = scan_embargo_and_quarantine_text(
        f"{cert.protocol_id}\n{cert.target_anomaly_id}\n{cert.competing_hypothesis_l1}\n"
        f"{cert.competing_hypothesis_l2}\n{cert.falsification_notes}",
        source_label=target,
    )
    violations.extend(embargo_check.violations)

    return VetoVerdict.make(
        target=target,
        violations=violations,
        warnings=warnings,
        details={"sep_over_sigma": cert.sep_over_sigma, "passed_3sigma_gate": cert.passed_3sigma_gate},
    )


def audit_rag_citations_quarantine(
    records: Sequence[Mapping[str, Any]],
    *,
    min_q_hat: float = MIN_RAG_Q_HAT,
) -> VetoVerdict:
    """Enforce ``min_q_hat >= 0.5`` and zero quarantine tags across RAG/literature citations."""
    violations: list[str] = []
    for idx, rec in enumerate(records):
        label = str(rec.get("doc_id", rec.get("key", f"record_{idx}")))
        q_hat = rec.get("q_hat", 1.0)
        q_tag = str(rec.get("quarantine_tag", "") or "").strip()
        if isinstance(q_hat, bool) or not isinstance(q_hat, (int, float)) or float(q_hat) < min_q_hat:
            violations.append(
                f"Quarantine floor violation on {label!r}: q_hat={q_hat!r} < min_q_hat={min_q_hat}"
            )
        if q_tag:
            violations.append(f"Quarantined source {label!r} carries quarantine_tag={q_tag!r}")
    return VetoVerdict.make(target="RAGCitationQuarantineAudit", violations=violations)


def scan_embargo_and_quarantine_text(
    text: str,
    *,
    source_label: str = "inline_text",
) -> VetoVerdict:
    """Scan a string for any mention of embargoed sibling project IDs or quarantined markers."""
    violations: list[str] = []
    for label, pat in COMPILED_EMBARGO_PATTERNS:
        match = pat.search(text)
        if match is not None:
            violations.append(
                f"Embargo/quarantine leak [{label}] in {source_label}: matched {match.group(0)!r}"
            )
    return VetoVerdict.make(target=f"EmbargoScan({source_label})", violations=violations)


def _notebook_text(text: str) -> str:
    """Exclude only PNG MIME data in cell outputs; retain code, prose and text outputs."""
    try:
        notebook = json.loads(text)
        for cell in notebook.get("cells", []):
            if isinstance(cell.get("source"), list):
                cell["source"] = "".join(cell["source"])
            for output in cell.get("outputs", []):
                output.get("data", {}).pop("image/png", None)
    except (ValueError, TypeError, AttributeError):
        return text  # Scan malformed notebooks verbatim rather than skipping them.
    # Scan decoded values: JSON escapes (notably a preceding \n) can
    # otherwise turn the start of a line into the middle of a word.
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)

    return "\n".join(strings(notebook))


def scan_embargo_and_quarantine_tree(
    root: str | Path,
    *,
    extensions: frozenset[str] = frozenset(
        {".py", ".md", ".json", ".yaml", ".yml", ".toml", ".tex", ".bib", ".ipynb", ".sh",
         ".js", ".jsx", ".html", ".css", ".svg", ".txt", ".tsv", ".csv", ".cff", ".ps1"}
    ),
) -> VetoVerdict:
    """Recursively scan a directory or file tree for embargoed sibling project & quarantine leaks."""
    p_root = Path(root)
    violations: list[str] = []
    if not p_root.exists():
        return VetoVerdict.make(
            target=f"EmbargoTreeScan({p_root})",
            violations=[f"Scan root does not exist: {p_root}"],
        )

    files = [p_root] if p_root.is_file() else sorted(p for p in p_root.rglob("*") if p.is_file())
    scanned_count = 0
    for fp in files:
        if any(part in {".git", "__pycache__", ".pytest_cache", ".venv"} for part in fp.parts):
            continue
        # Check names too, including binary render assets, but never scan image bytes.
        name = str(fp.relative_to(p_root)) if fp != p_root else fp.name
        violations.extend(scan_embargo_and_quarantine_text(name, source_label=str(fp)).violations)
        if fp.suffix.lower() not in extensions:
            continue
        scanned_count += 1
        txt = fp.read_text(encoding="utf-8", errors="replace")
        if fp.suffix.lower() == ".ipynb":
            txt = _notebook_text(txt)
        res = scan_embargo_and_quarantine_text(txt, source_label=str(fp))
        violations.extend(res.violations)

    return VetoVerdict.make(
        target=f"EmbargoTreeScan({p_root})",
        violations=violations,
        details={"scanned_file_count": scanned_count},
    )


def audit_campaign_report(
    report: Mapping[str, Any],
    *,
    production_claim: bool = False,
) -> dict[str, Any]:
    """End-to-end Stage-1 audit hook consumed by ``scripts/run_neoai_campaign.py``."""
    import json

    violations: list[str] = []
    tier = str(report.get("tier", ""))
    prov_tier = str(report.get("provenance_tier", ""))

    prec_audit = report.get("precision_audit", {}) or {}
    if prec_audit.get("full_grid_c128_used_on_low_fp64_gpu", False):
        violations.append("precision_audit reports full_grid_c128_used_on_low_fp64_gpu=True")
    prec_policy = str(prec_audit.get("precision_policy", ""))
    if tier in ADA_TURING_PASCAL_C64_ONLY_TIERS and _violates_ada_turing_pascal_c128_ban(
        tier, prec_policy
    ):
        violations.append(f"Roofline violation on tier={tier!r}: precision_policy={prec_policy!r}")

    if production_claim and prov_tier not in PRODUCTION_COLAB_TIERS:
        violations.append(
            f"SMOKE_PREVIEW provenance_tier={prov_tier!r} rejected for production_claim=True"
        )

    gates = report.get("physics_gates", {}) or {}
    for gkey in (
        "max_unitarity_residual",
        "max_hermiticity_residual",
        "max_kirchhoff_residual",
        "max_monomer_residual",
    ):
        if gkey in gates:
            gval = float(gates[gkey])
            if not math.isfinite(gval) or gval < 0.0 or gval >= HARD_CONSERVATION_RESIDUAL_MAX:
                violations.append(
                    f"Campaign physics gate {gkey}={gval:.3e} >= {HARD_CONSERVATION_RESIDUAL_MAX:.1e}"
                )

    path_a = report.get("path_a", {}) or {}
    top_anoms = path_a.get("top_anomalies", []) or []
    n_anom_audited = 0
    for item in top_anoms:
        if isinstance(item, Mapping) and "config" in item and isinstance(item["config"], Mapping):
            try:
                cfg_fields = set(ColumnDisorderConfig.__dataclass_fields__.keys())
                cfg = ColumnDisorderConfig(
                    **{k: v for k, v in item["config"].items() if k in cfg_fields}
                )
                cv = audit_column_config(cfg)
                violations.extend(cv.violations)
                ex_item = item.get("extra_observables", {}) or {}
                if "splr_cauchy_winding_count" in ex_item and ex_item["splr_cauchy_winding_count"] is not None:
                    w_item = int(ex_item["splr_cauchy_winding_count"])
                    exp_3n = 3 * int(cfg.nx) * int(cfg.ny) * int(cfg.lz)
                    if w_item <= 0 or w_item != exp_3n:
                        violations.append(
                            f"Top anomaly Cauchy winding failure: splr_cauchy_winding_count={w_item} != +{exp_3n}"
                        )
                n_anom_audited += 1
            except Exception as exc:
                violations.append(f"Invalid top_anomaly ColumnDisorderConfig: {exc}")

    # Fail-closed OOD predictive gates (R^2 >= 0.50 and median_rel_err <= 0.50) enforced on campaign reports
    enforce_ood = bool(production_claim or not bool(report.get("is_smoke_tier", False)) or report.get("rare_event_tail_campaign"))
    mdl_laws_raw = path_a.get("mdl_laws", []) or []
    if isinstance(mdl_laws_raw, Mapping):
        mdl_laws_iter = list(mdl_laws_raw.values())
    else:
        mdl_laws_iter = list(mdl_laws_raw)
    n_laws_audited = 0
    for lraw in mdl_laws_iter:
        if isinstance(lraw, BarePrimitiveMDLLaw):
            lv = audit_mdl_law(lraw, require_ood_predictive=enforce_ood)
            violations.extend(lv.violations)
            n_laws_audited += 1
        elif isinstance(lraw, Mapping) and "expression_str" in lraw:
            try:
                lfields = set(BarePrimitiveMDLLaw.__dataclass_fields__.keys())
                law_obj = BarePrimitiveMDLLaw(**{k: v for k, v in lraw.items() if k in lfields})
                lv = audit_mdl_law(law_obj, require_ood_predictive=enforce_ood)
                violations.extend(lv.violations)
                n_laws_audited += 1
            except Exception as exc:
                violations.append(f"Invalid BarePrimitiveMDLLaw record: {exc}")

    # Audit rare-event mesa upscaling table consistency (batched screen vs AMS summary parity)
    tail_camp = report.get("rare_event_tail_campaign", {}) or {}
    if isinstance(tail_camp, Mapping):
        screens_by_id: dict[str, Mapping[str, Any]] = {}
        for srec in tail_camp.get("batched_regime_screens", []) or []:
            if isinstance(srec, Mapping) and "regime_id" in srec:
                rid = str(srec["regime_id"])
                screens_by_id[rid] = srec
                u_s = srec.get("mesa_upscaling_verdict", {}) or {}
                pr_s = float(u_s.get("parallel_mesa_gq_over_gc", srec.get("parallel_mesa_gq_over_gc", 1.0)))
                if u_s.get("classification") == "CASE_I_MACROSCOPIC_MESA_DOMINANT" and pr_s < 1.25:
                    violations.append(
                        f"Mesa averaging contradiction on {rid!r}: stamped CASE_I_MACROSCOPIC_MESA_DOMINANT "
                        f"with parallel_mesa_gq_over_gc={pr_s:.4g} < 1.25"
                    )
        for arec in tail_camp.get("ams_splitting_harvests", []) or []:
            if isinstance(arec, Mapping) and "regime_id" in arec:
                rid = str(arec["regime_id"])
                u_a = arec.get("mesa_upscaling_verdict", {}) or {}
                pr_a = float(u_a.get("parallel_mesa_gq_over_gc", 1.0))
                if u_a.get("classification") == "CASE_I_MACROSCOPIC_MESA_DOMINANT" and pr_a < 1.25:
                    violations.append(
                        f"AMS mesa contradiction on {rid!r}: stamped CASE_I_MACROSCOPIC_MESA_DOMINANT "
                        f"with parallel_mesa_gq_over_gc={pr_a:.4g} < 1.25"
                    )
                if rid in screens_by_id:
                    s_match = screens_by_id[rid]
                    u_s = s_match.get("mesa_upscaling_verdict", {}) or {}
                    pr_s = float(u_s.get("parallel_mesa_gq_over_gc", s_match.get("parallel_mesa_gq_over_gc", 1.0)))
                    if abs(pr_a - pr_s) > 1.0e-6 * max(abs(pr_s), 1.0):
                        violations.append(
                            f"Table mismatch between batched screen and AMS harvest on {rid!r}: "
                            f"parallel_mesa_gq_over_gc {pr_s:.6g} vs {pr_a:.6g}"
                        )

    path_b = report.get("path_b", {}) or {}
    certs_raw = path_b.get("certificates", []) if isinstance(path_b, Mapping) else []
    if isinstance(certs_raw, Mapping):
        certs_iter = list(certs_raw.values())
    else:
        certs_iter = list(certs_raw or [])
    n_certs_audited = 0
    for craw in certs_iter:
        if isinstance(craw, MinimaxProtocolCertificate):
            mv = audit_minimax_certificate(craw, require_3sigma_pass=False)
            violations.extend(mv.violations)
            n_certs_audited += 1
        elif isinstance(craw, Mapping) and "protocol_id" in craw and "admissible_dirt_bounds" in craw:
            try:
                cfields = set(MinimaxProtocolCertificate.__dataclass_fields__.keys())
                cdict = {k: v for k, v in craw.items() if k in cfields}
                cdict["admissible_dirt_bounds"] = {
                    str(dk): (float(dv[0]), float(dv[1]))
                    for dk, dv in cdict["admissible_dirt_bounds"].items()
                }
                cert_obj = MinimaxProtocolCertificate(**cdict)
                mv = audit_minimax_certificate(cert_obj, require_3sigma_pass=False)
                violations.extend(mv.violations)
                n_certs_audited += 1
            except Exception as exc:
                violations.append(f"Invalid MinimaxProtocolCertificate record: {exc}")

    emb = scan_embargo_and_quarantine_text(
        json.dumps(report, default=str), source_label="campaign_report_payload"
    )
    violations.extend(emb.violations)

    verdict = VetoVerdict.make(
        target=f"CampaignReport(tier={tier})",
        violations=violations,
        details={
            "n_anomalies_audited": n_anom_audited,
            "n_mdl_laws_audited": n_laws_audited,
            "n_minimax_certs_audited": n_certs_audited,
        },
    )
    return verdict.to_dict()


run_full_stage1_audit = audit_campaign_report
