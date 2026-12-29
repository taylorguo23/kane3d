"""Canonical shared data contracts for the discovery pipeline.

Modules may extend these dataclasses with optional defaulted fields, while keeping
existing field names stable for cross-module interoperability.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


VALID_TIERS: tuple[str, ...] = (
    "cpu-ci",
    "local-rtx4060-smoke",
    "colab-t4",
    "colab-l4",
    "colab-a100",
)

BANNED_AST_MACROS: tuple[str, ...] = (
    "weibull_series_shift",
    "weibull",
    "percolation_blend",
    "percolation",
    "resonant_bridge",
    "landauer_macro",
    "arrhenius_fit",
    "beer_lambert_macro",
)

ALLOWED_BARE_PRIMITIVES: tuple[str, ...] = (
    "add",
    "sub",
    "mul",
    "div",
    "exp",
    "log",
    "sqrt",
    "abs",
    "max",
    "min",
    "mean",
    "var",
    "quantile",
    "scale_step",
)


@dataclass(frozen=True)
class ColumnDisorderConfig:
    """Deterministic mesoscopic CQD column/array realization config."""

    material: str  # e.g., "HgTe", "PbSe", "PbS", "CsPbBr3"
    nx: int
    ny: int
    lz: int  # L_z <= 20 for Path A column transport
    dot_diameter_nm: float
    neck_ratio: float  # d_neck / D in [0.30, 0.72]
    sigma_e_eV: float  # Anderson site/size disorder
    p_intact: float  # intact neck bond fraction
    throat_trap_fraction: float = 0.0
    throat_trap_energy_eV: float = 0.0
    unpassivated_surface_fraction: float = 0.0
    biplane_step_parity: int = 0  # 0 even, 1 odd step/misorientation parity
    temperature_K: float = 77.0
    fermi_energy_eV: float = 0.0
    bias_V: float = 0.05
    magnetic_field_T: float = 0.0
    fluence_uJ_cm2: float = 1.0
    polaron_reorg_eV: float = 0.0
    collective_boson_rank_m: int = 0
    seed: int = 0
    card_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OracleComparisonResult:
    """Matched output of Exact Quantum Oracle Q vs Classical Baseline Oracle C."""

    config: ColumnDisorderConfig
    tier: str
    precision_policy: str
    # Quantum observables (Oracle Q)
    quantum_conductance_G0: float
    quantum_j_dark_A_cm2: float
    quantum_fano_factor: float
    quantum_absorption_int: float
    # Classical observables (Oracle C)
    classical_conductance_G0: float
    classical_j_dark_A_cm2: float
    classical_fano_factor: float
    classical_absorption_int: float
    # Anomaly metrics
    conductance_ratio_q_over_c: float
    fano_divergence: float
    j_anomaly_score: float
    # Dimensionless stiff-manifold coordinates (Section 3.1)
    stiff_pi: dict[str, float] = field(default_factory=dict)
    # Conservation / unitarity / invariant residuals (< 1e-10 required)
    unitarity_residual: float = 0.0
    hermiticity_residual: float = 0.0
    kirchhoff_current_residual: float = 0.0
    monomer_limit_residual: float = 0.0
    extra_observables: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BarePrimitiveMDLLaw:
    """Dimensionally typed bare-primitive MDL law distilled from Path A anomalies."""

    law_id: str
    zone: str  # "A1", "A2", "A3", "A4"
    target_observable: str
    expression_str: str
    ast_primitives_used: list[str]
    primitive_count: int  # <= 15 required for Stage-1 MVP
    output_dimension: str  # "[1]", "[E]", "[L]", "[T]"
    ast_bits: float
    error_bits: float
    total_mdl_bits: float
    train_r2_log: float | None
    ood_holdout_r2_log: float | None
    ood_median_rel_err: float | None
    multiscale_closure_residual: float  # |R_{b^2} - R_b o R_b|
    breakdown_boundaries: list[str] = field(default_factory=list)
    macro_free_verified: bool = False
    sampling_audit: dict[str, Any] = field(default_factory=dict)
    predictive_audit: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MinimaxProtocolCertificate:
    """Path B adversarial dirt-canceling experimental protocol certificate."""

    protocol_id: str  # "B1_B2_combined", "B1_weibull_mesa", "B2_conjugate_pixel", "B3_fluence"
    target_anomaly_id: str
    competing_hypothesis_l1: str
    competing_hypothesis_l2: str
    admissible_dirt_bounds: dict[str, tuple[float, float]]
    worst_case_dirt_a1: dict[str, float]
    worst_case_dirt_a2: dict[str, float]
    delta_sep: float
    sigma_meas: float
    sep_over_sigma: float  # > 3.0 required for Stage-1 MVP
    passed_3sigma_gate: bool
    zero_posthoc_fit_verified: bool
    falsification_notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
