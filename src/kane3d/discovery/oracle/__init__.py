"""Path A Deterministic Quantum-vs.-Classical Comparator (Oracle Q vs. Oracle C)."""

from __future__ import annotations

from kane3d.discovery.oracle.batched_tail import (
    batched_column_tail_screen,
    compute_mesa_upscaling_verdict,
    evaluate_zone_a0_bulk_pbs_control,
    run_ams_rare_event_splitting,
)
from kane3d.discovery.oracle.comparator import (
    G0_CONDUCTANCE_SI,
    SUPPORTED_ORACLE_MATERIALS,
    OracleComparator,
    QuantumClassicalComparator,
    batch_compare_quantum_classical,
    canonicalize_oracle_material,
    certify_c64_vs_c128_anchor,
    column_config_to_realized_crystal_spec,
    compare_quantum_classical,
    compute_auger_phase_space_index,
    compute_conjugate_observables_sweep,
    compute_intrinsic_phonon_and_defect_scattering,
    deterministic_realization_rng,
    disorder_vector_dimension,
    evaluate_oracle_comparison,
    realized_crystal_spec_to_column_config,
)
from kane3d.discovery.oracle.precision_gates import (
    ADA_TURING_PASCAL_TIERS,
    C128_ANCHOR_TIERS,
    GATE_TOLERANCE,
    SMOKE_PREVIEW_TIERS,
    PrecisionPolicyViolationError,
    TierPrecisionPolicy,
    compute_block_chain_hermiticity_residual,
    compute_kirchhoff_residual,
    compute_matrix_hermiticity_residual,
    compute_unitarity_residual,
    enforce_grid_array_precision,
    evaluate_splr_determinant_and_cauchy_winding,
    resolve_oracle_precision_policy,
    verify_all_oracle_gates,
)

from .reciprocal import ReciprocalColumn, ScatteringRetry, Spectrum
from .coherent import CoherentReference, integrate_coherent
from .probe_paths import ProbePaths, classify_probe_paths, column_probe_paths
from .thermal import ThermalResult, ThermalSettings, integrate_reciprocal
from .valleys import ValleyControls, valley_bond_operator

from .contact_bound import compute as compute_contact_bounds
from .energy_response import derivative as energy_response_derivative
from .contact_filters import common_filter, terminal_blocks

__all__ = [
    "compute_contact_bounds",
    "energy_response_derivative",
    "common_filter",
    "terminal_blocks",
    "ReciprocalColumn",
    "CoherentReference",
    "ProbePaths",
    "classify_probe_paths",
    "column_probe_paths",
    "integrate_coherent",
    "ScatteringRetry",
    "Spectrum",
    "ThermalResult",
    "ThermalSettings",
    "ValleyControls",
    "integrate_reciprocal",
    "valley_bond_operator",
    "ADA_TURING_PASCAL_TIERS",
    "C128_ANCHOR_TIERS",
    "G0_CONDUCTANCE_SI",
    "GATE_TOLERANCE",
    "OracleComparator",
    "PrecisionPolicyViolationError",
    "QuantumClassicalComparator",
    "SMOKE_PREVIEW_TIERS",
    "SUPPORTED_ORACLE_MATERIALS",
    "TierPrecisionPolicy",
    "batch_compare_quantum_classical",
    "batched_column_tail_screen",
    "canonicalize_oracle_material",
    "certify_c64_vs_c128_anchor",
    "column_config_to_realized_crystal_spec",
    "compare_quantum_classical",
    "compute_auger_phase_space_index",
    "compute_block_chain_hermiticity_residual",
    "compute_conjugate_observables_sweep",
    "compute_intrinsic_phonon_and_defect_scattering",
    "compute_kirchhoff_residual",
    "compute_matrix_hermiticity_residual",
    "compute_mesa_upscaling_verdict",
    "compute_unitarity_residual",
    "deterministic_realization_rng",
    "disorder_vector_dimension",
    "enforce_grid_array_precision",
    "evaluate_oracle_comparison",
    "evaluate_splr_determinant_and_cauchy_winding",
    "evaluate_zone_a0_bulk_pbs_control",
    "realized_crystal_spec_to_column_config",
    "resolve_oracle_precision_policy",
    "run_ams_rare_event_splitting",
    "verify_all_oracle_gates",
]
