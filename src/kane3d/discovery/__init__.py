"""kane3d.discovery: Zero-fit quantum-vs-classical mesoscopic anomaly discovery (Path A),
macro-free bare-primitive MDL distillation, minimax dirty-film falsification protocols (Path B),
and multi-physics CQD superlattice dynamics (Q1..Q7, Q10 + 3D slab crossover).
"""

from __future__ import annotations

from kane3d.discovery.dynamics import (
    CHAMPION_BARE_MDL_LAWS,
    evaluate_3d_transverse_slab_crossover,
    evaluate_champion_mdl_law,
    get_canonical_discovery_configs,
    simulate_q1_auger_phase_space_blockade,
    simulate_q2_hgte_meg_solid_survival,
    simulate_q3_q6_superlattice_phonons_and_cooling,
    simulate_q4_dyadic_polaronic_superabsorption,
    simulate_q5_floquet_topological_switching,
    simulate_q7_ligand_telegraph_1f_noise,
    simulate_q10_ferroelectric_domain_wall_conveyor,
)
from kane3d.discovery.minimax import (
    AnomalyAdversarialReport,
    DirtParameters,
    MinimaxOptimizationBudget,
    challenge_oracle_anomaly,
    run_blind_5wafer_benchmark,
)
from kane3d.discovery.oracle import (
    OracleComparator,
    QuantumClassicalComparator,
    batched_column_tail_screen,
    certify_c64_vs_c128_anchor,
    evaluate_oracle_comparison,
    evaluate_zone_a0_bulk_pbs_control,
    run_ams_rare_event_splitting,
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

__all__ = [
    "ALLOWED_BARE_PRIMITIVES",
    "AnomalyAdversarialReport",
    "BANNED_AST_MACROS",
    "BarePrimitiveMDLLaw",
    "CHAMPION_BARE_MDL_LAWS",
    "ColumnDisorderConfig",
    "DirtParameters",
    "MinimaxOptimizationBudget",
    "MinimaxProtocolCertificate",
    "OracleComparator",
    "OracleComparisonResult",
    "QuantumClassicalComparator",
    "VALID_TIERS",
    "batched_column_tail_screen",
    "certify_c64_vs_c128_anchor",
    "challenge_oracle_anomaly",
    "evaluate_3d_transverse_slab_crossover",
    "evaluate_champion_mdl_law",
    "evaluate_oracle_comparison",
    "evaluate_zone_a0_bulk_pbs_control",
    "get_canonical_discovery_configs",
    "run_ams_rare_event_splitting",
    "run_blind_5wafer_benchmark",
    "simulate_q10_ferroelectric_domain_wall_conveyor",
    "simulate_q1_auger_phase_space_blockade",
    "simulate_q2_hgte_meg_solid_survival",
    "simulate_q3_q6_superlattice_phonons_and_cooling",
    "simulate_q4_dyadic_polaronic_superabsorption",
    "simulate_q5_floquet_topological_switching",
    "simulate_q7_ligand_telegraph_1f_noise",
]
