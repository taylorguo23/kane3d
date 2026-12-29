"""kane3d v2.3 device and collective-physics validation suite.

Provides zero-upstream-mutation drop-in validation runners for:
1. Case 1: HgTe QDSL FET dense gating/Fermi sweeps and defect/coherence crossovers.
2. Case 2: Rocksalt PbS QDSL temperature-dependent electronic and transport crossovers.
3. Case 3: Cubic Pm-3m halide perovskite QDSL superfluorescence, superabsorption,
   and structural-quality / lattice-design correlations.
"""

from .tier_router import TierConfig, resolve_tier_config, probe_runtime_hardware
from .checkpoint_io import AtomicSweepCheckpoint, write_manifest_sha256, verify_manifest_sha256
from .case1_hgte_fet_coherence import run_case1_hgte_fet_suite
from .case2_pbs_thermal_crossover import run_case2_pbs_thermal_suite
from .case3_perovskite_collective_optics import run_case3_perovskite_collective_suite

__all__ = [
    "TierConfig",
    "resolve_tier_config",
    "probe_runtime_hardware",
    "AtomicSweepCheckpoint",
    "write_manifest_sha256",
    "verify_manifest_sha256",
    "run_case1_hgte_fet_suite",
    "run_case2_pbs_thermal_suite",
    "run_case3_perovskite_collective_suite",
]
