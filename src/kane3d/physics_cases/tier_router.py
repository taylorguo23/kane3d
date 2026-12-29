"""Hardware roofline tier router and precision guard for Linux desktop & Colab GPUs."""

from __future__ import annotations

import dataclasses
from typing import Dict, Literal

from ._compat import RuntimeDeviceProfile, probe_device_compat

TierName = Literal[
    "cpu-ci",
    "desktop-gtx1070-smoke",
    "colab-t4",
    "colab-l4",
    "colab-a100",
]


@dataclasses.dataclass(frozen=True)
class TierConfig:
    """Hardware-calibrated scale and precision envelope for each execution tier."""

    tier: TierName
    is_smoke_tier: bool
    safe_vram_gib: float
    stencil_dtype: str
    allow_full_grid_c128: bool
    # Case 1 scales
    case1_a2_n_box: int
    case1_a2_n_dots_axis: int
    case1_a2_n_hutchpp: int
    case1_b_grid: tuple[int, int, int]
    case1_b_n_vg: int
    # Case 2 scales
    case2_qd_diameters_nm: tuple[float, ...]
    case2_s2_irred_k_cap: int
    case2_s3_n_box: int
    case2_n_temps: int
    # Case 3 scales
    case3_atomistic_cube_uc: tuple[int, ...]
    case3_cumulant_max_nqd: int
    case3_dtwa_max_nqd: int
    case3_dtwa_trajectories: int


TIER_CONFIGS: Dict[str, TierConfig] = {
    "cpu-ci": TierConfig(
        tier="cpu-ci",
        is_smoke_tier=True,
        safe_vram_gib=2.0,
        stencil_dtype="c64",
        allow_full_grid_c128=False,
        case1_a2_n_box=8,
        case1_a2_n_dots_axis=2,
        case1_a2_n_hutchpp=12,
        case1_b_grid=(4, 4, 4),
        case1_b_n_vg=31,
        case2_qd_diameters_nm=(2.5, 4.2, 6.5),
        case2_s2_irred_k_cap=8,
        case2_s3_n_box=8,
        case2_n_temps=13,
        case3_atomistic_cube_uc=(3, 4),
        case3_cumulant_max_nqd=27,
        case3_dtwa_max_nqd=64,
        case3_dtwa_trajectories=24,
    ),
    "desktop-gtx1070-smoke": TierConfig(
        tier="desktop-gtx1070-smoke",
        is_smoke_tier=True,
        safe_vram_gib=6.20,
        stencil_dtype="c64",
        allow_full_grid_c128=False,  # Pascal SM 6.1 has 1:32 FP64 ratio; full-grid c128 banned
        case1_a2_n_box=16,
        case1_a2_n_dots_axis=2,
        case1_a2_n_hutchpp=18,
        case1_b_grid=(12, 12, 6),
        case1_b_n_vg=41,
        case2_qd_diameters_nm=(2.5, 3.5, 4.5, 6.0),
        case2_s2_irred_k_cap=20,
        case2_s3_n_box=32,
        case2_n_temps=13,
        case3_atomistic_cube_uc=(3, 5, 7),
        case3_cumulant_max_nqd=125,
        case3_dtwa_max_nqd=1000,
        case3_dtwa_trajectories=128,
    ),
    "colab-t4": TierConfig(
        tier="colab-t4",
        is_smoke_tier=False,
        safe_vram_gib=12.80,
        stencil_dtype="c64",
        allow_full_grid_c128=False,  # Turing SM 7.5 has 1:32 FP64 ratio
        case1_a2_n_box=24,
        case1_a2_n_dots_axis=3,
        case1_a2_n_hutchpp=24,
        case1_b_grid=(16, 16, 8),
        case1_b_n_vg=41,
        case2_qd_diameters_nm=(2.5, 3.5, 4.5, 6.0, 8.5),
        case2_s2_irred_k_cap=32,
        case2_s3_n_box=48,
        case2_n_temps=13,
        case3_atomistic_cube_uc=(3, 5, 8, 10),
        case3_cumulant_max_nqd=216,
        case3_dtwa_max_nqd=4096,
        case3_dtwa_trajectories=192,
    ),
    "colab-l4": TierConfig(
        tier="colab-l4",
        is_smoke_tier=False,
        safe_vram_gib=19.80,
        stencil_dtype="c64",
        allow_full_grid_c128=False,  # Ada SM 8.9 has 1:64 FP64 ratio; exploit 24.25 TFLOPS FP32
        case1_a2_n_box=24,
        case1_a2_n_dots_axis=3,
        case1_a2_n_hutchpp=24,
        case1_b_grid=(22, 22, 12),
        case1_b_n_vg=41,
        case2_qd_diameters_nm=(2.5, 3.5, 4.5, 6.0, 8.5),
        case2_s2_irred_k_cap=64,
        case2_s3_n_box=64,
        case2_n_temps=13,
        case3_atomistic_cube_uc=(3, 5, 8, 10, 14),
        case3_cumulant_max_nqd=343,
        case3_dtwa_max_nqd=8000,
        case3_dtwa_trajectories=256,
    ),
    "colab-a100": TierConfig(
        tier="colab-a100",
        is_smoke_tier=False,
        safe_vram_gib=36.50,
        stencil_dtype="c64",
        allow_full_grid_c128=True,  # Ampere SM 8.0 has 1:2 FP64 (9.75 TFLOPS) for c128 anchor checks
        case1_a2_n_box=32,
        case1_a2_n_dots_axis=4,
        case1_a2_n_hutchpp=24,
        case1_b_grid=(22, 22, 21),
        case1_b_n_vg=41,
        case2_qd_diameters_nm=(2.5, 3.5, 4.5, 6.0, 8.5),
        case2_s2_irred_k_cap=64,
        case2_s3_n_box=96,
        case2_n_temps=13,
        case3_atomistic_cube_uc=(3, 5, 8, 10, 14),
        case3_cumulant_max_nqd=512,
        case3_dtwa_max_nqd=10000,
        case3_dtwa_trajectories=256,
    ),
}


def resolve_tier_config(tier: str) -> TierConfig:
    """Resolve and validate a named hardware execution tier."""
    key = str(tier).strip().lower()
    if key not in TIER_CONFIGS:
        valid = ", ".join(sorted(TIER_CONFIGS))
        raise ValueError(f"Unknown hardware tier {tier!r}; expected one of: {valid}")
    return TIER_CONFIGS[key]


def probe_runtime_hardware(tier: str, preferred_gpu: int = 0) -> tuple[TierConfig, RuntimeDeviceProfile]:
    """Validate runtime device against requested tier and block unsafe c128 launches."""
    cfg = resolve_tier_config(tier)
    prof = probe_device_compat(preferred_index=preferred_gpu)
    if prof.pascal_cuda13_warning is not None:
        raise RuntimeError(prof.pascal_cuda13_warning)
    return cfg, prof


def estimate_vector_vram_gib(dim: int, n_vectors: int, dtype: str = "c64", overhead_gib: float = 0.65) -> float:
    """Estimate peak GPU state-vector + CUDA context memory in GiB."""
    elem_bytes = 16 if str(dtype).lower() in ("c128", "complex128") else 8
    vec_gib = float(int(dim) * int(n_vectors) * elem_bytes) / float(2**30)
    return vec_gib + float(overhead_gib)
