"""Five-tier hardware roofline router and fail-closed precision policy guard.

Tiers supported (matching kane3d.discovery.schemas.VALID_TIERS):
  - cpu-ci               : Local CPU / CI unit & invariance gates (SMOKE_PREVIEW, 0.0 CU)
  - local-rtx4060-smoke  : Local Ada SM 8.9 (RTX 4060) or Pascal SM 6.1 (GTX 1070) GPU smoke
                           (SMOKE_PREVIEW, 0.0 CU; full-grid complex128 strictly banned)
  - colab-t4             : Google Colab Tesla T4 (Turing SM 7.5; full-grid complex128 banned)
  - colab-l4             : Google Colab NVIDIA L4 (Ada SM 8.9; primary discovery workhorse;
                           full-grid complex128 banned on GPU)
  - colab-a100           : Google Colab A100-SXM4-40GB (Ampere SM 8.0, 1:2 FP64; enables
                           exact complex128 top-10 anomaly certification anchors)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import site
import subprocess
from typing import Any

from kane3d.discovery.schemas import VALID_TIERS

SMOKE_PROVENANCE_WATERMARK = "SMOKE_PREVIEW"
PRODUCTION_LOCK_TIERS: frozenset[str] = frozenset({"colab-l4", "colab-a100"})
# GPU compute-capability prefixes with 1:32 or 1:64 FP64 throughput where full-grid c128 is banned
# (Pascal SM 6.x, Turing SM 7.5, Ampere GA10x SM 8.6, Ada L4/4060 SM 8.9, Blackwell G4 RTX PRO 6000 SM 12.x).
LOW_FP64_RATIO_SM_PREFIXES: tuple[str, ...] = ("6.", "7.5", "8.6", "8.9", "12.")


class RooflinePrecisionViolationError(ValueError):
    """Raised when a caller requests forbidden full-grid complex128 on Ada/Turing/Pascal."""


class TierHardwareMismatchError(RuntimeError):
    """Raised when the attached hardware cannot satisfy a requested GPU tier without override."""


@dataclass(frozen=True)
class TierSpec:
    """Immutable hardware, precision, scale, and CU-budget envelope for an execution tier."""

    tier: str
    is_smoke_tier: bool
    provenance_tier: str
    is_production_lock_eligible: bool
    architecture_label: str
    expected_sm_capabilities: tuple[str, ...]
    requires_cuda_gpu: bool
    usable_vram_gib: float
    safe_vram_ceiling_gib: float
    sweep_dtype: str
    accum_dtype: str
    precision_policy: str
    allow_full_grid_c128: bool
    allow_gpu_c128_anchors: bool
    top_k_c128_anchors: int
    max_column_shape: tuple[int, int, int]
    default_generations: int
    population_size: int
    collective_max_nc: int
    cu_rate_per_hour: float
    target_cu_budget: float
    hard_cu_ceiling: float = 15.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeHardwareProfile:
    """Live runtime hardware probe summary (CPU, CUDA driver, CuPy NVRTC kernel status)."""

    backend: str  # "gpu" or "cpu"
    device_id: str
    device_index: int
    gpu_name: str
    gpu_uuid: str
    driver_version: str
    compute_capability: str
    total_vram_gib: float
    free_vram_gib: float
    cupy_available: bool
    cupy_nvrtc_operational: bool
    cupy_version: str
    cuda_runtime_version: int
    diagnostic_note: str = ""

    @property
    def is_low_fp64_gpu(self) -> bool:
        if self.backend != "gpu":
            return False
        return any(
            self.compute_capability == p or (p.endswith(".") and self.compute_capability.startswith(p))
            for p in LOW_FP64_RATIO_SM_PREFIXES
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


TIER_SPECS: dict[str, TierSpec] = {
    "cpu-ci": TierSpec(
        tier="cpu-ci",
        is_smoke_tier=True,
        provenance_tier=SMOKE_PROVENANCE_WATERMARK,
        is_production_lock_eligible=False,
        architecture_label="Local CPU / CI",
        expected_sm_capabilities=("cpu",),
        requires_cuda_gpu=False,
        usable_vram_gib=0.0,
        safe_vram_ceiling_gib=2.0,
        sweep_dtype="complex64",
        accum_dtype="float64",
        precision_policy="c64_f64_accum_cpu_ci",
        allow_full_grid_c128=False,
        allow_gpu_c128_anchors=False,
        top_k_c128_anchors=3,
        max_column_shape=(1, 1, 8),
        default_generations=3,
        population_size=6,
        collective_max_nc=64,
        cu_rate_per_hour=0.0,
        target_cu_budget=0.0,
        hard_cu_ceiling=15.0,
    ),
    "local-rtx4060-smoke": TierSpec(
        tier="local-rtx4060-smoke",
        is_smoke_tier=True,
        provenance_tier=SMOKE_PROVENANCE_WATERMARK,
        is_production_lock_eligible=False,
        architecture_label="Local RTX 4060 (Ada SM 8.9) / GTX 1070 (Pascal SM 6.1) Smoke",
        expected_sm_capabilities=("8.9", "6.1", "8.6", "7.5", "8.0", "9.0", "12.0"),
        requires_cuda_gpu=True,
        usable_vram_gib=8.0,
        safe_vram_ceiling_gib=6.2,
        sweep_dtype="complex64",
        accum_dtype="float64",
        precision_policy="c64_f64_accum",
        allow_full_grid_c128=False,
        allow_gpu_c128_anchors=False,
        top_k_c128_anchors=3,
        max_column_shape=(2, 2, 12),
        default_generations=4,
        population_size=8,
        collective_max_nc=256,
        cu_rate_per_hour=0.0,
        target_cu_budget=0.0,
        hard_cu_ceiling=15.0,
    ),
    "colab-t4": TierSpec(
        tier="colab-t4",
        is_smoke_tier=False,
        provenance_tier="colab-t4",
        is_production_lock_eligible=False,
        architecture_label="Google Colab Tesla T4 (Turing SM 7.5)",
        expected_sm_capabilities=("7.5",),
        requires_cuda_gpu=True,
        usable_vram_gib=14.5,
        safe_vram_ceiling_gib=12.8,
        sweep_dtype="complex64",
        accum_dtype="float64",
        precision_policy="c64_f64_accum",
        allow_full_grid_c128=False,
        allow_gpu_c128_anchors=False,
        top_k_c128_anchors=5,
        max_column_shape=(2, 2, 16),
        default_generations=10,
        population_size=25,
        collective_max_nc=2048,
        cu_rate_per_hour=1.96,
        target_cu_budget=1.7,
        hard_cu_ceiling=15.0,
    ),
    "colab-l4": TierSpec(
        tier="colab-l4",
        is_smoke_tier=False,
        provenance_tier="colab-l4",
        is_production_lock_eligible=True,
        architecture_label="Google Colab NVIDIA L4 / G4 (Ada SM 8.9)",
        expected_sm_capabilities=("8.9", "8.6", "12.0"),
        requires_cuda_gpu=True,
        usable_vram_gib=22.0,
        safe_vram_ceiling_gib=19.8,
        sweep_dtype="complex64",
        accum_dtype="float64",
        precision_policy="c64_f64_accum",
        allow_full_grid_c128=False,
        allow_gpu_c128_anchors=False,
        top_k_c128_anchors=10,
        max_column_shape=(2, 2, 20),
        default_generations=25,
        population_size=40,
        collective_max_nc=8000,
        cu_rate_per_hour=4.82,
        target_cu_budget=4.0,
        hard_cu_ceiling=15.0,
    ),
    "colab-a100": TierSpec(
        tier="colab-a100",
        is_smoke_tier=False,
        provenance_tier="colab-a100",
        is_production_lock_eligible=True,
        architecture_label="Google Colab NVIDIA A100 / H100 (Ampere/Hopper SM 8.0/9.0)",
        expected_sm_capabilities=("8.0", "9.0"),
        requires_cuda_gpu=True,
        usable_vram_gib=39.5,
        safe_vram_ceiling_gib=36.5,
        sweep_dtype="complex64",
        accum_dtype="float64",
        precision_policy="c64_sweep_with_c128_certification_anchors",
        allow_full_grid_c128=True,
        allow_gpu_c128_anchors=True,
        top_k_c128_anchors=10,
        max_column_shape=(2, 2, 20),
        default_generations=25,
        population_size=40,
        collective_max_nc=10000,
        cu_rate_per_hour=13.08,
        target_cu_budget=13.0,
        hard_cu_ceiling=15.0,
    ),
}

if tuple(TIER_SPECS.keys()) != tuple(VALID_TIERS):
    raise AssertionError(f"TIER_SPECS keys {tuple(TIER_SPECS)} do not match VALID_TIERS {VALID_TIERS}")


def resolve_tier_spec(tier: str) -> TierSpec:
    """Resolve and validate a named execution tier from VALID_TIERS."""
    key = str(tier).strip().lower()
    if key not in TIER_SPECS:
        valid = ", ".join(VALID_TIERS)
        raise ValueError(f"Unknown hardware tier {tier!r}; expected one of: {valid}")
    return TIER_SPECS[key]


def _query_nvidia_smi(device_index: int = 0) -> tuple[str, str, str]:
    """Return `(gpu_uuid, gpu_name, driver_version)` from nvidia-smi without raising."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            idx = max(0, min(int(device_index), len(lines) - 1))
            parts = [p.strip() for p in lines[idx].split(",")]
            if len(parts) >= 3:
                return parts[0], parts[1], parts[2]
    except Exception:
        pass
    return "unavailable", "CPU-only host", "none"


def _auto_bootstrap_venv_cuda_path() -> None:
    """Discover pip-installed `nvidia/cuda_runtime/include/cuda_fp16.h` in active venv if `CUDA_PATH` is unset."""
    if os.environ.get("CUDA_PATH"):
        return
    search_roots: list[str] = []
    try:
        search_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_sp = site.getusersitepackages()
        if isinstance(user_sp, str):
            search_roots.append(user_sp)
    except Exception:
        pass
    for sp in search_roots:
        cand = os.path.join(sp, "nvidia", "cuda_runtime")
        if os.path.isfile(os.path.join(cand, "include", "cuda_fp16.h")):
            os.environ.setdefault("CUDA_PATH", cand)
            return


def probe_hardware_device(preferred_index: int = 0) -> RuntimeHardwareProfile:
    """Probe CUDA GPU availability and verify live CuPy NVRTC complex64 kernel execution."""
    _auto_bootstrap_venv_cuda_path()
    smi_uuid, smi_name, smi_driver = _query_nvidia_smi(preferred_index)
    try:
        import cupy as cp  # type: ignore
    except Exception as exc:
        return RuntimeHardwareProfile(
            backend="cpu",
            device_id="cpu",
            device_index=-1,
            gpu_name=smi_name if smi_uuid != "unavailable" else "CPU-only host",
            gpu_uuid=smi_uuid,
            driver_version=smi_driver,
            compute_capability="cpu",
            total_vram_gib=0.0,
            free_vram_gib=0.0,
            cupy_available=False,
            cupy_nvrtc_operational=False,
            cupy_version="none",
            cuda_runtime_version=0,
            diagnostic_note=f"CuPy import unavailable: {exc}",
        )

    try:
        n_dev = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:
        return RuntimeHardwareProfile(
            backend="cpu",
            device_id="cpu",
            device_index=-1,
            gpu_name=smi_name,
            gpu_uuid=smi_uuid,
            driver_version=smi_driver,
            compute_capability="cpu",
            total_vram_gib=0.0,
            free_vram_gib=0.0,
            cupy_available=True,
            cupy_nvrtc_operational=False,
            cupy_version=str(getattr(cp, "__version__", "unknown")),
            cuda_runtime_version=0,
            diagnostic_note=f"CUDA device count failed: {exc}",
        )

    if n_dev <= 0:
        return RuntimeHardwareProfile(
            backend="cpu",
            device_id="cpu",
            device_index=-1,
            gpu_name="CPU-only host",
            gpu_uuid="unavailable",
            driver_version=smi_driver,
            compute_capability="cpu",
            total_vram_gib=0.0,
            free_vram_gib=0.0,
            cupy_available=True,
            cupy_nvrtc_operational=False,
            cupy_version=str(getattr(cp, "__version__", "unknown")),
            cuda_runtime_version=0,
            diagnostic_note="Zero CUDA GPUs reported by runtime.",
        )

    idx = max(0, min(int(preferred_index), n_dev - 1))
    with cp.cuda.Device(idx):
        props = cp.cuda.runtime.getDeviceProperties(idx)
        raw_name = props.get("name", b"CUDA GPU")
        gpu_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        major = int(props.get("major", 0))
        minor = int(props.get("minor", 0))
        cc = f"{major}.{minor}"
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        cuda_ver = int(cp.cuda.runtime.runtimeGetVersion())

        nvrtc_ok = False
        diag = "OK"
        if major == 6 and cuda_ver >= 13000:
            diag = (
                f"Pascal GPU ({gpu_name}, SM {cc}) with CUDA runtime {cuda_ver}: "
                "CUDA 13+ dropped sm_61 NVRTC compilation; use cupy-cuda12x."
            )
        else:
            try:
                probe_arr = cp.ones(16, dtype=cp.complex64)
                _ = float(cp.real(cp.sum(probe_arr)).get())
                nvrtc_ok = True
            except Exception as exc:
                diag = f"CuPy NVRTC kernel compilation failed on {gpu_name} (SM {cc}): {exc}"

        return RuntimeHardwareProfile(
            backend="gpu" if nvrtc_ok else "cpu",
            device_id=f"cuda:{idx}" if nvrtc_ok else "cpu",
            device_index=idx if nvrtc_ok else -1,
            gpu_name=gpu_name,
            gpu_uuid=smi_uuid,
            driver_version=smi_driver,
            compute_capability=cc,
            total_vram_gib=float(total_b) / float(2**30),
            free_vram_gib=float(free_b) / float(2**30),
            cupy_available=True,
            cupy_nvrtc_operational=nvrtc_ok,
            cupy_version=str(getattr(cp, "__version__", "unknown")),
            cuda_runtime_version=cuda_ver,
            diagnostic_note=diag,
        )


def auto_detect_tier(profile: RuntimeHardwareProfile | None = None) -> str:
    """Map live GPU name / compute capability to the canonical 5-tier roofline name."""
    prof = profile if profile is not None else probe_hardware_device()
    if prof.backend != "gpu" or not prof.cupy_nvrtc_operational:
        return "cpu-ci"
    upper = prof.gpu_name.upper()
    if "A100" in upper or "H100" in upper or prof.compute_capability in {"8.0", "9.0"}:
        return "colab-a100"
    if (
        ("L4" in upper and "40" not in upper)
        or "G4" in upper
        or "BLACKWELL" in upper
        or "RTX PRO 6000" in upper
        or prof.compute_capability.startswith("12.")
    ):
        return "colab-l4"
    if "T4" in upper:
        return "colab-t4"
    return "local-rtx4060-smoke"


def _normalize_dtype_token(dtype_str: str) -> str:
    tok = str(dtype_str).strip().lower()
    if tok in {"c64", "complex64", "np.complex64", "cp.complex64"}:
        return "complex64"
    if tok in {"c128", "complex128", "np.complex128", "cp.complex128"}:
        return "complex128"
    raise ValueError(f"Unsupported complex precision token {dtype_str!r}; expected c64/complex64 or c128/complex128.")


def enforce_dtype_policy(
    tier: str | TierSpec,
    requested_dtype: str,
    *,
    is_full_grid: bool = True,
    is_anchor_on_host_cpu: bool = False,
    device_profile: RuntimeHardwareProfile | None = None,
) -> str:
    """Validate requested complex dtype against the tier's hardware roofline contract.

    Strictly bans full-grid `complex128` on Ada (SM 8.9, 1:64 FP64), Turing (SM 7.5, 1:32 FP64),
    and Pascal (SM 6.1, 1:32 FP64), as well as any GPU kernel in `complex128` on those tiers.
    Host-CPU FP64/complex128 certification of small top-k column anchors (`is_full_grid=False`,
    `is_anchor_on_host_cpu=True`) is permitted because it launches zero low-FP64 GPU kernels.
    """
    spec = tier if isinstance(tier, TierSpec) else resolve_tier_spec(tier)
    norm = _normalize_dtype_token(requested_dtype)
    if norm == "complex64":
        return norm

    # norm == "complex128"
    if is_full_grid:
        if not spec.allow_full_grid_c128:
            raise RooflinePrecisionViolationError(
                f"Full-grid complex128 is strictly BANNED on tier {spec.tier!r} ({spec.architecture_label}). "
                "Use complex64 with float64 accumulation."
            )
        if device_profile is not None and device_profile.is_low_fp64_gpu:
            raise RooflinePrecisionViolationError(
                f"Full-grid complex128 is strictly BANNED on attached GPU {device_profile.gpu_name!r} "
                f"(SM {device_profile.compute_capability}) due to 1:32/1:64 FP64 roofline throttling."
            )
        return norm

    # Non-full-grid top-k anomaly certification anchor:
    if is_anchor_on_host_cpu:
        return norm

    if not spec.allow_gpu_c128_anchors:
        raise RooflinePrecisionViolationError(
            f"GPU complex128 anchor execution is BANNED on tier {spec.tier!r} ({spec.architecture_label}); "
            "run GPU complex128 anchors on 'colab-a100' (Ampere SM 8.0) or pass is_anchor_on_host_cpu=True."
        )
    if device_profile is not None and device_profile.is_low_fp64_gpu:
        raise RooflinePrecisionViolationError(
            f"GPU complex128 anchor execution is BANNED on attached low-FP64 GPU "
            f"{device_profile.gpu_name!r} (SM {device_profile.compute_capability})."
        )
    return norm


def resolve_execution_context(
    tier: str,
    *,
    preferred_gpu: int = 0,
    allow_device_override: bool = False,
) -> tuple[TierSpec, RuntimeHardwareProfile, str]:
    """Validate runtime hardware against requested tier and compute fail-closed provenance watermark.

    Any smoke tier (`cpu-ci`, `local-rtx4060-smoke`) OR any run executed with
    `allow_device_override=True` on non-matching hardware is watermarked `SMOKE_PREVIEW`
    so unverified local runs can never masquerade as `colab-l4` or `colab-a100`.
    """
    spec = resolve_tier_spec(tier)
    profile = probe_hardware_device(preferred_index=preferred_gpu)

    if not spec.requires_cuda_gpu:
        return spec, profile, SMOKE_PROVENANCE_WATERMARK

    if profile.backend != "gpu" or not profile.cupy_nvrtc_operational:
        if allow_device_override:
            return spec, profile, SMOKE_PROVENANCE_WATERMARK
        raise TierHardwareMismatchError(
            f"Tier {spec.tier!r} requires an operational CUDA GPU with NVRTC kernel compilation, "
            f"but probe returned backend={profile.backend!r} ({profile.diagnostic_note})."
        )

    if profile.compute_capability not in spec.expected_sm_capabilities:
        if allow_device_override:
            return spec, profile, SMOKE_PROVENANCE_WATERMARK
        raise TierHardwareMismatchError(
            f"Tier {spec.tier!r} expects SM in {spec.expected_sm_capabilities}, "
            f"but attached GPU is {profile.gpu_name!r} (SM {profile.compute_capability})."
        )

    effective_provenance = SMOKE_PROVENANCE_WATERMARK if spec.is_smoke_tier else spec.provenance_tier
    return spec, profile, effective_provenance
