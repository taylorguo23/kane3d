"""Stateless compute-device probe and simulation budget for kane3d.

``probe_compute_device`` answers "CPU, or which CUDA GPU?" without touching
``os.environ`` or process-global CUDA state, so concurrent callers (Studio
request threads, CLI) each get the profile they asked for. ``budget_for`` maps
a profile to render caps and an estimated fused-KPM active-atom ceiling derived
from the archived v2.1 benchmark footprint.
"""
from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
import functools
import json
import math
import os
import re
import subprocess
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple

from kane3d._reference_data import REFERENCE_ROOT

_MIB = 1024 ** 2
_GIB = 1024 ** 3


@dataclass(frozen=True)
class GPUDeviceInfo:
    index: int
    name: str
    total_mib: int
    free_mib: int
    compute_capability: Optional[str]
    source: str  # "cupy" | "nvidia-smi" | "mock"


@dataclass(frozen=True)
class HostInfo:
    cpu_count: int
    ram_gib: float
    available_gib: Optional[float] = None


@dataclass(frozen=True)
class ComputeDeviceProfile:
    requested: str
    device_id: str  # "cpu" | "cuda:N"
    is_gpu: bool
    gpu: Optional[GPUDeviceInfo]
    available_gpus: Tuple[GPUDeviceInfo, ...]
    host: HostInfo
    tier: str
    warnings: Tuple[str, ...]


@dataclass(frozen=True)
class SimulationBudget:
    tier: str
    max_kpm_active_atoms: int
    max_render_atoms: int
    max_upload_render_atoms: int
    recommended_backend: str
    basis_note: str


@dataclass(frozen=True)
class TierSpec:
    is_gpu: bool
    min_mem_gib: float  # total VRAM for GPU tiers, host RAM for CPU tiers
    max_render_atoms: int
    max_upload_render_atoms: int
    recommended_backend: str  # a SolverSpec.backend value, never a device string


# Render caps never drop below the Studio default (36,000 atoms).
TIER_TABLE: Dict[str, TierSpec] = {
    "cpu_minimal": TierSpec(False, 0.0, 36_000, 36_000, "kane8_pw"),
    "cpu_workstation": TierSpec(False, 16.0, 36_000, 72_000, "kane8_pw"),
    "gpu_lt_16gib": TierSpec(True, 0.0, 48_000, 96_000, "kane8_pw_mffft"),
    "gpu_16_to_40gib": TierSpec(True, 16.0, 64_000, 128_000, "kane8_pw_mffft"),
    "gpu_ge_40gib": TierSpec(True, 40.0, 96_000, 192_000, "kane8_pw_mffft"),
}

GPU_VRAM_BUDGET_FRACTION = 0.80
CPU_RAM_BUDGET_FRACTION = 0.50


_KPM_BENCHMARK_JSON = REFERENCE_ROOT / "v2_1_outputs" / "track_a1_blocksparse_134m_physics.json"
_KPM_REFERENCE_N = 256
# Fallback for installed wheels without benchmarks/: fused float64 KPM at n=256 in
# track_a1_blocksparse_134m_physics.json["fused_kpm_scaling"]:
# peak_vram_gib=20.602 over n_atoms=134,217,728 -> 164.816 bytes per active atom.
_FALLBACK_KPM_BYTES_PER_ATOM = 20.602 * _GIB / 134_217_728

_DEVICE_RE = re.compile(r"^(auto|cpu|cuda)(?::(\d+))?$")


def normalize_device_request(requested: Any) -> str:
    """Parse ``"auto" | "cpu" | "cuda" | "cuda:N"`` into canonical form; ``"cuda"`` becomes ``"cuda:0"``."""
    if not isinstance(requested, str):
        raise ValueError(f"Compute device must be a string, got {type(requested).__name__}.")
    text = requested.strip().lower()
    match = _DEVICE_RE.match(text)
    if match is None or (match.group(2) is not None and match.group(1) != "cuda"):
        raise ValueError(f"Invalid compute device {requested!r}. Expected 'auto', 'cpu', 'cuda', or 'cuda:N'.")
    if match.group(1) == "cuda":
        return f"cuda:{int(match.group(2) or 0)}"
    return text


def _parse_nvidia_smi_csv(text: str) -> Tuple[GPUDeviceInfo, ...]:
    """Parse ``index,name,memory.total,memory.free,compute_cap`` CSV rows (noheader, nounits)."""
    gpus = []
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != 5:
            continue
        index, name, total, free, cap = cells
        try:
            info = GPUDeviceInfo(
                index=int(index),
                name=name,
                total_mib=int(float(total)),
                free_mib=int(float(free)),
                compute_capability=None if cap in ("", "[N/A]", "N/A") else cap,
                source="nvidia-smi",
            )
        except ValueError:
            continue
        if name:
            gpus.append(info)
    return tuple(gpus)


def _detect_gpus_cupy() -> Tuple[GPUDeviceInfo, ...]:
    import cupy  # type: ignore[import-not-found]

    gpus = []
    for i in range(int(cupy.cuda.runtime.getDeviceCount())):
        with cupy.cuda.Device(i) as dev:
            free_b, total_b = cupy.cuda.runtime.memGetInfo()
            name = cupy.cuda.runtime.getDeviceProperties(i)["name"]
            cc = str(dev.compute_capability)
        gpus.append(
            GPUDeviceInfo(
                index=i,
                name=name.decode() if isinstance(name, bytes) else str(name),
                total_mib=int(total_b // _MIB),
                free_mib=int(free_b // _MIB),
                compute_capability=f"{cc[:-1]}.{cc[-1]}" if len(cc) >= 2 else cc,
                source="cupy",
            )
        )
    return tuple(gpus)


def _detect_gpus_nvidia_smi() -> Tuple[GPUDeviceInfo, ...]:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=3,
        check=False,
    )
    return _parse_nvidia_smi_csv(proc.stdout) if proc.returncode == 0 else ()


@functools.lru_cache(maxsize=1)
def _detect_gpus() -> Tuple[GPUDeviceInfo, ...]:
    """Detect CUDA GPUs once per process; any failure yields an empty tuple."""
    for detector in (_detect_gpus_cupy, _detect_gpus_nvidia_smi):
        try:
            gpus = detector()
        except Exception:
            continue
        if gpus:
            return gpus
    return ()


@functools.lru_cache(maxsize=1)
def _detect_host() -> HostInfo:
    try:
        if os.name == "nt":
            import psutil

            ram_bytes = psutil.virtual_memory().total
        else:
            ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        ram_bytes = 0
    return HostInfo(cpu_count=int(os.cpu_count() or 1), ram_gib=round(ram_bytes / _GIB, 2))


@functools.lru_cache(maxsize=1)
def _kpm_bytes_per_atom() -> Tuple[float, str]:
    """Return ``(bytes_per_active_atom, source)`` from the archived fused-KPM benchmark."""
    try:
        rows = json.loads(_KPM_BENCHMARK_JSON.read_text(encoding="utf-8"))["fused_kpm_scaling"]
        row = next(r for r in rows if int(r["n"]) == _KPM_REFERENCE_N)
        bpa = float(row["peak_vram_gib"]) * _GIB / int(row["n_atoms"])
        return bpa, f"{_KPM_BENCHMARK_JSON.name} fused_kpm_scaling n={_KPM_REFERENCE_N}"
    except Exception:
        return _FALLBACK_KPM_BYTES_PER_ATOM, "built-in constant from the archived n=256 fused-KPM benchmark"


def _select_tier(is_gpu: bool, mem_gib: float) -> str:
    eligible = [(spec.min_mem_gib, name) for name, spec in TIER_TABLE.items() if spec.is_gpu == is_gpu and spec.min_mem_gib <= mem_gib]
    return max(eligible)[1]


def probe_compute_device(
    requested: Optional[str] = None,
    *,
    mock_gpus: Optional[Sequence[GPUDeviceInfo]] = None,
    host: Optional[HostInfo] = None,
    requested_device: Optional[str] = None,
    override_host_params: Optional[Tuple[int, float, float]] = None,
) -> ComputeDeviceProfile:
    """Resolve a device request into an immutable profile; raises ValueError on malformed requests."""
    if requested_device is not None:
        if requested is not None:
            raise TypeError("Specify only one of requested and requested_device")
        requested = requested_device
    if override_host_params is not None:
        if host is not None:
            raise TypeError("Specify only one of host and override_host_params")
        cores, total, available = override_host_params
        if not all(math.isfinite(x) and x >= 0 for x in (total, available)):
            raise ValueError("Expected finite nonnegative RAM in GiB")
        host = HostInfo(max(1, int(cores)), float(total), float(min(total, available)))
    norm = normalize_device_request("auto" if requested is None else requested)
    gpus = tuple(mock_gpus) if mock_gpus is not None else _detect_gpus()
    host_info = host if host is not None else _detect_host()
    warnings = []

    chosen: Optional[GPUDeviceInfo] = None
    if norm == "auto":
        chosen = max(gpus, key=lambda g: (g.free_mib, -g.index), default=None)
    elif norm.startswith("cuda:"):
        idx = int(norm.split(":", 1)[1])
        chosen = next((g for g in gpus if g.index == idx), None)
        if chosen is None:
            warnings.append(f"Requested {norm} but {len(gpus)} CUDA device(s) were detected; using CPU.")

    if chosen is None:
        tier = _select_tier(False, host_info.ram_gib)
    else:
        tier = _select_tier(True, chosen.total_mib / 1024.0)
    return ComputeDeviceProfile(
        requested=norm,
        device_id="cpu" if chosen is None else f"cuda:{chosen.index}",
        is_gpu=chosen is not None,
        gpu=chosen,
        available_gpus=gpus,
        host=host_info,
        tier=tier,
        warnings=tuple(warnings),
    )


def budget_for(profile: ComputeDeviceProfile) -> SimulationBudget:
    """Map a profile to render caps and an estimated fused-KPM active-atom ceiling."""
    spec = TIER_TABLE[profile.tier]
    bpa, source = _kpm_bytes_per_atom()
    if profile.gpu is not None:
        usable = GPU_VRAM_BUDGET_FRACTION * profile.gpu.free_mib * _MIB
        pool = f"{GPU_VRAM_BUDGET_FRACTION:.0%} of free VRAM"
    else:
        capacity = profile.host.ram_gib
        if profile.host.available_gib is not None:
            capacity = min(capacity, profile.host.available_gib)
        usable = CPU_RAM_BUDGET_FRACTION * capacity * _GIB
        pool = f"{CPU_RAM_BUDGET_FRACTION:.0%} of host RAM"
    return SimulationBudget(
        tier=profile.tier,
        max_kpm_active_atoms=int(math.floor(usable / bpa)),
        max_render_atoms=spec.max_render_atoms,
        max_upload_render_atoms=spec.max_upload_render_atoms,
        recommended_backend=spec.recommended_backend,
        basis_note=(
            f"Estimate: {pool} divided by {bpa:.3f} bytes per active atom, the measured fused float64 "
            f"KPM footprint ({source}). Not a guarantee for other solvers or precisions."
        ),
    )


@contextlib.contextmanager
def bind_cuda_device(profile: ComputeDeviceProfile) -> Iterator[None]:
    """Scope work to the profile's GPU via ``cupy.cuda.Device``; a no-op on CPU or without CuPy."""
    cupy = None
    if profile.gpu is not None:
        try:
            import cupy  # type: ignore[import-not-found, no-redef]
        except Exception:
            cupy = None
    if cupy is None:
        yield
        return
    with cupy.cuda.Device(profile.gpu.index):
        yield


def profile_to_dict(profile: ComputeDeviceProfile, budget: SimulationBudget) -> Dict[str, Any]:
    """JSON-safe view of a profile and its budget."""
    return {
        "requested": profile.requested,
        "device_id": profile.device_id,
        "is_gpu": profile.is_gpu,
        "gpu": asdict(profile.gpu) if profile.gpu is not None else None,
        "available_gpus": [asdict(g) for g in profile.available_gpus],
        "selectable_devices": ["auto", "cpu"] + [f"cuda:{g.index}" for g in profile.available_gpus],
        "host": asdict(profile.host),
        "tier": profile.tier,
        "warnings": list(profile.warnings),
        "budget": asdict(budget),
    }


__all__ = [
    "ComputeDeviceProfile",
    "GPUDeviceInfo",
    "HostInfo",
    "SimulationBudget",
    "TIER_TABLE",
    "TierSpec",
    "bind_cuda_device",
    "budget_for",
    "normalize_device_request",
    "probe_compute_device",
    "profile_to_dict",
]
