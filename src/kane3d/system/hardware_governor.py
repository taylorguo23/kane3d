"""Stateless compute-device probing and simulation budget governance."""
from __future__ import annotations

import contextlib
import csv
import math
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

VALID_SOLVER_BACKENDS: Tuple[str, ...] = (
    "kane8_pw",
    "kane8_pw_mffft",
    "kane8_pw_feast",
    "atomistic_sk_vca",
)


@dataclass(frozen=True)
class GPUDeviceInfo:
    index: int
    device_id: str
    name: str
    vram_total_gb: float
    vram_free_gb: float
    compute_capability: str = ""
    probe_source: str = "nvidia-smi"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ComputeDeviceProfile:
    requested_device: str
    device_id: str
    device_name: str
    tier: str
    is_gpu_mounted: bool
    gpu_index: Optional[int]
    cpu_cores: int
    ram_total_gb: float
    ram_avail_gb: float
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    compute_capability: str = ""
    cupy_available: bool = False
    detected_gpus: Tuple[GPUDeviceInfo, ...] = ()
    fallback_reason: Optional[str] = None
    notes: Tuple[str, ...] = ()

    @property
    def mounted_device(self) -> str:
        return self.device_id

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["detected_gpus"] = [gpu.to_dict() for gpu in self.detected_gpus]
        data["notes"] = list(self.notes)
        return data


@dataclass(frozen=True)
class SimulationBudgetLimits:
    tier: str
    device_id: str
    is_gpu_mounted: bool
    max_n_uc: int
    max_perovskite_n_uc: int
    max_periodic_tiling: int
    max_pw_cutoff_M: int
    max_kpm_moments: int
    max_active_atoms: int
    max_render_primitives: int
    recommended_pw_solver: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_TIER_LIMITS: Dict[str, Dict[str, int]] = {
    "cpu_minimal": {
        "max_n_uc": 6,
        "max_perovskite_n_uc": 6,
        "max_periodic_tiling": 2,
        "max_pw_cutoff_M": 3,
        "max_kpm_moments": 256,
        "max_active_atoms": 1800,
        "max_render_primitives": 1800,
    },
    "cpu_standard": {
        "max_n_uc": 8,
        "max_perovskite_n_uc": 8,
        "max_periodic_tiling": 3,
        "max_pw_cutoff_M": 4,
        "max_kpm_moments": 512,
        "max_active_atoms": 6000,
        "max_render_primitives": 4000,
    },
    "cpu_workstation": {
        "max_n_uc": 12,
        "max_perovskite_n_uc": 12,
        "max_periodic_tiling": 4,
        "max_pw_cutoff_M": 5,
        "max_kpm_moments": 1024,
        "max_active_atoms": 16000,
        "max_render_primitives": 8000,
    },
    "gpu_entry": {
        "max_n_uc": 24,
        "max_perovskite_n_uc": 24,
        "max_periodic_tiling": 6,
        "max_pw_cutoff_M": 8,
        "max_kpm_moments": 4096,
        "max_active_atoms": 250000,
        "max_render_primitives": 15000,
    },
    "gpu_workstation": {
        "max_n_uc": 48,
        "max_perovskite_n_uc": 48,
        "max_periodic_tiling": 8,
        "max_pw_cutoff_M": 10,
        "max_kpm_moments": 8192,
        "max_active_atoms": 2000000,
        "max_render_primitives": 25000,
    },
    "gpu_datacenter": {
        "max_n_uc": 96,
        "max_perovskite_n_uc": 96,
        "max_periodic_tiling": 12,
        "max_pw_cutoff_M": 12,
        "max_kpm_moments": 16384,
        "max_active_atoms": 16000000,
        "max_render_primitives": 50000,
    },
}


def parse_nvidia_smi_csv(raw_csv: Optional[str]) -> Tuple[GPUDeviceInfo, ...]:
    """Parse valid GPU rows independently so a bad row cannot hide its peers."""
    if not isinstance(raw_csv, str) or not raw_csv.strip():
        return ()
    devices: List[GPUDeviceInfo] = []
    for line in raw_csv.splitlines():
        if not line.strip():
            continue
        try:
            row = next(csv.reader([line], skipinitialspace=True))
            if len(row) < 5:
                continue
            index_text = row[0].strip()
            if not (index_text.isascii() and index_text.isdigit()):
                continue
            index = int(index_text)
            name = row[1].strip() or f"CUDA device {index}"
            vram_total_gb = float(row[2].strip()) / 1024.0
            vram_free_gb = float(row[3].strip()) / 1024.0
            compute_capability = row[4].strip()
            if not all(
                math.isfinite(value)
                for value in (vram_total_gb, vram_free_gb)
            ):
                continue
            if index < 0 or vram_total_gb <= 0.0:
                continue
            devices.append(
                GPUDeviceInfo(
                    index=index,
                    device_id=f"cuda:{index}",
                    name=name,
                    vram_total_gb=vram_total_gb,
                    vram_free_gb=min(vram_total_gb, max(0.0, vram_free_gb)),
                    compute_capability=compute_capability,
                    probe_source="nvidia-smi",
                )
            )
        except (csv.Error, ValueError, TypeError, IndexError, StopIteration):
            continue
    return tuple(devices)


def _read_host_params() -> Tuple[int, float, float]:
    cpu_cores = int(os.cpu_count() or 1)
    ram_total_gb: Optional[float] = None
    ram_avail_gb: Optional[float] = None
    try:
        values: Dict[str, float] = {}
        with open("/proc/meminfo", "r", encoding="ascii") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    fields = rest.split()
                    if fields:
                        values[key] = float(fields[0]) / (1024.0 * 1024.0)
        ram_total_gb = values.get("MemTotal")
        ram_avail_gb = values.get("MemAvailable")
    except (OSError, ValueError, TypeError):
        pass

    if ram_total_gb is None:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            ram_total_gb = float(pages * page_size) / (1024.0 ** 3)
        except (AttributeError, OSError, ValueError, TypeError):
            ram_total_gb = 16.0
    if ram_avail_gb is None:
        try:
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            ram_avail_gb = float(pages * page_size) / (1024.0 ** 3)
        except (AttributeError, OSError, ValueError, TypeError):
            ram_avail_gb = max(0.0, ram_total_gb * 0.5)
    return cpu_cores, float(ram_total_gb), float(ram_avail_gb)


def _cpu_tier(cpu_cores: int, ram_total_gb: float, ram_avail_gb: float) -> str:
    if cpu_cores <= 2 or ram_total_gb < 10.0 or ram_avail_gb < 6.0:
        return "cpu_minimal"
    if cpu_cores <= 8 or ram_total_gb < 24.0:
        return "cpu_standard"
    return "cpu_workstation"


def _gpu_tier(vram_total_gb: float) -> str:
    if vram_total_gb < 16.0:
        return "gpu_entry"
    if vram_total_gb < 36.0:
        return "gpu_workstation"
    return "gpu_datacenter"


def _prop_get(props: Any, key: str, default: Any = None) -> Any:
    if isinstance(props, Mapping):
        return props.get(key, default)
    return getattr(props, key, default)


def _cupy_gpus() -> Tuple[GPUDeviceInfo, ...]:
    """Read runtime properties without entering or selecting a CUDA device."""
    devices: List[GPUDeviceInfo] = []
    try:
        import cupy as cp

        runtime = cp.cuda.runtime
        count = int(runtime.getDeviceCount())
        if count <= 0:
            return ()
        for index in range(count):
            try:
                props = runtime.getDeviceProperties(index)
                raw_name = _prop_get(props, "name", f"CUDA device {index}")
                if isinstance(raw_name, (bytes, bytearray)):
                    name = raw_name.decode("utf-8", errors="replace").strip()
                else:
                    name = str(raw_name).strip()
                name = name or f"CUDA device {index}"
                raw_total = _prop_get(props, "totalGlobalMem")
                if raw_total is None:
                    raw_total = _prop_get(props, "totalMem")
                total_bytes = int(raw_total)
                major = _prop_get(props, "major")
                minor = _prop_get(props, "minor")
                capability = (
                    f"{major}.{minor}"
                    if major is not None and minor is not None
                    else str(_prop_get(props, "computeCapability", ""))
                )
                total_gb = total_bytes / (1024.0 ** 3)
                if not math.isfinite(total_gb) or total_gb <= 0.0:
                    continue
                devices.append(
                    GPUDeviceInfo(
                        index=index,
                        device_id=f"cuda:{index}",
                        name=name,
                        vram_total_gb=total_gb,
                        vram_free_gb=total_gb,
                        compute_capability=capability,
                        probe_source="cupy",
                    )
                )
            except Exception:
                continue
    except Exception:
        return ()
    return tuple(devices)


_NVIDIA_SMI_ABS_PATHS: Tuple[str, ...] = (
    "/usr/bin/nvidia-smi",
    "/bin/nvidia-smi",
    "/usr/local/nvidia/bin/nvidia-smi",
    "/opt/nvidia/bin/nvidia-smi",
)


def _resolve_nvidia_smi_path() -> str:
    """Resolve nvidia-smi via fixed absolute paths so subprocess never reads os.environ['PATH']."""
    for candidate in _NVIDIA_SMI_ABS_PATHS:
        try:
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        except OSError:
            continue
    return _NVIDIA_SMI_ABS_PATHS[0]


def _nvidia_smi_gpus() -> Tuple[GPUDeviceInfo, ...]:
    try:
        completed = subprocess.run(
            [
                _resolve_nvidia_smi_path(),
                "--query-gpu=index,name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
        if completed.returncode != 0:
            return ()
        return parse_nvidia_smi_csv(completed.stdout)
    except Exception:
        return ()


def _merge_cupy_and_smi_gpus(
    cupy_devices: Sequence[GPUDeviceInfo],
    smi_devices: Sequence[GPUDeviceInfo],
) -> Tuple[GPUDeviceInfo, ...]:
    """Use CuPy-visible logical devices as authoritative for execution/tiering.

    Enrich logical devices with ``nvidia-smi`` free-VRAM telemetry only when an
    unambiguous index+name+VRAM match exists (avoiding wrong-tier assignment under
    remapped or restricted CUDA device visibility).
    """
    if not cupy_devices:
        return ()
    smi_by_index = {gpu.index: gpu for gpu in smi_devices}
    same_cardinality = len(cupy_devices) == len(smi_devices)
    merged: List[GPUDeviceInfo] = []
    for c_gpu in cupy_devices:
        s_gpu = smi_by_index.get(c_gpu.index)
        if (
            same_cardinality
            and s_gpu is not None
            and abs(s_gpu.vram_total_gb - c_gpu.vram_total_gb) <= 1.0
            and (
                not c_gpu.name
                or c_gpu.name.startswith("CUDA device")
                or s_gpu.name.lower() == c_gpu.name.lower()
            )
        ):
            free_gb = min(c_gpu.vram_total_gb, max(0.0, s_gpu.vram_free_gb))
            merged.append(
                GPUDeviceInfo(
                    index=c_gpu.index,
                    device_id=c_gpu.device_id,
                    name=s_gpu.name or c_gpu.name,
                    vram_total_gb=c_gpu.vram_total_gb,
                    vram_free_gb=free_gb,
                    compute_capability=c_gpu.compute_capability or s_gpu.compute_capability,
                    probe_source="cupy+nvidia-smi",
                )
            )
        else:
            merged.append(c_gpu)
    return tuple(merged)


def probe_compute_device(
    requested_device: str = "auto",
    *,
    mock_gpus: Optional[Sequence[GPUDeviceInfo]] = None,
    override_host_params: Optional[Tuple[int, float, float]] = None,
) -> ComputeDeviceProfile:
    """Return an immutable device profile without environment or CUDA mutation."""
    requested = str(requested_device or "auto").strip().lower() or "auto"
    if override_host_params is None:
        cpu_cores, ram_total_gb, ram_avail_gb = _read_host_params()
    else:
        cpu_cores = max(1, int(override_host_params[0]))
        ram_total_gb = max(0.0, float(override_host_params[1]))
        ram_avail_gb = max(0.0, float(override_host_params[2]))

    using_mock_gpus = mock_gpus is not None
    notes: List[str] = []
    if using_mock_gpus:
        executable_gpus = tuple(mock_gpus)
        detected = executable_gpus
        cupy_available = _cupy_runtime_works() or any(
            g.probe_source == "cupy" for g in executable_gpus
        )
    else:
        smi_gpus = _nvidia_smi_gpus()
        cupy_gpus = _cupy_gpus()
        cupy_available = len(cupy_gpus) > 0
        executable_gpus = _merge_cupy_and_smi_gpus(cupy_gpus, smi_gpus)
        detected = executable_gpus if executable_gpus else smi_gpus
        if smi_gpus and len(smi_gpus) != len(executable_gpus):
            notes.append(
                f"nvidia-smi reported {len(smi_gpus)} physical GPU(s); "
                f"CuPy runtime exposes {len(executable_gpus)} executable logical GPU(s)."
            )

    selected: Optional[GPUDeviceInfo] = None
    fallback_reason: Optional[str] = None
    if requested == "cpu":
        pass
    elif requested == "auto":
        if executable_gpus:
            selected = min(executable_gpus, key=lambda gpu: (-gpu.vram_total_gb, gpu.index))
        elif detected:
            fallback_reason = (
                "GPU detected via nvidia-smi, but CuPy/CUDA runtime exposes 0 executable "
                "devices; falling back to CPU."
            )
        else:
            fallback_reason = "No usable GPU detected; using CPU."
    elif requested in ("cuda", "gpu"):
        if executable_gpus:
            selected = executable_gpus[0]
        elif detected:
            fallback_reason = (
                "GPU detected via nvidia-smi, but CuPy/CUDA runtime exposes 0 executable "
                "devices; falling back to CPU."
            )
        else:
            fallback_reason = "No GPU detected for CUDA alias; using CPU."
    elif requested.startswith("cuda:"):
        suffix = requested.partition(":")[2]
        if not (suffix.isascii() and suffix.isdigit()):
            fallback_reason = f"Malformed CUDA device {_fmt_diag(requested)}; using CPU."
        elif len(suffix) > 9:
            fallback_reason = (
                f"CUDA logical device index {_fmt_diag(suffix)} is not executable in CuPy runtime "
                f"({len(executable_gpus)} logical device(s) available); using CPU."
            )
        else:
            index = int(suffix)
            selected = next((gpu for gpu in executable_gpus if gpu.index == index), None)
            if selected is None:
                if not executable_gpus and any(gpu.index == index for gpu in detected):
                    fallback_reason = (
                        f"GPU cuda:{index} detected via nvidia-smi, but CuPy/CUDA runtime "
                        "is unavailable; falling back to CPU."
                    )
                else:
                    fallback_reason = (
                        f"CUDA logical device index {index} is not executable in CuPy runtime "
                        f"({len(executable_gpus)} logical device(s) available); using CPU."
                    )
    else:
        fallback_reason = f"Unknown compute device {_fmt_diag(requested)}; using CPU."

    if selected is not None:
        return ComputeDeviceProfile(
            requested_device=requested,
            device_id=selected.device_id,
            device_name=selected.name,
            tier=_gpu_tier(selected.vram_total_gb),
            is_gpu_mounted=True,
            gpu_index=selected.index,
            cpu_cores=cpu_cores,
            ram_total_gb=ram_total_gb,
            ram_avail_gb=ram_avail_gb,
            vram_total_gb=selected.vram_total_gb,
            vram_free_gb=selected.vram_free_gb,
            compute_capability=selected.compute_capability,
            cupy_available=cupy_available,
            detected_gpus=detected,
            fallback_reason=fallback_reason,
            notes=tuple(notes),
        )

    tier = _cpu_tier(cpu_cores, ram_total_gb, ram_avail_gb)
    return ComputeDeviceProfile(
        requested_device=requested,
        device_id="cpu",
        device_name="CPU",
        tier=tier,
        is_gpu_mounted=False,
        gpu_index=None,
        cpu_cores=cpu_cores,
        ram_total_gb=ram_total_gb,
        ram_avail_gb=ram_avail_gb,
        cupy_available=cupy_available,
        detected_gpus=detected,
        fallback_reason=fallback_reason,
        notes=tuple(notes),
    )


mount_compute_device = probe_compute_device


@contextlib.contextmanager
def bind_cuda_device(profile: ComputeDeviceProfile) -> Iterator[None]:
    """Temporarily bind a CUDA device on this thread, if physically usable."""
    if not profile.is_gpu_mounted or profile.gpu_index is None:
        yield
        return

    if isinstance(profile.gpu_index, bool):
        raise ValueError(f"Invalid boolean gpu_index={profile.gpu_index!r}.")
    index = int(profile.gpu_index)
    if index < 0:
        raise ValueError(f"Invalid negative gpu_index={index}.")
    is_mock = any(
        gpu.index == index and gpu.probe_source == "mock"
        for gpu in profile.detected_gpus
    )
    try:
        import cupy as cp

        candidate = cp.cuda.Device(index)
    except Exception:
        if is_mock:
            yield
            return
        raise

    try:
        candidate.__enter__()
    except Exception:
        if is_mock:
            # Entry failed before the caller body; yielding here cannot swallow
            # an exception raised inside that body.
            yield
            return
        raise

    exc_info: Tuple[Any, Any, Any] = (None, None, None)
    try:
        yield
    except BaseException:
        exc_info = sys.exc_info()
        raise
    finally:
        candidate.__exit__(*exc_info)


def compute_simulation_limits(profile: ComputeDeviceProfile) -> SimulationBudgetLimits:
    tier = profile.tier
    if tier not in _TIER_LIMITS:
        if profile.is_gpu_mounted:
            tier = _gpu_tier(profile.vram_total_gb)
        else:
            tier = _cpu_tier(profile.cpu_cores, profile.ram_total_gb, profile.ram_avail_gb)
    solver = "kane8_pw" if _TIER_LIMITS[tier]["max_pw_cutoff_M"] <= 3 else "kane8_pw_mffft"
    return SimulationBudgetLimits(
        tier=tier,
        device_id=profile.device_id,
        is_gpu_mounted=profile.is_gpu_mounted,
        recommended_pw_solver=solver,
        **_TIER_LIMITS[tier],
    )


def compute_tiled_cell_count(topology: str, tiling: int) -> int:
    if isinstance(tiling, bool):
        raise TypeError("tiling must be an integer, not bool.")
    topology = str(topology or "").strip().lower()
    tiling = max(1, int(tiling))
    if topology in ("single_qd", "finite_qd"):
        return 1
    if topology in ("square_2d", "honeycomb_2d"):
        return tiling ** 2
    return tiling ** 3


def _parse_finite_int(raw: Any) -> Optional[int]:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return int(raw)
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return None
        try:
            return int(raw)
        except (OverflowError, ValueError):
            return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            try:
                value = float(text)
            except (OverflowError, ValueError):
                return None
            if not math.isfinite(value):
                return None
            try:
                return int(value)
            except (OverflowError, ValueError):
                return None
    return None


def _parse_finite_float(raw: Any) -> Optional[float]:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        try:
            value = float(raw)
        except (OverflowError, ValueError):
            return None
        return value if math.isfinite(value) else None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            value = float(text)
        except (OverflowError, ValueError):
            return None
        return value if math.isfinite(value) else None
    return None


def _fmt_int(value: int) -> str:
    if isinstance(value, bool):
        return repr(value)
    if value.bit_length() > 256:
        sign = "-" if value < 0 else ""
        return f"{sign}<int ~2^{abs(value).bit_length()}>"
    return str(value)


def _fmt_diag(raw: Any) -> str:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return _fmt_int(raw)
    try:
        rendered = repr(raw)
    except Exception:
        return f"<{type(raw).__name__}>"
    if len(rendered) > 120:
        return rendered[:117] + "..."
    return rendered


def _clamp_int(
    out: Dict[str, Any],
    key: str,
    lower: int,
    upper: int,
    warnings: List[str],
) -> None:
    if out.get(key) is None:
        return
    raw = out[key]
    original = _parse_finite_int(raw)
    if original is None:
        out.pop(key, None)
        warnings.append(f"Ignored invalid {key}={_fmt_diag(raw)} (expected finite integer).")
        return
    value = min(max(original, lower), upper)
    if value != original:
        warnings.append(
            f"{key} clamped from {_fmt_int(original)} to {_fmt_int(value)} "
            f"(allowed {_fmt_int(lower)}..{_fmt_int(upper)})."
        )
    out[key] = value


def _clamp_float(
    out: Dict[str, Any],
    key: str,
    lower: float,
    warnings: List[str],
) -> None:
    if out.get(key) is None:
        return
    raw = out[key]
    original = _parse_finite_float(raw)
    if original is None:
        out.pop(key, None)
        warnings.append(f"Ignored invalid {key}={_fmt_diag(raw)} (expected finite number).")
        return
    value = max(original, lower)
    if value != original:
        warnings.append(f"{key} raised from {original} to {value} (minimum {lower}).")
    out[key] = value


def _cupy_runtime_works() -> bool:
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def _is_perovskite(explicit_topology: Optional[str], out: Mapping[str, Any]) -> bool:
    if explicit_topology is not None:
        return "perovskite" in explicit_topology or "pm3m" in explicit_topology
    return (
        "perovskite_n_uc" in out
        and "n_uc" not in out
        and "core_diameter_nm" not in out
    )


def _geometric_unit_atoms(
    topology: str,
    out: Mapping[str, Any],
    eff_n: int,
    eff_p_n: int,
    *,
    perovskite: bool,
) -> int:
    if perovskite:
        return 5 * (eff_p_n ** 3)

    parsed_a0 = _parse_finite_float(out.get("a0_A"))
    a0_A = min(100.0, max(0.5, parsed_a0)) if parsed_a0 is not None and parsed_a0 > 0.0 else 6.4615
    a0_nm = a0_A * 0.1
    box_atoms = 8 * (eff_n ** 3)
    if "core_diameter_nm" not in out:
        return box_atoms
    try:
        r_out = 0.5 * float(out["core_diameter_nm"]) + float(out.get("shell_thickness_nm", 0.0))
        if not math.isfinite(r_out) or r_out <= 0.0:
            return box_atoms
        pitch_factor = (
            math.sqrt(3.0)
            if topology == "honeycomb_2d"
            else math.sqrt(2.0)
            if topology == "110_edge"
            else 1.0
        )
        r_eff = min(r_out, 0.5 * eff_n * a0_nm / pitch_factor)
        ratio = r_eff / a0_nm
        sphere_atoms = max(
            1,
            int(round(((4.0 / 3.0) * math.pi * (ratio ** 3)) * 8.0)),
        )
    except (OverflowError, ZeroDivisionError, ValueError):
        return box_atoms
    return min(box_atoms, sphere_atoms)


def _estimated_unit_atoms(
    topology: str,
    out: Mapping[str, Any],
    eff_n: int,
    eff_p_n: int,
    *,
    perovskite: bool,
    original_eff_n: int,
    original_eff_p_n: int,
) -> int:
    geom_atoms = _geometric_unit_atoms(
        topology,
        out,
        eff_n,
        eff_p_n,
        perovskite=perovskite,
    )
    raw_active = out.get("active_atoms_per_cell")
    if raw_active is not None:
        active_atoms = _parse_finite_int(raw_active)
        if active_atoms is not None and active_atoms > 0:
            if perovskite:
                num = eff_p_n ** 3
                den = max(1, original_eff_p_n) ** 3
            else:
                num = eff_n ** 3
                den = max(1, original_eff_n) ** 3
            scaled_override = max(1, (active_atoms * num + (den // 2)) // den)
            return max(geom_atoms, scaled_override)
    return geom_atoms


def clamp_workbench_params(
    params: Mapping[str, Any],
    limits: SimulationBudgetLimits,
) -> Tuple[Dict[str, Any], List[str]]:
    """Clamp workbench parameters and return diagnostics without mutating input."""
    out: Dict[str, Any] = {key: value for key, value in params.items() if value is not None}
    warnings: List[str] = []

    _clamp_int(out, "n_uc", 2, limits.max_n_uc, warnings)
    _clamp_int(out, "perovskite_n_uc", 2, limits.max_perovskite_n_uc, warnings)
    _clamp_int(out, "periodic_tiling", 1, limits.max_periodic_tiling, warnings)
    _clamp_int(out, "pw_cutoff_M", 1, limits.max_pw_cutoff_M, warnings)
    _clamp_int(out, "kpm_moments", 32, limits.max_kpm_moments, warnings)
    _clamp_int(out, "max_render_primitives", 1, limits.max_render_primitives, warnings)
    _clamp_float(out, "core_diameter_nm", 0.4, warnings)
    _clamp_float(out, "shell_thickness_nm", 0.0, warnings)
    _clamp_float(out, "neck_diameter_nm", 0.0, warnings)

    if "a0_A" in out:
        parsed_a0 = _parse_finite_float(out["a0_A"])
        if parsed_a0 is None or parsed_a0 <= 0.0:
            raw_a0 = out.pop("a0_A")
            warnings.append(
                f"Ignored invalid a0_A={_fmt_diag(raw_a0)} (expected positive finite number)."
            )
        else:
            clamped_a0 = min(100.0, max(0.5, parsed_a0))
            if clamped_a0 != parsed_a0:
                warnings.append(
                    f"a0_A clamped from {parsed_a0} to {clamped_a0} (allowed 0.5..100.0 A)."
                )
            out["a0_A"] = clamped_a0

    if "active_atoms_per_cell" in out:
        parsed_active = _parse_finite_int(out["active_atoms_per_cell"])
        if parsed_active is None or parsed_active <= 0:
            raw_active = out.pop("active_atoms_per_cell")
            warnings.append(
                f"Ignored invalid active_atoms_per_cell={_fmt_diag(raw_active)} (expected positive integer)."
            )
        else:
            out["active_atoms_per_cell"] = parsed_active

    out["compute_device"] = limits.device_id
    effective_pw_cutoff_M = int(out.get("pw_cutoff_M", limits.max_pw_cutoff_M))
    raw_backend = params.get("backend")
    if raw_backend is None or (isinstance(raw_backend, str) and not raw_backend.strip()):
        if not limits.is_gpu_mounted and effective_pw_cutoff_M <= 3:
            out["backend"] = "kane8_pw"
        else:
            out["backend"] = limits.recommended_pw_solver
    elif not isinstance(raw_backend, str) or raw_backend.strip() not in VALID_SOLVER_BACKENDS:
        warnings.append(
            f"Invalid solver backend {_fmt_diag(raw_backend)}; using {limits.recommended_pw_solver}."
        )
        out["backend"] = (
            "kane8_pw"
            if (not limits.is_gpu_mounted and effective_pw_cutoff_M <= 3 and limits.recommended_pw_solver == "kane8_pw_mffft")
            else limits.recommended_pw_solver
        )
    else:
        backend_name = raw_backend.strip()
        if not limits.is_gpu_mounted and effective_pw_cutoff_M <= 3 and backend_name == "kane8_pw_mffft":
            warnings.append(
                f"Downgraded solver backend to kane8_pw on CPU for effective "
                f"pw_cutoff_M={_fmt_int(effective_pw_cutoff_M)} <= 3."
            )
            out["backend"] = "kane8_pw"
        else:
            out["backend"] = backend_name

    raw_explicit_topo = None
    for topo_key in ("topology", "qdsl_geometry", "geometry"):
        val = out.get(topo_key)
        if val is not None and str(val).strip():
            raw_explicit_topo = str(val).strip().lower()
            break
    topology = raw_explicit_topo or "sc_necked"
    if str(out.get("active_source", "")).strip().lower() == "upload":
        caller_render_cap = int(out.get("max_render_primitives", limits.max_render_primitives))
        if "uploaded_n_atoms" not in out:
            out["solver_blocked_by_governor"] = True
            out["max_render_primitives"] = min(caller_render_cap, limits.max_render_primitives)
            warnings.append(
                "Missing uploaded_n_atoms for upload source; blocking solver execution until atom count is verified."
            )
            return out, warnings

        raw_uploaded = out["uploaded_n_atoms"]
        parsed_uploaded = _parse_finite_int(raw_uploaded)
        if parsed_uploaded is None:
            out.pop("uploaded_n_atoms", None)
            out["solver_blocked_by_governor"] = True
            out["max_render_primitives"] = min(caller_render_cap, limits.max_render_primitives)
            warnings.append(
                f"Invalid uploaded_n_atoms={_fmt_diag(raw_uploaded)}; blocking solver execution."
            )
        else:
            uploaded_n = max(0, parsed_uploaded)
            if uploaded_n != parsed_uploaded:
                warnings.append(
                    f"uploaded_n_atoms clamped from {_fmt_int(parsed_uploaded)} to {_fmt_int(uploaded_n)} (minimum 0)."
                )
            out["uploaded_n_atoms"] = uploaded_n
            if uploaded_n > limits.max_active_atoms:
                out["solver_blocked_by_governor"] = True
                out["max_render_primitives"] = min(
                    uploaded_n, caller_render_cap, limits.max_render_primitives
                )
                warnings.append(
                    f"Uploaded {_fmt_int(uploaded_n)} atoms exceeds the {_fmt_int(limits.max_active_atoms)}-atom "
                    "solver budget; mount a GPU or downsample the structure."
                )
            else:
                out["solver_blocked_by_governor"] = False
                if uploaded_n > 0:
                    out["max_render_primitives"] = min(
                        uploaded_n, caller_render_cap, limits.max_render_primitives
                    )
                elif "max_render_primitives" in out:
                    out["max_render_primitives"] = min(
                        caller_render_cap, limits.max_render_primitives
                    )
        return out, warnings

    perovskite = _is_perovskite(raw_explicit_topo, out)
    eff_n = int(out.get("n_uc", min(6, limits.max_n_uc)))
    eff_p_n = int(out.get("perovskite_n_uc", min(4, limits.max_perovskite_n_uc)))
    original_eff_n = eff_n
    original_eff_p_n = eff_p_n
    eff_tiling = int(out.get("periodic_tiling", 1))
    if topology in ("single_qd", "finite_qd") and "periodic_tiling" in out and eff_tiling > 1:
        eff_tiling = 1
        out["periodic_tiling"] = 1
        warnings.append("periodic_tiling reset to 1 for a finite single-QD topology.")
    original_tiling = eff_tiling

    unit_atoms = _estimated_unit_atoms(
        topology,
        out,
        eff_n,
        eff_p_n,
        perovskite=perovskite,
        original_eff_n=original_eff_n,
        original_eff_p_n=original_eff_p_n,
    )
    if "active_atoms_per_cell" in out and int(out["active_atoms_per_cell"]) < unit_atoms:
        warnings.append(
            f"active_atoms_per_cell={_fmt_int(int(out['active_atoms_per_cell']))} understated geometric lower bound "
            f"({_fmt_int(unit_atoms)} atoms/cell); using {_fmt_int(unit_atoms)}."
        )

    while (
        eff_tiling > 1
        and unit_atoms * compute_tiled_cell_count(topology, eff_tiling) > limits.max_active_atoms
    ):
        eff_tiling -= 1
    if eff_tiling != original_tiling:
        out["periodic_tiling"] = eff_tiling
        warnings.append(
            f"periodic_tiling reduced from {_fmt_int(original_tiling)} to {_fmt_int(eff_tiling)} to fit "
            f"the {_fmt_int(limits.max_active_atoms)}-active-atom budget."
        )

    while unit_atoms * compute_tiled_cell_count(topology, eff_tiling) > limits.max_active_atoms:
        if perovskite and eff_p_n > 2:
            eff_p_n -= 1
        elif not perovskite and eff_n > 2:
            eff_n -= 1
        else:
            break
        unit_atoms = _estimated_unit_atoms(
            topology,
            out,
            eff_n,
            eff_p_n,
            perovskite=perovskite,
            original_eff_n=original_eff_n,
            original_eff_p_n=original_eff_p_n,
        )

    if perovskite and eff_p_n != original_eff_p_n:
        out["perovskite_n_uc"] = eff_p_n
        warnings.append(
            f"perovskite_n_uc reduced from {_fmt_int(original_eff_p_n)} to {_fmt_int(eff_p_n)} to fit "
            f"the {_fmt_int(limits.max_active_atoms)}-active-atom budget."
        )
    if not perovskite and eff_n != original_eff_n:
        out["n_uc"] = eff_n
        warnings.append(
            f"n_uc reduced from {_fmt_int(original_eff_n)} to {_fmt_int(eff_n)} to fit "
            f"the {_fmt_int(limits.max_active_atoms)}-active-atom budget."
        )

    if "active_atoms_per_cell" in out:
        out["active_atoms_per_cell"] = unit_atoms

    final_total_atoms = unit_atoms * compute_tiled_cell_count(topology, eff_tiling)
    if final_total_atoms > limits.max_active_atoms:
        out["solver_blocked_by_governor"] = True
        out["max_render_primitives"] = min(
            int(out.get("max_render_primitives", limits.max_render_primitives)),
            limits.max_render_primitives,
        )
        warnings.append(
            f"Estimated {_fmt_int(final_total_atoms)} active atoms still exceeds the "
            f"{_fmt_int(limits.max_active_atoms)}-active-atom budget at minimum cell size; "
            "blocking solver execution."
        )
    elif "solver_blocked_by_governor" in out:
        out["solver_blocked_by_governor"] = False
    return out, warnings
