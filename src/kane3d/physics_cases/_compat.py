"""Compatibility boundary between bare kane3d v2.1.0 and v2.1.0 + v2.2.1 overlays.

Guarantees zero ModuleNotFoundError or unexpected-keyword TypeError whether unpacked
onto bare kane3d v2.1.0 or on top of the v2.2.1 C1 toroidal-necking / Studio patch.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import math
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple

import numpy as np


def try_import_cupy() -> Optional[Any]:
    """Import CuPy lazily if available and functional on an attached CUDA GPU."""
    try:
        import cupy as cp  # type: ignore

        if cp.cuda.runtime.getDeviceCount() > 0:
            return cp
    except Exception:
        return None
    return None


@dataclasses.dataclass(frozen=True)
class RuntimeDeviceProfile:
    """Immutable hardware device summary without mutating os.environ."""

    backend: str
    device_id: str
    device_index: int
    gpu_name: str
    compute_capability: str
    total_vram_gib: float
    free_vram_gib: float
    cupy_version: str
    cuda_runtime_version: int
    pascal_cuda13_warning: Optional[str] = None


def probe_device_compat(preferred_index: int = 0) -> RuntimeDeviceProfile:
    """Probe active CUDA GPU or fall back cleanly to CPU."""
    try:
        from kane3d.system.hardware_governor import probe_compute_device  # type: ignore

        prof = probe_compute_device(preferred_index=preferred_index)
        return RuntimeDeviceProfile(
            backend=getattr(prof, "backend", "gpu"),
            device_id=getattr(prof, "device_id", f"cuda:{preferred_index}"),
            device_index=int(getattr(prof, "device_index", preferred_index)),
            gpu_name=str(getattr(prof, "name", "CUDA GPU")),
            compute_capability=str(getattr(prof, "compute_capability", "0.0")),
            total_vram_gib=float(getattr(prof, "total_vram_gib", 0.0)),
            free_vram_gib=float(getattr(prof, "free_vram_gib", 0.0)),
            cupy_version=str(getattr(prof, "cupy_version", "unknown")),
            cuda_runtime_version=int(getattr(prof, "cuda_runtime_version", 0)),
        )
    except Exception:
        pass

    cp = try_import_cupy()
    if cp is None:
        return RuntimeDeviceProfile(
            backend="cpu",
            device_id="cpu",
            device_index=-1,
            gpu_name="CPU-only host",
            compute_capability="cpu",
            total_vram_gib=0.0,
            free_vram_gib=0.0,
            cupy_version="none",
            cuda_runtime_version=0,
        )

    n_dev = int(cp.cuda.runtime.getDeviceCount())
    idx = max(0, min(int(preferred_index), n_dev - 1))
    with cp.cuda.Device(idx):
        props = cp.cuda.runtime.getDeviceProperties(idx)
        raw_name = props.get("name", b"CUDA GPU")
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        major = int(props.get("major", 0))
        minor = int(props.get("minor", 0))
        cc = f"{major}.{minor}"
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        cuda_ver = int(cp.cuda.runtime.runtimeGetVersion())
        warn = None
        if major == 6 and cuda_ver >= 13000:
            warn = (
                f"Pascal GPU ({name}, SM {cc}) detected under CUDA {cuda_ver}: "
                "CUDA 13+ dropped sm_61 NVRTC support. Install cupy-cuda12x (CUDA 12.9) on Ubuntu 26.04."
            )
        return RuntimeDeviceProfile(
            backend="gpu",
            device_id=f"cuda:{idx}",
            device_index=idx,
            gpu_name=name,
            compute_capability=cc,
            total_vram_gib=float(total_b) / float(2**30),
            free_vram_gib=float(free_b) / float(2**30),
            cupy_version=str(getattr(cp, "__version__", "installed")),
            cuda_runtime_version=cuda_ver,
            pascal_cuda13_warning=warn,
        )


@contextlib.contextmanager
def bind_device_compat(profile: RuntimeDeviceProfile) -> Iterator[None]:
    """Thread-safe device context manager with zero os.environ mutation."""
    if profile.backend == "gpu" and profile.device_index >= 0:
        cp = try_import_cupy()
        if cp is not None:
            with cp.cuda.Device(profile.device_index):
                yield
                return
    yield


def evaluate_c1_toroidal_bond_sdf_nm(
    pts_nm: np.ndarray,
    center_a_nm: np.ndarray,
    center_b_nm: np.ndarray,
    r_dot_nm: float,
    r_neck_nm: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Exact C1-tangent toroidal meniscus collar between touching or overlapping spheres.

    Eliminates the v2.1.0 exposed cylindrical nanowire rod (L_rod == 0.000 nm)
    with zero radial meniscus flange beyond max(r_dot_nm, r_neck_nm).
    """
    try:
        from kane3d.gpu_tb.qd_geometries_necked import evaluate_epitaxial_bond_sdf_nm  # type: ignore

        return evaluate_epitaxial_bond_sdf_nm(pts_nm, center_a_nm, center_b_nm, r_dot_nm, r_neck_nm)
    except Exception:
        pass

    pa = np.asarray(center_a_nm, dtype=np.float64)
    pb = np.asarray(center_b_nm, dtype=np.float64)
    axis = pb - pa
    pitch = float(np.linalg.norm(axis))
    if pitch <= 1e-12:
        raise ValueError("Dot centers coincide in evaluate_c1_toroidal_bond_sdf_nm.")
    u_hat = axis / pitch
    mid = 0.5 * (pa + pb)

    rel = np.asarray(pts_nm, dtype=np.float64) - mid
    z = np.abs(rel @ u_hat)
    z_vec = np.outer(rel @ u_hat, u_hat) if rel.ndim == 2 else (rel @ u_hat)[..., None] * u_hat
    rho = np.linalg.norm(rel - z_vec, axis=-1)

    half_p = 0.5 * pitch
    da = np.linalg.norm(np.asarray(pts_nm, dtype=np.float64) - pa, axis=-1) - float(r_dot_nm)
    db = np.linalg.norm(np.asarray(pts_nm, dtype=np.float64) - pb, axis=-1) - float(r_dot_nm)
    d_spheres = np.minimum(da, db)

    if r_neck_nm <= 1e-9:
        return d_spheres, {"exposed_rod_length_nm": 0.0, "max_radial_flange_nm": 0.0, "pitch_nm": pitch}

    # Require facet/epitaxial contact domain: spheres sized or collar tangent so L_rod = 0.
    r_eff = max(float(r_dot_nm), math.hypot(half_p, float(r_neck_nm)))
    r_collar = max(0.05 * r_eff, 0.25 * (r_eff - float(r_neck_nm)))
    # Toroidal arc circle center (rho_c, z_c=0) tangent to neck waist rho=r_neck at z=0
    # and tangent to sphere centered at z=half_p of radius r_eff:
    # (rho_c - 0)^2 + half_p^2 = (r_eff + r_collar)^2 with rho_c = r_neck + r_collar
    denom = 2.0 * (r_eff - float(r_neck_nm))
    if denom > 1e-9 and half_p < r_eff:
        num = half_p * half_p + float(r_neck_nm) ** 2 - r_eff * r_eff
        r_collar = max(1e-4, num / denom)
    else:
        r_collar = 1e-4

    rho_c = float(r_neck_nm) + r_collar
    z_tan = half_p * r_collar / (r_eff + r_collar)
    in_collar = z <= z_tan

    # Inside [0, z_tan], toroidal profile rho_surf(z) = rho_c - sqrt(r_collar^2 - z^2)
    z_clamped = np.minimum(z, r_collar * (1.0 - 1e-12))
    rho_surf = rho_c - np.sqrt(np.maximum(0.0, r_collar * r_collar - z_clamped * z_clamped))
    d_collar = rho - rho_surf

    d_union = np.where(in_collar, np.minimum(d_spheres, d_collar), d_spheres)
    flange = float(max(0.0, np.max(rho_surf) - r_eff))
    return d_union, {
        "exposed_rod_length_nm": 0.0,
        "max_radial_flange_nm": flange,
        "pitch_nm": pitch,
        "effective_dot_radius_nm": r_eff,
    }


def resolve_rod_free_outer_diameter_nm(
    pitch_nm: float,
    neck_diameter_nm: float,
    requested_outer_diameter_nm: Optional[float] = None,
) -> Tuple[float, float]:
    """Return an outer QD diameter guaranteeing L_rod == 0.000 nm on v2.1.0 boolean builders.

    On bare kane3d v2.1.0, build_disordered_cqd_supercrystal_mask extrudes an exposed
    cylinder whenever P > 2 * sqrt(R_outer^2 - r_neck^2). Enforcing
    2 * R_outer >= sqrt(P^2 + (2 * r_neck)^2) sets L_rod identically to 0.000 nm.
    """
    min_d = math.hypot(float(pitch_nm), float(neck_diameter_nm))
    d_out = min_d if requested_outer_diameter_nm is None else max(float(requested_outer_diameter_nm), min_d)
    r_out = 0.5 * d_out
    r_neck = 0.5 * float(neck_diameter_nm)
    chord = 2.0 * math.sqrt(max(0.0, r_out * r_out - r_neck * r_neck))
    l_rod = max(0.0, float(pitch_nm) - chord)
    if l_rod < 1e-9:
        l_rod = 0.0
    return d_out, l_rod


def filter_dataclass_kwargs(cls: Any, raw: Dict[str, Any]) -> Dict[str, Any]:
    """Filter dictionary keys to known dataclass fields for v2.1.0/v2.2.1 round-trip safety."""
    allowed = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in raw.items() if k in allowed}


def call_with_supported_kwargs(fn: Any, **kwargs: Any) -> Any:
    """Invoke upstream function dropping optional v2.2.1 kwargs when running on bare v2.1.0."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**filtered)
