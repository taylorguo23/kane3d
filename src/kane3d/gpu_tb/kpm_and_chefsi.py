"""Matrix-free Chebyshev KPM (Mode A) and Column-Streamed CheFSI (Mode B-CheFSI).

Built on top of the ``MatrixFreeZincblendeStencil`` protocol to support
>100-million-atom atomistic tight-binding calculations on a single 22.5 GiB
GPU (e.g. NVIDIA L4) or multi-core CPU:

- **Mode A (`compute_kpm_dos`)**: Strictly 2-vector in-place Chebyshev
  recurrence (``v_old = 2 H_s v_cur - v_old; swap(v_old, v_cur)``) with the
  exact Chebyshev double-moment trick (``mu_{2m} = 2<v_m|v_m> - mu_0``,
  ``mu_{2m+1} = 2<v_{m+1}|v_m> - mu_1``, giving 2x moments per matvec),
  Jackson kernel damping (Weiße et al., RMP 78, 275, 2006), unit-modulus
  Hutchinson random phase vectors generated in VRAM-bounded slabs, optional
  core/wall ``site_mask`` LDOS projection, and automatic gap estimation.
  Fits 101.2M atoms in ``15.1 GiB`` VRAM and 134.2M atoms in ``20.0 GiB``
  VRAM in ``complex64``.
- **Mode B-CheFSI (`solve_chefsi_streamed`)**: Column-streamed Chebyshev-
  Filtered Subspace Iteration using a Jackson-damped bandpass Chebyshev
  filter evaluated one column at a time on GPU while keeping the subspace
  columns in host RAM. When ``3 * vec_bytes > 0.85 * free_vram`` (e.g. 101.2M
  atoms at ``7.54 GiB``/vector on 1x L4), automatically streams
  ``y_acc += c_m * v_cur`` into host RAM via ``128 MiB`` pinned staging slabs
  so GPU VRAM stays at ``~15.3 GiB``. Performs two-pass Modified Gram-Schmidt
  orthonormalization, column-by-column Rayleigh-Ritz projection
  ``H_sub = Q^H (H Q)``, exact Krylov-Bogoliubov ghost-free interior state
  selection, and exact original-``H`` residual verification
  ``||H v_i - E_i v_i||_2`` plus Kramers splitting diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import contextmanager
import math
import os
import resource
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import numpy as np
from scipy import linalg as sp_linalg
from scipy import sparse as sp_sparse
from scipy import special as sp_special

__all__ = [
    "MatrixFreeStencilProtocol",
    "jackson_kernel",
    "lorentz_kernel",
    "pos_kb2_kernel",
    "pos_kb2_effective_sigma_eV",
    "reconstruct_kpm_dos",
    "estimate_dos_gap",
    "estimate_core_ldos_gap",
    "bandpass_chebyshev_coeffs",
    "estimate_spectral_bounds_lanczos",
    "KPMResult",
    "compute_kpm_dos",
    "compute_kpm_multiregion_ldos",
    "CSRMatrixFreeStencilAdapter",
    "RegionProjectedLDOSResult",
    "compute_region_projected_ldos",
    "reconstruct_exact_eigenpair_region_ldos",
    "extract_locked_ldos_onset_gap",
    "CheFSIResult",
    "solve_chefsi_streamed",
]

# Default slab sizes chosen so temporary buffers never blow up 22.5 GiB VRAM
# or 52 GiB host RAM even at >100M atoms (D > 1e9).
_DEFAULT_GPU_SLAB_BYTES: int = 64 * 1024 * 1024     # 64 MiB for in-VRAM slab ops
_DEFAULT_HOST_SLAB_BYTES: int = 128 * 1024 * 1024   # 128 MiB for pinned D2H/H2D streaming
_DEFAULT_CPU_DOT_ELEMS: int = 1 * 1024 * 1024       # 1M complex elems (~16 MiB c128 cast)
_DEFAULT_CPU_AXPY_ELEMS: int = 2 * 1024 * 1024      # 2M complex elems (~16-32 MiB)

# Lazily compiled CuPy real-view ElementwiseKernels (zero temp VRAM)
_CUPY_KERNELS: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Stencil protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class MatrixFreeStencilProtocol(Protocol):
    """Duck-typed protocol satisfied by ``MatrixFreeZincblendeStencil``."""

    dimension: int
    n_atoms: int
    n_prim: int
    local_dim: int
    grid_shape: Tuple[int, int, int]
    xbar_actual: float

    def estimate_spectral_bounds(self) -> Tuple[float, float]:
        ...

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        ...

    def chebyshev_step_cpu(
        self,
        v_cur: np.ndarray,
        v_old: np.ndarray,
        a_scale: float,
        b_shift: float,
    ) -> Any:
        ...

    def matvec_gpu(self, x: Any, y: Any = None) -> Any:
        ...

    def chebyshev_step_gpu(
        self,
        v_cur: Any,
        v_old: Any,
        a_scale: float,
        b_shift: float,
    ) -> Any:
        ...

    def bytes_per_matvec(self, dtype: Any) -> int:
        ...


# ---------------------------------------------------------------------------
# Exact KPM kernels, DOS reconstruction, gap estimator, and bandpass filter
# ---------------------------------------------------------------------------

def jackson_kernel(n_moments: int) -> np.ndarray:
    """Exact Jackson kernel damping weights (Weiße et al., RMP 78, 275, 2006, Eq. 71).

    For ``N = n_moments`` and ``n = 0, ..., N - 1``:

    .. math::

        g_n = \\frac{(N - n + 1)\\cos\\left(\\frac{\\pi n}{N + 1}\\right)
        + \\sin\\left(\\frac{\\pi n}{N + 1}\\right)\\cot\\left(\\frac{\\pi}{N + 1}\\right)}{N + 1}

    Guarantees strict positivity of the reconstructed DOS and exact unit
    normalization (``g_0 = 1``).
    """
    n_mom = int(n_moments)
    if n_mom < 1:
        raise ValueError(f"n_moments must be >= 1, got {n_moments}.")
    if n_mom == 1:
        return np.ones(1, dtype=np.float64)

    n = np.arange(n_mom, dtype=np.float64)
    denom = float(n_mom + 1)
    phi = math.pi / denom
    cot_phi = math.cos(phi) / math.sin(phi)
    g = ((denom - n) * np.cos(n * phi) + np.sin(n * phi) * cot_phi) / denom
    g[0] = 1.0  # Exact identity, eliminate 1e-16 roundoff
    return g


def lorentz_kernel(n_moments: int, lam: float = 4.0) -> np.ndarray:
    """Lorentz kernel damping weights (Weiße et al., RMP 78, 275, 2006, Eq. 74)."""
    n_mom = int(n_moments)
    if n_mom < 1:
        raise ValueError(f"n_moments must be >= 1, got {n_moments}.")
    lam_f = float(lam)
    if not (math.isfinite(lam_f) and lam_f > 0.0):
        raise ValueError(f"Lorentz parameter lam must be finite and > 0, got {lam}.")
    n = np.arange(n_mom, dtype=np.float64)
    g = np.sinh(lam_f * (1.0 - n / float(n_mom))) / math.sinh(lam_f)
    g[0] = 1.0
    return g


def pos_kb2_kernel(n_moments: int, beta: float = 6.0) -> np.ndarray:
    """Bochner-positive Squared-Kaiser-Bessel (Pos-KB2) KPM damping weights.

    Constructed via the exact aperiodic discrete autocorrelation of the
    non-negative Kaiser-Bessel window ``w_k`` (``k = 0, ..., M - 1``):

    .. math::

        w_k = \\frac{I_0\\!\\left(\\beta \\sqrt{1 - (2k/(M-1) - 1)^2}\\right)}{I_0(\\beta)},
        \\qquad
        q_m = \\sum_{k=0}^{M-1-m} w_k w_{k+m},
        \\qquad
        g_m = \\frac{q_m}{q_0}.

    By Fejer-Riesz / Bochner's theorem, the associated trigonometric kernel
    ``K(phi) = g_0 + 2 sum_{m=1}^{M-1} g_m cos(m phi) = |sum_{k=0}^{M-1} w_k e^{i k phi}|^2 / q_0 >= 0``
    is strictly non-negative everywhere on ``[-pi, pi]``, satisfies ``g_0 = 1``
    exactly (preserving total spectral weight), and suppresses out-of-band tail
    leakage exponentially with ``beta``.
    """
    n_mom = int(n_moments)
    if n_mom < 1:
        raise ValueError(f"n_moments must be >= 1, got {n_moments}.")
    beta_f = float(beta)
    if not (math.isfinite(beta_f) and beta_f >= 0.0):
        raise ValueError(f"Pos-KB2 parameter beta must be finite and >= 0, got {beta}.")
    if n_mom == 1:
        return np.ones(1, dtype=np.float64)

    k = np.arange(n_mom, dtype=np.float64)
    u = 2.0 * k / float(n_mom - 1) - 1.0
    arg = np.sqrt(np.clip(1.0 - u * u, 0.0, 1.0))
    arg_max = float(np.max(arg))
    w = np.exp(beta_f * (arg - arg_max)) * np.asarray(sp_special.i0e(beta_f * arg), dtype=np.float64)
    q = np.correlate(w, w, mode="full")[n_mom - 1 :]
    g = np.asarray(q / float(q[0]), dtype=np.float64)
    g[0] = 1.0
    return g


def pos_kb2_effective_sigma_eV(n_moments: int, a_scale: float, beta: float = 6.0) -> float:
    """Return effective central-lobe Gaussian standard deviation ``sigma_eV`` of Pos-KB2 at ``x = 0``."""
    n_mom = int(n_moments)
    a = float(a_scale)
    if n_mom < 1 or not (math.isfinite(a) and a > 0.0):
        raise ValueError(f"Invalid (n_moments={n_moments}, a_scale={a_scale}).")
    if n_mom == 1:
        return float(a * math.pi / math.sqrt(3.0))
    g = pos_kb2_kernel(n_mom, beta=beta)
    lobe_half = min(math.pi, (4.0 * math.pi / float(n_mom)) * (1.0 + float(beta) / 3.0))
    phi = np.linspace(-lobe_half, lobe_half, 2049, dtype=np.float64)
    m = np.arange(1, n_mom, dtype=np.float64)
    K = g[0] + 2.0 * (np.cos(np.outer(phi, m)) @ g[1:])
    K = np.maximum(K, 0.0)
    norm = float(np.trapezoid(K, phi))
    if norm <= 0.0:
        return float(math.pi * a / float(n_mom))
    var_phi = float(np.trapezoid((K / norm) * (phi * phi), phi))
    return float(a * math.sqrt(max(var_phi, 0.0)))


def reconstruct_kpm_dos(
    moments: Sequence[float] | np.ndarray,
    e_grid: Sequence[float] | np.ndarray,
    a_scale: float,
    b_shift: float,
    *,
    kernel: str = "jackson",
    kernel_beta: float = 6.0,
) -> np.ndarray:
    """Reconstruct normalized DOS ``rho(E)`` from Chebyshev moments ``mu_n``.

    Uses Clenshaw evaluation of:

    .. math::

        \\rho(E) = \\frac{1}{\\pi a \\sqrt{1 - x^2}}
        \\left[ g_0 \\mu_0 + 2 \\sum_{n=1}^{N-1} g_n \\mu_n T_n(x) \\right],
        \\quad x = \\frac{E - b}{a}

    Normalized so that ``integral rho(E) dE = g_0 * mu_0 = 1`` when ``mu_0 = 1``.
    Points outside ``|x| < 1 - 1e-12`` are set to ``0.0``.
    """
    mu = np.asarray(moments, dtype=np.complex128).real.astype(np.float64, copy=False)
    if mu.ndim != 1 or mu.size < 1:
        raise ValueError(f"moments must be a non-empty 1D array, got shape {mu.shape}.")
    a = float(a_scale)
    b = float(b_shift)
    if not (math.isfinite(a) and a > 0.0):
        raise ValueError(f"a_scale must be finite and > 0, got {a_scale}.")
    if not math.isfinite(b):
        raise ValueError(f"b_shift must be finite, got {b_shift}.")

    k_name = str(kernel).strip().lower()
    if k_name == "jackson":
        g = jackson_kernel(mu.size)
    elif k_name == "lorentz":
        g = lorentz_kernel(mu.size)
    elif k_name in ("pos_kb2", "pos-kb2"):
        g = pos_kb2_kernel(mu.size, beta=kernel_beta)
    elif k_name in ("none", "dirichlet"):
        g = np.ones(mu.size, dtype=np.float64)
    else:
        raise ValueError(
            f"Unknown kernel {kernel!r}. Supported: 'jackson', 'pos_kb2', 'lorentz', 'none'/'dirichlet'."
        )

    e_arr = np.asarray(e_grid, dtype=np.float64)
    orig_shape = e_arr.shape
    e_flat = e_arr.reshape(-1)
    x = (e_flat - b) / a
    inside = np.abs(x) < (1.0 - 1e-12)

    coeffs = np.empty(mu.size, dtype=np.float64)
    coeffs[0] = g[0] * mu[0]
    if mu.size > 1:
        coeffs[1:] = 2.0 * g[1:] * mu[1:]

    dos = np.zeros_like(e_flat, dtype=np.float64)
    if np.any(inside):
        x_in = x[inside]
        poly = np.polynomial.chebyshev.chebval(x_in, coeffs)
        dos_in = poly / (math.pi * a * np.sqrt(1.0 - x_in * x_in))
        # Jackson, Pos-KB2, and Lorentz kernels are mathematically positive-definite;
        # snap tiny float32/endpoint roundoff noise without masking real spectral blowups.
        if k_name in ("jackson", "lorentz", "pos_kb2", "pos-kb2"):
            peak_pos = float(np.max(dos_in)) if dos_in.size else 0.0
            noise_floor = -1e-5 * max(1.0, peak_pos)
            dos_in = np.where((dos_in < 0.0) & (dos_in >= noise_floor), 0.0, dos_in)
        dos[inside] = dos_in

    return dos.reshape(orig_shape)


def _interpolate_valley_edges(
    e: np.ndarray,
    dos: np.ndarray,
    i0: int,
    thr: float,
) -> Optional[Tuple[float, float]]:
    """Expand from ``i0`` while ``dos < thr`` and linearly interpolate bounded edges."""
    if not math.isfinite(float(dos[i0])) or float(dos[i0]) >= thr:
        return None
    left = i0
    while left > 0 and dos[left] < thr:
        left -= 1
    right = i0
    while right < dos.size - 1 and dos[right] < thr:
        right += 1
    if dos[left] < thr or dos[right] < thr:
        return None

    if left < i0 and dos[left] != dos[left + 1]:
        e_left = float(
            e[left] + (thr - dos[left]) / (dos[left + 1] - dos[left]) * (e[left + 1] - e[left])
        )
    else:
        e_left = float(e[left])

    if right > i0 and dos[right] != dos[right - 1]:
        e_right = float(
            e[right - 1]
            + (thr - dos[right - 1]) / (dos[right] - dos[right - 1]) * (e[right] - e[right - 1])
        )
    else:
        e_right = float(e[right])

    return (e_left, e_right)


def estimate_dos_gap(
    e_grid: np.ndarray,
    dos_normalized: np.ndarray,
    a_scale: float,
    n_moments: int,
    *,
    gap_center_eV: float = 0.05,
    threshold_frac: float = 0.05,
    zero_threshold_frac: float = 0.01,
    deep_floor_frac: float = 1e-3,
    min_width_kpm_factor: float = 1.5,
    return_diagnostics: bool = False,
) -> Union[
    Tuple[float, Tuple[float, float]],
    Tuple[float, Tuple[float, float], Dict[str, Any]],
]:
    """Estimate the interior energy gap around ``gap_center_eV`` from KPM DOS.

    Computes the Jackson KPM resolution ``delta_E_kpm = pi * a_scale / n_moments``
    and mean DOS ``bar_rho = 1 / (2 * a_scale)``. To prevent hallucinating fake
    gaps on zero-gap semimetals (e.g. pure bulk HgTe), a true spectral gap is
    certified ONLY when ALL of the following hold:

    1. The minimum DOS inside the local search window around ``gap_center_eV``
       drops strictly below ``zero_threshold_frac * bar_rho`` (default ``0.01``).
    2. The bounded zero-DOS valley (``dos < zero_threshold_frac * bar_rho``)
       has width strictly greater than ``min_width_kpm_factor * delta_E_kpm``
       (default ``1.5 * delta_E_kpm``).
    3. ``gap_center_eV`` lies inside the zero-DOS valley, or within
       ``1.25 * delta_E_kpm`` of it while ``valley_min_dos < 0.5 * zero_threshold_frac * bar_rho``
       (preventing walking off a finite-DOS semimetallic band-touching point
       into a sparse light-band shoulder).
    4. The deep interior floor across the zero-DOS valley drops strictly below
       ``deep_floor_frac * bar_rho`` (default ``1e-3``), rejecting 3D
       light-mass semimetals such as pure bulk HgTe whose continuum DOS stays
       finite across the touching point.
    5. The band-edge crossing interval at ``threshold_frac * bar_rho``
       (default ``0.05``) is bounded on both sides and wider than
       ``min_width_kpm_factor * delta_E_kpm``.

    Returns ``(gap_eV, (e_left, e_right))`` by default (or a 3-tuple with
    diagnostics dict when ``return_diagnostics=True``). Returns
    ``(0.0, (gap_center_eV, gap_center_eV))`` whenever no true spectral gap is
    present.
    """
    center = float(gap_center_eV)
    a_val = float(a_scale)
    if not (math.isfinite(a_val) and a_val > 0.0):
        raise ValueError(f"a_scale must be finite and > 0, got {a_scale!r}.")
    n_mom = max(1, int(n_moments))
    delta_e_kpm = math.pi * a_val / float(n_mom)
    bar_rho = 1.0 / (2.0 * a_val)

    def _pack(
        gap_val: float,
        edges_val: Tuple[float, float],
        *,
        valley_min_dos: float,
        is_true_gap: bool,
        zero_valley_width_eV: float = 0.0,
        dos_at_center: float = 0.0,
    ) -> Union[
        Tuple[float, Tuple[float, float]],
        Tuple[float, Tuple[float, float], Dict[str, Any]],
    ]:
        if not return_diagnostics:
            return float(gap_val), edges_val
        return (
            float(gap_val),
            edges_val,
            {
                "valley_min_dos": float(valley_min_dos),
                "kpm_resolution_eV": float(delta_e_kpm),
                "is_true_gap": bool(is_true_gap),
                "bar_rho": float(bar_rho),
                "zero_valley_width_eV": float(zero_valley_width_eV),
                "dos_at_center": float(dos_at_center),
            },
        )

    e = np.asarray(e_grid, dtype=np.float64).reshape(-1)
    dos = np.asarray(dos_normalized, dtype=np.float64).reshape(-1)
    if e.size < 3 or e.size != dos.size:
        return _pack(0.0, (center, center), valley_min_dos=0.0, is_true_gap=False)

    # Ensure ascending energy order
    if e[0] > e[-1]:
        e = e[::-1]
        dos = dos[::-1]

    if center <= float(e[0]) or center >= float(e[-1]):
        return _pack(0.0, (center, center), valley_min_dos=0.0, is_true_gap=False)

    zero_frac = float(zero_threshold_frac)
    edge_frac = max(float(threshold_frac), zero_frac)
    zero_thr = zero_frac * bar_rho
    edge_thr = edge_frac * bar_rho
    min_width = float(min_width_kpm_factor) * delta_e_kpm

    de = float(np.median(np.abs(np.diff(e))))
    search_rad = max(1.5 * delta_e_kpm, de)

    i_center = int(np.argmin(np.abs(e - center)))
    dos_at_center = float(dos[i_center])

    win_idx = np.flatnonzero(np.abs(e - center) <= search_rad)
    if win_idx.size == 0:
        i0 = i_center
    else:
        i0 = int(win_idx[int(np.argmin(dos[win_idx]))])

    valley_min_dos = float(dos[i0])
    if not math.isfinite(valley_min_dos) or valley_min_dos >= zero_thr:
        return _pack(
            0.0,
            (center, center),
            valley_min_dos=valley_min_dos if math.isfinite(valley_min_dos) else 0.0,
            is_true_gap=False,
            dos_at_center=dos_at_center,
        )

    # Gate 2: Bounded zero-DOS valley strictly wider than min_width_kpm_factor * delta_E_kpm
    z_edges = _interpolate_valley_edges(e, dos, i0, zero_thr)
    if z_edges is None:
        return _pack(
            0.0,
            (center, center),
            valley_min_dos=valley_min_dos,
            is_true_gap=False,
            dos_at_center=dos_at_center,
        )
    z_left, z_right = z_edges
    zero_width = max(0.0, z_right - z_left)
    if zero_width <= min_width:
        return _pack(
            0.0,
            (center, center),
            valley_min_dos=valley_min_dos,
            is_true_gap=False,
            zero_valley_width_eV=zero_width,
            dos_at_center=dos_at_center,
        )

    # Gate 3: If gap_center_eV itself lies outside [z_left, z_right] (e.g. sitting on a
    # finite-DOS band edge or semimetallic Gamma_8 touching point), require BOTH that the
    # valley starts within 1.25 * delta_E_kpm AND that the local valley floor drops deeply
    # below 0.5 * zero_thr (rejecting semimetallic shoulders like bulk HgTe where dos at
    # +1.5*delta_E_kpm stays ~0.55-0.9% of bar_rho while true gaps drop to <0.4%).
    dist_to_zero_valley = max(z_left - center, center - z_right, 0.0)
    if dist_to_zero_valley > 0.0:
        if dist_to_zero_valley > 1.25 * delta_e_kpm or valley_min_dos >= 0.5 * zero_thr:
            return _pack(
                0.0,
                (center, center),
                valley_min_dos=valley_min_dos,
                is_true_gap=False,
                zero_valley_width_eV=zero_width,
                dos_at_center=dos_at_center,
            )

    # Gate 3b: Deep interior floor check. A true spectral gap wider than
    # min_width_kpm_factor * delta_E_kpm decays below deep_floor_frac * bar_rho
    # (default 1e-3 * bar_rho) at its interior floor, whereas a 3D light-mass
    # semimetal such as pure bulk HgTe (rho(E) ~ sqrt(E)) maintains a finite
    # continuum floor (> 0.19% of bar_rho) across the entire valley.
    in_zero_valley = (e >= z_left) & (e <= z_right)
    deep_valley_min_dos = (
        float(np.min(dos[in_zero_valley])) if np.any(in_zero_valley) else valley_min_dos
    )
    deep_floor_thr = min(zero_thr, float(deep_floor_frac) * bar_rho)
    if deep_valley_min_dos >= deep_floor_thr:
        return _pack(
            0.0,
            (center, center),
            valley_min_dos=valley_min_dos,
            is_true_gap=False,
            zero_valley_width_eV=zero_width,
            dos_at_center=dos_at_center,
        )

    # Gate 4: Band-edge crossing width at edge_thr = threshold_frac * bar_rho
    e_edges = _interpolate_valley_edges(e, dos, i0, edge_thr)
    if e_edges is None:
        return _pack(
            0.0,
            (center, center),
            valley_min_dos=valley_min_dos,
            is_true_gap=False,
            zero_valley_width_eV=zero_width,
            dos_at_center=dos_at_center,
        )
    e_left, e_right = e_edges
    gap = max(0.0, e_right - e_left)
    if gap <= min_width:
        return _pack(
            0.0,
            (center, center),
            valley_min_dos=valley_min_dos,
            is_true_gap=False,
            zero_valley_width_eV=zero_width,
            dos_at_center=dos_at_center,
        )

    return _pack(
        gap,
        (e_left, e_right),
        valley_min_dos=valley_min_dos,
        is_true_gap=True,
        zero_valley_width_eV=zero_width,
        dos_at_center=dos_at_center,
    )


def estimate_core_ldos_gap(
    e_grid: np.ndarray,
    core_ldos_normalized: np.ndarray,
    a_scale: float,
    n_moments: int,
    *,
    b_shift: float = 0.0,
    gap_center_eV: float = 0.05,
    edge_threshold_frac: float = 0.015,
    zero_threshold_frac: float = 0.01,
    deep_floor_frac: float = 1e-3,
    min_width_kpm_factor: float = 1.5,
    deconvolve_kpm: bool = True,
    return_diagnostics: bool = False,
) -> Union[
    Tuple[float, Tuple[float, float]],
    Tuple[float, Tuple[float, float], Dict[str, Any]],
]:
    """Estimate the QD core band gap from core-site-normalized LDOS (avoiding barrier dilution).

    In matrix-embedded CQD supercrystals (e.g. HgTe cores embedded in a wide-gap
    CdTe barrier comprising >80% of the supercell), global box-averaged DOS dilutes
    the low-degeneracy ``1S_e`` conduction miniband below ``0.05 * bar_rho``,
    causing global ``estimate_dos_gap`` to skip over the QD miniband to the
    barrier/``1P`` band edge (and invert disorder trends when broadening lowers
    the ``1S_e`` peak height).

    This estimator operates on ``core_ldos_normalized`` (normalized on core sites
    so ``integral rho_core(E) dE = 1``):

    1. Runs the exact same deep-valley true-gap certification gates as
       ``estimate_dos_gap`` (``zero_threshold_frac=0.01``, ``deep_floor_frac=1e-3``,
       ``min_width_kpm_factor=1.5``), ensuring zero false gaps on gapless
       semimetals such as pure bulk HgTe.
    2. Detects the raw valence and conduction crossings at a low core threshold
       ``edge_threshold_frac * bar_rho`` (default ``0.015``, well below the
       disorder-broadened ``1S_e`` miniband peak so it never skips over ``1S_e``).
    3. When ``deconvolve_kpm=True``, removes finite-``M`` Jackson kernel
       broadening (``sigma_J = (pi * a_scale / n_moments) * n_moments / (n_moments + 1)``,
       delta-peak ``HWHM_J = 1.1878 * sigma_J``) on each band edge independently:

       - **Isolated miniband peak** (local maximum within ``3.5 * delta_E_kpm``
         that falls below half-height on the far side, e.g. QD ``1S_e`` doublet):
         quadrature-deconvolves its gap-side half-maximum width
         ``w_int = sqrt(max(0, w_gap^2 - HWHM_J^2))`` relative to the peak center.
       - **Continuum/step band edge** (e.g. heavy-hole valence multiplet or bulk
         band edge): applies exact Gaussian-convolved step shift
         ``sqrt(2) * sigma_J * erfcinv(2 * tau / h_local)``.

    Returns ``(gap_eV, (e_left, e_right))`` by default, or a 3-tuple including
    diagnostics when ``return_diagnostics=True``.
    """
    center = float(gap_center_eV)
    a_val = float(a_scale)
    n_mom = max(1, int(n_moments))
    edge_frac = float(edge_threshold_frac)
    zero_frac = min(float(zero_threshold_frac), edge_frac)

    e = np.asarray(e_grid, dtype=np.float64).reshape(-1)
    dos = np.asarray(core_ldos_normalized, dtype=np.float64).reshape(-1)
    if e.size >= 2 and e[0] > e[-1]:
        e = e[::-1]
        dos = dos[::-1]

    raw_gap, raw_edges, diag = estimate_dos_gap(
        e,
        dos,
        a_val,
        n_mom,
        gap_center_eV=center,
        threshold_frac=edge_frac,
        zero_threshold_frac=zero_frac,
        deep_floor_frac=float(deep_floor_frac),
        min_width_kpm_factor=float(min_width_kpm_factor),
        return_diagnostics=True,
    )

    if not diag["is_true_gap"]:
        diag_out = {
            **diag,
            "raw_gap_eV": 0.0,
            "raw_edges_eV": (center, center),
            "valence_mode": None,
            "conduction_mode": None,
            "deconvolved": bool(deconvolve_kpm),
        }
        return (0.0, (center, center), diag_out) if return_diagnostics else (0.0, (center, center))

    e_left_raw, e_right_raw = raw_edges
    if not deconvolve_kpm or a_val <= 0.0:
        diag_out = {
            **diag,
            "raw_gap_eV": float(raw_gap),
            "raw_edges_eV": (float(e_left_raw), float(e_right_raw)),
            "valence_mode": "raw",
            "conduction_mode": "raw",
            "deconvolved": False,
        }
        return (
            (float(raw_gap), (float(e_left_raw), float(e_right_raw)), diag_out)
            if return_diagnostics
            else (float(raw_gap), (float(e_left_raw), float(e_right_raw)))
        )

    b_val = float(b_shift)
    delta_e_kpm = math.pi * a_val / float(n_mom)
    sigma_j = delta_e_kpm * float(n_mom) / float(n_mom + 1)
    hwhm_j = 1.1878 * sigma_j
    bar_rho = 1.0 / (2.0 * a_val)
    tau = edge_frac * bar_rho

    def _local_jackson_scale(e_loc: float) -> float:
        x_sc = (float(e_loc) - b_val) / a_val
        return math.sqrt(max(1e-6, 1.0 - min(0.9999, x_sc * x_sc)))

    def _refine_band_edge(e_raw: float, direction: int) -> Tuple[float, str, float]:
        loc_fac = _local_jackson_scale(e_raw)
        delta_loc = delta_e_kpm * loc_fac
        sigma_j_loc = sigma_j * loc_fac
        hwhm_j_loc = hwhm_j * loc_fac

        if direction > 0:
            win_idx = np.flatnonzero((e >= e_raw) & (e <= e_raw + 3.5 * delta_loc))
        else:
            win_idx = np.flatnonzero((e <= e_raw) & (e >= e_raw - 3.5 * delta_loc))
        if win_idx.size == 0:
            return float(e_raw), "raw", float(tau)

        i_pk = int(win_idx[int(np.argmax(dos[win_idx]))])
        e_pk = float(e[i_pk])
        h_pk = float(dos[i_pk])
        loc_fac_pk = _local_jackson_scale(e_pk)
        hwhm_j_pk = hwhm_j * loc_fac_pk

        if direction > 0:
            far_idx = np.flatnonzero((e > e_pk) & (e <= e_pk + 3.5 * delta_loc))
        else:
            far_idx = np.flatnonzero((e < e_pk) & (e >= e_pk - 3.5 * delta_loc))
        is_isolated_peak = bool(far_idx.size > 0 and float(np.min(dos[far_idx])) < 0.5 * h_pk)

        if is_isolated_peak and h_pk > 2.0 * tau:
            half_h = 0.5 * h_pk
            if direction > 0:
                k = i_pk
                while k > 0 and dos[k] >= half_h:
                    k -= 1
                if k < i_pk and dos[k + 1] != dos[k]:
                    e_hm = float(e[k] + (half_h - dos[k]) / (dos[k + 1] - dos[k]) * (e[k + 1] - e[k]))
                else:
                    e_hm = float(e[k])
                w_gap = max(0.0, e_pk - e_hm)
                w_int = math.sqrt(max(0.0, w_gap * w_gap - hwhm_j_pk * hwhm_j_pk))
                return float(e_pk - w_int), "isolated_peak", h_pk

            k = i_pk
            while k < e.size - 1 and dos[k] >= half_h:
                k += 1
            if k > i_pk and dos[k] != dos[k - 1]:
                e_hm = float(e[k - 1] + (half_h - dos[k - 1]) / (dos[k] - dos[k - 1]) * (e[k] - e[k - 1]))
            else:
                e_hm = float(e[k])
            w_gap = max(0.0, e_hm - e_pk)
            w_int = math.sqrt(max(0.0, w_gap * w_gap - hwhm_j_pk * hwhm_j_pk))
            return float(e_pk + w_int), "isolated_peak", h_pk

        # Continuum / step-like band edge: exact Gaussian-convolved step shift with local sqrt(1 - x^2) width
        ratio = min(0.99, max(1e-6, 2.0 * tau / max(h_pk, 2.0 * tau)))
        shift = math.sqrt(2.0) * sigma_j_loc * float(sp_special.erfcinv(ratio))
        return float(e_raw + direction * shift), "continuum_step", h_pk

    e_v, mode_v, h_v = _refine_band_edge(float(e_left_raw), -1)
    e_c, mode_c, h_c = _refine_band_edge(float(e_right_raw), +1)
    gap = max(0.0, e_c - e_v)

    diag_out = {
        **diag,
        "raw_gap_eV": float(raw_gap),
        "raw_edges_eV": (float(e_left_raw), float(e_right_raw)),
        "valence_mode": mode_v,
        "conduction_mode": mode_c,
        "valence_peak_over_bar": float(h_v / bar_rho),
        "conduction_peak_over_bar": float(h_c / bar_rho),
        "deconvolved": True,
    }
    return (float(gap), (e_v, e_c), diag_out) if return_diagnostics else (float(gap), (e_v, e_c))


def bandpass_chebyshev_coeffs(
    target_eV: float,
    half_width_eV: float,
    a_scale: float,
    b_shift: float,
    degree: int,
) -> np.ndarray:
    """Jackson-damped Chebyshev expansion of a bandpass filter peaking at ``target_eV``.

    Expands the indicator ``1_{[target_eV - half_width_eV, target_eV + half_width_eV]}``
    in Chebyshev polynomials ``T_0, ..., T_{degree}`` over ``[b_shift - a_scale,
    b_shift + a_scale]``, multiplies by the exact Jackson damping weights
    (eliminating Gibbs ringing and guaranteeing ``P(E) >= 0`` everywhere), and
    normalizes so that ``P(target_eV) == 1.0``.

    Returns a 1D ``float64`` array ``c`` of length ``degree + 1`` such that
    ``P(x) = sum_{n=0}^{degree} c[n] T_n(x)``.
    """
    deg = int(degree)
    if deg < 1:
        raise ValueError(f"degree must be >= 1, got {degree}.")
    a = float(a_scale)
    b = float(b_shift)
    t_e = float(target_eV)
    hw = float(half_width_eV)
    if not (math.isfinite(a) and a > 0.0):
        raise ValueError(f"a_scale must be finite and > 0, got {a_scale}.")
    if not math.isfinite(b):
        raise ValueError(f"b_shift must be finite, got {b_shift}.")
    if not math.isfinite(t_e):
        raise ValueError(f"target_eV must be finite, got {target_eV}.")
    if not (math.isfinite(hw) and hw > 0.0):
        raise ValueError(f"half_width_eV must be finite and > 0, got {half_width_eV}.")

    x1 = float(np.clip((t_e - hw - b) / a, -1.0, 1.0))
    x2 = float(np.clip((t_e + hw - b) / a, -1.0, 1.0))
    if x2 <= x1:
        raise ValueError(
            f"Bandpass window [{t_e - hw:.4f}, {t_e + hw:.4f}] eV does not overlap "
            f"rescaled spectral interval [{b - a:.4f}, {b + a:.4f}] eV."
        )

    # Map [x1, x2] -> [theta1, theta2] with x = cos(theta), 0 <= theta1 < theta2 <= pi
    theta1 = math.acos(x2)
    theta2 = math.acos(x1)
    theta_mid = 0.5 * (theta1 + theta2)
    dtheta = 0.5 * (theta2 - theta1)

    n = np.arange(deg + 1, dtype=np.float64)
    c = np.empty(deg + 1, dtype=np.float64)
    c[0] = (theta2 - theta1) / math.pi
    # Cancellation-free form of (2 / (pi * n)) * (sin(n * theta2) - sin(n * theta1))
    c[1:] = (4.0 / (math.pi * n[1:])) * np.cos(n[1:] * theta_mid) * np.sin(n[1:] * dtheta)

    # Apply Jackson damping to guarantee strict positivity and zero Gibbs sidelobes
    c *= jackson_kernel(deg + 1)

    # Normalize so the filter evaluates to 1.0 at target_eV (prevents c64 underflow)
    x0 = float(np.clip((t_e - b) / a, -1.0, 1.0))
    val0 = float(np.polynomial.chebyshev.chebval(x0, c))
    if val0 > 1e-15:
        c /= val0
    else:
        peak_est = float(np.max(np.abs(c)))
        if peak_est > 0.0:
            c /= peak_est
    return c


# ---------------------------------------------------------------------------
# Backend, dtype, bounds, mask, and streaming helpers
# ---------------------------------------------------------------------------

def _resolve_complex_dtype(dtype: Any) -> Tuple[np.dtype, str]:
    """Normalize complex dtype specification to ``(np.dtype, 'c64'|'c128')``."""
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key in ("c64", "complex64", "cf32"):
            return np.dtype(np.complex64), "c64"
        if key in ("c128", "complex128", "cf64"):
            return np.dtype(np.complex128), "c128"
        raise ValueError(f"Unsupported complex dtype {dtype!r}. Use 'c64' or 'c128'.")
    dt = np.dtype(dtype)
    if dt == np.dtype(np.complex64):
        return dt, "c64"
    if dt == np.dtype(np.complex128):
        return dt, "c128"
    raise ValueError(f"Unsupported complex dtype {dtype!r}. Use complex64 or complex128.")


_CUPY_NVRTC_STATUS: Dict[Tuple[int, str, str], bool] = {}


def _try_import_cupy() -> Optional[Any]:
    """Return CuPy module if installed and at least one CUDA GPU + NVRTC compiler is operational."""
    try:
        import cupy as cp  # type: ignore[import-not-found]
        if cp.cuda.runtime.getDeviceCount() > 0:
            if hasattr(cp, "RawKernel"):
                cache_key = (
                    id(cp),
                    os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                    os.environ.get("CUDA_PATH", ""),
                )
                ok = _CUPY_NVRTC_STATUS.get(cache_key)
                if ok is None:
                    try:
                        probe = cp.zeros((1,), dtype=cp.float32)
                        probe *= 1.0
                        ok = True
                    except Exception:
                        ok = False
                    _CUPY_NVRTC_STATUS[cache_key] = ok
                if not ok:
                    return None
            return cp
    except Exception:
        return None
    return None


def _stencil_supports_gpu(stencil: Any) -> bool:
    """Return True if the stencil exposes usable GPU matvec/Chebyshev methods."""
    if hasattr(stencil, "has_gpu") and not bool(getattr(stencil, "has_gpu")):
        return False
    return callable(getattr(stencil, "matvec_gpu", None)) and callable(
        getattr(stencil, "chebyshev_step_gpu", None)
    )


def _resolve_backend(backend: str, stencil: Any) -> Tuple[str, Optional[Any]]:
    """Resolve backend ('auto'|'cpu'|'gpu') to ``('cpu'|'gpu', cupy_or_None)``."""
    key = str(backend).strip().lower()
    if key not in ("auto", "cpu", "gpu"):
        raise ValueError(f"Unknown backend {backend!r}. Use 'auto', 'cpu', or 'gpu'.")
    if key == "cpu":
        return "cpu", None
    cp = _try_import_cupy()
    if key == "gpu":
        if cp is None:
            raise RuntimeError("backend='gpu' requested, but CuPy with an active CUDA GPU is unavailable.")
        if not _stencil_supports_gpu(stencil):
            raise RuntimeError(
                f"backend='gpu' requested, but stencil {type(stencil).__name__} does not support GPU."
            )
        return "gpu", cp
    # auto
    if cp is not None and _stencil_supports_gpu(stencil):
        return "gpu", cp
    return "cpu", None


def _resolve_spectral_bounds(
    stencil: Any,
    bounds: Optional[Tuple[float, float]],
    *,
    bounds_eps: float = 0.01,
) -> Tuple[float, float, Tuple[float, float]]:
    """Return ``(a_scale, b_shift, effective_bounds)`` with safe Chebyshev margin."""
    if bounds is None:
        raw = stencil.estimate_spectral_bounds()
    else:
        raw = bounds
    e_min = float(raw[0])
    e_max = float(raw[1])
    if not (math.isfinite(e_min) and math.isfinite(e_max) and e_min < e_max):
        raise ValueError(f"Spectral bounds must be finite (e_min, e_max) with e_min < e_max, got {raw!r}.")
    eps = float(bounds_eps)
    if not (0.0 <= eps < 1.0):
        raise ValueError(f"bounds_eps must lie in [0, 1), got {bounds_eps}.")

    b_shift = 0.5 * (e_max + e_min)
    a_scale = (e_max - e_min) / (2.0 - eps)
    eff_bounds = (b_shift - a_scale, b_shift + a_scale)
    return a_scale, b_shift, eff_bounds


def _stencil_bytes_per_matvec(stencil: Any, dtype_label: str, np_dtype: np.dtype) -> int:
    """Query ``stencil.bytes_per_matvec`` robustly across np.dtype/string signatures."""
    fn = getattr(stencil, "bytes_per_matvec", None)
    if callable(fn):
        for arg in (np_dtype, dtype_label):
            try:
                val = int(fn(arg))
                if val > 0:
                    return val
            except (TypeError, ValueError):
                continue
    return int(3 * int(stencil.dimension) * np_dtype.itemsize)


def _should_accumulate_on_host(
    accumulate_on_host: Union[str, bool],
    vec_bytes: int,
    free_vram_bytes: Optional[int],
    *,
    is_gpu: bool,
) -> bool:
    """Decide whether CheFSI accumulates ``y_acc`` in host RAM slabs vs GPU VRAM.

    When ``accumulate_on_host == "auto"`` on GPU, enables host-slab accumulation
    whenever ``3 * vec_bytes > 0.85 * free_vram_bytes``.
    """
    if isinstance(accumulate_on_host, (bool, np.bool_)):
        return bool(accumulate_on_host)
    if isinstance(accumulate_on_host, str):
        key = accumulate_on_host.strip().lower()
        if key == "auto":
            if not is_gpu or free_vram_bytes is None:
                return False
            return (3 * int(vec_bytes)) > (0.85 * float(free_vram_bytes))
        if key in ("true", "yes", "always", "host"):
            return True
        if key in ("false", "no", "never", "gpu", "device"):
            return False
    raise ValueError(
        f"accumulate_on_host must be 'auto', True, or False, got {accumulate_on_host!r}."
    )


def _prepare_site_mask(
    site_mask: Optional[np.ndarray],
    n_atoms: int,
    local_dim: int,
    dimension: int,
    grid_shape: Tuple[int, int, int],
) -> Optional[Tuple[np.ndarray, bool]]:
    """Validate ``site_mask`` and return ``(sqrt_weights, is_atom_level)`` on host."""
    if site_mask is None:
        return None
    raw = np.asarray(site_mask)
    if raw.dtype == np.bool_:
        w = raw.astype(np.float32, copy=False)
    else:
        if np.iscomplexobj(raw):
            raise ValueError("site_mask must be real non-negative weights or boolean.")
        w = raw.astype(np.float64, copy=False)
        if not np.isfinite(w).all() or np.any(w < 0.0):
            raise ValueError("site_mask must contain finite non-negative weights.")

    if w.size == n_atoms:
        if w.shape not in ((n_atoms,), (*grid_shape, 2)):
            w = w.reshape(n_atoms)
        else:
            w = w.reshape(n_atoms)
        is_atom_level = True
    elif w.size == dimension:
        w = w.reshape(dimension)
        is_atom_level = False
    else:
        raise ValueError(
            f"site_mask has size {w.size}, expected n_atoms={n_atoms} "
            f"(or shape {(*grid_shape, 2)}) or dimension={dimension}."
        )

    if float(np.sum(w, dtype=np.float64)) <= 0.0:
        raise ValueError("site_mask has zero total weight; at least one site must be active.")

    sqrt_w = w if raw.dtype == np.bool_ else np.sqrt(w)
    return np.ascontiguousarray(sqrt_w), is_atom_level


# ---------------------------------------------------------------------------
# Host (CPU / NumPy) memory-bounded linear algebra helpers
# ---------------------------------------------------------------------------

def _host_vdot_c128(a: np.ndarray, b: np.ndarray) -> complex:
    """Compute ``<a | b>`` in ``complex128`` without allocating a full-vector copy."""
    a1 = a.reshape(-1)
    b1 = b.reshape(-1)
    if a1.dtype == np.complex128 and b1.dtype == np.complex128:
        return complex(np.vdot(a1, b1))
    n = a1.size
    if n <= _DEFAULT_CPU_DOT_ELEMS:
        return complex(np.vdot(a1.astype(np.complex128), b1.astype(np.complex128)))
    acc = 0.0 + 0.0j
    for s in range(0, n, _DEFAULT_CPU_DOT_ELEMS):
        e = min(s + _DEFAULT_CPU_DOT_ELEMS, n)
        acc += complex(np.vdot(a1[s:e].astype(np.complex128), b1[s:e].astype(np.complex128)))
    return acc


def _host_norm2_f64(a: np.ndarray) -> float:
    """Compute ``||a||_2^2`` in ``float64`` without full-vector temporaries."""
    a1 = a.reshape(-1)
    if a1.dtype == np.complex128:
        ar = a1.view(np.float64)
        return float(np.dot(ar, ar))
    n = a1.size
    ar = a1.view(np.float32)
    n2 = ar.size
    step = 2 * _DEFAULT_CPU_DOT_ELEMS
    if n2 <= step:
        a64 = ar.astype(np.float64)
        return float(np.dot(a64, a64))
    acc = 0.0
    for s in range(0, n2, step):
        e = min(s + step, n2)
        a64 = ar[s:e].astype(np.float64)
        acc += float(np.dot(a64, a64))
    return acc


def _host_axpy_inplace(y: np.ndarray, alpha: complex, x: np.ndarray) -> None:
    """Compute ``y += alpha * x`` in-place in host RAM without full-vector temporaries."""
    y1 = y.reshape(-1)
    x1 = x.reshape(-1)
    a_dt = y1.dtype.type(alpha)
    n = y1.size
    for s in range(0, n, _DEFAULT_CPU_AXPY_ELEMS):
        e = min(s + _DEFAULT_CPU_AXPY_ELEMS, n)
        y1[s:e] += a_dt * x1[s:e]


def _host_fill_random_phase(
    out: np.ndarray,
    rng: np.random.Generator,
    *,
    mask_info: Optional[Tuple[np.ndarray, bool]],
    local_dim: int,
) -> None:
    """Fill host vector ``out`` with unit-norm Hutchinson random phase ``exp(i * theta)``."""
    out1 = out.reshape(-1)
    dim = out1.size
    real_dt = np.float32 if out1.dtype == np.complex64 else np.float64
    slab_elems = max(local_dim, (_DEFAULT_CPU_AXPY_ELEMS // local_dim) * local_dim)
    two_pi = real_dt(2.0 * math.pi)

    norm2 = 0.0
    for s in range(0, dim, slab_elems):
        e = min(s + slab_elems, dim)
        n_cur = e - s
        theta = rng.random(n_cur, dtype=real_dt)
        theta *= two_pi
        out1.real[s:e] = np.cos(theta)
        out1.imag[s:e] = np.sin(theta)
        if mask_info is not None:
            sqrt_w, is_atom_level = mask_info
            if is_atom_level:
                w_slab = np.repeat(sqrt_w[s // local_dim : e // local_dim], local_dim)
            else:
                w_slab = sqrt_w[s:e]
            w_cast = w_slab.astype(real_dt, copy=False)
            out1.real[s:e] *= w_cast
            out1.imag[s:e] *= w_cast
        norm2 += _host_norm2_f64(out1[s:e])

    inv_norm = real_dt(1.0 / math.sqrt(norm2))
    out1.view(real_dt)[:] *= inv_norm


def _host_fill_random_gaussian(
    out: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Fill a 1D host complex vector with unit-norm complex Gaussian entries in slabs."""
    out1 = out.reshape(-1)
    dim = out1.size
    real_dt = np.float32 if out1.dtype == np.complex64 else np.float64
    norm2 = 0.0
    for s in range(0, dim, _DEFAULT_CPU_AXPY_ELEMS):
        e = min(s + _DEFAULT_CPU_AXPY_ELEMS, dim)
        n_cur = e - s
        out1.real[s:e] = rng.standard_normal(n_cur, dtype=real_dt)
        out1.imag[s:e] = rng.standard_normal(n_cur, dtype=real_dt)
        norm2 += _host_norm2_f64(out1[s:e])
    inv_norm = real_dt(1.0 / math.sqrt(norm2))
    out1.view(real_dt)[:] *= inv_norm


def _host_mgs2_inplace(V: np.ndarray, rng: np.random.Generator) -> None:
    """Two-pass Modified Gram-Schmidt orthonormalization of rows of ``V`` (shape ``(m, D)``)."""
    m, _ = V.shape
    real_dt = np.float32 if V.dtype == np.complex64 else np.float64
    for j in range(m):
        for _ in range(2):
            for i in range(j):
                hij = _host_vdot_c128(V[i], V[j])
                if hij != 0.0:
                    _host_axpy_inplace(V[j], -hij, V[i])
        nrm2 = _host_norm2_f64(V[j])
        if nrm2 <= 1e-24:
            # Rank-deficient column recovery with deterministic fresh vector
            _host_fill_random_gaussian(V[j], rng)
            for _ in range(2):
                for i in range(j):
                    hij = _host_vdot_c128(V[i], V[j])
                    if hij != 0.0:
                        _host_axpy_inplace(V[j], -hij, V[i])
            nrm2 = _host_norm2_f64(V[j])
        inv_nrm = real_dt(1.0 / math.sqrt(max(nrm2, 1e-30)))
        V[j].view(real_dt)[:] *= inv_nrm


def _host_rotate_inplace(V: np.ndarray, Z: np.ndarray, *, max_slab_bytes: int = 64 * 1024 * 1024) -> None:
    """Replace ``V`` (shape ``(m, D)``) in-place with ``Z.T @ V`` in RAM-bounded slabs."""
    m, dim = V.shape
    Zt = np.ascontiguousarray(Z.T, dtype=V.dtype)
    slab_cols = max(1, int(max_slab_bytes) // max(1, m * V.dtype.itemsize))
    for s in range(0, dim, slab_cols):
        e = min(s + slab_cols, dim)
        V[:, s:e] = Zt @ V[:, s:e]


def _host_permute_rows_inplace(
    V: np.ndarray,
    perm: Sequence[int],
    *,
    max_slab_bytes: int = 64 * 1024 * 1024,
) -> None:
    """Permute rows of ``V`` (shape ``(m, D)``) in-place in RAM-bounded slabs."""
    m, dim = V.shape
    perm_arr = np.asarray(perm, dtype=np.intp)
    if np.array_equal(perm_arr, np.arange(m, dtype=np.intp)):
        return
    slab_cols = max(1, int(max_slab_bytes) // max(1, m * V.dtype.itemsize))
    for s in range(0, dim, slab_cols):
        e = min(s + slab_cols, dim)
        V[:, s:e] = V[perm_arr, s:e]


# ---------------------------------------------------------------------------
# GPU (CuPy) zero-temporary & pinned-slab helpers
# ---------------------------------------------------------------------------

def _gpu_sync(cp: Any) -> None:
    cp.cuda.Stream.null.synchronize()


def _gpu_free_vram_bytes(cp: Any) -> int:
    try:
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass
    free_b, _ = cp.cuda.runtime.memGetInfo()
    return int(free_b)


def _gpu_vram_used_gb(cp: Any) -> float:
    free_b, total_b = cp.cuda.runtime.memGetInfo()
    pool_used = 0
    try:
        pool_used = int(cp.get_default_memory_pool().used_bytes())
    except Exception:
        pass
    used_b = max(int(total_b) - int(free_b), pool_used)
    return float(used_b) / float(1024 ** 3)


def _get_gpu_real_kernels(cp: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Lazily compile real-view scale-shift and real-scalar AXPY ElementwiseKernels."""
    if "scale_shift" not in _CUPY_KERNELS:
        try:
            _CUPY_KERNELS["scale_shift"] = cp.ElementwiseKernel(
                "T x, T neg_b, T inv_a",
                "T y",
                "y = (y + neg_b * x) * inv_a;",
                "kane3d_kpm_scale_shift_real",
            )
            _CUPY_KERNELS["axpy_real"] = cp.ElementwiseKernel(
                "T x, T alpha",
                "T y",
                "y += alpha * x;",
                "kane3d_chefsi_axpy_real",
            )
        except Exception:
            _CUPY_KERNELS["scale_shift"] = None
            _CUPY_KERNELS["axpy_real"] = None
    return _CUPY_KERNELS["scale_shift"], _CUPY_KERNELS["axpy_real"]


def _gpu_scale_shift_inplace(
    cp: Any,
    y: Any,
    x: Any,
    a_scale: float,
    b_shift: float,
) -> None:
    """In-place ``y = (y - b_shift * x) / a_scale`` with zero full-vector temp VRAM."""
    real_dt = cp.float32 if y.dtype == cp.complex64 else cp.float64
    yr = y.reshape(-1).view(real_dt)
    xr = x.reshape(-1).view(real_dt)
    neg_b = real_dt(-b_shift)
    inv_a = real_dt(1.0 / a_scale)

    k_ss, _ = _get_gpu_real_kernels(cp)
    if k_ss is not None:
        k_ss(xr, neg_b, inv_a, yr)
        return

    slab_reals = max(2, _DEFAULT_GPU_SLAB_BYTES // np.dtype(real_dt).itemsize)
    n = yr.size
    for s in range(0, n, slab_reals):
        e = min(s + slab_reals, n)
        yr[s:e] += neg_b * xr[s:e]
        yr[s:e] *= inv_a


def _gpu_axpy_real_inplace(cp: Any, y: Any, alpha: float, x: Any) -> None:
    """In-place ``y += alpha * x`` for real scalar ``alpha`` with zero full-vector temp VRAM."""
    if alpha == 0.0:
        return
    real_dt = cp.float32 if y.dtype == cp.complex64 else cp.float64
    yr = y.reshape(-1).view(real_dt)
    xr = x.reshape(-1).view(real_dt)
    a_val = real_dt(alpha)

    _, k_axpy = _get_gpu_real_kernels(cp)
    if k_axpy is not None:
        k_axpy(xr, a_val, yr)
        return

    slab_reals = max(2, _DEFAULT_GPU_SLAB_BYTES // np.dtype(real_dt).itemsize)
    n = yr.size
    for s in range(0, n, slab_reals):
        e = min(s + slab_reals, n)
        yr[s:e] += a_val * xr[s:e]


def _gpu_vdot_c128(cp: Any, a: Any, b: Any, *, slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES) -> complex:
    """Compute ``<a | b>`` on GPU promoting each bounded slab to ``complex128`` before ``cp.vdot``.

    Eliminates ``float32`` accumulation drift in ``complex64`` runs (Defect #7).
    """
    a1 = a.reshape(-1)
    b1 = b.reshape(-1)
    n = int(a1.size)
    if a1.dtype == cp.complex128 and b1.dtype == cp.complex128:
        slab_elems = max(1, int(slab_bytes) // 16)
        if n <= slab_elems:
            return complex(cp.vdot(a1, b1).item())
        n_slabs = (n + slab_elems - 1) // slab_elems
        partials = cp.empty(n_slabs, dtype=cp.complex128)
        for idx, s in enumerate(range(0, n, slab_elems)):
            e = min(s + slab_elems, n)
            partials[idx] = cp.vdot(a1[s:e], b1[s:e])
        return complex(partials.sum().item())

    # Promote each bounded slab to complex128 BEFORE cp.vdot (both slabs <= slab_bytes total)
    slab_elems = max(1, int(slab_bytes) // 32)
    if n <= slab_elems:
        a128 = cp.asarray(a1, dtype=cp.complex128)
        b128 = cp.asarray(b1, dtype=cp.complex128)
        return complex(cp.vdot(a128, b128).item())
    n_slabs = (n + slab_elems - 1) // slab_elems
    partials = cp.empty(n_slabs, dtype=cp.complex128)
    for idx, s in enumerate(range(0, n, slab_elems)):
        e = min(s + slab_elems, n)
        a128 = cp.asarray(a1[s:e], dtype=cp.complex128)
        b128 = cp.asarray(b1[s:e], dtype=cp.complex128)
        partials[idx] = cp.vdot(a128, b128)
    return complex(partials.sum().item())


def _gpu_norm2_f64(cp: Any, a: Any, *, slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES) -> float:
    """Compute ``||a||_2^2`` on GPU promoting each bounded slab to ``float64`` before ``cp.dot``.

    Eliminates ``float32`` accumulation drift in ``complex64`` runs (Defect #7).
    """
    a1 = a.reshape(-1)
    real_dt = cp.float32 if a1.dtype == cp.complex64 else cp.float64
    ar = a1.view(real_dt)
    n = int(ar.size)
    slab_reals = max(2, int(slab_bytes) // 8)  # promoted float64 slab <= slab_bytes
    if real_dt == cp.float64:
        if n <= slab_reals:
            return float(cp.dot(ar, ar).item())
        n_slabs = (n + slab_reals - 1) // slab_reals
        partials = cp.empty(n_slabs, dtype=cp.float64)
        for idx, s in enumerate(range(0, n, slab_reals)):
            e = min(s + slab_reals, n)
            partials[idx] = cp.dot(ar[s:e], ar[s:e])
        return float(partials.sum().item())

    if n <= slab_reals:
        a64 = cp.asarray(ar, dtype=cp.float64)
        return float(cp.dot(a64, a64).item())
    n_slabs = (n + slab_reals - 1) // slab_reals
    partials = cp.empty(n_slabs, dtype=cp.float64)
    for idx, s in enumerate(range(0, n, slab_reals)):
        e = min(s + slab_reals, n)
        a64 = cp.asarray(ar[s:e], dtype=cp.float64)
        partials[idx] = cp.dot(a64, a64)
    return float(partials.sum().item())


def _gpu_residual_norm_f64(
    cp: Any,
    hv: Any,
    v: Any,
    energy: float,
    *,
    slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES,
) -> float:
    """Compute ``||hv - energy * v||_2`` on GPU in bounded ``float64``-promoted slabs."""
    real_dt = cp.float32 if hv.dtype == cp.complex64 else cp.float64
    hvr = hv.reshape(-1).view(real_dt)
    vr = v.reshape(-1).view(real_dt)
    e_val = cp.float64(energy)
    n = int(hvr.size)
    slab_reals = max(2, int(slab_bytes) // 16)
    n_slabs = (n + slab_reals - 1) // slab_reals
    partials = cp.empty(n_slabs, dtype=cp.float64)
    for idx, s in enumerate(range(0, n, slab_reals)):
        e = min(s + slab_reals, n)
        h64 = cp.asarray(hvr[s:e], dtype=cp.float64)
        v64 = cp.asarray(vr[s:e], dtype=cp.float64)
        diff = h64 - e_val * v64
        partials[idx] = cp.dot(diff, diff)
    return math.sqrt(max(0.0, float(partials.sum().item())))


def _gpu_fill_random_phase(
    cp: Any,
    out: Any,
    sample_seed: int,
    *,
    mask_info: Optional[Tuple[np.ndarray, bool]],
    local_dim: int,
    slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES,
) -> None:
    """Generate unit-norm Hutchinson random phase ``exp(i * theta)`` directly on GPU in slabs."""
    out1 = out.reshape(-1)
    dim = int(out1.size)
    real_dt = cp.float32 if out1.dtype == cp.complex64 else cp.float64
    itemsize = int(out1.dtype.itemsize)
    slab_elems = max(local_dim, (int(slab_bytes) // max(itemsize, 16) // local_dim) * local_dim)

    try:
        cp_rng = cp.random.default_rng(int(sample_seed))
        use_gen = True
    except AttributeError:
        cp_rng = cp.random.RandomState(int(sample_seed) & 0xFFFFFFFF)
        use_gen = False

    two_pi = real_dt(2.0 * math.pi)
    n_slabs = (dim + slab_elems - 1) // slab_elems
    norm_partials = cp.empty(n_slabs, dtype=cp.float64)

    for idx, s in enumerate(range(0, dim, slab_elems)):
        e = min(s + slab_elems, dim)
        n_cur = e - s
        if use_gen:
            theta = cp_rng.random(n_cur, dtype=real_dt)
        else:
            theta = cp_rng.random_sample(n_cur, dtype=real_dt)
        theta *= two_pi
        sr = out1[s:e].view(real_dt)
        sr[0::2] = cp.cos(theta)
        sr[1::2] = cp.sin(theta)
        if mask_info is not None:
            sqrt_w, is_atom_level = mask_info
            if is_atom_level:
                w_gpu = cp.asarray(sqrt_w[s // local_dim : e // local_dim], dtype=real_dt)
                w_gpu = cp.repeat(w_gpu, local_dim)
            else:
                w_gpu = cp.asarray(sqrt_w[s:e], dtype=real_dt)
            sr[0::2] *= w_gpu
            sr[1::2] *= w_gpu
        sr64 = cp.asarray(sr, dtype=cp.float64) if real_dt == cp.float32 else sr
        norm_partials[idx] = cp.dot(sr64, sr64)

    norm2 = float(norm_partials.sum().item())
    inv_norm = real_dt(1.0 / math.sqrt(max(norm2, 1e-30)))
    out1.view(real_dt)[:] *= inv_norm


def _alloc_pinned_slab(
    cp: Optional[Any],
    n_elems: int,
    np_dtype: np.dtype,
) -> Tuple[np.ndarray, Any]:
    """Allocate a pinned host NumPy staging buffer (or plain NumPy array on CPU).

    Returns ``(slab_array, memory_handle)``; caller must keep ``memory_handle``
    alive for the lifetime of ``slab_array``.
    """
    n_bytes = int(n_elems) * int(np_dtype.itemsize)
    if cp is not None:
        try:
            mem = cp.cuda.alloc_pinned_memory(n_bytes)
            arr = np.frombuffer(mem, dtype=np_dtype, count=int(n_elems))
            return arr, mem
        except Exception:
            pass
    arr = np.empty(int(n_elems), dtype=np_dtype)
    return arr, None


def _gpu_upload_vector(dst_gpu: Any, src_host: np.ndarray, slab_host: Optional[np.ndarray]) -> None:
    """Copy 1D host array into preallocated GPU vector via pinned slabs."""
    src1 = src_host.reshape(-1)
    dst1 = dst_gpu.reshape(-1)
    if slab_host is None or src1.size <= slab_host.size:
        dst1.set(src1)
        return
    step = slab_host.size
    n = src1.size
    for s in range(0, n, step):
        e = min(s + step, n)
        cnt = e - s
        np.copyto(slab_host[:cnt], src1[s:e])
        dst1[s:e].set(slab_host[:cnt])


def _gpu_download_vector(dst_host: np.ndarray, src_gpu: Any, slab_host: Optional[np.ndarray]) -> None:
    """Copy 1D GPU vector into preallocated host array via pinned slabs."""
    dst1 = dst_host.reshape(-1)
    src1 = src_gpu.reshape(-1)
    if slab_host is None or dst1.size <= slab_host.size:
        src1.get(out=dst1)
        return
    step = slab_host.size
    n = dst1.size
    for s in range(0, n, step):
        e = min(s + step, n)
        cnt = e - s
        src1[s:e].get(out=slab_host[:cnt])
        np.copyto(dst1[s:e], slab_host[:cnt])


def _gpu_stream_axpy_to_host(
    dst_host: np.ndarray,
    alpha: float,
    src_gpu: Any,
    slab_host: np.ndarray,
) -> None:
    """Accumulate ``dst_host += alpha * src_gpu`` via pinned slabs (zero extra host alloc)."""
    if alpha == 0.0:
        return
    dst1 = dst_host.reshape(-1)
    src1 = src_gpu.reshape(-1)
    real_dt = np.float32 if dst1.dtype == np.complex64 else np.float64
    a_val = real_dt(alpha)
    step = slab_host.size
    n = dst1.size
    for s in range(0, n, step):
        e = min(s + step, n)
        cnt = e - s
        slab = slab_host[:cnt]
        src1[s:e].get(out=slab)
        slab.view(real_dt)[:] *= a_val
        dst1[s:e] += slab


def _call_chebyshev_step(
    step_fn: Any,
    v_cur: Any,
    v_old: Any,
    a_scale: float,
    b_shift: float,
) -> Tuple[Any, Any]:
    """Invoke ``chebyshev_step_*(v_cur, v_old, a_scale, b_shift)`` and swap ``(v_old, v_cur)``.

    Compatible with implementations that mutate ``v_old`` in-place and return
    either ``None`` or ``v_old``, as well as implementations returning a new array.
    """
    res = step_fn(v_cur, v_old, float(a_scale), float(b_shift))
    v_next = v_old if res is None else res.reshape(-1)
    return v_cur, v_next


def _to_float_scalar(val: Any) -> float:
    """Convert Python float, NumPy scalar, or 0D CuPy scalar to Python ``float``."""
    if hasattr(val, "item"):
        return float(np.real(val.item()))
    return float(np.real(val))


def _call_chebyshev_step_fused_gpu(
    fused_fn: Any,
    v_cur: Any,
    v_old: Any,
    a_scale: float,
    b_shift: float,
    *,
    norm2_dev: Any = None,
    dot_dev: Any = None,
) -> Tuple[Any, Any, float, float]:
    """Invoke ``chebyshev_step_fused_gpu(v_cur, v_old, a_scale, b_shift[, norm2_dev, dot_dev])``.

    Returns ``(new_v_old, new_v_cur, norm2_cur, re_vdot_new_cur)`` where:
    - ``norm2_cur = ||v_cur||_2^2`` (before swap)
    - ``re_vdot_new_cur = Re<v_next | v_cur>``
    - ``new_v_old = v_cur``, ``new_v_cur = v_next`` (swapped for next step).

    Supports fused kernels returning ``(norm2_cur, re_vdot)`` (including 1-element
    ``float64`` CuPy device arrays as in Worker 2's ``MatrixFreeZincblendeStencil``),
    ``(v_next, norm2_cur, re_vdot)``, ``(norm2_cur, re_vdot, v_next)``, or a dict.
    """
    if norm2_dev is not None and dot_dev is not None:
        try:
            res = fused_fn(v_cur, v_old, float(a_scale), float(b_shift), norm2_dev, dot_dev)
        except TypeError:
            res = fused_fn(v_cur, v_old, float(a_scale), float(b_shift))
    else:
        res = fused_fn(v_cur, v_old, float(a_scale), float(b_shift))
    if isinstance(res, Mapping):
        norm2 = _to_float_scalar(
            res.get("norm2_cur", res.get("norm2", res.get("v_cur_norm2", 0.0)))
        )
        dot_re = _to_float_scalar(
            res.get("dot_new_cur", res.get("re_vdot", res.get("dot", res.get("vdot_re", 0.0))))
        )
        v_next = res.get("v_next", v_old)
        v_next = v_old if v_next is None else v_next.reshape(-1)
        return v_cur, v_next, norm2, dot_re
    if isinstance(res, (tuple, list)):
        if len(res) == 2:
            return v_cur, v_old, _to_float_scalar(res[0]), _to_float_scalar(res[1])
        if len(res) == 3:
            if hasattr(res[0], "shape") and getattr(res[0], "size", 0) == getattr(v_old, "size", -1):
                return v_cur, res[0].reshape(-1), _to_float_scalar(res[1]), _to_float_scalar(res[2])
            if hasattr(res[2], "shape") and getattr(res[2], "size", 0) == getattr(v_old, "size", -1):
                return v_cur, res[2].reshape(-1), _to_float_scalar(res[0]), _to_float_scalar(res[1])
            return v_cur, v_old, _to_float_scalar(res[0]), _to_float_scalar(res[1])
    raise TypeError(
        f"Unexpected return value from chebyshev_step_fused_gpu: {type(res).__name__}."
    )


# ---------------------------------------------------------------------------
# Active-site (vacuum-aware) masking helpers (duck-typed for Worker 2 stencils)
# ---------------------------------------------------------------------------

def _get_stencil_active_atom_mask(stencil: Any) -> Optional[np.ndarray]:
    """Return a 1D bool mask of shape ``(n_atoms,)`` when ``stencil.has_vacuum`` is True."""
    if not bool(getattr(stencil, "has_vacuum", False)):
        return None
    attr = getattr(stencil, "active_atom_mask_cpu", None)
    if attr is None:
        return None
    raw = attr() if callable(attr) else attr
    if raw is None:
        return None
    mask = np.asarray(raw, dtype=bool).reshape(-1)
    n_atoms = int(stencil.n_atoms)
    if mask.size != n_atoms:
        raise ValueError(
            f"stencil.active_atom_mask_cpu has size {mask.size}, expected n_atoms={n_atoms}."
        )
    return np.ascontiguousarray(mask)


def _build_active_dof_mask_gpu(
    cp: Any,
    active_mask: Optional[np.ndarray],
    local_dim: int,
    real_dt: Any,
) -> Any:
    """Upload repeated active DOF mask ``(dim * 2,)`` to GPU (call inside transfer timer)."""
    if active_mask is None:
        return None
    host_rep = np.repeat(np.asarray(active_mask, dtype=np.float32), int(local_dim) * 2)
    return cp.asarray(host_rep, dtype=real_dt)


def _apply_active_dof_mask_gpu_inplace(vec: Any, active_dof_real_gpu: Any, real_dt: Any) -> None:
    """Zero inactive vacuum entries on GPU using pre-uploaded real-view mask (100% device kernel)."""
    if active_dof_real_gpu is None:
        return
    vec.reshape(-1).view(real_dt)[:] *= active_dof_real_gpu


def _gpu_norm2_dev_f64(cp: Any, vec: Any, *, slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES) -> Any:
    """Compute ``||vec||_2^2`` as a 0D ``cp.float64`` device array with ZERO host sync."""
    v1 = vec.reshape(-1)
    real_dt = cp.float32 if v1.dtype == cp.complex64 else cp.float64
    vr = v1.view(real_dt)
    n2 = int(vr.size)
    slab_r = max(2, (int(slab_bytes) // 8 // 2) * 2)
    if n2 <= slab_r:
        v64 = vr if real_dt == cp.float64 else vr.astype(cp.float64)
        return cp.dot(v64, v64)
    n_slabs = (n2 + slab_r - 1) // slab_r
    partials = cp.empty(n_slabs, dtype=cp.float64)
    for idx, s in enumerate(range(0, n2, slab_r)):
        e = min(s + slab_r, n2)
        v64 = vr[s:e] if real_dt == cp.float64 else vr[s:e].astype(cp.float64)
        partials[idx] = cp.dot(v64, v64)
    return partials.sum()


def _gpu_vdot_real_dev_f64(
    cp: Any,
    a: Any,
    b: Any,
    *,
    slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES,
) -> Any:
    """Compute ``Re(<a | b>)`` as a 0D ``cp.float64`` device array with ZERO host sync."""
    a1 = a.reshape(-1)
    b1 = b.reshape(-1)
    real_dt = cp.float32 if a1.dtype == cp.complex64 else cp.float64
    ar = a1.view(real_dt)
    br = b1.view(real_dt)
    n2 = int(ar.size)
    slab_r = max(2, (int(slab_bytes) // 8 // 2) * 2)
    if n2 <= slab_r:
        a64 = ar if real_dt == cp.float64 else ar.astype(cp.float64)
        b64 = br if real_dt == cp.float64 else br.astype(cp.float64)
        return cp.dot(a64, b64)
    n_slabs = (n2 + slab_r - 1) // slab_r
    partials = cp.empty(n_slabs, dtype=cp.float64)
    for idx, s in enumerate(range(0, n2, slab_r)):
        e = min(s + slab_r, n2)
        a64 = ar[s:e] if real_dt == cp.float64 else ar[s:e].astype(cp.float64)
        b64 = br[s:e] if real_dt == cp.float64 else br[s:e].astype(cp.float64)
        partials[idx] = cp.dot(a64, b64)
    return partials.sum()


def _zero_vacuum_vector_inplace(
    stencil: Any,
    vec: Any,
    *,
    is_gpu: bool,
    cp: Optional[Any],
    active_mask: Optional[np.ndarray] = None,
    active_dof_real_gpu: Any = None,
) -> None:
    """Zero inactive vacuum sites on ``vec`` in-place if ``stencil.has_vacuum`` is True."""
    if not bool(getattr(stencil, "has_vacuum", False)):
        return
    if is_gpu and active_dof_real_gpu is not None:
        assert cp is not None
        real_dt = cp.float32 if vec.dtype == cp.complex64 else cp.float64
        _apply_active_dof_mask_gpu_inplace(vec, active_dof_real_gpu, real_dt)
        return
    zero_fn = getattr(stencil, "zero_vacuum_inplace", None)
    if callable(zero_fn):
        try:
            zero_fn(vec)
            return
        except (TypeError, ValueError, AttributeError, NotImplementedError):
            pass
    mask = active_mask if active_mask is not None else _get_stencil_active_atom_mask(stencil)
    if mask is None:
        return
    local_dim = int(stencil.local_dim)
    vec1 = vec.reshape(-1)
    dim = int(vec1.size)
    if is_gpu:
        assert cp is not None
        real_dt = cp.float32 if vec1.dtype == cp.complex64 else cp.float64
        slab_elems = max(
            local_dim,
            (_DEFAULT_GPU_SLAB_BYTES // max(int(vec1.dtype.itemsize), 8) // local_dim) * local_dim,
        )
        for s in range(0, dim, slab_elems):
            e = min(s + slab_elems, dim)
            m_gpu = cp.repeat(
                cp.asarray(mask[s // local_dim : e // local_dim], dtype=real_dt),
                local_dim,
            )
            sr = vec1[s:e].view(real_dt)
            sr[0::2] *= m_gpu
            sr[1::2] *= m_gpu
    else:
        real_dt = np.float32 if vec1.dtype == np.complex64 else np.float64
        slab_elems = max(local_dim, (_DEFAULT_CPU_AXPY_ELEMS // local_dim) * local_dim)
        for s in range(0, dim, slab_elems):
            e = min(s + slab_elems, dim)
            m_cpu = np.repeat(
                mask[s // local_dim : e // local_dim].astype(real_dt, copy=False),
                local_dim,
            )
            vec1.real[s:e] *= m_cpu
            vec1.imag[s:e] *= m_cpu


def _combine_site_and_active_mask(
    site_mask: Optional[np.ndarray],
    active_atom_mask: Optional[np.ndarray],
    n_atoms: int,
    local_dim: int,
    dimension: int,
    grid_shape: Tuple[int, int, int],
) -> Optional[Tuple[np.ndarray, bool]]:
    """Combine user ``site_mask`` with optional ``active_atom_mask`` (vacuum support)."""
    if site_mask is None:
        if active_atom_mask is None:
            return None
        return _prepare_site_mask(active_atom_mask, n_atoms, local_dim, dimension, grid_shape)

    mask_info = _prepare_site_mask(site_mask, n_atoms, local_dim, dimension, grid_shape)
    if mask_info is None or active_atom_mask is None:
        return mask_info
    sqrt_w, is_atom_level = mask_info
    if is_atom_level:
        combined = np.where(active_atom_mask, sqrt_w, 0.0)
    else:
        active_dof = np.repeat(active_atom_mask, local_dim)
        combined = np.where(active_dof, sqrt_w, 0.0)
    if float(np.sum(combined, dtype=np.float64)) <= 0.0:
        raise ValueError("site_mask has zero overlap with active (non-vacuum) crystal sites.")
    return np.ascontiguousarray(combined), is_atom_level


# ---------------------------------------------------------------------------
# Tight 3-Vector (or 2-Vector Fallback) Lanczos Spectral Bounds Estimator
# ---------------------------------------------------------------------------

def _estimate_spectral_bounds_lanczos_with_telemetry(
    stencil: MatrixFreeStencilProtocol,
    *,
    n_steps: int = 36,
    safety_pad_frac: float = 0.015,
    backend: str = "auto",
    dtype: str = "c64",
    seed: int = 1729,
) -> Tuple[Tuple[float, float], int]:
    """Internal Lanczos bounds estimator returning ``((e_lo, e_hi), matvec_count)``."""
    steps_req = int(n_steps)
    pad_frac = float(safety_pad_frac)
    if steps_req < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}.")
    if not (math.isfinite(pad_frac) and pad_frac >= 0.0):
        raise ValueError(f"safety_pad_frac must be finite and >= 0, got {safety_pad_frac}.")

    dim = int(stencil.dimension)
    local_dim = int(stencil.local_dim)
    np_dtype, _ = _resolve_complex_dtype(dtype)
    resolved_backend, cp = _resolve_backend(backend, stencil)
    is_gpu = resolved_backend == "gpu"
    active_mask = _get_stencil_active_atom_mask(stencil)
    active_mask_info = (
        (active_mask.astype(np.float32, copy=False), True) if active_mask is not None else None
    )

    # Query analytic outer bounds if available for safe clamping
    outer_bounds: Optional[Tuple[float, float]] = None
    est_fn = getattr(stencil, "estimate_spectral_bounds", None)
    if callable(est_fn):
        try:
            raw_g = est_fn()
            g_lo, g_hi = float(raw_g[0]), float(raw_g[1])
            if math.isfinite(g_lo) and math.isfinite(g_hi) and g_lo < g_hi:
                outer_bounds = (g_lo, g_hi)
        except Exception:
            outer_bounds = None

    n_active_dof = int(np.count_nonzero(active_mask)) * local_dim if active_mask is not None else dim
    steps = min(steps_req, max(1, n_active_dof))
    real_dt = np.float32 if np_dtype == np.complex64 else np.float64
    vec_bytes = dim * np_dtype.itemsize
    matvecs = 0

    # If on GPU and 3 vectors exceed 85% of free VRAM, cleanly fall back to 2-vector Lanczos
    if is_gpu:
        assert cp is not None
        free_vram = _gpu_free_vram_bytes(cp)
        if (3 * vec_bytes) > (0.85 * float(free_vram)) and outer_bounds is not None:
            cp_dtype = cp.complex64 if np_dtype == np.complex64 else cp.complex128
            v_cur = cp.empty(dim, dtype=cp_dtype)
            v_old = cp.empty(dim, dtype=cp_dtype)
            try:
                bounds_2v, mv_2v = _tighten_bounds_lanczos_2vec(
                    stencil,
                    v_cur,
                    v_old,
                    outer_bounds,
                    is_gpu=True,
                    cp=cp,
                    np_dtype=np_dtype,
                    n_steps=steps,
                    seed=int(seed),
                    safety_pad_frac=pad_frac,
                    active_mask=active_mask,
                )
            finally:
                del v_cur, v_old
                try:
                    cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass
            return bounds_2v, mv_2v

    alphas: List[float] = []
    betas: List[float] = []
    b_last = 0.0

    if is_gpu:
        assert cp is not None
        cp_dtype = cp.complex64 if np_dtype == np.complex64 else cp.complex128
        cp_real_dt = cp.float32 if np_dtype == np.complex64 else cp.float64
        # Strictly 3 GPU vectors with reference rotation (zero 4th-vector temporaries)
        q_prev = cp.empty(dim, dtype=cp_dtype)
        q_cur = cp.empty(dim, dtype=cp_dtype)
        w = cp.empty(dim, dtype=cp_dtype)
        try:
            _gpu_fill_random_phase(
                cp,
                q_cur,
                int(seed) ^ 0x51A7,
                mask_info=active_mask_info,
                local_dim=local_dim,
            )
            _zero_vacuum_vector_inplace(stencil, q_cur, is_gpu=True, cp=cp, active_mask=active_mask)
            nrm0 = math.sqrt(max(_gpu_norm2_f64(cp, q_cur), 1e-30))
            q_cur.view(cp_real_dt)[:] *= cp_real_dt(1.0 / nrm0)

            b_prev = 0.0
            for k in range(steps):
                res = stencil.matvec_gpu(q_cur, w)
                if res is not None:
                    w = res.reshape(-1)
                _zero_vacuum_vector_inplace(stencil, w, is_gpu=True, cp=cp, active_mask=active_mask)
                matvecs += 1

                if k > 0 and b_prev > 0.0:
                    _gpu_axpy_real_inplace(cp, w, -b_prev, q_prev)

                ak = _gpu_vdot_c128(cp, q_cur, w).real
                _gpu_axpy_real_inplace(cp, w, -ak, q_cur)
                # One-pass local reorthogonalization against q_cur (and q_prev) for c64 stability
                dk = _gpu_vdot_c128(cp, q_cur, w).real
                if dk != 0.0:
                    _gpu_axpy_real_inplace(cp, w, -dk, q_cur)
                    ak += dk
                if k > 0:
                    dp = _gpu_vdot_c128(cp, q_prev, w).real
                    if dp != 0.0:
                        _gpu_axpy_real_inplace(cp, w, -dp, q_prev)

                bk = math.sqrt(max(0.0, _gpu_norm2_f64(cp, w)))
                alphas.append(float(ak))
                b_last = float(bk)

                if k < steps - 1:
                    if bk <= 1e-12:
                        break
                    betas.append(float(bk))
                    w.view(cp_real_dt)[:] *= cp_real_dt(1.0 / bk)
                    q_prev, q_cur, w = q_cur, w, q_prev
                    b_prev = float(bk)
        finally:
            del q_prev, q_cur, w
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
    else:
        rng = np.random.default_rng(int(seed) ^ 0x51A7)
        # Strictly 3 host vectors with reference rotation
        q_prev = np.empty(dim, dtype=np_dtype)
        q_cur = np.empty(dim, dtype=np_dtype)
        w = np.empty(dim, dtype=np_dtype)

        _host_fill_random_phase(
            q_cur,
            rng,
            mask_info=active_mask_info,
            local_dim=local_dim,
        )
        _zero_vacuum_vector_inplace(stencil, q_cur, is_gpu=False, cp=None, active_mask=active_mask)
        nrm0 = math.sqrt(max(_host_norm2_f64(q_cur), 1e-30))
        q_cur.view(real_dt)[:] *= real_dt(1.0 / nrm0)

        b_prev = 0.0
        for k in range(steps):
            hv = np.asarray(stencil.matvec_cpu(q_cur), dtype=np_dtype).reshape(-1)
            np.copyto(w, hv)
            _zero_vacuum_vector_inplace(stencil, w, is_gpu=False, cp=None, active_mask=active_mask)
            matvecs += 1

            if k > 0 and b_prev > 0.0:
                _host_axpy_inplace(w, -b_prev, q_prev)

            ak = _host_vdot_c128(q_cur, w).real
            _host_axpy_inplace(w, -ak, q_cur)
            dk = _host_vdot_c128(q_cur, w).real
            if dk != 0.0:
                _host_axpy_inplace(w, -dk, q_cur)
                ak += dk
            if k > 0:
                dp = _host_vdot_c128(q_prev, w).real
                if dp != 0.0:
                    _host_axpy_inplace(w, -dp, q_prev)

            bk = math.sqrt(max(0.0, _host_norm2_f64(w)))
            alphas.append(float(ak))
            b_last = float(bk)

            if k < steps - 1:
                if bk <= 1e-12:
                    break
                betas.append(float(bk))
                w.view(real_dt)[:] *= real_dt(1.0 / bk)
                q_prev, q_cur, w = q_cur, w, q_prev
                b_prev = float(bk)

    m = len(alphas)
    if m == 1:
        pad = max(pad_frac * max(abs(alphas[0]), 1.0), 1e-3)
        e_lo = alphas[0] - b_last - pad
        e_hi = alphas[0] + b_last + pad
    else:
        t_evals, t_evecs = sp_linalg.eigh_tridiagonal(
            np.asarray(alphas, dtype=np.float64),
            np.asarray(betas[: m - 1], dtype=np.float64),
        )
        r_lo = b_last * abs(float(t_evecs[-1, 0]))
        r_hi = b_last * abs(float(t_evecs[-1, -1]))
        span = float(t_evals[-1] - t_evals[0])
        pad = pad_frac * max(span, 1e-6)
        e_lo = float(t_evals[0]) - r_lo - pad
        e_hi = float(t_evals[-1]) + r_hi + pad

    if outer_bounds is not None:
        g_lo, g_hi = outer_bounds
        lo_clamped = max(g_lo, e_lo)
        hi_clamped = min(g_hi, e_hi)
        if math.isfinite(lo_clamped) and math.isfinite(hi_clamped) and lo_clamped < hi_clamped:
            return (float(lo_clamped), float(hi_clamped)), matvecs
        return outer_bounds, matvecs

    if not (math.isfinite(e_lo) and math.isfinite(e_hi) and e_lo < e_hi):
        raise RuntimeError(f"Lanczos spectral bound estimation produced invalid bounds {(e_lo, e_hi)!r}.")
    return (float(e_lo), float(e_hi)), matvecs


def estimate_spectral_bounds_lanczos(
    stencil: MatrixFreeStencilProtocol,
    *,
    n_steps: int = 36,
    safety_pad_frac: float = 0.015,
    backend: str = "auto",
    dtype: str = "c64",
    seed: int = 1729,
) -> Tuple[float, float]:
    """Estimate tight spectral bounds ``(e_min - pad, e_max + pad)`` via Lanczos iteration.

    Uses strictly 3 state vectors (falling back to 2 vectors when GPU VRAM cannot
    hold 3 vectors), ``float64``/``complex128`` inner products, and active-site
    masking when ``getattr(stencil, "has_vacuum", False)`` is True. Diagonalizes
    the small ``n_steps x n_steps`` symmetric tridiagonal Krylov matrix ``T``
    and pads extreme Ritz values by their residual bound plus
    ``safety_pad_frac * (e_max - e_min)``.

    Typically tightens Chebyshev half-width ``a_scale`` by ``~1.8x-2.1x``
    relative to analytic Gershgorin bounds, doubling KPM energy resolution and
    halving ChebFD/CheFSI polynomial degrees for the same sharpness.
    """
    bounds, _ = _estimate_spectral_bounds_lanczos_with_telemetry(
        stencil,
        n_steps=n_steps,
        safety_pad_frac=safety_pad_frac,
        backend=backend,
        dtype=dtype,
        seed=seed,
    )
    return bounds


# ---------------------------------------------------------------------------
# Mode A: Matrix-Free 2-Vector Chebyshev KPM (DOS / LDOS / Gap)
# ---------------------------------------------------------------------------

@dataclass
class KPMResult:
    """Result container for matrix-free Chebyshev KPM DOS/LDOS calculation."""

    matvec_count: int
    elapsed_s: float
    ms_per_matvec: float
    effective_bandwidth_gbs: float
    peak_vram_gb: float
    n_atoms: int
    dimension: int
    spectral_bounds: Tuple[float, float]
    moments: np.ndarray
    e_grid: np.ndarray
    dos_normalized: np.ndarray
    dos_per_atom: np.ndarray
    estimated_gap_eV: float
    a_scale: float = 0.0
    b_shift: float = 0.0
    backend: str = "cpu"
    dtype: str = "c64"
    n_moments: int = 0
    n_random: int = 0
    gap_edges_eV: Tuple[float, float] = (0.0, 0.0)
    xbar_actual: float = 0.0
    valley_min_dos: float = 0.0
    kpm_resolution_eV: float = 0.0
    is_true_gap: bool = False
    bounds_method: str = "lanczos"


def compute_kpm_dos(
    stencil: MatrixFreeStencilProtocol,
    *,
    n_moments: int = 512,
    n_random: int = 4,
    e_grid: Optional[np.ndarray] = None,
    bounds: Optional[Tuple[float, float]] = None,
    bounds_method: str = "lanczos",
    backend: str = "auto",
    dtype: str = "c64",
    seed: int = 1729,
    site_mask: Optional[np.ndarray] = None,
    gap_center_eV: float = 0.05,
    zero_threshold_frac: float = 0.01,
    min_width_kpm_factor: float = 1.5,
) -> KPMResult:
    """Compute DOS/LDOS and band gap via 2-vector Chebyshev KPM with double-moment trick.

    Uses strictly 2 state vectors in VRAM (``v_old`` and ``v_cur``) via the
    in-place recurrence ``v_old = 2 H_s v_cur - v_old; swap(v_old, v_cur)``
    together with the exact double-moment identities:

    .. math::

        \\mu_{2m} = 2\\langle v_m | v_m \\rangle - \\mu_0, \\qquad
        \\mu_{2m+1} = 2\\operatorname{Re}\\langle v_{m+1} | v_m \\rangle - \\mu_1

    which compute ``n_moments`` Chebyshev moments using only ``n_moments // 2``
    matvecs per Hutchinson random phase vector. When ``stencil`` exposes
    ``chebyshev_step_fused_gpu`` and running on GPU, computes ``||v_cur||^2``
    and ``Re<v_new|v_cur>`` in-register with zero extra DRAM passes.
    """
    n_mom = int(n_moments)
    n_rand = int(n_random)
    if n_mom < 1:
        raise ValueError(f"n_moments must be >= 1, got {n_moments}.")
    if n_rand < 1:
        raise ValueError(f"n_random must be >= 1, got {n_random}.")

    bm_key = str(bounds_method).strip().lower()
    if bm_key not in ("lanczos", "gershgorin"):
        raise ValueError(
            f"Unknown bounds_method {bounds_method!r}. Supported: 'lanczos', 'gershgorin'."
        )

    dim = int(stencil.dimension)
    n_atoms = int(stencil.n_atoms)
    local_dim = int(stencil.local_dim)
    grid_shape = tuple(int(x) for x in stencil.grid_shape)
    xbar_actual = float(getattr(stencil, "xbar_actual", 0.0))

    np_dtype, dtype_label = _resolve_complex_dtype(dtype)
    resolved_backend, cp = _resolve_backend(backend, stencil)
    active_mask = _get_stencil_active_atom_mask(stencil)
    mask_info = _combine_site_and_active_mask(
        site_mask, active_mask, n_atoms, local_dim, dim, grid_shape
    )

    bytes_per_mv = _stencil_bytes_per_matvec(stencil, dtype_label, np_dtype)
    moments_accum = np.zeros(n_mom, dtype=np.float64)
    matvec_count = 0
    peak_vram_gb = 0.0

    # Resolve spectral bounds: explicit bounds always override bounds_method
    if bounds is not None:
        a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil, bounds)
        resolved_bounds_method = "explicit"
    elif bm_key == "lanczos":
        raw_lanczos, lanczos_mvs = _estimate_spectral_bounds_lanczos_with_telemetry(
            stencil,
            n_steps=36,
            safety_pad_frac=0.015,
            backend=resolved_backend,
            dtype=dtype_label,
            seed=int(seed),
        )
        matvec_count += lanczos_mvs
        a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(
            stencil, raw_lanczos, bounds_eps=0.005
        )
        resolved_bounds_method = "lanczos"
    else:
        a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil, None)
        resolved_bounds_method = "gershgorin"

    # Deterministic independent per-sample seeds
    ss = np.random.SeedSequence(int(seed))
    sample_seeds = [int(child.generate_state(1, dtype=np.uint64)[0]) for child in ss.spawn(n_rand)]

    if resolved_backend == "gpu":
        assert cp is not None
        cp_dtype = cp.complex64 if np_dtype == np.complex64 else cp.complex128
        fused_step_fn = getattr(stencil, "chebyshev_step_fused_gpu", None)
        use_fused = callable(fused_step_fn)

        _gpu_sync(cp)
        t0 = time.perf_counter()

        # Allocate strictly 2 GPU vectors for the entire KPM run
        v_old = cp.empty(dim, dtype=cp_dtype)
        v_cur = cp.empty(dim, dtype=cp_dtype)
        norm2_dev = cp.empty(1, dtype=cp.float64) if use_fused else None
        dot_dev = cp.empty(1, dtype=cp.float64) if use_fused else None
        peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))

        for s_seed in sample_seeds:
            mu_sample = np.zeros(n_mom, dtype=np.float64)
            _gpu_fill_random_phase(
                cp,
                v_old,
                s_seed,
                mask_info=mask_info,
                local_dim=local_dim,
            )
            _zero_vacuum_vector_inplace(stencil, v_old, is_gpu=True, cp=cp, active_mask=active_mask)
            mu0 = _gpu_norm2_f64(cp, v_old)
            mu_sample[0] = mu0

            if n_mom >= 2:
                res = stencil.matvec_gpu(v_old, v_cur)
                if res is not None:
                    v_cur = res.reshape(-1)
                _gpu_scale_shift_inplace(cp, v_cur, v_old, a_scale, b_shift)
                _zero_vacuum_vector_inplace(stencil, v_cur, is_gpu=True, cp=cp, active_mask=active_mask)
                matvec_count += 1
                mu1 = _gpu_vdot_c128(cp, v_cur, v_old).real
                mu_sample[1] = mu1

                # Double-moment loop: at start of iteration m, v_cur = v_m, v_old = v_{m-1}
                m = 1
                while 2 * m < n_mom:
                    if 2 * m + 1 >= n_mom:
                        mu_sample[2 * m] = 2.0 * _gpu_norm2_f64(cp, v_cur) - mu0
                        break
                    if use_fused:
                        v_old, v_cur, nrm2_cur, dot_re = _call_chebyshev_step_fused_gpu(
                            fused_step_fn,
                            v_cur,
                            v_old,
                            a_scale,
                            b_shift,
                            norm2_dev=norm2_dev,
                            dot_dev=dot_dev,
                        )
                        _zero_vacuum_vector_inplace(
                            stencil, v_cur, is_gpu=True, cp=cp, active_mask=active_mask
                        )
                        matvec_count += 1
                        mu_sample[2 * m] = 2.0 * nrm2_cur - mu0
                        mu_sample[2 * m + 1] = 2.0 * dot_re - mu1
                    else:
                        mu_sample[2 * m] = 2.0 * _gpu_norm2_f64(cp, v_cur) - mu0
                        v_old, v_cur = _call_chebyshev_step(
                            stencil.chebyshev_step_gpu, v_cur, v_old, a_scale, b_shift
                        )
                        _zero_vacuum_vector_inplace(
                            stencil, v_cur, is_gpu=True, cp=cp, active_mask=active_mask
                        )
                        matvec_count += 1
                        mu_sample[2 * m + 1] = 2.0 * _gpu_vdot_c128(cp, v_cur, v_old).real - mu1
                    m += 1

            peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))
            moments_accum += mu_sample

        _gpu_sync(cp)
        elapsed_s = time.perf_counter() - t0
        del v_old, v_cur
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
    else:
        t0 = time.perf_counter()
        v_old = np.empty(dim, dtype=np_dtype)
        v_cur = np.empty(dim, dtype=np_dtype)
        real_dt = np.float32 if np_dtype == np.complex64 else np.float64
        neg_b = real_dt(-b_shift)
        inv_a = real_dt(1.0 / a_scale)

        for s_seed in sample_seeds:
            mu_sample = np.zeros(n_mom, dtype=np.float64)
            rng = np.random.default_rng(s_seed)
            _host_fill_random_phase(
                v_old,
                rng,
                mask_info=mask_info,
                local_dim=local_dim,
            )
            _zero_vacuum_vector_inplace(stencil, v_old, is_gpu=False, cp=None, active_mask=active_mask)
            mu0 = _host_norm2_f64(v_old)
            mu_sample[0] = mu0

            if n_mom >= 2:
                hv = np.asarray(stencil.matvec_cpu(v_old), dtype=np_dtype).reshape(-1)
                np.copyto(v_cur, hv)
                # In-place v_cur = (v_cur - b_shift * v_old) / a_scale in bounded slabs
                v_cur_r = v_cur.view(real_dt)
                v_old_r = v_old.view(real_dt)
                step_r = 2 * _DEFAULT_CPU_AXPY_ELEMS
                for s in range(0, v_cur_r.size, step_r):
                    e = min(s + step_r, v_cur_r.size)
                    v_cur_r[s:e] += neg_b * v_old_r[s:e]
                    v_cur_r[s:e] *= inv_a
                _zero_vacuum_vector_inplace(stencil, v_cur, is_gpu=False, cp=None, active_mask=active_mask)
                matvec_count += 1
                mu1 = _host_vdot_c128(v_cur, v_old).real
                mu_sample[1] = mu1

                m = 1
                while 2 * m < n_mom:
                    mu_sample[2 * m] = 2.0 * _host_norm2_f64(v_cur) - mu0
                    if 2 * m + 1 >= n_mom:
                        break
                    v_old, v_cur = _call_chebyshev_step(
                        stencil.chebyshev_step_cpu, v_cur, v_old, a_scale, b_shift
                    )
                    _zero_vacuum_vector_inplace(
                        stencil, v_cur, is_gpu=False, cp=None, active_mask=active_mask
                    )
                    matvec_count += 1
                    mu_sample[2 * m + 1] = 2.0 * _host_vdot_c128(v_cur, v_old).real - mu1
                    m += 1

            moments_accum += mu_sample

        elapsed_s = time.perf_counter() - t0

    moments = moments_accum / float(n_rand)

    if e_grid is None:
        n_grid = max(2048, 4 * n_mom)
        e_arr = np.linspace(eff_bounds[0], eff_bounds[1], n_grid, dtype=np.float64)
    else:
        e_arr = np.asarray(e_grid, dtype=np.float64)

    dos_norm = reconstruct_kpm_dos(moments, e_arr, a_scale, b_shift, kernel="jackson")
    dos_per_atom = float(local_dim) * dos_norm
    gap_eV, gap_edges, gap_diag = estimate_dos_gap(
        e_arr,
        dos_norm,
        a_scale,
        n_mom,
        gap_center_eV=gap_center_eV,
        zero_threshold_frac=zero_threshold_frac,
        min_width_kpm_factor=min_width_kpm_factor,
        return_diagnostics=True,
    )

    elapsed_safe = max(elapsed_s, 1e-12)
    ms_per_mv = (elapsed_s * 1000.0) / float(max(1, matvec_count))
    eff_bw_gbs = (float(matvec_count) * float(bytes_per_mv)) / (elapsed_safe * 1e9)

    return KPMResult(
        matvec_count=int(matvec_count),
        elapsed_s=float(elapsed_s),
        ms_per_matvec=float(ms_per_mv),
        effective_bandwidth_gbs=float(eff_bw_gbs),
        peak_vram_gb=float(peak_vram_gb),
        n_atoms=n_atoms,
        dimension=dim,
        spectral_bounds=eff_bounds,
        moments=moments,
        e_grid=e_arr,
        dos_normalized=dos_norm,
        dos_per_atom=dos_per_atom,
        estimated_gap_eV=float(gap_eV),
        a_scale=float(a_scale),
        b_shift=float(b_shift),
        backend=resolved_backend,
        dtype=dtype_label,
        n_moments=n_mom,
        n_random=n_rand,
        gap_edges_eV=gap_edges,
        xbar_actual=xbar_actual,
        valley_min_dos=float(gap_diag["valley_min_dos"]),
        kpm_resolution_eV=float(gap_diag["kpm_resolution_eV"]),
        is_true_gap=bool(gap_diag["is_true_gap"]),
        bounds_method=resolved_bounds_method,
    )


def compute_kpm_multiregion_ldos(
    stencil: MatrixFreeStencilProtocol,
    region_masks: Mapping[str, np.ndarray],
    *,
    n_moments: int = 512,
    n_random: int = 4,
    e_grid: Optional[np.ndarray] = None,
    bounds: Optional[Tuple[float, float]] = None,
    bounds_method: str = "lanczos",
    backend: str = "auto",
    dtype: str = "c64",
    seed: int = 1729,
    gap_center_eV: float = 0.05,
    zero_threshold_frac: float = 0.01,
    min_width_kpm_factor: float = 1.5,
) -> Dict[str, KPMResult]:
    """Compute normalized regional LDOS (e.g. ``core``, ``interface``, ``neck``,
    ``barrier_or_surface``) on a shared spectral grid and shared bounds.

    Spectral bounds are estimated ONCE (via Lanczos by default) and shared across
    all regions so every returned ``KPMResult`` uses the exact same ``e_grid``,
    ``a_scale``, and ``b_shift``. Empty masks (or masks with zero overlap with
    active non-vacuum sites) return a zero-DOS ``KPMResult`` cleanly without error.
    """
    if not isinstance(region_masks, Mapping) or len(region_masks) == 0:
        raise ValueError("region_masks must be a non-empty mapping of {region_name: mask_array}.")

    n_mom = int(n_moments)
    n_rand = int(n_random)
    dim = int(stencil.dimension)
    n_atoms = int(stencil.n_atoms)
    local_dim = int(stencil.local_dim)
    xbar_actual = float(getattr(stencil, "xbar_actual", 0.0))
    _, dtype_label = _resolve_complex_dtype(dtype)
    resolved_backend, _ = _resolve_backend(backend, stencil)
    active_mask = _get_stencil_active_atom_mask(stencil)

    bm_key = str(bounds_method).strip().lower()
    if bm_key not in ("lanczos", "gershgorin"):
        raise ValueError(
            f"Unknown bounds_method {bounds_method!r}. Supported: 'lanczos', 'gershgorin'."
        )

    if bounds is not None:
        shared_raw_bounds = (float(bounds[0]), float(bounds[1]))
        resolved_bm = "explicit"
    elif bm_key == "lanczos":
        shared_raw_bounds = estimate_spectral_bounds_lanczos(
            stencil,
            n_steps=36,
            safety_pad_frac=0.015,
            backend=resolved_backend,
            dtype=dtype_label,
            seed=int(seed),
        )
        resolved_bm = "lanczos"
    else:
        raw_g = stencil.estimate_spectral_bounds()
        shared_raw_bounds = (float(raw_g[0]), float(raw_g[1]))
        resolved_bm = "gershgorin"

    a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil, shared_raw_bounds)
    if e_grid is None:
        n_grid = max(2048, 4 * n_mom)
        shared_e_grid = np.linspace(eff_bounds[0], eff_bounds[1], n_grid, dtype=np.float64)
    else:
        shared_e_grid = np.asarray(e_grid, dtype=np.float64)

    delta_e_kpm = math.pi * a_scale / float(max(1, n_mom))
    ss = np.random.SeedSequence(int(seed))
    region_seeds = [
        int(child.generate_state(1, dtype=np.uint64)[0]) for child in ss.spawn(len(region_masks))
    ]

    results: Dict[str, KPMResult] = {}
    for (region_name, raw_mask), reg_seed in zip(region_masks.items(), region_seeds):
        arr = np.asarray(raw_mask)
        # Check whether mask has any positive weight on active sites
        if arr.size == n_atoms and active_mask is not None:
            eff_mask = np.where(active_mask, arr.reshape(n_atoms).astype(np.float64, copy=False), 0.0)
            has_weight = float(np.sum(eff_mask)) > 0.0
        elif arr.size == dim and active_mask is not None:
            active_dof = np.repeat(active_mask, local_dim)
            eff_mask = np.where(active_dof, arr.reshape(dim).astype(np.float64, copy=False), 0.0)
            has_weight = float(np.sum(eff_mask)) > 0.0
        else:
            has_weight = float(np.sum(arr.astype(np.float64, copy=False))) > 0.0

        if not has_weight:
            zeros_grid = np.zeros_like(shared_e_grid, dtype=np.float64)
            results[str(region_name)] = KPMResult(
                matvec_count=0,
                elapsed_s=0.0,
                ms_per_matvec=0.0,
                effective_bandwidth_gbs=0.0,
                peak_vram_gb=0.0,
                n_atoms=n_atoms,
                dimension=dim,
                spectral_bounds=eff_bounds,
                moments=np.zeros(n_mom, dtype=np.float64),
                e_grid=shared_e_grid.copy(),
                dos_normalized=zeros_grid,
                dos_per_atom=zeros_grid.copy(),
                estimated_gap_eV=0.0,
                a_scale=float(a_scale),
                b_shift=float(b_shift),
                backend=resolved_backend,
                dtype=dtype_label,
                n_moments=n_mom,
                n_random=n_rand,
                gap_edges_eV=(float(gap_center_eV), float(gap_center_eV)),
                xbar_actual=xbar_actual,
                valley_min_dos=0.0,
                kpm_resolution_eV=float(delta_e_kpm),
                is_true_gap=False,
                bounds_method=resolved_bm,
            )
            continue

        reg_res = compute_kpm_dos(
            stencil,
            n_moments=n_mom,
            n_random=n_rand,
            e_grid=shared_e_grid,
            bounds=shared_raw_bounds,
            backend=resolved_backend,
            dtype=dtype_label,
            seed=reg_seed,
            site_mask=arr,
            gap_center_eV=gap_center_eV,
            zero_threshold_frac=zero_threshold_frac,
            min_width_kpm_factor=min_width_kpm_factor,
        )
        reg_res.bounds_method = resolved_bm
        results[str(region_name)] = reg_res

    return results


# ---------------------------------------------------------------------------
# Process RSS & CUDA Event Telemetry + Path P2 Certified Region-Projected LDOS
# ---------------------------------------------------------------------------

def _process_peak_ram_mb() -> float:
    """Return process high-water RSS in MiB (Linux VmHWM / POSIX ru_maxrss)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except Exception:
        pass
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        # On Linux ru_maxrss is in KiB.
        return float(ru.ru_maxrss) / 1024.0
    except Exception:
        return 0.0


class _CudaEventAccumulator:
    """Hardware-synchronized ``cupy.cuda.Event`` accumulator for kernel vs H2D/D2H ms."""

    def __init__(self, cp: Optional[Any], *, enabled: bool = True) -> None:
        cuda_mod = getattr(cp, "cuda", None) if cp is not None else None
        self._cp = cp
        self._active = bool(
            enabled
            and cp is not None
            and cuda_mod is not None
            and callable(getattr(cuda_mod, "Event", None))
            and callable(getattr(cuda_mod, "get_elapsed_time", None))
        )
        self._kernel_pairs: List[Tuple[Any, Any]] = []
        self._transfer_pairs: List[Tuple[Any, Any]] = []

    @property
    def active(self) -> bool:
        return self._active

    @contextmanager
    def kernel(self) -> Iterator[None]:
        if not self._active:
            yield
            return
        assert self._cp is not None
        ev_s = self._cp.cuda.Event()
        ev_e = self._cp.cuda.Event()
        ev_s.record()
        try:
            yield
        finally:
            ev_e.record()
            self._kernel_pairs.append((ev_s, ev_e))

    @contextmanager
    def transfer(self) -> Iterator[None]:
        if not self._active:
            yield
            return
        assert self._cp is not None
        ev_s = self._cp.cuda.Event()
        ev_e = self._cp.cuda.Event()
        ev_s.record()
        try:
            yield
        finally:
            ev_e.record()
            self._transfer_pairs.append((ev_s, ev_e))

    def finalize(self) -> Tuple[float, float]:
        if not self._active:
            return 0.0, 0.0
        assert self._cp is not None
        _gpu_sync(self._cp)
        get_dt = self._cp.cuda.get_elapsed_time
        k_ms = sum(float(get_dt(s, e)) for s, e in self._kernel_pairs)
        t_ms = sum(float(get_dt(s, e)) for s, e in self._transfer_pairs)
        self._kernel_pairs.clear()
        self._transfer_pairs.clear()
        return max(0.0, float(k_ms)), max(0.0, float(t_ms))


class CSRMatrixFreeStencilAdapter:
    """Wrap a Hermitian ``scipy.sparse`` CSR matrix into ``MatrixFreeStencilProtocol`` (CPU & CuPy GPU)."""

    def __init__(
        self,
        csr_matrix: Any,
        *,
        local_dim: int = 20,
        active_atom_mask: Optional[np.ndarray] = None,
    ) -> None:
        if not sp_sparse.issparse(csr_matrix):
            csr_mat = sp_sparse.csr_matrix(np.asarray(csr_matrix))
        else:
            csr_mat = csr_matrix.tocsr()
        if csr_mat.ndim != 2 or csr_mat.shape[0] != csr_mat.shape[1]:
            raise ValueError(f"CSR Hamiltonian must be square, got shape {csr_mat.shape}.")
        dim = int(csr_mat.shape[0])
        ldim = int(local_dim)
        if ldim < 1 or (dim % ldim) != 0:
            raise ValueError(f"dimension={dim} is not divisible by local_dim={ldim}.")
        self._csr_c128 = csr_mat.astype(np.complex128, copy=False)
        self._csr_c64 = csr_mat.astype(np.complex64, copy=False)
        self.dimension: int = dim
        self.local_dim: int = ldim
        self.n_atoms: int = dim // ldim
        self.n_prim: int = max(1, self.n_atoms // 2)
        self.grid_shape: Tuple[int, int, int] = (self.n_prim, 1, 1)
        self.xbar_actual: float = 0.0
        self._active_mask = (
            np.ones(self.n_atoms, dtype=bool)
            if active_atom_mask is None
            else np.asarray(active_atom_mask, dtype=bool).reshape(self.n_atoms)
        )
        self._gpu_csr_c64: Any = None
        self._gpu_csr_c128: Any = None

    def active_atom_mask_cpu(self) -> np.ndarray:
        return self._active_mask.copy()

    def estimate_spectral_bounds(self) -> Tuple[float, float]:
        diag = self._csr_c128.diagonal().real
        abs_h = abs(self._csr_c128)
        row_sums = np.asarray(abs_h.sum(axis=1)).reshape(-1) - np.abs(diag)
        lo = float(np.min(diag - row_sums))
        hi = float(np.max(diag + row_sums))
        pad = max(0.05 * (hi - lo), 0.1)
        return (lo - pad, hi + pad)

    def bytes_per_matvec(self, dtype: Any) -> int:
        dt = np.dtype(dtype)
        nnz = int(self._csr_c128.nnz)
        return int(nnz * (dt.itemsize + 4) + 2 * self.dimension * dt.itemsize)

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        x1 = np.asarray(x).reshape(-1)
        mat = self._csr_c64 if x1.dtype == np.complex64 else self._csr_c128
        return np.asarray(mat.dot(x1), dtype=x1.dtype)

    def chebyshev_step_cpu(
        self,
        v_cur: np.ndarray,
        v_old: np.ndarray,
        a_scale: float,
        b_shift: float,
    ) -> None:
        hv = self.matvec_cpu(v_cur)
        two_over_a = v_cur.dtype.type(2.0 / float(a_scale))
        b_dt = v_cur.dtype.type(float(b_shift))
        v_old[:] = two_over_a * (hv - b_dt * v_cur) - v_old
        return None

    def _ensure_gpu_csr(self, dtype_or_is_c64: Any) -> Any:
        import cupyx.scipy.sparse as cp_sparse

        if isinstance(dtype_or_is_c64, (bool, np.bool_)):
            is_c64 = bool(dtype_or_is_c64)
        else:
            is_c64 = np.dtype(dtype_or_is_c64) == np.dtype(np.complex64)
        if is_c64:
            if self._gpu_csr_c64 is None:
                self._gpu_csr_c64 = cp_sparse.csr_matrix(self._csr_c64)
            return self._gpu_csr_c64
        if self._gpu_csr_c128 is None:
            self._gpu_csr_c128 = cp_sparse.csr_matrix(self._csr_c128)
        return self._gpu_csr_c128

    def free_gpu(self) -> None:
        self._gpu_csr_c64 = None
        self._gpu_csr_c128 = None

    def matvec_gpu(self, x: Any, y: Any = None) -> Any:
        import cupy as cp

        x1 = x.reshape(-1)
        is_c64 = x1.dtype == cp.complex64
        gmat = self._ensure_gpu_csr(is_c64)
        res = gmat.dot(x1)
        if y is not None:
            y.reshape(-1)[...] = res
            return y
        return res

    def chebyshev_step_gpu(
        self,
        v_cur: Any,
        v_old: Any,
        a_scale: float,
        b_shift: float,
    ) -> None:
        hv = self.matvec_gpu(v_cur)
        two_over_a = float(2.0 / float(a_scale))
        b_f = float(b_shift)
        v_old.reshape(-1)[...] = two_over_a * (hv - b_f * v_cur.reshape(-1)) - v_old.reshape(-1)
        return None


@dataclass
class RegionProjectedLDOSResult:
    """Certified Path P2 region-projected KPM LDOS result with jackknife SE and G3 telemetry."""

    region_name: str
    active_region_atoms: int
    region_physical_orbitals: int
    active_physical_orbitals: int
    n_atoms: int
    dimension: int
    e_grid: np.ndarray
    ldos_per_atom: np.ndarray
    ldos_jackknife_se: np.ndarray
    probe_ldos_per_atom: np.ndarray
    moments: np.ndarray
    probe_moments: np.ndarray
    kernel: str
    kernel_beta: float
    effective_sigma_eV: float
    probe_type: str
    n_probes: int
    n_moments: int
    a_scale: float
    b_shift: float
    spectral_bounds: Tuple[float, float]
    bounds_method: str
    k_points: Tuple[Tuple[float, float, float], ...]
    k_weights: Tuple[float, ...]
    backend: str
    dtype: str
    cpu_fallback: bool
    cpu_baseline: bool
    matvec_count: int
    elapsed_s: float
    gpu_kernel_ms: float
    host_device_transfer_ms: float
    peak_ram_mb: float
    peak_vram_mb: float


def _resolve_region_dof_weights(
    raw_mask: np.ndarray,
    *,
    active_atom_mask: Optional[np.ndarray],
    n_atoms: int,
    local_dim: int,
    dimension: int,
    grid_shape: Sequence[int],
) -> Tuple[np.ndarray, int, float]:
    """Resolve region mask into full-grid DOF weights ``w_dof`` (shape ``(dimension,)``).

    Accepts masks of shape ``(n_atoms,)``, ``(*grid_shape, 2)``,
    ``(n_active_atoms,)`` (reduced active-atom indexing matching ``CanonicalHoppingTable``),
    ``(n_active_atoms * local_dim,)``, or ``(dimension,)``.
    Returns ``(w_dof, active_region_atoms, trace_weight)``.
    """
    arr = np.asarray(raw_mask)
    if np.iscomplexobj(arr):
        raise ValueError("region_mask must contain real non-negative weights or booleans.")
    w_raw = arr.astype(np.float64, copy=False)
    if not np.isfinite(w_raw).all() or np.any(w_raw < 0.0):
        raise ValueError("region_mask must contain finite non-negative weights.")

    act_atoms = (
        np.ones(n_atoms, dtype=bool)
        if active_atom_mask is None
        else np.asarray(active_atom_mask, dtype=bool).reshape(n_atoms)
    )
    n_active_total = int(np.count_nonzero(act_atoms))
    active_atom_ids = np.flatnonzero(act_atoms)

    if w_raw.size == n_atoms:
        w_atom = np.where(act_atoms, w_raw.reshape(n_atoms), 0.0)
        w_dof = np.repeat(w_atom, local_dim)
    elif w_raw.size == n_active_total and n_active_total != n_atoms:
        w_atom = np.zeros(n_atoms, dtype=np.float64)
        w_atom[active_atom_ids] = w_raw.reshape(n_active_total)
        w_dof = np.repeat(w_atom, local_dim)
    elif w_raw.size == dimension:
        act_dof = np.repeat(act_atoms, local_dim)
        w_dof = np.where(act_dof, w_raw.reshape(dimension), 0.0)
        w_atom = w_dof.reshape(n_atoms, local_dim).sum(axis=1)
    elif w_raw.size == n_active_total * local_dim and (n_active_total * local_dim) != dimension:
        w_dof_mat = np.zeros((n_atoms, local_dim), dtype=np.float64)
        w_dof_mat[active_atom_ids, :] = w_raw.reshape(n_active_total, local_dim)
        w_dof = w_dof_mat.reshape(dimension)
        w_atom = w_dof_mat.sum(axis=1)
    else:
        raise ValueError(
            f"Unsupported region_mask size {w_raw.size}; expected n_atoms={n_atoms} "
            f"(shape {(*grid_shape, 2)}), n_active_atoms={n_active_total}, or dimension={dimension}."
        )

    active_region_atoms = int(np.count_nonzero(w_atom > 0.0))
    trace_weight = float(np.sum(w_dof, dtype=np.float64))
    return np.ascontiguousarray(w_dof, dtype=np.float64), active_region_atoms, trace_weight


def _build_deterministic_region_probe_host(
    out: np.ndarray,
    *,
    sqrt_w_dof: np.ndarray,
    active_dof_idx: np.ndarray,
    probe_type: str,
    sample_seed: int,
) -> None:
    """Fill ``out`` on host with a deterministic unit-norm region-projected probe vector."""
    out1 = out.reshape(-1)
    out1.fill(0)
    nnz = int(active_dof_idx.size)
    if nnz == 0:
        return
    rng = np.random.default_rng(int(sample_seed))
    sw = sqrt_w_dof[active_dof_idx]
    if probe_type == "rademacher":
        signs = rng.integers(0, 2, size=nnz, dtype=np.int8) * 2 - 1
        vals = sw * signs.astype(np.float64)
        norm2 = float(np.dot(vals, vals))
        inv_norm = 1.0 / math.sqrt(max(norm2, 1e-30))
        out1[active_dof_idx] = (vals * inv_norm).astype(out1.dtype)
    elif probe_type == "complex_rademacher":
        phases = np.array([1.0 + 0.0j, -1.0 + 0.0j, 0.0 + 1.0j, 0.0 - 1.0j], dtype=np.complex128)
        picks = phases[rng.integers(0, 4, size=nnz)]
        vals_c = sw.astype(np.complex128) * picks
        norm2 = float(np.vdot(vals_c, vals_c).real)
        inv_norm = 1.0 / math.sqrt(max(norm2, 1e-30))
        out1[active_dof_idx] = (vals_c * inv_norm).astype(out1.dtype)
    elif probe_type == "random_phase":
        theta = rng.random(nnz, dtype=np.float64) * (2.0 * math.pi)
        vals_c = sw.astype(np.complex128) * (np.cos(theta) + 1.0j * np.sin(theta))
        norm2 = float(np.vdot(vals_c, vals_c).real)
        inv_norm = 1.0 / math.sqrt(max(norm2, 1e-30))
        out1[active_dof_idx] = (vals_c * inv_norm).astype(out1.dtype)
    else:
        raise ValueError(f"Unsupported stochastic probe_type {probe_type!r}.")


def compute_region_projected_ldos(
    stencil: Union[MatrixFreeStencilProtocol, Any],
    region_masks: Mapping[str, np.ndarray],
    *,
    n_moments: int = 2048,
    n_probes: int = 16,
    probe_type: str = "rademacher",
    kernel: str = "pos_kb2",
    kernel_beta: float = 6.0,
    e_grid: Optional[np.ndarray] = None,
    bounds: Optional[Tuple[float, float]] = None,
    bounds_method: str = "lanczos",
    lanczos_steps: int = 48,
    safety_pad_frac: float = 0.02,
    k_points: Optional[Sequence[Sequence[float]]] = None,
    k_weights: Optional[Sequence[float]] = None,
    backend: str = "auto",
    dtype: str = "c64",
    seed: int = 1729,
    local_dim_for_csr: int = 20,
) -> Dict[str, RegionProjectedLDOSResult]:
    """Compute certified Path P2 spatially resolved region-projected LDOS on CPU or CuPy GPU.

    Features:
      - Bochner-positive ``Pos-KB2`` (default) or ``Jackson`` kernel guaranteeing
        ``LDOS(E) >= 0`` everywhere with exact per-atom normalization
        (``integral_-inf^+inf LDOS_region(E) dE = local_dim`` spin-orbitals per region atom).
      - Deterministic host-seeded ``rademacher``, ``complex_rademacher``, ``random_phase``,
        or ``exact`` basis probes shared across CPU and GPU so ``max |LDOS_cpu - LDOS_gpu|``
        achieves machine-precision parity for any finite ``n_probes``.
      - Leave-one-out jackknife standard error (``M07``) over the ``R = n_probes`` replicates.
      - Hardware-synchronized ``cupy.cuda.Event`` kernel timing (``gpu_kernel_ms``) and
        H2D/D2H transfer timing (``host_device_transfer_ms``) plus RSS/VRAM telemetry.
    """
    if not isinstance(region_masks, Mapping) or len(region_masks) == 0:
        raise ValueError("region_masks must be a non-empty mapping of {region_name: mask_array}.")
    if sp_sparse.issparse(stencil) or isinstance(stencil, np.ndarray):
        stencil_obj: Any = CSRMatrixFreeStencilAdapter(stencil, local_dim=local_dim_for_csr)
    else:
        stencil_obj = stencil

    n_mom = int(n_moments)
    n_prb = int(n_probes)
    if n_mom < 1:
        raise ValueError(f"n_moments must be >= 1, got {n_moments}.")
    p_type = str(probe_type).strip().lower()
    if p_type not in ("rademacher", "complex_rademacher", "random_phase", "exact"):
        raise ValueError(
            f"Unknown probe_type {probe_type!r}. Supported: 'rademacher', 'complex_rademacher', 'random_phase', 'exact'."
        )
    if p_type != "exact" and n_prb < 1:
        raise ValueError(f"n_probes must be >= 1, got {n_probes}.")

    k_name = str(kernel).strip().lower()
    if k_name not in ("pos_kb2", "pos-kb2", "jackson", "lorentz"):
        raise ValueError(f"Unsupported kernel {kernel!r} for certified LDOS.")
    k_canonical = "pos_kb2" if k_name in ("pos_kb2", "pos-kb2") else k_name

    bm_key = str(bounds_method).strip().lower()
    if bm_key not in ("lanczos", "gershgorin"):
        raise ValueError(f"Unknown bounds_method {bounds_method!r}. Supported: 'lanczos', 'gershgorin'.")

    req_backend = str(backend).strip().lower()
    np_dtype, dtype_label = _resolve_complex_dtype(dtype)
    resolved_backend, cp = _resolve_backend(backend, stencil_obj)
    is_gpu = resolved_backend == "gpu"
    cpu_baseline = req_backend == "cpu"
    cpu_fallback = (not is_gpu) and (not cpu_baseline)

    dim = int(stencil_obj.dimension)
    n_atoms = int(stencil_obj.n_atoms)
    local_dim = int(stencil_obj.local_dim)
    grid_shape = tuple(int(x) for x in stencil_obj.grid_shape)
    active_mask = _get_stencil_active_atom_mask(stencil_obj)
    active_phys_atoms = int(np.count_nonzero(active_mask)) if active_mask is not None else n_atoms
    active_phys_orbitals = int(active_phys_atoms * local_dim)

    orig_k_frac = getattr(stencil_obj, "k_frac", None)
    has_set_k = callable(getattr(stencil_obj, "set_k_frac", None))
    if k_points is None:
        if orig_k_frac is not None:
            k_tuple: Tuple[Tuple[float, float, float], ...] = (
                (float(orig_k_frac[0]), float(orig_k_frac[1]), float(orig_k_frac[2])),
            )
        else:
            k_tuple = ((0.0, 0.0, 0.0),)
        w_tuple: Tuple[float, ...] = (1.0,)
        explicit_k_sweep = False
    else:
        k_list = [tuple(float(c) for c in kp) for kp in k_points]
        if not k_list:
            raise ValueError("k_points must be non-empty when provided.")
        if len(k_list) > 1 and not has_set_k:
            raise ValueError(f"Stencil {type(stencil_obj).__name__} does not implement set_k_frac for multi-k LDOS.")
        k_tuple = tuple((kp[0], kp[1], kp[2]) for kp in k_list)
        if k_weights is None:
            w_arr = np.full(len(k_tuple), 1.0 / float(len(k_tuple)), dtype=np.float64)
        else:
            w_arr = np.asarray(k_weights, dtype=np.float64).reshape(-1)
            if w_arr.size != len(k_tuple) or np.any(w_arr < 0.0) or float(np.sum(w_arr)) <= 0.0:
                raise ValueError("k_weights must be non-negative with positive sum matching len(k_points).")
            w_arr = w_arr / float(np.sum(w_arr))
        w_tuple = tuple(float(x) for x in w_arr)
        explicit_k_sweep = has_set_k

    try:
        # 1. Shared spectral bounds across all regions and k-points
        shared_lanczos_mvs = 0
        shared_lanczos_kernel_ms = 0.0
        shared_lanczos_transfer_ms = 0.0
        if is_gpu:
            assert cp is not None
            cp_pre_dt = cp.complex64 if np_dtype == np.complex64 else cp.complex128
            cp_pre_real = cp.float32 if np_dtype == np.complex64 else cp.float64
            pre_timer = _CudaEventAccumulator(cp, enabled=True)
            pre_mask_gpu: Any = None
            with pre_timer.transfer():
                if hasattr(stencil_obj, "to_gpu") and not bool(getattr(stencil_obj, "_on_gpu", False)):
                    stencil_obj.to_gpu()
                if hasattr(stencil_obj, "_ensure_gpu_dtype"):
                    stencil_obj._ensure_gpu_dtype(cp_pre_dt)
                if hasattr(stencil_obj, "_ensure_gpu_csr"):
                    stencil_obj._ensure_gpu_csr(cp_pre_dt)
                if active_mask is not None:
                    pre_mask_gpu = _build_active_dof_mask_gpu(cp, active_mask, local_dim, cp_pre_real)
                _gpu_sync(cp)
            if bounds is not None:
                a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil_obj, bounds)
                resolved_bm = "explicit"
            elif bm_key == "lanczos":
                lo_env = math.inf
                hi_env = -math.inf
                n_st = max(4, min(int(lanczos_steps), max(4, dim)))
                for kp_idx, kp in enumerate(k_tuple):
                    if explicit_k_sweep:
                        with pre_timer.transfer():
                            stencil_obj.set_k_frac(kp)
                    v_l = cp.empty(dim, dtype=cp_pre_dt)
                    w_l = cp.empty(dim, dtype=cp_pre_dt)
                    v_prev_l = cp.zeros(dim, dtype=cp_pre_dt)
                    alphas_d = cp.zeros(n_st, dtype=cp.float64)
                    betas_d = cp.zeros(max(n_st - 1, 1), dtype=cp.float64)
                    with pre_timer.kernel():
                        l_seed = int(seed) + 97 * kp_idx
                        try:
                            l_rng = cp.random.default_rng(l_seed)
                            v_l.real = l_rng.standard_normal(dim, dtype=cp_pre_real)
                            v_l.imag = l_rng.standard_normal(dim, dtype=cp_pre_real)
                        except AttributeError:
                            l_rng = cp.random.RandomState(l_seed & 0xFFFFFFFF)
                            v_l.real = l_rng.standard_normal(dim).astype(cp_pre_real, copy=False)
                            v_l.imag = l_rng.standard_normal(dim).astype(cp_pre_real, copy=False)
                        _zero_vacuum_vector_inplace(
                            stencil_obj,
                            v_l,
                            is_gpu=True,
                            cp=cp,
                            active_mask=active_mask,
                            active_dof_real_gpu=pre_mask_gpu,
                        )
                        v_l /= cp.sqrt(cp.maximum(_gpu_norm2_dev_f64(cp, v_l), 1e-60)).astype(cp_pre_real)
                        b_prev_d = cp.zeros((), dtype=cp.float64)
                        for st_j in range(n_st):
                            res_l = stencil_obj.matvec_gpu(v_l, w_l)
                            if res_l is not None and res_l is not w_l:
                                w_l[...] = res_l.reshape(-1)
                            _zero_vacuum_vector_inplace(
                                stencil_obj,
                                w_l,
                                is_gpu=True,
                                cp=cp,
                                active_mask=active_mask,
                                active_dof_real_gpu=pre_mask_gpu,
                            )
                            shared_lanczos_mvs += 1
                            if st_j > 0:
                                w_l -= b_prev_d.astype(cp_pre_real) * v_prev_l
                            a_d = _gpu_vdot_real_dev_f64(cp, v_l, w_l)
                            alphas_d[st_j] = a_d
                            w_l -= a_d.astype(cp_pre_real) * v_l
                            _zero_vacuum_vector_inplace(
                                stencil_obj,
                                w_l,
                                is_gpu=True,
                                cp=cp,
                                active_mask=active_mask,
                                active_dof_real_gpu=pre_mask_gpu,
                            )
                            if st_j < n_st - 1:
                                b_d = cp.sqrt(cp.maximum(_gpu_norm2_dev_f64(cp, w_l), 0.0))
                                betas_d[st_j] = b_d
                                b_safe_d = cp.where(b_d > 1e-14, b_d, cp.ones_like(b_d))
                                v_prev_l, v_l = v_l, v_prev_l
                                cp.multiply(w_l, (1.0 / b_safe_d).astype(cp_pre_real), out=v_l)
                                b_prev_d = b_d
                    with pre_timer.transfer():
                        al_h = cp.asnumpy(alphas_d)
                        be_h = cp.asnumpy(betas_d[: max(n_st - 1, 0)])
                    del v_l, w_l, v_prev_l, alphas_d, betas_d
                    m_eff_l = n_st
                    for idx_b, bv in enumerate(be_h):
                        if float(bv) <= 1e-14:
                            m_eff_l = idx_b + 1
                            break
                    al_h = al_h[:m_eff_l]
                    be_h = be_h[: max(m_eff_l - 1, 0)]
                    if m_eff_l == 1:
                        lo_r = hi_r = float(al_h[0])
                    else:
                        ev_t = sp_linalg.eigh_tridiagonal(al_h, be_h, eigvals_only=True)
                        lo_r, hi_r = float(np.min(ev_t)), float(np.max(ev_t))
                    span_l = max(hi_r - lo_r, 1e-6)
                    tail_l = float(be_h[-1]) if be_h.size > 0 else 0.0
                    pad_l = float(safety_pad_frac) * span_l + tail_l
                    lo_env = min(lo_env, lo_r - pad_l)
                    hi_env = max(hi_env, hi_r + pad_l)
                a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(
                    stencil_obj, (lo_env, hi_env), bounds_eps=0.005
                )
                resolved_bm = "lanczos"
            else:
                raw_g = stencil_obj.estimate_spectral_bounds()
                a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil_obj, raw_g)
                resolved_bm = "gershgorin"
            del pre_mask_gpu
            shared_lanczos_kernel_ms, shared_lanczos_transfer_ms = pre_timer.finalize()
        elif bounds is not None:
            a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil_obj, bounds)
            resolved_bm = "explicit"
        elif bm_key == "lanczos":
            lo_env = math.inf
            hi_env = -math.inf
            for kp_idx, kp in enumerate(k_tuple):
                if explicit_k_sweep:
                    stencil_obj.set_k_frac(kp)
                raw_b, l_mvs = _estimate_spectral_bounds_lanczos_with_telemetry(
                    stencil_obj,
                    n_steps=int(lanczos_steps),
                    safety_pad_frac=float(safety_pad_frac),
                    backend=resolved_backend,
                    dtype=dtype_label,
                    seed=int(seed) + 97 * kp_idx,
                )
                shared_lanczos_mvs += int(l_mvs)
                lo_env = min(lo_env, float(raw_b[0]))
                hi_env = max(hi_env, float(raw_b[1]))
            a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(
                stencil_obj, (lo_env, hi_env), bounds_eps=0.005
            )
            resolved_bm = "lanczos"
        else:
            raw_g = stencil_obj.estimate_spectral_bounds()
            a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil_obj, raw_g)
            resolved_bm = "gershgorin"

        if e_grid is None:
            n_grid = max(2048, 4 * n_mom)
            shared_e_grid = np.linspace(eff_bounds[0], eff_bounds[1], n_grid, dtype=np.float64)
        else:
            shared_e_grid = np.asarray(e_grid, dtype=np.float64)

        eff_sigma = (
            pos_kb2_effective_sigma_eV(n_mom, a_scale, beta=kernel_beta)
            if k_canonical == "pos_kb2"
            else float(math.pi * a_scale / float(max(1, n_mom)))
        )

        results: Dict[str, RegionProjectedLDOSResult] = {}
        master_ss = np.random.SeedSequence(int(seed))
        reg_children = master_ss.spawn(len(region_masks))

        for (region_name, raw_mask), reg_ss in zip(region_masks.items(), reg_children):
            w_dof, active_reg_atoms, trace_w = _resolve_region_dof_weights(
                raw_mask,
                active_atom_mask=active_mask,
                n_atoms=n_atoms,
                local_dim=local_dim,
                dimension=dim,
                grid_shape=grid_shape,
            )
            reg_phys_orbs = int(active_reg_atoms * local_dim)
            if active_reg_atoms == 0 or trace_w <= 0.0:
                zeros_e = np.zeros_like(shared_e_grid, dtype=np.float64)
                results[str(region_name)] = RegionProjectedLDOSResult(
                    region_name=str(region_name),
                    active_region_atoms=0,
                    region_physical_orbitals=0,
                    active_physical_orbitals=active_phys_orbitals,
                    n_atoms=n_atoms,
                    dimension=dim,
                    e_grid=shared_e_grid.copy(),
                    ldos_per_atom=zeros_e,
                    ldos_jackknife_se=zeros_e.copy(),
                    probe_ldos_per_atom=np.zeros((0, shared_e_grid.size), dtype=np.float64),
                    moments=np.zeros(n_mom, dtype=np.float64),
                    probe_moments=np.zeros((0, n_mom), dtype=np.float64),
                    kernel=k_canonical,
                    kernel_beta=float(kernel_beta),
                    effective_sigma_eV=float(eff_sigma),
                    probe_type=p_type,
                    n_probes=0,
                    n_moments=n_mom,
                    a_scale=float(a_scale),
                    b_shift=float(b_shift),
                    spectral_bounds=eff_bounds,
                    bounds_method=resolved_bm,
                    k_points=k_tuple,
                    k_weights=w_tuple,
                    backend=resolved_backend,
                    dtype=dtype_label,
                    cpu_fallback=cpu_fallback,
                    cpu_baseline=cpu_baseline,
                    matvec_count=0,
                    elapsed_s=0.0,
                    gpu_kernel_ms=0.0,
                    host_device_transfer_ms=0.0,
                    peak_ram_mb=_process_peak_ram_mb(),
                    peak_vram_mb=0.0,
                )
                continue

            active_dof_idx = np.flatnonzero(w_dof > 0.0)
            sqrt_w_dof = np.sqrt(w_dof)
            scale_per_atom = float(trace_w) / float(active_reg_atoms)

            if p_type == "exact":
                eff_R = int(active_dof_idx.size)
                exact_weights = w_dof[active_dof_idx] / float(trace_w)
                probe_seeds: List[int] = []
            else:
                eff_R = n_prb
                exact_weights = np.full(eff_R, 1.0 / float(eff_R), dtype=np.float64)
                probe_seeds = [
                    int(ch.generate_state(1, dtype=np.uint64)[0]) for ch in reg_ss.spawn(eff_R)
                ]

            probe_moments = np.zeros((eff_R, n_mom), dtype=np.float64)
            reg_matvecs = int(shared_lanczos_mvs)
            reg_shared_k_ms = float(shared_lanczos_kernel_ms)
            reg_shared_t_ms = float(shared_lanczos_transfer_ms)
            shared_lanczos_mvs = 0  # Attribute shared bounds estimation once to first active region
            shared_lanczos_kernel_ms = 0.0
            shared_lanczos_transfer_ms = 0.0
            peak_vram_gb = 0.0

            if is_gpu:
                assert cp is not None
                cp_dtype = cp.complex64 if np_dtype == np.complex64 else cp.complex128
                cp_real_dt = cp.float32 if np_dtype == np.complex64 else cp.float64
                gpu_timer = _CudaEventAccumulator(cp, enabled=True)

                _gpu_sync(cp)
                t0 = time.perf_counter()

                v0_host = np.empty(dim, dtype=np_dtype)
                slab_elems = max(1, min(dim, _DEFAULT_HOST_SLAB_BYTES // np_dtype.itemsize))
                slab_host, _pmem = _alloc_pinned_slab(cp, slab_elems, np_dtype)
                v_old = cp.empty(dim, dtype=cp_dtype)
                v_cur = cp.empty(dim, dtype=cp_dtype)
                mu_dev = cp.empty(n_mom, dtype=cp.float64)
                active_dof_real_gpu: Any = None
                with gpu_timer.transfer():
                    if hasattr(stencil_obj, "to_gpu") and not bool(getattr(stencil_obj, "_on_gpu", False)):
                        stencil_obj.to_gpu()
                    if hasattr(stencil_obj, "_ensure_gpu_dtype"):
                        stencil_obj._ensure_gpu_dtype(cp_dtype)
                    if hasattr(stencil_obj, "_ensure_gpu_csr"):
                        stencil_obj._ensure_gpu_csr(cp_dtype)
                    if active_mask is not None:
                        active_dof_real_gpu = _build_active_dof_mask_gpu(
                            cp, active_mask, local_dim, cp_real_dt
                        )
                    _gpu_sync(cp)
                peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))

                for kp, kw in zip(k_tuple, w_tuple):
                    if explicit_k_sweep:
                        with gpu_timer.transfer():
                            stencil_obj.set_k_frac(kp)
                    for r_idx in range(eff_R):
                        if p_type == "exact":
                            v0_host.fill(0)
                            v0_host[int(active_dof_idx[r_idx])] = np_dtype.type(1.0)
                        else:
                            _build_deterministic_region_probe_host(
                                v0_host,
                                sqrt_w_dof=sqrt_w_dof,
                                active_dof_idx=active_dof_idx,
                                probe_type=p_type,
                                sample_seed=probe_seeds[r_idx],
                            )

                        with gpu_timer.transfer():
                            _gpu_upload_vector(v_old, v0_host, slab_host)

                        # Pure device-only Chebyshev recurrence & moment reductions (ZERO .item() / H2D / D2H)
                        with gpu_timer.kernel():
                            _zero_vacuum_vector_inplace(
                                stencil_obj,
                                v_old,
                                is_gpu=True,
                                cp=cp,
                                active_mask=active_mask,
                                active_dof_real_gpu=active_dof_real_gpu,
                            )
                            mu0_dev = _gpu_norm2_dev_f64(cp, v_old)
                            mu_dev[0] = mu0_dev

                            if n_mom >= 2:
                                res = stencil_obj.matvec_gpu(v_old, v_cur)
                                if res is not None:
                                    v_cur = res.reshape(-1)
                                _gpu_scale_shift_inplace(cp, v_cur, v_old, a_scale, b_shift)
                                _zero_vacuum_vector_inplace(
                                    stencil_obj,
                                    v_cur,
                                    is_gpu=True,
                                    cp=cp,
                                    active_mask=active_mask,
                                    active_dof_real_gpu=active_dof_real_gpu,
                                )
                                reg_matvecs += 1
                                mu1_dev = _gpu_vdot_real_dev_f64(cp, v_cur, v_old)
                                mu_dev[1] = mu1_dev

                                m = 1
                                while 2 * m < n_mom:
                                    mu_dev[2 * m] = 2.0 * _gpu_norm2_dev_f64(cp, v_cur) - mu0_dev
                                    if 2 * m + 1 >= n_mom:
                                        break
                                    v_old, v_cur = _call_chebyshev_step(
                                        stencil_obj.chebyshev_step_gpu, v_cur, v_old, a_scale, b_shift
                                    )
                                    _zero_vacuum_vector_inplace(
                                        stencil_obj,
                                        v_cur,
                                        is_gpu=True,
                                        cp=cp,
                                        active_mask=active_mask,
                                        active_dof_real_gpu=active_dof_real_gpu,
                                    )
                                    reg_matvecs += 1
                                    mu_dev[2 * m + 1] = (
                                        2.0 * _gpu_vdot_real_dev_f64(cp, v_cur, v_old) - mu1_dev
                                    )
                                    m += 1

                        with gpu_timer.transfer():
                            mu_host = cp.asnumpy(mu_dev)
                        probe_moments[r_idx] += float(kw) * mu_host

                peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))
                k_fin_ms, t_fin_ms = gpu_timer.finalize()
                gpu_kernel_ms = float(k_fin_ms + reg_shared_k_ms)
                transfer_ms = float(t_fin_ms + reg_shared_t_ms)
                elapsed_s = time.perf_counter() - t0
                del v_old, v_cur, mu_dev, active_dof_real_gpu, slab_host, _pmem, v0_host
                try:
                    cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass
            else:
                t0 = time.perf_counter()
                v_old_c = np.empty(dim, dtype=np_dtype)
                v_cur_c = np.empty(dim, dtype=np_dtype)
                real_dt = np.float32 if np_dtype == np.complex64 else np.float64
                neg_b = real_dt(-b_shift)
                inv_a = real_dt(1.0 / a_scale)

                for kp, kw in zip(k_tuple, w_tuple):
                    if explicit_k_sweep:
                        stencil_obj.set_k_frac(kp)
                    for r_idx in range(eff_R):
                        if p_type == "exact":
                            v_old_c.fill(0)
                            v_old_c[int(active_dof_idx[r_idx])] = np_dtype.type(1.0)
                        else:
                            _build_deterministic_region_probe_host(
                                v_old_c,
                                sqrt_w_dof=sqrt_w_dof,
                                active_dof_idx=active_dof_idx,
                                probe_type=p_type,
                                sample_seed=probe_seeds[r_idx],
                            )
                        _zero_vacuum_vector_inplace(
                            stencil_obj, v_old_c, is_gpu=False, cp=None, active_mask=active_mask
                        )
                        mu_sample = np.zeros(n_mom, dtype=np.float64)
                        mu0 = _host_norm2_f64(v_old_c)
                        mu_sample[0] = mu0

                        if n_mom >= 2:
                            hv = np.asarray(stencil_obj.matvec_cpu(v_old_c), dtype=np_dtype).reshape(-1)
                            np.copyto(v_cur_c, hv)
                            v_cur_r = v_cur_c.view(real_dt)
                            v_old_r = v_old_c.view(real_dt)
                            step_r = 2 * _DEFAULT_CPU_AXPY_ELEMS
                            for s in range(0, v_cur_r.size, step_r):
                                e = min(s + step_r, v_cur_r.size)
                                v_cur_r[s:e] += neg_b * v_old_r[s:e]
                                v_cur_r[s:e] *= inv_a
                            _zero_vacuum_vector_inplace(
                                stencil_obj, v_cur_c, is_gpu=False, cp=None, active_mask=active_mask
                            )
                            reg_matvecs += 1
                            mu1 = _host_vdot_c128(v_cur_c, v_old_c).real
                            mu_sample[1] = mu1

                            m = 1
                            while 2 * m < n_mom:
                                mu_sample[2 * m] = 2.0 * _host_norm2_f64(v_cur_c) - mu0
                                if 2 * m + 1 >= n_mom:
                                    break
                                v_old_c, v_cur_c = _call_chebyshev_step(
                                    stencil_obj.chebyshev_step_cpu, v_cur_c, v_old_c, a_scale, b_shift
                                )
                                _zero_vacuum_vector_inplace(
                                    stencil_obj, v_cur_c, is_gpu=False, cp=None, active_mask=active_mask
                                )
                                reg_matvecs += 1
                                mu_sample[2 * m + 1] = (
                                    2.0 * _host_vdot_c128(v_cur_c, v_old_c).real - mu1
                                )
                                m += 1

                        probe_moments[r_idx] += float(kw) * mu_sample

                elapsed_s = time.perf_counter() - t0
                gpu_kernel_ms = 0.0
                transfer_ms = 0.0

            probe_ldos = np.empty((eff_R, shared_e_grid.size), dtype=np.float64)
            for r_idx in range(eff_R):
                dos_r = reconstruct_kpm_dos(
                    probe_moments[r_idx],
                    shared_e_grid,
                    a_scale,
                    b_shift,
                    kernel=k_canonical,
                    kernel_beta=kernel_beta,
                )
                probe_ldos[r_idx] = np.maximum(0.0, scale_per_atom * dos_r)

            mean_moments = np.tensordot(exact_weights, probe_moments, axes=(0, 0))
            if p_type == "exact":
                ldos_mean = np.maximum(0.0, np.tensordot(exact_weights, probe_ldos, axes=(0, 0)))
                ldos_jk_se = np.zeros_like(ldos_mean)
            else:
                ldos_mean = np.maximum(0.0, np.mean(probe_ldos, axis=0))
                if eff_R >= 2:
                    loo = (float(eff_R) * ldos_mean[None, :] - probe_ldos) / float(eff_R - 1)
                    loo_mean = np.mean(loo, axis=0)
                    ldos_jk_se = np.sqrt(
                        ((float(eff_R - 1)) / float(eff_R))
                        * np.sum((loo - loo_mean[None, :]) ** 2, axis=0)
                    )
                else:
                    ldos_jk_se = np.zeros_like(ldos_mean)

            results[str(region_name)] = RegionProjectedLDOSResult(
                region_name=str(region_name),
                active_region_atoms=active_reg_atoms,
                region_physical_orbitals=reg_phys_orbs,
                active_physical_orbitals=active_phys_orbitals,
                n_atoms=n_atoms,
                dimension=dim,
                e_grid=shared_e_grid.copy(),
                ldos_per_atom=ldos_mean,
                ldos_jackknife_se=ldos_jk_se,
                probe_ldos_per_atom=probe_ldos,
                moments=mean_moments,
                probe_moments=probe_moments,
                kernel=k_canonical,
                kernel_beta=float(kernel_beta),
                effective_sigma_eV=float(eff_sigma),
                probe_type=p_type,
                n_probes=eff_R,
                n_moments=n_mom,
                a_scale=float(a_scale),
                b_shift=float(b_shift),
                spectral_bounds=eff_bounds,
                bounds_method=resolved_bm,
                k_points=k_tuple,
                k_weights=w_tuple,
                backend=resolved_backend,
                dtype=dtype_label,
                cpu_fallback=cpu_fallback,
                cpu_baseline=cpu_baseline,
                matvec_count=int(reg_matvecs),
                elapsed_s=float(elapsed_s),
                gpu_kernel_ms=float(gpu_kernel_ms),
                host_device_transfer_ms=float(transfer_ms),
                peak_ram_mb=_process_peak_ram_mb(),
                peak_vram_mb=float(peak_vram_gb * 1024.0) if is_gpu else 0.0,
            )

        return results
    finally:
        if explicit_k_sweep and orig_k_frac is not None:
            stencil_obj.set_k_frac(orig_k_frac)


def reconstruct_exact_eigenpair_region_ldos(
    evals_eV: np.ndarray,
    evecs: np.ndarray,
    region_masks: Mapping[str, np.ndarray],
    e_grid: np.ndarray,
    *,
    a_scale: float,
    b_shift: float,
    n_moments: int,
    local_dim: int = 20,
    active_atom_mask: Optional[np.ndarray] = None,
    kernel: str = "pos_kb2",
    kernel_beta: float = 6.0,
) -> Dict[str, np.ndarray]:
    """Reconstruct exact Path P1 eigenpair region-projected per-atom LDOS with matched KPM kernel.

    Evaluates the exact Chebyshev moments ``mu_m = sum_n w_{S,n} T_m((E_n - b_shift) / a_scale)``
    of the certified Path P1 eigenpairs ``(evals_eV, evecs)`` and applies ``reconstruct_kpm_dos``
    with the identical kernel ``(kernel, kernel_beta, n_moments)``, providing an exact
    deterministic reference for Path P2 KPM LDOS cross-checks.
    """
    ev = np.asarray(evals_eV, dtype=np.float64).reshape(-1)
    psi = np.asarray(evecs)
    if psi.ndim != 2 or psi.shape[1] != ev.size:
        raise ValueError(f"evecs shape {psi.shape} incompatible with evals size {ev.size}.")
    ldim = int(local_dim)
    if (psi.shape[0] % ldim) != 0:
        raise ValueError(f"evecs row count {psi.shape[0]} not divisible by local_dim={ldim}.")
    n_vec_atoms = psi.shape[0] // ldim
    if active_atom_mask is not None:
        act = np.asarray(active_atom_mask, dtype=bool).reshape(-1)
        n_full_atoms = int(act.size)
        n_act = int(np.count_nonzero(act))
    else:
        act = None
        n_full_atoms = n_vec_atoms
        n_act = n_vec_atoms

    prob_dof = np.abs(psi) ** 2  # shape (n_vec_atoms * ldim, n_states)
    if n_vec_atoms == n_full_atoms:
        full_prob_dof = prob_dof
    elif act is not None and n_vec_atoms == n_act:
        full_prob_mat = np.zeros((n_full_atoms, ldim, ev.size), dtype=np.float64)
        full_prob_mat[np.flatnonzero(act), :, :] = prob_dof.reshape(n_act, ldim, ev.size)
        full_prob_dof = full_prob_mat.reshape(n_full_atoms * ldim, ev.size)
    else:
        raise ValueError(
            f"Cannot map evecs atom count {n_vec_atoms} to active_atom_mask (full={n_full_atoms}, active={n_act})."
        )

    a = float(a_scale)
    b = float(b_shift)
    x_ev = np.clip((ev - b) / a, -1.0 + 1e-15, 1.0 - 1e-15)
    theta_ev = np.arccos(x_ev)
    m_idx = np.arange(int(n_moments), dtype=np.float64)
    T_ev = np.cos(np.outer(m_idx, theta_ev))  # (n_moments, n_states)

    e_arr = np.asarray(e_grid, dtype=np.float64)
    out: Dict[str, np.ndarray] = {}
    for region_name, raw_mask in region_masks.items():
        w_dof, active_reg_atoms, trace_w = _resolve_region_dof_weights(
            raw_mask,
            active_atom_mask=act,
            n_atoms=n_full_atoms,
            local_dim=ldim,
            dimension=n_full_atoms * ldim,
            grid_shape=(n_full_atoms, 1, 1),
        )
        if active_reg_atoms == 0 or trace_w <= 0.0 or ev.size == 0:
            out[str(region_name)] = np.zeros_like(e_arr, dtype=np.float64)
            continue
        state_weights_norm = (w_dof @ full_prob_dof) / float(trace_w)
        mu_exact = T_ev @ state_weights_norm
        scale_per_atom = float(trace_w) / float(active_reg_atoms)
        dos_norm = reconstruct_kpm_dos(
            mu_exact, e_arr, a, b, kernel=kernel, kernel_beta=kernel_beta
        )
        out[str(region_name)] = np.maximum(0.0, scale_per_atom * dos_norm)
    return out


def extract_locked_ldos_onset_gap(
    e_grid: np.ndarray,
    ldos_per_atom: np.ndarray,
    *,
    fermi_reference_eV: float,
    edge_reference_window_span_eV: float = 1.20,
    alpha_threshold: float = 0.10,
    probe_ldos_per_atom: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Deterministic locked LDOS onset gap extractor with leave-one-out jackknife SE (M07).

    Scans outward from ``fermi_reference_eV`` for the first sub-grid linearly interpolated
    energy below/above ``fermi_reference_eV`` where ``ldos_per_atom`` crosses
    ``alpha_threshold * max_edge_ldos`` within ``[E_F - span, E_F]`` (valence) and
    ``[E_F, E_F + span]`` (conduction).
    """
    e_arr = np.asarray(e_grid, dtype=np.float64).reshape(-1)
    rho = np.asarray(ldos_per_atom, dtype=np.float64).reshape(-1)
    if e_arr.size < 3 or rho.size != e_arr.size:
        raise ValueError("e_grid and ldos_per_atom must be 1D arrays of equal length >= 3.")
    if not (np.all(np.isfinite(e_arr)) and np.all(np.isfinite(rho))):
        raise ValueError("e_grid and ldos_per_atom must contain only finite values.")
    if not np.all(np.diff(e_arr) > 0.0):
        raise ValueError("e_grid must be strictly increasing.")
    pre_clip_neg_count = int(np.sum(rho < 0.0))
    pre_clip_min_val = float(np.min(rho))
    zeroth_moment_integral = float(np.trapezoid(rho, e_arr)) if hasattr(np, "trapezoid") else float(np.trapz(rho, e_arr))
    ef = float(fermi_reference_eV)
    span = float(edge_reference_window_span_eV)
    alpha = float(alpha_threshold)
    if not (math.isfinite(ef) and span > 0.0 and 0.0 < alpha < 1.0):
        raise ValueError("Invalid onset extraction parameters.")

    v_win = (e_arr >= ef - span) & (e_arr <= ef)
    c_win = (e_arr >= ef) & (e_arr <= ef + span)
    if not np.any(v_win) or not np.any(c_win):
        raise ValueError("e_grid does not cover [E_F - span, E_F + span].")
    i_right = int(np.searchsorted(e_arr, ef, side="left"))
    i_left = max(0, i_right - 1)

    def _extract_one(curve: np.ndarray) -> Tuple[float, float, float, float, float]:
        rho_ef = float(np.interp(ef, e_arr, curve))
        v_peak = max(float(np.max(curve[v_win])), rho_ef)
        c_peak = max(float(np.max(curve[c_win])), rho_ef)
        if v_peak <= 0.0 or c_peak <= 0.0:
            raise ValueError("Reference band-edge LDOS window has zero peak weight.")
        v_thr = alpha * v_peak
        c_thr = alpha * c_peak

        # Valence scan strictly downward from exact (ef, rho_ef)
        if rho_ef >= v_thr:
            e_v = ef
        else:
            prev_e, prev_r = ef, rho_ef
            vi = i_left if e_arr[i_left] <= ef else -1
            e_v = float(e_arr[0])
            while vi >= 0:
                cur_e, cur_r = float(e_arr[vi]), float(curve[vi])
                if cur_r >= v_thr:
                    if cur_r > prev_r:
                        frac_v = (v_thr - prev_r) / (cur_r - prev_r)
                        e_v = float(prev_e + frac_v * (cur_e - prev_e))
                    else:
                        e_v = cur_e
                    break
                prev_e, prev_r = cur_e, cur_r
                vi -= 1

        # Conduction scan strictly upward from exact (ef, rho_ef)
        if rho_ef >= c_thr:
            e_c = ef
        else:
            prev_e, prev_r = ef, rho_ef
            ci = i_right if (i_right < e_arr.size and e_arr[i_right] >= ef) else e_arr.size
            if ci > 0 and e_arr[ci - 1] == ef and ci - 1 < i_right:
                ci = ci - 1
            e_c = float(e_arr[-1])
            n_e = e_arr.size
            while ci < n_e:
                cur_e, cur_r = float(e_arr[ci]), float(curve[ci])
                if cur_r >= c_thr:
                    if cur_r > prev_r:
                        frac_c = (c_thr - prev_r) / (cur_r - prev_r)
                        e_c = float(prev_e + frac_c * (cur_e - prev_e))
                    else:
                        e_c = cur_e
                    break
                prev_e, prev_r = cur_e, cur_r
                ci += 1

        return e_v, e_c, float(e_c - e_v), v_peak, c_peak

    ev_0, ec_0, egap_0, v_pk, c_pk = _extract_one(rho)
    ev_se = 0.0
    ec_se = 0.0
    egap_se = 0.0
    loo_gaps: List[float] = []

    if probe_ldos_per_atom is not None:
        prb = np.asarray(probe_ldos_per_atom, dtype=np.float64)
        if prb.ndim == 2 and prb.shape[0] >= 2 and prb.shape[1] == e_arr.size:
            R = int(prb.shape[0])
            mean_p = np.mean(prb, axis=0)
            loo_ev = np.empty(R, dtype=np.float64)
            loo_ec = np.empty(R, dtype=np.float64)
            loo_eg = np.empty(R, dtype=np.float64)
            for r in range(R):
                loo_curve = np.maximum(0.0, (float(R) * mean_p - prb[r]) / float(R - 1))
                rv, rc, rg, _, _ = _extract_one(loo_curve)
                loo_ev[r] = rv
                loo_ec[r] = rc
                loo_eg[r] = rg
            fac = (float(R - 1)) / float(R)
            ev_se = float(np.sqrt(fac * np.sum((loo_ev - np.mean(loo_ev)) ** 2)))
            ec_se = float(np.sqrt(fac * np.sum((loo_ec - np.mean(loo_ec)) ** 2)))
            egap_se = float(np.sqrt(fac * np.sum((loo_eg - np.mean(loo_eg)) ** 2)))
            loo_gaps = [float(x) for x in loo_eg]

    return {
        "fermi_reference_eV": ef,
        "pre_clip_negative_count": pre_clip_neg_count,
        "pre_clip_min_ldos": pre_clip_min_val,
        "zeroth_moment_integral": zeroth_moment_integral,
        "edge_reference_window_span_eV": span,
        "alpha_threshold": alpha,
        "valence_ref_peak_ldos": v_pk,
        "conduction_ref_peak_ldos": c_pk,
        "E_v_onset_eV": ev_0,
        "E_c_onset_eV": ec_0,
        "E_gap_eV": egap_0,
        "E_v_onset_jackknife_se_eV": ev_se,
        "E_c_onset_jackknife_se_eV": ec_se,
        "E_gap_jackknife_se_eV": egap_se,
        "loo_E_gap_replicates_eV": loo_gaps,
    }


# ---------------------------------------------------------------------------
# Mode B-CheFSI: Column-Streamed Chebyshev-Filtered Subspace Iteration
# ---------------------------------------------------------------------------

@dataclass
class CheFSIResult:
    """Result container for column-streamed Chebyshev-Filtered Subspace Iteration."""

    energies: np.ndarray
    eigenvectors: np.ndarray
    residuals: np.ndarray
    kramers_splitting_eV: float
    converged: bool
    outer_iters: int
    matvec_count: int
    elapsed_s: float
    ms_per_matvec: float
    effective_bandwidth_gbs: float
    peak_vram_gb: float
    peak_host_ram_gb: float
    accumulate_on_host: bool
    backend: str
    dtype: str
    n_atoms: int
    dimension: int
    spectral_bounds: Tuple[float, float]
    target_eV: float
    half_width_eV: float
    poly_degree: int
    subspace_dim: int
    residual_history: List[float] = field(default_factory=list)

    @property
    def max_residual_eV(self) -> float:
        return float(np.max(self.residuals)) if self.residuals.size else 0.0

    @property
    def n_states(self) -> int:
        return int(self.energies.size)


def _compute_kramers_splitting(energies: np.ndarray) -> float:
    """Compute max Kramers doublet splitting ``max |E_{2k+1} - E_{2k}|`` on sorted energies."""
    n_pairs = int(energies.size) // 2
    if n_pairs < 1:
        return 0.0
    diffs = np.abs(energies[1 : 2 * n_pairs : 2] - energies[0 : 2 * n_pairs : 2])
    return float(np.max(diffs))


def _tighten_bounds_lanczos_2vec(
    stencil: Any,
    v_cur: Any,
    v_old: Any,
    outer_bounds: Tuple[float, float],
    *,
    is_gpu: bool,
    cp: Optional[Any],
    np_dtype: np.dtype,
    n_steps: int = 16,
    seed: int = 1729,
    safety_pad_frac: float = 0.015,
    active_mask: Optional[np.ndarray] = None,
) -> Tuple[Tuple[float, float], int]:
    """Tighten outer Gershgorin bounds via 2-vector Lanczos (zero extra VRAM/RAM).

    Reuses the two preallocated working vectors ``(v_cur, v_old)`` and the
    stencil's in-place ``chebyshev_step`` with ``(a = 2*beta, b = 0)`` to form
    ``w = beta * ((2 / (2*beta)) H q_k - q_{k-1}) = H q_k - beta q_{k-1}``.
    Returns ``((e_lo, e_hi), matvecs_used)`` clamped strictly inside ``outer_bounds``.
    """
    dim = int(stencil.dimension)
    local_dim = int(getattr(stencil, "local_dim", 1))
    eff_mask = active_mask if active_mask is not None else _get_stencil_active_atom_mask(stencil)
    mask_info = (eff_mask.astype(np.float32, copy=False), True) if eff_mask is not None else None
    steps = min(int(n_steps), max(2, dim))
    real_dt = np.float32 if np_dtype == np.complex64 else np.float64
    matvecs = 0

    # Initialize v_cur = q_0 (unit-norm random phase vector on active sites)
    if is_gpu:
        assert cp is not None
        cp_real_dt = cp.float32 if np_dtype == np.complex64 else cp.float64
        _gpu_fill_random_phase(
            cp,
            v_cur,
            int(seed) ^ 0x51A7,
            mask_info=mask_info,
            local_dim=local_dim if mask_info is not None else 1,
        )
        _zero_vacuum_vector_inplace(stencil, v_cur, is_gpu=True, cp=cp, active_mask=eff_mask)
        res = stencil.matvec_gpu(v_cur, v_old)
        if res is not None:
            v_old = res.reshape(-1)
        _zero_vacuum_vector_inplace(stencil, v_old, is_gpu=True, cp=cp, active_mask=eff_mask)
        matvecs += 1
        a0 = _gpu_vdot_c128(cp, v_cur, v_old).real
        _gpu_axpy_real_inplace(cp, v_old, -a0, v_cur)
        b0 = math.sqrt(max(0.0, _gpu_norm2_f64(cp, v_old)))
    else:
        rng = np.random.default_rng(int(seed) ^ 0x51A7)
        _host_fill_random_phase(
            v_cur,
            rng,
            mask_info=mask_info,
            local_dim=local_dim if mask_info is not None else 1,
        )
        _zero_vacuum_vector_inplace(stencil, v_cur, is_gpu=False, cp=None, active_mask=eff_mask)
        hv = np.asarray(stencil.matvec_cpu(v_cur), dtype=np_dtype).reshape(-1)
        np.copyto(v_old, hv)
        _zero_vacuum_vector_inplace(stencil, v_old, is_gpu=False, cp=None, active_mask=eff_mask)
        matvecs += 1
        a0 = _host_vdot_c128(v_cur, v_old).real
        _host_axpy_inplace(v_old, -a0, v_cur)
        b0 = math.sqrt(max(0.0, _host_norm2_f64(v_old)))

    alphas: List[float] = [float(a0)]
    betas: List[float] = []
    b_last = float(b0)

    if b0 > 1e-12 and steps >= 2:
        if is_gpu:
            assert cp is not None
            v_old.view(cp_real_dt)[:] *= cp_real_dt(1.0 / b0)
        else:
            v_old.view(real_dt)[:] *= real_dt(1.0 / b0)
        betas.append(float(b0))
        v_old, v_cur = v_cur, v_old  # v_old = q_0, v_cur = q_1

        step_fn = stencil.chebyshev_step_gpu if is_gpu else stencil.chebyshev_step_cpu
        for k in range(1, steps):
            b_prev = betas[-1]
            # v_q = q_k, v_w = (1 / b_prev) * H q_k - q_{k-1}
            v_q, v_w = _call_chebyshev_step(step_fn, v_cur, v_old, 2.0 * b_prev, 0.0)
            _zero_vacuum_vector_inplace(stencil, v_w, is_gpu=is_gpu, cp=cp, active_mask=eff_mask)
            matvecs += 1
            if is_gpu:
                assert cp is not None
                v_w.view(cp_real_dt)[:] *= cp_real_dt(b_prev)
                ak = _gpu_vdot_c128(cp, v_q, v_w).real
                _gpu_axpy_real_inplace(cp, v_w, -ak, v_q)
                bk = math.sqrt(max(0.0, _gpu_norm2_f64(cp, v_w)))
            else:
                v_w.view(real_dt)[:] *= real_dt(b_prev)
                ak = _host_vdot_c128(v_q, v_w).real
                _host_axpy_inplace(v_w, -ak, v_q)
                bk = math.sqrt(max(0.0, _host_norm2_f64(v_w)))

            alphas.append(float(ak))
            b_last = float(bk)
            if k < steps - 1:
                if bk <= 1e-12:
                    break
                betas.append(float(bk))
                if is_gpu:
                    assert cp is not None
                    v_w.view(cp_real_dt)[:] *= cp_real_dt(1.0 / bk)
                else:
                    v_w.view(real_dt)[:] *= real_dt(1.0 / bk)
                v_old, v_cur = v_q, v_w

    m = len(alphas)
    g_lo, g_hi = float(outer_bounds[0]), float(outer_bounds[1])
    if m == 1:
        e_lo = alphas[0] - b_last - 0.05 * max(1.0, abs(alphas[0]))
        e_hi = alphas[0] + b_last + 0.05 * max(1.0, abs(alphas[0]))
    else:
        t_evals, t_evecs = sp_linalg.eigh_tridiagonal(
            np.asarray(alphas, dtype=np.float64),
            np.asarray(betas[: m - 1], dtype=np.float64),
        )
        # Rigorous extreme-Ritz residual padding + safety margin (Zhou et al., JCP 2006)
        r_lo = b_last * abs(float(t_evecs[-1, 0]))
        r_hi = b_last * abs(float(t_evecs[-1, -1]))
        span = float(t_evals[-1] - t_evals[0])
        pad = float(safety_pad_frac) * max(span, 1e-6)
        e_lo = float(t_evals[0]) - r_lo - pad
        e_hi = float(t_evals[-1]) + r_hi + pad

    lo_clamped = max(g_lo, e_lo)
    hi_clamped = min(g_hi, e_hi)
    if not (math.isfinite(lo_clamped) and math.isfinite(hi_clamped) and lo_clamped < hi_clamped):
        return (g_lo, g_hi), matvecs
    return (lo_clamped, hi_clamped), matvecs


def solve_chefsi_streamed(
    stencil: MatrixFreeStencilProtocol,
    *,
    target_eV: float = 0.05,
    half_width_eV: float = 0.12,
    num_bands: int = 4,
    subspace_dim: int = 8,
    poly_degree: int = 120,
    max_outer_iters: int = 8,
    tol: float = 1e-4,
    backend: str = "auto",
    dtype: str = "c64",
    accumulate_on_host: Union[str, bool] = "auto",
    seed: int = 1729,
    bounds: Optional[Tuple[float, float]] = None,
    slab_mb: float = 128.0,
    tighten_bounds: bool = True,
) -> CheFSIResult:
    """Compute exact interior band-edge eigenstates via column-streamed CheFSI.

    Applies a degree-``poly_degree`` Jackson-damped bandpass Chebyshev filter
    centered at ``target_eV`` **one column at a time** on GPU while holding all
    ``subspace_dim`` basis columns in host RAM:

    - When ``accumulate_on_host="auto"`` and ``3 * vec_bytes > 0.85 * free_vram``,
      keeps only **2 vectors** in GPU VRAM (``v_old``, ``v_cur``) and streams
      ``y_acc += c_m * v_cur`` into host RAM in ``slab_mb`` (default 128 MiB)
      pinned slabs, overwriting each host column in-place.
    - Below that VRAM threshold, keeps all 3 vectors (``v_old``, ``v_cur``,
      ``y_acc``) resident in GPU VRAM with fused zero-temp accumulation.

    Each outer iteration performs two-pass Modified Gram-Schmidt
    orthonormalization on host, column-by-column Rayleigh-Ritz projection
    ``H_sub = Q^H (H Q)``, exact original-``H`` residual verification
    ``||H v_i - E_i v_i||_2``, and Krylov-Bogoliubov ghost-free selection of
    the ``num_bands`` states nearest ``target_eV``.
    """
    dim = int(stencil.dimension)
    n_atoms = int(stencil.n_atoms)
    nb = int(num_bands)
    m_sub = int(subspace_dim)
    deg = int(poly_degree)
    max_it = int(max_outer_iters)
    tol_f = float(tol)
    slab_bytes = max(4096, int(round(float(slab_mb) * 1024.0 * 1024.0)))

    if nb < 1 or nb > dim:
        raise ValueError(f"num_bands must satisfy 1 <= num_bands <= {dim}, got {num_bands}.")
    if m_sub < nb:
        raise ValueError(f"subspace_dim ({subspace_dim}) must be >= num_bands ({num_bands}).")
    m_sub = min(m_sub, dim)
    if deg < 1:
        raise ValueError(f"poly_degree must be >= 1, got {poly_degree}.")
    if max_it < 1:
        raise ValueError(f"max_outer_iters must be >= 1, got {max_outer_iters}.")
    if not (math.isfinite(tol_f) and tol_f >= 0.0):
        raise ValueError(f"tol must be finite and >= 0, got {tol}.")

    np_dtype, dtype_label = _resolve_complex_dtype(dtype)
    real_dt = np.float32 if np_dtype == np.complex64 else np.float64
    vec_bytes = dim * np_dtype.itemsize
    bytes_per_mv = _stencil_bytes_per_matvec(stencil, dtype_label, np_dtype)

    resolved_backend, cp = _resolve_backend(backend, stencil)
    is_gpu = resolved_backend == "gpu"
    a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil, bounds)

    free_vram = _gpu_free_vram_bytes(cp) if is_gpu else None
    use_host_acc = _should_accumulate_on_host(
        accumulate_on_host, vec_bytes, free_vram, is_gpu=is_gpu
    )

    if is_gpu:
        assert cp is not None
        _gpu_sync(cp)
    t0 = time.perf_counter()

    # Allocate host subspace V of shape (m_sub, dim) row-major so each column V[j]
    # is 1D C-contiguous for zero-copy DMA and slab streaming.
    V = np.empty((m_sub, dim), dtype=np_dtype)
    rng = np.random.default_rng(int(seed))
    for j in range(m_sub):
        _host_fill_random_gaussian(V[j], rng)
    _host_mgs2_inplace(V, rng)

    slab_elems = max(1, min(dim, slab_bytes // np_dtype.itemsize))
    slab_host, _pinned_mem = _alloc_pinned_slab(cp if is_gpu else None, slab_elems, np_dtype)

    peak_vram_gb = 0.0
    matvec_count = 0
    residual_history: List[float] = []

    if is_gpu:
        assert cp is not None
        cp_dtype = cp.complex64 if np_dtype == np.complex64 else cp.complex128
        v_old = cp.empty(dim, dtype=cp_dtype)
        v_cur = cp.empty(dim, dtype=cp_dtype)
        y_acc = None if use_host_acc else cp.empty(dim, dtype=cp_dtype)
        peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))
    else:
        v_old = np.empty(dim, dtype=np_dtype)
        v_cur = np.empty(dim, dtype=np_dtype)
        y_acc = None if use_host_acc else np.empty(dim, dtype=np_dtype)

    # Tighten conservative Gershgorin outer bounds via 16-step 2-vector Lanczos
    # (zero extra VRAM/RAM; ~2x sharper Chebyshev bandpass filter per poly_degree).
    if bounds is None and tighten_bounds and dim >= 2:
        tight_bounds, lanczos_mvs = _tighten_bounds_lanczos_2vec(
            stencil,
            v_cur,
            v_old,
            eff_bounds,
            is_gpu=is_gpu,
            cp=cp,
            np_dtype=np_dtype,
            n_steps=16,
            seed=int(seed),
        )
        matvec_count += lanczos_mvs
        a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(
            stencil, tight_bounds, bounds_eps=0.01
        )

    coeffs = bandpass_chebyshev_coeffs(target_eV, half_width_eV, a_scale, b_shift, deg)
    neg_b_r = real_dt(-b_shift)
    inv_a_r = real_dt(1.0 / a_scale)

    evals = np.zeros(m_sub, dtype=np.float64)
    all_res = np.full(m_sub, np.inf, dtype=np.float64)
    selected = np.arange(nb, dtype=np.intp)
    outer_iters = 0
    converged = False

    for outer_it in range(1, max_it + 1):
        outer_iters = outer_it

        # ------------------------------------------------------------------
        # 1. Column-by-column degree-poly_degree Chebyshev bandpass filter
        # ------------------------------------------------------------------
        if is_gpu:
            assert cp is not None
            cp_real_dt = cp.float32 if np_dtype == np.complex64 else cp.float64
            for j in range(m_sub):
                _gpu_upload_vector(v_old, V[j], slab_host)
                if use_host_acc:
                    # Overwrite V[j] in-place on host as the accumulator y_acc
                    V[j].view(real_dt)[:] *= real_dt(coeffs[0])
                else:
                    assert y_acc is not None
                    cp.multiply(
                        v_old.view(cp_real_dt),
                        cp_real_dt(coeffs[0]),
                        out=y_acc.view(cp_real_dt),
                    )

                # k = 1: v_cur = H_s v_old
                res = stencil.matvec_gpu(v_old, v_cur)
                if res is not None:
                    v_cur = res.reshape(-1)
                _gpu_scale_shift_inplace(cp, v_cur, v_old, a_scale, b_shift)
                matvec_count += 1

                if use_host_acc:
                    _gpu_stream_axpy_to_host(V[j], float(coeffs[1]), v_cur, slab_host)
                else:
                    assert y_acc is not None
                    _gpu_axpy_real_inplace(cp, y_acc, float(coeffs[1]), v_cur)

                # k = 2 .. deg: in-place 2-vector recurrence
                for k in range(2, deg + 1):
                    v_old, v_cur = _call_chebyshev_step(
                        stencil.chebyshev_step_gpu, v_cur, v_old, a_scale, b_shift
                    )
                    matvec_count += 1
                    ck = float(coeffs[k])
                    if ck != 0.0:
                        if use_host_acc:
                            _gpu_stream_axpy_to_host(V[j], ck, v_cur, slab_host)
                        else:
                            assert y_acc is not None
                            _gpu_axpy_real_inplace(cp, y_acc, ck, v_cur)

                if not use_host_acc:
                    assert y_acc is not None
                    _gpu_download_vector(V[j], y_acc, slab_host)

            peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))
        else:
            for j in range(m_sub):
                np.copyto(v_old, V[j])
                if use_host_acc:
                    # Exercise the exact slabbed in-place host accumulation path on CPU too
                    V[j].view(real_dt)[:] *= real_dt(coeffs[0])
                else:
                    assert y_acc is not None
                    np.multiply(
                        v_old.view(real_dt),
                        real_dt(coeffs[0]),
                        out=y_acc.view(real_dt),
                    )

                # k = 1: v_cur = (H v_old - b_shift * v_old) / a_scale
                hv = np.asarray(stencil.matvec_cpu(v_old), dtype=np_dtype).reshape(-1)
                np.copyto(v_cur, hv)
                v_cur_r = v_cur.view(real_dt)
                v_old_r = v_old.view(real_dt)
                step_r = 2 * _DEFAULT_CPU_AXPY_ELEMS
                for s in range(0, v_cur_r.size, step_r):
                    e = min(s + step_r, v_cur_r.size)
                    v_cur_r[s:e] += neg_b_r * v_old_r[s:e]
                    v_cur_r[s:e] *= inv_a_r
                matvec_count += 1

                if use_host_acc:
                    c1_r = real_dt(coeffs[1])
                    for s in range(0, dim, slab_elems):
                        e = min(s + slab_elems, dim)
                        cnt = e - s
                        np.copyto(slab_host[:cnt], v_cur[s:e])
                        slab_host[:cnt].view(real_dt)[:] *= c1_r
                        V[j, s:e] += slab_host[:cnt]
                else:
                    assert y_acc is not None
                    _host_axpy_inplace(y_acc, float(coeffs[1]), v_cur)

                for k in range(2, deg + 1):
                    v_old, v_cur = _call_chebyshev_step(
                        stencil.chebyshev_step_cpu, v_cur, v_old, a_scale, b_shift
                    )
                    matvec_count += 1
                    ck = float(coeffs[k])
                    if ck != 0.0:
                        if use_host_acc:
                            ck_r = real_dt(ck)
                            for s in range(0, dim, slab_elems):
                                e = min(s + slab_elems, dim)
                                cnt = e - s
                                np.copyto(slab_host[:cnt], v_cur[s:e])
                                slab_host[:cnt].view(real_dt)[:] *= ck_r
                                V[j, s:e] += slab_host[:cnt]
                        else:
                            assert y_acc is not None
                            _host_axpy_inplace(y_acc, ck, v_cur)

                if not use_host_acc:
                    assert y_acc is not None
                    np.copyto(V[j], y_acc)

        # ------------------------------------------------------------------
        # 2. Two-pass Modified Gram-Schmidt orthonormalization on host
        # ------------------------------------------------------------------
        _host_mgs2_inplace(V, rng)

        # ------------------------------------------------------------------
        # 3. Column-by-column Rayleigh-Ritz projection H_sub = Q^H (H Q)
        #    (never stores W = H Q in host RAM)
        # ------------------------------------------------------------------
        H_sub = np.zeros((m_sub, m_sub), dtype=np.complex128)
        if is_gpu:
            assert cp is not None
            for j in range(m_sub):
                _gpu_upload_vector(v_old, V[j], slab_host)
                res = stencil.matvec_gpu(v_old, v_cur)
                if res is not None:
                    v_cur = res.reshape(-1)
                matvec_count += 1
                # Stream w_j = v_cur in pinned slabs and project onto all Q_i
                for s in range(0, dim, slab_elems):
                    e = min(s + slab_elems, dim)
                    cnt = e - s
                    v_cur[s:e].get(out=slab_host[:cnt])
                    for i in range(m_sub):
                        H_sub[i, j] += _host_vdot_c128(V[i, s:e], slab_host[:cnt])
        else:
            for j in range(m_sub):
                wj = np.asarray(stencil.matvec_cpu(V[j]), dtype=np_dtype).reshape(-1)
                matvec_count += 1
                for i in range(m_sub):
                    H_sub[i, j] = _host_vdot_c128(V[i], wj)

        H_sub = 0.5 * (H_sub + H_sub.conj().T)
        evals, Z = sp_linalg.eigh(H_sub)
        evals = np.asarray(evals, dtype=np.float64)

        # Rotate V <- Z.T @ V in-place in RAM-bounded slabs
        _host_rotate_inplace(V, Z)

        # ------------------------------------------------------------------
        # 4. Exact original-H residuals ||H v_i - E_i v_i||_2 / ||v_i||_2
        # ------------------------------------------------------------------
        all_res = np.empty(m_sub, dtype=np.float64)
        if is_gpu:
            assert cp is not None
            for k in range(m_sub):
                _gpu_upload_vector(v_old, V[k], slab_host)
                res = stencil.matvec_gpu(v_old, v_cur)
                if res is not None:
                    v_cur = res.reshape(-1)
                matvec_count += 1
                v_nrm = math.sqrt(max(_gpu_norm2_f64(cp, v_old), 1e-30))
                all_res[k] = _gpu_residual_norm_f64(cp, v_cur, v_old, float(evals[k])) / v_nrm
        else:
            for k in range(m_sub):
                vk = V[k]
                hvk = np.asarray(stencil.matvec_cpu(vk), dtype=np_dtype).reshape(-1)
                matvec_count += 1
                # Slabbed float64 residual norm
                v_nrm = math.sqrt(max(_host_norm2_f64(vk), 1e-30))
                res_sq = 0.0
                for s in range(0, dim, _DEFAULT_CPU_DOT_ELEMS):
                    e = min(s + _DEFAULT_CPU_DOT_ELEMS, dim)
                    diff = hvk[s:e].astype(np.complex128) - float(evals[k]) * vk[s:e].astype(np.complex128)
                    dr = diff.view(np.float64)
                    res_sq += float(np.dot(dr, dr))
                all_res[k] = math.sqrt(max(0.0, res_sq)) / v_nrm

        # Exact Krylov-Bogoliubov upper bound |E_i - target_eV| + r_i rejects
        # spurious interior ghost Ritz values without arbitrary magic cutoffs.
        kb_score = np.abs(evals - float(target_eV)) + all_res
        cand = np.argsort(kb_score)[:nb]
        selected = cand[np.argsort(evals[cand])]

        max_res_sel = float(np.max(all_res[selected]))
        residual_history.append(max_res_sel)
        if max_res_sel <= tol_f:
            converged = True
            break

    # Reorder V in-place so rows 0..nb-1 hold the selected eigenstates (sorted ascending)
    sel_list = [int(i) for i in selected]
    sel_set = set(sel_list)
    perm = sel_list + [i for i in range(m_sub) if i not in sel_set]
    _host_permute_rows_inplace(V, perm)

    energies_out = np.ascontiguousarray(evals[selected], dtype=np.float64)
    residuals_out = np.ascontiguousarray(all_res[selected], dtype=np.float64)
    kramers_split = _compute_kramers_splitting(energies_out)

    # Return eigenvectors with shape (dimension, num_bands) matching kane3d convention.
    # For modest sizes (<256 MiB) compact to nb rows so extra subspace rows can be GC'd;
    # for huge >100M-atom runs keep a zero-copy transpose view of V[:nb] to avoid 2x RAM spike.
    if nb < m_sub and (nb * vec_bytes) < (256 * 1024 * 1024):
        eigenvectors_out = V[:nb].copy().T
    else:
        eigenvectors_out = V[:nb].T

    if is_gpu:
        assert cp is not None
        _gpu_sync(cp)
        peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))
        del v_old, v_cur, y_acc
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    elapsed_s = time.perf_counter() - t0
    elapsed_safe = max(elapsed_s, 1e-12)
    ms_per_mv = (elapsed_s * 1000.0) / float(max(1, matvec_count))
    eff_bw_gbs = (float(matvec_count) * float(bytes_per_mv)) / (elapsed_safe * 1e9)

    host_vec_count = m_sub + (0 if is_gpu else (2 if use_host_acc else 3))
    peak_host_ram_gb = (
        float(host_vec_count * vec_bytes + slab_host.nbytes) / float(1024 ** 3)
    )

    return CheFSIResult(
        energies=energies_out,
        eigenvectors=eigenvectors_out,
        residuals=residuals_out,
        kramers_splitting_eV=float(kramers_split),
        converged=bool(converged),
        outer_iters=int(outer_iters),
        matvec_count=int(matvec_count),
        elapsed_s=float(elapsed_s),
        ms_per_matvec=float(ms_per_mv),
        effective_bandwidth_gbs=float(eff_bw_gbs),
        peak_vram_gb=float(peak_vram_gb),
        peak_host_ram_gb=float(peak_host_ram_gb),
        accumulate_on_host=bool(use_host_acc),
        backend=resolved_backend,
        dtype=dtype_label,
        n_atoms=n_atoms,
        dimension=dim,
        spectral_bounds=eff_bounds,
        target_eV=float(target_eV),
        half_width_eV=float(half_width_eV),
        poly_degree=deg,
        subspace_dim=m_sub,
        residual_history=residual_history,
    )
