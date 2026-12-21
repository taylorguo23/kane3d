"""Pieper-style Batched GPU/CPU Chebyshev Filter Diagonalization (ChebFD).

Computes all exact interior eigenstates of a matrix-free tight-binding
Hamiltonian inside a user-specified energy window ``[e_lo, e_hi]`` using:

- Tight 3-vector Lanczos spectral bounds ``(a_scale, b_shift)`` (nearly 2x
  tighter than Gershgorin, halving required filter polynomial degree).
- Exact Jackson-damped bandpass Chebyshev indicator polynomial of degree
  ``N_p = max(120, min(4000, ceil(6 * pi * a_scale / max(e_hi - e_lo, 0.02))))``.
- VRAM-safe batched filtering in chunks of ``batch_size`` columns (strictly 3
  chunk work arrays ``T_old, T_cur, Acc``), using duck-typed batched stencil
  methods (``matvec_batch_gpu`` / ``chebyshev_step_batch_gpu``) when present
  with zero-copy contiguous per-column fallbacks, and automatic host-pinned
  column streaming whenever the subspace exceeds ``vram_budget_gib``.
- Mixed-precision ``c64`` filtering + ``c128`` Rayleigh-Ritz projection with
  automatic ``c128`` Chebyshev polish when residuals approach the ``float32``
  noise floor (achieving ``<1e-8 eV`` eigenvalue parity, ``<1e-6 eV``
  residual, and ``<1e-10 eV`` Kramers doublet fidelity).
- Two-pass Modified Gram-Schmidt orthonormalization (MGS2) in ``complex128``/
  ``float64`` precision, Kramers-safe eigenpair locking/deflation, window
  completeness certification (``n_in < subspace_dim``), and optional optical
  dipole matrix elements ``|<psi_i | v_alpha | psi_j>|^2`` and atom-resolved
  IPR / localization radius diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg as sp_linalg

from kane3d.gpu_tb.kpm_and_chefsi import (
    _DEFAULT_CPU_AXPY_ELEMS,
    _DEFAULT_CPU_DOT_ELEMS,
    _DEFAULT_GPU_SLAB_BYTES,
    _DEFAULT_HOST_SLAB_BYTES,
    MatrixFreeStencilProtocol,
    _CudaEventAccumulator,
    _alloc_pinned_slab,
    _build_active_dof_mask_gpu,
    _call_chebyshev_step,
    _estimate_spectral_bounds_lanczos_with_telemetry,
    _get_stencil_active_atom_mask,
    _gpu_axpy_real_inplace,
    _gpu_download_vector,
    _gpu_free_vram_bytes,
    _gpu_norm2_dev_f64,
    _gpu_norm2_f64,
    _gpu_residual_norm_f64,
    _gpu_scale_shift_inplace,
    _gpu_stream_axpy_to_host,
    _gpu_sync,
    _gpu_upload_vector,
    _gpu_vdot_c128,
    _gpu_vram_used_gb,
    _host_axpy_inplace,
    _host_fill_random_gaussian,
    _host_norm2_f64,
    _host_permute_rows_inplace,
    _host_rotate_inplace,
    _host_vdot_c128,
    _process_peak_ram_mb,
    _resolve_backend,
    _resolve_complex_dtype,
    _resolve_spectral_bounds,
    _stencil_bytes_per_matvec,
    _zero_vacuum_vector_inplace,
    compute_kpm_dos,
    estimate_spectral_bounds_lanczos,
    jackson_kernel,
)

__all__ = [
    "auto_chebfd_poly_degree",
    "chebfd_bandpass_coeffs",
    "apply_velocity_matvec",
    "is_trim_k_point",
    "ChebFDResult",
    "solve_chebfd",
    "stoichiometric_electron_count",
    "compute_state_orbital_character",
    "verify_interband_edges",
    "find_qd_band_edges_stoichiometric",
]

_SQRT3: float = math.sqrt(3.0)
_AXIS_NAME_TO_IDX: Dict[str, int] = {"x": 0, "y": 1, "z": 2}
_AXIS_IDX_TO_NAME: Tuple[str, str, str] = ("x", "y", "z")


# ---------------------------------------------------------------------------
# Bandpass Chebyshev filter design
# ---------------------------------------------------------------------------

def auto_chebfd_poly_degree(
    e_window: Tuple[float, float],
    a_scale: float,
    *,
    min_degree: int = 120,
    max_degree: int = 4000,
) -> int:
    """Automatic sharp-passband Chebyshev polynomial degree for ``e_window``.

    Uses ``N_p = max(120, min(4000, ceil(6 * pi * a_scale / max(e_hi - e_lo, 0.02))))``
    so the Jackson kernel transition width ``pi * a_scale / N_p`` is at most
    one-sixth of the target window width.
    """
    e_lo = float(e_window[0])
    e_hi = float(e_window[1])
    if not (math.isfinite(e_lo) and math.isfinite(e_hi) and e_lo < e_hi):
        raise ValueError(f"e_window must satisfy e_lo < e_hi, got {e_window!r}.")
    a = float(a_scale)
    if not (math.isfinite(a) and a > 0.0):
        raise ValueError(f"a_scale must be finite and > 0, got {a_scale}.")
    width = max(e_hi - e_lo, 0.02)
    deg = int(math.ceil(6.0 * math.pi * a / width))
    return max(int(min_degree), min(int(max_degree), deg))


def chebfd_bandpass_coeffs(
    e_window: Tuple[float, float],
    a_scale: float,
    b_shift: float,
    poly_degree: int,
    *,
    damping: str = "jackson",
) -> np.ndarray:
    """Damped Chebyshev bandpass coefficients for ``chi_{[e_lo, e_hi]}(E)``.

    Maps ``[e_lo, e_hi]`` into ``[e_lo_tilde, e_hi_tilde] in [-1, 1]`` via
    ``x = (E - b_shift) / a_scale``, sets ``theta_1 = arccos(e_hi_tilde)`` and
    ``theta_2 = arccos(e_lo_tilde)``, and returns length-``(poly_degree + 1)``
    coefficients:

    .. math::

        c_0 = \\frac{\\theta_2 - \\theta_1}{\\pi}, \\qquad
        c_k = w_k^{(N_p)} \\frac{2}{\\pi k}
        \\bigl(\\sin(k \\theta_2) - \\sin(k \\theta_1)\\bigr) \\quad (k \\ge 1)

    where ``w_k^{(N_p)}`` is either the exact Jackson damping kernel
    (``damping='jackson'``, strictly non-negative passband) or the Lanczos
    sigma factor ``sinc(k / (N_p + 1))`` (``damping='lanczos'``, ~1.8x sharper
    band-edge rolloff with lower far-field sidelobes for subspace filtering).
    If the peak passband amplitude is smaller than ``0.5`` (very narrow
    windows), rescales by the midpoint gain to prevent ``c64`` underflow while
    preserving the filtered subspace identically.
    """
    deg = int(poly_degree)
    if deg < 1:
        raise ValueError(f"poly_degree must be >= 1, got {poly_degree}.")
    e_lo = float(e_window[0])
    e_hi = float(e_window[1])
    a = float(a_scale)
    b = float(b_shift)
    if not (math.isfinite(e_lo) and math.isfinite(e_hi) and e_lo < e_hi):
        raise ValueError(f"e_window must be finite (e_lo, e_hi) with e_lo < e_hi, got {e_window!r}.")
    if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
        raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
    damp_key = str(damping).strip().lower()
    if damp_key not in ("jackson", "lanczos"):
        raise ValueError(f"Unknown damping {damping!r}; expected 'jackson' or 'lanczos'.")

    x_lo = float(np.clip((e_lo - b) / a, -1.0, 1.0))
    x_hi = float(np.clip((e_hi - b) / a, -1.0, 1.0))
    if x_hi <= x_lo:
        raise ValueError(
            f"Target window [{e_lo:.4f}, {e_hi:.4f}] eV does not overlap "
            f"rescaled spectral interval [{b - a:.4f}, {b + a:.4f}] eV."
        )

    theta1 = math.acos(x_hi)
    theta2 = math.acos(x_lo)
    theta_mid = 0.5 * (theta1 + theta2)
    dtheta = 0.5 * (theta2 - theta1)

    k = np.arange(deg + 1, dtype=np.float64)
    c = np.empty(deg + 1, dtype=np.float64)
    c[0] = (theta2 - theta1) / math.pi
    # Exact cancellation-free identity: sin(k*theta2) - sin(k*theta1) = 2*cos(k*theta_mid)*sin(k*dtheta)
    c[1:] = (4.0 / (math.pi * k[1:])) * np.cos(k[1:] * theta_mid) * np.sin(k[1:] * dtheta)
    if damp_key == "jackson":
        c *= jackson_kernel(deg + 1)
    else:
        w = np.ones(deg + 1, dtype=np.float64)
        arg = math.pi * k[1:] / float(deg + 1)
        w[1:] = np.sin(arg) / arg
        c *= w

    x_mid = 0.5 * (x_lo + x_hi)
    mid_val = float(np.polynomial.chebyshev.chebval(x_mid, c))
    if 0.0 < mid_val < 0.5:
        c /= mid_val
    elif mid_val <= 0.0:
        peak = float(np.max(np.abs(c)))
        if peak > 0.0:
            c /= peak
    return c


# ---------------------------------------------------------------------------
# Duck-typed Velocity Operator Dispatch + Exact Peierls Zincblende Fallback
# ---------------------------------------------------------------------------

def _normalize_axis(axis: Union[int, str]) -> int:
    if isinstance(axis, str):
        key = axis.strip().lower()
        if key in _AXIS_NAME_TO_IDX:
            return _AXIS_NAME_TO_IDX[key]
        raise ValueError(f"Unknown Cartesian axis {axis!r}; expected 'x', 'y', 'z', or 0/1/2.")
    idx = int(axis)
    if idx not in (0, 1, 2):
        raise ValueError(f"Axis index must be 0, 1, or 2, got {axis!r}.")
    return idx


def _invoke_stencil_velocity_method(
    fn: Any,
    x: Any,
    axis_idx: int,
    out: Any = None,
) -> Any:
    """Invoke a duck-typed ``velocity_matvec_{cpu,gpu}`` method across plausible signatures."""
    axis_name = _AXIS_IDX_TO_NAME[axis_idx]
    try:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
    except (TypeError, ValueError):
        params = []

    param_names = [p.name for p in params]
    # Build ordered attempts matching Worker-2 and common signatures:
    #   (x, out=out, axis=idx) | (x, axis=idx) | (x, axis, out) | ...
    attempts: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
    out_kw: Optional[str] = None
    for cand in ("out", "y_gpu", "y"):
        if cand in param_names:
            out_kw = cand
            break
    axis_kw: Optional[str] = "axis" if "axis" in param_names else ("direction" if "direction" in param_names else None)

    if out is not None and out_kw is not None and axis_kw is not None:
        attempts.append(((x,), {out_kw: out, axis_kw: axis_idx}))
        attempts.append(((x,), {out_kw: out, axis_kw: axis_name}))
    if axis_kw is not None:
        attempts.append(((x,), {axis_kw: axis_idx}))
        attempts.append(((x,), {axis_kw: axis_name}))
    if out is not None and out_kw is not None:
        attempts.append(((x, axis_idx), {out_kw: out}))
        attempts.append(((x, axis_name), {out_kw: out}))
    if out is not None:
        attempts.append(((x, axis_idx, out), {}))
        attempts.append(((x, axis_name, out), {}))
    attempts.append(((x, axis_idx), {}))
    attempts.append(((x, axis_name), {}))

    last_exc: Optional[Exception] = None
    for args, kwargs in attempts:
        try:
            res = fn(*args, **kwargs)
            if res is None:
                return out
            if out is not None and res is not out:
                if hasattr(out, "set") and not hasattr(res, "set"):
                    out.set(res.reshape(out.shape))
                elif isinstance(out, np.ndarray) and isinstance(res, np.ndarray):
                    np.copyto(out, res.reshape(out.shape))
                else:
                    out[...] = res.reshape(out.shape)
                return out
            return res
        except (TypeError, ValueError) as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Failed to invoke stencil velocity_matvec method.")


def _peierls_zincblende_velocity_cpu(
    stencil: Any,
    x: np.ndarray,
    axis_idx: int,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact Hermitian Peierls velocity operator ``M_alpha = dH/dk_alpha = i[H, r_alpha]`` (eV*A).

    Operates natively on any ``MatrixFreeZincblendeStencil``-compatible stencil
    even when the stencil does not yet expose ``velocity_matvec_cpu``.
    """
    from kane3d.gpu_tb.stencil_cuda import PRIMITIVE_BOND_DIRS, PRIMITIVE_BOND_OFFSETS

    arr = np.asarray(x)
    grid_full = (*stencil.grid_shape, 2, int(stencil.local_dim))
    orig_shape = arr.shape
    cdt = np.dtype(np.complex64) if arr.dtype in (np.dtype(np.complex64), np.dtype(np.float32)) else np.dtype(np.complex128)
    x_grid = arr.astype(cdt, copy=False).reshape(grid_full)

    ldim = int(stencil.local_dim)
    n_prim = int(stencil.n_prim)
    dist_A = _SQRT3 * 0.25 * float(stencil.a_ref_A)

    is_wall_flat = np.unpackbits(stencil.cation_bits, bitorder="little")[:n_prim].astype(bool, copy=False)
    n_barrier = int(getattr(stencil, "n_barrier_cations", int(np.count_nonzero(is_wall_flat))))
    has_core = n_barrier < n_prim
    has_wall = n_barrier > 0
    core_idx = ~is_wall_flat if (has_core and has_wall) else None

    x_an = x_grid[..., 0, :]
    x_cat = x_grid[..., 1, :]
    x_cat_flat = x_cat.reshape(n_prim, ldim)

    y_grid = np.zeros_like(x_grid)
    y_an = y_grid[..., 0, :]
    y_cat_flat = y_grid[..., 1, :].reshape(n_prim, ldim)

    phases = np.asarray(stencil.bond_phases, dtype=np.complex128)
    buf_flat = np.empty((n_prim, ldim), dtype=cdt)
    buf_grid = buf_flat.reshape(*stencil.grid_shape, ldim)

    for b in range(4):
        d_alpha = dist_A * float(PRIMITIVE_BOND_DIRS[b, axis_idx])
        if d_alpha == 0.0:
            continue
        dp1, dp2, dp0 = (int(v) for v in PRIMITIVE_BOND_OFFSETS[b])
        # Anion -> Cation carries +i * d_{b,alpha} * phi_b; Cation -> Anion carries -i * d_{b,alpha} * conj(phi_b)
        fac_an = cdt.type(1j * d_alpha * phases[b])
        fac_cat = cdt.type(-1j * d_alpha * np.conj(phases[b]))

        Tc_T = stencil._hop_core_spin_T[b].astype(cdt, copy=False)
        Tw_T = stencil._hop_wall_spin_T[b].astype(cdt, copy=False)
        Tc = stencil._hop_core_spin[b].astype(cdt, copy=False)
        Tw = stencil._hop_wall_spin[b].astype(cdt, copy=False)

        # (a) Anion row contribution
        if has_core and has_wall:
            assert core_idx is not None
            buf_flat[core_idx] = x_cat_flat[core_idx] @ Tc_T
            buf_flat[is_wall_flat] = x_cat_flat[is_wall_flat] @ Tw_T
        elif has_core:
            np.matmul(x_cat_flat, Tc_T, out=buf_flat)
        else:
            np.matmul(x_cat_flat, Tw_T, out=buf_flat)
        buf_flat *= fac_an

        if dp1 == 0 and dp2 == 0 and dp0 == 0:
            y_an += buf_grid
        else:
            y_an += np.roll(buf_grid, shift=(-dp1, -dp2, -dp0), axis=(0, 1, 2))

        # (b) Cation row contribution
        if dp1 == 0 and dp2 == 0 and dp0 == 0:
            x_an_nb_flat = x_an.reshape(n_prim, ldim)
        else:
            x_an_nb_flat = np.roll(x_an, shift=(dp1, dp2, dp0), axis=(0, 1, 2)).reshape(n_prim, ldim)

        if has_core and has_wall:
            assert core_idx is not None
            buf_flat[core_idx] = x_an_nb_flat[core_idx] @ Tc
            buf_flat[is_wall_flat] = x_an_nb_flat[is_wall_flat] @ Tw
        elif has_core:
            np.matmul(x_an_nb_flat, Tc, out=buf_flat)
        else:
            np.matmul(x_an_nb_flat, Tw, out=buf_flat)
        buf_flat *= fac_cat
        y_cat_flat += buf_flat

    y_out = y_grid.reshape(orig_shape)
    _zero_vacuum_vector_inplace(stencil, y_out, is_gpu=False, cp=None)
    if out is not None:
        np.copyto(out, y_out.astype(out.dtype, copy=False).reshape(out.shape))
        return out
    return y_out


def apply_velocity_matvec(
    stencil: Any,
    x: Any,
    axis: Union[int, str],
    *,
    out: Any = None,
    is_gpu: bool = False,
    cp: Optional[Any] = None,
) -> Any:
    """Apply Cartesian velocity operator ``M_alpha = dH/dk_alpha`` (eV*A) to state ``x``.

    Dispatch order:
    1. Duck-typed ``stencil.velocity_matvec_gpu`` (on GPU) or
       ``stencil.velocity_matvec_cpu`` (on CPU) if provided by the stencil.
    2. Optional ``stencil.velocity_operators`` sequence/mapping (for custom
       sparse/dense test stencils).
    3. Exact Peierls zincblende nearest-neighbor fallback for
       ``MatrixFreeZincblendeStencil`` (CPU native, or host-bridged on GPU
       when ``velocity_matvec_gpu`` is not yet present on an older stencil).
    """
    axis_idx = _normalize_axis(axis)
    axis_name = _AXIS_IDX_TO_NAME[axis_idx]

    if is_gpu:
        fn_gpu = getattr(stencil, "velocity_matvec_gpu", None)
        if callable(fn_gpu):
            res = _invoke_stencil_velocity_method(fn_gpu, x, axis_idx, out=out)
            _zero_vacuum_vector_inplace(stencil, res, is_gpu=True, cp=cp)
            return res

        # Graceful fallback on GPU when stencil lacks velocity_matvec_gpu:
        # evaluate exact CPU velocity operator and upload result
        assert cp is not None
        x_host = x.get() if hasattr(x, "get") else np.asarray(x)
        y_host = apply_velocity_matvec(stencil, x_host, axis_idx, out=None, is_gpu=False, cp=None)
        if out is not None:
            out.set(y_host.astype(out.dtype, copy=False).reshape(out.shape))
            _zero_vacuum_vector_inplace(stencil, out, is_gpu=True, cp=cp)
            return out
        y_gpu = cp.asarray(y_host, dtype=x.dtype)
        _zero_vacuum_vector_inplace(stencil, y_gpu, is_gpu=True, cp=cp)
        return y_gpu

    fn_cpu = getattr(stencil, "velocity_matvec_cpu", None)
    if callable(fn_cpu):
        res = _invoke_stencil_velocity_method(fn_cpu, x, axis_idx, out=out)
        _zero_vacuum_vector_inplace(stencil, res, is_gpu=False, cp=None)
        return res

    vel_ops = getattr(stencil, "velocity_operators", None)
    if vel_ops is not None:
        op = vel_ops[axis_name] if isinstance(vel_ops, dict) else vel_ops[axis_idx]
        x_arr = np.asarray(x)
        y_arr = np.asarray(op @ x_arr.reshape(-1), dtype=x_arr.dtype).reshape(x_arr.shape)
        _zero_vacuum_vector_inplace(stencil, y_arr, is_gpu=False, cp=None)
        if out is not None:
            np.copyto(out, y_arr.astype(out.dtype, copy=False).reshape(out.shape))
            return out
        return y_arr

    if all(
        hasattr(stencil, attr)
        for attr in ("hop_core", "hop_wall", "cation_bits", "bond_phases", "a_ref_A", "_hop_core_spin")
    ):
        return _peierls_zincblende_velocity_cpu(stencil, x, axis_idx, out=out)

    raise NotImplementedError(
        f"Stencil {type(stencil).__name__} does not provide velocity_matvec_cpu/gpu, "
        "velocity_operators, or zincblende Slater-Koster tables."
    )


# ---------------------------------------------------------------------------
# GPU / CPU linear algebra helpers for ChebFD (c128-accurate, slab-bounded)
# ---------------------------------------------------------------------------

def _gpu_axpy_complex_inplace(
    cp: Any,
    y: Any,
    alpha: complex,
    x: Any,
    *,
    slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES,
) -> None:
    """In-place ``y += alpha * x`` for complex scalar ``alpha`` in bounded GPU slabs."""
    if alpha == 0.0:
        return
    if alpha.imag == 0.0:
        _gpu_axpy_real_inplace(cp, y, float(alpha.real), x)
        return
    y1 = y.reshape(-1)
    x1 = x.reshape(-1)
    n = int(y1.size)
    real_dt = cp.float32 if y1.dtype == cp.complex64 else cp.float64
    ar = real_dt(alpha.real)
    ai = real_dt(alpha.imag)
    slab_elems = max(1, int(slab_bytes) // max(int(y1.dtype.itemsize), 8))
    for s in range(0, n, slab_elems):
        e = min(s + slab_elems, n)
        yr = y1[s:e].view(real_dt)
        xr = x1[s:e].view(real_dt)
        x_re = xr[0::2]
        x_im = xr[1::2]
        yr[0::2] += ar * x_re - ai * x_im
        yr[1::2] += ar * x_im + ai * x_re


def _gpu_fill_random_gaussian(
    cp: Any,
    out: Any,
    rng_seed: int,
    *,
    stencil: Any,
    active_mask: Optional[np.ndarray],
    slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES,
) -> None:
    """Fill a 1D GPU complex vector with unit-norm complex Gaussian entries on active sites."""
    out1 = out.reshape(-1)
    dim = int(out1.size)
    real_dt = cp.float32 if out1.dtype == cp.complex64 else cp.float64
    slab_elems = max(1, int(slab_bytes) // max(int(out1.dtype.itemsize), 16))
    try:
        cp_rng = cp.random.default_rng(int(rng_seed))
        use_gen = True
    except AttributeError:
        cp_rng = cp.random.RandomState(int(rng_seed) & 0xFFFFFFFF)
        use_gen = False

    for s in range(0, dim, slab_elems):
        e = min(s + slab_elems, dim)
        n_cur = e - s
        sr = out1[s:e].view(real_dt)
        if use_gen:
            sr[0::2] = cp_rng.standard_normal(n_cur, dtype=real_dt)
            sr[1::2] = cp_rng.standard_normal(n_cur, dtype=real_dt)
        else:
            sr[0::2] = cp_rng.standard_normal(n_cur).astype(real_dt)
            sr[1::2] = cp_rng.standard_normal(n_cur).astype(real_dt)

    _zero_vacuum_vector_inplace(stencil, out1, is_gpu=True, cp=cp, active_mask=active_mask)
    nrm2 = _gpu_norm2_f64(cp, out1)
    inv_nrm = real_dt(1.0 / math.sqrt(max(nrm2, 1e-30)))
    out1.view(real_dt)[:] *= inv_nrm


def _gpu_mgs2_inplace(
    cp: Any,
    Q: Any,
    *,
    start_row: int,
    rng: np.random.Generator,
    stencil: Any,
    active_mask: Optional[np.ndarray],
) -> None:
    """Two-pass Modified Gram-Schmidt on GPU rows ``Q[start_row:]`` using ``c128``/``f64`` dots."""
    m = int(Q.shape[0])
    real_dt = cp.float32 if Q.dtype == cp.complex64 else cp.float64
    for j in range(int(start_row), m):
        _zero_vacuum_vector_inplace(stencil, Q[j], is_gpu=True, cp=cp, active_mask=active_mask)
        for _ in range(2):
            for i in range(j):
                hij = _gpu_vdot_c128(cp, Q[i], Q[j])
                if hij != 0.0:
                    _gpu_axpy_complex_inplace(cp, Q[j], -hij, Q[i])
        nrm2 = _gpu_norm2_f64(cp, Q[j])
        if nrm2 <= 1e-24:
            fresh_seed = int(rng.integers(1, 2**31 - 1))
            _gpu_fill_random_gaussian(
                cp, Q[j], fresh_seed, stencil=stencil, active_mask=active_mask
            )
            for _ in range(2):
                for i in range(j):
                    hij = _gpu_vdot_c128(cp, Q[i], Q[j])
                    if hij != 0.0:
                        _gpu_axpy_complex_inplace(cp, Q[j], -hij, Q[i])
            nrm2 = _gpu_norm2_f64(cp, Q[j])
        inv_nrm = real_dt(1.0 / math.sqrt(max(nrm2, 1e-30)))
        Q[j].view(real_dt)[:] *= inv_nrm


def _host_mgs2_from_row_inplace(
    Q: np.ndarray,
    *,
    start_row: int,
    rng: np.random.Generator,
    stencil: Any,
    active_mask: Optional[np.ndarray],
) -> None:
    """Two-pass MGS2 on host rows ``Q[start_row:]`` using ``c128``/``f64`` dots."""
    m = int(Q.shape[0])
    real_dt = np.float32 if Q.dtype == np.complex64 else np.float64
    for j in range(int(start_row), m):
        _zero_vacuum_vector_inplace(stencil, Q[j], is_gpu=False, cp=None, active_mask=active_mask)
        for _ in range(2):
            for i in range(j):
                hij = _host_vdot_c128(Q[i], Q[j])
                if hij != 0.0:
                    _host_axpy_inplace(Q[j], -hij, Q[i])
        nrm2 = _host_norm2_f64(Q[j])
        if nrm2 <= 1e-24:
            _host_fill_random_gaussian(Q[j], rng)
            _zero_vacuum_vector_inplace(stencil, Q[j], is_gpu=False, cp=None, active_mask=active_mask)
            for _ in range(2):
                for i in range(j):
                    hij = _host_vdot_c128(Q[i], Q[j])
                    if hij != 0.0:
                        _host_axpy_inplace(Q[j], -hij, Q[i])
            nrm2 = _host_norm2_f64(Q[j])
        inv_nrm = real_dt(1.0 / math.sqrt(max(nrm2, 1e-30)))
        Q[j].view(real_dt)[:] *= inv_nrm


def _gpu_rotate_inplace(
    cp: Any,
    V: Any,
    U: np.ndarray,
    *,
    max_slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES,
) -> None:
    """Replace GPU array ``V`` (shape ``(m, D)``) in-place with ``U.T @ V`` in bounded slabs."""
    m, dim = int(V.shape[0]), int(V.shape[1])
    Ut_gpu = cp.asarray(np.ascontiguousarray(U.T), dtype=V.dtype)
    slab_cols = max(1, int(max_slab_bytes) // max(1, m * int(V.dtype.itemsize)))
    for s in range(0, dim, slab_cols):
        e = min(s + slab_cols, dim)
        V[:, s:e] = Ut_gpu @ V[:, s:e]


def _gpu_permute_rows_inplace(
    cp: Any,
    V: Any,
    perm: Sequence[int],
    *,
    max_slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES,
) -> None:
    """Permute rows of GPU array ``V`` (shape ``(m, D)``) in-place in bounded slabs."""
    m, dim = int(V.shape[0]), int(V.shape[1])
    perm_arr = np.asarray(perm, dtype=np.intp)
    if np.array_equal(perm_arr, np.arange(m, dtype=np.intp)):
        return
    perm_gpu = cp.asarray(perm_arr)
    slab_cols = max(1, int(max_slab_bytes) // max(1, m * int(V.dtype.itemsize)))
    for s in range(0, dim, slab_cols):
        e = min(s + slab_cols, dim)
        V[:, s:e] = V[perm_gpu, s:e]


def _gpu_apply_uploaded_rotation_inplace(
    V: Any,
    Ut_gpu: Any,
    *,
    max_slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES,
) -> None:
    """Replace GPU array ``V`` (shape ``(m, D)``) in-place with pre-uploaded ``Ut_gpu @ V`` (100% device)."""
    m, dim = int(V.shape[0]), int(V.shape[1])
    slab_cols = max(1, int(max_slab_bytes) // max(1, m * int(V.dtype.itemsize)))
    for s in range(0, dim, slab_cols):
        e = min(s + slab_cols, dim)
        V[:, s:e] = Ut_gpu @ V[:, s:e]


def _gpu_apply_uploaded_perm_inplace(
    V: Any,
    perm_gpu: Any,
    *,
    max_slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES,
) -> None:
    """Permute rows of GPU array ``V`` (shape ``(m, D)``) using pre-uploaded ``perm_gpu`` (100% device)."""
    m, dim = int(V.shape[0]), int(V.shape[1])
    slab_cols = max(1, int(max_slab_bytes) // max(1, m * int(V.dtype.itemsize)))
    for s in range(0, dim, slab_cols):
        e = min(s + slab_cols, dim)
        V[:, s:e] = V[perm_gpu, s:e]


def _prewarm_stencil_gpu_tables(stencil: Any, cp: Any, dtypes: Sequence[Any]) -> None:
    """Ensure stencil device buffers for all requested dtypes are uploaded before kernel timing."""
    if hasattr(stencil, "to_gpu") and not bool(getattr(stencil, "_on_gpu", False)):
        stencil.to_gpu()
    if hasattr(stencil, "_ensure_gpu_dtype"):
        for dt in dtypes:
            stencil._ensure_gpu_dtype(dt)
    if hasattr(stencil, "_ensure_gpu_csr"):
        for dt in dtypes:
            stencil._ensure_gpu_csr(dt)
    _gpu_sync(cp)


def _gpu_fill_random_gaussian_nosync(
    cp: Any,
    out: Any,
    rng_seed: int,
    *,
    stencil: Any,
    active_mask: Optional[np.ndarray],
    active_dof_real_gpu: Any = None,
    slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES,
) -> None:
    """Fill 1D GPU vector with unit-norm complex Gaussian on active sites (ZERO host sync)."""
    out1 = out.reshape(-1)
    dim = int(out1.size)
    real_dt = cp.float32 if out1.dtype == cp.complex64 else cp.float64
    slab_elems = max(1, int(slab_bytes) // max(int(out1.dtype.itemsize), 16))
    try:
        cp_rng = cp.random.default_rng(int(rng_seed))
        use_gen = True
    except AttributeError:
        cp_rng = cp.random.RandomState(int(rng_seed) & 0xFFFFFFFF)
        use_gen = False
    for s in range(0, dim, slab_elems):
        e = min(s + slab_elems, dim)
        n_cur = e - s
        sr = out1[s:e].view(real_dt)
        if use_gen:
            sr[0::2] = cp_rng.standard_normal(n_cur, dtype=real_dt)
            sr[1::2] = cp_rng.standard_normal(n_cur, dtype=real_dt)
        else:
            sr[0::2] = cp_rng.standard_normal(n_cur).astype(real_dt)
            sr[1::2] = cp_rng.standard_normal(n_cur).astype(real_dt)
    _zero_vacuum_vector_inplace(
        stencil, out1, is_gpu=True, cp=cp, active_mask=active_mask, active_dof_real_gpu=active_dof_real_gpu
    )
    nrm2_dev = _gpu_norm2_dev_f64(cp, out1, slab_bytes=slab_bytes)
    inv_dev = (1.0 / cp.sqrt(cp.maximum(nrm2_dev, 1e-60))).astype(real_dt)
    out1.view(real_dt)[:] *= inv_dev


def _gpu_equilibrate_rows_inplace(
    cp: Any,
    Q: Any,
    *,
    start_row: int,
    stencil: Any,
    active_mask: Optional[np.ndarray],
    active_dof_real_gpu: Any = None,
) -> None:
    """Column-equilibrate GPU basis rows ``Q[start_row:]`` to unit norm WITHOUT orthogonalization (100% device)."""
    m = int(Q.shape[0])
    real_dt = cp.float32 if Q.dtype == cp.complex64 else cp.float64
    for j in range(int(start_row), m):
        _zero_vacuum_vector_inplace(
            stencil, Q[j], is_gpu=True, cp=cp, active_mask=active_mask, active_dof_real_gpu=active_dof_real_gpu
        )
        nrm2_dev = _gpu_norm2_dev_f64(cp, Q[j])
        inv_dev = (1.0 / cp.sqrt(cp.maximum(nrm2_dev, 1e-60))).astype(real_dt)
        Q[j].view(real_dt)[:] *= inv_dev


def _host_equilibrate_rows_inplace(
    Q: np.ndarray,
    *,
    start_row: int,
    rng: np.random.Generator,
    stencil: Any,
    active_mask: Optional[np.ndarray],
) -> None:
    """Column-equilibrate host basis rows ``Q[start_row:]`` to unit norm WITHOUT orthogonalization."""
    m = int(Q.shape[0])
    real_dt = np.float32 if Q.dtype == np.complex64 else np.float64
    for j in range(int(start_row), m):
        _zero_vacuum_vector_inplace(stencil, Q[j], is_gpu=False, cp=None, active_mask=active_mask)
        nrm2 = _host_norm2_f64(Q[j])
        if nrm2 <= 1e-28:
            _host_fill_random_gaussian(Q[j], rng)
            _zero_vacuum_vector_inplace(stencil, Q[j], is_gpu=False, cp=None, active_mask=active_mask)
            nrm2 = _host_norm2_f64(Q[j])
        inv_nrm = real_dt(1.0 / math.sqrt(max(nrm2, 1e-30)))
        Q[j].view(real_dt)[:] *= inv_nrm


def _gpu_gram_and_proj_c128_dev(
    cp: Any,
    Q: Any,
    W: Any,
    *,
    compute_gram: bool,
    max_slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES,
) -> Tuple[Any, Optional[Any]]:
    """Compute ``H_dev = Q^* W^T`` (and optional ``S_dev = Q^* Q^T``) on GPU in ``complex128`` (ZERO .item())."""
    m, dim = int(Q.shape[0]), int(Q.shape[1])
    H_dev = cp.zeros((m, m), dtype=cp.complex128)
    S_dev = cp.zeros((m, m), dtype=cp.complex128) if compute_gram else None
    slab_cols = max(1, int(max_slab_bytes) // max(1, 2 * m * 16))
    for s in range(0, dim, slab_cols):
        e = min(s + slab_cols, dim)
        q128 = Q[:, s:e] if Q.dtype == cp.complex128 else Q[:, s:e].astype(cp.complex128)
        w128 = W[:, s:e] if W.dtype == cp.complex128 else W[:, s:e].astype(cp.complex128)
        qc = cp.conj(q128)
        H_dev += qc @ w128.T
        if S_dev is not None:
            S_dev += qc @ q128.T
    return H_dev, S_dev


def _gpu_rel_residual_dev_f64(
    cp: Any,
    hv: Any,
    v: Any,
    energy_dev_scalar: Any,
    *,
    slab_bytes: int = _DEFAULT_GPU_SLAB_BYTES,
) -> Any:
    """Compute ``||hv - E * v||_2 / ||v||_2`` as a 0D ``cp.float64`` device scalar (ZERO .item())."""
    hv1 = hv.reshape(-1)
    v1 = v.reshape(-1)
    real_dt = cp.float32 if v1.dtype == cp.complex64 else cp.float64
    hr = hv1.view(real_dt)
    vr = v1.view(real_dt)
    n2 = int(vr.size)
    slab_r = max(2, (int(slab_bytes) // 8 // 2) * 2)
    n_slabs = (n2 + slab_r - 1) // slab_r
    num_p = cp.empty(n_slabs, dtype=cp.float64)
    den_p = cp.empty(n_slabs, dtype=cp.float64)
    for idx, s in enumerate(range(0, n2, slab_r)):
        e = min(s + slab_r, n2)
        h64 = hr[s:e] if real_dt == cp.float64 else hr[s:e].astype(cp.float64)
        v64 = vr[s:e] if real_dt == cp.float64 else vr[s:e].astype(cp.float64)
        diff = h64 - energy_dev_scalar * v64
        num_p[idx] = cp.dot(diff, diff)
        den_p[idx] = cp.dot(v64, v64)
    return cp.sqrt(cp.maximum(num_p.sum(), 0.0) / cp.maximum(den_p.sum(), 1e-60))


def _solve_generalized_ofrr_c128(
    H_sub: np.ndarray,
    S_sub: np.ndarray,
    *,
    rcond_cutoff: float = 1e-11,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Orthogonalization-Free Generalized Rayleigh-Ritz ``H_sub Z = S_sub Z diag(evals)`` in ``complex128``.

    Uses ``scipy.linalg.eigh(H_sub, S_sub)`` directly whenever ``S_sub`` is numerically
    positive-definite above ``rcond_cutoff``, and canonical rank-revealing generalized
    Rayleigh-Ritz ``X = V_keep S_keep^{-1/2}`` whenever Chebyshev bandpass filtering
    produces an overcomplete / rank-deficient overlap Gram matrix.
    Returns ``(evals, Z, effective_rank)`` where ``Q_new = Z.T @ Q_old`` has
    ``S``-orthonormal rows ``0 .. effective_rank - 1``.
    """
    m = int(H_sub.shape[0])
    Hh = 0.5 * (H_sub + H_sub.conj().T)
    Sh = 0.5 * (S_sub + S_sub.conj().T)
    s_vals, V_s = sp_linalg.eigh(Sh)
    s_vals = np.asarray(s_vals, dtype=np.float64)
    s_max = max(float(np.max(s_vals)) if s_vals.size else 0.0, 1.0)
    thr = float(rcond_cutoff) * s_max

    if m > 0 and float(np.min(s_vals)) > thr:
        try:
            evals, Z = sp_linalg.eigh(Hh, Sh)
            return np.asarray(evals, dtype=np.float64), np.asarray(Z, dtype=np.complex128), m
        except sp_linalg.LinAlgError:
            pass

    keep = np.flatnonzero(s_vals > thr)
    if keep.size == 0:
        keep = np.array([int(np.argmax(s_vals))], dtype=np.intp)
    r = int(keep.size)
    X = V_s[:, keep] * (1.0 / np.sqrt(np.maximum(s_vals[keep], 1e-30)))[None, :]
    H_red = X.conj().T @ Hh @ X
    H_red = 0.5 * (H_red + H_red.conj().T)
    e_r, C_r = sp_linalg.eigh(H_red)
    Z_keep = X @ C_r
    Z_full = np.zeros((m, m), dtype=np.complex128)
    Z_full[:, :r] = Z_keep
    evals_full = np.full(m, 1e12, dtype=np.float64)
    evals_full[:r] = np.asarray(e_r, dtype=np.float64)
    return evals_full, Z_full, r


def _gpu_lanczos_bounds_segregated(
    cp: Any,
    stencil: Any,
    gpu_timer: _CudaEventAccumulator,
    *,
    n_steps: int,
    safety_pad_frac: float,
    cp_dtype: Any,
    active_mask: Optional[np.ndarray],
    active_dof_real_gpu: Any,
    seed: int,
) -> Tuple[Tuple[float, float], int]:
    """Device-resident Lanczos spectral bounds with strictly segregated kernel vs D2H transfer events."""
    dim = int(stencil.dimension)
    real_dt = cp.float32 if cp_dtype == cp.complex64 else cp.float64
    steps = max(4, min(int(n_steps), dim))
    q_prev = cp.zeros(dim, dtype=cp_dtype)
    q_cur = cp.empty(dim, dtype=cp_dtype)
    w = cp.empty(dim, dtype=cp_dtype)
    alpha_dev = cp.zeros(steps, dtype=cp.float64)
    beta_dev = cp.zeros(steps, dtype=cp.float64)
    try:
        with gpu_timer.kernel():
            _gpu_fill_random_gaussian_nosync(
                cp,
                q_cur,
                int(seed) ^ 0x51A7,
                stencil=stencil,
                active_mask=active_mask,
                active_dof_real_gpu=active_dof_real_gpu,
            )
            b_prev_dev = cp.zeros((), dtype=cp.float64)
            for k in range(steps):
                res = stencil.matvec_gpu(q_cur, w)
                if res is not None and res is not w:
                    w[...] = res.reshape(-1)
                _zero_vacuum_vector_inplace(
                    stencil, w, is_gpu=True, cp=cp, active_mask=active_mask, active_dof_real_gpu=active_dof_real_gpu
                )
                if k > 0:
                    w.view(real_dt)[:] -= b_prev_dev.astype(real_dt) * q_prev.view(real_dt)
                # Real inner product Re<q_cur | w>
                q64 = q_cur.view(real_dt).astype(cp.float64, copy=False)
                w64 = w.view(real_dt).astype(cp.float64, copy=False)
                ak_dev = cp.dot(q64, w64)
                w.view(real_dt)[:] -= ak_dev.astype(real_dt) * q_cur.view(real_dt)
                # One-pass local reorthogonalization on device
                w64_2 = w.view(real_dt).astype(cp.float64, copy=False)
                dk_dev = cp.dot(q64, w64_2)
                w.view(real_dt)[:] -= dk_dev.astype(real_dt) * q_cur.view(real_dt)
                ak_dev = ak_dev + dk_dev
                if k > 0:
                    qp64 = q_prev.view(real_dt).astype(cp.float64, copy=False)
                    dp_dev = cp.dot(qp64, w.view(real_dt).astype(cp.float64, copy=False))
                    w.view(real_dt)[:] -= dp_dev.astype(real_dt) * q_prev.view(real_dt)
                bk_dev = cp.sqrt(cp.maximum(_gpu_norm2_dev_f64(cp, w), 0.0))
                alpha_dev[k] = ak_dev
                beta_dev[k] = bk_dev
                if k < steps - 1:
                    inv_bk = (1.0 / cp.maximum(bk_dev, 1e-30)).astype(real_dt)
                    q_prev, q_cur, w = q_cur, w, q_prev
                    q_cur.view(real_dt)[:] *= inv_bk
                    b_prev_dev = bk_dev

        with gpu_timer.transfer():
            alphas = cp.asnumpy(alpha_dev)
            betas = cp.asnumpy(beta_dev)
    finally:
        del q_prev, q_cur, w, alpha_dev, beta_dev

    # Reconstruct tridiagonal Lanczos Ritz bounds on host
    eff_k = steps
    for idx in range(steps - 1):
        if betas[idx] <= 1e-12:
            eff_k = idx + 1
            break
    T = np.diag(alphas[:eff_k])
    if eff_k > 1:
        off = betas[: eff_k - 1]
        T = T + np.diag(off, 1) + np.diag(off, -1)
    ritz = sp_linalg.eigvalsh(T)
    b_last = float(betas[eff_k - 1]) if eff_k >= 1 else 0.0
    lo = float(ritz[0]) - abs(b_last)
    hi = float(ritz[-1]) + abs(b_last)
    span = max(hi - lo, 1e-6)
    pad = float(safety_pad_frac) * span
    return (lo - pad, hi + pad), steps


def _host_residual_norm_f64(hv: np.ndarray, v: np.ndarray, energy: float) -> float:
    """Compute ``||hv - energy * v||_2 / ||v||_2`` on host in slabbed ``float64``."""
    hv1 = hv.reshape(-1)
    v1 = v.reshape(-1)
    dim = v1.size
    v_nrm = math.sqrt(max(_host_norm2_f64(v1), 1e-30))
    res_sq = 0.0
    for s in range(0, dim, _DEFAULT_CPU_DOT_ELEMS):
        e = min(s + _DEFAULT_CPU_DOT_ELEMS, dim)
        diff = hv1[s:e].astype(np.complex128) - float(energy) * v1[s:e].astype(np.complex128)
        dr = diff.view(np.float64)
        res_sq += float(np.dot(dr, dr))
    return math.sqrt(max(0.0, res_sq)) / v_nrm


def is_trim_k_point(
    k_frac: Optional[Sequence[float]],
    *,
    tol: float = 1e-6,
) -> bool:
    """Return True iff ``k_frac`` is a Time-Reversal Invariant Momentum (TRIM).

    A Bloch wavevector ``k_frac`` satisfies ``k == -k (mod G)`` iff
    ``2 * k_i`` is an integer for every component ``i`` (e.g. ``Gamma``, ``X``,
    ``M``, ``R``). When ``k_frac is None`` (isolated finite QD), returns True.
    """
    if k_frac is None:
        return True
    arr = np.asarray(k_frac, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return True
    if not np.all(np.isfinite(arr)):
        return False
    two_k = 2.0 * arr
    return bool(np.all(np.abs(two_k - np.round(two_k)) <= float(tol)))


def _compute_kramers_max_splitting(energies: np.ndarray, *, spin: int = 2) -> float:
    """Compute exact max Kramers doublet splitting on sorted eigenenergies."""
    if int(spin) < 2 or energies.size < 2:
        return 0.0
    n = int(energies.size)
    if n % 2 == 0:
        diffs = np.abs(energies[1:n:2] - energies[0:n:2])
        return float(np.max(diffs))
    # Odd state count (e.g. window boundary cut a doublet): check both pairings
    d0 = float(np.max(np.abs(energies[1 : n - 1 : 2] - energies[0 : n - 2 : 2]))) if n >= 3 else 0.0
    d1 = float(np.max(np.abs(energies[2:n:2] - energies[1 : n - 1 : 2]))) if n >= 3 else 0.0
    return min(d0, d1)


def _trim_boundary_unpaired_states(
    evals: np.ndarray,
    in_idx_sorted: np.ndarray,
    *,
    e_lo: float,
    e_hi: float,
    pair_tol: float,
) -> Tuple[np.ndarray, int]:
    """Drop unpaired boundary-straddling edge states at TRIM points before certification.

    When a Chebyshev energy window ``[e_lo, e_hi]`` slices through a Kramers
    doublet (or a nearly degenerate multiplet) at ``e_lo`` and/or ``e_hi``, one
    partner lies inside the window and the other lies just outside. Keeping the
    lone edge state causes an odd state count or shifts every interior doublet
    pairing by one index (producing spurious multi-meV ``kramers_eV``).

    This helper trims ONLY genuinely unpaired edge states at the window
    boundaries (never dropping interior states of a non-Kramers spectrum).
    Returns ``(trimmed_in_idx_sorted, n_dropped)``.
    """
    cur = np.asarray(in_idx_sorted, dtype=np.intp).copy()
    if cur.size == 0:
        return cur, 0

    ptol = max(float(pair_tol), 1e-12)
    e_below = evals[evals < e_lo]
    e_above = evals[evals > e_hi]
    win_w = max(float(e_hi - e_lo), 1e-12)
    edge_band = max(ptol * 10.0, min(0.05 * win_w, 5e-3))

    def _has_outside_partner(e_val: float, outside_arr: np.ndarray) -> bool:
        if outside_arr.size == 0:
            return False
        return bool(float(np.min(np.abs(outside_arr - e_val))) <= ptol)

    dropped = 0
    while cur.size > 0:
        n = int(cur.size)
        ev = evals[cur]

        if n == 1:
            e0 = float(ev[0])
            near_edge = (e0 - e_lo <= edge_band) or (e_hi - e0 <= edge_band)
            if _has_outside_partner(e0, e_below) or _has_outside_partner(e0, e_above) or near_edge:
                cur = cur[1:]
                dropped += 1
            break

        # Check if current array already pairs cleanly into Kramers doublets
        if n % 2 == 0 and float(np.max(np.abs(ev[1::2] - ev[0::2]))) <= ptol:
            break

        # Evaluate boundary-straddling evidence at left (e_lo) and right (e_hi) edges
        d_left = abs(float(ev[1] - ev[0]))
        d_right = abs(float(ev[-1] - ev[-2]))
        left_out = _has_outside_partner(float(ev[0]), e_below)
        right_out = _has_outside_partner(float(ev[-1]), e_above)

        # Case 1: Left edge state is unpaired with ev[1] while ev[1..2] form a doublet
        left_unpaired = (d_left > ptol) and (
            left_out
            or (n >= 3 and abs(float(ev[2] - ev[1])) <= ptol)
        )
        # Case 2: Right edge state is unpaired with ev[-2] while ev[-3..-2] form a doublet
        right_unpaired = (d_right > ptol) and (
            right_out
            or (n >= 3 and abs(float(ev[-2] - ev[-3])) <= ptol)
        )

        if left_unpaired:
            cur = cur[1:]
            dropped += 1
            continue
        if right_unpaired:
            cur = cur[:-1]
            dropped += 1
            continue

        # Case 3: Odd count where a 4-fold/higher multiplet was sliced at e_lo or e_hi
        if n % 2 == 1:
            # Check whether dropping ev[0] or ev[-1] yields clean Kramers pairing on the remainder
            rem_left_ok = (n - 1 == 0) or (float(np.max(np.abs(ev[2::2] - ev[1::2]))) <= ptol)
            rem_right_ok = (n - 1 == 0) or (float(np.max(np.abs(ev[1 : n - 1 : 2] - ev[0 : n - 2 : 2]))) <= ptol)
            if rem_left_ok and not rem_right_ok:
                cur = cur[1:]
                dropped += 1
                continue
            if rem_right_ok and not rem_left_ok:
                cur = cur[:-1]
                dropped += 1
                continue
            if rem_left_ok and rem_right_ok:
                # Both yield clean pairs (e.g. odd cut of a quartet): prefer the side with an
                # outside partner, or else the state strictly closer to a window boundary.
                if left_out and not right_out:
                    cur = cur[1:]
                elif right_out and not left_out:
                    cur = cur[:-1]
                elif (float(ev[0]) - e_lo) <= (e_hi - float(ev[-1])):
                    cur = cur[1:]
                else:
                    cur = cur[:-1]
                dropped += 1
                continue

        # No clean boundary-straddling doublet cut identified; stop so real Kramers violations surface!
        break

    return cur, dropped


def _compute_atom_ipr_and_radius(
    psi_rows: np.ndarray,
    n_atoms: int,
    local_dim: int,
    a_ref_A: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-state IPR, participation number ``1/IPR``, and localization radius (A)."""
    n_states = int(psi_rows.shape[0])
    ipr = np.zeros(n_states, dtype=np.float64)
    n_eff = np.zeros(n_states, dtype=np.float64)
    r_loc = np.zeros(n_states, dtype=np.float64)
    v_atom_A3 = (float(a_ref_A) ** 3) / 8.0  # 8 atoms per zincblende conventional cell
    atom_slab = max(1, _DEFAULT_CPU_DOT_ELEMS // max(1, local_dim))

    for k in range(n_states):
        v = psi_rows[k].reshape(n_atoms, local_dim)
        p_sum = 0.0
        p2_sum = 0.0
        for s in range(0, n_atoms, atom_slab):
            e = min(s + atom_slab, n_atoms)
            blk = v[s:e].astype(np.complex128, copy=False)
            p_a = np.sum(blk.real * blk.real + blk.imag * blk.imag, axis=1)
            p_sum += float(np.sum(p_a))
            p2_sum += float(np.sum(p_a * p_a))
        if p_sum > 0.0 and p2_sum > 0.0:
            ipr_k = p2_sum / (p_sum * p_sum)
            ipr[k] = ipr_k
            n_eff_k = 1.0 / ipr_k
            n_eff[k] = n_eff_k
            r_loc[k] = ((3.0 / (4.0 * math.pi)) * n_eff_k * v_atom_A3) ** (1.0 / 3.0)
    return ipr, n_eff, r_loc


# ---------------------------------------------------------------------------
# Batched Chebyshev Filter Engine (strictly 3 chunk arrays T_old, T_cur, Acc)
# ---------------------------------------------------------------------------

class _BatchedStencilAdapter:
    """Graceful duck-typed dispatcher for batched stencil matvecs & Chebyshev steps."""

    def __init__(
        self,
        stencil: Any,
        *,
        is_gpu: bool,
        cp: Optional[Any],
        active_mask: Optional[np.ndarray],
        active_dof_f32_gpu: Any = None,
        active_dof_f64_gpu: Any = None,
    ) -> None:
        self.stencil = stencil
        self.is_gpu = is_gpu
        self.cp = cp
        self.active_mask = active_mask
        self.active_dof_f32_gpu = active_dof_f32_gpu
        self.active_dof_f64_gpu = active_dof_f64_gpu
        self._batch_mv_fn = getattr(stencil, "matvec_batch_gpu" if is_gpu else "matvec_batch_cpu", None)
        self._batch_ch_fn = getattr(
            stencil, "chebyshev_step_batch_gpu" if is_gpu else "chebyshev_step_batch_cpu", None
        )
        self._use_batch_mv = callable(self._batch_mv_fn)
        self._use_batch_ch = callable(self._batch_ch_fn)

    def _mask_gpu_for(self, arr: Any) -> Any:
        if not self.is_gpu or self.cp is None:
            return None
        return self.active_dof_f32_gpu if arr.dtype == self.cp.complex64 else self.active_dof_f64_gpu

    def matvec_batch(self, X: Any, Y: Any) -> int:
        """Apply ``Y = H X`` on row-major chunk ``(B, dim)``. Returns matvec count ``B``."""
        b_cur = int(X.shape[0])
        m_gpu = self._mask_gpu_for(Y)
        if self._use_batch_mv and b_cur > 1:
            try:
                if self.is_gpu:
                    res = self._batch_mv_fn(X, Y)
                    if res is not None and res is not Y:
                        Y[...] = res.reshape(Y.shape)
                else:
                    try:
                        res = self._batch_mv_fn(X)
                    except TypeError:
                        res = self._batch_mv_fn(X, Y)
                    if res is not None and res is not Y:
                        np.copyto(Y, np.asarray(res, dtype=Y.dtype).reshape(Y.shape))
                if self.active_mask is not None:
                    for j in range(b_cur):
                        _zero_vacuum_vector_inplace(
                            self.stencil,
                            Y[j],
                            is_gpu=self.is_gpu,
                            cp=self.cp,
                            active_mask=self.active_mask,
                            active_dof_real_gpu=m_gpu,
                        )
                return b_cur
            except (TypeError, ValueError, NotImplementedError):
                self._use_batch_mv = False

        if self.is_gpu:
            for j in range(b_cur):
                res = self.stencil.matvec_gpu(X[j], Y[j])
                if res is not None and res is not Y[j]:
                    Y[j][...] = res.reshape(-1)
                _zero_vacuum_vector_inplace(
                    self.stencil,
                    Y[j],
                    is_gpu=True,
                    cp=self.cp,
                    active_mask=self.active_mask,
                    active_dof_real_gpu=m_gpu,
                )
        else:
            for j in range(b_cur):
                hv = np.asarray(self.stencil.matvec_cpu(X[j]), dtype=Y.dtype).reshape(-1)
                np.copyto(Y[j], hv)
                _zero_vacuum_vector_inplace(
                    self.stencil, Y[j], is_gpu=False, cp=None, active_mask=self.active_mask
                )
        return b_cur

    def cheb_step_batch(self, T_cur: Any, T_old: Any, a_scale: float, b_shift: float) -> Tuple[Any, Any, int]:
        """In-place ``T_old <- 2 H_s T_cur - T_old`` on ``(B, dim)`` and swap ``(T_old, T_cur)``."""
        b_cur = int(T_cur.shape[0])
        m_gpu = self._mask_gpu_for(T_old)
        if self._use_batch_ch and b_cur > 1:
            try:
                res = self._batch_ch_fn(T_cur, T_old, float(a_scale), float(b_shift))
                t_next = T_old if res is None else res.reshape(T_old.shape)
                if self.active_mask is not None:
                    for j in range(b_cur):
                        _zero_vacuum_vector_inplace(
                            self.stencil,
                            t_next[j],
                            is_gpu=self.is_gpu,
                            cp=self.cp,
                            active_mask=self.active_mask,
                            active_dof_real_gpu=m_gpu,
                        )
                return T_cur, t_next, b_cur
            except (TypeError, ValueError, NotImplementedError):
                self._use_batch_ch = False

        step_fn = self.stencil.chebyshev_step_gpu if self.is_gpu else self.stencil.chebyshev_step_cpu
        for j in range(b_cur):
            res = step_fn(T_cur[j], T_old[j], float(a_scale), float(b_shift))
            if res is not None and res is not T_old[j]:
                T_old[j][...] = res.reshape(-1)
            _zero_vacuum_vector_inplace(
                self.stencil,
                T_old[j],
                is_gpu=self.is_gpu,
                cp=self.cp,
                active_mask=self.active_mask,
                active_dof_real_gpu=m_gpu,
            )
        return T_cur, T_old, b_cur


def _filter_chunk_in_memory(
    adapter: _BatchedStencilAdapter,
    T_old: Any,
    T_cur: Any,
    Acc: Any,
    coeffs: np.ndarray,
    a_scale: float,
    b_shift: float,
) -> Tuple[Any, int]:
    """Evaluate ``Acc = sum_{k=0}^{N_p} c_k T_k(H_s) T_old`` using strictly 3 chunk buffers.

    Returns ``(Acc, matvec_count)``.
    """
    b_cur = int(T_old.shape[0])
    deg = int(coeffs.size) - 1
    matvecs = 0

    if adapter.is_gpu:
        cp = adapter.cp
        assert cp is not None
        cp_real_dt = cp.float32 if T_old.dtype == cp.complex64 else cp.float64

        # k = 0
        c0 = cp_real_dt(float(coeffs[0]))
        for j in range(b_cur):
            cp.multiply(T_old[j].view(cp_real_dt), c0, out=Acc[j].view(cp_real_dt))

        if deg >= 1:
            # k = 1
            m_gpu = (
                adapter.active_dof_f32_gpu
                if T_old.dtype == cp.complex64
                else adapter.active_dof_f64_gpu
            )
            matvecs += adapter.matvec_batch(T_old, T_cur)
            for j in range(b_cur):
                _gpu_scale_shift_inplace(cp, T_cur[j], T_old[j], a_scale, b_shift)
                _zero_vacuum_vector_inplace(
                    adapter.stencil,
                    T_cur[j],
                    is_gpu=True,
                    cp=cp,
                    active_mask=adapter.active_mask,
                    active_dof_real_gpu=m_gpu,
                )
            c1 = float(coeffs[1])
            if c1 != 0.0:
                for j in range(b_cur):
                    _gpu_axpy_real_inplace(cp, Acc[j], c1, T_cur[j])

            # k = 2 .. deg
            for k in range(2, deg + 1):
                T_old, T_cur, mv = adapter.cheb_step_batch(T_cur, T_old, a_scale, b_shift)
                matvecs += mv
                ck = float(coeffs[k])
                if ck != 0.0:
                    for j in range(b_cur):
                        _gpu_axpy_real_inplace(cp, Acc[j], ck, T_cur[j])
    else:
        real_dt = np.float32 if T_old.dtype == np.complex64 else np.float64
        neg_b = real_dt(-b_shift)
        inv_a = real_dt(1.0 / a_scale)
        step_r = 2 * _DEFAULT_CPU_AXPY_ELEMS

        # k = 0
        c0 = real_dt(float(coeffs[0]))
        for j in range(b_cur):
            np.multiply(T_old[j].view(real_dt), c0, out=Acc[j].view(real_dt))

        if deg >= 1:
            matvecs += adapter.matvec_batch(T_old, T_cur)
            for j in range(b_cur):
                tc_r = T_cur[j].view(real_dt)
                to_r = T_old[j].view(real_dt)
                for s in range(0, tc_r.size, step_r):
                    e = min(s + step_r, tc_r.size)
                    tc_r[s:e] += neg_b * to_r[s:e]
                    tc_r[s:e] *= inv_a
                _zero_vacuum_vector_inplace(
                    adapter.stencil, T_cur[j], is_gpu=False, cp=None, active_mask=adapter.active_mask
                )
            c1 = float(coeffs[1])
            if c1 != 0.0:
                for j in range(b_cur):
                    _host_axpy_inplace(Acc[j], c1, T_cur[j])

            for k in range(2, deg + 1):
                T_old, T_cur, mv = adapter.cheb_step_batch(T_cur, T_old, a_scale, b_shift)
                matvecs += mv
                ck = float(coeffs[k])
                if ck != 0.0:
                    for j in range(b_cur):
                        _host_axpy_inplace(Acc[j], ck, T_cur[j])

    return Acc, matvecs


# ---------------------------------------------------------------------------
# Public ChebFDResult & solve_chebfd
# ---------------------------------------------------------------------------

@dataclass
class ChebFDResult:
    """Result container for Pieper-style Batched GPU/CPU Chebyshev Filter Diagonalization."""

    energies: np.ndarray
    eigenvectors: np.ndarray
    residuals: np.ndarray
    all_ritz_energies: np.ndarray
    all_ritz_residuals: np.ndarray
    converged: bool
    window_complete: bool
    outer_iters: int
    matvec_count: int
    elapsed_s: float
    ms_per_matvec: float
    effective_bandwidth_gbs: float
    peak_vram_gb: float
    peak_host_ram_gb: float
    streamed_from_host: bool
    backend: str
    filter_dtype: str
    ritz_dtype: str
    polished_in_c128: bool
    n_atoms: int
    dimension: int
    spectral_bounds: Tuple[float, float]
    e_window: Tuple[float, float]
    poly_degree: int
    subspace_dim: int
    batch_size: int
    kramers_max_splitting_eV: float
    dipole_matrix_elements: Optional[Dict[str, np.ndarray]] = None
    ipr_per_state: Optional[np.ndarray] = None
    participation_number_per_state: Optional[np.ndarray] = None
    localization_radius_A: Optional[np.ndarray] = None
    residual_history: List[float] = field(default_factory=list)
    window_certified: bool = False
    is_trim_k_point: bool = False
    dropped_boundary_states: int = 0
    kramers_tol_eV: float = 1e-5
    gpu_kernel_ms: float = 0.0
    host_device_transfer_ms: float = 0.0
    peak_vram_mb: float = 0.0
    peak_ram_mb: float = 0.0
    active_physical_orbitals: int = 0
    cpu_fallback: bool = False
    cpu_baseline: bool = False
    rayleigh_ritz_mode: str = "mgs2"

    @property
    def max_residual_eV(self) -> float:
        return float(np.max(self.residuals)) if self.residuals.size else 0.0

    @property
    def n_states(self) -> int:
        return int(self.energies.size)

    @property
    def kramers_splitting_eV(self) -> float:
        return float(self.kramers_max_splitting_eV)


def solve_chebfd(
    stencil: MatrixFreeStencilProtocol,
    e_window: Tuple[float, float],
    *,
    subspace_dim: int = 20,
    poly_degree: Optional[int] = None,
    damping: str = "jackson",
    max_outer_iters: int = 8,
    tol: float = 1e-6,
    kramers_tol: float = 1e-5,
    enforce_trim_kramers: bool = True,
    adaptive_degree: bool = True,
    max_poly_degree: int = 4000,
    polish_c128: bool = True,
    allow_c128_filter_upgrade: bool = True,
    early_stop_on_saturation: bool = False,
    init_basis: Optional[np.ndarray] = None,
    bounds: Optional[Tuple[float, float]] = None,
    k_frac: Optional[Sequence[float]] = None,
    backend: str = "auto",
    filter_dtype: str = "c64",
    ritz_dtype: str = "c128",
    rayleigh_ritz_mode: str = "mgs2",
    batch_size: Optional[int] = None,
    compute_dipoles: bool = False,
    compute_ipr: bool = False,
    vram_budget_gib: Optional[float] = None,
    seed: int = 1729,
) -> ChebFDResult:
    """Compute all interior eigenstates inside ``e_window = (e_lo, e_hi)`` via Batched ChebFD.

    Parameters
    ----------
    stencil : MatrixFreeStencilProtocol
        Matrix-free Hamiltonian operator (CPU or GPU).
    e_window : (float, float)
        Target energy window ``(e_lo, e_hi)`` in eV with ``e_lo < e_hi``.
    subspace_dim : int, default 20
        Trial subspace dimension ``m`` (should exceed expected state count in
        ``e_window`` so ``n_in < subspace_dim`` certifies completeness).
    poly_degree : int, optional
        Chebyshev bandpass filter degree ``N_p``. When None, automatically sets
        ``max(120, min(max_poly_degree, ceil(6 * pi * a_scale / max(e_hi - e_lo, 0.02))))``.
    max_outer_iters : int, default 8
        Maximum outer filter + Rayleigh-Ritz iterations.
    tol : float, default 1e-6
        Convergence residual tolerance ``||H psi_i - E_i psi_i||_2 <= tol`` (eV).
    kramers_tol : float, default 1e-5
        Strict Kramers doublet splitting tolerance (eV) enforced at TRIM
        k-points (``2 * k_frac`` integer) when ``spin >= 2`` and
        ``enforce_trim_kramers=True``.
    enforce_trim_kramers : bool, default True
        When True at a TRIM k-point with ``spin >= 2``, drops any unpaired
        boundary-straddling edge states outside the inner window before
        certification and requires even interior state count and
        ``kramers_max_splitting_eV <= kramers_tol`` for ``converged`` and
        ``window_certified``.
    adaptive_degree : bool, default True
        If True, automatically boosts ``poly_degree`` (up to ``max_poly_degree``)
        when outer residual convergence stalls on a narrow/crowded window.
    max_poly_degree : int, default 4000
        Upper cap on Chebyshev polynomial degree during automatic sizing and
        adaptive degree boosts.
    polish_c128 : bool, default True
        If True, performs an explicit ``complex128`` Rayleigh-Ritz polish pass
        with fresh ``H psi`` residual recomputation if needed to meet ``tol``
        or ``kramers_tol``.
    bounds : (float, float), optional
        Explicit outer spectral bounds. When None, estimated automatically via
        48-step Lanczos with safety padding (and protected against overflow).
    backend : {'auto', 'cpu', 'gpu'}, default 'auto'
        Execution backend.
    filter_dtype : {'c64', 'c128'}, default 'c64'
        Precision used during Chebyshev filtering. When ``filter_dtype='c64'``
        and ``ritz_dtype='c128'``, automatically triggers a ``c128`` polish pass
        if residuals approach the ``float32`` noise floor before reaching ``tol``.
    ritz_dtype : {'c64', 'c128'}, default 'c128'
        Precision for basis storage, Rayleigh-Ritz ``W = H Q``, and residuals.
    batch_size : int, optional
        Number of columns filtered simultaneously per chunk. Auto-sized from
        ``vram_budget_gib`` (or free GPU VRAM) when None.
    compute_dipoles : bool, default False
        If True, compute ``|<psi_i | v_alpha | psi_j>|^2`` for ``alpha in {x,y,z}``.
    compute_ipr : bool, default False
        If True, compute per-atom IPR, participation number ``N_eff = 1/IPR``,
        and spherical localization radius in Angstrom for every in-window state.
    vram_budget_gib : float, optional
        Optional explicit GPU VRAM ceiling in GiB governing resident vs
        pinned-host column streaming and filter chunk size.
    seed : int, default 1729
        Deterministic random seed for initial trial subspace.
    """
    e_lo = float(e_window[0])
    e_hi = float(e_window[1])
    if not (math.isfinite(e_lo) and math.isfinite(e_hi) and e_lo < e_hi):
        raise ValueError(f"e_window must be finite (e_lo, e_hi) with e_lo < e_hi, got {e_window!r}.")

    dim = int(stencil.dimension)
    n_atoms = int(stencil.n_atoms)
    local_dim = int(stencil.local_dim)
    spin_deg = int(getattr(stencil, "spin", 2))
    a_ref_A = float(getattr(stencil, "a_ref_A", 6.4615))

    m_sub = int(subspace_dim)
    if m_sub < 1:
        raise ValueError(f"subspace_dim must be >= 1, got {subspace_dim}.")
    m_sub = min(m_sub, dim)
    max_it = int(max_outer_iters)
    if max_it < 1:
        raise ValueError(f"max_outer_iters must be >= 1, got {max_outer_iters}.")
    tol_f = float(tol)
    if not (math.isfinite(tol_f) and tol_f >= 0.0):
        raise ValueError(f"tol must be finite and >= 0, got {tol}.")
    kramers_tol_f = float(kramers_tol)
    if not (math.isfinite(kramers_tol_f) and kramers_tol_f >= 0.0):
        raise ValueError(f"kramers_tol must be finite and >= 0, got {kramers_tol}.")
    max_deg_cap = max(120, int(max_poly_degree))
    if vram_budget_gib is not None and (not math.isfinite(float(vram_budget_gib)) or float(vram_budget_gib) <= 0.0):
        raise ValueError(f"vram_budget_gib must be finite and > 0, got {vram_budget_gib}.")

    rr_mode = str(rayleigh_ritz_mode).strip().lower()
    if rr_mode not in ("mgs2", "ofrr"):
        raise ValueError(f"rayleigh_ritz_mode must be 'mgs2' or 'ofrr', got {rayleigh_ritz_mode!r}.")
    use_ofrr = rr_mode == "ofrr"

    req_backend = str(backend).strip().lower()
    filt_np_dtype, filt_label = _resolve_complex_dtype(filter_dtype)
    ritz_np_dtype, ritz_label = _resolve_complex_dtype(ritz_dtype)
    resolved_backend, cp = _resolve_backend(backend, stencil)
    is_gpu = resolved_backend == "gpu"
    cpu_baseline = req_backend == "cpu"
    cpu_fallback = (not is_gpu) and (not cpu_baseline)
    active_mask = _get_stencil_active_atom_mask(stencil)
    active_phys_atoms = (
        int(np.count_nonzero(active_mask))
        if active_mask is not None
        else int(getattr(stencil, "n_active_atoms", n_atoms))
    )
    active_phys_orbitals = int(active_phys_atoms * local_dim)
    gpu_timer = _CudaEventAccumulator(cp, enabled=is_gpu)

    if is_gpu:
        assert cp is not None
        _gpu_sync(cp)
    t0 = time.perf_counter()

    matvec_count = 0
    peak_vram_gb = 0.0

    active_dof_f32_gpu: Any = None
    active_dof_f64_gpu: Any = None
    if is_gpu:
        assert cp is not None
        prewarm_dts: List[Any] = [cp.complex64 if filt_np_dtype == np.complex64 else cp.complex128]
        need_c128_tables = (
            ritz_np_dtype == np.complex128
            or bool(polish_c128)
            or (bool(allow_c128_filter_upgrade) and filt_label == "c64" and ritz_label == "c128")
        )
        if need_c128_tables and cp.complex128 not in prewarm_dts:
            prewarm_dts.append(cp.complex128)
        with gpu_timer.transfer():
            set_k_fn = getattr(stencil, "set_k_frac", None)
            if k_frac is not None and callable(set_k_fn):
                set_k_fn(k_frac)
            _prewarm_stencil_gpu_tables(stencil, cp, tuple(prewarm_dts))
            if active_mask is not None:
                active_dof_f32_gpu = _build_active_dof_mask_gpu(cp, active_mask, local_dim, cp.float32)
                active_dof_f64_gpu = _build_active_dof_mask_gpu(cp, active_mask, local_dim, cp.float64)
            _gpu_sync(cp)
    else:
        set_k_fn = getattr(stencil, "set_k_frac", None)
        if k_frac is not None and callable(set_k_fn):
            set_k_fn(k_frac)

    k_frac_val = k_frac if k_frac is not None else getattr(stencil, "k_frac", None)
    trim_k = is_trim_k_point(k_frac_val)
    check_trim_kramers = bool(enforce_trim_kramers and trim_k and spin_deg >= 2)

    # 1. Tight Lanczos spectral bounds (unless explicit bounds were supplied)
    if bounds is not None:
        a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil, bounds)
    elif is_gpu:
        assert cp is not None
        cp_f_init = cp.complex64 if filt_np_dtype == np.complex64 else cp.complex128
        m_lanc = active_dof_f32_gpu if filt_np_dtype == np.complex64 else active_dof_f64_gpu
        raw_lb, lanczos_mvs = _gpu_lanczos_bounds_segregated(
            cp,
            stencil,
            gpu_timer,
            n_steps=48,
            safety_pad_frac=0.04,
            cp_dtype=cp_f_init,
            active_mask=active_mask,
            active_dof_real_gpu=m_lanc,
            seed=int(seed),
        )
        matvec_count += lanczos_mvs
        a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil, raw_lb, bounds_eps=0.005)
    else:
        raw_lb, lanczos_mvs = _estimate_spectral_bounds_lanczos_with_telemetry(
            stencil,
            n_steps=48,
            safety_pad_frac=0.04,
            backend=resolved_backend,
            dtype=filt_label,
            seed=int(seed),
        )
        matvec_count += lanczos_mvs
        a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil, raw_lb, bounds_eps=0.005)

    deg = (
        auto_chebfd_poly_degree((e_lo, e_hi), a_scale, max_degree=max_deg_cap)
        if poly_degree is None
        else int(poly_degree)
    )
    if deg < 1:
        raise ValueError(f"poly_degree must be >= 1, got {poly_degree}.")
    coeffs = chebfd_bandpass_coeffs((e_lo, e_hi), a_scale, b_shift, deg, damping=damping)

    vec_filt_bytes = dim * filt_np_dtype.itemsize
    vec_ritz_bytes = dim * ritz_np_dtype.itemsize
    bytes_per_mv = _stencil_bytes_per_matvec(stencil, filt_label, filt_np_dtype)

    # 2. Decide GPU-resident vs Host-streamed subspace Q and filter chunk size B
    streamed_from_host = False
    cache_W = True
    use_host_acc_2vec = False
    if is_gpu:
        assert cp is not None
        free_vram = _gpu_free_vram_bytes(cp)
        budget_b = (
            int(float(vram_budget_gib) * (1024 ** 3))
            if vram_budget_gib is not None
            else int(0.80 * float(free_vram))
        )
        q_bytes = m_sub * vec_ritz_bytes
        if (q_bytes + 3 * vec_filt_bytes) <= budget_b:
            streamed_from_host = False
            cache_W = (2 * q_bytes + 3 * vec_filt_bytes) <= budget_b
            rem_b = max(0, budget_b - (2 * q_bytes if cache_W else q_bytes))
            auto_b = max(1, min(m_sub, 16, rem_b // max(1, 3 * vec_filt_bytes)))
        else:
            streamed_from_host = True
            cache_W = False
            if (3 * vec_filt_bytes) > budget_b:
                use_host_acc_2vec = True
                auto_b = 1
            else:
                auto_b = max(1, min(m_sub, 16, budget_b // max(1, 3 * vec_filt_bytes)))
    else:
        budget_b = 0
        auto_b = max(1, min(m_sub, 16))

    b_size = auto_b if batch_size is None else max(1, min(int(batch_size), m_sub))
    if use_host_acc_2vec:
        b_size = 1

    # 3. Allocate initial random (or warm-started) orthonormal trial basis Q (shape (m_sub, dim))
    rng = np.random.default_rng(int(seed))
    Q_host: Optional[np.ndarray] = None
    W_host: Optional[np.ndarray] = None
    Q_gpu: Any = None
    W_gpu: Any = None
    slab_host: Optional[np.ndarray] = None
    _pinned_mem: Any = None

    seed_cols: Optional[np.ndarray] = None
    n_seed = 0
    if init_basis is not None:
        ib = np.asarray(init_basis)
        if ib.ndim == 1:
            ib = ib[:, None]
        if ib.ndim == 2 and ib.shape[0] == dim and ib.shape[1] > 0:
            n_seed = min(m_sub, int(ib.shape[1]))
            seed_cols = ib[:, :n_seed]

    if is_gpu and not streamed_from_host:
        assert cp is not None
        cp_ritz_dt = cp.complex64 if ritz_np_dtype == np.complex64 else cp.complex128
        m_ritz_gpu = active_dof_f32_gpu if ritz_np_dtype == np.complex64 else active_dof_f64_gpu
        Q_gpu = cp.empty((m_sub, dim), dtype=cp_ritz_dt)
        if n_seed > 0:
            with gpu_timer.transfer():
                for j in range(n_seed):
                    assert seed_cols is not None
                    Q_gpu[j] = cp.asarray(seed_cols[:, j], dtype=cp_ritz_dt)
        init_seeds = [int(rng.integers(1, 2**31 - 1)) for _ in range(n_seed, m_sub)]
        if use_ofrr:
            with gpu_timer.kernel():
                for offset_j, j in enumerate(range(n_seed, m_sub)):
                    _gpu_fill_random_gaussian_nosync(
                        cp,
                        Q_gpu[j],
                        init_seeds[offset_j],
                        stencil=stencil,
                        active_mask=active_mask,
                        active_dof_real_gpu=m_ritz_gpu,
                    )
                if n_seed > 0:
                    _gpu_equilibrate_rows_inplace(
                        cp,
                        Q_gpu,
                        start_row=0,
                        stencil=stencil,
                        active_mask=active_mask,
                        active_dof_real_gpu=m_ritz_gpu,
                    )
        else:
            with gpu_timer.kernel():
                for offset_j, j in enumerate(range(n_seed, m_sub)):
                    _gpu_fill_random_gaussian_nosync(
                        cp,
                        Q_gpu[j],
                        init_seeds[offset_j],
                        stencil=stencil,
                        active_mask=active_mask,
                        active_dof_real_gpu=m_ritz_gpu,
                    )
            # Legacy MGS2 path (uses scalar host dots)
            _gpu_mgs2_inplace(cp, Q_gpu, start_row=0, rng=rng, stencil=stencil, active_mask=active_mask)
        if cache_W:
            W_gpu = cp.empty((m_sub, dim), dtype=cp_ritz_dt)
        peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))
    else:
        Q_host = np.empty((m_sub, dim), dtype=ritz_np_dtype)
        for j in range(n_seed):
            assert seed_cols is not None
            np.copyto(Q_host[j], np.asarray(seed_cols[:, j], dtype=ritz_np_dtype).reshape(-1))
        for j in range(n_seed, m_sub):
            _host_fill_random_gaussian(Q_host[j], rng)
        if use_ofrr:
            _host_equilibrate_rows_inplace(
                Q_host, start_row=0, rng=rng, stencil=stencil, active_mask=active_mask
            )
        else:
            _host_mgs2_from_row_inplace(
                Q_host, start_row=0, rng=rng, stencil=stencil, active_mask=active_mask
            )
        if not is_gpu:
            W_host = np.empty((m_sub, dim), dtype=ritz_np_dtype)
        else:
            assert cp is not None
            slab_elems = max(1, min(dim, _DEFAULT_HOST_SLAB_BYTES // ritz_np_dtype.itemsize))
            slab_host, _pinned_mem = _alloc_pinned_slab(cp, slab_elems, ritz_np_dtype)

    adapter = _BatchedStencilAdapter(
        stencil,
        is_gpu=is_gpu,
        cp=cp,
        active_mask=active_mask,
        active_dof_f32_gpu=active_dof_f32_gpu,
        active_dof_f64_gpu=active_dof_f64_gpu,
    )

    cur_filt_label = filt_label
    cur_filt_np_dtype = filt_np_dtype
    polished_in_c128 = False
    n_locked = 0
    n_deg_boosts = 0
    c128_iters_done = 0
    evals = np.zeros(m_sub, dtype=np.float64)
    all_res = np.full(m_sub, np.inf, dtype=np.float64)
    in_idx = np.empty(0, dtype=np.intp)
    residual_history: List[float] = []
    outer_iters = 0
    converged = False
    prev_max_in_res = math.inf

    # 4. Outer Batched ChebFD Loop
    for outer_it in range(1, max_it + 1):
        outer_iters = outer_it
        n_active = m_sub - n_locked

        # ---- 4a. Batched Chebyshev bandpass filter on unlocked rows [n_locked : m_sub] ----
        if n_active > 0:
            if is_gpu:
                assert cp is not None
                cp_fdt = cp.complex64 if cur_filt_np_dtype == np.complex64 else cp.complex128
                cp_rdt = cp.complex64 if ritz_np_dtype == np.complex64 else cp.complex128
                # Respect VRAM budget when upgrading filter dtype to c128 during polish
                cur_vec_fb = dim * cur_filt_np_dtype.itemsize
                if streamed_from_host:
                    cur_b = 1 if (3 * cur_vec_fb > budget_b) else max(1, min(b_size, budget_b // max(1, 3 * cur_vec_fb)))
                    cur_host_acc = (3 * cur_vec_fb > budget_b)
                else:
                    rem_b = max(0, budget_b - (2 if cache_W else 1) * m_sub * vec_ritz_bytes)
                    cur_b = max(1, min(b_size, n_active, max(1, rem_b // max(1, 3 * cur_vec_fb))))
                    cur_host_acc = False

                if cur_host_acc:
                    assert Q_host is not None
                    f_slab_elems = max(1, min(dim, _DEFAULT_HOST_SLAB_BYTES // cur_filt_np_dtype.itemsize))
                    f_slab, _f_pmem = _alloc_pinned_slab(cp, f_slab_elems, cur_filt_np_dtype)
                    v_old = cp.empty(dim, dtype=cp_fdt)
                    v_cur = cp.empty(dim, dtype=cp_fdt)
                    tmp_col = np.empty(dim, dtype=cur_filt_np_dtype)
                    real_f_np = np.float32 if cur_filt_np_dtype == np.complex64 else np.float64
                    m_filt_gpu = active_dof_f32_gpu if cur_filt_np_dtype == np.complex64 else active_dof_f64_gpu
                    for j in range(n_locked, m_sub):
                        np.copyto(tmp_col, Q_host[j].astype(cur_filt_np_dtype, copy=False))
                        with gpu_timer.transfer():
                            _gpu_upload_vector(v_old, tmp_col, f_slab)
                        tmp_col.view(real_f_np)[:] *= real_f_np(float(coeffs[0]))
                        with gpu_timer.kernel():
                            res = stencil.matvec_gpu(v_old, v_cur)
                            if res is not None:
                                v_cur = res.reshape(-1)
                            _gpu_scale_shift_inplace(cp, v_cur, v_old, a_scale, b_shift)
                            _zero_vacuum_vector_inplace(
                                stencil,
                                v_cur,
                                is_gpu=True,
                                cp=cp,
                                active_mask=active_mask,
                                active_dof_real_gpu=m_filt_gpu,
                            )
                        matvec_count += 1
                        with gpu_timer.transfer():
                            _gpu_stream_axpy_to_host(tmp_col, float(coeffs[1]), v_cur, f_slab)
                        for k in range(2, deg + 1):
                            with gpu_timer.kernel():
                                v_old, v_cur = _call_chebyshev_step(
                                    stencil.chebyshev_step_gpu, v_cur, v_old, a_scale, b_shift
                                )
                                _zero_vacuum_vector_inplace(
                                    stencil,
                                    v_cur,
                                    is_gpu=True,
                                    cp=cp,
                                    active_mask=active_mask,
                                    active_dof_real_gpu=m_filt_gpu,
                                )
                            matvec_count += 1
                            ck = float(coeffs[k])
                            if ck != 0.0:
                                with gpu_timer.transfer():
                                    _gpu_stream_axpy_to_host(tmp_col, ck, v_cur, f_slab)
                        Q_host[j] = tmp_col.astype(ritz_np_dtype, copy=False)
                    peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))
                    del v_old, v_cur, tmp_col, f_slab, _f_pmem
                else:
                    # Strictly 3 chunk work arrays (T_old, T_cur, Acc) of shape (cur_b, dim)
                    T_old = cp.empty((cur_b, dim), dtype=cp_fdt)
                    T_cur = cp.empty((cur_b, dim), dtype=cp_fdt)
                    Acc = cp.empty((cur_b, dim), dtype=cp_fdt)
                    peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))
                    f_slab: Optional[np.ndarray] = None
                    _f_pmem: Any = None
                    if streamed_from_host:
                        f_slab_elems = max(1, min(dim, _DEFAULT_HOST_SLAB_BYTES // cur_filt_np_dtype.itemsize))
                        f_slab, _f_pmem = _alloc_pinned_slab(cp, f_slab_elems, cur_filt_np_dtype)
                    for start in range(n_locked, m_sub, cur_b):
                        end = min(start + cur_b, m_sub)
                        bc = end - start
                        to_v = T_old[:bc]
                        tc_v = T_cur[:bc]
                        ac_v = Acc[:bc]
                        if streamed_from_host:
                            with gpu_timer.transfer():
                                for jj in range(bc):
                                    row_idx = start + jj
                                    assert Q_host is not None
                                    _gpu_upload_vector(
                                        to_v[jj], Q_host[row_idx].astype(cur_filt_np_dtype, copy=False), f_slab
                                    )
                        else:
                            with gpu_timer.kernel():
                                for jj in range(bc):
                                    row_idx = start + jj
                                    to_v[jj] = cp.asarray(Q_gpu[row_idx], dtype=cp_fdt)
                        with gpu_timer.kernel():
                            ac_v, mv = _filter_chunk_in_memory(adapter, to_v, tc_v, ac_v, coeffs, a_scale, b_shift)
                        matvec_count += mv
                        if streamed_from_host:
                            for jj in range(bc):
                                row_idx = start + jj
                                assert Q_host is not None
                                tmp_h = np.empty(dim, dtype=cur_filt_np_dtype)
                                with gpu_timer.transfer():
                                    _gpu_download_vector(tmp_h, ac_v[jj], f_slab)
                                Q_host[row_idx] = tmp_h.astype(ritz_np_dtype, copy=False)
                        else:
                            with gpu_timer.kernel():
                                for jj in range(bc):
                                    row_idx = start + jj
                                    Q_gpu[row_idx] = cp.asarray(ac_v[jj], dtype=cp_rdt)
                    peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))
                    to_v = tc_v = ac_v = None
                    del to_v, tc_v, ac_v, T_old, T_cur, Acc, f_slab, _f_pmem
                    if not streamed_from_host and (m_sub * vec_ritz_bytes > 4 * 1024**3):
                        cp.get_default_memory_pool().free_all_blocks()
            else:
                assert Q_host is not None
                cur_b = min(b_size, n_active)
                T_old_c = np.empty((cur_b, dim), dtype=cur_filt_np_dtype)
                T_cur_c = np.empty((cur_b, dim), dtype=cur_filt_np_dtype)
                Acc_c = np.empty((cur_b, dim), dtype=cur_filt_np_dtype)
                for start in range(n_locked, m_sub, cur_b):
                    end = min(start + cur_b, m_sub)
                    bc = end - start
                    to_v = T_old_c[:bc]
                    tc_v = T_cur_c[:bc]
                    ac_v = Acc_c[:bc]
                    for jj in range(bc):
                        np.copyto(to_v[jj], Q_host[start + jj].astype(cur_filt_np_dtype, copy=False))
                    ac_v, mv = _filter_chunk_in_memory(adapter, to_v, tc_v, ac_v, coeffs, a_scale, b_shift)
                    matvec_count += mv
                    for jj in range(bc):
                        Q_host[start + jj] = ac_v[jj].astype(ritz_np_dtype, copy=False)
                del T_old_c, T_cur_c, Acc_c

        # ---- 4b. Subspace preparation: OF-RR row equilibration OR two-pass MGS2 ----
        if is_gpu and not streamed_from_host:
            assert cp is not None
            m_ritz_gpu = active_dof_f32_gpu if ritz_np_dtype == np.complex64 else active_dof_f64_gpu
            if use_ofrr:
                with gpu_timer.kernel():
                    _gpu_equilibrate_rows_inplace(
                        cp,
                        Q_gpu,
                        start_row=n_locked,
                        stencil=stencil,
                        active_mask=active_mask,
                        active_dof_real_gpu=m_ritz_gpu,
                    )
            else:
                _gpu_mgs2_inplace(
                    cp, Q_gpu, start_row=n_locked, rng=rng, stencil=stencil, active_mask=active_mask
                )
        else:
            assert Q_host is not None
            if use_ofrr:
                _host_equilibrate_rows_inplace(
                    Q_host, start_row=n_locked, rng=rng, stencil=stencil, active_mask=active_mask
                )
            else:
                _host_mgs2_from_row_inplace(
                    Q_host, start_row=n_locked, rng=rng, stencil=stencil, active_mask=active_mask
                )

        # ---- 4c. Rayleigh-Ritz projection H_sub = Q^H (H Q) [and S_sub = Q^H Q for OF-RR] in complex128 ----
        H_sub = np.zeros((m_sub, m_sub), dtype=np.complex128)
        S_sub: Optional[np.ndarray] = np.zeros((m_sub, m_sub), dtype=np.complex128) if use_ofrr else None
        if is_gpu and not streamed_from_host:
            assert cp is not None
            cp_rdt = cp.complex64 if ritz_np_dtype == np.complex64 else cp.complex128
            m_ritz_gpu = active_dof_f32_gpu if ritz_np_dtype == np.complex64 else active_dof_f64_gpu
            if cache_W:
                with gpu_timer.kernel():
                    for j in range(n_locked, m_sub):
                        res = stencil.matvec_gpu(Q_gpu[j], W_gpu[j])
                        if res is not None and res is not W_gpu[j]:
                            W_gpu[j][...] = res.reshape(-1)
                        _zero_vacuum_vector_inplace(
                            stencil,
                            W_gpu[j],
                            is_gpu=True,
                            cp=cp,
                            active_mask=active_mask,
                            active_dof_real_gpu=m_ritz_gpu,
                        )
                        matvec_count += 1
                    H_dev, S_dev = _gpu_gram_and_proj_c128_dev(
                        cp, Q_gpu, W_gpu, compute_gram=use_ofrr
                    )
                with gpu_timer.transfer():
                    H_sub = cp.asnumpy(H_dev)
                    if use_ofrr and S_dev is not None:
                        S_sub = cp.asnumpy(S_dev)
                del H_dev, S_dev
            else:
                H_dev = cp.zeros((m_sub, m_sub), dtype=cp.complex128)
                S_dev = cp.zeros((m_sub, m_sub), dtype=cp.complex128) if use_ofrr else None
                w_tmp = cp.empty(dim, dtype=cp_rdt)
                with gpu_timer.kernel():
                    for j in range(m_sub):
                        res = stencil.matvec_gpu(Q_gpu[j], w_tmp)
                        if res is not None and res is not w_tmp:
                            w_tmp[...] = res.reshape(-1)
                        _zero_vacuum_vector_inplace(
                            stencil,
                            w_tmp,
                            is_gpu=True,
                            cp=cp,
                            active_mask=active_mask,
                            active_dof_real_gpu=m_ritz_gpu,
                        )
                        matvec_count += 1
                        w128 = w_tmp if w_tmp.dtype == cp.complex128 else w_tmp.astype(cp.complex128)
                        q128_all = Q_gpu[: j + 1] if Q_gpu.dtype == cp.complex128 else Q_gpu[: j + 1].astype(cp.complex128)
                        col_h = cp.conj(q128_all) @ w128
                        H_dev[: j + 1, j] = col_h
                        H_dev[j, : j + 1] = cp.conj(col_h)
                        if S_dev is not None:
                            qj128 = Q_gpu[j] if Q_gpu.dtype == cp.complex128 else Q_gpu[j].astype(cp.complex128)
                            col_s = cp.conj(q128_all) @ qj128
                            S_dev[: j + 1, j] = col_s
                            S_dev[j, : j + 1] = cp.conj(col_s)
                with gpu_timer.transfer():
                    H_sub = cp.asnumpy(H_dev)
                    if use_ofrr and S_dev is not None:
                        S_sub = cp.asnumpy(S_dev)
                res = None
                del res, w_tmp, H_dev, S_dev
                if m_sub * vec_ritz_bytes > 4 * 1024**3:
                    cp.get_default_memory_pool().free_all_blocks()
            peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))
        elif is_gpu and streamed_from_host:
            assert cp is not None and Q_host is not None and slab_host is not None
            cp_rdt = cp.complex64 if ritz_np_dtype == np.complex64 else cp.complex128
            m_ritz_gpu = active_dof_f32_gpu if ritz_np_dtype == np.complex64 else active_dof_f64_gpu
            v_in = cp.empty(dim, dtype=cp_rdt)
            v_out = cp.empty(dim, dtype=cp_rdt)
            step = slab_host.size
            for j in range(m_sub):
                with gpu_timer.transfer():
                    _gpu_upload_vector(v_in, Q_host[j], slab_host)
                with gpu_timer.kernel():
                    res = stencil.matvec_gpu(v_in, v_out)
                    if res is not None:
                        v_out = res.reshape(-1)
                    _zero_vacuum_vector_inplace(
                        stencil,
                        v_out,
                        is_gpu=True,
                        cp=cp,
                        active_mask=active_mask,
                        active_dof_real_gpu=m_ritz_gpu,
                    )
                matvec_count += 1
                for s in range(0, dim, step):
                    e = min(s + step, dim)
                    cnt = e - s
                    with gpu_timer.transfer():
                        v_out[s:e].get(out=slab_host[:cnt])
                    for i in range(j + 1):
                        H_sub[i, j] += _host_vdot_c128(Q_host[i, s:e], slab_host[:cnt])
                        if S_sub is not None:
                            S_sub[i, j] += _host_vdot_c128(Q_host[i, s:e], Q_host[j, s:e])
            for j in range(m_sub):
                for i in range(j):
                    H_sub[j, i] = H_sub[i, j].conjugate()
                    if S_sub is not None:
                        S_sub[j, i] = S_sub[i, j].conjugate()
            peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))
            del v_in, v_out
        else:
            assert Q_host is not None and W_host is not None
            for j in range(n_locked, m_sub):
                wj = np.asarray(stencil.matvec_cpu(Q_host[j]), dtype=ritz_np_dtype).reshape(-1)
                np.copyto(W_host[j], wj)
                _zero_vacuum_vector_inplace(stencil, W_host[j], is_gpu=False, cp=None, active_mask=active_mask)
                matvec_count += 1
            for j in range(m_sub):
                for i in range(j + 1):
                    val = _host_vdot_c128(Q_host[i], W_host[j])
                    H_sub[i, j] = val
                    H_sub[j, i] = val.conjugate()
                    if S_sub is not None:
                        sval = _host_vdot_c128(Q_host[i], Q_host[j])
                        S_sub[i, j] = sval
                        S_sub[j, i] = sval.conjugate()

        H_sub = 0.5 * (H_sub + H_sub.conj().T)
        if S_sub is not None:
            S_sub = 0.5 * (S_sub + S_sub.conj().T)
        if (not np.all(np.isfinite(H_sub))) or (S_sub is not None and not np.all(np.isfinite(S_sub))):
            # Chebyshev polynomial overflow (spectral bounds underestimated an extreme outlier):
            # widen spectral interval safely toward Gershgorin bounds, re-seed basis, and retry.
            g_lo, g_hi = eff_bounds
            if hasattr(stencil, "estimate_spectral_bounds"):
                try:
                    gl, gh = stencil.estimate_spectral_bounds()
                    g_lo = min(g_lo, float(gl))
                    g_hi = max(g_hi, float(gh))
                except Exception:
                    pass
            pad_w = max(0.25 * a_scale, 1.0)
            new_lo = min(eff_bounds[0] - pad_w, g_lo)
            new_hi = max(eff_bounds[1] + pad_w, g_hi)
            a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil, (new_lo, new_hi), bounds_eps=0.01)
            deg = (
                auto_chebfd_poly_degree((e_lo, e_hi), a_scale, max_degree=max_deg_cap)
                if poly_degree is None
                else min(max_deg_cap, max(deg, auto_chebfd_poly_degree((e_lo, e_hi), a_scale, max_degree=max_deg_cap)))
            )
            coeffs = chebfd_bandpass_coeffs((e_lo, e_hi), a_scale, b_shift, deg, damping=damping)
            n_locked = 0
            if is_gpu and not streamed_from_host:
                assert cp is not None
                m_ritz_gpu = active_dof_f32_gpu if ritz_np_dtype == np.complex64 else active_dof_f64_gpu
                retry_seeds = [int(rng.integers(1, 2**31 - 1)) for _ in range(m_sub)]
                with gpu_timer.kernel():
                    for j in range(m_sub):
                        _gpu_fill_random_gaussian_nosync(
                            cp,
                            Q_gpu[j],
                            retry_seeds[j],
                            stencil=stencil,
                            active_mask=active_mask,
                            active_dof_real_gpu=m_ritz_gpu,
                        )
                if not use_ofrr:
                    _gpu_mgs2_inplace(cp, Q_gpu, start_row=0, rng=rng, stencil=stencil, active_mask=active_mask)
            else:
                assert Q_host is not None
                for j in range(m_sub):
                    _host_fill_random_gaussian(Q_host[j], rng)
                if use_ofrr:
                    _host_equilibrate_rows_inplace(
                        Q_host, start_row=0, rng=rng, stencil=stencil, active_mask=active_mask
                    )
                else:
                    _host_mgs2_from_row_inplace(
                        Q_host, start_row=0, rng=rng, stencil=stencil, active_mask=active_mask
                    )
            prev_max_in_res = math.inf
            continue

        ofrr_eff_rank = m_sub
        if use_ofrr:
            assert S_sub is not None
            evals, U, ofrr_eff_rank = _solve_generalized_ofrr_c128(H_sub, S_sub)
        else:
            evals, U = sp_linalg.eigh(H_sub)
            evals = np.asarray(evals, dtype=np.float64)

        # Rotate Q <- U.T @ Q (and W <- U.T @ W if cached)
        if is_gpu and not streamed_from_host:
            assert cp is not None
            m_ritz_gpu = active_dof_f32_gpu if ritz_np_dtype == np.complex64 else active_dof_f64_gpu
            with gpu_timer.transfer():
                Ut_gpu = cp.asarray(np.ascontiguousarray(U.T), dtype=Q_gpu.dtype)
            reseed_list = [int(rng.integers(1, 2**31 - 1)) for _ in range(ofrr_eff_rank, m_sub)]
            with gpu_timer.kernel():
                _gpu_apply_uploaded_rotation_inplace(Q_gpu, Ut_gpu)
                if cache_W:
                    _gpu_apply_uploaded_rotation_inplace(W_gpu, Ut_gpu)
                for off_r, r_null in enumerate(range(ofrr_eff_rank, m_sub)):
                    _gpu_fill_random_gaussian_nosync(
                        cp,
                        Q_gpu[r_null],
                        reseed_list[off_r],
                        stencil=stencil,
                        active_mask=active_mask,
                        active_dof_real_gpu=m_ritz_gpu,
                    )
                    if cache_W:
                        res_w = stencil.matvec_gpu(Q_gpu[r_null], W_gpu[r_null])
                        if res_w is not None and res_w is not W_gpu[r_null]:
                            W_gpu[r_null][...] = res_w.reshape(-1)
                        _zero_vacuum_vector_inplace(
                            stencil,
                            W_gpu[r_null],
                            is_gpu=True,
                            cp=cp,
                            active_mask=active_mask,
                            active_dof_real_gpu=m_ritz_gpu,
                        )
                        matvec_count += 1
            del Ut_gpu
        else:
            assert Q_host is not None
            _host_rotate_inplace(Q_host, U)
            if W_host is not None:
                _host_rotate_inplace(W_host, U)
            for r_null in range(ofrr_eff_rank, m_sub):
                _host_fill_random_gaussian(Q_host[r_null], rng)
                _zero_vacuum_vector_inplace(stencil, Q_host[r_null], is_gpu=False, cp=None, active_mask=active_mask)
                nrm_r = math.sqrt(max(_host_norm2_f64(Q_host[r_null]), 1e-30))
                Q_host[r_null] /= Q_host.dtype.type(nrm_r)
                if W_host is not None:
                    wj_r = np.asarray(stencil.matvec_cpu(Q_host[r_null]), dtype=ritz_np_dtype).reshape(-1)
                    np.copyto(W_host[r_null], wj_r)
                    _zero_vacuum_vector_inplace(stencil, W_host[r_null], is_gpu=False, cp=None, active_mask=active_mask)
                    matvec_count += 1

        # ---- 4d. Exact residuals ||H psi_i - E_i psi_i||_2 / ||psi_i||_2 ----
        all_res = np.empty(m_sub, dtype=np.float64)
        if is_gpu and not streamed_from_host:
            assert cp is not None
            m_ritz_gpu = active_dof_f32_gpu if ritz_np_dtype == np.complex64 else active_dof_f64_gpu
            with gpu_timer.transfer():
                evals_dev = cp.asarray(evals, dtype=cp.float64)
            res_dev = cp.empty(m_sub, dtype=cp.float64)
            with gpu_timer.kernel():
                if cache_W:
                    for k in range(m_sub):
                        res_dev[k] = _gpu_rel_residual_dev_f64(cp, W_gpu[k], Q_gpu[k], evals_dev[k])
                else:
                    cp_rdt = cp.complex64 if ritz_np_dtype == np.complex64 else cp.complex128
                    w_tmp = cp.empty(dim, dtype=cp_rdt)
                    for k in range(m_sub):
                        res = stencil.matvec_gpu(Q_gpu[k], w_tmp)
                        if res is not None:
                            w_tmp = res.reshape(-1)
                        _zero_vacuum_vector_inplace(
                            stencil,
                            w_tmp,
                            is_gpu=True,
                            cp=cp,
                            active_mask=active_mask,
                            active_dof_real_gpu=m_ritz_gpu,
                        )
                        matvec_count += 1
                        res_dev[k] = _gpu_rel_residual_dev_f64(cp, w_tmp, Q_gpu[k], evals_dev[k])
                    res = None
                    del res, w_tmp
                    if m_sub * vec_ritz_bytes > 4 * 1024**3:
                        cp.get_default_memory_pool().free_all_blocks()
            with gpu_timer.transfer():
                all_res = cp.asnumpy(res_dev)
            del evals_dev, res_dev
            if ofrr_eff_rank < m_sub:
                all_res[ofrr_eff_rank:] = math.inf
        elif is_gpu and streamed_from_host:
            assert cp is not None and Q_host is not None and slab_host is not None
            cp_rdt = cp.complex64 if ritz_np_dtype == np.complex64 else cp.complex128
            m_ritz_gpu = active_dof_f32_gpu if ritz_np_dtype == np.complex64 else active_dof_f64_gpu
            with gpu_timer.transfer():
                evals_dev = cp.asarray(evals, dtype=cp.float64)
            res_dev = cp.empty(m_sub, dtype=cp.float64)
            v_in = cp.empty(dim, dtype=cp_rdt)
            v_out = cp.empty(dim, dtype=cp_rdt)
            for k in range(m_sub):
                with gpu_timer.transfer():
                    _gpu_upload_vector(v_in, Q_host[k], slab_host)
                with gpu_timer.kernel():
                    res = stencil.matvec_gpu(v_in, v_out)
                    if res is not None:
                        v_out = res.reshape(-1)
                    _zero_vacuum_vector_inplace(
                        stencil,
                        v_out,
                        is_gpu=True,
                        cp=cp,
                        active_mask=active_mask,
                        active_dof_real_gpu=m_ritz_gpu,
                    )
                    matvec_count += 1
                    res_dev[k] = _gpu_rel_residual_dev_f64(cp, v_out, v_in, evals_dev[k])
            with gpu_timer.transfer():
                all_res = cp.asnumpy(res_dev)
            del v_in, v_out, evals_dev, res_dev
            if ofrr_eff_rank < m_sub:
                all_res[ofrr_eff_rank:] = math.inf
        else:
            assert Q_host is not None and W_host is not None
            for k in range(m_sub):
                all_res[k] = _host_residual_norm_f64(W_host[k], Q_host[k], float(evals[k]))
            if ofrr_eff_rank < m_sub:
                all_res[ofrr_eff_rank:] = math.inf

        # ---- 4e. In-window selection, TRIM Kramers check, adaptive degree, c128 polish, locking ----
        raw_in_idx = np.flatnonzero((evals >= e_lo) & (evals <= e_hi))
        raw_in_idx = raw_in_idx[np.argsort(evals[raw_in_idx])]
        if check_trim_kramers and raw_in_idx.size > 0:
            pair_tol_iter = max(kramers_tol_f * 5.0, 1e-4)
            in_idx, _ = _trim_boundary_unpaired_states(
                evals, raw_in_idx, e_lo=e_lo, e_hi=e_hi, pair_tol=pair_tol_iter
            )
        else:
            in_idx = raw_in_idx
        n_in = int(in_idx.size)
        if n_in > 0:
            max_in_res = float(np.max(all_res[in_idx]))
            residual_history.append(max_in_res)
            iter_kram_ok = True
            if check_trim_kramers:
                kr_now = _compute_kramers_max_splitting(evals[in_idx], spin=spin_deg)
                iter_kram_ok = (n_in % 2 == 0) and (kr_now <= kramers_tol_f)
            if max_in_res <= tol_f and iter_kram_ok:
                converged = True
                break
            if early_stop_on_saturation and outer_it >= 2 and int(raw_in_idx.size) >= m_sub:
                break
        else:
            max_in_res = float(np.min(all_res)) if all_res.size else 0.0
            residual_history.append(max_in_res)
            # Certify genuinely empty window after >=2 passes when Krylov-Bogoliubov excludes [e_lo, e_hi]
            if outer_it >= 2 and raw_in_idx.size == 0:
                dist_to_win = np.where(
                    evals < e_lo, e_lo - evals, np.where(evals > e_hi, evals - e_hi, 0.0)
                )
                if bool(np.all(dist_to_win > all_res)):
                    converged = True
                    break

        if cur_filt_label == "c128":
            c128_iters_done += 1

        # Automatic c64 -> c128 filter polish when approaching float32 noise floor
        switched_to_c128_this_iter = False
        if (
            bool(allow_c128_filter_upgrade)
            and cur_filt_label == "c64"
            and ritz_label == "c128"
            and outer_it < max_it
        ):
            stalled = (outer_it >= 2) and (n_in > 0) and (max_in_res > 0.5 * prev_max_in_res) and (max_in_res < 5e-3)
            near_c64_floor = (n_in > 0) and (max_in_res < max(250.0 * tol_f, 1e-4))
            final_polish = (outer_it == max_it - 1) and (n_in > 0) and (max_in_res < 2e-2)
            if near_c64_floor or stalled or final_polish:
                cur_filt_label = "c128"
                cur_filt_np_dtype = np.dtype(np.complex128)
                polished_in_c128 = True
                switched_to_c128_this_iter = True
                if is_gpu and cp is not None:
                    cp.get_default_memory_pool().free_all_blocks()

        # Adaptive Chebyshev degree boost ONLY on genuine slow filter convergence (never on c64 noise floor)
        if (
            adaptive_degree
            and (not switched_to_c128_this_iter)
            and n_deg_boosts < 2
            and outer_it >= 2
            and outer_it < max_it
            and n_in > 0
            and max_in_res > tol_f
            and deg < max_deg_cap
            and (max_in_res > 1e-3 or (cur_filt_label == "c128" and c128_iters_done >= 2))
        ):
            res_ratio = max_in_res / max(prev_max_in_res, 1e-30)
            if res_ratio > 0.55:
                new_deg = min(max_deg_cap, max(deg + 60, int(math.ceil(deg * 1.35))))
                if new_deg > deg:
                    deg = new_deg
                    coeffs = chebfd_bandpass_coeffs((e_lo, e_hi), a_scale, b_shift, deg, damping=damping)
                    n_deg_boosts += 1

        prev_max_in_res = max_in_res

        # Kramers-safe locking/deflation of converged in-window states
        lock_list: List[int] = []
        if n_in > 0 and outer_it < max_it:
            lock_tol = min(tol_f, 1e-7) if (cur_filt_label == "c128") else tol_f
            i_ptr = 0
            while i_ptr < n_in:
                idx_a = int(in_idx[i_ptr])
                # If spin-1/2 doublet partners exist within 1e-4 eV, lock them together only
                if (
                    spin_deg >= 2
                    and i_ptr + 1 < n_in
                    and abs(float(evals[int(in_idx[i_ptr + 1])] - evals[idx_a])) < 1e-4
                ):
                    idx_b = int(in_idx[i_ptr + 1])
                    if all_res[idx_a] <= lock_tol and all_res[idx_b] <= lock_tol:
                        lock_list.extend([idx_a, idx_b])
                    i_ptr += 2
                else:
                    if (not check_trim_kramers) and all_res[idx_a] <= lock_tol:
                        lock_list.append(idx_a)
                    i_ptr += 1
            # Always keep at least 1 active vector so subspace completeness can be refined
            if len(lock_list) >= m_sub:
                lock_list = lock_list[: max(0, m_sub - 1)]

        n_locked = len(lock_list)
        if n_locked > 0:
            lock_set = set(lock_list)
            perm = lock_list + [k for k in range(m_sub) if k not in lock_set]
            if is_gpu and not streamed_from_host:
                assert cp is not None
                perm_arr = np.asarray(perm, dtype=np.intp)
                if not np.array_equal(perm_arr, np.arange(m_sub, dtype=np.intp)):
                    with gpu_timer.transfer():
                        perm_gpu = cp.asarray(perm_arr)
                    with gpu_timer.kernel():
                        _gpu_apply_uploaded_perm_inplace(Q_gpu, perm_gpu)
                        if cache_W:
                            _gpu_apply_uploaded_perm_inplace(W_gpu, perm_gpu)
                    del perm_gpu
            else:
                assert Q_host is not None
                _host_permute_rows_inplace(Q_host, perm)
                if W_host is not None:
                    _host_permute_rows_inplace(W_host, perm)

    # 5. Extract sorted in-window eigenpairs (with TRIM boundary-doublet guard) & fresh-H verification
    raw_in_idx = np.flatnonzero((evals >= e_lo) & (evals <= e_hi))
    raw_in_idx = raw_in_idx[np.argsort(evals[raw_in_idx])]
    dropped_boundary_states = 0
    if check_trim_kramers and raw_in_idx.size > 0:
        pair_tol_final = max(kramers_tol_f * 5.0, 1e-4)
        in_idx, dropped_boundary_states = _trim_boundary_unpaired_states(
            evals, raw_in_idx, e_lo=e_lo, e_hi=e_hi, pair_tol=pair_tol_final
        )
    else:
        in_idx = raw_in_idx

    n_in = int(in_idx.size)
    window_complete = bool(int(raw_in_idx.size) < m_sub)

    energies_out = np.ascontiguousarray(evals[in_idx], dtype=np.float64)
    residuals_out = np.empty(n_in, dtype=np.float64)
    psi_rows_host = np.empty((n_in, dim), dtype=ritz_np_dtype)

    if n_in > 0:
        if is_gpu and not streamed_from_host:
            assert cp is not None
            cp_rdt = cp.complex64 if ritz_np_dtype == np.complex64 else cp.complex128
            m_ritz_gpu = active_dof_f32_gpu if ritz_np_dtype == np.complex64 else active_dof_f64_gpu
            with gpu_timer.transfer():
                e_out_dev = cp.asarray(energies_out, dtype=cp.float64)
            res_out_dev = cp.empty(n_in, dtype=cp.float64)
            w_ver = cp.empty(dim, dtype=cp_rdt)
            for out_i, src_i in enumerate(in_idx):
                src_k = int(src_i)
                with gpu_timer.kernel():
                    res = stencil.matvec_gpu(Q_gpu[src_k], w_ver)
                    if res is not None:
                        w_ver = res.reshape(-1)
                    _zero_vacuum_vector_inplace(
                        stencil,
                        w_ver,
                        is_gpu=True,
                        cp=cp,
                        active_mask=active_mask,
                        active_dof_real_gpu=m_ritz_gpu,
                    )
                    matvec_count += 1
                    res_out_dev[out_i] = _gpu_rel_residual_dev_f64(cp, w_ver, Q_gpu[src_k], e_out_dev[out_i])
                with gpu_timer.transfer():
                    _gpu_download_vector(psi_rows_host[out_i], Q_gpu[src_k], slab_host)
            with gpu_timer.transfer():
                residuals_out = cp.asnumpy(res_out_dev)
            del w_ver, e_out_dev, res_out_dev
        elif is_gpu and streamed_from_host:
            assert cp is not None and Q_host is not None
            for out_i, src_i in enumerate(in_idx):
                src_k = int(src_i)
                np.copyto(psi_rows_host[out_i], Q_host[src_k])
                residuals_out[out_i] = float(all_res[src_k])
        else:
            assert Q_host is not None
            for out_i, src_i in enumerate(in_idx):
                src_k = int(src_i)
                np.copyto(psi_rows_host[out_i], Q_host[src_k])
                hv = np.asarray(stencil.matvec_cpu(psi_rows_host[out_i]), dtype=ritz_np_dtype).reshape(-1)
                _zero_vacuum_vector_inplace(stencil, hv, is_gpu=False, cp=None, active_mask=active_mask)
                matvec_count += 1
                residuals_out[out_i] = _host_residual_norm_f64(hv, psi_rows_host[out_i], float(energies_out[out_i]))

        # Optional explicit c128 Rayleigh-Ritz polish pass with fresh H psi residual recomputation
        cur_kram = _compute_kramers_max_splitting(energies_out, spin=spin_deg)
        needs_rr_polish = (
            polish_c128
            and (not (early_stop_on_saturation and not window_complete))
            and (
                float(np.max(residuals_out)) > tol_f
                or ritz_label == "c64"
                or (check_trim_kramers and cur_kram > kramers_tol_f)
            )
        )
        if needs_rr_polish:
            psi_128 = np.ascontiguousarray(psi_rows_host, dtype=np.complex128)
            if use_ofrr:
                _host_equilibrate_rows_inplace(psi_128, start_row=0, rng=rng, stencil=stencil, active_mask=active_mask)
            else:
                _host_mgs2_from_row_inplace(psi_128, start_row=0, rng=rng, stencil=stencil, active_mask=active_mask)
            w_128 = np.empty_like(psi_128)
            if is_gpu:
                assert cp is not None
                p_slab_elems = max(1, min(dim, _DEFAULT_HOST_SLAB_BYTES // 16))
                p_slab, _p_pmem = _alloc_pinned_slab(cp, p_slab_elems, np.dtype(np.complex128))
                v_in128 = cp.empty(dim, dtype=cp.complex128)
                v_out128 = cp.empty(dim, dtype=cp.complex128)
                for j in range(n_in):
                    with gpu_timer.transfer():
                        _gpu_upload_vector(v_in128, psi_128[j], p_slab)
                    with gpu_timer.kernel():
                        res = stencil.matvec_gpu(v_in128, v_out128)
                        if res is not None:
                            v_out128 = res.reshape(-1)
                        _zero_vacuum_vector_inplace(
                            stencil,
                            v_out128,
                            is_gpu=True,
                            cp=cp,
                            active_mask=active_mask,
                            active_dof_real_gpu=active_dof_f64_gpu,
                        )
                    matvec_count += 1
                    with gpu_timer.transfer():
                        _gpu_download_vector(w_128[j], v_out128, p_slab)
                del v_in128, v_out128, p_slab, _p_pmem
            else:
                for j in range(n_in):
                    hv = np.asarray(stencil.matvec_cpu(psi_128[j]), dtype=np.complex128).reshape(-1)
                    _zero_vacuum_vector_inplace(stencil, hv, is_gpu=False, cp=None, active_mask=active_mask)
                    w_128[j] = hv
                    matvec_count += 1
            H_p = np.zeros((n_in, n_in), dtype=np.complex128)
            S_p = np.zeros((n_in, n_in), dtype=np.complex128) if use_ofrr else None
            for j in range(n_in):
                for i in range(j + 1):
                    val = _host_vdot_c128(psi_128[i], w_128[j])
                    H_p[i, j] = val
                    H_p[j, i] = val.conjugate()
                    if S_p is not None:
                        sval = _host_vdot_c128(psi_128[i], psi_128[j])
                        S_p[i, j] = sval
                        S_p[j, i] = sval.conjugate()
            H_p = 0.5 * (H_p + H_p.conj().T)
            if np.all(np.isfinite(H_p)) and (S_p is None or np.all(np.isfinite(S_p))):
                if use_ofrr:
                    assert S_p is not None
                    e_p, U_p, eff_p = _solve_generalized_ofrr_c128(H_p, S_p)
                else:
                    e_p, U_p = sp_linalg.eigh(H_p)
                    e_p = np.asarray(e_p, dtype=np.float64)
                    eff_p = n_in
                if eff_p == n_in:
                    _host_rotate_inplace(psi_128, U_p)
                    # Independent fresh H psi residual verification in complex128
                    res_p = np.empty(n_in, dtype=np.float64)
                    if is_gpu:
                        assert cp is not None
                        p_slab_elems = max(1, min(dim, _DEFAULT_HOST_SLAB_BYTES // 16))
                        p_slab, _p_pmem = _alloc_pinned_slab(cp, p_slab_elems, np.dtype(np.complex128))
                        with gpu_timer.transfer():
                            ep_dev = cp.asarray(e_p, dtype=cp.float64)
                        res_p_dev = cp.empty(n_in, dtype=cp.float64)
                        v_in128 = cp.empty(dim, dtype=cp.complex128)
                        v_out128 = cp.empty(dim, dtype=cp.complex128)
                        for j in range(n_in):
                            with gpu_timer.transfer():
                                _gpu_upload_vector(v_in128, psi_128[j], p_slab)
                            with gpu_timer.kernel():
                                res = stencil.matvec_gpu(v_in128, v_out128)
                                if res is not None:
                                    v_out128 = res.reshape(-1)
                                _zero_vacuum_vector_inplace(
                                    stencil,
                                    v_out128,
                                    is_gpu=True,
                                    cp=cp,
                                    active_mask=active_mask,
                                    active_dof_real_gpu=active_dof_f64_gpu,
                                )
                                matvec_count += 1
                                res_p_dev[j] = _gpu_rel_residual_dev_f64(cp, v_out128, v_in128, ep_dev[j])
                        with gpu_timer.transfer():
                            res_p = cp.asnumpy(res_p_dev)
                        del v_in128, v_out128, p_slab, _p_pmem, ep_dev, res_p_dev
                    else:
                        for j in range(n_in):
                            hv = np.asarray(stencil.matvec_cpu(psi_128[j]), dtype=np.complex128).reshape(-1)
                            _zero_vacuum_vector_inplace(stencil, hv, is_gpu=False, cp=None, active_mask=active_mask)
                            matvec_count += 1
                            res_p[j] = _host_residual_norm_f64(hv, psi_128[j], float(e_p[j]))
                    if float(np.max(res_p)) <= float(np.max(residuals_out)) * (1.0 + 1e-12):
                        energies_out = np.ascontiguousarray(e_p, dtype=np.float64)
                        residuals_out = res_p
                        psi_rows_host = psi_128 if ritz_label == "c128" else psi_128.astype(ritz_np_dtype)
                        polished_in_c128 = True
                        # Sync polished vectors back to Q_gpu if needed for dipoles
                        if is_gpu and not streamed_from_host and compute_dipoles:
                            assert cp is not None
                            with gpu_timer.transfer():
                                for out_i, src_i in enumerate(in_idx):
                                    Q_gpu[int(src_i)] = cp.asarray(psi_rows_host[out_i], dtype=Q_gpu.dtype)

    # 6. Optional physics observables & strict Loop-2 certification
    kramers_split = _compute_kramers_max_splitting(energies_out, spin=spin_deg)
    if n_in > 0:
        res_ok = bool(float(np.max(residuals_out)) <= tol_f)
        kramers_ok = (not check_trim_kramers) or bool((n_in % 2 == 0) and (kramers_split <= kramers_tol_f))
        converged = bool(res_ok and kramers_ok)
    else:
        converged = bool(converged)
    window_certified = bool(converged and window_complete)

    dipole_mats: Optional[Dict[str, np.ndarray]] = None
    if compute_dipoles:
        dipole_mats = {}
        if n_in == 0:
            for ax_name in _AXIS_IDX_TO_NAME:
                dipole_mats[ax_name] = np.zeros((0, 0), dtype=np.float64)
        else:
            for ax_idx, ax_name in enumerate(_AXIS_IDX_TO_NAME):
                m_ax = np.zeros((n_in, n_in), dtype=np.complex128)
                if is_gpu and not streamed_from_host:
                    assert cp is not None
                    cp_rdt = cp.complex64 if ritz_np_dtype == np.complex64 else cp.complex128
                    vp = cp.empty(dim, dtype=cp_rdt)
                    for j_out, src_j in enumerate(in_idx):
                        vp = apply_velocity_matvec(
                            stencil, Q_gpu[int(src_j)], ax_idx, out=vp, is_gpu=True, cp=cp
                        )
                        for i_out, src_i in enumerate(in_idx):
                            m_ax[i_out, j_out] = _gpu_vdot_c128(cp, Q_gpu[int(src_i)], vp)
                    del vp
                else:
                    for j_out in range(n_in):
                        vp = apply_velocity_matvec(
                            stencil, psi_rows_host[j_out], ax_idx, is_gpu=False, cp=None
                        )
                        for i_out in range(n_in):
                            m_ax[i_out, j_out] = _host_vdot_c128(psi_rows_host[i_out], vp)
                dipole_mats[ax_name] = (np.abs(m_ax) ** 2).astype(np.float64)

    ipr_arr: Optional[np.ndarray] = None
    neff_arr: Optional[np.ndarray] = None
    rloc_arr: Optional[np.ndarray] = None
    if compute_ipr:
        ipr_arr, neff_arr, rloc_arr = _compute_atom_ipr_and_radius(
            psi_rows_host, n_atoms=n_atoms, local_dim=local_dim, a_ref_A=a_ref_A
        )

    # Free GPU resident arrays cleanly
    gpu_kernel_ms = 0.0
    host_device_transfer_ms = 0.0
    if is_gpu:
        assert cp is not None
        gpu_kernel_ms, host_device_transfer_ms = gpu_timer.finalize()
        peak_vram_gb = max(peak_vram_gb, _gpu_vram_used_gb(cp))
        del Q_gpu, W_gpu, active_dof_f32_gpu, active_dof_f64_gpu
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    elapsed_s = time.perf_counter() - t0
    elapsed_safe = max(elapsed_s, 1e-12)
    ms_per_mv = (elapsed_s * 1000.0) / float(max(1, matvec_count))
    eff_bw_gbs = (float(matvec_count) * float(bytes_per_mv)) / (elapsed_safe * 1e9)

    host_bytes = int(psi_rows_host.nbytes)
    if Q_host is not None:
        host_bytes += int(Q_host.nbytes)
    if W_host is not None:
        host_bytes += int(W_host.nbytes)
    if slab_host is not None:
        host_bytes += int(slab_host.nbytes)
    peak_host_ram_gb = float(host_bytes) / float(1024 ** 3)
    peak_vram_mb = float(peak_vram_gb * 1024.0) if is_gpu else 0.0
    peak_ram_mb = max(_process_peak_ram_mb(), float(peak_host_ram_gb * 1024.0))

    # Return eigenvectors in kane3d convention: shape (dimension, n_in)
    eigenvectors_out = psi_rows_host.T

    effective_filt_label = (
        "c64->c128"
        if (filt_label == "c64" and (cur_filt_label == "c128" or c128_iters_done > 0))
        else filt_label
    )

    return ChebFDResult(
        energies=energies_out,
        eigenvectors=eigenvectors_out,
        residuals=residuals_out,
        all_ritz_energies=np.ascontiguousarray(evals, dtype=np.float64),
        all_ritz_residuals=np.ascontiguousarray(all_res, dtype=np.float64),
        converged=bool(converged),
        window_complete=bool(window_complete),
        outer_iters=int(outer_iters),
        matvec_count=int(matvec_count),
        elapsed_s=float(elapsed_s),
        ms_per_matvec=float(ms_per_mv),
        effective_bandwidth_gbs=float(eff_bw_gbs),
        peak_vram_gb=float(peak_vram_gb),
        peak_host_ram_gb=float(peak_host_ram_gb),
        streamed_from_host=bool(streamed_from_host),
        backend=resolved_backend,
        filter_dtype=effective_filt_label,
        ritz_dtype=ritz_label,
        polished_in_c128=bool(polished_in_c128),
        n_atoms=n_atoms,
        dimension=dim,
        spectral_bounds=eff_bounds,
        e_window=(e_lo, e_hi),
        poly_degree=deg,
        subspace_dim=m_sub,
        batch_size=b_size,
        kramers_max_splitting_eV=float(kramers_split),
        dipole_matrix_elements=dipole_mats,
        ipr_per_state=ipr_arr,
        participation_number_per_state=neff_arr,
        localization_radius_A=rloc_arr,
        residual_history=residual_history,
        window_certified=bool(window_certified),
        is_trim_k_point=bool(trim_k),
        dropped_boundary_states=int(dropped_boundary_states),
        kramers_tol_eV=float(kramers_tol_f),
        gpu_kernel_ms=float(gpu_kernel_ms),
        host_device_transfer_ms=float(host_device_transfer_ms),
        peak_vram_mb=float(peak_vram_mb),
        peak_ram_mb=float(peak_ram_mb),
        active_physical_orbitals=int(active_phys_orbitals),
        cpu_fallback=bool(cpu_fallback),
        cpu_baseline=bool(cpu_baseline),
        rayleigh_ritz_mode=rr_mode,
    )


# ---------------------------------------------------------------------------
# Stoichiometric Electron Counting, Orbital-Character Verification, & QD Band Edges
# ---------------------------------------------------------------------------

def _normalize_band_edge_lattice(stencil: Any, lattice: str = "auto") -> str:
    """Resolve crystal lattice family ('zincblende', 'rocksalt', or 'perovskite')."""
    key = str(lattice).strip().lower()
    if key in ("zincblende", "zb"):
        return "zincblende"
    if key in ("rocksalt", "rs", "nacl"):
        return "rocksalt"
    if key in ("perovskite", "pm3m", "pm-3m", "bx3", "abx3"):
        return "perovskite"
    if key != "auto":
        raise ValueError(
            f"Unknown lattice {lattice!r}; expected 'auto', 'zincblende', 'rocksalt', or 'perovskite'."
        )

    cls_name = type(stencil).__name__.lower()
    morph = str(getattr(stencil, "morphology", "")).lower()
    params = getattr(stencil, "params", None)
    p_lat = str(getattr(params, "lattice_type", "")).lower()
    p_cs = str(getattr(params, "crystal_structure", "")).lower()
    p_name = str(getattr(params, "name", "")).lower()
    blob = " ".join((cls_name, morph, p_lat, p_cs, p_name))

    if any(tok in blob for tok in ("perovskite", "pm-3m", "pm3m", "bx3", "cspb", "mapbi")):
        return "perovskite"
    if (
        any(tok in blob for tok in ("rocksalt", "nacl", "pbs", "pbse", "pbte"))
        or hasattr(stencil, "hop_nnn_anion")
        or hasattr(stencil, "nnn_du")
    ):
        return "rocksalt"
    return "zincblende"


def _infer_is_inverted_zb(stencil: Any, lattice: str, is_inverted: Optional[bool] = None) -> bool:
    """Infer whether a zincblende stencil has an inverted bulk band order (HgTe, HgSe)."""
    if is_inverted is not None:
        return bool(is_inverted)
    if lattice != "zincblende":
        return False
    core_cat = str(getattr(stencil, "core_cation", "")).strip()
    if core_cat == "Hg":
        return True
    params = getattr(stencil, "params", None)
    if params is not None:
        ref_eg = getattr(params, "reference_eg_eV", None)
        if ref_eg is not None and float(ref_eg) < 0.0:
            return True
        pname = str(getattr(params, "name", "")).lower()
        if "hgte" in pname or "hgse" in pname:
            return True
    return False


def _count_active_sublattice_atoms(stencil: Any, lattice: str) -> Tuple[int, int]:
    """Return exact ``(n_active_anions, n_active_cations)`` in O(1) when code counts exist."""
    if lattice == "perovskite":
        if hasattr(stencil, "n_active_X") and hasattr(stencil, "n_active_B"):
            return int(stencil.n_active_X), int(stencil.n_active_B)
        if hasattr(stencil, "_x_code_counts") and hasattr(stencil, "_b_code_counts"):
            n_an = int(sum(int(c) for c in stencil._x_code_counts[1:]))
            n_cat = int(sum(int(c) for c in stencil._b_code_counts[1:]))
            return n_an, n_cat
        if hasattr(stencil, "n_active_anions") and hasattr(stencil, "n_active_cations"):
            return int(stencil.n_active_anions), int(stencil.n_active_cations)
        if hasattr(stencil, "_anion_code_counts") and hasattr(stencil, "_cation_code_counts"):
            n_an = int(sum(int(c) for c in stencil._anion_code_counts[1:]))
            n_cat = int(sum(int(c) for c in stencil._cation_code_counts[1:]))
            return n_an, n_cat
        if hasattr(stencil, "active_atom_mask_cpu"):
            mask = np.asarray(stencil.active_atom_mask_cpu(), dtype=bool)
            if mask.size % 4 == 0:
                m4 = mask.reshape(-1, 4)
                cat_sub = int(getattr(stencil, "cation_sublattice_index", 0))
                n_b = int(np.count_nonzero(m4[:, cat_sub]))
                n_x = int(np.count_nonzero(m4)) - n_b
                return n_x, n_b
        n_act = int(getattr(stencil, "n_active_atoms", getattr(stencil, "n_atoms", 0)))
        n_b = n_act // 4
        return n_act - n_b, n_b

    if hasattr(stencil, "_anion_code_counts") and hasattr(stencil, "_cation_code_counts"):
        n_an = int(sum(int(c) for c in stencil._anion_code_counts[1:]))
        n_cat = int(sum(int(c) for c in stencil._cation_code_counts[1:]))
        return n_an, n_cat
    if hasattr(stencil, "n_active_anions") and hasattr(stencil, "n_active_cations"):
        return int(stencil.n_active_anions), int(stencil.n_active_cations)
    if hasattr(stencil, "active_atom_mask_cpu"):
        mask = np.asarray(stencil.active_atom_mask_cpu(), dtype=bool).reshape(-1, 2)
        return int(np.count_nonzero(mask[:, 0])), int(np.count_nonzero(mask[:, 1]))
    n_act = int(getattr(stencil, "n_active_atoms", getattr(stencil, "n_atoms", 0)))
    n_an = n_act // 2
    return n_an, n_act - n_an


def _count_zb_intact_bonds(stencil: Any) -> int:
    """Count exact active anion-cation tetrahedral bonds in a 2-bit zincblende stencil."""
    from kane3d.gpu_tb.stencil_cuda import PRIMITIVE_BOND_OFFSETS, SITE_VACUUM, unpack_2bit

    if hasattr(stencil, "anion_codes_blk") and hasattr(stencil, "block_table"):
        # BlockSparseZincblendeStencil: reconstruct active grids on occupied blocks
        n1, n2, n0 = (int(v) for v in stencil.grid_shape)
        bs = int(stencil.block_size)
        bs3 = int(stencil.block_cells)
        an_blk = unpack_2bit(stencil.anion_codes_blk, int(stencil.n_prim)).reshape(int(stencil.n_occ_blocks), bs, bs, bs)
        cat_blk = unpack_2bit(stencil.cation_codes_blk, int(stencil.n_prim)).reshape(int(stencil.n_occ_blocks), bs, bs, bs)
        an_grid = np.zeros((n1, n2, n0), dtype=bool)
        cat_grid = np.zeros((n1, n2, n0), dtype=bool)
        for blk in range(int(stencil.n_occ_blocks)):
            b1, b2, b0 = (int(v) for v in stencil.block_coords[blk])
            an_grid[b1 * bs : (b1 + 1) * bs, b2 * bs : (b2 + 1) * bs, b0 * bs : (b0 + 1) * bs] = (
                an_blk[blk] != SITE_VACUUM
            )
            cat_grid[b1 * bs : (b1 + 1) * bs, b2 * bs : (b2 + 1) * bs, b0 * bs : (b0 + 1) * bs] = (
                cat_blk[blk] != SITE_VACUUM
            )
    elif getattr(stencil, "anion_codes", None) is not None and getattr(stencil, "cation_codes", None) is not None:
        grid_shape = tuple(int(v) for v in stencil.grid_shape)
        n_prim = int(stencil.n_prim)
        an_grid = (unpack_2bit(stencil.anion_codes, n_prim) != SITE_VACUUM).reshape(grid_shape)
        cat_grid = (unpack_2bit(stencil.cation_codes, n_prim) != SITE_VACUUM).reshape(grid_shape)
    else:
        n_an, _ = _count_active_sublattice_atoms(stencil, "zincblende")
        return 4 * n_an

    n_bonds = 0
    for b in range(4):
        dp1, dp2, dp0 = (int(v) for v in PRIMITIVE_BOND_OFFSETS[b])
        if dp1 == 0 and dp2 == 0 and dp0 == 0:
            nb_cat = cat_grid
        else:
            nb_cat = np.roll(cat_grid, shift=(-dp1, -dp2, -dp0), axis=(0, 1, 2))
        n_bonds += int(np.count_nonzero(an_grid & nb_cat))
    return n_bonds


def stoichiometric_electron_count(
    stencil: Any,
    *,
    lattice: str = "auto",
    return_details: bool = False,
) -> Union[int, Tuple[int, Dict[str, Any]]]:
    """Compute exact stoichiometric occupied spin-orbital count ``n_occ`` below the gap.

    Accounts rigorously for sublattice stoichiometry and surface dangling-bond
    passivation across all three supported crystal families:

    - **Zincblende** (``sp3s*+SOC`` / ``sp3d5s*+SOC`` / ``sp3d5+SOC``):
      - Periodic bulk or standard bipolar ``sp3`` passivation
        (``pass_an <= 0``, ``pass_cat >= 0``): every intact bond contributes 1
        bonding state and every anion dangling bond is pushed below the gap, so
        ``n_occ = spin * (n_bonds + (4 * n_an - n_bonds)) = 4 * spin * n_an``
        (``8 * n_an`` for ``spin = 2``), independent of non-stoichiometric
        surface terminations.
      - Monopolar positive passivation (``pass_an > 0``, ``pass_cat >= 0``) on
        a vacuum QD: anion dangling bonds are pushed above the gap, leaving
        ``n_occ = spin * n_intact_bonds``.
      - Monopolar negative passivation (``pass_an <= 0``, ``pass_cat < 0``):
        cation dangling bonds drop below the gap, yielding
        ``n_occ = spin * (4 * n_an + 4 * n_cat - n_intact_bonds)``.
    - **Rocksalt IV-VI** (``PbS``, ``PbSe``, ``PbTe``):
      Ionic valence counting ``X^{2-} (s^2 p^6 = 4 orbs) + Pb^{2+} (6s^2 = 1 orb)``
      gives ``n_occ = spin * (4 * n_an + n_cat)`` (``8 * n_an + 2 * n_cat`` for
      ``spin = 2`` = ``10`` per ``PbX`` pair), exact for both self-passivating
      ``sp3d5s*`` and bipolar octahedral-passivated ``sp3`` QDs.
    - **Cubic Perovskite ``BX_3``** (``CsPbBr_3``, ``CsPbI_3``, ``CsPbCl_3``):
      Ionic valence counting ``3 X^- (s^2 p^6) + B^{2+} (6s^2)`` gives
      ``n_occ = spin * (4 * n_X + n_B)`` (``8 * n_X + 2 * n_B`` for ``spin = 2``
      = ``26`` per ``BX_3`` cell).
    """
    lat = _normalize_band_edge_lattice(stencil, lattice)
    spin_deg = int(getattr(stencil, "spin", 2))
    n_an, n_cat = _count_active_sublattice_atoms(stencil, lat)
    has_vac = bool(getattr(stencil, "has_vacuum", False))
    pass_an = float(getattr(stencil, "passivation_anion_shift_eV", 0.0))
    pass_cat = float(getattr(stencil, "passivation_cation_shift_eV", 0.0))
    n_bonds: Optional[int] = None

    if lat == "zincblende":
        if (not has_vac) or (pass_an <= 0.0 and pass_cat >= 0.0):
            n_occ = spin_deg * 4 * n_an
            formula = f"{spin_deg * 4}*n_anion"
        elif pass_an > 0.0 and pass_cat >= 0.0:
            n_bonds = _count_zb_intact_bonds(stencil)
            n_occ = spin_deg * n_bonds
            formula = f"{spin_deg}*n_intact_bonds"
        elif pass_an <= 0.0 and pass_cat < 0.0:
            n_bonds = _count_zb_intact_bonds(stencil)
            n_occ = spin_deg * (4 * n_an + (4 * n_cat - n_bonds))
            formula = f"{spin_deg}*(4*n_anion + 4*n_cation - n_intact_bonds)"
        else:
            n_occ = spin_deg * 4 * n_cat
            formula = f"{spin_deg * 4}*n_cation"
    elif lat == "rocksalt":
        n_occ = spin_deg * (4 * n_an + n_cat)
        formula = f"{spin_deg * 4}*n_anion + {spin_deg}*n_cation"
    else:  # perovskite BX3
        if hasattr(stencil, "n_occ_stoichiometric"):
            n_occ = int(stencil.n_occ_stoichiometric)
            formula = "stencil.n_occ_stoichiometric"
        else:
            n_occ = spin_deg * (4 * n_an + n_cat)
            formula = f"{spin_deg * 4}*n_X + {spin_deg}*n_B"

    if not return_details:
        return int(n_occ)
    return int(n_occ), {
        "lattice": lat,
        "spin": spin_deg,
        "n_active_anions": int(n_an),
        "n_active_cations": int(n_cat),
        "n_active_atoms": int(n_an + n_cat),
        "n_intact_bonds": n_bonds,
        "n_occ": int(n_occ),
        "formula": formula,
        "has_vacuum": has_vac,
        "passivation_anion_shift_eV": pass_an,
        "passivation_cation_shift_eV": pass_cat,
    }


def _extract_surface_atom_mask(stencil: Any) -> Optional[np.ndarray]:
    """Return boolean mask of ``SITE_SURFACE`` atoms aligned with eigenvector atom axis, or None."""
    from kane3d.gpu_tb.stencil_cuda import SITE_SURFACE, unpack_2bit

    if not bool(getattr(stencil, "has_vacuum", False)):
        return None
    if hasattr(stencil, "anion_codes_blk") and hasattr(stencil, "cation_codes_blk"):
        n_prim = int(stencil.n_prim)
        an_c = unpack_2bit(stencil.anion_codes_blk, n_prim)
        cat_c = unpack_2bit(stencil.cation_codes_blk, n_prim)
        surf = np.empty((n_prim, 2), dtype=bool)
        surf[:, 0] = an_c == SITE_SURFACE
        surf[:, 1] = cat_c == SITE_SURFACE
        return surf
    if getattr(stencil, "anion_codes", None) is not None and getattr(stencil, "cation_codes", None) is not None:
        n_prim = int(stencil.n_prim)
        an_c = unpack_2bit(stencil.anion_codes, n_prim)
        cat_c = unpack_2bit(stencil.cation_codes, n_prim)
        surf = np.empty((n_prim, 2), dtype=bool)
        surf[:, 0] = an_c == SITE_SURFACE
        surf[:, 1] = cat_c == SITE_SURFACE
        return surf
    return None


def compute_state_orbital_character(
    evecs: np.ndarray,
    stencil: Any,
    *,
    lattice: str = "auto",
) -> List[Dict[str, float]]:
    """Compute sublattice- and orbital-resolved probability weights for each eigenstate.

    Parameters
    ----------
    evecs : np.ndarray
        Eigenvector(s) of shape ``(dim,)`` or ``(dim, n_states)`` in ``kane3d``
        column convention.
    stencil : Any
        Matrix-free tight-binding stencil exposing ``orbitals``, ``n_orb``,
        ``spin``, ``n_prim``, and ``n_atoms``.
    lattice : str, default 'auto'
        Crystal lattice family (``'auto'``, ``'zincblende'``, ``'rocksalt'``,
        or ``'perovskite'``).

    Returns
    -------
    list[dict[str, float]]
        One dictionary per eigenstate containing ``anion_s``, ``anion_p``,
        ``anion_d``, ``anion_s_star``, ``anion_total``, ``cation_s``,
        ``cation_p``, ``cation_d``, ``cation_s_star``, ``cation_total``, and
        ``surface_weight``.
    """
    lat = _normalize_band_edge_lattice(stencil, lattice)
    arr = np.asarray(evecs)
    if arr.ndim == 1:
        cols = arr[:, None]
    elif arr.ndim == 2:
        cols = arr
    else:
        raise ValueError(f"evecs must be 1D or 2D (dim, n_states), got shape {arr.shape}.")

    dim, n_states = int(cols.shape[0]), int(cols.shape[1])
    n_orb = int(getattr(stencil, "n_orb", 1))
    spin_deg = int(getattr(stencil, "spin", 2))
    local_dim = int(getattr(stencil, "local_dim", n_orb * spin_deg))
    n_atoms = int(getattr(stencil, "n_atoms", dim // max(1, local_dim)))
    n_prim = int(getattr(stencil, "n_prim", max(1, n_atoms // 2)))
    n_sub = max(1, n_atoms // max(1, n_prim))

    orbitals = tuple(str(o).strip().lower() for o in getattr(stencil, "orbitals", ()))
    idx_s = [i for i, o in enumerate(orbitals) if o == "s"]
    idx_s_star = [i for i, o in enumerate(orbitals) if o in ("s*", "s_star", "se")]
    idx_p = [i for i, o in enumerate(orbitals) if o in ("px", "py", "pz")]
    idx_d = [i for i, o in enumerate(orbitals) if o in ("dxy", "dyz", "dxz", "dx2-y2", "dz2", "d3z2-r2")]

    surf_mask = _extract_surface_atom_mask(stencil)
    if surf_mask is not None and surf_mask.size != n_prim * n_sub:
        surf_mask = None

    # Perovskite 4-site layout: default sublattice 0 = B cation, sublattices 1..3 = X anions
    if lat == "perovskite" and n_sub == 4:
        cat_subs = [int(getattr(stencil, "cation_sublattice_index", 0))]
        an_subs = [s for s in range(4) if s not in cat_subs]
    else:
        an_subs = [0]
        cat_subs = [1] if n_sub >= 2 else []

    prim_slab = max(1, _DEFAULT_CPU_DOT_ELEMS // max(1, n_sub * local_dim))
    out: List[Dict[str, float]] = []

    for k in range(n_states):
        v = cols[:, k]
        p_sub_orb = np.zeros((n_sub, n_orb), dtype=np.float64)
        p_surf = 0.0
        v_view = v.reshape(n_prim, n_sub, n_orb, spin_deg)
        for s in range(0, n_prim, prim_slab):
            e = min(s + prim_slab, n_prim)
            blk = v_view[s:e].astype(np.complex128, copy=False)
            p_blk = blk.real * blk.real + blk.imag * blk.imag  # (c, n_sub, n_orb, spin)
            p_sub_orb += np.sum(p_blk, axis=(0, 3))
            if surf_mask is not None:
                p_atom_blk = np.sum(p_blk, axis=(2, 3))  # (c, n_sub)
                p_surf += float(np.sum(p_atom_blk[surf_mask[s:e]]))

        tot = float(np.sum(p_sub_orb))
        inv_tot = (1.0 / tot) if tot > 0.0 else 0.0
        p_sub_orb *= inv_tot
        surf_wt = p_surf * inv_tot

        an_orb = np.sum(p_sub_orb[an_subs], axis=0) if an_subs else np.zeros(n_orb, dtype=np.float64)
        cat_orb = np.sum(p_sub_orb[cat_subs], axis=0) if cat_subs else np.zeros(n_orb, dtype=np.float64)

        out.append(
            {
                "anion_s": float(np.sum(an_orb[idx_s])) if idx_s else 0.0,
                "anion_p": float(np.sum(an_orb[idx_p])) if idx_p else 0.0,
                "anion_d": float(np.sum(an_orb[idx_d])) if idx_d else 0.0,
                "anion_s_star": float(np.sum(an_orb[idx_s_star])) if idx_s_star else 0.0,
                "anion_total": float(np.sum(an_orb)),
                "cation_s": float(np.sum(cat_orb[idx_s])) if idx_s else 0.0,
                "cation_p": float(np.sum(cat_orb[idx_p])) if idx_p else 0.0,
                "cation_d": float(np.sum(cat_orb[idx_d])) if idx_d else 0.0,
                "cation_s_star": float(np.sum(cat_orb[idx_s_star])) if idx_s_star else 0.0,
                "cation_total": float(np.sum(cat_orb)),
                "surface_weight": float(surf_wt),
            }
        )
    return out


def _classify_orbital_band_role(
    char: Dict[str, float],
    *,
    lattice: str,
    is_inverted: bool,
) -> str:
    """Classify a single eigenstate's orbital character as 'valence', 'conduction', or 'ambiguous'."""
    an_p = char["anion_p"]
    an_tot = char["anion_total"]
    cat_s = char["cation_s"]
    cat_p = char["cation_p"]
    cat_tot = char["cation_total"]

    if lattice == "zincblende":
        if is_inverted:
            # Inverted ZB (HgTe, HgSe): 1S_h is Te/Se-p dominated (>50%) with small Hg_s (<25%);
            # 1S_e has strong Hg_s (>25%) or dominant cation s+p conduction hybridization.
            if an_p > 0.50 and cat_s < 0.25:
                return "valence"
            if cat_s > 0.25 or (an_p < 0.45 and cat_tot > 0.40):
                return "conduction"
            return "ambiguous"
        # Normal direct-gap ZB (CdSe, CdTe, InAs, GaAs, ZnSe, ZnS)
        if an_p > 0.45 and cat_s < 0.25:
            return "valence"
        if cat_s > 0.20 or (cat_tot > 0.45 and an_p < 0.50):
            return "conduction"
        return "ambiguous"

    if lattice == "rocksalt":
        # IV-VI rocksalt (PbS, PbSe, PbTe): L6+ VBM is anion-p dominated, L6- CBM is Pb-p dominated
        if an_tot > 0.50 and cat_p < 0.45:
            return "valence"
        if cat_tot > 0.45 and an_tot < 0.50:
            return "conduction"
        return "ambiguous"

    # Perovskite BX3 (CsPbX3): R-point VBM is X-p + Pb-s antibonding, CBM is Pb-p dominated
    if (an_p + cat_s) > 0.55 and cat_p < 0.35:
        return "valence"
    if cat_p > 0.45:
        return "conduction"
    return "ambiguous"


def verify_interband_edges(
    evals: np.ndarray,
    evecs: np.ndarray,
    stencil: Any,
    *,
    lattice: str = "auto",
    is_inverted: Optional[bool] = None,
    vbm_idx: Optional[int] = None,
    cbm_idx: Optional[int] = None,
    min_vbm_anion_p: float = 0.50,
    max_vbm_cation_s: float = 0.25,
    min_cbm_cation_s: float = 0.25,
) -> Dict[str, Any]:
    """Verify that candidate VBM and CBM eigenstates form a genuine interband transition.

    Computes exact anion/cation ``s/p/d`` orbital weights on the candidate VBM
    and CBM states and explicitly rejects intraband misidentifications such as
    the ``HgTe`` ``1S_e -> 1P_e`` trap (where the candidate ``"VBM"`` carries
    ``~60-70%`` ``Hg s`` weight instead of ``>50%`` ``Te p`` weight).

    Parameters
    ----------
    evals : np.ndarray
        Candidate eigenenergies of shape ``(n_states,)``.
    evecs : np.ndarray
        Corresponding eigenvectors of shape ``(dim, n_states)``.
    stencil : Any
        Matrix-free tight-binding stencil.
    lattice : str, default 'auto'
        Crystal lattice family (``'auto'``, ``'zincblende'``, ``'rocksalt'``,
        or ``'perovskite'``).
    is_inverted : bool, optional
        Whether the zincblende core is inverted (e.g. ``HgTe``, ``HgSe``).
        Auto-detected from ``stencil`` when None.
    vbm_idx, cbm_idx : int, optional
        Explicit indices into ``evals`` / ``evecs`` for the candidate VBM and
        CBM states. When None, uses ``(0, 1)`` for a 2-state pair or splits
        across the largest energy gap in ``evals``.
    min_vbm_anion_p : float, default 0.50
        Minimum anion-``p`` weight required on inverted-ZB VBM (``1S_h``).
    max_vbm_cation_s : float, default 0.25
        Maximum cation-``s`` weight allowed on ZB VBM (``1S_h``).
    min_cbm_cation_s : float, default 0.25
        Minimum cation-``s`` weight expected on ZB CBM (``1S_e``).

    Returns
    -------
    dict[str, Any]
        Verification report containing ``valid``, ``reason``, ``lattice``,
        ``is_inverted``, ``vbm_idx``, ``cbm_idx``, ``vbm_eV``, ``cbm_eV``,
        ``gap_eV``, ``vbm_character``, ``cbm_character``, ``vbm_role``,
        ``cbm_role``, and ``state_characters``.
    """
    lat = _normalize_band_edge_lattice(stencil, lattice)
    inv = _infer_is_inverted_zb(stencil, lat, is_inverted=is_inverted)
    ev = np.asarray(evals, dtype=np.float64).reshape(-1)
    vecs = np.asarray(evecs)
    if vecs.ndim == 1:
        vecs = vecs[:, None]
    if ev.size < 2 or vecs.shape[1] != ev.size:
        raise ValueError(
            f"verify_interband_edges requires >= 2 matching eigenpairs; got evals={ev.shape}, evecs={vecs.shape}."
        )

    order = np.argsort(ev)
    ev_s = ev[order]
    vecs_s = vecs[:, order]
    chars = compute_state_orbital_character(vecs_s, stencil, lattice=lat)

    if vbm_idx is None or cbm_idx is None:
        if ev_s.size == 2:
            iv, ic = 0, 1
        else:
            gaps = np.diff(ev_s)
            iv = int(np.argmax(gaps))
            ic = iv + 1
    else:
        # Map caller indices into sorted positions
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(ev.size)
        iv = int(inv_order[int(vbm_idx)])
        ic = int(inv_order[int(cbm_idx)])

    e_v = float(ev_s[iv])
    e_c = float(ev_s[ic])
    gap = e_c - e_v
    cv = chars[iv]
    cc = chars[ic]

    # Average character over degenerate Kramers partner (within 1e-3 eV) when available
    v_deg = [i for i in range(ev_s.size) if abs(float(ev_s[i]) - e_v) <= 1e-3]
    c_deg = [i for i in range(ev_s.size) if abs(float(ev_s[i]) - e_c) <= 1e-3]
    cv_avg = {k: float(np.mean([chars[i][k] for i in v_deg])) for k in cv}
    cc_avg = {k: float(np.mean([chars[i][k] for i in c_deg])) for k in cc}

    v_role = _classify_orbital_band_role(cv_avg, lattice=lat, is_inverted=inv)
    c_role = _classify_orbital_band_role(cc_avg, lattice=lat, is_inverted=inv)

    valid = True
    reason = "verified_interband"

    if not (math.isfinite(e_v) and math.isfinite(e_c) and e_c > e_v):
        valid = False
        reason = "invalid_energy_ordering"
    elif lat == "zincblende":
        v_an_p_thr = float(min_vbm_anion_p) if inv else min(float(min_vbm_anion_p), 0.45)
        if cv_avg["cation_s"] > float(max_vbm_cation_s) or cv_avg["anion_p"] <= v_an_p_thr:
            valid = False
            reason = "intraband_cbm_as_vbm"
        elif inv:
            # Inverted ZB CBM (1S_e) must carry strong Hg_s (>25%) or clear mixed conduction character
            cbm_ok = (cc_avg["cation_s"] > float(min_cbm_cation_s)) or (
                cc_avg["cation_s"] >= 0.18
                and cc_avg["anion_p"] < 0.72
                and (cc_avg["cation_total"] > cv_avg["cation_total"] + 0.12)
            )
            if not cbm_ok:
                valid = False
                reason = "intraband_vbm_as_cbm"
        else:
            cbm_ok = (cc_avg["cation_s"] > min(float(min_cbm_cation_s), 0.20)) or (
                cc_avg["cation_total"] > 0.40 and cc_avg["anion_p"] < 0.55
            )
            if not cbm_ok:
                valid = False
                reason = "intraband_vbm_as_cbm"
    elif lat == "rocksalt":
        if cv_avg["anion_total"] <= 0.50:
            valid = False
            reason = "intraband_cbm_as_vbm"
        elif cc_avg["cation_total"] <= 0.45:
            valid = False
            reason = "intraband_vbm_as_cbm"
    else:  # perovskite
        if (cv_avg["anion_p"] + cv_avg["cation_s"]) <= 0.55 or cv_avg["cation_p"] >= 0.35:
            valid = False
            reason = "intraband_cbm_as_vbm"
        elif cc_avg["cation_p"] <= 0.45:
            valid = False
            reason = "intraband_vbm_as_cbm"

    return {
        "valid": bool(valid),
        "reason": reason,
        "lattice": lat,
        "is_inverted": bool(inv),
        "vbm_idx": int(order[iv]),
        "cbm_idx": int(order[ic]),
        "vbm_eV": e_v,
        "cbm_eV": e_c,
        "gap_eV": float(gap),
        "vbm_character": cv_avg,
        "cbm_character": cc_avg,
        "vbm_role": v_role,
        "cbm_role": c_role,
        "state_characters": chars,
    }


def _kpm_idos_analytical(
    moments: np.ndarray,
    e_grid: np.ndarray,
    a_scale: float,
    b_shift: float,
    n_active_dofs: int,
) -> np.ndarray:
    """Exact analytical Jackson-damped Chebyshev integrated DOS (IDOS) from KPM moments."""
    mu = np.asarray(moments, dtype=np.complex128).real.astype(np.float64, copy=False)
    g = jackson_kernel(mu.size)
    x = np.clip((np.asarray(e_grid, dtype=np.float64) - float(b_shift)) / float(a_scale), -1.0, 1.0)
    theta = np.arccos(x)
    out = (1.0 - theta / math.pi) * (g[0] * mu[0])
    if mu.size > 1:
        n = np.arange(1, mu.size, dtype=np.float64)
        c = (2.0 / math.pi) * g[1:] * mu[1:] / n
        for s in range(0, theta.size, 512):
            e = min(s + 512, theta.size)
            out[s:e] -= np.sin(np.outer(theta[s:e], n)) @ c
    return np.clip(out, 0.0, 1.0) * float(n_active_dofs)


def find_qd_band_edges_stoichiometric(
    stencil: MatrixFreeStencilProtocol,
    *,
    lattice: str = "auto",
    e_vbm_bulk: Optional[float] = None,
    e_cbm_bulk: Optional[float] = None,
    is_inverted: Optional[bool] = None,
    backend: str = "auto",
    dtype: str = "c64",
    ritz_dtype: str = "c128",
    bounds: Optional[Tuple[float, float]] = None,
    subspace_dim: int = 16,
    max_outer_iters: int = 8,
    tol: float = 1e-6,
    kramers_tol: float = 1e-5,
    kpm_moments: int = 512,
    kpm_random: int = 6,
    compute_dipoles: bool = True,
    compute_ipr: bool = True,
    initial_e_mid_eV: Optional[float] = None,
    vram_budget_gib: Optional[float] = None,
    seed: int = 1729,
) -> Dict[str, Any]:
    """Compute exact stoichiometric interband VBM/CBM edges with orbital-character certification.

    Eliminates the ``argmin(dos)`` intraband trap (e.g. ``HgTe`` ``1S_e -> 1P_e``)
    by combining:
    1. Exact stoichiometric occupied spin-orbital counting ``n_occ`` via
       :func:`stoichiometric_electron_count` (``8*N_anion`` for bipolar ZB,
       ``8*N_anion + 2*N_cation`` for IV-VI rocksalt and ``BX_3`` perovskites)
       mapped onto exact analytical Jackson-KPM IDOS.
    2. Tightly bracketed two-edge ``solve_chebfd`` diagonalization with TRIM
       Kramers boundary-doublet guarding, adaptive Chebyshev degree boost, and
       ``complex128`` Rayleigh-Ritz polishing.
    3. Mandatory orbital-character certification via :func:`verify_interband_edges`
       with automatic downward/upward window shifting whenever a candidate VBM
       exhibits conduction-band character (e.g. ``Hg_s > 25%``) or a candidate
       CBM exhibits valence-band character.
    """
    t0_total = time.perf_counter()
    lat = _normalize_band_edge_lattice(stencil, lattice)
    inv = _infer_is_inverted_zb(stencil, lat, is_inverted=is_inverted)
    n_occ, count_meta = stoichiometric_electron_count(stencil, lattice=lat, return_details=True)

    resolved_backend, _ = _resolve_backend(backend, stencil)
    if bounds is None:
        eff_bounds = estimate_spectral_bounds_lanczos(
            stencil,
            n_steps=48,
            safety_pad_frac=0.04,
            backend=resolved_backend,
            dtype=dtype,
            seed=int(seed),
        )
    else:
        _, _, eff_bounds = _resolve_spectral_bounds(stencil, bounds, bounds_eps=0.005)
    a_sc = 0.5 * (eff_bounds[1] - eff_bounds[0])

    # 1. Exact analytical Chebyshev IDOS bracket around stoichiometric n_occ
    e_grid = np.linspace(eff_bounds[0], eff_bounds[1], 4096, dtype=np.float64)
    n_act_dofs = int(getattr(stencil, "n_active_dofs", stencil.dimension))
    kpm = compute_kpm_dos(
        stencil,
        n_moments=int(kpm_moments),
        n_random=int(kpm_random),
        e_grid=e_grid,
        bounds=eff_bounds,
        backend=resolved_backend,
        dtype=dtype,
        seed=int(seed),
    )
    dos = np.maximum(0.0, kpm.dos_normalized)
    idos = _kpm_idos_analytical(kpm.moments, e_grid, kpm.a_scale, kpm.b_shift, n_act_dofs)

    # Stochastic KPM trace uncertainty window around exact n_occ
    n_tol = max(24.0, 0.035 * float(n_act_dofs) / math.sqrt(max(1, int(kpm_random))))
    stoich_mask = np.abs(idos - float(n_occ)) <= n_tol
    if e_vbm_bulk is not None and e_cbm_bulk is not None:
        bulk_lo = min(float(e_vbm_bulk), float(e_cbm_bulk)) - 1.8
        bulk_hi = max(float(e_vbm_bulk), float(e_cbm_bulk)) + 2.8
        comb = stoich_mask & (e_grid >= bulk_lo) & (e_grid <= bulk_hi)
        if np.any(comb):
            stoich_mask = comb

    sel = np.flatnonzero(stoich_mask)
    if sel.size == 0:
        i_occ = int(np.clip(np.searchsorted(idos, float(n_occ)), 0, e_grid.size - 1))
        sel = np.flatnonzero(np.abs(e_grid - float(e_grid[i_occ])) <= 1.2)
        if sel.size == 0:
            sel = np.array([i_occ], dtype=np.intp)

    if initial_e_mid_eV is not None:
        e_mid = float(initial_e_mid_eV)
        i_mid = int(np.argmin(np.abs(e_grid - e_mid)))
    elif inv:
        # For inverted ZB (HgTe/HgSe), heavy-hole/light-electron DOS asymmetry shifts
        # argmin(dos) by ~1*kpm_res rightward into the sparse 1S_e->1P_e intraband gap.
        # Walk left from the KPM minimum toward the heavy-hole valence cliff until
        # dos rises to ~3x dos_min (capped at 1.5*kpm_res), landing cleanly inside
        # the true 1S_h->1S_e interband gap!
        i_min = int(sel[int(np.argmin(dos[sel]))])
        d_min = max(float(dos[i_min]), 1e-12)
        kpm_res_eV = math.pi * float(kpm.a_scale) / max(1, int(kpm_moments))
        e_floor = max(float(e_grid[sel[0]]), float(e_grid[i_min]) - 1.5 * kpm_res_eV)
        i_mid = i_min
        while i_mid > int(sel[0]) and float(e_grid[i_mid - 1]) >= e_floor and float(dos[i_mid - 1]) <= 3.0 * d_min:
            i_mid -= 1
        e_mid = float(e_grid[i_mid])
    else:
        i_mid = int(sel[int(np.argmin(dos[sel]))])
        e_mid = float(e_grid[i_mid])

    n_mid = float(idos[i_mid])

    # Estimate initial VBM and CBM edge positions from IDOS departure from plateau
    i_v_edge = i_mid
    while i_v_edge > 0 and (n_mid - float(idos[i_v_edge])) < 0.45:
        i_v_edge -= 1
    i_v_lo = i_v_edge
    while i_v_lo > 0 and (n_mid - float(idos[i_v_lo])) < 6.0:
        i_v_lo -= 1
    i_c_edge = i_mid
    while i_c_edge < e_grid.size - 1 and (float(idos[i_c_edge]) - n_mid) < 0.45:
        i_c_edge += 1
    i_c_hi = i_c_edge
    while i_c_hi < e_grid.size - 1 and (float(idos[i_c_hi]) - n_mid) < 6.0:
        i_c_hi += 1

    e_v_est = float(e_grid[i_v_edge])
    e_c_est = float(e_grid[i_c_edge])
    v_hi_init = min(e_mid, e_v_est + 0.14)
    v_lo_init = min(max(float(e_grid[i_v_lo]), e_v_est - 0.30), e_v_est - 0.14)
    c_lo_init = max(e_mid, e_c_est - 0.14)
    c_hi_init = max(min(float(e_grid[i_c_hi]), e_c_est + 0.30), e_c_est + 0.18)

    def _solve_edge(e_lo_in: float, e_hi_in: float, side: str, *, hard_cap: Optional[float] = None) -> ChebFDResult:
        lo, hi = float(e_lo_in), float(e_hi_in)
        if lo >= hi:
            if side == "v":
                lo = hi - 0.18
            else:
                hi = lo + 0.18
        best: Optional[ChebFDResult] = None
        warm_basis: Optional[np.ndarray] = None
        for attempt in range(7):
            width = max(0.02, hi - lo)
            if attempt == 0:
                deg_init = int(min(1400, max(240, math.ceil(3.5 * math.pi * a_sc / max(width, 0.12)))))
            else:
                deg_init = int(min(2600, max(360, math.ceil(4.5 * math.pi * a_sc / max(width, 0.06)))))
            r = solve_chebfd(
                stencil,
                (lo, hi),
                subspace_dim=int(subspace_dim),
                poly_degree=deg_init,
                damping="lanczos",
                max_outer_iters=int(max_outer_iters),
                tol=float(tol),
                kramers_tol=float(kramers_tol),
                enforce_trim_kramers=True,
                adaptive_degree=True,
                polish_c128=True,
                early_stop_on_saturation=(attempt < 6),
                init_basis=warm_basis,
                bounds=eff_bounds,
                backend=resolved_backend,
                filter_dtype=dtype,
                ritz_dtype=ritz_dtype,
                compute_dipoles=False,
                compute_ipr=bool(compute_ipr),
                vram_budget_gib=vram_budget_gib,
                seed=int(seed) + attempt * 17,
            )
            best = r
            n_in = int(r.n_states)
            if n_in == 0:
                warm_basis = None
                step_w = max(0.26, min(0.45, 1.25 * width))
                if side == "v":
                    hi_shift = lo + 0.04
                    hi = min(hard_cap, hi_shift) if hard_cap is not None else hi_shift
                    lo = hi - step_w
                else:
                    lo_shift = hi - 0.04
                    lo = max(hard_cap, lo_shift) if hard_cap is not None else lo_shift
                    hi = lo + step_w
                continue

            edge_res = float(r.residuals[-1] if side == "v" else r.residuals[0])
            edge_ok = r.converged and r.window_complete and (edge_res <= float(tol)) and (
                (not r.is_trim_k_point) or (n_in % 2 == 0 and r.kramers_max_splitting_eV <= float(kramers_tol))
            )
            if edge_ok:
                return r

            # Zoom tightly around the band edge, shrinking aggressively when saturated (e.g.
            # dense 16-fold L+Sigma valence states in large PbTe QDs/QDSLs) so subspace_dim
            # always has generous buffer vectors beyond the target band-edge multiplet.
            saturated = (n_in >= max(6, int(subspace_dim) - 2)) or (not r.window_complete)
            if side == "v":
                e_edge = float(r.energies[-1])
                if saturated:
                    lo_new = e_edge - min(0.035, max(0.008, 0.20 * max(e_edge - lo, 0.02)))
                elif n_in > 4:
                    k_keep = 4 if (n_in >= 5 and (e_edge - float(r.energies[-4])) < 0.015) else 2
                    k_keep = min(k_keep, n_in - 1)
                    e_keep_lo = float(r.energies[-k_keep])
                    e_below = float(r.energies[-k_keep - 1])
                    if (e_keep_lo - e_below) > 2e-3:
                        lo_new = 0.5 * (e_keep_lo + e_below)
                    else:
                        lo_new = e_edge - max(0.010, 0.30 * max(e_edge - lo, 0.025))
                else:
                    span = max(0.012, 0.45 * max(e_edge - lo, 0.025))
                    lo_new = e_edge - span
                lo = max(lo + 1e-4, min(lo_new, e_edge - 0.006))
                hi_new = e_edge + (0.045 if saturated else 0.09)
                hi = min(hard_cap, hi_new) if hard_cap is not None else min(hi, hi_new)
                if hi <= e_edge + 0.005:
                    hi = min(hard_cap, e_edge + 0.04) if hard_cap is not None else (e_edge + 0.04)
                # Warm-start next attempt with refined edge vectors inside [lo - 0.02, hi]
                keep_w = np.flatnonzero(r.energies >= lo - 0.02)
                if keep_w.size > 0:
                    warm_basis = r.eigenvectors[:, keep_w[-min(keep_w.size, max(2, int(subspace_dim) - 4)) :]]
                else:
                    warm_basis = None
            else:
                e_edge = float(r.energies[0])
                if saturated:
                    hi_new = e_edge + min(0.035, max(0.008, 0.20 * max(hi - e_edge, 0.02)))
                elif n_in > 4:
                    k_keep = 4 if (n_in >= 5 and (float(r.energies[3]) - e_edge) < 0.015) else 2
                    k_keep = min(k_keep, n_in - 1)
                    e_keep_hi = float(r.energies[k_keep - 1])
                    e_above = float(r.energies[k_keep])
                    if (e_above - e_keep_hi) > 2e-3:
                        hi_new = 0.5 * (e_keep_hi + e_above)
                    else:
                        hi_new = e_edge + max(0.010, 0.30 * max(hi - e_edge, 0.025))
                else:
                    span = max(0.012, 0.45 * max(hi - e_edge, 0.025))
                    hi_new = e_edge + span
                hi = min(hi - 1e-4, max(hi_new, e_edge + 0.006))
                lo_new = e_edge - (0.045 if saturated else 0.09)
                lo = max(hard_cap, lo_new) if hard_cap is not None else max(lo, lo_new)
                if lo >= e_edge - 0.005:
                    lo = max(hard_cap, e_edge - 0.04) if hard_cap is not None else (e_edge - 0.04)
                keep_w = np.flatnonzero(r.energies <= hi + 0.02)
                if keep_w.size > 0:
                    warm_basis = r.eigenvectors[:, keep_w[: min(keep_w.size, max(2, int(subspace_dim) - 4))]]
                else:
                    warm_basis = None
        assert best is not None
        return best

    def _split_pool_by_character(
        r_pool: ChebFDResult,
    ) -> Optional[Tuple[int, int, Dict[str, Any]]]:
        """If a single ChebFDResult spans both valence and conduction states, return (iv, ic, ver)."""
        if r_pool.n_states < 2:
            return None
        chars = compute_state_orbital_character(r_pool.eigenvectors, stencil, lattice=lat)
        roles = [_classify_orbital_band_role(ch, lattice=lat, is_inverted=inv) for ch in chars]
        val_indices = [i for i, role in enumerate(roles) if role == "valence"]
        cond_indices = [i for i, role in enumerate(roles) if role == "conduction"]
        if not val_indices or not cond_indices:
            return None
        iv_best = max(val_indices)
        cond_above = [i for i in cond_indices if i > iv_best and float(r_pool.energies[i]) > float(r_pool.energies[iv_best]) + 1e-4]
        if not cond_above:
            return None
        ic_best = min(cond_above)
        ver = verify_interband_edges(
            r_pool.energies[[iv_best, ic_best]],
            r_pool.eigenvectors[:, [iv_best, ic_best]],
            stencil,
            lattice=lat,
            is_inverted=inv,
            vbm_idx=0,
            cbm_idx=1,
        )
        if ver["valid"]:
            return iv_best, ic_best, ver
        return None

    def _kpm_bracket_below(cap_e: float) -> Tuple[float, float]:
        """Use KPM IDOS to jump cleanly across an empty gap below ``cap_e`` to the valence edge."""
        i_cap = int(np.argmin(np.abs(e_grid - float(cap_e))))
        n_cap = float(idos[i_cap])
        i_v = i_cap
        while i_v > 0 and (n_cap - float(idos[i_v])) < 1.2:
            i_v -= 1
        i_lo = i_v
        while i_lo > 0 and (n_cap - float(idos[i_lo])) < 8.0:
            i_lo -= 1
        ev_b = float(e_grid[i_v])
        hi_b = min(float(cap_e), ev_b + 0.14)
        lo_b = min(max(float(e_grid[i_lo]), ev_b - 0.30), ev_b - 0.14)
        return lo_b, hi_b

    def _kpm_bracket_above(floor_e: float) -> Tuple[float, float]:
        """Use KPM IDOS to jump cleanly across an empty gap above ``floor_e`` to the conduction edge."""
        i_fl = int(np.argmin(np.abs(e_grid - float(floor_e))))
        n_fl = float(idos[i_fl])
        i_c = i_fl
        while i_c < e_grid.size - 1 and (float(idos[i_c]) - n_fl) < 1.2:
            i_c += 1
        i_hi = i_c
        while i_hi < e_grid.size - 1 and (float(idos[i_hi]) - n_fl) < 8.0:
            i_hi += 1
        ec_a = float(e_grid[i_c])
        lo_a = max(float(floor_e), ec_a - 0.14)
        hi_a = max(min(float(e_grid[i_hi]), ec_a + 0.30), ec_a + 0.18)
        return lo_a, hi_a

    # 2. Solve initial VBM window FIRST & check orbital character before solving CBM
    #    (avoids wasting a full ChebFD solve on 1P_e if initial_e_mid_eV landed in 1S_e->1P_e!)
    res_v = _solve_edge(v_lo_init, v_hi_init, "v", hard_cap=e_mid)
    res_c: Optional[ChebFDResult] = None

    intraband_trap_rejected = False
    window_shifts = 0
    ver_report: Optional[Dict[str, Any]] = None
    v_state_idx: Optional[int] = None
    c_state_idx: Optional[int] = None

    # Early check on res_v before spending compute on res_c
    split_v0 = _split_pool_by_character(res_v)
    if split_v0 is not None:
        v_state_idx, c_state_idx, ver_report = split_v0
        res_c = res_v
    elif res_v.n_states > 0:
        v_top_char = compute_state_orbital_character(res_v.eigenvectors[:, -1], stencil, lattice=lat)[0]
        v_top_role = _classify_orbital_band_role(v_top_char, lattice=lat, is_inverted=inv)
        if v_top_role == "conduction":
            # Immediate intraband trap rejection (e.g. candidate VBM is 1S_e with >25% Hg_s):
            # promote res_v straight to CBM and jump via KPM IDOS to the true valence band edge!
            intraband_trap_rejected = True
            window_shifts += 1
            res_c = res_v
            cap_v = float(res_v.energies[0]) - 0.005
            lo_b, hi_b = _kpm_bracket_below(cap_v)
            res_v = _solve_edge(lo_b, hi_b, "v", hard_cap=cap_v)

    if res_c is None:
        floor_c0 = max(c_lo_init, float(res_v.energies[-1]) + 0.005) if res_v.n_states > 0 else c_lo_init
        hi_c0 = max(c_hi_init, floor_c0 + 0.22)
        res_c = _solve_edge(floor_c0, hi_c0, "c", hard_cap=floor_c0)

    for _shift_step in range(5):
        if ver_report is not None and ver_report["valid"]:
            break
        # First check if either window alone already cleanly brackets the valence->conduction edge
        split_v = _split_pool_by_character(res_v)
        if split_v is not None:
            iv_s, ic_s, ver_s = split_v
            v_state_idx, c_state_idx = iv_s, ic_s
            res_c = res_v
            ver_report = ver_s
            break

        split_c = _split_pool_by_character(res_c)
        if split_c is not None:
            iv_s, ic_s, ver_s = split_c
            v_state_idx, c_state_idx = iv_s, ic_s
            res_v = res_c
            ver_report = ver_s
            break

        if res_v.n_states == 0:
            new_hi = float(res_c.energies[0]) - 0.008 if res_c.n_states > 0 else e_mid
            lo_b, hi_b = _kpm_bracket_below(new_hi)
            res_v = _solve_edge(lo_b, hi_b, "v", hard_cap=new_hi)
            window_shifts += 1
            continue
        if res_c.n_states == 0:
            new_lo = float(res_v.energies[-1]) + 0.008
            lo_a, hi_a = _kpm_bracket_above(new_lo)
            res_c = _solve_edge(lo_a, hi_a, "c", hard_cap=new_lo)
            window_shifts += 1
            continue

        cand_evals = np.array([float(res_v.energies[-1]), float(res_c.energies[0])], dtype=np.float64)
        cand_evecs = np.column_stack([res_v.eigenvectors[:, -1], res_c.eigenvectors[:, 0]])
        ver_report = verify_interband_edges(
            cand_evals, cand_evecs, stencil, lattice=lat, is_inverted=inv, vbm_idx=0, cbm_idx=1
        )
        if ver_report["valid"]:
            v_state_idx = res_v.n_states - 1
            c_state_idx = 0
            break

        window_shifts += 1
        if ver_report["reason"] == "intraband_cbm_as_vbm":
            intraband_trap_rejected = True
            e_lowest_cond = float(res_v.energies[0])
            res_c = res_v
            cap_v = e_lowest_cond - 0.005
            lo_b, hi_b = _kpm_bracket_below(cap_v)
            res_v = _solve_edge(lo_b, hi_b, "v", hard_cap=cap_v)
        elif ver_report["reason"] == "intraband_vbm_as_cbm":
            intraband_trap_rejected = True
            e_highest_val = float(res_c.energies[-1])
            res_v = res_c
            floor_c = e_highest_val + 0.005
            lo_a, hi_a = _kpm_bracket_above(floor_c)
            res_c = _solve_edge(lo_a, hi_a, "c", hard_cap=floor_c)
        else:
            break

    elapsed_total = time.perf_counter() - t0_total

    # 3. Assemble final certified energies, residuals, Kramers, surface weights, IPR, and dipoles
    has_pair = (res_v.n_states > 0) and (res_c.n_states > 0)
    if has_pair:
        iv = (res_v.n_states - 1) if v_state_idx is None else int(v_state_idx)
        ic = 0 if c_state_idx is None else int(c_state_idx)
        vbm = float(res_v.energies[iv])
        cbm = float(res_c.energies[ic])
        eg = float(cbm - vbm)
        v_vec = res_v.eigenvectors[:, iv]
        c_vec = res_c.eigenvectors[:, ic]
        if ver_report is None:
            ver_report = verify_interband_edges(
                np.array([vbm, cbm], dtype=np.float64),
                np.column_stack([v_vec, c_vec]),
                stencil,
                lattice=lat,
                is_inverted=inv,
                vbm_idx=0,
                cbm_idx=1,
            )

        res_max = float(max(float(res_v.residuals[iv]), float(res_c.residuals[ic])))
        # Compute Kramers splitting strictly on the selected edge states (and their windows)
        same_win = res_v is res_c
        if same_win:
            n_states_found = int(res_v.n_states)
            kram_max = float(res_v.kramers_max_splitting_eV)
            all_conv = bool(res_v.converged)
            all_cert = bool(res_v.window_certified)
        else:
            n_states_found = int(res_v.n_states + res_c.n_states)
            kram_max = float(max(res_v.kramers_max_splitting_eV, res_c.kramers_max_splitting_eV))
            all_conv = bool(res_v.converged and res_c.converged)
            all_cert = bool(res_v.window_certified and res_c.window_certified)

        dip_sum = 0.0
        if compute_dipoles:
            gap_cap_v = min(0.02, 0.25 * max(eg, 1e-3))
            gap_cap_c = min(0.04, 0.25 * max(eg, 1e-3))
            v_near = [i for i in range(iv + 1) if abs(float(res_v.energies[i]) - vbm) <= gap_cap_v]
            c_near = [i for i in range(ic, res_c.n_states) if abs(float(res_c.energies[i]) - cbm) <= gap_cap_c]
            for ax in (0, 1, 2):
                for ic_k in c_near:
                    vc_op = apply_velocity_matvec(stencil, res_c.eigenvectors[:, int(ic_k)], axis=ax, is_gpu=False)
                    for iv_k in v_near:
                        dip_sum += float(abs(_host_vdot_c128(res_v.eigenvectors[:, int(iv_k)], vc_op)) ** 2)
            dip_sum /= 3.0

        neff_v = (
            float(res_v.participation_number_per_state[iv])
            if res_v.participation_number_per_state is not None
            else 0.0
        )
        neff_c = (
            float(res_c.participation_number_per_state[ic])
            if res_c.participation_number_per_state is not None
            else 0.0
        )
        v_char = ver_report["vbm_character"]
        c_char = ver_report["cbm_character"]
        surf_v = float(v_char["surface_weight"])
        surf_c = float(c_char["surface_weight"])
        interband_ok = bool(ver_report["valid"])
    else:
        vbm, cbm, eg = float("nan"), float("nan"), 0.0
        res_max, kram_max = float("nan"), float("nan")
        n_states_found = int(res_v.n_states + (0 if res_v is res_c else res_c.n_states))
        all_conv, all_cert, interband_ok = False, False, False
        dip_sum, neff_v, neff_c, surf_v, surf_c = 0.0, 0.0, 0.0, float("nan"), float("nan")
        v_char, c_char = {}, {}

    return {
        "vbm_eV": float(vbm) if math.isfinite(vbm) else None,
        "cbm_eV": float(cbm) if math.isfinite(cbm) else None,
        "gap_eV": float(eg) if math.isfinite(eg) else 0.0,
        "n_states_found": int(n_states_found),
        "n_occ_stoichiometric": int(n_occ),
        "stoichiometry_details": count_meta,
        "max_residual_eV": float(res_max),
        "kramers_eV": float(kram_max),
        "converged": bool(all_conv and interband_ok),
        "window_certified": bool(all_cert and interband_ok),
        "interband_verified": bool(interband_ok),
        "verification_reason": ver_report["reason"] if ver_report is not None else "no_states_found",
        "intraband_trap_rejected": bool(intraband_trap_rejected),
        "window_shifts": int(window_shifts),
        "vbm_character": v_char,
        "cbm_character": c_char,
        "surface_weight_vbm": round(surf_v, 6) if math.isfinite(surf_v) else None,
        "surface_weight_cbm": round(surf_c, 6) if math.isfinite(surf_c) else None,
        "dipole_1S_avg_eV2A2": round(dip_sum, 6),
        "neff_vbm_atoms": round(neff_v, 1),
        "neff_cbm_atoms": round(neff_c, 1),
        "solve_s": round(elapsed_total, 3),
        "peak_vram_gib": round(
            float(max(res_v.peak_vram_gb, res_c.peak_vram_gb)), 3
        ),
        "is_trim_k_point": bool(res_v.is_trim_k_point and res_c.is_trim_k_point),
        "dropped_boundary_states": int(
            res_v.dropped_boundary_states + (0 if res_v is res_c else res_c.dropped_boundary_states)
        ),
        "vbm_result": res_v,
        "cbm_result": res_c,
    }
