"""Chebyshev-Filtered Hutch++ Kubo-Greenwood / Kubo-Bastin Transport & Optics Engine.

Provides three matrix-free linear-scaling spectral trace engines for large-scale
atomistic tight-binding Hamiltonians (CPU and GPU):

1. **Adaptive ``hutchpp_trace``** (Meyer, Musco, Musco & Woodruff, SOSA 2021)
   with two-pass Modified Gram-Schmidt (MGS2) in ``complex128``/``float64``
   precision, rank-deficiency pruning, optional factored PSD Gram mode
   (``A = B^H B``), and a zero-selection-bias **Loop-2 Adaptive Fallback Guard**
   that detects flat full-rank spectra early from the pilot sketch and redirects
   the remaining budget to block-Hutchinson probes so broadband traces never
   suffer variance inflation.
2. **Linear-in-M Single-Shot Kubo-Bastin / Kubo-Greenwood DC Conductivity**
   (``compute_kubo_bastin_dc``) using the exact Gaussian square-root Hermitian
   PSD factorization:

   .. math::

       \\delta_\\eta(x) = \\frac{1}{\\sqrt{2\\pi}\\eta} e^{-x^2/(2\\eta^2)}
       = g_\\eta(x)^2, \\qquad
       g_\\eta(x) = (2\\pi\\eta^2)^{-1/4} e^{-x^2/(4\\eta^2)},

   so that ``A_PSD(E) = B(E)^H B(E)`` with ``B(E) = g_eta(E - H) M_alpha g_eta(E - H)``
   is **strictly Hermitian positive semi-definite**, has exact trace
   ``Tr[M_alpha delta_eta(E - H) M_alpha delta_eta(E - H)]``, requires strictly
   ``O(M)`` Hamiltonian matvecs (zero ``O(M^2)`` double-Chebyshev contraction),
   and has numerical rank bounded by the eigenstates within ``+-3*eta`` of ``E``.
3. **Band-Edge Hutch++ Optical Conductivity & Exact Lattice f-Sum Rule Verifier**
   (``compute_kubo_hutchpp_optical``, ``verify_optical_f_sum_rule``) evaluating
   ``Re[sigma_{alpha,alpha}(omega)]`` via ``B_opt(E, omega) = g_{eta_s}(E + hbar*omega - H)
   M_alpha g_{eta_s}(E - H)`` (``eta_s = eta / sqrt(2)`` matching single-delta
   optical transition broadening ``eta`` identically) and verifying exact
   conservation of the lattice optical ``f``-sum rule against the diamagnetic
   kinetic-energy operator ``D_{alpha,alpha} = -[r_alpha, [r_alpha, H]] = d^2H/dk_alpha^2``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import fft as sp_fft
from scipy import linalg as sp_linalg
from scipy.special import erfc

from kane3d.gpu_tb.chebfd_gpu import apply_velocity_matvec
from kane3d.gpu_tb.kpm_and_chefsi import (
    _DEFAULT_CPU_AXPY_ELEMS,
    _DEFAULT_GPU_SLAB_BYTES,
    MatrixFreeStencilProtocol,
    _estimate_spectral_bounds_lanczos_with_telemetry,
    _get_stencil_active_atom_mask,
    _gpu_axpy_real_inplace,
    _gpu_norm2_f64,
    _gpu_sync,
    _gpu_vdot_c128,
    _host_axpy_inplace,
    _host_norm2_f64,
    _host_vdot_c128,
    _resolve_backend,
    _resolve_complex_dtype,
    _resolve_spectral_bounds,
    _try_import_cupy,
    _zero_vacuum_vector_inplace,
)
from kane3d.gpu_tb.kubo_optical_gpu import (
    ALPHA_FROM_SIGMA_CM1,
    HBAR_EV_S,
    KB_EV_PER_K,
    SIGMA_PREFACTOR_S_M_EV_A,
    _apply_cheb_poly_real_inplace,
    _fermi_dirac_values,
    _infer_cell_volume_A3,
    _propagate_chebyshev_bessel_inplace,
    _reconstruct_sigma_from_corr,
    chebyshev_bessel_propagator_coeffs,
    fermi_dirac_chebyshev_coeffs,
)

__all__ = [
    "HutchPPTraceResult",
    "hutchpp_trace",
    "gaussian_chebyshev_coeffs",
    "KuboBastinDCResult",
    "exact_kubo_bastin_dc_dense",
    "compute_kubo_bastin_dc",
    "KuboHutchPPOpticalResult",
    "compute_kubo_hutchpp_optical",
    "OpticalFSumRuleResult",
    "verify_optical_f_sum_rule",
]

_SQRT2: float = math.sqrt(2.0)
_SQRT2PI: float = math.sqrt(2.0 * math.pi)
_AXIS_NAME_TO_IDX: Dict[str, int] = {"x": 0, "y": 1, "z": 2}
_AXIS_IDX_TO_NAME: Tuple[str, str, str] = ("x", "y", "z")


# ---------------------------------------------------------------------------
# Internal vector / masking / MGS2 linear algebra helpers (CPU & GPU)
# ---------------------------------------------------------------------------

def _normalize_axis(axis: Union[int, str]) -> Tuple[int, str]:
    if isinstance(axis, str):
        key = axis.strip().lower()
        if key in _AXIS_NAME_TO_IDX:
            return _AXIS_NAME_TO_IDX[key], key
        raise ValueError(f"Unknown Cartesian axis {axis!r}; expected 'x', 'y', 'z', or 0/1/2.")
    idx = int(axis)
    if idx not in (0, 1, 2):
        raise ValueError(f"Axis index must be 0, 1, or 2, got {axis!r}.")
    return idx, _AXIS_IDX_TO_NAME[idx]


def _prepare_active_dof_mask(
    active_mask: Optional[np.ndarray],
    dim: int,
) -> Optional[np.ndarray]:
    """Normalize an atom-level or DOF-level boolean active mask to shape ``(dim,)``."""
    if active_mask is None:
        return None
    raw = np.asarray(active_mask, dtype=bool).reshape(-1)
    if raw.size == dim:
        return np.ascontiguousarray(raw)
    if raw.size > 0 and (dim % raw.size == 0):
        local_dim = dim // raw.size
        return np.ascontiguousarray(np.repeat(raw, local_dim))
    raise ValueError(
        f"active_mask size {raw.size} does not match dim={dim} or divide dim evenly."
    )


def _apply_mask_inplace(
    vec: Any,
    *,
    is_gpu: bool,
    cp: Optional[Any],
    dof_mask_real: Optional[Any],
    zero_vacuum_inplace: Optional[Callable[[Any], None]],
) -> None:
    """Zero inactive vacuum entries on 1D vector ``vec`` in-place."""
    if zero_vacuum_inplace is not None:
        zero_vacuum_inplace(vec)
        return
    if dof_mask_real is None:
        return
    v1 = vec.reshape(-1)
    if is_gpu:
        assert cp is not None
        rdt = cp.float32 if v1.dtype == cp.complex64 else cp.float64
        vr = v1.view(rdt)
        vr[0::2] *= dof_mask_real
        vr[1::2] *= dof_mask_real
    else:
        v1.real *= dof_mask_real
        v1.imag *= dof_mask_real


def _gpu_axpy_complex_local(cp: Any, y: Any, alpha: complex, x: Any) -> None:
    """In-place ``y += alpha * x`` on GPU with bounded slabs."""
    if alpha == 0.0:
        return
    if alpha.imag == 0.0:
        _gpu_axpy_real_inplace(cp, y, float(alpha.real), x)
        return
    y1 = y.reshape(-1)
    x1 = x.reshape(-1)
    n = int(y1.size)
    rdt = cp.float32 if y1.dtype == cp.complex64 else cp.float64
    ar = rdt(alpha.real)
    ai = rdt(alpha.imag)
    slab = max(1, _DEFAULT_GPU_SLAB_BYTES // max(int(y1.dtype.itemsize), 8))
    aliased = (x1 is y1) or (
        hasattr(x1, "data")
        and hasattr(y1, "data")
        and hasattr(x1.data, "ptr")
        and hasattr(y1.data, "ptr")
        and int(x1.data.ptr) == int(y1.data.ptr)
    )
    for s in range(0, n, slab):
        e = min(s + slab, n)
        yr = y1[s:e].view(rdt)
        xr = x1[s:e].view(rdt)
        x_re = xr[0::2].copy() if aliased else xr[0::2]
        x_im = xr[1::2].copy() if aliased else xr[1::2]
        yr[0::2] += ar * x_re - ai * x_im
        yr[1::2] += ar * x_im + ai * x_re


def _vec_vdot_c128(a: Any, b: Any, *, is_gpu: bool, cp: Optional[Any]) -> complex:
    if is_gpu:
        assert cp is not None
        return _gpu_vdot_c128(cp, a, b)
    return _host_vdot_c128(a, b)


def _vec_norm2_f64(a: Any, *, is_gpu: bool, cp: Optional[Any]) -> float:
    if is_gpu:
        assert cp is not None
        return _gpu_norm2_f64(cp, a)
    return _host_norm2_f64(a)


def _vec_axpy_inplace(y: Any, alpha: complex, x: Any, *, is_gpu: bool, cp: Optional[Any]) -> None:
    if alpha == 0.0:
        return
    if is_gpu:
        assert cp is not None
        _gpu_axpy_complex_local(cp, y, alpha, x)
    else:
        _host_axpy_inplace(y, alpha, x)


def _vec_scale_real_inplace(v: Any, scale: float, *, is_gpu: bool, cp: Optional[Any]) -> None:
    if is_gpu:
        assert cp is not None
        rdt = cp.float32 if v.dtype == cp.complex64 else cp.float64
        v.reshape(-1).view(rdt)[:] *= rdt(scale)
    else:
        rdt = np.float32 if v.dtype == np.complex64 else np.float64
        v.reshape(-1).view(rdt)[:] *= rdt(scale)


def _draw_probe_vector(
    dim: int,
    rng: np.random.Generator,
    *,
    probe_dist: str,
    np_dtype: np.dtype,
    is_gpu: bool,
    cp: Optional[Any],
    dof_mask_real: Optional[Any],
    zero_vacuum_inplace: Optional[Callable[[Any], None]],
) -> Any:
    """Draw one isotropic Hutchinson probe ``r`` with ``E[r r^H] = I_active``."""
    rdt = np.float32 if np_dtype == np.complex64 else np.float64
    dist = str(probe_dist).strip().lower()
    if dist == "random_phase":
        theta = rng.random(dim, dtype=rdt)
        theta *= rdt(2.0 * math.pi)
        host_v = np.empty(dim, dtype=np_dtype)
        host_v.real[:] = np.cos(theta)
        host_v.imag[:] = np.sin(theta)
    elif dist == "rademacher":
        signs = rng.choice(np.array([-1.0, 1.0], dtype=rdt), size=dim)
        host_v = np.zeros(dim, dtype=np_dtype)
        host_v.real[:] = signs
    elif dist == "gaussian":
        inv_s2 = rdt(1.0 / _SQRT2)
        host_v = np.empty(dim, dtype=np_dtype)
        host_v.real[:] = rng.standard_normal(dim, dtype=rdt) * inv_s2
        host_v.imag[:] = rng.standard_normal(dim, dtype=rdt) * inv_s2
    else:
        raise ValueError(
            f"Unknown probe_dist {probe_dist!r}; expected 'random_phase', 'rademacher', or 'gaussian'."
        )

    if is_gpu:
        assert cp is not None
        cp_dt = cp.complex64 if np_dtype == np.complex64 else cp.complex128
        v = cp.asarray(host_v, dtype=cp_dt)
    else:
        v = host_v
    _apply_mask_inplace(
        v,
        is_gpu=is_gpu,
        cp=cp,
        dof_mask_real=dof_mask_real,
        zero_vacuum_inplace=zero_vacuum_inplace,
    )
    return v


def _mgs2_append_vector(
    Q_list: List[Any],
    cand: Any,
    *,
    rank_tol: float,
    ref_norm: float,
    is_gpu: bool,
    cp: Optional[Any],
    dof_mask_real: Optional[Any],
    zero_vacuum_inplace: Optional[Callable[[Any], None]],
) -> bool:
    """Two-pass MGS2 orthogonalization of ``cand`` against ``Q_list``; appends if linearly independent."""
    _apply_mask_inplace(
        cand,
        is_gpu=is_gpu,
        cp=cp,
        dof_mask_real=dof_mask_real,
        zero_vacuum_inplace=zero_vacuum_inplace,
    )
    for _ in range(2):
        for q in Q_list:
            hij = _vec_vdot_c128(q, cand, is_gpu=is_gpu, cp=cp)
            if hij != 0.0:
                _vec_axpy_inplace(cand, -hij, q, is_gpu=is_gpu, cp=cp)
    _apply_mask_inplace(
        cand,
        is_gpu=is_gpu,
        cp=cp,
        dof_mask_real=dof_mask_real,
        zero_vacuum_inplace=zero_vacuum_inplace,
    )
    nrm = math.sqrt(max(0.0, _vec_norm2_f64(cand, is_gpu=is_gpu, cp=cp)))
    thresh = max(1e-14, float(rank_tol) * float(ref_norm))
    if nrm <= thresh:
        return False
    _vec_scale_real_inplace(cand, 1.0 / nrm, is_gpu=is_gpu, cp=cp)
    Q_list.append(cand)
    return True


def _project_perp_inplace(
    v: Any,
    Q_list: Sequence[Any],
    *,
    is_gpu: bool,
    cp: Optional[Any],
    dof_mask_real: Optional[Any],
    zero_vacuum_inplace: Optional[Callable[[Any], None]],
) -> None:
    """Project ``v <- (I - Q Q^H) v`` via two-pass orthogonalization in ``c128``."""
    if not Q_list:
        _apply_mask_inplace(
            v,
            is_gpu=is_gpu,
            cp=cp,
            dof_mask_real=dof_mask_real,
            zero_vacuum_inplace=zero_vacuum_inplace,
        )
        return
    for _ in range(2):
        for q in Q_list:
            hij = _vec_vdot_c128(q, v, is_gpu=is_gpu, cp=cp)
            if hij != 0.0:
                _vec_axpy_inplace(v, -hij, q, is_gpu=is_gpu, cp=cp)
    _apply_mask_inplace(
        v,
        is_gpu=is_gpu,
        cp=cp,
        dof_mask_real=dof_mask_real,
        zero_vacuum_inplace=zero_vacuum_inplace,
    )


class _LinearOpCaller:
    """Safe dispatcher for single-vector ``op(v)``, row-batch ``op(V_batch)``, or matrix/LinearOperator."""

    def __init__(
        self,
        op: Any,
        dim: int,
        *,
        batched: Union[str, bool],
        np_dtype: np.dtype,
        is_gpu: bool,
        cp: Optional[Any],
        dof_mask_real: Optional[Any],
        zero_vacuum_inplace: Optional[Callable[[Any], None]],
    ) -> None:
        self.op = op
        self.dim = int(dim)
        self.np_dtype = np_dtype
        self.is_gpu = is_gpu
        self.cp = cp
        self.dof_mask_real = dof_mask_real
        self.zero_vacuum_inplace = zero_vacuum_inplace

        self._kind: str = "single"
        if hasattr(op, "matmat") and callable(op.matmat):
            self._kind = "linear_operator"
        elif not callable(op) and hasattr(op, "__matmul__"):
            self._kind = "matrix"
        elif batched is True:
            self._kind = "row_batch"
        elif batched is False:
            self._kind = "single"
        else:
            # 'auto': start with safe 1D single-vector calls (avoids B==dim matmul ambiguity)
            # and auto-promote to row_batch if callable requires 2D (B, dim) input.
            self._kind = "auto_callable"

    def _to_vec(self, arr: Any) -> Any:
        if self.is_gpu:
            assert self.cp is not None
            cp_dt = self.cp.complex64 if self.np_dtype == np.complex64 else self.cp.complex128
            out = arr if hasattr(arr, "get") else self.cp.asarray(arr, dtype=cp_dt)
            if out.dtype != cp_dt:
                out = self.cp.asarray(out, dtype=cp_dt)
            out = out.reshape(-1)
        else:
            out = np.asarray(arr, dtype=self.np_dtype).reshape(-1).copy()
        _apply_mask_inplace(
            out,
            is_gpu=self.is_gpu,
            cp=self.cp,
            dof_mask_real=self.dof_mask_real,
            zero_vacuum_inplace=self.zero_vacuum_inplace,
        )
        return out

    def apply_list(self, vecs: Sequence[Any]) -> List[Any]:
        """Apply operator to a list of 1D vectors; returns a list of 1D output vectors."""
        n = len(vecs)
        if n == 0:
            return []

        if self._kind == "matrix":
            if self.is_gpu:
                assert self.cp is not None
                V_cols = self.cp.stack([v.reshape(-1) for v in vecs], axis=1)
                Y_cols = self.op @ V_cols
                return [self._to_vec(Y_cols[:, j]) for j in range(n)]
            V_cols = np.column_stack([np.asarray(v, dtype=self.np_dtype).reshape(-1) for v in vecs])
            Y_cols = self.op @ V_cols
            return [self._to_vec(Y_cols[:, j]) for j in range(n)]

        if self._kind == "linear_operator":
            V_cols = np.column_stack([np.asarray(v, dtype=self.np_dtype).reshape(-1) for v in vecs])
            Y_cols = self.op.matmat(V_cols)
            return [self._to_vec(Y_cols[:, j]) for j in range(n)]

        if self._kind == "row_batch":
            if self.is_gpu:
                assert self.cp is not None
                V_rows = self.cp.stack([v.reshape(-1) for v in vecs], axis=0)
                Y_rows = self.op(V_rows)
                return [self._to_vec(Y_rows[j]) for j in range(n)]
            V_rows = np.stack([np.asarray(v, dtype=self.np_dtype).reshape(-1) for v in vecs], axis=0)
            Y_rows = np.asarray(self.op(V_rows), dtype=self.np_dtype)
            if Y_rows.ndim == 1 and n == 1:
                return [self._to_vec(Y_rows)]
            return [self._to_vec(Y_rows[j]) for j in range(n)]

        if self._kind == "auto_callable":
            try:
                first = self.op(vecs[0])
                first_v = self._to_vec(first)
                if int(first_v.size) == self.dim:
                    self._kind = "single"
                    out_list = [first_v]
                    for j in range(1, n):
                        out_list.append(self._to_vec(self.op(vecs[j])))
                    return out_list
            except (ValueError, IndexError, TypeError, AttributeError):
                pass
            # Callable expects 2D row batch (B, dim)
            self._kind = "row_batch"
            return self.apply_list(vecs)

        # single-vector callable
        return [self._to_vec(self.op(v)) for v in vecs]


# ---------------------------------------------------------------------------
# 1. Adaptive Hutch++ Trace Estimator (Meyer-Musco-Musco-Woodruff + Loop-2 Guard)
# ---------------------------------------------------------------------------

@dataclass
class HutchPPTraceResult:
    """Result container for adaptive Hutch++ stochastic trace estimation."""

    trace: float
    tr_det: float
    tr_res: float
    stderr_est: float
    sketch_rank: int
    n_hutch: int
    matvecs_used: int
    sketch_tail_ratio: float
    fallback_triggered: bool
    elapsed_s: float
    frob_tail_ratio: float = 0.0


def hutchpp_trace(
    apply_A: Optional[Any],
    dim: int,
    m: int = 24,
    *,
    active_mask: Optional[np.ndarray] = None,
    zero_vacuum_inplace: Optional[Callable[[Any], None]] = None,
    sketch_frac: float = 1.0 / 3.0,
    tail_fallback_thresh: float = 0.5,
    auto_fallback: bool = True,
    hermitian: bool = True,
    probe_dist: str = "random_phase",
    batched: Union[str, bool] = "auto",
    backend: str = "auto",
    dtype: str = "c64",
    seed: int = 1729,
    apply_B: Optional[Any] = None,
    apply_B_adj: Optional[Any] = None,
) -> HutchPPTraceResult:
    """Adaptive Hutch++ trace estimator with Loop-2 flat-spectrum fallback guard.

    Estimates ``Tr(A)`` using a total operator-application budget of ``m >= 6``
    (Meyer, Musco, Musco & Woodruff, SOSA 2021):

    - **Phase 1 (Sketch)**: Draws ``k = max(1, int(m * sketch_frac))`` random
      probe vectors ``S``, computes ``Y = A S`` (or ``Y = B^H S`` in factored
      PSD Gram mode ``A = B^H B``), and orthonormalizes ``Q = orth(Y)`` via
      two-pass Modified Gram-Schmidt (MGS2) in ``complex128``/``float64``
      precision, pruning numerically zero directions.
    - **Phase 2 (Deterministic Deflated Trace)**: Computes
      ``tr_det = Tr(Q^H A Q)`` (or ``||B Q||_F^2 >= 0`` in Gram mode).
    - **Loop-2 Adaptive Fallback Guard**: When ``auto_fallback=True`` and
      ``k >= 4``, inspects a pilot sketch ``k_pilot`` *purely from* ``(S_pilot,
      Q_pilot)`` (completely independent of Phase-3 Hutchinson vectors, so
      **zero selection bias** is introduced!) to estimate the effective rank
      and predicted full-sketch tail fraction. If the spectrum is flat/broadband
      (predicted tail > ``tail_fallback_thresh``), stops sketching early and
      allocates all remaining matvecs to block-Hutchinson residual probes so
      broadband traces never suffer variance inflation.
    - **Phase 3 (Residual Deflated Hutchinson Trace)**: Projects ``g`` fresh
      independent probes onto ``(I - Q Q^H)`` and evaluates
      ``tr_res = (1/g) sum_j <G_perp_j | A | G_perp_j>`` (or
      ``mean ||B G_perp_j||_2^2`` in Gram mode).

    Parameters
    ----------
    apply_A : callable, ndarray, sparse matrix, or LinearOperator, optional
        Linear operator applying ``A v`` (or ``A V_batch``). May be ``None``
        when ``apply_B`` is supplied for the PSD Gram form ``A = B^H B``.
    dim : int
        Hilbert-space dimension ``D >= 1``.
    m : int, default 24
        Total matvec budget (``m >= 6``).
    active_mask : np.ndarray, optional
        Boolean mask of active sites (length ``dim`` or ``n_atoms`` dividing ``dim``).
    zero_vacuum_inplace : callable, optional
        Optional in-place vacuum zeroing hook ``fn(vec)``.
    sketch_frac : float, default 1/3
        Target fraction of ``m`` allocated to Phase-1 sketching (``0 < sketch_frac < 0.5``).
    tail_fallback_thresh : float, default 0.5
        Tail-ratio threshold above which ``fallback_triggered=True`` and the
        Loop-2 guard switches to block-Hutchinson mode.
    auto_fallback : bool, default True
        Enable the Loop-2 early flat-spectrum fallback guard.
    hermitian : bool, default True
        If True, extract real parts of quadratic forms (exact for Hermitian ``A``).
    probe_dist : {'random_phase', 'rademacher', 'gaussian'}, default 'random_phase'
        Isotropic Hutchinson probe distribution.
    batched : {'auto', True, False}, default 'auto'
        Whether ``apply_A`` accepts row-major 2D batches ``(B, dim)``.
    backend : {'auto', 'cpu', 'gpu'}, default 'auto'
        Compute backend. In ``'auto'`` mode, defaults to CPU unless the operator
        is explicitly GPU-resident.
    dtype : {'c64', 'c128'}, default 'c64'
        Working state-vector precision (inner products and MGS2 always use ``c128``/``f64``).
    seed : int, default 1729
        Deterministic RNG seed.
    apply_B : callable, optional
        Optional factored PSD operator ``B`` for ``A = B^H B`` (strictly non-negative
        ``tr_det = ||B Q||_F^2`` and ``tr_res = mean ||B G_perp||_2^2``).
    apply_B_adj : callable, optional
        Adjoint operator ``B^H`` used in Phase 1 (defaults to ``apply_B`` when ``B`` is Hermitian).
    """
    t0 = time.perf_counter()
    dim_i = int(dim)
    m_i = int(m)
    if dim_i < 1:
        raise ValueError(f"dim must be >= 1, got {dim}.")
    if m_i < 6:
        raise ValueError(f"matvec budget m must be >= 6 for Hutch++, got {m}.")
    sf = float(sketch_frac)
    if not (math.isfinite(sf) and 0.0 < sf < 0.5):
        raise ValueError(f"sketch_frac must satisfy 0 < sketch_frac < 0.5, got {sketch_frac}.")
    thr = float(tail_fallback_thresh)
    if not (math.isfinite(thr) and 0.0 < thr <= 1.0):
        raise ValueError(f"tail_fallback_thresh must lie in (0, 1], got {tail_fallback_thresh}.")

    gram_mode = apply_B is not None
    if not gram_mode and apply_A is None:
        raise ValueError("Either apply_A or apply_B must be provided.")
    if gram_mode and apply_B_adj is None:
        apply_B_adj = apply_B

    np_dtype, dtype_label = _resolve_complex_dtype(dtype)
    rank_tol = 1e-11 if dtype_label == "c128" else 1e-5

    # Resolve backend safely (never pass CuPy vectors to a plain NumPy lambda in 'auto')
    bk = str(backend).strip().lower()
    if bk not in ("auto", "cpu", "gpu"):
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'cpu', or 'gpu'.")
    cp: Optional[Any] = None
    is_gpu = False
    if bk == "gpu":
        cp = _try_import_cupy()
        if cp is None:
            raise RuntimeError("backend='gpu' requested, but CuPy with CUDA GPU is unavailable.")
        is_gpu = True
    elif bk == "auto":
        op_probe = apply_B if gram_mode else apply_A
        if bool(getattr(op_probe, "_is_gpu", False)):
            cp = _try_import_cupy()
            is_gpu = cp is not None

    dof_mask_bool = _prepare_active_dof_mask(active_mask, dim_i)
    n_active_dof = int(np.count_nonzero(dof_mask_bool)) if dof_mask_bool is not None else dim_i
    if n_active_dof == 0:
        return HutchPPTraceResult(
            trace=0.0,
            tr_det=0.0,
            tr_res=0.0,
            stderr_est=0.0,
            sketch_rank=0,
            n_hutch=0,
            matvecs_used=0,
            sketch_tail_ratio=0.0,
            fallback_triggered=False,
            elapsed_s=float(time.perf_counter() - t0),
            frob_tail_ratio=0.0,
        )

    dof_mask_real: Optional[Any] = None
    if dof_mask_bool is not None and zero_vacuum_inplace is None:
        rdt_np = np.float32 if np_dtype == np.complex64 else np.float64
        if is_gpu:
            assert cp is not None
            rdt_cp = cp.float32 if np_dtype == np.complex64 else cp.float64
            dof_mask_real = cp.asarray(dof_mask_bool.astype(rdt_np), dtype=rdt_cp)
        else:
            dof_mask_real = dof_mask_bool.astype(rdt_np)

    if gram_mode:
        op_B = _LinearOpCaller(
            apply_B, dim_i, batched=batched, np_dtype=np_dtype, is_gpu=is_gpu, cp=cp,
            dof_mask_real=dof_mask_real, zero_vacuum_inplace=zero_vacuum_inplace,
        )
        op_B_adj = (
            op_B
            if apply_B_adj is apply_B
            else _LinearOpCaller(
                apply_B_adj, dim_i, batched=batched, np_dtype=np_dtype, is_gpu=is_gpu, cp=cp,
                dof_mask_real=dof_mask_real, zero_vacuum_inplace=zero_vacuum_inplace,
            )
        )
        op_A = None
    else:
        op_A = _LinearOpCaller(
            apply_A, dim_i, batched=batched, np_dtype=np_dtype, is_gpu=is_gpu, cp=cp,
            dof_mask_real=dof_mask_real, zero_vacuum_inplace=zero_vacuum_inplace,
        )
        op_B = None
        op_B_adj = None

    # Sketch rank target k satisfying 2*k < m and k <= n_active_dof
    k_target = max(1, int(m_i * sf))
    k_target = min(k_target, (m_i - 1) // 2, n_active_dof)
    k_target = max(1, k_target)

    # Independent RNG streams for Phase 1 sketch vs Phase 3 Hutchinson probes
    ss = np.random.SeedSequence(int(seed))
    ss_sketch, ss_hutch = ss.spawn(2)
    rng_sketch = np.random.default_rng(ss_sketch)
    rng_hutch = np.random.default_rng(ss_hutch)

    matvecs_used = 0
    Q_list: List[Any] = []
    tr_det_acc = 0.0 + 0.0j
    frob2_det = 0.0
    max_y_norm = 0.0
    early_fallback = False

    # Pilot size for zero-bias early flat-spectrum detection (only uses S_pilot & Q_pilot!)
    use_early_pilot = bool(auto_fallback) and (k_target >= 4) and (n_active_dof > k_target)
    k_pilot = max(2, min(k_target // 2, max(2, k_target // 3))) if use_early_pilot else k_target

    # --- Phase 1a (Pilot Sketch) & Phase 2a (Pilot Deflated Trace) ---
    S_pilot = [
        _draw_probe_vector(
            dim_i, rng_sketch, probe_dist=probe_dist, np_dtype=np_dtype,
            is_gpu=is_gpu, cp=cp, dof_mask_real=dof_mask_real,
            zero_vacuum_inplace=zero_vacuum_inplace,
        )
        for _ in range(k_pilot)
    ]
    if gram_mode:
        assert op_B_adj is not None and op_B is not None
        Y_pilot = op_B_adj.apply_list(S_pilot)
    else:
        assert op_A is not None
        Y_pilot = op_A.apply_list(S_pilot)
    matvecs_used += len(S_pilot)

    # Pilot unbiased norm^2 / trace estimate from (S_pilot, Y_pilot) alone (zero extra matvecs!)
    pilot_frob2_est = 0.0
    for y in Y_pilot:
        n2 = _vec_norm2_f64(y, is_gpu=is_gpu, cp=cp)
        pilot_frob2_est += n2
        max_y_norm = max(max_y_norm, math.sqrt(max(0.0, n2)))
    pilot_frob2_est /= float(max(1, len(Y_pilot)))

    for y in Y_pilot:
        _mgs2_append_vector(
            Q_list, y, rank_tol=rank_tol, ref_norm=max_y_norm,
            is_gpu=is_gpu, cp=cp, dof_mask_real=dof_mask_real,
            zero_vacuum_inplace=zero_vacuum_inplace,
        )

    # Phase 2a: evaluate operator on pilot orthonormal basis Q_list
    if Q_list:
        if gram_mode:
            assert op_B is not None
            BQ_pilot = op_B.apply_list(Q_list)
            matvecs_used += len(Q_list)
            for bq in BQ_pilot:
                n2 = _vec_norm2_f64(bq, is_gpu=is_gpu, cp=cp)
                tr_det_acc += n2
                frob2_det += n2
        else:
            assert op_A is not None
            AQ_pilot = op_A.apply_list(Q_list)
            matvecs_used += len(Q_list)
            for q, aq in zip(Q_list, AQ_pilot):
                tr_det_acc += _vec_vdot_c128(q, aq, is_gpu=is_gpu, cp=cp)
                frob2_det += _vec_norm2_f64(aq, is_gpu=is_gpu, cp=cp)

    r_pilot = len(Q_list)

    # Zero-bias early flat-spectrum check: predicts tail fraction at full sketch size k_target
    if use_early_pilot and r_pilot == k_pilot and pilot_frob2_est > 1e-28 and frob2_det > 1e-28:
        r_eff_est = float(k_pilot) * (pilot_frob2_est / frob2_det)
        pred_tail_at_k = max(0.0, 1.0 - float(k_target) / max(r_eff_est, 1e-30))
        if pred_tail_at_k > thr:
            early_fallback = True

    # --- Phase 1b & 2b: Complete remaining sketch if NOT early-fallback and not already rank-saturated ---
    k_rem = 0 if early_fallback else (k_target - k_pilot)
    # If pilot already hit numerical rank deficiency (r_pilot < k_pilot), range(A) is already captured!
    if k_rem > 0 and r_pilot < k_pilot:
        k_rem = 0

    if k_rem > 0:
        S_extra = [
            _draw_probe_vector(
                dim_i, rng_sketch, probe_dist=probe_dist, np_dtype=np_dtype,
                is_gpu=is_gpu, cp=cp, dof_mask_real=dof_mask_real,
                zero_vacuum_inplace=zero_vacuum_inplace,
            )
            for _ in range(k_rem)
        ]
        if gram_mode:
            assert op_B_adj is not None
            Y_extra = op_B_adj.apply_list(S_extra)
        else:
            assert op_A is not None
            Y_extra = op_A.apply_list(S_extra)
        matvecs_used += len(S_extra)

        for y in Y_extra:
            n2 = _vec_norm2_f64(y, is_gpu=is_gpu, cp=cp)
            max_y_norm = max(max_y_norm, math.sqrt(max(0.0, n2)))

        q_start = len(Q_list)
        for y in Y_extra:
            _mgs2_append_vector(
                Q_list, y, rank_tol=rank_tol, ref_norm=max_y_norm,
                is_gpu=is_gpu, cp=cp, dof_mask_real=dof_mask_real,
                zero_vacuum_inplace=zero_vacuum_inplace,
            )

        Q_new = Q_list[q_start:]
        if Q_new:
            if gram_mode:
                assert op_B is not None
                BQ_new = op_B.apply_list(Q_new)
                matvecs_used += len(Q_new)
                for bq in BQ_new:
                    n2 = _vec_norm2_f64(bq, is_gpu=is_gpu, cp=cp)
                    tr_det_acc += n2
                    frob2_det += n2
            else:
                assert op_A is not None
                AQ_new = op_A.apply_list(Q_new)
                matvecs_used += len(Q_new)
                for q, aq in zip(Q_new, AQ_new):
                    tr_det_acc += _vec_vdot_c128(q, aq, is_gpu=is_gpu, cp=cp)
                    frob2_det += _vec_norm2_f64(aq, is_gpu=is_gpu, cp=cp)

    sketch_rank = len(Q_list)

    # --- Phase 3: Residual Deflated Hutchinson Trace on remaining budget ---
    g_rem = max(1, m_i - matvecs_used)
    zero_op_tol = 1e-13 if dtype_label == "c128" else 1e-6
    if gram_mode and sketch_rank == 0 and max_y_norm <= zero_op_tol:
        # Pilot sketch B^H S_pilot vanished identically to numerical floor: verify with
        # at most 2 probes instead of wasting the full remaining budget on a zero operator.
        g_rem = min(g_rem, 2)
    if sketch_rank >= n_active_dof:
        # Q spans the entire active Hilbert space: residual is identically zero!
        tr_det_val = float(tr_det_acc.real) if hermitian else float(tr_det_acc.real)
        return HutchPPTraceResult(
            trace=tr_det_val,
            tr_det=tr_det_val,
            tr_res=0.0,
            stderr_est=0.0,
            sketch_rank=sketch_rank,
            n_hutch=0,
            matvecs_used=matvecs_used,
            sketch_tail_ratio=0.0,
            fallback_triggered=bool(early_fallback),
            elapsed_s=float(time.perf_counter() - t0),
            frob_tail_ratio=0.0,
        )

    G_perp: List[Any] = []
    for _ in range(g_rem):
        g_vec = _draw_probe_vector(
            dim_i, rng_hutch, probe_dist=probe_dist, np_dtype=np_dtype,
            is_gpu=is_gpu, cp=cp, dof_mask_real=dof_mask_real,
            zero_vacuum_inplace=zero_vacuum_inplace,
        )
        _project_perp_inplace(
            g_vec, Q_list, is_gpu=is_gpu, cp=cp,
            dof_mask_real=dof_mask_real, zero_vacuum_inplace=zero_vacuum_inplace,
        )
        G_perp.append(g_vec)

    res_samples = np.empty(g_rem, dtype=np.float64)
    frob2_res_acc = 0.0
    if gram_mode:
        assert op_B is not None
        BG = op_B.apply_list(G_perp)
        matvecs_used += g_rem
        for j, bg in enumerate(BG):
            n2 = _vec_norm2_f64(bg, is_gpu=is_gpu, cp=cp)
            res_samples[j] = n2
            frob2_res_acc += n2
    else:
        assert op_A is not None
        AG = op_A.apply_list(G_perp)
        matvecs_used += g_rem
        for j, (gp, ag) in enumerate(zip(G_perp, AG)):
            val = _vec_vdot_c128(gp, ag, is_gpu=is_gpu, cp=cp)
            res_samples[j] = float(val.real) if hermitian else float(val.real)
            frob2_res_acc += _vec_norm2_f64(ag, is_gpu=is_gpu, cp=cp)

    tr_det_val = float(tr_det_acc.real)
    tr_res_val = float(np.mean(res_samples))
    trace_val = tr_det_val + tr_res_val
    stderr_est = (
        float(np.std(res_samples, ddof=1) / math.sqrt(float(g_rem)))
        if g_rem >= 2
        else 0.0
    )

    frob2_res = frob2_res_acc / float(g_rem)
    frob_tail_ratio = float(frob2_res / max(frob2_det + frob2_res, 1e-30))
    trace_denom = abs(tr_det_val) + abs(tr_res_val)
    if trace_denom > 1e-24:
        sketch_tail_ratio = float(abs(tr_res_val) / trace_denom)
    else:
        sketch_tail_ratio = frob_tail_ratio

    fallback_triggered = bool(
        early_fallback
        or (bool(auto_fallback) and max(sketch_tail_ratio, frob_tail_ratio) > thr)
    )

    return HutchPPTraceResult(
        trace=trace_val,
        tr_det=tr_det_val,
        tr_res=tr_res_val,
        stderr_est=stderr_est,
        sketch_rank=sketch_rank,
        n_hutch=g_rem,
        matvecs_used=matvecs_used,
        sketch_tail_ratio=sketch_tail_ratio,
        fallback_triggered=fallback_triggered,
        elapsed_s=float(time.perf_counter() - t0),
        frob_tail_ratio=frob_tail_ratio,
    )


# ---------------------------------------------------------------------------
# Exact Chebyshev Expansion of Gaussian & Gaussian Square-Root Spectral Filters
# ---------------------------------------------------------------------------

def gaussian_chebyshev_coeffs(
    center_eV: float,
    sigma_eV: float,
    a_scale: float,
    b_shift: float,
    *,
    prefactor: Optional[float] = None,
    degree: Optional[int] = None,
    coeff_tol: float = 1e-13,
    max_degree: int = 16000,
) -> np.ndarray:
    """Exact Gauss-Chebyshev DCT-II expansion of ``prefactor * exp(-0.5 * ((E - E0)/sigma)^2)``.

    Defaults to the unit-area Gaussian ``prefactor = 1 / (sqrt(2*pi) * sigma_eV)``.
    For the exact Gaussian square-root ``g_eta(E - H) = sqrt(delta_eta(E - H))``,
    call with ``sigma_eV = sqrt(2) * eta`` and ``prefactor = (2 * pi * eta^2)**(-0.25)``.

    Automatically trims trailing negligible coefficients strictly below
    ``coeff_tol * max(|c|)`` (or returns ``[0.0]`` when ``center_eV`` is far
    outside ``[b_shift - a_scale, b_shift + a_scale]``).
    """
    a = float(a_scale)
    b = float(b_shift)
    sig = float(sigma_eV)
    e0 = float(center_eV)
    if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
        raise ValueError(f"Invalid Chebyshev bounds (a_scale={a_scale}, b_shift={b_shift}).")
    if not (math.isfinite(sig) and sig > 0.0):
        raise ValueError(f"sigma_eV must be finite and positive, got {sigma_eV}.")
    if not math.isfinite(e0):
        raise ValueError(f"center_eV must be finite, got {center_eV}.")

    pref = (1.0 / (_SQRT2PI * sig)) if prefactor is None else float(prefactor)
    sigma_x = sig / a
    x0 = (e0 - b) / a

    # Fast check: if Gaussian is strictly < 1e-300 everywhere on [-1, 1], return zero polynomial
    dist_to_interval = max(0.0, abs(x0) - 1.0)
    if 0.5 * (dist_to_interval / sigma_x) ** 2 > 690.0:
        return np.zeros(1, dtype=np.float64)

    # Super-exponential Gaussian decay: exp(-0.5 * (n * sigma_x)^2) < tol => n ~ sqrt(2*ln(1/tol))/sigma_x
    tol_f = max(1e-15, float(coeff_tol))
    decay_factor = math.sqrt(2.0 * math.log(1.0 / tol_f)) + 1.5
    deg_auto = max(16, min(int(max_degree), int(math.ceil(decay_factor / max(sigma_x, 1e-5)))))
    deg = deg_auto if degree is None else max(1, int(degree))

    # Aliasing-free quadrature grid size N_q >= 2 * max(deg, deg_auto) + 4
    n_q = 2 * (max(deg, min(deg_auto, int(max_degree))) + 2)
    j = np.arange(n_q, dtype=np.float64)
    x_nodes = np.cos(math.pi * (j + 0.5) / float(n_q))
    arg = -0.5 * ((x_nodes - x0) / sigma_x) ** 2
    f_vals = pref * np.exp(np.maximum(arg, -700.0))

    dct_vals = sp_fft.dct(f_vals, type=2, norm=None)[: deg + 1]
    c = dct_vals / float(n_q)
    c[0] *= 0.5

    peak = float(np.max(np.abs(c)))
    if peak <= 0.0:
        return np.zeros(1, dtype=np.float64)

    # Trim negligible tail below coeff_tol * peak (only when auto-degree or trailing zeros)
    sig_idx = np.flatnonzero(np.abs(c) >= tol_f * peak)
    if sig_idx.size == 0:
        return np.zeros(1, dtype=np.float64)
    k_trim = int(sig_idx[-1])
    return np.ascontiguousarray(c[: k_trim + 1], dtype=np.float64)


def _gaussian_sqrt_cheb_coeffs(
    center_eV: float,
    eta_eV: float,
    a_scale: float,
    b_shift: float,
    *,
    degree: Optional[int] = None,
    coeff_tol: float = 1e-13,
) -> np.ndarray:
    """Chebyshev coefficients for exact Gaussian square-root ``g_eta(E - H) = sqrt(delta_eta(E - H))``."""
    pref = (2.0 * math.pi * float(eta_eV) ** 2) ** (-0.25)
    return gaussian_chebyshev_coeffs(
        center_eV,
        _SQRT2 * float(eta_eV),
        a_scale,
        b_shift,
        prefactor=pref,
        degree=degree,
        coeff_tol=coeff_tol,
    )


def _bandpass_fermi_cheb_coeffs(
    e_lo: float,
    e_hi: float,
    roll_eV: float,
    fermi_eV: float,
    sigma_f_eV: float,
    occ_sign: int,
    a_scale: float,
    b_shift: float,
    *,
    power: float = 1.0,
    edge_decay: float = 0.0,
    edge_scale_eV: float = 1.0,
    degree: int = 512,
    coeff_tol: float = 1e-6,
) -> np.ndarray:
    """Exact Gauss-Chebyshev DCT-II coefficients for smooth bandpass-filtered Fermi operators.

    Builds the smooth super-exponentially decaying ``erfc`` flat-top window
    ``W_box(E)`` equal to ``1`` across ``[e_lo, e_hi]`` (padded outward so
    ``W_box(E) >= 1 - tol`` throughout ``[e_lo, e_hi]`` and decays smoothly over
    width ``roll_eV`` outside), multiplies by ``f(E; E_F, sigma_f)``
    (``occ_sign > 0``) or ``1 - f(E; E_F, sigma_f)`` (``occ_sign < 0``), raises
    to ``power`` (``0.5`` or ``1.0``), and optionally applies an exponential
    band-edge sketch weight ``exp(-edge_decay * max(0, E - E_F) / edge_scale_eV)``.
    """
    a = float(a_scale)
    b = float(b_shift)
    deg = max(16, int(degree))
    tol_f = max(1e-15, float(coeff_tol))

    n_q = 2 * (deg + 4)
    j = np.arange(n_q, dtype=np.float64)
    x_nodes = np.cos(math.pi * (j + 0.5) / float(n_q))
    e_nodes = a * x_nodes + b

    w_roll = max(float(roll_eV), 1e-4)
    n_pad = math.sqrt(2.0 * math.log(1.0 / min(tol_f, 1e-6)))
    e_lo_c = float(e_lo) - n_pad * w_roll
    e_hi_c = float(e_hi) + n_pad * w_roll
    inv_s2w = 1.0 / (_SQRT2 * w_roll)
    w_box = (0.5 * erfc(-(e_nodes - e_lo_c) * inv_s2w)) * (0.5 * erfc((e_nodes - e_hi_c) * inv_s2w))

    f_vals = _fermi_dirac_values(e_nodes, float(fermi_eV), float(sigma_f_eV))
    occ_vals = f_vals if occ_sign > 0 else (1.0 - f_vals)
    vals = np.clip(occ_vals * w_box, 0.0, 1.0)
    if float(power) != 1.0:
        vals = np.power(vals, float(power))
    if float(edge_decay) > 0.0:
        scale = max(float(edge_scale_eV), 1e-3)
        vals = vals * np.exp(-float(edge_decay) * np.maximum(0.0, (e_nodes - float(fermi_eV)) / scale))

    dct_vals = sp_fft.dct(vals, type=2, norm=None)[: deg + 1]
    c = dct_vals / float(n_q)
    c[0] *= 0.5

    peak = float(np.max(np.abs(c)))
    if peak <= 1e-30:
        return np.zeros(1, dtype=np.float64)
    sig_idx = np.flatnonzero(np.abs(c) >= tol_f * peak)
    if sig_idx.size == 0:
        return np.zeros(1, dtype=np.float64)
    return np.ascontiguousarray(c[: int(sig_idx[-1]) + 1], dtype=np.float64)


def _build_thermal_quadrature(
    fermi_eV: float,
    temperature_K: float,
    *,
    broadening_eV: float,
    n_quad: Optional[int] = None,
    thermal_window_kT: float = 5.0,
    normalize_weights: bool = True,
    quad_rule: str = "gauss_legendre",
) -> Tuple[np.ndarray, np.ndarray]:
    """Build compact Gauss-Legendre (or trapezoidal) nodes/weights for ``int (-df/dE) Phi(E) dE``."""
    kt = KB_EV_PER_K * float(temperature_K)
    if kt <= 1e-12 or (n_quad is not None and int(n_quad) == 1):
        return np.array([float(fermi_eV)], dtype=np.float64), np.array([1.0], dtype=np.float64)

    win = float(thermal_window_kT)
    if not (math.isfinite(win) and win > 0.0):
        raise ValueError(f"thermal_window_kT must be positive, got {thermal_window_kT}.")

    if n_quad is None:
        # Compact 5..9 points by default; increase if thermal window >> broadening
        est = int(math.ceil(2.0 * win * kt / max(float(broadening_eV), 1e-6)))
        nq = max(5, min(9, est | 1))
    else:
        nq = int(n_quad)
        if nq < 1:
            raise ValueError(f"n_quad must be >= 1, got {n_quad}.")
        if nq == 1:
            return np.array([float(fermi_eV)], dtype=np.float64), np.array([1.0], dtype=np.float64)

    half_span = win * kt
    rule = str(quad_rule).strip().lower()
    if rule == "gauss_legendre":
        x_gl, w_gl = np.polynomial.legendre.leggauss(nq)
        e_nodes = float(fermi_eV) + half_span * x_gl
        u = np.clip((e_nodes - float(fermi_eV)) / (2.0 * kt), -300.0, 300.0)
        df_de = 0.25 / (kt * np.cosh(u) ** 2)
        weights = half_span * w_gl * df_de
    elif rule == "trapezoidal":
        e_nodes = np.linspace(float(fermi_eV) - half_span, float(fermi_eV) + half_span, nq, dtype=np.float64)
        dE = float(e_nodes[1] - e_nodes[0])
        trap_w = np.full(nq, dE, dtype=np.float64)
        trap_w[0] *= 0.5
        trap_w[-1] *= 0.5
        u = np.clip((e_nodes - float(fermi_eV)) / (2.0 * kt), -300.0, 300.0)
        df_de = 0.25 / (kt * np.cosh(u) ** 2)
        weights = trap_w * df_de
    else:
        raise ValueError(f"Unknown quad_rule {quad_rule!r}; expected 'gauss_legendre' or 'trapezoidal'.")

    if normalize_weights:
        w_sum = float(np.sum(weights))
        if w_sum > 0.0:
            weights = weights / w_sum
    return np.ascontiguousarray(e_nodes, dtype=np.float64), np.ascontiguousarray(weights, dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Linear-in-M Single-Shot Kubo-Bastin / Kubo-Greenwood DC Conductivity
# ---------------------------------------------------------------------------

@dataclass
class KuboBastinDCResult:
    """Result container for linear-in-M Kubo-Bastin / Kubo-Greenwood DC conductivity."""

    sigma_dc_S_m: float
    sigma_dc_stderr_S_m: float
    fermi_eV: float
    temperature_K: float
    broadening_eV: float
    axis: str
    cell_volume_A3: float
    spectral_bounds: Tuple[float, float]
    a_scale: float
    b_shift: float
    quad_energies_eV: np.ndarray
    quad_weights: np.ndarray
    quad_traces: np.ndarray
    quad_stderrs: np.ndarray
    cheb_degrees: Tuple[int, ...]
    n_hutchpp_probes: int
    mean_sketch_rank: float
    mean_sketch_tail_ratio: float
    any_fallback_triggered: bool
    exact_full_trace: bool
    matvec_count: int
    elapsed_s: float
    backend: str
    dtype: str
    dimension: int


def exact_kubo_bastin_dc_dense(
    H: np.ndarray,
    Vx: np.ndarray,
    *,
    fermi_eV: float = 0.0,
    temperature_K: float = 300.0,
    broadening_eV: float = 0.02,
    cell_volume_A3: float = 1.0,
    axis: str = "x",
    n_quad: Optional[int] = None,
    thermal_window_kT: float = 5.0,
    normalize_quad_weights: bool = True,
) -> KuboBastinDCResult:
    """Exact dense-diagonalization Kubo-Bastin / Kubo-Greenwood DC conductivity reference.

    Evaluates:

    .. math::

        \\sigma_{\\alpha\\alpha}^{\\text{DC}}(E_F, T)\\;[\\text{S/m}]
        = \\frac{\\text{SIGMA\\_PREFACTOR\\_S\\_M\\_EV\\_A}}{\\Omega_{\\text{A}^3}}
          \\int dE \\left(-\\frac{\\partial f(E; E_F, T)}{\\partial E}\\right)
          \\sum_{m, n} |\\langle m | M_\\alpha | n \\rangle|^2
          \\delta_\\eta(E - E_m) \\delta_\\eta(E - E_n)

    where ``delta_eta`` is the unit-area Gaussian of width ``broadening_eV``.
    When ``n_quad is None`` and ``temperature_K > 0``, evaluates the continuous
    thermal integral over ``[-16*k_B*T, +16*k_B*T]`` to ``<1e-12`` accuracy.
    When ``n_quad`` is specified, uses the exact same Gauss-Legendre quadrature
    rule as ``compute_kubo_bastin_dc``.
    """
    t0 = time.perf_counter()
    H_mat = np.asarray(H, dtype=np.complex128)
    V_mat = np.asarray(Vx, dtype=np.complex128)
    if H_mat.ndim != 2 or H_mat.shape[0] != H_mat.shape[1]:
        raise ValueError(f"H must be a square 2D matrix, got shape {H_mat.shape}.")
    if V_mat.shape != H_mat.shape:
        raise ValueError(f"Vx shape {V_mat.shape} must match H shape {H_mat.shape}.")
    eta = float(broadening_eV)
    if not (math.isfinite(eta) and eta > 0.0):
        raise ValueError(f"broadening_eV must be positive, got {broadening_eV}.")
    vol = float(cell_volume_A3)
    if not (math.isfinite(vol) and vol > 0.0):
        raise ValueError(f"cell_volume_A3 must be positive, got {cell_volume_A3}.")
    _, ax_str = _normalize_axis(axis)

    dim = int(H_mat.shape[0])
    H_herm = 0.5 * (H_mat + H_mat.conj().T)
    V_herm = 0.5 * (V_mat + V_mat.conj().T)

    evals, evecs = sp_linalg.eigh(H_herm)
    evals = np.asarray(evals, dtype=np.float64)
    v_eig = evecs.conj().T @ V_herm @ evecs
    osc = (v_eig.real ** 2 + v_eig.imag ** 2).astype(np.float64)

    kt = KB_EV_PER_K * float(temperature_K)
    if kt <= 1e-12:
        e_nodes = np.array([float(fermi_eV)], dtype=np.float64)
        q_weights = np.array([1.0], dtype=np.float64)
    elif n_quad is not None:
        e_nodes, q_weights = _build_thermal_quadrature(
            float(fermi_eV),
            float(temperature_K),
            broadening_eV=eta,
            n_quad=int(n_quad),
            thermal_window_kT=float(thermal_window_kT),
            normalize_weights=bool(normalize_quad_weights),
        )
    else:
        # Machine-precision reference integral on [-18*kT, +18*kT] via uniform trapezoidal rule
        # (Euler-Maclaurin exponential convergence on smooth sech^2 * Gaussian integrand -> <1e-13)
        half_span = 18.0 * kt
        nq_ref = max(65, int(math.ceil(2.0 * half_span / (0.25 * eta))) + 1)
        e_nodes = np.linspace(float(fermi_eV) - half_span, float(fermi_eV) + half_span, nq_ref, dtype=np.float64)
        dE = float(e_nodes[1] - e_nodes[0])
        trap_w = np.full(nq_ref, dE, dtype=np.float64)
        trap_w[0] *= 0.5
        trap_w[-1] *= 0.5
        u = np.clip((e_nodes - float(fermi_eV)) / (2.0 * kt), -300.0, 300.0)
        q_weights = trap_w * (0.25 / (kt * np.cosh(u) ** 2))

    quad_traces = np.zeros(e_nodes.size, dtype=np.float64)
    inv_norm = 1.0 / (_SQRT2PI * eta)
    for iq, eq in enumerate(e_nodes):
        d_vec = inv_norm * np.exp(-0.5 * ((eq - evals) / eta) ** 2)
        quad_traces[iq] = float(d_vec @ osc @ d_vec)

    pref = SIGMA_PREFACTOR_S_M_EV_A / vol
    sigma_dc = pref * float(np.dot(q_weights, quad_traces))
    e_lo, e_hi = float(evals[0]), float(evals[-1])

    return KuboBastinDCResult(
        sigma_dc_S_m=float(sigma_dc),
        sigma_dc_stderr_S_m=0.0,
        fermi_eV=float(fermi_eV),
        temperature_K=float(temperature_K),
        broadening_eV=eta,
        axis=ax_str,
        cell_volume_A3=vol,
        spectral_bounds=(e_lo, e_hi),
        a_scale=0.5 * (e_hi - e_lo),
        b_shift=0.5 * (e_hi + e_lo),
        quad_energies_eV=e_nodes,
        quad_weights=q_weights,
        quad_traces=quad_traces,
        quad_stderrs=np.zeros_like(quad_traces),
        cheb_degrees=tuple(0 for _ in range(e_nodes.size)),
        n_hutchpp_probes=0,
        mean_sketch_rank=0.0,
        mean_sketch_tail_ratio=0.0,
        any_fallback_triggered=False,
        exact_full_trace=True,
        matvec_count=0,
        elapsed_s=float(time.perf_counter() - t0),
        backend="dense",
        dtype="c128",
        dimension=dim,
    )


def compute_kubo_bastin_dc(
    stencil: MatrixFreeStencilProtocol,
    *,
    axis: Union[int, str] = "x",
    fermi_eV: float = 0.0,
    temperature_K: float = 300.0,
    broadening_eV: float = 0.02,
    n_hutchpp_probes: int = 24,
    n_quad: Optional[int] = None,
    thermal_window_kT: float = 5.0,
    normalize_quad_weights: bool = True,
    quad_rule: str = "gauss_legendre",
    cheb_degree: Optional[int] = None,
    bounds: Optional[Tuple[float, float]] = None,
    cell_volume_A3: Optional[float] = None,
    sketch_frac: float = 1.0 / 3.0,
    tail_fallback_thresh: float = 0.5,
    auto_fallback: bool = True,
    backend: str = "auto",
    dtype: str = "c64",
    seed: int = 1729,
    exact_full_trace: bool = False,
) -> KuboBastinDCResult:
    """Linear-in-M Kubo-Bastin / Kubo-Greenwood DC conductivity via PSD Gaussian-sqrt Hutch++.

    Evaluates the static conductivity:

    .. math::

        \\sigma_{\\alpha\\alpha}^{\\text{DC}}(E_F, T)
        = \\frac{\\pi e^2}{\\hbar \\Omega} \\int dE
          \\left(-\\frac{\\partial f(E; E_F, T)}{\\partial E}\\right)
          \\operatorname{Tr}\\!\\bigl[ B(E)^\\dagger B(E) \\bigr]

    with ``B(E) = g_eta(E - H) M_alpha g_eta(E - H)`` and
    ``g_eta(x) = (2*pi*eta^2)^(-1/4) exp(-x^2 / (4*eta^2)) = sqrt(delta_eta(x))``.
    Every operator ``A_PSD(E) = B(E)^H B(E)`` is **strictly Hermitian PSD** with
    low numerical rank near band edges/gaps and strictly ``O(M)`` matvec complexity.
    """
    eta = float(broadening_eV)
    if not (math.isfinite(eta) and eta > 0.0):
        raise ValueError(f"broadening_eV must be finite and positive, got {broadening_eV}.")
    temp_k = float(temperature_K)
    if not (math.isfinite(temp_k) and temp_k >= 0.0):
        raise ValueError(f"temperature_K must be finite and >= 0, got {temperature_K}.")
    if not exact_full_trace and int(n_hutchpp_probes) < 6:
        raise ValueError(f"n_hutchpp_probes must be >= 6 for Hutch++, got {n_hutchpp_probes}.")

    ax_idx, ax_str = _normalize_axis(axis)
    dim = int(stencil.dimension)
    local_dim = int(stencil.local_dim)
    np_dtype, dtype_label = _resolve_complex_dtype(dtype)
    resolved_backend, cp = _resolve_backend(backend, stencil)
    is_gpu = resolved_backend == "gpu"
    active_mask = _get_stencil_active_atom_mask(stencil)

    vol_A3 = float(cell_volume_A3) if cell_volume_A3 is not None else _infer_cell_volume_A3(stencil, active_mask)
    if not (math.isfinite(vol_A3) and vol_A3 > 0.0):
        raise ValueError(f"cell_volume_A3 must be finite and positive, got {vol_A3}.")

    if is_gpu:
        assert cp is not None
        _gpu_sync(cp)
    t0 = time.perf_counter()

    matvec_count = 0
    if bounds is not None:
        a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil, bounds)
    else:
        raw_lb, lanczos_mvs = _estimate_spectral_bounds_lanczos_with_telemetry(
            stencil,
            n_steps=36,
            safety_pad_frac=0.015,
            backend=resolved_backend,
            dtype=dtype_label,
            seed=int(seed),
        )
        matvec_count += lanczos_mvs
        a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil, raw_lb, bounds_eps=0.005)

    e_nodes, q_weights = _build_thermal_quadrature(
        float(fermi_eV),
        temp_k,
        broadening_eV=eta,
        n_quad=n_quad,
        thermal_window_kT=float(thermal_window_kT),
        normalize_weights=bool(normalize_quad_weights),
        quad_rule=quad_rule,
    )

    coeff_tol = 1e-13 if dtype_label == "c128" else 1e-7
    cheb_list = [
        _gaussian_sqrt_cheb_coeffs(float(eq), eta, a_scale, b_shift, degree=cheb_degree, coeff_tol=coeff_tol)
        for eq in e_nodes
    ]
    cheb_degrees = tuple(int(c.size) - 1 for c in cheb_list)

    # Preallocate strictly 3 reusable work buffers for applying B(E_q) = g_eta * M_alpha * g_eta
    if is_gpu:
        assert cp is not None
        cp_dt = cp.complex64 if np_dtype == np.complex64 else cp.complex128
        v_tmp = cp.empty(dim, dtype=cp_dt)
        v_w1 = cp.empty(dim, dtype=cp_dt)
        v_w2 = cp.empty(dim, dtype=cp_dt)
    else:
        v_tmp = np.empty(dim, dtype=np_dtype)
        v_w1 = np.empty(dim, dtype=np_dtype)
        v_w2 = np.empty(dim, dtype=np_dtype)

    zero_vac_fn = lambda v: _zero_vacuum_vector_inplace(
        stencil, v, is_gpu=is_gpu, cp=cp, active_mask=active_mask
    )

    quad_traces = np.zeros(e_nodes.size, dtype=np.float64)
    quad_stderrs = np.zeros(e_nodes.size, dtype=np.float64)
    sketch_ranks: List[int] = []
    tail_ratios: List[float] = []
    any_fallback = False

    ss = np.random.SeedSequence(int(seed) ^ 0xDC51)
    quad_seeds = [int(ch.generate_state(1, dtype=np.uint64)[0]) for ch in ss.spawn(e_nodes.size)]

    if exact_full_trace:
        if active_mask is not None:
            active_dof = np.repeat(active_mask, local_dim)
            basis_indices = np.flatnonzero(active_dof).tolist()
        else:
            basis_indices = list(range(dim))

    try:
        for iq, coeffs in enumerate(cheb_list):
            if coeffs.size == 1 and float(coeffs[0]) == 0.0:
                quad_traces[iq] = 0.0
                quad_stderrs[iq] = 0.0
                continue

            # Mutable work-buffer slots because _apply_cheb_poly_real_inplace swaps references
            work_slots = [v_w1, v_w2]
            local_mvs = [0]

            def _apply_B_single(v_in: Any, _c: np.ndarray = coeffs) -> Any:
                # Step 1: v_tmp = g_eta(E_q - H) v_in
                w1, w2, mv1 = _apply_cheb_poly_real_inplace(
                    stencil, v_in, v_tmp, work_slots[0], work_slots[1], _c, a_scale, b_shift,
                    is_gpu=is_gpu, cp=cp, active_mask=active_mask, copy_input_to_work1=True,
                )
                work_slots[0], work_slots[1] = w1, w2
                local_mvs[0] += mv1
                # Step 2: w1 = M_alpha v_tmp
                work_slots[0] = apply_velocity_matvec(
                    stencil, v_tmp, ax_idx, out=work_slots[0], is_gpu=is_gpu, cp=cp
                )
                local_mvs[0] += 1
                # Step 3: v_out = g_eta(E_q - H) w1
                if is_gpu:
                    assert cp is not None
                    v_out = cp.empty(dim, dtype=cp_dt)
                else:
                    v_out = np.empty(dim, dtype=np_dtype)
                w1, w2, mv2 = _apply_cheb_poly_real_inplace(
                    stencil, work_slots[0], v_out, work_slots[0], work_slots[1], _c, a_scale, b_shift,
                    is_gpu=is_gpu, cp=cp, active_mask=active_mask, copy_input_to_work1=False,
                )
                work_slots[0], work_slots[1] = w1, w2
                local_mvs[0] += mv2
                return v_out

            if is_gpu:
                setattr(_apply_B_single, "_is_gpu", True)

            if exact_full_trace:
                tr_acc = 0.0
                if is_gpu:
                    assert cp is not None
                    cp_rdt = cp.float32 if np_dtype == np.complex64 else cp.float64
                    e_vec = cp.empty(dim, dtype=cp_dt)
                else:
                    e_vec = np.empty(dim, dtype=np_dtype)
                for idx in basis_indices:
                    if is_gpu:
                        e_vec.view(cp_rdt)[:] = cp_rdt(0.0)
                        e_vec[idx] = cp_dt(1.0 + 0.0j)
                    else:
                        e_vec.fill(0.0)
                        e_vec[idx] = np_dtype.type(1.0 + 0.0j)
                    bv = _apply_B_single(e_vec)
                    tr_acc += _vec_norm2_f64(bv, is_gpu=is_gpu, cp=cp)
                quad_traces[iq] = tr_acc
                quad_stderrs[iq] = 0.0
            else:
                hpp = hutchpp_trace(
                    apply_A=None,
                    dim=dim,
                    m=int(n_hutchpp_probes),
                    active_mask=active_mask,
                    zero_vacuum_inplace=zero_vac_fn if active_mask is not None else None,
                    sketch_frac=sketch_frac,
                    tail_fallback_thresh=tail_fallback_thresh,
                    auto_fallback=auto_fallback,
                    hermitian=True,
                    batched=False,
                    backend=resolved_backend,
                    dtype=dtype_label,
                    seed=quad_seeds[iq],
                    apply_B=_apply_B_single,
                    apply_B_adj=_apply_B_single,
                )
                quad_traces[iq] = max(0.0, hpp.trace)
                quad_stderrs[iq] = hpp.stderr_est
                sketch_ranks.append(hpp.sketch_rank)
                tail_ratios.append(hpp.sketch_tail_ratio)
                any_fallback = any_fallback or hpp.fallback_triggered

            v_w1, v_w2 = work_slots[0], work_slots[1]
            matvec_count += local_mvs[0]
    finally:
        if is_gpu:
            assert cp is not None
            _gpu_sync(cp)
            del v_tmp, v_w1, v_w2
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass

    pref = SIGMA_PREFACTOR_S_M_EV_A / vol_A3
    sigma_dc = pref * float(np.dot(q_weights, quad_traces))
    sigma_stderr = pref * math.sqrt(float(np.sum((q_weights * quad_stderrs) ** 2)))

    return KuboBastinDCResult(
        sigma_dc_S_m=float(sigma_dc),
        sigma_dc_stderr_S_m=float(sigma_stderr),
        fermi_eV=float(fermi_eV),
        temperature_K=temp_k,
        broadening_eV=eta,
        axis=ax_str,
        cell_volume_A3=vol_A3,
        spectral_bounds=eff_bounds,
        a_scale=float(a_scale),
        b_shift=float(b_shift),
        quad_energies_eV=e_nodes,
        quad_weights=q_weights,
        quad_traces=quad_traces,
        quad_stderrs=quad_stderrs,
        cheb_degrees=cheb_degrees,
        n_hutchpp_probes=0 if exact_full_trace else int(n_hutchpp_probes),
        mean_sketch_rank=float(np.mean(sketch_ranks)) if sketch_ranks else 0.0,
        mean_sketch_tail_ratio=float(np.mean(tail_ratios)) if tail_ratios else 0.0,
        any_fallback_triggered=bool(any_fallback),
        exact_full_trace=bool(exact_full_trace),
        matvec_count=int(matvec_count),
        elapsed_s=float(time.perf_counter() - t0),
        backend=resolved_backend,
        dtype=dtype_label,
        dimension=dim,
    )


# ---------------------------------------------------------------------------
# 3. Band-Edge Hutch++ Optical Conductivity & Lattice f-Sum Rule Verifier
# ---------------------------------------------------------------------------

@dataclass
class KuboHutchPPOpticalResult:
    """Result container for band-edge Chebyshev-filtered Hutch++ optical conductivity."""

    omega_eV: np.ndarray
    sigma_re_S_m: np.ndarray
    sigma_re_stderr_S_m: np.ndarray
    alpha_cm1: np.ndarray
    fermi_eV: float
    temperature_K: float
    broadening_eV: float
    axis: str
    cell_volume_A3: float
    refractive_index: float
    spectral_bounds: Tuple[float, float]
    a_scale: float
    b_shift: float
    n_hutchpp_probes: int
    mean_sketch_rank: float
    mean_sketch_tail_ratio: float
    any_fallback_triggered: bool
    exact_full_trace: bool
    matvec_count: int
    elapsed_s: float
    backend: str
    dtype: str
    dimension: int
    n_quad_energy_min_used: int = 0
    n_quad_energy_max_used: int = 0
    quad_undersampling_upgraded: bool = False


def compute_kubo_hutchpp_optical(
    stencil: MatrixFreeStencilProtocol,
    *,
    axis: Union[int, str] = "x",
    fermi_eV: float = 0.0,
    temperature_K: float = 300.0,
    omega_eV: Optional[Sequence[float] | np.ndarray] = None,
    broadening_eV: float = 0.04,
    n_hutchpp_probes: int = 24,
    n_quad_energy: Optional[int] = None,
    energy_window: Optional[Tuple[float, float]] = None,
    cheb_degree: Optional[int] = None,
    bounds: Optional[Tuple[float, float]] = None,
    cell_volume_A3: Optional[float] = None,
    refractive_index: float = 3.5,
    sketch_frac: float = 1.0 / 3.0,
    tail_fallback_thresh: float = 0.5,
    auto_fallback: bool = True,
    backend: str = "auto",
    dtype: str = "c64",
    seed: int = 1729,
    exact_full_trace: bool = False,
    enforce_quad_convergence: bool = True,
) -> KuboHutchPPOpticalResult:
    """Band-edge optical conductivity ``Re[sigma_{alpha,alpha}(omega)]`` via Bandpass-Projected Time-Domain Hutch++.

    Evaluates the exact finite-temperature Kubo-Greenwood optical response across
    ALL requested photon energies ``omega_eV`` simultaneously without energy-quadrature
    aliasing or outer-Fermi thermal smearing, using the exact operator-embedded
    bandpass correlation identity:

    .. math::

        C_{\\text{bp}}(\\tilde{t})
        = \\operatorname{Tr}\\!\\Bigl[
            P_c(H)\\, e^{+i H \\tilde{t}} M_\\alpha Q_v(H) e^{-i H \\tilde{t}} M_\\alpha\\, P_c(H)
          \\Bigr],
        \\quad
        P_c(E) = \\sqrt{(1 - f(E)) W_c(E)},
        \\quad
        Q_v(E) = f(E) W_v(E),

    where ``W_c(E)`` and ``W_v(E)`` are smooth ``erfc`` flat-top spectral bandpasses
    covering all transitions with ``|E_n - E_m| <= omega_max + O(eta)``. Because
    ``P_c(H)`` projects out deep valence bands and high-energy continuum states while
    a band-edge-weighted sketch ``W_edge(H)`` prioritizes low-lying conduction states
    near ``E_F``, Hutch++ deflation ``Q = orth(W_edge(H) S)`` captures discrete
    band-edge eigenstates (e.g. ``1S_e``/``1P_e`` CQD manifolds) deterministically
    while evaluating the residual with deflated probes ``(I - Q Q^H) G`` via exact
    Chebyshev-Bessel time propagation ``exp(-i H dt)`` and Gaussian-windowed sine
    reconstruction.

    Note: ``n_quad_energy`` is retained for API compatibility; legacy under-sampled
    values (e.g. ``n_quad_energy=4``) are automatically replaced by converged
    bandpass Chebyshev-Bessel time integration (reported via
    ``quad_undersampling_upgraded``).
    """
    eta = float(broadening_eV)
    if not (math.isfinite(eta) and eta > 0.0):
        raise ValueError(f"broadening_eV must be finite and positive, got {broadening_eV}.")
    temp_k = float(temperature_K)
    if not (math.isfinite(temp_k) and temp_k >= 0.0):
        raise ValueError(f"temperature_K must be finite and >= 0, got {temperature_K}.")
    if not (math.isfinite(float(refractive_index)) and float(refractive_index) > 0.0):
        raise ValueError(f"refractive_index must be positive, got {refractive_index}.")
    if not exact_full_trace and int(n_hutchpp_probes) < 6:
        raise ValueError(f"n_hutchpp_probes must be >= 6 for Hutch++, got {n_hutchpp_probes}.")
    sf = float(sketch_frac)
    if not (math.isfinite(sf) and 0.0 < sf < 0.5):
        raise ValueError(f"sketch_frac must satisfy 0 < sketch_frac < 0.5, got {sketch_frac}.")

    ax_idx, ax_str = _normalize_axis(axis)
    dim = int(stencil.dimension)
    local_dim = int(stencil.local_dim)
    np_dtype, dtype_label = _resolve_complex_dtype(dtype)
    resolved_backend, cp = _resolve_backend(backend, stencil)
    is_gpu = resolved_backend == "gpu"
    active_mask = _get_stencil_active_atom_mask(stencil)

    vol_A3 = float(cell_volume_A3) if cell_volume_A3 is not None else _infer_cell_volume_A3(stencil, active_mask)
    if not (math.isfinite(vol_A3) and vol_A3 > 0.0):
        raise ValueError(f"cell_volume_A3 must be finite and positive, got {vol_A3}.")

    if omega_eV is None:
        w_grid = np.array([0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)
    else:
        w_grid = np.asarray(omega_eV, dtype=np.float64).reshape(-1)
    if w_grid.size < 1 or np.any(w_grid < 0.0):
        raise ValueError("omega_eV must be a non-empty 1D array of non-negative photon energies.")

    if is_gpu:
        assert cp is not None
        _gpu_sync(cp)
    t0 = time.perf_counter()

    matvec_count = 0
    if bounds is not None:
        a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil, bounds)
    else:
        raw_lb, lanczos_mvs = _estimate_spectral_bounds_lanczos_with_telemetry(
            stencil,
            n_steps=36,
            safety_pad_frac=0.015,
            backend=resolved_backend,
            dtype=dtype_label,
            seed=int(seed),
        )
        matvec_count += lanczos_mvs
        a_scale, b_shift, eff_bounds = _resolve_spectral_bounds(stencil, raw_lb, bounds_eps=0.005)

    dof_mask_bool = _prepare_active_dof_mask(active_mask, dim)
    n_active_dof = int(np.count_nonzero(dof_mask_bool)) if dof_mask_bool is not None else dim
    if n_active_dof == 0:
        zeros = np.zeros(w_grid.size, dtype=np.float64)
        return KuboHutchPPOpticalResult(
            omega_eV=w_grid,
            sigma_re_S_m=zeros,
            sigma_re_stderr_S_m=zeros.copy(),
            alpha_cm1=zeros.copy(),
            fermi_eV=float(fermi_eV),
            temperature_K=temp_k,
            broadening_eV=eta,
            axis=ax_str,
            cell_volume_A3=vol_A3,
            refractive_index=float(refractive_index),
            spectral_bounds=eff_bounds,
            a_scale=float(a_scale),
            b_shift=float(b_shift),
            n_hutchpp_probes=0 if exact_full_trace else int(n_hutchpp_probes),
            mean_sketch_rank=0.0,
            mean_sketch_tail_ratio=0.0,
            any_fallback_triggered=False,
            exact_full_trace=bool(exact_full_trace),
            matvec_count=int(matvec_count),
            elapsed_s=float(time.perf_counter() - t0),
            backend=resolved_backend,
            dtype=dtype_label,
            dimension=dim,
            n_quad_energy_min_used=0,
            n_quad_energy_max_used=0,
            quad_undersampling_upgraded=False,
        )

    is_hi = bool(exact_full_trace or dtype_label == "c128")
    kt = KB_EV_PER_K * temp_k
    w_min = float(np.min(w_grid))
    w_max = float(np.max(w_grid))

    tol_f = 1e-11 if is_hi else 1e-5
    r_eta = 6.5 if is_hi else 4.5
    r_T = 16.0 if is_hi else 10.0
    max_poly_deg = 4096 if is_hi else 2400

    # Resolve exact thermal width k_B*T cleanly (bounded smoothly only at cryogenic T < ~115 K)
    sigma_f_target = kt if kt >= 0.010 else max(kt, min(0.012, 0.25 * eta))
    deg_f_req = int(math.ceil((math.log(1.0 / tol_f) + 3.0) * a_scale / max(math.pi * sigma_f_target, 1e-5)))
    if cheb_degree is not None:
        deg_f = max(64, int(cheb_degree))
    else:
        deg_f = max(64, min(max_poly_deg, deg_f_req))
    sigma_f = max(sigma_f_target, 3.5 * a_scale / float(deg_f))

    # Smooth active optical bandpass windows covering both absorption & stimulated emission
    e_c_lo = float(fermi_eV) - r_T * sigma_f - r_eta * eta
    e_c_hi = float(fermi_eV) + w_max + r_T * sigma_f + r_eta * eta
    e_v_lo = float(fermi_eV) - w_max - r_T * sigma_f - r_eta * eta
    e_v_hi = float(fermi_eV) + r_T * sigma_f + r_eta * eta

    if energy_window is not None:
        ew_lo = float(energy_window[0])
        ew_hi = float(energy_window[1])
        e_v_lo = max(e_v_lo, ew_lo - r_eta * eta)
        e_v_hi = min(e_v_hi, ew_hi + r_eta * eta)
        e_c_lo = max(e_c_lo, ew_lo + w_min - r_eta * eta)
        e_c_hi = min(e_c_hi, ew_hi + w_max + r_eta * eta)

    roll_eV = max(0.10, 2.0 * eta)
    n_pad = math.sqrt(2.0 * math.log(1.0 / min(tol_f, 1e-6)))
    deg_r = int(math.ceil((math.sqrt(2.0 * math.log(1.0 / tol_f)) + 2.0) * a_scale / max(roll_eV, 1e-5)))
    deg_poly = deg_f if cheb_degree is not None else max(deg_f, min(max_poly_deg, deg_r))

    c_Pc = _bandpass_fermi_cheb_coeffs(
        e_c_lo, e_c_hi, roll_eV, float(fermi_eV), sigma_f, -1, a_scale, b_shift,
        power=0.5, degree=deg_poly, coeff_tol=tol_f,
    )
    c_Qv = _bandpass_fermi_cheb_coeffs(
        e_v_lo, e_v_hi, roll_eV, float(fermi_eV), sigma_f, +1, a_scale, b_shift,
        power=1.0, degree=deg_poly, coeff_tol=tol_f,
    )
    c_Wedge = _bandpass_fermi_cheb_coeffs(
        e_c_lo, e_c_hi, roll_eV, float(fermi_eV), sigma_f, -1, a_scale, b_shift,
        power=0.5, edge_decay=4.0, edge_scale_eV=max(w_max, 0.5),
        degree=deg_poly, coeff_tol=tol_f,
    )

    # Bandpass-tight Nyquist time step & converged Gaussian time horizon W(t_max) <= win_tol
    e_c_top = min(eff_bounds[1], e_c_hi + 2.0 * n_pad * roll_eV)
    e_v_bot = max(eff_bounds[0], e_v_lo - 2.0 * n_pad * roll_eV)
    de_max = min(2.0 * a_scale, max(e_c_top - e_v_bot, 2.0 * w_max + 4.0 * eta))
    e_nyq = max(0.55 * (de_max + w_max + 6.0 * eta), 2.0 * w_max + 4.0 * eta, 3.0)
    dt_eV_inv = math.pi / e_nyq
    win_tol = 1e-10 if is_hi else 1e-4
    t_max = math.sqrt(-2.0 * math.log(win_tol)) / eta
    n_t = max(8, int(math.ceil(t_max / dt_eV_inv)) + 1)
    t_grid = np.arange(n_t, dtype=np.float64) * dt_eV_inv
    bessel_c = chebyshev_bessel_propagator_coeffs(
        a_scale * dt_eV_inv, bessel_tol=1e-13 if is_hi else 1e-6
    )

    # Telemetry for legacy callers passing under-sampled n_quad_energy (e.g. n_quad_energy=4)
    spacing_eta = 0.45 if is_hi else 0.75
    nq_legacy_min = max(5, int(math.ceil((w_max + 2.0 * r_T * sigma_f) / (spacing_eta * eta))) + 1)
    quad_upgraded = bool(
        enforce_quad_convergence and (n_quad_energy is not None) and (int(n_quad_energy) < nq_legacy_min)
    )

    empty_filter = (
        (e_c_hi <= e_c_lo)
        or (e_v_hi <= e_v_lo)
        or (c_Pc.size == 1 and float(c_Pc[0]) == 0.0)
        or (c_Qv.size == 1 and float(c_Qv[0]) == 0.0)
    )
    if empty_filter:
        zeros = np.zeros(w_grid.size, dtype=np.float64)
        return KuboHutchPPOpticalResult(
            omega_eV=w_grid,
            sigma_re_S_m=zeros,
            sigma_re_stderr_S_m=zeros.copy(),
            alpha_cm1=zeros.copy(),
            fermi_eV=float(fermi_eV),
            temperature_K=temp_k,
            broadening_eV=eta,
            axis=ax_str,
            cell_volume_A3=vol_A3,
            refractive_index=float(refractive_index),
            spectral_bounds=eff_bounds,
            a_scale=float(a_scale),
            b_shift=float(b_shift),
            n_hutchpp_probes=0 if exact_full_trace else int(n_hutchpp_probes),
            mean_sketch_rank=0.0,
            mean_sketch_tail_ratio=0.0,
            any_fallback_triggered=False,
            exact_full_trace=bool(exact_full_trace),
            matvec_count=int(matvec_count),
            elapsed_s=float(time.perf_counter() - t0),
            backend=resolved_backend,
            dtype=dtype_label,
            dimension=dim,
            n_quad_energy_min_used=int(n_t),
            n_quad_energy_max_used=int(n_t),
            quad_undersampling_upgraded=quad_upgraded,
        )

    if is_gpu:
        assert cp is not None
        cp_dt = cp.complex64 if np_dtype == np.complex64 else cp.complex128
        cp_rdt = cp.float32 if np_dtype == np.complex64 else cp.float64
        v_tmp = cp.empty(dim, dtype=cp_dt)
        v_w1 = cp.empty(dim, dtype=cp_dt)
        v_w2 = cp.empty(dim, dtype=cp_dt)
    else:
        cp_dt = None
        cp_rdt = None
        v_tmp = np.empty(dim, dtype=np_dtype)
        v_w1 = np.empty(dim, dtype=np_dtype)
        v_w2 = np.empty(dim, dtype=np_dtype)

    zero_vac_fn = (
        (lambda v: _zero_vacuum_vector_inplace(stencil, v, is_gpu=is_gpu, cp=cp, active_mask=active_mask))
        if active_mask is not None
        else None
    )
    work_slots = [v_w1, v_w2]
    local_mvs = [0]
    zero_n2_tol = 1e-28 if is_hi else 1e-14
    eig_res_tol = (1e-8 if is_hi else 1e-4) * eta

    def _alloc_vec() -> Any:
        if is_gpu:
            assert cp is not None and cp_dt is not None
            return cp.empty(dim, dtype=cp_dt)
        return np.empty(dim, dtype=np_dtype)

    def _alloc_zeros() -> Any:
        if is_gpu:
            assert cp is not None and cp_dt is not None and cp_rdt is not None
            v = cp.empty(dim, dtype=cp_dt)
            v.view(cp_rdt)[:] = cp_rdt(0.0)
            return v
        return np.zeros(dim, dtype=np_dtype)

    def _apply_poly(v_in: Any, coeffs: np.ndarray) -> Any:
        v_out = _alloc_vec()
        w1, w2, mv = _apply_cheb_poly_real_inplace(
            stencil, v_in, v_out, work_slots[0], work_slots[1], coeffs, a_scale, b_shift,
            is_gpu=is_gpu, cp=cp, active_mask=active_mask, copy_input_to_work1=True,
        )
        work_slots[0], work_slots[1] = w1, w2
        local_mvs[0] += mv
        return v_out

    def _eval_corr_vec(
        v_in: Any,
        *,
        ritz_E: Optional[float] = None,
        ritz_res: float = 1.0,
    ) -> np.ndarray:
        in_n2 = _vec_norm2_f64(v_in, is_gpu=is_gpu, cp=cp)
        psi = _apply_poly(v_in, c_Pc)
        psi_n2 = _vec_norm2_f64(psi, is_gpu=is_gpu, cp=cp)
        if psi_n2 <= zero_n2_tol:
            return np.zeros(n_t, dtype=np.complex128)
        mpsi = apply_velocity_matvec(stencil, psi, ax_idx, out=v_tmp, is_gpu=is_gpu, cp=cp)
        local_mvs[0] += 1
        phi = _apply_poly(mpsi, c_Qv)
        if _vec_norm2_f64(phi, is_gpu=is_gpu, cp=cp) <= zero_n2_tol:
            return np.zeros(n_t, dtype=np.complex128)

        corr = np.zeros(n_t, dtype=np.complex128)
        # Guard Ritz fast path against relative residual blowup when P_c strongly attenuates v_in
        ritz_psi_safe = (psi_n2 >= 0.25 * max(in_n2, 1e-30))
        if (ritz_E is not None) and (ritz_res < eig_res_tol) and ritz_psi_safe:
            # Converged Ritz eigenstate fast path: psi(t) = exp(-i*E*t) psi(0) -> half propagations!
            mpsi_fixed = _alloc_vec()
            if is_gpu:
                assert cp_rdt is not None
                mpsi_fixed.view(cp_rdt)[:] = mpsi.view(cp_rdt)
            else:
                np.copyto(mpsi_fixed, mpsi)
            for it in range(n_t):
                if it > 0:
                    w1, w2, mv2 = _propagate_chebyshev_bessel_inplace(
                        stencil, phi, work_slots[0], work_slots[1], bessel_c, a_scale, b_shift,
                        is_gpu=is_gpu, cp=cp, active_mask=active_mask,
                    )
                    work_slots[0], work_slots[1] = w1, w2
                    local_mvs[0] += mv2
                corr[it] = np.exp(1j * float(ritz_E) * t_grid[it]) * _vec_vdot_c128(
                    mpsi_fixed, phi, is_gpu=is_gpu, cp=cp
                )
        else:
            for it in range(n_t):
                if it > 0:
                    w1, w2, mv1 = _propagate_chebyshev_bessel_inplace(
                        stencil, psi, work_slots[0], work_slots[1], bessel_c, a_scale, b_shift,
                        is_gpu=is_gpu, cp=cp, active_mask=active_mask,
                    )
                    w1, w2, mv2 = _propagate_chebyshev_bessel_inplace(
                        stencil, phi, w1, w2, bessel_c, a_scale, b_shift,
                        is_gpu=is_gpu, cp=cp, active_mask=active_mask,
                    )
                    work_slots[0], work_slots[1] = w1, w2
                    local_mvs[0] += mv1 + mv2
                mphi = apply_velocity_matvec(stencil, phi, ax_idx, out=v_tmp, is_gpu=is_gpu, cp=cp)
                local_mvs[0] += 1
                corr[it] = _vec_vdot_c128(psi, mphi, is_gpu=is_gpu, cp=cp)
        return corr

    sigma_re = np.zeros(w_grid.size, dtype=np.float64)
    sigma_stderr = np.zeros(w_grid.size, dtype=np.float64)
    sketch_rank_val = 0
    tail_ratio_val = 0.0
    any_fallback = False

    try:
        if exact_full_trace:
            if active_mask is not None:
                basis_indices = np.flatnonzero(np.repeat(active_mask, local_dim)).tolist()
            else:
                basis_indices = list(range(dim))
            corr_tot = np.zeros(n_t, dtype=np.complex128)
            e_vec = _alloc_zeros()
            for idx in basis_indices:
                if is_gpu:
                    assert cp_dt is not None and cp_rdt is not None
                    e_vec.view(cp_rdt)[:] = cp_rdt(0.0)
                    e_vec[idx] = cp_dt(1.0 + 0.0j)
                else:
                    e_vec.fill(0.0)
                    e_vec[idx] = np_dtype.type(1.0 + 0.0j)
                corr_tot += _eval_corr_vec(e_vec)
            sigma_re = _reconstruct_sigma_from_corr(
                corr_tot, t_grid, w_grid, eta, vol_A3, lineshape="gaussian"
            )
            sketch_rank_val = len(basis_indices)
            tail_ratio_val = 0.0
        else:
            ss = np.random.SeedSequence(int(seed) ^ 0x0971)
            ss_sketch, ss_hutch = ss.spawn(2)
            rng_sketch = np.random.default_rng(ss_sketch)
            rng_hutch = np.random.default_rng(ss_hutch)

            m_budget = int(n_hutchpp_probes)
            k_target = max(1, min(int(m_budget * sf), (m_budget - 1) // 2, n_active_dof))
            g_probes = max(2, m_budget - k_target)

            # Phase 1: Band-edge weighted conduction-manifold sketch Q = orth(W_edge(H) S)
            Y_list: List[Any] = []
            max_y_norm = 0.0
            for _ in range(k_target):
                s_vec = _draw_probe_vector(
                    dim, rng_sketch, probe_dist="random_phase", np_dtype=np_dtype,
                    is_gpu=is_gpu, cp=cp, dof_mask_real=None, zero_vacuum_inplace=zero_vac_fn,
                )
                y_vec = _apply_poly(s_vec, c_Wedge)
                max_y_norm = max(max_y_norm, math.sqrt(max(0.0, _vec_norm2_f64(y_vec, is_gpu=is_gpu, cp=cp))))
                Y_list.append(y_vec)

            rank_tol = 1e-11 if is_hi else 1e-5
            Q_list: List[Any] = []
            for y_vec in Y_list:
                _mgs2_append_vector(
                    Q_list, y_vec, rank_tol=rank_tol, ref_norm=max_y_norm,
                    is_gpu=is_gpu, cp=cp, dof_mask_real=None, zero_vacuum_inplace=zero_vac_fn,
                )
            sketch_rank_val = len(Q_list)

            # Rayleigh-Ritz rotation inside Q (costs only `rank` matvecs) to expose isolated bound states
            ritz_E_list: List[Optional[float]] = [None] * sketch_rank_val
            ritz_res_list: List[float] = [1.0] * sketch_rank_val
            if sketch_rank_val > 0:
                HQ_list: List[Any] = []
                for q in Q_list:
                    if is_gpu:
                        hq = _alloc_vec()
                        res_mv = stencil.matvec_gpu(q, hq)
                        if res_mv is not None:
                            hq = res_mv.reshape(-1)
                    else:
                        hq = np.asarray(stencil.matvec_cpu(q), dtype=np_dtype).reshape(-1).copy()
                    _zero_vacuum_vector_inplace(stencil, hq, is_gpu=is_gpu, cp=cp, active_mask=active_mask)
                    HQ_list.append(hq)
                local_mvs[0] += sketch_rank_val

                H_sub = np.zeros((sketch_rank_val, sketch_rank_val), dtype=np.complex128)
                for i in range(sketch_rank_val):
                    for j in range(sketch_rank_val):
                        H_sub[i, j] = _vec_vdot_c128(Q_list[i], HQ_list[j], is_gpu=is_gpu, cp=cp)
                H_sub = 0.5 * (H_sub + H_sub.conj().T)
                ev_r, U_r = sp_linalg.eigh(H_sub)

                Q_rot: List[Any] = []
                for j in range(sketch_rank_val):
                    qj = _alloc_zeros()
                    hqj = _alloc_zeros()
                    for i in range(sketch_rank_val):
                        u_ij = complex(U_r[i, j])
                        if u_ij != 0.0:
                            _vec_axpy_inplace(qj, u_ij, Q_list[i], is_gpu=is_gpu, cp=cp)
                            _vec_axpy_inplace(hqj, u_ij, HQ_list[i], is_gpu=is_gpu, cp=cp)
                    _vec_axpy_inplace(hqj, complex(-float(ev_r[j])), qj, is_gpu=is_gpu, cp=cp)
                    r_norm = math.sqrt(max(0.0, _vec_norm2_f64(hqj, is_gpu=is_gpu, cp=cp)))
                    Q_rot.append(qj)
                    ritz_E_list[j] = float(ev_r[j])
                    ritz_res_list[j] = r_norm
                Q_list = Q_rot

            # Phase 2: Exact deterministic trace over deflated band-edge subspace Q
            corr_det = np.zeros(n_t, dtype=np.complex128)
            for j, q in enumerate(Q_list):
                corr_det += _eval_corr_vec(q, ritz_E=ritz_E_list[j], ritz_res=ritz_res_list[j])

            # Phase 3: Deflated residual Hutchinson probes on (I - Q Q^H)
            corr_res_mean = np.zeros(n_t, dtype=np.complex128)
            if sketch_rank_val < n_active_dof:
                sig_samples = np.zeros((g_probes, w_grid.size), dtype=np.float64)
                for l_idx in range(g_probes):
                    g_vec = _draw_probe_vector(
                        dim, rng_hutch, probe_dist="random_phase", np_dtype=np_dtype,
                        is_gpu=is_gpu, cp=cp, dof_mask_real=None, zero_vacuum_inplace=zero_vac_fn,
                    )
                    _project_perp_inplace(
                        g_vec, Q_list, is_gpu=is_gpu, cp=cp,
                        dof_mask_real=None, zero_vacuum_inplace=zero_vac_fn,
                    )
                    corr_l = _eval_corr_vec(g_vec)
                    corr_res_mean += corr_l
                    sig_samples[l_idx] = _reconstruct_sigma_from_corr(
                        corr_l, t_grid, w_grid, eta, vol_A3, lineshape="gaussian"
                    )
                corr_res_mean /= float(g_probes)
                if g_probes >= 2:
                    sigma_stderr = np.std(sig_samples, axis=0, ddof=1) / math.sqrt(float(g_probes))

            corr_tot = corr_det + corr_res_mean
            sigma_re = _reconstruct_sigma_from_corr(
                corr_tot, t_grid, w_grid, eta, vol_A3, lineshape="gaussian"
            )
            tr_det_0 = max(0.0, float(corr_det[0].real))
            tr_res_0 = max(0.0, float(corr_res_mean[0].real))
            tail_ratio_val = tr_res_0 / max(tr_det_0 + tr_res_0, 1e-30)
            any_fallback = bool(auto_fallback and (tail_ratio_val > float(tail_fallback_thresh)))
    finally:
        matvec_count += local_mvs[0]
        if is_gpu:
            assert cp is not None
            _gpu_sync(cp)
            del v_tmp, v_w1, v_w2, work_slots
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass

    alpha_cm1 = (ALPHA_FROM_SIGMA_CM1 / float(refractive_index)) * sigma_re

    return KuboHutchPPOpticalResult(
        omega_eV=w_grid,
        sigma_re_S_m=sigma_re,
        sigma_re_stderr_S_m=sigma_stderr,
        alpha_cm1=alpha_cm1,
        fermi_eV=float(fermi_eV),
        temperature_K=temp_k,
        broadening_eV=eta,
        axis=ax_str,
        cell_volume_A3=vol_A3,
        refractive_index=float(refractive_index),
        spectral_bounds=eff_bounds,
        a_scale=float(a_scale),
        b_shift=float(b_shift),
        n_hutchpp_probes=0 if exact_full_trace else int(n_hutchpp_probes),
        mean_sketch_rank=float(sketch_rank_val),
        mean_sketch_tail_ratio=float(tail_ratio_val),
        any_fallback_triggered=bool(any_fallback),
        exact_full_trace=bool(exact_full_trace),
        matvec_count=int(matvec_count),
        elapsed_s=float(time.perf_counter() - t0),
        backend=resolved_backend,
        dtype=dtype_label,
        dimension=dim,
        n_quad_energy_min_used=int(n_t),
        n_quad_energy_max_used=int(n_t),
        quad_undersampling_upgraded=bool(quad_upgraded),
    )


# ---------------------------------------------------------------------------
# Optical f-Sum Rule Verifier (Exact Lattice Diamagnetic Kinetic Energy)
# ---------------------------------------------------------------------------

@dataclass
class OpticalFSumRuleResult:
    """Result container for exact lattice optical f-sum rule verification."""

    lhs_integral_S_m_eV: float
    rhs_diamagnetic_S_m_eV: float
    lhs_integral_S_m_rad_s: float
    rhs_diamagnetic_S_m_rad_s: float
    diamagnetic_expectation_eV_A2: float
    relative_error: float
    passed: bool
    rtol: float
    axis: str
    fermi_eV: float
    temperature_K: float
    cell_volume_A3: float


def _peierls_zincblende_diamagnetic_cpu(
    stencil: Any,
    x: np.ndarray,
    axis_idx: int,
) -> np.ndarray:
    """Exact diamagnetic kinetic operator ``D_{aa} = d^2H/dk_a^2 = -[r_a, [r_a, H]]`` (eV*A^2) on zincblende."""
    from kane3d.gpu_tb.stencil_cuda import PRIMITIVE_BOND_DIRS, PRIMITIVE_BOND_OFFSETS

    arr = np.asarray(x)
    grid_full = (*stencil.grid_shape, 2, int(stencil.local_dim))
    orig_shape = arr.shape
    cdt = np.dtype(np.complex64) if arr.dtype in (np.dtype(np.complex64), np.dtype(np.float32)) else np.dtype(np.complex128)
    x_grid = arr.astype(cdt, copy=False).reshape(grid_full)

    ldim = int(stencil.local_dim)
    n_prim = int(stencil.n_prim)
    dist_A = (math.sqrt(3.0) * 0.25) * float(stencil.a_ref_A)

    is_wall_flat = np.unpackbits(stencil.cation_bits, bitorder="little")[:n_prim].astype(bool, copy=False)
    n_barrier = int(getattr(stencil, "n_barrier_cations", int(np.count_nonzero(is_wall_flat))))
    has_core = n_barrier < n_prim
    has_wall = n_barrier > 0
    core_idx = ~is_wall_flat if (has_core and has_wall) else None

    x_an = x_grid[..., 0, :]
    x_cat_flat = x_grid[..., 1, :].reshape(n_prim, ldim)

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
        # d^2/dk_a^2 (e^{+-i k.d} T_b) = -d_alpha^2 * e^{+-i k.d} T_b
        neg_d2 = -(d_alpha * d_alpha)
        fac_an = cdt.type(neg_d2 * phases[b])
        fac_cat = cdt.type(neg_d2 * np.conj(phases[b]))

        Tc_T = stencil._hop_core_spin_T[b].astype(cdt, copy=False)
        Tw_T = stencil._hop_wall_spin_T[b].astype(cdt, copy=False)
        Tc = stencil._hop_core_spin[b].astype(cdt, copy=False)
        Tw = stencil._hop_wall_spin[b].astype(cdt, copy=False)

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
    return y_out


def verify_optical_f_sum_rule(
    H_or_stencil: Any,
    omega_eV: Sequence[float] | np.ndarray,
    sigma_re_S_m: Sequence[float] | np.ndarray,
    *,
    fermi_eV: float = 0.0,
    temperature_K: float = 300.0,
    cell_volume_A3: Optional[float] = None,
    axis: Union[int, str] = "x",
    positions_A: Optional[np.ndarray] = None,
    diamagnetic_op: Optional[Any] = None,
    rtol: float = 1e-2,
    exact_full_trace: bool = False,
    n_hutchpp_probes: int = 24,
    fermi_degree: Optional[int] = None,
    bounds: Optional[Tuple[float, float]] = None,
    backend: str = "cpu",
    dtype: str = "c128",
    seed: int = 1729,
) -> OpticalFSumRuleResult:
    """Verify the exact lattice optical ``f``-sum rule against diamagnetic kinetic energy.

    Checks:

    .. math::

        \\int_0^\\infty \\operatorname{Re}\\sigma_{\\alpha\\alpha}(\\omega)\\,d\\omega
        = \\frac{\\pi e^2}{2 \\hbar^2 \\Omega}
          \\operatorname{Tr}\\!\\bigl[ f(H)\\, D_{\\alpha\\alpha} \\bigr],
        \\qquad
        D_{\\alpha\\alpha} = -\\bigl[r_\\alpha, [r_\\alpha, H]\\bigr]
        = \\frac{\\partial^2 H}{\\partial k_\\alpha^2}

    (in ``eV * A^2`` units, equivalently
    ``int_0^inf Re[sigma(E_w)] dE_w = (SIGMA_PREFACTOR_S_M_EV_A / (2 * Omega)) * <D_{aa}>``).
    For open finite systems (such as colloidal QDs) and filled-band insulators
    the Drude weight vanishes identically and this relation holds to the
    quadrature / broadening discretization floor.
    """
    ax_idx, ax_str = _normalize_axis(axis)
    w_arr = np.asarray(omega_eV, dtype=np.float64).reshape(-1)
    s_arr = np.asarray(sigma_re_S_m, dtype=np.float64).reshape(-1)
    if w_arr.size < 2 or w_arr.size != s_arr.size:
        raise ValueError("omega_eV and sigma_re_S_m must be 1D arrays of equal length >= 2.")
    order = np.argsort(w_arr)
    w_sorted = w_arr[order]
    s_sorted = s_arr[order]
    lhs_eV = float(np.trapezoid(s_sorted, w_sorted))

    kt = KB_EV_PER_K * float(temperature_K)

    # Case 1: Dense 2D Hamiltonian matrix
    if isinstance(H_or_stencil, np.ndarray) and H_or_stencil.ndim == 2:
        H_mat = 0.5 * (
            np.asarray(H_or_stencil, dtype=np.complex128)
            + np.asarray(H_or_stencil, dtype=np.complex128).conj().T
        )
        dim = int(H_mat.shape[0])
        vol = float(cell_volume_A3) if cell_volume_A3 is not None else 1.0
        if diamagnetic_op is not None:
            if callable(diamagnetic_op):
                D_mat = np.column_stack(
                    [np.asarray(diamagnetic_op(np.eye(dim, dtype=np.complex128)[:, j])) for j in range(dim)]
                )
            else:
                D_mat = np.asarray(diamagnetic_op, dtype=np.complex128)
        elif positions_A is not None:
            pos = np.asarray(positions_A, dtype=np.float64).reshape(-1)
            if pos.size != dim:
                raise ValueError(f"positions_A length {pos.size} must match H dimension {dim}.")
            # Exact (-[X, [X, H]])_{ij} = -(x_i - x_j)^2 * H_{ij}
            diff = pos[:, None] - pos[None, :]
            D_mat = -(diff * diff) * H_mat
        else:
            raise ValueError(
                "For a dense Hamiltonian H, provide either positions_A (in A) or diamagnetic_op (D_aa = -[r_a,[r_a,H]])."
            )
        D_herm = 0.5 * (D_mat + D_mat.conj().T)
        evals, evecs = sp_linalg.eigh(H_mat)
        f_occ = _fermi_dirac_values(evals, float(fermi_eV), kt)
        d_diag = np.real(np.einsum("ji,jk,ki->i", evecs.conj(), D_herm, evecs))
        diamag_exp = float(np.dot(f_occ, d_diag))
    else:
        # Case 2: Matrix-free stencil (CPU / GPU)
        stencil = H_or_stencil
        dim = int(stencil.dimension)
        local_dim = int(stencil.local_dim)
        active_mask = _get_stencil_active_atom_mask(stencil)
        vol = float(cell_volume_A3) if cell_volume_A3 is not None else _infer_cell_volume_A3(stencil, active_mask)
        np_dtype, dtype_label = _resolve_complex_dtype(dtype)
        resolved_backend, cp = _resolve_backend(backend, stencil)
        is_gpu = resolved_backend == "gpu"

        if bounds is not None:
            a_scale, b_shift, _ = _resolve_spectral_bounds(stencil, bounds)
        else:
            raw_lb, _ = _estimate_spectral_bounds_lanczos_with_telemetry(
                stencil, n_steps=36, safety_pad_frac=0.015, backend=resolved_backend,
                dtype=dtype_label, seed=int(seed),
            )
            a_scale, b_shift, _ = _resolve_spectral_bounds(stencil, raw_lb, bounds_eps=0.005)

        f_deg = (
            int(fermi_degree)
            if fermi_degree is not None
            else max(256, min(4096, int(math.ceil(6.0 * a_scale / max(kt, 0.015)))))
        )
        c_sqrt_f, _, _ = fermi_dirac_chebyshev_coeffs(float(fermi_eV), float(temperature_K), a_scale, b_shift, f_deg)

        def _apply_D(v: Any) -> Any:
            if diamagnetic_op is not None:
                if callable(diamagnetic_op):
                    return diamagnetic_op(v)
                v_host = v.get() if hasattr(v, "get") else np.asarray(v)
                res_h = np.asarray(diamagnetic_op @ v_host.reshape(-1), dtype=np_dtype)
                return cp.asarray(res_h, dtype=v.dtype) if (is_gpu and cp is not None) else res_h
            if positions_A is not None:
                pos = np.asarray(positions_A, dtype=np.float64).reshape(-1)
                v_arr = (v.get() if hasattr(v, "get") else np.asarray(v)).astype(np_dtype, copy=False).reshape(-1)
                hv = np.asarray(stencil.matvec_cpu(v_arr), dtype=np_dtype).reshape(-1)
                h_xv = np.asarray(stencil.matvec_cpu(pos * v_arr), dtype=np_dtype).reshape(-1)
                h_x2v = np.asarray(stencil.matvec_cpu((pos * pos) * v_arr), dtype=np_dtype).reshape(-1)
                res_h = -((pos * pos) * hv - 2.0 * pos * h_xv + h_x2v)
                return cp.asarray(res_h, dtype=v.dtype) if (is_gpu and cp is not None) else res_h
            if all(
                hasattr(stencil, attr)
                for attr in ("hop_core", "hop_wall", "cation_bits", "bond_phases", "a_ref_A", "_hop_core_spin")
            ):
                v_host = v.get() if hasattr(v, "get") else np.asarray(v)
                res_h = _peierls_zincblende_diamagnetic_cpu(stencil, v_host, ax_idx)
                return cp.asarray(res_h, dtype=v.dtype) if (is_gpu and cp is not None) else res_h
            raise ValueError(
                "Could not infer diamagnetic operator D_aa for stencil; pass diamagnetic_op or positions_A."
            )

        if is_gpu:
            assert cp is not None
            cp_dt = cp.complex64 if np_dtype == np.complex64 else cp.complex128
            v_tmp = cp.empty(dim, dtype=cp_dt)
            w1 = cp.empty(dim, dtype=cp_dt)
            w2 = cp.empty(dim, dtype=cp_dt)
        else:
            v_tmp = np.empty(dim, dtype=np_dtype)
            w1 = np.empty(dim, dtype=np_dtype)
            w2 = np.empty(dim, dtype=np_dtype)
        work_slots = [w1, w2]

        def _apply_fD(v_in: Any) -> Any:
            # Hermitian symmetric form: sqrt(f(H)) D_aa sqrt(f(H))
            sw1, sw2, _ = _apply_cheb_poly_real_inplace(
                stencil, v_in, v_tmp, work_slots[0], work_slots[1], c_sqrt_f, a_scale, b_shift,
                is_gpu=is_gpu, cp=cp, active_mask=active_mask, copy_input_to_work1=True,
            )
            work_slots[0], work_slots[1] = sw1, sw2
            dv = _apply_D(v_tmp)
            if is_gpu:
                assert cp is not None
                v_out = cp.empty(dim, dtype=cp_dt)
            else:
                v_out = np.empty(dim, dtype=np_dtype)
            sw1, sw2, _ = _apply_cheb_poly_real_inplace(
                stencil, dv, v_out, work_slots[0], work_slots[1], c_sqrt_f, a_scale, b_shift,
                is_gpu=is_gpu, cp=cp, active_mask=active_mask, copy_input_to_work1=True,
            )
            work_slots[0], work_slots[1] = sw1, sw2
            return v_out

        if is_gpu:
            setattr(_apply_fD, "_is_gpu", True)

        if exact_full_trace:
            if active_mask is not None:
                basis_idx = np.flatnonzero(np.repeat(active_mask, local_dim)).tolist()
            else:
                basis_idx = list(range(dim))
            e_vec = np.zeros(dim, dtype=np_dtype)
            acc = 0.0
            for idx in basis_idx:
                e_vec.fill(0.0)
                e_vec[idx] = np_dtype.type(1.0 + 0.0j)
                e_in = cp.asarray(e_vec) if (is_gpu and cp is not None) else e_vec
                out_v = _apply_fD(e_in)
                acc += float(_vec_vdot_c128(e_in, out_v, is_gpu=is_gpu, cp=cp).real)
            diamag_exp = acc
        else:
            hpp = hutchpp_trace(
                _apply_fD,
                dim=dim,
                m=int(n_hutchpp_probes),
                active_mask=active_mask,
                hermitian=True,
                batched=False,
                backend=resolved_backend,
                dtype=dtype_label,
                seed=int(seed) ^ 0xF501,
            )
            diamag_exp = hpp.trace

    if not (math.isfinite(vol) and vol > 0.0):
        raise ValueError(f"cell_volume_A3 must be positive, got {vol}.")

    rhs_eV = (SIGMA_PREFACTOR_S_M_EV_A / (2.0 * vol)) * diamag_exp
    lhs_rad_s = lhs_eV / HBAR_EV_S
    rhs_rad_s = rhs_eV / HBAR_EV_S
    rel_err = abs(lhs_eV - rhs_eV) / max(abs(rhs_eV), 1e-30)

    return OpticalFSumRuleResult(
        lhs_integral_S_m_eV=float(lhs_eV),
        rhs_diamagnetic_S_m_eV=float(rhs_eV),
        lhs_integral_S_m_rad_s=float(lhs_rad_s),
        rhs_diamagnetic_S_m_rad_s=float(rhs_rad_s),
        diamagnetic_expectation_eV_A2=float(diamag_exp),
        relative_error=float(rel_err),
        passed=bool(rel_err <= float(rtol)),
        rtol=float(rtol),
        axis=ax_str,
        fermi_eV=float(fermi_eV),
        temperature_K=float(temperature_K),
        cell_volume_A3=float(vol),
    )
