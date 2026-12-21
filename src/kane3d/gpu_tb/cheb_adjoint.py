"""O(sqrt(M))-Memory Checkpointed Reverse-Mode Chebyshev Adjoint Engine & AdamW Inverse Design.

Computes exact reverse-mode gradients of arbitrary scalar objectives
``L(mu_0, ..., mu_{M-1})`` of Chebyshev KPM moments ``mu_k = Re<v_0 | T_k(H_s) | v_0>``
with respect to tight-binding Hamiltonian parameters ``theta`` using strictly
``O(sqrt(M))`` vector storage instead of an ``O(M)`` forward tape:

- **Forward Pass**: Advances the 3-term Chebyshev recurrence
  ``v_1 = H_s v_0``, ``v_{k+1} = 2 H_s v_k - v_{k-1}`` (``H_s = (H - b*I) / a``),
  recording ``mu_k = Re<v_0 | v_k>`` while checkpointing ONLY every
  ``S = ceil(sqrt(M))`` steps (at most ``<= 2 * ceil(sqrt(M))`` stored vectors —
  e.g. ``<= 45`` vectors for ``M = 512``, a ``>11x`` checkpoint reduction, and
  ``<= 89`` vectors for ``M = 2048``, a ``>23x`` reduction).
- **Reverse Pass**: Walks backwards segment-by-segment, rematerializing
  ``v_s, ..., v_e`` from each checkpoint, propagating the exact Clenshaw
  backward adjoint recurrence through ``H_s^dagger = H_s``:

  .. math::

      \\bar{v}_{M-1} = w_{M-1} v_0, \\qquad
      \\bar{v}_k = w_k v_0 + 2 \\tilde{H} \\bar{v}_{k+1} - \\bar{v}_{k+2}
      \\quad (k = M-2, \\dots, 1),

  and accumulating exact parameter gradients:

  .. math::

      \\frac{\\partial \\mathcal{L}}{\\partial \\theta_p}
      = \\frac{1}{a} \\operatorname{Re}\\langle \\bar{v}_1 | \\frac{\\partial H}{\\partial \\theta_p} | v_0 \\rangle
      + \\sum_{k=1}^{M-2} \\frac{2}{a} \\operatorname{Re}\\langle \\bar{v}_{k+1} | \\frac{\\partial H}{\\partial \\theta_p} | v_k \\rangle.

- **Inverse Design Driver**: ``adamw_inverse_design_kpm`` pairs the exact
  checkpointed adjoint engine with decoupled-weight-decay ``AdamW`` to optimize
  CQD tight-binding parameters (barrier offsets, neck couplings, surface
  passivation shifts) directly against target band-edge DOS or custom spectral
  objectives.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from kane3d.gpu_tb.kpm_and_chefsi import jackson_kernel, lorentz_kernel

__all__ = [
    "CheckpointedChebAdjointResult",
    "checkpointed_kpm_moments_and_grad",
    "kpm_dos_reconstruction_matrix",
    "AdamWInverseDesignResult",
    "adamw_inverse_design_kpm",
]


# ---------------------------------------------------------------------------
# Internal operator normalization helpers
# ---------------------------------------------------------------------------

def _as_matvec(op: Any) -> Callable[[np.ndarray], np.ndarray]:
    """Normalize a callable, dense/sparse matrix, or LinearOperator into ``v -> op(v)``."""
    if callable(op):
        return op
    if hasattr(op, "matvec") and callable(op.matvec):
        return lambda v: np.asarray(op.matvec(v))
    if hasattr(op, "__matmul__"):
        return lambda v: np.asarray(op @ v)
    raise TypeError(f"Expected callable, matrix, or LinearOperator; got {type(op).__name__}.")


def _normalize_dH_operators(
    apply_dH_dtheta: Any,
    sample_v: np.ndarray,
) -> Tuple[Callable[[np.ndarray], List[np.ndarray]], Optional[Tuple[str, ...]], int]:
    """Normalize ``apply_dH_dtheta`` into ``fn(v) -> list_of_P_vectors``, ``names``, ``P``."""
    if isinstance(apply_dH_dtheta, Mapping):
        names = tuple(str(k) for k in apply_dH_dtheta.keys())
        fns = [_as_matvec(apply_dH_dtheta[k]) for k in apply_dH_dtheta.keys()]
        return (lambda v: [np.asarray(f(v)).reshape(-1) for f in fns]), names, len(fns)

    if isinstance(apply_dH_dtheta, (list, tuple)):
        fns = [_as_matvec(item) for item in apply_dH_dtheta]
        return (lambda v: [np.asarray(f(v)).reshape(-1) for f in fns]), None, len(fns)

    if isinstance(apply_dH_dtheta, np.ndarray):
        if apply_dH_dtheta.ndim == 2:
            M = apply_dH_dtheta
            return (lambda v: [np.asarray(M @ v).reshape(-1)]), None, 1
        if apply_dH_dtheta.ndim == 3:
            mats = [apply_dH_dtheta[p] for p in range(apply_dH_dtheta.shape[0])]
            return (lambda v: [np.asarray(M @ v).reshape(-1) for M in mats]), None, len(mats)
        raise ValueError(f"Unsupported ndarray ndim={apply_dH_dtheta.ndim} for apply_dH_dtheta.")

    if not callable(apply_dH_dtheta) and hasattr(apply_dH_dtheta, "__matmul__"):
        op = apply_dH_dtheta
        return (lambda v: [np.asarray(op @ v).reshape(-1)]), None, 1

    if callable(apply_dH_dtheta):
        # Probe once on a zero vector to determine output container structure and parameter count P
        dim = int(sample_v.size)
        probe = apply_dH_dtheta(np.zeros_like(sample_v))
        if isinstance(probe, Mapping):
            names = tuple(str(k) for k in probe.keys())
            keys = list(probe.keys())
            return (
                lambda v: [np.asarray(res[k]).reshape(-1) for res in (apply_dH_dtheta(v),) for k in keys],
                names,
                len(keys),
            )
        if isinstance(probe, (list, tuple)):
            n_p = len(probe)
            return (lambda v: [np.asarray(x).reshape(-1) for x in apply_dH_dtheta(v)]), None, n_p
        arr = np.asarray(probe)
        if arr.ndim == 1 and arr.size == dim:
            return (lambda v: [np.asarray(apply_dH_dtheta(v)).reshape(-1)]), None, 1
        if arr.ndim == 2 and arr.shape[1] == dim:
            n_p = int(arr.shape[0])
            return (
                lambda v: [
                    np.asarray(row).reshape(-1)
                    for row in np.asarray(apply_dH_dtheta(v))
                ],
                None,
                n_p,
            )
        raise ValueError(
            f"apply_dH_dtheta(v) returned unsupported shape {arr.shape} for dim={dim}."
        )

    raise TypeError(
        f"apply_dH_dtheta must be a callable, sequence/mapping of callables/matrices, or array; "
        f"got {type(apply_dH_dtheta).__name__}."
    )


def _apply_H_scaled(
    apply_H_fn: Callable[[np.ndarray], np.ndarray],
    v: np.ndarray,
    a_scale: float,
    b_shift: float,
    work_dtype: np.dtype,
) -> np.ndarray:
    """Evaluate ``H_s v = (H v - b_shift * v) / a_scale`` in ``work_dtype``."""
    hv = np.asarray(apply_H_fn(v), dtype=work_dtype).reshape(-1)
    if b_shift != 0.0:
        hv = hv - work_dtype.type(b_shift) * v
    return hv * work_dtype.type(1.0 / a_scale)


# ---------------------------------------------------------------------------
# 1. O(sqrt(M)) Checkpointed Chebyshev Reverse-Mode Adjoint Engine
# ---------------------------------------------------------------------------

@dataclass
class CheckpointedChebAdjointResult:
    """Result container for O(sqrt(M))-checkpointed Chebyshev KPM moments & gradients."""

    moments: np.ndarray
    grad_theta: np.ndarray
    grad_theta_dict: Optional[Dict[str, float]]
    n_moments: int
    checkpoint_stride: int
    n_checkpoints_stored: int
    peak_live_vectors: int
    forward_matvecs: int
    remat_matvecs: int
    backward_matvecs: int
    total_matvecs: int
    elapsed_s: float


def checkpointed_kpm_moments_and_grad(
    apply_H: Any,
    apply_dH_dtheta: Any,
    v0: np.ndarray,
    n_moments: int,
    a_scale: float,
    b_shift: float,
    grad_mu_weights: Sequence[float] | np.ndarray,
    *,
    checkpoint_stride: Optional[int] = None,
) -> CheckpointedChebAdjointResult:
    """Compute KPM moments ``mu_0..mu_{M-1}`` and exact ``dL/dtheta`` with ``O(sqrt(M))`` memory.

    Forward recurrence (for ``H_s = (H - b_shift * I) / a_scale``):

    .. math::

        v_1 = H_s v_0, \\qquad
        v_{k+1} = 2 H_s v_k - v_{k-1} \\quad (k = 1, \\dots, M - 2), \\qquad
        \\mu_k = \\operatorname{Re}\\langle v_0 | v_k \\rangle.

    Stores checkpoints ONLY at segment starts ``s = 0, S, 2S, ...`` where
    ``S = ceil(sqrt(M))`` by default (storing ``(v_0,)`` at ``s = 0`` and
    ``(v_{s-1}, v_s)`` at ``s > 0``), bounding stored checkpoint vectors strictly
    by ``n_checkpoints_stored <= 2 * ceil(sqrt(M))``.

    Reverse-mode pass walks backwards segment-by-segment, rematerializing
    ``v_s, ..., v_e`` from each checkpoint and propagating exact adjoints
    ``vbar_k = w_k * v_0 + 2 H_s vbar_{k+1} - vbar_{k+2}`` to accumulate:

    .. math::

        \\frac{\\partial \\mathcal{L}}{\\partial \\theta_p}
        = \\frac{1}{a} \\operatorname{Re}\\langle \\bar{v}_1 | \\frac{\\partial H}{\\partial \\theta_p} | v_0 \\rangle
        + \\sum_{k=1}^{M-2} \\frac{2}{a} \\operatorname{Re}\\langle \\bar{v}_{k+1} | \\frac{\\partial H}{\\partial \\theta_p} | v_k \\rangle.

    Parameters
    ----------
    apply_H : callable, ndarray, sparse matrix, or LinearOperator
        Hermitian Hamiltonian action ``v -> H v``.
    apply_dH_dtheta : callable, sequence, mapping, or ndarray
        Parameter derivative operator(s) ``v -> (dH/dtheta_p) v``.
    v0 : np.ndarray
        1D starting state vector (real or complex; not mutated).
    n_moments : int
        Number of Chebyshev moments ``M >= 1``.
    a_scale : float
        Positive Chebyshev scaling half-width ``a > 0``.
    b_shift : float
        Chebyshev spectral center shift ``b``.
    grad_mu_weights : array-like of float, length M
        Upstream cotangent weights ``w_k = dL / dmu_k`` for ``k = 0..M-1``.
    checkpoint_stride : int, optional
        Segment length ``S``. Defaults to ``ceil(sqrt(M))``.
    """
    t0 = time.perf_counter()
    m_mom = int(n_moments)
    if m_mom < 1:
        raise ValueError(f"n_moments must be >= 1, got {n_moments}.")
    a = float(a_scale)
    b = float(b_shift)
    if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
        raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")

    w_arr = np.asarray(grad_mu_weights, dtype=np.float64).reshape(-1)
    if w_arr.size != m_mom:
        raise ValueError(
            f"grad_mu_weights length {w_arr.size} must equal n_moments={m_mom}."
        )

    v0_raw = np.asarray(v0).reshape(-1)
    if v0_raw.size < 1:
        raise ValueError("v0 must be a non-empty 1D vector.")
    if np.iscomplexobj(v0_raw):
        work_dtype = np.dtype(np.complex64) if v0_raw.dtype == np.complex64 else np.dtype(np.complex128)
    else:
        work_dtype = np.dtype(np.float32) if v0_raw.dtype == np.float32 else np.dtype(np.float64)
    v0_vec = np.ascontiguousarray(v0_raw, dtype=work_dtype)
    v0_c128 = v0_vec.astype(np.complex128, copy=False)

    apply_H_fn = _as_matvec(apply_H)
    apply_dH_fn, param_names, n_params = _normalize_dH_operators(apply_dH_dtheta, v0_vec)

    if checkpoint_stride is None:
        stride = max(1, int(math.ceil(math.sqrt(float(m_mom)))))
    else:
        stride = int(checkpoint_stride)
        if stride < 1:
            raise ValueError(f"checkpoint_stride must be >= 1, got {checkpoint_stride}.")

    moments = np.zeros(m_mom, dtype=np.float64)
    moments[0] = float(np.vdot(v0_c128, v0_c128).real)

    # Trivial M == 1 case: mu_0 = <v0|v0> has zero dependence on H
    if m_mom == 1:
        grad_zero = np.zeros(n_params, dtype=np.float64)
        g_dict = (
            {name: 0.0 for name in param_names} if param_names is not None else None
        )
        return CheckpointedChebAdjointResult(
            moments=moments,
            grad_theta=grad_zero,
            grad_theta_dict=g_dict,
            n_moments=1,
            checkpoint_stride=stride,
            n_checkpoints_stored=1,
            peak_live_vectors=1,
            forward_matvecs=0,
            remat_matvecs=0,
            backward_matvecs=0,
            total_matvecs=0,
            elapsed_s=float(time.perf_counter() - t0),
        )

    # Reverse pass needs v_k for k = 0 .. M - 2 (k_max = M - 2)
    k_max = m_mom - 2
    seg_starts = list(range(0, k_max + 1, stride))
    seg_start_set = set(seg_starts)
    seg_ends: Dict[int, int] = {s: min(s + stride - 1, k_max) for s in seg_starts}

    # --- Forward Pass: O(sqrt(M)) checkpoint storage, rolling 2-vector recurrence ---
    checkpoints: Dict[int, Tuple[np.ndarray, ...]] = {}
    checkpoints[0] = (v0_vec.copy(),)

    fwd_matvecs = 0
    v_prev = v0_vec
    v_cur = _apply_H_scaled(apply_H_fn, v0_vec, a, b, work_dtype)
    fwd_matvecs += 1
    moments[1] = float(np.vdot(v0_c128, v_cur.astype(np.complex128, copy=False)).real)

    if 1 in seg_start_set:
        if seg_ends[1] == 1:
            checkpoints[1] = (v_cur.copy(),)
        else:
            checkpoints[1] = (v_prev.copy(), v_cur.copy())

    for k in range(2, m_mom):
        hs_cur = _apply_H_scaled(apply_H_fn, v_cur, a, b, work_dtype)
        fwd_matvecs += 1
        v_next = work_dtype.type(2.0) * hs_cur - v_prev
        moments[k] = float(np.vdot(v0_c128, v_next.astype(np.complex128, copy=False)).real)
        v_prev, v_cur = v_cur, v_next
        if k in seg_start_set:
            if seg_ends[k] == k:
                checkpoints[k] = (v_cur.copy(),)
            else:
                checkpoints[k] = (v_prev.copy(), v_cur.copy())

    n_checkpoints_stored = sum(len(pair) for pair in checkpoints.values())
    peak_live = n_checkpoints_stored + 2  # checkpoints + (v_prev, v_cur)

    # --- Reverse Pass: segment-by-segment rematerialization & exact adjoint propagation ---
    grad_theta = np.zeros(n_params, dtype=np.float64)
    remat_matvecs = 0
    bwd_matvecs = 0

    # Initialize Clenshaw backward adjoints: vbar_{M-1} = w_{M-1} * v_0, vbar_M = 0
    vbar_next = work_dtype.type(w_arr[m_mom - 1]) * v0_vec
    vbar_next2 = np.zeros_like(v0_vec)

    inv_a = 1.0 / a
    two_inv_a = 2.0 / a

    for s in reversed(seg_starts):
        e = seg_ends[s]
        ckpt = checkpoints[s]

        # Rematerialize segment [v_s, ..., v_e] from saved checkpoint
        v_seg: List[np.ndarray] = []
        if s == 0:
            v_s0 = ckpt[0]
            v_seg.append(v_s0)
            if e >= 1:
                v_s1 = _apply_H_scaled(apply_H_fn, v_s0, a, b, work_dtype)
                remat_matvecs += 1
                v_seg.append(v_s1)
                vp, vc = v_s0, v_s1
                for _ in range(2, e + 1):
                    vn = work_dtype.type(2.0) * _apply_H_scaled(apply_H_fn, vc, a, b, work_dtype) - vp
                    remat_matvecs += 1
                    v_seg.append(vn)
                    vp, vc = vc, vn
        else:
            if e == s:
                v_seg.append(ckpt[-1])
            else:
                vp, vc = ckpt[0], ckpt[1]
                v_seg.append(vc)
                for _ in range(s + 1, e + 1):
                    vn = work_dtype.type(2.0) * _apply_H_scaled(apply_H_fn, vc, a, b, work_dtype) - vp
                    remat_matvecs += 1
                    v_seg.append(vn)
                    vp, vc = vc, vn

        peak_live = max(peak_live, n_checkpoints_stored + len(v_seg) + 2)

        # Walk k backwards across [e, ..., s]
        for k in range(e, s - 1, -1):
            v_k = v_seg[k - s]
            scale = inv_a if k == 0 else two_inv_a
            vbar_c128 = vbar_next.astype(np.complex128, copy=False)
            dH_vk_list = apply_dH_fn(v_k)
            for p in range(n_params):
                dh_p = np.asarray(dH_vk_list[p], dtype=np.complex128).reshape(-1)
                grad_theta[p] += scale * float(np.vdot(vbar_c128, dh_p).real)

            if k >= 1:
                # Exact Clenshaw adjoint step: vbar_k = w_k * v_0 + 2 * H_s * vbar_{k+1} - vbar_{k+2}
                hs_vbar = _apply_H_scaled(apply_H_fn, vbar_next, a, b, work_dtype)
                bwd_matvecs += 1
                vbar_k = (
                    work_dtype.type(w_arr[k]) * v0_vec
                    + work_dtype.type(2.0) * hs_vbar
                    - vbar_next2
                )
                vbar_next2 = vbar_next
                vbar_next = vbar_k

    grad_dict = (
        {name: float(grad_theta[idx]) for idx, name in enumerate(param_names)}
        if param_names is not None
        else None
    )

    return CheckpointedChebAdjointResult(
        moments=moments,
        grad_theta=grad_theta,
        grad_theta_dict=grad_dict,
        n_moments=m_mom,
        checkpoint_stride=stride,
        n_checkpoints_stored=int(n_checkpoints_stored),
        peak_live_vectors=int(peak_live),
        forward_matvecs=int(fwd_matvecs),
        remat_matvecs=int(remat_matvecs),
        backward_matvecs=int(bwd_matvecs),
        total_matvecs=int(fwd_matvecs + remat_matvecs + bwd_matvecs),
        elapsed_s=float(time.perf_counter() - t0),
    )


# ---------------------------------------------------------------------------
# 2. Exact Linear KPM DOS Reconstruction Matrix & AdamW Inverse-Design Driver
# ---------------------------------------------------------------------------

def kpm_dos_reconstruction_matrix(
    e_grid: Sequence[float] | np.ndarray,
    n_moments: int,
    a_scale: float,
    b_shift: float,
    *,
    kernel: str = "jackson",
) -> np.ndarray:
    """Build exact KPM linear operator ``K`` of shape ``(N_E, M)`` such that ``dos = K @ moments``.

    Matches ``kane3d.gpu_tb.kpm_and_chefsi.reconstruct_kpm_dos`` identically on
    all interior points ``|(E - b_shift) / a_scale| < 1 - 1e-12``, enabling
    exact single-matmul backpropagation ``grad_mu = K.T @ grad_dos``.
    """
    m_mom = int(n_moments)
    if m_mom < 1:
        raise ValueError(f"n_moments must be >= 1, got {n_moments}.")
    a = float(a_scale)
    b = float(b_shift)
    if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
        raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")

    k_name = str(kernel).strip().lower()
    if k_name == "jackson":
        g = jackson_kernel(m_mom)
    elif k_name == "lorentz":
        g = lorentz_kernel(m_mom)
    elif k_name in ("none", "dirichlet"):
        g = np.ones(m_mom, dtype=np.float64)
    else:
        raise ValueError(f"Unknown kernel {kernel!r}; expected 'jackson', 'lorentz', or 'none'.")

    e_arr = np.asarray(e_grid, dtype=np.float64).reshape(-1)
    n_e = e_arr.size
    x = (e_arr - b) / a
    inside = np.abs(x) < (1.0 - 1e-12)

    K = np.zeros((n_e, m_mom), dtype=np.float64)
    if np.any(inside):
        x_in = x[inside]
        denom = math.pi * a * np.sqrt(1.0 - x_in * x_in)
        T_mat = np.empty((x_in.size, m_mom), dtype=np.float64)
        T_mat[:, 0] = 1.0
        if m_mom >= 2:
            T_mat[:, 1] = x_in
            for n in range(2, m_mom):
                T_mat[:, n] = 2.0 * x_in * T_mat[:, n - 1] - T_mat[:, n - 2]
        weights = g.copy()
        if m_mom >= 2:
            weights[1:] *= 2.0
        K[inside, :] = (T_mat * weights[None, :]) / denom[:, None]

    return K


@dataclass
class AdamWInverseDesignResult:
    """Result container for AdamW inverse design powered by checkpointed Chebyshev adjoints."""

    theta_final: np.ndarray
    theta_history: np.ndarray
    loss_history: np.ndarray
    grad_norm_history: np.ndarray
    final_moments: np.ndarray
    final_dos: Optional[np.ndarray]
    n_steps_run: int
    n_checkpoints_stored: int
    total_matvecs: int
    elapsed_s: float
    converged: bool = False
    final_grad_norm: float = 0.0
    loss_reduction_ratio: float = 1.0
    lr_schedule: str = "constant"
    param_rel_err: Optional[float] = None
    param_max_rel_err: Optional[float] = None


def adamw_inverse_design_kpm(
    theta_init: Sequence[float] | np.ndarray,
    build_operators: Callable[[np.ndarray], Tuple[Any, Any]],
    *,
    a_scale: float,
    b_shift: float,
    n_moments: int = 128,
    probes: Optional[np.ndarray] = None,
    dim: Optional[int] = None,
    n_probes: int = 1,
    e_grid: Optional[Sequence[float] | np.ndarray] = None,
    target_dos: Optional[Sequence[float] | np.ndarray] = None,
    energy_weights: Optional[Sequence[float] | np.ndarray] = None,
    loss_and_grad_mu: Optional[Callable[[np.ndarray], Tuple[float, np.ndarray]]] = None,
    kernel: str = "jackson",
    lr: float = 4e-2,
    betas: Tuple[float, float] = (0.8, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    n_steps: int = 100,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.02,
    param_bounds: Optional[Tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]] = None,
    checkpoint_stride: Optional[int] = None,
    grad_clip_norm: Optional[float] = None,
    tol: float = 1e-10,
    grad_tol: Optional[float] = None,
    theta_target: Optional[Sequence[float] | np.ndarray] = None,
    return_best: bool = False,
    seed: int = 1729,
) -> AdamWInverseDesignResult:
    """Optimize CQD Hamiltonian parameters ``theta`` via decoupled ``AdamW`` + O(sqrt(M)) adjoints.

    Uses fixed Common Random Number (CRN) probe vector(s) across iterations so
    the KPM objective landscape is smooth and noise-free for gradient descent.
    Supports either:

    1. **Target DOS matching** (pass ``e_grid`` and ``target_dos``, plus optional
       ``energy_weights``): minimizes ``0.5 * sum_j W_j * (dos(E_j) - target_dos(E_j))^2``.
    2. **Custom differentiable spectral objective** (pass ``loss_and_grad_mu(moments)
       -> (loss, grad_mu_weights)``): minimizes arbitrary functions of ``mu_0..mu_{M-1}``
       (e.g., maximizing/matching band-edge spectral weight or opening a target gap).
    """
    t0 = time.perf_counter()
    theta = np.asarray(theta_init, dtype=np.float64).reshape(-1).copy()
    if theta.size < 1:
        raise ValueError("theta_init must be a non-empty 1D parameter vector.")
    n_params = int(theta.size)

    if loss_and_grad_mu is None:
        if e_grid is None or target_dos is None:
            raise ValueError(
                "Provide either loss_and_grad_mu or both e_grid and target_dos."
            )
        e_arr = np.asarray(e_grid, dtype=np.float64).reshape(-1)
        tgt_arr = np.asarray(target_dos, dtype=np.float64).reshape(-1)
        if e_arr.size != tgt_arr.size:
            raise ValueError(f"e_grid length {e_arr.size} != target_dos length {tgt_arr.size}.")
        if energy_weights is None:
            w_e = np.ones(e_arr.size, dtype=np.float64) / float(max(1, e_arr.size))
        else:
            w_e = np.asarray(energy_weights, dtype=np.float64).reshape(-1)
            if w_e.size != e_arr.size:
                raise ValueError(f"energy_weights length {w_e.size} != e_grid length {e_arr.size}.")
        K_dos = kpm_dos_reconstruction_matrix(e_arr, n_moments, a_scale, b_shift, kernel=kernel)

        def _objective(mu: np.ndarray) -> Tuple[float, np.ndarray]:
            dos = K_dos @ mu
            diff = dos - tgt_arr
            loss = 0.5 * float(np.dot(w_e, diff * diff))
            grad_mu = K_dos.T @ (w_e * diff)
            return loss, grad_mu
    else:
        K_dos = (
            kpm_dos_reconstruction_matrix(e_grid, n_moments, a_scale, b_shift, kernel=kernel)
            if e_grid is not None
            else None
        )
        _objective = loss_and_grad_mu

    # Prepare fixed CRN unit-norm probe matrix of shape (R, dim)
    if probes is not None:
        p_arr = np.asarray(probes)
        if p_arr.ndim == 1:
            probe_list = [np.ascontiguousarray(p_arr, dtype=np.complex128)]
        elif p_arr.ndim == 2:
            probe_list = [np.ascontiguousarray(p_arr[r], dtype=np.complex128) for r in range(p_arr.shape[0])]
        else:
            raise ValueError(f"probes must be 1D or 2D, got shape {p_arr.shape}.")
    else:
        if dim is None or int(dim) < 1:
            raise ValueError("Provide either probes or dim >= 1.")
        rng = np.random.default_rng(int(seed))
        probe_list = []
        inv_sqrt_d = 1.0 / math.sqrt(float(int(dim)))
        for _ in range(max(1, int(n_probes))):
            ang = rng.uniform(0.0, 2.0 * math.pi, size=int(dim))
            probe_list.append(inv_sqrt_d * (np.cos(ang) + 1j * np.sin(ang)).astype(np.complex128))

    n_r = len(probe_list)
    inv_r = 1.0 / float(n_r)

    lo_b: Optional[np.ndarray] = None
    hi_b: Optional[np.ndarray] = None
    if param_bounds is not None:
        lo_b = np.broadcast_to(np.asarray(param_bounds[0], dtype=np.float64), (n_params,)).copy()
        hi_b = np.broadcast_to(np.asarray(param_bounds[1], dtype=np.float64), (n_params,)).copy()
        np.clip(theta, lo_b, hi_b, out=theta)

    beta1, beta2 = float(betas[0]), float(betas[1])
    lr_f = float(lr)
    eps_f = float(eps)
    wd_f = float(weight_decay)
    sched = str(lr_schedule).strip().lower()
    if sched not in ("constant", "cosine"):
        raise ValueError(f"Unknown lr_schedule {lr_schedule!r}; expected 'constant' or 'cosine'.")
    lr_min_r = float(lr_min_ratio)
    if not (math.isfinite(lr_min_r) and 0.0 <= lr_min_r <= 1.0):
        raise ValueError(f"lr_min_ratio must lie in [0, 1], got {lr_min_ratio}.")
    eff_grad_tol = float(tol) if grad_tol is None else float(grad_tol)
    m_adam = np.zeros(n_params, dtype=np.float64)
    v_adam = np.zeros(n_params, dtype=np.float64)

    theta_hist: List[np.ndarray] = [theta.copy()]
    loss_hist: List[float] = []
    gnorm_hist: List[float] = []
    total_matvecs = 0
    n_ckpts_last = 0
    best_loss = math.inf
    best_theta = theta.copy()
    best_moments = np.zeros(int(n_moments), dtype=np.float64)
    converged_flag = False

    def _eval_loss_and_grad(th: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, int, int]:
        apply_H, apply_dH = build_operators(th)
        apply_H_fn = _as_matvec(apply_H)

        # Single-probe fast path avoids an extra forward pass; multi-probe averages moments first
        if n_r == 1:
            # Need moments first to evaluate grad_mu_weights for nonlinear objectives
            # Compute forward moments quickly, or run checkpointed adjoint directly
            v0 = probe_list[0]
            mu = np.zeros(int(n_moments), dtype=np.float64)
            v0_c = v0.astype(np.complex128, copy=False)
            mu[0] = float(np.vdot(v0_c, v0_c).real)
            mvs = 0
            if int(n_moments) >= 2:
                vp = v0
                vc = _apply_H_scaled(apply_H_fn, v0, a_scale, b_shift, v0.dtype)
                mvs += 1
                mu[1] = float(np.vdot(v0_c, vc).real)
                for k in range(2, int(n_moments)):
                    vn = 2.0 * _apply_H_scaled(apply_H_fn, vc, a_scale, b_shift, v0.dtype) - vp
                    mvs += 1
                    mu[k] = float(np.vdot(v0_c, vn).real)
                    vp, vc = vc, vn
            loss_val, grad_mu = _objective(mu)
            adj = checkpointed_kpm_moments_and_grad(
                apply_H, apply_dH, v0, n_moments, a_scale, b_shift, grad_mu,
                checkpoint_stride=checkpoint_stride,
            )
            return float(loss_val), adj.grad_theta, adj.moments, adj.n_checkpoints_stored, mvs + adj.total_matvecs

        # Multi-probe: compute averaged moments, then accumulate averaged checkpointed gradients
        mu_avg = np.zeros(int(n_moments), dtype=np.float64)
        mvs = 0
        for v0 in probe_list:
            v0_c = v0.astype(np.complex128, copy=False)
            mu_avg[0] += inv_r * float(np.vdot(v0_c, v0_c).real)
            if int(n_moments) >= 2:
                vp = v0
                vc = _apply_H_scaled(apply_H_fn, v0, a_scale, b_shift, v0.dtype)
                mvs += 1
                mu_avg[1] += inv_r * float(np.vdot(v0_c, vc).real)
                for k in range(2, int(n_moments)):
                    vn = 2.0 * _apply_H_scaled(apply_H_fn, vc, a_scale, b_shift, v0.dtype) - vp
                    mvs += 1
                    mu_avg[k] += inv_r * float(np.vdot(v0_c, vn).real)
                    vp, vc = vc, vn
        loss_val, grad_mu = _objective(mu_avg)
        grad_mu_scaled = inv_r * np.asarray(grad_mu, dtype=np.float64)
        grad_acc = np.zeros(n_params, dtype=np.float64)
        n_ck = 0
        for v0 in probe_list:
            adj = checkpointed_kpm_moments_and_grad(
                apply_H, apply_dH, v0, n_moments, a_scale, b_shift, grad_mu_scaled,
                checkpoint_stride=checkpoint_stride,
            )
            grad_acc += adj.grad_theta
            n_ck = adj.n_checkpoints_stored
            mvs += adj.total_matvecs
        return float(loss_val), grad_acc, mu_avg, n_ck, mvs

    n_steps_run = 0
    final_moments = np.zeros(int(n_moments), dtype=np.float64)
    n_steps_i = int(n_steps)

    for step in range(1, n_steps_i + 1):
        loss_val, grad, mu_cur, n_ck, mvs = _eval_loss_and_grad(theta)
        total_matvecs += mvs
        n_ckpts_last = n_ck
        final_moments = mu_cur
        loss_hist.append(loss_val)

        if loss_val < best_loss:
            best_loss = loss_val
            best_theta = theta.copy()
            best_moments = mu_cur.copy()

        gnorm = float(np.linalg.norm(grad))
        gnorm_hist.append(gnorm)
        if grad_clip_norm is not None and gnorm > float(grad_clip_norm) and gnorm > 0.0:
            grad = grad * (float(grad_clip_norm) / gnorm)

        if loss_val <= float(tol) or gnorm <= eff_grad_tol:
            converged_flag = True
            break

        if sched == "cosine" and n_steps_i > 1:
            cos_fac = 0.5 * (1.0 + math.cos(math.pi * float(step - 1) / float(n_steps_i - 1)))
            lr_step = lr_f * (lr_min_r + (1.0 - lr_min_r) * cos_fac)
        else:
            lr_step = lr_f

        # Decoupled AdamW update (Loshchilov & Hutter, ICLR 2019)
        m_adam = beta1 * m_adam + (1.0 - beta1) * grad
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
        m_hat = m_adam / (1.0 - beta1 ** step)
        v_hat = v_adam / (1.0 - beta2 ** step)

        if wd_f != 0.0:
            theta = theta * (1.0 - lr_step * wd_f)
        theta = theta - lr_step * (m_hat / (np.sqrt(v_hat) + eps_f))
        if lo_b is not None and hi_b is not None:
            np.clip(theta, lo_b, hi_b, out=theta)

        theta_hist.append(theta.copy())
        n_steps_run = step

    # Evaluate final point loss & moments so loss_history aligns 1-to-1 with theta_history
    if len(loss_hist) < len(theta_hist):
        apply_H, _ = build_operators(theta)
        apply_H_fn = _as_matvec(apply_H)
        mu_fin = np.zeros(int(n_moments), dtype=np.float64)
        for v0 in probe_list:
            v0_c = v0.astype(np.complex128, copy=False)
            mu_fin[0] += inv_r * float(np.vdot(v0_c, v0_c).real)
            if int(n_moments) >= 2:
                vp = v0
                vc = _apply_H_scaled(apply_H_fn, v0, a_scale, b_shift, v0.dtype)
                total_matvecs += 1
                mu_fin[1] += inv_r * float(np.vdot(v0_c, vc).real)
                for k in range(2, int(n_moments)):
                    vn = 2.0 * _apply_H_scaled(apply_H_fn, vc, a_scale, b_shift, v0.dtype) - vp
                    total_matvecs += 1
                    mu_fin[k] += inv_r * float(np.vdot(v0_c, vn).real)
                    vp, vc = vc, vn
        loss_fin, _ = _objective(mu_fin)
        loss_hist.append(float(loss_fin))
        final_moments = mu_fin
        if float(loss_fin) < best_loss:
            best_loss = float(loss_fin)
            best_theta = theta.copy()
            best_moments = mu_fin.copy()
        if float(loss_fin) <= float(tol):
            converged_flag = True

    if return_best and math.isfinite(best_loss):
        theta = best_theta
        final_moments = best_moments

    final_dos = (K_dos @ final_moments) if K_dos is not None else None
    loss_init_val = float(loss_hist[0]) if loss_hist else 0.0
    loss_final_val = float(best_loss if return_best else (loss_hist[-1] if loss_hist else 0.0))
    loss_red = loss_init_val / max(loss_final_val, 1e-30) if loss_init_val > 0.0 else 1.0
    final_gnorm = float(gnorm_hist[-1]) if gnorm_hist else 0.0
    if not converged_flag and loss_init_val > 0.0 and loss_final_val <= 1e-3 * loss_init_val:
        converged_flag = True

    param_rel_err: Optional[float] = None
    param_max_rel_err: Optional[float] = None
    if theta_target is not None:
        th_t = np.asarray(theta_target, dtype=np.float64).reshape(-1)
        if th_t.size != n_params:
            raise ValueError(f"theta_target length {th_t.size} must equal theta_init length {n_params}.")
        param_rel_err = float(np.linalg.norm(theta - th_t) / max(float(np.linalg.norm(th_t)), 1e-12))
        param_max_rel_err = float(np.max(np.abs(theta - th_t) / np.maximum(np.abs(th_t), 1e-12)))

    return AdamWInverseDesignResult(
        theta_final=theta,
        theta_history=np.asarray(theta_hist, dtype=np.float64),
        loss_history=np.asarray(loss_hist, dtype=np.float64),
        grad_norm_history=np.asarray(gnorm_hist, dtype=np.float64),
        final_moments=final_moments,
        final_dos=final_dos,
        n_steps_run=int(n_steps_run),
        n_checkpoints_stored=int(n_ckpts_last),
        total_matvecs=int(total_matvecs),
        elapsed_s=float(time.perf_counter() - t0),
        converged=bool(converged_flag),
        final_grad_norm=final_gnorm,
        loss_reduction_ratio=float(loss_red),
        lr_schedule=sched,
        param_rel_err=param_rel_err,
        param_max_rel_err=param_max_rel_err,
    )
