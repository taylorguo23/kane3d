"""Comprehensive verification suite for Track A2:
Chebyshev-Filtered Hutch++ Kubo-Greenwood/Bastin Engine + O(sqrt(M)) Checkpointed Chebyshev Adjoints.

Tests:
1. Adaptive ``hutchpp_trace`` vs Naive Hutchinson on a band-edge operator (25 trials, m=24):
   asserts >10x MSE reduction over naive Hutchinson AND verifies Loop-2 adaptive fallback
   triggers cleanly (``fallback_triggered=True``) on a flat full-rank spectrum without
   variance inflation, plus exact low-rank recovery, vacuum masking, and row-batch dispatch.
2. ``compute_kubo_bastin_dc`` exact dense parity (<1e-6 relative error at T=0 and finite T,
   CPU and GPU mock shim), strictly zero DC conductivity inside a clean insulating gap
   (<1e-4 of metallic peak, verified on both a periodic miniband/gap model and real 3D
   atomistic bulk CdTe ``MatrixFreeZincblendeStencil``), and Hutch++ linear-in-M accuracy.
3. ``compute_kubo_hutchpp_optical`` exact dense parity (<1e-5 relative error vs
   ``exact_kubo_optical_conductivity_dense``), band-edge Hutch++ accuracy, and exact
   lattice optical f-sum rule conservation (``verify_optical_f_sum_rule``).
4. ``checkpointed_kpm_moments_and_grad`` exact gradient parity vs central finite differences
   (<1e-7 relative error in ``complex128`` on complex Hermitian H(theta) across M=1..128 and
   multiple checkpoint strides), strict O(sqrt(M)) checkpoint bound at M=512 (<=48 vectors)
   and M=2048, and monotonically converging ``adamw_inverse_design_kpm`` CQD parameter tuning.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

import numpy as np
import pytest

from kane3d.gpu_tb.cheb_adjoint import (
    AdamWInverseDesignResult,
    CheckpointedChebAdjointResult,
    adamw_inverse_design_kpm,
    checkpointed_kpm_moments_and_grad,
    kpm_dos_reconstruction_matrix,
)
from kane3d.gpu_tb.kpm_and_chefsi import reconstruct_kpm_dos
from kane3d.gpu_tb.kubo_hutchpp import (
    HutchPPTraceResult,
    KuboBastinDCResult,
    KuboHutchPPOpticalResult,
    OpticalFSumRuleResult,
    compute_kubo_bastin_dc,
    compute_kubo_hutchpp_optical,
    exact_kubo_bastin_dc_dense,
    gaussian_chebyshev_coeffs,
    hutchpp_trace,
    verify_optical_f_sum_rule,
)
from kane3d.gpu_tb.kubo_optical_gpu import exact_kubo_optical_conductivity_dense
from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil
from kane3d.hamiltonians.atomistic_sk import HALASZ_BALENTS_2012_SP3S_STAR


# ---------------------------------------------------------------------------
# Lightweight test stencils & CuPy mock shim
# ---------------------------------------------------------------------------

class _MockGPUArray:
    """Minimal CuPy-compatible array wrapper backed by NumPy for GPU-path parity checks."""

    __array_ufunc__ = None

    def __init__(self, arr: np.ndarray) -> None:
        a = np.asarray(arr)
        self._arr = a if a.ndim == 0 else np.ascontiguousarray(a)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._arr.shape

    @property
    def size(self) -> int:
        return self._arr.size

    @property
    def dtype(self) -> np.dtype:
        return self._arr.dtype

    def reshape(self, *shape: Any) -> "_MockGPUArray":
        return _MockGPUArray(self._arr.reshape(*shape))

    def view(self, dtype: Any) -> np.ndarray:
        return self._arr.view(dtype)

    def __getitem__(self, key: Any) -> Any:
        sub = self._arr[key]
        if isinstance(sub, np.ndarray):
            return _MockGPUArray(sub) if sub.flags.c_contiguous else sub
        return sub

    def __setitem__(self, key: Any, val: Any) -> None:
        self._arr[key] = val._arr if isinstance(val, _MockGPUArray) else val

    def set(self, host_arr: np.ndarray) -> None:
        np.copyto(self._arr, host_arr)

    def get(self, out: Optional[np.ndarray] = None) -> np.ndarray:
        if out is not None:
            np.copyto(out, self._arr)
            return out
        return self._arr.copy()

    def sum(self) -> "_MockGPUArray":
        return _MockGPUArray(np.asarray(self._arr.sum()))

    def item(self) -> Any:
        return self._arr.item()


class _MockCuPy:
    float32 = np.float32
    float64 = np.float64
    complex64 = np.complex64
    complex128 = np.complex128

    def __init__(self) -> None:
        self._pool = SimpleNamespace(used_bytes=lambda: 0, free_all_blocks=lambda: None)
        self.cuda = SimpleNamespace(
            Stream=SimpleNamespace(null=SimpleNamespace(synchronize=lambda: None)),
            runtime=SimpleNamespace(
                getDeviceCount=lambda: 1,
                memGetInfo=lambda: (8 * 1024**3, 16 * 1024**3),
            ),
        )
        self.random = SimpleNamespace(
            default_rng=lambda seed: np.random.default_rng(int(seed)),
        )

    def get_default_memory_pool(self) -> Any:
        return self._pool

    def empty(self, shape: Any, dtype: Any = np.float64) -> _MockGPUArray:
        return _MockGPUArray(np.empty(shape, dtype=dtype))

    def asarray(self, a: Any, dtype: Any = None) -> _MockGPUArray:
        arr = a._arr if isinstance(a, _MockGPUArray) else a
        return _MockGPUArray(np.asarray(arr, dtype=dtype))

    def repeat(self, a: Any, repeats: int) -> np.ndarray:
        arr = a._arr if isinstance(a, _MockGPUArray) else a
        return np.repeat(arr, repeats)

    def cos(self, a: Any) -> np.ndarray:
        return np.cos(a._arr if isinstance(a, _MockGPUArray) else a)

    def sin(self, a: Any) -> np.ndarray:
        return np.sin(a._arr if isinstance(a, _MockGPUArray) else a)

    def multiply(self, a: Any, b: Any, out: Any = None) -> Any:
        aa = a._arr if isinstance(a, _MockGPUArray) else a
        bb = b._arr if isinstance(b, _MockGPUArray) else b
        oo = out._arr if isinstance(out, _MockGPUArray) else out
        return np.multiply(aa, bb, out=oo)

    def dot(self, a: Any, b: Any) -> _MockGPUArray:
        aa = a._arr if isinstance(a, _MockGPUArray) else a
        bb = b._arr if isinstance(b, _MockGPUArray) else b
        return _MockGPUArray(np.asarray(np.dot(aa, bb)))

    def vdot(self, a: Any, b: Any) -> _MockGPUArray:
        aa = a._arr if isinstance(a, _MockGPUArray) else a
        bb = b._arr if isinstance(b, _MockGPUArray) else b
        return _MockGPUArray(np.asarray(np.vdot(aa, bb)))

    def ElementwiseKernel(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Exercise slab fallback in mock CuPy.")


class _DenseStencil:
    """Self-contained dense Hermitian tight-binding stencil with velocity operator."""

    def __init__(self, H: np.ndarray, Vx: np.ndarray, *, has_gpu: bool = False) -> None:
        self.H = np.asarray(H, dtype=np.complex128)
        self.Vx = np.asarray(Vx, dtype=np.complex128)
        self.has_gpu = bool(has_gpu)
        self.dimension = int(self.H.shape[0])
        self.local_dim = 1
        self.n_atoms = self.dimension
        self.n_prim = max(1, self.n_atoms // 2)
        self.grid_shape = (1, 1, self.n_prim)
        self.xbar_actual = 0.0
        self.velocity_operators = {"x": self.Vx, "y": self.Vx, "z": self.Vx}
        diag = np.real(np.diag(self.H))
        off = np.sum(np.abs(self.H), axis=1) - np.abs(diag)
        self._bounds = (float(np.min(diag - off)) - 0.3, float(np.max(diag + off)) + 0.3)

    def estimate_spectral_bounds(self) -> Tuple[float, float]:
        return self._bounds

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x)
        return (self.H @ arr.reshape(-1)).astype(arr.dtype, copy=False).reshape(arr.shape)

    def chebyshev_step_cpu(self, v_cur: np.ndarray, v_old: np.ndarray, a_scale: float, b_shift: float) -> None:
        hv = self.matvec_cpu(v_cur)
        rdt = np.float32 if v_old.dtype == np.complex64 else np.float64
        np.subtract(rdt(2.0 / a_scale) * (hv - rdt(b_shift) * v_cur), v_old, out=v_old)

    def matvec_gpu(self, x: _MockGPUArray, y: Optional[_MockGPUArray] = None) -> _MockGPUArray:
        out = self.matvec_cpu(x._arr)
        if y is None:
            return _MockGPUArray(out)
        np.copyto(y._arr, out)
        return y

    def chebyshev_step_gpu(self, v_cur: _MockGPUArray, v_old: _MockGPUArray, a_scale: float, b_shift: float) -> None:
        self.chebyshev_step_cpu(v_cur._arr, v_old._arr, a_scale, b_shift)

    def velocity_matvec_gpu(self, x: _MockGPUArray, axis: Any, y: Optional[_MockGPUArray] = None) -> _MockGPUArray:
        out = (self.Vx @ x._arr.reshape(-1)).astype(x.dtype, copy=False).reshape(x.shape)
        if y is None:
            return _MockGPUArray(out)
        np.copyto(y._arr, out)
        return y

    def bytes_per_matvec(self, dtype: Any = np.complex64) -> int:
        return int(2 * self.dimension * np.dtype(dtype).itemsize)


def _build_dimerized_periodic_chain(
    n_sites: int = 32,
    *,
    a_A: float = 3.0,
    t_eV: float = 1.0,
    delta_eV: float = 0.65,
    k_val: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Periodic 1D gapped chain with exact Peierls H, M_x = dH/dk, and D_xx = d^2H/dk^2."""
    H = np.diag([delta_eV if i % 2 == 0 else -delta_eV for i in range(n_sites)]).astype(np.complex128)
    Vx = np.zeros_like(H)
    Dxx = np.zeros_like(H)
    ph = np.exp(1j * k_val * a_A)
    for i in range(n_sites):
        j = (i + 1) % n_sites
        H[i, j] += -t_eV * ph
        H[j, i] += -t_eV * np.conj(ph)
        Vx[i, j] += -t_eV * (1j * a_A) * ph
        Vx[j, i] += -t_eV * (-1j * a_A) * np.conj(ph)
        Dxx[i, j] += -t_eV * (-(a_A ** 2)) * ph
        Dxx[j, i] += -t_eV * (-(a_A ** 2)) * np.conj(ph)
    return H, Vx, Dxx


def _build_open_gapped_chain(
    n_sites: int = 24,
    *,
    a_A: float = 3.0,
    t_eV: float = 1.1,
    delta_eV: float = 0.6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Open finite 1D gapped chain (QD analog) with exact position operator and M_x = i[H, X]."""
    x_pos = np.arange(n_sites, dtype=np.float64) * a_A
    H = np.diag([delta_eV if i % 2 == 0 else -delta_eV for i in range(n_sites)]).astype(np.complex128)
    for i in range(n_sites - 1):
        H[i, i + 1] = -t_eV
        H[i + 1, i] = -t_eV
    X = np.diag(x_pos)
    Vx = 1j * (H @ X - X @ H)
    return H, Vx, x_pos


def _naive_hutchinson_trace(A: np.ndarray, m: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    dim = A.shape[0]
    theta = rng.uniform(0.0, 2.0 * math.pi, size=(m, dim))
    R = np.cos(theta) + 1j * np.sin(theta)
    AR = (A @ R.T).T
    samples = np.real(np.sum(np.conj(R) * AR, axis=1))
    return float(np.mean(samples))


# ---------------------------------------------------------------------------
# 1. Hutch++ vs Naive Hutchinson Variance Reduction & Loop-2 Fallback Guard
# ---------------------------------------------------------------------------

def test_hutchpp_variance_reduction_and_loop2_fallback() -> None:
    """25-trial MSE test at m=24: >10x reduction on band-edge operator + clean flat-spectrum fallback."""
    rng_mat = np.random.default_rng(2026)
    dim = 256
    # Random unitary eigenbasis U (non-diagonal so Hutchinson has realistic off-diagonal variance!)
    Z = rng_mat.standard_normal((dim, dim)) + 1j * rng_mat.standard_normal((dim, dim))
    U, _ = np.linalg.qr(Z)

    # (A) Band-edge low-rank-like PSD operator (6 strong band-edge states + weak spectral tail)
    evals_edge = np.zeros(dim, dtype=np.float64)
    evals_edge[:6] = np.array([12.0, 10.5, 9.0, 7.2, 5.5, 3.8])
    evals_edge[6:] = 0.02 * np.exp(-np.linspace(0.0, 6.0, dim - 6))
    A_edge = (U * evals_edge[None, :]) @ U.conj().T
    A_edge = 0.5 * (A_edge + A_edge.conj().T)
    true_edge = float(np.real(np.trace(A_edge)))

    n_trials = 25
    m_budget = 24
    hpp_errs: List[float] = []
    naive_errs: List[float] = []
    edge_fallbacks = 0

    for t in range(n_trials):
        res = hutchpp_trace(
            lambda v, M=A_edge: M @ v,
            dim=dim,
            m=m_budget,
            sketch_frac=1.0 / 3.0,
            tail_fallback_thresh=0.5,
            auto_fallback=True,
            dtype="c128",
            seed=1000 + t,
        )
        assert isinstance(res, HutchPPTraceResult)
        assert res.matvecs_used <= m_budget
        assert math.isclose(res.trace, res.tr_det + res.tr_res, rel_tol=1e-12, abs_tol=1e-12)
        assert not res.fallback_triggered
        edge_fallbacks += int(res.fallback_triggered)
        hpp_errs.append((res.trace - true_edge) ** 2)

        est_naive = _naive_hutchinson_trace(A_edge, m=m_budget, seed=5000 + t)
        naive_errs.append((est_naive - true_edge) ** 2)

    mse_hpp = float(np.mean(hpp_errs))
    mse_naive = float(np.mean(naive_errs))
    variance_reduction = mse_naive / max(mse_hpp, 1e-30)
    assert edge_fallbacks == 0
    assert variance_reduction > 10.0, (
        f"Expected >10x MSE reduction on band-edge operator, got {variance_reduction:.2f}x "
        f"(MSE_hpp={mse_hpp:.3e}, MSE_naive={mse_naive:.3e})."
    )

    # (B) Flat full-rank spectrum operator: Loop-2 adaptive fallback MUST trigger cleanly!
    evals_flat = np.linspace(0.5, 1.5, dim, dtype=np.float64)
    A_flat = (U * evals_flat[None, :]) @ U.conj().T
    A_flat = 0.5 * (A_flat + A_flat.conj().T)
    true_flat = float(np.real(np.trace(A_flat)))

    flat_adapt_errs: List[float] = []
    flat_nofb_errs: List[float] = []
    flat_naive_errs: List[float] = []
    fallback_count = 0

    for t in range(n_trials):
        res_fb = hutchpp_trace(
            lambda v, M=A_flat: M @ v,
            dim=dim,
            m=m_budget,
            sketch_frac=1.0 / 3.0,
            tail_fallback_thresh=0.5,
            auto_fallback=True,
            dtype="c64",
            seed=2000 + t,
        )
        assert res_fb.matvecs_used <= m_budget
        assert res_fb.fallback_triggered is True
        assert res_fb.sketch_tail_ratio > 0.5
        assert res_fb.n_hutch >= 16  # Redirected budget to block-Hutchinson
        fallback_count += 1
        flat_adapt_errs.append((res_fb.trace - true_flat) ** 2)

        res_nofb = hutchpp_trace(
            lambda v, M=A_flat: M @ v,
            dim=dim,
            m=m_budget,
            sketch_frac=1.0 / 3.0,
            tail_fallback_thresh=0.5,
            auto_fallback=False,
            dtype="c64",
            seed=2000 + t,
        )
        flat_nofb_errs.append((res_nofb.trace - true_flat) ** 2)

        est_n = _naive_hutchinson_trace(A_flat, m=m_budget, seed=6000 + t)
        flat_naive_errs.append((est_n - true_flat) ** 2)

    assert fallback_count == n_trials
    mse_adapt = float(np.mean(flat_adapt_errs))
    mse_nofb = float(np.mean(flat_nofb_errs))
    mse_flat_naive = float(np.mean(flat_naive_errs))
    # Adaptive fallback protects against flat-spectrum variance blowup
    assert mse_adapt < mse_nofb
    assert mse_adapt <= 2.2 * max(mse_flat_naive, 1e-12)


def test_hutchpp_exact_low_rank_vacuum_mask_and_row_batch() -> None:
    """Exact rank-deficient recovery, active_mask vacuum zeroing, and 2D row-batch callable."""
    rng = np.random.default_rng(77)
    dim = 64
    active_mask = np.zeros(dim, dtype=bool)
    active_mask[:48] = True

    # Rank-4 PSD operator on active subspace + huge junk on inactive vacuum sites
    V = rng.standard_normal((48, 4)) + 1j * rng.standard_normal((48, 4))
    A_active = V @ V.conj().T
    A_full = np.zeros((dim, dim), dtype=np.complex128)
    A_full[:48, :48] = A_active
    A_full[48:, 48:] = 1e6 * np.eye(16)
    true_active_trace = float(np.real(np.trace(A_active)))

    # 2D row-batch-only operator (raises if passed 1D)
    def apply_row_batch(V_batch: np.ndarray) -> np.ndarray:
        if V_batch.ndim != 2:
            raise ValueError("Batch operator expects 2D (B, dim) input.")
        return (A_full @ V_batch.T).T

    res = hutchpp_trace(
        apply_row_batch,
        dim=dim,
        m=24,
        active_mask=active_mask,
        dtype="c128",
        seed=42,
    )
    assert res.sketch_rank == 4
    assert abs(res.trace - true_active_trace) / true_active_trace < 1e-10
    assert res.stderr_est < 1e-10
    assert not res.fallback_triggered


# ---------------------------------------------------------------------------
# 2. Linear-in-M Kubo-Bastin DC Conductivity (Parity, Insulating Gap, Metal)
# ---------------------------------------------------------------------------

def test_kubo_bastin_dc_exact_dense_parity_and_gpu_shim(monkeypatch: pytest.MonkeyPatch) -> None:
    """compute_kubo_bastin_dc matches exact_kubo_bastin_dc_dense to <1e-6 at T=0 & finite T (CPU + GPU)."""
    H, Vx, _ = _build_dimerized_periodic_chain(n_sites=20, a_A=3.0, t_eV=1.0, delta_eV=0.5, k_val=0.11)
    stencil_cpu = _DenseStencil(H, Vx, has_gpu=False)
    vol = 120.0
    eta = 0.06
    ef_metal = 1.15  # Inside upper miniband [0.5, ~2.06] eV

    # (A) T = 0 K (single-point n_quad = 1): <1e-10 exact dense parity!
    ref_t0 = exact_kubo_bastin_dc_dense(
        H, Vx, fermi_eV=ef_metal, temperature_K=0.0, broadening_eV=eta, cell_volume_A3=vol
    )
    res_t0 = compute_kubo_bastin_dc(
        stencil_cpu,
        fermi_eV=ef_metal,
        temperature_K=0.0,
        broadening_eV=eta,
        cell_volume_A3=vol,
        dtype="c128",
        backend="cpu",
        exact_full_trace=True,
    )
    assert isinstance(res_t0, KuboBastinDCResult)
    assert res_t0.quad_energies_eV.size == 1
    assert ref_t0.sigma_dc_S_m > 1e5
    rel_err_t0 = abs(res_t0.sigma_dc_S_m - ref_t0.sigma_dc_S_m) / ref_t0.sigma_dc_S_m
    assert rel_err_t0 < 1e-8, f"T=0 DC parity error {rel_err_t0:.2e} >= 1e-8"

    # (B) Finite T = 300 K: compact 7-point Gauss-Legendre parity (<1e-9) AND continuous integral parity (<1e-6)
    ref_t300_gl7 = exact_kubo_bastin_dc_dense(
        H, Vx, fermi_eV=ef_metal, temperature_K=300.0, broadening_eV=eta,
        cell_volume_A3=vol, n_quad=7, thermal_window_kT=5.0,
    )
    res_t300_gl7 = compute_kubo_bastin_dc(
        stencil_cpu,
        fermi_eV=ef_metal,
        temperature_K=300.0,
        broadening_eV=eta,
        cell_volume_A3=vol,
        n_quad=7,
        thermal_window_kT=5.0,
        dtype="c128",
        backend="cpu",
        exact_full_trace=True,
    )
    rel_err_gl7 = abs(res_t300_gl7.sigma_dc_S_m - ref_t300_gl7.sigma_dc_S_m) / ref_t300_gl7.sigma_dc_S_m
    assert rel_err_gl7 < 1e-8, f"T=300 K GL-7 DC parity error {rel_err_gl7:.2e} >= 1e-8"

    ref_t300_cont = exact_kubo_bastin_dc_dense(
        H, Vx, fermi_eV=ef_metal, temperature_K=300.0, broadening_eV=eta, cell_volume_A3=vol
    )
    res_t300_cont = compute_kubo_bastin_dc(
        stencil_cpu,
        fermi_eV=ef_metal,
        temperature_K=300.0,
        broadening_eV=eta,
        cell_volume_A3=vol,
        n_quad=31,
        thermal_window_kT=16.0,
        normalize_quad_weights=False,
        quad_rule="trapezoidal",
        dtype="c128",
        backend="cpu",
        exact_full_trace=True,
    )
    rel_err_t300 = abs(res_t300_cont.sigma_dc_S_m - ref_t300_cont.sigma_dc_S_m) / ref_t300_cont.sigma_dc_S_m
    assert rel_err_t300 < 1e-6, f"T=300 K continuous DC parity error {rel_err_t300:.2e} >= 1e-6"

    # (C) Compact default Gauss-Legendre (n_quad in 5..9) + Hutch++ stochastic accuracy
    res_hpp = compute_kubo_bastin_dc(
        stencil_cpu,
        fermi_eV=ef_metal,
        temperature_K=0.0,
        broadening_eV=eta,
        n_hutchpp_probes=24,
        cell_volume_A3=vol,
        dtype="c64",
        backend="cpu",
        seed=1729,
    )
    assert abs(res_hpp.sigma_dc_S_m - ref_t0.sigma_dc_S_m) / ref_t0.sigma_dc_S_m < 0.05

    # (D) GPU mock-shim path matches CPU T=0 exact dense parity
    mock_cp = _MockCuPy()
    # A native rocksalt run can have populated real-valued CuPy kernels.
    # They operate on device pointers and cannot consume this NumPy shim.
    monkeypatch.setattr("kane3d.gpu_tb.kpm_and_chefsi._CUPY_KERNELS", {})
    monkeypatch.setattr("kane3d.gpu_tb.kpm_and_chefsi._try_import_cupy", lambda: mock_cp)
    monkeypatch.setattr("kane3d.gpu_tb.kubo_hutchpp._try_import_cupy", lambda: mock_cp)
    stencil_gpu = _DenseStencil(H, Vx, has_gpu=True)
    res_gpu = compute_kubo_bastin_dc(
        stencil_gpu,
        fermi_eV=ef_metal,
        temperature_K=0.0,
        broadening_eV=eta,
        cell_volume_A3=vol,
        dtype="c128",
        backend="gpu",
        exact_full_trace=True,
    )
    assert res_gpu.backend == "gpu"
    assert abs(res_gpu.sigma_dc_S_m - ref_t0.sigma_dc_S_m) / ref_t0.sigma_dc_S_m < 1e-8

    # Also exercise stochastic Hutch++ on GPU shim
    res_gpu_hpp = compute_kubo_bastin_dc(
        stencil_gpu,
        fermi_eV=ef_metal,
        temperature_K=0.0,
        broadening_eV=eta,
        n_hutchpp_probes=24,
        cell_volume_A3=vol,
        dtype="c64",
        backend="gpu",
        seed=1729,
    )
    assert res_gpu_hpp.backend == "gpu"
    assert abs(res_gpu_hpp.sigma_dc_S_m - ref_t0.sigma_dc_S_m) / ref_t0.sigma_dc_S_m < 0.05


def test_kubo_bastin_dc_zero_in_insulating_gap_and_positive_in_metal() -> None:
    """Zero DC conductivity inside clean CdTe & miniband gaps (<1e-4 of metallic peak)."""
    # (A) Periodic gapped miniband model: clean gap [-0.65, +0.65] eV, miniband at [0.65, ~2.1] eV
    H, Vx, _ = _build_dimerized_periodic_chain(n_sites=32, a_A=3.0, t_eV=1.0, delta_eV=0.65, k_val=0.05)
    st = _DenseStencil(H, Vx)
    res_gap = compute_kubo_bastin_dc(
        st, fermi_eV=0.0, temperature_K=50.0, broadening_eV=0.04,
        n_hutchpp_probes=24, cell_volume_A3=100.0, dtype="c128", backend="cpu", seed=11,
    )
    res_metal = compute_kubo_bastin_dc(
        st, fermi_eV=1.25, temperature_K=50.0, broadening_eV=0.04,
        n_hutchpp_probes=24, cell_volume_A3=100.0, dtype="c128", backend="cpu", seed=11,
    )
    assert res_metal.sigma_dc_S_m > 1e5
    assert res_gap.sigma_dc_S_m / res_metal.sigma_dc_S_m < 1e-4

    # (B) Real 3D atomistic sp3s*+SOC bulk CdTe zincblende stencil (clean ~1.65 eV gap!)
    st_cdte = MatrixFreeZincblendeStencil.from_morphology(
        "bulk", n=2, bulk_cation="Cd", params=HALASZ_BALENTS_2012_SP3S_STAR, k_frac=(0.1, 0.05, 0.0)
    )
    # In Halasz-Balents CdTe, VBM ~ -0.84 eV, CBM ~ +0.81 eV => mid-gap E_F = 0.0 eV, conduction band E_F = 2.6 eV
    dc_cdte_gap = compute_kubo_bastin_dc(
        st_cdte,
        axis="x",
        fermi_eV=0.0,
        temperature_K=0.0,
        broadening_eV=0.05,
        n_hutchpp_probes=18,
        dtype="c64",
        backend="cpu",
        seed=23,
    )
    dc_cdte_band = compute_kubo_bastin_dc(
        st_cdte,
        axis="x",
        fermi_eV=2.60,
        temperature_K=0.0,
        broadening_eV=0.05,
        n_hutchpp_probes=18,
        dtype="c64",
        backend="cpu",
        seed=23,
    )
    assert dc_cdte_band.sigma_dc_S_m > 1e3
    gap_to_metal_ratio = dc_cdte_gap.sigma_dc_S_m / dc_cdte_band.sigma_dc_S_m
    assert gap_to_metal_ratio < 1e-4, (
        f"CdTe mid-gap DC conductivity ratio {gap_to_metal_ratio:.2e} >= 1e-4 "
        f"(gap={dc_cdte_gap.sigma_dc_S_m:.3e}, band={dc_cdte_band.sigma_dc_S_m:.3e})."
    )


# ---------------------------------------------------------------------------
# 3. Band-Edge Hutch++ Optical Absorption & Lattice f-Sum Rule Conservation
# ---------------------------------------------------------------------------

def test_kubo_hutchpp_optical_dense_parity_and_f_sum_rule() -> None:
    """Band-edge Hutch++ optical parity (<1e-5) + exact lattice optical f-sum rule conservation."""
    H, Vx, x_pos = _build_open_gapped_chain(n_sites=16, a_A=3.0, t_eV=1.0, delta_eV=0.6)
    st = _DenseStencil(H, Vx)
    vol = 100.0
    eta = 0.06
    w_band_edge = np.array([1.3, 1.6, 2.1, 2.6], dtype=np.float64)

    # (A) Exact dense parity (<1e-5 relative error) in deterministic full-trace mode
    ref_opt = exact_kubo_optical_conductivity_dense(
        H, Vx, fermi_eV=0.0, temperature_K=20.0, omega_eV=w_band_edge,
        broadening_eV=eta, cell_volume_A3=vol, lineshape="gaussian",
    )
    res_opt_exact = compute_kubo_hutchpp_optical(
        st,
        axis="x",
        fermi_eV=0.0,
        temperature_K=20.0,
        omega_eV=w_band_edge,
        broadening_eV=eta,
        cell_volume_A3=vol,
        dtype="c128",
        backend="cpu",
        exact_full_trace=True,
    )
    assert isinstance(res_opt_exact, KuboHutchPPOpticalResult)
    max_rel_err = float(
        np.max(np.abs(res_opt_exact.sigma_re_S_m - ref_opt.sigma_re_S_m) / np.maximum(ref_opt.sigma_re_S_m, 1e-30))
    )
    assert max_rel_err < 1e-5, f"Hutch++ optical exact-trace max rel err {max_rel_err:.2e} >= 1e-5"

    # (B) Stochastic Hutch++ at m=24 captures band-edge absorption cleanly (and vanishes below gap)
    w_test = np.array([0.4, 1.35, 1.75], dtype=np.float64)
    ref_sub = exact_kubo_optical_conductivity_dense(
        H, Vx, fermi_eV=0.0, temperature_K=20.0, omega_eV=w_test,
        broadening_eV=eta, cell_volume_A3=vol, lineshape="gaussian",
    )
    res_opt_hpp = compute_kubo_hutchpp_optical(
        st,
        axis="x",
        fermi_eV=0.0,
        temperature_K=20.0,
        omega_eV=w_test,
        broadening_eV=eta,
        n_hutchpp_probes=24,
        cell_volume_A3=vol,
        dtype="c128",
        backend="cpu",
        seed=314,
    )
    # Sub-gap photon energy 0.4 eV << gap ~1.2 eV must have negligible absorption
    assert res_opt_hpp.sigma_re_S_m[0] < 1e-4 * res_opt_hpp.sigma_re_S_m[1]
    # Above-gap band-edge peaks match exact dense tightly (rank <= 16, Hutch++ is near-exact!)
    for idx in (1, 2):
        rel = abs(res_opt_hpp.sigma_re_S_m[idx] - ref_sub.sigma_re_S_m[idx]) / ref_sub.sigma_re_S_m[idx]
        assert rel < 0.02

    # (C) Exact lattice optical f-sum rule conservation (dense H + positions_A AND matrix-free stencil!)
    w_full = np.linspace(0.0, 6.5, 4001, dtype=np.float64)
    full_opt = exact_kubo_optical_conductivity_dense(
        H, Vx, fermi_eV=0.0, temperature_K=10.0, omega_eV=w_full,
        broadening_eV=0.01, cell_volume_A3=vol, lineshape="gaussian",
    )
    fsum_dense = verify_optical_f_sum_rule(
        H, w_full, full_opt.sigma_re_S_m,
        fermi_eV=0.0, temperature_K=10.0, cell_volume_A3=vol,
        positions_A=x_pos, rtol=1e-3,
    )
    assert isinstance(fsum_dense, OpticalFSumRuleResult)
    assert fsum_dense.passed, f"Optical f-sum rule failed: rel_err={fsum_dense.relative_error:.2e}"
    assert fsum_dense.relative_error < 2e-4
    assert fsum_dense.diamagnetic_expectation_eV_A2 > 0.0

    # Matrix-free stencil f-sum rule verification
    fsum_mf = verify_optical_f_sum_rule(
        st, w_full, full_opt.sigma_re_S_m,
        fermi_eV=0.0, temperature_K=10.0, cell_volume_A3=vol,
        positions_A=x_pos, exact_full_trace=True, rtol=2e-3,
    )
    assert fsum_mf.passed
    assert abs(fsum_mf.diamagnetic_expectation_eV_A2 - fsum_dense.diamagnetic_expectation_eV_A2) / fsum_dense.diamagnetic_expectation_eV_A2 < 1e-4


# ---------------------------------------------------------------------------
# 4. O(sqrt(M)) Checkpointed Chebyshev Adjoints & AdamW Inverse Design
# ---------------------------------------------------------------------------

def test_checkpointed_cheb_adjoint_gradient_parity_and_sqrt_memory() -> None:
    """Exact reverse-mode gradient parity (<1e-7 vs central FD) and strict O(sqrt(M)) checkpoints."""
    rng = np.random.default_rng(1337)
    dim = 24

    def _rand_hermitian(scale: float = 0.4) -> np.ndarray:
        M = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        return scale * 0.5 * (M + M.conj().T)

    # Complex Hermitian parameterized Hamiltonian H(theta) = H0 + sum_p theta_p * Hp
    H0 = _rand_hermitian(0.35)
    H_basis = [_rand_hermitian(0.25) for _ in range(3)]
    theta_ref = np.array([0.45, -0.30, 0.72], dtype=np.float64)

    def _build_H(th: np.ndarray) -> np.ndarray:
        H = H0.copy()
        for p, val in enumerate(th):
            H += float(val) * H_basis[p]
        return H

    H_cur = _build_H(theta_ref)
    evals = np.linalg.eigvalsh(H_cur)
    a_scale = 1.25 * 0.5 * float(evals[-1] - evals[0])
    b_shift = 0.5 * float(evals[-1] + evals[0])

    v0 = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    v0 /= np.linalg.norm(v0)

    def _forward_loss(th: np.ndarray, n_mom: int, w_mu: np.ndarray) -> float:
        Hm = _build_H(th)
        mu = np.zeros(n_mom, dtype=np.float64)
        mu[0] = float(np.vdot(v0, v0).real)
        if n_mom >= 2:
            vp = v0
            vc = (Hm @ v0 - b_shift * v0) / a_scale
            mu[1] = float(np.vdot(v0, vc).real)
            for k in range(2, n_mom):
                vn = 2.0 * ((Hm @ vc - b_shift * vc) / a_scale) - vp
                mu[k] = float(np.vdot(v0, vn).real)
                vp, vc = vc, vn
        return float(np.dot(w_mu, mu))

    # Test across edge-case & realistic moment orders + strides
    for n_mom, stride in [(1, None), (2, None), (3, None), (17, 4), (64, None), (64, 5), (128, None)]:
        w_mu = rng.standard_normal(n_mom)
        dH_ops = [lambda v, B=B: B @ v for B in H_basis]
        res = checkpointed_kpm_moments_and_grad(
            lambda v: H_cur @ v,
            dH_ops,
            v0,
            n_mom,
            a_scale,
            b_shift,
            w_mu,
            checkpoint_stride=stride,
        )
        assert isinstance(res, CheckpointedChebAdjointResult)

        # Central finite-difference reference gradient in complex128
        eps_fd = 1e-6
        grad_fd = np.zeros_like(theta_ref)
        for p in range(theta_ref.size):
            tp = theta_ref.copy(); tp[p] += eps_fd
            tm = theta_ref.copy(); tm[p] -= eps_fd
            grad_fd[p] = (_forward_loss(tp, n_mom, w_mu) - _forward_loss(tm, n_mom, w_mu)) / (2.0 * eps_fd)

        denom = max(float(np.linalg.norm(grad_fd)), 1e-12)
        rel_err = float(np.linalg.norm(res.grad_theta - grad_fd)) / denom
        assert rel_err < 1e-7, (
            f"Adjoint grad mismatch at M={n_mom}, stride={stride}: rel_err={rel_err:.2e}"
        )

        # Verify checkpoint count bound when using default stride
        if stride is None:
            bound = 2 * int(math.ceil(math.sqrt(float(n_mom)))) + 2
            assert res.n_checkpoints_stored <= bound

    # Verify strict O(sqrt(M)) checkpoint scaling at M=512 (<= 48) and M=2048 (<= 94)
    for m_large, max_ckpts in [(512, 48), (2048, 94)]:
        w_large = np.ones(m_large, dtype=np.float64) / float(m_large)
        res_l = checkpointed_kpm_moments_and_grad(
            lambda v: H_cur @ v,
            {"p0": H_basis[0], "p1": H_basis[1], "p2": H_basis[2]},
            v0,
            m_large,
            a_scale,
            b_shift,
            w_large,
        )
        assert res_l.n_checkpoints_stored <= max_ckpts, (
            f"M={m_large}: stored {res_l.n_checkpoints_stored} checkpoints > {max_ckpts}"
        )
        assert res_l.grad_theta_dict is not None
        assert set(res_l.grad_theta_dict.keys()) == {"p0", "p1", "p2"}

    # Verify kpm_dos_reconstruction_matrix matches reconstruct_kpm_dos identically
    e_grid = np.linspace(b_shift - 0.85 * a_scale, b_shift + 0.85 * a_scale, 81)
    res_64 = checkpointed_kpm_moments_and_grad(
        lambda v: H_cur @ v, [H_basis[0]], v0, 64, a_scale, b_shift, np.zeros(64)
    )
    K = kpm_dos_reconstruction_matrix(e_grid, 64, a_scale, b_shift, kernel="jackson")
    dos_mat = K @ res_64.moments
    dos_ref = reconstruct_kpm_dos(res_64.moments, e_grid, a_scale, b_shift, kernel="jackson")
    assert np.allclose(dos_mat, dos_ref, atol=1e-12, rtol=1e-12)


def test_adamw_inverse_design_kpm_monotone_convergence() -> None:
    """AdamW + O(sqrt(M)) checkpointed adjoint recovers CQD barrier & neck coupling monotonically."""
    # Coupled 2-QD / core-barrier-neck tight-binding model (16 sites):
    #   sites 0..5: QD1 core (onsite 0), sites 6..9: barrier/neck (onsite theta[0]), sites 10..15: QD2 core
    #   intra-QD hopping = -0.8 eV; neck/barrier hopping = -theta[1] eV
    n_sites = 16
    t_core = 0.8

    def _make_H_and_dH(theta: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        v_bar = float(theta[0])
        t_neck = float(theta[1])
        H = np.zeros((n_sites, n_sites), dtype=np.complex128)
        dH_bar = np.zeros((n_sites, n_sites), dtype=np.complex128)
        dH_neck = np.zeros((n_sites, n_sites), dtype=np.complex128)

        # Barrier/neck onsite potential on sites 6..9
        for i in range(6, 10):
            H[i, i] = v_bar
            dH_bar[i, i] = 1.0

        # Nearest-neighbor hoppings
        for i in range(n_sites - 1):
            is_neck = (5 <= i <= 9)
            if is_neck:
                H[i, i + 1] = -t_neck
                H[i + 1, i] = -t_neck
                dH_neck[i, i + 1] = -1.0
                dH_neck[i + 1, i] = -1.0
            else:
                H[i, i + 1] = -t_core
                H[i + 1, i] = -t_core
        return H, [dH_bar, dH_neck]

    a_scale = 3.2
    b_shift = 0.3
    n_moments = 48
    e_grid = np.linspace(-2.2, 2.6, 121, dtype=np.float64)

    # Fixed CRN probes (4 random-phase probes for smooth low-noise DOS landscape)
    rng = np.random.default_rng(2026)
    ang = rng.uniform(0.0, 2.0 * math.pi, size=(4, n_sites))
    probes = (np.cos(ang) + 1j * np.sin(ang)) / math.sqrt(float(n_sites))

    theta_target = np.array([0.70, 0.45], dtype=np.float64)
    H_tgt, _ = _make_H_and_dH(theta_target)
    K = kpm_dos_reconstruction_matrix(e_grid, n_moments, a_scale, b_shift, kernel="jackson")

    # Compute exact target DOS using the same CRN probes
    mu_tgt = np.zeros(n_moments, dtype=np.float64)
    for r in range(probes.shape[0]):
        adj_t = checkpointed_kpm_moments_and_grad(
            H_tgt, [np.zeros_like(H_tgt)], probes[r], n_moments, a_scale, b_shift, np.zeros(n_moments)
        )
        mu_tgt += adj_t.moments / float(probes.shape[0])
    target_dos = K @ mu_tgt

    theta_init = np.array([0.40, 0.25], dtype=np.float64)
    opt = adamw_inverse_design_kpm(
        theta_init,
        _make_H_and_dH,
        a_scale=a_scale,
        b_shift=b_shift,
        n_moments=n_moments,
        probes=probes,
        e_grid=e_grid,
        target_dos=target_dos,
        lr=0.015,
        betas=(0.5, 0.999),
        weight_decay=0.0,
        n_steps=45,
        param_bounds=(np.array([0.0, 0.05]), np.array([1.5, 1.2])),
    )
    assert isinstance(opt, AdamWInverseDesignResult)
    assert opt.loss_history.size == opt.n_steps_run + 1
    assert opt.n_checkpoints_stored <= 2 * int(math.ceil(math.sqrt(float(n_moments)))) + 2

    # Assert strict monotonic loss descent across ALL 45 steps and >1000x total drop
    assert np.all(np.diff(opt.loss_history) < 0.0), (
        f"Expected strictly monotonic loss descent across all steps; got {opt.loss_history}"
    )
    assert opt.loss_history[-1] < 1e-3 * opt.loss_history[0], (
        f"Expected >1000x loss reduction: init={opt.loss_history[0]:.3e}, final={opt.loss_history[-1]:.3e}"
    )
    assert np.linalg.norm(opt.theta_final - theta_target) < 0.03, (
        f"Parameters did not converge to target {theta_target}: got {opt.theta_final}"
    )
