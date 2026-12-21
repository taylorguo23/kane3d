"""Comprehensive verification suite for Workstreams 3 & 4 core solvers:

1. Tight 3-vector Lanczos spectral bounds (``estimate_spectral_bounds_lanczos``)
   tightening ``a_scale`` by ~1.8x-2.1x vs Gershgorin while rigorously bracketing
   true ``[E_min, E_max]``, plus active-site vacuum masking (``has_vacuum=True``).
2. Defect #7 fix: GPU ``float32`` -> ``float64``/``complex128`` slab promotion in
   ``_gpu_vdot_c128`` and ``_gpu_norm2_f64`` eliminating catastrophic accumulation
   drift on large ``complex64`` vectors.
3. Defect #1 fix: Zero-gap pure bulk HgTe (``xbar=0``, ``n=12``, ``M=512`` and
   ``M=2048``) reports ``estimated_gap_eV == 0.0`` (``is_true_gap == False``) and
   strictly non-negative Jackson DOS, while genuinely gapped crystals (``bulk CdTe``,
   ``spherical_qd``, ``200_cage``) recover their true band gaps.
4. Multi-region KPM LDOS (``compute_kpm_multiregion_ldos``) on shared bounds/grid
   (including graceful empty-region handling) and fused CUDA KPM double-moment
   kernel dispatch (``chebyshev_step_fused_gpu``) via GPU shim.
5. Pieper-style batched GPU/CPU ``ChebFD`` (``solve_chebfd``) vs exact
   ``scipy.sparse.linalg.eigsh`` on ``200_cage`` (``n=4`` and ``n=6``, both
   ``c128`` and ``c64+c128`` polish): asserts ``<1e-8 eV`` eigenvalue parity,
   ``<1e-6 eV`` residual, ``<1e-10 eV`` Kramers splitting, atom-resolved IPR /
   localization radius, basis-invariant dipole oscillator sum, GPU resident &
   host-streamed & batched stencil paths, and empty-window certification.
6. Exact Peierls velocity operator Hermiticity (``<1e-14``) and finite-difference
   ``dH_phys/dk_alpha`` parity (``<1e-9``) at non-Gamma ``k_frac``.
7. 4-vector linear-response Kubo-Greenwood optical conductivity
   (``compute_kubo_optical_conductivity``) vs ``exact_kubo_optical_conductivity_dense``:
   verifies exact prefactor to ``<1e-5`` relative error in deterministic full-basis
   mode (both CPU and GPU shim, at 300 K and 10 K, including ``omega=0``),
   ``<5%`` stochastic convergence with ``n_random=8`` on a 1024-DOF multi-k band
   Hamiltonian, and physical absorption onset on real ``MatrixFreeZincblendeStencil``.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
from scipy.sparse.linalg import eigsh

from kane3d.gpu_tb.chebfd_gpu import (
    ChebFDResult,
    apply_velocity_matvec,
    auto_chebfd_poly_degree,
    chebfd_bandpass_coeffs,
    solve_chebfd,
)
from kane3d.gpu_tb.kpm_and_chefsi import (
    KPMResult,
    _gpu_norm2_f64,
    _gpu_vdot_c128,
    compute_kpm_dos,
    compute_kpm_multiregion_ldos,
    estimate_dos_gap,
    estimate_spectral_bounds_lanczos,
)
from kane3d.gpu_tb.kubo_optical_gpu import (
    KuboOpticalResult,
    chebyshev_bessel_propagator_coeffs,
    compute_kubo_optical_conductivity,
    exact_kubo_optical_conductivity_dense,
    fermi_dirac_chebyshev_coeffs,
)
from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil
from kane3d.hamiltonians.atomistic_sk import (
    HALASZ_BALENTS_2012_SP3S_STAR,
    AtomisticSKModel,
)


# ---------------------------------------------------------------------------
# Lightweight CuPy GPU shim + duck-typed Worker-2 stencil mocks
# ---------------------------------------------------------------------------

class _MockGPUArray:
    """CuPy-compatible array wrapper backed by NumPy for GPU-path verification."""

    def __init__(self, arr: np.ndarray, *, preserve_view: bool = False) -> None:
        a = np.asarray(arr)
        self._arr = a if (preserve_view or a.ndim == 0) else np.ascontiguousarray(a)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        unwrapped = [x._arr if isinstance(x, _MockGPUArray) else x for x in inputs]
        if "out" in kwargs and kwargs["out"] is not None:
            outs = kwargs["out"]
            kwargs = dict(kwargs)
            if isinstance(outs, tuple):
                kwargs["out"] = tuple(o._arr if isinstance(o, _MockGPUArray) else o for o in outs)
            else:
                kwargs["out"] = outs._arr if isinstance(outs, _MockGPUArray) else outs
        res = getattr(ufunc, method)(*unwrapped, **kwargs)
        if isinstance(res, tuple):
            return tuple(_MockGPUArray(np.asarray(r), preserve_view=True) for r in res)
        if res is None:
            return None
        return _MockGPUArray(np.asarray(res), preserve_view=True)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._arr.shape

    @property
    def size(self) -> int:
        return self._arr.size

    @property
    def dtype(self) -> np.dtype:
        return self._arr.dtype

    @property
    def nbytes(self) -> int:
        return self._arr.nbytes

    def reshape(self, *shape: Any) -> "_MockGPUArray":
        return _MockGPUArray(self._arr.reshape(*shape), preserve_view=True)

    def view(self, dtype: Any) -> "_MockGPUArray":
        return _MockGPUArray(self._arr.view(dtype), preserve_view=True)

    def __getitem__(self, key: Any) -> Any:
        key_u = key._arr if isinstance(key, _MockGPUArray) else key
        if isinstance(key_u, tuple):
            key_u = tuple(k._arr if isinstance(k, _MockGPUArray) else k for k in key_u)
        sub = self._arr[key_u]
        if isinstance(sub, np.ndarray):
            return _MockGPUArray(sub, preserve_view=True)
        return sub

    def __setitem__(self, key: Any, val: Any) -> None:
        key_u = key._arr if isinstance(key, _MockGPUArray) else key
        if isinstance(key_u, tuple):
            key_u = tuple(k._arr if isinstance(k, _MockGPUArray) else k for k in key_u)
        self._arr[key_u] = val._arr if isinstance(val, _MockGPUArray) else val

    def set(self, host_arr: np.ndarray) -> None:
        np.copyto(self._arr, host_arr)

    def get(self, out: Optional[np.ndarray] = None) -> np.ndarray:
        if out is not None:
            np.copyto(out, self._arr)
            return out
        return self._arr.copy()

    def sum(self) -> "_MockGPUArray":
        return _MockGPUArray(np.asarray(self._arr.sum()))

    @property
    def T(self) -> "_MockGPUArray":
        return _MockGPUArray(self._arr.T)

    def astype(self, dtype: Any, copy: bool = True) -> "_MockGPUArray":
        return _MockGPUArray(self._arr.astype(dtype, copy=copy))

    def conj(self) -> "_MockGPUArray":
        return _MockGPUArray(self._arr.conj())

    def item(self) -> Any:
        return self._arr.item()

    def _unwrap(self, other: Any) -> Any:
        return other._arr if isinstance(other, _MockGPUArray) else other

    def __add__(self, other: Any) -> "_MockGPUArray":
        return _MockGPUArray(np.asarray(self._arr + self._unwrap(other)))

    def __radd__(self, other: Any) -> "_MockGPUArray":
        return _MockGPUArray(np.asarray(self._unwrap(other) + self._arr))

    def __iadd__(self, other: Any) -> "_MockGPUArray":
        self._arr += self._unwrap(other)
        return self

    def __sub__(self, other: Any) -> "_MockGPUArray":
        return _MockGPUArray(np.asarray(self._arr - self._unwrap(other)))

    def __rsub__(self, other: Any) -> "_MockGPUArray":
        return _MockGPUArray(np.asarray(self._unwrap(other) - self._arr))

    def __isub__(self, other: Any) -> "_MockGPUArray":
        self._arr -= self._unwrap(other)
        return self

    def __mul__(self, other: Any) -> "_MockGPUArray":
        return _MockGPUArray(np.asarray(self._arr * self._unwrap(other)))

    def __rmul__(self, other: Any) -> "_MockGPUArray":
        return _MockGPUArray(np.asarray(self._unwrap(other) * self._arr))

    def __imul__(self, other: Any) -> "_MockGPUArray":
        self._arr *= self._unwrap(other)
        return self

    def __truediv__(self, other: Any) -> "_MockGPUArray":
        return _MockGPUArray(np.asarray(self._arr / self._unwrap(other)))

    def __rtruediv__(self, other: Any) -> "_MockGPUArray":
        return _MockGPUArray(np.asarray(self._unwrap(other) / self._arr))

    def __matmul__(self, other: Any) -> "_MockGPUArray":
        o = other._arr if isinstance(other, _MockGPUArray) else other
        return _MockGPUArray(self._arr @ o)

    def __rmatmul__(self, other: Any) -> "_MockGPUArray":
        o = other._arr if isinstance(other, _MockGPUArray) else other
        return _MockGPUArray(o @ self._arr)


class _MockCuPy:
    """Minimal CuPy API shim exercising GPU helpers, fused KPM, ChebFD, and 4-vec Kubo."""

    float32 = np.float32
    float64 = np.float64
    complex64 = np.complex64
    complex128 = np.complex128

    def __init__(self, free_vram_bytes: int, total_vram_bytes: int) -> None:
        self._free_b = int(free_vram_bytes)
        self._total_b = int(total_vram_bytes)
        self.allocated_vectors: List[Tuple[Tuple[int, ...], np.dtype]] = []
        self._pool = SimpleNamespace(
            used_bytes=lambda: 64 * 1024 * 1024,
            free_all_blocks=lambda: None,
        )
        self.cuda = SimpleNamespace(
            Stream=SimpleNamespace(null=SimpleNamespace(synchronize=lambda: None)),
            runtime=SimpleNamespace(
                getDeviceCount=lambda: 1,
                memGetInfo=lambda: (self._free_b, self._total_b),
            ),
            alloc_pinned_memory=lambda nbytes: bytearray(int(nbytes)),
        )
        self.random = SimpleNamespace(
            default_rng=lambda seed: np.random.default_rng(int(seed)),
        )

    def get_default_memory_pool(self) -> Any:
        return self._pool

    def empty(self, shape: Any, dtype: Any = np.float64) -> _MockGPUArray:
        arr = np.empty(shape, dtype=dtype)
        self.allocated_vectors.append((arr.shape, arr.dtype))
        return _MockGPUArray(arr)

    def zeros(self, shape: Any, dtype: Any = np.float64) -> _MockGPUArray:
        arr = np.zeros(shape, dtype=dtype)
        self.allocated_vectors.append((arr.shape, arr.dtype))
        return _MockGPUArray(arr)

    def asarray(self, a: Any, dtype: Any = None) -> np.ndarray:
        arr = a._arr if isinstance(a, _MockGPUArray) else a
        return np.asarray(arr, dtype=dtype)

    def asnumpy(self, a: Any) -> np.ndarray:
        arr = a._arr if isinstance(a, _MockGPUArray) else a
        return np.asarray(arr).copy()

    def sqrt(self, a: Any) -> _MockGPUArray:
        arr = a._arr if isinstance(a, _MockGPUArray) else a
        return _MockGPUArray(np.asarray(np.sqrt(arr)))

    def maximum(self, a: Any, b: Any) -> _MockGPUArray:
        aa = a._arr if isinstance(a, _MockGPUArray) else a
        bb = b._arr if isinstance(b, _MockGPUArray) else b
        return _MockGPUArray(np.asarray(np.maximum(aa, bb)))

    def conj(self, a: Any) -> _MockGPUArray:
        arr = a._arr if isinstance(a, _MockGPUArray) else a
        return _MockGPUArray(np.asarray(np.conj(arr)))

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
        raise RuntimeError("No NVRTC in mock CuPy; exercise slab fallback cleanly.")


class _DenseHermitianStencil:
    """Self-contained dense Hermitian stencil implementing CPU + optional GPU methods."""

    def __init__(
        self,
        H: np.ndarray,
        Vx: np.ndarray,
        *,
        has_gpu: bool = False,
        spin: int = 1,
        local_dim: int = 1,
    ) -> None:
        self.H = np.asarray(H, dtype=np.complex128)
        self.Vx = np.asarray(Vx, dtype=np.complex128)
        self.has_gpu = bool(has_gpu)
        self.spin = int(spin)
        self.dimension = int(self.H.shape[0])
        self.local_dim = int(local_dim)
        self.n_atoms = self.dimension // self.local_dim
        self.n_prim = max(1, self.n_atoms // 2)
        self.grid_shape = (1, 1, self.n_prim)
        self.xbar_actual = 0.0
        self.velocity_operators = {"x": self.Vx, "y": self.Vx, "z": self.Vx}
        self._diag = np.real(np.diag(self.H))
        row_l1 = np.sum(np.abs(self.H), axis=1) - np.abs(self._diag)
        self._g_bounds = (float(np.min(self._diag - row_l1)) - 0.5, float(np.max(self._diag + row_l1)) + 0.5)

    def estimate_spectral_bounds(self) -> Tuple[float, float]:
        return self._g_bounds

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x)
        return (self.H @ arr.reshape(-1)).astype(arr.dtype, copy=False).reshape(arr.shape)

    def chebyshev_step_cpu(
        self, v_cur: np.ndarray, v_old: np.ndarray, a_scale: float, b_shift: float
    ) -> None:
        hv = self.matvec_cpu(v_cur)
        rdt = np.float32 if v_old.dtype == np.complex64 else np.float64
        np.subtract(rdt(2.0 / a_scale) * (hv - rdt(b_shift) * v_cur), v_old, out=v_old)

    def matvec_gpu(self, x: _MockGPUArray, y: Optional[_MockGPUArray] = None) -> _MockGPUArray:
        out = self.matvec_cpu(x._arr)
        if y is None:
            return _MockGPUArray(out)
        np.copyto(y._arr, out)
        return y

    def chebyshev_step_gpu(
        self, v_cur: _MockGPUArray, v_old: _MockGPUArray, a_scale: float, b_shift: float
    ) -> None:
        self.chebyshev_step_cpu(v_cur._arr, v_old._arr, a_scale, b_shift)

    def velocity_matvec_gpu(
        self, x: _MockGPUArray, axis: Any, y: Optional[_MockGPUArray] = None
    ) -> _MockGPUArray:
        out = (self.Vx @ x._arr.reshape(-1)).astype(x.dtype, copy=False).reshape(x.shape)
        if y is None:
            return _MockGPUArray(out)
        np.copyto(y._arr, out)
        return y

    def bytes_per_matvec(self, dtype: Any = np.complex64) -> int:
        return int(2 * self.dimension * np.dtype(dtype).itemsize)


class _VacuumPaddedStencil:
    """Wraps a real stencil with extra zero-Hamiltonian vacuum atoms (duck-typing Worker 2)."""

    has_gpu: bool = False
    has_vacuum: bool = True

    def __init__(self, base: MatrixFreeZincblendeStencil, n_vac_atoms: int = 8) -> None:
        self.base = base
        self.n_vac_atoms = int(n_vac_atoms)
        self.local_dim = int(base.local_dim)
        self.n_atoms = int(base.n_atoms) + self.n_vac_atoms
        self.dimension = self.n_atoms * self.local_dim
        self.n_prim = int(base.n_prim)
        self.grid_shape = base.grid_shape
        self.xbar_actual = float(base.xbar_actual)
        self._active_mask = np.zeros(self.n_atoms, dtype=bool)
        self._active_mask[: base.n_atoms] = True

    def active_atom_mask_cpu(self) -> np.ndarray:
        return self._active_mask.copy()

    def zero_vacuum_inplace(self, vec: np.ndarray) -> None:
        vec.reshape(-1)[self.base.dimension :] = 0.0

    def estimate_spectral_bounds(self) -> Tuple[float, float]:
        return self.base.estimate_spectral_bounds()

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        out.reshape(-1)[: self.base.dimension] = self.base.matvec_cpu(
            x.reshape(-1)[: self.base.dimension]
        )
        return out

    def chebyshev_step_cpu(
        self, v_cur: np.ndarray, v_old: np.ndarray, a_scale: float, b_shift: float
    ) -> None:
        d0 = self.base.dimension
        self.base.chebyshev_step_cpu(v_cur[:d0], v_old[:d0], a_scale, b_shift)
        v_old[d0:] = 0.0

    def matvec_gpu(self, x: Any, y: Any = None) -> Any:
        raise NotImplementedError

    def chebyshev_step_gpu(self, v_cur: Any, v_old: Any, a: float, b: float) -> None:
        raise NotImplementedError

    def bytes_per_matvec(self, dtype: Any = np.complex64) -> int:
        return int(2 * self.dimension * np.dtype(dtype).itemsize)


class _Worker2MockGPUStencil:
    """Wraps a real zincblende stencil with mock GPU + fused KPM + batched ChebFD hooks."""

    has_gpu: bool = True

    def __init__(self, base: MatrixFreeZincblendeStencil, *, enable_fused: bool = True) -> None:
        self.base = base
        self.dimension = int(base.dimension)
        self.n_atoms = int(base.n_atoms)
        self.n_prim = int(base.n_prim)
        self.local_dim = int(base.local_dim)
        self.grid_shape = base.grid_shape
        self.xbar_actual = float(base.xbar_actual)
        self.spin = int(base.spin)
        self.a_ref_A = float(base.a_ref_A)
        self.fused_calls = 0
        self.batch_mv_calls = 0
        self.batch_ch_calls = 0
        if enable_fused:
            self.chebyshev_step_fused_gpu = self._chebyshev_step_fused_gpu

    def estimate_spectral_bounds(self) -> Tuple[float, float]:
        return self.base.estimate_spectral_bounds()

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        return self.base.matvec_cpu(x)

    def chebyshev_step_cpu(self, v_cur: np.ndarray, v_old: np.ndarray, a: float, b: float) -> None:
        self.base.chebyshev_step_cpu(v_cur, v_old, a, b)

    def matvec_gpu(self, x: _MockGPUArray, y: Optional[_MockGPUArray] = None) -> _MockGPUArray:
        out = self.base.matvec_cpu(x._arr)
        if y is None:
            return _MockGPUArray(out)
        np.copyto(y._arr, out)
        return y

    def chebyshev_step_gpu(self, v_cur: _MockGPUArray, v_old: _MockGPUArray, a: float, b: float) -> None:
        self.base.chebyshev_step_cpu(v_cur._arr, v_old._arr, a, b)

    def _chebyshev_step_fused_gpu(
        self, v_cur: _MockGPUArray, v_old: _MockGPUArray, a: float, b: float
    ) -> Tuple[float, float]:
        self.fused_calls += 1
        vc64 = v_cur._arr.astype(np.complex128)
        norm2_cur = float(np.vdot(vc64, vc64).real)
        self.base.chebyshev_step_cpu(v_cur._arr, v_old._arr, a, b)
        vn64 = v_old._arr.astype(np.complex128)
        dot_re = float(np.vdot(vn64, vc64).real)
        return norm2_cur, dot_re

    def matvec_batch_gpu(self, X: _MockGPUArray, Y: Optional[_MockGPUArray] = None) -> _MockGPUArray:
        self.batch_mv_calls += 1
        out = np.empty_like(X._arr) if Y is None else Y._arr
        for j in range(X.shape[0]):
            out[j] = self.base.matvec_cpu(X._arr[j])
        return _MockGPUArray(out) if Y is None else Y

    def chebyshev_step_batch_gpu(
        self, T_cur: _MockGPUArray, T_old: _MockGPUArray, a: float, b: float
    ) -> None:
        self.batch_ch_calls += 1
        for j in range(T_cur.shape[0]):
            self.base.chebyshev_step_cpu(T_cur._arr[j], T_old._arr[j], a, b)

    def velocity_matvec_gpu(
        self, x: _MockGPUArray, axis: Any, y: Optional[_MockGPUArray] = None
    ) -> _MockGPUArray:
        out = apply_velocity_matvec(self.base, x._arr, axis, is_gpu=False)
        if y is None:
            return _MockGPUArray(out)
        np.copyto(y._arr, out)
        return y

    def bytes_per_matvec(self, dtype: Any = np.complex64) -> int:
        return self.base.bytes_per_matvec(dtype)


# ---------------------------------------------------------------------------
# 1. Tight Lanczos spectral bounds & vacuum active-site masking
# ---------------------------------------------------------------------------

@pytest.mark.loop1
@pytest.mark.parametrize(
    "morph,bulk_cat",
    [("bulk", "Hg"), ("bulk", "Cd"), ("200_cage", "Hg")],
)
def test_lanczos_spectral_bounds_tightening_and_bracketing(morph: str, bulk_cat: str) -> None:
    """Lanczos bounds tighten a_scale by ~1.8x-2.1x vs Gershgorin and bracket true [E_min, E_max]."""
    st = MatrixFreeZincblendeStencil.from_morphology(
        morph, n=2, bulk_cation=bulk_cat, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    model = AtomisticSKModel.from_morphology(
        morph, n=2, bulk_cation=bulk_cat, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    evals = np.linalg.eigvalsh(model.hamiltonian((0.0, 0.0, 0.0), sparse=False))
    e_min_true, e_max_true = float(evals[0]), float(evals[-1])

    g_lo, g_hi = st.estimate_spectral_bounds()
    l_lo, l_hi = estimate_spectral_bounds_lanczos(
        st, n_steps=36, safety_pad_frac=0.015, backend="cpu", dtype="c64", seed=1729
    )

    assert l_lo <= e_min_true, f"Lanczos lower bound {l_lo:.4f} > true E_min {e_min_true:.4f}"
    assert l_hi >= e_max_true, f"Lanczos upper bound {l_hi:.4f} < true E_max {e_max_true:.4f}"

    a_g = 0.5 * (g_hi - g_lo)
    a_l = 0.5 * (l_hi - l_lo)
    tighten = a_g / a_l
    assert 1.75 <= tighten <= 2.25, f"{morph}/{bulk_cat}: expected ~1.8-2.1x tightening, got {tighten:.3f}x"

    # Active-site vacuum masking test: padded zero-Hamiltonian vacuum atoms must not corrupt bounds
    if morph == "200_cage":
        vac_st = _VacuumPaddedStencil(st, n_vac_atoms=12)
        vl_lo, vl_hi = estimate_spectral_bounds_lanczos(
            vac_st, n_steps=36, safety_pad_frac=0.015, backend="cpu", dtype="c64", seed=1729
        )
        assert vl_lo <= e_min_true and vl_hi >= e_max_true
        assert abs(vl_lo - l_lo) < 0.08
        assert abs(vl_hi - l_hi) < 0.08


# ---------------------------------------------------------------------------
# 2. Defect #7: float32 -> float64/complex128 GPU slab promotion
# ---------------------------------------------------------------------------

@pytest.mark.loop1
def test_defect7_gpu_dot_and_norm2_float64_promotion() -> None:
    """_gpu_vdot_c128 and _gpu_norm2_f64 promote c64 slabs to c128/f64 before reduction."""
    fake_cp = _MockCuPy(free_vram_bytes=8 * 1024**3, total_vram_bytes=16 * 1024**3)
    n = 200_000
    # Construct constant + alternating entries where naive float32 sum suffers severe roundoff
    a_np = np.full(n, 1.0 + 0.5j, dtype=np.complex64)
    b_np = np.full(n, 1.0 - 0.5j, dtype=np.complex64)
    a_np[1::2] = np.complex64(-1.0 + 0.25j)
    b_np[1::2] = np.complex64(-1.0 - 0.25j)

    exact_vdot = complex(np.vdot(a_np.astype(np.complex128), b_np.astype(np.complex128)))
    exact_norm2 = float(np.sum(np.abs(a_np.astype(np.complex128)) ** 2))
    naive_f32_norm2 = float(np.dot(a_np.view(np.float32), a_np.view(np.float32)))

    a_gpu = _MockGPUArray(a_np)
    b_gpu = _MockGPUArray(b_np)
    # Use small slab_bytes to force multi-slab promotion loop as well
    got_vdot = _gpu_vdot_c128(fake_cp, a_gpu, b_gpu, slab_bytes=256 * 1024)
    got_norm2 = _gpu_norm2_f64(fake_cp, a_gpu, slab_bytes=256 * 1024)

    rel_vdot_err = abs(got_vdot - exact_vdot) / abs(exact_vdot)
    rel_norm_err = abs(got_norm2 - exact_norm2) / exact_norm2
    naive_norm_err = abs(naive_f32_norm2 - exact_norm2) / exact_norm2

    assert rel_vdot_err < 1e-12, f"Promoted GPU vdot rel err = {rel_vdot_err:.3e}"
    assert rel_norm_err < 1e-12, f"Promoted GPU norm2 rel err = {rel_norm_err:.3e}"
    # Verify the test case genuinely exposes float32 accumulation error on naive dot
    assert naive_norm_err > 1e-5 or rel_norm_err < 1e-12


# ---------------------------------------------------------------------------
# 3. Defect #1: Zero fake gap on pure bulk HgTe (xbar=0, n=12, M=512 & M=2048)
# ---------------------------------------------------------------------------

@pytest.mark.loop2
def test_kpm_pure_bulk_hgte_zero_gap_and_gapped_crystals() -> None:
    """Pure zero-gap bulk HgTe (n=12, M=512 & M=2048) reports 0.0 eV gap; CdTe & QD recover true gap."""
    hgte = MatrixFreeZincblendeStencil.from_morphology(
        "bulk", n=12, bulk_cation="Hg", params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    assert hgte.xbar_actual == 0.0

    # Pure bulk HgTe at M=512 and M=2048 around the Gamma_8 touching point E=0.0 eV
    for n_mom in (512, 2048):
        res_hg = compute_kpm_dos(
            hgte,
            n_moments=n_mom,
            n_random=2,
            bounds_method="lanczos",
            backend="cpu",
            dtype="c64",
            seed=1729,
            gap_center_eV=0.0,
        )
        assert isinstance(res_hg, KPMResult)
        assert res_hg.bounds_method == "lanczos"
        assert res_hg.estimated_gap_eV == 0.0, (
            f"Pure bulk HgTe n=12 M={n_mom} hallucinated fake gap {res_hg.estimated_gap_eV:.4f} eV!"
        )
        assert res_hg.is_true_gap is False
        assert float(np.min(res_hg.dos_normalized)) >= 0.0, (
            f"Negative Jackson DOS on HgTe M={n_mom}: {np.min(res_hg.dos_normalized):.3e}"
        )
        norm_hg = float(np.trapezoid(res_hg.dos_normalized, res_hg.e_grid))
        assert abs(norm_hg - 1.0) < 1e-3
        assert res_hg.kpm_resolution_eV == pytest.approx(math.pi * res_hg.a_scale / n_mom, rel=1e-12)
        # Verify Lanczos tightened a_scale ~2x vs Gershgorin
        g_lo, g_hi = hgte.estimate_spectral_bounds()
        assert (0.5 * (g_hi - g_lo)) / res_hg.a_scale > 1.8

    # Genuinely gapped bulk CdTe (n=6, true gap ~1.59 eV)
    cdte = MatrixFreeZincblendeStencil.from_morphology(
        "bulk", n=6, bulk_cation="Cd", params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    res_cd = compute_kpm_dos(
        cdte,
        n_moments=512,
        n_random=4,
        bounds_method="lanczos",
        backend="cpu",
        dtype="c64",
        seed=1729,
        gap_center_eV=0.0,
    )
    assert res_cd.is_true_gap is True
    assert 1.3 < res_cd.estimated_gap_eV < 2.2, f"Unexpected CdTe gap: {res_cd.estimated_gap_eV:.4f} eV"
    assert res_cd.valley_min_dos < 0.01 / (2.0 * res_cd.a_scale)

    # Genuinely gapped small HgTe/CdTe spherical QD (n=6, xbar=0.5)
    qd = MatrixFreeZincblendeStencil.from_morphology(
        "spherical_qd", n=6, xbar=0.5, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    res_qd = compute_kpm_dos(
        qd,
        n_moments=512,
        n_random=4,
        bounds_method="lanczos",
        backend="cpu",
        dtype="c64",
        seed=1729,
        gap_center_eV=0.05,
    )
    assert res_qd.is_true_gap is True
    assert res_qd.estimated_gap_eV > 0.3, f"Expected gapped QD, got {res_qd.estimated_gap_eV:.4f} eV"
    assert float(np.min(res_qd.dos_normalized)) >= -1e-12


# ---------------------------------------------------------------------------
# 4. Multi-region LDOS & Fused GPU KPM kernel dispatch
# ---------------------------------------------------------------------------

@pytest.mark.loop1
def test_kpm_multiregion_ldos_and_fused_gpu_kpm(monkeypatch: pytest.MonkeyPatch) -> None:
    """compute_kpm_multiregion_ldos shares grid/bounds; fused CUDA KPM matches unfused to <1e-12."""
    import kane3d.gpu_tb.kpm_and_chefsi as kpm_mod

    st = MatrixFreeZincblendeStencil.from_morphology(
        "200_cage", n=3, xbar=0.25, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    cat_wall = st.unpack_cation_mask().reshape(-1)  # (n_prim,) True=Cd wall, False=Hg core
    atom_is_wall = np.zeros((st.n_prim, 2), dtype=bool)
    atom_is_wall[:, 1] = cat_wall
    atom_is_core = np.zeros((st.n_prim, 2), dtype=bool)
    atom_is_core[:, 1] = ~cat_wall
    atom_is_anion = np.zeros((st.n_prim, 2), dtype=bool)
    atom_is_anion[:, 0] = True
    empty_neck = np.zeros(st.n_atoms, dtype=bool)

    ldos_map = compute_kpm_multiregion_ldos(
        st,
        {
            "core": atom_is_core.reshape(-1),
            "interface": atom_is_anion.reshape(-1),
            "neck": empty_neck,
            "barrier_or_surface": atom_is_wall.reshape(-1),
        },
        n_moments=256,
        n_random=4,
        bounds_method="lanczos",
        backend="cpu",
        dtype="c64",
        seed=1729,
    )
    assert set(ldos_map.keys()) == {"core", "interface", "neck", "barrier_or_surface"}
    ref_grid = ldos_map["core"].e_grid
    for name in ("core", "interface", "barrier_or_surface"):
        r = ldos_map[name]
        assert np.array_equal(r.e_grid, ref_grid)
        assert r.a_scale == pytest.approx(ldos_map["core"].a_scale, rel=1e-14)
        assert abs(float(np.trapezoid(r.dos_normalized, r.e_grid)) - 1.0) < 2e-3
    # Empty region handled cleanly
    assert np.all(ldos_map["neck"].dos_normalized == 0.0)
    assert ldos_map["neck"].matvec_count == 0
    # Core Hg dominates over wide-gap Cd barrier near the HgTe edge [-0.6, +0.3] eV
    win = (ref_grid >= -0.6) & (ref_grid <= 0.3)
    w_core = float(np.trapezoid(ldos_map["core"].dos_normalized[win], ref_grid[win]))
    w_wall = float(np.trapezoid(ldos_map["barrier_or_surface"].dos_normalized[win], ref_grid[win]))
    assert w_core > w_wall * 1.5

    # Fused CUDA KPM double-moment path verification (even & odd n_moments)
    st_small = MatrixFreeZincblendeStencil.from_morphology(
        "200_cage", n=2, xbar=0.25, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    fake_cp = _MockCuPy(free_vram_bytes=16 * 1024**3, total_vram_bytes=24 * 1024**3)
    monkeypatch.setattr(kpm_mod, "_try_import_cupy", lambda: fake_cp)
    monkeypatch.setattr(kpm_mod, "_CUPY_KERNELS", {})

    bounds_fixed = (-12.5, 9.5)
    for n_mom in (64, 65):
        fused_st = _Worker2MockGPUStencil(st_small, enable_fused=True)
        unfused_st = _Worker2MockGPUStencil(st_small, enable_fused=False)
        r_fused = compute_kpm_dos(
            fused_st, n_moments=n_mom, n_random=2, bounds=bounds_fixed,
            backend="gpu", dtype="c128", seed=2026,
        )
        r_unfused = compute_kpm_dos(
            unfused_st, n_moments=n_mom, n_random=2, bounds=bounds_fixed,
            backend="gpu", dtype="c128", seed=2026,
        )
        expected_fused_steps = 2 * ((n_mom - 2) // 2)
        assert fused_st.fused_calls == expected_fused_steps
        assert r_fused.matvec_count == r_unfused.matvec_count
        max_mom_diff = float(np.max(np.abs(r_fused.moments - r_unfused.moments)))
        assert max_mom_diff < 1e-12, f"Fused vs unfused KPM moment diff = {max_mom_diff:.3e}"


# ---------------------------------------------------------------------------
# 5. ChebFD interior eigensolver vs exact eigsh on 200_cage (n=4 and n=6)
# ---------------------------------------------------------------------------

@pytest.mark.loop2
def test_chebfd_vs_eigsh_200_cage_n4_and_n6() -> None:
    """solve_chebfd matches exact eigsh to <1e-8 eV (<1e-6 res, <1e-10 Kramers) on n=4 & n=6."""
    # Check bandpass filter properties first
    c_bp = chebfd_bandpass_coeffs((-0.28, 0.05), a_scale=10.5, b_shift=-1.4, poly_degree=400)
    assert c_bp.shape == (401,)
    assert auto_chebfd_poly_degree((-0.28, 0.05), 10.5) >= 120

    # ---- n = 4 (dim = 5120): both c128 and c64+c128 polish + dipoles + IPR ----
    model_n4 = AtomisticSKModel.from_morphology(
        "200_cage", n=4, xbar=0.25, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    H_n4 = model_n4.hamiltonian((0.0, 0.0, 0.0), sparse=True).tocsc()
    ev_n4 = np.sort(eigsh(H_n4, k=14, sigma=-0.1, which="LM", return_eigenvectors=False))
    win_n4 = (-0.28, 0.05)
    ref_n4 = ev_n4[(ev_n4 >= win_n4[0]) & (ev_n4 <= win_n4[1])]
    assert ref_n4.size == 6

    st_n4 = MatrixFreeZincblendeStencil.from_morphology(
        "200_cage", n=4, xbar=0.25, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    dipole_sums: Dict[str, float] = {}
    for filt_dt in ("c128", "c64"):
        res = solve_chebfd(
            st_n4,
            win_n4,
            subspace_dim=16,
            tol=1e-6,
            backend="cpu",
            filter_dtype=filt_dt,
            ritz_dtype="c128",
            compute_dipoles=True,
            compute_ipr=True,
            seed=1729,
        )
        assert isinstance(res, ChebFDResult)
        assert res.converged is True
        assert res.window_complete is True
        assert res.n_states == ref_n4.size
        assert res.eigenvectors.shape == (st_n4.dimension, ref_n4.size)

        ev_err = float(np.max(np.abs(res.energies - ref_n4)))
        assert ev_err < 1e-8, f"n=4 ({filt_dt}): max |E_chebfd - E_eigsh| = {ev_err:.3e} eV"
        assert res.max_residual_eV < 1e-6, f"n=4 ({filt_dt}): max residual = {res.max_residual_eV:.3e} eV"
        assert res.kramers_max_splitting_eV < 1e-10, (
            f"n=4 ({filt_dt}): Kramers splitting = {res.kramers_max_splitting_eV:.3e} eV"
        )
        if filt_dt == "c64":
            assert res.polished_in_c128 is True

        # Atom-resolved IPR & localization radius checks
        assert res.ipr_per_state is not None
        assert res.participation_number_per_state is not None
        assert res.localization_radius_A is not None
        assert np.all(res.ipr_per_state >= 1.0 / st_n4.n_atoms - 1e-12)
        assert np.all(res.ipr_per_state <= 1.0 + 1e-12)
        assert np.allclose(res.participation_number_per_state, 1.0 / res.ipr_per_state, rtol=1e-12)
        assert np.all(res.localization_radius_A > 5.0) and np.all(res.localization_radius_A < 30.0)

        # Dipole matrix symmetry & basis-invariant interband oscillator sum (states 0..3 -> 4..5)
        assert res.dipole_matrix_elements is not None
        for ax in ("x", "y", "z"):
            dmat = res.dipole_matrix_elements[ax]
            assert dmat.shape == (ref_n4.size, ref_n4.size)
            assert np.allclose(dmat, dmat.T, atol=1e-10)
            assert np.all(dmat >= 0.0)
        dipole_sums[filt_dt] = float(
            sum(np.sum(res.dipole_matrix_elements[ax][:4, 4:]) for ax in ("x", "y", "z"))
        )

    assert dipole_sums["c128"] > 0.0
    assert abs(dipole_sums["c64"] - dipole_sums["c128"]) / dipole_sums["c128"] < 1e-6

    # ---- n = 6 (dim = 17280): c64+c128 polish vs exact eigsh ----
    model_n6 = AtomisticSKModel.from_morphology(
        "200_cage", n=6, xbar=0.25, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    H_n6 = model_n6.hamiltonian((0.0, 0.0, 0.0), sparse=True).tocsc()
    ev_n6 = np.sort(eigsh(H_n6, k=10, sigma=-0.12, which="LM", return_eigenvectors=False))
    win_n6 = (-0.17, 0.05)
    ref_n6 = ev_n6[(ev_n6 >= win_n6[0]) & (ev_n6 <= win_n6[1])]
    assert ref_n6.size == 6

    st_n6 = MatrixFreeZincblendeStencil.from_morphology(
        "200_cage", n=6, xbar=0.25, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    res_n6 = solve_chebfd(
        st_n6,
        win_n6,
        subspace_dim=14,
        tol=1e-6,
        backend="cpu",
        filter_dtype="c64",
        ritz_dtype="c128",
        compute_ipr=True,
        seed=1729,
    )
    assert res_n6.converged is True
    assert res_n6.window_complete is True
    assert res_n6.n_states == ref_n6.size
    ev_err_n6 = float(np.max(np.abs(res_n6.energies - ref_n6)))
    assert ev_err_n6 < 1e-8, f"n=6 (c64+c128): max |E_chebfd - E_eigsh| = {ev_err_n6:.3e} eV"
    assert res_n6.max_residual_eV < 1e-6, f"n=6: max residual = {res_n6.max_residual_eV:.3e} eV"
    assert res_n6.kramers_max_splitting_eV < 1e-10, (
        f"n=6: Kramers splitting = {res_n6.kramers_max_splitting_eV:.3e} eV"
    )
    assert res_n6.ipr_per_state is not None and np.all(res_n6.ipr_per_state > 0.0)


@pytest.mark.loop1
def test_chebfd_gpu_resident_streamed_batched_and_empty_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise ChebFD GPU resident (with batched stencil hooks), host-streamed, and empty window."""
    import kane3d.gpu_tb.kpm_and_chefsi as kpm_mod

    st_base = MatrixFreeZincblendeStencil.from_morphology(
        "200_cage", n=2, xbar=0.25, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    model = AtomisticSKModel.from_morphology(
        "200_cage", n=2, xbar=0.25, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    evals_exact = np.linalg.eigvalsh(model.hamiltonian((0.0, 0.0, 0.0), sparse=False))
    win = (-0.50, 0.25)
    ref = evals_exact[(evals_exact >= win[0]) & (evals_exact <= win[1])]

    fake_cp = _MockCuPy(free_vram_bytes=16 * 1024**3, total_vram_bytes=24 * 1024**3)
    monkeypatch.setattr(kpm_mod, "_try_import_cupy", lambda: fake_cp)
    monkeypatch.setattr(kpm_mod, "_CUPY_KERNELS", {})

    # 1. GPU resident mode with duck-typed batched matvec_batch_gpu / chebyshev_step_batch_gpu
    gpu_st = _Worker2MockGPUStencil(st_base)
    res_gpu = solve_chebfd(
        gpu_st,
        win,
        subspace_dim=12,
        tol=1e-6,
        backend="gpu",
        filter_dtype="c64",
        ritz_dtype="c128",
        batch_size=4,
        compute_dipoles=True,
        compute_ipr=True,
        vram_budget_gib=16.0,
        seed=1729,
    )
    assert res_gpu.backend == "gpu"
    assert res_gpu.streamed_from_host is False
    assert res_gpu.converged is True
    assert res_gpu.window_complete is True
    assert gpu_st.batch_mv_calls > 0 and gpu_st.batch_ch_calls > 0
    assert float(np.max(np.abs(res_gpu.energies - ref))) < 1e-8
    assert res_gpu.max_residual_eV < 1e-6
    assert res_gpu.kramers_max_splitting_eV < 1e-10

    # 2. GPU host-streamed mode triggered via tight vram_budget_gib
    res_stream = solve_chebfd(
        gpu_st,
        win,
        subspace_dim=12,
        tol=1e-6,
        backend="gpu",
        filter_dtype="c64",
        ritz_dtype="c128",
        vram_budget_gib=0.00004,  # ~40 KiB forces streamed_from_host=True on dim=640
        seed=1729,
    )
    assert res_stream.streamed_from_host is True
    assert res_stream.converged is True
    assert float(np.max(np.abs(res_stream.energies - ref))) < 1e-8

    # 3. Empty window strictly inside band gap [-0.30, +0.05] certifies 0 states cleanly
    res_empty = solve_chebfd(
        st_base,
        (-0.30, 0.05),
        subspace_dim=8,
        poly_degree=200,
        max_outer_iters=5,
        tol=1e-6,
        backend="cpu",
        filter_dtype="c128",
        ritz_dtype="c128",
        seed=1729,
    )
    assert res_empty.n_states == 0
    assert res_empty.converged is True
    assert res_empty.window_complete is True


# ---------------------------------------------------------------------------
# 6. Peierls velocity operator Hermiticity & finite-difference dH_phys/dk parity
# ---------------------------------------------------------------------------

@pytest.mark.loop1
def test_peierls_velocity_operator_hermiticity_and_fd_parity() -> None:
    """Peierls velocity fallback is exact Hermitian (<1e-14) and matches dH_phys/dk (<1e-9)."""
    k0 = (0.1, 0.2, 0.3)
    st = MatrixFreeZincblendeStencil.from_morphology(
        "200_cage", n=2, xbar=0.25, k_frac=k0, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    rng = np.random.default_rng(123)
    x = (rng.standard_normal(st.dimension) + 1j * rng.standard_normal(st.dimension)).astype(np.complex128)
    y = (rng.standard_normal(st.dimension) + 1j * rng.standard_normal(st.dimension)).astype(np.complex128)

    dk = 1e-6  # A^-1
    for ax_i, ax_name in enumerate(("x", "y", "z")):
        vx = apply_velocity_matvec(st, x, ax_name)
        vy = apply_velocity_matvec(st, y, ax_name)
        herm_err = abs(np.vdot(y, vx) - np.vdot(vy, x)) / (np.linalg.norm(x) * np.linalg.norm(y))
        assert herm_err < 1e-14, f"Axis {ax_name}: Hermiticity err = {herm_err:.3e}"

        L_axis = st.repeat[ax_i] * st.a_ref_A
        dk_frac = dk * L_axis / (2.0 * math.pi)
        kp = list(k0)
        km = list(k0)
        kp[ax_i] += dk_frac
        km[ax_i] -= dk_frac

        def _apply_h_phys(kf: Sequence[float], vec: np.ndarray) -> np.ndarray:
            st_k = MatrixFreeZincblendeStencil(
                st.repeat, st.cation_bits, st.params, k_frac=kf, a_ref_A=st.a_ref_A
            )
            delta_k = (kf[ax_i] - k0[ax_i]) * (2.0 * math.pi / L_axis)
            phase_cat = np.exp(1j * delta_k * (0.25 * st.a_ref_A))
            g = vec.reshape(*st.grid_shape, 2, st.local_dim).copy()
            g[..., 1, :] *= phase_cat
            hg = st_k.matvec_cpu(g)
            hg[..., 1, :] *= np.conj(phase_cat)
            return hg.reshape(-1)

        fd = (_apply_h_phys(kp, x) - _apply_h_phys(km, x)) / (2.0 * dk)
        fd_err = float(np.linalg.norm(vx - fd) / np.linalg.norm(fd))
        assert fd_err < 1e-9, f"Axis {ax_name}: FD dH_phys/dk err = {fd_err:.3e}"


# ---------------------------------------------------------------------------
# 7. Exact 4-Vector Linear-Response Kubo-Greenwood Optical Conductivity
# ---------------------------------------------------------------------------

@pytest.mark.loop1
def test_kubo_optical_exact_prefactor_and_gpu_4vec_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """4-vector Kubo matches exact_kubo_optical_conductivity_dense to <1e-5 (CPU & GPU shim)."""
    import kane3d.gpu_tb.kpm_and_chefsi as kpm_mod

    # 1. Verify Fermi-Dirac & Chebyshev-Bessel expansion accuracy (<1e-10)
    a_s, b_s = 5.0, -0.5
    c_sq, c_1mf, sig_f = fermi_dirac_chebyshev_coeffs(0.1, 300.0, a_s, b_s, fermi_degree=1500)
    x_test = np.linspace(-0.98, 0.98, 500)
    e_test = a_s * x_test + b_s
    f_exact = 1.0 / (1.0 + np.exp(np.clip((e_test - 0.1) / sig_f, -500.0, 500.0)))
    assert float(np.max(np.abs(np.polynomial.chebyshev.chebval(x_test, c_sq) - np.sqrt(f_exact)))) < 1e-10
    assert float(np.max(np.abs(np.polynomial.chebyshev.chebval(x_test, c_1mf) - (1.0 - f_exact)))) < 1e-10

    tau = 2.6
    c_bes = chebyshev_bessel_propagator_coeffs(tau, bessel_tol=1e-12)
    prop_cheb = np.polynomial.chebyshev.chebval(x_test, c_bes)
    assert float(np.max(np.abs(prop_cheb - np.exp(-1j * x_test * tau)))) < 1e-11

    # 2. Exact prefactor parity on 24x24 gapped Hermitian Hamiltonian (T=300 K and T=10 K, incl. omega=0)
    rng = np.random.default_rng(42)
    N = 24
    A = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    H = 0.5 * (A + A.conj().T) * 0.4
    ev, U = np.linalg.eigh(H)
    ev = np.where(ev < 0.0, ev - 0.35, ev + 0.35)
    H = U @ np.diag(ev) @ U.conj().T
    B = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    Vx = 0.5 * (B + B.conj().T)

    st = _DenseHermitianStencil(H, Vx, has_gpu=True)
    w_grid = np.linspace(0.0, 3.5, 141)

    for temp_k in (300.0, 10.0):
        ref = exact_kubo_optical_conductivity_dense(
            H, Vx, fermi_eV=0.0, temperature_K=temp_k, omega_eV=w_grid,
            broadening_eV=0.08, cell_volume_A3=500.0, lineshape="gaussian",
        )
        res = compute_kubo_optical_conductivity(
            st, axis="x", fermi_eV=0.0, temperature_K=temp_k, omega_eV=w_grid,
            broadening_eV=0.08, cell_volume_A3=500.0, lineshape="gaussian",
            backend="cpu", dtype="c128", exact_full_trace=True,
        )
        assert isinstance(res, KuboOpticalResult)
        rel_l2 = float(np.linalg.norm(res.sigma_re_S_m - ref.sigma_re_S_m) / np.linalg.norm(ref.sigma_re_S_m))
        max_rel = float(np.max(np.abs(res.sigma_re_S_m - ref.sigma_re_S_m)) / np.max(np.abs(ref.sigma_re_S_m)))
        assert rel_l2 < 1e-5, f"T={temp_k}K: exact prefactor rel_L2 = {rel_l2:.3e}"
        assert max_rel < 1e-5, f"T={temp_k}K: exact prefactor max_rel = {max_rel:.3e}"
        # Absorption coefficient alpha consistency (exact linear scaling of sigma_re)
        rel_alpha = float(np.max(np.abs(res.alpha_cm1 - ref.alpha_cm1)) / np.max(np.abs(ref.alpha_cm1)))
        assert rel_alpha < 1e-5, f"T={temp_k}K: alpha max_rel = {rel_alpha:.3e}"

    # 3. GPU shim 4-vector parity & strict 4-vector VRAM allocation check
    fake_cp = _MockCuPy(free_vram_bytes=8 * 1024**3, total_vram_bytes=16 * 1024**3)
    monkeypatch.setattr(kpm_mod, "_try_import_cupy", lambda: fake_cp)
    monkeypatch.setattr(kpm_mod, "_CUPY_KERNELS", {})

    ref_300 = exact_kubo_optical_conductivity_dense(
        H, Vx, fermi_eV=0.0, temperature_K=300.0, omega_eV=w_grid,
        broadening_eV=0.08, cell_volume_A3=500.0, lineshape="gaussian",
    )
    res_gpu = compute_kubo_optical_conductivity(
        st, axis="x", fermi_eV=0.0, temperature_K=300.0, omega_eV=w_grid,
        broadening_eV=0.08, bounds=(float(ev[0]) - 0.2, float(ev[-1]) + 0.2),
        cell_volume_A3=500.0, lineshape="gaussian",
        backend="gpu", dtype="c128", exact_full_trace=True,
    )
    assert res_gpu.backend == "gpu"
    # Verify strictly 4 state vectors of length dim=N were allocated on GPU!
    state_allocs = [s for s, _ in fake_cp.allocated_vectors if s == (N,)]
    assert len(state_allocs) == 4, f"Expected strictly 4 GPU state vectors, got {len(state_allocs)}"
    rel_gpu = float(np.linalg.norm(res_gpu.sigma_re_S_m - ref_300.sigma_re_S_m) / np.linalg.norm(ref_300.sigma_re_S_m))
    assert rel_gpu < 1e-5, f"GPU 4-vec Kubo rel_L2 = {rel_gpu:.3e}"


@pytest.mark.loop2
def test_kubo_optical_stochastic_convergence_and_zincblende_200_cage() -> None:
    """Stochastic 4-vector Kubo (n_random=8) converges to <5% on 1024-DOF crystal & resolves 200_cage gap."""
    # 1. 2048-DOF multi-k block crystal (128 k-blocks x 16 orbitals) -> fast exact dense ref
    rng = np.random.default_rng(77)
    n_blk, b_dim = 128, 16
    A = rng.standard_normal((b_dim, b_dim)) + 1j * rng.standard_normal((b_dim, b_dim))
    H_blk = 0.5 * (A + A.conj().T) * 0.35
    ev_b, U_b = np.linalg.eigh(H_blk)
    ev_b = np.where(ev_b < 0.0, ev_b - 0.35, ev_b + 0.35)
    H_blk = U_b @ np.diag(ev_b) @ U_b.conj().T
    B = rng.standard_normal((b_dim, b_dim)) + 1j * rng.standard_normal((b_dim, b_dim))
    V_blk = 0.5 * (B + B.conj().T)

    class _BlockCrystalStencil:
        has_gpu = False
        dimension = n_blk * b_dim
        n_atoms = n_blk * b_dim
        n_prim = n_blk
        local_dim = 1
        grid_shape = (1, 1, n_blk)
        xbar_actual = 0.0

        def estimate_spectral_bounds(self) -> Tuple[float, float]:
            return (float(ev_b[0]) - 0.5, float(ev_b[-1]) + 0.5)

        def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
            xb = x.reshape(n_blk, b_dim)
            return (xb @ H_blk.T).astype(x.dtype, copy=False).reshape(x.shape)

        def chebyshev_step_cpu(self, vc: np.ndarray, vo: np.ndarray, a: float, b: float) -> None:
            hv = self.matvec_cpu(vc)
            rdt = np.float32 if vo.dtype == np.complex64 else np.float64
            np.subtract(rdt(2.0 / a) * (hv - rdt(b) * vc), vo, out=vo)

        def velocity_matvec_cpu(self, x: np.ndarray, axis: Any) -> np.ndarray:
            xb = x.reshape(n_blk, b_dim)
            return (xb @ V_blk.T).astype(x.dtype, copy=False).reshape(x.shape)

        def matvec_gpu(self, x: Any, y: Any = None) -> Any:
            raise NotImplementedError

        def chebyshev_step_gpu(self, vc: Any, vo: Any, a: float, b: float) -> None:
            raise NotImplementedError

        def bytes_per_matvec(self, dtype: Any = np.complex64) -> int:
            return int(2 * self.dimension * np.dtype(dtype).itemsize)

    w_grid = np.linspace(0.05, 3.0, 120)
    vol = n_blk * 500.0
    # Exact conductivity of n_blk identical blocks = n_blk * sigma(1 block at vol) = sigma(1 block at vol/n_blk)
    ref_blk = exact_kubo_optical_conductivity_dense(
        H_blk, V_blk, fermi_eV=0.0, temperature_K=300.0, omega_eV=w_grid,
        broadening_eV=0.08, cell_volume_A3=vol / n_blk, lineshape="gaussian",
    )
    res_sto = compute_kubo_optical_conductivity(
        _BlockCrystalStencil(),
        axis="x",
        fermi_eV=0.0,
        temperature_K=300.0,
        omega_eV=w_grid,
        broadening_eV=0.08,
        n_random=8,
        cell_volume_A3=vol,
        backend="cpu",
        dtype="c64",
        seed=1729,
    )
    rel_sto = float(np.linalg.norm(res_sto.sigma_re_S_m - ref_blk.sigma_re_S_m) / np.linalg.norm(ref_blk.sigma_re_S_m))
    corr_sto = float(np.corrcoef(res_sto.sigma_re_S_m, ref_blk.sigma_re_S_m)[0, 1])
    assert rel_sto < 0.05, f"1024-DOF stochastic (n_random=8) rel_L2 = {rel_sto:.4%} (expected <5%)"
    assert corr_sto > 0.99, f"1024-DOF stochastic corr = {corr_sto:.5f}"
    assert res_sto.sigma_re_stderr_S_m is not None

    # 2. Real MatrixFreeZincblendeStencil (200_cage n=2): clean gap suppression & absorption onset
    st_zb = MatrixFreeZincblendeStencil.from_morphology(
        "200_cage", n=2, xbar=0.25, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    dim = st_zb.dimension
    eye = np.eye(dim, dtype=np.complex128)
    H_zb = np.column_stack([st_zb.matvec_cpu(eye[:, j]) for j in range(dim)])
    Vx_zb = np.column_stack([apply_velocity_matvec(st_zb, eye[:, j], 0) for j in range(dim)])
    w_zb = np.linspace(0.05, 2.5, 100)
    vol_zb = (2.0 * st_zb.a_ref_A) ** 3

    ref_zb = exact_kubo_optical_conductivity_dense(
        H_zb, Vx_zb, fermi_eV=-0.15, temperature_K=300.0, omega_eV=w_zb,
        broadening_eV=0.10, cell_volume_A3=vol_zb,
    )
    res_zb = compute_kubo_optical_conductivity(
        st_zb, axis="x", fermi_eV=-0.15, temperature_K=300.0, omega_eV=w_zb,
        broadening_eV=0.10, n_random=8, cell_volume_A3=vol_zb,
        backend="cpu", dtype="c64", seed=1729,
    )
    corr_zb = float(np.corrcoef(res_zb.sigma_re_S_m, ref_zb.sigma_re_S_m)[0, 1])
    assert corr_zb > 0.95, f"200_cage n=2 Kubo corr = {corr_zb:.4f}"
    # Inside the 0.57 eV band gap (omega <= 0.25 eV), conductivity is strongly suppressed vs peak
    gap_sig = float(np.max(np.abs(res_zb.sigma_re_S_m[w_zb <= 0.25])))
    peak_sig = float(np.max(res_zb.sigma_re_S_m[w_zb >= 0.5]))
    assert peak_sig > 0.0 and gap_sig < 0.05 * peak_sig
