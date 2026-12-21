"""GPU/CPU Matrix-Free 3D-FFT + Bulk-Block Preconditioned 8-Band Kane Eigensolvers.

Scales 3D Burt-Foreman + 3D Eshelby Pikus-Bir + Dresselhaus BIA plane-wave 8-band Kane
simulations cleanly to M = 7 (dim = 11,352; n_pw = 1,419) and M = 8 (dim = 16,872;
n_pw = 2,109) with zero dense matrix assembly and O(N_pw log N_pw) Hamiltonian action.

Architecture:
- ``GpuMFFFTKane8Operator``: matrix-free 3D-FFT Hamiltonian operator supporting
  ``backend="auto" | "cupy" | "cpu"`` and ``dtype="c64" | "c128"``. Packs all 32
  Burt-Foreman heterostructure channels (+ 8 local strain channels when strain is active)
  into a single batched 3D ``ifftn``/``fftn`` pass with flat 1D gather/scatter indexing,
  batched BLAS3/cuBLAS ``matmul`` for real-space 8x8 Pikus-Bir contractions, and an
  exact O(N_pw) ``(n_pw, 8, 8)`` bulk-block preconditioner ``(H_bulk(q) - z I)^{-1}``
  with Hermitian conjugate symmetry reuse ``P(z*) = P(z)^H``.
- ``solve_pw_mffft_gpu_k``: Shift-Invert right-preconditioned restarted GMRES (native
  GPU CGS2-GMRES loop on CuPy, SciPy GMRES on CPU) + ARPACK ``eigsh`` + exact ``c128``
  Rayleigh-Ritz polish + original-H residual, Kramers splitting, and Loop-2 high-k
  outer-shell weight diagnostics.
- ``solve_pw_mffft_feast_gpu_k``: Certified Polizzi complex-contour FEAST using upper
  half-plane Gauss-Legendre poles, exact Hermitian conjugate symmetry preconditioner
  halving, simultaneous batched dual-shift multi-RHS right-preconditioned GMRES, and
  exact ``c128`` Rayleigh-Ritz polish.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import fft as sp_fft
from scipy import linalg as sp_linalg
from scipy.sparse.linalg import LinearOperator, eigsh, gmres

from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8


# ---------------------------------------------------------------------------
# Backend / precision helpers
# ---------------------------------------------------------------------------


_PW_MFFFT_CUPY_STATUS: Dict[Tuple[int, str, str], Tuple[bool, Optional[str]]] = {}


def _try_import_cupy() -> Tuple[Any, Optional[str]]:
    """Return ``(cupy_module, None)`` if CuPy with a working CUDA device + NVRTC compiler is available."""
    try:
        import cupy as cp  # type: ignore[import-not-found]
    except Exception as exc:
        return None, f"CuPy import failed: {exc}"
    try:
        count = int(cp.cuda.runtime.getDeviceCount())
        if count <= 0:
            return None, "CuPy is installed but no CUDA device was detected."
        if hasattr(cp, "RawKernel"):
            cache_key = (
                id(cp),
                os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                os.environ.get("CUDA_PATH", ""),
            )
            cached = _PW_MFFFT_CUPY_STATUS.get(cache_key)
            if cached is None:
                try:
                    probe = cp.zeros((1,), dtype=cp.float32)
                    probe *= 1.0
                    cached = (True, None)
                except Exception as exc:
                    cached = (False, f"CUDA NVRTC compilation unavailable: {exc}")
                _PW_MFFFT_CUPY_STATUS[cache_key] = cached
            if not cached[0]:
                return None, cached[1]
    except Exception as exc:
        return None, f"CUDA runtime unavailable: {exc}"
    return cp, None


def _resolve_backend(backend: str) -> Tuple[str, Any]:
    """Resolve ``'auto' | 'cupy' | 'cpu'`` into ``(resolved_name, cupy_or_none)``."""
    b = str(backend).strip().lower()
    if b not in ("auto", "cupy", "cpu"):
        raise ValueError(f"Unknown backend '{backend}'. Expected 'auto', 'cupy', or 'cpu'.")
    if b == "cpu":
        return "cpu", None
    cp, err = _try_import_cupy()
    if cp is not None:
        return "cupy", cp
    if b == "cupy":
        raise RuntimeError(f"Requested backend='cupy' is unavailable ({err}).")
    return "cpu", None


def _normalize_dtype(dtype: Any) -> Tuple[str, np.dtype, np.dtype]:
    """Normalize precision spec to ``('c64' | 'c128', complex_dtype, real_dtype)``."""
    if dtype in ("c64", "complex64", np.complex64, np.dtype(np.complex64)):
        return "c64", np.dtype(np.complex64), np.dtype(np.float32)
    if dtype in ("c128", "complex128", np.complex128, np.dtype(np.complex128)):
        return "c128", np.dtype(np.complex128), np.dtype(np.float64)
    raise ValueError(f"Unknown dtype '{dtype}'. Expected 'c64' or 'c128'.")


def _to_numpy(arr: Any, cp: Any = None) -> np.ndarray:
    """Convert a NumPy or CuPy array to a host NumPy array without redundant copies."""
    if cp is not None and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr)


def _kramers_max_split(energies: np.ndarray) -> float:
    """Maximum pairwise splitting ``|E_{2j+1} - E_{2j}|`` across consecutive pairs."""
    n_pairs = len(energies) // 2
    if n_pairs == 0:
        return 0.0
    return float(np.max(np.abs(energies[1 : 2 * n_pairs : 2] - energies[0 : 2 * n_pairs : 2])))


def _safe_batched_inv_c128(A: np.ndarray, *, reg_imag: float = 1e-10) -> np.ndarray:
    """Invert batched ``(n_pw, 8, 8)`` complex128 matrices with singular-slice safeguard."""
    try:
        inv_A = np.linalg.inv(A)
        if np.isfinite(inv_A).all():
            return inv_A
    except np.linalg.LinAlgError:
        pass

    n_pw = A.shape[0]
    out = np.empty_like(A)
    eye8 = np.eye(8, dtype=np.complex128)
    for g in range(n_pw):
        blk = A[g]
        try:
            inv_blk = np.linalg.inv(blk)
            if not np.isfinite(inv_blk).all():
                raise np.linalg.LinAlgError("Non-finite block inverse")
            out[g] = inv_blk
        except np.linalg.LinAlgError:
            out[g] = np.linalg.inv(blk - (1j * reg_imag) * eye8)
    return out


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class MFFFTGpuResult:
    """Result bundle for GPU/CPU Matrix-Free 3D-FFT 8-band Kane eigensolvers."""

    energies: np.ndarray
    eigenvectors: np.ndarray
    residuals: np.ndarray
    max_residual: float
    max_kramers_eV: float
    max_outer_shell_weight: float
    solve_s: float
    avg_gmres_iters: float
    matvec_count: int
    peak_vram_mb: float
    backend: str
    k_frac: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    window_certified: bool = False
    state_count: int = 0
    dtype: str = "c128"
    solver_info: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Matrix-free 3D-FFT + O(N_pw) Bulk-Block Preconditioner Operator
# ---------------------------------------------------------------------------


class GpuMFFFTKane8Operator:
    """Matrix-free 3D-FFT 8-band Kane Hamiltonian operator with O(N_pw) bulk preconditioner.

    Applies the exact heterogeneous Burt-Foreman / symmetric 8-band Kane Hamiltonian
    (including 3D Eshelby Pikus-Bir strain and zincblende Dresselhaus BIA) with zero
    dense ``N_pw x N_pw`` assembly.

    Parameters
    ----------
    model : PlaneWaveKane8
        Configured plane-wave 8-band Kane model.
    k_frac : sequence of 3 floats, default (0, 0, 0)
        Fractional reciprocal wavevector in units of ``2*pi / a_nm``.
    backend : {'auto', 'cupy', 'cpu'}, default 'auto'
        Execution backend. ``'auto'`` selects ``'cupy'`` if a CUDA GPU is available,
        otherwise falls back cleanly to ``'cpu'``.
    dtype : {'c128', 'c64'}, default 'c128'
        Working precision for FFT matvecs and bulk preconditioner blocks.
        In ``'c64'`` mode, ``matmat_c128`` remains available for exact ``complex128``
        Rayleigh-Ritz polish and residual verification.
    fft_workers : int, default 1
        Worker threads passed to ``scipy.fft`` on CPU (ignored on CuPy GPU).
    batch_chunk : int, default 8
        Maximum column chunk size in ``matmat`` to cap peak FFT workspace memory.
    max_precond_cache : int, default 32
        Maximum number of shifted ``(n_pw, 8, 8)`` preconditioner inverses to cache.
    """

    def __init__(
        self,
        model: PlaneWaveKane8,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        backend: str = "auto",
        dtype: str = "c128",
        fft_workers: int = 1,
        batch_chunk: Optional[int] = None,
        max_precond_cache: int = 32,
    ) -> None:
        resolved_backend, cp = _resolve_backend(backend)
        dtype_name, cdtype, rdtype = _normalize_dtype(dtype)
        resolved_chunk = (16 if resolved_backend == "cupy" else 1) if batch_chunk is None else int(batch_chunk)
        if resolved_chunk < 1:
            raise ValueError(f"batch_chunk must be >= 1, got {batch_chunk}.")

        kf_arr = np.asarray(k_frac, dtype=np.float64)
        if kf_arr.shape != (3,) or not np.all(np.isfinite(kf_arr)):
            raise ValueError(f"k_frac must be a finite 3-vector, got {k_frac}.")
        kf_tuple = (float(kf_arr[0]), float(kf_arr[1]), float(kf_arr[2]))

        # Extract exact c128 matrix-free tables from PlaneWaveKane8 (zero dense assembly!)
        q_c, H_mean_c, B_stack_c = model._prepare_mffft_k(kf_tuple)
        dx_real_c = model._dx_real
        assert dx_real_c is not None
        dH_pb_c = model._dH_pb_real
        has_strain = bool(model.include_strain and (dH_pb_c is not None))

        nx, ny, nz = model.n_fft_shape
        n_grid = int(nx * ny * nz)
        ix = np.mod(model.n_vecs[:, 0], nx).astype(np.int64, copy=False)
        iy = np.mod(model.n_vecs[:, 1], ny).astype(np.int64, copy=False)
        iz = np.mod(model.n_vecs[:, 2], nz).astype(np.int64, copy=False)
        flat_idx_host = (ix * ny + iy) * nz + iz

        fft_axes = tuple(ax for ax, sz in zip((-3, -2, -1), (nx, ny, nz)) if sz > 1)

        self.model = model
        self.k_frac: Tuple[float, float, float] = kf_tuple
        self.backend: str = resolved_backend
        self.dtype: str = dtype_name
        self.complex_dtype: np.dtype = cdtype
        self.real_dtype: np.dtype = rdtype
        self._cp = cp
        self._xp = cp if resolved_backend == "cupy" else np

        self.n_pw: int = int(model.n_pw)
        self.dim: int = int(model.dim)
        self.n_fft_shape: Tuple[int, int, int] = (int(nx), int(ny), int(nz))
        self._n_grid: int = n_grid
        self._fft_axes: Tuple[int, ...] = fft_axes
        self.has_strain: bool = has_strain
        self._n_in_ch: int = 40 if has_strain else 32
        self.fft_workers: int = int(fft_workers)
        self.batch_chunk: int = resolved_chunk
        self._max_precond_cache: int = max(2, int(max_precond_cache))

        # Keep exact host c128 H_mean for exact singular-safe preconditioner inversions
        self._H_mean_c128_host: np.ndarray = np.ascontiguousarray(H_mean_c, dtype=np.complex128)
        self._q_c128_host: np.ndarray = np.ascontiguousarray(q_c, dtype=np.float64)
        self._B_stack_c128_host: np.ndarray = np.ascontiguousarray(B_stack_c, dtype=np.complex128)
        self._dx_real_c128_host: np.ndarray = np.ascontiguousarray(dx_real_c, dtype=np.float64)
        self._dH_pb_flat_c128_host: Optional[np.ndarray] = (
            np.ascontiguousarray(dH_pb_c.reshape(n_grid, 8, 8), dtype=np.complex128)
            if has_strain and dH_pb_c is not None
            else None
        )
        self._flat_idx_host: np.ndarray = np.ascontiguousarray(flat_idx_host, dtype=np.int64)

        # Device / working-precision arrays
        xp = self._xp
        self.H_mean = xp.asarray(self._H_mean_c128_host, dtype=cdtype)
        self._B_stack = xp.asarray(self._B_stack_c128_host, dtype=cdtype)
        self._qx = xp.asarray(self._q_c128_host[:, 0:1], dtype=rdtype)
        self._qy = xp.asarray(self._q_c128_host[:, 1:2], dtype=rdtype)
        self._qz = xp.asarray(self._q_c128_host[:, 2:3], dtype=rdtype)
        self._dx_real = xp.asarray(self._dx_real_c128_host, dtype=rdtype)
        self._dH_pb_flat = (
            xp.asarray(self._dH_pb_flat_c128_host, dtype=cdtype)
            if self._dH_pb_flat_c128_host is not None
            else None
        )
        self._flat_idx = xp.asarray(self._flat_idx_host, dtype=np.int64)

        # Reusable single-vector 3D-FFT buffer
        self._buf_1d = xp.zeros((self._n_in_ch, nx, ny, nz), dtype=cdtype)
        self._buf_1d_flat = self._buf_1d.reshape(self._n_in_ch, n_grid)

        # Bounded LRU cache of (n_pw, 8, 8) inverse bulk blocks keyed by (z.real, z.imag)
        self._precond_cache: "OrderedDict[Tuple[float, float], Any]" = OrderedDict()

        # Lazy c128 polish twin when working in mixed-precision c64 mode
        self._c128_polish_op: Optional["GpuMFFFTKane8Operator"] = None

        # Telemetry
        self.matvec_count: int = 0
        self._peak_vram_bytes: int = 0
        self._update_peak_vram()

    # ------------------------------------------------------------------
    # Telemetry & memory helpers
    # ------------------------------------------------------------------

    def _update_peak_vram(self) -> None:
        if self.backend != "cupy" or self._cp is None:
            return
        try:
            pool = self._cp.get_default_memory_pool()
            cur = max(int(pool.used_bytes()), int(pool.total_bytes()))
            if cur > self._peak_vram_bytes:
                self._peak_vram_bytes = cur
        except Exception:
            pass

    def peak_vram_mb(self) -> float:
        """Return peak GPU VRAM tracked by CuPy's memory pool in MiB (0.0 on CPU)."""
        self._update_peak_vram()
        return float(self._peak_vram_bytes) / (1024.0 * 1024.0)

    def precond_block_kb(self) -> float:
        """Memory footprint in KiB of one ``(n_pw, 8, 8)`` bulk-block preconditioner."""
        return float(self.n_pw * 64 * self.complex_dtype.itemsize) / 1024.0

    def reset_counters(self) -> None:
        """Reset matvec telemetry counter."""
        self.matvec_count = 0

    # ------------------------------------------------------------------
    # FFT dispatch helpers
    # ------------------------------------------------------------------

    def _ifft(self, buf: Any) -> Any:
        if not self._fft_axes:
            return buf.copy()
        if self.backend == "cupy":
            return self._cp.fft.ifftn(buf, axes=self._fft_axes)
        return sp_fft.ifftn(buf, axes=self._fft_axes, workers=self.fft_workers)

    def _fft(self, buf: Any) -> Any:
        if not self._fft_axes:
            return buf
        if self.backend == "cupy":
            return self._cp.fft.fftn(buf, axes=self._fft_axes)
        return sp_fft.fftn(buf, axes=self._fft_axes, workers=self.fft_workers)

    def _is_device_array(self, arr: Any) -> bool:
        return self.backend == "cupy" and self._cp is not None and isinstance(arr, self._cp.ndarray)

    # ------------------------------------------------------------------
    # Core matrix-free Hamiltonian actions: matvec, matmat, matmat_c128
    # ------------------------------------------------------------------

    def _matvec_device(self, x_dev: Any) -> Any:
        n_pw = self.n_pw
        nx, ny, nz = self.n_fft_shape
        n_grid = self._n_grid

        psi = x_dev.reshape(n_pw, 8, 1)
        out = (self.H_mean @ psi)[:, :, 0]  # (n_pw, 8)
        chi = (self._B_stack @ psi)[:, :, 0]  # (n_pw, 32)

        self._buf_1d.fill(0)
        self._buf_1d_flat[:32, self._flat_idx] = chi.T
        if self.has_strain:
            self._buf_1d_flat[32:, self._flat_idx] = psi[:, :, 0].T

        work = self._ifft(self._buf_1d)
        work[:32] *= self._dx_real[None, :, :, :]

        if self.has_strain:
            assert self._dH_pb_flat is not None
            pr = work[32:].reshape(8, n_grid)
            strain_r = (self._dH_pb_flat @ pr.T[:, :, None])[:, :, 0].T
            work[:8] += strain_r.reshape(8, nx, ny, nz)

        kb = self._fft(work[:32])
        g = kb.reshape(32, n_grid)[:, self._flat_idx].T.reshape(n_pw, 4, 8)
        out += g[:, 0, :] + self._qx * g[:, 1, :] + self._qy * g[:, 2, :] + self._qz * g[:, 3, :]

        self.matvec_count += 1
        return out.reshape(self.dim)

    def _matmat_device(self, V_dev: Any) -> Any:
        if V_dev.ndim == 1:
            return self._matvec_device(V_dev)

        xp = self._xp
        n_pw = self.n_pw
        nx, ny, nz = self.n_fft_shape
        n_grid = self._n_grid
        cols = int(V_dev.shape[1])
        if cols == 0:
            return xp.empty((self.dim, 0), dtype=self.complex_dtype)
        if cols == 1:
            return self._matvec_device(V_dev[:, 0])[:, None]

        psi = V_dev.reshape(n_pw, 8, cols)
        out = self.H_mean @ psi  # (n_pw, 8, cols)
        chi = self._B_stack @ psi  # (n_pw, 32, cols)

        chunk = self.batch_chunk
        if chunk == 1:
            # Reuse pre-allocated single-vector FFT buffer for optimal CPU cache locality
            buf_1d = self._buf_1d
            buf_1d_flat = self._buf_1d_flat
            for c in range(cols):
                buf_1d.fill(0)
                buf_1d_flat[:32, self._flat_idx] = chi[:, :, c].T
                if self.has_strain:
                    buf_1d_flat[32:, self._flat_idx] = psi[:, :, c].T

                work = self._ifft(buf_1d)
                work[:32] *= self._dx_real[None, :, :, :]

                if self.has_strain:
                    assert self._dH_pb_flat is not None
                    pr = work[32:].reshape(8, n_grid)
                    strain_r = (self._dH_pb_flat @ pr.T[:, :, None])[:, :, 0].T
                    work[:8] += strain_r.reshape(8, nx, ny, nz)

                kb = self._fft(work[:32])
                g = kb.reshape(32, n_grid)[:, self._flat_idx].T.reshape(n_pw, 4, 8)
                out[:, :, c] += (
                    g[:, 0, :]
                    + self._qx * g[:, 1, :]
                    + self._qy * g[:, 2, :]
                    + self._qz * g[:, 3, :]
                )
        else:
            for s in range(0, cols, chunk):
                e = min(cols, s + chunk)
                m = e - s
                buf = xp.zeros((m, self._n_in_ch, nx, ny, nz), dtype=self.complex_dtype)
                buf_flat = buf.reshape(m, self._n_in_ch, n_grid)
                buf_flat[:, :32, self._flat_idx] = chi[:, :, s:e].transpose(2, 1, 0)
                if self.has_strain:
                    buf_flat[:, 32:, self._flat_idx] = psi[:, :, s:e].transpose(2, 1, 0)

                work = self._ifft(buf)
                work[:, :32] *= self._dx_real[None, None, :, :, :]

                if self.has_strain:
                    assert self._dH_pb_flat is not None
                    pr = work[:, 32:].reshape(m, 8, n_grid)
                    strain_r = (self._dH_pb_flat @ pr.transpose(2, 1, 0)).transpose(2, 1, 0)
                    work[:, :8] += strain_r.reshape(m, 8, nx, ny, nz)

                kb = self._fft(work[:, :32])
                g = kb.reshape(m, 32, n_grid)[:, :, self._flat_idx].transpose(2, 1, 0).reshape(
                    n_pw, 4, 8, m
                )
                out[:, :, s:e] += (
                    g[:, 0]
                    + self._qx[:, :, None] * g[:, 1]
                    + self._qy[:, :, None] * g[:, 2]
                    + self._qz[:, :, None] * g[:, 3]
                )

        self.matvec_count += cols
        self._update_peak_vram()
        return out.reshape(self.dim, cols)

    def matvec(self, x: Any) -> Any:
        """Apply exact matrix-free 3D-FFT Hamiltonian ``H(k_frac) @ x`` to one vector.

        Preserves array placement: returns a CuPy array when given a CuPy array on
        ``backend='cupy'``, and a NumPy array when given a NumPy array.
        """
        in_on_device = self._is_device_array(x)
        x_dev = self._xp.asarray(x, dtype=self.complex_dtype)
        if x_dev.ndim != 1 or x_dev.shape[0] != self.dim:
            raise ValueError(f"Expected 1D vector of length {self.dim}, got shape {x_dev.shape}.")
        y_dev = self._matvec_device(x_dev)
        if self.backend == "cupy" and not in_on_device:
            return self._cp.asnumpy(y_dev)
        return y_dev

    def matmat(self, V: Any) -> Any:
        """Apply exact matrix-free 3D-FFT Hamiltonian ``H(k_frac) @ V`` to a vector or block."""
        in_on_device = self._is_device_array(V)
        V_dev = self._xp.asarray(V, dtype=self.complex_dtype)
        if V_dev.ndim == 1:
            if V_dev.shape[0] != self.dim:
                raise ValueError(f"Expected length {self.dim}, got shape {V_dev.shape}.")
            y_dev = self._matvec_device(V_dev)
        elif V_dev.ndim == 2:
            if V_dev.shape[0] != self.dim:
                raise ValueError(f"Expected shape ({self.dim}, m), got {V_dev.shape}.")
            y_dev = self._matmat_device(V_dev)
        else:
            raise ValueError(f"Expected 1D or 2D array, got ndim={V_dev.ndim}.")
        if self.backend == "cupy" and not in_on_device:
            return self._cp.asnumpy(y_dev)
        return y_dev

    def matmat_c128(self, V: np.ndarray) -> np.ndarray:
        """Apply exact ``complex128`` Hamiltonian ``H(k_frac) @ V`` for Rayleigh-Ritz polish."""
        V_host = np.asarray(V, dtype=np.complex128)
        if self.dtype == "c128":
            return _to_numpy(self.matmat(V_host), self._cp).astype(np.complex128, copy=False)
        if self._c128_polish_op is None:
            self._c128_polish_op = GpuMFFFTKane8Operator(
                self.model,
                self.k_frac,
                backend=self.backend,
                dtype="c128",
                fft_workers=self.fft_workers,
                batch_chunk=self.batch_chunk,
                max_precond_cache=4,
            )
        mv_before = self._c128_polish_op.matvec_count
        out = _to_numpy(self._c128_polish_op.matmat(V_host), self._cp).astype(
            np.complex128, copy=False
        )
        self.matvec_count += self._c128_polish_op.matvec_count - mv_before
        if self.backend == "cupy":
            self._peak_vram_bytes = max(
                self._peak_vram_bytes, self._c128_polish_op._peak_vram_bytes
            )
        return out

    # ------------------------------------------------------------------
    # O(N_pw) exact 8x8 bulk-block preconditioner (H_bulk(q) - z I)^{-1}
    # ------------------------------------------------------------------

    def get_precond_blocks(self, z: complex) -> Any:
        """Return cached ``(n_pw, 8, 8)`` blocks ``(H_bulk(q) - z I)^{-1}`` on backend device.

        Exploits Hermitian conjugate symmetry ``(H_bulk - z* I)^{-1} = [(H_bulk - z I)^{-1}]^H``
        whenever ``conj(z)`` is already cached, avoiding redundant inversions.
        """
        zc = complex(z)
        key = (float(zc.real), float(zc.imag))
        cached = self._precond_cache.get(key)
        if cached is not None:
            self._precond_cache.move_to_end(key)
            return cached

        conj_key = (float(zc.real), float(-zc.imag))
        conj_cached = self._precond_cache.get(conj_key)
        if conj_cached is not None:
            inv_dev = self._xp.ascontiguousarray(conj_cached.conj().swapaxes(-1, -2))
        else:
            eye8 = np.eye(8, dtype=np.complex128)[None, :, :]
            shifted = self._H_mean_c128_host - zc * eye8
            inv_host = _safe_batched_inv_c128(shifted)
            inv_dev = self._xp.asarray(inv_host, dtype=self.complex_dtype)

        if len(self._precond_cache) >= self._max_precond_cache:
            self._precond_cache.popitem(last=False)
        self._precond_cache[key] = inv_dev
        self._update_peak_vram()
        return inv_dev

    def _apply_precond_device(self, V_dev: Any, z: complex) -> Any:
        inv_blocks = self.get_precond_blocks(z)
        n_pw = self.n_pw
        if V_dev.ndim == 1:
            return (inv_blocks @ V_dev.reshape(n_pw, 8, 1)).reshape(self.dim)
        cols = int(V_dev.shape[1])
        if cols == 0:
            return self._xp.empty((self.dim, 0), dtype=self.complex_dtype)
        return (inv_blocks @ V_dev.reshape(n_pw, 8, cols)).reshape(self.dim, cols)

    def apply_precond(self, V: Any, z: complex) -> Any:
        """Apply exact O(N_pw) bulk-block preconditioner ``(H_bulk(q) - z I)^{-1} @ V``."""
        in_on_device = self._is_device_array(V)
        V_dev = self._xp.asarray(V, dtype=self.complex_dtype)
        if V_dev.ndim == 1:
            if V_dev.shape[0] != self.dim:
                raise ValueError(f"Expected vector length {self.dim}, got {V_dev.shape}.")
        elif V_dev.ndim == 2:
            if V_dev.shape[0] != self.dim:
                raise ValueError(f"Expected matrix shape ({self.dim}, m), got {V_dev.shape}.")
        else:
            raise ValueError(f"Expected 1D or 2D array, got ndim={V_dev.ndim}.")

        out_dev = self._apply_precond_device(V_dev, z)
        if self.backend == "cupy" and not in_on_device:
            return self._cp.asnumpy(out_dev)
        return out_dev


# ---------------------------------------------------------------------------
# Right-preconditioned restarted GMRES (native GPU/xp + SciPy CPU + batched FEAST)
# ---------------------------------------------------------------------------


def _complex_givens(a: complex, b: complex) -> Tuple[float, complex]:
    """Compute unitary Givens rotation ``[[c, s], [-conj(s), c]]`` zeroing ``b``."""
    abs_a = abs(a)
    abs_b = abs(b)
    if abs_b == 0.0:
        return 1.0, 0.0j
    if abs_a == 0.0:
        return 0.0, complex(np.conj(b) / abs_b)
    rho = math.hypot(abs_a, abs_b)
    c = abs_a / rho
    s = (a / abs_a) * (np.conj(b) / rho)
    return float(c), complex(s)


def _solve_upper_triangular_safe(R: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve small upper-triangular Hessenberg system safely even on lucky breakdown."""
    k = R.shape[0]
    if k == 0:
        return np.empty((0,), dtype=np.complex128)
    diag = np.abs(np.diag(R))
    if np.min(diag) > 1e-14 * max(1.0, float(np.max(diag))):
        return sp_linalg.solve_triangular(R, rhs, lower=False, check_finite=False)
    sol, _, _, _ = sp_linalg.lstsq(R, rhs, check_finite=False)
    return sol


def _gmres_right_precond_xp(
    apply_A: Callable[[Any], Any],
    apply_M: Callable[[Any], Any],
    b: Any,
    *,
    xp: Any,
    cp: Any = None,
    x0: Optional[Any] = None,
    rtol: float = 1e-9,
    restart: int = 30,
    max_iters: int = 120,
) -> Tuple[Any, int, float]:
    """Native right-preconditioned restarted GMRES with 2-pass CGS (CGS2) on ``xp``.

    Runs 100% on GPU when ``xp is cupy`` (zero host-device transfers of length-N vectors
    inside the Krylov loop), keeping only the tiny ``(restart+1, restart)`` Hessenberg
    and Givens scalars in ``complex128`` on host.
    """
    cdtype = b.dtype
    rdtype = np.dtype(np.float32) if cdtype == np.dtype(np.complex64) else np.dtype(np.float64)
    n = int(b.shape[0])
    b_norm = float(xp.linalg.norm(b))
    if b_norm == 0.0:
        return xp.zeros_like(b), 0, 0.0
    tol_abs = float(rtol) * b_norm

    if x0 is None:
        x = xp.zeros_like(b)
        r = b.copy()
    else:
        x = x0.astype(cdtype, copy=True)
        r = b - apply_A(x)

    beta = float(xp.linalg.norm(r))
    if beta <= tol_abs:
        return x, 0, beta / b_norm

    m = max(1, min(int(restart), n, int(max_iters)))
    V = xp.empty((m + 1, n), dtype=cdtype)
    H = np.zeros((m + 1, m), dtype=np.complex128)
    cs = np.zeros(m, dtype=np.float64)
    sn = np.zeros(m, dtype=np.complex128)
    g = np.zeros(m + 1, dtype=np.complex128)

    total_iters = 0
    eps_breakdown = 1e-14 if cdtype == np.dtype(np.complex128) else 1e-6

    while total_iters < int(max_iters):
        steps = min(m, int(max_iters) - total_iters)
        V[0] = r / rdtype.type(beta)
        H[:, :] = 0.0
        g[:] = 0.0
        g[0] = beta
        k_done = 0

        for j in range(steps):
            z = apply_M(V[j])
            w = apply_A(z)
            total_iters += 1
            k_done = j + 1

            # 2-pass Classical Gram-Schmidt (CGS2): 4 batched BLAS2 ops, machine-precision orthogonality
            Vj = V[: j + 1]
            h1 = Vj.conj() @ w
            w = w - (h1 @ Vj)
            h2 = Vj.conj() @ w
            w = w - (h2 @ Vj)
            h_vec = _to_numpy(h1 + h2, cp).astype(np.complex128, copy=False)

            h_norm = float(xp.linalg.norm(w))
            H[: j + 1, j] = h_vec
            H[j + 1, j] = h_norm

            if h_norm > eps_breakdown * b_norm and (j + 1) <= m:
                V[j + 1] = w / rdtype.type(h_norm)

            # Apply previous Givens rotations to column j
            for i in range(j):
                tmp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -np.conj(sn[i]) * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = tmp

            c_j, s_j = _complex_givens(H[j, j], H[j + 1, j])
            cs[j] = c_j
            sn[j] = s_j
            H[j, j] = c_j * H[j, j] + s_j * H[j + 1, j]
            H[j + 1, j] = 0.0

            tmp_g = c_j * g[j] + s_j * g[j + 1]
            g[j + 1] = -np.conj(s_j) * g[j] + c_j * g[j + 1]
            g[j] = tmp_g

            if abs(g[j + 1]) <= tol_abs or h_norm <= eps_breakdown * b_norm:
                break

        if k_done == 0:
            break

        y = _solve_upper_triangular_safe(H[:k_done, :k_done], g[:k_done])
        y_dev = xp.asarray(y, dtype=cdtype)
        v_comb = y_dev @ V[:k_done]
        x = x + apply_M(v_comb)

        est_res = float(abs(g[k_done]))
        if est_res <= tol_abs and cdtype == np.dtype(np.complex128):
            beta = est_res
            break

        r = b - apply_A(x)
        beta = float(xp.linalg.norm(r))
        if beta <= tol_abs:
            break

    return x, total_iters, beta / b_norm


def _gmres_right_precond_scipy(
    op: GpuMFFFTKane8Operator,
    shift: complex,
    b_host: np.ndarray,
    *,
    x0_host: Optional[np.ndarray] = None,
    rtol: float = 1e-9,
    restart: int = 30,
    max_iters: int = 120,
) -> Tuple[np.ndarray, int]:
    """SciPy right-preconditioned restarted GMRES for ``(H - shift I) x = b`` on CPU."""
    cdtype = op.complex_dtype
    dim = op.dim
    b = np.asarray(b_host, dtype=cdtype)
    b_norm = float(np.linalg.norm(b))
    if b_norm == 0.0:
        return np.zeros(dim, dtype=cdtype), 0

    z_shift = cdtype.type(shift)

    def apply_A(v: np.ndarray) -> np.ndarray:
        return op._matvec_device(v) - z_shift * v

    def apply_M(v: np.ndarray) -> np.ndarray:
        return op._apply_precond_device(v, shift)

    if x0_host is not None:
        x0 = np.asarray(x0_host, dtype=cdtype)
        rhs = b - apply_A(x0)
        r0_norm = float(np.linalg.norm(rhs))
        if r0_norm <= float(rtol) * b_norm:
            return x0, 0
        eff_rtol = float(rtol) * (b_norm / r0_norm)
    else:
        x0 = None
        rhs = b
        eff_rtol = float(rtol)

    # Right preconditioning: solve (A M) y = rhs, then x = x0 + M y
    A_right = LinearOperator(
        (dim, dim),
        matvec=lambda y: apply_A(apply_M(y)),
        dtype=cdtype,
    )
    rst = max(1, min(int(restart), dim, int(max_iters)))
    outer_maxiter = max(1, math.ceil(int(max_iters) / rst))
    ic = [0]

    def _cb(_: Any) -> None:
        ic[0] += 1

    y_sol, _ = gmres(
        A_right,
        rhs,
        rtol=eff_rtol,
        atol=0.0,
        restart=rst,
        maxiter=outer_maxiter,
        callback=_cb,
        callback_type="pr_norm",
    )
    delta_x = apply_M(y_sol.astype(cdtype, copy=False))
    x_sol = delta_x if x0 is None else (x0 + delta_x)
    return x_sol, ic[0]


def _batched_gmres_right_precond_multi_shift(
    op: GpuMFFFTKane8Operator,
    B_dev: Any,
    shifts_host: np.ndarray,
    *,
    X0_dev: Optional[Any] = None,
    rtol: float = 1e-6,
    restart: int = 25,
    max_iters: int = 100,
) -> Tuple[Any, int, int]:
    """Simultaneous multi-RHS right-preconditioned restarted GMRES across shifts.

    Each column ``c`` solves ``(H - shifts[c] I) x_c = B[:, c]`` in its own independent
    Arnoldi Krylov space (zero block-GMRES deflation issues) while sharing ONE batched
    ``op.matmat`` and grouped ``op.apply_precond`` per Arnoldi step across all active
    columns! Works identically on CuPy GPU and NumPy CPU.
    """
    xp = op._xp
    cp = op._cp
    cdtype = op.complex_dtype
    dim, n_rhs = int(B_dev.shape[0]), int(B_dev.shape[1])
    if n_rhs == 0:
        return xp.empty((dim, 0), dtype=cdtype), 0, 0

    shifts_c128 = np.asarray(shifts_host, dtype=np.complex128)
    shifts_dev = xp.asarray(shifts_c128, dtype=cdtype)

    # Group columns by unique shift (at most 2 groups for conjugate pole pair (z, z*))
    unique_shifts: List[complex] = []
    shift_key_to_idx: Dict[Tuple[float, float], int] = {}
    col_group = np.empty(n_rhs, dtype=np.int64)
    for c in range(n_rhs):
        key = (float(shifts_c128[c].real), float(shifts_c128[c].imag))
        gid = shift_key_to_idx.get(key)
        if gid is None:
            gid = len(unique_shifts)
            shift_key_to_idx[key] = gid
            unique_shifts.append(complex(shifts_c128[c]))
        col_group[c] = gid

    def apply_M_cols(V_sub: Any, active_cols: np.ndarray) -> Any:
        if len(unique_shifts) == 1:
            return op._apply_precond_device(V_sub, unique_shifts[0])
        out = xp.empty_like(V_sub)
        grp_active = col_group[active_cols]
        for gid, z_val in enumerate(unique_shifts):
            local_mask = np.flatnonzero(grp_active == gid)
            if len(local_mask) == 0:
                continue
            local_dev = xp.asarray(local_mask, dtype=np.int64)
            out[:, local_dev] = op._apply_precond_device(V_sub[:, local_dev], z_val)
        return out

    b_norms = _to_numpy(xp.linalg.norm(B_dev, axis=0), cp).astype(np.float64, copy=False)
    tol_abs = float(rtol) * b_norms

    if X0_dev is None:
        X = xp.zeros((dim, n_rhs), dtype=cdtype)
        R = B_dev.copy()
    else:
        X = X0_dev.astype(cdtype, copy=True)
        AX0 = op._matmat_device(X) - X * shifts_dev[None, :]
        R = B_dev - AX0

    betas = _to_numpy(xp.linalg.norm(R, axis=0), cp).astype(np.float64, copy=False)
    active_mask = (b_norms > 0.0) & (betas > tol_abs)
    iters_per_col = np.zeros(n_rhs, dtype=np.int64)

    if not np.any(active_mask):
        return X, 0, n_rhs

    m = max(1, min(int(restart), dim, int(max_iters)))
    V_basis = xp.empty((n_rhs, m + 1, dim), dtype=cdtype)
    H_all = np.zeros((n_rhs, m + 1, m), dtype=np.complex128)
    cs_all = np.zeros((n_rhs, m), dtype=np.float64)
    sn_all = np.zeros((n_rhs, m), dtype=np.complex128)
    g_all = np.zeros((n_rhs, m + 1), dtype=np.complex128)

    eps_breakdown = 1e-14 if cdtype == np.dtype(np.complex128) else 1e-6

    while np.any(active_mask):
        cycle_cols = np.flatnonzero(active_mask & (iters_per_col < int(max_iters)))
        if len(cycle_cols) == 0:
            break

        # Initialize Arnoldi basis v_0 = r / beta for all columns entering this restart cycle
        cycle_dev = xp.asarray(cycle_cols, dtype=np.int64)
        betas_dev = xp.asarray(betas[cycle_cols], dtype=op.real_dtype)
        V_basis[cycle_dev, 0, :] = R[:, cycle_dev].T / betas_dev[:, None]
        H_all[cycle_cols, :, :] = 0.0
        g_all[cycle_cols, :] = 0.0
        g_all[cycle_cols, 0] = betas[cycle_cols]
        k_done = np.zeros(n_rhs, dtype=np.int64)

        still_in_cycle = np.zeros(n_rhs, dtype=bool)
        still_in_cycle[cycle_cols] = True

        for j in range(m):
            act = np.flatnonzero(still_in_cycle & (iters_per_col < int(max_iters)))
            if len(act) == 0:
                break

            act_dev = xp.asarray(act, dtype=np.int64)
            V_cur = V_basis[act_dev, j, :].T  # (dim, n_act)
            Z_cur = apply_M_cols(V_cur, act)
            W_cur = op._matmat_device(Z_cur) - Z_cur * shifts_dev[act_dev][None, :]

            iters_per_col[act] += 1
            k_done[act] = j + 1

            # Vectorized 2-pass CGS per column using batched matmul
            V_sub = V_basis[act_dev, : j + 1, :]  # (n_act, j+1, dim)
            W_t = W_cur.T  # (n_act, dim)

            h1 = xp.matmul(V_sub.conj(), W_t[:, :, None])[:, :, 0]  # (n_act, j+1)
            W_t = W_t - xp.matmul(h1[:, None, :], V_sub)[:, 0, :]
            h2 = xp.matmul(V_sub.conj(), W_t[:, :, None])[:, :, 0]
            W_t = W_t - xp.matmul(h2[:, None, :], V_sub)[:, 0, :]

            h_host = _to_numpy(h1 + h2, cp).astype(np.complex128, copy=False)
            h_norms = _to_numpy(xp.linalg.norm(W_t, axis=1), cp).astype(np.float64, copy=False)

            # Update tiny Hessenberg + Givens scalars per active column on host
            next_valid_local: List[int] = []
            next_valid_cols: List[int] = []
            for loc_i, c in enumerate(act):
                hn = float(h_norms[loc_i])
                H_all[c, : j + 1, j] = h_host[loc_i]
                H_all[c, j + 1, j] = hn

                for i in range(j):
                    tmp = cs_all[c, i] * H_all[c, i, j] + sn_all[c, i] * H_all[c, i + 1, j]
                    H_all[c, i + 1, j] = (
                        -np.conj(sn_all[c, i]) * H_all[c, i, j]
                        + cs_all[c, i] * H_all[c, i + 1, j]
                    )
                    H_all[c, i, j] = tmp

                c_j, s_j = _complex_givens(H_all[c, j, j], H_all[c, j + 1, j])
                cs_all[c, j] = c_j
                sn_all[c, j] = s_j
                H_all[c, j, j] = c_j * H_all[c, j, j] + s_j * H_all[c, j + 1, j]
                H_all[c, j + 1, j] = 0.0

                tmp_g = c_j * g_all[c, j] + s_j * g_all[c, j + 1]
                g_all[c, j + 1] = -np.conj(s_j) * g_all[c, j] + c_j * g_all[c, j + 1]
                g_all[c, j] = tmp_g

                if abs(g_all[c, j + 1]) <= tol_abs[c] or hn <= eps_breakdown * b_norms[c]:
                    still_in_cycle[c] = False
                elif j + 1 < m:
                    next_valid_local.append(loc_i)
                    next_valid_cols.append(int(c))

            if next_valid_cols:
                loc_arr = np.asarray(next_valid_local, dtype=np.int64)
                loc_dev = xp.asarray(loc_arr, dtype=np.int64)
                col_dev = xp.asarray(next_valid_cols, dtype=np.int64)
                hn_dev = xp.asarray(h_norms[loc_arr], dtype=op.real_dtype)
                V_basis[col_dev, j + 1, :] = W_t[loc_dev] / hn_dev[:, None]

        # Reconstruct updates X[:, c] += M_c (V_c y_c) for all columns that took steps
        updated = cycle_cols[k_done[cycle_cols] > 0]
        if len(updated) == 0:
            break

        V_comb = xp.empty((dim, len(updated)), dtype=cdtype)
        for loc_i, c in enumerate(updated):
            ci = int(c)
            kd = int(k_done[ci])
            y_c = _solve_upper_triangular_safe(H_all[ci, :kd, :kd], g_all[ci, :kd])
            y_dev = xp.asarray(y_c, dtype=cdtype)
            V_comb[:, loc_i] = y_dev @ V_basis[ci, :kd, :]

        dX = apply_M_cols(V_comb, updated)
        updated_dev = xp.asarray(updated, dtype=np.int64)
        X[:, updated_dev] += dX

        # In c128 with CGS2, Givens residual matches true residual ||b - A x||_2 to machine
        # precision, so skip redundant A X matmat for columns that already converged in-cycle.
        givens_res = np.array(
            [float(abs(g_all[c, int(k_done[c])])) for c in updated], dtype=np.float64
        )
        if cdtype == np.dtype(np.complex128):
            done_in_cycle = (givens_res <= tol_abs[updated]) | (
                iters_per_col[updated] >= int(max_iters)
            )
            betas[updated[done_in_cycle]] = givens_res[done_in_cycle]
            active_mask[updated[done_in_cycle]] = False
            need_recheck = updated[~done_in_cycle]
        else:
            can_continue = iters_per_col[updated] < int(max_iters)
            active_mask[updated[~can_continue]] = False
            need_recheck = updated[can_continue]

        if len(need_recheck) > 0:
            recheck_dev = xp.asarray(need_recheck, dtype=np.int64)
            AX_upd = (
                op._matmat_device(X[:, recheck_dev])
                - X[:, recheck_dev] * shifts_dev[recheck_dev][None, :]
            )
            R[:, recheck_dev] = B_dev[:, recheck_dev] - AX_upd
            betas[need_recheck] = _to_numpy(xp.linalg.norm(R[:, recheck_dev], axis=0), cp).astype(
                np.float64, copy=False
            )
            active_mask[need_recheck] = (betas[need_recheck] > tol_abs[need_recheck]) & (
                iters_per_col[need_recheck] < int(max_iters)
            )

    op._update_peak_vram()
    return X, int(np.sum(iters_per_col)), n_rhs


# ---------------------------------------------------------------------------
# Complex128 Rayleigh-Ritz polish & result finalization
# ---------------------------------------------------------------------------


def _rayleigh_ritz_polish_c128(
    op: GpuMFFFTKane8Operator,
    vecs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Perform exact complex128 Rayleigh-Ritz polish and return ``(vals, V, HV, residuals)``."""
    arr = np.asarray(vecs, dtype=np.complex128)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[1] == 0:
        empty_f = np.empty((0,), dtype=np.float64)
        empty_c = np.empty((op.dim, 0), dtype=np.complex128)
        return empty_f, empty_c, empty_c, empty_f

    Q, _ = sp_linalg.qr(arr, mode="economic", check_finite=False)
    HQ = op.matmat_c128(Q)
    T = Q.conj().T @ HQ
    T = 0.5 * (T + T.conj().T)
    vals, U = sp_linalg.eigh(T, check_finite=False)
    V = Q @ U
    HV = HQ @ U
    res = np.linalg.norm(HV - V * vals[None, :], axis=0).astype(np.float64, copy=False)
    return np.asarray(vals, dtype=np.float64), np.asarray(V, dtype=np.complex128), HV, res


def _finalize_mffft_result(
    op: GpuMFFFTKane8Operator,
    energies: np.ndarray,
    eigenvectors: np.ndarray,
    residuals: np.ndarray,
    *,
    solve_s: float,
    avg_gmres_iters: float,
    matvec_count: int,
    window_certified: bool,
    solver_info: Dict[str, Any],
) -> MFFFTGpuResult:
    """Sort eigenstates, compute Kramers & Loop-2 high-k diagnostics, and package result."""
    if len(energies) > 0:
        idx = np.argsort(energies)
        e_out = np.asarray(energies[idx], dtype=np.float64)
        v_out = np.asarray(eigenvectors[:, idx], dtype=np.complex128)
        r_out = np.asarray(residuals[idx], dtype=np.float64)
        max_res = float(np.max(r_out))
        kram = _kramers_max_split(e_out)
        hk = op.model.high_k_weights(v_out, op.k_frac)
        max_outer = float(np.max(hk["outer_shell"]))
        max_fd8 = float(np.max(hk["fd8_cutoff"]))
    else:
        e_out = np.empty((0,), dtype=np.float64)
        v_out = np.empty((op.dim, 0), dtype=np.complex128)
        r_out = np.empty((0,), dtype=np.float64)
        max_res = 0.0
        kram = 0.0
        max_outer = 0.0
        max_fd8 = 0.0

    info = dict(solver_info)
    info.setdefault("layout", op.model.layout)
    info["dim"] = op.dim
    info["n_pw"] = op.n_pw
    info["M"] = op.model.M
    info["n_fft_shape"] = op.n_fft_shape
    info["dtype"] = op.dtype
    info["backend"] = op.backend
    info["precond_block_kb"] = op.precond_block_kb()
    info["fd8_cutoff_weight_max"] = max_fd8
    info["outer_shell_weight_max"] = max_outer
    info["max_residual_eV"] = max_res

    return MFFFTGpuResult(
        energies=e_out,
        eigenvectors=v_out,
        residuals=r_out,
        max_residual=max_res,
        max_kramers_eV=kram,
        max_outer_shell_weight=max_outer,
        solve_s=float(solve_s),
        avg_gmres_iters=float(avg_gmres_iters),
        matvec_count=int(matvec_count),
        peak_vram_mb=float(op.peak_vram_mb()),
        backend=op.backend,
        k_frac=op.k_frac,
        window_certified=bool(window_certified),
        state_count=int(len(e_out)),
        dtype=op.dtype,
        solver_info=info,
    )


# ---------------------------------------------------------------------------
# Shift-Invert Right-Preconditioned GMRES + ARPACK + c128 Ritz Polish
# ---------------------------------------------------------------------------


def solve_pw_mffft_gpu_k(
    model: PlaneWaveKane8,
    k_frac: Sequence[float] = (0.0, 0.0, 0.0),
    num_bands: int = 16,
    sigma: float = 0.02,
    backend: str = "auto",
    dtype: str = "c128",
    tol: float = 1e-8,
    max_gmres_iter: int = 120,
    gmres_restart: int = 30,
    gmres_rtol: Optional[float] = None,
    oversample: int = 2,
    verify_degeneracy: bool = True,
    fft_workers: int = 1,
    batch_chunk: Optional[int] = None,
    seed: int = 1729,
    operator: Optional[GpuMFFFTKane8Operator] = None,
) -> MFFFTGpuResult:
    """Solve 8-band Kane PW eigenproblem via GPU/CPU Matrix-Free 3D-FFT Shift-Invert GMRES + ARPACK.

    Uses right-preconditioned restarted GMRES with the exact O(N_pw) bulk-block
    preconditioner ``(H_bulk(q) - sigma I)^{-1}`` (native GPU CGS2-GMRES loop when
    ``backend='cupy'``, SciPy right-preconditioned GMRES on CPU), Lanczos/ARPACK
    ``eigsh``, and exact ``complex128`` Rayleigh-Ritz polish with original-H residuals.
    """
    t0 = time.perf_counter()
    if int(num_bands) < 1:
        raise ValueError(f"num_bands must be >= 1, got {num_bands}.")

    op = (
        operator
        if operator is not None
        else GpuMFFFTKane8Operator(
            model,
            k_frac=k_frac,
            backend=backend,
            dtype=dtype,
            fft_workers=fft_workers,
            batch_chunk=batch_chunk,
        )
    )
    mv_start = op.matvec_count
    dim = op.dim
    k_req = min(int(num_bands), dim)
    shift = float(sigma)

    # ARPACK eigsh requires k < dim - 1; cleanly solve tiny problems directly via exact c128 operator
    if dim <= k_req + 2:
        H_exact = op.matmat_c128(np.eye(dim, dtype=np.complex128))
        H_exact = 0.5 * (H_exact + H_exact.conj().T)
        vals_all, vecs_all = sp_linalg.eigh(H_exact, check_finite=False)
        order = np.argsort(np.abs(vals_all - shift), kind="mergesort")
        sel = np.sort(order[:k_req])
        e_sel = vals_all[sel]
        v_sel = vecs_all[:, sel]
        hv_sel = H_exact @ v_sel
        res_sel = np.linalg.norm(hv_sel - v_sel * e_sel[None, :], axis=0)
        return _finalize_mffft_result(
            op,
            e_sel,
            v_sel,
            res_sel,
            solve_s=time.perf_counter() - t0,
            avg_gmres_iters=0.0,
            matvec_count=op.matvec_count - mv_start,
            window_certified=False,
            solver_info={"method": "pw_mffft_gpu_small_direct_fallback"},
        )

    # Pre-warm the exact bulk-block inverse (H_bulk - sigma I)^{-1}
    op.get_precond_blocks(complex(shift, 0.0))

    # Oversample slightly so degenerate/near-degenerate multiplets at the k_req cutoff never split
    k_work = min(dim - 2, k_req + max(0, int(oversample)))
    ncv = min(dim - 1, max(2 * k_work + 4, 36))

    if gmres_rtol is not None:
        eff_gmres_rtol = float(gmres_rtol)
    elif op.dtype == "c64":
        eff_gmres_rtol = max(min(float(tol) * 0.1, 1e-5), 5e-6)
    else:
        eff_gmres_rtol = min(float(tol) * 0.1, 1e-10)

    arpack_tol = max(float(tol), 5e-5) if op.dtype == "c64" else float(tol)
    shift_scalar = op.complex_dtype.type(shift)

    arpack_solves = [0]
    total_gmres_iters = [0]

    if op.backend == "cupy":
        cp = op._cp
        assert cp is not None

        def apply_A_gpu(v_dev: Any) -> Any:
            return op._matvec_device(v_dev) - shift_scalar * v_dev

        def apply_M_gpu(v_dev: Any) -> Any:
            return op._apply_precond_device(v_dev, complex(shift, 0.0))

        def si_matvec_tol(x_host: np.ndarray, rtol_val: float) -> np.ndarray:
            arpack_solves[0] += 1
            x_dev = cp.asarray(x_host, dtype=op.complex_dtype)
            sol_dev, n_it, _ = _gmres_right_precond_xp(
                apply_A_gpu,
                apply_M_gpu,
                x_dev,
                xp=cp,
                cp=cp,
                rtol=rtol_val,
                restart=int(gmres_restart),
                max_iters=int(max_gmres_iter),
            )
            total_gmres_iters[0] += n_it
            return cp.asnumpy(sol_dev).astype(np.complex128, copy=False)
    else:
        def si_matvec_tol(x_host: np.ndarray, rtol_val: float) -> np.ndarray:
            arpack_solves[0] += 1
            sol, n_it = _gmres_right_precond_scipy(
                op,
                complex(shift, 0.0),
                x_host,
                rtol=rtol_val,
                restart=int(gmres_restart),
                max_iters=int(max_gmres_iter),
            )
            total_gmres_iters[0] += n_it
            return sol.astype(np.complex128, copy=False)

    def si_matvec(x_host: np.ndarray) -> np.ndarray:
        return si_matvec_tol(x_host, eff_gmres_rtol)

    H_lin = LinearOperator(
        (dim, dim),
        matvec=lambda v: _to_numpy(op.matvec(v), op._cp).astype(np.complex128, copy=False),
        dtype=np.complex128,
    )
    OPinv = LinearOperator((dim, dim), matvec=si_matvec, dtype=np.complex128)

    rng = np.random.default_rng(int(seed))
    v0 = rng.normal(size=dim) + 1j * rng.normal(size=dim)

    _, vecs_raw = eigsh(
        H_lin,
        k=k_work,
        sigma=shift,
        which="LM",
        OPinv=OPinv,
        tol=arpack_tol,
        ncv=ncv,
        v0=v0,
    )

    # Exact complex128 Rayleigh-Ritz polish and original-H residuals
    vals_all, V_all, _, res_all = _rayleigh_ritz_polish_c128(op, vecs_raw)

    # Deflated Shift-Invert completeness check: single-vector Lanczos can miss higher
    # copies of exact 2-fold Kramers / 4-fold cubic O_h multiplets near the k_req cutoff.
    # Probing T_def = (I - Q Q^H) (H - sigma I)^{-1} (I - Q Q^H) certifies completeness
    # and recovers any missed degenerate partners cleanly.
    deflation_rounds = 0
    deflated_states_added = 0
    if verify_degeneracy and dim > V_all.shape[1] + 4:
        Q_def = V_all
        for _ in range(3):
            if dim <= Q_def.shape[1] + 4:
                break
            ord_cur = np.argsort(np.abs(vals_all - shift), kind="mergesort")
            r_cut = float(np.max(np.abs(vals_all[ord_cur[:k_req]] - shift)))

            k_probe = min(2, dim - Q_def.shape[1] - 2)
            if k_probe < 1:
                break

            probe_gmres_rtol = max(eff_gmres_rtol, 1e-5)

            def def_matvec_probe(x: np.ndarray, Q_cur: np.ndarray = Q_def) -> np.ndarray:
                xp_vec = x - Q_cur @ (Q_cur.conj().T @ x)
                y_vec = si_matvec_tol(xp_vec, probe_gmres_rtol)
                return y_vec - Q_cur @ (Q_cur.conj().T @ y_vec)

            def def_matvec_tight(x: np.ndarray, Q_cur: np.ndarray = Q_def) -> np.ndarray:
                xp_vec = x - Q_cur @ (Q_cur.conj().T @ x)
                y_vec = si_matvec(xp_vec)
                return y_vec - Q_cur @ (Q_cur.conj().T @ y_vec)

            T_def_probe = LinearOperator((dim, dim), matvec=def_matvec_probe, dtype=np.complex128)
            v_probe = rng.normal(size=dim) + 1j * rng.normal(size=dim)
            v_probe = v_probe - Q_def @ (Q_def.conj().T @ v_probe)
            if float(np.linalg.norm(v_probe)) < 1e-14:
                break

            deflation_rounds += 1
            ncv_probe = min(dim - 1, max(8, 2 * k_probe + 4))
            probe_tol = max(arpack_tol, 1e-4)
            mu_p, vecs_p = eigsh(
                T_def_probe,
                k=k_probe,
                which="LM",
                tol=probe_tol,
                ncv=ncv_probe,
                v0=v_probe,
            )
            dists = [1.0 / abs(float(m_val)) if abs(float(m_val)) > 1e-12 else math.inf for m_val in mu_p]
            if min(dists) > r_cut + 1e-4:
                break

            # Missed degenerate partner detected inside r_cut: tighten to full arpack_tol
            if arpack_tol < probe_tol:
                T_def_tight = LinearOperator((dim, dim), matvec=def_matvec_tight, dtype=np.complex128)
                ncv_tight = min(dim - 1, max(12, 2 * k_probe + 6))
                _, vecs_p = eigsh(
                    T_def_tight,
                    k=k_probe,
                    which="LM",
                    tol=arpack_tol,
                    ncv=ncv_tight,
                    v0=vecs_p[:, int(np.argmin(dists))],
                )
            deflated_states_added += int(vecs_p.shape[1])
            vals_all, V_all, _, res_all = _rayleigh_ritz_polish_c128(
                op, np.hstack([Q_def, vecs_p])
            )
            Q_def = V_all

    order = np.argsort(np.abs(vals_all - shift), kind="mergesort")
    sel = np.sort(order[:k_req])
    e_sel = vals_all[sel]
    v_sel = V_all[:, sel]
    res_sel = res_all[sel]

    solve_s = time.perf_counter() - t0
    avg_it = float(total_gmres_iters[0] / max(1, arpack_solves[0]))
    return _finalize_mffft_result(
        op,
        e_sel,
        v_sel,
        res_sel,
        solve_s=solve_s,
        avg_gmres_iters=avg_it,
        matvec_count=op.matvec_count - mv_start,
        window_certified=False,
        solver_info={
            "method": "pw_mffft_gpu_shift_invert",
            "sigma_eV": shift,
            "k_requested": k_req,
            "k_work": k_work,
            "ncv": ncv,
            "arpack_tol": arpack_tol,
            "gmres_rtol": eff_gmres_rtol,
            "arpack_solves": arpack_solves[0],
            "total_gmres_iters": total_gmres_iters[0],
            "deflation_rounds": deflation_rounds,
            "deflated_states_added": deflated_states_added,
        },
    )


# ---------------------------------------------------------------------------
# Certified Polizzi Complex-Contour FEAST (Upper Half-Plane + Conjugate Reuse)
# ---------------------------------------------------------------------------


def solve_pw_mffft_feast_gpu_k(
    model: PlaneWaveKane8,
    k_frac: Sequence[float] = (0.0, 0.0, 0.0),
    e_window: Tuple[float, float] = (-0.06, 0.20),
    subspace_dim: int = 28,
    contour_points: int = 8,
    max_iters: int = 6,
    backend: str = "auto",
    dtype: str = "c128",
    tol: float = 1e-6,
    ellipse_ratio: float = 0.5,
    gmres_restart: int = 30,
    max_gmres_iter: int = 100,
    fft_workers: int = 1,
    batch_chunk: Optional[int] = None,
    seed: int = 2026,
    operator: Optional[GpuMFFFTKane8Operator] = None,
) -> MFFFTGpuResult:
    """Certified Polizzi complex-contour FEAST with GPU/CPU matrix-free 3D-FFT GMRES.

    Constructs Gauss-Legendre quadrature nodes on the upper semi-ellipse enclosing
    ``e_window = (e_min, e_max)``, exploits exact Hermitian conjugate symmetry
    ``(H_bulk - z* I)^{-1} = [(H_bulk - z I)^{-1}]^H`` to halve preconditioner
    inversions, and solves each conjugate pole pair ``(z_j, z_j*)`` simultaneously
    across all subspace columns via batched multi-RHS right-preconditioned GMRES
    with Ritz warm-starting and exact ``complex128`` Rayleigh-Ritz polish.
    """
    e_min, e_max = float(e_window[0]), float(e_window[1])
    if not (math.isfinite(e_min) and math.isfinite(e_max) and e_min < e_max):
        raise ValueError(f"e_window must be finite (e_min, e_max) with e_min < e_max, got {e_window}.")
    if int(contour_points) < 2:
        raise ValueError(f"contour_points must be >= 2, got {contour_points}.")
    if int(max_iters) < 1:
        raise ValueError(f"max_iters must be >= 1, got {max_iters}.")
    alpha = float(ellipse_ratio)
    if not (math.isfinite(alpha) and alpha > 0.0):
        raise ValueError(f"ellipse_ratio must be finite and > 0, got {ellipse_ratio}.")

    t0 = time.perf_counter()
    op = (
        operator
        if operator is not None
        else GpuMFFFTKane8Operator(
            model,
            k_frac=k_frac,
            backend=backend,
            dtype=dtype,
            fft_workers=fft_workers,
            batch_chunk=batch_chunk,
        )
    )
    mv_start = op.matvec_count
    xp = op._xp
    cp = op._cp
    cdtype = op.complex_dtype
    dim = op.dim
    m_sub = min(int(subspace_dim), dim)
    if m_sub < 1:
        raise ValueError(f"subspace_dim must be >= 1, got {subspace_dim}.")

    Ec = 0.5 * (e_min + e_max)
    R_rad = 0.5 * (e_max - e_min)
    n_quad = int(contour_points)
    use_conjugate_pairs = (n_quad % 2 == 0)

    if use_conjugate_pairs:
        # Polizzi Gauss-Legendre quadrature on upper semi-ellipse; mirror lower half via conjugation
        n_upper = n_quad // 2
        t_gl, w_gl = np.polynomial.legendre.leggauss(n_upper)
        th_u = 0.5 * np.pi * (1.0 - t_gl)
        z_upper = Ec + R_rad * np.cos(th_u) + 1j * (alpha * R_rad) * np.sin(th_u)
        w_upper = (w_gl * R_rad * 0.25) * (alpha * np.cos(th_u) + 1j * np.sin(th_u))
        # Pre-warm upper half-plane preconditioners; lower conjugates reuse P(z)^H with zero inversions
        for z_u in z_upper:
            op.get_precond_blocks(complex(z_u))
            op.get_precond_blocks(complex(np.conj(z_u)))
    else:
        thetas = (2.0 * np.pi / n_quad) * (np.arange(n_quad, dtype=np.float64) + 0.5)
        z_all = Ec + R_rad * np.cos(thetas) + 1j * (alpha * R_rad) * np.sin(thetas)
        w_all = (R_rad / n_quad) * (alpha * np.cos(thetas) + 1j * np.sin(thetas))
        for z_p in z_all:
            op.get_precond_blocks(complex(z_p))

    # Random initial orthonormal subspace Q_f (host c128)
    rng = np.random.default_rng(int(seed))
    Q_f, _ = sp_linalg.qr(
        rng.normal(size=(dim, m_sub)) + 1j * rng.normal(size=(dim, m_sub)),
        mode="economic",
        check_finite=False,
    )

    total_gmres_iters = 0
    total_gmres_solves = 0
    iters_done = 0
    ef = np.empty((0,), dtype=np.float64)
    Vf = np.empty((dim, 0), dtype=np.complex128)
    res_f = np.empty((0,), dtype=np.float64)
    in_w = np.zeros((0,), dtype=bool)
    proj_norm = 0.0
    prev_ritz: Optional[np.ndarray] = None

    min_rtol = 5e-6 if op.dtype == "c64" else 1e-10
    n_max_it = int(max_iters)

    for f_it in range(n_max_it):
        iters_done = f_it + 1
        # Progressive inexact FEAST tolerance schedule (tightens as Ritz warm-starts improve)
        if f_it == 0:
            gmres_rtol = max(1e-3, float(tol))
        elif f_it == 1:
            gmres_rtol = max(min_rtol, min(1e-5, float(tol) * 10.0))
        else:
            gmres_rtol = max(min_rtol, min(1e-7, float(tol) * 0.1))

        Q_dev = xp.asarray(Q_f, dtype=cdtype)
        Yp_dev = xp.zeros((dim, m_sub), dtype=cdtype)

        if use_conjugate_pairs:
            # Solve each upper-half-plane pole z_j paired simultaneously with z_j* (single batched matmat)
            B_pair = xp.concatenate([Q_dev, Q_dev], axis=1)  # (dim, 2 * m_sub)
            for z_u, w_u in zip(z_upper, w_upper):
                z_plus = complex(z_u)
                z_minus = complex(np.conj(z_u))
                shifts_pair = np.empty(2 * m_sub, dtype=np.complex128)
                shifts_pair[:m_sub] = z_plus
                shifts_pair[m_sub:] = z_minus

                X0_pair: Optional[Any] = None
                if prev_ritz is not None:
                    d_plus = prev_ritz - z_plus
                    d_minus = prev_ritz - z_minus
                    inv_p = np.where(np.abs(d_plus) > 1e-12, 1.0 / d_plus, 0.0)
                    inv_m = np.where(np.abs(d_minus) > 1e-12, 1.0 / d_minus, 0.0)
                    X0_pair = xp.concatenate(
                        [
                            Q_dev * xp.asarray(inv_p, dtype=cdtype)[None, :],
                            Q_dev * xp.asarray(inv_m, dtype=cdtype)[None, :],
                        ],
                        axis=1,
                    )

                X_pair, its_pair, solves_pair = _batched_gmres_right_precond_multi_shift(
                    op,
                    B_pair,
                    shifts_pair,
                    X0_dev=X0_pair,
                    rtol=gmres_rtol,
                    restart=int(gmres_restart),
                    max_iters=int(max_gmres_iter),
                )
                total_gmres_iters += its_pair
                total_gmres_solves += solves_pair

                # (z I - H)^{-1} = -(H - z I)^{-1}
                w_p = cdtype.type(w_u)
                w_m = cdtype.type(np.conj(w_u))
                Yp_dev -= w_p * X_pair[:, :m_sub] + w_m * X_pair[:, m_sub:]
        else:
            for z_p, w_p in zip(z_all, w_all):
                z_val = complex(z_p)
                shifts_vec = np.full(m_sub, z_val, dtype=np.complex128)
                X0_dev: Optional[Any] = None
                if prev_ritz is not None:
                    denom = prev_ritz - z_val
                    inv_d = np.where(np.abs(denom) > 1e-12, 1.0 / denom, 0.0)
                    X0_dev = Q_dev * xp.asarray(inv_d, dtype=cdtype)[None, :]
                X_sol, its_p, solves_p = _batched_gmres_right_precond_multi_shift(
                    op,
                    Q_dev,
                    shifts_vec,
                    X0_dev=X0_dev,
                    rtol=gmres_rtol,
                    restart=int(gmres_restart),
                    max_iters=int(max_gmres_iter),
                )
                total_gmres_iters += its_p
                total_gmres_solves += solves_p
                Yp_dev -= cdtype.type(w_p) * X_sol

        Yp_host = _to_numpy(Yp_dev, cp).astype(np.complex128, copy=False)
        col_norms = np.linalg.norm(Yp_host, axis=0)
        proj_norm = float(np.max(col_norms)) if len(col_norms) else 0.0
        # On iter 0 a tiny random overlap can exist for large dim; on iter >= 1 any true
        # interior eigenstate has ||P v||_2 ~ 1.0, so proj_norm < 0.1 certifies an empty window
        # and prevents QR amplification of quadrature-leakage ghost Ritz values.
        empty_thresh = 1e-11 if f_it == 0 else 0.1
        if proj_norm < empty_thresh:
            ef = np.empty((0,), dtype=np.float64)
            Vf = np.empty((dim, 0), dtype=np.complex128)
            res_f = np.empty((0,), dtype=np.float64)
            in_w = np.zeros((0,), dtype=bool)
            break

        ef, Vf, _, res_f = _rayleigh_ritz_polish_c128(op, Yp_host)
        in_w = (ef >= e_min) & (ef <= e_max)

        # Feed Ritz vectors and eigenvalues into next contour iteration for warm-start
        Q_f = Vf
        prev_ritz = ef
        if f_it >= 1 and np.any(in_w) and float(np.max(res_f[in_w])) <= float(tol):
            break

    n_in = int(np.sum(in_w))
    if n_in > 0:
        e_out = ef[in_w]
        v_out = Vf[:, in_w]
        r_out = res_f[in_w]
        max_res = float(np.max(r_out))
        has_headroom = (n_in < m_sub) or (m_sub == dim)
        window_certified = bool(has_headroom and (max_res <= max(float(tol) * 100.0, 1e-4)))
    else:
        e_out = np.empty((0,), dtype=np.float64)
        v_out = np.empty((dim, 0), dtype=np.complex128)
        r_out = np.empty((0,), dtype=np.float64)
        window_certified = bool(proj_norm < 0.25)

    solve_s = time.perf_counter() - t0
    avg_it = float(total_gmres_iters / max(1, total_gmres_solves))
    return _finalize_mffft_result(
        op,
        e_out,
        v_out,
        r_out,
        solve_s=solve_s,
        avg_gmres_iters=avg_it,
        matvec_count=op.matvec_count - mv_start,
        window_certified=window_certified,
        solver_info={
            "method": "pw_mffft_feast_gpu",
            "e_window_eV": (e_min, e_max),
            "subspace_dim": m_sub,
            "contour_points": n_quad,
            "upper_poles": n_quad // 2 if use_conjugate_pairs else n_quad,
            "conjugate_precond_halving": use_conjugate_pairs,
            "ellipse_ratio": alpha,
            "feast_iters": iters_done,
            "total_gmres_solves": total_gmres_solves,
            "total_gmres_iters": total_gmres_iters,
            "projector_norm": proj_norm,
            "subspace_saturated": bool(n_in >= m_sub and m_sub < dim),
        },
    )


__all__ = [
    "GpuMFFFTKane8Operator",
    "MFFFTGpuResult",
    "solve_pw_mffft_gpu_k",
    "solve_pw_mffft_feast_gpu_k",
]
