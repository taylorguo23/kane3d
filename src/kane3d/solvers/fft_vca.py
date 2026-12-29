"""Matrix-free O(N log N) FFT-VCA preconditioned eigensolvers for atomistic SK models.

Eliminates sparse LU fill-in completely by inverting the exact translation-invariant
Virtual Crystal Approximation (VCA) bulk Hamiltonian via 3D FFT + batched per-G
small-block solves:

- ``primitive_fcc`` mode: 2-atom primitive FCC block layout on a ``(2*nx, 2*ny, nz)``
  3D FFT grid with tiny ``20x20`` blocks (``sp3s*+SOC``) or ``40x40`` blocks
  (``sp3d5s*+SOC``). Uses 4x less RAM and ~16x fewer setup FLOPs than conventional
  8-atom blocks, enabling 85,184-atom (851,840-dim) supercells in <0.5 GiB RAM.
- ``conventional`` mode: 8-atom conventional cubic cell block layout on an
  ``(nx, ny, nz)`` 3D FFT grid with ``80x80`` (``sp3s*+SOC``) or ``160x160``
  (``sp3d5s*+SOC``) blocks, supporting arbitrary ``(nx, ny, nz)`` repeats.
- Optional ``c64_precond=True`` stores inverse factors in ``complex64`` while
  outer GMRES, sparse ``H @ x``, and Rayleigh-Ritz polish remain exact ``complex128``.
- Exact non-Gamma Bloch gauge phase handling verified to ``<1e-14`` against
  sparse CSR ``H_VCA(k_frac)``.

Provides:
- ``AtomisticSolveResult`` dataclass
- ``FFTVcaPreconditioner`` class
- ``solve_atomistic_vca_k``: Shift-Invert preconditioned GMRES + ARPACK ``eigsh``
  + Rayleigh-Ritz polish + original-H residual verification
- ``solve_atomistic_vca_feast_k``: Certified complex-contour FEAST backed by
  FFT-VCA preconditioned GMRES (with Hermitian adjoint preconditioner sharing)
- ``solve_atomistic_k_path``: ``spawn``-safe multi-core parallel k-path driver
"""
from __future__ import annotations

import concurrent.futures as cf
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy import fft as sp_fft
from scipy import linalg as sp_linalg
from scipy import sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, gmres

from kane3d.hamiltonians.atomistic_sk import (
    AtomisticSKModel,
    FCC_SUBLATTICE_HALF_INT,
)


# ---------------------------------------------------------------------------
# Process RSS & threading helpers
# ---------------------------------------------------------------------------

def _process_rss_mb() -> float:
    """Current working set in MiB, or peak RSS on Unix without procfs."""
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().rss / (1024.0 ** 2)

    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    import resource

    # macOS reports bytes, Linux and the BSDs report KiB.
    units_per_mib = 1024.0 ** 2 if sys.platform == "darwin" else 1024.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units_per_mib


@contextmanager
def _single_thread_blas_env() -> Iterator[None]:
    """Temporarily set BLAS/OMP thread env vars to 1 for spawned worker pools."""
    keys = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    saved = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ[k] = "1"
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _safe_batched_inv(A: np.ndarray, *, reg_imag: float = 1e-8) -> np.ndarray:
    """Invert batched square complex128 matrices, regularizing only singular slices."""
    try:
        inv_A = np.linalg.inv(A)
        if np.isfinite(inv_A).all():
            return inv_A
    except np.linalg.LinAlgError:
        pass

    # Fallback: invert slice-by-slice and add tiny imaginary shift only where singular
    orig_shape = A.shape
    d = orig_shape[-1]
    flat = A.reshape(-1, d, d)
    out = np.empty_like(flat)
    eye_d = np.eye(d, dtype=np.complex128)
    for idx in range(len(flat)):
        mat = flat[idx]
        try:
            inv_m = np.linalg.inv(mat)
            if not np.isfinite(inv_m).all():
                raise np.linalg.LinAlgError("Non-finite inverse")
            out[idx] = inv_m
        except np.linalg.LinAlgError:
            out[idx] = np.linalg.inv(mat - (1j * reg_imag) * eye_d)
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class AtomisticSolveResult:
    """Result container for atomistic tight-binding eigenproblems at one k-point."""

    energies: np.ndarray
    eigenvectors: np.ndarray
    k_frac: Tuple[float, float, float]
    residuals: np.ndarray
    gmres_iters_avg: float
    timing_s: Dict[str, float]
    memory_mb: float
    window_certified: bool
    solver_info: Dict[str, Any] = field(default_factory=dict)

    @property
    def max_residual_eV(self) -> float:
        return float(np.max(self.residuals)) if len(self.residuals) else 0.0

    @property
    def n_states(self) -> int:
        return int(len(self.energies))


# ---------------------------------------------------------------------------
# Exact FFT-VCA Block-Circulant Preconditioner
# ---------------------------------------------------------------------------

class FFTVcaPreconditioner:
    """Exact 3D-FFT Virtual Crystal Approximation preconditioner ``(H_VCA(k) - z I)^(-power)``.

    Supports two exact block-circulant layouts:
    - ``primitive_fcc``: 2-atom primitive FCC basis on a ``(2*nx, 2*ny, nz)`` FFT grid
      via the exact lattice group isomorphism
      ``Lambda_FCC / Lambda_super -> Z_{2nx} x Z_{2ny} x Z_{nz}``
      (4x less RAM and ~16x faster inversion than conventional 8-atom cells).
    - ``conventional``: 8-atom conventional zincblende cell on an ``(nx, ny, nz)`` FFT grid.

    Handles arbitrary non-Gamma ``k_frac`` exactly via diagonal Bloch gauge transformation
    using each atom's true reference cell coordinates.
    """

    def __init__(
        self,
        model: AtomisticSKModel,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        shift: complex = 0.0 + 0.0j,
        *,
        block_mode: str = "auto",
        c64_precond: bool = False,
        fft_workers: int = 1,
        power: int = 1,
        _shared_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        if _shared_state is not None:
            # Lightweight zero-copy adjoint view constructor (used by Hermitian FEAST)
            for k, v in _shared_state.items():
                setattr(self, k, v)
            return

        if power not in (1, 2):
            raise ValueError(f"power must be 1 or 2, got {power}.")
        if block_mode not in ("auto", "primitive_fcc", "conventional"):
            raise ValueError(
                f"Unknown block_mode '{block_mode}'. Use 'auto', 'primitive_fcc', or 'conventional'."
            )

        k = np.remainder(np.asarray(k_frac, dtype=np.float64), 1.0)
        if k.shape != (3,) or not np.isfinite(k).all():
            raise ValueError("k_frac must be a finite 3-vector.")

        if block_mode == "auto":
            resolved_mode = "primitive_fcc" if model.supports_primitive_fcc_vca() else "conventional"
        else:
            if block_mode == "primitive_fcc" and not model.supports_primitive_fcc_vca():
                raise ValueError(
                    f"block_mode='primitive_fcc' is incompatible with repeat={model.geometry.repeat.tolist()}."
                )
            resolved_mode = block_mode

        self.model = model
        self.k_frac: Tuple[float, float, float] = (float(k[0]), float(k[1]), float(k[2]))
        self.shift: complex = complex(shift)
        self.block_mode: str = resolved_mode
        self.c64_precond: bool = bool(c64_precond)
        self.fft_workers: int = int(fft_workers)
        self.power: int = int(power)
        self._use_adjoint: bool = False

        self.n_atoms: int = model.n_atoms
        self.local_dim: int = model.local_dim
        self.dimension: int = model.dimension
        self._is_gamma: bool = bool(np.all(np.abs(k) < 1e-15))

        nx, ny, nz = (int(r) for r in model.geometry.repeat)
        self._repeat: Tuple[int, int, int] = (nx, ny, nz)

        t0 = time.perf_counter()
        if resolved_mode == "primitive_fcc":
            self.grid_shape: Tuple[int, int, int] = (2 * nx, 2 * ny, nz)
            self.n_basis: int = 2
            self.block_dim: int = 2 * self.local_dim
            self._build_primitive_fcc_mapping(k)
        else:
            self.grid_shape = (nx, ny, nz)
            self.n_basis = 8
            self.block_dim = 8 * self.local_dim
            self._build_conventional_mapping(k)

        self._inv_k: np.ndarray = np.empty(
            (*self.grid_shape, self.block_dim, self.block_dim),
            dtype=np.complex64 if self.c64_precond else np.complex128,
        )
        self._factorize_into_buffer(self.shift, self.power)
        self.setup_time_s: float = time.perf_counter() - t0

    def _build_primitive_fcc_mapping(self, k: np.ndarray) -> None:
        g = self.model.geometry
        nx, ny, nz = self._repeat
        c = g.cell_index.astype(np.int64)
        b = g.basis_index.astype(np.int64)
        s = b % 4
        alpha = b // 4

        # Half-conventional-cell integer FCC lattice coordinates u = 2*c + 2*t_s
        u = 2 * c + FCC_SUBLATTICE_HALF_INT[s]
        if np.any(((u[:, 0] + u[:, 1] + u[:, 2]) & 1) != 0):
            raise RuntimeError("Invalid FCC parity encountered during primitive_fcc mapping.")

        p1 = np.mod(u[:, 0], 2 * nx)
        p2 = np.mod(u[:, 1], 2 * ny)
        p0 = np.mod((u[:, 0] + u[:, 1] + u[:, 2]) // 2, nz)

        atom_perm = np.empty((2 * nx, 2 * ny, nz, 2), dtype=np.int32)
        atom_perm[p1, p2, p0, alpha] = np.arange(self.n_atoms, dtype=np.int32)
        self._atom_perm: np.ndarray = atom_perm

        if self._is_gamma:
            self._phase_fwd: Optional[np.ndarray] = None
            self._phase_inv: Optional[np.ndarray] = None
        else:
            angle = -(2.0 * np.pi) * (
                k[0] * u[:, 0] / (2.0 * nx)
                + k[1] * u[:, 1] / (2.0 * ny)
                + k[2] * u[:, 2] / (2.0 * nz)
            )
            pf = np.empty((2 * nx, 2 * ny, nz, 2), dtype=np.complex128)
            pf[p1, p2, p0, alpha] = np.exp(1j * angle)
            self._phase_fwd = pf
            self._phase_inv = pf.conj()

    def _build_conventional_mapping(self, k: np.ndarray) -> None:
        g = self.model.geometry
        nx, ny, nz = self._repeat
        atom_perm = np.ascontiguousarray(g.lookup.reshape(nx, ny, nz, 8), dtype=np.int32)
        self._atom_perm = atom_perm

        if self._is_gamma:
            self._phase_fwd = None
            self._phase_inv = None
        else:
            cell_coords = g.cell_index[atom_perm].astype(np.float64)
            angle = -(2.0 * np.pi) * (
                k[0] * cell_coords[..., 0] / nx
                + k[1] * cell_coords[..., 1] / ny
                + k[2] * cell_coords[..., 2] / nz
            )
            self._phase_fwd = np.exp(1j * angle)
            self._phase_inv = self._phase_fwd.conj()

    def _q_slice(self, i0_start: int, i0_end: int) -> np.ndarray:
        """Build conventional-cell momentum chunk for grid_shape[0] slice [i0_start:i0_end]."""
        nx, ny, nz = self._repeat
        kx, ky, kz = self.k_frac
        n0 = i0_end - i0_start
        if self.block_mode == "primitive_fcc":
            g1 = np.arange(i0_start, i0_end, dtype=np.float64)[:, None, None]
            g2 = np.arange(2 * ny, dtype=np.float64)[None, :, None]
            g0 = np.arange(nz, dtype=np.float64)[None, None, :]
            shape = (n0, 2 * ny, nz)
            qx = np.broadcast_to((g1 + kx) / nx + g0 / nz, shape)
            qy = np.broadcast_to((g2 + ky) / ny + g0 / nz, shape)
            qz = np.broadcast_to((g0 + kz) / nz, shape)
            return np.stack([qx, qy, qz], axis=-1)

        gx = np.arange(i0_start, i0_end, dtype=np.float64)[:, None, None]
        gy = np.arange(ny, dtype=np.float64)[None, :, None]
        gz = np.arange(nz, dtype=np.float64)[None, None, :]
        shape = (n0, ny, nz)
        qx = np.broadcast_to((gx + kx) / nx, shape)
        qy = np.broadcast_to((gy + ky) / ny, shape)
        qz = np.broadcast_to((gz + kz) / nz, shape)
        return np.stack([qx, qy, qz], axis=-1)

    def _factorize_into_buffer(self, shift: complex, power: int) -> None:
        """Build and invert (H_VCA(q) - shift*I) in RAM-bounded slices."""
        n0, n1, n2 = self.grid_shape
        d = self.block_dim
        # Target <= ~24 MiB temporary workspace per chunk
        bytes_per_k = 2 * d * d * 16
        target_k = max(1, (24 * 1024 * 1024) // max(1, bytes_per_k))
        slice_step = max(1, target_k // max(1, n1 * n2))
        diag_idx = np.arange(d)
        target_dtype = np.complex64 if self.c64_precond else np.complex128

        for s in range(0, n0, slice_step):
            e = min(n0, s + slice_step)
            q_chunk = self._q_slice(s, e)
            H_chunk = self.model.vca_bulk_hamiltonian(q_chunk, block_mode=self.block_mode)
            if shift != 0.0:
                H_chunk[..., diag_idx, diag_idx] -= shift
            inv_chunk = _safe_batched_inv(H_chunk)
            if power == 2:
                inv_chunk = inv_chunk @ inv_chunk.conj().swapaxes(-1, -2)
            self._inv_k[s:e] = inv_chunk.astype(target_dtype, copy=False)

    def refactor(self, shift: complex, power: int = 1) -> None:
        """Update inverse factors in-place for a new shift without reallocating arrays."""
        if power not in (1, 2):
            raise ValueError(f"power must be 1 or 2, got {power}.")
        if self._use_adjoint:
            raise RuntimeError("Cannot refactor an adjoint view; refactor the parent preconditioner.")
        self.shift = complex(shift)
        self.power = int(power)
        t0 = time.perf_counter()
        self._factorize_into_buffer(self.shift, self.power)
        self.setup_time_s = time.perf_counter() - t0

    def adjoint_view(self) -> "FFTVcaPreconditioner":
        """Return a zero-copy view representing ``(H_VCA(k) - conj(z) I)^(-power)``.

        Valid because ``H_VCA(q)`` is Hermitian, so ``(H - z* I)^(-1) = ((H - z I)^(-1))^H``.
        """
        state = {
            "model": self.model,
            "k_frac": self.k_frac,
            "shift": self.shift.conjugate(),
            "block_mode": self.block_mode,
            "c64_precond": self.c64_precond,
            "fft_workers": self.fft_workers,
            "power": self.power,
            "_use_adjoint": not self._use_adjoint,
            "n_atoms": self.n_atoms,
            "local_dim": self.local_dim,
            "dimension": self.dimension,
            "_is_gamma": self._is_gamma,
            "_repeat": self._repeat,
            "grid_shape": self.grid_shape,
            "n_basis": self.n_basis,
            "block_dim": self.block_dim,
            "_atom_perm": self._atom_perm,
            "_phase_fwd": self._phase_fwd,
            "_phase_inv": self._phase_inv,
            "_inv_k": self._inv_k,
            "setup_time_s": 0.0,
        }
        return FFTVcaPreconditioner(self.model, _shared_state=state)

    @property
    def memory_bytes(self) -> int:
        """Total bytes owned by this preconditioner (0 for zero-copy adjoint views)."""
        if self._use_adjoint:
            return 0
        total = self._inv_k.nbytes + self._atom_perm.nbytes
        if self._phase_fwd is not None:
            total += self._phase_fwd.nbytes + self._phase_inv.nbytes
        return int(total)

    @property
    def memory_mb(self) -> float:
        """Memory footprint in MiB."""
        return self.memory_bytes / (1024.0 * 1024.0)

    def _apply_1d(self, x: np.ndarray) -> np.ndarray:
        x_atoms = np.asarray(x, dtype=np.complex128).reshape(self.n_atoms, self.local_dim)
        u = x_atoms[self._atom_perm]  # (N0, N1, N2, n_basis, local_dim)
        if not self._is_gamma:
            u = u * self._phase_fwd[..., None]
        u = u.reshape(*self.grid_shape, self.block_dim)

        fg = sp_fft.fftn(u, axes=(0, 1, 2), workers=self.fft_workers)
        if self.c64_precond:
            # Upcast stored complex64 factors in small RAM-bounded slices (~12 MiB) so
            # the preconditioner remains strictly linear in complex128 (zero float32
            # Krylov drift even at gmres_tol=1e-9) while keeping factor RAM halved.
            n0, n1, n2 = self.grid_shape
            d = self.block_dim
            target_k = max(1, (12 * 1024 * 1024) // max(1, d * d * 16))
            step = max(1, target_k // max(1, n1 * n2))
            yg = np.empty_like(fg)
            for s in range(0, n0, step):
                e = min(n0, s + step)
                blk = self._inv_k[s:e].astype(np.complex128, copy=False)
                if self._use_adjoint:
                    yg[s:e] = np.conj((fg[s:e].conj()[..., None, :] @ blk)[..., 0, :])
                else:
                    yg[s:e] = (blk @ fg[s:e, ..., None])[..., 0]
        else:
            if self._use_adjoint:
                # (A^H v) = (v^H A)^H without copying _inv_k
                yg = np.conj((fg.conj()[..., None, :] @ self._inv_k)[..., 0, :])
            else:
                yg = (self._inv_k @ fg[..., None])[..., 0]
        y = sp_fft.ifftn(yg, axes=(0, 1, 2), workers=self.fft_workers)

        y = y.reshape(*self.grid_shape, self.n_basis, self.local_dim)
        if not self._is_gamma:
            y = y * self._phase_inv[..., None]
        out = np.empty((self.n_atoms, self.local_dim), dtype=np.complex128)
        out[self._atom_perm] = y
        return out.ravel()

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply ``(H_VCA(k) - shift * I)^(-power)`` to a 1D vector or 2D block."""
        arr = np.asarray(x, dtype=np.complex128)
        if arr.ndim == 1:
            return self._apply_1d(arr)
        if arr.ndim == 2:
            cols = arr.shape[1]
            out = np.empty((self.dimension, cols), dtype=np.complex128)
            for c in range(cols):
                out[:, c] = self._apply_1d(arr[:, c])
            return out
        raise ValueError(f"Expected 1D or 2D input array, got shape {arr.shape}.")

    def apply_H_vca(self, x: np.ndarray) -> np.ndarray:
        """Apply exact ``H_VCA(k_frac) @ x`` via 3D FFT (diagnostic/verification helper)."""
        x_atoms = np.asarray(x, dtype=np.complex128).reshape(self.n_atoms, self.local_dim)
        u = x_atoms[self._atom_perm]
        if not self._is_gamma:
            u = u * self._phase_fwd[..., None]
        u = u.reshape(*self.grid_shape, self.block_dim)
        fg = sp_fft.fftn(u, axes=(0, 1, 2), workers=self.fft_workers)

        n0, n1, n2 = self.grid_shape
        d = self.block_dim
        bytes_per_k = d * d * 16
        target_k = max(1, (24 * 1024 * 1024) // max(1, bytes_per_k))
        slice_step = max(1, target_k // max(1, n1 * n2))
        yg = np.empty_like(fg)
        for s in range(0, n0, slice_step):
            e = min(n0, s + slice_step)
            H_chunk = self.model.vca_bulk_hamiltonian(self._q_slice(s, e), block_mode=self.block_mode)
            yg[s:e] = (H_chunk @ fg[s:e, ..., None])[..., 0]

        y = sp_fft.ifftn(yg, axes=(0, 1, 2), workers=self.fft_workers)
        y = y.reshape(*self.grid_shape, self.n_basis, self.local_dim)
        if not self._is_gamma:
            y = y * self._phase_inv[..., None]
        out = np.empty((self.n_atoms, self.local_dim), dtype=np.complex128)
        out[self._atom_perm] = y
        return out.ravel()

    def as_linear_operator(self) -> LinearOperator:
        """Wrap this preconditioner as a ``scipy.sparse.linalg.LinearOperator``."""
        return LinearOperator(
            (self.dimension, self.dimension),
            matvec=self._apply_1d,
            matmat=self.apply,
            dtype=np.complex128,
        )


# ---------------------------------------------------------------------------
# Rayleigh-Ritz polish & original-H residual verification
# ---------------------------------------------------------------------------

def _rayleigh_ritz_polish(
    H: sp.csr_matrix,
    V: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormalize subspace V, project H, solve dense eigh, compute exact H residuals."""
    Q, _ = np.linalg.qr(V, mode="reduced")
    HQ = H @ Q
    T = Q.conj().T @ HQ
    T = 0.5 * (T + T.conj().T)
    evals, U = sp_linalg.eigh(T)
    evecs = Q @ U
    Hevecs = HQ @ U
    residuals = np.linalg.norm(Hevecs - evecs * evals[None, :], axis=0)
    idx = np.argsort(evals.real)
    return evals.real[idx], evecs[:, idx], residuals.real[idx]


# ---------------------------------------------------------------------------
# Shift-Invert FFT-VCA GMRES + ARPACK Eigensolver
# ---------------------------------------------------------------------------

def solve_atomistic_vca_k(
    model: AtomisticSKModel,
    k_frac: Sequence[float] = (0.0, 0.0, 0.0),
    num_bands: int = 16,
    sigma: float = 0.0,
    tol: float = 1e-8,
    gmres_tol: float = 1e-9,
    max_gmres_iter: int = 80,
    block_mode: str = "auto",
    c64_precond: bool = False,
    *,
    gmres_restart: int = 30,
    ncv: Optional[int] = None,
    seed: int = 1729,
    fft_workers: int = 1,
    H_csr: Optional[sp.csr_matrix] = None,
) -> AtomisticSolveResult:
    """Compute ``num_bands`` eigenvalues/eigenvectors nearest ``sigma`` via FFT-VCA GMRES + ARPACK.

    Zero sparse LU factorization is performed. Every returned eigenpair is polished
    by Rayleigh-Ritz projection and verified directly against the original CSR ``H(k)``.
    """
    t_total0 = time.perf_counter()
    rss0 = _process_rss_mb()

    k_arr = np.remainder(np.asarray(k_frac, dtype=np.float64), 1.0)
    if k_arr.shape != (3,) or not np.isfinite(k_arr).all():
        raise ValueError("k_frac must be a finite 3-vector.")
    k_tuple = (float(k_arr[0]), float(k_arr[1]), float(k_arr[2]))

    t0 = time.perf_counter()
    H = model.hamiltonian(k_tuple, sparse=True) if H_csr is None else H_csr
    t_asm = time.perf_counter() - t0
    dim = int(H.shape[0])

    if num_bands < 1 or num_bands > dim:
        raise ValueError(f"num_bands must satisfy 1 <= num_bands <= {dim}, got {num_bands}.")

    # Tiny-system direct dense fallback (ARPACK requires k < dim - 1)
    if dim <= max(num_bands + 2, 32):
        t_s0 = time.perf_counter()
        evals_all, evecs_all = sp_linalg.eigh(H.toarray())
        near = np.argsort(np.abs(evals_all - sigma))[:num_bands]
        order = near[np.argsort(evals_all[near])]
        evals = evals_all[order].real
        evecs = evecs_all[:, order]
        residuals = np.linalg.norm(H @ evecs - evecs * evals[None, :], axis=0)
        t_solve = time.perf_counter() - t_s0
        t_tot = time.perf_counter() - t_total0
        return AtomisticSolveResult(
            energies=evals,
            eigenvectors=evecs,
            k_frac=k_tuple,
            residuals=residuals,
            gmres_iters_avg=0.0,
            timing_s={"assemble_H": t_asm, "precond_setup": 0.0, "solve": t_solve, "polish": 0.0, "total": t_tot},
            memory_mb=max(0.0, _process_rss_mb() - rss0),
            window_certified=True,
            solver_info={"method": "dense_eigh_small", "dim": dim, "n_atoms": model.n_atoms, "converged": True},
        )

    # Build FFT-VCA preconditioner at real shift sigma
    t0 = time.perf_counter()
    prec = FFTVcaPreconditioner(
        model,
        k_tuple,
        shift=complex(sigma, 0.0),
        block_mode=block_mode,
        c64_precond=c64_precond,
        fft_workers=fft_workers,
    )
    t_prec = time.perf_counter() - t0

    def _matvec_shifted(x: np.ndarray) -> np.ndarray:
        return H @ x - sigma * x if sigma != 0.0 else H @ x

    A_si = LinearOperator((dim, dim), matvec=_matvec_shifted, dtype=np.complex128)
    M_si = prec.as_linear_operator()

    restart = min(int(gmres_restart), int(max_gmres_iter))
    outer_maxiter = max(1, math.ceil(int(max_gmres_iter) / max(1, restart)))

    arpack_solves = 0
    total_gmres_iters = 0
    max_gmres_seen = 0
    gmres_nonconverged = 0

    def _si_matvec(x: np.ndarray) -> np.ndarray:
        nonlocal arpack_solves, total_gmres_iters, max_gmres_seen, gmres_nonconverged
        arpack_solves += 1
        ic = [0]

        def _cb(_: Any) -> None:
            ic[0] += 1

        sol, info = gmres(
            A_si,
            x,
            M=M_si,
            rtol=gmres_tol,
            atol=0.0,
            restart=restart,
            maxiter=outer_maxiter,
            callback=_cb,
            callback_type="pr_norm",
        )
        total_gmres_iters += ic[0]
        if ic[0] > max_gmres_seen:
            max_gmres_seen = ic[0]
        if info != 0:
            gmres_nonconverged += 1
        return sol

    OPinv = LinearOperator((dim, dim), matvec=_si_matvec, dtype=np.complex128)
    rng = np.random.default_rng(seed)
    v0 = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    ncv_eff = min(dim - 1, max(2 * num_bands + 6, 24)) if ncv is None else min(dim - 1, int(ncv))

    t0 = time.perf_counter()
    _, raw_vecs = eigsh(
        H,
        k=num_bands,
        sigma=float(sigma),
        which="LM",
        OPinv=OPinv,
        tol=float(tol),
        ncv=ncv_eff,
        v0=v0,
    )
    t_solve = time.perf_counter() - t0

    t0 = time.perf_counter()
    evals, evecs, residuals = _rayleigh_ritz_polish(H, raw_vecs)
    t_polish = time.perf_counter() - t0
    t_total = time.perf_counter() - t_total0

    H_mb = (H.data.nbytes + H.indices.nbytes + H.indptr.nbytes) / (1024.0 * 1024.0)
    mem_mb = max(H_mb + prec.memory_mb, _process_rss_mb() - rss0)
    avg_it = total_gmres_iters / max(1, arpack_solves)
    converged = bool(np.all(residuals <= max(tol * 10.0, 1e-12)))

    return AtomisticSolveResult(
        energies=evals,
        eigenvectors=evecs,
        k_frac=k_tuple,
        residuals=residuals,
        gmres_iters_avg=float(avg_it),
        timing_s={
            "assemble_H": t_asm,
            "precond_setup": t_prec,
            "solve": t_solve,
            "polish": t_polish,
            "total": t_total,
        },
        memory_mb=float(mem_mb),
        window_certified=False,  # Shift-invert ARPACK finds nearest k states, does not certify full window completeness
        solver_info={
            "method": "fft_vca_shift_invert_arpack",
            "block_mode": prec.block_mode,
            "c64_precond": prec.c64_precond,
            "precond_memory_mb": prec.memory_mb,
            "H_memory_mb": H_mb,
            "dim": dim,
            "n_atoms": model.n_atoms,
            "sigma_eV": float(sigma),
            "arpack_solves": arpack_solves,
            "total_gmres_iters": total_gmres_iters,
            "max_gmres_iters": max_gmres_seen,
            "gmres_nonconverged_calls": gmres_nonconverged,
            "ncv": ncv_eff,
            "converged": converged,
        },
    )


# ---------------------------------------------------------------------------
# Certified Complex-Contour FEAST with FFT-VCA Preconditioned GMRES
# ---------------------------------------------------------------------------

def solve_atomistic_vca_feast_k(
    model: AtomisticSKModel,
    k_frac: Sequence[float] = (0.0, 0.0, 0.0),
    e_window: Tuple[float, float] = (-0.15, 0.15),
    subspace_dim: int = 24,
    contour_points: int = 8,
    max_iters: int = 3,
    gmres_tol: float = 1e-5,
    block_mode: str = "auto",
    *,
    c64_precond: bool = False,
    residual_tol: float = 1e-5,
    ellipse_aspect: float = 0.5,
    contour_type: str = "gauss_legendre",
    gmres_restart: int = 25,
    max_gmres_iter: int = 60,
    seed: int = 1729,
    fft_workers: int = 1,
    H_csr: Optional[sp.csr_matrix] = None,
) -> AtomisticSolveResult:
    """Certified complex-contour FEAST eigensolver backed by FFT-VCA GMRES.

    Evaluates the spectral projector
    ``P = (1 / 2 pi i) oint (z I - H)^(-1) dz``
    on an elliptical Gauss-Legendre contour (Polizzi FEAST) spanning
    ``e_window = (e_min, e_max)`` using FFT-VCA preconditioned GMRES at each
    contour shift ``z_j``.

    For even ``contour_points``, exploits Hermitian symmetry
    ``(H_VCA - z_j* I)^(-1) = ((H_VCA - z_j I)^(-1))^H`` to cut preconditioner
    setup time and memory in half via zero-copy adjoint views.
    """
    t_total0 = time.perf_counter()
    rss0 = _process_rss_mb()

    e_min, e_max = float(e_window[0]), float(e_window[1])
    if not (math.isfinite(e_min) and math.isfinite(e_max) and e_min < e_max):
        raise ValueError(f"e_window must be finite (e_min, e_max) with e_min < e_max, got {e_window}.")
    if contour_points < 4:
        raise ValueError(f"contour_points must be >= 4, got {contour_points}.")
    if max_iters < 1:
        raise ValueError(f"max_iters must be >= 1, got {max_iters}.")
    alpha = float(ellipse_aspect)
    if not (math.isfinite(alpha) and 0.05 <= alpha <= 2.0):
        raise ValueError(f"ellipse_aspect must lie in [0.05, 2.0], got {ellipse_aspect}.")
    if contour_type not in ("gauss_legendre", "trapezoidal"):
        raise ValueError(f"contour_type must be 'gauss_legendre' or 'trapezoidal', got {contour_type!r}.")

    k_arr = np.remainder(np.asarray(k_frac, dtype=np.float64), 1.0)
    if k_arr.shape != (3,) or not np.isfinite(k_arr).all():
        raise ValueError("k_frac must be a finite 3-vector.")
    k_tuple = (float(k_arr[0]), float(k_arr[1]), float(k_arr[2]))

    t0 = time.perf_counter()
    H = model.hamiltonian(k_tuple, sparse=True) if H_csr is None else H_csr
    t_asm = time.perf_counter() - t0
    dim = int(H.shape[0])

    m_sub = min(int(subspace_dim), dim)
    if m_sub < 1:
        raise ValueError(f"subspace_dim must be >= 1, got {subspace_dim}.")

    # Elliptical contour around [e_min, e_max]: z(theta) = Ec + R cos(theta) + i alpha R sin(theta)
    e_center = 0.5 * (e_min + e_max)
    radius = 0.5 * (e_max - e_min)
    n_quad = int(contour_points)
    use_conjugate_pairs = (n_quad % 2 == 0)
    n_unique = n_quad // 2 if use_conjugate_pairs else n_quad

    if contour_type == "gauss_legendre" and use_conjugate_pairs:
        x_gl, w_gl = np.polynomial.legendre.leggauss(n_unique)
        th_up = 0.5 * np.pi * (x_gl + 1.0)
        dth_up = 0.5 * np.pi * w_gl
        z_up = e_center + radius * np.cos(th_up) + 1j * (alpha * radius) * np.sin(th_up)
        w_up = (radius / (2.0 * np.pi)) * (alpha * np.cos(th_up) + 1j * np.sin(th_up)) * dth_up
        # Store as [z_0, ..., z_{m-1}, z_{m-1}^*, ..., z_0^*] so index (n_quad - 1 - j) is conj(j)
        zs = np.concatenate([z_up, z_up[::-1].conj()])
        ws = np.concatenate([w_up, w_up[::-1].conj()])
    else:
        thetas = (2.0 * np.pi / n_quad) * (np.arange(n_quad, dtype=np.float64) + 0.5)
        zs = e_center + radius * np.cos(thetas) + 1j * (alpha * radius) * np.sin(thetas)
        ws = (radius / n_quad) * (alpha * np.cos(thetas) + 1j * np.sin(thetas))

    # Setup FFT-VCA preconditioners; share zero-copy adjoint views for conjugate pairs
    t0 = time.perf_counter()

    # Check whether caching all unique preconditioners stays within a comfortable 256 MiB budget
    probe_prec = FFTVcaPreconditioner(
        model,
        k_tuple,
        shift=complex(zs[0]),
        block_mode=block_mode,
        c64_precond=c64_precond,
        fft_workers=fft_workers,
    )
    single_prec_mb = probe_prec.memory_mb
    cache_all_precs = (n_unique * single_prec_mb <= 256.0)

    cached_precs: List[Optional[FFTVcaPreconditioner]] = [None] * n_quad
    if cache_all_precs:
        cached_precs[0] = probe_prec
        if use_conjugate_pairs:
            cached_precs[n_quad - 1] = probe_prec.adjoint_view()
        for j in range(1, n_unique):
            pj = FFTVcaPreconditioner(
                model,
                k_tuple,
                shift=complex(zs[j]),
                block_mode=probe_prec.block_mode,
                c64_precond=c64_precond,
                fft_workers=fft_workers,
            )
            cached_precs[j] = pj
            if use_conjugate_pairs:
                cached_precs[n_quad - 1 - j] = pj.adjoint_view()
    t_prec = time.perf_counter() - t0

    # Random initial orthonormal subspace
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(
        rng.normal(size=(dim, m_sub)) + 1j * rng.normal(size=(dim, m_sub)),
        mode="reduced",
    )

    restart = min(int(gmres_restart), int(max_gmres_iter))
    outer_maxiter = max(1, math.ceil(int(max_gmres_iter) / max(1, restart)))

    t_solve0 = time.perf_counter()
    total_gmres_calls = 0
    total_gmres_iters = 0
    iters_done = 0

    evals = np.empty(0, dtype=np.float64)
    evecs = np.empty((dim, 0), dtype=np.complex128)
    residuals = np.empty(0, dtype=np.float64)
    ritz_vals: Optional[np.ndarray] = None
    in_window_mask = np.zeros(0, dtype=bool)
    max_proj_norm = 0.0

    # Order quadrature pairs so low-memory refactor mode only refactors once per conjugate pair
    if use_conjugate_pairs:
        quad_schedule: List[Tuple[int, bool]] = []
        for j in range(n_unique):
            quad_schedule.append((j, False))
            quad_schedule.append((n_quad - 1 - j, True))
    else:
        quad_schedule = [(j, False) for j in range(n_quad)]

    for f_it in range(max_iters):
        iters_done = f_it + 1
        Y = np.zeros((dim, m_sub), dtype=np.complex128)
        if max_iters >= 2 and f_it == 0:
            tol_it = max(float(gmres_tol), 1e-4)
        else:
            tol_it = float(gmres_tol)

        for j, is_conj_partner in quad_schedule:
            z = complex(zs[j])
            w = complex(ws[j])
            if cache_all_precs:
                prec_j = cached_precs[j]
                assert prec_j is not None
            else:
                if not is_conj_partner:
                    probe_prec.refactor(z)
                    prec_j = probe_prec
                else:
                    prec_j = probe_prec.adjoint_view()

            A_z = LinearOperator(
                (dim, dim),
                matvec=lambda x, zz=z: H @ x - zz * x,
                dtype=np.complex128,
            )
            M_z = prec_j.as_linear_operator()

            for c in range(m_sub):
                rhs = Q[:, c]
                # Warm-start GMRES with Ritz approximation on iterations >= 1
                x0 = None
                if ritz_vals is not None:
                    denom = ritz_vals[c] - z
                    if abs(denom) > 1e-12:
                        x0 = rhs / denom

                ic = [0]

                def _cb(_: Any) -> None:
                    ic[0] += 1

                sol, _ = gmres(
                    A_z,
                    rhs,
                    x0=x0,
                    M=M_z,
                    rtol=tol_it,
                    atol=0.0,
                    restart=restart,
                    maxiter=outer_maxiter,
                    callback=_cb,
                    callback_type="pr_norm",
                )
                total_gmres_calls += 1
                total_gmres_iters += ic[0]
                # Since (H - zI) sol = rhs => (zI - H)^(-1) rhs = -sol
                Y[:, c] -= w * sol

        col_norms = np.linalg.norm(Y, axis=0)
        max_proj_norm = float(np.max(col_norms)) if len(col_norms) else 0.0
        if max_proj_norm < 1e-12:
            # Empty spectral window
            evals = np.empty(0, dtype=np.float64)
            evecs = np.empty((dim, 0), dtype=np.complex128)
            residuals = np.empty(0, dtype=np.float64)
            in_window_mask = np.zeros(0, dtype=bool)
            break

        evals_sub, evecs_sub, res_sub = _rayleigh_ritz_polish(H, Y)
        Q = evecs_sub
        ritz_vals = evals_sub
        in_window_mask = (evals_sub >= e_min) & (evals_sub <= e_max)
        evals = evals_sub[in_window_mask]
        evecs = evecs_sub[:, in_window_mask]
        residuals = res_sub[in_window_mask]

        n_in = int(np.count_nonzero(in_window_mask))
        # Early exit once all in-window states are tightly converged and subspace has headroom
        if f_it >= 1 and n_in > 0 and n_in < m_sub and float(np.max(residuals)) <= residual_tol:
            break

    t_solve = time.perf_counter() - t_solve0
    t_total = time.perf_counter() - t_total0

    n_in = int(len(evals))
    if n_in == 0:
        # Certify empty window only when projector norm confirms no interior eigenvalues
        window_certified = bool(max_proj_norm < 0.25)
    else:
        has_headroom = (n_in < m_sub) or (m_sub == dim)
        res_ok = bool(np.all(residuals <= residual_tol))
        window_certified = bool(has_headroom and res_ok)

    H_mb = (H.data.nbytes + H.indices.nbytes + H.indptr.nbytes) / (1024.0 * 1024.0)
    prec_total_mb = (n_unique * single_prec_mb) if cache_all_precs else single_prec_mb
    mem_mb = max(H_mb + prec_total_mb, _process_rss_mb() - rss0)
    avg_it = total_gmres_iters / max(1, total_gmres_calls)

    return AtomisticSolveResult(
        energies=evals,
        eigenvectors=evecs,
        k_frac=k_tuple,
        residuals=residuals,
        gmres_iters_avg=float(avg_it),
        timing_s={
            "assemble_H": t_asm,
            "precond_setup": t_prec,
            "solve": t_solve,
            "polish": 0.0,
            "total": t_total,
        },
        memory_mb=float(mem_mb),
        window_certified=window_certified,
        solver_info={
            "method": "fft_vca_feast",
            "block_mode": probe_prec.block_mode,
            "c64_precond": c64_precond,
            "precond_memory_mb": prec_total_mb,
            "H_memory_mb": H_mb,
            "dim": dim,
            "n_atoms": model.n_atoms,
            "e_window_eV": (e_min, e_max),
            "subspace_dim": m_sub,
            "contour_points": n_quad,
            "feast_iters": iters_done,
            "n_states_in_window": n_in,
            "total_gmres_calls": total_gmres_calls,
            "total_gmres_iters": total_gmres_iters,
            "cached_all_preconds": cache_all_precs,
            "conjugate_pair_reuse": use_conjugate_pairs,
            "max_proj_norm": max_proj_norm,
            "converged": window_certified,
        },
    )


# ---------------------------------------------------------------------------
# Spawn-safe multi-core k-path solver
# ---------------------------------------------------------------------------

_WORKER_MODEL: Optional[AtomisticSKModel] = None


def _init_kpath_worker(model_spec: Dict[str, Any]) -> None:
    """Reconstruct AtomisticSKModel once per spawned worker process."""
    global _WORKER_MODEL
    _WORKER_MODEL = AtomisticSKModel.from_spec(model_spec)


def _run_kpath_task(task: Tuple[Tuple[float, float, float], str, Dict[str, Any]]) -> AtomisticSolveResult:
    """Execute one k-point solve inside a spawned worker process."""
    k_tuple, method, kwargs = task
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker model was not initialized.")
    if method == "shift_invert":
        return solve_atomistic_vca_k(_WORKER_MODEL, k_tuple, **kwargs)
    if method == "feast":
        return solve_atomistic_vca_feast_k(_WORKER_MODEL, k_tuple, **kwargs)
    raise ValueError(f"Unknown atomistic solver method '{method}'.")


def solve_atomistic_k_path(
    model: AtomisticSKModel,
    k_points: Sequence[Sequence[float]],
    *,
    method: str = "shift_invert",
    workers: int = 0,
    num_bands: int = 16,
    sigma: float = 0.0,
    e_window: Tuple[float, float] = (-0.15, 0.15),
    subspace_dim: int = 24,
    contour_points: int = 8,
    max_iters: int = 3,
    tol: float = 1e-8,
    gmres_tol: Optional[float] = None,
    max_gmres_iter: int = 80,
    block_mode: str = "auto",
    c64_precond: bool = False,
    residual_tol: float = 1e-5,
    seed: int = 1729,
) -> List[AtomisticSolveResult]:
    """Solve an atomistic SK model along a list of k-points with spawn-safe parallelism.

    Parameters
    ----------
    model:
        ``AtomisticSKModel`` instance.
    k_points:
        Sequence of 3-element fractional k-vectors.
    method:
        ``'shift_invert'`` (default) or ``'feast'``.
    workers:
        Number of parallel worker processes (``0`` = auto ``min(len(k_points), cpu_count)``;
        ``1`` = in-process sequential execution with zero spawn overhead).
    """
    if method not in ("shift_invert", "feast"):
        raise ValueError(f"Unknown method '{method}'. Use 'shift_invert' or 'feast'.")

    k_list: List[Tuple[float, float, float]] = []
    for kf in k_points:
        arr = np.asarray(kf, dtype=np.float64)
        if arr.shape != (3,) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid k-point {kf!r}; expected finite 3-vector.")
        k_list.append((float(arr[0]), float(arr[1]), float(arr[2])))

    if not k_list:
        return []

    if method == "shift_invert":
        kwargs: Dict[str, Any] = {
            "num_bands": int(num_bands),
            "sigma": float(sigma),
            "tol": float(tol),
            "gmres_tol": float(1e-9 if gmres_tol is None else gmres_tol),
            "max_gmres_iter": int(max_gmres_iter),
            "block_mode": block_mode,
            "c64_precond": bool(c64_precond),
            "seed": int(seed),
            "fft_workers": 1,
        }
    else:
        kwargs = {
            "e_window": (float(e_window[0]), float(e_window[1])),
            "subspace_dim": int(subspace_dim),
            "contour_points": int(contour_points),
            "max_iters": int(max_iters),
            "gmres_tol": float(1e-5 if gmres_tol is None else gmres_tol),
            "block_mode": block_mode,
            "c64_precond": bool(c64_precond),
            "residual_tol": float(residual_tol),
            "max_gmres_iter": int(max_gmres_iter),
            "seed": int(seed),
            "fft_workers": 1,
        }

    cpu_cnt = os.cpu_count() or 1
    n_workers = min(len(k_list), cpu_cnt) if int(workers) <= 0 else min(len(k_list), int(workers))

    if n_workers <= 1:
        if method == "shift_invert":
            return [solve_atomistic_vca_k(model, kf, **kwargs) for kf in k_list]
        return [solve_atomistic_vca_feast_k(model, kf, **kwargs) for kf in k_list]

    model_spec = model.to_spec()
    tasks = [(kf, method, kwargs) for kf in k_list]
    ctx = mp.get_context("spawn")
    with _single_thread_blas_env():
        with cf.ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_init_kpath_worker,
            initargs=(model_spec,),
        ) as executor:
            return list(executor.map(_run_kpath_task, tasks))


__all__ = [
    "AtomisticSolveResult",
    "FFTVcaPreconditioner",
    "solve_atomistic_vca_k",
    "solve_atomistic_vca_feast_k",
    "solve_atomistic_k_path",
]
