"""Overlapping Periodic Wannier-Patch Projector & Local Cluster Schur Downfolding.

Implements the Track B1 amortized multiscale downfolding engine for spinor
colloidal quantum dot (CQD) superlattices with exact time-reversal symmetry
``T = (I kron (-i sigma_y)) K`` in ``kane3d`` alternating-spin ordering
``(atom, orbital, spin)`` with ``spin = [up, down]``.

Core components
---------------
- Exact Kramers / time-reversal algebra (``apply_time_reversal``,
  ``trs_conjugate_operator``, ``symmetrize_hermitian_trs``, ``wigner_d_half``).
- ``kramers_paired_svd``: Symplectic (Kramers-paired) SVD extracting ``m``
  (even) strictly Kramers-paired local Wannier-patch modes
  ``Phi_p = [phi_1, T phi_1, ..., phi_{m/2}, T phi_{m/2}]`` satisfying
  ``Phi_p^H Phi_p = I_m`` and ``T Phi_p = Phi_p J_m`` to ``<1e-14``.
- ``check_cut_bond_boundary_weight``: Loop-2 disjoint cut-bond falsification
  guard rejecting severed-neck core-only projections when ``cut_bond_weight > 0.05``.
- ``schur_downfold_cluster``: Exact O(N_QD)-parallel local cluster Schur-complement
  downfolding with Löwdin wave-function renormalization ``Z^{1/2}`` applied
  consistently to both ``H_eff`` and ``v_eff = Z^{1/2} P^H v P Z^{1/2}``, with
  raw TRS assertion (``<1e-12``) prior to exact Hermiticity + TRS symmetrization.
- ``WannierPatchSuperlattice``: High-throughput vectorized BSR->CSR block
  Hamiltonian and velocity assembler scaling to 10,000+ QDs (D_eff >= 1.6e5).
- Spinor 4-band inverted CQD chain/grid testbench AND real 3D atomistic
  ``AtomisticSKModel`` (``sp3s*+SOC`` HgTe/CdTe) necked-dimer/chain builder.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg
from scipy import sparse as sp
from scipy.sparse.linalg import eigsh, splu, spsolve

from kane3d.hamiltonians.atomistic_sk import (
    HALASZ_BALENTS_2012_SP3S_STAR,
    PAULI_MATRICES,
    AtomisticSKModel,
    AtomisticSupercell,
    ZincblendeSKParams,
    build_zincblende_supercell,
)
from kane3d.hamiltonians.layer0_symmetry import (
    wigner_d_bond_frame_batched,
)

_SIGMA_X, _SIGMA_Y, _SIGMA_Z = PAULI_MATRICES
_I2: np.ndarray = np.eye(2, dtype=np.complex128)
_J2: np.ndarray = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)  # -i * sigma_y


# ---------------------------------------------------------------------------
# Time-reversal symmetry (T = (I kron (-i sigma_y)) K) & SU(2) primitives
# ---------------------------------------------------------------------------

def symplectic_j_matrix(dim: int) -> np.ndarray:
    """Return canonical real symplectic TRS matrix ``J_m = I_{m/2} kron (-i sigma_y)``."""
    m = int(dim)
    if m <= 0 or (m % 2) != 0:
        raise ValueError(f"Spinor dimension must be a positive even integer, got {dim}.")
    return np.kron(np.eye(m // 2, dtype=np.float64), _J2)


def apply_time_reversal(arr: np.ndarray) -> np.ndarray:
    """Apply anti-unitary time-reversal ``T = (I kron (-i sigma_y)) K`` along axis 0.

    Follows ``kane3d`` alternating ``[up, down]`` spinor ordering along axis 0:
    ``(T v)[2k] = -conj(v[2k + 1])``, ``(T v)[2k + 1] = +conj(v[2k])``.
    Satisfies ``T^2 = -I`` identically.
    """
    a = np.asarray(arr, dtype=np.complex128)
    if a.ndim < 1 or a.shape[0] == 0 or (a.shape[0] % 2) != 0:
        raise ValueError(f"Axis 0 must have positive even spinor dimension, got shape {a.shape}.")
    reshaped = a.reshape(a.shape[0] // 2, 2, *a.shape[1:])
    out = np.empty_like(reshaped)
    out[:, 0, ...] = -np.conj(reshaped[:, 1, ...])
    out[:, 1, ...] = np.conj(reshaped[:, 0, ...])
    return out.reshape(a.shape)


def _sparse_ut_matrix(dim: int) -> sp.csr_matrix:
    """Build ultra-sparse CSR representation of ``U_T = I_{dim/2} kron (-i sigma_y)``."""
    d = int(dim)
    if d <= 0 or (d % 2) != 0:
        raise ValueError(f"Spinor dimension must be a positive even integer, got {dim}.")
    rows = np.arange(d, dtype=np.int32)
    cols = rows ^ 1
    vals = np.where((rows & 1) == 0, -1.0, 1.0)
    return sp.csr_matrix((vals, (rows, cols)), shape=(d, d), dtype=np.float64)


def trs_conjugate_operator(H: Union[np.ndarray, sp.spmatrix]) -> Union[np.ndarray, sp.csr_matrix]:
    """Compute exact ``T H T^{-1} = U_T H^* U_T^H`` for dense or sparse operators.

    On each 2x2 spinor block ``[[a, b], [c, d]]``, maps to ``[[d^*, -c^*], [-b^*, a^*]]``.
    """
    if sp.issparse(H):
        d0, d1 = H.shape
        if d0 != d1 or d0 == 0 or (d0 % 2) != 0:
            raise ValueError(f"Operator must be square with positive even spinor dim, got {H.shape}.")
        U_T = _sparse_ut_matrix(d0)
        out = (U_T @ H.tocsr().conj() @ U_T.T).tocsr()
        out.sort_indices()
        return out

    arr = np.asarray(H, dtype=np.complex128)
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2] or (arr.shape[-1] % 2) != 0:
        raise ValueError(f"Dense operator must have square even trailing shape, got {arr.shape}.")
    lead = arr.shape[:-2]
    n_pairs = arr.shape[-1] // 2
    blk = arr.reshape(*lead, n_pairs, 2, n_pairs, 2)
    out = np.empty_like(blk)
    out[..., :, 0, :, 0] = np.conj(blk[..., :, 1, :, 1])
    out[..., :, 0, :, 1] = -np.conj(blk[..., :, 1, :, 0])
    out[..., :, 1, :, 0] = -np.conj(blk[..., :, 0, :, 1])
    out[..., :, 1, :, 1] = np.conj(blk[..., :, 0, :, 0])
    return out.reshape(arr.shape)


def hermiticity_error(H: Union[np.ndarray, sp.spmatrix], *, metric: str = "max") -> float:
    """Measure Hermiticity deviation ``||H - H^H||`` (``'max'`` or ``'fro'``)."""
    if sp.issparse(H):
        diff = (H - H.conj().T).tocsr()
        diff.eliminate_zeros()
        if diff.nnz == 0:
            return 0.0
        if metric == "max":
            return float(np.max(np.abs(diff.data)))
        if metric == "fro":
            return float(np.linalg.norm(diff.data))
        raise ValueError(f"Unsupported metric '{metric}'. Use 'max' or 'fro'.")
    arr = np.asarray(H, dtype=np.complex128)
    diff = arr - arr.conj().swapaxes(-1, -2)
    if metric == "max":
        return float(np.max(np.abs(diff))) if diff.size else 0.0
    if metric == "fro":
        return float(np.linalg.norm(diff))
    raise ValueError(f"Unsupported metric '{metric}'. Use 'max' or 'fro'.")


def trs_error(
    H: Union[np.ndarray, sp.spmatrix],
    *,
    parity: int = 1,
    metric: str = "max",
) -> float:
    """Measure time-reversal deviation ``||H - parity * T H T^{-1}||``.

    Use ``parity=+1`` for Hamiltonians (TRS-even) and ``parity=-1`` for velocity
    operators ``v = (i/hbar)[H, r]`` (TRS-odd).
    """
    if parity not in (-1, 1):
        raise ValueError(f"parity must be +1 or -1, got {parity}.")
    H_trs = trs_conjugate_operator(H)
    if sp.issparse(H):
        diff = (H - H_trs) if parity == 1 else (H + H_trs)
        diff = diff.tocsr()
        diff.eliminate_zeros()
        if diff.nnz == 0:
            return 0.0
        if metric == "max":
            return float(np.max(np.abs(diff.data)))
        if metric == "fro":
            return float(np.linalg.norm(diff.data))
        raise ValueError(f"Unsupported metric '{metric}'. Use 'max' or 'fro'.")
    arr = np.asarray(H, dtype=np.complex128)
    diff = (arr - H_trs) if parity == 1 else (arr + H_trs)
    if metric == "max":
        return float(np.max(np.abs(diff))) if diff.size else 0.0
    if metric == "fro":
        return float(np.linalg.norm(diff))
    raise ValueError(f"Unsupported metric '{metric}'. Use 'max' or 'fro'.")


def symmetrize_hermitian_trs(
    H: Union[np.ndarray, sp.spmatrix],
    *,
    parity: int = 1,
) -> Union[np.ndarray, sp.csr_matrix]:
    """Project operator onto exact Hermitian + TRS-even (``+1``) or TRS-odd (``-1``) subspace."""
    if parity not in (-1, 1):
        raise ValueError(f"parity must be +1 or -1, got {parity}.")
    if sp.issparse(H):
        H_h = 0.5 * (H.tocsr() + H.tocsr().conj().T)
        H_t = trs_conjugate_operator(H_h)
        out = 0.5 * (H_h + (H_t if parity == 1 else -H_t))
        out = out.tocsr()
        out.sort_indices()
        return out
    arr = np.asarray(H, dtype=np.complex128)
    H_h = 0.5 * (arr + arr.conj().swapaxes(-1, -2))
    H_t = trs_conjugate_operator(H_h)
    return 0.5 * (H_h + (H_t if parity == 1 else -H_t))


def kramers_splitting(evals: np.ndarray) -> float:
    """Maximum Kramers-pair splitting ``max_j |E_{2j+1} - E_{2j}|`` for sorted even-length eigenvalues."""
    ev = np.sort(np.asarray(evals, dtype=np.float64).ravel())
    if ev.size == 0 or (ev.size % 2) != 0:
        raise ValueError(f"Expected non-empty even-length eigenvalue array, got length {ev.size}.")
    return float(np.max(np.abs(ev[1::2] - ev[0::2])))


def wigner_d_half(theta_vec: Sequence[float] | np.ndarray, n_pairs: int = 1) -> np.ndarray:
    """Exact ``SU(2)`` Wigner ``D^{(1/2)}`` spinor rotation ``I_{n_pairs} kron exp(-i theta·sigma / 2)``.

    Commutes identically with ``T = (I kron (-i sigma_y)) K`` for every 3D axis-angle vector.
    """
    th = np.asarray(theta_vec, dtype=np.float64).ravel()
    if th.size == 1:
        th = np.array([0.0, 0.0, float(th[0])], dtype=np.float64)
    elif th.size != 3:
        raise ValueError(f"theta_vec must have length 1 or 3, got shape {th.shape}.")
    ang = float(np.linalg.norm(th))
    if ang < 1e-14:
        u = _I2.copy()
    else:
        nx, ny, nz = th / ang
        c = math.cos(0.5 * ang)
        s = math.sin(0.5 * ang)
        u = c * _I2 - 1j * s * (nx * _SIGMA_X + ny * _SIGMA_Y + nz * _SIGMA_Z)
    if n_pairs == 1:
        return u
    return np.kron(np.eye(int(n_pairs), dtype=np.complex128), u)


def wigner_d_half_batched(theta_vecs: np.ndarray) -> np.ndarray:
    """Vectorized batched ``SU(2)`` Wigner ``D^{(1/2)}`` matrices of shape ``(B, 2, 2)``.

    Accepts shape ``(B, 3)`` (3D axis-angle vectors) or ``(B,)`` / ``(B, 1)`` (z-axis tilt).
    """
    th = np.asarray(theta_vecs, dtype=np.float64)
    if th.ndim == 1:
        th3 = np.zeros((th.shape[0], 3), dtype=np.float64)
        th3[:, 2] = th
    elif th.ndim == 2 and th.shape[1] == 1:
        th3 = np.zeros((th.shape[0], 3), dtype=np.float64)
        th3[:, 2] = th[:, 0]
    elif th.ndim == 2 and th.shape[1] == 3:
        th3 = th
    else:
        raise ValueError(f"Expected theta_vecs of shape (B,), (B, 1), or (B, 3), got {th.shape}.")

    B = th3.shape[0]
    ang = np.linalg.norm(th3, axis=1)
    half_ang = 0.5 * ang
    c = np.cos(half_ang)
    # sinc(x) = sin(x)/x, numerically exact near ang -> 0
    sinc_half = np.where(ang > 1e-8, np.sin(half_ang) / np.where(ang > 1e-8, ang, 1.0), 0.5 - (ang * ang) / 48.0)
    sx_c = sinc_half * th3[:, 0]
    sy_c = sinc_half * th3[:, 1]
    sz_c = sinc_half * th3[:, 2]

    out = np.empty((B, 2, 2), dtype=np.complex128)
    out[:, 0, 0] = c - 1j * sz_c
    out[:, 0, 1] = -sy_c - 1j * sx_c
    out[:, 1, 0] = sy_c - 1j * sx_c
    out[:, 1, 1] = c + 1j * sz_c
    return out


def safe_eigsh_kramers(
    H: sp.spmatrix,
    k: int,
    sigma: float,
    *,
    tol: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Shift-invert ``eigsh`` with QR + Rayleigh-Ritz re-orthonormalization.

    SciPy ARPACK can lose orthogonality within degenerate Kramers pairs during
    shift-invert complex Hermitian solves; this Rayleigh-Ritz post-pass restores
    ``<1e-15`` orthonormality and exact Kramers degeneracy.
    """
    evals, evecs = eigsh(H, k=int(k), sigma=float(sigma), which="LM", tol=tol)
    Q, _ = np.linalg.qr(evecs, mode="reduced")
    H_sub = Q.conj().T @ (H @ Q)
    H_sub = 0.5 * (H_sub + H_sub.conj().T)
    ev, U = linalg.eigh(H_sub)
    order = np.argsort(ev)
    return ev[order], (Q @ U)[:, order]


# ---------------------------------------------------------------------------
# Kramers-Paired SVD & Overlapping Patch Orthonormalization
# ---------------------------------------------------------------------------

def _validate_spinor_patch_indices(patch_indices: Sequence[int] | np.ndarray, dim_total: int) -> np.ndarray:
    idx = np.asarray(patch_indices, dtype=np.int64).ravel()
    if idx.size == 0 or (idx.size % 2) != 0:
        raise ValueError(f"patch_indices must have positive even length, got {idx.size}.")
    if np.any(idx < 0) or np.any(idx >= dim_total):
        raise ValueError(f"patch_indices out of bounds for Hilbert dimension {dim_total}.")
    if len(np.unique(idx)) != idx.size:
        raise ValueError("patch_indices must not contain duplicate indices.")
    if not (np.all((idx[0::2] % 2) == 0) and np.all(idx[1::2] == idx[0::2] + 1)):
        raise ValueError(
            "patch_indices must consist of adjacent [up, down] spinor pairs (2k, 2k+1) "
            "matching kane3d spinor ordering."
        )
    return idx


def kramers_paired_svd(
    psi_active: np.ndarray,
    patch_indices: Sequence[int] | np.ndarray,
    n_modes: int,
    *,
    weights: Optional[np.ndarray] = None,
    return_diagnostics: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Extract ``n_modes`` (even) strictly Kramers-paired local Wannier-patch modes.

    Given active miniband eigenstates ``psi_active`` (shape ``(D, N_s)``, typically
    from a periodic 2-dot necked reference cell) and spinor-paired ``patch_indices``
    of length ``D_p``, extracts:

        ``Phi_p = [phi_1, T phi_1, ..., phi_{m/2}, T phi_{m/2}]``

    using TRS-symmetrized SVD and two-pass reorthogonalized symplectic Gram-Schmidt
    so that:
    - ``||Phi_p^H Phi_p - I_m||_max < 1e-14``
    - ``||T Phi_p - Phi_p J_m||_max < 1e-14`` (exact to machine precision).
    """
    psi = np.asarray(psi_active, dtype=np.complex128)
    if psi.ndim != 2 or (psi.shape[0] % 2) != 0:
        raise ValueError(f"psi_active must be 2D with even spinor axis 0, got shape {psi.shape}.")
    m = int(n_modes)
    if m <= 0 or (m % 2) != 0:
        raise ValueError(f"n_modes must be a positive even integer, got {n_modes}.")
    idx = _validate_spinor_patch_indices(patch_indices, psi.shape[0])
    d_p = idx.size
    if m > d_p:
        raise ValueError(f"n_modes={m} exceeds patch Hilbert dimension D_p={d_p}.")

    X = psi[idx, :]
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        if w_arr.size == d_p // 2:
            w_arr = np.repeat(w_arr, 2)
        elif w_arr.size != d_p:
            raise ValueError(f"weights length {w_arr.size} incompatible with D_p={d_p}.")
        if np.any(w_arr < 0.0) or not np.allclose(w_arr[0::2], w_arr[1::2], atol=1e-14):
            raise ValueError("weights must be real non-negative and spin-independent (equal on spin pairs).")
        X = w_arr[:, None] * X

    # TRS-symmetrized snapshot matrix ensures singular subspaces are strictly T-invariant
    X_sym = np.hstack([X, apply_time_reversal(X)])
    U, svals, _ = np.linalg.svd(X_sym, full_matrices=False)

    n_pairs = m // 2
    cols: List[np.ndarray] = []
    pair_svals: List[float] = []

    def _try_accept_candidate(vec: np.ndarray, sv: float, tol: float = 1e-7) -> bool:
        w = vec.astype(np.complex128, copy=True)
        if cols:
            Q = np.column_stack(cols)
            # Two-pass Modified Gram-Schmidt for <1e-15 orthonormality
            w = w - Q @ (Q.conj().T @ w)
            w = w - Q @ (Q.conj().T @ w)
        nrm = float(np.linalg.norm(w))
        if nrm <= tol:
            return False
        phi = w / nrm
        # Exact Kramers partner is automatically orthogonal to phi and to all previous T-invariant pairs
        t_phi = apply_time_reversal(phi)
        cols.append(phi)
        cols.append(t_phi)
        pair_svals.append(float(sv))
        return True

    for k in range(U.shape[1]):
        if len(pair_svals) >= n_pairs:
            break
        if svals[k] <= 1e-12:
            break
        _try_accept_candidate(U[:, k], float(svals[k]))

    # Deterministic symplectic completion if snapshot matrix had rank < n_modes
    if len(pair_svals) < n_pairs:
        for basis_pair in range(d_p // 2):
            if len(pair_svals) >= n_pairs:
                break
            e_vec = np.zeros(d_p, dtype=np.complex128)
            e_vec[2 * basis_pair] = 1.0
            _try_accept_candidate(e_vec, 0.0, tol=1e-10)

    if len(cols) != m:
        raise RuntimeError(f"Failed to extract {m} Kramers-paired modes (got {len(cols)}).")

    Phi_p = np.column_stack(cols)
    J_m = symplectic_j_matrix(m)
    ortho_err = float(np.max(np.abs(Phi_p.conj().T @ Phi_p - np.eye(m, dtype=np.complex128))))
    trs_pair_err = float(np.max(np.abs(apply_time_reversal(Phi_p) - Phi_p @ J_m)))
    if ortho_err > 1e-13 or trs_pair_err > 1e-13:
        raise RuntimeError(
            f"kramers_paired_svd precision violation: ortho_err={ortho_err:.2e}, trs_pair_err={trs_pair_err:.2e}."
        )

    if not return_diagnostics:
        return Phi_p

    total_energy = float(np.sum(svals * svals))
    captured = float(2.0 * np.sum(np.square(pair_svals)))
    diag: Dict[str, Any] = {
        "orthonormality_err": ortho_err,
        "trs_pairing_err": trs_pair_err,
        "pair_singular_values": np.asarray(pair_svals, dtype=np.float64),
        "captured_weight": captured / max(total_energy, 1e-30),
    }
    return Phi_p, diag


def orthonormalize_overlapping_patches(
    patch_modes: Sequence[np.ndarray],
    patch_indices_list: Sequence[Sequence[int] | np.ndarray],
    dim: int,
    *,
    min_eig_tol: float = 1e-6,
    return_diagnostics: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Embed overlapping Kramers-paired patches into a cluster and apply Löwdin ``B S^{-1/2}``.

    Because the overlap matrix ``S = B^H B`` is Hermitian positive definite and TRS-even,
    its symmetric inverse square root ``S^{-1/2}`` preserves exact Kramers pairing
    ``T P = P J_M`` while treating all overlapping dots symmetrically.
    """
    if len(patch_modes) != len(patch_indices_list) or len(patch_modes) == 0:
        raise ValueError("patch_modes and patch_indices_list must be non-empty and have equal length.")
    d = int(dim)
    if d <= 0 or (d % 2) != 0:
        raise ValueError(f"Cluster dimension must be positive even, got {dim}.")

    total_m = sum(int(phi.shape[1]) for phi in patch_modes)
    B = np.zeros((d, total_m), dtype=np.complex128)
    col = 0
    for phi, p_idx in zip(patch_modes, patch_indices_list):
        phi_arr = np.asarray(phi, dtype=np.complex128)
        idx = _validate_spinor_patch_indices(p_idx, d)
        if phi_arr.shape[0] != idx.size or (phi_arr.shape[1] % 2) != 0:
            raise ValueError(
                f"Patch mode shape {phi_arr.shape} incompatible with patch index length {idx.size}."
            )
        m_p = phi_arr.shape[1]
        B[idx, col : col + m_p] = phi_arr
        col += m_p

    S = B.conj().T @ B
    S = symmetrize_hermitian_trs(S, parity=1)
    ev, V = linalg.eigh(S)
    min_ev = float(ev[0])
    max_ev = float(ev[-1])
    if min_ev <= min_eig_tol:
        raise ValueError(
            f"Overlapping patch basis is nearly linearly dependent: min_eig(S)={min_ev:.3e} <= {min_eig_tol:.3e}."
        )
    S_inv_sqrt = (V * (1.0 / np.sqrt(ev))) @ V.conj().T
    S_inv_sqrt = symmetrize_hermitian_trs(S_inv_sqrt, parity=1)
    P = B @ S_inv_sqrt

    J_tot = symplectic_j_matrix(total_m)
    ortho_err = float(np.max(np.abs(P.conj().T @ P - np.eye(total_m, dtype=np.complex128))))
    trs_err_p = float(np.max(np.abs(apply_time_reversal(P) - P @ J_tot)))
    if ortho_err > 1e-12 or trs_err_p > 1e-12:
        raise RuntimeError(
            f"Löwdin orthonormalization precision failure: ortho_err={ortho_err:.2e}, trs_err={trs_err_p:.2e}."
        )

    if not return_diagnostics:
        return P
    return P, {
        "min_overlap_eig": min_ev,
        "max_overlap_eig": max_ev,
        "condition_number": max_ev / min_ev,
        "orthonormality_err": ortho_err,
        "trs_pairing_err": trs_err_p,
    }


# ---------------------------------------------------------------------------
# Loop-2 Disjoint Cut-Bond Falsification Guard
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CutBondCheckResult:
    """Result of the Loop-2 cut-bond boundary weight falsification guard."""

    cut_bond_weight: float
    threshold: float
    rejected: bool
    n_cut_bonds: int
    n_uncovered_dofs: int
    active_boundary_weight: float
    hopping_leakage_fraction: float
    message: str


def check_cut_bond_boundary_weight(
    H_full: Union[np.ndarray, sp.spmatrix],
    psi_active: np.ndarray,
    patch_indices_list: Sequence[Sequence[int] | np.ndarray],
    *,
    threshold: float = 0.05,
    raise_on_reject: bool = True,
    bond_tol: float = 1e-12,
) -> CutBondCheckResult:
    """Measure active state & hopping leakage across severed inter-patch boundaries.

    A nonzero off-diagonal coupling ``H_full[i, j]`` is a *cut bond* if NO patch
    ``Omega_p`` in ``patch_indices_list`` contains both ``i`` and ``j``.
    Any DOF not covered by any patch is also counted in the severed boundary set.

    - Disjoint core-only or cut-neck partitions sever covalent neck bonds and
      produce ``cut_bond_weight >> 0.05``, triggering hard rejection.
    - Overlapping Wannier patches covering all covalent necks leave zero cut
      bonds (``cut_bond_weight == 0.0 <= 0.05``).
    """
    psi = np.asarray(psi_active, dtype=np.complex128)
    if psi.ndim == 1:
        psi = psi[:, None]
    D = int(H_full.shape[0])
    if H_full.shape != (D, D) or psi.shape[0] != D:
        raise ValueError(f"Shape mismatch: H_full={H_full.shape}, psi_active={psi.shape}.")

    # Normalize single patch input into list-of-patches
    if len(patch_indices_list) > 0 and isinstance(patch_indices_list[0], (int, np.integer)):
        patches = [np.asarray(patch_indices_list, dtype=np.int64).ravel()]
    else:
        patches = [np.asarray(p, dtype=np.int64).ravel() for p in patch_indices_list]
    if len(patches) == 0:
        raise ValueError("patch_indices_list must contain at least one patch.")

    n_patches = len(patches)
    inc_rows: List[np.ndarray] = []
    inc_cols: List[np.ndarray] = []
    covered = np.zeros(D, dtype=bool)
    for p_id, p_idx in enumerate(patches):
        if p_idx.size == 0:
            continue
        if np.any(p_idx < 0) or np.any(p_idx >= D):
            raise ValueError(f"Patch {p_id} has indices out of range [0, {D}).")
        covered[p_idx] = True
        inc_rows.append(p_idx)
        inc_cols.append(np.full(p_idx.size, p_id, dtype=np.int64))

    if inc_rows:
        r_inc = np.concatenate(inc_rows)
        c_inc = np.concatenate(inc_cols)
        M_inc = sp.csr_matrix(
            (np.ones(r_inc.size, dtype=np.int8), (r_inc, c_inc)),
            shape=(D, n_patches),
        )
    else:
        M_inc = sp.csr_matrix((D, n_patches), dtype=np.int8)

    # Extract nonzero off-diagonal entries of H_full
    H_coo = H_full.tocoo() if sp.issparse(H_full) else sp.coo_matrix(np.asarray(H_full, dtype=np.complex128))
    off_mask = (H_coo.row != H_coo.col) & (np.abs(H_coo.data) > bond_tol)
    r_off = H_coo.row[off_mask]
    c_off = H_coo.col[off_mask]
    v_off = H_coo.data[off_mask]

    if r_off.size > 0:
        # Bond (i, j) is intact iff rows i and j of M_inc share at least one patch column
        shared = np.asarray(M_inc[r_off].multiply(M_inc[c_off]).sum(axis=1)).ravel()
        cut_mask = shared == 0
    else:
        cut_mask = np.zeros(0, dtype=bool)

    r_cut = r_off[cut_mask]
    c_cut = c_off[cut_mask]
    v_cut = v_off[cut_mask]
    n_cut_bonds = int(np.count_nonzero(r_cut < c_cut))

    # Boundary DOF set: uncovered DOFs U endpoints of cut bonds
    boundary_mask = ~covered
    if r_cut.size > 0:
        boundary_mask[r_cut] = True
        boundary_mask[c_cut] = True
    n_uncovered = int(np.count_nonzero(~covered))

    # Active wavefunction weight on boundary DOFs (normalized per eigenstate)
    col_norms2 = np.sum(np.abs(psi) ** 2, axis=0)
    col_norms2 = np.where(col_norms2 > 1e-30, col_norms2, 1.0)
    w_dof = np.mean((np.abs(psi) ** 2) / col_norms2[None, :], axis=1)
    active_boundary_weight = float(np.sum(w_dof[boundary_mask]))

    # Fractional cut-bond hopping leakage ||H_cut Psi||_F / ||H_offdiag Psi||_F
    H_off = sp.csr_matrix((v_off, (r_off, c_off)), shape=(D, D), dtype=np.complex128)
    off_norm = float(np.linalg.norm(H_off @ psi, ord="fro"))
    if r_cut.size > 0 and off_norm > 1e-30:
        H_cut = sp.csr_matrix((v_cut, (r_cut, c_cut)), shape=(D, D), dtype=np.complex128)
        cut_norm = float(np.linalg.norm(H_cut @ psi, ord="fro"))
        hopping_leakage = cut_norm / off_norm
    else:
        hopping_leakage = 0.0

    cut_bond_weight = max(active_boundary_weight, hopping_leakage)
    rejected = bool(cut_bond_weight > float(threshold))

    msg = (
        f"Loop-2 cut-bond guard {'REJECTED' if rejected else 'PASSED'}: "
        f"cut_bond_weight={cut_bond_weight:.4f} (threshold={threshold:.4f}, "
        f"active_boundary_weight={active_boundary_weight:.4f}, "
        f"hopping_leakage={hopping_leakage:.4f}, n_cut_bonds={n_cut_bonds}, "
        f"n_uncovered_dofs={n_uncovered})."
    )
    res = CutBondCheckResult(
        cut_bond_weight=cut_bond_weight,
        threshold=float(threshold),
        rejected=rejected,
        n_cut_bonds=n_cut_bonds,
        n_uncovered_dofs=n_uncovered,
        active_boundary_weight=active_boundary_weight,
        hopping_leakage_fraction=hopping_leakage,
        message=msg,
    )
    if rejected and raise_on_reject:
        raise ValueError(msg)
    return res


# ---------------------------------------------------------------------------
# Local Cluster Schur-Complement Downfolding
# ---------------------------------------------------------------------------

@dataclass
class SchurDownfoldResult:
    """Outputs and symmetry diagnostics from ``schur_downfold_cluster``."""

    H_eff: np.ndarray
    H_PP: np.ndarray
    Sigma: np.ndarray
    Z: np.ndarray
    Z_sqrt: np.ndarray
    V_eff: Optional[Tuple[np.ndarray, ...]]
    E0: float
    raw_hermiticity_err: float
    raw_trs_err: float
    final_hermiticity_err: float
    final_trs_err: float
    min_Z_eig: float
    max_Z_eig: float
    solver_path: str


def schur_downfold_cluster(
    H_cluster: Union[np.ndarray, sp.spmatrix],
    P: np.ndarray,
    E0: float,
    *,
    velocity_ops: Optional[Sequence[Union[np.ndarray, sp.spmatrix]]] = None,
    trs_tol: float = 1e-12,
    check_trs: bool = True,
    dense_threshold: int = 1200,
    dressed_velocity: bool = False,
) -> SchurDownfoldResult:
    """Exact Löwdin / Schur-complement downfolding on a local dimer or trimer cluster.

    Given an orthonormal Kramers-paired active subspace ``P`` (shape ``(D, m)``)
    and target energy ``E0``:

        ``H_PP = P^H H P``,  ``H_PQ = P^H H Q``,
        ``Sigma(E0) = H_PQ (E0 I - H_QQ)^{-1} H_QP``,
        ``Z = (I + H_PQ (E0 I - H_QQ)^{-2} H_QP)^{-1}``,
        ``H_eff = E0 I + Z^{1/2} (H_PP + Sigma(E0) - E0 I) Z^{1/2}``.

    Applies the exact same renormalization ``Z^{1/2}`` to each supplied velocity
    operator: ``v_eff = Z^{1/2} P^H v P Z^{1/2}`` (or the full dressed form
    ``Z^{1/2} (P + X)^H v (P + X) Z^{1/2}`` when ``dressed_velocity=True``).

    Asserts that raw TRS deviation is ``<= trs_tol`` (default ``1e-12``) BEFORE
    applying exact Hermitian and TRS symmetrization.
    """
    P_arr = np.asarray(P, dtype=np.complex128)
    if P_arr.ndim != 2:
        raise ValueError(f"P must be a 2D array (D, m), got shape {P_arr.shape}.")
    D, m = P_arr.shape
    if H_cluster.shape != (D, D):
        raise ValueError(f"H_cluster shape {H_cluster.shape} incompatible with P shape {P_arr.shape}.")
    if m <= 0 or m >= D or (m % 2) != 0:
        raise ValueError(f"Active dimension m={m} must be even and satisfy 0 < m < D={D}.")

    ortho_err = float(np.max(np.abs(P_arr.conj().T @ P_arr - np.eye(m, dtype=np.complex128))))
    if ortho_err > 1e-10:
        raise ValueError(f"Projector P must have orthonormal columns; ||P^H P - I||_max = {ortho_err:.2e}.")

    E0_f = float(E0)
    Im = np.eye(m, dtype=np.complex128)
    HP = H_cluster @ P_arr
    H_PP = P_arr.conj().T @ HP
    H_PP = 0.5 * (H_PP + H_PP.conj().T)
    R_P = HP - P_arr @ H_PP  # = Q H_QP

    # Solve X = Q (E0 I - H_QQ)^{-1} H_QP
    X: Optional[np.ndarray] = None
    solver_path = "dense_qr"
    if (not sp.issparse(H_cluster)) or (D <= int(dense_threshold)):
        H_dense = H_cluster.toarray() if sp.issparse(H_cluster) else np.asarray(H_cluster, dtype=np.complex128)
        Q_full, _ = np.linalg.qr(P_arr, mode="complete")
        Q = Q_full[:, m:]
        H_QP = Q.conj().T @ HP
        H_QQ = Q.conj().T @ (H_dense @ Q)
        H_QQ = 0.5 * (H_QQ + H_QQ.conj().T)
        A_QQ = E0_f * np.eye(D - m, dtype=np.complex128) - H_QQ
        Y = linalg.solve(A_QQ, H_QP, assume_a="her")
        X = Q @ Y
        Sigma = H_QP.conj().T @ Y
        Z_inv = Im + Y.conj().T @ Y
    else:
        # Sparse Green's-function LU path: avoids forming dense (D-m)x(D-m) H_QQ
        H_csc = H_cluster.tocsc()
        A_csc = (E0_f * sp.eye(D, format="csc", dtype=np.complex128)) - H_csc
        try:
            lu = splu(A_csc)
            W = lu.solve(P_arr)
            G_P = P_arr.conj().T @ W
            if np.linalg.cond(G_P) < 1e10:
                X_cand = W @ linalg.inv(G_P) - P_arr
                # Project out tiny P-component from floating-point rounding
                X_cand = X_cand - P_arr @ (P_arr.conj().T @ X_cand)
                res = (E0_f * X_cand - (H_csc @ X_cand)) - R_P
                res = res - P_arr @ (P_arr.conj().T @ res)
                rel_res = float(np.linalg.norm(res, ord="fro")) / max(float(np.linalg.norm(R_P, ord="fro")), 1.0)
                if rel_res < 1e-8:
                    X = X_cand
                    solver_path = "sparse_greens_lu"
        except RuntimeError:
            X = None

        if X is None:
            # Unconditionally nonsingular bordered saddle-point fallback (handles E0 on spec(H_PP))
            P_sp = sp.csc_matrix(P_arr)
            zero_mm = sp.csc_matrix((m, m), dtype=np.complex128)
            K_sp = sp.bmat([[A_csc, P_sp], [P_sp.conj().T, zero_mm]], format="csc")
            rhs = np.vstack([R_P, np.zeros((m, m), dtype=np.complex128)])
            sol = spsolve(K_sp, rhs)
            X = np.asarray(sol[:D, :], dtype=np.complex128)
            X = X - P_arr @ (P_arr.conj().T @ X)
            solver_path = "sparse_bordered_lu"

        Sigma = R_P.conj().T @ X
        Z_inv = Im + X.conj().T @ X

    Sigma = 0.5 * (Sigma + Sigma.conj().T)
    Z_inv = 0.5 * (Z_inv + Z_inv.conj().T)
    z_eigs, z_vecs = linalg.eigh(Z_inv)
    z_eigs = np.maximum(z_eigs, 1.0)
    Z = (z_vecs * (1.0 / z_eigs)) @ z_vecs.conj().T
    Z_sqrt = (z_vecs * (1.0 / np.sqrt(z_eigs))) @ z_vecs.conj().T

    H_eff_raw = E0_f * Im + Z_sqrt @ (H_PP + Sigma - E0_f * Im) @ Z_sqrt
    raw_herm_err = hermiticity_error(H_eff_raw, metric="max")
    raw_trs_err = trs_error(H_eff_raw, parity=1, metric="max")
    if check_trs and raw_trs_err > float(trs_tol):
        raise ValueError(
            f"schur_downfold_cluster raw TRS error {raw_trs_err:.3e} exceeds tolerance {trs_tol:.3e}. "
            "Verify that H_cluster is TRS-even and P is strictly Kramers-paired."
        )

    H_eff = symmetrize_hermitian_trs(H_eff_raw, parity=1)
    final_herm_err = hermiticity_error(H_eff, metric="max")
    final_trs_err = trs_error(H_eff, parity=1, metric="max")

    V_eff_out: Optional[Tuple[np.ndarray, ...]] = None
    if velocity_ops is not None:
        v_list: List[np.ndarray] = []
        basis_v = (P_arr + X) if (dressed_velocity and X is not None) else P_arr
        for v_op in velocity_ops:
            v_proj = basis_v.conj().T @ (v_op @ basis_v)
            v_raw = Z_sqrt @ v_proj @ Z_sqrt
            if check_trs:
                v_raw_trs = trs_error(v_raw, parity=-1, metric="max")
                if v_raw_trs > max(float(trs_tol), 1e-10):
                    raise ValueError(
                        f"Downfolded velocity raw TRS-odd error {v_raw_trs:.3e} exceeds tolerance."
                    )
            v_list.append(symmetrize_hermitian_trs(v_raw, parity=-1))
        V_eff_out = tuple(v_list)

    return SchurDownfoldResult(
        H_eff=H_eff,
        H_PP=H_PP,
        Sigma=Sigma,
        Z=Z,
        Z_sqrt=Z_sqrt,
        V_eff=V_eff_out,
        E0=E0_f,
        raw_hermiticity_err=raw_herm_err,
        raw_trs_err=raw_trs_err,
        final_hermiticity_err=final_herm_err,
        final_trs_err=final_trs_err,
        min_Z_eig=float(1.0 / np.max(z_eigs)),
        max_Z_eig=float(1.0 / np.min(z_eigs)),
        solver_path=solver_path,
    )


# ---------------------------------------------------------------------------
# Fast Vectorized Block-Sparse Superlattice Assembler (WannierPatchSuperlattice)
# ---------------------------------------------------------------------------

def _assemble_bsr_to_csr(
    n_qd: int,
    m: int,
    onsite_blocks: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_blocks: np.ndarray,
    *,
    add_hermitian_conjugate: bool = True,
) -> sp.csr_matrix:
    """Assemble ``(n_qd*m, n_qd*m)`` CSR matrix via sorted BSR block expansion.

    Sorts only ``O(n_qd + n_edges)`` block coordinates instead of scalar nonzeros,
    achieving ~0.12 s assembly for ``10,000`` QDs at ``m=16`` (17.9M nonzeros).
    """
    N = int(n_qd)
    dim = N * int(m)
    diag_idx = np.arange(N, dtype=np.int32)
    src = np.asarray(edge_src, dtype=np.int32).ravel()
    dst = np.asarray(edge_dst, dtype=np.int32).ravel()
    ons = np.ascontiguousarray(onsite_blocks, dtype=np.complex128)
    eb = np.ascontiguousarray(edge_blocks, dtype=np.complex128)

    if src.size == 0:
        rows = diag_idx
        cols = diag_idx
        blocks = ons
    elif add_hermitian_conjugate:
        rows = np.concatenate([diag_idx, src, dst])
        cols = np.concatenate([diag_idx, dst, src])
        blocks = np.concatenate([ons, eb, eb.conj().swapaxes(-1, -2)], axis=0)
    else:
        rows = np.concatenate([diag_idx, src])
        cols = np.concatenate([diag_idx, dst])
        blocks = np.concatenate([ons, eb], axis=0)

    order = np.lexsort((cols, rows))
    rows_s = rows[order]
    cols_s = cols[order]
    blocks_s = np.ascontiguousarray(blocks[order])

    # Coalesce duplicate (row, col) blocks if any (e.g., periodic 2-dot ring where src->dst == dst->src)
    if rows_s.size > 1:
        same_as_prev = (rows_s[1:] == rows_s[:-1]) & (cols_s[1:] == cols_s[:-1])
        if np.any(same_as_prev):
            keep_starts = np.concatenate([[0], np.flatnonzero(~same_as_prev) + 1])
            n_unique = keep_starts.size
            merged_rows = rows_s[keep_starts]
            merged_cols = cols_s[keep_starts]
            merged_blocks = np.zeros((n_unique, m, m), dtype=np.complex128)
            group_ids = np.cumsum(np.concatenate([[0], (~same_as_prev).astype(np.int64)]))
            np.add.at(merged_blocks, group_ids, blocks_s)
            rows_s, cols_s, blocks_s = merged_rows, merged_cols, merged_blocks

    indptr = np.zeros(N + 1, dtype=np.int32)
    np.add.at(indptr[1:], rows_s, 1)
    np.cumsum(indptr, out=indptr)
    bsr = sp.bsr_matrix((blocks_s, cols_s, indptr), shape=(dim, dim), copy=False)
    csr = bsr.tocsr()
    if not csr.has_sorted_indices:
        csr.sort_indices()
    return csr


class WannierPatchSuperlattice:
    """Reusable sparse block-Hamiltonian superlattice assembled from local Schur blocks.

    Supports arbitrary 1D/2D/3D grids ``(Nx, Ny, Nz)`` (up to ``10,000+`` QDs) or
    general QD connectivity graphs, with exact Hermiticity and Kramers TRS checks
    and optional 3-component velocity CSR operators ``(Vx, Vy, Vz)``.
    """

    def __init__(
        self,
        n_qd: int,
        n_modes: int,
        onsite_blocks: np.ndarray,
        edge_src: np.ndarray,
        edge_dst: np.ndarray,
        coupling_blocks: np.ndarray,
        *,
        grid_shape: Optional[Tuple[int, ...]] = None,
        velocity_onsite: Optional[np.ndarray] = None,
        velocity_couplings: Optional[np.ndarray] = None,
        velocity_edge_axes: Optional[np.ndarray] = None,
    ) -> None:
        self.n_qd = int(n_qd)
        self.n_modes = int(n_modes)
        self.dimension = self.n_qd * self.n_modes
        self.grid_shape = tuple(int(x) for x in grid_shape) if grid_shape is not None else (self.n_qd,)

        ons = np.asarray(onsite_blocks, dtype=np.complex128)
        if ons.shape != (self.n_qd, self.n_modes, self.n_modes):
            raise ValueError(
                f"onsite_blocks shape {ons.shape} != {(self.n_qd, self.n_modes, self.n_modes)}."
            )
        src = np.asarray(edge_src, dtype=np.int32).ravel()
        dst = np.asarray(edge_dst, dtype=np.int32).ravel()
        cpl = np.asarray(coupling_blocks, dtype=np.complex128)
        if src.size != dst.size or cpl.shape != (src.size, self.n_modes, self.n_modes):
            raise ValueError(
                f"Edge arrays incompatible: src={src.shape}, dst={dst.shape}, coupling={cpl.shape}."
            )

        self.onsite_blocks = ons
        self.edge_src = src
        self.edge_dst = dst
        self.coupling_blocks = cpl
        self.velocity_onsite = None if velocity_onsite is None else np.asarray(velocity_onsite, dtype=np.complex128)
        self.velocity_couplings = (
            None if velocity_couplings is None else np.asarray(velocity_couplings, dtype=np.complex128)
        )
        self.velocity_edge_axes = (
            None if velocity_edge_axes is None else np.asarray(velocity_edge_axes, dtype=np.int8).ravel()
        )
        self._H_csr_cache: Optional[sp.csr_matrix] = None
        self._V_csr_cache: Optional[Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]] = None

    @staticmethod
    def build_grid_edges(
        grid_shape: Tuple[int, ...],
        periodic: Union[bool, Sequence[bool]] = False,
        *,
        retain_periodic_images: bool = False,
        return_cell_shifts: bool = False,
    ) -> Union[
        Tuple[np.ndarray, np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ]:
        """Return nearest-neighbor ``(src, dst, axis)`` (and optional ``cell_shifts``) edges for a 1D/2D/3D grid.

        When ``retain_periodic_images=True``, length-2 periodic axes retain both the intra-cell
        bond ``(0 -> 1, shift=0)`` and the distinct translated periodic wrap image bond
        ``(1 -> 0, shift=+e_ax)`` so cycle-space periodic winding rank is strictly preserved.
        """
        shape = tuple(int(x) for x in grid_shape)
        ndim = len(shape)
        if ndim not in (1, 2, 3):
            raise ValueError(f"grid_shape must be 1D, 2D, or 3D, got {grid_shape}.")
        if isinstance(periodic, bool):
            pbc = (periodic,) * ndim
        else:
            pbc = tuple(bool(x) for x in periodic)
            if len(pbc) != ndim:
                raise ValueError(f"periodic length {len(pbc)} != ndim {ndim}.")

        n_qd = int(np.prod(shape))
        idx_grid = np.arange(n_qd, dtype=np.int32).reshape(shape)
        src_list: List[np.ndarray] = []
        dst_list: List[np.ndarray] = []
        ax_list: List[np.ndarray] = []
        shift_list: List[np.ndarray] = []

        for ax in range(ndim):
            L = shape[ax]
            if L <= 1:
                continue
            if pbc[ax] and L >= 2:
                s = idx_grid.ravel()
                d = np.roll(idx_grid, -1, axis=ax).ravel()
                if L == 2 and not retain_periodic_images:
                    # Legacy mode: avoid doubling the single undirected periodic bond for L=2
                    sl = [slice(None)] * ndim
                    sl[ax] = slice(0, 1)
                    s = idx_grid[tuple(sl)].ravel()
                    d = np.roll(idx_grid, -1, axis=ax)[tuple(sl)].ravel()
                    sh = np.zeros((s.size, ndim), dtype=np.int8)
                else:
                    src_coords = np.unravel_index(s, shape)
                    sh = np.zeros((s.size, ndim), dtype=np.int8)
                    sh[np.asarray(src_coords[ax]) == (L - 1), ax] = 1
            else:
                sl_s = [slice(None)] * ndim
                sl_d = [slice(None)] * ndim
                sl_s[ax] = slice(0, L - 1)
                sl_d[ax] = slice(1, L)
                s = idx_grid[tuple(sl_s)].ravel()
                d = idx_grid[tuple(sl_d)].ravel()
                sh = np.zeros((s.size, ndim), dtype=np.int8)
            src_list.append(s)
            dst_list.append(d)
            ax_list.append(np.full(s.size, ax, dtype=np.int8))
            shift_list.append(sh)

        if not src_list:
            empty_res = (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int8),
            )
            if return_cell_shifts:
                return (*empty_res, np.empty((0, ndim), dtype=np.int8))
            return empty_res
        src_arr = np.concatenate(src_list)
        dst_arr = np.concatenate(dst_list)
        ax_arr = np.concatenate(ax_list)
        if return_cell_shifts:
            return src_arr, dst_arr, ax_arr, np.vstack(shift_list)
        return src_arr, dst_arr, ax_arr

    def to_csr(self) -> sp.csr_matrix:
        """Assemble and cache the ``(m*N_QD, m*N_QD)`` sparse CSR superlattice Hamiltonian."""
        if self._H_csr_cache is None:
            self._H_csr_cache = _assemble_bsr_to_csr(
                self.n_qd,
                self.n_modes,
                self.onsite_blocks,
                self.edge_src,
                self.edge_dst,
                self.coupling_blocks,
                add_hermitian_conjugate=True,
            )
        return self._H_csr_cache

    def velocity_csr(self) -> Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
        """Assemble and cache 3-component sparse velocity CSR operators ``(Vx, Vy, Vz)``."""
        if self._V_csr_cache is not None:
            return self._V_csr_cache
        if self.velocity_onsite is None and self.velocity_couplings is None:
            raise ValueError("No velocity blocks were supplied to this WannierPatchSuperlattice.")

        zero_ons = np.zeros((self.n_qd, self.n_modes, self.n_modes), dtype=np.complex128)
        mats: List[sp.csr_matrix] = []
        for ax in range(3):
            v_on = self.velocity_onsite[ax] if self.velocity_onsite is not None else zero_ons
            if self.velocity_couplings is None or self.edge_src.size == 0:
                src_ax = np.empty(0, dtype=np.int32)
                dst_ax = np.empty(0, dtype=np.int32)
                v_eb = np.empty((0, self.n_modes, self.n_modes), dtype=np.complex128)
            elif self.velocity_edge_axes is not None and self.velocity_couplings.ndim == 3:
                # Axis-specialized coupling array (N_edges, m, m) where edge belongs to velocity_edge_axes[e]
                mask = self.velocity_edge_axes == ax
                src_ax = self.edge_src[mask]
                dst_ax = self.edge_dst[mask]
                v_eb = self.velocity_couplings[mask]
            else:
                # Full (3, N_edges, m, m) array; prune zero-axis edges when velocity_edge_axes given
                v_full = self.velocity_couplings[ax]
                if self.velocity_edge_axes is not None:
                    mask = self.velocity_edge_axes == ax
                    src_ax = self.edge_src[mask]
                    dst_ax = self.edge_dst[mask]
                    v_eb = v_full[mask]
                else:
                    src_ax = self.edge_src
                    dst_ax = self.edge_dst
                    v_eb = v_full
            mats.append(
                _assemble_bsr_to_csr(
                    self.n_qd,
                    self.n_modes,
                    v_on,
                    src_ax,
                    dst_ax,
                    v_eb,
                    add_hermitian_conjugate=True,
                )
            )
        self._V_csr_cache = (mats[0], mats[1], mats[2])
        return self._V_csr_cache

    def validate_symmetries(self) -> Dict[str, float]:
        """Verify exact Hermiticity and Kramers TRS on the assembled CSR Hamiltonian."""
        H = self.to_csr()
        return {
            "hermiticity_err": hermiticity_error(H, metric="max"),
            "trs_err": trs_error(H, parity=1, metric="max"),
        }

    def eigenvalues(self, E0: float = 0.0, k: Optional[int] = None) -> np.ndarray:
        """Compute exact eigenvalues (dense for small systems, shift-invert ``eigsh`` for large)."""
        H = self.to_csr()
        if k is None and self.dimension <= 1024:
            return linalg.eigvalsh(H.toarray())
        k_eff = int(k) if k is not None else min(32, self.dimension - 2)
        ev, _ = safe_eigsh_kramers(H, k=k_eff, sigma=E0)
        return ev


# ---------------------------------------------------------------------------
# Testbench A: Fast 4-Band Spinor s-p Inverted CQD Chain / Grid
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpinorCQDConfig:
    """Physical parameters for the 4-band spinor ``s-p`` inverted HgTe-like CQD superlattice."""

    n_core_sites: int = 6
    n_neck_sites: int = 2
    site_spacing_A: float = 5.0
    M_ref_eV: float = 0.78
    t_s_eV: float = 0.48
    t_p_eV: float = 0.38
    t_sp_eV: float = 0.34
    lambda_rashba_eV: float = 0.025
    M_neck_eV: float = 1.08
    t_neck_scale: float = 0.62
    dR_mass_coeff_eV: float = 1.20
    dR_hop_coeff: float = 0.80
    dip_rashba_coeff: float = 0.30
    neck_mass_coeff: float = 0.35
    neck_hop_coeff: float = 0.45
    tilt_overlap_coeff: float = 0.25
    midgap_E0_eV: float = -0.085


@dataclass
class SpinorCQDSuperlattice:
    """Full microscopic spinor CQD superlattice with patch metadata and local cluster downfolder."""

    config: SpinorCQDConfig
    grid_shape: Tuple[int, ...]
    periodic: bool
    dot_params: np.ndarray                 # (N_QD, 3): [dR, eps, dip]
    neck_params: np.ndarray                # (N_edges, 4): [w_neck, theta_x, theta_y, theta_z]
    edge_src: np.ndarray                   # (N_edges,)
    edge_dst: np.ndarray                   # (N_edges,)
    edge_axes: np.ndarray                  # (N_edges,)
    H_full: sp.csr_matrix                  # (D_full, D_full)
    velocity_ops: Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]
    site_coords_A: np.ndarray              # (N_sites, 3)
    dot_core_dofs: List[np.ndarray]        # per-dot core spinor DOF indices
    dot_overlap_dofs: List[np.ndarray]     # per-dot overlapping (core + adjacent necks) DOF indices
    neck_dofs: List[np.ndarray]            # per-edge neck DOF indices
    edge_cell_shifts: Optional[np.ndarray] = None  # (N_edges, ndim) integer lattice wrap shifts


def _spinor_4band_core_hopping(cfg: SpinorCQDConfig, dR: float, dip: float, axis: int = 0) -> np.ndarray:
    """4x4 TRS-even intra-dot hopping block in ``(s↑, s↓, p↑, p↓)`` ordering."""
    t_sc = 1.0 - cfg.dR_hop_coeff * float(dR)
    pauli_sp = (_SIGMA_Z, _SIGMA_X, _SIGMA_Y)[axis % 3]
    pauli_r = (_SIGMA_Y, _SIGMA_Z, _SIGMA_X)[axis % 3]
    T = np.zeros((4, 4), dtype=np.complex128)
    lam = cfg.lambda_rashba_eV + cfg.dip_rashba_coeff * float(dip)
    T[0:2, 0:2] = -cfg.t_s_eV * t_sc * _I2 + 1j * lam * pauli_r
    T[2:4, 2:4] = +cfg.t_p_eV * t_sc * _I2 - 1j * lam * pauli_r
    T[0:2, 2:4] = 1j * cfg.t_sp_eV * t_sc * pauli_sp
    T[2:4, 0:2] = 1j * cfg.t_sp_eV * t_sc * pauli_sp
    return T


def _spinor_4band_neck_hopping(cfg: SpinorCQDConfig, w_neck: float, theta_vec: np.ndarray, axis: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(T_neck_base, T_neck_mid_with_tilt)`` 4x4 TRS-even neck hopping blocks."""
    ang = float(np.linalg.norm(theta_vec))
    sc = cfg.t_neck_scale * (1.0 + cfg.neck_hop_coeff * float(w_neck)) * math.cos(cfg.tilt_overlap_coeff * ang)
    pauli_sp = (_SIGMA_Z, _SIGMA_X, _SIGMA_Y)[axis % 3]
    T_n = np.zeros((4, 4), dtype=np.complex128)
    T_n[0:2, 0:2] = -cfg.t_s_eV * sc * _I2
    T_n[2:4, 2:4] = +cfg.t_p_eV * sc * _I2
    T_n[0:2, 2:4] = 1j * cfg.t_sp_eV * sc * pauli_sp
    T_n[2:4, 0:2] = 1j * cfg.t_sp_eV * sc * pauli_sp
    u_rot = np.kron(_I2, wigner_d_half(theta_vec, n_pairs=1))
    return T_n, T_n @ u_rot


def build_spinor_cqd_chain_or_grid(
    dot_params: np.ndarray,
    neck_params: Optional[np.ndarray] = None,
    *,
    grid_shape: Optional[Tuple[int, ...]] = None,
    periodic: bool = True,
    config: Optional[SpinorCQDConfig] = None,
    retain_periodic_images: bool = False,
) -> SpinorCQDSuperlattice:
    """Build an exact microscopic 4-band spinor ``s-p`` inverted CQD chain or 2D/3D grid.

    Parameters
    ----------
    dot_params:
        Array of shape ``(N_QD, 3)`` containing ``(delta_R, eps_eV, delta_dip_eV)``
        per quantum dot.
    neck_params:
        Optional array of shape ``(N_edges, 4)`` containing
        ``(w_neck, theta_x, theta_y, theta_z)`` per nearest-neighbor neck.
        Defaults to all zeros (nominal untwisted necks).
    grid_shape:
        1D ``(N,)``, 2D ``(Nx, Ny)``, or 3D ``(Nx, Ny, Nz)`` dot grid. Defaults
        to 1D chain ``(len(dot_params),)``.
    periodic:
        Periodic boundary conditions along all grid axes if True; open BCs if False.
    """
    cfg = config if config is not None else SpinorCQDConfig()
    dp = np.asarray(dot_params, dtype=np.float64)
    if dp.ndim != 2 or dp.shape[1] != 3:
        raise ValueError(f"dot_params must have shape (N_QD, 3), got {dp.shape}.")
    n_qd = dp.shape[0]
    shape = (n_qd,) if grid_shape is None else tuple(int(x) for x in grid_shape)
    if int(np.prod(shape)) != n_qd:
        raise ValueError(f"grid_shape={shape} product != N_QD={n_qd}.")

    edge_src, edge_dst, edge_axes, edge_cell_shifts = WannierPatchSuperlattice.build_grid_edges(
        shape,
        periodic=periodic,
        retain_periodic_images=retain_periodic_images,
        return_cell_shifts=True,
    )
    n_edges = int(edge_src.size)
    if neck_params is None:
        np_arr = np.zeros((n_edges, 4), dtype=np.float64)
    else:
        np_arr = np.asarray(neck_params, dtype=np.float64)
        if np_arr.ndim == 2 and np_arr.shape == (n_edges, 2):
            # Scalar z-axis tilt convenience (w_neck, theta_z)
            tmp = np.zeros((n_edges, 4), dtype=np.float64)
            tmp[:, 0] = np_arr[:, 0]
            tmp[:, 3] = np_arr[:, 1]
            np_arr = tmp
        elif np_arr.shape != (n_edges, 4):
            raise ValueError(f"neck_params must have shape ({n_edges}, 4), got {np_arr.shape}.")

    nc = cfg.n_core_sites
    nn = cfg.n_neck_sites
    if nn != 2:
        raise ValueError("SpinorCQDConfig currently expects n_neck_sites=2 for symmetric neck twist.")
    a_site = cfg.site_spacing_A
    unit_len = (nc + nn) * a_site

    # Site layout: first n_qd * nc core sites, followed by n_edges * nn neck sites
    n_sites = n_qd * nc + n_edges * nn
    dim = 4 * n_sites
    site_coords = np.zeros((n_sites, 3), dtype=np.float64)

    # Compute dot center coordinates in 3D
    grid_coords = np.stack(np.unravel_index(np.arange(n_qd), shape), axis=-1).astype(np.float64)
    dot_centers = np.zeros((n_qd, 3), dtype=np.float64)
    dot_centers[:, : len(shape)] = grid_coords * unit_len

    rows_l: List[np.ndarray] = []
    cols_l: List[np.ndarray] = []
    vals_l: List[np.ndarray] = []
    # Track exact bond displacement vectors for Peierls velocity i * dr * H_ij
    vel_rows: List[List[np.ndarray]] = [[], [], []]
    vel_cols: List[List[np.ndarray]] = [[], [], []]
    vel_vals: List[List[np.ndarray]] = [[], [], []]

    def _add_block(si: int, sj: int, blk: np.ndarray, dr_vec: Optional[np.ndarray] = None) -> None:
        rr, cc = np.nonzero(np.abs(blk) > 1e-15)
        if rr.size == 0:
            return
        r = (4 * si + rr).astype(np.int32)
        c = (4 * sj + cc).astype(np.int32)
        v = blk[rr, cc].astype(np.complex128)
        rows_l.append(r)
        cols_l.append(c)
        vals_l.append(v)
        if dr_vec is not None:
            for ax in range(3):
                if abs(float(dr_vec[ax])) > 1e-15:
                    vel_rows[ax].append(r)
                    vel_cols[ax].append(c)
                    vel_vals[ax].append(1j * float(dr_vec[ax]) * v)

    dot_core_dofs: List[np.ndarray] = []
    dot_adj_neck_dofs: List[List[np.ndarray]] = [[] for _ in range(n_qd)]

    for q in range(n_qd):
        dR, eps, dip = float(dp[q, 0]), float(dp[q, 1]), float(dp[q, 2])
        M_q = cfg.M_ref_eV - cfg.dR_mass_coeff_eV * dR
        T_c = _spinor_4band_core_hopping(cfg, dR, dip, axis=0)
        base_s = q * nc
        dot_core_dofs.append(np.arange(4 * base_s, 4 * (base_s + nc), dtype=np.int64))
        for j in range(nc):
            s_idx = base_s + j
            z_rel = (2.0 * j - (nc - 1)) / max(nc - 1, 1)
            site_coords[s_idx] = dot_centers[q] + np.array([(j - 0.5 * (nc - 1)) * a_site, 0.0, 0.0])
            ons = np.zeros((4, 4), dtype=np.complex128)
            ons[0:2, 0:2] = (M_q + eps + dip * z_rel) * _I2
            ons[2:4, 2:4] = (-M_q + eps + dip * z_rel) * _I2
            _add_block(s_idx, s_idx, ons)
            if j + 1 < nc:
                dr = np.array([a_site, 0.0, 0.0])
                _add_block(s_idx, s_idx + 1, T_c, dr)
                _add_block(s_idx + 1, s_idx, T_c.conj().T, -dr)

    neck_dofs: List[np.ndarray] = []
    for e in range(n_edges):
        ql = int(edge_src[e])
        qr = int(edge_dst[e])
        ax = int(edge_axes[e])
        w_n = float(np_arr[e, 0])
        theta = np_arr[e, 1:4]
        n0 = n_qd * nc + e * nn
        n1 = n0 + 1
        ndofs = np.arange(4 * n0, 4 * (n0 + nn), dtype=np.int64)
        neck_dofs.append(ndofs)
        dot_adj_neck_dofs[ql].append(ndofs)
        dot_adj_neck_dofs[qr].append(ndofs)

        # Attachment core sites: along x connect right end of ql to left end of qr;
        # along y/z connect center core sites of ql and qr
        c_l = ql * nc + (nc - 1 if ax == 0 else nc // 2)
        c_r = qr * nc + (0 if ax == 0 else nc // 2)
        e_vec = np.zeros(3, dtype=np.float64)
        e_vec[ax] = a_site
        site_coords[n0] = site_coords[c_l] + e_vec
        site_coords[n1] = site_coords[c_l] + 2.0 * e_vec

        M_n = cfg.M_neck_eV * (1.0 - cfg.neck_mass_coeff * w_n)
        eps_n = 0.5 * (float(dp[ql, 1]) + float(dp[qr, 1]))
        ons_n = np.zeros((4, 4), dtype=np.complex128)
        ons_n[0:2, 0:2] = (M_n + eps_n) * _I2
        ons_n[2:4, 2:4] = (-M_n + eps_n) * _I2
        _add_block(n0, n0, ons_n)
        _add_block(n1, n1, ons_n)

        T_n, T_mid = _spinor_4band_neck_hopping(cfg, w_n, theta, axis=ax)
        _add_block(c_l, n0, T_n, e_vec)
        _add_block(n0, c_l, T_n.conj().T, -e_vec)
        _add_block(n0, n1, T_mid, e_vec)
        _add_block(n1, n0, T_mid.conj().T, -e_vec)
        _add_block(n1, c_r, T_n, e_vec)
        _add_block(c_r, n1, T_n.conj().T, -e_vec)

    H_full = sp.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(dim, dim),
        dtype=np.complex128,
    ).tocsr()
    H_full.sum_duplicates()
    H_full.sort_indices()

    V_ops: List[sp.csr_matrix] = []
    for ax in range(3):
        if vel_rows[ax]:
            Vm = sp.coo_matrix(
                (np.concatenate(vel_vals[ax]), (np.concatenate(vel_rows[ax]), np.concatenate(vel_cols[ax]))),
                shape=(dim, dim),
                dtype=np.complex128,
            ).tocsr()
            Vm.sum_duplicates()
            Vm.sort_indices()
        else:
            Vm = sp.csr_matrix((dim, dim), dtype=np.complex128)
        V_ops.append(Vm)

    dot_overlap_dofs: List[np.ndarray] = []
    for q in range(n_qd):
        parts = [dot_core_dofs[q]] + dot_adj_neck_dofs[q]
        # Sort by spin-pair index to preserve [up, down] pairing
        merged = np.unique(np.concatenate(parts))
        dot_overlap_dofs.append(merged)

    return SpinorCQDSuperlattice(
        config=cfg,
        grid_shape=shape,
        periodic=bool(periodic),
        dot_params=dp.copy(),
        neck_params=np_arr.copy(),
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_axes=edge_axes,
        H_full=H_full,
        velocity_ops=(V_ops[0], V_ops[1], V_ops[2]),
        site_coords_A=site_coords,
        dot_core_dofs=dot_core_dofs,
        dot_overlap_dofs=dot_overlap_dofs,
        neck_dofs=neck_dofs,
        edge_cell_shifts=edge_cell_shifts,
    )


def extract_reference_spinor_wannier_patch(
    n_modes: int = 4,
    config: Optional[SpinorCQDConfig] = None,
) -> Tuple[np.ndarray, SpinorCQDSuperlattice, np.ndarray]:
    """Extract canonical Kramers-paired overlapping Wannier-patch modes from a periodic 2-dot cell.

    Constructs the exact periodic 2-dot, 2-neck reference cell
    ``dot 0 <-> neck 0 <-> dot 1 <-> neck 1 <-> dot 0`` and returns
    ``(Phi_ref, ref_superlattice, psi_active)`` where ``Phi_ref`` has site ordering
    ``[left_neck_0, left_neck_1, core_0..core_{nc-1}, right_neck_0, right_neck_1]``
    (shape ``(4 * (nc + 4), n_modes)``).
    """
    cfg = config if config is not None else SpinorCQDConfig()
    nc = cfg.n_core_sites
    nn = cfg.n_neck_sites
    if nn != 2:
        raise ValueError("SpinorCQDConfig requires n_neck_sites=2.")
    unit = nc + nn
    n_sites = 2 * unit
    dim = 4 * n_sites
    a_site = cfg.site_spacing_A

    H2 = np.zeros((dim, dim), dtype=np.complex128)
    Vx2 = np.zeros((dim, dim), dtype=np.complex128)
    T_c = _spinor_4band_core_hopping(cfg, 0.0, 0.0, axis=0)
    T_n, _ = _spinor_4band_neck_hopping(cfg, 0.0, np.zeros(3), axis=0)
    ons_c = np.diag([cfg.M_ref_eV, cfg.M_ref_eV, -cfg.M_ref_eV, -cfg.M_ref_eV]).astype(np.complex128)
    ons_n = np.diag([cfg.M_neck_eV, cfg.M_neck_eV, -cfg.M_neck_eV, -cfg.M_neck_eV]).astype(np.complex128)

    def _put(i: int, j: int, B: np.ndarray, dx: float = 0.0) -> None:
        H2[4 * i : 4 * i + 4, 4 * j : 4 * j + 4] += B
        if dx != 0.0:
            Vx2[4 * i : 4 * i + 4, 4 * j : 4 * j + 4] += 1j * dx * B

    for q in range(2):
        base = q * unit
        for j in range(nc):
            _put(base + j, base + j, ons_c)
            if j + 1 < nc:
                _put(base + j, base + j + 1, T_c, a_site)
                _put(base + j + 1, base + j, T_c.conj().T, -a_site)
        n0 = base + nc
        n1 = n0 + 1
        c_r = ((q + 1) % 2) * unit
        _put(n0, n0, ons_n)
        _put(n1, n1, ons_n)
        _put(base + nc - 1, n0, T_n, a_site)
        _put(n0, base + nc - 1, T_n.conj().T, -a_site)
        _put(n0, n1, T_n, a_site)
        _put(n1, n0, T_n.conj().T, -a_site)
        _put(n1, c_r, T_n, a_site)
        _put(c_r, n1, T_n.conj().T, -a_site)

    ev, vecs = linalg.eigh(H2)
    idx_act = np.argsort(np.abs(ev - cfg.midgap_E0_eV))[: 2 * int(n_modes)]
    idx_act = idx_act[np.argsort(ev[idx_act])]
    psi_active = vecs[:, idx_act]

    # Canonical ordered patch for Dot 0: [left neck (unit+nc, unit+nc+1), core 0 (0..nc-1), right neck (nc, nc+1)]
    sites_0 = [unit + nc, unit + nc + 1] + list(range(nc)) + [nc, nc + 1]
    sites_1 = [nc, nc + 1] + list(range(unit, unit + nc)) + [unit + nc, unit + nc + 1]
    patch_0 = np.concatenate([np.arange(4 * s, 4 * s + 4, dtype=np.int64) for s in sites_0])
    patch_1 = np.concatenate([np.arange(4 * s, 4 * s + 4, dtype=np.int64) for s in sites_1])
    Phi_ref = kramers_paired_svd(psi_active, patch_0, n_modes)

    site_coords = np.zeros((n_sites, 3), dtype=np.float64)
    site_coords[:, 0] = np.arange(n_sites, dtype=np.float64) * a_site
    zero_v = sp.csr_matrix((dim, dim), dtype=np.complex128)
    ref_sl = SpinorCQDSuperlattice(
        config=cfg,
        grid_shape=(2,),
        periodic=True,
        dot_params=np.zeros((2, 3), dtype=np.float64),
        neck_params=np.zeros((2, 4), dtype=np.float64),
        edge_src=np.array([0, 1], dtype=np.int32),
        edge_dst=np.array([1, 0], dtype=np.int32),
        edge_axes=np.array([0, 0], dtype=np.int8),
        H_full=sp.csr_matrix(H2),
        velocity_ops=(sp.csr_matrix(Vx2), zero_v, zero_v),
        site_coords_A=site_coords,
        dot_core_dofs=[
            np.arange(0, 4 * nc, dtype=np.int64),
            np.arange(4 * unit, 4 * (unit + nc), dtype=np.int64),
        ],
        dot_overlap_dofs=[np.sort(patch_0), np.sort(patch_1)],
        neck_dofs=[
            np.arange(4 * nc, 4 * (nc + nn), dtype=np.int64),
            np.arange(4 * (unit + nc), 4 * (unit + nc + nn), dtype=np.int64),
        ],
    )
    return Phi_ref, ref_sl, psi_active


def _build_spinor_open_cluster_and_basis(
    dot_list: Sequence[np.ndarray],
    neck_list: Sequence[np.ndarray],
    Phi_ref: np.ndarray,
    cfg: SpinorCQDConfig,
) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build a local open K-dot cluster ``[neck_0, dot_0, neck_1, ..., dot_{K-1}, neck_K]``
    and its parallel-transported Löwdin-orthonormalized overlapping patch basis ``P``.
    """
    K = len(dot_list)
    if len(neck_list) != K + 1:
        raise ValueError(f"Expected K+1={K+1} necks for K={K} dots, got {len(neck_list)}.")
    nc = cfg.n_core_sites
    nn = cfg.n_neck_sites
    unit = nc + nn
    n_sites = K * nc + (K + 1) * nn
    D = 4 * n_sites
    m = int(Phi_ref.shape[1])
    a_site = cfg.site_spacing_A

    H = np.zeros((D, D), dtype=np.complex128)
    Vx = np.zeros((D, D), dtype=np.complex128)
    Vy = np.zeros((D, D), dtype=np.complex128)
    Vz = np.zeros((D, D), dtype=np.complex128)

    def _put(i: int, j: int, B: np.ndarray, dx: float = 0.0) -> None:
        H[4 * i : 4 * i + 4, 4 * j : 4 * j + 4] += B
        if dx != 0.0:
            Vx[4 * i : 4 * i + 4, 4 * j : 4 * j + 4] += 1j * dx * B

    for q in range(K):
        dR, eps, dip = float(dot_list[q][0]), float(dot_list[q][1]), float(dot_list[q][2])
        base = nn + q * unit
        M_q = cfg.M_ref_eV - cfg.dR_mass_coeff_eV * dR
        T_c = _spinor_4band_core_hopping(cfg, dR, dip, axis=0)
        for j in range(nc):
            s = base + j
            z_rel = (2.0 * j - (nc - 1)) / max(nc - 1, 1)
            ons = np.zeros((4, 4), dtype=np.complex128)
            ons[0:2, 0:2] = (M_q + eps + dip * z_rel) * _I2
            ons[2:4, 2:4] = (-M_q + eps + dip * z_rel) * _I2
            _put(s, s, ons)
            if j + 1 < nc:
                _put(s, s + 1, T_c, a_site)
                _put(s + 1, s, T_c.conj().T, -a_site)

    for e in range(K + 1):
        w_n = float(neck_list[e][0])
        theta = np.asarray(neck_list[e][1:4], dtype=np.float64)
        n0 = e * unit
        M_n = cfg.M_neck_eV * (1.0 - cfg.neck_mass_coeff * w_n)
        if e == 0:
            eps_n = float(dot_list[0][1])
        elif e == K:
            eps_n = float(dot_list[K - 1][1])
        else:
            eps_n = 0.5 * (float(dot_list[e - 1][1]) + float(dot_list[e][1]))
        ons_n = np.zeros((4, 4), dtype=np.complex128)
        ons_n[0:2, 0:2] = (M_n + eps_n) * _I2
        ons_n[2:4, 2:4] = (-M_n + eps_n) * _I2
        _put(n0, n0, ons_n)
        _put(n0 + 1, n0 + 1, ons_n)
        T_n, T_mid = _spinor_4band_neck_hopping(cfg, w_n, theta, axis=0)
        _put(n0, n0 + 1, T_mid, a_site)
        _put(n0 + 1, n0, T_mid.conj().T, -a_site)
        if e > 0:
            _put(n0 - 1, n0, T_n, a_site)
            _put(n0, n0 - 1, T_n.conj().T, -a_site)
        if e < K:
            _put(n0 + 1, n0 + nn, T_n, a_site)
            _put(n0 + nn, n0 + 1, T_n.conj().T, -a_site)

    # Parallel-transported overlapping patches across any spinor tilt on adjacent necks
    patch_modes: List[np.ndarray] = []
    patch_indices: List[np.ndarray] = []
    for q in range(K):
        n0_l = q * unit
        c0 = n0_l + nn
        n0_r = c0 + nc
        u_l = np.kron(_I2, wigner_d_half(neck_list[q][1:4], n_pairs=1))
        u_r = np.kron(_I2, wigner_d_half(neck_list[q + 1][1:4], n_pairs=1))
        phi_q = Phi_ref.copy()
        phi_q[0:4, :] = u_l @ Phi_ref[0:4, :]
        phi_q[8 + 4 * nc + 4 : 8 + 4 * nc + 8, :] = u_r.conj().T @ Phi_ref[8 + 4 * nc + 4 : 8 + 4 * nc + 8, :]
        idx_q = np.arange(4 * n0_l, 4 * (n0_r + nn), dtype=np.int64)
        patch_modes.append(phi_q)
        patch_indices.append(idx_q)

    P = orthonormalize_overlapping_patches(patch_modes, patch_indices, D)
    return H, P, (Vx, Vy, Vz)


def downfold_spinor_monomer(
    dot_param: np.ndarray,
    Phi_ref: np.ndarray,
    config: Optional[SpinorCQDConfig] = None,
    *,
    include_velocity: bool = True,
) -> SchurDownfoldResult:
    """Schur-downfold a single local spinor CQD monomer (with nominal outer neck buffers)."""
    cfg = config if config is not None else SpinorCQDConfig()
    z_neck = np.zeros(4, dtype=np.float64)
    H_m, P_m, V_m = _build_spinor_open_cluster_and_basis([dot_param], [z_neck, z_neck], Phi_ref, cfg)
    return schur_downfold_cluster(
        H_m,
        P_m,
        cfg.midgap_E0_eV,
        velocity_ops=V_m if include_velocity else None,
    )


def downfold_spinor_dimer(
    dot_p: np.ndarray,
    dot_q: np.ndarray,
    neck_pq: np.ndarray,
    Phi_ref: np.ndarray,
    config: Optional[SpinorCQDConfig] = None,
    *,
    include_velocity: bool = True,
) -> SchurDownfoldResult:
    """Schur-downfold a local 2-dot spinor CQD dimer ``(p, q)`` connected by ``neck_pq``."""
    cfg = config if config is not None else SpinorCQDConfig()
    z_neck = np.zeros(4, dtype=np.float64)
    H_d, P_d, V_d = _build_spinor_open_cluster_and_basis([dot_p, dot_q], [z_neck, neck_pq, z_neck], Phi_ref, cfg)
    return schur_downfold_cluster(
        H_d,
        P_d,
        cfg.midgap_E0_eV,
        velocity_ops=V_d if include_velocity else None,
    )


def downfold_spinor_trimer(
    dot_l: np.ndarray,
    dot_c: np.ndarray,
    dot_r: np.ndarray,
    neck_lc: np.ndarray,
    neck_cr: np.ndarray,
    Phi_ref: np.ndarray,
    config: Optional[SpinorCQDConfig] = None,
    *,
    include_velocity: bool = False,
) -> SchurDownfoldResult:
    """Schur-downfold a local 3-dot spinor CQD trimer ``(l, c, r)``."""
    cfg = config if config is not None else SpinorCQDConfig()
    z_neck = np.zeros(4, dtype=np.float64)
    H_t, P_t, V_t = _build_spinor_open_cluster_and_basis(
        [dot_l, dot_c, dot_r], [z_neck, neck_lc, neck_cr, z_neck], Phi_ref, cfg
    )
    return schur_downfold_cluster(
        H_t,
        P_t,
        cfg.midgap_E0_eV,
        velocity_ops=V_t if include_velocity else None,
    )


def downfold_spinor_superlattice_local(
    sl: SpinorCQDSuperlattice,
    Phi_ref: np.ndarray,
    *,
    cluster_mode: str = "dimer",
    include_velocity: bool = True,
) -> WannierPatchSuperlattice:
    """Assemble an O(N_QD)-parallel Schur-downfolded ``WannierPatchSuperlattice``.

    Uses ZERO global ``O(D^3)`` matrix inverse:
    - ``cluster_mode='dimer'``: Monomer + additive nearest-neighbor 2-dot dimer excess
      ``H_on^(q) = H_mono^(q) + sum_{p in N(q)} (H_qq^(q,p) - H_mono^(q))``.
    - ``cluster_mode='trimer'`` (1D periodic/open chains): Local 3-dot trimer Schur
      including virtual next-nearest-neighbor super-exchange ``T_{q-1, q+1}``.
    """
    cfg = sl.config
    N = sl.dot_params.shape[0]
    m = int(Phi_ref.shape[1])

    if cluster_mode == "dimer":
        onsite = np.zeros((N, m, m), dtype=np.complex128)
        v_ons = np.zeros((3, N, m, m), dtype=np.complex128) if include_velocity else None
        mono_H: List[np.ndarray] = []
        mono_V: List[Optional[Tuple[np.ndarray, ...]]] = []
        for q in range(N):
            res_m = downfold_spinor_monomer(sl.dot_params[q], Phi_ref, cfg, include_velocity=include_velocity)
            mono_H.append(res_m.H_eff)
            mono_V.append(res_m.V_eff)
            onsite[q] = res_m.H_eff
            if include_velocity and res_m.V_eff is not None and v_ons is not None:
                for ax in range(3):
                    v_ons[ax, q] = res_m.V_eff[ax]

        n_edges = int(sl.edge_src.size)
        couplings = np.zeros((n_edges, m, m), dtype=np.complex128)
        v_cpl = np.zeros((3, n_edges, m, m), dtype=np.complex128) if include_velocity else None
        for e in range(n_edges):
            p = int(sl.edge_src[e])
            q = int(sl.edge_dst[e])
            res_d = downfold_spinor_dimer(
                sl.dot_params[p], sl.dot_params[q], sl.neck_params[e], Phi_ref, cfg, include_velocity=include_velocity
            )
            Hpp = res_d.H_eff[:m, :m]
            Hqq = res_d.H_eff[m:, m:]
            Tpq = res_d.H_eff[:m, m:]
            onsite[p] += Hpp - mono_H[p]
            onsite[q] += Hqq - mono_H[q]
            couplings[e] = Tpq
            if include_velocity and res_d.V_eff is not None and v_ons is not None and v_cpl is not None:
                for ax in range(3):
                    V_ax = res_d.V_eff[ax]
                    m_p = mono_V[p]
                    m_q = mono_V[q]
                    assert m_p is not None and m_q is not None
                    v_ons[ax, p] += V_ax[:m, :m] - m_p[ax]
                    v_ons[ax, q] += V_ax[m:, m:] - m_q[ax]
                    v_cpl[ax, e] = V_ax[:m, m:]

        return WannierPatchSuperlattice(
            n_qd=N,
            n_modes=m,
            onsite_blocks=onsite,
            edge_src=sl.edge_src,
            edge_dst=sl.edge_dst,
            coupling_blocks=couplings,
            grid_shape=sl.grid_shape,
            velocity_onsite=v_ons,
            velocity_couplings=v_cpl,
            velocity_edge_axes=sl.edge_axes,
        )

    if cluster_mode == "trimer":
        if len(sl.grid_shape) != 1 or not sl.periodic or N < 3:
            raise ValueError("cluster_mode='trimer' requires a 1D periodic chain with N >= 3.")
        onsite = np.zeros((N, m, m), dtype=np.complex128)
        nn_cpl = np.zeros((N, m, m), dtype=np.complex128)
        nnn_src = np.empty(N, dtype=np.int32)
        nnn_dst = np.empty(N, dtype=np.int32)
        nnn_cpl = np.zeros((N, m, m), dtype=np.complex128)
        for q in range(N):
            ql = (q - 1) % N
            qr = (q + 1) % N
            res_t = downfold_spinor_trimer(
                sl.dot_params[ql],
                sl.dot_params[q],
                sl.dot_params[qr],
                sl.neck_params[ql],
                sl.neck_params[q],
                Phi_ref,
                cfg,
                include_velocity=False,
            )
            Ht = res_t.H_eff
            onsite[q] = Ht[m : 2 * m, m : 2 * m]
            nn_cpl[ql] += 0.5 * Ht[0:m, m : 2 * m]
            nn_cpl[q] += 0.5 * Ht[m : 2 * m, 2 * m : 3 * m]
            nnn_src[q] = ql
            nnn_dst[q] = qr
            nnn_cpl[q] = Ht[0:m, 2 * m : 3 * m]
        all_src = np.concatenate([sl.edge_src, nnn_src])
        all_dst = np.concatenate([sl.edge_dst, nnn_dst])
        all_cpl = np.concatenate([nn_cpl, nnn_cpl], axis=0)
        return WannierPatchSuperlattice(
            n_qd=N,
            n_modes=m,
            onsite_blocks=onsite,
            edge_src=all_src,
            edge_dst=all_dst,
            coupling_blocks=all_cpl,
            grid_shape=sl.grid_shape,
        )

    raise ValueError(f"Unknown cluster_mode '{cluster_mode}'. Use 'dimer' or 'trimer'.")


# ---------------------------------------------------------------------------
# Testbench B: Real 3D Atomistic sp3s*+SOC HgTe/CdTe Necked Dimer / Chain
# ---------------------------------------------------------------------------

@dataclass
class AtomisticNeckedChainResult:
    """Real 3D ``AtomisticSKModel`` (``sp3s*+SOC``) necked HgTe/CdTe dimer/chain bundle."""

    geometry: AtomisticSupercell
    model: AtomisticSKModel
    n_dots: int
    H_gamma: sp.csr_matrix
    velocity_ops: Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]
    dot_core_dofs: List[np.ndarray]
    dot_overlap_dofs: List[np.ndarray]


def build_atomistic_velocity_operators(
    model: AtomisticSKModel,
    k_frac: Sequence[float] = (0.0, 0.0, 0.0),
) -> Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
    """Exact Peierls velocity operators ``hbar v_alpha = i [H, r_alpha]`` (eV·Å) for ``AtomisticSKModel``.

    Uses exact minimum-image lattice translations ``r_j + R @ A - r_i`` from
    ``model.real_space_blocks()`` so ``v_alpha`` is strictly Hermitian and TRS-odd at ``k=0``.
    """
    k = np.asarray(k_frac, dtype=np.float64)
    if k.shape != (3,) or not np.isfinite(k).all():
        raise ValueError("k_frac must be a finite 3-vector.")
    coords = model._coords_A[model.active_atom_indices]
    A = model.lattice
    ldim = model.local_dim
    D = model.dimension
    blocks = model.real_space_blocks(copy=False)

    out: List[sp.csr_matrix] = []
    for ax in range(3):
        rows_l: List[np.ndarray] = []
        cols_l: List[np.ndarray] = []
        vals_l: List[np.ndarray] = []
        for R, blk in blocks.items():
            coo = blk.tocoo()
            if coo.nnz == 0:
                continue
            ai = coo.row // ldim
            aj = coo.col // ldim
            R_shift = float(R[0] * A[0, ax] + R[1] * A[1, ax] + R[2] * A[2, ax])
            dr = coords[aj, ax] + R_shift - coords[ai, ax]
            phase = complex(np.exp(2j * np.pi * (k[0] * R[0] + k[1] * R[1] + k[2] * R[2])))
            vals = (1j * phase) * dr * coo.data
            keep = np.abs(vals) > 1e-15
            if np.any(keep):
                rows_l.append(coo.row[keep].astype(np.int32))
                cols_l.append(coo.col[keep].astype(np.int32))
                vals_l.append(vals[keep].astype(np.complex128))
        if rows_l:
            Vm = sp.coo_matrix(
                (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                shape=(D, D),
                dtype=np.complex128,
            ).tocsr()
            Vm.sum_duplicates()
            Vm.eliminate_zeros()
            Vm.sort_indices()
        else:
            Vm = sp.csr_matrix((D, D), dtype=np.complex128)
        out.append(Vm)
    return (out[0], out[1], out[2])


def build_atomistic_necked_chain(
    n_dots: int = 2,
    *,
    n_x_per_dot: int = 4,
    n_xy: int = 2,
    dot_radius_frac: float = 0.34,
    neck_radius_frac: float = 0.16,
    patch_half_width_dots: float = 0.68,
    params: ZincblendeSKParams = HALASZ_BALENTS_2012_SP3S_STAR,
    periodic: Tuple[bool, bool, bool] = (True, True, True),
) -> AtomisticNeckedChainResult:
    """Build a real 3D zincblende ``AtomisticSKModel`` (``sp3s*+SOC``) necked HgTe/CdTe chain.

    Places ``n_dots`` spherical HgTe quantum dots along ``x`` connected by covalent
    HgTe necks inside a coherent CdTe zincblende barrier matrix, with 10 spin-orbitals
    per atom in ``kane3d`` alternating-spin ordering.
    """
    nd = int(n_dots)
    if nd < 1:
        raise ValueError(f"n_dots must be >= 1, got {n_dots}.")
    geom = build_zincblende_supercell(
        morphology="bulk",
        n=(nd * int(n_x_per_dot), int(n_xy), int(n_xy)),
        bulk_cation="Hg",
    )
    Lx, Ly, Lz = (float(x) for x in np.diag(geom.vectors_A))
    L_dot = Lx / float(nd)
    coords = geom.frac @ geom.vectors_A
    dy = coords[:, 1] - 0.5 * Ly
    dy -= np.round(dy / Ly) * Ly
    dz = coords[:, 2] - 0.5 * Lz
    dz -= np.round(dz / Lz) * Lz
    r_yz = np.sqrt(dy * dy + dz * dz)
    x_mod = np.mod(coords[:, 0], L_dot) - 0.5 * L_dot
    r_dot = np.sqrt(x_mod * x_mod + dy * dy + dz * dz)

    core_mask = (r_dot <= float(dot_radius_frac) * L_dot) | (r_yz <= float(neck_radius_frac) * Ly)
    is_anion = geom.basis_index < 4
    core_cat = params.cations[0]
    barrier_cat = params.cations[1] if len(params.cations) > 1 else params.cations[0]
    elements = np.where(is_anion, params.anion, np.where(core_mask, core_cat, barrier_cat))
    species = tuple(sorted(set(elements.tolist())))
    geom.core_mask = core_mask
    geom.species = species
    geom.species_codes = np.searchsorted(species, elements).astype(np.uint8)
    geom.morphology = "necked_dot_chain"

    model = AtomisticSKModel(
        geom,
        params,
        spin=True,
        atomic_soc=True,
        periodic=periodic,
    )
    H_gamma = model.hamiltonian((0.0, 0.0, 0.0), sparse=True)
    V_ops = build_atomistic_velocity_operators(model, (0.0, 0.0, 0.0))

    ldim = model.local_dim
    fx = geom.frac[:, 0]
    dot_core_dofs: List[np.ndarray] = []
    dot_overlap_dofs: List[np.ndarray] = []
    hw_frac = float(patch_half_width_dots) / float(nd)
    core_hw_frac = float(dot_radius_frac) / float(nd)

    for q in range(nd):
        center_fx = (q + 0.5) / float(nd)
        dx = np.abs(fx - center_fx)
        if periodic[0]:
            dx = np.minimum(dx, 1.0 - dx)
        ov_atoms = np.flatnonzero(dx <= hw_frac)
        c_atoms = np.flatnonzero(dx <= core_hw_frac)
        dot_overlap_dofs.append(
            np.concatenate([np.arange(ldim * a, ldim * a + ldim, dtype=np.int64) for a in ov_atoms])
        )
        dot_core_dofs.append(
            np.concatenate([np.arange(ldim * a, ldim * a + ldim, dtype=np.int64) for a in c_atoms])
        )

    return AtomisticNeckedChainResult(
        geometry=geom,
        model=model,
        n_dots=nd,
        H_gamma=H_gamma,
        velocity_ops=V_ops,
        dot_core_dofs=dot_core_dofs,
        dot_overlap_dofs=dot_overlap_dofs,
    )


# ---------------------------------------------------------------------------
# Multi-Pivot Bordered Wannier-Schur & T0-G2 Three-Branch Resolvent-NSA (WO-4)
# ---------------------------------------------------------------------------

_COULOMB_KE_EV_NM: float = 1.439964547842567  # e^2 / (4 pi eps0) in eV*nm (CODATA 2018)


@dataclass(frozen=True)
class ResolventRemainderDiagnostic:
    """Explicit Path P3 resolvent remainder diagnostic ``||V||^2 h^2 / [d^2 (d - h)]``.

    Parameters
    ----------
    coupling_norm_2_eV : float
        Spectral norm ``||V||_2 = ||(I - P P^H) H P||_2`` in eV.
    coupling_norm_fro_eV : float
        Frobenius norm ``||V||_F`` in eV.
    window_half_width_h_eV : float
        Multi-pivot effective half-width ``h = max_j min_k |E_j - sigma_k|`` in eV.
    complement_gap_d_eV : float
        Distance ``d = min_k dist(sigma_k, spec(H_QQ))`` to nearest complement pole in eV.
    remainder_bound_eV : float
        Evaluated bound ``||V||_2^2 * h^2 / (d^2 * (d - h))`` when ``d > h``, else ``inf``.
    pole_intrusion_detected : bool
        True when ``d <= h`` (complement pole intrudes into expansion radius).
    single_pivot_h_eV : float
        Comparative single-pivot half-width ``max_j |E_j - sigma_0|`` in eV.
    single_pivot_remainder_bound_eV : float
        Comparative single-pivot remainder bound in eV (``inf`` when ``d_0 <= h_single``).
    pivots_eV : Tuple[float, ...]
        Energy shift pivots ``(sigma_1, ..., sigma_K)`` in eV.
    """

    coupling_norm_2_eV: float
    coupling_norm_fro_eV: float
    window_half_width_h_eV: float
    complement_gap_d_eV: float
    remainder_bound_eV: float
    pole_intrusion_detected: bool
    single_pivot_h_eV: float
    single_pivot_remainder_bound_eV: float
    pivots_eV: Tuple[float, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "coupling_norm_2_eV": self.coupling_norm_2_eV,
            "coupling_norm_fro_eV": self.coupling_norm_fro_eV,
            "window_half_width_h_eV": self.window_half_width_h_eV,
            "complement_gap_d_eV": self.complement_gap_d_eV,
            "remainder_bound_eV": (
                None if not math.isfinite(self.remainder_bound_eV) else self.remainder_bound_eV
            ),
            "remainder_bound_finite": math.isfinite(self.remainder_bound_eV),
            "pole_intrusion_detected": self.pole_intrusion_detected,
            "single_pivot_h_eV": self.single_pivot_h_eV,
            "single_pivot_remainder_bound_eV": (
                None
                if not math.isfinite(self.single_pivot_remainder_bound_eV)
                else self.single_pivot_remainder_bound_eV
            ),
            "pivots_eV": list(self.pivots_eV),
        }


def compute_resolvent_remainder_diagnostic(
    coupling_norm_2_eV: float,
    coupling_norm_fro_eV: float,
    target_energies_eV: Sequence[float] | np.ndarray,
    pivots_eV: Sequence[float],
    complement_gaps_per_pivot_eV: Sequence[float],
    *,
    energy_window_eV: Optional[Tuple[float, float]] = None,
) -> ResolventRemainderDiagnostic:
    """Evaluate ``||V||^2 h^2 / [d^2 (d - h)]`` per target energy and across every Voronoi window cell."""
    v2 = max(0.0, float(coupling_norm_2_eV))
    vf = max(0.0, float(coupling_norm_fro_eV))
    pivs = tuple(float(s) for s in pivots_eV)
    if len(pivs) == 0:
        raise ValueError("pivots_eV must contain at least one shift pivot.")
    e_arr = np.asarray(target_energies_eV, dtype=np.float64).ravel()
    piv_arr = np.asarray(pivs, dtype=np.float64)
    gaps_arr = np.maximum(0.0, np.asarray(complement_gaps_per_pivot_eV, dtype=np.float64).ravel())
    if gaps_arr.size != piv_arr.size:
        raise ValueError("complement_gaps_per_pivot_eV length must match pivots_eV.")

    d_min = float(np.min(gaps_arr))
    d_0 = float(gaps_arr[0])

    h_pairs_h: List[float] = []
    h_pairs_d: List[float] = []

    if e_arr.size > 0:
        dist_mat = np.abs(e_arr[:, None] - piv_arr[None, :])
        # On exact midpoint ties, check ALL tied pivots symmetrically
        min_dists = np.min(dist_mat, axis=1)
        for i_e in range(e_arr.size):
            tied_js = np.flatnonzero(np.abs(dist_mat[i_e] - min_dists[i_e]) <= 1e-14)
            for j_t in tied_js:
                h_pairs_h.append(float(dist_mat[i_e, j_t]))
                h_pairs_d.append(float(gaps_arr[j_t]))

    if energy_window_eV is not None:
        a_w, b_w = float(energy_window_eV[0]), float(energy_window_eV[1])
        if b_w > a_w:
            order = np.argsort(piv_arr)
            p_sorted = piv_arr[order]
            g_sorted = gaps_arr[order]
            n_p = p_sorted.size
            for r in range(n_p):
                left_b = a_w if r == 0 else max(a_w, min(b_w, 0.5 * (p_sorted[r - 1] + p_sorted[r])))
                right_b = b_w if r == n_p - 1 else max(a_w, min(b_w, 0.5 * (p_sorted[r] + p_sorted[r + 1])))
                if right_b > left_b or (a_w <= p_sorted[r] <= b_w):
                    h_cell = max(abs(float(p_sorted[r]) - left_b), abs(right_b - float(p_sorted[r])))
                    h_pairs_h.append(float(h_cell))
                    h_pairs_d.append(float(g_sorted[r]))

    if not h_pairs_h:
        h_multi = 0.0
        h_single = 0.0
        intrusion = bool(d_min <= 0.0)
        rem_multi = math.inf if intrusion else 0.0
    else:
        h_vec = np.asarray(h_pairs_h, dtype=np.float64)
        d_vec = np.asarray(h_pairs_d, dtype=np.float64)
        h_multi = float(np.max(h_vec))
        s_targets = e_arr
        if energy_window_eV is not None:
            s_targets = np.concatenate([e_arr, np.asarray([energy_window_eV[0], energy_window_eV[1]], dtype=np.float64)])
        h_single = float(np.max(np.abs(s_targets - piv_arr[0]))) if s_targets.size > 0 else 0.0
        intrusion = bool(np.any(d_vec <= h_vec) or d_min <= 0.0)
        if intrusion:
            rem_multi = math.inf
        else:
            rems = (v2 * v2) * (h_vec * h_vec) / ((d_vec * d_vec) * (d_vec - h_vec))
            rem_multi = float(np.max(rems))

    if d_0 <= h_single or d_0 <= 0.0:
        rem_single = math.inf
    else:
        rem_single = float((v2 * v2) * (h_single * h_single) / ((d_0 * d_0) * (d_0 - h_single)))

    return ResolventRemainderDiagnostic(
        coupling_norm_2_eV=v2,
        coupling_norm_fro_eV=vf,
        window_half_width_h_eV=h_multi,
        complement_gap_d_eV=d_min,
        remainder_bound_eV=rem_multi,
        pole_intrusion_detected=intrusion,
        single_pivot_h_eV=h_single,
        single_pivot_remainder_bound_eV=rem_single,
        pivots_eV=pivs,
    )


@dataclass
class MultiPivotBorderedSchurResult:
    """Result container for multi-pivot bordered Wannier-Schur downfolding."""

    H_eff: np.ndarray
    W_dressed: np.ndarray
    H_bordered: np.ndarray
    W_bordered: np.ndarray
    H_PP: np.ndarray
    V_eff: Optional[Tuple[np.ndarray, ...]]
    pivots_eV: Tuple[float, ...]
    krylov_order_used: int
    window_eigenvalues_eV: np.ndarray
    window_eigenvectors_full: np.ndarray
    window_residuals_eV: np.ndarray
    max_full_residual_eV: float
    orthogonality_defect: float
    n_ghosts_filtered: int
    remainder_diagnostic: ResolventRemainderDiagnostic
    raw_hermiticity_err: float
    raw_trs_err: float
    final_hermiticity_err: float
    final_trs_err: float
    solver_path: str


def _canonicalize_kramers_basis(
    U_raw: np.ndarray,
    *,
    seed_P: Optional[np.ndarray] = None,
    svd_tol: float = 1e-11,
) -> np.ndarray:
    """Construct an exact Kramers-paired orthonormal basis ``[v_1, T v_1, ...]``.

    Preserves ``seed_P`` as the leading ``m`` columns when ``seed_P`` is supplied
    (requires ``seed_P`` to be orthonormal and Kramers-paired). Uses a preallocated
    contiguous buffer and terminates immediately if the full Hilbert space ``D`` is spanned.
    """
    D = int(U_raw.shape[0])
    m0 = 0 if seed_P is None else int(seed_P.shape[1])
    max_cols = min(D - (D % 2), m0 + 2 * int(U_raw.shape[1]))
    if max_cols <= 0:
        return np.empty((D, 0), dtype=np.complex128)

    W_buf = np.empty((D, max_cols), dtype=np.complex128)
    n_cur = 0
    if seed_P is not None and m0 > 0:
        W_buf[:, :m0] = seed_P
        n_cur = m0

    tol_f = float(svd_tol)
    for j in range(U_raw.shape[1]):
        if n_cur + 2 > max_cols:
            break
        u = np.asarray(U_raw[:, j], dtype=np.complex128).copy()
        orig_nrm = float(np.linalg.norm(u))
        if orig_nrm <= tol_f:
            continue
        if n_cur > 0:
            S = W_buf[:, :n_cur]
            u = u - S @ (S.conj().T @ u)
            u = u - S @ (S.conj().T @ u)
        nrm = float(np.linalg.norm(u))
        if nrm <= max(tol_f, 1e-8 * orig_nrm):
            continue
        u = u / nrm
        if n_cur > 0:
            S = W_buf[:, :n_cur]
            u = u - S @ (S.conj().T @ u)
            nrm2 = float(np.linalg.norm(u))
            if nrm2 <= 0.5:
                continue
            u = u / nrm2
        tu = apply_time_reversal(u)
        W_buf[:, n_cur] = u
        W_buf[:, n_cur + 1] = tu
        n_cur += 2
    return W_buf[:, :n_cur].copy()


def _kramers_pair_hermitian_eigensystem(
    H_sym: np.ndarray,
    *,
    deg_tol: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Diagonalize TRS-even ``H_sym`` with exact Kramers-paired eigenvectors ``u_{2q+1} = J u_{2q}^*``.

    Guarantees global orthonormality (``< 1e-14``) and exact symplectic pairing
    ``u_{2q+1} == apply_time_reversal(u_{2q})`` even inside high-multiplicity degeneracies.
    """
    dim = int(H_sym.shape[0])
    evals, evecs = linalg.eigh(H_sym)
    W_cur: Optional[np.ndarray] = None

    idx = 0
    while idx < dim:
        end = idx + 2
        while end < dim and abs(float(evals[end]) - float(evals[end - 2])) <= float(deg_tol):
            end += 2
        end = min(end, dim)
        V_deg = evecs[:, idx:end]
        W_next = _canonicalize_kramers_basis(V_deg, seed_P=W_cur, svd_tol=1e-12)
        if W_next.shape[1] < end:
            P_deg = V_deg @ V_deg.conj().T
            W_next = _canonicalize_kramers_basis(P_deg, seed_P=W_next, svd_tol=1e-12)
        W_cur = W_next[:, :end]
        idx = end

    assert W_cur is not None and W_cur.shape == (dim, dim)
    evals_paired = evals.copy()
    for q in range(dim // 2):
        e_avg = 0.5 * (evals[2 * q] + evals[2 * q + 1])
        evals_paired[2 * q] = e_avg
        evals_paired[2 * q + 1] = e_avg
    return evals_paired, W_cur


def _auto_dual_band_edge_pivots(
    H_PP: np.ndarray,
    *,
    energy_window_eV: Optional[Tuple[float, float]] = None,
    pivot_offset_eV: float = 0.015,
) -> Tuple[float, ...]:
    """Select valence-side and conduction-side shift pivots from bare ``H_PP``."""
    ev = linalg.eigvalsh(0.5 * (H_PP + H_PP.conj().T))
    m = ev.size
    half = max(1, m // 2)
    off = abs(float(pivot_offset_eV))
    if energy_window_eV is not None:
        a_w, b_w = float(energy_window_eV[0]), float(energy_window_eV[1])
        span = b_w - a_w
        in_w = ev[(ev > a_w) & (ev < b_w)]
        if span >= 0.45 and in_w.size >= 4:
            # Wide window: partition [a_w, b_w] into 6 equal Voronoi cells with cell-centered pivots
            # so union_j [sigma_j - h_j, sigma_j + h_j] == [a_w, b_w] with h_j = span / 12.
            return tuple(a_w + ((2.0 * j + 1.0) / 12.0) * span for j in range(6))
        if in_w.size >= 2:
            h_in = max(1, in_w.size // 2)
            sig_v = float(np.median(in_w[:h_in])) - off
            sig_c = float(np.median(in_w[h_in:])) + off
            if abs(sig_c - sig_v) >= 1e-4:
                return (sig_v, sig_c)
    sig_v = float(np.median(ev[:half])) - off
    sig_c = float(np.median(ev[half:])) + off
    if abs(sig_c - sig_v) < 1e-4:
        sig_v = float(ev[0]) - max(off, 0.05)
        sig_c = float(ev[-1]) + max(off, 0.05)
    return (sig_v, sig_c)


class MultiPivotBorderedSchur:
    """Multi-Pivot Bordered Wannier-Schur downfolding engine (Path P3, WO-4).

    Eliminates single-pivot opposite-edge blowup (e.g. ``140.94 meV`` conduction
    blowup after valence recentering on strong-necking cells) by combining
    valence-edge and conduction-edge bordered shift spaces with Kramers-paired
    orthonormalization, Löwdin-Procrustes Wannier-gauge contraction onto ``(m, m)``,
    explicit resolvent remainder bound ``||V||^2 h^2 / [d^2 (d - h)]``, and exact
    full-space residual ghost filtering.
    """

    def __init__(
        self,
        *,
        pivots_eV: Optional[Sequence[float]] = None,
        krylov_order: int = 2,
        max_krylov_order: int = 6,
        target_residual_eV: Optional[float] = 1e-8,
        pivot_offset_eV: float = 0.015,
        ghost_residual_cutoff_eV: float = 5e-2,
        trs_tol: float = 1e-12,
        check_trs: bool = True,
        dense_threshold: int = 1200,
    ) -> None:
        if int(krylov_order) < 1:
            raise ValueError(f"krylov_order must be >= 1, got {krylov_order}.")
        self.pivots_eV: Optional[Tuple[float, ...]] = (
            None if pivots_eV is None else tuple(float(x) for x in pivots_eV)
        )
        if self.pivots_eV is not None and len(self.pivots_eV) == 0:
            raise ValueError("pivots_eV cannot be empty when explicitly supplied.")
        self.krylov_order = int(krylov_order)
        self.max_krylov_order = max(int(max_krylov_order), self.krylov_order)
        self.target_residual_eV = None if target_residual_eV is None else float(target_residual_eV)
        self.pivot_offset_eV = float(pivot_offset_eV)
        self.ghost_residual_cutoff_eV = float(ghost_residual_cutoff_eV)
        self.trs_tol = float(trs_tol)
        self.check_trs = bool(check_trs)
        self.dense_threshold = int(dense_threshold)

    def downfold(
        self,
        H_cluster: Union[np.ndarray, sp.spmatrix],
        P: np.ndarray,
        *,
        pivots_eV: Optional[Sequence[float]] = None,
        energy_window_eV: Optional[Tuple[float, float]] = None,
        velocity_ops: Optional[Sequence[Union[np.ndarray, sp.spmatrix]]] = None,
        target_residual_eV: Optional[float] = None,
    ) -> MultiPivotBorderedSchurResult:
        """Execute multi-pivot bordered Wannier-Schur downfolding on ``(H_cluster, P)``."""
        P_arr = np.asarray(P, dtype=np.complex128)
        if P_arr.ndim != 2:
            raise ValueError(f"P must be a 2D array (D, m), got shape {P_arr.shape}.")
        D, m = P_arr.shape
        if H_cluster.shape != (D, D):
            raise ValueError(f"H_cluster shape {H_cluster.shape} incompatible with P shape {P_arr.shape}.")
        if m <= 0 or m >= D or (m % 2) != 0:
            raise ValueError(f"Active dimension m={m} must be even and satisfy 0 < m < D={D}.")

        ortho_P = float(np.max(np.abs(P_arr.conj().T @ P_arr - np.eye(m, dtype=np.complex128))))
        if ortho_P > 1e-10:
            raise ValueError(f"Projector P must have orthonormal columns; ||P^H P - I||_max = {ortho_P:.2e}.")

        # Verify P is Kramers-paired; if columns are not already [v, T v], canonicalize P_seed
        tp_err = float(
            np.max(
                np.abs(
                    apply_time_reversal(P_arr[:, 0::2]) - P_arr[:, 1::2]
                )
            )
        )
        if tp_err <= 1e-10:
            P_seed = P_arr
            seed_is_input_P = True
        else:
            P_seed = _canonicalize_kramers_basis(P_arr, seed_P=None)
            if P_seed.shape[1] != m:
                raise ValueError("Input P does not span an m-dimensional Kramers-invariant subspace.")
            seed_is_input_P = False

        HP = H_cluster @ P_arr
        H_PP = 0.5 * (P_arr.conj().T @ HP + (P_arr.conj().T @ HP).conj().T)
        R_P = HP - P_arr @ H_PP  # = Q H_QP
        v_norm_2 = float(linalg.svdvals(R_P)[0]) if R_P.size > 0 else 0.0
        v_norm_fro = float(np.linalg.norm(R_P, ord="fro"))

        if pivots_eV is not None:
            pivs = tuple(float(s) for s in pivots_eV)
            if len(pivs) == 0:
                raise ValueError("pivots_eV must contain at least one pivot.")
        elif self.pivots_eV is not None:
            pivs = self.pivots_eV
        else:
            pivs = _auto_dual_band_edge_pivots(
                H_PP,
                energy_window_eV=energy_window_eV,
                pivot_offset_eV=self.pivot_offset_eV,
            )

        tgt_res = self.target_residual_eV if target_residual_eV is None else float(target_residual_eV)
        max_ord = self.max_krylov_order if tgt_res is not None else self.krylov_order

        # Build reusable per-pivot bordered Q-resolvent solvers: B -> Q (sigma I - H_QQ)^{-1} Q^H B
        pivot_solvers: List[Any] = []
        comp_gaps: List[float] = []
        solver_path = "dense_qr_multipivot"

        if (not sp.issparse(H_cluster)) or (D <= self.dense_threshold):
            H_dense = (
                H_cluster.toarray() if sp.issparse(H_cluster) else np.asarray(H_cluster, dtype=np.complex128)
            )
            Q_full, _ = np.linalg.qr(P_seed, mode="complete")
            Q = Q_full[:, m:]
            H_QQ = Q.conj().T @ (H_dense @ Q)
            H_QQ = 0.5 * (H_QQ + H_QQ.conj().T)
            evals_Q, evecs_Q = linalg.eigh(H_QQ)

            for sig in pivs:
                diff_Q = float(sig) - evals_Q
                comp_gaps.append(float(np.min(np.abs(diff_Q))) if diff_Q.size > 0 else math.inf)
                # Safeguard exact pole coincidence at 1e-12 eV
                inv_diff = np.where(np.abs(diff_Q) > 1e-12, 1.0 / np.where(np.abs(diff_Q) > 1e-12, diff_Q, 1.0), 0.0)

                def _make_dense_q_solver(inv_d: np.ndarray) -> Any:
                    def _solve_q(rhs_block: np.ndarray) -> np.ndarray:
                        q_rhs = evecs_Q.conj().T @ (Q.conj().T @ rhs_block)
                        return Q @ (evecs_Q @ (inv_d[:, None] * q_rhs))

                    return _solve_q

                pivot_solvers.append(_make_dense_q_solver(inv_diff))
        else:
            H_csc = H_cluster.tocsc()
            I_csc = sp.eye(D, format="csc", dtype=np.complex128)
            used_full_bordered = False
            for sig in pivs:
                M_csc = float(sig) * I_csc - H_csc
                q_solver = None
                try:
                    lu = splu(M_csc, permc_spec="COLAMD")
                    U_P = lu.solve(P_seed)
                    G_PP = P_seed.conj().T @ U_P
                    if np.linalg.cond(G_PP) < 1e9:
                        def _make_woodbury_solver(
                            lu_obj: Any, u_p: np.ndarray, g_pp: np.ndarray
                        ) -> Any:
                            def _solve_q(rhs_block: np.ndarray) -> np.ndarray:
                                rhs_q = rhs_block - P_seed @ (P_seed.conj().T @ rhs_block)
                                u_b = lu_obj.solve(rhs_q)
                                lam = linalg.solve(g_pp, P_seed.conj().T @ u_b)
                                x_out = u_b - u_p @ lam
                                return x_out - P_seed @ (P_seed.conj().T @ x_out)

                            return _solve_q

                        cand_solver = _make_woodbury_solver(lu, U_P, G_PP)
                        # Verify bordered residual on R_P
                        x_test = cand_solver(R_P)
                        res_chk = (float(sig) * x_test - (H_csc @ x_test)) - (
                            R_P - P_seed @ (P_seed.conj().T @ R_P)
                        )
                        res_chk = res_chk - P_seed @ (P_seed.conj().T @ res_chk)
                        rel_chk = float(np.linalg.norm(res_chk, ord="fro")) / max(v_norm_fro, 1.0)
                        if rel_chk < 1e-8:
                            q_solver = cand_solver
                except (RuntimeError, linalg.LinAlgError):
                    q_solver = None

                if q_solver is None:
                    used_full_bordered = True
                    P_sp = sp.csc_matrix(P_seed)
                    zero_mm = sp.csc_matrix((m, m), dtype=np.complex128)
                    K_sp = sp.bmat([[M_csc, P_sp], [P_sp.conj().T, zero_mm]], format="csc")
                    lu_b = splu(K_sp, permc_spec="COLAMD")

                    def _make_bordered_solver(lu_b_obj: Any) -> Any:
                        def _solve_q(rhs_block: np.ndarray) -> np.ndarray:
                            rhs_q = rhs_block - P_seed @ (P_seed.conj().T @ rhs_block)
                            full_rhs = np.vstack(
                                [rhs_q, np.zeros((m, rhs_q.shape[1]), dtype=np.complex128)]
                            )
                            sol = lu_b_obj.solve(full_rhs)[:D, :]
                            return sol - P_seed @ (P_seed.conj().T @ sol)

                        return _solve_q

                    q_solver = _make_bordered_solver(lu_b)

                pivot_solvers.append(q_solver)

                # Certified Lanczos spectral norm ||Q (sigma I - H_QQ)^{-1} Q^H||_2 = 1 / d_k
                # using a deterministic full-support Gaussian starting vector projected onto Q
                # so even uncoupled complement intruder modes (R_P = 0) are detected; fail closed on non-convergence.
                def _q_herm_mv(vec: np.ndarray, _qs: Any = q_solver) -> np.ndarray:
                    v_q = vec.reshape(D, 1)
                    v_q = v_q - P_seed @ (P_seed.conj().T @ v_q)
                    out_v = _qs(v_q)
                    out_v = out_v - P_seed @ (P_seed.conj().T @ out_v)
                    return out_v.ravel()

                rng_gap = np.random.default_rng(104729)
                v0_full = rng_gap.standard_normal(D) + 1j * rng_gap.standard_normal(D)
                v0_full = v0_full - (P_seed @ (P_seed.conj().T @ v0_full[:, None])).ravel()
                v0_norm = float(np.linalg.norm(v0_full))
                if v0_norm <= 1e-15:
                    comp_gaps.append(0.0)
                else:
                    v0_full = v0_full / v0_norm
                    q_linop = sp.linalg.LinearOperator(
                        (D, D), matvec=_q_herm_mv, rmatvec=_q_herm_mv, dtype=np.complex128
                    )
                    k_eig = min(2, max(1, D - m - 1))
                    try:
                        if D - m <= 4:
                            # Tiny complement: exact dense norm of q_linop
                            Q_eye = np.eye(D, dtype=np.complex128) - P_seed @ P_seed.conj().T
                            W_q = q_solver(Q_eye)
                            W_q = W_q - P_seed @ (P_seed.conj().T @ W_q)
                            sv_q = linalg.svdvals(W_q)
                            norm_est = float(sv_q[0]) if sv_q.size > 0 else 0.0
                        else:
                            ev_q = sp.linalg.eigsh(
                                q_linop,
                                k=k_eig,
                                which="LM",
                                tol=1e-4,
                                v0=v0_full,
                                maxiter=max(120, 6 * m),
                                return_eigenvectors=False,
                            )
                            norm_est = float(np.max(np.abs(ev_q))) * (1.0 + 1e-3)
                        comp_gaps.append((1.0 / norm_est) if norm_est > 1e-15 else math.inf)
                    except Exception:
                        # Fail closed: uncertified complement gap triggers pole intrusion guard
                        comp_gaps.append(0.0)

            solver_path = "sparse_bordered_lu_multipivot" if used_full_bordered else "sparse_woodbury_bordered_multipivot"

        # Iteratively build Krylov-bordered blocks up to krylov_order (or adaptive target_residual_eV)
        R_seed = H_cluster @ P_seed - P_seed @ (P_seed.conj().T @ (H_cluster @ P_seed))
        cur_blocks_per_pivot = [R_seed for _ in pivs]
        W_bordered = P_seed.copy()
        krylov_used = 0
        evals_b = np.empty(0, dtype=np.float64)
        evecs_b = np.empty((0, 0), dtype=np.complex128)
        H_bordered = np.empty((0, 0), dtype=np.complex128)
        HW_b = np.empty((D, 0), dtype=np.complex128)
        res_all = np.empty(0, dtype=np.float64)

        for ord_step in range(1, max_ord + 1):
            krylov_used = ord_step
            new_blocks: List[np.ndarray] = []
            next_per_pivot: List[np.ndarray] = []
            for p_idx, q_sol in enumerate(pivot_solvers):
                X_step = q_sol(cur_blocks_per_pivot[p_idx])
                new_blocks.append(X_step)
                next_per_pivot.append(X_step)
            cur_blocks_per_pivot = next_per_pivot

            W_bordered = _canonicalize_kramers_basis(
                np.hstack(new_blocks),
                seed_P=W_bordered,
            )
            HW_b = H_cluster @ W_bordered
            H_b_raw = W_bordered.conj().T @ HW_b
            H_bordered = 0.5 * (H_b_raw + H_b_raw.conj().T)

            if ord_step >= self.krylov_order:
                evals_b, evecs_b = linalg.eigh(H_bordered)
                # Compute full-space Ritz residuals without any additional H matvec!
                ritz_HW = HW_b @ evecs_b
                ritz_EW = W_bordered @ (evecs_b * evals_b[None, :])
                res_all = np.linalg.norm(ritz_HW - ritz_EW, axis=0)

                if tgt_res is None or ord_step >= max_ord:
                    break
                if energy_window_eV is not None:
                    a_w, b_w = float(energy_window_eV[0]), float(energy_window_eV[1])
                    in_mask = (evals_b > a_w) & (evals_b < b_w) & (res_all < self.ghost_residual_cutoff_eV)
                    cur_max_res = float(np.max(res_all[in_mask])) if np.any(in_mask) else float(np.min(res_all))
                else:
                    # Top-m states with largest bare-P overlap
                    p_ov = np.sum(np.abs(evecs_b[:m, :]) ** 2, axis=0)
                    top_m_idx = np.argsort(-p_ov)[:m]
                    cur_max_res = float(np.max(res_all[top_m_idx]))
                if cur_max_res <= tgt_res:
                    break

        ortho_defect = float(
            np.max(np.abs(W_bordered.conj().T @ W_bordered - np.eye(W_bordered.shape[1], dtype=np.complex128)))
        )

        # Extract ghost-filtered in-window states (when energy_window_eV is provided)
        n_ghosts = 0
        if energy_window_eV is not None:
            a_w, b_w = float(energy_window_eV[0]), float(energy_window_eV[1])
            cand_mask = (evals_b > a_w) & (evals_b < b_w)
            ghost_mask = cand_mask & (res_all >= self.ghost_residual_cutoff_eV)
            n_ghosts = int(np.sum(ghost_mask))
            win_mask = cand_mask & (res_all < self.ghost_residual_cutoff_eV)
            win_idx = np.flatnonzero(win_mask)
        else:
            win_idx = np.empty(0, dtype=np.int64)

        # Select m Kramers-paired Ritz states for the (m, m) Wannier-gauge H_eff contraction
        m_b = W_bordered.shape[1]
        n_pairs_b = m_b // 2
        n_pairs_target = m // 2
        # Symmetrize H_bordered under exact TRS and diagonalize in strict Kramers-paired basis
        H_b_sym = symmetrize_hermitian_trs(H_bordered, parity=1)
        evals_sym, evecs_sym = _kramers_pair_hermitian_eigensystem(H_b_sym)
        res_sym = np.linalg.norm((HW_b @ evecs_sym) - W_bordered @ (evecs_sym * evals_sym[None, :]), axis=0)
        p_weight_col = np.sum(np.abs(evecs_sym[:m, :]) ** 2, axis=0)

        pair_scores: List[Tuple[int, float, int]] = []
        for q in range(n_pairs_b):
            e_pair = 0.5 * float(evals_sym[2 * q] + evals_sym[2 * q + 1])
            r_pair = max(float(res_sym[2 * q]), float(res_sym[2 * q + 1]))
            w_pair = 0.5 * float(p_weight_col[2 * q] + p_weight_col[2 * q + 1])
            is_ghost = r_pair >= self.ghost_residual_cutoff_eV
            if energy_window_eV is not None:
                a_w, b_w = float(energy_window_eV[0]), float(energy_window_eV[1])
                in_w = (e_pair > a_w) and (e_pair < b_w) and (not is_ghost)
                if in_w:
                    tier = 0
                    score = -w_pair
                elif not is_ghost:
                    tier = 1
                    dist_w = min(abs(e_pair - a_w), abs(e_pair - b_w))
                    score = -w_pair + 0.1 * dist_w
                else:
                    tier = 2
                    score = r_pair
            else:
                tier = 0 if (not is_ghost or w_pair > 0.25) else 1
                score = -w_pair
            pair_scores.append((tier, score, q))

        pair_scores.sort(key=lambda t: (t[0], t[1], t[2]))
        chosen_pairs = sorted(t[2] for t in pair_scores[:n_pairs_target])
        chosen_cols: List[int] = []
        for q in chosen_pairs:
            chosen_cols.extend([2 * q, 2 * q + 1])
        U_sel = evecs_sym[:, chosen_cols]  # (m_b, m)

        # Symplectic TRS-invariant rank-m spectral projector inside W_bordered
        Pi_sub = symmetrize_hermitian_trs(U_sel @ U_sel.conj().T, parity=1)
        # Löwdin-Procrustes projection of input P onto span(W_bordered @ Pi_sub)
        if seed_is_input_P:
            C_proj = Pi_sub[:, :m].copy()
        else:
            C_proj = Pi_sub @ (W_bordered.conj().T @ P_arr)
        S_P = 0.5 * (C_proj.conj().T @ C_proj + (C_proj.conj().T @ C_proj).conj().T)
        s_eigs, s_vecs = linalg.eigh(S_P)

        if float(np.min(s_eigs)) > 1e-5:
            S_inv_sqrt = (s_vecs * (1.0 / np.sqrt(s_eigs))) @ s_vecs.conj().T
            if seed_is_input_P:
                S_inv_sqrt = symmetrize_hermitian_trs(S_inv_sqrt, parity=1)
            C_dressed = C_proj @ S_inv_sqrt
            W_dressed = W_bordered @ C_dressed
        else:
            # Intruder mode orthogonal to P entered window: use exact Kramers-paired SVD basis
            svd_res = kramers_paired_svd(W_bordered @ U_sel, np.arange(D, dtype=np.int64), m)
            assert isinstance(svd_res, np.ndarray)
            W_dressed = svd_res
            C_dressed = W_bordered.conj().T @ W_dressed

        H_eff_raw = C_dressed.conj().T @ H_bordered @ C_dressed
        raw_herm_err = hermiticity_error(H_eff_raw, metric="max")
        raw_trs_err = trs_error(H_eff_raw, parity=1, metric="max")
        if self.check_trs and seed_is_input_P and raw_trs_err > self.trs_tol:
            raise ValueError(
                f"MultiPivotBorderedSchur raw TRS error {raw_trs_err:.3e} exceeds tolerance {self.trs_tol:.3e}."
            )
        H_eff = symmetrize_hermitian_trs(H_eff_raw, parity=1) if seed_is_input_P else (0.5 * (H_eff_raw + H_eff_raw.conj().T))
        final_herm_err = hermiticity_error(H_eff, metric="max")
        final_trs_err = trs_error(H_eff, parity=1, metric="max") if seed_is_input_P else raw_trs_err

        if energy_window_eV is not None:
            win_evals = evals_sym[
                (evals_sym > float(energy_window_eV[0]))
                & (evals_sym < float(energy_window_eV[1]))
                & (res_sym < self.ghost_residual_cutoff_eV)
            ]
            win_mask_sym = (
                (evals_sym > float(energy_window_eV[0]))
                & (evals_sym < float(energy_window_eV[1]))
                & (res_sym < self.ghost_residual_cutoff_eV)
            )
            win_evecs_full = W_bordered @ evecs_sym[:, win_mask_sym]
            win_res = res_sym[win_mask_sym]
        else:
            ev_eff, u_eff = linalg.eigh(H_eff)
            win_evals = ev_eff
            win_evecs_full = W_dressed @ u_eff
            win_res = np.linalg.norm((H_cluster @ win_evecs_full) - win_evecs_full * ev_eff[None, :], axis=0)

        max_res = float(np.max(win_res)) if win_res.size > 0 else 0.0
        ortho_dressed = float(np.max(np.abs(W_dressed.conj().T @ W_dressed - np.eye(m, dtype=np.complex128))))
        ortho_worst = max(ortho_defect, ortho_dressed)

        # Both coupling_norm (R_P = Q H P_seed) and comp_gaps (spectrum of Q H Q) are
        # evaluated in the exact same original projection P_seed (with Q = I - P_seed P_seed^H).
        rem_diag = compute_resolvent_remainder_diagnostic(
            coupling_norm_2_eV=v_norm_2,
            coupling_norm_fro_eV=v_norm_fro,
            target_energies_eV=win_evals,
            pivots_eV=pivs,
            complement_gaps_per_pivot_eV=comp_gaps,
            energy_window_eV=energy_window_eV,
        )

        V_eff_out: Optional[Tuple[np.ndarray, ...]] = None
        if velocity_ops is not None:
            v_list: List[np.ndarray] = []
            for v_op in velocity_ops:
                v_raw = W_dressed.conj().T @ (v_op @ W_dressed)
                if self.check_trs and seed_is_input_P:
                    v_raw_trs = trs_error(v_raw, parity=-1, metric="max")
                    if v_raw_trs > max(self.trs_tol, 1e-10):
                        raise ValueError(
                            f"Multi-pivot downfolded velocity raw TRS-odd error {v_raw_trs:.3e} exceeds tolerance."
                        )
                v_list.append(
                    symmetrize_hermitian_trs(v_raw, parity=-1)
                    if seed_is_input_P
                    else 0.5 * (v_raw + v_raw.conj().T)
                )
            V_eff_out = tuple(v_list)

        return MultiPivotBorderedSchurResult(
            H_eff=H_eff,
            W_dressed=W_dressed,
            H_bordered=H_b_sym,
            W_bordered=W_bordered,
            H_PP=H_PP,
            V_eff=V_eff_out,
            pivots_eV=pivs,
            krylov_order_used=krylov_used,
            window_eigenvalues_eV=np.asarray(win_evals, dtype=np.float64),
            window_eigenvectors_full=win_evecs_full,
            window_residuals_eV=np.asarray(win_res, dtype=np.float64),
            max_full_residual_eV=max_res,
            orthogonality_defect=ortho_worst,
            n_ghosts_filtered=n_ghosts,
            remainder_diagnostic=rem_diag,
            raw_hermiticity_err=raw_herm_err,
            raw_trs_err=raw_trs_err,
            final_hermiticity_err=final_herm_err,
            final_trs_err=final_trs_err,
            solver_path=solver_path,
        )


def multi_pivot_bordered_schur(
    H_cluster: Union[np.ndarray, sp.spmatrix],
    P: np.ndarray,
    *,
    pivots_eV: Optional[Sequence[float]] = None,
    energy_window_eV: Optional[Tuple[float, float]] = None,
    krylov_order: int = 2,
    max_krylov_order: int = 6,
    target_residual_eV: Optional[float] = 1e-8,
    pivot_offset_eV: float = 0.015,
    ghost_residual_cutoff_eV: float = 5e-2,
    velocity_ops: Optional[Sequence[Union[np.ndarray, sp.spmatrix]]] = None,
    trs_tol: float = 1e-12,
    check_trs: bool = True,
    dense_threshold: int = 1200,
) -> MultiPivotBorderedSchurResult:
    """Functional entry point for ``MultiPivotBorderedSchur.downfold``."""
    engine = MultiPivotBorderedSchur(
        pivots_eV=pivots_eV,
        krylov_order=krylov_order,
        max_krylov_order=max_krylov_order,
        target_residual_eV=target_residual_eV,
        pivot_offset_eV=pivot_offset_eV,
        ghost_residual_cutoff_eV=ghost_residual_cutoff_eV,
        trs_tol=trs_tol,
        check_trs=check_trs,
        dense_threshold=dense_threshold,
    )
    return engine.downfold(
        H_cluster,
        P,
        pivots_eV=pivots_eV,
        energy_window_eV=energy_window_eV,
        velocity_ops=velocity_ops,
        target_residual_eV=target_residual_eV,
    )


def verify_multipivot_against_reference(
    result: MultiPivotBorderedSchurResult,
    reference_eigenvalues_eV: np.ndarray,
    *,
    energy_window_eV: Optional[Tuple[float, float]] = None,
    ordered_error_tol_eV: float = 5e-3,
    residual_tol_eV: float = 1e-8,
    remainder_tol_eV: Optional[float] = None,
) -> Dict[str, Any]:
    """Compare ``MultiPivotBorderedSchurResult`` against exact reference eigenvalues."""
    ref_all = np.sort(np.asarray(reference_eigenvalues_eV, dtype=np.float64).ravel())
    if energy_window_eV is not None:
        a_w, b_w = float(energy_window_eV[0]), float(energy_window_eV[1])
        ref_win = ref_all[(ref_all > a_w) & (ref_all < b_w)]
        cand_win = np.sort(result.window_eigenvalues_eV)
    else:
        cand_win = np.sort(linalg.eigvalsh(result.H_eff))
        if ref_all.size == cand_win.size:
            ref_win = ref_all
        else:
            mid = ref_all.size // 2
            half = cand_win.size // 2
            ref_win = ref_all[mid - half : mid - half + cand_win.size]

    count_match = int(cand_win.size) == int(ref_win.size)
    if count_match and cand_win.size > 0:
        ord_err = float(np.max(np.abs(cand_win - ref_win)))
    elif cand_win.size > 0 and ref_win.size > 0:
        k_min = min(cand_win.size, ref_win.size)
        ord_err = float(np.max(np.abs(cand_win[:k_min] - ref_win[:k_min])))
    else:
        ord_err = 0.0 if count_match else math.inf

    rem_b = float(result.remainder_diagnostic.remainder_bound_eV)
    res_f = float(result.max_full_residual_eV)
    herm_f = float(result.final_hermiticity_err)
    trs_f = float(result.final_trs_err)
    physics_pass = (
        math.isfinite(herm_f)
        and math.isfinite(trs_f)
        and (herm_f < 1e-13)
        and (trs_f < 1e-12)
    )
    domain_pass = (
        (not result.remainder_diagnostic.pole_intrusion_detected)
        and math.isfinite(rem_b)
        and (remainder_tol_eV is None or rem_b <= float(remainder_tol_eV))
    )
    residual_pass = math.isfinite(res_f) and (res_f <= float(residual_tol_eV))

    return {
        "count_match": bool(count_match),
        "n_recovered": int(cand_win.size),
        "n_reference": int(ref_win.size),
        "ordered_error_eV": ord_err,
        "ordered_error_meV": ord_err * 1e3,
        "residual_eV": float(result.max_full_residual_eV),
        "residual_pass": bool(residual_pass),
        "n_ghosts_filtered": int(result.n_ghosts_filtered),
        "orthogonality": float(result.orthogonality_defect),
        "physics_pass": bool(physics_pass),
        "domain_pass": bool(domain_pass),
        "within_tolerance": bool(
            count_match
            and physics_pass
            and domain_pass
            and residual_pass
            and ord_err <= float(ordered_error_tol_eV)
        ),
    }


@dataclass(frozen=True)
class MultipoleElectrostaticCoupling:
    """Coarse-grained monopole + dipole screened electrostatic coupling interface (T0-G2 Branch 3).

    Computes real spin-independent onsite electrostatic shifts and local electric-field
    dipole couplings across QD/patch centers ``positions_nm`` (shape ``(N_patch, 3)``),
    strictly preserving Hermiticity (``< 1e-14 eV``) and Kramers TRS (``< 1e-14 eV``).
    """

    positions_nm: np.ndarray
    kappa_eff: float = 10.0
    screening_length_nm: Optional[float] = None
    dot_radii_nm: Optional[np.ndarray] = None

    def compute_patch_potentials_eV(
        self,
        net_charges_e: np.ndarray,
        dipoles_e_nm: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(onsite_shift_eV, local_field_eV_per_e_nm)`` for all patches.

        ``onsite_shift_eV[p]`` is the electron potential energy shift ``(-e) * phi_p + U_{c,p} * dq_p``
        in eV; ``local_field_eV_per_e_nm[p]`` (shape ``(N_patch, 3)``) is ``(-e) * E_p`` in ``eV / (e*nm)``.
        """
        pos = np.asarray(self.positions_nm, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"positions_nm must have shape (N, 3), got {pos.shape}.")
        n_p = pos.shape[0]
        q_arr = np.asarray(net_charges_e, dtype=np.float64).ravel()
        if q_arr.size != n_p:
            raise ValueError(f"net_charges_e size {q_arr.size} != N_patch={n_p}.")
        if float(self.kappa_eff) <= 0.0:
            raise ValueError(f"kappa_eff must be > 0, got {self.kappa_eff}.")

        dip = (
            np.zeros((n_p, 3), dtype=np.float64)
            if dipoles_e_nm is None
            else np.asarray(dipoles_e_nm, dtype=np.float64).reshape(n_p, 3)
        )
        k_tf = (
            0.0
            if (self.screening_length_nm is None or float(self.screening_length_nm) <= 0.0)
            else (1.0 / float(self.screening_length_nm))
        )
        pref = _COULOMB_KE_EV_NM / float(self.kappa_eff)

        # r_vec[p, q] = R_p - R_q
        r_vec = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(r_vec, axis=-1)
        np.fill_diagonal(dist, 1.0)  # mask self-interaction cleanly
        off_mask = ~np.eye(n_p, dtype=bool)
        yuk = np.exp(-k_tf * dist) * off_mask

        # Electron potential energy shift (-e * phi_p): positive net charge q_q > 0 attracts electron (< 0 eV)
        # while excess electron q_q < 0 repels electron (> 0 eV): V_p = -pref * sum_{q!=p} ...
        mono_term = -pref * np.sum(yuk * (q_arr[None, :] / dist), axis=1)
        r_dot_d = np.sum(r_vec * dip[None, :, :], axis=-1)
        dip_term = -pref * np.sum(yuk * (1.0 + k_tf * dist) * r_dot_d / (dist**3), axis=1)
        shift_eV = mono_term + dip_term

        if self.dot_radii_nm is not None:
            radii = np.broadcast_to(np.asarray(self.dot_radii_nm, dtype=np.float64).ravel(), (n_p,))
            if np.any(radii <= 0.0):
                raise ValueError("dot_radii_nm must be strictly positive.")
            # Excess electrons delta_N = -q_arr repel with +U_c * delta_N = -U_c * q_arr
            u_c = pref / radii
            shift_eV = shift_eV - u_c * q_arr

        # Electric field term (-e) * E_p for intra-patch dipole coupling
        field_mono = -pref * np.sum(
            (yuk * (1.0 + k_tf * dist) * q_arr[None, :] / (dist**3))[:, :, None] * r_vec,
            axis=1,
        )
        return shift_eV, field_mono


@dataclass(frozen=True)
class SinkRankingRecord:
    """T0-G2 Branch 2 attention-sink ranking entry ``||G_p(E_F) T_{ps} G_s(E_F)||_F``."""

    sink_index: int
    max_resolvent_score: float
    total_resolvent_score: float
    dominant_patch_index: int
    sink_min_abs_detuning_eV: float
    promoted: bool


@dataclass
class ResolventNSAResult:
    """Outputs and diagnostics from ``ResolventNSAOperator.build_effective_operator`` (T0-G2)."""

    H_eff: np.ndarray
    W_active_promoted: np.ndarray
    H_branch1_covalent: np.ndarray
    H_branch2_with_sinks: np.ndarray
    Sigma_branch3_coarse: np.ndarray
    V_branch3_multipole: np.ndarray
    sink_rankings: Tuple[SinkRankingRecord, ...]
    promoted_sink_indices: Tuple[int, ...]
    pairwise_sink_scores: np.ndarray
    window_eigenvalues_eV: np.ndarray
    window_eigenvectors_full: np.ndarray
    window_residuals_eV: np.ndarray
    max_full_residual_eV: float
    orthogonality_defect: float
    remainder_diagnostic: ResolventRemainderDiagnostic
    hermiticity_err: float
    trs_err: float


class ResolventNSAOperator:
    """T0-G2 Three-Branch Resolvent-Adapted Native Sparse Attention (Resolvent-NSA).

    Combines three physically distinct coupling branches over a multi-patch + neck/trap
    Hilbert space while preserving exact Hermiticity (``< 1e-13 eV``) and Kramers TRS:

    - **Branch 1 (Local Covalent Bonds):** Active QD/patch blocks and nearest-neighbor
      covalent couplings transformed covariantly in the bond frame via WO-1
      ``wigner_d_bond_frame_batched``.
    - **Branch 2 (Top-k Resonant Trap/Bridge Attention Sinks):** Candidate neck/trap/bridge
      Kramers subspaces ``{Q_s}`` ranked by ``||G_p(E_F) T_{ps} G_s(E_F)||_F`` and
      explicitly promoted into the active space so resonant in-window poles are preserved.
    - **Branch 3 (Coarse 2nd-Order / Multi-Pivot Schur + Multipole Electrostatics):**
      Eliminates the non-resonant far-pole complement ``Q_rem`` (now safely gapped with
      ``d_rem >> h``) and adds long-range monopole/dipole electrostatic shifts.
    """

    def __init__(
        self,
        *,
        ef_eV: float = 0.0,
        top_k_sinks: int = 2,
        sink_score_threshold: float = 0.0,
        resolvent_eta_eV: float = 0.025,
        use_multi_pivot_branch3: bool = True,
        pivots_eV: Optional[Sequence[float]] = None,
        krylov_order: int = 2,
        target_residual_eV: Optional[float] = None,
        trs_tol: float = 1e-12,
        dense_threshold: int = 256,
    ) -> None:
        if int(top_k_sinks) < 0:
            raise ValueError(f"top_k_sinks must be >= 0, got {top_k_sinks}.")
        if float(resolvent_eta_eV) <= 0.0:
            raise ValueError(f"resolvent_eta_eV must be > 0, got {resolvent_eta_eV}.")
        self.ef_eV = float(ef_eV)
        self.top_k_sinks = int(top_k_sinks)
        self.sink_score_threshold = float(sink_score_threshold)
        self.resolvent_eta_eV = float(resolvent_eta_eV)
        self.use_multi_pivot_branch3 = bool(use_multi_pivot_branch3)
        self.pivots_eV = None if pivots_eV is None else tuple(float(x) for x in pivots_eV)
        self.krylov_order = int(krylov_order)
        self.target_residual_eV = None if target_residual_eV is None else float(target_residual_eV)
        self.trs_tol = float(trs_tol)
        self.dense_threshold = int(dense_threshold)

    @staticmethod
    def local_resolvent(H_block: np.ndarray, ef_eV: float, eta_eV: float) -> np.ndarray:
        """Evaluate regularized local resolvent ``((E_F + i eta) I - H_block)^{-1}``."""
        H_h = 0.5 * (H_block + H_block.conj().T)
        ev, uv = linalg.eigh(H_h)
        denom = (float(ef_eV) + 1j * float(eta_eV)) - ev
        return (uv * (1.0 / denom)) @ uv.conj().T

    @classmethod
    def compute_sink_score_matrix(
        cls,
        patch_blocks: Sequence[np.ndarray],
        sink_blocks: Sequence[np.ndarray],
        couplings_ps: Sequence[Sequence[np.ndarray]],
        *,
        ef_eV: float,
        eta_eV: float = 0.025,
    ) -> np.ndarray:
        """Compute ``S[p, s] = ||G_p(E_F) T_{ps} G_s(E_F)||_F`` across patches ``p`` and sinks ``s``."""
        n_p = len(patch_blocks)
        n_s = len(sink_blocks)
        scores = np.zeros((n_p, n_s), dtype=np.float64)
        if n_p == 0 or n_s == 0:
            return scores
        G_p = [cls.local_resolvent(Hp, ef_eV, eta_eV) for Hp in patch_blocks]
        G_s = [cls.local_resolvent(Hs, ef_eV, eta_eV) for Hs in sink_blocks]
        for p in range(n_p):
            for s in range(n_s):
                T_ps = np.asarray(couplings_ps[p][s], dtype=np.complex128)
                if T_ps.size == 0:
                    continue
                prod = G_p[p] @ T_ps @ G_s[s]
                scores[p, s] = float(np.linalg.norm(prod, ord="fro"))
        return scores

    def build_effective_operator(
        self,
        H_full: Union[np.ndarray, sp.spmatrix],
        patch_projectors: Sequence[np.ndarray],
        *,
        candidate_sink_projectors: Optional[Sequence[np.ndarray]] = None,
        covalent_edges: Optional[Sequence[Tuple[int, int]]] = None,
        bond_theta_vecs: Optional[np.ndarray] = None,
        bond_directions: Optional[Sequence[Sequence[float]]] = None,
        patch_j_generators: Optional[np.ndarray] = None,
        multipole_coupling: Optional[MultipoleElectrostaticCoupling] = None,
        patch_net_charges_e: Optional[np.ndarray] = None,
        patch_dipoles_e_nm: Optional[np.ndarray] = None,
        energy_window_eV: Optional[Tuple[float, float]] = None,
    ) -> ResolventNSAResult:
        """Assemble the 3-branch Resolvent-NSA effective operator on ``H_full``."""
        if len(patch_projectors) == 0:
            raise ValueError("patch_projectors must contain at least one patch basis.")
        D = int(H_full.shape[0])
        if H_full.shape != (D, D):
            raise ValueError(f"H_full must be square, got {H_full.shape}.")

        p_list: List[np.ndarray] = []
        p_dims: List[int] = []
        for idx, Pp in enumerate(patch_projectors):
            arr = np.asarray(Pp, dtype=np.complex128)
            if arr.ndim != 2 or arr.shape[0] != D or arr.shape[1] <= 0 or (arr.shape[1] % 2) != 0:
                raise ValueError(f"patch_projectors[{idx}] must have shape (D={D}, even m_p), got {arr.shape}.")
            p_list.append(arr)
            p_dims.append(int(arr.shape[1]))
        n_patches = len(p_list)

        # Orthonormalize concatenated active patch basis (preserving Kramers pairing)
        P_concat = np.hstack(p_list)
        S_ov = 0.5 * (P_concat.conj().T @ P_concat + (P_concat.conj().T @ P_concat).conj().T)
        ev_s, uv_s = linalg.eigh(S_ov)
        if float(np.min(ev_s)) <= 1e-8:
            raise ValueError("Active patch_projectors are nearly linearly dependent.")
        P_active = P_concat @ ((uv_s * (1.0 / np.sqrt(ev_s))) @ uv_s.conj().T)
        m_active = P_active.shape[1]

        # Partition slice offsets in P_active
        offsets = [0]
        for mp in p_dims:
            offsets.append(offsets[-1] + mp)

        HP_act = H_full @ P_active
        H_act_full = 0.5 * (P_active.conj().T @ HP_act + (P_active.conj().T @ HP_act).conj().T)

        # ------------------------------------------------------------------
        # Branch 1: Local Covalent Bonds with Exact Wigner-D Bond-Frame Blocks
        # ------------------------------------------------------------------
        if covalent_edges is None:
            # Default: keep onsite blocks + all nonzero inter-patch covalent couplings
            H_branch1 = H_act_full.copy()
            edge_pairs = [(p, q) for p in range(n_patches) for q in range(p + 1, n_patches)]
        else:
            H_branch1 = np.zeros_like(H_act_full)
            for p in range(n_patches):
                s0, s1 = offsets[p], offsets[p + 1]
                H_branch1[s0:s1, s0:s1] = H_act_full[s0:s1, s0:s1]
            edge_pairs = [(int(e[0]), int(e[1])) for e in covalent_edges]
            for p, q in edge_pairs:
                sp0, sp1 = offsets[p], offsets[p + 1]
                sq0, sq1 = offsets[q], offsets[q + 1]
                H_branch1[sp0:sp1, sq0:sq1] = H_act_full[sp0:sp1, sq0:sq1]
                H_branch1[sq0:sq1, sp0:sp1] = H_act_full[sq0:sq1, sp0:sp1]

        if bond_theta_vecs is not None and len(edge_pairs) > 0:
            th_arr = np.asarray(bond_theta_vecs, dtype=np.float64)
            if th_arr.ndim == 1:
                th_arr = th_arr[None, :]
            if th_arr.shape[0] != len(edge_pairs):
                raise ValueError(
                    f"bond_theta_vecs rows ({th_arr.shape[0]}) must match covalent edges ({len(edge_pairs)})."
                )
            for e_idx, (p, q) in enumerate(edge_pairs):
                sp0, sp1 = offsets[p], offsets[p + 1]
                sq0, sq1 = offsets[q], offsets[q + 1]
                mq = sq1 - sq0
                b_dir = (
                    (1.0, 0.0, 0.0)
                    if bond_directions is None
                    else tuple(float(c) for c in bond_directions[e_idx])
                )
                u_rot = wigner_d_bond_frame_batched(
                    th_arr[e_idx : e_idx + 1],
                    n_modes=mq,
                    bond_direction=b_dir,
                    patch_j_generators=patch_j_generators,
                    enforce_representation_closure=True,
                )[0]
                T_cov = H_branch1[sp0:sp1, sq0:sq1] @ u_rot
                H_branch1[sp0:sp1, sq0:sq1] = T_cov
                H_branch1[sq0:sq1, sp0:sp1] = T_cov.conj().T

        H_branch1 = symmetrize_hermitian_trs(H_branch1, parity=1)

        # ------------------------------------------------------------------
        # Branch 2: Top-k Resonant Trap/Bridge Attention Sinks
        # ------------------------------------------------------------------
        patch_onsite_blocks = [
            H_act_full[offsets[p] : offsets[p + 1], offsets[p] : offsets[p + 1]]
            for p in range(n_patches)
        ]

        clean_sinks: List[np.ndarray] = []
        sink_orig_indices: List[int] = []
        if candidate_sink_projectors is not None:
            for s_idx, Qs in enumerate(candidate_sink_projectors):
                q_arr = np.asarray(Qs, dtype=np.complex128)
                if q_arr.ndim != 2 or q_arr.shape[0] != D or q_arr.shape[1] <= 0 or (q_arr.shape[1] % 2) != 0:
                    raise ValueError(
                        f"candidate_sink_projectors[{s_idx}] must have shape (D={D}, even m_s), got {q_arr.shape}."
                    )
                # Project orthogonal to P_active and canonicalize Kramers pairing
                q_orth = q_arr - P_active @ (P_active.conj().T @ q_arr)
                q_kramers = _canonicalize_kramers_basis(q_orth, seed_P=None, svd_tol=1e-9)
                if q_kramers.shape[1] >= 2:
                    clean_sinks.append(q_kramers)
                    sink_orig_indices.append(s_idx)

        n_sinks = len(clean_sinks)
        if n_sinks > 0:
            sink_blocks: List[np.ndarray] = []
            couplings_ps: List[List[np.ndarray]] = [[] for _ in range(n_patches)]
            sink_detunings: List[float] = []
            for Qs in clean_sinks:
                HQs = H_full @ Qs
                H_ss = 0.5 * (Qs.conj().T @ HQs + (Qs.conj().T @ HQs).conj().T)
                sink_blocks.append(H_ss)
                ev_ss = linalg.eigvalsh(H_ss)
                sink_detunings.append(float(np.min(np.abs(ev_ss - self.ef_eV))))
                T_all_s = P_active.conj().T @ HQs
                for p in range(n_patches):
                    couplings_ps[p].append(T_all_s[offsets[p] : offsets[p + 1], :])

            score_mat = self.compute_sink_score_matrix(
                patch_onsite_blocks,
                sink_blocks,
                couplings_ps,
                ef_eV=self.ef_eV,
                eta_eV=self.resolvent_eta_eV,
            )
            max_scores = np.max(score_mat, axis=0)
            tot_scores = np.sqrt(np.sum(score_mat * score_mat, axis=0))
            dom_patches = np.argmax(score_mat, axis=0)
            rank_order = np.argsort(-max_scores)

            promoted_local: List[int] = []
            for loc_idx in rank_order:
                if len(promoted_local) >= self.top_k_sinks:
                    break
                if float(max_scores[loc_idx]) >= self.sink_score_threshold:
                    promoted_local.append(int(loc_idx))

            promoted_set = set(promoted_local)
            rankings = tuple(
                SinkRankingRecord(
                    sink_index=int(sink_orig_indices[loc_idx]),
                    max_resolvent_score=float(max_scores[loc_idx]),
                    total_resolvent_score=float(tot_scores[loc_idx]),
                    dominant_patch_index=int(dom_patches[loc_idx]),
                    sink_min_abs_detuning_eV=float(sink_detunings[loc_idx]),
                    promoted=(int(loc_idx) in promoted_set),
                )
                for loc_idx in rank_order
            )

            if promoted_local:
                P_promoted = _canonicalize_kramers_basis(
                    np.hstack([clean_sinks[i] for i in promoted_local]),
                    seed_P=P_active,
                )
            else:
                P_promoted = P_active
            promoted_orig = tuple(int(sink_orig_indices[i]) for i in promoted_local)
        else:
            score_mat = np.zeros((n_patches, 0), dtype=np.float64)
            rankings = ()
            promoted_orig = ()
            P_promoted = P_active

        m_prom = P_promoted.shape[1]
        HP_prom = H_full @ P_promoted
        H_branch2_raw = 0.5 * (P_promoted.conj().T @ HP_prom + (P_promoted.conj().T @ HP_prom).conj().T)
        # Preserve Branch-1 covariant block in the leading (m_active, m_active) active sector
        H_branch2 = H_branch2_raw.copy()
        H_branch2[:m_active, :m_active] = H_branch1
        H_branch2 = symmetrize_hermitian_trs(H_branch2, parity=1)

        # ------------------------------------------------------------------
        # Branch 3: Coarse 2nd-Order / Multi-Pivot Schur + Multipole Electrostatics
        # ------------------------------------------------------------------
        # Build optional Multipole Electrostatic Coupling shift in the P_promoted patch basis
        V_mult = np.zeros((m_prom, m_prom), dtype=np.complex128)
        if multipole_coupling is not None and patch_net_charges_e is not None:
            shifts_eV, _ = multipole_coupling.compute_patch_potentials_eV(
                patch_net_charges_e, patch_dipoles_e_nm
            )
            for p in range(n_patches):
                s0, s1 = offsets[p], offsets[p + 1]
                V_mult[s0:s1, s0:s1] = float(shifts_eV[p]) * np.eye(s1 - s0, dtype=np.complex128)

        # Lift Branch-1 covalent twist delta and Branch-3 multipole shift into full space
        # so H_full_effective, H_branch2, Sigma_coarse, V_mult, and full-space residuals
        # are all consistently evaluated in the exact P_promoted patch coordinate gauge.
        delta_prom = (H_branch2 - symmetrize_hermitian_trs(H_branch2_raw, parity=1)) + V_mult
        has_prom_delta = bool(np.max(np.abs(delta_prom)) > 1e-14) if delta_prom.size > 0 else False
        if has_prom_delta:
            delta_full_dense = P_promoted @ delta_prom @ P_promoted.conj().T
            H_full_eff: Union[np.ndarray, sp.spmatrix] = (
                (H_full.toarray() + delta_full_dense) if sp.issparse(H_full) else (H_full + delta_full_dense)
            )
        else:
            H_full_eff = H_full

        if m_prom < D:
            if self.use_multi_pivot_branch3:
                mp_res = multi_pivot_bordered_schur(
                    H_full_eff,
                    P_promoted,
                    pivots_eV=self.pivots_eV,
                    energy_window_eV=energy_window_eV,
                    krylov_order=self.krylov_order,
                    target_residual_eV=self.target_residual_eV,
                    trs_tol=self.trs_tol,
                    check_trs=True,
                    dense_threshold=self.dense_threshold,
                )
                H_total = symmetrize_hermitian_trs(mp_res.H_eff, parity=1)
                Sigma_coarse = symmetrize_hermitian_trs(H_total - V_mult - H_branch2, parity=1)
                W_final = mp_res.W_dressed
                win_evals = mp_res.window_eigenvalues_eV
                win_evecs = mp_res.window_eigenvectors_full
                win_res = mp_res.window_residuals_eV
                max_res = mp_res.max_full_residual_eV
                ortho_def = mp_res.orthogonality_defect
                rem_diag = mp_res.remainder_diagnostic
            else:
                e0_ref = self.ef_eV if self.pivots_eV is None else float(self.pivots_eV[0])
                sp_res = schur_downfold_cluster(
                    H_full_eff, P_promoted, e0_ref, trs_tol=self.trs_tol, check_trs=True
                )
                H_total = symmetrize_hermitian_trs(sp_res.H_eff, parity=1)
                Sigma_coarse = symmetrize_hermitian_trs(H_total - V_mult - H_branch2, parity=1)
                W_final = P_promoted
                ev_s, uv_s = linalg.eigh(H_total)
                if energy_window_eV is not None:
                    mask_w = (ev_s > float(energy_window_eV[0])) & (ev_s < float(energy_window_eV[1]))
                    win_evals = ev_s[mask_w]
                    win_evecs = W_final @ uv_s[:, mask_w]
                else:
                    win_evals = ev_s
                    win_evecs = W_final @ uv_s
                win_res = (
                    np.linalg.norm((H_full_eff @ win_evecs) - win_evecs * win_evals[None, :], axis=0)
                    if win_evals.size > 0
                    else np.empty(0, dtype=np.float64)
                )
                max_res = float(np.max(win_res)) if win_res.size > 0 else 0.0
                ortho_def = float(
                    np.max(np.abs(W_final.conj().T @ W_final - np.eye(m_prom, dtype=np.complex128)))
                )
                HP_eff_p = H_full_eff @ P_promoted
                R_prom = HP_eff_p - P_promoted @ (P_promoted.conj().T @ HP_eff_p)
                v2_p = float(linalg.svdvals(R_prom)[0]) if R_prom.size > 0 else 0.0
                vf_p = float(np.linalg.norm(R_prom, ord="fro"))
                if (not sp.issparse(H_full_eff)) or (D <= self.dense_threshold):
                    H_dense_sp = H_full_eff.toarray() if sp.issparse(H_full_eff) else np.asarray(H_full_eff)
                    Q_full_sp, _ = linalg.qr(P_promoted, mode="full")
                    q_cols = Q_full_sp[:, m_prom:]
                    ev_qq = linalg.eigvalsh(0.5 * (q_cols.conj().T @ H_dense_sp @ q_cols + (q_cols.conj().T @ H_dense_sp @ q_cols).conj().T))
                    d_sp = float(np.min(np.abs(ev_qq - e0_ref))) if ev_qq.size > 0 else math.inf
                else:
                    # Sparse single-pivot path: compute certified complement gap via bordered LU + Lanczos eigsh;
                    # fail closed (d_sp = 0.0 -> pole_intrusion_detected=True) on non-convergence or singularity.
                    try:
                        H_csc_sp = H_full_eff.tocsc()
                        M_sp = float(e0_ref) * sp.eye(D, format="csc", dtype=np.complex128) - H_csc_sp
                        P_csc_sp = sp.csc_matrix(P_promoted)
                        z_mm = sp.csc_matrix((m_prom, m_prom), dtype=np.complex128)
                        K_sp_nsa = sp.bmat([[M_sp, P_csc_sp], [P_csc_sp.conj().T, z_mm]], format="csc")
                        lu_nsa = splu(K_sp_nsa, permc_spec="COLAMD")

                        def _solve_q_sp(rhs_b: np.ndarray) -> np.ndarray:
                            rq = rhs_b - P_promoted @ (P_promoted.conj().T @ rhs_b)
                            fr = np.vstack([rq, np.zeros((m_prom, rq.shape[1]), dtype=np.complex128)])
                            sol_q = lu_nsa.solve(fr)[:D, :]
                            return sol_q - P_promoted @ (P_promoted.conj().T @ sol_q)

                        if D - m_prom <= 4:
                            Q_eye_sp = np.eye(D, dtype=np.complex128) - P_promoted @ P_promoted.conj().T
                            W_q_sp = _solve_q_sp(Q_eye_sp)
                            sv_q_sp = linalg.svdvals(W_q_sp)
                            norm_sp = float(sv_q_sp[0]) if sv_q_sp.size > 0 else 0.0
                        else:
                            rng_sp = np.random.default_rng(104729)
                            v0_sp = rng_sp.standard_normal(D) + 1j * rng_sp.standard_normal(D)
                            v0_sp = v0_sp - (P_promoted @ (P_promoted.conj().T @ v0_sp[:, None])).ravel()
                            v0_n = float(np.linalg.norm(v0_sp))
                            if v0_n <= 1e-15:
                                raise RuntimeError("Zero Q-projection starting vector.")
                            v0_sp = v0_sp / v0_n

                            def _mv_sp(vec: np.ndarray) -> np.ndarray:
                                return _solve_q_sp(vec.reshape(D, 1)).ravel()

                            q_op_sp = sp.linalg.LinearOperator(
                                (D, D), matvec=_mv_sp, rmatvec=_mv_sp, dtype=np.complex128
                            )
                            ev_q_sp = sp.linalg.eigsh(
                                q_op_sp,
                                k=min(2, max(1, D - m_prom - 1)),
                                which="LM",
                                tol=1e-4,
                                v0=v0_sp,
                                maxiter=max(120, 6 * m_prom),
                                return_eigenvectors=False,
                            )
                            norm_sp = float(np.max(np.abs(ev_q_sp))) * (1.0 + 1e-3)
                        d_sp = (1.0 / norm_sp) if norm_sp > 1e-15 else math.inf
                    except Exception:
                        d_sp = 0.0
                rem_diag = compute_resolvent_remainder_diagnostic(
                    v2_p, vf_p, win_evals, [e0_ref], [d_sp], energy_window_eV=energy_window_eV
                )
        else:
            # Promoted active space spans the entire Hilbert space D
            H_total = symmetrize_hermitian_trs(H_branch2 + V_mult, parity=1)
            Sigma_coarse = np.zeros_like(H_branch2)
            W_final = P_promoted
            ev_f, uv_f = linalg.eigh(H_total)
            if energy_window_eV is not None:
                mask_w = (ev_f > float(energy_window_eV[0])) & (ev_f < float(energy_window_eV[1]))
                win_evals = ev_f[mask_w]
                win_evecs = W_final @ uv_f[:, mask_w]
            else:
                win_evals = ev_f
                win_evecs = W_final @ uv_f
            win_res = (
                np.linalg.norm((H_full_eff @ win_evecs) - win_evecs * win_evals[None, :], axis=0)
                if win_evals.size > 0
                else np.empty(0, dtype=np.float64)
            )
            max_res = float(np.max(win_res)) if win_evals.size > 0 else 0.0
            ortho_def = float(np.max(np.abs(W_final.conj().T @ W_final - np.eye(m_prom, dtype=np.complex128))))
            rem_diag = compute_resolvent_remainder_diagnostic(
                0.0, 0.0, win_evals, [self.ef_eV], [math.inf]
            )

        herm_err = hermiticity_error(H_total, metric="max")
        t_err = trs_error(H_total, parity=1, metric="max")

        return ResolventNSAResult(
            H_eff=H_total,
            W_active_promoted=W_final,
            H_branch1_covalent=H_branch1,
            H_branch2_with_sinks=H_branch2,
            Sigma_branch3_coarse=Sigma_coarse,
            V_branch3_multipole=V_mult,
            sink_rankings=rankings,
            promoted_sink_indices=promoted_orig,
            pairwise_sink_scores=score_mat,
            window_eigenvalues_eV=np.asarray(win_evals, dtype=np.float64),
            window_eigenvectors_full=win_evecs,
            window_residuals_eV=np.asarray(win_res, dtype=np.float64),
            max_full_residual_eV=max_res,
            orthogonality_defect=ortho_def,
            remainder_diagnostic=rem_diag,
            hermiticity_err=herm_err,
            trs_err=t_err,
        )


__all__ = [
    "symplectic_j_matrix",
    "apply_time_reversal",
    "trs_conjugate_operator",
    "hermiticity_error",
    "trs_error",
    "symmetrize_hermitian_trs",
    "kramers_splitting",
    "wigner_d_half",
    "wigner_d_half_batched",
    "safe_eigsh_kramers",
    "kramers_paired_svd",
    "orthonormalize_overlapping_patches",
    "CutBondCheckResult",
    "check_cut_bond_boundary_weight",
    "SchurDownfoldResult",
    "schur_downfold_cluster",
    "ResolventRemainderDiagnostic",
    "compute_resolvent_remainder_diagnostic",
    "MultiPivotBorderedSchurResult",
    "MultiPivotBorderedSchur",
    "multi_pivot_bordered_schur",
    "verify_multipivot_against_reference",
    "MultipoleElectrostaticCoupling",
    "SinkRankingRecord",
    "ResolventNSAResult",
    "ResolventNSAOperator",
    "WannierPatchSuperlattice",
    "SpinorCQDConfig",
    "SpinorCQDSuperlattice",
    "build_spinor_cqd_chain_or_grid",
    "extract_reference_spinor_wannier_patch",
    "downfold_spinor_monomer",
    "downfold_spinor_dimer",
    "downfold_spinor_trimer",
    "downfold_spinor_superlattice_local",
    "AtomisticNeckedChainResult",
    "build_atomistic_velocity_operators",
    "build_atomistic_necked_chain",
]
