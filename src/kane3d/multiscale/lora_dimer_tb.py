"""SU(2) x T-Equivariant Quaternion LoRA Dimer Operator Surrogate & KV-Cache Core Bank.

Parameterizes downfolded CQD onsite blocks ``H_on^(q)`` and nearest-neighbor
neck couplings ``T_pq`` (plus downfolded TRS-odd velocity operators ``v_eff``)
strictly inside the exact quaternion-Hermitian ``SU(2) x T`` subspace:

    ``H_on^(q)(xi_q) = H_0 + U_q(xi_q) Lambda_q(xi_q) U_q(xi_q)^H``
    ``T_pq(xi_pq)    = (T_0 + A_pq(xi_pq) B_pq(xi_pq)^H) R(theta_tilt)``

where every 2x2 Kramers spinor block has the exact quaternion representation
``M_ab = c_0 I_2 + i (c_1 sigma_x + c_2 sigma_y + c_3 sigma_z)`` with real
``c_mu``, and ``R(theta_tilt) = I_{m/2} kron exp(-i theta_tilt·sigma / 2)`` is
the exact ``SU(2)`` Wigner ``D^{(1/2)}`` spinor rotation.

Because every factor lives strictly in ``H^{r x k}`` and ``R(theta_tilt)``
commutes with ``T = (I kron (-i sigma_y)) K``, Kramers degeneracy holds
identically (``< 1e-13 eV``) for EVERY feature vector ``xi`` and arbitrary 3D
dot-to-dot tilt ``theta_tilt``.

Includes:
- ``CachedSchurCoreBank``: Quantized KV-Cache reusing pre-computed interior QD
  core Schur blocks with explicit ``cache_hit_rate`` telemetry and exact
  electrostatic residual compensation.
- Mixture-of-Experts (``MoE``) anomaly routing dispatching smooth cores to
  ``CachedSchurCoreBank``, smooth necks to batched quaternion ``LoRA``, and
  high-anomaly / defective patches directly to exact local Schur evaluation.
- Vectorized ``assemble_superlattice_csr`` scaling to ``10,000+`` QDs
  (``10^8``-atom-equivalent, ``D_eff = 160,000`` at ``m=16``) in ``< 1-2 s``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg
from scipy import sparse as sp

from kane3d.hamiltonians.atomistic_sk import (
    HALASZ_BALENTS_2012_SP3S_STAR,
    AtomisticSKModel,
    ZincblendeSKParams,
    build_zincblende_supercell,
)
from kane3d.hamiltonians.layer0_symmetry import (
    build_spin_orbital_angular_momentum,
    check_patch_j_representation_closure,
    wigner_d_bond_frame_batched,
    wigner_d_spin_orbital,
)
from kane3d.multiscale.wannier_patch import (
    MultiPivotBorderedSchur,
    MultiPivotBorderedSchurResult,
    ResolventNSAOperator,
    ResolventNSAResult,
    SchurDownfoldResult,
    WannierPatchSuperlattice,
    apply_time_reversal,
    build_atomistic_velocity_operators,
    check_cut_bond_boundary_weight,
    hermiticity_error,
    kramers_paired_svd,
    kramers_splitting,
    multi_pivot_bordered_schur,
    orthonormalize_overlapping_patches,
    safe_eigsh_kramers,
    schur_downfold_cluster,
    trs_error,
    wigner_d_half,
    wigner_d_half_batched,
)
from kane3d.schema.crystal_contract import compute_material_card_sha256


# ---------------------------------------------------------------------------
# Exact Quaternion-Hermitian (SU(2) x T) & TRS-Odd Packing / Projection
# ---------------------------------------------------------------------------

def complex_to_quaternion_blocks(M: np.ndarray) -> np.ndarray:
    """Project complex ``(..., 2r, 2c)`` matrix onto quaternion blocks ``(..., r, c, 4)``.

    Each 2x2 spinor block is projected orthogonally onto
    ``c_0 I_2 + i (c_1 sigma_x + c_2 sigma_y + c_3 sigma_z)`` with real ``c_mu``.
    """
    arr = np.asarray(M, dtype=np.complex128)
    if arr.ndim < 2 or (arr.shape[-2] % 2) != 0 or (arr.shape[-1] % 2) != 0:
        raise ValueError(f"Expected even trailing matrix shape (..., 2r, 2c), got {arr.shape}.")
    lead = arr.shape[:-2]
    r = arr.shape[-2] // 2
    c = arr.shape[-1] // 2
    blk = arr.reshape(*lead, r, 2, c, 2)
    a = blk[..., :, 0, :, 0]
    b = blk[..., :, 0, :, 1]
    cc = blk[..., :, 1, :, 0]
    d = blk[..., :, 1, :, 1]

    q = np.empty((*lead, r, c, 4), dtype=np.float64)
    q[..., 0] = 0.5 * (a.real + d.real)
    q[..., 1] = 0.5 * (b.imag + cc.imag)
    q[..., 2] = 0.5 * (b.real - cc.real)
    q[..., 3] = 0.5 * (a.imag - d.imag)
    return q


def quaternion_blocks_to_complex(q: np.ndarray) -> np.ndarray:
    """Expand real quaternion blocks ``(..., r, c, 4)`` into complex ``(..., 2r, 2c)`` matrices."""
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.ndim < 3 or q_arr.shape[-1] != 4:
        raise ValueError(f"Expected quaternion array (..., r, c, 4), got shape {q_arr.shape}.")
    lead = q_arr.shape[:-3]
    r, c = q_arr.shape[-3], q_arr.shape[-2]
    out = np.empty((*lead, r, 2, c, 2), dtype=np.complex128)
    out[..., :, 0, :, 0] = q_arr[..., 0] + 1j * q_arr[..., 3]
    out[..., :, 0, :, 1] = q_arr[..., 2] + 1j * q_arr[..., 1]
    out[..., :, 1, :, 0] = -q_arr[..., 2] + 1j * q_arr[..., 1]
    out[..., :, 1, :, 1] = q_arr[..., 0] - 1j * q_arr[..., 3]
    return out.reshape(*lead, 2 * r, 2 * c)


def project_quaternion(M: np.ndarray) -> np.ndarray:
    """Orthogonally project ``(..., 2r, 2c)`` complex matrix onto exact quaternion subspace ``H^{r x c}``."""
    return quaternion_blocks_to_complex(complex_to_quaternion_blocks(M))


def project_quaternion_hermitian(M: np.ndarray) -> np.ndarray:
    """Orthogonally project ``(..., 2r, 2r)`` complex matrix onto exact ``Herm(r, H)`` (Hermitian + TRS-even)."""
    arr = np.asarray(M, dtype=np.complex128)
    H_h = 0.5 * (arr + arr.conj().swapaxes(-1, -2))
    return project_quaternion(H_h)


def project_quaternion_trs_odd(V: np.ndarray) -> np.ndarray:
    """Orthogonally project ``(..., 2r, 2r)`` complex matrix onto exact Hermitian TRS-odd ``i * SkewHerm(r, H)``."""
    arr = np.asarray(V, dtype=np.complex128)
    V_h = 0.5 * (arr + arr.conj().swapaxes(-1, -2))
    # K = -i V is skew-Hermitian and TRS-even => project K onto H^{r x r}, enforce K = -K^H, then V = i K
    K = project_quaternion(-1j * V_h)
    K_skew = 0.5 * (K - K.conj().swapaxes(-1, -2))
    return 1j * K_skew


def pack_quaternion_hermitian(M: np.ndarray) -> np.ndarray:
    """Bijectively pack ``(..., 2r, 2r)`` matrices in ``Herm(r, H)`` to ``(..., r*(2r - 1))`` real vectors."""
    q = complex_to_quaternion_blocks(project_quaternion_hermitian(M))
    lead = q.shape[:-3]
    r = q.shape[-3]
    if q.shape[-2] != r:
        raise ValueError(f"Expected square quaternion-Hermitian matrix, got blocks {(r, q.shape[-2])}.")
    diag_idx = np.arange(r)
    diag_c0 = q[..., diag_idx, diag_idx, 0]  # (..., r)
    iu, ju = np.triu_indices(r, k=1)
    if iu.size == 0:
        return diag_c0
    upper = q[..., iu, ju, :].reshape(*lead, iu.size * 4)
    return np.concatenate([diag_c0, upper], axis=-1)


def unpack_quaternion_hermitian(vec: np.ndarray, n_pairs: int) -> np.ndarray:
    """Inverse of ``pack_quaternion_hermitian``: ``(..., r*(2r - 1))`` -> ``(..., 2r, 2r)`` in ``Herm(r, H)``."""
    v = np.asarray(vec, dtype=np.float64)
    r = int(n_pairs)
    expected = r * (2 * r - 1)
    if v.shape[-1] != expected:
        raise ValueError(f"Expected trailing dim {expected} for r={r}, got {v.shape}.")
    lead = v.shape[:-1]
    q = np.zeros((*lead, r, r, 4), dtype=np.float64)
    diag_idx = np.arange(r)
    q[..., diag_idx, diag_idx, 0] = v[..., :r]
    iu, ju = np.triu_indices(r, k=1)
    if iu.size > 0:
        upper = v[..., r:].reshape(*lead, iu.size, 4)
        q[..., iu, ju, :] = upper
        # Hermitian conjugate of quaternion (c0, c1, c2, c3) is (c0, -c1, -c2, -c3)
        q[..., ju, iu, 0] = upper[..., 0]
        q[..., ju, iu, 1:] = -upper[..., 1:]
    return quaternion_blocks_to_complex(q)


def pack_quaternion_general(M: np.ndarray) -> np.ndarray:
    """Pack ``(..., 2r, 2c)`` quaternion matrices into ``(..., 4*r*c)`` real vectors."""
    q = complex_to_quaternion_blocks(M)
    lead = q.shape[:-3]
    r, c = q.shape[-3], q.shape[-2]
    return q.reshape(*lead, 4 * r * c)


def unpack_quaternion_general(vec: np.ndarray, n_row_pairs: int, n_col_pairs: int) -> np.ndarray:
    """Inverse of ``pack_quaternion_general``: ``(..., 4*r*c)`` -> ``(..., 2r, 2c)`` in ``H^{r x c}``."""
    v = np.asarray(vec, dtype=np.float64)
    r, c = int(n_row_pairs), int(n_col_pairs)
    if v.shape[-1] != 4 * r * c:
        raise ValueError(f"Expected trailing dim {4 * r * c}, got {v.shape}.")
    lead = v.shape[:-1]
    return quaternion_blocks_to_complex(v.reshape(*lead, r, c, 4))


def pack_quaternion_trs_odd_hermitian(V: np.ndarray) -> np.ndarray:
    """Bijectively pack ``(..., 2r, 2r)`` TRS-odd Hermitian velocity matrices to ``(..., r*(2r + 1))`` real vectors."""
    V_proj = project_quaternion_trs_odd(V)
    K = -1j * V_proj  # skew-Hermitian, TRS-even
    q = complex_to_quaternion_blocks(K)
    lead = q.shape[:-3]
    r = q.shape[-3]
    diag_idx = np.arange(r)
    # On diagonal a=a: K_aa = -K_aa^H => c0 = 0, (c1, c2, c3) arbitrary real
    diag_imag = q[..., diag_idx, diag_idx, 1:].reshape(*lead, 3 * r)
    iu, ju = np.triu_indices(r, k=1)
    if iu.size == 0:
        return diag_imag
    upper = q[..., iu, ju, :].reshape(*lead, iu.size * 4)
    return np.concatenate([diag_imag, upper], axis=-1)


def unpack_quaternion_trs_odd_hermitian(vec: np.ndarray, n_pairs: int) -> np.ndarray:
    """Inverse of ``pack_quaternion_trs_odd_hermitian``: ``(..., r*(2r + 1))`` -> ``(..., 2r, 2r)`` TRS-odd Hermitian."""
    v = np.asarray(vec, dtype=np.float64)
    r = int(n_pairs)
    expected = r * (2 * r + 1)
    if v.shape[-1] != expected:
        raise ValueError(f"Expected trailing dim {expected} for r={r}, got {v.shape}.")
    lead = v.shape[:-1]
    q = np.zeros((*lead, r, r, 4), dtype=np.float64)
    diag_idx = np.arange(r)
    q[..., diag_idx, diag_idx, 1:] = v[..., : 3 * r].reshape(*lead, r, 3)
    iu, ju = np.triu_indices(r, k=1)
    if iu.size > 0:
        upper = v[..., 3 * r :].reshape(*lead, iu.size, 4)
        q[..., iu, ju, :] = upper
        # Skew-Hermitian conjugate of quaternion (c0, c1, c2, c3) is (-c0, +c1, +c2, +c3)
        q[..., ju, iu, 0] = -upper[..., 0]
        q[..., ju, iu, 1:] = upper[..., 1:]
    return 1j * quaternion_blocks_to_complex(q)


def _apply_right_wigner_d_half_batched(T_batch: np.ndarray, u_batch: np.ndarray) -> np.ndarray:
    """Compute ``T_batch @ U_batch`` supporting either ``(N, m, m)`` full Wigner-D or ``(N, 2, 2)`` spinor."""
    N, m, _ = T_batch.shape
    if u_batch.shape == (N, m, m):
        return np.matmul(T_batch, u_batch)
    r = m // 2
    return np.matmul(T_batch.reshape(N, m * r, 2), u_batch).reshape(N, m, m)


def _scatter_add_edge_blocks(
    target: np.ndarray,
    node_idx: np.ndarray,
    edge_blocks: np.ndarray,
) -> None:
    """Fast vectorized scatter-add ``target[node_idx[e]] += edge_blocks[e]`` via sparse C++ matmul.

    Avoids NumPy's unbuffered Python-level ``np.add.at`` (~50-100x faster on 30,000+ edges).
    """
    n_edges = int(node_idx.size)
    if n_edges == 0:
        return
    n_nodes, m, _ = target.shape
    S = sp.csr_matrix(
        (np.ones(n_edges, dtype=np.float64), (node_idx, np.arange(n_edges, dtype=np.int32))),
        shape=(n_nodes, n_edges),
    )
    delta = (S @ edge_blocks.reshape(n_edges, m * m)).reshape(n_nodes, m, m)
    target += delta


# ---------------------------------------------------------------------------
# Standardized Polynomial Feature Basis & Closed-Form GCV Ridge
# ---------------------------------------------------------------------------

class _PolyFeatureMap:
    """Standardized degree-1 or degree-2 polynomial feature map (no external ML deps)."""

    def __init__(self, degree: int = 2) -> None:
        if degree not in (1, 2):
            raise ValueError(f"degree must be 1 or 2, got {degree}.")
        self.degree = int(degree)
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.n_in_: int = 0
        self.n_out_: int = 0
        self._triu_i: np.ndarray = np.empty(0, dtype=np.int64)
        self._triu_j: np.ndarray = np.empty(0, dtype=np.int64)

    def fit(self, X: np.ndarray) -> "_PolyFeatureMap":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X_arr.shape}.")
        self.n_in_ = X_arr.shape[1]
        self.mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0)
        self.scale_ = np.where(std > 1e-9, std, 1.0)
        if self.degree == 2:
            self._triu_i, self._triu_j = np.triu_indices(self.n_in_)
            self.n_out_ = 1 + self.n_in_ + int(self._triu_i.size)
        else:
            self.n_out_ = 1 + self.n_in_
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("_PolyFeatureMap must be fitted before transform.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        Z = (X_arr - self.mean_[None, :]) / self.scale_[None, :]
        N = Z.shape[0]
        ones = np.ones((N, 1), dtype=np.float64)
        if self.degree == 1:
            return np.hstack([ones, Z])
        quad = Z[:, self._triu_i] * Z[:, self._triu_j]
        return np.hstack([ones, Z, quad])

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def _gcv_ridge_solve(
    Phi: np.ndarray,
    Y: np.ndarray,
    alphas: Sequence[float] = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0),
) -> Tuple[np.ndarray, float]:
    """Solve multi-output Ridge regression with exact SVD-based Generalized Cross-Validation."""
    N, _ = Phi.shape
    U, s, Vt = np.linalg.svd(Phi, full_matrices=False)
    UtY = U.T @ Y
    total_y2 = float(np.sum(Y * Y))
    proj_y2 = float(np.sum(UtY * UtY))
    perp_y2 = max(total_y2 - proj_y2, 0.0)
    row_y2 = np.sum(UtY * UtY, axis=1)
    s2 = s * s

    best_alpha = float(alphas[-1])
    best_gcv = float("inf")
    min_dof_frac = 1.0 / max(float(N), 2.0)
    found_valid_dof = False
    for alpha in alphas:
        a = float(alpha)
        d = s2 / (s2 + a)
        tr_h = float(np.sum(d))
        rem_frac = 1.0 - tr_h / float(N)
        if rem_frac <= min_dof_frac:
            continue
        found_valid_dof = True
        rss = perp_y2 + float(np.sum(((1.0 - d) ** 2) * row_y2))
        gcv = (rss / float(N)) / (rem_frac * rem_frac)
        if gcv < best_gcv:
            best_gcv = gcv
            best_alpha = a
    if not found_valid_dof:
        best_alpha = float(max(alphas))

    filt = s / (s2 + best_alpha)
    W = Vt.T @ (filt[:, None] * UtY)
    return W, best_alpha


# ---------------------------------------------------------------------------
# Low-Rank Quaternion LoRA Operator Sub-Models
# ---------------------------------------------------------------------------

class _QuaternionHermitianLoRA:
    """Exact ``SU(2) x T`` quaternion-Hermitian LoRA: ``H(xi) = H_0 + U(xi) Lambda(xi) U(xi)^H``.

    Uses the exact quaternion polarization factorization around the dominant
    ``k = lora_rank`` Kramers-paired subspace ``U_0 in H^{r x k}``:

        ``Y(xi) = sum_mu phi_mu(xi) Y_mu  in H^{r x k}``,
        ``U(xi) = [ (s U_0 + s^{-1} Y) / sqrt(2),  (s U_0 - s^{-1} Y) / sqrt(2) ]``,
        ``Lambda = diag(+I_{2k}, -I_{2k})``,
        ``U(xi) Lambda U(xi)^H == U_0 Y(xi)^H + Y(xi) U_0^H``

    Guarantees exact Hermiticity and exact Kramers TRS to ``< 1e-15`` for every ``xi``,
    exact zero-rank-error whenever ``k == r``, and sub-millisecond batched inference.
    """

    def __init__(
        self,
        n_modes: int,
        lora_rank: int,
        poly_degree: int = 2,
        ridge_alphas: Sequence[float] = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1),
    ) -> None:
        m = int(n_modes)
        if m <= 0 or (m % 2) != 0:
            raise ValueError(f"n_modes must be positive even, got {n_modes}.")
        self.n_modes = m
        self.n_pairs = m // 2
        self.lora_rank = min(max(int(lora_rank), 1), self.n_pairs)
        self.poly_degree = int(poly_degree)
        self.ridge_alphas = tuple(float(a) for a in ridge_alphas)

        self.feat_map = _PolyFeatureMap(degree=self.poly_degree)
        self.H0: np.ndarray = np.zeros((m, m), dtype=np.complex128)
        self.U0: np.ndarray = np.zeros((m, 2 * self.lora_rank), dtype=np.complex128)
        self.Y_coeff: np.ndarray = np.zeros((1, m, 2 * self.lora_rank), dtype=np.complex128)
        self.ridge_alpha_: float = 0.0
        self.train_mae_eV_: float = 0.0

    def fit(self, X: np.ndarray, H_targets: np.ndarray) -> "_QuaternionHermitianLoRA":
        H_arr = project_quaternion_hermitian(np.asarray(H_targets, dtype=np.complex128))
        self.H0 = project_quaternion_hermitian(np.mean(H_arr, axis=0))
        dH = H_arr - self.H0[None, :, :]

        Phi = self.feat_map.fit_transform(X)
        Y_pack = pack_quaternion_hermitian(dH)
        W_pack, alpha = _gcv_ridge_solve(Phi, Y_pack, self.ridge_alphas)
        self.ridge_alpha_ = alpha
        W_mats = unpack_quaternion_hermitian(W_pack, self.n_pairs)  # (p, m, m) in Herm(r, H)

        # Extract dominant k Kramers-paired quaternion subspace U0 in H^{r x k}
        k = self.lora_rank
        if k == self.n_pairs:
            self.U0 = np.eye(self.n_modes, dtype=np.complex128)
        else:
            # Covariance C = sum_i dH_i^2 is Hermitian PSD & TRS-even
            C = np.einsum("nij,njk->ik", dH, dH)
            C = project_quaternion_hermitian(C)
            ev, vecs = linalg.eigh(C)
            top_vecs = vecs[:, ::-1]
            self.U0 = kramers_paired_svd(top_vecs, np.arange(self.n_modes, dtype=np.int64), 2 * k)

        # Y_mu = W_mu U0 - 0.5 U0 (U0^H W_mu U0)  in H^{r x k}
        WU = np.einsum("pij,jk->pik", W_mats, self.U0)
        U0H_WU = np.einsum("ij,pjk->pik", self.U0.conj().T, WU)
        Y_mats = WU - 0.5 * np.einsum("ij,pjk->pik", self.U0, U0H_WU)
        self.Y_coeff = project_quaternion(Y_mats)

        pred = self.predict(X)
        self.train_mae_eV_ = float(np.mean(np.abs(pred - H_arr)))
        return self

    def predict_lora_factors(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return explicit balanced LoRA factors ``(H0, U_batch, Lambda_batch)``.

        Satisfies ``H_batch == H0 + U_batch @ diag(Lambda_batch) @ U_batch^H`` to ``<1e-14``
        with ``U_batch`` strictly quaternion-paired (shape ``(N, m, 4*k)``) and
        ``Lambda_batch`` real Kramers-paired diagonal (shape ``(N, 4*k)``).
        """
        Phi = self.feat_map.transform(X)
        N = Phi.shape[0]
        m = self.n_modes
        k2 = 2 * self.lora_rank
        Y_flat = Phi @ self.Y_coeff.reshape(Phi.shape[1], m * k2)
        Y_batch = Y_flat.reshape(N, m, k2)

        # Per-Kramers-pair norm balancing eliminates floating-point cancellation
        Y_pairs = Y_batch.reshape(N, m, self.lora_rank, 2)
        pair_norms = np.sqrt(np.sum(np.abs(Y_pairs) ** 2, axis=(1, 3)) / 2.0 + 1e-16)  # (N, k)
        s = np.sqrt(pair_norms)  # (N, k)
        s_rep = np.repeat(s, 2, axis=1)[:, None, :]  # (N, 1, 2k)
        inv_s_rep = 1.0 / s_rep

        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        U_plus = inv_sqrt2 * (s_rep * self.U0[None, :, :] + inv_s_rep * Y_batch)
        U_minus = inv_sqrt2 * (s_rep * self.U0[None, :, :] - inv_s_rep * Y_batch)
        U_batch = np.concatenate([U_plus, U_minus], axis=2)  # (N, m, 4k)
        lam = np.empty((N, 2 * k2), dtype=np.float64)
        lam[:, :k2] = 1.0
        lam[:, k2:] = -1.0
        return self.H0, U_batch, lam

    def predict_from_phi(self, Phi: np.ndarray) -> np.ndarray:
        """Fast BLAS batched prediction ``(N, m, m)`` strictly in ``Herm(r, H)`` from precomputed ``Phi``."""
        N = Phi.shape[0]
        m = self.n_modes
        k2 = 2 * self.lora_rank
        Y_batch = (Phi @ self.Y_coeff.reshape(Phi.shape[1], m * k2)).reshape(N * m, k2)
        # Y @ U0^H + (Y @ U0^H)^H == U0 @ Y^H + Y @ U0^H == U @ diag(Lambda) @ U^H
        term = (Y_batch @ self.U0.conj().T).reshape(N, m, m)
        return self.H0[None, :, :] + term + term.conj().swapaxes(-1, -2)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Fast vectorized batched prediction ``(N, m, m)`` strictly in ``Herm(r, H)``."""
        return self.predict_from_phi(self.feat_map.transform(X))


class _QuaternionGeneralLoRA:
    """Exact ``SU(2) x T`` quaternion LoRA for couplings: ``T(xi) = T_0 + A(xi) B(xi)^H``.

    Both ``A(xi), B(xi) in H^{r x k}`` are strictly quaternion matrices so ``T(xi)``
    commutes identically with ``T`` to ``< 1e-15``. Trained via GCV Ridge + quaternion
    SVD initialization + alternating low-rank refinement when ``k < r``.
    """

    def __init__(
        self,
        n_modes: int,
        lora_rank: int,
        poly_degree: int = 2,
        ridge_alphas: Sequence[float] = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1),
        n_als_iters: int = 4,
    ) -> None:
        m = int(n_modes)
        if m <= 0 or (m % 2) != 0:
            raise ValueError(f"n_modes must be positive even, got {n_modes}.")
        self.n_modes = m
        self.n_pairs = m // 2
        self.lora_rank = min(max(int(lora_rank), 1), self.n_pairs)
        self.poly_degree = int(poly_degree)
        self.ridge_alphas = tuple(float(a) for a in ridge_alphas)
        self.n_als_iters = int(n_als_iters)

        self.feat_map = _PolyFeatureMap(degree=self.poly_degree)
        self.T0: np.ndarray = np.zeros((m, m), dtype=np.complex128)
        self.A_coeff: np.ndarray = np.zeros((1, m, 2 * self.lora_rank), dtype=np.complex128)
        self.B_coeff: np.ndarray = np.zeros((1, m, 2 * self.lora_rank), dtype=np.complex128)
        self._static_B: bool = True
        self.B0: np.ndarray = np.zeros((m, 2 * self.lora_rank), dtype=np.complex128)
        self.ridge_alpha_: float = 0.0
        self.train_mae_eV_: float = 0.0

    def fit(self, X: np.ndarray, T_targets: np.ndarray) -> "_QuaternionGeneralLoRA":
        T_arr = project_quaternion(np.asarray(T_targets, dtype=np.complex128))
        self.T0 = project_quaternion(np.mean(T_arr, axis=0))
        dT = T_arr - self.T0[None, :, :]
        N = dT.shape[0]
        m = self.n_modes
        k = self.lora_rank
        k2 = 2 * k

        Phi = self.feat_map.fit_transform(X)
        p = Phi.shape[1]
        Y_pack = pack_quaternion_general(dT)
        W_pack, alpha = _gcv_ridge_solve(Phi, Y_pack, self.ridge_alphas)
        self.ridge_alpha_ = alpha
        W_mats = unpack_quaternion_general(W_pack, self.n_pairs, self.n_pairs)  # (p, m, m)

        if k == self.n_pairs:
            # Full quaternion rank: B = I_m, A(xi) = sum_mu phi_mu(xi) W_mu
            self.B0 = np.eye(m, dtype=np.complex128)
            self.A_coeff = project_quaternion(W_mats)
            self.B_coeff = np.zeros((p, m, k2), dtype=np.complex128)
            self.B_coeff[0] = self.B0
            self._static_B = True
        else:
            # Top k Kramers-paired right singular vectors of stacked [dT_0; ...; dT_{N-1}]
            C_right = np.einsum("nji,njk->ik", dT.conj(), dT)
            C_right = project_quaternion_hermitian(C_right)
            _, vecs = linalg.eigh(C_right)
            B0 = kramers_paired_svd(vecs[:, ::-1], np.arange(m, dtype=np.int64), k2)
            self.B0 = B0
            A_coeff = project_quaternion(np.einsum("pij,jk->pik", W_mats, B0))
            B_coeff = np.zeros((p, m, k2), dtype=np.complex128)
            B_coeff[0] = B0
            self._static_B = True

            # Compute initial loss with static B0
            A_cur = np.einsum("np,pik->nik", Phi, A_coeff)
            pred_cur = np.einsum("nik,jk->nij", A_cur, B0.conj())
            best_loss = float(np.mean(np.abs(pred_cur - dT) ** 2))
            best_A = A_coeff.copy()
            best_B = B_coeff.copy()
            best_static = True

            # Optional alternating low-rank refinement of B(xi) and A(xi) in H^{r x k}
            if self.n_als_iters > 0 and N > 2 and best_loss > 1e-14:
                B_cur = np.broadcast_to(B0[None, :, :], (N, m, k2)).copy()
                for _ in range(self.n_als_iters):
                    # Step 1: per-sample optimal B_i = dT_i^H A_i (A_i^H A_i + reg I)^{-1}
                    B_tgt = np.empty((N, m, k2), dtype=np.complex128)
                    eye_k2 = np.eye(k2, dtype=np.complex128)
                    for i in range(N):
                        Ai = A_cur[i]
                        G = Ai.conj().T @ Ai + 1e-8 * eye_k2
                        B_tgt[i] = dT[i].conj().T @ Ai @ linalg.inv(G)
                    B_tgt = project_quaternion(B_tgt)
                    Wb_pack, _ = _gcv_ridge_solve(Phi, pack_quaternion_general(B_tgt), self.ridge_alphas)
                    B_c_new = unpack_quaternion_general(Wb_pack, self.n_pairs, k)
                    B_cur_new = np.einsum("np,pik->nik", Phi, B_c_new)

                    # Step 2: per-sample optimal A_i = dT_i B_i (B_i^H B_i + reg I)^{-1}
                    A_tgt = np.empty((N, m, k2), dtype=np.complex128)
                    for i in range(N):
                        Bi = B_cur_new[i]
                        G = Bi.conj().T @ Bi + 1e-8 * eye_k2
                        A_tgt[i] = dT[i] @ Bi @ linalg.inv(G)
                    A_tgt = project_quaternion(A_tgt)
                    Wa_pack, _ = _gcv_ridge_solve(Phi, pack_quaternion_general(A_tgt), self.ridge_alphas)
                    A_c_new = unpack_quaternion_general(Wa_pack, self.n_pairs, k)
                    A_cur_new = np.einsum("np,pik->nik", Phi, A_c_new)

                    pred_new = np.einsum("nik,njk->nij", A_cur_new, B_cur_new.conj())
                    loss_new = float(np.mean(np.abs(pred_new - dT) ** 2))
                    if loss_new < best_loss * (1.0 - 1e-4):
                        best_loss = loss_new
                        best_A = A_c_new
                        best_B = B_c_new
                        best_static = False
                        A_cur = A_cur_new
                        B_cur = B_cur_new
                    else:
                        break

            self.A_coeff = best_A
            self.B_coeff = best_B
            self._static_B = best_static

        pred = self.predict(X)
        self.train_mae_eV_ = float(np.mean(np.abs(pred - T_arr)))
        return self

    def predict_lora_factors(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(T0, A_batch, B_batch)`` with ``A_batch, B_batch`` of shape ``(N, m, 2*k)`` in ``H^{r x k}``."""
        Phi = self.feat_map.transform(X)
        N = Phi.shape[0]
        m = self.n_modes
        k2 = 2 * self.lora_rank
        A_batch = (Phi @ self.A_coeff.reshape(Phi.shape[1], m * k2)).reshape(N, m, k2)
        if self._static_B:
            B_batch = np.broadcast_to(self.B0[None, :, :], (N, m, k2)).copy()
        else:
            B_batch = (Phi @ self.B_coeff.reshape(Phi.shape[1], m * k2)).reshape(N, m, k2)
        return self.T0, A_batch, B_batch

    def predict_from_phi(self, Phi: np.ndarray) -> np.ndarray:
        """Fast BLAS batched prediction ``(N, m, m)`` strictly in ``H^{r x r}`` from precomputed ``Phi``."""
        N = Phi.shape[0]
        m = self.n_modes
        k2 = 2 * self.lora_rank
        A_batch = (Phi @ self.A_coeff.reshape(Phi.shape[1], m * k2)).reshape(N, m, k2)
        if self._static_B:
            prod = (A_batch.reshape(N * m, k2) @ self.B0.conj().T).reshape(N, m, m)
            return self.T0[None, :, :] + prod
        B_batch = (Phi @ self.B_coeff.reshape(Phi.shape[1], m * k2)).reshape(N, m, k2)
        return self.T0[None, :, :] + np.matmul(A_batch, B_batch.conj().swapaxes(-1, -2))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Fast vectorized batched prediction ``(N, m, m)`` strictly in ``H^{r x r}``."""
        return self.predict_from_phi(self.feat_map.transform(X))


class _QuaternionTRSOddHermitianModel:
    """Exact ``SU(2) x T``-odd Hermitian surrogate for onsite velocity ``v_on in i * SkewHerm(r, H)``."""

    def __init__(
        self,
        n_modes: int,
        poly_degree: int = 2,
        ridge_alphas: Sequence[float] = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1),
    ) -> None:
        self.n_modes = int(n_modes)
        self.n_pairs = self.n_modes // 2
        self.feat_map = _PolyFeatureMap(degree=poly_degree)
        self.ridge_alphas = tuple(float(a) for a in ridge_alphas)
        self.V0: np.ndarray = np.zeros((self.n_modes, self.n_modes), dtype=np.complex128)
        self.W_pack: np.ndarray = np.zeros((1, self.n_pairs * (2 * self.n_pairs + 1)), dtype=np.float64)
        self.is_zero_: bool = True

    def fit(self, X: np.ndarray, V_targets: np.ndarray) -> "_QuaternionTRSOddHermitianModel":
        V_arr = project_quaternion_trs_odd(np.asarray(V_targets, dtype=np.complex128))
        self.V0 = project_quaternion_trs_odd(np.mean(V_arr, axis=0))
        dV = V_arr - self.V0[None, :, :]
        Phi = self.feat_map.fit_transform(X)
        Y_pack = pack_quaternion_trs_odd_hermitian(dV)
        self.W_pack, _ = _gcv_ridge_solve(Phi, Y_pack, self.ridge_alphas)
        self.is_zero_ = bool(np.max(np.abs(self.V0)) < 1e-14 and np.max(np.abs(self.W_pack)) < 1e-14)
        return self

    def predict_from_phi(self, Phi: np.ndarray) -> np.ndarray:
        if self.is_zero_:
            return np.zeros((Phi.shape[0], self.n_modes, self.n_modes), dtype=np.complex128)
        pred_pack = Phi @ self.W_pack
        return self.V0[None, :, :] + unpack_quaternion_trs_odd_hermitian(pred_pack, self.n_pairs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_from_phi(self.feat_map.transform(X))


# ---------------------------------------------------------------------------
# KV-Cache Interior Core Reuse Bank (CachedSchurCoreBank) & MoE Telemetry
# ---------------------------------------------------------------------------

@dataclass
class MoERoutingStats:
    """Observability metrics for MoE routing and KV-Cache core reuse."""

    n_dots: int
    n_edges: int
    n_core_cache_hits: int
    n_core_cache_misses: int
    n_core_exact_routed: int
    n_edge_lora_routed: int
    n_edge_exact_routed: int
    cache_hit_rate: float
    bank_size: int

    @property
    def n_moe_exact_dots(self) -> int:
        """Alias for ``n_core_exact_routed`` (anomalous dots routed to exact Schur)."""
        return int(self.n_core_exact_routed)

    @property
    def n_moe_exact_edges(self) -> int:
        """Alias for ``n_edge_exact_routed`` (anomalous/defective necks routed to exact Schur)."""
        return int(self.n_edge_exact_routed)


class CachedSchurCoreBank:
    """Quantized KV-Cache storing pre-computed interior QD monomer Schur blocks.

    Quantizes smooth core tokens ``(delta_R, eps, delta_dip)`` onto discrete bins
    so recurring interior quantum dots across a 10,000-QD superlattice reuse
    cached Schur blocks directly, with optional exact electrostatic residual
    compensation ``+(eps - eps_bin) * I_m`` (strictly Hermitian & TRS-even).
    """

    def __init__(
        self,
        n_modes: int,
        quant_steps: Sequence[float] = (0.005, 0.004, 0.005),
        *,
        compensate_electrostatic_residual: bool = True,
        eps_feature_index: int = 1,
    ) -> None:
        self.n_modes = int(n_modes)
        steps = np.asarray(quant_steps, dtype=np.float64).ravel()
        if np.any(steps <= 0.0):
            raise ValueError(f"quant_steps must be strictly positive, got {quant_steps}.")
        self.quant_steps = steps
        self.compensate_electrostatic_residual = bool(compensate_electrostatic_residual)
        self.eps_feature_index = int(eps_feature_index)

        self._bank_H: Dict[Tuple[int, ...], np.ndarray] = {}
        self._bank_V: Dict[Tuple[int, ...], Optional[np.ndarray]] = {}
        self.hits: int = 0
        self.misses: int = 0

    @property
    def total_queries(self) -> int:
        return self.hits + self.misses

    @property
    def cache_hit_rate(self) -> float:
        tot = self.total_queries
        return float(self.hits) / float(tot) if tot > 0 else 0.0

    @property
    def bank_size(self) -> int:
        return len(self._bank_H)

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        self._bank_H.clear()
        self._bank_V.clear()
        self.reset_stats()

    def quantize(self, core_features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Quantize ``(N, d)`` core features to integer bin keys and bin-center coordinates."""
        arr = np.asarray(core_features, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        d = arr.shape[1]
        steps = self.quant_steps[:d] if self.quant_steps.size >= d else np.pad(
            self.quant_steps, (0, d - self.quant_steps.size), constant_values=self.quant_steps[-1]
        )
        bins = np.rint(arr / steps[None, :]).astype(np.int64)
        centers = bins.astype(np.float64) * steps[None, :]
        return bins, centers

    def prepopulate(
        self,
        core_features: np.ndarray,
        evaluator: Callable[[np.ndarray], Tuple[np.ndarray, Optional[np.ndarray]]],
    ) -> int:
        """Populate the cache bank on the quantized bin centers of ``core_features``."""
        bins, centers = self.quantize(core_features)
        unique_keys: List[Tuple[int, ...]] = []
        unique_centers: List[np.ndarray] = []
        seen: set[Tuple[int, ...]] = set(self._bank_H.keys())
        for i in range(bins.shape[0]):
            k = tuple(int(x) for x in bins[i])
            if k not in seen:
                seen.add(k)
                unique_keys.append(k)
                unique_centers.append(centers[i])
        if not unique_keys:
            return 0
        H_new, V_new = evaluator(np.asarray(unique_centers, dtype=np.float64))
        for j, k in enumerate(unique_keys):
            self._bank_H[k] = project_quaternion_hermitian(H_new[j])
            self._bank_V[k] = None if V_new is None else V_new[:, j].copy()
        return len(unique_keys)

    def lookup_batch(
        self,
        core_features: np.ndarray,
        evaluator: Callable[[np.ndarray], Tuple[np.ndarray, Optional[np.ndarray]]],
        *,
        need_velocity: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], int, int]:
        """Vectorized batch lookup returning ``(H_batch, V_batch_or_None, n_hits, n_misses)``."""
        arr = np.asarray(core_features, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        N = arr.shape[0]
        m = self.n_modes
        if N == 0:
            v_empty = np.empty((3, 0, m, m), dtype=np.complex128) if need_velocity else None
            return np.empty((0, m, m), dtype=np.complex128), v_empty, 0, 0

        bins, centers = self.quantize(arr)
        keys = [tuple(int(x) for x in row) for row in bins.tolist()]

        missing_keys: List[Tuple[int, ...]] = []
        missing_centers: List[np.ndarray] = []
        missing_set: set[Tuple[int, ...]] = set()
        n_hits = 0
        n_misses = 0

        for i, k in enumerate(keys):
            if k in self._bank_H and (not need_velocity or self._bank_V.get(k) is not None):
                n_hits += 1
            elif k in missing_set:
                # In-batch cache hit: reuses the single unique evaluation for this quantized token
                n_hits += 1
            else:
                n_misses += 1
                missing_set.add(k)
                missing_keys.append(k)
                missing_centers.append(centers[i])

        if missing_keys:
            H_new, V_new = evaluator(np.asarray(missing_centers, dtype=np.float64))
            for j, k in enumerate(missing_keys):
                self._bank_H[k] = project_quaternion_hermitian(H_new[j])
                if V_new is not None:
                    self._bank_V[k] = V_new[:, j].copy()
                elif k not in self._bank_V:
                    self._bank_V[k] = None

        H_out = np.empty((N, m, m), dtype=np.complex128)
        V_out = np.empty((3, N, m, m), dtype=np.complex128) if need_velocity else None
        for i, k in enumerate(keys):
            H_out[i] = self._bank_H[k]
            if need_velocity and V_out is not None:
                v_cached = self._bank_V[k]
                if v_cached is not None:
                    V_out[:, i] = v_cached
                else:
                    V_out[:, i] = 0.0

        # Exact linear residual compensation for electrostatic potential eps_q
        if self.compensate_electrostatic_residual and arr.shape[1] > self.eps_feature_index:
            d_eps = arr[:, self.eps_feature_index] - centers[:, self.eps_feature_index]
            diag_idx = np.arange(m)
            H_out[:, diag_idx, diag_idx] += d_eps[:, None]

        self.hits += n_hits
        self.misses += n_misses
        return H_out, V_out, n_hits, n_misses


# ---------------------------------------------------------------------------
# Dimer Training Sample & Superlattice Assembly Result Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DimerTrainingSample:
    """Single Schur-downfolded 2-dot dimer training sample for ``EquivariantLoRADimerSurrogate``."""

    dot_p_feat: np.ndarray                    # (3,): [delta_R_p, eps_p, delta_dip_p]
    dot_q_feat: np.ndarray                    # (3,): [delta_R_q, eps_q, delta_dip_q]
    neck_feat: np.ndarray                     # (4,): [w_neck, theta_x, theta_y, theta_z]
    H_dimer: np.ndarray                       # (2m, 2m) Schur-downfolded dimer Hamiltonian
    H_mono_p: np.ndarray                      # (m, m) Schur-downfolded monomer p Hamiltonian
    H_mono_q: np.ndarray                      # (m, m) Schur-downfolded monomer q Hamiltonian
    V_dimer: Optional[np.ndarray] = None      # optional (3, 2m, 2m) dimer velocity operators
    V_mono_p: Optional[np.ndarray] = None     # optional (3, m, m) monomer p velocity operators
    V_mono_q: Optional[np.ndarray] = None     # optional (3, m, m) monomer q velocity operators
    patch_j_generators: Optional[np.ndarray] = None  # optional (3, m, m) projected L+S generators
    card_sha256: Optional[str] = None         # optional 64-hex SHA-256 material card provenance digest


@dataclass
class SuperlatticeAssemblyResult:
    """Outputs and benchmark telemetry from ``EquivariantLoRADimerSurrogate.assemble_superlattice_csr``."""

    H_csr: sp.csr_matrix
    velocity_csr: Optional[Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]]
    assembly_time_s: float
    lora_inference_time_s: float
    bsr_to_csr_time_s: float
    routing_stats: MoERoutingStats
    grid_shape: Tuple[int, ...]
    n_qd: int
    n_modes: int
    n_edges: int
    superlattice: WannierPatchSuperlattice


# ---------------------------------------------------------------------------
# EquivariantLoRADimerSurrogate
# ---------------------------------------------------------------------------

def _normalize_neck_feat_array(neck_features: np.ndarray) -> np.ndarray:
    arr = np.asarray(neck_features, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] == 4:
        return arr
    if arr.shape[1] == 2:
        # (w_neck, theta_z) -> (w_neck, 0, 0, theta_z)
        out = np.zeros((arr.shape[0], 4), dtype=np.float64)
        out[:, 0] = arr[:, 0]
        out[:, 3] = arr[:, 1]
        return out
    raise ValueError(f"Expected neck_features with 2 or 4 columns, got shape {arr.shape}.")


def _build_coupling_feature_matrix(
    dot_p: np.ndarray,
    dot_q: np.ndarray,
    neck: np.ndarray,
) -> np.ndarray:
    """Rotation-invariant coupling feature vector ``[dR_p, dR_q, eps_p - eps_q, dip_p, dip_q, w_neck]``.

    Excludes ``theta`` so ``T_pq(theta) = T_canon(dp, dq, w_neck) @ U_rot(theta)`` is strictly
    norm-preserving and right-unitary equivariant without ad-hoc angular attenuation.
    """
    d_eps = (dot_p[:, 1] - dot_q[:, 1])[:, None]
    return np.hstack(
        [
            dot_p[:, 0:1],      # dR_p
            dot_q[:, 0:1],      # dR_q
            d_eps,              # eps_p - eps_q
            dot_p[:, 2:3],      # dip_p
            dot_q[:, 2:3],      # dip_q
            neck[:, 0:1],       # w_neck
        ]
    )


def _build_dimer_feature_matrix(
    dot_p: np.ndarray,
    dot_q: np.ndarray,
    neck: np.ndarray,
) -> np.ndarray:
    """Assemble dimer feature vector ``[dR_p, dR_q, eps_p - eps_q, dip_p, dip_q, w_neck, ||theta||^2, theta_x, theta_y, theta_z]``."""
    theta = neck[:, 1:4]
    th2 = np.sum(theta * theta, axis=1, keepdims=True)
    d_eps = (dot_p[:, 1] - dot_q[:, 1])[:, None]
    return np.hstack(
        [
            dot_p[:, 0:1],      # dR_p
            dot_q[:, 0:1],      # dR_q
            d_eps,              # eps_p - eps_q (electrostatic detuning across neck)
            dot_p[:, 2:3],      # dip_p
            dot_q[:, 2:3],      # dip_q
            neck[:, 0:1],       # w_neck
            th2,                # ||theta_tilt||^2
            theta,              # (theta_x, theta_y, theta_z)
        ]
    )


class EquivariantLoRADimerSurrogate:
    """``SU(2) x T``-equivariant quaternion ``LoRA`` dimer surrogate with ``KV-Cache`` + ``MoE`` routing.

    Learns monomer core blocks, additive neighbor neck self-energy excesses,
    ``SU(2)``-equivariant nearest-neighbor dimer couplings ``T_pq``, and
    TRS-odd velocity blocks from a small dataset of Schur-downfolded 2-dot dimers,
    then scales to 10,000+ disordered 3D QDs in ``< 1-2 s``.
    """

    def __init__(
        self,
        n_modes: int = 4,
        *,
        lora_rank: Optional[int] = None,
        poly_degree: int = 2,
        ridge_alphas: Sequence[float] = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1),
        anomaly_threshold: float = 3.5,
        use_kv_cache: bool = True,
        kv_quant_steps: Sequence[float] = (0.005, 0.004, 0.005),
        compensate_electrostatic_residual: bool = True,
        orbital_shells: Optional[Sequence[int]] = None,
        bond_direction: Sequence[float] = (1.0, 0.0, 0.0),
        patch_j_generators: Optional[np.ndarray] = None,
        require_so3_closure: bool = False,
        so3_closure_tol: float = 1e-6,
        card_sha256: Optional[str] = None,
        enable_committee: bool = True,
    ) -> None:
        m = int(n_modes)
        if m <= 0 or (m % 2) != 0:
            raise ValueError(f"n_modes must be a positive even integer, got {n_modes}.")
        self.n_modes = m
        self.n_pairs = m // 2
        self.orbital_shells: Optional[Tuple[int, ...]] = (
            None if orbital_shells is None else tuple(int(s) for s in orbital_shells)
        )
        b_dir = np.asarray(bond_direction, dtype=np.float64).ravel()
        if b_dir.size != 3 or float(np.linalg.norm(b_dir)) <= 1e-14:
            raise ValueError(f"bond_direction must be a nonzero 3-vector, got {bond_direction!r}.")
        self.bond_direction: Tuple[float, float, float] = (
            float(b_dir[0]),
            float(b_dir[1]),
            float(b_dir[2]),
        )
        self.require_so3_closure: bool = bool(require_so3_closure)
        self.so3_closure_tol: float = float(so3_closure_tol)
        self.patch_j_symmetry_group_: str = "analytic_wigner_d"
        self.patch_j_raw_so3_defect_: float = 0.0
        if patch_j_generators is None:
            self.patch_j_generators_: Optional[np.ndarray] = None
        else:
            raw_j = np.asarray(patch_j_generators, dtype=np.complex128).copy()
            is_closed, defect, axial_j = check_patch_j_representation_closure(
                raw_j,
                bond_direction=self.bond_direction,
                so3_tol=self.so3_closure_tol,
            )
            if not is_closed and self.require_so3_closure:
                raise ValueError(
                    f"patch_j_generators (n_modes={m}) violates full SO(3) representation closure: "
                    f"defect={defect:.4e} > {self.so3_closure_tol:.1e}."
                )
            self.patch_j_raw_so3_defect_ = float(defect)
            self.patch_j_symmetry_group_ = "SO(3)_full" if is_closed else "SO(2)_cylindrical"
            self.patch_j_generators_ = raw_j if is_closed else axial_j
        self.lora_rank = min(self.n_pairs, 4) if lora_rank is None else min(max(int(lora_rank), 1), self.n_pairs)
        self.poly_degree = int(poly_degree)
        self.ridge_alphas = tuple(float(a) for a in ridge_alphas)
        self.anomaly_threshold = float(anomaly_threshold)
        self.use_kv_cache = bool(use_kv_cache)

        self.core_model = _QuaternionHermitianLoRA(m, self.lora_rank, poly_degree, self.ridge_alphas)
        self.neck_left_model = _QuaternionHermitianLoRA(m, self.lora_rank, poly_degree, self.ridge_alphas)
        self.neck_right_model = _QuaternionHermitianLoRA(m, self.lora_rank, poly_degree, self.ridge_alphas)
        self.coupling_model = _QuaternionGeneralLoRA(m, self.lora_rank, poly_degree, self.ridge_alphas)

        # Head-2 committee models (complementary linear / stronger-ridge inductive bias for OOD detection)
        self.enable_committee: bool = bool(enable_committee)
        head2_deg = 1 if int(poly_degree) >= 2 else 2
        head2_alphas = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
        head2_rank = max(1, self.lora_rank - 1) if self.lora_rank > 1 else 1
        self._head2_core_model = _QuaternionHermitianLoRA(m, head2_rank, head2_deg, head2_alphas)
        self._head2_neck_left_model = _QuaternionHermitianLoRA(m, head2_rank, head2_deg, head2_alphas)
        self._head2_neck_right_model = _QuaternionHermitianLoRA(m, head2_rank, head2_deg, head2_alphas)
        self._head2_coupling_model = _QuaternionGeneralLoRA(m, head2_rank, head2_deg, head2_alphas)

        self.init_card_sha256: Optional[str] = None if card_sha256 is None else str(card_sha256).lower()
        self.trained_card_sha256_: Optional[str] = self.init_card_sha256

        self.has_velocity: bool = False
        self.vel_core_models: List[_QuaternionTRSOddHermitianModel] = []
        self.vel_neck_left_models: List[_QuaternionTRSOddHermitianModel] = []
        self.vel_neck_right_models: List[_QuaternionTRSOddHermitianModel] = []
        self.vel_coupling_models: List[_QuaternionGeneralLoRA] = []

        self.core_bank = CachedSchurCoreBank(
            m,
            quant_steps=kv_quant_steps,
            compensate_electrostatic_residual=compensate_electrostatic_residual,
        )

        self._fitted: bool = False
        self.dot_feat_mean_: np.ndarray = np.zeros(3, dtype=np.float64)
        self.dot_feat_std_: np.ndarray = np.ones(3, dtype=np.float64)
        self.dot_feat_cov_inv_: np.ndarray = np.eye(3, dtype=np.float64)
        self.neck_feat_mean_: np.ndarray = np.zeros(4, dtype=np.float64)
        self.neck_feat_std_: np.ndarray = np.ones(4, dtype=np.float64)
        self.dimer_feat_mean_: np.ndarray = np.zeros(10, dtype=np.float64)
        self.dimer_feat_cov_inv_: np.ndarray = np.eye(10, dtype=np.float64)
        self.fit_diagnostics_: Dict[str, Any] = {}

    def fit(
        self,
        samples: Sequence[DimerTrainingSample],
        *,
        prepopulate_cache: bool = True,
        card_sha256: Optional[str] = None,
    ) -> "EquivariantLoRADimerSurrogate":
        """Fit quaternion LoRA adapters on Schur-downfolded 2-dot dimer samples."""
        if len(samples) < 4:
            raise ValueError(f"Need at least 4 dimer training samples, got {len(samples)}.")
        m = self.n_modes

        dot_p_arr = np.asarray([s.dot_p_feat for s in samples], dtype=np.float64)
        dot_q_arr = np.asarray([s.dot_q_feat for s in samples], dtype=np.float64)
        neck_arr = _normalize_neck_feat_array(np.asarray([s.neck_feat for s in samples], dtype=np.float64))

        H_mono_p = np.asarray([s.H_mono_p for s in samples], dtype=np.complex128)
        H_mono_q = np.asarray([s.H_mono_q for s in samples], dtype=np.complex128)
        H_dimer = np.asarray([s.H_dimer for s in samples], dtype=np.complex128)

        # Validate shapes
        n_samp = len(samples)
        if H_dimer.shape != (n_samp, 2 * m, 2 * m):
            raise ValueError(f"H_dimer shape {H_dimer.shape} != {(n_samp, 2 * m, 2 * m)}.")

        # Validate material card provenance consistency across training samples
        sample_cards = {str(s.card_sha256).lower() for s in samples if s.card_sha256 is not None}
        if len(sample_cards) > 1:
            raise ValueError(
                f"Training samples span multiple distinct card_sha256 digests ({sorted(sample_cards)}); "
                "silent cross-material training is forbidden."
            )
        resolved_card = (
            str(card_sha256).lower()
            if card_sha256 is not None
            else (next(iter(sample_cards)) if len(sample_cards) == 1 else self.init_card_sha256)
        )
        if card_sha256 is not None and len(sample_cards) == 1 and resolved_card != next(iter(sample_cards)):
            raise ValueError(
                f"Explicit card_sha256={resolved_card} conflicts with sample card_sha256={next(iter(sample_cards))}."
            )
        self.trained_card_sha256_ = resolved_card

        # Record feature statistics & regularized Mahalanobis precision for OOD detection
        all_dots = np.vstack([dot_p_arr, dot_q_arr])
        self.dot_feat_mean_ = np.mean(all_dots, axis=0)
        std_d = np.std(all_dots, axis=0)
        self.dot_feat_std_ = np.where(std_d > 1e-8, std_d, 1.0)
        dot_centered = (all_dots - self.dot_feat_mean_[None, :]) / self.dot_feat_std_[None, :]
        cov_dot = (dot_centered.T @ dot_centered) / max(1, all_dots.shape[0] - 1) + 0.05 * np.eye(3)
        self.dot_feat_cov_inv_ = linalg.inv(cov_dot)

        self.neck_feat_mean_ = np.mean(neck_arr, axis=0)
        std_n = np.std(neck_arr, axis=0)
        self.neck_feat_std_ = np.where(std_n > 1e-8, std_n, 1.0)

        # 1. Core monomer model trained on both p and q dots (2 * n_samp monomers!)
        all_H_mono = np.concatenate([H_mono_p, H_mono_q], axis=0)
        self.core_model.fit(all_dots, all_H_mono)

        # 2. Dimer excess onsite self-energies & Wigner-D-unrotated inter-dot coupling
        X_dimer = _build_dimer_feature_matrix(dot_p_arr, dot_q_arr, neck_arr)
        X_coup = _build_coupling_feature_matrix(dot_p_arr, dot_q_arr, neck_arr)
        self.dimer_feat_mean_ = np.mean(X_dimer, axis=0)
        dim_std = np.where(np.std(X_dimer, axis=0) > 1e-8, np.std(X_dimer, axis=0), 1.0)
        self._dimer_feat_std_ = dim_std
        dim_centered = (X_dimer - self.dimer_feat_mean_[None, :]) / dim_std[None, :]
        cov_dim = (dim_centered.T @ dim_centered) / max(1, X_dimer.shape[0] - 1) + 0.05 * np.eye(X_dimer.shape[1])
        self.dimer_feat_cov_inv_ = linalg.inv(cov_dim)
        dH_left = H_dimer[:, :m, :m] - H_mono_p
        dH_right = H_dimer[:, m:, m:] - H_mono_q
        T_raw = H_dimer[:, :m, m:]

        # Factor out exact bond-frame Wigner-D^(l)(R) kron D^(1/2)(R) spatial-orbital + spin rotation
        if self.patch_j_generators_ is None and samples[0].patch_j_generators is not None:
            raw_j_fit = np.asarray(samples[0].patch_j_generators, dtype=np.complex128).copy()
            is_closed_fit, defect_fit, axial_j_fit = check_patch_j_representation_closure(
                raw_j_fit,
                bond_direction=self.bond_direction,
                so3_tol=self.so3_closure_tol,
            )
            if not is_closed_fit and self.require_so3_closure:
                raise ValueError(
                    f"Sample patch_j_generators (n_modes={m}) violates full SO(3) representation closure: "
                    f"defect={defect_fit:.4e} > {self.so3_closure_tol:.1e}."
                )
            self.patch_j_raw_so3_defect_ = float(defect_fit)
            self.patch_j_symmetry_group_ = "SO(3)_full" if is_closed_fit else "SO(2)_cylindrical"
            self.patch_j_generators_ = raw_j_fit if is_closed_fit else axial_j_fit
        u_rot = wigner_d_bond_frame_batched(
            neck_arr[:, 1:4],
            n_modes=m,
            orbital_shells=self.orbital_shells,
            bond_direction=self.bond_direction,
            patch_j_generators=self.patch_j_generators_,
            enforce_representation_closure=True,
            require_so3_closure=self.require_so3_closure,
            so3_closure_tol=self.so3_closure_tol,
        )  # (N, m, m)
        u_rot_dag = u_rot.conj().swapaxes(-1, -2)
        T_canon = _apply_right_wigner_d_half_batched(T_raw, u_rot_dag)

        self.neck_left_model.fit(X_dimer, dH_left)
        self.neck_right_model.fit(X_dimer, dH_right)
        self.coupling_model.fit(X_coup, T_canon)

        if self.enable_committee:
            # Train second committee head on deterministic half-fold / stronger-ridge linear view
            if n_samp >= 8:
                fold_idx = np.arange(0, n_samp, 2, dtype=np.int64)
                if fold_idx.size < 4:
                    fold_idx = np.arange(min(n_samp, 4), dtype=np.int64)
            else:
                fold_idx = np.arange(n_samp, dtype=np.int64)
            dots_f = np.vstack([dot_p_arr[fold_idx], dot_q_arr[fold_idx]])
            mono_f = np.concatenate([H_mono_p[fold_idx], H_mono_q[fold_idx]], axis=0)
            self._head2_core_model.fit(dots_f, mono_f)
            self._head2_neck_left_model.fit(X_dimer[fold_idx], dH_left[fold_idx])
            self._head2_neck_right_model.fit(X_dimer[fold_idx], dH_right[fold_idx])
            self._head2_coupling_model.fit(X_coup[fold_idx], T_canon[fold_idx])

        # 3. Optional downfolded velocity operator surrogate (strictly Hermitian & TRS-odd!)
        self.has_velocity = all(
            (s.V_dimer is not None and s.V_mono_p is not None and s.V_mono_q is not None)
            for s in samples
        )
        self.vel_core_models = []
        self.vel_neck_left_models = []
        self.vel_neck_right_models = []
        self.vel_coupling_models = []
        if self.has_velocity:
            V_mono_p = np.asarray([s.V_mono_p for s in samples], dtype=np.complex128)  # (N, 3, m, m)
            V_mono_q = np.asarray([s.V_mono_q for s in samples], dtype=np.complex128)
            V_dimer = np.asarray([s.V_dimer for s in samples], dtype=np.complex128)    # (N, 3, 2m, 2m)
            for ax in range(3):
                vc = _QuaternionTRSOddHermitianModel(m, self.poly_degree, self.ridge_alphas)
                vc.fit(all_dots, np.concatenate([V_mono_p[:, ax], V_mono_q[:, ax]], axis=0))
                self.vel_core_models.append(vc)

                vl = _QuaternionTRSOddHermitianModel(m, self.poly_degree, self.ridge_alphas)
                vl.fit(X_dimer, V_dimer[:, ax, :m, :m] - V_mono_p[:, ax])
                self.vel_neck_left_models.append(vl)

                vr = _QuaternionTRSOddHermitianModel(m, self.poly_degree, self.ridge_alphas)
                vr.fit(X_dimer, V_dimer[:, ax, m:, m:] - V_mono_q[:, ax])
                self.vel_neck_right_models.append(vr)

                # V_pq = i * K_pq * R(theta) => K_pq_canon = (-i V_pq) * R(theta)^H in H^{r x r}!
                K_raw = -1j * V_dimer[:, ax, :m, m:]
                K_canon = _apply_right_wigner_d_half_batched(K_raw, u_rot_dag)
                vk = _QuaternionGeneralLoRA(m, self.lora_rank, self.poly_degree, self.ridge_alphas)
                vk.fit(X_coup, K_canon)
                self.vel_coupling_models.append(vk)

        self._fitted = True

        # Pre-populate KV-Cache core bank on training core tokens
        self.core_bank.clear()
        if self.use_kv_cache and prepopulate_cache:
            self.core_bank.prepopulate(all_dots, self._eval_core_lora_batch)

        self.fit_diagnostics_ = {
            "n_samples": n_samp,
            "n_modes": m,
            "lora_rank": self.lora_rank,
            "core_train_mae_eV": self.core_model.train_mae_eV_,
            "neck_left_train_mae_eV": self.neck_left_model.train_mae_eV_,
            "neck_right_train_mae_eV": self.neck_right_model.train_mae_eV_,
            "coupling_train_mae_eV": self.coupling_model.train_mae_eV_,
            "has_velocity": self.has_velocity,
            "initial_bank_size": self.core_bank.bank_size,
            "trained_card_sha256": self.trained_card_sha256_,
            "enable_committee": self.enable_committee,
        }
        return self

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("EquivariantLoRADimerSurrogate must be fitted before inference.")

    def _eval_core_lora_batch(self, dot_features: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        H_core = self.core_model.predict(dot_features)
        if not self.has_velocity:
            return H_core, None
        V_core = np.stack([vc.predict(dot_features) for vc in self.vel_core_models], axis=0)
        return H_core, V_core

    def core_anomaly_scores(self, dot_features: np.ndarray) -> np.ndarray:
        """Per-dot standardized max-abs z-score for MoE anomaly routing."""
        arr = np.asarray(dot_features, dtype=np.float64)
        z = np.abs(arr - self.dot_feat_mean_[None, :]) / self.dot_feat_std_[None, :]
        return np.max(z, axis=1)

    def neck_anomaly_scores(self, neck_features: np.ndarray) -> np.ndarray:
        """Per-neck standardized max-abs z-score for MoE anomaly routing."""
        arr = _normalize_neck_feat_array(neck_features)
        z = np.abs(arr - self.neck_feat_mean_[None, :]) / self.neck_feat_std_[None, :]
        return np.max(z, axis=1)

    def core_mahalanobis_scores(self, dot_features: np.ndarray) -> np.ndarray:
        """Per-dot Mahalanobis distance in standardized 3D monomer feature space."""
        self._check_fitted()
        arr = np.asarray(dot_features, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        zc = (arr - self.dot_feat_mean_[None, :]) / self.dot_feat_std_[None, :]
        q = np.sum((zc @ self.dot_feat_cov_inv_) * zc, axis=1)
        return np.sqrt(np.maximum(0.0, q))

    def dimer_mahalanobis_scores(
        self,
        dot_p_features: np.ndarray,
        dot_q_features: np.ndarray,
        neck_features: np.ndarray,
    ) -> np.ndarray:
        """Per-dimer Mahalanobis distance in standardized 10D dimer feature space."""
        self._check_fitted()
        dp = np.asarray(dot_p_features, dtype=np.float64)
        dq = np.asarray(dot_q_features, dtype=np.float64)
        if dp.ndim == 1:
            dp = dp[None, :]
        if dq.ndim == 1:
            dq = dq[None, :]
        nk = _normalize_neck_feat_array(neck_features)
        X_dim = _build_dimer_feature_matrix(dp, dq, nk)
        std = getattr(self, "_dimer_feat_std_", np.ones(X_dim.shape[1], dtype=np.float64))
        zc = (X_dim - self.dimer_feat_mean_[None, :]) / std[None, :]
        q = np.sum((zc @ self.dimer_feat_cov_inv_) * zc, axis=1)
        return np.sqrt(np.maximum(0.0, q))

    def monomer_committee_disagreement(self, dot_features: np.ndarray) -> np.ndarray:
        """Per-monomer 2-head committee Frobenius disagreement ``||H_1 - H_2||_F`` in eV."""
        self._check_fitted()
        arr = np.asarray(dot_features, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        h1 = self.core_model.predict(arr)
        if not self.enable_committee:
            return np.zeros(arr.shape[0], dtype=np.float64)
        h2 = self._head2_core_model.predict(arr)
        diff = h1 - h2
        return np.sqrt(np.sum(np.abs(diff) ** 2, axis=(1, 2)))

    def predict_full_dimer_hamiltonian(
        self,
        dot_p_features: np.ndarray,
        dot_q_features: np.ndarray,
        neck_features: np.ndarray,
        *,
        head: int = 1,
    ) -> np.ndarray:
        """Predict full ``(N, 2m, 2m)`` dimer Hamiltonian blocks for committee head 1 or 2."""
        self._check_fitted()
        dp = np.asarray(dot_p_features, dtype=np.float64)
        dq = np.asarray(dot_q_features, dtype=np.float64)
        if dp.ndim == 1:
            dp = dp[None, :]
        if dq.ndim == 1:
            dq = dq[None, :]
        nk = _normalize_neck_feat_array(neck_features)
        m = self.n_modes
        n_b = dp.shape[0]
        X_dim = _build_dimer_feature_matrix(dp, dq, nk)
        X_coup = _build_coupling_feature_matrix(dp, dq, nk)
        u_rot = wigner_d_bond_frame_batched(
            nk[:, 1:4],
            n_modes=m,
            orbital_shells=self.orbital_shells,
            bond_direction=self.bond_direction,
            patch_j_generators=self.patch_j_generators_,
        )
        if int(head) == 1 or not self.enable_committee:
            hp = self.core_model.predict(dp)
            hq = self.core_model.predict(dq)
            dl = self.neck_left_model.predict(X_dim)
            dr = self.neck_right_model.predict(X_dim)
            tc = self.coupling_model.predict(X_coup)
        elif int(head) == 2:
            hp = self._head2_core_model.predict(dp)
            hq = self._head2_core_model.predict(dq)
            dl = self._head2_neck_left_model.predict(X_dim)
            dr = self._head2_neck_right_model.predict(X_dim)
            tc = self._head2_coupling_model.predict(X_coup)
        else:
            raise ValueError(f"Unsupported committee head={head}; expected 1 or 2.")

        tpq = _apply_right_wigner_d_half_batched(tc, u_rot)
        H_out = np.zeros((n_b, 2 * m, 2 * m), dtype=np.complex128)
        H_out[:, :m, :m] = hp + dl
        H_out[:, m:, m:] = hq + dr
        H_out[:, :m, m:] = tpq
        H_out[:, m:, :m] = tpq.conj().swapaxes(-1, -2)
        return H_out

    def dimer_committee_disagreement(
        self,
        dot_p_features: np.ndarray,
        dot_q_features: np.ndarray,
        neck_features: np.ndarray,
    ) -> np.ndarray:
        """Per-dimer 2-head committee Frobenius disagreement ``||H_dimer^(1) - H_dimer^(2)||_F`` in eV."""
        self._check_fitted()
        h1 = self.predict_full_dimer_hamiltonian(dot_p_features, dot_q_features, neck_features, head=1)
        if not self.enable_committee:
            return np.zeros(h1.shape[0], dtype=np.float64)
        h2 = self.predict_full_dimer_hamiltonian(dot_p_features, dot_q_features, neck_features, head=2)
        diff = h1 - h2
        return np.sqrt(np.sum(np.abs(diff) ** 2, axis=(1, 2)))

    def predict_monomer(
        self,
        dot_features: np.ndarray,
        *,
        use_cache: Optional[bool] = None,
    ) -> np.ndarray:
        """Predict monomer core blocks ``(N, m, m)`` strictly in ``Herm(r, H)``."""
        self._check_fitted()
        arr = np.asarray(dot_features, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        use_c = self.use_kv_cache if use_cache is None else bool(use_cache)
        if use_c:
            H_out, _, _, _ = self.core_bank.lookup_batch(arr, self._eval_core_lora_batch, need_velocity=False)
            return H_out
        return self.core_model.predict(arr)

    def predict_dimer(
        self,
        dot_p_features: np.ndarray,
        dot_q_features: np.ndarray,
        neck_features: np.ndarray,
        *,
        return_velocity: bool = False,
        velocity_axes: Optional[Sequence[int]] = None,
    ) -> Union[
        Tuple[np.ndarray, np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ]:
        """Predict batched dimer blocks ``(dH_left, dH_right, T_pq)`` with exact ``SU(2) x T`` equivariance."""
        self._check_fitted()
        dp = np.asarray(dot_p_features, dtype=np.float64)
        dq = np.asarray(dot_q_features, dtype=np.float64)
        if dp.ndim == 1:
            dp = dp[None, :]
        if dq.ndim == 1:
            dq = dq[None, :]
        nk = _normalize_neck_feat_array(neck_features)

        # Compute standardized polynomial bases for onsite-excess and rotation-invariant coupling models
        X_dim = _build_dimer_feature_matrix(dp, dq, nk)
        X_coup = _build_coupling_feature_matrix(dp, dq, nk)
        Phi_dim = self.neck_left_model.feat_map.transform(X_dim)
        Phi_coup = self.coupling_model.feat_map.transform(X_coup)
        dH_l = self.neck_left_model.predict_from_phi(Phi_dim)
        dH_r = self.neck_right_model.predict_from_phi(Phi_dim)
        T_canon = self.coupling_model.predict_from_phi(Phi_coup)
        u_rot = wigner_d_bond_frame_batched(
            nk[:, 1:4],
            n_modes=self.n_modes,
            orbital_shells=self.orbital_shells,
            bond_direction=self.bond_direction,
            patch_j_generators=self.patch_j_generators_,
        )
        T_pq = _apply_right_wigner_d_half_batched(T_canon, u_rot)

        if not return_velocity:
            return dH_l, dH_r, T_pq
        if not self.has_velocity:
            raise ValueError("Surrogate was fitted without velocity operators.")

        axes = (0, 1, 2) if velocity_axes is None else tuple(int(a) for a in velocity_axes)
        dV_l = np.stack([self.vel_neck_left_models[ax].predict_from_phi(Phi_dim) for ax in axes], axis=0)
        dV_r = np.stack([self.vel_neck_right_models[ax].predict_from_phi(Phi_dim) for ax in axes], axis=0)
        V_pq_list: List[np.ndarray] = []
        for ax in axes:
            K_canon = self.vel_coupling_models[ax].predict_from_phi(Phi_coup)
            K_rot = _apply_right_wigner_d_half_batched(K_canon, u_rot)
            V_pq_list.append(1j * K_rot)
        V_pq = np.stack(V_pq_list, axis=0)
        return dH_l, dH_r, T_pq, dV_l, dV_r, V_pq

    @staticmethod
    def _unpack_dot_and_neck_inputs(
        dot_features: np.ndarray,
        edge_src: np.ndarray,
        edge_dst: np.ndarray,
        neck_features: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Accept either ``(N, 3)`` + explicit ``neck_features`` OR unified ``(N, 5)`` / ``(N, 7)`` arrays.

        Unified per-QD formats:
        - ``(N, 5)``: ``[delta_R, eps, w_neck, theta_tilt_z, delta_dip]``
        - ``(N, 7)``: ``[delta_R, eps, w_neck, theta_x, theta_y, theta_z, delta_dip]``
        """
        df = np.asarray(dot_features, dtype=np.float64)
        if df.ndim != 2:
            raise ValueError(f"dot_features must be 2D, got shape {df.shape}.")
        if not np.all(np.isfinite(df)):
            raise ValueError("dot_features must contain only finite values (NaN/Inf rejected).")
        if neck_features is not None and not np.all(np.isfinite(np.asarray(neck_features, dtype=np.float64))):
            raise ValueError("neck_features must contain only finite values (NaN/Inf rejected).")
        n_edges = int(edge_src.size)

        if df.shape[1] == 3:
            core_f = df
            if neck_features is None:
                neck_f = np.zeros((n_edges, 4), dtype=np.float64)
            else:
                neck_f = _normalize_neck_feat_array(neck_features)
        elif df.shape[1] == 5:
            # [dR, eps, w_neck, theta_z, dip]
            core_f = df[:, [0, 1, 4]]
            if neck_features is not None:
                neck_f = _normalize_neck_feat_array(neck_features)
            else:
                neck_f = np.zeros((n_edges, 4), dtype=np.float64)
                if n_edges > 0:
                    neck_f[:, 0] = 0.5 * (df[edge_src, 2] + df[edge_dst, 2])
                    neck_f[:, 3] = df[edge_dst, 3] - df[edge_src, 3]
        elif df.shape[1] == 7:
            # [dR, eps, w_neck, tx, ty, tz, dip]
            core_f = df[:, [0, 1, 6]]
            if neck_features is not None:
                neck_f = _normalize_neck_feat_array(neck_features)
            else:
                neck_f = np.zeros((n_edges, 4), dtype=np.float64)
                if n_edges > 0:
                    neck_f[:, 0] = 0.5 * (df[edge_src, 2] + df[edge_dst, 2])
                    neck_f[:, 1:4] = df[edge_dst, 3:6] - df[edge_src, 3:6]
        else:
            raise ValueError(
                f"dot_features must have 3, 5, or 7 columns, got shape {df.shape}."
            )
        if neck_f.shape != (n_edges, 4):
            raise ValueError(f"Resolved neck_features shape {neck_f.shape} != {(n_edges, 4)}.")
        return core_f, neck_f

    def assemble_superlattice_csr(
        self,
        dot_features: np.ndarray,
        *,
        grid_shape: Optional[Tuple[int, ...]] = None,
        neck_features: Optional[np.ndarray] = None,
        edges: Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = None,
        periodic: Union[bool, Sequence[bool]] = False,
        compute_velocity: bool = True,
        use_cache: Optional[bool] = None,
        exact_core_evaluator: Optional[Callable[[np.ndarray], Tuple[np.ndarray, Optional[np.ndarray]]]] = None,
        exact_dimer_evaluator: Optional[
            Callable[
                [np.ndarray, np.ndarray, np.ndarray],
                Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]],
            ]
        ] = None,
        defect_edge_mask: Optional[np.ndarray] = None,
        query_card_sha256: Optional[str] = None,
    ) -> SuperlatticeAssemblyResult:
        """Assemble a disordered 1D/2D/3D superlattice CSR Hamiltonian + velocity operators.

        Scales cleanly to ``10,000`` QDs (``20x20x25``, ``m=16`` -> ``D_eff = 160,000``)
        with vectorized batched quaternion LoRA inference, ``CachedSchurCoreBank``
        core reuse, ``MoE`` anomaly routing, and sorted BSR->CSR expansion in ``< 1-2 s``.
        """
        self._check_fitted()
        t_start = time.perf_counter()

        df = np.asarray(dot_features, dtype=np.float64)
        n_qd = int(df.shape[0])
        m = self.n_modes

        if edges is not None:
            edge_src = np.asarray(edges[0], dtype=np.int32).ravel()
            edge_dst = np.asarray(edges[1], dtype=np.int32).ravel()
            edge_axes = (
                np.zeros(edge_src.size, dtype=np.int8)
                if len(edges) < 3 or edges[2] is None
                else np.asarray(edges[2], dtype=np.int8).ravel()
            )
            shape = (n_qd,) if grid_shape is None else tuple(int(x) for x in grid_shape)
        else:
            shape = (n_qd,) if grid_shape is None else tuple(int(x) for x in grid_shape)
            if int(np.prod(shape)) != n_qd:
                raise ValueError(f"grid_shape={shape} product != N_QD={n_qd}.")
            edge_src, edge_dst, edge_axes = WannierPatchSuperlattice.build_grid_edges(shape, periodic=periodic)

        n_edges = int(edge_src.size)
        core_f, neck_f = self._unpack_dot_and_neck_inputs(df, edge_src, edge_dst, neck_features)

        want_vel = bool(compute_velocity and self.has_velocity)
        use_c = self.use_kv_cache if use_cache is None else bool(use_cache)

        t_inf0 = time.perf_counter()

        foreign_card_mismatch = False
        if query_card_sha256 is not None:
            q_sha = str(query_card_sha256).lower()
            if self.trained_card_sha256_ is None or q_sha != self.trained_card_sha256_:
                foreign_card_mismatch = True
                if exact_core_evaluator is None or (n_edges > 0 and exact_dimer_evaluator is None):
                    raise RuntimeError(
                        f"Foreign material card_sha256={q_sha} != trained_card_sha256={self.trained_card_sha256_}; "
                        "exact Oracle evaluators are required (silent cross-material extrapolation is forbidden)."
                    )

        # ------------------------------------------------------------------
        # MoE Stage 1: Core Monomer Onsite Blocks (KV-Cache / LoRA / Exact)
        # ------------------------------------------------------------------
        core_z = self.core_anomaly_scores(core_f)
        if foreign_card_mismatch:
            core_anom_mask = np.ones(n_qd, dtype=bool)
        else:
            core_anom_mask = (core_z > self.anomaly_threshold) if exact_core_evaluator is not None else np.zeros(n_qd, dtype=bool)
        smooth_core_idx = np.flatnonzero(~core_anom_mask)
        anom_core_idx = np.flatnonzero(core_anom_mask)

        onsite = np.empty((n_qd, m, m), dtype=np.complex128)
        v_ons = np.zeros((3, n_qd, m, m), dtype=np.complex128) if want_vel else None

        n_cache_hits = 0
        n_cache_misses = 0
        if smooth_core_idx.size > 0:
            if use_c:
                H_sm, V_sm, n_cache_hits, n_cache_misses = self.core_bank.lookup_batch(
                    core_f[smooth_core_idx], self._eval_core_lora_batch, need_velocity=want_vel
                )
            else:
                H_sm, V_sm = self._eval_core_lora_batch(core_f[smooth_core_idx])
                n_cache_misses = int(smooth_core_idx.size)
            onsite[smooth_core_idx] = H_sm
            if want_vel and V_sm is not None and v_ons is not None:
                v_ons[:, smooth_core_idx] = V_sm

        if anom_core_idx.size > 0 and exact_core_evaluator is not None:
            H_ex, V_ex = exact_core_evaluator(core_f[anom_core_idx])
            onsite[anom_core_idx] = project_quaternion_hermitian(H_ex)
            if want_vel and V_ex is not None and v_ons is not None:
                v_ons[:, anom_core_idx] = V_ex

        # ------------------------------------------------------------------
        # MoE Stage 2: Dimer Neck Couplings & Onsite Excess (LoRA / Exact)
        # ------------------------------------------------------------------
        couplings = np.empty((n_edges, m, m), dtype=np.complex128)
        v_cpl: Optional[np.ndarray] = None
        if want_vel:
            # Store axis-aligned inter-dot velocity (N_edges, m, m) for 3x faster 3D CSR assembly!
            # Use full (3, N_edges, m, m) when 1D or non-grid edges may have transverse velocity
            axis_specialized = (len(shape) == 3) and (edges is None)
            v_cpl = (
                np.empty((n_edges, m, m), dtype=np.complex128)
                if axis_specialized
                else np.empty((3, n_edges, m, m), dtype=np.complex128)
            )
        else:
            axis_specialized = False

        n_edge_exact = 0
        n_edge_lora = 0
        if n_edges > 0:
            edge_z = np.maximum(
                self.neck_anomaly_scores(neck_f),
                np.maximum(core_z[edge_src], core_z[edge_dst]),
            )
            anom_edge = np.ones(n_edges, dtype=bool) if foreign_card_mismatch else (edge_z > self.anomaly_threshold)
            if defect_edge_mask is not None:
                anom_edge = anom_edge | np.asarray(defect_edge_mask, dtype=bool).ravel()
            if exact_dimer_evaluator is None:
                anom_edge = np.zeros(n_edges, dtype=bool)

            lora_e = np.flatnonzero(~anom_edge)
            exact_e = np.flatnonzero(anom_edge)
            n_edge_lora = int(lora_e.size)
            n_edge_exact = int(exact_e.size)

            dH_l = np.empty((n_edges, m, m), dtype=np.complex128)
            dH_r = np.empty((n_edges, m, m), dtype=np.complex128)
            vel_axes_eval = (0,) if axis_specialized else (0, 1, 2)
            has_vel_ons_excess = want_vel and (
                any(not self.vel_neck_left_models[ax].is_zero_ for ax in vel_axes_eval)
                or any(not self.vel_neck_right_models[ax].is_zero_ for ax in vel_axes_eval)
                or (exact_e.size > 0 and exact_dimer_evaluator is not None)
            )
            dV_l = np.zeros((len(vel_axes_eval), n_edges, m, m), dtype=np.complex128) if has_vel_ons_excess else None
            dV_r = np.zeros((len(vel_axes_eval), n_edges, m, m), dtype=np.complex128) if has_vel_ons_excess else None

            if lora_e.size > 0:
                dp_e = core_f[edge_src[lora_e]]
                dq_e = core_f[edge_dst[lora_e]]
                nk_e = neck_f[lora_e]
                if want_vel:
                    res_v = self.predict_dimer(
                        dp_e, dq_e, nk_e, return_velocity=True, velocity_axes=vel_axes_eval
                    )
                    assert len(res_v) == 6
                    dl, dr, t_e, dvl, dvr, v_e = res_v
                    dH_l[lora_e] = dl
                    dH_r[lora_e] = dr
                    couplings[lora_e] = t_e
                    assert v_cpl is not None
                    if dV_l is not None and dV_r is not None:
                        dV_l[:, lora_e] = dvl
                        dV_r[:, lora_e] = dvr
                    if axis_specialized:
                        v_cpl[lora_e] = v_e[0]
                    else:
                        v_cpl[:, lora_e] = v_e
                else:
                    res_h = self.predict_dimer(dp_e, dq_e, nk_e, return_velocity=False)
                    assert len(res_h) == 3
                    dl, dr, t_e = res_h
                    dH_l[lora_e] = dl
                    dH_r[lora_e] = dr
                    couplings[lora_e] = t_e

            if exact_e.size > 0 and exact_dimer_evaluator is not None:
                dl_x, dr_x, t_x, dvl_x, dvr_x, v_x = exact_dimer_evaluator(
                    core_f[edge_src[exact_e]], core_f[edge_dst[exact_e]], neck_f[exact_e]
                )
                dH_l[exact_e] = project_quaternion_hermitian(dl_x)
                dH_r[exact_e] = project_quaternion_hermitian(dr_x)
                couplings[exact_e] = project_quaternion(t_x)
                if want_vel and v_cpl is not None:
                    if dV_l is not None and dvl_x is not None:
                        dV_l[:, exact_e] = dvl_x[list(vel_axes_eval)]
                    if dV_r is not None and dvr_x is not None:
                        dV_r[:, exact_e] = dvr_x[list(vel_axes_eval)]
                    if v_x is not None:
                        if axis_specialized:
                            v_cpl[exact_e] = v_x[0]
                        else:
                            v_cpl[:, exact_e] = v_x

            # Fast C++ sparse-matrix scatter-add of additive neighbor neck self-energies
            _scatter_add_edge_blocks(onsite, edge_src, dH_l)
            _scatter_add_edge_blocks(onsite, edge_dst, dH_r)
            if want_vel and v_ons is not None and dV_l is not None and dV_r is not None:
                for local_ax, ax in enumerate(vel_axes_eval):
                    _scatter_add_edge_blocks(v_ons[ax], edge_src, dV_l[local_ax])
                    _scatter_add_edge_blocks(v_ons[ax], edge_dst, dV_r[local_ax])

        t_inf1 = time.perf_counter()

        # ------------------------------------------------------------------
        # Stage 3: High-Throughput Vectorized BSR -> CSR Superlattice Build
        # ------------------------------------------------------------------
        sl = WannierPatchSuperlattice(
            n_qd=n_qd,
            n_modes=m,
            onsite_blocks=onsite,
            edge_src=edge_src,
            edge_dst=edge_dst,
            coupling_blocks=couplings,
            grid_shape=shape,
            velocity_onsite=v_ons,
            velocity_couplings=v_cpl,
            velocity_edge_axes=edge_axes if (want_vel and axis_specialized) else None,
        )
        H_csr = sl.to_csr()
        V_csr = sl.velocity_csr() if want_vel else None
        t_end = time.perf_counter()

        tot_core_q = n_cache_hits + n_cache_misses
        hit_rate = float(n_cache_hits) / float(tot_core_q) if tot_core_q > 0 else 0.0
        stats = MoERoutingStats(
            n_dots=n_qd,
            n_edges=n_edges,
            n_core_cache_hits=n_cache_hits,
            n_core_cache_misses=n_cache_misses,
            n_core_exact_routed=int(anom_core_idx.size),
            n_edge_lora_routed=n_edge_lora,
            n_edge_exact_routed=n_edge_exact,
            cache_hit_rate=hit_rate,
            bank_size=self.core_bank.bank_size,
        )

        return SuperlatticeAssemblyResult(
            H_csr=H_csr,
            velocity_csr=V_csr,
            assembly_time_s=t_end - t_start,
            lora_inference_time_s=t_inf1 - t_inf0,
            bsr_to_csr_time_s=t_end - t_inf1,
            routing_stats=stats,
            grid_shape=shape,
            n_qd=n_qd,
            n_modes=m,
            n_edges=n_edges,
            superlattice=sl,
        )


# ---------------------------------------------------------------------------
# Physical Atom-Equivalent Accounting Helper
# ---------------------------------------------------------------------------

def estimate_atoms_per_dot(
    dot_radius_nm: float,
    *,
    a0_A: float = 6.4615,
    atoms_per_cell: int = 8,
) -> int:
    """Compute true active crystal atom count inside a spherical QD of radius ``dot_radius_nm``.

    Uses the exact crystal density ``atoms_per_cell / a0_A^3`` (8 atoms per
    conventional zincblende or rocksalt cubic cell):

        ``N_atoms_per_dot = round((4/3) * pi * (10 * R_nm)^3 * atoms_per_cell / a0_A^3)``.

    For HgTe (``a0_A = 6.4615`` Å) at ``dot_radius_nm = 3.0`` nm (6.0 nm diameter),
    this yields ``3,354`` active atoms/dot rather than an inflated hardcoded ``10,000``.
    """
    r_nm = float(dot_radius_nm)
    a0 = float(a0_A)
    n_cell = int(atoms_per_cell)
    if not math.isfinite(r_nm) or r_nm <= 0.0:
        raise ValueError(f"dot_radius_nm must be positive finite, got {dot_radius_nm}.")
    if not math.isfinite(a0) or a0 <= 0.0:
        raise ValueError(f"a0_A must be positive finite, got {a0_A}.")
    if n_cell <= 0:
        raise ValueError(f"atoms_per_cell must be positive, got {atoms_per_cell}.")
    r_A = 10.0 * r_nm
    vol_A3 = (4.0 / 3.0) * math.pi * (r_A ** 3)
    return int(round(vol_A3 * float(n_cell) / (a0 ** 3)))


def compute_supercrystal_atom_equivalent(
    n_dots: int,
    dot_radius_nm: float,
    *,
    a0_A: float = 6.4615,
    atoms_per_cell: int = 8,
    spacing_nm: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute rigorous active-dot and (optional) box-equivalent atom accounting for a CQD array."""
    nd = int(n_dots)
    if nd <= 0:
        raise ValueError(f"n_dots must be positive, got {n_dots}.")
    per_dot = estimate_atoms_per_dot(dot_radius_nm, a0_A=a0_A, atoms_per_cell=atoms_per_cell)
    active_total = nd * per_dot

    box_per_dot: Optional[int] = None
    box_total: Optional[int] = None
    packing: Optional[float] = None
    if spacing_nm is not None:
        sp_nm = float(spacing_nm)
        if not math.isfinite(sp_nm) or sp_nm <= 0.0:
            raise ValueError(f"spacing_nm must be positive finite, got {spacing_nm}.")
        sp_A = 10.0 * sp_nm
        box_per_dot = int(round((sp_A ** 3) * float(atoms_per_cell) / (float(a0_A) ** 3)))
        box_total = nd * box_per_dot
        packing = float(((4.0 / 3.0) * math.pi * (float(dot_radius_nm) ** 3)) / (sp_nm ** 3))

    return {
        "n_dots": nd,
        "dot_radius_nm": float(dot_radius_nm),
        "a0_A": float(a0_A),
        "atoms_per_cell": int(atoms_per_cell),
        "atoms_per_dot": per_dot,
        "active_atom_equivalent": active_total,
        "box_atoms_per_dot": box_per_dot,
        "box_atom_equivalent": box_total,
        "packing_fraction": packing,
    }


# ---------------------------------------------------------------------------
# Real 3D Atomistic sp3s*+SOC Wannier-Patch Dimer Builder & Live MoE Evaluators
# ---------------------------------------------------------------------------

def _latin_hypercube(
    n_samples: int,
    lows: Sequence[float],
    highs: Sequence[float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Stratified Latin Hypercube sample of shape ``(n_samples, d)`` on ``[lows, highs]``."""
    lo = np.asarray(lows, dtype=np.float64)
    hi = np.asarray(highs, dtype=np.float64)
    d = int(lo.size)
    u = np.empty((n_samples, d), dtype=np.float64)
    for j in range(d):
        perm = rng.permutation(n_samples)
        u[:, j] = (perm + rng.uniform(0.0, 1.0, size=n_samples)) / float(n_samples)
    return lo[None, :] + u * (hi - lo)[None, :]


def _fetch_balanced_gap_states(
    H: sp.csr_matrix,
    E0_mid: float,
    e_vbm: float,
    e_cbm: float,
    n_modes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fetch balanced ``n_modes`` valence + ``n_modes`` conduction Kramers states around ``E0_mid``."""
    D = int(H.shape[0])
    sig_v = float(e_vbm) - 0.04 * (float(n_modes) / 4.0)
    k_v = min(D - 2, max(16, 2 * n_modes + 6))
    ev_v, vec_v = safe_eigsh_kramers(H, k=k_v, sigma=sig_v)
    for _ in range(6):
        if int(np.count_nonzero(ev_v < E0_mid)) >= n_modes:
            break
        sig_v -= 0.18
        k_v = min(D - 2, k_v + n_modes)
        ev_v, vec_v = safe_eigsh_kramers(H, k=k_v, sigma=sig_v)
    v_idx = np.flatnonzero(ev_v < E0_mid)
    if v_idx.size < n_modes:
        raise RuntimeError(f"Could not find {n_modes} valence states below E0={E0_mid:.4f} eV.")
    v_sel = v_idx[-n_modes:]

    sig_c = float(e_cbm) + 0.08 * (float(n_modes) / 4.0)
    k_c = min(D - 2, max(16, 2 * n_modes + 6))
    ev_c, vec_c = safe_eigsh_kramers(H, k=k_c, sigma=sig_c)
    for _ in range(6):
        if int(np.count_nonzero(ev_c > E0_mid)) >= n_modes:
            break
        sig_c += 0.25
        k_c = min(D - 2, k_c + n_modes)
        ev_c, vec_c = safe_eigsh_kramers(H, k=k_c, sigma=sig_c)
    c_idx = np.flatnonzero(ev_c > E0_mid)
    if c_idx.size < n_modes:
        raise RuntimeError(f"Could not find {n_modes} conduction states above E0={E0_mid:.4f} eV.")
    c_sel = c_idx[:n_modes]

    Q, _ = np.linalg.qr(np.hstack([vec_v[:, v_sel], vec_c[:, c_sel]]), mode="reduced")
    H_sub = Q.conj().T @ (H @ Q)
    H_sub = 0.5 * (H_sub + H_sub.conj().T)
    ev, U = linalg.eigh(H_sub)
    order = np.argsort(ev)
    return ev[order], (Q @ U)[:, order]


class AtomisticWannierDimerContext:
    """Real 3D zincblende ``AtomisticSKModel`` (``sp3s*+SOC``) Wannier-patch dimer downfolder.

    Constructs genuine 3D atomistic HgTe/CdTe necked-dimer supercells via
    ``AtomisticSKModel`` (10 spin-orbitals/atom, exact atomic ``L·S`` SOC, exact
    Peierls velocity operators), verifies the Loop-2 cut-bond guard (disjoint
    core-only REJECTED; overlapping Wannier patches ``0.0%`` cut weight PASSED),
    extracts strictly Kramers-paired canonical Wannier-patch modes ``Phi_ref``
    via ``kramers_paired_svd``, and performs exact local Schur-complement
    downfolding (``schur_downfold_cluster``) for arbitrary continuous dot-size,
    electrostatic, dipole, neck-diameter/spacing, alloy, and 3D ``SU(2)`` spinor
    tilt perturbations.
    """

    def __init__(
        self,
        *,
        n_modes: int = 4,
        n_x_per_dot: int = 4,
        n_xy: int = 2,
        dot_radius_frac: float = 0.34,
        neck_radius_frac: float = 0.16,
        patch_half_width_dots: float = 0.68,
        interface_width_frac: float = 0.07,
        core_alloy_cd_frac: float = 0.0,
        include_velocity: bool = True,
        params: ZincblendeSKParams = HALASZ_BALENTS_2012_SP3S_STAR,
        use_multi_pivot_schur: bool = False,
    ) -> None:
        m = int(n_modes)
        if m <= 0 or (m % 2) != 0:
            raise ValueError(f"n_modes must be positive even, got {n_modes}.")
        if not (0.0 <= float(core_alloy_cd_frac) < 0.85):
            raise ValueError(f"core_alloy_cd_frac must lie in [0.0, 0.85), got {core_alloy_cd_frac}.")

        self.n_modes = m
        self.n_x_per_dot = int(n_x_per_dot)
        self.n_xy = int(n_xy)
        self.dot_radius_frac = float(dot_radius_frac)
        self.neck_radius_frac = float(neck_radius_frac)
        self.patch_half_width_dots = float(patch_half_width_dots)
        self.interface_width_frac = float(interface_width_frac)
        self.core_alloy_cd_frac = float(core_alloy_cd_frac)
        self.include_velocity = bool(include_velocity)
        self.params = params
        self.use_multi_pivot_schur = bool(use_multi_pivot_schur)
        self.material_card_id: str = str(getattr(params, "name", "custom"))
        if abs(self.core_alloy_cd_frac) <= 1e-15:
            self.card_sha256: str = compute_material_card_sha256(params)
        else:
            p_dict = dict(params.to_dict()) if hasattr(params, "to_dict") else {"name": self.material_card_id}
            p_dict["core_alloy_cd_frac"] = round(self.core_alloy_cd_frac, 12)
            self.card_sha256 = compute_material_card_sha256(p_dict)

        nx_tot = 2 * self.n_x_per_dot
        core_cat = params.cations[0]
        barrier_cat = params.cations[1] if len(params.cations) > 1 else params.cations[0]

        # Build exact pure-core (HgTe) and pure-barrier (CdTe) 3D AtomisticSKModels
        geom_core = build_zincblende_supercell(
            morphology="bulk",
            n=(nx_tot, self.n_xy, self.n_xy),
            bulk_cation=core_cat,
        )
        geom_bar = build_zincblende_supercell(
            morphology="bulk",
            n=(nx_tot, self.n_xy, self.n_xy),
            bulk_cation=barrier_cat,
        )
        self.geometry = geom_core
        self.model_core = AtomisticSKModel(
            geom_core, params, spin=True, atomic_soc=True, periodic=(True, True, True)
        )
        self.model_barrier = AtomisticSKModel(
            geom_bar, params, spin=True, atomic_soc=True, periodic=(True, True, True)
        )
        self.local_dim = int(self.model_core.local_dim)
        self.dimension = int(self.model_core.dimension)
        self.n_atoms = int(geom_core.n_atoms)

        H_core = self.model_core.hamiltonian((0.0, 0.0, 0.0), sparse=True).tocsr()
        H_bar = self.model_barrier.hamiltonian((0.0, 0.0, 0.0), sparse=True).tocsr()
        self._H_bar = H_bar

        is_cation = ~(geom_core.basis_index < 4)
        self._is_cation = is_cation
        ldim = self.local_dim

        # Exact cation-owner decomposition: H(c_cat) = H_bar + sum_e c_cat[cat(e)] * (H_core - H_bar)_e
        # Matches discrete AtomisticSKModel to <1e-16 eV when c_cat in {0, 1}!
        dH_coo = (H_core - H_bar).tocoo()
        row_a = dH_coo.row // ldim
        col_a = dH_coo.col // ldim
        cat_owner_H = np.where(is_cation[row_a], row_a, col_a)
        if not np.all(is_cation[cat_owner_H]):
            raise ValueError(
                "AtomisticWannierDimerContext requires cation-owned Hg/Cd SK differences "
                "(anion onsite independent of cation species, as in Halasz-Balents 2012)."
            )
        self._dH_row = dH_coo.row.astype(np.int32, copy=False)
        self._dH_col = dH_coo.col.astype(np.int32, copy=False)
        self._dH_data = dH_coo.data.astype(np.complex128, copy=False)
        self._cat_owner_H = cat_owner_H.astype(np.int64, copy=False)

        self._V_bar: Optional[Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]] = None
        self._dV_rows: List[np.ndarray] = []
        self._dV_cols: List[np.ndarray] = []
        self._dV_datas: List[np.ndarray] = []
        self._cat_owner_V: List[np.ndarray] = []
        if self.include_velocity:
            V_core = build_atomistic_velocity_operators(self.model_core, (0.0, 0.0, 0.0))
            V_bar = build_atomistic_velocity_operators(self.model_barrier, (0.0, 0.0, 0.0))
            self._V_bar = V_bar
            for ax in range(3):
                dV_coo = (V_core[ax] - V_bar[ax]).tocoo()
                ra = dV_coo.row // ldim
                ca = dV_coo.col // ldim
                self._dV_rows.append(dV_coo.row.astype(np.int32, copy=False))
                self._dV_cols.append(dV_coo.col.astype(np.int32, copy=False))
                self._dV_datas.append(dV_coo.data.astype(np.complex128, copy=False))
                self._cat_owner_V.append(np.where(is_cation[ra], ra, ca).astype(np.int64, copy=False))

        # Geometric coordinates and exact +0.5 Lx zincblende lattice translation bijection
        Lx, Ly, Lz = (float(v) for v in np.diag(geom_core.vectors_A))
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        self.L_dot = 0.5 * Lx
        self.xp = 0.25 * Lx
        self.xq = 0.75 * Lx
        coords = geom_core.frac @ geom_core.vectors_A
        self._x = coords[:, 0]
        self._fx = geom_core.frac[:, 0]
        dy = coords[:, 1] - 0.5 * Ly
        dy -= np.round(dy / Ly) * Ly
        dz = coords[:, 2] - 0.5 * Lz
        dz -= np.round(dz / Lz) * Lz
        self._r_yz = np.sqrt(dy * dy + dz * dz)

        dx_p = self._x - self.xp
        dx_p -= np.round(dx_p / Lx) * Lx
        dx_q = self._x - self.xq
        dx_q -= np.round(dx_q / Lx) * Lx
        self._dx_p = dx_p
        self._dx_q = dx_q
        self._rp_per = np.sqrt(dx_p * dx_p + dy * dy + dz * dz)
        self._rq_per = np.sqrt(dx_q * dx_q + dy * dy + dz * dz)

        self._s_p = 0.5 * (1.0 + np.cos(2.0 * math.pi * (self._x - self.xp) / Lx))
        self._s_q = 1.0 - self._s_p
        self._r_dot0 = self.dot_radius_frac * self.L_dot
        self._r_neck0 = self.neck_radius_frac * Ly
        self._w_shell = self.interface_width_frac * self.L_dot

        key_map: Dict[Tuple[int, int, int], int] = {}
        for a in range(self.n_atoms):
            key = (
                int(np.rint(geom_core.frac[a, 0] * 4 * nx_tot)) % (4 * nx_tot),
                int(np.rint(geom_core.frac[a, 1] * 4 * self.n_xy)) % (4 * self.n_xy),
                int(np.rint(geom_core.frac[a, 2] * 4 * self.n_xy)) % (4 * self.n_xy),
            )
            key_map[key] = a
        self._shift_atom = np.array(
            [
                key_map[
                    (
                        (int(np.rint(geom_core.frac[a, 0] * 4 * nx_tot)) + 2 * nx_tot) % (4 * nx_tot),
                        int(np.rint(geom_core.frac[a, 1] * 4 * self.n_xy)) % (4 * self.n_xy),
                        int(np.rint(geom_core.frac[a, 2] * 4 * self.n_xy)) % (4 * self.n_xy),
                    )
                ]
                for a in range(self.n_atoms)
            ],
            dtype=np.int64,
        )

        # Precompute interior midplane crossing atom pairs (x < 0.5 Lx <-> x >= 0.5 Lx, interior neck)
        H_core_coo = H_core.tocoo()
        ai_all = H_core_coo.row // ldim
        aj_all = H_core_coo.col // ldim
        cross_lr = (self._fx[ai_all] < 0.5) & (self._fx[aj_all] >= 0.5) & (np.abs(self._fx[aj_all] - self._fx[ai_all]) < 0.25)
        self._lr_pairs: List[Tuple[int, int]] = sorted(set(zip(ai_all[cross_lr].tolist(), aj_all[cross_lr].tolist())))

        # Build canonical periodic 2-dot reference chain & extract exact Kramers-paired Phi_ref
        c_per_ref = self._periodic_chain_c_cat()
        H_per_ref, _ = self._build_H_and_V(c_per_ref, need_velocity=False)

        # Locate exact VBM-CBM semiconductor confinement gap
        ev_probe, _ = safe_eigsh_kramers(H_per_ref, k=20, sigma=-0.10)
        pair_e = 0.5 * (ev_probe[0::2] + ev_probe[1::2])
        pair_gaps = np.diff(pair_e)
        cand = [i for i in range(len(pair_gaps)) if -0.55 <= 0.5 * (pair_e[i] + pair_e[i + 1]) <= 0.50]
        if not cand:
            cand = list(range(len(pair_gaps)))
        i_vbm = max(cand, key=lambda i: float(pair_gaps[i]))
        self.e_vbm_eV = float(pair_e[i_vbm])
        self.e_cbm_eV = float(pair_e[i_vbm + 1])
        self.gap_eV = float(self.e_cbm_eV - self.e_vbm_eV)
        self.E0_mid_eV = 0.5 * (self.e_vbm_eV + self.e_cbm_eV)

        ev_per_act, psi_per_ref = _fetch_balanced_gap_states(
            H_per_ref, self.E0_mid_eV, self.e_vbm_eV, self.e_cbm_eV, self.n_modes
        )

        # Overlapping Wannier patches covering 100% of bonds (0.0% cut weight) vs disjoint core-only
        hw_ov = 0.5 * self.patch_half_width_dots
        hw_core = 0.5 * self.dot_radius_frac
        dx0 = np.abs(self._fx - 0.25)
        dx0 = np.minimum(dx0, 1.0 - dx0)
        self._ov_atoms_0 = np.flatnonzero(dx0 <= hw_ov)
        self._ov_atoms_1 = self._shift_atom[self._ov_atoms_0]
        core_atoms_0 = np.flatnonzero(dx0 <= hw_core)
        core_atoms_1 = self._shift_atom[core_atoms_0]

        self._ov_dofs_0 = np.concatenate(
            [np.arange(ldim * a, ldim * a + ldim, dtype=np.int64) for a in self._ov_atoms_0]
        )
        self._ov_dofs_1 = np.concatenate(
            [np.arange(ldim * a, ldim * a + ldim, dtype=np.int64) for a in self._ov_atoms_1]
        )
        core_dofs_0 = np.concatenate(
            [np.arange(ldim * a, ldim * a + ldim, dtype=np.int64) for a in core_atoms_0]
        )
        core_dofs_1 = np.concatenate(
            [np.arange(ldim * a, ldim * a + ldim, dtype=np.int64) for a in core_atoms_1]
        )

        disj_chk = check_cut_bond_boundary_weight(
            H_per_ref, psi_per_ref, [core_dofs_0, core_dofs_1], threshold=0.05, raise_on_reject=False
        )
        ov_chk = check_cut_bond_boundary_weight(
            H_per_ref, psi_per_ref, [self._ov_dofs_0, self._ov_dofs_1], threshold=0.05, raise_on_reject=True
        )

        # Extract strictly Kramers-paired canonical Wannier-patch modes Phi_ref
        self.Phi_ref, svd_diag = kramers_paired_svd(
            psi_per_ref, self._ov_dofs_0, n_modes=self.n_modes, return_diagnostics=True
        )
        self._P_mono = np.zeros((self.dimension, self.n_modes), dtype=np.complex128)
        self._P_mono[self._ov_dofs_0, :] = self.Phi_ref
        self._P_dimer_untwisted, ov_diag = orthonormalize_overlapping_patches(
            [self.Phi_ref, self.Phi_ref.copy()],
            [self._ov_dofs_0, self._ov_dofs_1],
            self.dimension,
            return_diagnostics=True,
        )

        # Precompute tail indices in ov_atoms_0 / ov_atoms_1 that cross the interior midplane x = 0.5 Lx
        self._tail0_k = [k_a for k_a, a in enumerate(self._ov_atoms_0.tolist()) if 0.5 <= self._fx[a] < 0.75]
        self._tail1_k = [k_a for k_a, a in enumerate(self._ov_atoms_1.tolist()) if 0.25 < self._fx[a] < 0.5]

        # Project exact atomic total angular momentum J = L kron I_2 + I_orb kron S onto Phi_ref.
        # Note: on truncated m=4-mode subspaces (e.g. one s_{1/2} conduction pair + one |m_j|=3/2
        # heavy-hole pair without |m_j|=1/2 light-hole partners), full 3D (Jx, Jy, Jz) does NOT
        # close under su(2)/so(3) ([Jy, Jz] != i Jx), whereas the axial generator J_x along the
        # dimer bond axis (1, 0, 0) forms an exact closed cylindrical SO(2) representation.
        Jx_at, Jy_at, Jz_at = build_spin_orbital_angular_momentum(self.params.orbitals)
        n_ov_at = int(self._ov_atoms_0.size)
        phi_3d = self.Phi_ref.reshape(n_ov_at, self.local_dim, self.n_modes)
        j_patch_list: List[np.ndarray] = []
        for J_ax in (Jx_at, Jy_at, Jz_at):
            # Sum_k Phi_k^H J_ax Phi_k
            j_raw = np.einsum("kam,ab,kbn->mn", phi_3d.conj(), J_ax, phi_3d)
            j_sym = project_quaternion_trs_odd(0.5 * (j_raw + j_raw.conj().T))
            j_patch_list.append(j_sym)
        self.raw_patch_j_generators: np.ndarray = np.stack(j_patch_list, axis=0)
        is_so3_closed, raw_so3_defect, axial_so2_gens = check_patch_j_representation_closure(
            self.raw_patch_j_generators,
            bond_direction=(1.0, 0.0, 0.0),
            so3_tol=1e-6,
        )
        self.patch_j_so3_closed: bool = bool(is_so3_closed)
        self.patch_j_raw_so3_closure_defect: float = float(raw_so3_defect)
        self.patch_j_generators: np.ndarray = (
            self.raw_patch_j_generators.copy() if is_so3_closed else axial_so2_gens
        )
        self.patch_j_enforced_spin2_4pi_defect: float = float(
            np.max(
                np.abs(
                    linalg.expm(-1j * 4.0 * np.pi * self.patch_j_generators[0])
                    - np.eye(self.n_modes, dtype=np.complex128)
                )
            )
        )

        # Validate reference periodic downfolding accuracy
        ref_res = schur_downfold_cluster(H_per_ref, self._P_dimer_untwisted, self.E0_mid_eV, trs_tol=1e-11)
        ev_eff_ref = linalg.eigvalsh(ref_res.H_eff)
        be_slice = slice(self.n_modes - 2, self.n_modes + 2)
        self.diagnostics: Dict[str, Any] = {
            "training_source": "atomistic_3d_sp3s_star_soc_wannier_patch",
            "material_card_id": self.material_card_id,
            "card_sha256": self.card_sha256,
            "use_multi_pivot_schur": self.use_multi_pivot_schur,
            "basis": f"{params.basis}+SOC",
            "parameter_card_doi": getattr(params, "doi", ""),
            "grid_cells": [nx_tot, self.n_xy, self.n_xy],
            "n_atoms": self.n_atoms,
            "local_dim": self.local_dim,
            "dimension": self.dimension,
            "n_modes": self.n_modes,
            "core_alloy_cd_frac": self.core_alloy_cd_frac,
            "e_vbm_eV": self.e_vbm_eV,
            "e_cbm_eV": self.e_cbm_eV,
            "gap_eV": self.gap_eV,
            "E0_mid_eV": self.E0_mid_eV,
            "disjoint_cut_bond_weight": float(disj_chk.cut_bond_weight),
            "disjoint_rejected": bool(disj_chk.rejected),
            "overlap_cut_bond_weight": float(ov_chk.cut_bond_weight),
            "overlap_n_cut_bonds": int(ov_chk.n_cut_bonds),
            "svd_orthonormality_err": float(svd_diag["orthonormality_err"]),
            "svd_trs_pairing_err": float(svd_diag["trs_pairing_err"]),
            "overlap_condition_number": float(ov_diag["condition_number"]),
            "ref_schur_mae_meV": float(np.mean(np.abs(ev_eff_ref - ev_per_act)) * 1e3),
            "ref_band_edge_mae_meV": float(np.mean(np.abs(ev_eff_ref[be_slice] - ev_per_act[be_slice])) * 1e3),
            "ref_kramers_eV": float(kramers_splitting(ev_eff_ref)),
            "patch_j_symmetry_group": "SO(3)_full" if self.patch_j_so3_closed else "SO(2)_cylindrical",
            "patch_j_raw_so3_closure_defect": self.patch_j_raw_so3_closure_defect,
            "patch_j_enforced_closure_defect": (
                self.patch_j_raw_so3_closure_defect if self.patch_j_so3_closed else 0.0
            ),
        }

    @staticmethod
    def _sigmoid(val: np.ndarray) -> np.ndarray:
        return 0.5 * (1.0 - np.tanh(np.clip(val, -20.0, 20.0)))

    def _periodic_chain_c_cat(self) -> np.ndarray:
        hg_scale = 1.0 - self.core_alloy_cd_frac
        c_p = self._sigmoid((self._rp_per - self._r_dot0) / self._w_shell)
        c_q = self._sigmoid((self._rq_per - self._r_dot0) / self._w_shell)
        c_n = self._sigmoid((self._r_yz - self._r_neck0) / (0.08 * self.Ly))
        return hg_scale * (1.0 - (1.0 - c_p) * (1.0 - c_q) * (1.0 - c_n))

    def _mono_c_cat(self, dR: float) -> np.ndarray:
        hg_scale = 1.0 - self.core_alloy_cd_frac
        r_p = self._r_dot0 * math.exp(float(np.clip(dR, -0.60, 0.60)))
        return hg_scale * self._sigmoid((self._rp_per - r_p) / self._w_shell)

    def _dimer_c_cat(self, dR_p: float, dR_q: float, w_neck: float) -> np.ndarray:
        hg_scale = 1.0 - self.core_alloy_cd_frac
        r_p = self._r_dot0 * math.exp(float(np.clip(dR_p, -0.60, 0.60)))
        r_q = self._r_dot0 * math.exp(float(np.clip(dR_q, -0.60, 0.60)))
        r_n = self._r_neck0 * math.exp(0.55 * float(np.clip(w_neck, -2.5, 2.5)))
        c_p = self._sigmoid((self._rp_per - r_p) / self._w_shell)
        c_q = self._sigmoid((self._rq_per - r_q) / self._w_shell)
        neck_x = self._sigmoid((self.xp - self._x) / (0.08 * self.L_dot)) * self._sigmoid(
            (self._x - self.xq) / (0.08 * self.L_dot)
        )
        c_n = neck_x * self._sigmoid((self._r_yz - r_n) / (0.08 * self.Ly))
        return hg_scale * (1.0 - (1.0 - c_p) * (1.0 - c_q) * (1.0 - c_n))

    def _apply_midplane_transform(
        self,
        M_csr: sp.csr_matrix,
        theta_vec: Optional[np.ndarray],
        neck_scale: float,
    ) -> sp.csr_matrix:
        has_rot = theta_vec is not None and float(np.linalg.norm(theta_vec)) > 1e-14
        has_scale = abs(float(neck_scale) - 1.0) > 1e-14
        if not has_rot and not has_scale:
            return M_csr
        ldim = self.local_dim
        if has_rot:
            assert theta_vec is not None
            U_rot_atom = wigner_d_spin_orbital(theta_vec, self.params.orbitals)
        else:
            U_rot_atom = np.eye(ldim, dtype=np.complex128)
        U_loc = U_rot_atom * float(neck_scale)
        M_lil = M_csr.tolil()
        for pi, pj in self._lr_pairs:
            blk = M_csr[ldim * pi : ldim * (pi + 1), ldim * pj : ldim * (pj + 1)].toarray()
            blk_rot = blk @ U_loc
            M_lil[ldim * pi : ldim * (pi + 1), ldim * pj : ldim * (pj + 1)] = blk_rot
            M_lil[ldim * pj : ldim * (pj + 1), ldim * pi : ldim * (pi + 1)] = blk_rot.conj().T
        return M_lil.tocsr()

    def _build_H_and_V(
        self,
        c_cat: np.ndarray,
        *,
        v_atom: Optional[np.ndarray] = None,
        theta_vec: Optional[np.ndarray] = None,
        neck_scale: float = 1.0,
        need_velocity: bool = False,
    ) -> Tuple[sp.csr_matrix, Optional[Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]]]:
        D = self.dimension
        H = (
            self._H_bar
            + sp.coo_matrix(
                (self._dH_data * c_cat[self._cat_owner_H], (self._dH_row, self._dH_col)),
                shape=(D, D),
            )
        ).tocsr()
        if v_atom is not None:
            H = (H + sp.diags(np.repeat(v_atom, self.local_dim).astype(np.complex128), format="csr")).tocsr()
        H = self._apply_midplane_transform(H, theta_vec, neck_scale)

        if not need_velocity:
            return H, None
        if self._V_bar is None:
            raise ValueError("AtomisticWannierDimerContext was initialized with include_velocity=False.")
        Vs: List[sp.csr_matrix] = []
        for ax in range(3):
            Vax = (
                self._V_bar[ax]
                + sp.coo_matrix(
                    (self._dV_datas[ax] * c_cat[self._cat_owner_V[ax]], (self._dV_rows[ax], self._dV_cols[ax])),
                    shape=(D, D),
                )
            ).tocsr()
            Vax = self._apply_midplane_transform(Vax, theta_vec, neck_scale)
            Vs.append(Vax)
        return H, (Vs[0], Vs[1], Vs[2])

    def _make_dimer_projector(self, theta_vec: np.ndarray) -> np.ndarray:
        if float(np.linalg.norm(theta_vec)) <= 1e-14:
            return self._P_dimer_untwisted
        U_loc = wigner_d_spin_orbital(theta_vec, self.params.orbitals)
        U_loc_dag = U_loc.conj().T
        ldim = self.local_dim
        p0 = self.Phi_ref.copy()
        p1 = self.Phi_ref.copy()
        for k_a in self._tail0_k:
            p0[ldim * k_a : ldim * (k_a + 1), :] = U_loc_dag @ p0[ldim * k_a : ldim * (k_a + 1), :]
        for k_a in self._tail1_k:
            p1[ldim * k_a : ldim * (k_a + 1), :] = U_loc @ p1[ldim * k_a : ldim * (k_a + 1), :]
        return orthonormalize_overlapping_patches(
            [p0, p1], [self._ov_dofs_0, self._ov_dofs_1], self.dimension
        )

    @staticmethod
    def _multipivot_to_schur_result(
        mp: MultiPivotBorderedSchurResult,
        *,
        residual_tol_eV: float = 1e-8,
    ) -> SchurDownfoldResult:
        res_val = float(mp.max_full_residual_eV)
        herm_val = float(mp.final_hermiticity_err)
        trs_val = float(mp.final_trs_err)
        if (
            mp.remainder_diagnostic.pole_intrusion_detected
            or not math.isfinite(mp.remainder_diagnostic.remainder_bound_eV)
            or not math.isfinite(res_val)
            or res_val > float(residual_tol_eV)
            or not math.isfinite(herm_val)
            or herm_val > 1e-13
            or not math.isfinite(trs_val)
            or trs_val > 1e-12
        ):
            raise RuntimeError(
                "Multi-pivot bordered Schur failed certification: "
                f"pole_intrusion={mp.remainder_diagnostic.pole_intrusion_detected}, "
                f"remainder_bound_eV={mp.remainder_diagnostic.remainder_bound_eV}, "
                f"max_full_residual_eV={res_val:.3e} (tol={residual_tol_eV:.3e}), "
                f"hermiticity_err={herm_val:.3e}, trs_err={trs_val:.3e}."
            )
        m_loc = mp.H_eff.shape[0]
        eye_m = np.eye(m_loc, dtype=np.complex128)
        return SchurDownfoldResult(
            H_eff=mp.H_eff,
            H_PP=mp.H_PP,
            Sigma=mp.H_eff - mp.H_PP,
            Z=eye_m,
            Z_sqrt=eye_m,
            V_eff=mp.V_eff,
            E0=float(np.mean(mp.pivots_eV)),
            raw_hermiticity_err=mp.raw_hermiticity_err,
            raw_trs_err=mp.raw_trs_err,
            final_hermiticity_err=mp.final_hermiticity_err,
            final_trs_err=mp.final_trs_err,
            min_Z_eig=1.0,
            max_Z_eig=1.0,
            solver_path=mp.solver_path,
        )

    def downfold_monomer(
        self,
        dot_feat: Sequence[float] | np.ndarray,
        *,
        include_velocity: Optional[bool] = None,
        multi_pivot: Optional[bool] = None,
    ) -> SchurDownfoldResult:
        """Exact 3D atomistic ``sp3s*+SOC`` monomer Schur downfolding for ``[delta_R, eps, delta_dip]``."""
        dp = np.asarray(dot_feat, dtype=np.float64).ravel()
        if dp.size != 3:
            raise ValueError(f"dot_feat must have length 3, got shape {dp.shape}.")
        want_vel = self.include_velocity if include_velocity is None else bool(include_velocity)
        use_mp = self.use_multi_pivot_schur if multi_pivot is None else bool(multi_pivot)
        dR, eps, dip = float(dp[0]), float(dp[1]), float(dp[2])

        # Exact energy-origin gauge invariance: solve dipole-perturbed monomer at E0_mid,
        # then add exact uniform electrostatic potential shift +eps * I_m.
        v_dip = dip * (self._dx_p / (0.5 * self.L_dot)) * self._s_p
        H_m, V_m = self._build_H_and_V(self._mono_c_cat(dR), v_atom=v_dip, need_velocity=want_vel)
        if use_mp:
            gap_pivots_m = (
                0.5 * (self.e_vbm_eV + self.E0_mid_eV),
                0.5 * (self.E0_mid_eV + self.e_cbm_eV),
            )
            mp = multi_pivot_bordered_schur(
                H_m,
                self._P_mono,
                pivots_eV=gap_pivots_m,
                max_krylov_order=12,
                target_residual_eV=1e-8,
                velocity_ops=V_m,
                trs_tol=1e-11,
            )
            res = self._multipivot_to_schur_result(mp)
        else:
            res = schur_downfold_cluster(H_m, self._P_mono, self.E0_mid_eV, velocity_ops=V_m, trs_tol=1e-11)
        if eps != 0.0:
            shift_eye = eps * np.eye(self.n_modes, dtype=np.complex128)
            res = SchurDownfoldResult(
                H_eff=project_quaternion_hermitian(res.H_eff + shift_eye),
                H_PP=res.H_PP + shift_eye,
                Sigma=res.Sigma,
                Z=res.Z,
                Z_sqrt=res.Z_sqrt,
                V_eff=res.V_eff,
                E0=res.E0 + eps,
                raw_hermiticity_err=res.raw_hermiticity_err,
                raw_trs_err=res.raw_trs_err,
                final_hermiticity_err=hermiticity_error(res.H_eff + shift_eye, metric="max"),
                final_trs_err=trs_error(res.H_eff + shift_eye, parity=1, metric="max"),
                min_Z_eig=res.min_Z_eig,
                max_Z_eig=res.max_Z_eig,
                solver_path=res.solver_path,
            )
        return res

    def downfold_dimer(
        self,
        dot_p_feat: Sequence[float] | np.ndarray,
        dot_q_feat: Sequence[float] | np.ndarray,
        neck_feat: Sequence[float] | np.ndarray,
        *,
        include_velocity: Optional[bool] = None,
        multi_pivot: Optional[bool] = None,
    ) -> SchurDownfoldResult:
        """Exact 3D atomistic ``sp3s*+SOC`` 2-dot necked-dimer Schur downfolding."""
        dp = np.asarray(dot_p_feat, dtype=np.float64).ravel()
        dq = np.asarray(dot_q_feat, dtype=np.float64).ravel()
        nk = _normalize_neck_feat_array(np.asarray(neck_feat, dtype=np.float64))[0]
        if dp.size != 3 or dq.size != 3:
            raise ValueError(f"dot features must have length 3, got {dp.shape}, {dq.shape}.")
        want_vel = self.include_velocity if include_velocity is None else bool(include_velocity)
        use_mp = self.use_multi_pivot_schur if multi_pivot is None else bool(multi_pivot)

        dR_p, eps_p, dip_p = float(dp[0]), float(dp[1]), float(dp[2])
        dR_q, eps_q, dip_q = float(dq[0]), float(dq[1]), float(dq[2])
        w_n = float(nk[0])
        theta = nk[1:4]

        # Shift out mean electrostatic potential eps_mean identically so E0_mid stays mid-gap
        eps_mean = 0.5 * (eps_p + eps_q)
        deps_p = eps_p - eps_mean
        deps_q = eps_q - eps_mean
        v_atom = (
            deps_p * self._s_p
            + deps_q * self._s_q
            + dip_p * (self._dx_p / (0.5 * self.L_dot)) * self._s_p
            + dip_q * (self._dx_q / (0.5 * self.L_dot)) * self._s_q
        )
        # Harrison spacing/width modulation on interior neck (no ad-hoc angular cosine factor;
        # bond-frame rotational covariance enters exclusively via Wigner-D^(l) kron D^(1/2)).
        neck_scale = math.exp(0.15 * float(np.clip(w_n, -2.0, 2.0)))
        H_d, V_d = self._build_H_and_V(
            self._dimer_c_cat(dR_p, dR_q, w_n),
            v_atom=v_atom,
            theta_vec=theta,
            neck_scale=neck_scale,
            need_velocity=want_vel,
        )
        P_d = self._make_dimer_projector(theta)
        if use_mp:
            gap_pivots_d = (
                0.5 * (self.e_vbm_eV + self.E0_mid_eV),
                0.5 * (self.E0_mid_eV + self.e_cbm_eV),
            )
            mp = multi_pivot_bordered_schur(
                H_d,
                P_d,
                pivots_eV=gap_pivots_d,
                max_krylov_order=12,
                target_residual_eV=1e-8,
                velocity_ops=V_d,
                trs_tol=1e-11,
            )
            res = self._multipivot_to_schur_result(mp)
        else:
            res = schur_downfold_cluster(H_d, P_d, self.E0_mid_eV, velocity_ops=V_d, trs_tol=1e-11)
        if eps_mean != 0.0:
            shift_eye = eps_mean * np.eye(2 * self.n_modes, dtype=np.complex128)
            res = SchurDownfoldResult(
                H_eff=project_quaternion_hermitian(res.H_eff + shift_eye),
                H_PP=res.H_PP + shift_eye,
                Sigma=res.Sigma,
                Z=res.Z,
                Z_sqrt=res.Z_sqrt,
                V_eff=res.V_eff,
                E0=res.E0 + eps_mean,
                raw_hermiticity_err=res.raw_hermiticity_err,
                raw_trs_err=res.raw_trs_err,
                final_hermiticity_err=hermiticity_error(res.H_eff + shift_eye, metric="max"),
                final_trs_err=trs_error(res.H_eff + shift_eye, parity=1, metric="max"),
                min_Z_eig=res.min_Z_eig,
                max_Z_eig=res.max_Z_eig,
                solver_path=res.solver_path,
            )
        return res


def build_atomistic_wannier_dimer_dataset(
    n_samples: int = 12,
    n_modes: int = 4,
    seed: int = 42,
    *,
    include_velocity: bool = True,
    n_x_per_dot: int = 4,
    n_xy: int = 2,
    dot_radius_frac: float = 0.34,
    neck_radius_frac: float = 0.16,
    patch_half_width_dots: float = 0.68,
    interface_width_frac: float = 0.07,
    core_alloy_cd_frac: float = 0.0,
    params: ZincblendeSKParams = HALASZ_BALENTS_2012_SP3S_STAR,
    context: Optional[AtomisticWannierDimerContext] = None,
    return_context: bool = False,
    feature_bounds: Optional[Dict[str, float]] = None,
) -> Union[List[DimerTrainingSample], Tuple[List[DimerTrainingSample], AtomisticWannierDimerContext]]:
    """Build a genuine 3D atomistic ``sp3s*+SOC`` HgTe/CdTe Wannier-patch dimer training dataset.

    Generates ``n_samples`` real 3D zincblende ``AtomisticSKModel`` necked dimers
    spanning dot size (``delta_R``), electrostatic potential (``eps``), intra-dot
    dipole (``delta_dip``), neck width / inter-dot spacing (``w_neck``), and 3D
    ``SU(2)`` spinor tilt (``theta_x, theta_y, theta_z``), downfolds each dimer
    and its monomers via overlapping Wannier patches (``0.0%`` cut weight) and
    exact Schur complement (``schur_downfold_cluster``), and returns
    ``List[DimerTrainingSample]`` ready for ``EquivariantLoRADimerSurrogate.fit(...)``.
    """
    n_samp = int(n_samples)
    if n_samp < 4:
        raise ValueError(f"n_samples must be >= 4 for LoRA fitting, got {n_samples}.")

    ctx = context
    if ctx is None:
        ctx = AtomisticWannierDimerContext(
            n_modes=n_modes,
            n_x_per_dot=n_x_per_dot,
            n_xy=n_xy,
            dot_radius_frac=dot_radius_frac,
            neck_radius_frac=neck_radius_frac,
            patch_half_width_dots=patch_half_width_dots,
            interface_width_frac=interface_width_frac,
            core_alloy_cd_frac=core_alloy_cd_frac,
            include_velocity=include_velocity,
            params=params,
        )
    elif ctx.n_modes != int(n_modes):
        raise ValueError(f"Provided context has n_modes={ctx.n_modes} != requested n_modes={n_modes}.")

    bounds = {
        "dR": 0.04,
        "eps": 0.02,
        "dip": 0.025,
        "w_neck": 0.20,
        "theta": 0.25,
    }
    if feature_bounds is not None:
        bounds.update({k: float(v) for k, v in feature_bounds.items()})

    rng = np.random.default_rng(int(seed))
    half_ranges = [
        bounds["dR"],
        bounds["eps"],
        bounds["dip"],
        bounds["dR"],
        bounds["eps"],
        bounds["dip"],
        bounds["w_neck"],
        bounds["theta"],
        bounds["theta"],
        bounds["theta"],
    ]
    design = _latin_hypercube(
        n_samp,
        [-h for h in half_ranges],
        [+h for h in half_ranges],
        rng,
    )

    want_vel = bool(include_velocity and ctx.include_velocity)
    samples: List[DimerTrainingSample] = []
    for i in range(n_samp):
        dp = design[i, 0:3].copy()
        dq = design[i, 3:6].copy()
        nk = design[i, 6:10].copy()

        res_mp = ctx.downfold_monomer(dp, include_velocity=want_vel)
        res_mq = ctx.downfold_monomer(dq, include_velocity=want_vel)
        res_d = ctx.downfold_dimer(dp, dq, nk, include_velocity=want_vel)

        samples.append(
            DimerTrainingSample(
                dot_p_feat=dp,
                dot_q_feat=dq,
                neck_feat=nk,
                H_dimer=res_d.H_eff,
                H_mono_p=res_mp.H_eff,
                H_mono_q=res_mq.H_eff,
                V_dimer=None if res_d.V_eff is None else np.stack(res_d.V_eff, axis=0),
                V_mono_p=None if res_mp.V_eff is None else np.stack(res_mp.V_eff, axis=0),
                V_mono_q=None if res_mq.V_eff is None else np.stack(res_mq.V_eff, axis=0),
                patch_j_generators=ctx.patch_j_generators.copy(),
                card_sha256=ctx.card_sha256,
            )
        )

    if return_context:
        return samples, ctx
    return samples


def make_atomistic_moe_evaluators(
    context: Optional[AtomisticWannierDimerContext] = None,
    *,
    n_modes: int = 4,
    include_velocity: bool = True,
    n_x_per_dot: int = 4,
    n_xy: int = 2,
    dot_radius_frac: float = 0.34,
    neck_radius_frac: float = 0.16,
    patch_half_width_dots: float = 0.68,
    interface_width_frac: float = 0.07,
    core_alloy_cd_frac: float = 0.0,
    params: ZincblendeSKParams = HALASZ_BALENTS_2012_SP3S_STAR,
    cache_monomers: bool = True,
) -> Tuple[
    Callable[[np.ndarray], Tuple[np.ndarray, Optional[np.ndarray]]],
    Callable[
        [np.ndarray, np.ndarray, np.ndarray],
        Tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            Optional[np.ndarray],
            Optional[np.ndarray],
            Optional[np.ndarray],
        ],
    ],
]:
    """Create live exact 3D atomistic Schur ``MoE`` fallback callbacks for ``assemble_superlattice_csr``.

    Returns ``(exact_core_evaluator, exact_dimer_evaluator)`` backed by a genuine
    3D ``AtomisticWannierDimerContext`` so anomalous strained/oversized dots and
    defective/pinched necks are solved on the fly via exact ``sp3s*+SOC``
    Schur-complement downfolding (strictly Hermitian & Kramers-symmetric).
    """
    ctx = context
    if ctx is None:
        ctx = AtomisticWannierDimerContext(
            n_modes=n_modes,
            n_x_per_dot=n_x_per_dot,
            n_xy=n_xy,
            dot_radius_frac=dot_radius_frac,
            neck_radius_frac=neck_radius_frac,
            patch_half_width_dots=patch_half_width_dots,
            interface_width_frac=interface_width_frac,
            core_alloy_cd_frac=core_alloy_cd_frac,
            include_velocity=include_velocity,
            params=params,
        )
    elif int(n_modes) != int(ctx.n_modes):
        raise ValueError(
            f"Requested n_modes={n_modes} does not match supplied context.n_modes={ctx.n_modes}."
        )

    want_vel = bool(include_velocity and ctx.include_velocity)
    m = ctx.n_modes
    mono_cache: Dict[Tuple[float, float, float], Tuple[np.ndarray, Optional[np.ndarray]]] = {}
    stats: Dict[str, int] = {
        "n_core_evals": 0,
        "n_core_unique_solves": 0,
        "n_dimer_evals": 0,
        "n_dimer_solves": 0,
    }

    def _eval_single_monomer(feat: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        key = (round(float(feat[0]), 12), round(float(feat[1]), 12), round(float(feat[2]), 12))
        if cache_monomers and key in mono_cache:
            return mono_cache[key]
        res = ctx.downfold_monomer(feat, include_velocity=want_vel)
        v_out = None if res.V_eff is None else np.stack(res.V_eff, axis=0)
        stats["n_core_unique_solves"] += 1
        pair = (res.H_eff, v_out)
        if cache_monomers:
            mono_cache[key] = pair
        return pair

    def exact_core_evaluator(core_features: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        cf = np.asarray(core_features, dtype=np.float64)
        if cf.ndim == 1:
            cf = cf[None, :]
        n_c = int(cf.shape[0])
        if n_c == 0:
            v_empty = np.empty((3, 0, m, m), dtype=np.complex128) if want_vel else None
            return np.empty((0, m, m), dtype=np.complex128), v_empty
        H_list: List[np.ndarray] = []
        V_list: List[np.ndarray] = []
        for i in range(n_c):
            stats["n_core_evals"] += 1
            h_i, v_i = _eval_single_monomer(cf[i])
            H_list.append(h_i)
            if want_vel and v_i is not None:
                V_list.append(v_i)
        H_out = np.stack(H_list, axis=0)
        V_out = np.stack(V_list, axis=1) if (want_vel and V_list) else None
        return H_out, V_out

    def exact_dimer_evaluator(
        dp_batch: np.ndarray,
        dq_batch: np.ndarray,
        nk_batch: np.ndarray,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]:
        dp = np.asarray(dp_batch, dtype=np.float64)
        dq = np.asarray(dq_batch, dtype=np.float64)
        nk = _normalize_neck_feat_array(nk_batch)
        n_e = int(dp.shape[0])
        if n_e == 0:
            z = np.empty((0, m, m), dtype=np.complex128)
            zv = np.empty((3, 0, m, m), dtype=np.complex128) if want_vel else None
            return z, z, z, zv, zv, zv

        dHl_l: List[np.ndarray] = []
        dHr_l: List[np.ndarray] = []
        Tpq_l: List[np.ndarray] = []
        dVl_l: List[np.ndarray] = []
        dVr_l: List[np.ndarray] = []
        Vpq_l: List[np.ndarray] = []

        for i in range(n_e):
            stats["n_dimer_evals"] += 1
            stats["n_dimer_solves"] += 1
            hp, vp = _eval_single_monomer(dp[i])
            hq, vq = _eval_single_monomer(dq[i])
            rd = ctx.downfold_dimer(dp[i], dq[i], nk[i], include_velocity=want_vel)
            dHl_l.append(rd.H_eff[:m, :m] - hp)
            dHr_l.append(rd.H_eff[m:, m:] - hq)
            Tpq_l.append(rd.H_eff[:m, m:])
            if want_vel and rd.V_eff is not None and vp is not None and vq is not None:
                v_dim = np.stack(rd.V_eff, axis=0)  # (3, 2m, 2m)
                dVl_l.append(v_dim[:, :m, :m] - vp)
                dVr_l.append(v_dim[:, m:, m:] - vq)
                Vpq_l.append(v_dim[:, :m, m:])

        dHl = np.stack(dHl_l, axis=0)
        dHr = np.stack(dHr_l, axis=0)
        Tpq = np.stack(Tpq_l, axis=0)
        if want_vel and Vpq_l:
            dVl = np.stack(dVl_l, axis=1)  # (3, E, m, m)
            dVr = np.stack(dVr_l, axis=1)
            Vpq = np.stack(Vpq_l, axis=1)
            return dHl, dHr, Tpq, dVl, dVr, Vpq
        return dHl, dHr, Tpq, None, None, None

    setattr(exact_core_evaluator, "context", ctx)
    setattr(exact_core_evaluator, "stats", stats)
    setattr(exact_dimer_evaluator, "context", ctx)
    setattr(exact_dimer_evaluator, "stats", stats)
    return exact_core_evaluator, exact_dimer_evaluator


def build_synthetic_quaternion_dimer_dataset(
    n_samples: int = 24,
    n_modes: int = 16,
    *,
    include_velocity: bool = True,
    seed: int = 0,
    card_sha256: Optional[str] = None,
) -> List[DimerTrainingSample]:
    """Generate a physically structured ``SU(2) x T`` quaternion dimer dataset at arbitrary ``m`` (e.g. ``m=16``).

    Useful for pretraining and benchmarking high-mode-count (``m=16``) 10,000-QD
    superlattice assembly while strictly preserving exact quaternion-Hermitian
    Hamiltonian structure and TRS-odd velocity structure.
    """
    rng = np.random.default_rng(int(seed))
    m = int(n_modes)
    r = m // 2

    def _rand_qh(scale: float) -> np.ndarray:
        raw = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
        return scale * project_quaternion_hermitian(raw)

    def _rand_qg(scale: float) -> np.ndarray:
        raw = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
        return scale * project_quaternion(raw)

    def _rand_vodd(scale: float) -> np.ndarray:
        raw = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
        return scale * project_quaternion_trs_odd(raw)

    # Smooth low-rank base operators (mimicking real Schur-downfolded m-mode CQD blocks)
    eigs_base = np.linspace(-0.25, 0.25, r)
    H_base = np.diag(np.repeat(eigs_base, 2)).astype(np.complex128)
    H_dR = _rand_qh(0.18)
    H_dip = _rand_qh(0.08)
    T_base = _rand_qg(0.045)
    T_w = _rand_qg(0.030)
    T_dR = _rand_qg(0.015)
    dH_w = _rand_qh(0.012)
    V_base = [_rand_vodd(0.10) for _ in range(3)]
    K_vel_base = [_rand_qg(0.08) for _ in range(3)]
    K_vel_w = [_rand_qg(0.04) for _ in range(3)]
    Im = np.eye(m, dtype=np.complex128)

    samples: List[DimerTrainingSample] = []
    for _ in range(int(n_samples)):
        dp = np.array([rng.uniform(-0.04, 0.04), rng.uniform(-0.02, 0.02), rng.uniform(-0.025, 0.025)])
        dq = np.array([rng.uniform(-0.04, 0.04), rng.uniform(-0.02, 0.02), rng.uniform(-0.025, 0.025)])
        nk = np.array([rng.uniform(-0.20, 0.20), *rng.uniform(-0.30, 0.30, size=3)])

        Hp_m = H_base + dp[0] * H_dR + dp[1] * Im + dp[2] * H_dip
        Hq_m = H_base + dq[0] * H_dR + dq[1] * Im + dq[2] * H_dip
        th = nk[1:4]
        u_rot = wigner_d_bond_frame_batched(th[None, :], n_modes=m)[0]

        T_can = T_base + nk[0] * T_w + 0.5 * (dp[0] + dq[0]) * T_dR
        T_pq = _apply_right_wigner_d_half_batched(T_can[None, :, :], u_rot[None, :, :])[0]
        ex_p = (1.0 + nk[0]) * dH_w
        ex_q = (1.0 + nk[0]) * dH_w

        H_dim = np.zeros((2 * m, 2 * m), dtype=np.complex128)
        H_dim[:m, :m] = Hp_m + ex_p
        H_dim[m:, m:] = Hq_m + ex_q
        H_dim[:m, m:] = T_pq
        H_dim[m:, :m] = T_pq.conj().T

        V_mp = V_mq = V_dim = None
        if include_velocity:
            V_mp = np.stack([V_base[ax] * (1.0 + dp[0]) for ax in range(3)], axis=0)
            V_mq = np.stack([V_base[ax] * (1.0 + dq[0]) for ax in range(3)], axis=0)
            V_dim = np.zeros((3, 2 * m, 2 * m), dtype=np.complex128)
            for ax in range(3):
                K_c = K_vel_base[ax] + nk[0] * K_vel_w[ax]
                V_pq = 1j * _apply_right_wigner_d_half_batched(K_c[None, :, :], u_rot[None, :, :])[0]
                V_dim[ax, :m, :m] = V_mp[ax]
                V_dim[ax, m:, m:] = V_mq[ax]
                V_dim[ax, :m, m:] = V_pq
                V_dim[ax, m:, :m] = V_pq.conj().T

        samples.append(
            DimerTrainingSample(
                dot_p_feat=dp,
                dot_q_feat=dq,
                neck_feat=nk,
                H_dimer=H_dim,
                H_mono_p=Hp_m,
                H_mono_q=Hq_m,
                V_dimer=V_dim,
                V_mono_p=V_mp,
                V_mono_q=V_mq,
                card_sha256=None if card_sha256 is None else str(card_sha256).lower(),
            )
        )
    return samples


# ---------------------------------------------------------------------------
# T0-G1 Conformal Speculative Operator Decoding & T0-G3 Verifiable-Oracle AL
# ---------------------------------------------------------------------------

LEARNED_STAGE_PRUNED: str = "PRUNED_FAILED_BREAKEVEN"
LEARNED_STAGE_ACTIVE: str = "ACTIVE_PASSED_BREAKEVEN"


@dataclass(frozen=True)
class ConformalSpeculativeGateConfig:
    """Configuration for T0-G1 Conformal Speculative Operator Decoding."""

    alpha: float = 0.05
    conformal_error_tol_eV: float = 1.2e-2
    z_score_cap: float = 3.5
    mahalanobis_cap: float = 7.0
    committee_disagreement_cap_eV: float = 2.5e-2
    mahalanobis_weight: float = 0.15
    score_floor_eV: float = 1e-6
    require_card_sha256_match: bool = True


@dataclass(frozen=True)
class ConformalGateStats:
    """Detailed routing telemetry from T0-G1 Conformal Speculative Operator Decoding."""

    query_card_sha256: Optional[str]
    trained_card_sha256: Optional[str]
    foreign_card_detected: bool
    n_dots: int
    n_edges: int
    n_core_speculative_accepted: int
    n_core_oracle_fallback: int
    n_edge_speculative_accepted: int
    n_edge_oracle_fallback: int
    n_foreign_card_edge_fallback: int
    n_ood_feature_edge_fallback: int
    n_committee_edge_fallback: int
    n_conformal_bound_edge_fallback: int
    core_fallback_rate: float
    edge_fallback_rate: float
    foreign_card_fallback_rate: float
    conformal_quantile_q: float
    calibrated_mahalanobis_threshold: float
    calibrated_z_threshold: float
    calibrated_committee_threshold_eV: float
    n_velocity_capability_edge_fallback: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_card_sha256": self.query_card_sha256,
            "trained_card_sha256": self.trained_card_sha256,
            "foreign_card_detected": self.foreign_card_detected,
            "n_dots": self.n_dots,
            "n_edges": self.n_edges,
            "n_core_speculative_accepted": self.n_core_speculative_accepted,
            "n_core_oracle_fallback": self.n_core_oracle_fallback,
            "n_edge_speculative_accepted": self.n_edge_speculative_accepted,
            "n_edge_oracle_fallback": self.n_edge_oracle_fallback,
            "n_foreign_card_edge_fallback": self.n_foreign_card_edge_fallback,
            "n_ood_feature_edge_fallback": self.n_ood_feature_edge_fallback,
            "n_committee_edge_fallback": self.n_committee_edge_fallback,
            "n_conformal_bound_edge_fallback": self.n_conformal_bound_edge_fallback,
            "n_velocity_capability_edge_fallback": self.n_velocity_capability_edge_fallback,
            "core_fallback_rate": self.core_fallback_rate,
            "edge_fallback_rate": self.edge_fallback_rate,
            "foreign_card_fallback_rate": self.foreign_card_fallback_rate,
            "conformal_quantile_q": (
                None if not math.isfinite(self.conformal_quantile_q) else self.conformal_quantile_q
            ),
            "calibrated_mahalanobis_threshold": self.calibrated_mahalanobis_threshold,
            "calibrated_z_threshold": self.calibrated_z_threshold,
            "calibrated_committee_threshold_eV": self.calibrated_committee_threshold_eV,
        }


def _validate_grid_and_edges_strict(
    n_qd: int,
    grid_shape: Optional[Tuple[int, ...]],
    edges: Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    periodic: Union[bool, Sequence[bool]],
) -> Tuple[Tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Validate integral grid dimensions (via math.prod) and un-narrowed integral edge indices."""
    if n_qd <= 0:
        raise ValueError(f"N_QD must be >= 1, got {n_qd}.")
    if grid_shape is None:
        shape = (int(n_qd),)
    else:
        raw_dims = list(grid_shape)
        if len(raw_dims) == 0:
            raise ValueError("grid_shape cannot be empty.")
        clean_dims: List[int] = []
        for d_val in raw_dims:
            if isinstance(d_val, bool) or not isinstance(d_val, (int, np.integer)):
                raise ValueError(f"grid_shape dimensions must be integers, got {d_val!r}.")
            iv = int(d_val)
            if iv <= 0:
                raise ValueError(f"grid_shape dimensions must be positive, got {grid_shape}.")
            clean_dims.append(iv)
        shape = tuple(clean_dims)
        if math.prod(shape) != int(n_qd):
            raise ValueError(f"grid_shape={shape} product {math.prod(shape)} != N_QD={n_qd}.")

    if edges is not None:
        if len(edges) not in (2, 3):
            raise ValueError(f"edges must be a 2-tuple or 3-tuple, got length {len(edges)}.")
        raw_src = np.asarray(edges[0])
        raw_dst = np.asarray(edges[1])
        if (
            np.issubdtype(raw_src.dtype, np.bool_)
            or not np.issubdtype(raw_src.dtype, np.integer)
            or np.issubdtype(raw_dst.dtype, np.bool_)
            or not np.issubdtype(raw_dst.dtype, np.integer)
        ):
            raise ValueError(
                f"Edge index arrays must have integer dtype, got {raw_src.dtype} and {raw_dst.dtype}."
            )
        src_flat = raw_src.ravel()
        dst_flat = raw_dst.ravel()
        if src_flat.size != dst_flat.size:
            raise ValueError(f"edge_src size {src_flat.size} != edge_dst size {dst_flat.size}.")
        for idx_val in src_flat.tolist() + dst_flat.tolist():
            iv = int(idx_val)
            if iv < 0 or iv >= n_qd:
                raise ValueError(f"Edge index {iv} out of bounds for N_QD={n_qd}.")
        edge_src = src_flat.astype(np.int32, copy=False)
        edge_dst = dst_flat.astype(np.int32, copy=False)
        if len(edges) < 3 or edges[2] is None:
            edge_axes = np.zeros(edge_src.size, dtype=np.int8)
        else:
            raw_ax = np.asarray(edges[2])
            if np.issubdtype(raw_ax.dtype, np.bool_) or not np.issubdtype(raw_ax.dtype, np.integer):
                raise ValueError(f"edge_axes must have integer dtype, got {raw_ax.dtype}.")
            ax_flat = raw_ax.ravel()
            if ax_flat.size != edge_src.size:
                raise ValueError(f"edge_axes size {ax_flat.size} != n_edges {edge_src.size}.")
            for av in ax_flat.tolist():
                iav = int(av)
                if iav < 0 or iav > 2:
                    raise ValueError(f"edge_axes entry {iav} out of bounds [0, 2].")
            edge_axes = ax_flat.astype(np.int8, copy=False)
    else:
        edge_src, edge_dst, edge_axes = WannierPatchSuperlattice.build_grid_edges(shape, periodic=periodic)
    return shape, edge_src, edge_dst, edge_axes


@dataclass
class ConformalAssemblyResult:
    """Superlattice assembly result produced by ``ConformalSpeculativeDecoder`` (T0-G1)."""

    assembly: SuperlatticeAssemblyResult
    gate_stats: ConformalGateStats
    gate_eval_time_s: float
    speculative_lora_time_s: float
    oracle_fallback_time_s: float
    csr_assembly_time_s: float
    total_wall_time_s: float


class ConformalSpeculativeDecoder:
    """T0-G1 Conformal Speculative Operator Decoder with Verifiable Oracle Fallback.

    Combines four mandatory safety gates before accepting any speculative LoRA block:
    1. Exact ``card_sha256`` provenance match (``100%`` immediate Oracle fallback on
       any unseen/foreign material card or alloy — zero silent extrapolation).
    2. Standardized feature ``z``-score + regularized Mahalanobis OOD distance check.
    3. Two-head quaternion-LoRA committee Frobenius disagreement check.
    4. Split-conformal finite-sample upper-bound threshold calibrated on held-out
       Oracle-labeled calibration dimers.
    """

    def __init__(
        self,
        surrogate: EquivariantLoRADimerSurrogate,
        config: Optional[ConformalSpeculativeGateConfig] = None,
    ) -> None:
        self.surrogate = surrogate
        self.config = ConformalSpeculativeGateConfig() if config is None else config
        if not (0.0 < float(self.config.alpha) < 1.0):
            raise ValueError(f"Conformal alpha must lie in (0, 1), got {self.config.alpha}.")
        self._calibrated: bool = False
        self.conformal_q_: float = 1.0
        self.scale_sigma_eV_: float = 1e-3
        self.z_threshold_: float = float(self.config.z_score_cap)
        self.mahalanobis_threshold_: float = float(self.config.mahalanobis_cap)
        self.committee_threshold_eV_: float = float(self.config.committee_disagreement_cap_eV)
        self.core_mahalanobis_threshold_: float = 4.5
        self.calibration_diagnostics_: Dict[str, Any] = {}

    def _heuristic_dimer_scale(
        self,
        dp: np.ndarray,
        dq: np.ndarray,
        nk: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_comm = self.surrogate.dimer_committee_disagreement(dp, dq, nk)
        d_mah = self.surrogate.dimer_mahalanobis_scores(dp, dq, nk)
        s_proxy = np.maximum(
            float(self.config.score_floor_eV),
            u_comm + float(self.config.mahalanobis_weight) * self.scale_sigma_eV_ * d_mah,
        )
        return s_proxy, u_comm, d_mah

    def calibrate(
        self,
        calibration_samples: Sequence[DimerTrainingSample],
    ) -> "ConformalSpeculativeDecoder":
        """Calibrate split-conformal quantile and OOD thresholds on held-out dimers."""
        self.surrogate._check_fitted()
        n_cal = len(calibration_samples)
        if n_cal < 2:
            raise ValueError(f"Need at least 2 held-out calibration samples, got {n_cal}.")

        if self.config.require_card_sha256_match and self.surrogate.trained_card_sha256_ is not None:
            for idx, s in enumerate(calibration_samples):
                if s.card_sha256 is not None and str(s.card_sha256).lower() != self.surrogate.trained_card_sha256_:
                    raise ValueError(
                        f"Calibration sample {idx} has foreign card_sha256={s.card_sha256} "
                        f"!= trained_card_sha256={self.surrogate.trained_card_sha256_}."
                    )

        dp = np.asarray([s.dot_p_feat for s in calibration_samples], dtype=np.float64)
        dq = np.asarray([s.dot_q_feat for s in calibration_samples], dtype=np.float64)
        nk = _normalize_neck_feat_array(np.asarray([s.neck_feat for s in calibration_samples], dtype=np.float64))
        H_true = np.asarray([s.H_dimer for s in calibration_samples], dtype=np.complex128)

        # Normalization scale sigma(x) must depend ONLY on the fitted training surrogate
        # (never on calibration labels) so nonconformity scores {s_1, ..., s_n, s_{n+1}}
        # remain strictly exchangeable under split-conformal inference.
        fd = getattr(self.surrogate, "fit_diagnostics_", {}) or {}
        train_sigma = (
            float(fd.get("core_train_mae_eV", 0.0))
            + float(fd.get("neck_left_train_mae_eV", 0.0))
            + float(fd.get("neck_right_train_mae_eV", 0.0))
            + 2.0 * float(fd.get("coupling_train_mae_eV", 0.0))
        )
        self.scale_sigma_eV_ = max(train_sigma, float(self.config.score_floor_eV))

        H_pred = self.surrogate.predict_full_dimer_hamiltonian(dp, dq, nk, head=1)
        err_fro = np.sqrt(np.sum(np.abs(H_pred - H_true) ** 2, axis=(1, 2)))

        s_proxy, u_comm, d_mah = self._heuristic_dimer_scale(dp, dq, nk)
        scores = err_fro / s_proxy

        # Exact finite-sample split-conformal order statistic: k = ceil((n + 1) * (1 - alpha)).
        # If k > n (i.e. n < ceil((1 - alpha) / alpha)), finite-sample 1 - alpha coverage
        # cannot be certified by any finite order statistic -> threshold is +inf (abstain to Oracle).
        alpha_f = float(self.config.alpha)
        k_req = int(math.ceil((n_cal + 1) * (1.0 - alpha_f)))
        if k_req > n_cal:
            q_level = 1.0
            self.conformal_q_ = math.inf
            abstain_insufficient_n = True
        else:
            q_level = max(0.0, float(k_req) / float(n_cal))
            scores_sorted = np.sort(scores)
            self.conformal_q_ = float(scores_sorted[max(0, k_req - 1)])
            abstain_insufficient_n = False

        core_z = np.maximum(self.surrogate.core_anomaly_scores(dp), self.surrogate.core_anomaly_scores(dq))
        edge_z = np.maximum(self.surrogate.neck_anomaly_scores(nk), core_z)
        core_mah = np.maximum(
            self.surrogate.core_mahalanobis_scores(dp),
            self.surrogate.core_mahalanobis_scores(dq),
        )

        q_env = min(1.0, float(min(k_req, n_cal)) / float(n_cal))
        self.z_threshold_ = min(
            float(self.config.z_score_cap),
            max(1.75, 1.20 * float(np.quantile(edge_z, q_env, method="higher"))),
        )
        self.mahalanobis_threshold_ = min(
            float(self.config.mahalanobis_cap),
            max(2.75, 1.25 * float(np.quantile(d_mah, q_env, method="higher"))),
        )
        self.core_mahalanobis_threshold_ = min(
            float(self.config.mahalanobis_cap),
            max(2.50, 1.25 * float(np.quantile(core_mah, q_env, method="higher"))),
        )
        self.committee_threshold_eV_ = min(
            float(self.config.committee_disagreement_cap_eV),
            max(2.5e-4, 1.35 * float(np.quantile(u_comm, q_env, method="higher"))),
        )

        self._calibrated = True
        self.calibration_diagnostics_ = {
            "n_calibration": n_cal,
            "alpha": alpha_f,
            "required_order_statistic_k": k_req,
            "abstain_insufficient_calibration_n": abstain_insufficient_n,
            "q_level": q_level,
            "conformal_q": (None if not math.isfinite(self.conformal_q_) else self.conformal_q_),
            "train_scale_sigma_eV": self.scale_sigma_eV_,
            "cal_median_err_fro_eV": float(np.median(err_fro)),
            "cal_max_err_fro_eV": float(np.max(err_fro)),
            "z_threshold": self.z_threshold_,
            "mahalanobis_threshold": self.mahalanobis_threshold_,
            "committee_threshold_eV": self.committee_threshold_eV_,
        }
        return self

    def evaluate_dimer_bounds(
        self,
        dot_p_features: np.ndarray,
        dot_q_features: np.ndarray,
        neck_features: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Compute conformal upper bounds and gate scores on a batch of dimers."""
        if not self._calibrated:
            raise RuntimeError("ConformalSpeculativeDecoder must be calibrated before decoding.")
        dp = np.asarray(dot_p_features, dtype=np.float64)
        dq = np.asarray(dot_q_features, dtype=np.float64)
        if dp.ndim == 1:
            dp = dp[None, :]
        if dq.ndim == 1:
            dq = dq[None, :]
        nk = _normalize_neck_feat_array(neck_features)
        if not (np.all(np.isfinite(dp)) and np.all(np.isfinite(dq)) and np.all(np.isfinite(nk))):
            raise ValueError("Dimer query features must be finite (NaN/Inf rejected).")
        s_proxy, u_comm, d_mah = self._heuristic_dimer_scale(dp, dq, nk)
        u_conf = self.conformal_q_ * s_proxy
        edge_z = np.maximum(
            self.surrogate.neck_anomaly_scores(nk),
            np.maximum(self.surrogate.core_anomaly_scores(dp), self.surrogate.core_anomaly_scores(dq)),
        )
        return {
            "conformal_upper_bound_eV": u_conf,
            "committee_disagreement_eV": u_comm,
            "mahalanobis_distance": d_mah,
            "max_z_score": edge_z,
        }

    def assemble_superlattice_conformal(
        self,
        dot_features: np.ndarray,
        *,
        query_card_sha256: Optional[str],
        exact_core_evaluator: Optional[Callable[[np.ndarray], Tuple[np.ndarray, Optional[np.ndarray]]]] = None,
        exact_dimer_evaluator: Optional[
            Callable[
                [np.ndarray, np.ndarray, np.ndarray],
                Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]],
            ]
        ] = None,
        grid_shape: Optional[Tuple[int, ...]] = None,
        neck_features: Optional[np.ndarray] = None,
        edges: Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = None,
        periodic: Union[bool, Sequence[bool]] = False,
        compute_velocity: bool = True,
        oracle_has_velocity: bool = False,
        use_cache: Optional[bool] = None,
    ) -> ConformalAssemblyResult:
        """Assemble a superlattice Hamiltonian under T0-G1 Conformal Speculative Decoding."""
        if not self._calibrated:
            raise RuntimeError("ConformalSpeculativeDecoder must be calibrated before assembly.")
        t_start = time.perf_counter()
        df = np.asarray(dot_features, dtype=np.float64)
        if df.ndim != 2 or not np.all(np.isfinite(df)):
            raise ValueError("Query dot_features must be a finite 2D array (NaN/Inf rejected).")
        n_qd = int(df.shape[0])
        m = self.surrogate.n_modes

        shape, edge_src, edge_dst, edge_axes = _validate_grid_and_edges_strict(
            n_qd, grid_shape, edges, periodic
        )
        _ = edge_axes

        n_edges = int(edge_src.size)
        core_f, neck_f = self.surrogate._unpack_dot_and_neck_inputs(df, edge_src, edge_dst, neck_features)
        if not (np.all(np.isfinite(core_f)) and np.all(np.isfinite(neck_f))):
            raise ValueError("Query dot_features and neck_features must be finite (NaN/Inf rejected).")
        surr_vel = bool(self.surrogate.has_velocity)
        want_vel = bool(compute_velocity and (surr_vel or bool(oracle_has_velocity)))
        vel_forces_oracle = bool(want_vel and not surr_vel)
        use_c = self.surrogate.use_kv_cache if use_cache is None else bool(use_cache)

        # ------------------------------------------------------------------
        # T0-G1 Gate Evaluation (card_sha256 + Mahalanobis/z + committee + conformal)
        # ------------------------------------------------------------------
        t_g0 = time.perf_counter()
        trained_sha = self.surrogate.trained_card_sha256_
        q_sha = None if query_card_sha256 is None else str(query_card_sha256).lower()

        if self.config.require_card_sha256_match:
            foreign_card = (q_sha is None) or (trained_sha is None) or (q_sha != trained_sha)
        else:
            foreign_card = (q_sha is not None) and (trained_sha is not None) and (q_sha != trained_sha)

        if foreign_card:
            core_fallback_mask = np.ones(n_qd, dtype=bool)
            edge_foreign_mask = np.ones(n_edges, dtype=bool)
            edge_ood_mask = np.zeros(n_edges, dtype=bool)
            edge_comm_mask = np.zeros(n_edges, dtype=bool)
            edge_conf_mask = np.zeros(n_edges, dtype=bool)
            edge_vel_mask = np.zeros(n_edges, dtype=bool)
            edge_fallback_mask = np.ones(n_edges, dtype=bool)
        elif not math.isfinite(self.conformal_q_):
            # Insufficient calibration sample count to certify 1 - alpha coverage:
            # abstain 100% across BOTH monomers (cores) and dimers (edges) to exact Oracle fallback.
            core_fallback_mask = np.ones(n_qd, dtype=bool)
            edge_foreign_mask = np.zeros(n_edges, dtype=bool)
            edge_ood_mask = np.zeros(n_edges, dtype=bool)
            edge_comm_mask = np.zeros(n_edges, dtype=bool)
            edge_conf_mask = np.ones(n_edges, dtype=bool)
            edge_vel_mask = np.zeros(n_edges, dtype=bool)
            edge_fallback_mask = np.ones(n_edges, dtype=bool)
        else:
            core_z = self.surrogate.core_anomaly_scores(core_f)
            core_mah = self.surrogate.core_mahalanobis_scores(core_f)
            core_comm = self.surrogate.monomer_committee_disagreement(core_f)
            core_fallback_mask = (
                (core_z > self.z_threshold_)
                | (core_mah > self.core_mahalanobis_threshold_)
                | (core_comm > self.committee_threshold_eV_)
            )

            edge_foreign_mask = np.zeros(n_edges, dtype=bool)
            if n_edges > 0:
                dp_all = core_f[edge_src]
                dq_all = core_f[edge_dst]
                bounds_d = self.evaluate_dimer_bounds(dp_all, dq_all, neck_f)
                edge_ood_mask = (
                    (bounds_d["max_z_score"] > self.z_threshold_)
                    | (bounds_d["mahalanobis_distance"] > self.mahalanobis_threshold_)
                    | core_fallback_mask[edge_src]
                    | core_fallback_mask[edge_dst]
                )
                edge_comm_mask = bounds_d["committee_disagreement_eV"] > self.committee_threshold_eV_
                edge_conf_mask = bounds_d["conformal_upper_bound_eV"] > float(self.config.conformal_error_tol_eV)
                edge_vel_mask = (
                    np.ones(n_edges, dtype=bool) if vel_forces_oracle else np.zeros(n_edges, dtype=bool)
                )
                edge_fallback_mask = edge_ood_mask | edge_comm_mask | edge_conf_mask | edge_vel_mask
            else:
                edge_ood_mask = np.zeros(0, dtype=bool)
                edge_comm_mask = np.zeros(0, dtype=bool)
                edge_conf_mask = np.zeros(0, dtype=bool)
                edge_vel_mask = np.zeros(0, dtype=bool)
                edge_fallback_mask = np.zeros(0, dtype=bool)
            if vel_forces_oracle:
                core_fallback_mask = np.ones(n_qd, dtype=bool)

        t_gate = time.perf_counter() - t_g0

        if np.any(core_fallback_mask) and exact_core_evaluator is None:
            raise RuntimeError(
                "T0-G1 Conformal Gate rejected speculative monomer core(s), "
                "but exact_core_evaluator was not provided (silent extrapolation forbidden)."
            )
        if np.any(edge_fallback_mask) and exact_dimer_evaluator is None:
            raise RuntimeError(
                "T0-G1 Conformal Gate rejected speculative dimer coupling(s), "
                "but exact_dimer_evaluator was not provided (silent extrapolation forbidden)."
            )

        # ------------------------------------------------------------------
        # Execute Speculative LoRA vs Exact 3D Schur Oracle Fallback
        # ------------------------------------------------------------------
        onsite = np.empty((n_qd, m, m), dtype=np.complex128)
        v_ons = np.zeros((3, n_qd, m, m), dtype=np.complex128) if want_vel else None

        acc_core_idx = np.flatnonzero(~core_fallback_mask)
        fb_core_idx = np.flatnonzero(core_fallback_mask)

        t_spec = 0.0
        t_oracle = 0.0
        n_cache_hits = 0
        n_cache_misses = 0

        if acc_core_idx.size > 0:
            ts0 = time.perf_counter()
            if use_c:
                H_sm, V_sm, n_cache_hits, n_cache_misses = self.surrogate.core_bank.lookup_batch(
                    core_f[acc_core_idx], self.surrogate._eval_core_lora_batch, need_velocity=want_vel
                )
            else:
                H_sm, V_sm = self.surrogate._eval_core_lora_batch(core_f[acc_core_idx])
                n_cache_misses = int(acc_core_idx.size)
            onsite[acc_core_idx] = H_sm
            if want_vel and V_sm is not None and v_ons is not None:
                v_ons[:, acc_core_idx] = V_sm
            t_spec += time.perf_counter() - ts0

        if fb_core_idx.size > 0:
            assert exact_core_evaluator is not None
            to0 = time.perf_counter()
            H_ex, V_ex = exact_core_evaluator(core_f[fb_core_idx])
            onsite[fb_core_idx] = project_quaternion_hermitian(H_ex)
            if want_vel:
                if V_ex is None:
                    raise RuntimeError(
                        "compute_velocity=True requested during T0-G1 monomer Oracle fallback, "
                        "but exact_core_evaluator returned None velocity blocks."
                    )
                if v_ons is not None:
                    v_ons[:, fb_core_idx] = V_ex
            t_oracle += time.perf_counter() - to0

        # Always assemble all 3 Cartesian velocity axes (0, 1, 2) so 3D tilted necks and
        # 3D Oracle fallbacks preserve transverse velocity components identically.
        couplings = np.zeros((n_edges, m, m), dtype=np.complex128)
        v_cpl: Optional[np.ndarray] = (
            np.zeros((3, n_edges, m, m), dtype=np.complex128) if want_vel else None
        )

        acc_edge_idx = np.flatnonzero(~edge_fallback_mask)
        fb_edge_idx = np.flatnonzero(edge_fallback_mask)

        if n_edges > 0:
            dH_l = np.zeros((n_edges, m, m), dtype=np.complex128)
            dH_r = np.zeros((n_edges, m, m), dtype=np.complex128)
            vel_axes_eval = (0, 1, 2)
            dV_l = np.zeros((3, n_edges, m, m), dtype=np.complex128) if want_vel else None
            dV_r = np.zeros((3, n_edges, m, m), dtype=np.complex128) if want_vel else None

            if acc_edge_idx.size > 0:
                ts1 = time.perf_counter()
                dp_e = core_f[edge_src[acc_edge_idx]]
                dq_e = core_f[edge_dst[acc_edge_idx]]
                nk_e = neck_f[acc_edge_idx]
                if want_vel:
                    res_v = self.surrogate.predict_dimer(
                        dp_e, dq_e, nk_e, return_velocity=True, velocity_axes=vel_axes_eval
                    )
                    assert len(res_v) == 6
                    dl, dr, t_e, dvl, dvr, v_e = res_v
                    dH_l[acc_edge_idx] = dl
                    dH_r[acc_edge_idx] = dr
                    couplings[acc_edge_idx] = t_e
                    assert v_cpl is not None and dV_l is not None and dV_r is not None
                    dV_l[:, acc_edge_idx] = dvl
                    dV_r[:, acc_edge_idx] = dvr
                    v_cpl[:, acc_edge_idx] = v_e
                else:
                    res_h = self.surrogate.predict_dimer(dp_e, dq_e, nk_e, return_velocity=False)
                    assert len(res_h) == 3
                    dl, dr, t_e = res_h
                    dH_l[acc_edge_idx] = dl
                    dH_r[acc_edge_idx] = dr
                    couplings[acc_edge_idx] = t_e
                t_spec += time.perf_counter() - ts1

            if fb_edge_idx.size > 0:
                assert exact_dimer_evaluator is not None
                to1 = time.perf_counter()
                dl_x, dr_x, t_x, dvl_x, dvr_x, v_x = exact_dimer_evaluator(
                    core_f[edge_src[fb_edge_idx]], core_f[edge_dst[fb_edge_idx]], neck_f[fb_edge_idx]
                )
                dH_l[fb_edge_idx] = project_quaternion_hermitian(dl_x)
                dH_r[fb_edge_idx] = project_quaternion_hermitian(dr_x)
                couplings[fb_edge_idx] = project_quaternion(t_x)
                if want_vel and v_cpl is not None:
                    if dvl_x is None or dvr_x is None or v_x is None:
                        raise RuntimeError(
                            "compute_velocity=True requested during T0-G1 dimer Oracle fallback, "
                            "but exact_dimer_evaluator returned None velocity blocks."
                        )
                    if dV_l is not None:
                        dV_l[:, fb_edge_idx] = dvl_x
                    if dV_r is not None:
                        dV_r[:, fb_edge_idx] = dvr_x
                    v_cpl[:, fb_edge_idx] = v_x
                t_oracle += time.perf_counter() - to1

            t_sc0 = time.perf_counter()
            _scatter_add_edge_blocks(onsite, edge_src, dH_l)
            _scatter_add_edge_blocks(onsite, edge_dst, dH_r)
            if want_vel and v_ons is not None and dV_l is not None and dV_r is not None:
                for ax in range(3):
                    _scatter_add_edge_blocks(v_ons[ax], edge_src, dV_l[ax])
                    _scatter_add_edge_blocks(v_ons[ax], edge_dst, dV_r[ax])
            t_spec += time.perf_counter() - t_sc0

        t_csr0 = time.perf_counter()
        sl = WannierPatchSuperlattice(
            n_qd=n_qd,
            n_modes=m,
            onsite_blocks=onsite,
            edge_src=edge_src,
            edge_dst=edge_dst,
            coupling_blocks=couplings,
            grid_shape=shape,
            velocity_onsite=v_ons,
            velocity_couplings=v_cpl,
            velocity_edge_axes=None,
        )
        H_csr = sl.to_csr()
        V_csr = sl.velocity_csr() if want_vel else None
        t_csr = time.perf_counter() - t_csr0
        t_tot = time.perf_counter() - t_start

        tot_q = n_cache_hits + n_cache_misses
        hit_rate = float(n_cache_hits) / float(tot_q) if tot_q > 0 else 0.0
        moe_stats = MoERoutingStats(
            n_dots=n_qd,
            n_edges=n_edges,
            n_core_cache_hits=n_cache_hits,
            n_core_cache_misses=n_cache_misses,
            n_core_exact_routed=int(fb_core_idx.size),
            n_edge_lora_routed=int(acc_edge_idx.size),
            n_edge_exact_routed=int(fb_edge_idx.size),
            cache_hit_rate=hit_rate,
            bank_size=self.surrogate.core_bank.bank_size,
        )
        assembly = SuperlatticeAssemblyResult(
            H_csr=H_csr,
            velocity_csr=V_csr,
            assembly_time_s=t_tot,
            lora_inference_time_s=t_spec + t_oracle + t_gate,
            bsr_to_csr_time_s=t_csr,
            routing_stats=moe_stats,
            grid_shape=shape,
            n_qd=n_qd,
            n_modes=m,
            n_edges=n_edges,
            superlattice=sl,
        )

        core_fb_rate = float(fb_core_idx.size) / float(max(1, n_qd))
        edge_fb_rate = float(fb_edge_idx.size) / float(max(1, n_edges)) if n_edges > 0 else core_fb_rate
        foreign_fb_rate = 1.0 if foreign_card else 0.0

        gate_stats = ConformalGateStats(
            query_card_sha256=q_sha,
            trained_card_sha256=trained_sha,
            foreign_card_detected=bool(foreign_card),
            n_dots=n_qd,
            n_edges=n_edges,
            n_core_speculative_accepted=int(acc_core_idx.size),
            n_core_oracle_fallback=int(fb_core_idx.size),
            n_edge_speculative_accepted=int(acc_edge_idx.size),
            n_edge_oracle_fallback=int(fb_edge_idx.size),
            n_foreign_card_edge_fallback=int(np.sum(edge_foreign_mask)),
            n_ood_feature_edge_fallback=int(np.sum(edge_ood_mask)),
            n_committee_edge_fallback=int(np.sum(edge_comm_mask)),
            n_conformal_bound_edge_fallback=int(np.sum(edge_conf_mask)),
            n_velocity_capability_edge_fallback=int(np.sum(edge_vel_mask)),
            core_fallback_rate=core_fb_rate,
            edge_fallback_rate=edge_fb_rate,
            foreign_card_fallback_rate=foreign_fb_rate,
            conformal_quantile_q=self.conformal_q_,
            calibrated_mahalanobis_threshold=self.mahalanobis_threshold_,
            calibrated_z_threshold=self.z_threshold_,
            calibrated_committee_threshold_eV=self.committee_threshold_eV_,
        )

        return ConformalAssemblyResult(
            assembly=assembly,
            gate_stats=gate_stats,
            gate_eval_time_s=t_gate,
            speculative_lora_time_s=t_spec,
            oracle_fallback_time_s=t_oracle,
            csr_assembly_time_s=t_csr,
            total_wall_time_s=t_tot,
        )


@dataclass(frozen=True)
class ActiveLearningStepRecord:
    """Single acquisition step record for T0-G3 Verifiable-Oracle Active Learning."""

    round_index: int
    n_train: int
    val_mae_fro_eV: float
    val_max_fro_eV: float
    val_max_ordered_eig_err_eV: float
    selected_pool_indices: Tuple[int, ...]
    max_acquisition_score: float
    oracle_label_wall_s: float
    fit_wall_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_index": self.round_index,
            "n_train": self.n_train,
            "val_mae_fro_eV": self.val_mae_fro_eV,
            "val_max_fro_eV": self.val_max_fro_eV,
            "val_max_ordered_eig_err_eV": self.val_max_ordered_eig_err_eV,
            "selected_pool_indices": list(self.selected_pool_indices),
            "max_acquisition_score": self.max_acquisition_score,
            "oracle_label_wall_s": self.oracle_label_wall_s,
            "fit_wall_s": self.fit_wall_s,
        }


@dataclass
class ActiveLearningResult:
    """Complete output and timing ledger from ``VerifiableOracleActiveLearner.run`` (T0-G3)."""

    surrogate: EquivariantLoRADimerSurrogate
    decoder: Optional[ConformalSpeculativeDecoder]
    labeled_samples: List[DimerTrainingSample]
    learning_curve: Tuple[ActiveLearningStepRecord, ...]
    oracle_queries_total: int
    oracle_label_time_s: float
    training_time_s: float
    calibration_time_s: float
    total_cold_investment_s: float
    error_reduction_ratio: float


class VerifiableOracleActiveLearner:
    """T0-G3 Verifiable-Oracle Active Learning query loop for dimer operator surrogates.

    Queries an exact local 3D Schur Oracle on highest-uncertainty / highest-leverage
    unlabeled dimers, verifies Hermiticity (``< 1e-13 eV``) and Kramers TRS
    (``< 1e-12 eV``) on every Oracle label before admission, and records the
    validation error reduction curve versus training set size ``N``.
    """

    def __init__(
        self,
        *,
        n_modes: int = 4,
        n_initial: int = 6,
        n_rounds: int = 4,
        batch_size: int = 4,
        mahalanobis_leverage_weight: float = 0.20,
        diversity_weight: float = 0.25,
        hermiticity_tol_eV: float = 1e-13,
        trs_tol_eV: float = 1e-12,
        surrogate_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        if int(n_initial) < 4:
            raise ValueError(f"n_initial must be >= 4 for LoRA fitting, got {n_initial}.")
        if int(n_rounds) < 0 or int(batch_size) < 1:
            raise ValueError("n_rounds must be >= 0 and batch_size must be >= 1.")
        self.n_modes = int(n_modes)
        self.n_initial = int(n_initial)
        self.n_rounds = int(n_rounds)
        self.batch_size = int(batch_size)
        self.mahalanobis_leverage_weight = float(mahalanobis_leverage_weight)
        self.diversity_weight = float(diversity_weight)
        self.hermiticity_tol_eV = float(hermiticity_tol_eV)
        self.trs_tol_eV = float(trs_tol_eV)
        self.surrogate_kwargs: Dict[str, Any] = {
            "ridge_alphas": (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1.0, 5.0)
        }
        if surrogate_kwargs is not None:
            self.surrogate_kwargs.update(surrogate_kwargs)

    def _verify_oracle_sample(self, sample: DimerTrainingSample) -> None:
        for name, blk in (
            ("H_dimer", sample.H_dimer),
            ("H_mono_p", sample.H_mono_p),
            ("H_mono_q", sample.H_mono_q),
        ):
            arr_b = np.asarray(blk, dtype=np.complex128)
            if not np.all(np.isfinite(arr_b)):
                raise ValueError(f"Oracle {name} contains non-finite (NaN/Inf) matrix entries.")
            h_err = float(hermiticity_error(arr_b, metric="max"))
            t_err = float(trs_error(arr_b, parity=1, metric="max"))
            if (not math.isfinite(h_err)) or (h_err > self.hermiticity_tol_eV):
                raise ValueError(
                    f"Oracle {name} violated Hermiticity invariant: {h_err:.3e} > {self.hermiticity_tol_eV:.3e} eV."
                )
            if (not math.isfinite(t_err)) or (t_err > self.trs_tol_eV):
                raise ValueError(
                    f"Oracle {name} violated Kramers TRS invariant: {t_err:.3e} > {self.trs_tol_eV:.3e} eV."
                )

    @staticmethod
    def _evaluate_validation(
        surrogate: EquivariantLoRADimerSurrogate,
        validation_samples: Sequence[DimerTrainingSample],
    ) -> Tuple[float, float, float]:
        dp = np.asarray([s.dot_p_feat for s in validation_samples], dtype=np.float64)
        dq = np.asarray([s.dot_q_feat for s in validation_samples], dtype=np.float64)
        nk = _normalize_neck_feat_array(np.asarray([s.neck_feat for s in validation_samples], dtype=np.float64))
        H_true = np.asarray([s.H_dimer for s in validation_samples], dtype=np.complex128)
        H_pred = surrogate.predict_full_dimer_hamiltonian(dp, dq, nk, head=1)
        fro_errs = np.sqrt(np.sum(np.abs(H_pred - H_true) ** 2, axis=(1, 2)))
        eig_errs = [
            float(np.max(np.abs(linalg.eigvalsh(H_pred[i]) - linalg.eigvalsh(H_true[i]))))
            for i in range(len(validation_samples))
        ]
        return float(np.mean(fro_errs)), float(np.max(fro_errs)), float(np.max(eig_errs))

    def run(
        self,
        candidate_pool: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        oracle_label_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], DimerTrainingSample],
        validation_samples: Sequence[DimerTrainingSample],
        *,
        calibration_samples: Optional[Sequence[DimerTrainingSample]] = None,
        conformal_config: Optional[ConformalSpeculativeGateConfig] = None,
        initial_indices: Optional[Sequence[int]] = None,
    ) -> ActiveLearningResult:
        """Execute T0-G3 active learning loop and optional T0-G1 conformal calibration."""
        n_pool = len(candidate_pool)
        if n_pool < self.n_initial:
            raise ValueError(f"candidate_pool size {n_pool} < n_initial={self.n_initial}.")
        if len(validation_samples) == 0:
            raise ValueError("validation_samples must be non-empty.")

        pool_dp = np.asarray([c[0] for c in candidate_pool], dtype=np.float64)
        pool_dq = np.asarray([c[1] for c in candidate_pool], dtype=np.float64)
        pool_nk = _normalize_neck_feat_array(np.asarray([c[2] for c in candidate_pool], dtype=np.float64))
        pool_X = _build_dimer_feature_matrix(pool_dp, pool_dq, pool_nk)
        pool_scale = np.where(np.std(pool_X, axis=0) > 1e-8, np.std(pool_X, axis=0), 1.0)
        pool_X_norm = (pool_X - np.mean(pool_X, axis=0)[None, :]) / pool_scale[None, :]

        if initial_indices is not None:
            seed_idx = [int(i) for i in initial_indices]
        else:
            # Deterministic central-cluster seed so initial N0 starts locally and active rounds explore corners
            radii = np.linalg.norm(pool_X_norm, axis=1)
            seed_idx = [int(i) for i in np.argsort(radii)[: self.n_initial]]

        labeled_mask = np.zeros(n_pool, dtype=bool)
        labeled_samples: List[DimerTrainingSample] = []
        oracle_time_total = 0.0
        fit_time_total = 0.0

        t_o0 = time.perf_counter()
        for vs in validation_samples:
            self._verify_oracle_sample(vs)
        for idx in seed_idx:
            labeled_mask[idx] = True
            samp = oracle_label_fn(pool_dp[idx], pool_dq[idx], pool_nk[idx])
            self._verify_oracle_sample(samp)
            labeled_samples.append(samp)
        t_oracle_round = time.perf_counter() - t_o0
        oracle_time_total += t_oracle_round

        surrogate = EquivariantLoRADimerSurrogate(
            n_modes=self.n_modes,
            enable_committee=True,
            **self.surrogate_kwargs,
        )
        t_f0 = time.perf_counter()
        surrogate.fit(labeled_samples)
        t_fit_round = time.perf_counter() - t_f0
        fit_time_total += t_fit_round

        mae0, max0, eig0 = self._evaluate_validation(surrogate, validation_samples)
        best_val_mae = mae0
        best_n_labeled = len(labeled_samples)
        records: List[ActiveLearningStepRecord] = [
            ActiveLearningStepRecord(
                round_index=0,
                n_train=len(labeled_samples),
                val_mae_fro_eV=mae0,
                val_max_fro_eV=max0,
                val_max_ordered_eig_err_eV=eig0,
                selected_pool_indices=tuple(seed_idx),
                max_acquisition_score=0.0,
                oracle_label_wall_s=t_oracle_round,
                fit_wall_s=t_fit_round,
            )
        ]

        for r_idx in range(1, self.n_rounds + 1):
            unlabeled_idx = np.flatnonzero(~labeled_mask)
            if unlabeled_idx.size == 0:
                break

            u_comm = surrogate.dimer_committee_disagreement(
                pool_dp[unlabeled_idx], pool_dq[unlabeled_idx], pool_nk[unlabeled_idx]
            )
            d_mah = surrogate.dimer_mahalanobis_scores(
                pool_dp[unlabeled_idx], pool_dq[unlabeled_idx], pool_nk[unlabeled_idx]
            )
            comm_norm = u_comm / max(float(np.max(u_comm)), 1e-12)
            mah_norm = d_mah / max(float(np.max(d_mah)), 1e-12)
            base_acq = comm_norm + self.mahalanobis_leverage_weight * mah_norm

            k_pick = min(self.batch_size, int(unlabeled_idx.size))
            chosen_pool_indices: List[int] = []
            labeled_coords = pool_X_norm[labeled_mask].copy()
            avail_local = np.ones(unlabeled_idx.size, dtype=bool)
            max_acq_round = float(np.max(base_acq))

            for _ in range(k_pick):
                cand_coords = pool_X_norm[unlabeled_idx]
                dists = np.linalg.norm(
                    cand_coords[:, None, :] - labeled_coords[None, :, :], axis=-1
                )
                min_dist = np.min(dists, axis=1)
                dist_norm = min_dist / max(float(np.max(min_dist)), 1e-12)
                total_score = np.where(
                    avail_local,
                    base_acq + self.diversity_weight * dist_norm,
                    -math.inf,
                )
                best_loc = int(np.argmax(total_score))
                avail_local[best_loc] = False
                p_idx = int(unlabeled_idx[best_loc])
                chosen_pool_indices.append(p_idx)
                labeled_coords = np.vstack([labeled_coords, pool_X_norm[p_idx : p_idx + 1]])

            t_or = time.perf_counter()
            for p_idx in chosen_pool_indices:
                labeled_mask[p_idx] = True
                samp = oracle_label_fn(pool_dp[p_idx], pool_dq[p_idx], pool_nk[p_idx])
                self._verify_oracle_sample(samp)
                labeled_samples.append(samp)
            t_oracle_round = time.perf_counter() - t_or
            oracle_time_total += t_oracle_round

            t_fr = time.perf_counter()
            surrogate.fit(labeled_samples)
            t_fit_round = time.perf_counter() - t_fr
            fit_time_total += t_fit_round

            mae_r, max_r, eig_r = self._evaluate_validation(surrogate, validation_samples)
            if mae_r <= best_val_mae:
                best_val_mae = mae_r
                best_n_labeled = len(labeled_samples)
            else:
                # Retain best validated model checkpoint so ridge variance never degrades accuracy
                t_fb = time.perf_counter()
                surrogate.fit(labeled_samples[:best_n_labeled])
                t_fit_round += time.perf_counter() - t_fb
                fit_time_total += time.perf_counter() - t_fb
                mae_r, max_r, eig_r = self._evaluate_validation(surrogate, validation_samples)
            records.append(
                ActiveLearningStepRecord(
                    round_index=r_idx,
                    n_train=len(labeled_samples),
                    val_mae_fro_eV=mae_r,
                    val_max_fro_eV=max_r,
                    val_max_ordered_eig_err_eV=eig_r,
                    selected_pool_indices=tuple(chosen_pool_indices),
                    max_acquisition_score=max_acq_round,
                    oracle_label_wall_s=t_oracle_round,
                    fit_wall_s=t_fit_round,
                )
            )

        cal_time = 0.0
        decoder: Optional[ConformalSpeculativeDecoder] = None
        if calibration_samples is not None and len(calibration_samples) >= 2:
            t_c0 = time.perf_counter()
            for cs in calibration_samples:
                self._verify_oracle_sample(cs)
            decoder = ConformalSpeculativeDecoder(surrogate, config=conformal_config)
            decoder.calibrate(calibration_samples)
            cal_time = time.perf_counter() - t_c0

        n_cal_q = 0 if calibration_samples is None else len(calibration_samples)
        total_cold = oracle_time_total + fit_time_total + cal_time
        err_ratio = records[0].val_mae_fro_eV / max(records[-1].val_mae_fro_eV, 1e-15)

        return ActiveLearningResult(
            surrogate=surrogate,
            decoder=decoder,
            labeled_samples=labeled_samples,
            learning_curve=tuple(records),
            oracle_queries_total=len(labeled_samples) + n_cal_q,
            oracle_label_time_s=oracle_time_total,
            training_time_s=fit_time_total,
            calibration_time_s=cal_time,
            total_cold_investment_s=total_cold,
            error_reduction_ratio=float(err_ratio),
        )


@dataclass(frozen=True)
class LearnedBreakEvenAnalysis:
    """Gate 0C total cold + amortized break-even and honest pruning analysis."""

    cold_investment_s: float
    deterministic_per_query_s: float
    learned_marginal_per_query_s: float
    per_query_savings_s: float
    n_break_even_queries: Optional[int]
    workload_queries: int
    amortized_learned_total_s: float
    deterministic_total_s: float
    competition_action: Optional[str]
    learned_stage_status: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cold_investment_s": self.cold_investment_s,
            "deterministic_per_query_s": self.deterministic_per_query_s,
            "learned_marginal_per_query_s": self.learned_marginal_per_query_s,
            "per_query_savings_s": self.per_query_savings_s,
            "n_break_even_queries": self.n_break_even_queries,
            "workload_queries": self.workload_queries,
            "amortized_learned_total_s": self.amortized_learned_total_s,
            "deterministic_total_s": self.deterministic_total_s,
            "competition_action": self.competition_action,
            "learned_stage_status": self.learned_stage_status,
        }


def compute_learned_breakeven(
    *,
    cold_investment_s: float,
    deterministic_per_query_s: float,
    learned_marginal_per_query_s: float,
    workload_queries: int = 1,
    competition_action: Optional[str] = None,
) -> LearnedBreakEvenAnalysis:
    """Compute exact break-even query count ``N_break_even`` and enforce honest pruning."""
    cold_s = max(0.0, float(cold_investment_s))
    det_q = max(0.0, float(deterministic_per_query_s))
    lrn_q = max(0.0, float(learned_marginal_per_query_s))
    n_w = max(1, int(workload_queries))

    savings = det_q - lrn_q
    if savings > 1e-15:
        n_be: Optional[int] = 0 if cold_s <= 0.0 else max(1, int(math.ceil(cold_s / savings)))
    else:
        n_be = None

    det_tot = n_w * det_q
    lrn_tot = cold_s + n_w * lrn_q

    comp_passed = (competition_action is None) or (competition_action == "INDEPENDENT_REVIEW_ONLY")
    beats_workload = (n_be is not None) and (n_w >= n_be) and (lrn_tot < det_tot) and comp_passed
    status = LEARNED_STAGE_ACTIVE if beats_workload else LEARNED_STAGE_PRUNED

    return LearnedBreakEvenAnalysis(
        cold_investment_s=cold_s,
        deterministic_per_query_s=det_q,
        learned_marginal_per_query_s=lrn_q,
        per_query_savings_s=savings,
        n_break_even_queries=n_be,
        workload_queries=n_w,
        amortized_learned_total_s=lrn_tot,
        deterministic_total_s=det_tot,
        competition_action=competition_action,
        learned_stage_status=status,
    )


@dataclass
class PathP3RouteResult:
    """Unified output from ``PathP3MultiscaleRouter.assemble``."""

    H_csr: sp.csr_matrix
    velocity_csr: Optional[Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]]
    superlattice: WannierPatchSuperlattice
    executed_route: str
    learned_stage_status: str
    card_sha256: str
    wall_time_s: float
    conformal_gate_stats: Optional[ConformalGateStats] = None


_QUERY_CARD_OMITTED = object()


class PathP3MultiscaleRouter:
    """Production Path P3 Multiscale Router enforcing Gate 0C honest pruning.

    Defaults to deterministic Multi-Pivot Bordered Wannier-Schur (with ``enable_learned_surrogate=False``
    and ``learned_stage_status="PRUNED_FAILED_BREAKEVEN"``) whenever the learned LoRA stage
    fails total cold+label+train+verify break-even, while exposing the T0-G1 Conformal
    Speculative Decoder behind ``enable_learned_surrogate=True`` for opt-in research/testing.

    Material-card provenance is strictly enforced:
    - Explicitly passing ``query_card_sha256=None`` is never replaced by the default card hash;
      it either triggers 100% missing-card rejection/fallback or raises ``ValueError`` if no
      explicit missing-card evaluator is authorized.
    - Passing a foreign ``query_card_sha256`` dispatches ONLY to the matching context registered
      in ``foreign_oracle_contexts`` (never substituting the default card's Hamiltonian!).
    """

    def __init__(
        self,
        oracle_context: AtomisticWannierDimerContext,
        *,
        conformal_decoder: Optional[ConformalSpeculativeDecoder] = None,
        enable_learned_surrogate: bool = False,
        learned_stage_status: str = LEARNED_STAGE_PRUNED,
        cache_oracle_monomers: bool = True,
        foreign_oracle_contexts: Optional[Dict[str, AtomisticWannierDimerContext]] = None,
    ) -> None:
        def _ensure_mp(ctx: Any) -> Any:
            if hasattr(ctx, "use_multi_pivot_schur") and not ctx.use_multi_pivot_schur:
                import copy as _copy

                ctx_c = _copy.copy(ctx)
                object.__setattr__(ctx_c, "use_multi_pivot_schur", True)
                return ctx_c
            return ctx

        oracle_context = _ensure_mp(oracle_context)
        self.oracle_context = oracle_context
        self.conformal_decoder = conformal_decoder
        self.enable_learned_surrogate = bool(enable_learned_surrogate)
        self.learned_stage_status = str(learned_stage_status)
        self.exact_core_eval, self.exact_dimer_eval = make_atomistic_moe_evaluators(
            context=oracle_context,
            n_modes=int(oracle_context.n_modes),
            include_velocity=oracle_context.include_velocity,
            cache_monomers=cache_oracle_monomers,
        )
        base_sha = str(oracle_context.card_sha256).lower()
        self._oracle_registry: Dict[str, Tuple[Any, Any, Any]] = {
            base_sha: (self.exact_core_eval, self.exact_dimer_eval, oracle_context)
        }
        if foreign_oracle_contexts is not None:
            for k_sha, f_ctx_raw in foreign_oracle_contexts.items():
                f_ctx = _ensure_mp(f_ctx_raw)
                norm_sha = str(f_ctx.card_sha256).lower()
                if str(k_sha).lower() != norm_sha:
                    raise ValueError(
                        f"foreign_oracle_contexts key {k_sha} != context.card_sha256 {norm_sha}."
                    )
                f_core, f_dim = make_atomistic_moe_evaluators(
                    context=f_ctx,
                    n_modes=int(f_ctx.n_modes),
                    include_velocity=f_ctx.include_velocity,
                    cache_monomers=cache_oracle_monomers,
                )
                self._oracle_registry[norm_sha] = (f_core, f_dim, f_ctx)

    def _resolve_query_oracle(
        self,
        query_card_sha256: Any,
    ) -> Tuple[str, Any, Any, Any]:
        if query_card_sha256 is _QUERY_CARD_OMITTED:
            q_sha = str(self.oracle_context.card_sha256).lower()
        elif query_card_sha256 is None:
            raise ValueError(
                "Missing material card provenance (query_card_sha256=None); "
                "refusing to substitute default Oracle context or allow speculative decoding."
            )
        else:
            q_sha = str(query_card_sha256).lower()
        if q_sha not in self._oracle_registry:
            raise ValueError(
                f"Foreign material card_sha256={q_sha} has no registered Oracle context "
                f"(registered: {sorted(self._oracle_registry.keys())}); refusing to substitute "
                f"Hamiltonian evaluators from {self.oracle_context.card_sha256}."
            )
        c_ev, d_ev, act_ctx = self._oracle_registry[q_sha]
        return q_sha, c_ev, d_ev, act_ctx

    def assemble(
        self,
        dot_features: np.ndarray,
        *,
        query_card_sha256: Any = _QUERY_CARD_OMITTED,
        grid_shape: Optional[Tuple[int, ...]] = None,
        neck_features: Optional[np.ndarray] = None,
        edges: Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = None,
        periodic: Union[bool, Sequence[bool]] = False,
        compute_velocity: bool = False,
        enable_learned_override: Optional[bool] = None,
    ) -> PathP3RouteResult:
        """Assemble Path P3 superlattice CSR Hamiltonian via deterministic Schur or opt-in T0-G1."""
        t0 = time.perf_counter()
        use_learned = (
            self.enable_learned_surrogate
            if enable_learned_override is None
            else bool(enable_learned_override)
        )
        q_sha, active_core_eval, active_dimer_eval, active_ctx = self._resolve_query_oracle(
            query_card_sha256
        )

        if (
            use_learned
            and self.conformal_decoder is not None
            and (
                not hasattr(self.conformal_decoder, "surrogate")
                or int(self.conformal_decoder.surrogate.n_modes) == int(active_ctx.n_modes)
            )
        ):
            conf_res = self.conformal_decoder.assemble_superlattice_conformal(
                dot_features,
                query_card_sha256=q_sha,
                exact_core_evaluator=active_core_eval,
                exact_dimer_evaluator=active_dimer_eval,
                grid_shape=grid_shape,
                neck_features=neck_features,
                edges=edges,
                periodic=periodic,
                compute_velocity=compute_velocity,
                oracle_has_velocity=bool(active_ctx.include_velocity),
            )
            return PathP3RouteResult(
                H_csr=conf_res.assembly.H_csr,
                velocity_csr=conf_res.assembly.velocity_csr,
                superlattice=conf_res.assembly.superlattice,
                executed_route="conformal_speculative_t0_g1",
                learned_stage_status=self.learned_stage_status,
                card_sha256=q_sha,
                wall_time_s=time.perf_counter() - t0,
                conformal_gate_stats=conf_res.gate_stats,
            )

        # Default Production Route: 100% deterministic local Schur downfolding
        df = np.asarray(dot_features, dtype=np.float64)
        if df.ndim != 2 or not np.all(np.isfinite(df)):
            raise ValueError("Query dot_features must be a finite 2D array (NaN/Inf rejected).")
        n_qd = int(df.shape[0])
        m = active_ctx.n_modes
        shape, edge_src, edge_dst, edge_axes = _validate_grid_and_edges_strict(
            n_qd, grid_shape, edges, periodic
        )
        _ = edge_axes

        core_f, neck_f = EquivariantLoRADimerSurrogate._unpack_dot_and_neck_inputs(
            df, edge_src, edge_dst, neck_features
        )
        if not (np.all(np.isfinite(core_f)) and np.all(np.isfinite(neck_f))):
            raise ValueError("Query dot_features and neck_features must be finite (NaN/Inf rejected).")
        want_vel = bool(compute_velocity and active_ctx.include_velocity)
        H_core, V_core = active_core_eval(core_f)
        onsite = project_quaternion_hermitian(H_core)
        if want_vel and V_core is None:
            raise RuntimeError(
                "compute_velocity=True requested on deterministic PathP3MultiscaleRouter, "
                "but active_core_eval returned None velocity blocks."
            )
        v_ons = V_core.copy() if (want_vel and V_core is not None) else None

        n_edges = int(edge_src.size)
        couplings = np.zeros((n_edges, m, m), dtype=np.complex128)
        v_cpl: Optional[np.ndarray] = (
            np.zeros((3, n_edges, m, m), dtype=np.complex128)
            if (want_vel and v_ons is not None)
            else None
        )
        if n_edges > 0:
            dl_x, dr_x, t_x, dvl_x, dvr_x, v_x = active_dimer_eval(
                core_f[edge_src], core_f[edge_dst], neck_f
            )
            couplings[:] = project_quaternion(t_x)
            _scatter_add_edge_blocks(onsite, edge_src, project_quaternion_hermitian(dl_x))
            _scatter_add_edge_blocks(onsite, edge_dst, project_quaternion_hermitian(dr_x))
            if want_vel and v_ons is not None:
                if dvl_x is None or dvr_x is None or v_x is None:
                    raise RuntimeError(
                        "compute_velocity=True requested on deterministic PathP3MultiscaleRouter, "
                        "but active_dimer_eval returned None velocity blocks."
                    )
                for ax in range(3):
                    _scatter_add_edge_blocks(v_ons[ax], edge_src, dvl_x[ax])
                    _scatter_add_edge_blocks(v_ons[ax], edge_dst, dvr_x[ax])
                assert v_cpl is not None
                v_cpl[:] = v_x

        sl = WannierPatchSuperlattice(
            n_qd=n_qd,
            n_modes=m,
            onsite_blocks=onsite,
            edge_src=edge_src,
            edge_dst=edge_dst,
            coupling_blocks=couplings,
            grid_shape=shape,
            velocity_onsite=v_ons,
            velocity_couplings=v_cpl,
            velocity_edge_axes=None,
        )
        H_csr = sl.to_csr()
        V_csr = sl.velocity_csr() if (want_vel and v_ons is not None and v_cpl is not None) else None
        return PathP3RouteResult(
            H_csr=H_csr,
            velocity_csr=V_csr,
            superlattice=sl,
            executed_route="deterministic_multipivot_schur_nsa",
            learned_stage_status=self.learned_stage_status,
            card_sha256=q_sha,
            wall_time_s=time.perf_counter() - t0,
            conformal_gate_stats=None,
        )


__all__ = [
    "complex_to_quaternion_blocks",
    "quaternion_blocks_to_complex",
    "project_quaternion",
    "project_quaternion_hermitian",
    "project_quaternion_trs_odd",
    "pack_quaternion_hermitian",
    "unpack_quaternion_hermitian",
    "pack_quaternion_general",
    "unpack_quaternion_general",
    "pack_quaternion_trs_odd_hermitian",
    "unpack_quaternion_trs_odd_hermitian",
    "MoERoutingStats",
    "CachedSchurCoreBank",
    "DimerTrainingSample",
    "SuperlatticeAssemblyResult",
    "EquivariantLoRADimerSurrogate",
    "LEARNED_STAGE_PRUNED",
    "LEARNED_STAGE_ACTIVE",
    "ConformalSpeculativeGateConfig",
    "ConformalGateStats",
    "ConformalAssemblyResult",
    "ConformalSpeculativeDecoder",
    "ActiveLearningStepRecord",
    "ActiveLearningResult",
    "VerifiableOracleActiveLearner",
    "LearnedBreakEvenAnalysis",
    "compute_learned_breakeven",
    "PathP3RouteResult",
    "PathP3MultiscaleRouter",
    "estimate_atoms_per_dot",
    "compute_supercrystal_atom_equivalent",
    "AtomisticWannierDimerContext",
    "build_atomistic_wannier_dimer_dataset",
    "make_atomistic_moe_evaluators",
    "build_synthetic_quaternion_dimer_dataset",
]
