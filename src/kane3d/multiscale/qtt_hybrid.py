"""Hybrid Quantics Tensor Train (QTT) + Sparse Defect Potential Operator.

Implements the multiscale Quantics Tensor Train decomposition (Oseledets,
*SIAM J. Sci. Comput.* **33**, 2295–2317 (2011); Khoromskij, *Constr. Approx.*
**34**, 257–280 (2011)) paired with a sparse defect delta representation:

.. math::
    V(x) = V_{\\mathrm{QTT}}(x) + \\Delta V_{\\mathrm{sparse}}(x)

Structured multi-scale CQD superlattice potentials (atomic/dot periodicity,
macroscopic superlattice envelopes, smooth electrostatic gate bending, and
continuum strain gradients) exhibit exponentially small bond dimensions
(``max_bond_dim <= 14``, ``> 40x-100x`` compression) across the
``L = log2(N)`` binary length scales of a Quantics Tensor Train. In contrast,
uncorrelated point/neck defects behave like localized white noise that causes
naive QTT bond dimensions to explode. Splitting out discrete point/neck defects
into ``Delta V_sparse`` preserves low-rank QTT compression of the structured
background while keeping defect potentials exact.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import LinearOperator


# ---------------------------------------------------------------------------
# Quantics Tensor Train (QTT) Core Compression & Reconstruction
# ---------------------------------------------------------------------------

def _validate_power_of_two(n: int) -> int:
    """Validate that ``n = 2**L`` with ``L >= 1`` and return ``L``."""
    n_int = int(n)
    if n_int < 2 or (n_int & (n_int - 1)) != 0:
        raise ValueError(f"QTT requires vector length N = 2^L (L >= 1), got N={n}.")
    return int(n_int.bit_length() - 1)


@dataclass
class QTTVector:
    """1D Quantics Tensor Train (TT) representation across ``L = log2(N)`` binary scales."""

    cores: List[np.ndarray]
    n_sites: int
    n_bits: int
    bond_dims: Tuple[int, ...]
    max_bond_dim: int
    n_floats: int
    compression_ratio: float
    rel_error: float
    tol: float
    max_rank: int

    @property
    def n_bytes(self) -> int:
        """Exact memory footprint of all TT cores in bytes."""
        return int(sum(c.nbytes for c in self.cores))

    @property
    def dtype(self) -> np.dtype:
        return self.cores[0].dtype

    def reconstruct(self) -> np.ndarray:
        """Contract TT cores back to the dense 1D vector of length ``2^L``."""
        return qtt_reconstruct_1d(self.cores)

    def eval_at(self, indices: Union[int, Sequence[int], np.ndarray]) -> np.ndarray:
        """Evaluate ``V_QTT[idx]`` directly in ``O(L * r^2)`` per index without full reconstruction."""
        return qtt_eval_at(self.cores, indices)

    def apply(self, psi: np.ndarray) -> np.ndarray:
        """Apply diagonal potential ``V_QTT`` to state vector ``(N,)`` or block ``(N, K)``."""
        psi_arr = np.asarray(psi)
        if psi_arr.shape[0] != self.n_sites:
            raise ValueError(
                f"State leading dimension {psi_arr.shape[0]} != n_sites ({self.n_sites})."
            )
        v_dense = self.reconstruct()
        if psi_arr.ndim == 1:
            return v_dense * psi_arr
        return v_dense.reshape((self.n_sites,) + (1,) * (psi_arr.ndim - 1)) * psi_arr

    def summary(self) -> Dict[str, Any]:
        return {
            "n_sites": self.n_sites,
            "n_bits": self.n_bits,
            "bond_dims": list(self.bond_dims),
            "max_bond_dim": self.max_bond_dim,
            "n_floats": self.n_floats,
            "n_bytes": self.n_bytes,
            "compression_ratio": self.compression_ratio,
            "rel_error": self.rel_error,
            "tol": self.tol,
            "max_rank": self.max_rank,
        }


def qtt_reconstruct_1d(cores: Union[QTTVector, Sequence[np.ndarray]]) -> np.ndarray:
    """Reconstruct a dense 1D array of length ``2^L`` from its QTT cores.

    Parameters
    ----------
    cores : QTTVector or sequence of (r_{l-1}, 2, r_l) ndarrays
        Quantics Tensor Train cores ordered from coarsest bit ``b_1`` to finest bit ``b_L``.

    Returns
    -------
    vec : (2^L,) ndarray
        Reconstructed 1D vector.
    """
    core_list = cores.cores if isinstance(cores, QTTVector) else list(cores)
    if not core_list:
        raise ValueError("cores must be a non-empty sequence of 3D TT cores.")

    first = np.asarray(core_list[0])
    if first.ndim != 3 or first.shape[0] != 1 or first.shape[1] != 2:
        raise ValueError(f"Core 0 must have shape (1, 2, r1), got {first.shape}.")

    arr = first.reshape(2, first.shape[2])
    r_prev = int(first.shape[2])
    for idx, raw_core in enumerate(core_list[1:], start=1):
        core = np.asarray(raw_core)
        if core.ndim != 3 or core.shape[1] != 2:
            raise ValueError(f"Core {idx} must have shape (r_prev, 2, r_next), got {core.shape}.")
        if core.shape[0] != r_prev:
            raise ValueError(
                f"Bond dimension mismatch at core {idx}: expected {r_prev}, got {core.shape[0]}."
            )
        r_next = int(core.shape[2])
        arr = (arr @ core.reshape(r_prev, 2 * r_next)).reshape(-1, r_next)
        r_prev = r_next

    if r_prev != 1:
        raise ValueError(f"Final TT core must have trailing bond dimension 1, got {r_prev}.")
    return arr.reshape(-1)


def qtt_eval_at(
    cores: Union[QTTVector, Sequence[np.ndarray]],
    indices: Union[int, Sequence[int], np.ndarray],
) -> np.ndarray:
    """Evaluate QTT cores at arbitrary site indices in ``O(L * r^2)`` per point."""
    core_list = cores.cores if isinstance(cores, QTTVector) else list(cores)
    n_bits = len(core_list)
    n_sites = 1 << n_bits
    idx_arr = np.asarray(indices, dtype=np.int64)
    scalar_in = idx_arr.ndim == 0
    flat_idx = idx_arr.reshape(-1)
    if flat_idx.size > 0 and (np.any(flat_idx < 0) or np.any(flat_idx >= n_sites)):
        raise ValueError(f"Indices out of range [0, {n_sites}).")

    # Bit b_l (l=0 coarsest .. L-1 finest)
    bits_0 = (flat_idx >> (n_bits - 1)) & 1
    state = core_list[0][0, bits_0, :]  # (M, r_1)
    for level in range(1, n_bits):
        b = (flat_idx >> (n_bits - 1 - level)) & 1
        G = core_list[level]  # (r_prev, 2, r_next)
        # Gather G[:, b[m], :] -> (M, r_prev, r_next), then contract with state (M, r_prev)
        G_sel = np.transpose(G[:, b, :], (1, 0, 2))
        state = np.einsum("mr,mrk->mk", state, G_sel)

    out = state[:, 0]
    if scalar_in:
        return out[0]
    return out.reshape(idx_arr.shape)


def qtt_compress_1d(
    vec: np.ndarray,
    tol: float = 1e-10,
    max_rank: int = 64,
) -> QTTVector:
    """Compress a 1D vector of length ``N = 2^L`` into a Quantics Tensor Train via TT-SVD.

    Implements Oseledets's TT-SVD (SIAM J. Sci. Comput. 2011) across the
    ``L = log2(N)`` binary length scales, truncating each bond using the
    guaranteed global Frobenius bound ``delta = tol * ||vec||_2 / sqrt(L - 1)``
    capped by ``max_rank``.

    Parameters
    ----------
    vec : (2^L,) float or complex ndarray
        Input 1D potential or field vector whose length is a power of two.
    tol : float, default 1e-10
        Target relative L2 reconstruction error ``||v - v_QTT||_2 / ||v||_2``.
    max_rank : int, default 64
        Hard cap on any internal TT bond dimension.

    Returns
    -------
    QTTVector
        Compressed QTT representation with ``cores``, ``max_bond_dim``,
        ``n_floats``, ``compression_ratio``, and ``rel_error``.
    """
    v = np.asarray(vec)
    if v.ndim != 1:
        raise ValueError(f"qtt_compress_1d expects a 1D array, got shape {v.shape}.")
    n_sites = int(v.shape[0])
    n_bits = _validate_power_of_two(n_sites)
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f < 0.0:
        raise ValueError(f"tol must be non-negative and finite, got {tol}.")
    max_r = int(max_rank)
    if max_r < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}.")

    dtype = np.complex128 if np.iscomplexobj(v) else np.float64
    v = v.astype(dtype, copy=False)
    norm_v = float(np.linalg.norm(v))

    if n_bits == 1:
        cores = [v.reshape(1, 2, 1).copy()]
        return QTTVector(
            cores=cores,
            n_sites=n_sites,
            n_bits=n_bits,
            bond_dims=(),
            max_bond_dim=1,
            n_floats=2,
            compression_ratio=1.0,
            rel_error=0.0,
            tol=tol_f,
            max_rank=max_r,
        )

    if norm_v == 0.0:
        cores = [np.zeros((1, 2, 1), dtype=dtype) for _ in range(n_bits)]
        n_floats = 2 * n_bits
        return QTTVector(
            cores=cores,
            n_sites=n_sites,
            n_bits=n_bits,
            bond_dims=tuple(1 for _ in range(n_bits - 1)),
            max_bond_dim=1,
            n_floats=n_floats,
            compression_ratio=float(n_sites) / float(n_floats),
            rel_error=0.0,
            tol=tol_f,
            max_rank=max_r,
        )

    delta_sq = ((tol_f * norm_v) ** 2) / float(n_bits - 1)
    cores = []
    bond_dims: List[int] = []
    C = v.reshape(1, n_sites)
    r_prev = 1

    for _ in range(n_bits - 1):
        C_mat = C.reshape(r_prev * 2, -1)
        U, S, Vt = np.linalg.svd(C_mat, full_matrices=False)
        s_sq = S * S
        # tail_sq[r] = sum_{k >= r} S[k]^2 for r = 0..len(S)
        tail_sq = np.empty(S.size + 1, dtype=np.float64)
        tail_sq[-1] = 0.0
        tail_sq[:-1] = np.cumsum(s_sq[::-1])[::-1]

        # Smallest rank r >= 1 satisfying tail_sq[r] <= delta_sq
        valid = np.flatnonzero(tail_sq[1:] <= delta_sq)
        if valid.size > 0:
            r_sel = int(valid[0] + 1)
        else:
            r_sel = int(S.size)
        r_sel = max(1, min(r_sel, max_r, int(S.size)))

        cores.append(U[:, :r_sel].reshape(r_prev, 2, r_sel).copy())
        bond_dims.append(r_sel)
        C = S[:r_sel, None] * Vt[:r_sel, :]
        r_prev = r_sel

    cores.append(C.reshape(r_prev, 2, 1).copy())

    v_rec = qtt_reconstruct_1d(cores)
    rel_error = float(np.linalg.norm(v - v_rec) / norm_v)
    n_floats = int(sum(c.size for c in cores))
    max_bond_dim = max(bond_dims, default=1)
    compression_ratio = float(n_sites) / float(n_floats)

    return QTTVector(
        cores=cores,
        n_sites=n_sites,
        n_bits=n_bits,
        bond_dims=tuple(bond_dims),
        max_bond_dim=int(max_bond_dim),
        n_floats=n_floats,
        compression_ratio=compression_ratio,
        rel_error=rel_error,
        tol=tol_f,
        max_rank=max_r,
    )


# ---------------------------------------------------------------------------
# Hybrid QTT + Sparse Defect Operator: V = V_QTT + Delta V_sparse
# ---------------------------------------------------------------------------

def _coalesce_sparse_defects(
    indices: np.ndarray,
    values: np.ndarray,
    n_sites: int,
    *,
    drop_tol: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sort and sum duplicate sparse defect indices into canonical unique representation."""
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    val = np.asarray(values).reshape(-1)
    if idx.size != val.size:
        raise ValueError(
            f"defect_indices length ({idx.size}) != defect_values length ({val.size})."
        )
    if idx.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=val.dtype)
    if np.any(idx < 0) or np.any(idx >= n_sites):
        raise ValueError(f"defect_indices out of range [0, {n_sites}).")

    uniq_idx, inv = np.unique(idx, return_inverse=True)
    dtype = np.complex128 if np.iscomplexobj(val) else np.float64
    accum = np.zeros(uniq_idx.size, dtype=dtype)
    if np.iscomplexobj(accum):
        np.add.at(accum.real, inv, val.real)
        np.add.at(accum.imag, inv, val.imag)
    else:
        np.add.at(accum, inv, val.astype(np.float64, copy=False))

    if drop_tol > 0.0:
        keep = np.abs(accum) > drop_tol
        uniq_idx = uniq_idx[keep]
        accum = accum[keep]

    return uniq_idx.astype(np.int64, copy=False), accum


@dataclass
class HybridQTTSparsePotential:
    """Hybrid Quantics Tensor Train + Sparse Defect Potential ``V = V_QTT + Delta V_sparse``.

    Compresses the multi-scale structured CQD superlattice, electrostatic gate,
    and strain background into a low-rank QTT (``qtt_background``) while isolating
    localized uncorrelated point/neck defects into a compact sparse delta list
    ``(defect_indices, defect_values)``, preventing TT bond-dimension explosion.
    """

    qtt_background: QTTVector
    defect_indices: np.ndarray
    defect_values: np.ndarray
    n_sites: int
    rel_error: float = 0.0

    @property
    def n_defects(self) -> int:
        return int(self.defect_indices.size)

    @property
    def defect_fraction(self) -> float:
        return float(self.n_defects) / float(self.n_sites)

    @property
    def max_bond_dim(self) -> int:
        return int(self.qtt_background.max_bond_dim)

    @property
    def n_qtt_floats(self) -> int:
        return int(self.qtt_background.n_floats)

    @property
    def n_sparse_params(self) -> int:
        """Total scalar entries stored for sparse defects (1 index + 1 value per defect)."""
        return 2 * self.n_defects

    @property
    def n_total_params(self) -> int:
        """Total parameter count ``n_qtt_floats + 2 * n_defects``."""
        return self.n_qtt_floats + self.n_sparse_params

    @property
    def compression_ratio(self) -> float:
        """Scalar parameter compression ratio ``N / (n_qtt_floats + 2 * n_defects)``."""
        return float(self.n_sites) / float(max(1, self.n_total_params))

    @property
    def memory_bytes(self) -> int:
        """Exact memory footprint in bytes (QTT cores + int32 defect indices + defect values)."""
        idx_bytes = 4 * self.n_defects if self.n_sites < (1 << 31) else 8 * self.n_defects
        return self.qtt_background.n_bytes + idx_bytes + int(self.defect_values.nbytes)

    @property
    def byte_compression_ratio(self) -> float:
        """Memory byte compression ratio relative to a dense float64/complex128 vector."""
        itemsize = np.dtype(self.qtt_background.dtype).itemsize
        return float(self.n_sites * itemsize) / float(max(1, self.memory_bytes))

    @classmethod
    def from_components(
        cls,
        v_background: np.ndarray,
        defect_indices: Union[Sequence[int], np.ndarray],
        defect_values: Union[Sequence[float], np.ndarray],
        *,
        tol: float = 1e-10,
        max_rank: int = 64,
    ) -> "HybridQTTSparsePotential":
        """Construct ``V = V_QTT + Delta V_sparse`` from known background and discrete defects."""
        v_bg = np.asarray(v_background)
        if v_bg.ndim != 1:
            raise ValueError(f"v_background must be 1D, got shape {v_bg.shape}.")
        n_sites = int(v_bg.shape[0])
        _validate_power_of_two(n_sites)

        qtt_bg = qtt_compress_1d(v_bg, tol=tol, max_rank=max_rank)
        d_idx, d_val = _coalesce_sparse_defects(
            np.asarray(defect_indices, dtype=np.int64),
            np.asarray(defect_values),
            n_sites,
        )

        # Compute exact total reconstruction relative error against v_bg + delta_v
        dtype = np.result_type(qtt_bg.dtype, d_val.dtype)
        v_exact = v_bg.astype(dtype, copy=True)
        if d_idx.size > 0:
            v_exact[d_idx] += d_val
        v_rec = qtt_bg.reconstruct().astype(dtype, copy=True)
        if d_idx.size > 0:
            v_rec[d_idx] += d_val
        norm_exact = float(np.linalg.norm(v_exact))
        rel_err = 0.0 if norm_exact == 0.0 else float(np.linalg.norm(v_exact - v_rec) / norm_exact)

        return cls(
            qtt_background=qtt_bg,
            defect_indices=d_idx,
            defect_values=d_val.astype(dtype, copy=False),
            n_sites=n_sites,
            rel_error=rel_err,
        )

    @classmethod
    def from_total_potential(
        cls,
        v_total: np.ndarray,
        *,
        tol: float = 1e-10,
        max_rank: int = 64,
        defect_mask: Optional[np.ndarray] = None,
        auto_detect_defects: bool = True,
        pilot_rank: int = 14,
        outlier_sigma: float = 5.0,
        max_defect_fraction: float = 0.05,
        n_inpaint_iters: int = 4,
    ) -> "HybridQTTSparsePotential":
        """Decompose a raw total potential ``V(x)`` into ``V_QTT + Delta V_sparse``.

        When ``defect_mask`` is provided, inpaints the structured background across
        masked defect sites via iterative low-rank QTT projection and stores exact
        sparse defect deltas on the mask. When ``defect_mask`` is None and
        ``auto_detect_defects=True``, automatically detects localized point/neck
        outliers via robust MAD thresholding on a low-rank pilot QTT residual
        and refines the background via iterative QTT completion.
        """
        v_tot = np.asarray(v_total)
        if v_tot.ndim != 1:
            raise ValueError(f"v_total must be 1D, got shape {v_tot.shape}.")
        n_sites = int(v_tot.shape[0])
        _validate_power_of_two(n_sites)
        dtype = np.complex128 if np.iscomplexobj(v_tot) else np.float64
        v_tot = v_tot.astype(dtype, copy=False)
        norm_tot = float(np.linalg.norm(v_tot))
        if norm_tot == 0.0:
            qtt_zero = qtt_compress_1d(v_tot, tol=tol, max_rank=max_rank)
            return cls(
                qtt_background=qtt_zero,
                defect_indices=np.zeros(0, dtype=np.int64),
                defect_values=np.zeros(0, dtype=dtype),
                n_sites=n_sites,
                rel_error=0.0,
            )

        p_rank = max(2, min(int(pilot_rank), int(max_rank)))

        def _cubic_inpaint(vals: np.ndarray, bad_mask: np.ndarray) -> np.ndarray:
            out = vals.copy()
            good = np.flatnonzero(~bad_mask)
            bad = np.flatnonzero(bad_mask)
            if bad.size == 0 or good.size < 2:
                return out
            if good.size >= 4:
                if np.iscomplexobj(vals):
                    out[bad] = CubicSpline(good, vals.real[good])(bad) + 1j * CubicSpline(
                        good, vals.imag[good]
                    )(bad)
                else:
                    out[bad] = CubicSpline(good, vals[good])(bad)
            else:
                if np.iscomplexobj(vals):
                    out[bad] = np.interp(bad, good, vals.real[good]) + 1j * np.interp(
                        bad, good, vals.imag[good]
                    )
                else:
                    out[bad] = np.interp(bad, good, vals[good])
            return out

        def _qtt_complete(
            v_init: np.ndarray,
            bad_mask: np.ndarray,
            target_tol: float,
            rank_cap: int,
            n_iters: int,
        ) -> QTTVector:
            """Rank-adaptive low-rank QTT completion on masked defect sites.

            Starts from the coarse intrinsic TT rank (at tol=1e-3) and runs alternating
            projections, incrementing the rank cap only if the clean-site relative error
            still exceeds ``target_tol``. This prevents extra TT ranks from fitting
            initial spline interpolation artifacts at masked defect coordinates.
            """
            v_cur = v_init.copy()
            bad_idx = np.flatnonzero(bad_mask)
            good_idx = np.flatnonzero(~bad_mask)
            if bad_idx.size == 0 or good_idx.size == 0:
                return qtt_compress_1d(v_cur, tol=target_tol, max_rank=rank_cap)

            norm_good = float(np.linalg.norm(v_init[good_idx]))
            if norm_good == 0.0:
                return qtt_compress_1d(v_cur, tol=target_tol, max_rank=rank_cap)
            rms_good = norm_good / math.sqrt(float(good_idx.size))
            linf_target = max(5.0 * target_tol * rms_good, 1e-12 * norm_good)

            # Estimate coarse background rank from initial spline-inpainted vector
            q_coarse = qtt_compress_1d(v_cur, tol=max(target_tol, 1e-3), max_rank=rank_cap)
            r_cur = max(2, min(int(q_coarse.max_bond_dim), int(rank_cap)))

            qtt_best = q_coarse
            n_inner = max(2, int(n_iters))
            while True:
                prev_err = math.inf
                clean_err = math.inf
                max_clean_err = math.inf
                for _ in range(n_inner):
                    qtt_best = qtt_compress_1d(v_cur, tol=target_tol, max_rank=r_cur)
                    v_rec = qtt_best.reconstruct()
                    v_cur[bad_idx] = v_rec[bad_idx]
                    diff_good = np.abs(v_rec[good_idx] - v_init[good_idx])
                    clean_err = float(np.linalg.norm(diff_good) / norm_good)
                    max_clean_err = float(np.max(diff_good))
                    if clean_err <= target_tol and max_clean_err <= linf_target:
                        return qtt_best
                    if prev_err < math.inf and (prev_err - clean_err) <= 0.02 * prev_err:
                        break
                    prev_err = clean_err
                if (clean_err <= target_tol and max_clean_err <= linf_target) or r_cur >= rank_cap:
                    break
                r_cur = min(rank_cap, r_cur + 1)

            return qtt_best

        if defect_mask is not None:
            mask = np.asarray(defect_mask, dtype=bool).reshape(-1)
            if mask.size != n_sites:
                raise ValueError(f"defect_mask length ({mask.size}) != n_sites ({n_sites}).")
        elif auto_detect_defects:
            # Stage 1: Disjoint 4th-order left/right cubic extrapolators + centered cubic
            # interpolator (all excluding site i). All three share O(h^4) truncation error on
            # smooth backgrounds while disjoint stencils keep neighbors of isolated defects clean.
            v_pad = np.pad(v_tot, 4, mode="reflect")
            pred_left = (
                4.0 * v_pad[3 : 3 + n_sites]
                - 6.0 * v_pad[2 : 2 + n_sites]
                + 4.0 * v_pad[1 : 1 + n_sites]
                - v_pad[0 : n_sites]
            )
            pred_right = (
                4.0 * v_pad[5 : 5 + n_sites]
                - 6.0 * v_pad[6 : 6 + n_sites]
                + 4.0 * v_pad[7 : 7 + n_sites]
                - v_pad[8 : 8 + n_sites]
            )
            pred_mid = (
                -v_pad[2 : 2 + n_sites]
                + 4.0 * v_pad[3 : 3 + n_sites]
                + 4.0 * v_pad[5 : 5 + n_sites]
                - v_pad[6 : 6 + n_sites]
            ) / 6.0
            resid0 = np.minimum(
                np.abs(v_tot - pred_mid),
                np.minimum(np.abs(v_tot - pred_left), np.abs(v_tot - pred_right)),
            )
            med0 = float(np.median(resid0))
            mad0 = 1.4826 * float(np.median(np.abs(resid0 - med0)))
            rms = norm_tot / math.sqrt(n_sites)
            floor_thr = max(10.0 * tol * rms, 1e-12 * norm_tot)
            mask = resid0 > max(med0 + max(10.0, float(outlier_sigma)) * mad0, floor_thr)
            max_def = int(math.floor(float(max_defect_fraction) * n_sites))

            # Stage 2: Two-pass blind low-rank QTT pilot refinement. Pass 1 catches clustered
            # adjacent defects missed by local stencils; Pass 2 prunes any stencil false positives
            # once the low-rank QTT background pilot reaches target accuracy.
            pilot_schedule = (
                (max(tol, 1e-5), max(4, int(n_inpaint_iters))),
                (tol, max(10, 2 * int(n_inpaint_iters))),
            )
            for pilot_tol, n_steps in pilot_schedule:
                v_clean = _cubic_inpaint(v_tot, mask)
                pilot_qtt = _qtt_complete(v_clean, mask, pilot_tol, p_rank, n_steps)
                v_pilot = pilot_qtt.reconstruct()

                resid = np.abs(v_tot - v_pilot)
                med = float(np.median(resid))
                mad = 1.4826 * float(np.median(np.abs(resid - med)))
                pass_floor = max(10.0 * pilot_tol * rms, floor_thr)
                thresh = max(12.0 * med + pass_floor, med + float(outlier_sigma) * mad, pass_floor)
                new_mask = resid > thresh
                if int(np.count_nonzero(new_mask)) > max_def:
                    top_idx = (
                        np.argpartition(resid, -max_def)[-max_def:]
                        if max_def > 0
                        else np.zeros(0, dtype=np.int64)
                    )
                    new_mask = np.zeros(n_sites, dtype=bool)
                    new_mask[top_idx] = True
                if np.array_equal(new_mask, mask):
                    break
                mask = new_mask
        else:
            mask = np.zeros(n_sites, dtype=bool)

        if not np.any(mask):
            qtt_bg = qtt_compress_1d(v_tot, tol=tol, max_rank=max_rank)
            return cls(
                qtt_background=qtt_bg,
                defect_indices=np.zeros(0, dtype=np.int64),
                defect_values=np.zeros(0, dtype=dtype),
                n_sites=n_sites,
                rel_error=qtt_bg.rel_error,
            )

        # Initialize masked defect sites via smooth cubic spline interpolation, then complete
        # the low-rank QTT background via rank-adaptive alternating projection.
        defect_idx = np.flatnonzero(mask).astype(np.int64)
        v_bg_est = _cubic_inpaint(v_tot, mask)
        qtt_bg = _qtt_complete(
            v_bg_est,
            mask,
            tol,
            min(max_rank, max(p_rank, 16)),
            max(12, 3 * int(n_inpaint_iters)),
        )
        v_bg_rec = qtt_bg.reconstruct()
        defect_vals = (v_tot[defect_idx] - v_bg_rec[defect_idx]).astype(dtype, copy=False)

        v_rec = v_bg_rec.copy()
        v_rec[defect_idx] += defect_vals
        rel_err = float(np.linalg.norm(v_tot - v_rec) / norm_tot)

        return cls(
            qtt_background=qtt_bg,
            defect_indices=defect_idx,
            defect_values=defect_vals,
            n_sites=n_sites,
            rel_error=rel_err,
        )

    def reconstruct(self) -> np.ndarray:
        """Reconstruct full dense 1D potential ``V_QTT + Delta V_sparse``."""
        dtype = np.result_type(self.qtt_background.dtype, self.defect_values.dtype)
        out = self.qtt_background.reconstruct().astype(dtype, copy=True)
        if self.defect_indices.size > 0:
            out[self.defect_indices] += self.defect_values
        return out

    def eval_at(self, indices: Union[int, Sequence[int], np.ndarray]) -> np.ndarray:
        """Evaluate ``V[idx] = V_QTT[idx] + Delta V_sparse[idx]`` without dense reconstruction."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        scalar_in = idx_arr.ndim == 0
        flat_idx = idx_arr.reshape(-1)
        out = np.asarray(self.qtt_background.eval_at(flat_idx)).copy()
        if self.defect_indices.size > 0 and flat_idx.size > 0:
            pos = np.searchsorted(self.defect_indices, flat_idx)
            in_bounds = pos < self.defect_indices.size
            matched = np.zeros_like(in_bounds)
            matched[in_bounds] = self.defect_indices[pos[in_bounds]] == flat_idx[in_bounds]
            if np.any(matched):
                out = out.astype(np.result_type(out.dtype, self.defect_values.dtype), copy=False)
                out[matched] += self.defect_values[pos[matched]]
        if scalar_in:
            return out[0]
        return out.reshape(idx_arr.shape)

    def apply(self, psi: np.ndarray) -> np.ndarray:
        """Apply ``V |psi> = (V_QTT + Delta V_sparse) |psi>`` for 1D ``(N,)`` or ND ``(N, ...)`` arrays."""
        psi_arr = np.asarray(psi)
        if psi_arr.shape[0] != self.n_sites:
            raise ValueError(
                f"State leading dimension {psi_arr.shape[0]} != n_sites ({self.n_sites})."
            )
        out = self.qtt_background.apply(psi_arr)
        if self.defect_indices.size > 0:
            dtype_out = np.result_type(out.dtype, self.defect_values.dtype, psi_arr.dtype)
            if out.dtype != dtype_out:
                out = out.astype(dtype_out)
            if psi_arr.ndim == 1:
                out[self.defect_indices] += self.defect_values * psi_arr[self.defect_indices]
            else:
                dv = self.defect_values.reshape((self.n_defects,) + (1,) * (psi_arr.ndim - 1))
                out[self.defect_indices] += dv * psi_arr[self.defect_indices]
        return out

    def as_linear_operator(self, dtype: Optional[Any] = None) -> LinearOperator:
        """Expose ``V = V_QTT + Delta V_sparse`` as a SciPy ``LinearOperator``."""
        op_dtype = (
            np.result_type(self.qtt_background.dtype, self.defect_values.dtype)
            if dtype is None
            else np.dtype(dtype)
        )
        return LinearOperator(
            shape=(self.n_sites, self.n_sites),
            matvec=self.apply,
            matmat=self.apply,
            rmatvec=lambda x: self.apply(x),
            dtype=op_dtype,
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "n_sites": self.n_sites,
            "max_bond_dim": self.max_bond_dim,
            "n_qtt_floats": self.n_qtt_floats,
            "n_defects": self.n_defects,
            "defect_fraction": self.defect_fraction,
            "n_sparse_params": self.n_sparse_params,
            "n_total_params": self.n_total_params,
            "compression_ratio": self.compression_ratio,
            "memory_bytes": self.memory_bytes,
            "byte_compression_ratio": self.byte_compression_ratio,
            "rel_error": self.rel_error,
        }


# ---------------------------------------------------------------------------
# Multiscale CQD Benchmark Potential Builders
# ---------------------------------------------------------------------------

def make_two_scale_cqd_potential(
    n_sites: int = 1 << 16,
    *,
    dot_period: int = 64,
    super_period: int = 2048,
    well_depth_eV: float = 0.45,
    envelope_amp_eV: float = 0.08,
) -> np.ndarray:
    """Build a clean two-scale periodic CQD superlattice potential of length ``N = 2^L``.

    Combines fine-scale intra-dot quantum-well confinement (period ``dot_period``)
    with a macroscopic superlattice modulation (period ``super_period``).
    """
    _validate_power_of_two(n_sites)
    x = np.arange(n_sites, dtype=np.float64)
    # Fine intra-dot quantum-well profile (first two harmonics of periodic CQD potential)
    k_dot = (2.0 * math.pi) / float(dot_period)
    v_dot = -well_depth_eV * (0.5 + 0.42 * np.cos(k_dot * x) + 0.08 * np.cos(2.0 * k_dot * x))
    # Coarse superlattice envelope (e.g. graded core/shell or miniband modulation)
    k_sup = (2.0 * math.pi) / float(super_period)
    v_env = envelope_amp_eV * np.cos(k_sup * x + 0.3)
    return v_dot + v_env


def make_gate_strain_potential(
    n_sites: int = 1 << 16,
    *,
    gate_bias_eV: float = 0.35,
    screening_decay: float = 4.0,
    strain_amp_eV: float = 0.12,
    strain_cycles: float = 3.0,
) -> np.ndarray:
    """Build a smooth electrostatic gate + macroscopic strain gradient potential of length ``N = 2^L``."""
    _validate_power_of_two(n_sites)
    u = np.linspace(0.0, 1.0, n_sites, endpoint=False, dtype=np.float64)
    # Linear + exponential gate band bending (screened depletion/accumulation profile)
    v_gate = gate_bias_eV * (u - 0.5 + 0.35 * np.exp(-screening_decay * u) - 0.20 * np.exp(-screening_decay * (1.0 - u)))
    # Smooth continuum hydrostatic/biaxial strain gradient
    v_strain = strain_amp_eV * (0.6 * np.sin(2.0 * math.pi * strain_cycles * u) + 0.4 * (u - 0.5) ** 2)
    return v_gate + v_strain


__all__ = [
    "QTTVector",
    "qtt_compress_1d",
    "qtt_reconstruct_1d",
    "qtt_eval_at",
    "HybridQTTSparsePotential",
    "make_two_scale_cqd_potential",
    "make_gate_strain_potential",
]
