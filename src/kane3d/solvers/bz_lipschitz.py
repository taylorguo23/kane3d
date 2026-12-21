"""Certified Full-Brillouin-Zone Branch-and-Bound Lipschitz Extremum Bracketing.

Replaces symmetric-wedge heuristics (which fail on anisotropic models such as the v2.9
`(0, 1/6)` band-crossing counterexample) with a mathematically certified full-BZ
branch-and-bound solver using Weyl's inequality:

    |E_n(k) - E_n(k_0)| <= ||H(k) - H(k_0)||_2 <= L_x |dk_x| + L_y |dk_y| + L_z |dk_z|

where each directional Lipschitz constant is bounded rigorously from the real-space
tight-binding blocks {R: H(R)}:

    L_alpha <= 2*pi * sum_{R != 0} |R_alpha| * ||H(R)||_2  (or Frobenius upper bound).

Prioritizes subdivision cells using the Wave S3 FunSearch lower-bound priority rule
(lowest guaranteed gap lower bound first) until the global full-BZ gap is bracketed
within `tol_eV` or `max_evals` is reached.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg as sla
from scipy import sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, splu


@dataclass(frozen=True)
class FullBZBracketResult:
    """Certified full-BZ band-edge bracket with explicit lower/upper bounds."""

    dims: int
    lipschitz_eV_per_frac: Tuple[float, float, float]
    k_evals: int
    best_gap_upper_eV: float
    global_gap_lower_bound_eV: float
    gap_bracket_half_width_eV: float
    certified_within_tol: bool
    vbm_eV: float
    cbm_eV: float
    best_direct_k_frac: Tuple[float, float, float]
    vbm_k_frac: Tuple[float, float, float]
    cbm_k_frac: Tuple[float, float, float]
    indirect_gap_eV: float
    remaining_active_cells: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "dims": self.dims,
            "lipschitz_eV_per_frac": list(self.lipschitz_eV_per_frac),
            "k_evals": self.k_evals,
            "best_gap_upper_eV": self.best_gap_upper_eV,
            "global_gap_lower_bound_eV": self.global_gap_lower_bound_eV,
            "gap_bracket_half_width_eV": self.gap_bracket_half_width_eV,
            "certified_within_tol": self.certified_within_tol,
            "vbm_eV": self.vbm_eV,
            "cbm_eV": self.cbm_eV,
            "best_direct_k_frac": list(self.best_direct_k_frac),
            "vbm_k_frac": list(self.vbm_k_frac),
            "cbm_k_frac": list(self.cbm_k_frac),
            "indirect_gap_eV": self.indirect_gap_eV,
            "remaining_active_cells": self.remaining_active_cells,
        }


def extract_contact_gauge_real_space_blocks(
    table: object,
) -> Dict[Tuple[int, int, int], sp.csr_matrix]:
    """Build exact contact-gauge real-space sparse blocks ``{R: H(R)}`` from a ``CanonicalHoppingTable``.

    In contact gauge, only periodic cell-wrapping half-bonds (``cell_shifts != 0``) carry Bloch
    phase factors ``exp(+2*pi*i k_frac . cell_shifts)`` (and their Hermitian conjugates with
    ``-cell_shifts``). Interior bonds do not enter ``dH/dk`` at all, yielding a much tighter
    rigorous Lipschitz bound on ``sup_k ||dH_contact(k)/dk_alpha||_2`` while preserving the
    identical energy spectrum ``E_n(k)``.
    """
    dim = int(getattr(table, "dimension"))
    ldim = int(getattr(table, "local_dim"))
    src_atoms = np.asarray(getattr(table, "src_atoms"), dtype=np.int64)
    dst_atoms = np.asarray(getattr(table, "dst_atoms"), dtype=np.int64)
    hop_blocks = np.asarray(getattr(table, "hopping_blocks"), dtype=np.complex128)
    cell_shifts = np.asarray(getattr(table, "cell_shifts"), dtype=np.int64)

    by_R_rows: Dict[Tuple[int, int, int], List[np.ndarray]] = {}
    by_R_cols: Dict[Tuple[int, int, int], List[np.ndarray]] = {}
    by_R_data: Dict[Tuple[int, int, int], List[np.ndarray]] = {}
    loc_r, loc_c = np.meshgrid(np.arange(ldim, dtype=np.int64), np.arange(ldim, dtype=np.int64), indexing="ij")
    loc_r = loc_r.ravel()
    loc_c = loc_c.ravel()

    def _add(R_key: Tuple[int, int, int], i_atom: int, j_atom: int, blk: np.ndarray) -> None:
        by_R_rows.setdefault(R_key, []).append(i_atom * ldim + loc_r)
        by_R_cols.setdefault(R_key, []).append(j_atom * ldim + loc_c)
        by_R_data.setdefault(R_key, []).append(blk.ravel())

    for b in range(src_atoms.size):
        rx, ry, rz = int(cell_shifts[b, 0]), int(cell_shifts[b, 1]), int(cell_shifts[b, 2])
        if rx == 0 and ry == 0 and rz == 0:
            continue
        i_a = int(src_atoms[b])
        j_a = int(dst_atoms[b])
        blk = hop_blocks[b]
        _add((rx, ry, rz), i_a, j_a, blk)
        _add((-rx, -ry, -rz), j_a, i_a, blk.conj().T)

    blocks: Dict[Tuple[int, int, int], sp.csr_matrix] = {}
    for R_key in by_R_rows:
        r = np.concatenate(by_R_rows[R_key])
        c = np.concatenate(by_R_cols[R_key])
        d = np.concatenate(by_R_data[R_key])
        blocks[R_key] = sp.coo_matrix((d, (r, c)), shape=(dim, dim), dtype=np.complex128).tocsr()
    return blocks


def compute_canonical_table_lipschitz_bound(table: object) -> Tuple[float, float, float]:
    """Compute rigorous contact-gauge directional Lipschitz constants from a ``CanonicalHoppingTable``."""
    return compute_tight_binding_lipschitz_bound(extract_contact_gauge_real_space_blocks(table))


def compute_tight_binding_lipschitz_bound(
    real_space_blocks: Mapping[Tuple[int, int, int], sp.spmatrix],
    *,
    exact_block_svd_max_dim: int = 2048,
) -> Tuple[float, float, float]:
    """Compute rigorous directional Lipschitz constants L_alpha >= sup_k ||dH/dk_alpha||_2 (eV/frac).

    Implements the Step-5 Wave D1 disjoint-neck block-spectral theorem:
      For each conjugate pair (R, -R) with H(-R) = H(R)^dagger:
        - Extract the compact active support subblock T_R = H(R)[rows, cols].
        - Compute exact spectral norm ||T_R||_2 via SVD when max(|rows|, |cols|) <= exact_block_svd_max_dim,
          else fall back to the rigorous Schur upper bound sqrt(||T_R||_1 * ||T_R||_inf).
        - If row and column supports are disjoint (rows ∩ cols = ∅, as across epitaxial supercell
          neck faces), then ||e^{i theta} T_R - e^{-i theta} T_R^dagger||_2 = ||T_R||_2 exactly
          (multiplier = 1.0 instead of 2.0), tightening the certified Weyl bound by ~3x.
    """
    lip = [0.0, 0.0, 0.0]
    seen: set[Tuple[int, int, int]] = set()
    for R_key, H_R in real_space_blocks.items():
        rx, ry, rz = int(R_key[0]), int(R_key[1]), int(R_key[2])
        if rx == 0 and ry == 0 and rz == 0:
            continue
        rk = (rx, ry, rz)
        nrk = (-rx, -ry, -rz)
        if rk in seen:
            continue
        csr = H_R.tocsr()
        if csr.nnz == 0:
            seen.add(rk)
            continue

        has_conj = nrk in real_space_blocks
        seen.add(rk)
        if has_conj:
            seen.add(nrk)

        coo = csr.tocoo()
        rows = np.unique(coo.row)
        cols = np.unique(coo.col)
        if max(rows.size, cols.size) <= int(exact_block_svd_max_dim):
            sub = csr[rows, :][:, cols].toarray()
            op_ub = float(np.linalg.svd(sub, compute_uv=False)[0])
        else:
            abs_m = abs(csr)
            n_inf = float(np.max(abs_m.sum(axis=1)))
            n_1 = float(np.max(abs_m.sum(axis=0)))
            op_ub = math.sqrt(n_1 * n_inf)

        if has_conj:
            # Verify whether H(-R) == H(R)^dagger and row/col supports are disjoint
            disjoint = (np.intersect1d(rows, cols).size == 0)
            conj_mat = real_space_blocks[nrk].tocsr()
            diff_conj = (conj_mat - csr.conj().T).tocsr()
            diff_conj.eliminate_zeros()
            is_exact_conj = (diff_conj.nnz == 0) or (float(np.max(np.abs(diff_conj.data))) <= 1e-11 * max(1.0, op_ub))
            mult = 1.0 if (disjoint and is_exact_conj) else 2.0
        else:
            mult = 1.0

        for ax, r_ax in enumerate((rx, ry, rz)):
            if r_ax != 0:
                lip[ax] += 2.0 * math.pi * abs(r_ax) * mult * op_ub
    return (lip[0], lip[1], lip[2])


def bracket_full_bz_band_edges(
    eval_edges_fn: Callable[[Tuple[float, float, float]], Tuple[float, float]],
    *,
    lipschitz_eV_per_frac: Tuple[float, float, float],
    active_axes: Tuple[bool, bool, bool] = (True, True, False),
    tol_eV: float = 1e-3,
    max_evals: int = 128,
    initial_subdivisions: int = 2,
) -> FullBZBracketResult:
    """Certified full-BZ branch-and-bound bracketing over [-0.5, 0.5)^d (zero wedge assumption).

    Parameters
    ----------
    eval_edges_fn : callable
        Given ``k_frac = (kx, ky, kz)``, returns ``(ev_vbm, ev_cbm)`` in eV with ``ev_cbm >= ev_vbm``.
    lipschitz_eV_per_frac : (Lx, Ly, Lz)
        Rigorous upper bound on ``sup_k ||dH/dk_alpha||_2`` (eV per fractional reciprocal unit).
        By Weyl's inequality, across a box of half-widths ``(hx, hy, hz)`` centered at ``k0``,
        each eigenvalue varies by at most ``Delta = sum_alpha L_alpha * h_alpha``, so:
          - direct gap lower bound in box: ``max(0.0, gap(k0) - 2.0 * Delta)``
          - VBM upper bound in box: ``ev_vbm(k0) + Delta``
          - CBM lower bound in box: ``ev_cbm(k0) - Delta``
    """
    lx, ly, lz = (float(lipschitz_eV_per_frac[0]), float(lipschitz_eV_per_frac[1]), float(lipschitz_eV_per_frac[2]))
    if any(not math.isfinite(v) or v < 0.0 for v in (lx, ly, lz)):
        raise ValueError(f"lipschitz_eV_per_frac must be finite and nonnegative, got {lipschitz_eV_per_frac!r}.")
    if tol_eV <= 0.0 or not math.isfinite(tol_eV):
        raise ValueError(f"tol_eV must be positive and finite, got {tol_eV!r}.")
    if max_evals < 1:
        raise ValueError(f"max_evals must be >= 1, got {max_evals}.")

    axes_idx = [ax for ax, flag in enumerate(active_axes) if flag]
    dims = len(axes_idx)
    if dims == 0:
        ev_v, ev_c = eval_edges_fn((0.0, 0.0, 0.0))
        gap = max(0.0, float(ev_c - ev_v))
        return FullBZBracketResult(
            dims=0,
            lipschitz_eV_per_frac=(lx, ly, lz),
            k_evals=1,
            best_gap_upper_eV=gap,
            global_gap_lower_bound_eV=gap,
            gap_bracket_half_width_eV=0.0,
            certified_within_tol=True,
            vbm_eV=float(ev_v),
            cbm_eV=float(ev_c),
            best_direct_k_frac=(0.0, 0.0, 0.0),
            vbm_k_frac=(0.0, 0.0, 0.0),
            cbm_k_frac=(0.0, 0.0, 0.0),
            indirect_gap_eV=gap,
            remaining_active_cells=0,
        )

    # Build initial uniform grid covering the FULL Brillouin zone [-0.5, 0.5)^dims
    n_sub = max(1, int(initial_subdivisions))
    hw_init = 0.5 / float(n_sub)
    centers_1d = [-0.5 + (2 * i + 1) * hw_init for i in range(n_sub)]

    def _cell_delta(hws: Tuple[float, float, float]) -> float:
        return lx * hws[0] + ly * hws[1] + lz * hws[2]

    # Each cell: (center_k3, hw3, ev_v, ev_c, gap, gap_lb)
    cells: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], float, float, float, float]] = []
    eval_count = 0
    best_gap = math.inf
    best_direct_k = (0.0, 0.0, 0.0)
    best_vbm = -math.inf
    best_vbm_k = (0.0, 0.0, 0.0)
    best_cbm = math.inf
    best_cbm_k = (0.0, 0.0, 0.0)

    def _eval_and_make_cell(k3: Tuple[float, float, float], hw3: Tuple[float, float, float]):
        nonlocal eval_count, best_gap, best_direct_k, best_vbm, best_vbm_k, best_cbm, best_cbm_k
        ev_v, ev_c = eval_edges_fn(k3)
        ev_v, ev_c = float(ev_v), float(ev_c)
        eval_count += 1
        gap = max(0.0, ev_c - ev_v)
        delta = _cell_delta(hw3)
        gap_lb = max(0.0, gap - 2.0 * delta)
        if gap < best_gap:
            best_gap = gap
            best_direct_k = k3
        if ev_v > best_vbm:
            best_vbm = ev_v
            best_vbm_k = k3
        if ev_c < best_cbm:
            best_cbm = ev_c
            best_cbm_k = k3
        return (k3, hw3, ev_v, ev_c, gap, gap_lb)

    # Enumerate initial full-BZ grid
    import itertools
    grid_lists = [centers_1d if active_axes[ax] else [0.0] for ax in range(3)]
    hw0 = (hw_init if active_axes[0] else 0.0, hw_init if active_axes[1] else 0.0, hw_init if active_axes[2] else 0.0)
    for k3 in itertools.product(*grid_lists):
        if eval_count >= max_evals:
            break
        cells.append(_eval_and_make_cell((float(k3[0]), float(k3[1]), float(k3[2])), hw0))

    # Branch-and-bound loop: pick cell with minimum guaranteed gap_lb (Wave S3 FunSearch rule)
    children_per_split = 2 ** dims
    pruned_min_lb = math.inf
    while cells and (eval_count + children_per_split) <= max_evals:
        # Prune cells whose guaranteed lower bound already exceeds best_gap - tol_eV,
        # while tracking the exact minimum lower bound across pruned cells so global_lb
        # remains a mathematically valid lower bound on the entire BZ.
        kept = []
        for c in cells:
            if c[5] < best_gap - tol_eV:
                kept.append(c)
            else:
                if c[5] < pruned_min_lb:
                    pruned_min_lb = c[5]
        cells = kept
        if not cells:
            break
        global_lb = min(pruned_min_lb, min(c[5] for c in cells))
        if (best_gap - global_lb) <= tol_eV:
            break
        # Select most promising cell (lowest gap_lb, tie-break by largest delta)
        pick_idx = min(range(len(cells)), key=lambda i: (cells[i][5], -_cell_delta(cells[i][1])))
        c_k3, c_hw3, _ev, _ec, _g, _lb = cells.pop(pick_idx)
        new_hw3 = (
            0.5 * c_hw3[0] if active_axes[0] else 0.0,
            0.5 * c_hw3[1] if active_axes[1] else 0.0,
            0.5 * c_hw3[2] if active_axes[2] else 0.0,
        )
        signs = [(-1.0, 1.0) if active_axes[ax] else (0.0,) for ax in range(3)]
        for s0, s1, s2 in itertools.product(*signs):
            nk3 = (c_k3[0] + s0 * new_hw3[0], c_k3[1] + s1 * new_hw3[1], c_k3[2] + s2 * new_hw3[2])
            cells.append(_eval_and_make_cell(nk3, new_hw3))

    cells_active = [c for c in cells if c[5] < best_gap]
    active_min_lb = min((c[5] for c in cells), default=math.inf)
    global_lb_final = min(pruned_min_lb, active_min_lb, best_gap)
    bracket_hw = max(0.0, 0.5 * (best_gap - global_lb_final))
    certified = (best_gap - global_lb_final) <= tol_eV

    return FullBZBracketResult(
        dims=dims,
        lipschitz_eV_per_frac=(lx, ly, lz),
        k_evals=eval_count,
        best_gap_upper_eV=round(best_gap, 8),
        global_gap_lower_bound_eV=round(global_lb_final, 8),
        gap_bracket_half_width_eV=round(bracket_hw, 8),
        certified_within_tol=certified,
        vbm_eV=round(best_vbm, 8),
        cbm_eV=round(best_cbm, 8),
        best_direct_k_frac=best_direct_k,
        vbm_k_frac=best_vbm_k,
        cbm_k_frac=best_cbm_k,
        indirect_gap_eV=round(float(best_cbm - best_vbm), 8),
        remaining_active_cells=len(cells_active),
    )


class AmortizedContactEdgeEvaluator:
    """Factors the interior block ``D - sigma I`` ONCE and evaluates band edges across arbitrary ``k`` via Woodbury.

    Designed for adaptive full-BZ branch-and-bound where new ``k`` points are discovered online:
    all interior multifrontal ``LDL^H`` work and ``V(sigma) = R^H (D - sigma I)^{-1} R`` are paid once.
    """

    def __init__(
        self,
        system: object,
        *,
        sigma_eV: float,
        k_nev: int = 8,
        tol: float = 1e-8,
        leaf_max_dofs: Optional[int] = None,
        factor_backend: str = "superlu",
    ) -> None:
        self.system = system
        self.sigma_eV = float(sigma_eV)
        self.k_nev = int(k_nev)
        self.tol = float(tol)
        self.factor_backend = str(factor_backend)
        nI = int(getattr(system, "interior_dim"))
        nB = int(getattr(system, "contact_dim"))
        self.nI = nI
        self.nB = nB
        self.N = int(getattr(system, "dimension"))
        self.I_idx = np.asarray(getattr(system, "I_indices"), dtype=np.int64)
        self.B_idx = np.asarray(getattr(system, "B_indices"), dtype=np.int64)
        self.R_csr = getattr(system, "R_csr")
        self.R_H_csr = getattr(system, "R_H_csr")
        self.assemble_H_BB = getattr(system, "assemble_H_BB")
        lmd = int(getattr(system, "leaf_max_dofs")) if leaf_max_dofs is None else int(leaf_max_dofs)

        self.ldl_D = None
        self.lu_D = None
        if nI > 0:
            if self.factor_backend == "superlu":
                D_sh = (getattr(system, "D_csr") - self.sigma_eV * sp.eye(nI, format="csc", dtype=np.complex128)).tocsc()
                self.lu_D = splu(D_sh)
                # Compute V(sigma) = R^H (D - sigma I)^{-1} R in memory-bounded column chunks
                R_csc = self.R_csr.tocsc()
                V = np.zeros((nB, nB), dtype=np.complex128)
                chunk = 64
                for c0 in range(0, nB, chunk):
                    c1 = min(nB, c0 + chunk)
                    rhs = R_csc[:, c0:c1].toarray()
                    sol = self.lu_D.solve(rhs)
                    V[:, c0:c1] = self.R_H_csr @ sol
                self.V_sigma = 0.5 * (V + V.conj().T)
            else:
                from kane3d.solvers.contact_slicing import SparseHermitianLDL

                self.ldl_D = SparseHermitianLDL(
                    getattr(system, "D_csr"),
                    shift_eV=self.sigma_eV,
                    coords=getattr(system, "coords_I"),
                    block_size=int(getattr(system, "local_dim")),
                    leaf_max_dofs=lmd,
                    coupling_R=self.R_csr,
                    keep_factors=True,
                )
                self.V_sigma = np.asarray(self.ldl_D.schur_V, dtype=np.complex128)
        else:
            self.V_sigma = np.zeros((nB, nB), dtype=np.complex128)

    def _solve_interior(self, v_I: np.ndarray) -> np.ndarray:
        if self.lu_D is not None:
            return self.lu_D.solve(v_I)
        assert self.ldl_D is not None
        return self.ldl_D.solve(v_I)

    def __call__(self, k_frac: Tuple[float, float, float]) -> Tuple[float, float]:
        nI, nB, N = self.nI, self.nB, self.N
        H_BB = np.asarray(self.assemble_H_BB(k_frac), dtype=np.complex128)
        S_k = H_BB - self.sigma_eV * np.eye(nB, dtype=np.complex128) - self.V_sigma
        S_k = 0.5 * (S_k + S_k.conj().T)
        lu_S, piv_S = sla.lu_factor(S_k)

        def _matvec(v_full: np.ndarray) -> np.ndarray:
            out = np.empty(N, dtype=np.complex128)
            v_B = v_full[self.B_idx]
            if nI > 0:
                v_I = v_full[self.I_idx]
                u_I = self._solve_interior(v_I)
                rhs_B = v_B - (self.R_H_csr @ u_I)
                x_B = sla.lu_solve((lu_S, piv_S), rhs_B)
                x_I = u_I - self._solve_interior(self.R_csr @ x_B)
                out[self.I_idx] = x_I
                out[self.B_idx] = x_B
            else:
                out[self.B_idx] = sla.lu_solve((lu_S, piv_S), v_B)
            return out

        op = LinearOperator((N, N), matvec=_matvec, dtype=np.complex128)
        mu, _ = eigsh(op, k=min(self.k_nev, N - 2), which="LM", tol=self.tol)
        evals = np.sort(self.sigma_eV + (1.0 / np.real(mu)))
        below = evals[evals <= self.sigma_eV]
        above = evals[evals > self.sigma_eV]
        if below.size == 0 or above.size == 0:
            raise RuntimeError(
                f"AmortizedContactEdgeEvaluator at k={k_frac} did not bracket sigma={self.sigma_eV}: evals={evals.tolist()}"
            )
        return (float(below[-1]), float(above[0]))
