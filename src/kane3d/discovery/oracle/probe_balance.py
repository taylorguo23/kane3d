"""Energy-resolved floating-terminal probabilities for directed contacts.

Rows index receiving terminals. A probe with no path from either lead has
no determined occupation and must be treated separately from a grounded
one. Positive elimination needs no reciprocity or equipotential grouping.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Balance:
    occupations: np.ndarray
    current_residual: float
    complement_residual: float
    occupation_violation: float
    positive_solves: int
    excluded_islands: int


def _positive_pair(p: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Eliminate probes by substituting positive weights, including both leads.

    At each pivot discard induced self-returns and reconstruct the diagonal
    from the surviving rates. This avoids subtraction of nearly equal terms
    even when an internal link dominates the contact rates by many decades.
    """
    count = len(left)
    weights = np.column_stack((p, left, right)).astype(np.float64, copy=False)
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Probe couplings must be finite and nonnegative")
    np.fill_diagonal(weights[:, :count], 0.)
    active = np.any(weights > 0., axis=1)
    for i in range(count):
        if not active[i]:
            continue
        tail = weights[i, i+1:]
        total = tail.sum()
        if not total > 0.:
            raise np.linalg.LinAlgError("Floating probe cluster")
        tail /= total
        weights[i+1:, i+1:] += weights[i+1:, i, None] * tail
    occ = np.zeros((count+2, 2))
    occ[-2:] = np.eye(2)
    for i in range(count-1, -1, -1):
        if active[i]:
            pair = weights[i, i+1:] @ occ[i+1:]
            if not pair.sum() > 0.:
                raise np.linalg.LinAlgError("Probe disconnected from both leads")
            occ[i] = pair / pair.sum()
    return occ[:-2]


def positive_left(p: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return _positive_pair(p, left, right)[:, 0]


def solve_directed(p: np.ndarray, left: np.ndarray, right: np.ndarray) -> Balance:
    """Solve both Dirichlet problems, testing currents AND complementarity.

    p[e,i,j] is transmission to probe i from probe j at energy e. Its
    diagonal is zero. Each entry of left and right is a rate *from* a lead.
    The calculation of output current needs a separate rate *into* the
    receiving lead when time reversal is broken.
    """
    p, left, right = (np.asarray(v, dtype=np.float64) for v in (p, left, right))
    if (p.ndim != 3 or left.shape != right.shape or p.shape[:2] != left.shape
            or p.shape[1] != p.shape[2] or not p.size):
        raise ValueError("Expected a batch of square probe blocks and two lead columns")
    if (any(not np.isfinite(v).all() or np.any(v < 0) for v in (p, left, right))
            or np.any(np.diagonal(p, axis1=1, axis2=2))):
        raise ValueError("Probe rates must be finite, nonnegative and free of self-returns")
    active = (left + right > 0.)
    total = left + right + p.sum(axis=2)
    if np.any((total > 0.) & ~active):
        for _ in range(p.shape[1]):
            new = active | np.any((p > 0.) & active[:, None, :], axis=2)
            if np.array_equal(new, active):
                break
            active = new
    # A floating component can be removed only when it cannot feed a
    # grounded component. Directed flow out of a source-free island would
    # violate scattering balance, so reject such a terminal table.
    excluded = int(np.sum((total > 0.) & ~active))
    if np.any(~active):
        if np.any((p > 0.) & active[:, :, None] & ~active[:, None, :]):
            raise np.linalg.LinAlgError("Floating probe feeds an active probe")
        if excluded:
            p = np.where(active[:, :, None], p, 0.)
            total = np.where(active, total, 0.)
    scale = np.where(active, total, 1.)
    mat = -p / scale[:, :, None]
    idx = np.arange(p.shape[1])
    mat[:, idx, idx] = 1.
    sources = np.stack((left, right), axis=2)
    rhs = sources / scale[:, :, None]
    try:
        result = np.linalg.solve(mat, rhs)
    except np.linalg.LinAlgError:
        # Only one energy may be singular in working precision.
        result = np.full_like(rhs, np.nan)
        for i in range(len(p)):
            try:
                result[i] = np.linalg.solve(mat[i], rhs[i])
            except np.linalg.LinAlgError:
                pass

    def defects(prob):
        with np.errstate(invalid="ignore", over="ignore"):
            balance = np.abs(total[:, :, None] * prob - p @ prob - sources)
            closure = np.abs(prob.sum(axis=2) - active)
            bounds = np.maximum(-prob, prob - 1.)
        return balance.max(axis=(1, 2)), closure.max(axis=1), bounds.max(axis=(1, 2))

    current, complement, violation = defects(result)
    good = ((current < 1.e-11) & (complement <= 1.e-11) & (violation <= 1.e-13)
            & np.isfinite(result).all(axis=(1, 2)))
    indices = np.flatnonzero(~good)
    if indices.size:
        for i in indices:
            result[i] = _positive_pair(p[i], left[i], right[i])
        current, complement, violation = defects(result)
    if not np.isfinite(result).all() or not np.all((current < 1.e-10) & (complement < 1.e-10)
                                                    & (violation < 1.e-10)):
        raise ArithmeticError("Unresolved floating-probe balance")
    return Balance(result, float(current.max()), float(complement.max()),
                   max(0., float(violation.max())), int(indices.size), excluded)
