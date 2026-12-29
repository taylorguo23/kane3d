"""Positive path decomposition for reciprocal energy-resolved dephasing.

Success means exiting at the opposite contact. The four classes record
which types of dephasing reservoir were visited. Interference is retained
inside each terminal-to-terminal propagator. These weights do not assign
classical trajectories, collision times, or microscopic valley changes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .probe_balance import solve_directed, Balance, _positive_pair
from .reciprocal import ReciprocalColumn, ScatteringRetry, _exclude_islands

PATH_CLASSES = ("direct", "symmetric_only", "shared_only", "both")
FAMILIES = ("symmetric", "shared")


@dataclass(frozen=True)
class ProbePaths:
    """Unnormalized weights at each sampled energy in input order.

    Weights have shape (E, 4), in PATH_CLASSES order. Visits have shape
    (E, 2) in FAMILIES order. Divide by the total to obtain a conditional
    mean number of visits per transmitted carrier. Immediate self-returns
    are omitted. The mean can greatly exceed one.
    """
    weights: np.ndarray
    visits: np.ndarray
    balance: float
    reversal: float
    sum_rule: float
    reciprocity: float
    positive_solves: int
    excluded_islands: int
    scattering_retries: tuple[ScatteringRetry, ...] = ()

    @property
    def transmission(self) -> np.ndarray:
        return self.weights.sum(axis=1)


def _dot(x, y):
    return np.sum(x*y, axis=-1)


def _solve(p, left, right, positive):
    if positive:
        pair = np.stack([_positive_pair(*row) for row in zip(p, left, right)])
        total = left+right+p.sum(axis=2)
        residual = total[:, :, None]*pair-p@pair-np.stack([left, right], axis=2)
        closure = abs(pair.sum(axis=2)-(total>0.))
        peak = float(np.max(abs(residual)))
        if not (np.isfinite(pair).all() and np.all(pair >= 0.) and
                np.max(closure) < 1.e-10 and peak < 1.e-10):
            raise ArithmeticError("Unresolved positive elimination")
        b = Balance(pair, peak, float(np.max(closure)), 0., len(p), 0)
    else:
        b = solve_directed(p, left, right)
    return b.occupations[:, :, 0], b.occupations[:, :, 1], b


def classify_probe_paths(table: np.ndarray, n: int) -> ProbePaths:
    """Partition a reciprocal transmission table for n dots per slice.

    Each slice has 2*n rows with the two types interleaved by dot. Both
    outer slices are contacts. Unused contact slots carry zero linewidth.
    Off-diagonal rates are symmetric in the reciprocal problem. Values that
    agree within roundoff are averaged before computing path probabilities.
    """
    t = np.asarray(table)
    if (not isinstance(n, (int, np.integer)) or n <= 0 or t.ndim != 3 or
            t.shape[0] == 0 or t.shape[1] != t.shape[2] or t.shape[1] < 4*n or
            t.shape[1] % (2*n) or t.dtype.kind not in "fiu" or
            not np.isfinite(t).all() or np.any(t < 0.)):
        raise ValueError("Need finite nonnegative reciprocal terminal tables")
    edge = 2*n
    # The contact self-blocks do not enter this calculation.
    t = np.array(t, dtype=float, copy=True)
    t[:, :edge, :edge] = t[:, -edge:, -edge:] = 0.
    d = np.arange(t.shape[1])
    t[:, d, d] = 0.
    rev = t.swapaxes(1, 2)
    reciprocity = float(np.max(abs(t-rev)))
    if reciprocity >= 1.e-10 or np.any((t == 0.) != (rev == 0.)):
        raise ValueError("Nonreciprocal terminal rates")
    t = .5*(t+rev)
    direct = t[:, :edge, -edge:].sum(axis=(1, 2))
    if t.shape[1] == 2*edge:
        values = np.zeros((len(t), 4))
        values[:, 0] = direct
        return ProbePaths(values, np.zeros((len(t), 2)), 0., 0., 0., reciprocity, 0, 0)
    islands = _exclude_islands(t, n)
    rows = t[:, edge:-edge]
    left = rows[:, :, :edge].sum(axis=-1)
    right = rows[:, :, -edge:].sum(axis=-1)
    p = rows[:, :, edge:-edge]
    weights, counts, delta, diff, invalid, balance, npositive = _partition(
        p, left, right, direct, False)
    # Complementarity can hold while a tiny success probability loses
    # relative accuracy, especially in the absorbing subproblems. Retry
    # flagged energies only, using positive elimination in all five solves.
    if invalid.any():
        alt = _partition(p[invalid], left[invalid], right[invalid], direct[invalid], True)
        if alt[4].any():
            raise ArithmeticError("Unresolved path weights or reservoir occupations")
        weights[invalid], counts[invalid], delta[invalid], diff[invalid] = alt[:4]
        balance = max(balance, alt[5])
        npositive += alt[6]
    return ProbePaths(weights, counts, balance, float(delta.max()), float(diff.max()), reciprocity,
                      npositive, islands)


def _partition(p, left, right, direct, positive):
    degree = left+right+p.sum(axis=2)
    u, v, b = _solve(p, left, right, positive)
    checks = [b]
    visits = []
    only, only_rev = [], []
    mixed = np.zeros(len(p))
    mixed_rev = np.zeros(len(p))
    for j in range(2):
        a, other = slice(j, None, 2), slice(1-j, None, 2)
        stay, cross = p[:, a, a], p[:, a, other]
        # Transitions out of this family terminate the restricted walk.
        # Preserve their contribution to the diagonal of the linear system.
        loss = cross.sum(axis=2)
        sa, sb = left[:, a], right[:, a]
        start, _, forward = _solve(stay, sa, sb+loss, positive)
        end, _, backward = _solve(stay, sb, sa+loss, positive)
        checks.extend((forward, backward))
        only.append(_dot(start, sb))
        only_rev.append(_dot(end, sa))
        # First change of family, then unrestricted continuation.
        mixed += _dot(start, (cross @ v[:, other, None])[..., 0])
        mixed_rev += _dot(end, (cross @ u[:, other, None])[..., 0])
        visits.append(_dot(degree[:, a]*u[:, a], v[:, a]))

    weights = np.column_stack([direct, *only, mixed])
    reverse = np.column_stack([direct, *only_rev, mixed_rev])
    counts = np.column_stack(visits)
    target = direct + _dot(left, v)
    expected = direct + _dot(right, u)
    diff = abs(weights.sum(axis=1)-target)
    diff = np.maximum(diff, abs(weights.sum(axis=1)-expected))
    delta = np.max(abs(weights-reverse), axis=1)
    limit = 1.e-20+1.e-8*target
    at_least_once = weights[:, 1:3]+mixed[:, None]
    invalid = (~np.isfinite(counts).all(axis=1) | ~np.isfinite(weights).all(axis=1)
               | ~np.isfinite(reverse).all(axis=1) | ~np.isfinite(diff)
               | (weights < 0.).any(axis=1) | (reverse < 0.).any(axis=1)
               | (diff > limit) | (delta > limit)
               | (counts+limit[:, None] < at_least_once).any(axis=1))
    balance = max(max(w.current_residual, w.complement_residual, w.occupation_violation)
                  for w in checks)
    return weights, counts, delta, diff, invalid, balance, sum(w.positive_solves for w in checks)


def column_probe_paths(column: ReciprocalColumn, energies_eV: np.ndarray,
                *, chunk_size: int = 32) -> ProbePaths:
    """Analyze the same matrices as ReciprocalColumn.spectrum."""
    e = np.asarray(energies_eV, dtype=float)
    if (e.ndim != 1 or not e.size or not np.isfinite(e).all()
            or not isinstance(chunk_size, int) or chunk_size < 1):
        raise ValueError("Require finite energies and a positive integer chunk size")
    rows = []
    retries: list[ScatteringRetry] = []
    for i in range(0, len(e), chunk_size):
        table, flux, reciprocity = column._blocks(e[i:i+chunk_size], retries=retries)
        if not (0. <= flux < 1.e-10 and 0. <= reciprocity < 1.e-10):
            raise ArithmeticError("Unresolved scattering balance")
        rows.append(classify_probe_paths(table, column.n))
    return ProbePaths(np.concatenate([x.weights for x in rows]),
                      np.concatenate([x.visits for x in rows]),
                      max(x.balance for x in rows), max(x.reversal for x in rows),
                      max(x.sum_rule for x in rows), max(x.reciprocity for x in rows),
                      sum(x.positive_solves for x in rows), sum(x.excluded_islands for x in rows),
                      tuple(retries))
