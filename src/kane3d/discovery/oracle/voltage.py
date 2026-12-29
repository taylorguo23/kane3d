"""Integrated Büttiker voltage probes at finite bias and common temperature.

The reference reservoir is subtracted *before* summation. This avoids
artificial imbalance of weak probes when both populations round to one.
The Jacobian is scaled per probe by its current window, and every iterate
stays between the two reservoir potentials.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from .conservation import balanced, quadrature, validate_blocks


@dataclass(frozen=True)
class VoltageSolution:
    potentials_eV: np.ndarray
    current_eV: float
    residual_eV: float
    relative_residual: float
    terminal_mismatch_eV: float
    conservation_defect: float
    iterations: int
    restart: str | None
    converged: bool
    reason: str | None


def _window(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Stable f(x - a) - f(x) where f(x) = 1 / (1 + exp(x))."""
    magnitude = -np.expm1(-np.abs(a))
    return magnitude * np.where(a >= 0, expit(a-x) * expit(x), -expit(-x) * expit(x-a))


def solve_voltage_probes(
    *, energies: np.ndarray, weights: np.ndarray, mu_left: float, mu_right: float,
    kt: float, initial: np.ndarray, from_left: np.ndarray, from_right: np.ndarray,
    to_left: np.ndarray, to_right: np.ndarray, between: np.ndarray, direct: np.ndarray,
    max_iterations: int = 64,
) -> VoltageSolution:
    """Solve zero integrated probe currents by damped, scaled Newton steps.

    Rows are receiving terminals, columns are injecting terminals. In a
    magnetic field individual transmissions can be asymmetric. Unitarity
    still guarantees equal total in- and out-coupling at every terminal.
    Only the current imbalance is integrated, in eV. The caller applies
    the spin factor and conductance quantum.
    """
    energies, weights = quadrature(energies, weights, kt, mu_left, mu_right, initial)
    blocks, incoming, defect = validate_blocks(dict(
        from_left=from_left, from_right=from_right, to_left=to_left, to_right=to_right,
        between=between, direct=direct), len(energies))
    from_left, from_right, to_left, to_right, between, direct = blocks.values()
    if np.shape(initial) != (incoming.shape[1],) or max_iterations < 1:
        raise ValueError("Invalid initial probe potentials or iteration limit")

    lo, hi = sorted((mu_left, mu_right))
    mu = np.clip(np.asarray(initial, dtype=float), lo, hi)
    x = (energies[:, None] - mu_right) / kt
    left = _window(x, np.asarray((mu_left - mu_right)/kt))
    available = (weights[:, None] * np.abs(left) * incoming).sum(axis=0)
    active = available > 0.
    scale = np.where(active, available, 1.)
    w = weights[:, None]

    def imbalance(potential):
        y = _window(x, (potential - mu_right)/kt)
        exchange = np.einsum("epq,eq->ep", between, y)
        net = (w * (incoming*y - exchange - from_left*left)).sum(axis=0)
        return net, y, float(np.max(np.abs(net / scale)))

    def window_initial():
        # First approximate the fractional occupation as energy independent.
        # Then, separately for each probe, invert its monotone integrated
        # current to obtain a Fermi potential. Only an initial guess changes.
        measure = w * np.abs(left)
        jac = np.diag(available) - np.einsum("e,epq->pq", measure.ravel(), between)
        jac /= scale[:, None]
        jac[~active] = np.eye(len(mu))[~active]
        rhs = np.sum(measure * from_left, axis=0) / scale
        try:
            fraction = np.linalg.solve(jac, rhs)
        except np.linalg.LinAlgError:
            return np.full_like(mu, .5 * (lo + hi))
        target = np.sign(mu_left - mu_right) * available * np.clip(fraction, 0., 1.)
        a, b = np.full_like(mu, lo), np.full_like(mu, hi)
        for _ in range(36):
            m = .5 * (a + b)
            value = np.sum(w * incoming * _window(x, (m - mu_right) / kt), axis=0)
            lower = value < target
            a[lower] = m[lower]
            b[~lower] = m[~lower]
        return .5 * (a + b)

    direct_current = float(weights @ (direct * left[:, 0]))

    def lead_currents(y):
        return (direct_current + float((w * (from_left*left - to_left*y)).sum()),
                direct_current + float((w * to_right * y).sum()))

    net, y, objective = imbalance(mu)
    reason = "iteration_limit"
    restart = None
    iteration = 0
    for iteration in range(max_iterations + 1):
        if objective < 5.e-11 and np.max(np.abs(net)) < 1.e-12:
            if balanced(*lead_currents(y)):
                reason = None
                break
        if iteration == max_iterations:
            break
        u = x - (mu - mu_right) / kt
        df = w * expit(-u) * expit(u) / kt
        jac = np.diag((incoming * df).sum(axis=0)) - np.einsum("epq,eq->pq", between, df)
        jac /= scale[:, None]
        jac[~active] = np.eye(len(mu))[~active]
        if not np.isfinite(jac).all():
            reason = "nonfinite_jacobian"
            break
        try:
            step = np.linalg.solve(jac, -net / scale)
        except np.linalg.LinAlgError:
            if restart is None:
                restart = "integrated_window"
                mu = window_initial()
                net, y, objective = imbalance(mu)
                continue
            reason = "singular_jacobian"
            break
        if not np.isfinite(step).all():
            reason = "nonfinite_step"
            break
        # Limit each component separately. A nearly isolated site should
        # not force a microscopic step on all the other potentials.
        cap = max(.25 * (hi - lo), 2. * kt)
        step = np.clip(step, -cap, cap)
        for backtrack in range(18):
            trial = np.clip(mu + (0.5**backtrack) * step, lo, hi)
            trial_net, trial_y, cost = imbalance(trial)
            if cost < objective:
                mu, net, y, objective = trial, trial_net, trial_y, cost
                break
        else:
            if restart is None:
                restart = "integrated_window"
                mu = window_initial()
                net, y, objective = imbalance(mu)
                continue
            if restart == "integrated_window":
                restart = "lower_reservoir"
                mu = np.full_like(mu, lo)
                net, y, objective = imbalance(mu)
                continue
            reason = "stalled_newton"
            break
    current_l, current_r = lead_currents(y)
    mismatch = abs(current_r - current_l)
    if not balanced(current_l, current_r):
        reason = "terminal_imbalance"
    if not np.isfinite([current_l, current_r, objective]).all():
        raise FloatingPointError("Nonfinite voltage-probe solution")
    return VoltageSolution(
        mu, current_r, float(np.max(np.abs(net))), objective, mismatch,
        defect, iteration, restart, reason is None, reason,
    )
