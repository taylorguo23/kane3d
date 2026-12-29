"""Adaptive thermal transport integrals in eV for the reciprocal column.

Embedded Gauss (7) and Kronrod (15) rules provide a refinement indicator,
not a certificate for an unresolved pole. Repeat with independent panel
boundaries, or compare against a uniform mesh, before quoting a ratio.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .comparator import (
    G0_CONDUCTANCE_SI, KB_EV_PER_K, _fermi_derivative_weight, _fermi_window_diff,
)
from .reciprocal import ReciprocalColumn, ScatteringRetry, Spectrum

# Positive abscissae ordered from the edge toward the origin.
_X = np.array([.9914553711208126, .9491079123427585, .8648644233597691,
               .7415311855993945, .5860872354676911, .4058451513773972,
               .2077849550078985, 0.0])
_W = np.array([.02293532201052922, .06309209262997855, .1047900103222502,
               .1406532597155259, .1690047266392679, .1903505780647854,
               .2044329400752989, .2094821410847278])
_G = np.array([0.0, .1294849661688697, 0.0, .2797053914892766, 0.0,
               .3818300505051189, 0.0, .4179591836734694])
_NODES = np.r_[-_X, _X[-2::-1]]
_WEIGHTS = np.r_[_W, _W[-2::-1]]
_EMBEDDED = np.r_[_G, _G[-2::-1]]


@dataclass(frozen=True, kw_only=True)
class ThermalSettings:
    """Controls in dimensionless kT units. Absolute tolerances are in G0."""

    rtol: float = 2.5e-4
    atol: float = 1.e-22
    tails_kT: float = 64.0
    near_panel_kT: float = 0.25
    far_panel_kT: float = 4.0
    max_evaluations: int = 48000
    chunk_size: int = 32

    def __post_init__(self) -> None:
        for key in ("rtol", "atol", "tails_kT", "near_panel_kT", "far_panel_kT"):
            value = getattr(self, key)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        for key in ("max_evaluations", "chunk_size"):
            if not isinstance(getattr(self, key), int) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")


@dataclass(frozen=True)
class ThermalResult:
    """Thermal window integral and finite-bias current for one fixed potential.

    The first moment uses -df/dE with the Hamiltonian held at its specified
    bias. At finite bias it need not equal dI/dV or the secant I/V.
    """

    conductance_G0: float
    secant_G0: float
    current_A: float
    current_density_A_cm2: float
    indicator_G0: tuple[float, float]
    tail_bound_G0: tuple[float, float]
    converged: bool
    evaluations: int
    refinements: int
    unitarity: float
    probe_balance: float
    occupation_violation: float
    reciprocity: float
    energy_eV: np.ndarray
    weights_eV: np.ndarray
    transmission: np.ndarray
    direct: np.ndarray
    contributions_G0: np.ndarray
    positive_eliminations: int = 0
    excluded_island_rows: int = 0
    scattering_retries: tuple[ScatteringRetry, ...] = ()


def _band_windows(column: ReciprocalColumn, kt: float) -> list[tuple[float, float]]:
    """Gershgorin enclosures of the closed sectors plus a thermal margin."""
    windows = []
    for h, v in column.bands:
        levels = np.diagonal(h, axis1=-2, axis2=-1)
        width = np.abs(h).sum(axis=-1) - np.abs(levels)
        width[1:] += np.abs(v).sum(axis=-2)
        width[:-1] += np.abs(v).sum(axis=-1)
        windows.append((float((levels - width).min()) - 2 * kt,
                        float((levels + width).max()) + 2 * kt))
    return windows


def _initial_edges(ef: float, bias: float, kt: float, windows: list[tuple[float, float]],
                   settings: ThermalSettings) -> np.ndarray:
    radius = abs(bias) / 2 + kt * settings.tails_kT
    a, b = ef - radius, ef + radius
    breaks = sorted({a, b, *(x for band in windows for x in band if a < x < b)})
    edges = [a]
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        near = any(u <= (lo + hi) / 2 <= v for u, v in windows)
        width = (settings.near_panel_kT if near else settings.far_panel_kT) * kt
        count = max(1, int(np.ceil((hi - lo) / width)))
        if 15 * (len(edges) - 1 + count) > settings.max_evaluations:
            raise ValueError("Initial mesh exceeds the thermal evaluation budget")
        edges.extend(np.linspace(lo, hi, count + 1)[1:])
    return np.asarray(edges)


def _integrate(
    evaluate: Callable[[np.ndarray], Spectrum], *, ef: float, bias: float,
    kt: float, spin: float, area: float, channels: int, edges: np.ndarray,
    settings: ThermalSettings,
) -> ThermalResult:
    """Refine panels that contribute most of the sum of absolute discrepancies."""
    # With T <= channels, both normalized integrals outside the chosen
    # domain are bounded by this quantity. The secant weight is the
    # average of derivative windows centered between the two reservoirs.
    ceiling = spin * channels
    bound = 2.0 * ceiling * np.exp(-settings.tails_kT)
    tail = (float(bound * np.exp(-abs(bias) / (2 * kt))), float(bound))
    defects = np.zeros(4)
    evaluations = 0
    positive_eliminations = 0
    excluded_island_rows = 0
    retries: list[ScatteringRetry] = []

    def panel_values(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal evaluations, positive_eliminations, excluded_island_rows
        radius = (b - a) / 2
        e = ((a + b)[:, None] / 2) + radius[:, None] * _NODES
        s = evaluate(e.ravel())
        positive_eliminations += s.positive_eliminations
        excluded_island_rows += s.excluded_island_rows
        retries.extend(s.scattering_retries)
        evaluations += e.size
        defects[:] = np.maximum(defects, [
            s.unitarity, s.probe_balance, s.occupation_violation, s.reciprocity,
        ])
        t = s.transmission.reshape(e.shape)
        if (not np.isfinite(t).all() or t.min() < -1.e-12 or t.max() > channels + 1.e-10
                or not np.isfinite(defects).all()):
            raise FloatingPointError("Transmission outside its physical domain")
        f0 = _fermi_derivative_weight(e, ef, kt)
        fv = (f0 if abs(bias) < 1.e-12 * kt else
              _fermi_window_diff(e, ef + bias / 2, ef - bias / 2, kt) / bias)
        y = spin * t[:, :, None] * np.stack((f0, fv), axis=-1)
        if not np.isfinite(y).all():
            raise FloatingPointError("Non-finite thermal integrand")
        w = radius[:, None] * _WEIGHTS
        values = w[:, :, None] * y
        delta = np.abs((radius[:, None, None] * (_WEIGHTS - _EMBEDDED)[None, :, None]
                        * y).sum(axis=1))
        return a, b, e, w, t, s.coherent.reshape(e.shape), values, delta

    panels = panel_values(edges[:-1], edges[1:])
    rounds = 0
    while True:
        a, b, e, w, t, coh, values, delta = panels
        result = values.sum(axis=(0, 1))
        tolerance = settings.atol + settings.rtol * np.abs(result)
        error = delta.sum(axis=0)
        converged = bool(np.all(error + tail <= tolerance))
        budget = (settings.max_evaluations - evaluations) // 30
        if converged or budget < 1 or np.any(np.asarray(tail) >= tolerance):
            break
        priorities = np.max(delta / tolerance[None, :], axis=1)
        order = np.argsort(-priorities, kind="stable")
        running = np.cumsum(priorities[order])
        count = int(np.searchsorted(running, 0.8 * running[-1])) + 1
        chosen = order[:min(count, budget)]
        keep = np.ones(len(a), dtype=bool)
        keep[chosen] = False
        mid = (a[chosen] + b[chosen]) / 2
        if np.any(mid <= a[chosen]) or np.any(mid >= b[chosen]):
            break
        children = panel_values(np.r_[a[chosen], mid], np.r_[mid, b[chosen]])
        panels = tuple(np.concatenate((old[keep], new)) for old, new in zip(panels, children))
        rounds += 1
    ids = np.argsort(e.ravel())
    current = float(result[1] * G0_CONDUCTANCE_SI * bias)
    return ThermalResult(
        float(result[0]), float(result[1]), current, current / area,
        (float(error[0]), float(error[1])), tail, converged, evaluations, rounds,
        *(float(x) for x in defects), e.ravel()[ids], w.ravel()[ids], t.ravel()[ids],
        coh.ravel()[ids], values.reshape(-1, 2)[ids],
        positive_eliminations, excluded_island_rows, tuple(retries),
    )


def integrate_reciprocal(config: Any, realization: dict[str, Any], *,
                         settings: ThermalSettings = ThermalSettings()) -> ThermalResult:
    """Integrate both observables with the same energy-resolved dephasing probes.

    Use only for the dephasing model, even when a different physical model
    (thermal voltage probes) is selected by the general comparator. The
    signed current is positive for positive applied voltage.
    """
    column = ReciprocalColumn(config, realization)
    ef, bias = float(config.fermi_energy_eV), float(config.bias_V)
    kt = KB_EV_PER_K * float(config.temperature_K)
    if not np.isfinite([ef, bias, kt]).all() or config.temperature_K < 1.0:
        raise ValueError("Need finite EF and bias, and a temperature of at least 1 K")
    area = column.n * (realization["micro"]["pitch_nm"] * 1.e-7)**2
    edges = _initial_edges(ef, bias, kt, _band_windows(column, kt), settings)
    return _integrate(
        lambda energies: column.spectrum(energies, chunk_size=settings.chunk_size),
        ef=ef, bias=bias, kt=kt, spin=float(realization["channel_spin_weight"]),
        area=area, channels=8 * column.n, edges=edges, settings=settings,
    )
