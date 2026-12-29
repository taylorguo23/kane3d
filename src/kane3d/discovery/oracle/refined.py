"""Resonance-guided energy integration for connected PbS and PbSe columns.

The frozen linewidths place panels only. All measured transmissions come
from the energy-dependent directional scattering calculation in comparator.
"""
from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
from scipy import linalg as la
from scipy.sparse.csgraph import connected_components

from . import comparator as comp
from ..schemas import ColumnDisorderConfig


class Rule(NamedTuple):
    order: int
    step: float
    offset: float
    factor: float
    background: float


# Frozen sequence from the energy example, pole_panels and measure_poles.
RULES = (
    Rule(6, 1.5, .5, 3.1, 2.3),
    Rule(8, .86, .35, 1.95, 1.8),
    Rule(10, .55, .63, 1.25, 1.15),
    Rule(12, .375, .5, .825, .72),
)
TAILS_KT = 40
DRIFT_LIMIT = 2.e-4
RESIDUAL_LIMIT = 1.e-10


def validate_config(cfg: ColumnDisorderConfig):
    """Reject unsupported inputs before assembling a potentially large column."""
    if cfg.material not in ("PbS", "PbSe"):
        raise ValueError("Refined transport requires eight-orbital PbS or PbSe")
    if (cfg.nx, cfg.ny) not in ((1, 1), (2, 2)) or not 3 <= cfg.lz <= 20:
        raise ValueError("Refined transport supports 1x1 or 2x2 columns with 3 <= lz <= 20")
    if cfg.temperature_K < 1. or not np.isfinite([cfg.temperature_K, cfg.bias_V, cfg.fermi_energy_eV]).all():
        raise ValueError("Refinement requires finite energies and temperature >= 1 K")


def modal(cfg: ColumnDisorderConfig, r: dict[str, Any]) -> dict[str, Any]:
    """Express the stored Hamiltonian in the local damping eigenbasis."""
    validate_config(cfg)
    if r["material"] != cfg.material or r["n_orb_dot"] != 8:
        raise ValueError("Refined transport requires the matching eight-orbital realization")
    length, perp, d = r["lz"], r["n_perp"], r["d_slice"]
    if r["is_monomer"] or r["gamma_lead_eV"] <= 0 or any(
        not np.any(v) for v in r["v_forward"]
    ):
        raise ValueError("Refined transport requires a connected column")
    temp = float(cfg.temperature_K)
    ctrl = r.get("valley_controls", comp.DEFAULT_VALLEY_CONTROLS)
    gamma = r["scattering"]["gamma_ph_eV"] * ctrl.probe_scale
    if not gamma > 0.:
        raise ValueError("Refined transport requires active interior probes")
    n = length * d
    h = la.block_diag(*r["h_slices"]).astype(complex)
    for i, v in enumerate(r["v_forward"]):
        left, right = slice(i*d, (i+1)*d), slice((i+1)*d, (i+2)*d)
        h[left, right], h[right, left] = v, r["v_backward"][i]
    if not np.max(abs(h - h.conj().T)) < 1.e-13:
        raise ValueError("Refinement requires a Hermitian column")
    kt = comp.KB_EV_PER_K * temp
    width = math.sqrt(gamma**2 + (1.5*kt)**2 + 1.e-8)
    fraction = ctrl.fraction(temp)
    basis = np.eye(n, dtype=complex)
    center, spread = np.zeros(n), np.full(n, np.inf)
    amplitudes, dots = [], []

    def contact(indices, linewidth, dot=None):
        row = np.zeros(n)
        row[indices] = linewidth
        amplitudes.append(row)
        if dot is not None:
            dots.append(dot)

    contact(r["lead_indices_left"], r["gamma_lead_eV"])
    contact(n - d + r["lead_indices_right"], r["gamma_lead_eV"])
    valley = la.block_diag(la.hadamard(4)/2, la.hadamard(4)/2)
    for j in range(perp, (length-1)*perp):
        idx = np.arange(8*j, 8*j+8)
        block = np.ix_(idx, idx)
        if not r["trap_active_mask"][j]:
            basis[block] = valley
            center[idx] = np.diag(valley.T @ h[block] @ valley).real
            spread[idx] = width
            contact(idx[[0, 4]], gamma*(1. - fraction), j)
            if gamma*fraction > 1.e-9:
                contact(idx, gamma*fraction, j)
        else:
            energy, vectors = np.linalg.eigh(h[block])
            basis[block] = vectors
            active = energy < 6.
            local = abs(energy - r["phi_dots_hamiltonian_V"][j]) < .20*r["micro"]["qp_gap_eV"]
            local &= not bool(r["surf_active_mask"][j])
            hop = max(1.e-4, r["micro"]["t_c_eV"], r["micro"]["t_v_eV"])
            cap = min(gamma, .18*hop*(temp/300.)**1.5)
            center[idx] = energy
            spread[idx] = np.where(local, math.sqrt(cap**2 + (1.2*kt)**2 + 1.e-8), width)
            contact(idx[active], np.where(local, cap, gamma)[active], j)
    if not la.norm(basis.conj().T @ basis - np.eye(n), ord=np.inf) < RESIDUAL_LIMIT:
        raise ArithmeticError("Nonunitary damping basis")
    return dict(H=basis.conj().T @ h @ basis, amps=np.array(amplitudes),
                center=center, spread=spread, dots=dots)


def envelope(m, e):
    return np.exp(-.5 * np.minimum(140., ((e-m["center"])/m["spread"])**2))


def full_inverse(m, e):
    """Independent dense reference for a single real energy, receiver by source."""
    amplitudes = m["amps"] * envelope(m, e)
    green = la.inv(np.diag(e + .5j*amplitudes.sum(axis=0)) - m["H"])
    transmission = amplitudes @ (abs(green)**2) @ amplitudes.T
    np.fill_diagonal(transmission, 0.)
    return transmission


def hints(m, lo, hi, kt, step=1.25, offset=.5):
    """Estimate complex poles by freezing linewidths once in each thermal bin."""
    h = m["H"]
    # Suppress roundoff in the connectivity graph only.
    count, labels = connected_components(abs(h) > 5.e-14, directed=False)
    total = m["amps"].sum(axis=0)
    edges = np.linspace(lo, hi, math.ceil((hi-lo)/(kt*step)) + 1)
    guesses = []
    for label in range(count):
        indices = np.flatnonzero(labels == label)
        block = h[np.ix_(indices, indices)]
        first, last = la.eigvalsh(block)[[0, -1]]
        for x, y in zip(edges[:-1], edges[1:], strict=True):
            if first > y or last < x:
                continue
            damping = (total * envelope(m, x + offset*(y-x)))[indices]
            poles = la.eigvals(block - .5j*np.diag(damping), check_finite=False)
            guesses.extend(z for z in poles if x <= z.real < y)
    return np.array(sorted(guesses, key=lambda z: z.real), dtype=complex)


def design(poles, lo, hi, kt, factor=2.5, bg=2.5, minimum=2.e-12):
    """Bisect panels until width is bounded by distance to the closest pole."""
    if not (hi > lo and kt > 0 and factor > 0 and bg > 0 and minimum > 0):
        raise ValueError("Invalid refinement interval or panel parameters")
    real, width = poles.real, np.maximum(-poles.imag, minimum)
    cuts = np.linspace(lo, hi, max(1, math.ceil((hi-lo)/(bg*kt))) + 1)
    cells = list(zip(cuts[:-1], cuts[1:], strict=True))
    final = []
    while cells:
        a, b = cells.pop()
        distance = np.maximum(0., np.maximum(a-real, real-b))
        scale = math.sqrt(np.min(distance**2 + width**2, initial=np.inf))
        if b-a > factor*scale:
            mid = (a+b)/2
            cells.extend([(a, mid), (mid, b)])
        else:
            final.append((a, b))
        if len(cells) + len(final) >= 50000:
            raise ArithmeticError("Refinement exceeded the panel limit")
    return np.array(sorted(final))


def validate_weights(energies, weights):
    """Validate arbitrary paired energy and integration vectors in eV."""
    e, w = np.asarray(energies), np.asarray(weights)
    if (e.ndim != 1 or not e.size or w.shape != e.shape
            or e.dtype.kind not in "fui" or w.dtype.kind not in "fui"
            or not np.isfinite(e).all() or not np.isfinite(w).all()
            or np.any(e[1:] <= e[:-1]) or np.any(w <= 0.)):
        raise ValueError("Expected increasing finite energies and matching positive finite weights")
    return e.astype(float, copy=False), w.astype(float, copy=False)


def quadrature(cells, order):
    """Return sorted Gauss–Legendre nodes and weights in eV with moment checks."""
    cells = np.asarray(cells, dtype=float)
    if (cells.ndim != 2 or cells.shape[1] != 2 or not len(cells)
            or not np.isfinite(cells).all() or np.any(cells[:, 1] <= cells[:, 0])
            or not np.array_equal(cells[:-1, 1], cells[1:, 0])):
        raise ValueError("Expected contiguous increasing refinement panels")
    u, w = np.polynomial.legendre.leggauss(order)
    half = .5 * (cells[:, 1] - cells[:, 0])
    nodes = (cells.mean(axis=1)[:, None] + np.outer(half, u)).ravel()
    weights = np.outer(half, w).ravel()
    validate_weights(nodes, weights)
    lo, hi = cells[0, 0], cells[-1, 1]
    x = 2.*(nodes-lo)/(hi-lo) - 1.
    for power in range(min(4, 2*order)):
        expected = 0. if power % 2 else 1./(power+1)
        if abs((weights @ (x**power))/(hi-lo) - expected) > 2.e-12:
            raise ArithmeticError("Gauss quadrature failed span or polynomial moment check")
    return nodes, weights


_DIRECTIONAL_KEYS = ("direct", "from_left", "from_right", "to_left", "to_right", "between")


def table(cfg, r, e, chunk=40, *, diagnostics=False):
    """Collect directional probabilities in bounded RGF batches, retaining probe order."""
    e = np.asarray(e, dtype=float)
    if e.ndim != 1 or not e.size or not np.isfinite(e).all() or np.any(np.diff(e) <= 0):
        raise ValueError("Expected finite increasing energies")
    if not isinstance(chunk, int) or chunk <= 0:
        raise ValueError("Expected a positive integer batch size")
    keys = _DIRECTIONAL_KEYS + (("coherent_fano", "ldos") if diagnostics else ())
    rows = {}
    flux = 0.
    for start in range(0, len(e), chunk):
        sl = slice(start, start + chunk)
        row = comp._solve_oracle_q_cbr_transport(cfg, r, e[sl], terminal_table_only=True)
        if "between" not in row:
            raise ValueError("Refinement requires connected, active interior probes")
        if not rows:
            ids, channels = row["dot_index"], row["probe_channels"]
            if 8*len(e)*len(ids)**2 > 512*2**20:
                raise MemoryError("Refined probe table exceeds 512 MiB")
            rows = {k: np.empty((len(e), *row[k].shape[1:])) for k in keys}
        if ids != row["dot_index"] or channels != row["probe_channels"]:
            raise ArithmeticError("Probe ordering changed between energy batches")
        if not 0. <= row["unitarity"] < RESIDUAL_LIMIT:
            raise ArithmeticError("Refined scattering flux failed the 1e-10 gate")
        flux = max(flux, row["unitarity"])
        for key, target in rows.items():
            if not np.isfinite(row[key]).all():
                raise FloatingPointError(f"Nonfinite refined {key} table")
            target[sl] = row[key]
    return rows, np.array(ids), flux


def rule_grid(m, cfg, rule):
    """Apply one frozen rule independently, including fresh linewidth hints."""
    kt = comp.KB_EV_PER_K * cfg.temperature_K
    half = abs(cfg.bias_V)/2 + TAILS_KT*kt
    lo, hi = cfg.fermi_energy_eV - half, cfg.fermi_energy_eV + half
    poles = hints(m, lo, hi, kt, rule.step, rule.offset)
    if not len(poles):
        raise ArithmeticError("No resonance hints in the 40 kT integration window")
    cells = design(poles, lo, hi, kt, rule.factor, rule.background)
    e, w = quadrature(cells, rule.order)
    return e, w, len(cells), len(poles)


def solve(cfg, realization):
    """Return a converged transport result and its audit, or fail explicitly."""
    m = modal(cfg, realization)
    history = []
    for rule in RULES:
        e, w, panels, n_hints = rule_grid(m, cfg, rule)
        result = comp._solve_oracle_q_cbr_transport(cfg, realization, e, weights_eV=w)
        model = result["current_probe_model"]
        if result["voltage_probe_fallback"] is not None or model not in (
            "integrated_voltage_probes", "energy_resolved_dephasing"
        ):
            raise ArithmeticError("Refined transport cannot fall back to another probe model")
        if history and history[-1]["model"] != model:
            raise ArithmeticError("Probe model changed during refinement")
        residuals = {
            "flux": result["unitarity_residual"],
            "probe": result["buttiker_probe_current_residual"],
            "terminal": result["terminal_residual"],
            "conservation": result["conservation_defect"],
        }
        if model == "integrated_voltage_probes":
            residuals.update(
                integrated_eV=result["integrated_probe_residual_eV"],
                relative=result["voltage_probe_relative_residual"],
                terminal_eV=result["voltage_probe_terminal_mismatch_eV"],
                voltage_conservation=result["voltage_probe_conservation_defect"],
            )
        if any(x is None or not 0. <= x < RESIDUAL_LIMIT for x in residuals.values()):
            raise ArithmeticError(f"Refined transport failed conservation checks {residuals}")
        g = result["conductance_G0"]
        if not (math.isfinite(g) and g > 0.):
            raise ArithmeticError("Relative conductance drift requires positive finite conductance")
        drift = abs(history[-1]["conductance_G0"]/g - 1.) if history else None
        history.append(dict(
            **rule._asdict(), nodes=len(e), panels=panels, hints=n_hints, model=model,
            conductance_G0=g, drift=drift, residuals=residuals,
            rule_sha256=comp.array_digest(e, w),
        ))
        if drift is not None and drift < DRIFT_LIMIT:
            return result, e, history
    raise ArithmeticError("Refinement exhausted all rules without relative conductance drift < 2e-4")
