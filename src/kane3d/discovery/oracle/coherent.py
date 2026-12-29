"""An independent thermal reference for coherent wide-band columns.

Two adaptive real grids can miss the same narrow resonance. In the absence
of internal reservoirs the retarded matrix is H - i Gamma/2, independent of
energy. Its poles permit direct evaluation of the thermal integrals. The
implementation rejects ill-conditioned eigensystems and estimates that
are dominated by cancellation. It cannot validate dephasing probes by
setting their linewidths to zero after the Green function has been built.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
from scipy import linalg, special

from .comparator import KB_EV_PER_K
from .reciprocal import ReciprocalColumn


@dataclass(frozen=True)
class CoherentReference:
    """Two independent integrals in G0 and numerical diagnostics."""
    conductance_G0: float
    secant_G0: float
    roundoff_estimate_G0: tuple[float, float]
    eigen_residual_eV: float
    inverse_error: float
    min_halfwidth_eV: float | None
    max_mode_condition: float


def _thermal_kernels(p: np.ndarray, mu: float, kt: float, bias: float) -> np.ndarray:
    """Integrate 1/(E-p) over the two reservoir kernels for Im p < 0.

    The Fourier transform of -df/dE yields a trigamma series at
    z = 1/2 + i(p-mu)/(2*pi*kT). Averaging over the bias gives the
    digamma difference. Both have units of inverse eV.
    """
    if kt <= 0. or np.any(p.imag >= 0.):
        raise ValueError("Positive temperature and lower-half-plane poles required")
    scale = -1j / (2. * np.pi * kt)
    z = .5 - (p - mu) * scale

    def derivative(t: np.ndarray) -> np.ndarray:
        # Euler-Maclaurin after 24 exact terms, through Bernoulli B10.
        v = 1. / (t + 24.)
        t2 = v * v
        series = v + .5*t2 + v*t2*(1./6 + t2*(-1./30 + t2*(
            1./42 + t2*(-1./30 + t2*5./66))))
        for j in range(23, -1, -1):
            series += 1. / (t + j)**2
        return scale * series

    offset = .5 * bias * scale
    linear = derivative(z)
    if bias == 0.:
        finite = linear
    elif abs(bias) < .1 * kt:
        # Avoid a subtraction of almost equal complex digamma values.
        x, w = special.roots_legendre(8)
        finite = sum(.5 * wi * derivative(z + xi * offset) for xi, wi in zip(x, w))
    else:
        finite = (special.digamma(z + offset) - special.digamma(z - offset)) / bias
    return np.column_stack((linear, finite))


def _poles(h: np.ndarray, v: np.ndarray, gamma: float):
    """Return lower poles and transmission residues in one band.

    The full contact-to-contact amplitude contains all modal interference
    terms. A sum of independent positive Lorentzians would drop them.
    """
    nz, width, _ = h.shape
    n = nz * width
    mat = linalg.block_diag(*h).astype(np.complex128)
    for i, hop in enumerate(v):
        j = (i+1) * width
        mat[j-width:j, j:j+width] = hop
        mat[j:j+width, j-width:j] = hop.conj().T
    contacts = np.r_[:width, n-width:n]
    mid = float(mat.diagonal().real.mean())
    mat[np.diag_indices(n)] -= mid
    mat[contacts, contacts] -= .5j * gamma
    val, right = linalg.eig(mat)
    left = linalg.inv(right)
    norm2 = np.sum(np.abs(right)**2, axis=0)
    # For a right eigenvector the imaginary part is determined exactly by
    # the lead projection. Using this positive expression avoids spurious
    # gain from tiny positive imaginary parts returned by the eigensolver.
    half = .5 * gamma * np.sum(abs(right[contacts])**2, axis=0) / norm2
    poles = val.real - 1j * half
    error = float(np.max(np.linalg.norm(mat @ right - right*poles, axis=0)))
    inverse = float(np.max(abs(left @ right - np.eye(n))))
    condition = float(np.sqrt(norm2 * np.sum(abs(left)**2, axis=1)).max())
    if error >= 1.e-11 or inverse >= 1.e-10 or condition >= 1.e6:
        raise ArithmeticError("Ill-conditioned modal expansion")
    # C[j] contains the residue of sqrt(Gamma_R) G sqrt(Gamma_L).
    amp = (gamma * right[-width:].T[:, :, None] * left[:, None, :width]).reshape(n, -1)
    active = half > 0.
    if np.any(amp[~active] != 0.):
        raise ArithmeticError("Finite residue at zero linewidth")
    poles = poles[active] + mid
    amp = amp[active]
    # The coefficient at the lower pole is the residue of the analytic
    # continuation of the product of retarded and advanced amplitudes.
    lower = ((amp @ amp.conj().T) / (poles[:, None] - poles.conj()[None, :])).sum(axis=1)
    return poles, lower, error, inverse, condition


def integrate_coherent(config: Any, realization: dict[str, Any]) -> CoherentReference:
    """Compute the two thermal integrals for an intact, unprobed column.

    Applies only to the reciprocal two-band model with equal full-rank
    contacts. The caller must check the reported roundoff against the
    tolerance of the application. For an audited result, use audit_column.
    """
    column = ReciprocalColumn(config, realization)
    if column.gamma and column.lz > 2:
        raise ValueError("A pole check requires an energy-independent two-terminal model")
    if (config.temperature_K < 1 or not np.isfinite(
            [config.fermi_energy_eV, config.bias_V, config.temperature_K]).all()):
        raise ValueError("Invalid thermal parameters")
    kt = KB_EV_PER_K * config.temperature_K
    h, v = (np.asarray(realization[key]) for key in ("h_slices", "v_forward"))
    first = np.arange(h.shape[1]) % 8 < 4
    pieces = []
    errors, inverses, conditions, widths = [], [], [], []
    for band in (first, ~first):
        poles, lower, err, inv, cond = _poles(h[:, band][:, :, band],
                                             v[:, band][:, :, band], column.lead)
        kernel = _thermal_kernels(poles, config.fermi_energy_eV, kt, config.bias_V)
        # The contribution from the upper poles is the complex conjugate.
        pieces.append(2. * (lower[:, None]*kernel).real)
        errors.append(err)
        inverses.append(inv)
        conditions.append(cond)
        widths.extend(-poles.imag)
    terms = float(realization["channel_spin_weight"]) * np.vstack(pieces)
    if not np.isfinite(terms).all():
        raise ArithmeticError("Non-finite thermal reference")
    values = [math.fsum(t) for t in terms.T]
    # Cancellation warning only. It does not certify the eigenvalues.
    noise = 64. * np.finfo(float).eps * np.abs(terms).sum(axis=0)
    return CoherentReference(*values, tuple(map(float, noise)), max(errors), max(inverses),
                             float(min(widths)) if widths else None, max(conditions))


def audit_coherent(config: Any, realization: dict[str, Any], thermal: Any,
                   *, atol: float, rtol: float) -> dict[str, Any]:
    """Veto an unresolved mesh while retaining the actual sampled spectrum."""
    try:
        res = integrate_coherent(config, realization)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return {"passed": False, "reason": str(exc)}
    reference = np.array([res.conductance_G0, res.secant_G0])
    delta = np.abs(reference - [thermal.conductance_G0, thermal.secant_G0])
    allowed = atol + rtol * abs(reference)
    resolved = bool(np.all(reference >= 0.) and np.all(res.roundoff_estimate_G0 <= allowed))
    agreement = bool(np.all(delta <= allowed))
    return {**asdict(res), "differences_G0": delta.tolist(), "resolved": resolved,
            "agrees_with_mesh": agreement, "passed": resolved and agreement}
