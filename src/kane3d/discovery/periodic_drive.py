"""Circular drive at the eight inversion-invariant momenta of a four-band model.

These are local spectral diagnostics. No driven-band invariant or minimum
over the full Brillouin zone can be inferred here.
"""
from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np


# Energies in eV. The binary labels are components of k in units of pi.
M0, T, V = .035, .028, .036
CORNERS = tuple(product((0, 1), repeat=3))


def masses(amplitude: float) -> np.ndarray:
    """The historical polynomial dressing acts on x,y only."""
    j = 1. - amplitude**2 / 4 + amplitude**4 / 64
    cx, cy, cz = (1. - 2. * np.asarray(CORNERS)).T
    return M0 + 2 * T * (3 - j * (cx + cy) - cz)


def _rotating_pairs(mass: np.ndarray, photon: float, coupling: float) -> np.ndarray:
    """Eigenvalues for spin +/- and the two branches, modulo photon energy.

    With exp(+in wt), the upper orbital in sector n couples to the lower
    orbital in sector n+s. Choose n=0 once per spin. The opposite helicity
    interchanges the roles of the spins without changing this spectrum.
    """
    shift = photon * np.array([.5, -.5])
    split = np.hypot(mass[..., None] - shift, coupling)
    return shift[:, None] + split[..., None] * np.array([-1., 1.])


def _sambe(mass: np.ndarray, photon: float, coupling: float, cutoff: int) -> np.ndarray:
    """Full harmonic matrix in increasing n, then spin, then orbital order."""
    z = np.diag([1., -1.])
    x = np.array([[0., 1.], [1., 0.]])
    y = np.array([[0., -1j], [1j, 0.]])
    harmonic = .5 * coupling * (np.kron(z, x) - 1j * np.kron(np.eye(2), y))
    n = np.arange(-cutoff, cutoff + 1)
    diagonal = np.kron(np.diag(n * photon), np.eye(4))
    hopping = np.kron(np.eye(n.size, k=-1), harmonic)
    static = np.kron(np.eye(2 * n.size), z)
    return (diagonal + hopping + hopping.conj().T) + mass[..., None, None] * static


def _all_replicas(mass: np.ndarray, photon: float, coupling: float, cutoff: int) -> np.ndarray:
    """Every complete pair and the four artificial unpaired states at truncation."""
    pairs = _rotating_pairs(mass, photon, coupling)
    n = np.arange(-cutoff, cutoff)
    up = pairs[..., 0, :, None] + n * photon
    down = pairs[..., 1, :, None] + (n + 1) * photon
    ends = mass[..., None] * np.array([1, -1, 1, -1]) + cutoff * photon * np.array([1, -1, -1, 1])
    return np.sort(np.concatenate((up.reshape(*mass.shape, -1),
                                   down.reshape(*mass.shape, -1), ends), axis=-1))


def local_spectrum(photon: float, amplitude: float) -> dict[str, Any]:
    """Fold one representative of each physical branch into [-hw/2, hw/2)."""
    if not (np.isfinite(photon) and photon > 0 and np.isfinite(amplitude) and 0 <= amplitude <= 1):
        raise ValueError("Expected a positive photon energy and amplitude in [0, 1]")
    m = masses(amplitude)
    bands = _rotating_pairs(m, photon, V * amplitude)
    folded = np.remainder(bands + photon * .5, photon) - photon * .5
    levels = np.sort(folded.reshape(len(CORNERS), 4), axis=1)
    # The four branches at each corner occur in opposite quasienergy pairs.
    gaps0 = 2 * np.min(abs(levels), axis=1)
    gaps_pi = np.maximum(0., photon - 2 * np.max(abs(levels), axis=1))
    return {
        "drive_photon_eV": float(photon),
        "floquet_A0": float(amplitude),
        "drive_off": bool(amplitude == 0.),
        "ordinary_time_reversal": bool(amplitude == 0.),
        "sampled_zero_gap_eV": float(gaps0.min()),
        "sampled_pi_gap_eV": float(gaps_pi.min()),
        "mass_eV": m.tolist(),
        "quasienergies_eV": levels.tolist(),
    }


def evaluate_grid(*, xp: Any, smoke: bool) -> dict[str, Any]:
    """Validate the finite harmonic matrix against its complete exact spectrum."""
    cutoff = 2 if smoke else 4
    count = 5 if smoke else 12
    points = []
    max_error = 0.
    max_herm = 0.
    for hw in np.linspace(.14, .34, count):
        mats = []
        spectra = []
        for amplitude in np.linspace(0., .95, count):
            points.append(local_spectrum(float(hw), float(amplitude)))
            m = masses(float(amplitude))
            g = V * amplitude
            mats.append(_sambe(m, hw, g, cutoff))
            spectra.append(_all_replicas(m, hw, g, cutoff))
        matrix = xp.asarray(np.concatenate(mats), dtype=xp.complex128)
        eigen = xp.linalg.eigvalsh(matrix)
        delta = float(xp.max(xp.abs(eigen - xp.asarray(np.concatenate(spectra)))))
        herm = float(xp.max(xp.abs(matrix - matrix.swapaxes(-1, -2).conj())))
        if not (delta < 1.e-11 and herm < 1.e-13):
            raise ArithmeticError("Harmonic matrix failed the rotating-frame or Hermiticity check")
        max_error, max_herm = max(max_error, delta), max(max_herm, herm)
    # At zero drive the occupied Kramers pair has parity -sign(m).
    # This statement uses the unfurled static Hamiltonian, even at resonances.
    parity = (-np.sign(masses(0.))).astype(int)
    return {
        "schema": "kane3d.local-floquet.v2",
        "question_id": "Q5_floquet_topological_switching",
        "scope": "Local spectra of a first-harmonic model. Bulk gap and driven topology untested.",
        "driven_topology": "not_evaluated",
        "static_reference": {"occupied_pair_parities": parity.tolist(),
                             "strong_index_nu0": int(np.prod(parity) < 0),
                             "unfolded_minimum_gap_eV": float(2 * masses(0.).min())},
        "momenta_in_pi": [list(k) for k in CORNERS],
        "floquet_harmonics": 2 * cutoff + 1,
        "backend": "numpy" if xp is np else "cupy",
        "max_hermiticity_residual": max_herm,
        "hermiticity_gate_passed": max_herm < 1.e-13,
        "spectrum_gate_passed": max_error < 1.e-11,
        "max_sambe_spectrum_error_eV": max_error,
        "n_phase_points": len(points),
        "n_drive_off_controls": count,
        "phase_diagram": points,
    }
