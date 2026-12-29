"""Opt-in local optical phonon Fock SCBA for an undressed two-contact chain.

Energies and linewidths use eV. Spin multiplicity is external. Currents
including energy and heat are signed into the electronic device. There
are no virtual reservoirs, Hartree shift or imaginary regulator. See
examples/phonon/README.md for the population representation and limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import constants, fft
from scipy.special import expit

G_SINGLE = constants.e**2 / constants.h  # A per eV integrated, one spin


@dataclass(frozen=True)
class Column:
    """Bare Hermitian nearest-neighbour H and two wide-band end linewidths.

    The caller must supply H before any phenomenological dressing or
    narrowing. This cannot be inferred from matrix entries alone.
    """

    H: np.ndarray
    leads: np.ndarray
    mu_eV: float
    kT_eV: float
    bias_V: float
    lo_eV: float
    orbitals: int
    spin: int = 2

    def __post_init__(self):
        h, w = np.asarray(self.H), np.asarray(self.leads)
        b = self.orbitals
        if not isinstance(b, int) or b < 1 or h.ndim != 2 or h.shape[0] % b:
            raise ValueError("Specify a positive integer number of orbitals per dot")
        d = len(h)
        i = np.arange(d) // b
        if (d < 1 or h.shape != (d, d) or not np.isfinite(h).all()
                or not np.allclose(h, h.conj().T, atol=1e-14, rtol=0)
                or np.any(h[np.abs(i[:, None] - i) > 1])):
            raise ValueError("H must be Hermitian and block tridiagonal")
        if (w.shape != (2, d) or not np.isrealobj(w) or not np.isfinite(w).all()
                or np.any(w < 0) or np.any(w.sum(axis=1) == 0)
                or np.any(w[0, b:]) or np.any(w[1, :-b])):
            raise ValueError("Require two physical end contacts only")
        if (not np.isfinite([self.mu_eV, self.kT_eV, self.bias_V, self.lo_eV]).all()
                or min(self.kT_eV, self.lo_eV) <= 0 or self.spin not in (1, 2)):
            raise ValueError("Check spin, temperature and energy parameters")

        _require_contact_span(h, w)

    @property
    def mu(self):
        return self.mu_eV + self.bias_V * np.array([.5, -.5])

    def sectors(self):
        """Group only orbitals with nonzero matrix elements connecting them."""
        from scipy.sparse.csgraph import connected_components

        b = self.orbitals
        h = np.asarray(self.H, dtype=complex).reshape(-1, b, len(self.H) // b, b)
        count, label = connected_components(np.any(h != 0, axis=(0, 2)), directed=False)
        blocks = np.arange(len(self.H)).reshape(-1, b)
        for i in range(count):
            idx = blocks[:, label == i]
            yield idx, np.asarray(self.H, dtype=complex)[np.ix_(idx.ravel(), idx.ravel())], \
                np.asarray(self.leads)[:, idx.ravel()]


def _require_contact_span(h, leads):
    """Reject H-invariant subspaces orthogonal to both end contacts.

    Grow the span reachable from the contacts one block at a time. Test
    the coupling into the remaining orthogonal complement, not just graph
    connectivity: a dark linear combination can share a connected graph.
    """
    # Compute the reachable subspace at the precision used in the rank cutoff.
    h = np.asarray(h, dtype=np.complex128 if np.iscomplexobj(h) else np.float64)
    contact = np.any(leads > 0, axis=0)
    if contact.all():
        return
    coupling = h[np.ix_(~contact, contact)]
    rest = h[np.ix_(~contact, ~contact)]
    tol = np.finfo(float).eps * len(h) * np.linalg.norm(h, ord=np.inf)
    while len(rest):
        u, s, _ = np.linalg.svd(coupling, full_matrices=True)
        rank = np.count_nonzero(s > tol)
        if not rank:
            raise ValueError("A decoupled pole has zero coupling to both leads")
        if rank == len(rest):
            break
        projected = u[:, rank:].conj().T @ rest
        coupling = projected @ u[:, :rank]
        rest = projected @ u[:, rank:]


def _adj(x):
    return x.swapaxes(-1, -2).conj()


def _hermitian(x):
    return (x + _adj(x)) * .5


def _bose(c):
    return np.exp(-c.lo_eV / c.kT_eV) / -np.expm1(-c.lo_eV / c.kT_eV)


def _rates(x, f, m, bose, g2):
    """Apply the exact zero-extended local shift on partial spectra X_a."""
    y = np.zeros_like(x)
    y[:, :, :-m] = (bose + f[:, None, m:, None, None]) * x[:, :, m:]
    y[:, :, m:] += (bose + 1 - f[:, None, :-m, None, None]) * x[:, :, :-m]
    return y * g2


def _pv_kernel(n):
    # Discrete PV on the odd sublattice. Spacing 2*dE cancels dE in
    # the denominator, with the 1/(2*pi) from the spectral representation.
    size = fft.next_fast_len(2 * n)
    k = np.arange(1, n, 2)
    kernel = np.zeros(size)
    kernel[k] = 1. / (np.pi * k)
    kernel[-k] = -kernel[k]
    return fft.fft(kernel)


def _dispersion(gamma, kernel):
    n = gamma.shape[1]
    z = fft.fft(gamma, len(kernel), axis=1, workers=1)
    z *= kernel[None, :, None, None]
    return _hermitian(fft.ifft(z, axis=1, workers=1, overwrite_x=True)[:, :n])


def _green(h, leads, energy, y, dispersion):
    """Left and right Schur complements, then all diagonal blocks of G and X."""
    _, dots, n, b, _ = y.shape
    i = np.arange(dots)
    blocks = h.reshape(dots, b, dots, b)
    d = energy[:, None, None] * np.eye(b) - blocks[i, :, i, :][:, None]
    d -= dispersion
    total = y.copy()
    total[0, 0] += np.diag(leads[0, :b])
    total[1, -1] += np.diag(leads[1, -b:])
    d += .5j * total.sum(axis=0)
    effective = d.copy()
    source = total.copy()
    for order in (range(dots), range(dots - 1, -1, -1)):
        sigma, lesser = 0, 0
        for j, k in zip(order, order[1:]):
            transfer = blocks[k, :, j, :] @ np.linalg.inv(d[j] - sigma)
            sigma = transfer @ blocks[j, :, k, :]
            lesser = transfer @ (total[:, j] + lesser) @ _adj(transfer)
            effective[k] -= sigma
            source[:, k] += lesser
    ret = np.linalg.inv(effective)
    return ret, _hermitian(ret @ source @ _adj(ret))


def _summary(c, g, energy, weights, f, m, spectra):
    """Evaluate the two lead fluxes and the independent paired bath flux."""
    df = f[0] - f[1]
    current = np.zeros((2, len(energy)))
    bath = 0.
    bose = _bose(c)
    # For each ordered pair of source labels, subtract the reverse
    # transition analytically by detailed balance. Same-label terms vanish.
    for leads, x in spectra:
        b = x.shape[-1]
        current[0] += df * (x[1, 0].diagonal(axis1=-2, axis2=-1).real @ leads[0, :b])
        current[1] -= df * (x[0, -1].diagonal(axis1=-2, axis2=-1).real @ leads[1, -b:])
        if g:
            for a, z in ((0, 1), (1, 0)):
                pairs = np.einsum("deij,deji->e", x[a, :, m:], x[z, :, :-m]).real
                # (N+1) f_a^+ (1-f_z) - N (1-f_a^+) f_z
                imbalance = (bose + 1 - f[z, :-m]) * (f[a, m:] - f[z, m:])
                bath += weights[m:] @ (pairs * imbalance)
    scale = c.spin * G_SINGLE
    il, ir = current @ weights * scale
    jl, jr = current @ (weights * energy) * scale
    ql, qr = np.array([jl, jr]) - c.mu * np.array([il, ir])
    iv = il * c.bias_V
    power = bath * (g*g*c.lo_eV*scale)
    ca, ea, ha = abs(il + ir), abs(jl + jr - power), abs(ql + qr + iv - power)
    ps = max(abs(iv) + abs(ql) + abs(qr) + abs(power), 1e-27)
    return dict(I_L_A=il, I_R_A=ir, J_L_W=jl, J_R_W=jr, Q_L_W=ql, Q_R_W=qr,
                IV_W=iv, P_LO_W=power, charge_abs_A=ca, energy_abs_W=ea, heat_abs_W=ha,
                charge_rel=ca/max(abs(il), abs(ir), 1e-25), energy_rel=ea/ps, heat_rel=ha/ps)


def _checks(ret, x):
    a = 1j * (ret - _adj(ret))
    norm = np.max(abs(a))
    if not np.isfinite(norm) or not norm or not np.isfinite(x).all():
        raise ValueError("No finite spectral weight in phonon sector; check for decoupled poles")
    return (np.max(abs(a - x.sum(axis=0))) / norm,
            max(0., -np.min(np.linalg.eigvalsh(x))) / norm)


def _solve_sector(h, leads, b, energy, f, m, bose, g, mixing, max_iter, tol, callback,
                  accelerator=None):
    kernel = _pv_kernel(len(energy))
    if accelerator is not None and g > 0:
        y, history = accelerator(h, leads, energy, f, m, bose, g, mixing, max_iter,
                                 tol, callback)
        if (y.shape != (2, len(h)//b, len(energy), b, b) or y.dtype != np.complex128
                or not np.isfinite(y).all() or not history):
            raise ValueError("Invalid accelerator output")
        ret, x = _green(h, leads, energy, y, _dispersion(y.sum(axis=0), kernel))
        new = _rates(x, f, m, bose, g*g)
        history[-1] = float(np.max(abs(new-y)) / max(np.max(abs(new)), 1e-300))
        return ret, x, history
    y = np.zeros((2, len(h)//b, len(energy), b, b), dtype=complex)
    history = []
    for step in range(1, max_iter+1):
        dispersion = _dispersion(y.sum(axis=0), kernel) if step > 1 else 0.
        ret, x = _green(h, leads, energy, y, dispersion)
        if g == 0:
            history.append(0.)
            break
        new = _rates(x, f, m, bose, g*g)
        delta = new - y
        residual = np.max(abs(delta)) / max(np.max(abs(new)), 1e-300)
        history.append(float(residual))
        if callback is not None:
            callback(step, residual)
        if residual < tol:
            break
        y += mixing * delta
    return ret, x, history


def solve(c: Column, g_eV: float, *, m: int, half_window_LO: int,
          phase: float = .5, mixing: float = .5, max_iter: int = 500,
          tol: float = 1.e-10, callback: Callable | None = None,
          accelerator: Callable | None = None) -> dict:
    """Solve one midpoint mesh. Check independent mesh drift before use.

    A phase in [0,1) shifts nodes within each cell. A false 'converged'
    status makes the fluxes diagnostics only. The default solver uses
    complex128 on CPU. The optional accelerator returns an estimate of
    partial broadenings and an unmixed residual history for one sector.
    The final Dyson and Keldysh pass and all checks run on CPU even then.
    An example is provided in examples/phonon/phonon_cuda.py.
    """
    if (not isinstance(m, int) or m < 1 or not isinstance(half_window_LO, int)
            or half_window_LO < 2 or not 0 <= phase < 1 or not 0 < mixing <= 1
            or not 0 < tol <= 1.e-9 or not isinstance(max_iter, int) or max_iter < 1
            or not np.isfinite(g_eV) or g_eV < 0):
        raise ValueError("Check coupling, mesh, tolerance and mixing")
    de = c.lo_eV / m
    energy = c.mu_eV + (np.arange(-half_window_LO*m, half_window_LO*m) + phase) * de
    f = expit((c.mu[:, None] - energy) / c.kT_eV)
    histories, spectra, checks = [], [], []
    for idx, h, leads in c.sectors():
        try:
            ret, x, hist = _solve_sector(h, leads, idx.shape[1], energy, f, m,
                                         _bose(c), g_eV, mixing, max_iter, tol, callback, accelerator)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular phonon sector; check for decoupled poles") from exc
        histories.append(hist)
        checks.append(_checks(ret, x))
        spectra.append((leads, x))
    result = _summary(c, g_eV, energy, np.full_like(energy, de), f, m, spectra)
    spectral, causal = np.max(checks, axis=0)
    residual = max(a[-1] for a in histories)
    accepted = (residual < tol and spectral < 1e-9 and causal < 1e-9 and
                max(result[k] for k in ("charge_rel", "energy_rel", "heat_rel")) < 1e-7)
    result.update(g_meV=g_eV*1e3, m=m, half_window_LO=half_window_LO, phase=phase,
                  iterations=max(map(len, histories)), histories=histories,
                  residual=residual, spectral_rel=spectral, causality_rel=causal,
                  converged=bool(accepted))
    return result


def coherent(c: Column, *, order: int = 12, half_window_LO: int = 10) -> dict:
    """Use pole-centred Gauss panels for the narrow zero-coupling limit.

    Cross-check the lead traces with the full scattering transmission
    computed from independent dense inversions on the identical mesh.
    """
    if order < 2 or half_window_LO < 2:
        raise ValueError("Require at least two quadrature nodes and two LO quanta")
    width = c.lo_eV * half_window_LO
    lo, hi = c.mu_eV - width, c.mu_eV + width
    boundaries = list(np.linspace(lo, hi, 2*half_window_LO+1))
    contact = .5j*np.diag(c.leads.sum(axis=0))
    poles = np.linalg.eigvals(c.H - contact)
    for z in poles:
        if not lo < z.real < hi:
            continue
        if z.imag >= 0:
            raise ValueError("A decoupled pole requires separate treatment")
        r = -z.imag
        boundaries.append(z.real)
        while r < 2*width:
            boundaries.extend((max(lo, z.real-r), min(hi, z.real+r)))
            r *= 4
    edges = np.unique(boundaries)
    t, w = np.polynomial.legendre.leggauss(order)
    r = .5 * np.diff(edges)[:, None]
    e = (edges[:-1, None]+r*(1+t)).ravel()
    weight = (r*w).ravel()
    f = expit((c.mu[:, None]-e)/c.kT_eV)
    checks, spectra = [], []
    for idx, h, leads in c.sectors():
        b = idx.shape[1]
        y = np.zeros((2, len(idx), len(e), b, b), complex)
        ret, x = _green(h, leads, e, y, 0.)
        spectra.append((leads, x))
        checks.append(_checks(ret, x))
    row = _summary(c, 0., e, weight, f, 0, spectra)
    direct = 0.
    for start in range(0, len(e), 64):
        chunk = slice(start, start+64)
        inv = np.linalg.inv(e[chunk, None, None]*np.eye(len(c.H)) - c.H + contact)
        tr = np.einsum("i,eij,j->e", c.leads[0], abs(inv)**2, c.leads[1])
        direct += weight[chunk] @ ((f[0, chunk]-f[1, chunk])*tr)
    direct *= c.spin * G_SINGLE
    drift = abs(row["I_L_A"] - direct) / max(abs(direct), 1.e-25)
    spectral, causal = np.max(checks, axis=0)
    accepted = (drift < 1e-7 and spectral < 1e-9 and causal < 1e-9 and
                max(row[k] for k in ("charge_rel", "energy_rel", "heat_rel")) < 1e-7)
    row.update(g_meV=0., m=None, half_window_LO=half_window_LO, phase=None,
               iterations=1, residual=0., spectral_rel=spectral, causality_rel=causal,
               converged=bool(accepted), nodes=len(e), order=order, direct_A=direct,
               direct_rel=drift)
    return row
