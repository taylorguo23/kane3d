"""Energy-resolved reciprocal transport in intact PbSe or PbS columns.

This independent implementation uses a *basis change*, with all eight modes
per dot retained. In that basis lead and probe linewidth matrices are diagonal.
Hopping and site blocks can still mix the valleys. Conduction and valence
Green functions are disjoint, but both bands feed each voltage probe.

The method is limited to real Hamiltonians without traps or surface states.
Each probe carries zero current *at each energy*. This is a dephasing-probe
model and does not solve the integrated, inelastic voltage-probe problem.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .comparator import GATE_TOLERANCE, KB_EV_PER_K
from .probe_balance import positive_left as _positive_probe_solve
from .valleys import DEFAULT_VALLEY_CONTROLS


@dataclass(frozen=True)
class ScatteringRetry:
    """Original and pivoted residuals at a single quadrature node."""
    energy_eV: float
    block_unitarity: float
    block_reciprocity: float
    pivoted_unitarity: float
    pivoted_reciprocity: float
    inverse_backward_error: float


@dataclass(frozen=True)
class Spectrum:
    """Dimensionless transmission and maximum absolute numerical defects."""

    transmission: np.ndarray
    coherent: np.ndarray
    unitarity: float
    probe_balance: float
    occupation_violation: float
    reciprocity: float
    positive_eliminations: int = 0
    excluded_island_rows: int = 0
    scattering_retries: tuple[ScatteringRetry, ...] = ()


def _transpose(a: np.ndarray) -> np.ndarray:
    return a.swapaxes(-1, -2)


def _bands(real: dict[str, Any]) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Check the block structure before any sector is discarded."""
    n = real["n_perp"]
    d = 8 * n
    if (
        real["material"] not in ("PbSe", "PbS")
        or real["n_orb_dot"] != 8 or real["is_monomer"] or real["lz"] < 2
        or real["gamma_lead_eV"] <= 0
        or np.any(real["trap_active_mask"]) or np.any(real["surf_active_mask"])
        or any(not np.array_equal(real["lead_indices_" + k], np.arange(d))
               for k in ("left", "right"))
    ):
        raise ValueError("Need an intact, eight-mode PbSe or PbS column with full leads")
    h, v, b = (np.asarray(real[k]) for k in ("h_slices", "v_forward", "v_backward"))
    if not np.array_equal(h, _transpose(h)) or not np.array_equal(v, _transpose(b)):
        raise ValueError("Nonreciprocal blocks")
    c = np.arange(d) % 8 < 4
    for a in (h, v):
        if (np.any(a.imag) or not np.isfinite(a).all() or np.any(a[:, c][:, :, ~c])
                or np.any(a[:, ~c][:, :, c])):
            raise ValueError("Need real blocks with disjoint electron and hole sectors")
    # U transforms the four L modes at *each* site into parity combinations.
    u = 0.5 * np.kron(np.eye(n), np.array([
        [1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1],
    ]))
    def rotate(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
        sub = np.ascontiguousarray(a.real[:, mask][:, :, mask], dtype=np.float64)
        return u.T @ sub @ u
    return tuple((rotate(h, mask), rotate(v, mask)) for mask in (c, ~c))


def _exclude_islands(t: np.ndarray, n: int) -> int:
    """Remove only components of the probe graph detached from both leads.

    This is a structural zero test with no tolerance on a nonzero rate.
    An isolated component has an arbitrary additive occupation. Its rows
    and columns have zero overlap with the measured current, so the open
    scattering calculation can omit them. The raw boundary-problem solver
    still rejects an undetermined request for those occupations.
    """
    edge = 2*n
    rows = t[:, edge:-edge]
    if not rows.shape[1]:
        return 0
    reachable = np.any(rows[:, :, :edge] > 0., axis=2) | np.any(rows[:, :, -edge:] > 0., axis=2)
    if reachable.all():
        return 0
    p = rows[:, :, edge:-edge]
    ix = np.arange(p.shape[1])
    p[:, ix, ix] = 0.
    floating = ~reachable & np.any(p > 0., axis=2)
    if not floating.any():
        return 0
    # Internal contacts can connect several otherwise isolated terminals.
    for _ in range(p.shape[1]):
        new = reachable | np.any((p > 0.) & reachable[:, None, :], axis=2)
        if np.array_equal(new, reachable):
            break
        reachable = new
    floating &= ~reachable
    e, probe = np.nonzero(floating)
    if len(e):
        # A one-way exit out of a source-free component is not an island
        # in a reciprocal problem. Do not hide a defective scattering table.
        if (np.any(t[e, :edge, probe+edge] > 0.) or np.any(t[e, -edge:, probe+edge] > 0.)
                or np.any((p > 0.) & reachable[:, :, None] & floating[:, None, :])):
            raise np.linalg.LinAlgError("Unbalanced source-free probe component")
        t[e, probe+edge, :] = 0.
        t[e, :, probe+edge] = 0.
    return int(len(e))


def _probe_response(t: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    """Collapse the leads and float the two internal probes per dot.

    All probes at fixed energy use a common linear solve. Zero linewidth
    produces an inactive row (identity with zero RHS). Floating clusters with
    singular equations raise an exception instead of a guessed conductance.
    """
    edge = 2 * n
    direct = t[:, -edge:, :edge].sum(axis=(1, 2))
    if t.shape[1] == 2 * edge:
        return direct, direct, 0.0, 0.0, 0
    rows = t[:, edge:-edge]
    left = rows[:, :, :edge].sum(axis=-1)
    right = rows[:, :, -edge:].sum(axis=-1)
    p = rows[:, :, edge:-edge]
    diag = np.arange(p.shape[1])
    p[:, diag, diag] = 0.0
    total = left + right + p.sum(axis=-1)
    scale = np.where(total == 0, 1.0, total)
    sys = -p / scale[:, :, None]
    sys[:, diag, diag] = 1.0
    # Independent absorbing boundaries should give complementary occupations.
    # Solving both right-hand sides also detects inaccurate in-range values.
    rhs = np.stack([left, right], axis=-1) / scale[:, :, None]
    try:
        both = np.linalg.solve(sys, rhs)
        x = both[..., 0].copy()
        closure = np.abs(both.sum(axis=-1) - (total > 0))
        invalid = (~np.isfinite(both).all(axis=-1) | (both.min(axis=-1) < -1.e-13)
                   | (both.max(axis=-1) > 1.+1.e-13) | (closure > 1.e-11))
        redo = np.flatnonzero(invalid.any(axis=1))
    except np.linalg.LinAlgError:
        x = np.empty_like(left)
        redo = np.arange(len(x))
    for j in redo:
        x[j] = _positive_probe_solve(p[j], left[j], right[j])
    balance = float(np.max(np.abs(total * x - (p @ x[:, :, None])[..., 0] - left)))
    violation = max(0.0, -float(x.min()), float(x.max()) - 1.0)
    return direct + (right * x).sum(axis=1), direct, balance, violation, len(redo)


class ReciprocalColumn:
    """Full reciprocal two-sector Green function for a single fixed realization."""

    def __init__(self, config: Any, realization: dict[str, Any]):
        if (config.magnetic_field_T != 0 or config.p_intact != 1
                or config.throat_trap_fraction or config.unpassivated_surface_fraction):
            raise ValueError("Require zero field, intact bonds and zero trap and surface fractions")
        if (config.nx, config.ny, config.lz, config.material) != tuple(
            realization[k] for k in ("nx", "ny", "lz", "material")
        ):
            raise ValueError("Column geometry or material does not match the configuration")
        self.n = int(realization["n_perp"])
        self.lz = int(config.lz)
        self.bands = _bands(realization)
        self.lead = float(realization["gamma_lead_eV"])
        controls = realization.get("valley_controls", DEFAULT_VALLEY_CONTROLS)
        kt = KB_EV_PER_K * max(1.0, config.temperature_K)
        self.gamma = float(realization["scattering"]["gamma_ph_eV"]) * controls.probe_scale
        self.sigma = (self.gamma**2 + (1.5 * kt)**2 + 1.e-8)**0.5
        self.inter = controls.fraction(max(1.0, config.temperature_K))

    def _widths(self, energy: np.ndarray, h: np.ndarray) -> np.ndarray:
        # Dimensions [energy, dot, mode, terminal]. Outer contacts are full rank.
        w = np.zeros((len(energy), self.n * self.lz, 4, 2), dtype=np.float64)
        w[:, :self.n, :, 0] = w[:, -self.n:, :, 0] = self.lead
        if self.gamma and self.lz > 2:
            levels = np.diagonal(h[1:-1], axis1=-2, axis2=-1).reshape(-1, 4)
            u = (energy[:, None, None] - levels[None]) / self.sigma
            env = self.gamma * np.exp(-0.5 * np.minimum(u**2, 140.0))
            core = w[:, self.n:-self.n]
            core[:, :, 0, 0] = (1 - self.inter) * env[:, :, 0]
            if self.gamma * self.inter > 1.e-9:
                core[:, :, :, 1] = self.inter * env
        return w

    def _pivoted_point(self, energy: float) -> tuple[np.ndarray, float, float, float]:
        """Rebuild both bands at a hard point and solve with unrestricted LU pivots.

        A nearly singular trailing block can spoil the block recursion even
        when the *full* resolvent is well conditioned. Keep the energy, all
        linewidths and all modes identical. Test both incident contacts.
        """
        from scipy.linalg import lu_factor, lu_solve

        n = self.n * self.lz
        d, size = 4*self.n, 4*n
        indices = np.arange(size)
        eye = np.eye(size)
        table = np.zeros((2*n, 2*n))
        defects = np.zeros(2)
        backward = 0.
        for h, v in self.bands:
            w = self._widths(np.array([energy]), h)[0].reshape(size, 2)
            gamma = w.sum(axis=1)
            operator = np.zeros((size, size), dtype=np.complex128)
            for z in range(self.lz):
                sl = slice(z*d, (z+1)*d)
                operator[sl, sl] = -h[z]
                if z+1 < self.lz:
                    adj = slice((z+1)*d, (z+2)*d)
                    operator[sl, adj] = -v[z]
                    operator[adj, sl] = -v[z].T
            operator[indices, indices] += energy + .5j*gamma
            g = lu_solve(lu_factor(operator), eye)
            scale = 1. + np.linalg.norm(operator, np.inf)*np.linalg.norm(g, np.inf)
            err = np.linalg.norm(eye-operator@g, np.inf)/scale
            if not np.isfinite(err) or err >= GATE_TOLERANCE:
                raise ArithmeticError(f"Unresolved pivoted inverse at {energy!r} eV")
            backward = max(backward, float(err))

            for i, (lead, rest) in enumerate(((slice(None, d), slice(d, None)),
                                              (slice(-d, None), slice(None, -d)))):
                r = np.eye(d) - 1j*self.lead*g[lead, lead]
                outgoing = g[rest, lead]
                delta = r.conj().T@r - np.eye(d)
                delta += self.lead*outgoing.conj().T@(gamma[rest, None]*outgoing)
                defects[i] += np.sum(np.abs(delta)**2)

            # Terminal t of site j occupies index 2*j+t. One column of
            # widths represents one floating reservoir, shared by both bands.
            terms = np.zeros((size, 2*n))
            for t in (0, 1):
                terms[indices, 2*(indices//4)+t] = w[:, t]
            table += terms.T @ np.abs(g)**2 @ terms
        flux = float(np.sqrt(defects.max()))
        reciprocity = float(np.max(np.abs(table-table.T)))
        if not (flux < GATE_TOLERANCE and reciprocity < GATE_TOLERANCE):
            raise ArithmeticError(f"Pivoted scattering failed at {energy!r} eV "
                                  f"(flux {flux:.3g}, reciprocity {reciprocity:.3g})")
        # The left contact is one reservoir. Its internal transitions
        # are absent in the block table. Check symmetry before averaging.
        table[:2*self.n, :2*self.n] = 0.
        return .5*(table+table.T), flux, reciprocity, backward

    def _blocks(
        self, energy: np.ndarray, *, retries: list[ScatteringRetry] | None = None,
    ) -> tuple[np.ndarray, float, float]:
        m, n, lz = len(energy), self.n, self.lz
        d = 4 * n
        eye = np.eye(d)
        tree = np.zeros((m, 2 * n * lz, 2 * n * lz))
        defect_sq = np.zeros(m)
        symmetry = np.zeros(m)
        for h, v in self.bands:
            w = self._widths(energy, h)
            gamma = w.sum(axis=-1).reshape(m, lz, d)
            # Backward block elimination. g[z] is connected only to its right.
            g = np.empty((lz, m, d, d), dtype=np.complex128)
            diag = np.arange(d)
            for z in range(lz - 1, -1, -1):
                a = g[z]
                a[:] = -h[z]
                a[:, diag, diag] += energy[:, None] + 0.5j * gamma[:, z]
                if z < lz - 1:
                    a -= v[z] @ g[z + 1] @ v[z].T
                g[z] = np.linalg.inv(a)

            # Reconstruct the lower triangle of G, one complete row at a time.
            # G is complex symmetric, so this uses transpose, not adjoint.
            row = g[0]
            r = eye - 1j * self.lead * row
            flux = _transpose(r.conj()) @ r - eye
            for z in range(1, lz):
                k = g[z] @ v[z - 1].T
                cross = k @ row
                onsite = g[z] + cross[:, :, -d:] @ _transpose(k)
                row = np.concatenate((cross, onsite), axis=2)
                from_left = row[:, :, :d]
                flux += self.lead * (_transpose(from_left.conj()) @
                                     (gamma[:, z, :, None] * from_left))

                # Caroli trace with diagonal linewidths. Transform the two
                # mode axes separately to avoid any terminal-by-mode tensor.
                stop = (z + 1) * n
                prob = np.square(row.real) + np.square(row.imag)
                prob = prob.reshape(m, d, stop, 4).swapaxes(1, 2)
                src = prob @ w[:, :stop]
                src = src.swapaxes(1, 2).reshape(m, n, 4, 2 * stop)
                dst = _transpose(w[:, z*n:stop]) @ src
                block = dst.reshape(m, 2 * n, 2 * stop)
                head = 2 * z * n
                tail = 2 * stop
                here = block[:, :, head:]
                symmetry = np.maximum(symmetry, np.max(np.abs(here-_transpose(here)), axis=(1, 2)))
                tree[:, head:tail, :tail] += block
                tree[:, :head, head:tail] += _transpose(block[:, :, :head])
            defect_sq += np.sum(np.abs(flux)**2, axis=(1, 2))
        if not (np.isfinite(defect_sq).all() and np.isfinite(symmetry).all()):
            raise FloatingPointError("Non-finite scattering flux or reciprocity")
        flux = np.sqrt(defect_sq)
        flagged = np.flatnonzero((flux >= GATE_TOLERANCE) | (symmetry >= GATE_TOLERANCE))
        for i in flagged:
            e = float(energy[i])
            block, residual, rec, err = self._pivoted_point(e)
            if retries is not None:
                retries.append(ScatteringRetry(e, float(flux[i]), float(symmetry[i]),
                                               residual, rec, err))
            tree[i] = block
            flux[i], symmetry[i] = residual, rec
        return tree, float(flux.max()), float(symmetry.max())

    def _chunk(self, energy: np.ndarray) -> Spectrum:
        retries: list[ScatteringRetry] = []
        tree, defect, reciprocity = self._blocks(energy, retries=retries)
        excluded = _exclude_islands(tree, self.n)
        total, direct, balance, violation, redone = _probe_response(tree, self.n)
        if not np.isfinite(total).all():
            raise FloatingPointError("Non-finite reciprocal transmission or flux")
        return Spectrum(total, direct, defect, balance, violation, reciprocity, redone,
                        excluded, tuple(retries))

    def spectrum(self, energies_eV: np.ndarray, *, chunk_size: int = 32) -> Spectrum:
        """Evaluate an arbitrary set of real energies, with bounded storage."""
        e = np.asarray(energies_eV, dtype=np.float64)
        if e.ndim != 1 or not e.size or not np.isfinite(e).all():
            raise ValueError("Expected a nonempty vector of finite energies")
        if not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        parts = [self._chunk(e[i:i + chunk_size]) for i in range(0, len(e), chunk_size)]
        return Spectrum(
            np.concatenate([p.transmission for p in parts]),
            np.concatenate([p.coherent for p in parts]),
            max(p.unitarity for p in parts),
            max(p.probe_balance for p in parts),
            max(p.occupation_violation for p in parts),
            max(p.reciprocity for p in parts),
            sum(p.positive_eliminations for p in parts),
            sum(p.excluded_island_rows for p in parts),
            tuple(r for p in parts for r in p.scattering_retries),
        )
