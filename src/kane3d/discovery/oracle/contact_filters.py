"""External contact perturbations about a fixed internal field."""
import numpy as np
from scipy.special import expit
from .contact_bound import response
from .conservation import balanced, quadrature, validate_blocks


def terminal_blocks(table):
    """Split balanced transmission tables into directed probe and lead blocks.

    Energies come first, then receiver and source. Terminals 0 and 1 are
    the left and right contacts. Remaining terminals are floating probes.
    The diagonal cancels in all currents and is removed before projection.
    """
    if any(np.iscomplexobj(x) for x in (table,)):
        raise ValueError("Require real physical inputs before conversion")
    t = np.asarray(table, dtype=float)
    if t.ndim != 3 or min(t.shape) == 0 or t.shape[1] != t.shape[2] or t.shape[1] < 3:
        raise ValueError("Expected an energy stack of square terminal matrices with probes")
    if not np.isfinite(t).all() or t.min() < 0:
        raise ValueError("Expected finite nonnegative transmissions")
    t = t.copy()
    i = np.arange(t.shape[1])
    t[:, i, i] = 0
    if not balanced(t.sum(axis=1), t.sum(axis=2)).all():
        raise ValueError("Terminal flux imbalance")
    return dict(direct=t[:, 1, 0], from_left=t[:, 2:, 0], from_right=t[:, 2:, 1],
                to_left=t[:, 0, 2:], to_right=t[:, 1, 2:], between=t[:, 2:, 2:])


def common_filter(energy, weight, mu, kt, blocks, mask):
    """Evaluate one common contact mask, with energies and kT in eV.

    Returns absolute conductances and fractions of voltage-probe conductance G.
    Elastic and voltage-probe boundary conditions use the same scattering
    table. For a directed network compare against gap + local, where local
    is the elastic cost of its antisymmetric part. The mask is invariant
    under a constant offset and arbitrary nonzero rescaling.
    """
    e, w = quadrature(energy, weight, kt, mu)
    if any(np.iscomplexobj(x) for x in (mask,)):
        raise ValueError("Require real physical inputs before conversion")
    m = np.asarray(mask, dtype=float)
    if e.size < 2 or m.shape != e.shape or not np.isfinite(m).all():
        raise ValueError("Expected a finite mask matching the energy grid")
    blocks, _, _ = validate_blocks(blocks, len(e))
    x = (e - mu) / kt
    beta = w * expit(x) * expit(-x) / kt
    span = np.ptp(m)
    if not np.isfinite(span) or span <= 0:
        raise ValueError("A constant mask cannot dissipate power")
    m = (m - m.min()) / span
    mass = beta * (blocks["from_left"] + blocks["from_right"]).sum(axis=1)
    if not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("Inactive energy in mask support")
    m = m - mass @ m / mass.sum()
    a, _ = response(beta, m, blocks)
    if not a["valid"]:
        raise ArithmeticError("Common-filter closure or flux check failed")
    g = a["G"]
    return dict(G=g, bound=a["thermal"], fraction=a["thermal"]/g,
                optimal_fraction=a["optimal"]/g, gap_fraction=(g-a["elastic"])/g,
                local_fraction=a["local"]/g, closure=a["closure"])
