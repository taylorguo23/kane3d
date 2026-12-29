"""Physical input and flux checks shared by the directed terminal solvers."""
import numpy as np


def quadrature(e, w, kt, *potentials):
    if any(np.iscomplexobj(x) for x in (e, w, kt, *potentials)):
        raise ValueError("Require real physical inputs before conversion")
    e, w = np.asarray(e, float), np.asarray(w, float)
    if (e.ndim != 1 or not e.size or w.shape != e.shape or not np.isfinite(e).all()
            or not np.all(np.diff(e) > 0) or not np.isfinite(w).all() or np.any(w <= 0)
            or not np.isfinite(kt) or kt <= 0 or not all(np.isfinite(x).all() for x in potentials)):
        raise ValueError("Require increasing finite energies, positive weights and kT, finite potentials")
    return e, w


def balanced(a, b):
    """Compare each terminal at each energy, never against the strongest channel."""
    return (np.isfinite(a) & np.isfinite(b)
            & (np.abs(a - b) <= 1.e-8 * np.maximum(np.abs(a), np.abs(b)) + 1.e-18))


def validate_blocks(t, n):
    """Check off-diagonal rates; infer the omitted R→L path from lead balance."""
    keys = ('from_left', 'from_right', 'to_left', 'to_right', 'between', 'direct')
    if not all(k in t for k in keys):
        raise ValueError("Missing terminal block")
    if any(np.iscomplexobj(t[k]) for k in keys):
        raise ValueError("Require real physical inputs before conversion")
    rates = {k: np.asarray(t[k], float) for k in keys}
    b, c, l, r, B, direct = rates.values()
    if (b.ndim != 2 or b.shape[0] != n or not b.shape[1] or direct.shape != (n,)
            or any(x.shape != b.shape for x in (c, l, r)) or B.shape != (*b.shape, b.shape[1])
            or any(not np.isfinite(x).all() or np.any(x < 0) for x in rates.values())):
        raise ValueError("Expected compatible finite nonnegative transmission blocks")
    if np.any(B.diagonal(axis1=1, axis2=2)):
        B = rates['between'] = B.copy()
        i = np.arange(b.shape[1])
        B[:, i, i] = 0.
    incoming = b + c + B.sum(axis=2)
    outgoing = l + r + B.sum(axis=1)
    # A large internal circulation cannot excuse a leak at the external leads.
    if (not balanced(incoming, outgoing).all()
            or not balanced((b+c).sum(axis=1), (l+r).sum(axis=1)).all()):
        raise ValueError("Probe or contact flux imbalance")
    reverse = direct + (b-l).sum(axis=1)
    if not np.all((reverse >= 0) | balanced(direct+b.sum(axis=1), l.sum(axis=1))):
        raise ValueError("Lead flux requires negative reverse transmission")
    if not balanced(direct+r.sum(axis=1), reverse+c.sum(axis=1)).all():
        raise ValueError("Right lead flux imbalance")
    return rates, incoming, float(np.max(np.abs(incoming - outgoing)))
