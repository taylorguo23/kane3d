"""Local dimer channels and scaled classical-network voltage drops."""
from __future__ import annotations

import numpy as np
from scipy import linalg as la


TRAP_CHANNEL_MODEL = "degenerate_dimer_singular_values_v2"


def local_multiplets(energies: np.ndarray) -> tuple[slice, ...]:
    """Group sorted values indistinguishable at local eigensolver precision.

    The band-role assignment uses the same clusters. Compare every member
    with the first energy so a long chain of small gaps cannot coalesce.
    All energies are in eV.
    """
    scale = max(1.0, float(np.max(np.abs(energies))))
    atol = 128.0 * np.finfo(np.float64).eps * scale
    first = 0
    groups = []
    for i in range(1, len(energies)):
        if energies[i] - energies[first] > atol:
            groups.append(slice(first, i))
            first = i
    groups.append(slice(first, len(energies)))
    return tuple(groups)


def trap_channels(
    coupling: np.ndarray,
    left: tuple[slice, ...],
    right: tuple[slice, ...],
    left_roles: np.ndarray,
    right_roles: np.ndarray,
    left_edges: np.ndarray,
    right_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve a trap-mediated bond into basis-independent open channels.

    For an exactly degenerate energy, local eigenvectors can rotate. An
    elementwise saturating function of the rotated coupling gives different
    currents for the same Hamiltonian. Apply it to the singular values of
    each pair of multiplets instead. Use the mean shifted edge of each
    multiplet, since no orbital ordering within it is physically selected.
    A pair of singlets retains the scalar dimer expression.
    """
    squares: list[float] = []
    ep: list[float] = []
    eq: list[float] = []
    for a in left:
        for b in right:
            if left_roles[a.start] != 0 and right_roles[b.start] != 0:
                continue
            block = coupling[a, b]
            if block.size == 1:
                z = block[0, 0]
                values = (float(z.real**2 + z.imag**2),)
            else:
                values = la.svdvals(block)**2
            if not len(values) or values[0] <= 1.e-30:
                continue
            x = float(np.mean(left_edges[a]))
            y = float(np.mean(right_edges[b]))
            for w in values:
                if w > 1.e-30:
                    squares.append(float(w))
                    ep.append(x)
                    eq.append(y)
    return np.asarray(squares), np.asarray(ep), np.asarray(eq)


def tree_voltage_drops(
    tree_logs: np.ndarray,
    bottleneck: float,
    on_path: np.ndarray,
    tree_currents: np.ndarray,
    chords: list[tuple[int, np.ndarray, np.ndarray]],
    edges: list[tuple[int, int, float]],
    paths: np.ndarray,
) -> np.ndarray:
    """Recover tree voltage drops, including arbitrarily weak side branches.

    Currents use exp(bottleneck) as their common scale. Only along the
    terminal path are all tree conductances at least that large. Elsewhere,
    converting current to voltage could multiply a rounded zero by infinity.

    On removing an off-path tree edge t, the two terminals stay on the same
    side. The net current through this cut vanishes. Divide its equation by
    g_t to obtain d_t + sum_c C_ct (g_c/g_t) (C_c d) = 0, where C is the
    signed fundamental-cycle matrix. Each nonzero ratio is at most one by
    the maximum spanning tree property. Known path drops supply the RHS.
    """
    drops = np.zeros_like(tree_currents)
    with np.errstate(under="ignore"):
        drops[on_path] = tree_currents[on_path] * np.exp(bottleneck - tree_logs[on_path])
    off = np.flatnonzero(~on_path)
    if not len(off) or not chords:
        return drops
    position = np.full(len(drops), -1, dtype=int)
    position[off] = np.arange(len(off))
    matrix = np.eye(len(off))
    rhs = np.zeros(len(off))
    for eid, nz, ratios in chords:
        side = ~on_path[nz]
        if not np.any(side):
            continue
        u, v, _ = edges[eid]
        cycle = paths[u, nz] - paths[v, nz]
        rows = position[nz[side]]
        # ratios already contain the orientation of each tree edge.
        matrix[np.ix_(rows, rows)] += np.outer(ratios[side], cycle[side])
        rhs[rows] -= ratios[side] * (cycle @ drops[nz])
    if np.any(rhs):
        drops[off] = la.solve(matrix, rhs, assume_a="gen")
    return drops
