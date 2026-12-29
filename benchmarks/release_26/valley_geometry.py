"""Geometry of a directed valley projector, tested without transport fitting.

Coordinates in box graphs are zero based. Bond arrays store H[p,q] with q
one step from p along the positive Cartesian direction. All Green functions
here use one four-valley band in units of the nominal hopping. These are
algebraic controls, separate from the finite-temperature column experiment.
"""
from __future__ import annotations

import argparse
from collections import deque
from itertools import product
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from kane3d.discovery.oracle.valleys import ValleyControls, valley_bond_operator
from kane3d.discovery.runner.portable import installed_wheel, atomic_write_json, sha256_file


# Columns are normalized (+,-,2,3) valley combinations. Multiplication by
# column i's sign pattern in the valley basis performs XOR by i here.
U = np.array([[1, 1, 1, 1], [1, -1, 1, -1],
              [1, 1, -1, -1], [1, -1, -1, 1]], dtype=float) / 2
# k_n = pi/a times one row, modulo the reciprocal lattice.
L_POINTS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
PATTERNS = {"uniform": (1, 1, 1), "z_only": (0, 0, 1),
            "xz": (1, 0, 1), "distinct": (2, 3, 1), "even": (0, 0, 0)}


def phase_class(twice_tau):
    """Resolve an fcc translation in units of a/2 up to an overall sign."""
    t = np.array(twice_tau)
    if t.shape != (3,) or not np.issubdtype(t.dtype, np.integer) or int(t.sum()) % 2:
        raise ValueError("An fcc translation needs integral half-steps of even total parity")
    dots = L_POINTS @ t
    phase = 1 - 2 * ((dots // 2) % 2)
    return int(np.argmax(np.abs(U.T @ phase))), phase.tolist()


def bond_list(shape):
    """Yield ordered site pairs with open lateral boundaries."""
    nx, ny, nz = shape
    for z, x, y in product(range(nz), range(nx), range(ny)):
        p = (z * nx + x) * ny + y
        for axis, (coord, size, step) in enumerate(zip((x, y, z), shape, (ny, 1, nx*ny))):
            if coord + 1 < size:
                yield p, p + step, axis


def min_cost(shape, pattern, *, splitting=False, leakage=True):
    """0-1 shortest path in the support of the expanded Hamiltonian.

    A generic diagonal valley splitting has nonzero matrix elements between
    any two different Hadamard channels at the same site. Each leakage or
    splitting matrix element costs one power of its amplitude.
    """
    n = int(4 * np.prod(shape))
    m = 4 * shape[0] * shape[1]
    graph = [[] for _ in range(n)]

    def edge(p, q, cost):
        graph[p].append((q, cost))
        graph[q].append((p, cost))

    for i, j, axis in bond_list(shape):
        for h in range(4 if leakage else 1):
            edge(4*i+h, 4*j+(h ^ pattern[axis]), int(h != 0))
    if splitting:
        for start in range(0, n, 4):
            for h in range(3):
                for k in range(h+1, 4):
                    edge(start+h, start+k, 1)
    distance = [0] * m + [n] * (n-m)
    queue = deque(range(m))
    while queue:
        p = queue.popleft()
        for q, cost in graph[p]:
            val = distance[p] + cost
            if val < distance[q]:
                distance[q] = val
                if cost:
                    queue.append(q)
                else:
                    queue.appendleft(q)
    ans = min(distance[-m:])
    return None if ans == n else ans


def cutoff(shape, pattern):
    """Maximum z length with an ideal lead-to-lead path (None means unbounded)."""
    if not pattern[2]:
        return None
    return 2 + sum(size-1 for size, code in zip(shape[:2], pattern[:2]) if code == pattern[2])


def offshell(shape, pattern, leakage, *, splitting=0., energy=8.5, seed=9247,
             gauge=False, basis="channels"):
    """Caroli trace at a positive detuning outside all closed-system bands.

    Contact broadening is one on every orbital at both boundary planes.
    'gauge' rotates both ends of every even link, with a site-dependent D.
    The orbital-diagonal onsite disorder commutes with D.
    """
    n = int(4 * np.prod(shape))
    m = 4 * shape[0] * shape[1]
    rng = np.random.Generator(np.random.PCG64(seed))
    diag = rng.uniform(-.4, .4, n//4).repeat(4)
    # A positive off-diagonal matrix in channel space avoids cancellations
    # in the splitting-power diagnostic.
    diag[::4] += 4 * splitting
    full = np.eye(4)
    p = np.outer(U[:, 0], U[:, 0])
    links = []
    for i, j, axis in bond_list(shape):
        strength = rng.uniform(.9, 1.1)
        if gauge:
            if any(pattern):
                raise ValueError("Gauge test starts with even bonds")
            def sign(site):
                z, xy = divmod(site, shape[0]*shape[1])
                x, y = divmod(xy, shape[1])
                return (x+y+z) % 2
            left, right = sign(i), sign(j)
        else:
            left, right = 0, pattern[axis]
        if basis == "channels":
            t = np.zeros((4, 4))
            for k in range(4):
                t[k ^ left, k ^ right] = 1. if k == 0 else leakage
        elif basis == "valleys":
            t = np.diag(2*U[:, left]) @ ((1.-leakage)*p + leakage*full) @ np.diag(2*U[:, right])
        else:
            raise ValueError("Unknown basis")
        links.append((i, j, strength*t))
    blocks = []
    for i, d in enumerate(diag.reshape(-1, 4)):
        h = np.diag(d)
        if basis == "channels":
            h = np.eye(4) * d[1] + splitting
        blocks.append((i, i, h))
    blocks += links + [(j, i, t.T) for i, j, t in links]
    i, j, block = map(np.asarray, zip(*blocks))
    a, b, c = np.nonzero(block)
    rows, cols = 4*i[a]+b, 4*j[a]+c
    index = np.arange(n)
    diagonal = np.full(n, complex(energy))
    diagonal[:m] += .5j
    diagonal[-m:] += .5j
    resolvent = coo_matrix((np.r_[-block[a, b, c], diagonal],
                           (np.r_[rows, index], np.r_[cols, index])), shape=(n, n)).tocsc()
    rhs = np.zeros((n, m), complex)
    rhs[:m] = np.eye(m)
    sol = splu(resolvent).solve(rhs)
    if np.max(np.abs(resolvent @ sol - rhs)) > 3e-13:
        raise ArithmeticError("Resolvent residual too large")
    return float(np.linalg.norm(sol[-m:])**2)


def algebra():
    p = np.outer(U[:, 0], U[:, 0])
    d = np.diag(2 * U[:, 1])
    control = ValleyControls(leakage=0.)
    ideal = valley_bond_operator(1, control)
    np.testing.assert_array_equal(ideal, p @ d)
    np.testing.assert_array_equal(ideal @ ideal, np.zeros_like(p))
    np.testing.assert_array_equal(ideal @ ideal.T.conj(), p)
    # Insertion of an intermediate propagator is essential.
    g = np.diag([1., 2., 3., 4.])
    np.testing.assert_array_equal(ideal @ g @ ideal, (U[:, 1] @ g @ U[:, 0])*ideal)
    cases = []
    for eps in (0., .045, .5, 1.):
        ctl = ValleyControls(leakage=eps)
        even, odd = [valley_bond_operator(i, ctl) for i in (0, 1)]
        np.testing.assert_array_equal(odd, even @ d)
        np.testing.assert_array_equal(abs(odd), abs(even))
        np.testing.assert_allclose(U.T @ odd @ U, np.diag([1., eps, eps, eps])[:, [1, 0, 3, 2]],
                                   rtol=0., atol=3e-16)
        sv = np.linalg.svd(odd, compute_uv=False)
        np.testing.assert_allclose(sv, [1., eps, eps, eps], atol=5e-16)
        cases.append(dict(leakage=eps, singular=sv.tolist(), two_hop_norm=float(np.linalg.norm(odd @ odd))))
    return dict(bonds=cases, mixing_insertion=float(np.linalg.norm(ideal @ g @ ideal)),
                fcc_half_steps=[dict(shift=list(v), code=phase_class(v)[0], phases=phase_class(v)[1])
                                for v in [(0, 0, 2), (2, 2, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]])


def graph_sweep():
    rows = []
    for nx, ny, nz in product(range(1, 6), range(1, 6), range(2, 21)):
        shape = (nx, ny, nz)
        for label, pattern in PATTERNS.items():
            limit = cutoff(shape, pattern)
            cost = min_cost(shape, pattern)
            if (limit is None or nz <= limit) != (cost == 0):
                raise AssertionError((shape, pattern, cost))
            split = None
            if label == "uniform":
                excess = max(0, nz-nx-ny)
                split = min_cost(shape, pattern, leakage=False, splitting=True)
                if cost != (excess+1)//2 or split != excess:
                    raise AssertionError((shape, cost, split))
            rows.append(dict(nx=nx, ny=ny, lz=nz, pattern=label, max_lz=limit,
                             min_leakage_hops=cost, min_splitting_events=split))
    return rows


def exponents():
    data = []
    x = np.exp2(-np.arange(4., 19.))
    for shape in ((1, 1, 2), (1, 1, 7), (1, 1, 8), (2, 2, 4), (2, 2, 5), (2, 2, 6),
                  (2, 2, 10), (2, 2, 20), (2, 3, 12), (3, 3, 10), (4, 4, 10)):
        mode = PATTERNS["uniform"]
        for term in ("leakage", "splitting"):
            split = term == "splitting"
            k = min_cost(shape, mode, splitting=split, leakage=not split)
            t = np.array([offshell(shape, mode, 0., splitting=e) if split else offshell(shape, mode, e)
                          for e in x])
            slope = float(np.polyfit(np.log(x[-3:]), np.log(t[-3:]), 1)[0])
            if not np.all(t > 0.) or abs(slope-2*k) > .05:
                raise ArithmeticError((shape, term, k, t, slope))
            intermediate = float(np.polyfit(np.log(x[4:7]), np.log(t[4:7]), 1)[0])
            data.append(dict(shape=shape, term=term, predicted_power=2*k, slope=slope,
                             intermediate_slope=intermediate,
                             amplitudes=x.tolist(), transmission=t.tolist()))
    return data


def gauge_tests():
    results = []
    for shape in ((1, 1, 2), (1, 1, 6), (2, 2, 7), (3, 2, 8)):
        for eps, split in ((0., 0.), (.045, .04), (1., .04)):
            def measure(key, frame=False, basis="channels"):
                return offshell(shape, PATTERNS[key], eps, splitting=split, gauge=frame, basis=basis)
            t = measure("even")
            null = measure("even", True)
            odd = measure("uniform")
            np.testing.assert_allclose(null, t, rtol=3e-13, atol=0.)
            for key, value, frame in (("even", t, False), ("even", null, True), ("uniform", odd, False)):
                np.testing.assert_allclose(measure(key, frame, "valleys"), value,
                                           rtol=1.e-10, atol=t*1.e-26)
            if eps == 1. or shape == (1, 1, 2):
                np.testing.assert_allclose(odd, t, rtol=3.e-13, atol=0.)
            results.append(dict(shape=shape, leakage=eps, splitting=split, even=t, frame=null, odd=odd))
    return results


def run(wheel, digest, out):
    info = installed_wheel(wheel, digest)
    info.pop("package_path")
    rows = dict(source_sha256=sha256_file(__file__), wheel=info, numpy=np.__version__,
                scipy=scipy.__version__, convention="H[p,p+axis]", patterns=PATTERNS,
                algebra=algebra(), support=graph_sweep(), powers=exponents(), gauge=gauge_tests())
    atomic_write_json(out, rows)
    print(len(rows["support"]), len(rows["powers"]), len(rows["gauge"]),
          max(abs(r["predicted_power"]-r["slope"]) for r in rows["powers"]), sha256_file(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel", type=Path)
    p.add_argument("digest")
    p.add_argument("out", type=Path)
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
