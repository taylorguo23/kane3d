"""Localize a scattering residual on the exact Legendre mesh.

Keep every original flux failure. Re-solve points in offending slices using
dense pivoted LU and residual refinement with platform long doubles.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from threadpoolctl import threadpool_limits

import spectral_quadrature as Q
from column_panel import (a, c, read, sha256_file, installed_wheel, atomic_write_json,
                          ColumnDisorderConfig, ValleyControls)
from kane3d.discovery.oracle.reciprocal import ReciprocalColumn, _exclude_islands, _probe_response


def dense_solve(col, e):
    """Compute flux and terminal transmissions using a square, dense inverse."""
    dim = 4*col.n*col.lz
    d = 4*col.n
    eye = np.eye(dim)
    ext = np.clongdouble
    p = 2*col.n*col.lz
    trees = np.zeros((2, p, p))
    diagnostics = [[], []]
    for h, v in col.bands:
        w = col._widths(np.array([e]), h)[0].reshape(dim, 2)
        z = np.zeros((dim, p))
        row = np.arange(dim)
        for t in (0, 1):
            z[row, row//4*2+t] = w[:, t]
        # Use actual upper and lower blocks. Avoid symmetrizing away roundoff.
        H = np.zeros_like(eye)
        for i in range(col.lz):
            sl = slice(i*d, (i+1)*d)
            H[sl, sl] = h[i]
            if i+1 < col.lz:
                sr = slice((i+1)*d, (i+2)*d)
                H[sl, sr], H[sr, sl] = v[i], v[i].T
        gamma = w.sum(axis=1)
        M = (e*eye-H) + .5j*np.diag(gamma)
        fac = lu_factor(M)
        A = M.astype(ext)
        G = lu_solve(fac, eye).astype(ext)
        for i in range(2):
            if i:
                for _ in range(2):
                    G += lu_solve(fac, (eye-A@G).astype(np.complex128)).astype(ext)
            defect = eye - A@G
            relative = np.max(abs(defect))/(np.max(abs(A))*np.max(abs(G)))
            left = G[:, :d]
            refl = np.eye(d) - 1j*col.lead*left[:d]
            transmitted = left[d:]
            flux = refl.conj().T@refl - np.eye(d)
            flux += col.lead*transmitted.conj().T@(gamma[d:, None]*transmitted)
            diagnostics[i].append(dict(inverse_max=float(np.max(abs(G))),
                    residual=float(np.max(abs(defect))), relative=float(relative),
                    flux_frobenius=float(np.sqrt(np.sum(abs(flux)**2)))))
            trees[i] += z.T @ np.asarray(abs(G)**2, dtype=float) @ z
    records = []
    for i, tree in enumerate(trees):
        T = tree[None].copy()
        _exclude_islands(T, col.n)
        total, direct, balance, violation, _ = _probe_response(T, col.n)
        records.append(dict(bands=diagnostics[i], total=float(total[0]),
                      coherent=float(direct[0]), balance=balance, violation=violation,
                      flux=float(np.linalg.norm([r["flux_frobenius"] for r in diagnostics[i]]))))
    return records


class Locator(ReciprocalColumn):
    def _chunk(self, energy):
        raw = super()._chunk(energy)
        if raw.unitarity > self.threshold:
            for i, e in enumerate(energy):
                result = super()._chunk(np.array([e]))
                one = dict(energy=float(e), flux=result.unitarity, total=float(result.transmission[0]),
                           direct=float(result.coherent[0]), batch=int(len(energy)),
                           batch_value=float(raw.transmission[i]))
                self.events.append(one)
        return raw


def run(wheel, digest, folder, lock, case, prior, prior_digest, output):
    wh = installed_wheel(wheel, digest)
    if (sha256_file(folder/"manifest.json") != lock or sha256_file(prior) != prior_digest
            or output.exists()):
        raise ValueError("Unexpected source or existing output")
    manifest, prev = read(folder/"manifest.json"), read(prior)
    if (sha256_file(folder/"normals.npz") != manifest["disorder_archive_sha256"]
            or prev["contract"]["wheel"] != digest
            or prev["contract"]["manifest"] != lock or prev["id"] != case
            or sha256_file(Path(Q.__file__)) != prev["contract"]["code"]["spectral_quadrature.py"]):
        raise ValueError("Inconsistent source records")
    j, = [item for item in manifest["cases"] if item["id"] == case]
    with np.load(folder/"normals.npz", allow_pickle=False) as f:
        z = f[j["vector"]]
    if a.array_digest(z) != j["disorder_sha256"]:
        raise ValueError("Unexpected disorder")
    cfg = ColumnDisorderConfig(**j["config"])
    with threadpool_limits(limits=1):
        rr = c._assemble_matched_column_realization(
            cfg, c.resolve_oracle_precision_policy("cpu-ci"), z_disorder_vector=z,
            valley_controls=ValleyControls(**j["controls"]))
        if a.array_digest(*[np.asarray(rr[k]) for k in ("h_slices","v_forward")]) != prev["hamiltonian_sha256"]:
            raise ValueError("Different Hamiltonian")
        col = Locator(cfg, rr)
        col.events = []
        col.threshold = .60 * c.GATE_TOLERANCE
        replay = Q.measure(col, cfg, Q.Settings(**prev["contract"]["settings"]))
        match = replay["samples_sha256"] == prev["samples_sha256"]
        print("exact replay", match, replay["defects"], len(col.events), flush=True)
        events = sorted(col.events, key=lambda e: -e["flux"])
        selected = [e for e in events if e["flux"] >= col.threshold]
        if events and not selected:
            selected = [events[0]]
        for r in selected:
            r["lu"], r["refined"] = dense_solve(col, r["energy"])
            r["rel_difference"] = abs(r["total"]/r["refined"]["total"]-1.)
            print(r["energy"], r["flux"], r["lu"]["flux"], r["refined"]["flux"],
                  r["rel_difference"], flush=True)
    result = dict(verified=wh, script=sha256_file(Path(__file__)), prior=prior_digest,
                  longdouble_eps=float(np.finfo(np.longdouble).eps), samples_match=match,
                  threshold=col.threshold, replay=replay, failures_checked=len(selected), events=events)
    atomic_write_json(output, result)
    if not match or not selected:
        raise SystemExit(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("wheel", "digest", "folder", "lock", "case", "prior", "prior_digest", "output"):
        p.add_argument(key, type=Path if key in ("wheel", "folder", "prior", "output") else str)
    run(**vars(p.parse_args()))
