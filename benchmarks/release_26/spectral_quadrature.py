"""Supplementary, resonance-directed check of the paired thermal integrals.

Spectral estimates guide the *initial panels only*. Evaluate the unchanged
energy-dependent self-energies and all dephasing probes at every real node.
Use two disjoint Legendre rules and the sum of panel-wise absolute differences.
This is distinct from the registered three-mesh procedure. A discrepancy is
reported alongside that result and never substituted into a registered pair.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy import linalg
from threadpoolctl import threadpool_limits

from column_panel import (a, c, read, sha256_file, ColumnDisorderConfig, ValleyControls,
                          canonical_json_sha256, installed_wheel)
from pole_reference import weights, quadrature, decompose
from kane3d.discovery.oracle.reciprocal import ReciprocalColumn
from kane3d.discovery.runner.portable import atomic_write_json


@dataclass(frozen=True)
class Settings:
    radius: float = 74.
    bin_kt: float = .65
    narrow_kt: float = .09
    coarse: int = 6
    fine: int = 12
    max_nodes: int = 160000
    atol: float = 1.e-24
    rtol: float = 2.e-5


def matrix(h, v):
    """Cartesian block matrix in the parity basis, one band at a time."""
    n = len(h[0])
    out = linalg.block_diag(*h)
    for i, w in enumerate(v):
        j = (i+1)*n
        out[j-n:j, j:j+n] = w
        out[j:j+n, j-n:j] = w.T
    np.testing.assert_allclose(out,out.T,rtol=0.,atol=2.e-15)
    return .5*(out+out.T)


def guesses(col, kT, lo, hi, opts):
    """Approximate resonance positions. No frozen width enters the integral.

    For normalized right eigenvectors the real parts of the eigenvalues lie
    within the Rayleigh interval of the Hermitian part. Tile only that range.
    An energy-dependent self-energy makes these estimates, not exact poles.
    """
    centers = []
    tiles = []
    for h, v in col.bands:
        if not col.gamma:
            z = decompose(h, v, col.lead).poles
            centers.extend(z[(z.real >= lo) & (z.real <= hi)])
            tiles.append(0)
            continue
        ham = matrix(h, v)
        ev = linalg.eigvalsh(ham, check_finite=False)
        a0, a1 = max(lo,ev[0]-kT/10), min(hi,ev[-1]+kT/10)
        if a1 <= a0:
            tiles.append(0)
            continue
        count = int(np.ceil((a1-a0)/(opts.bin_kt*kT)))
        tiles.append(count)
        edges = np.linspace(a0,a1,count+1)
        diag = np.diag_indices(len(ham))
        for left, right in zip(edges[:-1],edges[1:]):
            e = .5*(left+right)
            gamma = col._widths(np.array([e]),h).sum(axis=-1).reshape(-1)
            k = ham.astype(complex)
            k[diag] -= e+.5j*gamma
            z = linalg.eigvals(k, check_finite=False,overwrite_a=True)+e
            match = z[(z.real >= left) & (z.real < right)]
            if np.any(match.imag > 1.e-13):
                raise ArithmeticError("Nonpassive pole estimate")
            centers.extend(match)
    return np.asarray(centers,complex),tiles


def panels(col, ef, kT, bias, opts):
    extent = opts.radius+abs(bias)/(2*kT)
    lo, hi = ef-kT*extent, ef+kT*extent
    z,tiles = guesses(col,kT,lo,hi,opts)
    mid = abs(bias)/(2*kT)+9.
    screen = ef + .5*abs(bias) + 8*kT + .03
    coarse = np.linspace(-extent, extent, 2*int(np.ceil(extent/2))+1)
    core = np.linspace(-mid, mid, 2*int(np.ceil(mid/.58))+1)
    # Fixed thermal reporting cuts are integration boundaries, so no
    # trapezoid or histogram weighting is needed to measure the two tails.
    cuts = ef+kT*np.r_[coarse,core,-10.,10.,15.,20.,25.,30.,35.]
    narrow = z[-z.imag < opts.narrow_kt*kT]
    band = np.maximum(abs(narrow.imag),32*np.spacing(np.maximum(1.,abs(narrow.real))))
    hints = np.r_[z.real,narrow.real-3*band,narrow.real+3*band]
    edges = np.unique(np.r_[lo, hi, cuts, screen, hints])
    edges = edges[(edges>=lo) & (edges<=hi)]
    result = dict(tiles=tiles, estimated_centers=len(z), n_narrow=len(narrow),
                  min_halfwidth_eV=float(np.min(-z.imag)) if len(z) else None,
                  centers_sha256=hashlib.sha256(z.astype('<c16').tobytes()).hexdigest(),
                  initial_edges_sha256=a.array_digest(edges), panels=len(edges)-1)
    return np.column_stack((edges[:-1],edges[1:])),screen,result


def nodes(intervals, order):
    x,w = quadrature(order)
    left, right = intervals.T
    r = .5*(right-left)
    return ((left+r)[:,None]+r[:,None]*x).ravel(),(r[:,None]*w).ravel()


def measure(col, cfg, opts=Settings()):
    """Return integral, direct contribution and energy-resolved shares.

    The direct term is measured with the same nonzero self-energies.
    Switching off probes changes the Hamiltonian's effective resolvent.
    """
    ef = cfg.fermi_energy_eV
    kT = c.KB_EV_PER_K*cfg.temperature_K
    bias = cfg.bias_V
    group, screen, stats = panels(col,ef,kT,bias,opts)
    parts, contributions, differences = [],[],[]
    peak = dict.fromkeys(("unitarity","probe_balance","occupation_violation","reciprocity"),0.)
    hashes = hashlib.sha256()
    order = [opts.coarse,opts.fine]
    if opts.coarse >= opts.fine or not 0 < opts.rtol < 1:
        raise ValueError("Invalid quadrature settings")
    rounds = []
    neval = 0
    def integrate(intervals):
        nonlocal neval
        table = [nodes(intervals,n) for n in order]
        en = np.concatenate([i[0] for i in table])
        w = np.concatenate([i[1] for i in table])
        neval += len(en)
        spec = col.spectrum(en)
        for key in peak:
            peak[key] = max(peak[key],float(getattr(spec,key)))
        t = spec.transmission
        if np.any(t<0) or np.any(spec.coherent<0) or np.any(t < spec.coherent-1.e-15):
            raise ArithmeticError("Negative contribution")
        hashes.update(np.column_stack((en,w,t,spec.coherent)).astype('<f8').tobytes())
        thermal = weights(en,ef,kT,bias)*w[:,None]
        v = thermal*t[:,None]
        cut = len(intervals)*opts.coarse
        coarse = v[:cut].reshape(len(intervals),opts.coarse,2).sum(axis=1)
        u = (en-ef)/kT
        fine = np.column_stack((v,thermal[:,0]*spec.coherent,v[:,0]*u,
                    v[:,0]*(en>screen),v[:,0]*(abs(u)<=10),
                    *[v[:,0]*(u>q) for q in (15.,20.,25.,30.,35.)]))
        fine = fine[cut:].reshape(len(intervals),opts.fine,-1).sum(axis=1)
        return fine,abs(fine[:,:2]-coarse)

    for it in range(40):
        y,err = integrate(group)
        if it:
            parts,contributions,differences = parts[keep],contributions[keep],differences[keep]
            parts = np.concatenate((parts,group))
            contributions = np.concatenate((contributions,y))
            differences = np.concatenate((differences,err))
        else:
            parts,contributions,differences = group,y,err
        accum = contributions.sum(axis=0)
        sums = accum[:2]
        need = opts.atol+opts.rtol*abs(sums)
        violation = differences.sum(axis=0)/need
        rounds.append([neval,*sums.tolist(),*violation.tolist()])
        ok = bool(np.all(violation<=1.))
        if ok:
            break
        strength = (differences/need).max(axis=1)
        ranking = np.argsort(-strength,kind='stable')
        cumul = np.cumsum(strength[ranking])
        count = 1+np.searchsorted(cumul,.87*cumul[-1])
        chosen = ranking[:count]
        ab = parts[chosen]
        x = .5*ab.sum(axis=1)
        if (np.any(x <= ab[:,0]) or np.any(x >= ab[:,1])
                or neval+2*len(chosen)*sum(order)>opts.max_nodes):
            break
        keep = np.ones(len(parts),dtype=bool)
        keep[chosen] = False
        group = np.vstack((np.column_stack((ab[:,0],x)),np.column_stack((x,ab[:,1]))))
    q = float(sums[0])
    keys = ("direct_share","weighted_mean_kT","above_screen","within_10kT",
            "above_15kT","above_20kT","above_25kT","above_30kT","above_35kT")
    shape = dict(zip(keys,(accum[2:]/q).tolist())) if q else None
    res = bool(max(peak.values())<c.GATE_TOLERANCE)
    return dict(total=sums.tolist(), spectral=shape, mesh=stats, nodes=neval,
                final_panels=len(parts), samples_sha256=hashes.hexdigest(),
                attempts=rounds, absolute_indicator=differences.sum(axis=0).tolist(),
                defects=peak, conserved=res, converged=ok, passed=ok and res)


def solve(j, z, contract, out):
    key = j["id"]
    f = out/(key+".json")
    if (a.array_digest(z) != j["disorder_sha256"] or
        canonical_json_sha256(j["config"]) != j["config_sha256"]):
        raise ValueError(f"Corrupt input {key}")
    if f.exists():
        record = read(f)
        if (record["id"] != key or record["contract"] != contract or
            record["disorder_sha256"] != j["disorder_sha256"]):
            raise ValueError(f"Corrupt checkpoint {key}")
    else:
        t = time.perf_counter()
        cfg = ColumnDisorderConfig(**j["config"])
        if cfg.material not in ("PbSe","PbS") or cfg.temperature_K<1.:
            raise ValueError("Validated domain is PbS or PbSe above 1 K")
        record = dict(id=key, contract=contract, disorder_sha256=j["disorder_sha256"])
        with threadpool_limits(limits=1):
            rr = c._assemble_matched_column_realization(
                cfg, c.resolve_oracle_precision_policy("cpu-ci"), z_disorder_vector=z,
                valley_controls=ValleyControls(**j["controls"]))
            if rr["channel_spin_weight"] != 1.:
                raise ValueError("Unexpected spin convention")
            record["hamiltonian_sha256"] = a.array_digest(
                *[np.asarray(rr[k]) for k in ("h_slices","v_forward")])
            try:
                result = measure(ReciprocalColumn(cfg,rr), cfg, Settings(**contract["settings"]))
            except (ArithmeticError,np.linalg.LinAlgError) as exc:
                result = dict(passed=False, error=type(exc).__name__, message=str(exc))
            record.update(result, elapsed=time.perf_counter()-t)
            json.dumps(record,allow_nan=False)
            atomic_write_json(f,record)
    return dict(id=key, passed=record["passed"], sha256=sha256_file(f),
                nodes=record.get("nodes",0), seconds=round(record["elapsed"],2))


def run(wheel,digest,inputs,lock,out,workers=1,ids=(),strict=False):
    src = inputs/"manifest.json"
    manifest = read(src)
    if (sha256_file(src) != lock or manifest["schema"]!="kane3d.column-panel.v1" or
        sha256_file(inputs/"normals.npz")!=manifest["disorder_archive_sha256"]):
        raise ValueError("Unexpected panel")
    info = installed_wheel(wheel,digest)
    script = Path(__file__)
    files = [script,script.with_name("pole_reference.py"),script.with_name("column_panel.py")]
    host = dict(system=platform.system(),machine=platform.machine(),python=platform.python_version(),
                numpy=np.__version__,scipy=scipy.__version__)
    settings = (Settings(radius=81., bin_kt=.39, narrow_kt=.13, coarse=9, fine=17,
                         rtol=1.e-6, atol=1.e-25, max_nodes=240000) if strict else Settings())
    contract = dict(wheel=info["sha256"],files=info["verified_files"],host=host,manifest=lock,
                    prior=manifest["wheel_sha256"],code={x.name:sha256_file(x) for x in files},
                    settings=asdict(settings),order=["G_Q_G0","secant_G0"])
    jobs = [x for x in manifest["cases"] if not ids or x["id"] in ids]
    # The historical replay precedes the per-row config checksum.
    # Its complete manifest, including all config bytes, is already pinned.
    if manifest["purpose"]=="pilot_replay":
        for j in jobs:
            j.setdefault("config_sha256",canonical_json_sha256(j["config"]))
    if not jobs or (ids and set(ids)!={j["id"] for j in jobs}):
        raise ValueError("No such case")
    out.mkdir(exist_ok=True,parents=True)
    if (out/"contract.json").exists() and read(out/"contract.json")!=contract:
        raise ValueError("Checkpoint protocol mismatch")
    atomic_write_json(out/"contract.json",contract)
    rows = []
    with np.load(inputs/"normals.npz",allow_pickle=False) as ar, ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(solve,j,ar[j["vector"]],contract,out) for j in jobs]
        for f in as_completed(futures):
            rows.append(f.result())
            print(rows[-1],flush=True)
    filename = "done" if not ids else "subset_"+canonical_json_sha256(sorted(ids))[:16]
    atomic_write_json(out/(filename+".json"),dict(
        contract=contract,rows=sorted(rows,key=lambda x:x["id"])))
    if not all(r["passed"] for r in rows):
        raise SystemExit(2)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("inputs",type=Path)
    p.add_argument("lock")
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--ids",nargs="+",default=())
    p.add_argument("--strict",action="store_true")
    run(**vars(p.parse_args()))
