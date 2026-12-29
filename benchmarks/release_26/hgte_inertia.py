"""Count occupied states by pivoted Hermitian layer elimination.

The nearest-neighbour zincblende model couples quarter-cell planes cyclically.
Keep a boundary plane until the end. Eliminate one principal block at a time,
counting the signs of Bunch-Kaufman pivots and carrying the Schur complement.
This checks occupation at a stated energy without stochastic DOS integration.
It is a floating-point check, not a rigorous interval eigenvalue enclosure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.linalg.lapack import zhesv
from threadpoolctl import threadpool_limits

from hgte_bloch import (generate,assemble,compare,key,grid,installed_wheel,
                        sha256_file,atomic_write_json,LABELS)


def signs(ld,ipiv):
    """LAPACK lower-storage pivot blocks use adjacent negative indices."""
    diag = np.diag(ld).real
    k = np.flatnonzero(ipiv<0)
    if (len(k)%2 or not np.array_equal(k[0::2]+1,k[1::2])
            or not np.array_equal(ipiv[k[::2]],ipiv[k[1::2]])):
        raise ArithmeticError("Unrecognized Bunch-Kaufman pivots")
    i = k[::2]
    blocks = np.zeros((len(i),2,2),complex)
    blocks[:,0,0] = diag[i]
    blocks[:,1,1] = diag[i+1]
    blocks[:,1,0] = ld[i+1,i]
    blocks[:,0,1] = blocks[:,1,0].conj()
    pivots = np.r_[diag[ipiv>0],np.linalg.eigvalsh(blocks).ravel()]
    if len(pivots)!=len(diag):
        raise ArithmeticError("Pivot count mismatch")
    return int(np.sum(pivots<0)),float(np.min(abs(pivots))),len(i)


def factor(a,b,rng):
    n = len(a)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ArithmeticError("Invalid layer")
    asym = float(np.max(abs(a-a.conj().T))/max(1.,np.max(abs(a))))
    sym = np.asfortranarray(.5*(a+a.conj().T))
    # Include two unrelated right hand sides in each solve to check
    # backward error even at disconnected layers and the last block.
    probes = rng.standard_normal((n,2))+1j*rng.standard_normal((n,2))
    rhs = np.asfortranarray(np.hstack([b,probes]))
    ld,perm,sol,status = zhesv(sym,rhs,lower=1,lwork=96*n,overwrite_a=True,overwrite_b=True)
    if status:
        raise ArithmeticError(f"Singular Hermitian block or invalid input at {status}")
    neg,pivot,pairs = signs(ld,perm)
    residual = np.linalg.norm(a@sol[:,-2:]-probes)/np.linalg.norm(probes)
    if b.size:
        x = rng.standard_normal((b.shape[1],2))+1j*rng.standard_normal((b.shape[1],2))
        res = a@(sol[:,:-2]@x)-b@x
        residual = max(residual,np.linalg.norm(res)/max(1.,np.linalg.norm(b@x)))
    return sol[:,:-2],dict(dimension=n,negative=neg,min_abs_pivot=pivot,pairs=pairs,
                           asymmetry=asym,solve_error=float(residual))


def inertia(h,plane,*,shift=0.,seed=10984231):
    """The ordering contains one plane label per active orbital."""
    n = h.shape[0]
    if h.shape!=(n,n) or len(plane)!=n:
        raise ValueError("Dimension mismatch")
    tags,count = np.unique(plane,return_counts=True)
    tags = np.roll(tags,-int(np.argmin(count)))
    ix = [np.flatnonzero(plane==p) for p in tags]
    if len(tags)<3:
        raise ValueError("At least three layers required")
    position = np.empty(n,int)
    for j,q in enumerate(ix):
        position[q] = j
    row,col = h.nonzero()
    steps = np.abs(position[row]-position[col])
    if np.any((steps>1)&(steps!=len(tags)-1)):
        raise ValueError("Hamiltonian is not cyclic block tridiagonal")
    del row,col,steps
    def block(i,j):
        return h[ix[i]][:,ix[j]].tocsr()
    def diagonal(i):
        m = block(i,i).toarray()
        m[np.diag_indices(len(m))] -= shift
        return m

    rng = np.random.default_rng(seed)
    records = []
    start = diagonal(0)
    current = diagonal(1)
    coupling = block(1,0).toarray()
    width = len(start)
    for i in range(1,len(tags)):
        last = i==len(tags)-1
        link = None if last else block(i,i+1)
        rhs = coupling if last else np.hstack((coupling,link.toarray()))
        solution,record = factor(current,rhs,rng)
        record.update(layer=int(tags[i]),offdiag_error=0.)
        start -= coupling.conj().T @ solution[:,:width]
        if not last:
            cross = link.getH()@solution[:,:width]
            alt = solution[:,width:].conj().T@coupling
            record["offdiag_error"] = float(np.max(abs(cross-alt))/max(1.,np.max(abs(cross))))
            coupling = block(i+1,0).toarray()-cross
            current = diagonal(i+1)-link.getH()@solution[:,width:]
        records.append(record)
    _,record = factor(start,np.empty((width,0),complex),rng)
    record.update(layer=int(tags[0]),offdiag_error=0.)
    records.append(record)
    if sum(v["dimension"] for v in records)!=n:
        raise ArithmeticError("Incomplete elimination")
    return dict(layers=records,nneg=sum(r["negative"] for r in records),
                min_abs_pivot=min(r["min_abs_pivot"] for r in records),
                pairs=sum(r["pairs"] for r in records),shift_eV=shift,
                max_residual=max(r["solve_error"] for r in records),
                max_asymmetry=max(max(r["asymmetry"],r["offdiag_error"]) for r in records))


def run(wheel,digest,out,labels,path="anchor",shift=0.,axis=0):
    w = installed_wheel(wheel,digest)
    w.pop("package_path")
    code = {f:sha256_file(Path(__file__).with_name(f)) for f in
            ("hgte_bloch.py","hgte_edges.py","hgte_reference.py","hgte_inertia.py")}
    contract = dict(wheel=w,numpy=np.__version__,scipy=scipy.__version__,
                    code=code,shift_eV=shift,axis=axis)
    out.mkdir(exist_ok=True,parents=True)
    index = {}
    for k in grid(path):
        for label in labels:
            name = key(label,k)
            dst = out/(name+".json")
            if dst.exists():
                row = json.loads(dst.read_text(encoding="utf8"))
                if row["contract"]!=contract or row["label"]!=label or row["k"]!=list(k):
                    raise ValueError("Incompatible point")
            else:
                tic = time.perf_counter()
                q,st = generate(label,k)
                model,h,arrays,spec = assemble(q,st,k)
                test = compare(model,h,st)
                plane = np.rint(40.*arrays["xyz_nm"][:,axis]/spec["lattice_A"]).astype(int)
                result = inertia(h,np.repeat(plane%(4*spec["repeat"][axis]),10),shift=shift)
                checks = dict(occupation=result["nneg"]==spec["occupied"],
                              residual=result["max_residual"]<1.e-8,hermitian=test["hermiticity"]<1.e-13,
                              action=max(test["action"])<1.e-12,
                              pivots=result["min_abs_pivot"]>1.e-9,
                              symmetric=result["max_asymmetry"]<1.e-8)
                row = dict(label=label,k=k,contract=contract,geometry=spec,operator=test,
                           result=result,checks=checks,passed=all(checks.values()),seconds=time.perf_counter()-tic)
                row = json.loads(json.dumps(row,allow_nan=False,default=lambda x:x.tolist()))
                atomic_write_json(dst,row)
            x = row["result"]
            index[name] = dict(passed=row["passed"],sha256=sha256_file(dst))
            print(name,x["nneg"],row["geometry"]["occupied"],x["max_residual"],x["max_asymmetry"],
                  round(row["seconds"],3),row["passed"],flush=True)
    atomic_write_json(out/("done_"+path+".json"),dict(contract=contract,index=index))
    if not index or not all(v["passed"] for v in index.values()):
        raise SystemExit(2)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("out",type=Path)
    p.add_argument("labels",choices=LABELS,nargs="+")
    p.add_argument("--path",default="anchor")
    p.add_argument("--shift",type=float,default=0.)
    p.add_argument("--axis",type=int,choices=(0,1,2),default=0)
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
