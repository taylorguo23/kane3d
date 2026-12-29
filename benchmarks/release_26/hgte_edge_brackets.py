"""Numerical counts immediately below and above proposed Bloch band edges.

A successful point tests whether eigenvalues N and N+1 fall within the
requested windows. Numerical factorization and geometry checks are reported
separately. This is not an interval proof or a global search in k.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from hgte_inertia import (inertia, assemble, compare, generate, key, installed_wheel,
                          sha256_file, atomic_write_json)


def valid_count(r):
    return bool(r["max_residual"] < 1e-8 and r["max_asymmetry"] < 1e-8
                and r["min_abs_pivot"] > 1e-9)


def within(counts, n):
    return bool(counts["v-"] < n == counts["v+"] == counts["c-"] < counts["c+"])


def check(inputs, out, contract, name, item):
    dest = out/(name+".json")
    if dest.exists():
        r = json.loads(dest.read_text())
        if r["contract"]!=contract or r["input"]!=item["sha256"]:
            raise ValueError("Resume mismatch")
        return name,r
    path = inputs/(name+".json")
    if sha256_file(path)!=item["sha256"]:
        raise ValueError("Source mismatch")
    ref = json.loads(path.read_text())
    k,label = tuple(ref["k"]),ref["label"]
    if (key(label,k)!=name or item["passed"]!=ref["passed"] or
            not all(b for a,b in ref["checks"].items() if a!="inertia")):
        raise ValueError("Require usable proposed energies")
    eps = contract["radius_eV"]
    ev,ec = ref["valence"],ref["conduction"]
    if not np.isfinite([ev,ec]).all() or not ev+eps<ec-eps:
        raise ValueError("Overlapping proposed bands")
    with threadpool_limits(limits=1):
        start = time.perf_counter()
        q,st = generate(label,k)
        model,h,a,spec = assemble(q,st,k)
        test = compare(model,h,st)
        n = int(spec["occupied"])
        if not n == ref["occupied"] == 8*spec["counts"]["active_anions"]:
            raise ValueError("Incorrect occupation convention")
        if spec["active_dofs"]!=ref["active_dofs"]:
            raise ValueError("Size mismatch")
        counts,records = {},{}
        for edge,shift in (("v-",ev-eps),("v+",ev+eps),("c-",ec-eps),("c+",ec+eps)):
            trials = []
            for axis in (0,1,2):
                plane = np.rint(40*a["xyz_nm"][:,axis]/spec["lattice_A"]).astype(int)
                plane = np.repeat(plane%(4*spec["repeat"][axis]),10)
                try:
                    r = inertia(h,plane,shift=shift)
                    trials.append(dict(axis=axis,valid=valid_count(r),**r))
                except ArithmeticError as e:
                    trials.append(dict(axis=axis,valid=False,reason=str(e)))
                if trials[-1]["valid"]:
                    counts[edge] = trials[-1]["nneg"]
                    break
            records[edge] = trials
        tests = dict(operator=test["hermiticity"]<1e-13 and max(test["action"])<1e-12,
                     stable=len(counts)==4, ordered=len(counts)==4 and within(counts,n))
        r = dict(contract=contract, label=label,k=k,input=item["sha256"],source_passed=item["passed"],
                 valence=ev,conduction=ec,occupation=n,operator=test,
                 counts=counts,results=records,checks=tests,passed=all(tests.values()),
                 seconds=time.perf_counter()-start)
        r = json.loads(json.dumps(r,allow_nan=False,default=lambda x:x.tolist()))
        atomic_write_json(dest,r)
        return name,r


def run(wheel,digest,manifest,source_digest,out,radius,workers):
    w = installed_wheel(wheel,digest)
    w.pop("package_path")
    if not (0<radius<=.001 and sha256_file(manifest)==source_digest):
        raise ValueError("Check radius and source manifest")
    scripts = ("hgte_bloch.py","hgte_edges.py","hgte_reference.py","hgte_inertia.py",
               "hgte_edge_brackets.py")
    contract = dict(source=source_digest,wheel=w,numpy=np.__version__,scipy=scipy.__version__,
                    radius_eV=radius,code={s:sha256_file(Path(__file__).with_name(s)) for s in scripts})
    out.mkdir(parents=True,exist_ok=True)
    index = json.loads(manifest.read_text())["index"]
    if not index or not all(Path(k).name==k and k.startswith("neck") for k in index):
        raise ValueError("Invalid case list")
    rows = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(check,manifest.parent,out,contract,k,x) for k,x in index.items()]
        for task in as_completed(tasks):
            name,r = task.result()
            rows[name] = dict(sha256=sha256_file(out/(name+".json")),passed=r["passed"])
            print(name,r["counts"],r["checks"],round(r["seconds"],1),flush=True)
    atomic_write_json(out/"done_brackets.json",
                      dict(contract=contract,index={k:rows[k] for k in sorted(rows)}))
    if not all(r["passed"] for r in rows.values()):
        raise SystemExit(2)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("manifest",type=Path)
    p.add_argument("source_digest")
    p.add_argument("out",type=Path)
    p.add_argument("--radius",type=float,default=1.e-5)
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))
