"""Validate stored path classes and estimate paired distributions, separately by regime."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def verify(ok, key):
    if not ok:
        raise ValueError(key)


def reweight(key, deck, source, r, src):
    with np.load(deck/(key+".npz"),allow_pickle=False) as npz:
        w, n = npz["weights"], npz["visits"]
    with np.load(source/(key+".npz"),allow_pickle=False) as npz:
        e, a, t, d = (npz[k] for k in ("energy_eV","weights_eV","transmission","direct"))
    verify(len(e) == r["nodes"] and w.shape == (len(e),4) and n.shape == (len(e),2)
           and (w>=0.).all() and (n>=0.).all() and np.isfinite(n).all()
           and np.isfinite(w).all() and (a>=0).all(), key)
    verify(np.all(np.abs(w.sum(axis=1)-t) <= 1.e-11+1.e-7*t)
           and np.all(np.abs(w[:,0]-d) <= 1.e-11+1.e-7*d),key)
    verify(np.all(w[:,1:3]+w[:,3:4] <= n+1.e-10*t[:,None]+1.e-30),key)
    cfg = src["row"]["config"]
    kt = cfg["temperature_K"]*(1.380649e-23/1.602176634e-19)
    x = (e-cfg["fermi_energy_eV"])/kt
    b = abs(cfg["bias_V"])/(2.*kt)
    # Independent products of Fermi factors. Use detailed balance to avoid
    # subtracting two rounded occupation numbers in the low-energy tail.
    def f(s):
        return np.exp(-np.logaddexp(0.,s))
    der = a*f(x)*f(-x)/kt
    sec = a*f(x-b)*f(-x-b)*(-np.expm1(-2*b))/(2*b*kt) if b else der
    row = dict(id=key, parity=r["parity"], partition=r["partition"],
               mixed_width_fraction=r["intervalley_fraction"], nodes=len(e))
    for kind, field, thermal in (("linear","G_Q_G0",der),("secant","secant_G0",sec)):
        parts, visits = thermal@w, thermal@n
        total = parts.sum()
        verify(total>0. and abs(total-src["row"][field]) <= 1.e-22+1.e-9*total,key)
        q = parts / total
        verify(np.allclose(parts,r[kind]["parts"],rtol=1.e-9,atol=1.e-28)
               and np.allclose(visits/total,r[kind]["mean_visits"],rtol=1.e-9,atol=1.e-20)
               and abs(q[2:].sum()-r[kind]["any_shared"]) < 1.e-9,key)
        row[kind] = dict(total=float(total), direct=q[0], symmetric_only=q[1],
                         shared_only=q[2], both=q[3], any_shared=q[2]+q[3],
                         any_symmetric=q[1]+q[3], symmetric_visits=visits[0]/total,
                         shared_visits=visits[1]/total, shared_absolute=parts[2]+parts[3])
    return row


def stats(x):
    return dict(zip(("min","q25","median","q75","max"),np.quantile(x,[0,.25,.5,.75,1]).tolist()))


def group(rows):
    even = [r for r in rows if r["parity"] == 0]
    odd = [r for r in rows if r["parity"] == 1]
    verify(len(even)==len(odd)==32 and all(x["id"].rsplit("_",1)[0] == y["id"].rsplit("_",1)[0]
                    for x,y in zip(even,odd)), "Pairs mismatch")
    out = dict(pairs=len(even),mixed_width_fraction=stats([r["mixed_width_fraction"] for r in rows]))
    for m in ("linear","secant"):
        d = {}
        for k in even[0][m]:
            x,y = [np.array([r[m][k] for r in group]) for group in (even,odd)]
            d[k] = dict(even=stats(x),odd=stats(y),odd_above=int((y>x).sum()),
                        odd_below=int((y<x).sum()),diff=stats(y-x))
            if np.min(x)>0.:
                d[k]["ratio"] = stats(y/x)
        out[m]=d
    return out


def run(deck,index,manifest,analysis,source,out):
    if out.exists():
        raise FileExistsError(out)
    verify(sha(deck/"done.json") == index,"Wrong index")
    record = read(deck/"done.json")
    contract = record["contract"]
    verify(contract["analysis"] == analysis and contract["manifest"] == manifest
           and contract["classes"] == ["direct","symmetric_only","shared_only","both"]
           and contract["families"] == ["symmetric","shared"], "Invalid experiment")
    keys = {it["id"] for it in record["rows"]}
    partitions = ["PbSe_L20","PbSe_L10","PbS_L20","PbS_L10"]
    verify(len(record["rows"]) == 256 and keys == {
        f"{g}_{i:02d}_{parity}" for g in partitions for i in range(1,33)
        for parity in ("even","odd")}, "Missing columns")
    results = []
    peaks = dict.fromkeys(("max_delta","balance","sum_rule","reversal","reciprocity"),0.)
    for item in sorted(record["rows"],key=lambda r:r["id"]):
        key = item["id"]
        f,g = deck/(key+".json"), source/(key+".json")
        r,src = read(f),read(g)
        verify(sha(f)==item["sha256"] and sha(g)==r["original"] and r["contract"]==contract
               and r["id"] == key == src["id"] and src["manifest_sha256"] == manifest
               and r["parity"] == int(key.endswith("odd"))
               and r["partition"] == key.rsplit("_",2)[0]
               and sha(deck/(key+".npz"))==r["sha256"]
               and sha(source/(key+".npz"))==src["spectrum_sha256"]
               and r["hamiltonian"]==src["row"]["hamiltonian_sha256"],key)
        for k in peaks:
            verify(0. <= r[k] < 1.e-10,key)
            peaks[k]=max(peaks[k],r[k])
        results.append(reweight(key,deck,source,r,src))
    groups = {p:group([r for r in results if r["partition"]==p]) for p in partitions}
    result = dict(code=sha(Path(__file__)), index=index, contract=contract,
                  nodes=sum(r["nodes"] for r in results), peaks=peaks, groups=groups, cases=results)
    with out.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(sha(out),result["nodes"],peaks)
    for p,g in groups.items():
        s=g["linear"]["any_shared"]
        print(p, *(round(s[par]["median"],6) for par in ("even","odd")),s["odd_above"],
              g["linear"]["shared_absolute"]["odd_below"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("deck","index","manifest","analysis","source","out"):
        parser.add_argument(arg,type=Path if arg in ("deck","source","out") else str)
    run(**vars(parser.parse_args()))
