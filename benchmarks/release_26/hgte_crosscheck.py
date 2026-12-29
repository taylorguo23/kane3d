"""Independently check and join five separate HgTe edge measurements.

Two GPU sparse stencil windows, a CPU shift-invert spectrum, a pivoted
count at zero, and four counts bracketing each proposed pair. Keep all
old non-pivoted checks and every retry, including unstable counts.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import math

from hgte_edge_brackets import valid_count, within
from hgte_bloch import grid, key, sha256_file, atomic_write_json


def verify(b, reason):
    if not b:
        raise ValueError(reason)


def indexed(folder, expected, stem, sha):
    p = folder/("done_"+stem+".json")
    doc = json.loads(p.read_text(encoding="utf8"))
    verify(set(doc["index"])==set(expected),"Missing k points")
    contract = doc["contract"]
    verify(contract["wheel"]["sha256"]==sha and contract["wheel"]["package_path_checked"],"Wrong wheel")
    records = {}
    for k,item in doc["index"].items():
        path = folder/(k+".json")
        verify(item["sha256"]==sha256_file(path),"Raw checksum mismatch")
        r = json.loads(path.read_text(encoding="utf8"))
        verify(r["contract"]==contract and key(r["label"],r["k"])==k and
               all(r["checks"].values())==r["passed"]==item["passed"],"Row mismatch")
        for name in ("valence","conduction","gap"):
            if name in r:
                verify(math.isfinite(r[name]),"Invalid energy")
        records[k] = r
    return dict(data=records,index=doc["index"],digest=sha256_file(p),contract=contract)


def main(rtx,cloud,sparse,pivot,shifts,old_hash,new_hash,out):
    points = [key(label,k) for k in grid("ref") for label in ("neck25","neck30")]
    packets = {}
    for group,path in zip(("rtx","cloud","sparse","pivot","shifts"),(rtx,cloud,sparse,pivot,shifts)):
        bracket = group=="shifts"
        packets[group] = indexed(path,points,"brackets" if bracket else "ref",
                                 new_hash if bracket else old_hash)
    verify(packets["shifts"]["contract"]["source"]==packets["sparse"]["digest"],"Proposal mismatch")
    verify(packets["rtx"]["contract"]["source"]==packets["cloud"]["contract"]["source"]==
           packets["sparse"]["contract"]["source"],"Mismatched solver scripts")
    verify(packets["rtx"]["contract"]["tier"]=="local-rtx4060-smoke" and
           packets["cloud"]["contract"]["tier"]=="colab-t4" and
           packets["sparse"]["contract"]["tier"]=="cpu-ci","Unexpected device")
    failures = Counter()
    rows = []
    for name in points:
        a,b,c,d,e = [x["data"][name] for x in packets.values()]
        ident = c["geometry"]
        n = 8*ident["counts"]["active_anions"]
        verify(ident==d["geometry"] and c["occupied"]==d["result"]["nneg"]==e["occupation"]==n
               and d["result"]["shift_eV"]==0. and e["input"]==packets["sparse"]["index"][name]["sha256"],
               "Geometry, energy, or occupied count mismatch")
        verify(d["passed"] and e["passed"] and valid_count(d["result"]),"Bad pivoted factorization")
        verify(all(r["k"]==c["k"] and r["label"]==c["label"] for r in (a,b,d,e)),"Geometry key collision")
        verify(all(v for k,v in c["checks"].items() if k!="inertia") and
               c["inertia"]["passed"]==c["checks"]["inertia"] and max(c["residuals"])<1e-8,
               "Sparse residual check failed")
        failures.update(k for k,test in c["inertia"]["checks"].items() if not test)
        eps = e["contract"]["radius_eV"]
        verify(0<eps<=1.e-5 and e["valence"]==c["valence"] and e["conduction"]==c["conduction"] and
               within(e["counts"],n),"Incorrect bracket")
        retried = []
        for edge,attempts in e["results"].items():
            loc = c["valence" if edge[0]=="v" else "conduction"]
            loc += eps if edge[1]=="+" else -eps
            t = attempts[-1]
            verify([z["axis"] for z in attempts]==list(range(len(attempts))) and len(attempts)<=3 and
                   t["valid"] and valid_count(t) and t["shift_eV"]==loc and t["nneg"]==e["counts"][edge]
                   and sum(v["negative"] for v in t["layers"])==t["nneg"] and
                   sum(v["dimension"] for v in t["layers"])==c["active_dofs"],"Unstable or incomplete count")
            if len(attempts)>1:
                verify(not any(v["valid"] for v in attempts[:-1]),"Unnecessary retry")
                retried.append(edge)
        for r in (a,b):
            st = r["result"]["stoichiometry_details"]
            verify(r["passed"] and r["occupied"]==n and
                   st["n_active_anions"]==ident["counts"]["active_anions"] and
                   st["n_active_cations"]==ident["counts"]["active_cations"] and
                   r["active_dofs"]==ident["active_dofs"] and
                   r["result"]["max_residual_eV"]<1e-6,"Stencil check failed")
        for r in (a,b,c):
            verify(abs(r["gap"]-r["conduction"]+r["valence"])<1e-12,"Inconsistent direct gap")
        dev = {tag:max(abs(r[k]-s[k]) for k in ("valence","conduction","gap"))
               for tag,r,s in (("rtx_cloud",a,b),("rtx_sparse",a,c),("cloud_sparse",b,c))}
        verify(max(dev.values())<1e-6,"Edge disagreement")
        rows.append(dict(name=name,k=c["k"],label=c["label"],occupied=n,counts=e["counts"],
                         crossing_bonds=ident["wrap_bonds"],atoms=c["active_atoms"],dofs=c["active_dofs"],
                         valence=c["valence"],conduction=c["conduction"],gap=c["gap"],
                         retries=retried,pre_pivot=c["checks"]["inertia"],difference=dev,
                         sparse_residual_eV=max(c["residuals"]),
                         rtx_residual_eV=a["result"]["max_residual_eV"],
                         cloud_residual_eV=b["result"]["max_residual_eV"],
                         hashes={k:p["index"][name]["sha256"] for k,p in packets.items()}))
    summary = dict(points=len(rows), counts=4*len(rows),radius_eV=eps,
                   alternate_plane=sum(len(r["retries"]) for r in rows),
                   pre_pivot_failures=sum(not r["pre_pivot"] for r in rows),reasons=dict(failures),
                   max_delta_eV={k:max(r["difference"][k] for r in rows) for k in rows[0]["difference"]},
                   max_residual_eV={k:max(r[k+"_residual_eV"] for r in rows) for k in ("sparse","rtx","cloud")})
    verify(not out.exists(),"Reused output")
    atomic_write_json(out,dict(collector=sha256_file(__file__),summary=summary,
                      inputs={k:v["digest"] for k,v in packets.items()},rows=rows))
    print(sha256_file(out),summary)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in "rtx cloud sparse pivot shifts old_hash new_hash out".split():
        p.add_argument(name,type=str if name.endswith("_hash") else Path)
    main(**vars(p.parse_args()))
