"""Separate quadrature effects within the screening model from model discrepancy."""
import argparse
from pathlib import Path
import numpy as np
from audit_screen import compare, ratios
from panel_results import read_pairs,read,sha256_file
from column_panel import atomic_write_json
from paired_statistics import stats


def refinement(root):
    fine=root/"refine2"
    base=root/"resolution"
    rows={}
    for f in read(fine/"done.json")["index"]:
        meta=fine/f["path"]
        r=read(meta)
        key=meta.stem.rsplit("_",1)[0]
        value=int(meta.stem.rsplit("_",1)[1])
        if key not in rows:
            rows[key]={}
            for m in (16,32,64,128,256,512,1024):
                coarse=base/f"{key}_{m:05d}.json"
                item=read(coarse)
                if m==1024 and r["contract"]["previous_sha256"]!=sha256_file(coarse):
                    raise ValueError("Incompatible initial refinement")
                npz=coarse.with_suffix(".npz")
                if sha256_file(npz)!=item["sha256"]:
                    raise ValueError("Corrupted energy data")
                with np.load(npz) as d:
                    rows[key][m]=(d["G_Q_G0"][:512],d["G_C_G0"][:512],item["n_energies"])
        if (f["sha256"]!=sha256_file(meta) or r["sha256"]!=sha256_file(meta.with_suffix(".npz"))
                or r["max_defect"]>=1.e-10 or r["backend"]!="cupy-nvrtc-c64-f64" or r["n"]!=512):
            raise ValueError("Incorrect fine energy data")
        with np.load(meta.with_suffix(".npz")) as data:
            rows[key][value]=(data["G_Q_G0"],data["G_C_G0"],r["n_energies"])
    audit={}
    for key,values in rows.items():
        q0,c0,max_n=values[max(values)]
        audit[key]=[]
        for m,(q,c,n) in sorted(values.items()):
            np.testing.assert_array_equal(c,c0)
            audit[key].append(dict(requested=m,actual=n,reference=max_n,n=len(q),median=float(np.median(q)),
                                   q=compare(q,q0),s=compare(ratios(q,c),ratios(q0,c0))))
        seq=audit[key]
        print(key,"max grid",max_n,"q_med/95 vs finest, at 16/1024/half",
              [(x["actual"],round(x["q"]["median_rel"],6),round(x["q"]["p95_rel"],6))
               for x in [seq[0],seq[6],seq[-2]]])
    return audit


def run(inputs,full,screen,out):
    m,rows,ledger=read_pairs(inputs,full)
    if m["purpose"]!="reduced_full" or not ledger["complete"] or ledger["completed"]!=16:
        raise ValueError("Incomplete stratified panel")
    groups={}
    for record in m["cases"]:
        r=rows[record["id"]]
        key=f"{r['config']['lz']}_"+("odd" if r["config"]["biplane_step_parity"] else "even")
        q,c=record["reduced_coarse"]
        qf,cf=record["reduced_fine"]
        groups.setdefault(key,[]).append(dict(
            id=record["id"],rank_bin=record["rank_bin"],index=record["batch_index"],
            vector_sha256=record["disorder_sha256"],full_q=r["G_Q_G0"],full_c=r["G_C_G0"],
            screen_q=r["screen_G_Q_G0"],coarse_q=q,coarse_c=c,fine_q=qf,fine_c=cf,
            full_s=r["suppression"],coarse_s=ratios(q,c),fine_s=ratios(qf,cf)))
    report={}
    for key,values in groups.items():
        if [r["rank_bin"] for r in values]!=list(range(1,9)):
            raise ValueError("Expected eight fixed bins")
        def col(k):
            return np.array([r[k] for r in values])
        checks={}
        for column in ("q","c","s"):
            b=col("full_"+column)
            for mode in ("coarse","fine"):
                x=col(mode+"_"+column)
                checks[mode+"_"+column]=dict(ratio=stats(x/b),**compare(x,b))
        checks["screen_q"]=dict(ratio=stats(col("screen_q")/col("full_q")),
                                **compare(col("screen_q"),col("full_q")))
        print(key,"fine q, c, s median ratio to full and rho",
              *(tuple(round(m,6) if m is not None else None for m in
                 (checks["fine_"+k]["ratio"]["median"],checks["fine_"+k]["rho"])) for k in "qcs"))
        report[key]=dict(rows=values,comparison=checks)
    # The fixed odd strata include their paired controls, not a representative sample.
    count={}
    for lz in (10,20):
        a=groups[f"{lz}_even"]
        b=groups[f"{lz}_odd"]
        if [r["vector_sha256"] for r in a]!=[r["vector_sha256"] for r in b]:
            raise ValueError("Different disorder")
        count[lz]={mode:sum(y[mode+"_q"]<x[mode+"_q"] for x,y in zip(a,b))
                   for mode in ("coarse","fine","full")}
    audit=refinement(screen)
    atomic_write_json(out,dict(schema="kane3d.screen-audit.v1",selection=m["context"],
             ledger=ledger,comparisons=report,odd_lower_counts=count,
             grid_extended=audit,source_sha256=sha256_file(__file__),
             extended_sha256=sha256_file(screen/"refine2"/"done.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("inputs","full","screen","out"):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
