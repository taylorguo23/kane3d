"""Check energy refinement and preselect a deterministic reduced/full comparison."""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from column_panel import write_panel, read, sha256_file, atomic_write_json
from replay_screen import load_raw
from kane3d.discovery.runner import portable as p

FLOOR = 1.e-10


def ratios(q, c):
    return (c + FLOOR)/(q + FLOOR)


def compare(a,b):
    a,b = np.asarray(a), np.asarray(b)
    if len(a)!=len(b) or not np.isfinite([a,b]).all() or np.min([a,b])<0:
        raise ValueError("Invalid vectors")
    err = abs(a-b)/np.maximum(abs(b), 1.e-300)
    idx = [set(np.argsort(-x,kind="stable")[:max(1,len(x)//20)]) for x in (a,b)]
    rho = float(spearmanr(a,b).statistic) if np.ptp(a) and np.ptp(b) else None
    return dict(median_rel=float(np.median(err)),p95_rel=float(np.quantile(err,.95)),
                max_rel=float(err.max()),rho=rho,top_5pct_overlap=len(idx[0]&idx[1])/len(idx[0]),
                n_within_point002=int(np.sum(err<=.002)))


def fetch(grid,ref,cfg,vhash,whash,lz,key,m):
    name=f"{key}_{lz}_{m:05d}"
    src=grid/(name+".json")
    file=grid/(name+".npz")
    d=read(src)
    rule=d["contract"]
    if (ref[src.name]!=sha256_file(src) or rule["normal_sha256"]!=vhash or rule["config"]!=cfg.to_dict()
            or rule["wheel_sha256"]!=whash or d["sha256"]!=sha256_file(file)
            or max(d["hermiticity"],d["incident_flux_residual"]) >= 1.e-10
            or rule["key"]!=key or rule["energies_requested"]!=m):
        raise ValueError("Mismatched energy-grid batch")
    with np.load(file) as f:
        q,c = f["G_Q_G0"], f["G_C_G0"]
    if len(q)!=len(c) or len(c)!=rule["n"]:
        raise ValueError("Batch size mismatch")
    return q,c,d


def process(directory, streams, wheel, output, panel=None):
    grid=directory/"resolution"
    ref={s["path"]:s["sha256"] for s in read(grid/"done.json")["index"]}
    counts=[16,32,64,128,256,512,1024]
    whash=sha256_file(wheel)
    context=dict(refinement_max_requested=counts[-1],floor_G0=FLOOR,
                 rule="Midpoints of eight equal rank bins ordered by 16-node odd S. Retain both parities.",
                 selection_script_sha256=sha256_file(__file__),reduced_screen_wheel_sha256=whash,
                 resolution_sha256=sha256_file(grid/"done.json"),streams_sha256=sha256_file(streams))
    groups,vectors,rows={}, {}, []
    with np.load(streams) as frozen:
        for lz, subdir in [(10,"screen4096"), (20,"screen20")]:
            indices=None
            for key in ("A2_odd","A2_even","A0","A1"):
                cfg=p.screen_cases(lz)[key]
                z,info,raw,contract=load_raw(directory/subdir,frozen,key,cfg)
                if contract["wheel_sha256"]!=whash:
                    raise ValueError("Wheel mismatch")
                data=[fetch(grid,ref,cfg,info["sha256"],whash,lz,key,m) for m in counts]
                q0,c0=data[0][:2]
                q1,c1=data[-1][:2]
                for expected,k in [(q0,"G_Q_G0"),(c0,"G_C_G0")]:
                    np.testing.assert_allclose(np.concatenate([d[k] for _,_,d in raw]),expected,rtol=1e-12,atol=0)
                groups[f"{key}_{lz}"]=[]
                for m,(q,c,record) in zip(counts,data):
                    np.testing.assert_array_equal(c,c1)
                    score=ratios(q,c)
                    groups[f"{key}_{lz}"].append(dict(
                        n=len(q),requested=m,actual=record["n_energies"],backend=record["backend"],
                        sha256=record["sha256"],q50=float(np.median(q)),c50=float(np.median(c)),
                        score50=float(np.median(score)),n_below=int(np.sum(q<=FLOOR)),
                        time_s=record["performance"]["synchronized_seconds"],
                        q=compare(q,q1),s=compare(score,ratios(q1,c1))))
                if key=="A2_odd":
                    order=np.argsort(ratios(q0,c0),kind="stable")
                    indices=order[(np.arange(8)*2+1)*len(q0)//16]
                if key.startswith("A2"):
                    for order,i in enumerate(indices):
                        pair=f"rank_L{lz}_{order+1:02d}"
                        if pair in vectors:
                            np.testing.assert_array_equal(vectors[pair],z[i])
                        vectors[pair]=z[i]
                        rows.append(dict(id=pair+"_"+key[3:],pair=pair,vector=pair,config=cfg.to_dict(),
                                     partition="reduced_full",batch_index=int(i),rank_bin=order+1,
                                     reduced_coarse=[float(q0[i]),float(c0[i])],
                                     reduced_fine=[float(q1[i]),float(c1[i])]))
    if panel:
        print(write_panel(panel,purpose="reduced_full",wheel=wheel,rows=rows,vectors=vectors,context=context))
    atomic_write_json(output,dict(context=context,groups=groups))
    for key,seq in groups.items():
        print(key,seq[0]["actual"],seq[-1]["actual"],"q50, q95, rho, rho_s, overlap, q95_half",
              *(round(r,5) if r is not None else None for r in
                [seq[0]["q"]["median_rel"],seq[0]["q"]["p95_rel"],seq[0]["q"]["rho"],
                 seq[0]["s"]["rho"],seq[0]["s"]["top_5pct_overlap"],seq[-2]["q"]["p95_rel"]]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("directory","streams","wheel","output","--panel"):
        parser.add_argument(name,type=Path)
    process(**vars(parser.parse_args()))
