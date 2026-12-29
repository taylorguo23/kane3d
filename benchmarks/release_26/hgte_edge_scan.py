"""Stoichiometric edge check on an axial Bloch line through HgTe arrays.

Save each result, including failed windows. A direct gap on this sampled
line does not establish the fundamental gap over the Brillouin zone.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from hgte_edges import (DeviceUsage, atomic_write_json, certificate, device,
    find_qd_band_edges_stoichiometric, installed_wheel, sha256_file)
from hgte_reference import generate


def one(label, kx, cp, settings):
    q,st=generate(label,(kx,0.,0.))
    trim=abs(2*kx-round(2*kx))<1.e-12
    bases=dict(active_atoms=st.n_active_atoms,reserved_slots=st.n_atoms,
               active_dimension=st.n_active_dofs,reserved_dimension=st.dimension,
               mask_sha256=hashlib.sha256(np.packbits(q.region_mask("active"))).hexdigest())
    with DeviceUsage(cp) as perf:
        result=find_qd_band_edges_stoichiometric(st,**settings)
    v,c=[result.pop(key+"_result") for key in ("vbm","cbm")]
    certs=[certificate(v,st,"both" if v is c else "valence",settings["backend"])]
    if v is not c:
        certs.append(certificate(c,st,"conduction",settings["backend"]))
    residual=max(max(x["cpu_residuals_eV"]) for x in certs)
    orth=max(x["orthogonality"] for x in certs)
    tests=dict(verified=all(result[k] for k in ("converged","interband_verified","window_certified")),
               residual=residual<=1.e-6 and result["max_residual_eV"]<=1.e-6,
               orthogonality=orth<1.e-7,kramers=(not trim or result["kramers_eV"]<=1.e-5),
               at_trim=all(bool(x.is_trim_k_point)==trim for x in (v,c)),
               character=(result["vbm_character"]["anion_p"]>.5 and
                          result["vbm_character"]["cation_s"]<.25 and
                          result["cbm_character"]["cation_s"]>.25))
    return dict(geometry=bases,result=result,certificates=certs,trim=trim,cpu_max_residual_eV=residual,
                timing=perf.summary(),checks=tests,passed=all(tests.values()))


def run(wheel,digest,out,tier,labels,*,kx=(0.,.5,.25,.125,.375),dtype="c128",size=14,outer=7):
    info=installed_wheel(wheel,digest)
    info.pop("package_path")
    cp,hw=device(tier)
    settings=dict(backend="gpu" if cp else "cpu", dtype=dtype, ritz_dtype="c128",
                  subspace_dim=size,max_outer_iters=outer,tol=1.e-6,kramers_tol=1.e-5,
                  kpm_moments=512,kpm_random=4,compute_dipoles=True,compute_ipr=True,seed=1729)
    code={key:sha256_file(Path(__file__).with_name(key)) for key in
          ("hgte_edge_scan.py","hgte_reference.py","hgte_edges.py")}
    contract=dict(wheel=info,device=hw,tier=tier,settings=settings,source=code,python=platform.python_version(),
                  numpy=np.__version__,scipy=scipy.__version__)
    out.mkdir(exist_ok=True,parents=True)
    done={}
    for point in kx:
        for label in labels:
            if not (0.<=point<=.5 and label in ("small","array","neck10","neck15","neck20","neck25","neck30")):
                raise ValueError("Unexpected point or geometry")
            key=f"{label}-kx{point:g}"
            dst=out/(key+".json")
            if dst.exists():
                row=json.loads(dst.read_text(encoding="utf8"))
                if row["contract"]!=contract or row["kx"]!=point or row["label"]!=label:
                    raise ValueError("Mismatched edge scan")
            else:
                try:
                    data=one(label,point,cp,settings)
                except (RuntimeError,ArithmeticError,ValueError) as exc:
                    data=dict(passed=False,exception=type(exc).__name__,message=str(exc)[:500])
                row=dict(contract=contract,label=label,kx=point,**data)
                row=json.loads(json.dumps(row,allow_nan=False,default=lambda o:o.tolist()))
                atomic_write_json(dst,row)
            done[key]=dict(sha256=sha256_file(dst),passed=row["passed"])
            print(key,row.get("result",{}).get("gap_eV"),row.get("cpu_max_residual_eV"),
                  row.get("checks",row.get("message")),flush=True)
            gc.collect()
            if cp:
                cp.get_default_memory_pool().free_all_blocks()
    atomic_write_json(out/"done.json",dict(contract=contract,index=done))
    if not all(v["passed"] for v in done.values()):
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("out",type=Path)
    p.add_argument("tier")
    p.add_argument("labels",nargs="+")
    p.add_argument("--kx",type=float,nargs="+",default=(0.,.5,.25,.125,.375))
    p.add_argument("--dtype",choices=("c64","c128"),default="c128")
    p.add_argument("--size",type=int,default=14)
    p.add_argument("--outer",type=int,default=7)
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
