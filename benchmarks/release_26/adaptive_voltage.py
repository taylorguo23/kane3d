"""Integrate the multiprobe current table with nonuniform energy refinement.

Independent of the uniform nested trapezoids. On each approximately-kT-wide
segment, interpolate only smooth Fermi differences using a Chebyshev basis.
Evaluate all transmission kernels at the actual Gauss and Kronrod energies.
Refine an interval based on the sum of absolute differences of its integrated
kernels weighted by the maximum available reservoir window. This indicator
does not bound a missed pole. Repeat with different boundaries and orders.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import BarycentricInterpolator
from threadpoolctl import threadpool_limits

from resolve_voltage import c, voltage, sha, write, ColumnDisorderConfig
from kane3d.discovery.oracle import thermal

KEYS=("direct","to_left","from_left","to_right","from_right","between")


def segment(r,cfg,lo,hi,count,order,tol,ceiling):
    kt=cfg.temperature_K*c.KB_EV_PER_K
    ef=cfg.fermi_energy_eV
    bias=cfg.bias_V
    e0=ef-.5*bias
    u=-np.cos(np.pi*np.arange(order+1)/order)
    interp=BarycentricInterpolator(u,np.eye(len(u)),wi=(-1.)**np.arange(len(u))*
                                   np.r_[.5,np.ones(len(u)-2),.5])
    edges=np.linspace(lo,hi,count+1)
    a,b=edges[:-1],edges[1:]
    grid=lo+.5*(hi-lo)*(1.+u)
    table,probe_ids={},None
    direct=[]
    n=depth=0
    error=unit=0.
    while len(a):
        if len(a)*15+n>ceiling:
            raise ValueError("Adaptive segment exceeded the energy budget")
        starts,ends=[],[]
        for first in range(0,len(a),3):
            x,y=a[first:first+3],b[first:first+3]
            m=(x+y)/2
            half=(y-x)/2
            e=m[:,None]+half[:,None]*thermal._NODES
            n+=e.size
            val=c._solve_oracle_q_cbr_transport(cfg,r,e.ravel(),terminal_table_only=True)
            unit=max(unit,val["unitarity"])
            if probe_ids is None:
                probe_ids=val["dot_index"]
                for k in KEYS:
                    table[k]=np.zeros((len(u),)+val[k].shape[1:])
            if probe_ids!=val["dot_index"]:
                raise ArithmeticError("Varying terminal set")
            window=np.abs(voltage._window((e-e0)/kt,np.asarray(bias/kt)))
            dq=(thermal._WEIGHTS-thermal._EMBEDDED)[None,:]*window*half[:,None]
            indicators=np.zeros(len(x))
            for k in KEYS:
                values=val[k].reshape(len(x),15,-1)
                indicators+=np.sum(np.abs(np.einsum("ij,ijk->ik",dq,values)),axis=1)
            # Split tolerance by interval width so summing local acceptance
            # thresholds does not grow when a segment is refined.
            keep=indicators<=tol*(y-x)/(hi-lo)
            error+=float(np.sum(indicators[keep]))
            if np.any(keep):
                ek=e[keep].ravel()
                weight=(half[keep,None]*thermal._WEIGHTS).ravel()
                coeff=interp(2.*(ek-lo)/(hi-lo)-1.).T*weight
                for k in KEYS:
                    v=val[k].reshape(len(x),15,-1)[keep].reshape(len(ek),-1)
                    table[k]+=(coeff@v).reshape(table[k].shape)
                direct.append(np.column_stack((ek,weight,val["direct"].reshape(e.shape)[keep].ravel())))
            if not np.all(keep):
                starts.extend(np.r_[x[~keep],m[~keep]])
                ends.extend(np.r_[m[~keep],y[~keep]])
        a,b=np.asarray(starts),np.asarray(ends)
        depth+=1
        if depth>30:
            raise ValueError("Too many bisections")
    return dict(**table,energies=grid,ids=np.asarray(probe_ids),indicator=np.array(error),
                calls=np.array(n),depth=np.array(depth),spectral=np.concatenate(direct),unit=np.array(unit))


def compute(case,out,scratch,*,panels=128,count=5,order=14,indicator=1.e-8,policy="cpu-ci",
            ceiling=40000,tails=40.):
    args=dict(case=case,panels=panels,count=count,order=order,indicator_eV=indicator,
              tails=tails,ceiling=ceiling,policy=policy,
              hashes={Path(f).name:sha(f) for f in (__file__,thermal.__file__,c.__file__,voltage.__file__)})
    import hashlib
    run=hashlib.sha256(json.dumps(args,sort_keys=True).encode()).hexdigest()
    folder=scratch/run
    folder.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    cfg=ColumnDisorderConfig(**case["config"])
    r=c._assemble_matched_column_realization(cfg,c.resolve_oracle_precision_policy(policy))
    ef,kt,bias=cfg.fermi_energy_eV,c.KB_EV_PER_K*cfg.temperature_K,cfg.bias_V
    radius=abs(bias)/2+tails*kt
    if not (0<2*radius/panels/kt<=1.05 and order>=12 and count>=1 and indicator>0. and tails>=40.):
        raise ValueError("Invalid adaptive controls")
    edges=np.linspace(ef-radius,ef+radius,panels+1)
    start=time.perf_counter()
    tree=[]
    table={}
    energies=np.zeros((panels,order+1))
    spectrum=[]
    for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        path=folder/f"{i:04d}.npz"
        if not path.exists():
            data=segment(r,cfg,lo,hi,count,order,indicator/panels,ceiling)
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,**data)
            os.replace(tmp,path)
        with np.load(path) as f:
            if i==0:
                ids=f["ids"]
                for k in KEYS:
                    table[k]=np.empty((energies.size,)+f[k].shape[1:])
            np.testing.assert_array_equal(f["ids"],ids)
            energies[i]=f["energies"]
            sl=slice(i*(order+1),(i+1)*(order+1))
            for k in KEYS:
                table[k][sl]=f[k]
            spectrum.append(f["spectral"])
            tree.append(dict(lo_eV=lo,hi_eV=hi,n_eval=int(f["calls"]),depth=int(f["depth"]),
                             indicator_eV=float(f["indicator"]),unitarity=float(f["unit"])))
        if (i+1)%8==0:
            print("segments",i+1,"energies",sum(t["n_eval"] for t in tree),
                  "depth",max(t["depth"] for t in tree),"seconds",round(time.perf_counter()-start,1),flush=True)
    sol=voltage.solve_voltage_probes(energies=energies.ravel(),weights=np.ones(energies.size),
                 mu_left=ef+.5*bias,mu_right=ef-.5*bias,kt=kt,initial=ef+r["phi_dots_hamiltonian_V"][ids],**table)
    row=asdict(sol)
    row.update(potentials_eV=sol.potentials_eV.tolist(),secant_G0=sol.current_eV*r["channel_spin_weight"]/bias)
    prefix=f"{case['key']}_{policy}_{panels}_{count}_{order}"
    specfile=out/(prefix+".npz")
    xs=np.concatenate(spectrum)
    xs=xs[np.argsort(xs[:,0])]
    np.savez_compressed(specfile,energy_eV=xs[:,0],weights_eV=xs[:,1],direct=xs[:,2])
    peak=max(t["unitarity"] for t in tree)
    err=sum(t["indicator_eV"] for t in tree)
    passed=sol.converged and max(peak,sol.relative_residual,sol.terminal_mismatch_eV)<1.e-10 and err<=indicator
    write(out/(prefix+".json"),dict(**args,input_sha256=run,result=row,segments=tree,
              n_energies=sum(t["n_eval"] for t in tree),kept=len(xs),spectrum_sha256=sha(specfile),
              total_indicator_eV=err,max_unitarity=peak,passed=bool(passed),seconds=time.perf_counter()-start))
    print("done",prefix,row["secant_G0"],peak,err,passed)
    if not passed:
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cases",type=Path)
    p.add_argument("key")
    p.add_argument("out",type=Path)
    p.add_argument("scratch",type=Path)
    p.add_argument("--panels",type=int,default=128)
    p.add_argument("--count",type=int,default=5)
    p.add_argument("--order",type=int,default=14)
    p.add_argument("--indicator",type=float,default=1.e-8)
    p.add_argument("--policy",default="cpu-ci")
    p.add_argument("--tails",type=float,default=40.)
    opt=vars(p.parse_args())
    key=opt.pop("key")
    case,=[r for r in json.loads(opt.pop("cases").read_text(encoding="utf8")) if r["key"]==key]
    with threadpool_limits(limits=1):
        compute(case,**opt)
