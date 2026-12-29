"""Test a series law for shared dephasing probes on an ideal odd chain.

The derivation uses 2x2 dimer Green functions. The comparator keeps the
original eight internal modes and floats the complete probe network. Both
methods use identical scalar disorder on every site and bond. Ordinary
leakage, valley splitting, traps or lateral coupling invalidate this
one-dimensional formula. Additional width tests are numerical diagnostics.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from kane3d.discovery.dynamics import get_canonical_discovery_configs
from kane3d.discovery.paired import standard_disorder, array_digest
from kane3d.discovery.oracle import comparator as c
from kane3d.discovery.oracle.reciprocal import ReciprocalColumn
from kane3d.discovery.oracle.valleys import ValleyControls
from kane3d.discovery.runner.portable import atomic_write_json, installed_wheel, sha256_file

SHARED_CUTOFF_EV = 1.e-9
SEED = 2620500000


def model(nx,ny,lz,material,seed,scale=1.,f=None):
    cfg = replace(get_canonical_discovery_configs(lz,seed)["A2"],material=material,
                  nx=nx,ny=ny,lz=lz,biplane_step_parity=1)
    z = standard_disorder(cfg)
    ctrl=ValleyControls(leakage=0., splitting=0., probe_scale=scale, intervalley_fraction=f)
    r=c._assemble_matched_column_realization(cfg,c.resolve_oracle_precision_policy("cpu-ci"),
                                            z_disorder_vector=z,valley_controls=ctrl)
    return cfg, r, array_digest(z)


def chain_parameters(r):
    """Read each rank-one hopping and diagonal from the original valley basis."""
    if r["nx"]!=1 or r["ny"]!=1:
        raise ValueError("Expected a single chain")
    u = np.full(4,.5)
    v = u*np.array([1.,-1.,1.,-1.])
    h = np.asarray(r["h_slices"])
    t = np.asarray(r["v_forward"])
    levels = h[:,[0,4],[0,4]].real
    hops = np.column_stack([u @ t[:,q:q+4,q:q+4] @ v for q in (0,4)]).real
    projector = np.outer(u,v)
    restored = np.zeros(t.shape)
    for i in range(2):
        restored[:,4*i:4*i+4,4*i:4*i+4] = hops[:,i,None,None]*projector
    np.testing.assert_allclose(h,levels.repeat(4,axis=1)[:,:,None]*np.eye(8),rtol=0.,atol=1.e-15)
    np.testing.assert_allclose(t,restored,rtol=0.,atol=1.e-15)
    return levels, hops


def dimer_series(energies, cfg, r):
    """Exact shared-probe result at each energy, with both bands in parallel."""
    levels, hops = chain_parameters(r)
    energy = np.asarray(energies,dtype=float)
    ctrl=r["valley_controls"]
    f=ctrl.fraction(cfg.temperature_K)
    gamma = r["scattering"]["gamma_ph_eV"]*ctrl.probe_scale
    lead = r["gamma_lead_eV"]
    if cfg.lz>2 and gamma*f<=SHARED_CUTOFF_EV:
        return np.zeros_like(energy),np.zeros((len(energy),cfg.lz-1))
    width2 = gamma**2+(1.5*c.KB_EV_PER_K*cfg.temperature_K)**2+1.e-8
    offset=energy[:,None,None]-levels[None]
    g=gamma*np.exp(-.5*np.minimum(offset**2/width2,140.))
    gu=g[:,:-1].copy()
    gv=f*g[:,1:]
    gu[:,0]=lead
    gv[:,-1]=lead
    xu=offset[:,:-1]+.5j*gu
    xv=offset[:,1:]+.5j*gv
    det=xu*xv-hops**2
    # A: u_z to the v_{z+1} terminal. B: returns to the same u_z orbital.
    a=np.sum(gu*gv*abs(hops/det)**2,axis=2)
    b=np.sum(gu*gu*abs(xv/det)**2,axis=2)
    link=a.copy()
    # S is the symmetric probe. I is shared by all modes of the same dot.
    # T_IR=f A, T_SR=(1-f) A, T_IS=f(1-f) B. Eliminate each S independently.
    link[:,1:]=f*a[:,1:] + (1.-f)*f*b[:,1:]*a[:,1:]/(a[:,1:]+f*b[:,1:])
    total=1./np.sum(1./link,axis=1)
    return total, link


def chain_tests():
    rows=[]
    for mat in ("PbSe","PbS"):
        for length in (2,3,4,6,10,20):
            for scale,frac in ((1.,None),(1.,0.),(1.,.45),(1.,1.),(.25,.01),(4.,.3)):
                config,r,dg=model(1,1,length,mat,SEED+length,scale,frac)
                levels,_=chain_parameters(r)
                energies=np.unique(np.r_[np.linspace(.12,.39,87),levels.ravel() + 1.e-6,
                                        config.fermi_energy_eV])
                theory,links=dimer_series(energies,config,r)
                ref=ReciprocalColumn(config,r).spectrum(energies)
                err=np.abs(theory-ref.transmission)
                rel=err/np.maximum(np.maximum(theory,ref.transmission),1.e-300)
                # Compare tiny nonzero transmissions in relative units too.
                passed=bool(np.max(rel)<1.e-8 and np.max(err)<1.e-10
                            and (length==2 or np.max(ref.coherent)==0.))
                row=dict(lz=length,material=mat,scale=scale,f=r["valley_controls"].fraction(config.temperature_K),
                         digest=dg,n=len(energies),max_abs=float(err.max()),max_rel=float(rel.max()),
                         max_T=float(theory.max()),min_T=float(theory.min()),
                         direct_max=float(ref.coherent.max()),unitarity=float(ref.unitarity),
                         balance=float(ref.probe_balance),passed=passed)
                rows.append(row)
    return rows


def weak_tests():
    """Off-shell responses at fixed E. Shared cutoffs are probed separately."""
    values=2.**(-np.arange(1,19,dtype=float))
    energies=np.array([.25,.364,.433])
    trials=[]
    for nx,ny in ((1,1),(1,2),(2,2),(2,3)):
        for d in (0,1,2,3,6):
            lz=nx+ny+d
            for what in ("scale","fraction"):
                data=[]
                for val in values:
                    scale,frac=(val,.25) if what=="scale" else (1.,val)
                    cfg,r,digest=model(nx,ny,lz,"PbSe",SEED+lz,scale,frac)
                    column=ReciprocalColumn(cfg,r)
                    if column.gamma*column.inter<=SHARED_CUTOFF_EV:
                        raise ValueError("Above-cutoff scaling required")
                    spec=column.spectrum(energies)
                    if d>0 and np.any(spec.coherent!=0.):
                        raise ValueError("Forbidden direct path")
                    data.append(spec.transmission)
                data=np.asarray(data)
                if np.min(data)<=0:
                    raise FloatingPointError("Non-positive transmission")
                target=0 if d==0 else (min(d,2) if what=="scale" else 1)
                for j,energy in enumerate(energies):
                    x=np.log2(values)
                    y=np.log2(data[:,j])
                    slopes=np.diff(y)/np.diff(x)
                    fit=float(np.polyfit(x[-4:],y[-4:],1)[0])
                    trials.append(dict(nx=nx,ny=ny,lz=lz,d=d,energy_eV=float(energy),
                          expected=target,fit=fit,last_slope=float(slopes[-1]),quantity=what,
                          digest=digest,amplitude=values.tolist(),transmission=data[:,j].tolist(),
                          slope=slopes.tolist(),passed=abs(fit-target)<.005))
    return trials


def cutoff_tests():
    rows=[]
    for nx,ny,lz in ((1,1,6),(2,2,5),(2,2,10)):
        cfg,r,_=model(nx,ny,lz,"PbSe",SEED+lz)
        g=r["scattering"]["gamma_ph_eV"]
        boundary=SHARED_CUTOFF_EV/g
        for x in (0.,.5,.9999,1.,1.0001,2.,4.,10.,100.,1000.,1.e4):
            f=x*boundary
            cfg,r,dg=model(nx,ny,lz,"PbSe",SEED+lz,f=f)
            ref=ReciprocalColumn(cfg,r).spectrum(np.array([.364]))
            expected_nonzero=(g*f>SHARED_CUTOFF_EV)
            rows.append(dict(nx=nx,ny=ny,lz=lz,f=f,gamma=g,energy_eV=.364,digest=dg,
                      threshold=boundary,enabled=bool(expected_nonzero),
                      transmission=float(ref.transmission[0]),direct=float(ref.coherent[0]),
                      passed=bool(ref.coherent[0]==0. and (ref.transmission[0]>0.)==expected_nonzero)))
    return rows


def main(wheel,digest,out):
    info=installed_wheel(wheel,digest)
    info.pop("package_path")
    controls=chain_tests()
    print("chains",len(controls),sum(x["passed"] for x in controls),
          max(x["max_rel"] for x in controls),flush=True)
    weak=weak_tests()
    boundary=cutoff_tests()
    print("slopes",len(weak),sum(x["passed"] for x in weak),
          max(abs(x["fit"]-x["expected"]) for x in weak),flush=True)
    print("cutoffs",len(boundary),sum(x["passed"] for x in boundary),flush=True)
    output=dict(wheel=info,script=sha256_file(Path(__file__)),threshold_eV=SHARED_CUTOFF_EV,
                chains=controls,weak=weak,boundary=boundary,
                passed=all(x["passed"] for x in controls+weak+boundary))
    atomic_write_json(out,output)
    if not output["passed"]:
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("out",type=Path)
    with threadpool_limits(limits=1):
        main(**vars(p.parse_args()))
