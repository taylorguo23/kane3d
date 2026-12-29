"""Disentangle first visits, edge dissipation and a physical width change.

Let S and M be two disjoint sets of probes. The symmetric full-terminal
rate table is held fixed when every edge incident on M is scaled by s.
Dissipation is normalized to unit potential difference across the leads.

The variational identity D(1) - D(0) = E_M(v1) + E_S(v1 - v0)
is exact. E_M(v1) is also the derivative of D(s) at s=1. The upper bound
by the first-passage fraction follows by making M an absorbing loss
instead of removing the edges. The direct term belongs to E_S. The
physical deletion of a linewidth changes the propagator and is a
separate calculation on the original disorder vector.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits
from column_panel import (a, c, read, ColumnDisorderConfig, ValleyControls, canonical_json_sha256,
                          sha256_file, installed_wheel, atomic_write_json)
from kane3d.discovery.oracle import ReciprocalColumn
from kane3d.discovery.oracle.probe_paths import classify_probe_paths
from kane3d.discovery.oracle.probe_balance import solve_directed


FIELDS = ("total","direct","touch","derivative","relaxation","deleted","mean_visits_weight")


def validate(ok, why):
    if not ok:
        raise ValueError(why)


def difference(a,b,x,y):
    """Occupations a, b and their complements x, y, respectively."""
    return np.where(a+b <= 1., a-b, y-x)


def dissipation(p, left, right, u, v):
    delta = difference(u[:,:,None],u[:,None,:],v[:,:,None],v[:,None,:])
    return np.sum(left*v*v+right*u*u,axis=1)+.5*np.sum(p*delta**2,axis=(1,2))


def effective(p,left,right,direct):
    b = solve_directed(p,left,right)
    u = b.occupations[:,:,0]
    v = b.occupations[:,:,1]
    D = direct + (right*u).sum(axis=1)
    return u,v,D,b


def parts(table,n):
    cls = classify_probe_paths(table,n)
    edge=2*n
    t = .5*(table+table.swapaxes(1,2))
    core = t[:,edge:-edge]
    left,right = core[:,:,:edge].sum(axis=2), core[:,:,-edge:].sum(axis=2)
    p = core[:,:,edge:-edge]
    i = np.arange(p.shape[1])
    p[:,i,i]=0.
    direct = cls.weights[:,0]
    touch = cls.weights[:,2:].sum(axis=1)
    # Both terminals at each internal site are present in the rate table,
    # including inactive rows, even when a family has exactly zero width.
    s,m = slice(0,None,2),slice(1,None,2)
    ps,ls,rs = p[:,s,s],left[:,s],right[:,s]
    u,v,full,b = effective(p,left,right,direct)
    u0,v0,deleted,b0 = effective(ps,ls,rs,direct)
    crossing = difference(u[:,s,None],u[:,None,m],v[:,s,None],v[:,None,m])
    derivative = dissipation(p[:,m,m],left[:,m],right[:,m],u[:,m],v[:,m])
    derivative += np.sum(p[:,s,m]*crossing**2,axis=(1,2))
    shift = difference(u[:,s],u0,v[:,s],v0)
    diff = shift[:,:,None]-shift[:,None,:]
    relaxation = np.sum((ls+rs)*shift**2,axis=1)+.5*np.sum(ps*diff**2,axis=(1,2))
    budget = 1.e-20+1.e-8*full
    claims = np.column_stack([
        abs(full-cls.transmission),
        abs(full-(direct+dissipation(p,left,right,u,v))),
        abs(deleted-(direct+dissipation(ps,ls,rs,u0,v0))),
        abs(full-deleted-derivative-relaxation),
        np.maximum(derivative+relaxation-touch,0.),
        np.maximum(touch-full,0.)])
    if np.any(claims>budget[:,None]) or not np.isfinite(claims).all():
        raise ArithmeticError("Network response failed " +
                              repr(np.max(claims/budget[:,None],axis=0).tolist()))
    y = np.column_stack((full,direct,touch,derivative,relaxation,deleted,cls.visits[:,1]))
    validate(np.isfinite(y).all() and (y>=0.).all(),"Invalid response")
    return y,np.max(claims/budget[:,None],axis=0)


def trial_table(p,l,r,d):
    p=np.asarray(p,dtype=float)
    size=len(p)
    t=np.zeros((1,size+4,size+4))
    t[0,2:-2,2:-2]=p
    t[0,2:-2,0]=t[0,0,2:-2]=l
    t[0,2:-2,-2]=t[0,-2,2:-2]=r
    t[0,0,-2]=t[0,-2,0]=d
    return t


def verify_examples():
    # A dead end at M carries no net current. A random walk can enter it
    # repeatedly before reaching the opposite lead.
    for k in (.01,1.,100.,1.e4):
        table=trial_table([[0,k],[k,0]],[1,0],[1,0],0.)
        row=parts(table,1)[0][0]
        ref=[.5,0.,.5*k/(2.+k),0.,0.,.5,k/4.]
        np.testing.assert_allclose(row,ref,rtol=1.e-10,atol=1.e-14)
    # L-S-M-R, all edge weights unity, with one direct edge.
    t=trial_table([[0,1],[1,0]],[1,0],[0,1],.25)
    row=parts(t,1)[0][0]
    np.testing.assert_allclose(row[:6],[.25+1/3,.25,1/3,2/9,1/9,.25],atol=1.e-14)
    # Compare the derivative with centered differences of the effective
    # response, including contacts to M and multi-probe M-M edges.
    rng = np.random.default_rng(301326)
    worst=0.
    for n in (2,4,12,18):
        for rep in range(20):
            p = rng.lognormal(size=(n,n))
            p = np.tril(p,-1)
            p = p+p.T
            l,r=rng.lognormal(size=(2,n))
            d=rng.random()
            row=parts(trial_table(p,l,r,d),1)[0][0]
            def evaluate(alpha):
                idx = np.arange(n)%2==1
                sub=p*np.where(idx[:,None] | idx[None,:],alpha,1.)
                a0,b0 = l*np.where(idx,alpha,1.),r*np.where(idx,alpha,1.)
                L=np.diag(sub.sum(axis=1)+a0+b0)-sub
                if not alpha:
                    i=np.arange(0,n,2)
                    return d+b0[i]@np.linalg.solve(L[np.ix_(i,i)],a0[i])
                return d+b0@np.linalg.solve(L,a0)
            h=2.e-5
            ref=(evaluate(1+h)-evaluate(1-h))/(2*h)
            err=abs(ref-row[3])/row[0]
            worst=max(err,worst)
            validate(err<5.e-9 and abs(row[5]-evaluate(0.)) < 1.e-10*row[0],
                     "Direct sensitivity test failed")
    return dict(dead_ends=4,series=1,random_networks=80,max_relative_derivative_error=worst)

def read_pair(case, data, ledger, key, contract):
    item=ledger["cases"][key]
    p=data/(key+".json")
    rec=read(p)
    verify=rec["row"]
    validate(item["state"]=="passed" and rec["status"]=="passed" and verify["accepted"]
             and rec["id"]==key and sha256_file(p)==item["record_sha256"]
             and sha256_file(data/(key+".npz"))==rec["spectrum_sha256"]
             and rec["manifest_sha256"]==contract["manifest"]
             and verify["disorder_vector_sha256"]==case["disorder_sha256"]
             and verify["config"]==case["config"],"Unmatched data "+key)
    return verify


def analyze(case, paired, z, data, ledger, contract):
    key=case["id"]
    raw=read_pair(case,data,ledger,key,contract)
    other=read_pair(paired,data,ledger,paired["id"],contract)
    validate(case["controls"]==raw["controls"] and other["controls"]==paired["controls"]
             and case["config"]==paired["config"]
             and paired["controls"]==dict(case["controls"],intervalley_fraction=0.)
             and case["disorder_sha256"]==paired["disorder_sha256"]==a.array_digest(z)
             and raw["hamiltonian_sha256"]==other["hamiltonian_sha256"],"Different disorder or H")
    cfg=ColumnDisorderConfig(**case["config"])
    rr=c._assemble_matched_column_realization(
        cfg,c.resolve_oracle_precision_policy("cpu-ci"),z_disorder_vector=z,
        valley_controls=ValleyControls(**case["controls"]))
    col=ReciprocalColumn(cfg,rr)
    hw=a.array_digest(np.array(rr["h_slices"]),np.array(rr["v_forward"]))
    with np.load(data/(key+".npz"),allow_pickle=False) as archive:
        e,w,reference=(archive[k] for k in ("energy_eV","weights_eV","transmission"))
        validate(np.array_equal(z,archive["disorder"]), "Disorder mismatch")
    info,values,retries=[],[],[]
    peaks=np.zeros(2)
    for pos in range(0,len(e),24):
        t,flux,recip=col._blocks(e[pos:pos+24],retries=retries)
        peaks=np.maximum(peaks,[flux,recip])
        if not np.max(peaks)<1.e-10:
            raise ArithmeticError("Scattering failed")
        weights,stats=parts(t,col.n)
        info.append(stats)
        values.append(weights)
    y=np.vstack(values)
    # Linux and Windows may differ in the least significant onsite bits.
    # Preserve hashes of both matrices and recheck the full spectra.
    error=np.abs(y[:,0]-reference)
    fraction=error/(1.e-11+1.e-7*np.abs(reference))
    validate(max(fraction)<=1., "Changed transmission")
    kt = cfg.temperature_K*c.KB_EV_PER_K
    x=(e-cfg.fermi_energy_eV)/kt
    b=abs(cfg.bias_V)/(2.*kt)
    lin=w/(4.*kt*np.cosh(.5*x)**2)
    sec=w*np.sinh(b)/(2.*b*kt*(np.cosh(x)+np.cosh(b))) if b else lin
    res=dict(id=key,paired=paired["id"],contract=contract,nodes=len(y),
             hamiltonian=hw,source_hamiltonian=raw["hamiltonian_sha256"],
             max_error=float(max(error)),tolerance_units=float(max(fraction)),
             scattering_peaks=peaks.tolist(),retries=[asdict(z0) for z0 in retries],
             check_units=np.max(info,axis=0).tolist())
    for kind,field,kernel in (("linear","G_Q_G0",lin),("secant","secant_G0",sec)):
        terms=kernel@y
        full=terms[0]
        validate(abs(full-raw[field])<=1.e-22+1.e-7*raw[field],"Integral drift")
        validate(full>0. and abs(full-terms[5]-terms[3]-terms[4])<=1.e-22+1.e-7*full,
                 "Unresolved integral")
        res[kind] = dict(total=float(full),touch=float(terms[2]/full),
                         elasticity=float(terms[3]/full),relaxation=float(terms[4]/full),
                         fixed_loss=float((terms[3]+terms[4])/full),
                         width_loss=float(1.-other[field]/raw[field]),
                         visits=float(terms[6]/full),weights=terms.tolist())
    return res,y,e


def run(wheel,digest,panel,lock,data,report,report_sha,out,only):
    info=installed_wheel(wheel,digest)
    info.pop("package_path")
    manifest=read(panel/"manifest.json")
    summary=read(report/"summary.json")
    ledger=read(report/"ledger.json")
    validate(sha256_file(panel/"manifest.json")==lock==summary["manifest_sha256"]
             ==ledger["manifest_sha256"] and sha256_file(report/"summary.json")==report_sha
             and sha256_file(report/"ledger.json")==summary["ledger_sha256"]
             and sha256_file(panel/"normals.npz")==manifest["disorder_archive_sha256"],
             "Mismatched inputs")
    contract=dict(code=sha256_file(__file__),wheel=info,manifest=lock,summary=report_sha,
                  fields=list(FIELDS),analytic=verify_examples())
    out.mkdir(exist_ok=True,parents=True)
    jobs={r["id"]:r for r in manifest["cases"]}
    targets=[r for r in jobs.values() if r["partition"]=="standard" and (not only or r["id"] in only)]
    validate(targets and (not only or set(only)=={r["id"] for r in targets}),"Missing jobs")
    idx={}
    with np.load(panel/"normals.npz",allow_pickle=False) as ar:
        for job in targets:
            start=time.perf_counter()
            key=job["id"]
            js,pth=out/(key+".json"),out/(key+".npz")
            if js.is_file():
                row=read(js)
                validate(row["id"]==key and row["contract"]==contract and
                         row["raw"]==sha256_file(pth),"Stale checkpoint")
            else:
                pair=jobs[key.replace("_standard_","_symmetric_only_")]
                row,y,e=analyze(job,pair,ar[job["vector"]],data,ledger,contract)
                with pth.open("xb") as f:
                    np.savez_compressed(f,energy_eV=e,weights=y)
                row.update(raw=sha256_file(pth),seconds=time.perf_counter()-start)
                atomic_write_json(js,row)
            idx[key]=sha256_file(js)
            print(key,*[round(row["linear"][k],8) for k in
                        ("touch","elasticity","fixed_loss","width_loss")],round(row["seconds"],2),flush=True)
    part=("subset_"+canonical_json_sha256(sorted(idx))[:16]) if only else "done"
    atomic_write_json(out/(part+".json"),dict(contract=contract,index=idx))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for tag in ("wheel","digest","panel","lock","data","report","report_sha","out"):
        p.add_argument(tag,type=str if tag in ("digest","lock","report_sha") else Path)
    p.add_argument("--only",nargs="+")
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
