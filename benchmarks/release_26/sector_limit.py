"""Independent sector decomposition for the ideal odd bond at zero field.

The release discards a shared reservoir when gamma*f <= 1e-9 eV.
Here we compare the implemented limit with a diagnostic smooth extension.
No production settings, confirmation groups or recorded outcomes change.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from ideal_probe_series import (SEED, SHARED_CUTOFF_EV, c, model, sha256_file,
    atomic_write_json, installed_wheel)


def sector_data(cfg,r):
    """Two bright combinations at each site, partitioned by x+y+z."""
    if r["valley_controls"].leakage or r["valley_controls"].splitting:
        raise ValueError("Ideal projectors only")
    nx,ny,lz=cfg.nx,cfg.ny,cfg.lz
    n=nx*ny
    total=n*lz
    coords=np.indices((lz,nx,ny)).reshape(3,-1).T
    label=coords.sum(axis=1)
    site=np.arange(total)
    out=[]
    u=np.full(4,.5)
    v=u*np.array([1.,-1.,1.,-1.])
    for band in (0,4):
        # Extract the onsite energies and all positive-axis hopping scalars.
        # The original 4 x 4 bond is proportional to u v^T.
        all_h=np.zeros((total*4,total*4))
        ix=(np.arange(n)[:,None]*8+band+np.arange(4)).ravel()
        for iz,h in enumerate(r["h_slices"]):
            i=iz*4*n
            all_h[i:i+4*n,i:i+4*n]=h[np.ix_(ix,ix)].real
            if iz+1<lz:
                b=r["v_forward"][iz][np.ix_(ix,ix)].real
                all_h[i:i+4*n,i+4*n:i+8*n]=b
                all_h[i+4*n:i+8*n,i:i+4*n]=b.T
        blocks=all_h.reshape(total,4,total,4).transpose(0,2,1,3)
        levels=blocks[site,site,0,0].copy()
        np.testing.assert_allclose(blocks[site,site],levels[:,None,None]*np.eye(4),atol=1.e-15,rtol=0.)
        blocks[site,site]=0.
        t=u@blocks@v
        np.testing.assert_allclose(blocks,t[...,None,None]*np.outer(u,v)+t.T[...,None,None]*np.outer(v,u),
                                   rtol=0.,atol=1.e-15)
        i,j=np.nonzero(t)
        if not np.all(label[i]+1==label[j]):
            raise ValueError("Off-sector hopping")
        for q in range(int(label.max())):
            a=site[label==q]
            b=site[label==q+1]
            h=np.diag(levels[np.r_[a,b]])
            h[:len(a),len(a):]=t[np.ix_(a,b)]
            h[len(a):,:len(a)]=t[np.ix_(a,b)].T
            out.append((a,b,h))
    return out


def kron(t):
    """Eliminate one floating terminal at a time with nonnegative updates."""
    a=(t+t.T)*.5
    for last in range(len(a)-1,1,-1):
        c=a[:last,last]
        norm=c.sum()
        if norm:
            a[:last,:last]+=np.outer(c/norm,c)
    return float(a[0,1])


def conductance(cfg, r, groups, energy, scale, fraction, *, cutoff=True):
    """t=0 and t=1 are leads. Other terminals are local S and I reservoirs."""
    n=cfg.nx*cfg.ny
    count=n*cfg.lz
    lead=r["gamma_lead_eV"]
    gamma=r["scattering"]["gamma_ph_eV"]*scale
    sigma2=gamma**2+(1.5*c.KB_EV_PER_K*cfg.temperature_K)**2+1.e-8
    inactive=cutoff and gamma*fraction<=SHARED_CUTOFF_EV
    f=0. if inactive else fraction
    matrix=np.zeros((2+2*(count-2*n),)*2)
    for a,b,h in groups:
        sites=np.r_[a,b]
        i=np.arange(len(h))
        core=(sites>=n)&(sites<count-n)
        broadening=gamma*np.exp(-.5*np.minimum((energy-np.diag(h))**2/sigma2,140.))
        w=np.zeros((len(h),len(matrix)))
        w[sites<n,0]=lead
        w[sites>=count-n,1]=lead
        p=2+2*(sites-n)
        iu=i[core & (i<len(a))]
        w[iu,p[iu]]=(1.-fraction)*broadening[iu]
        w[i[core],p[core]+1]=f*broadening[core]
        resolvent=np.linalg.inv(np.diag(energy+.5j*w.sum(axis=1))-h)
        matrix+=w.T@(abs(resolvent)**2)@w
    return kron(matrix)


def run(wheel, digest, prior, out):
    info=installed_wheel(wheel,digest)
    info.pop("package_path")
    previous=json.loads(prior.read_text(encoding="utf8"))
    if info!=previous["wheel"] or previous["script"]!=sha256_file(Path(__file__).with_name("ideal_probe_series.py")):
        raise ValueError("Different numerical or control implementation")
    cache={}
    rows=[]
    # Keep the original interval, then extend only the zero-cutoff model.
    tail=2.**(-np.arange(19,43,dtype=float))
    for row in previous["weak"]:
        params=tuple(row[k] for k in ("nx","ny","lz"))
        if params not in cache:
            cfg,r,dg=model(*params,"PbSe",SEED+params[-1])
            cache[params]=(cfg,r,dg,sector_data(cfg,r))
        cfg,r,dg,sectors=cache[params]
        if row["digest"]!=dg:
            raise ValueError("Disorder mismatch")
        energy=row["energy_eV"]
        scan=np.r_[row["amplitude"],tail]
        def solve(value):
            scale,f=(value,.25) if row["quantity"]=="scale" else (1.,value)
            return conductance(cfg,r,sectors,energy,scale,f,cutoff=False)
        t=np.array([solve(v) for v in scan])
        actual=np.array(row["transmission"])
        m=len(actual)
        err=abs(actual-t[:m])/np.maximum(abs(actual),1.e-300)
        if not np.all(t>0.):
            raise ArithmeticError("Require strictly positive results for the slope test")
        log=np.log2(t)
        x=np.log2(scan)
        fit=float(np.polyfit(x[-4:],log[-4:],1)[0])
        good=bool(abs(fit-row["expected"])<.005 and np.max(err)<1.e-7)
        production=(scan*(.25 if row["quantity"]=="scale" else 1.)
                    *r["scattering"]["gamma_ph_eV"]>SHARED_CUTOFF_EV)
        rows.append(dict(nx=cfg.nx,ny=cfg.ny,lz=cfg.lz,energy_eV=energy,d=row["d"],
                      quantity=row["quantity"],expected=row["expected"],prior_fit=row["fit"],
                      prior_passed=row["passed"],passed=good,fit=fit,first_omitted=int(np.sum(production)),
                      amplitude=scan.tolist(),prior_count=m,transmission=t.tolist(),
                      slope=(np.diff(log)/np.diff(x)).tolist(),max_solver_relative_error=float(np.max(err))))
    result=dict(wheel=info,source=sha256_file(Path(__file__)),prior_sha256=sha256_file(prior),
                zero_threshold_extension=True,series=rows,passed=all(x["passed"] for x in rows))
    atomic_write_json(out,result)
    print(len(rows),sum(x["passed"] for x in rows),max(x["max_solver_relative_error"] for x in rows),
          max(abs(x["fit"]-x["expected"]) for x in rows))
    if not result["passed"]:
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("prior",type=Path)
    p.add_argument("out",type=Path)
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
