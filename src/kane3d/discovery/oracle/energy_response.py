"""Differential transport of a spectrally selective source.

All arrays use output rows. The integrated voltage solve uses a fixed positive
quadrature.  The two energy axes of the response are independent, and need
never form an n by n array. Energies, contact potentials and kBT are in eV.
For the Pb chalcogenide examples G0 includes the spin degeneracy.
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit
from .conservation import quadrature, validate_blocks


def ensure(check,tag):
    if not check:
        raise ValueError(tag)


def slope(q):
    return expit(q)*expit(-q)


def project(w,t,df):
    """O maps source currents on probes to right-contact arrival currents by energy.

    Scale the columns of J by the outgoing slope before solving the adjoint
    system.  Raw discrete currents and source weights include one quadrature
    factor each.  The inverse of J cancels one energy factor.
    """
    t,inc,flux=validate_blocks(t,len(w))
    B=t['between']
    ensure(np.isfinite(df).all() and np.all(df>=0.),'invalid slope')
    dw=w[:,None]*df
    J=np.diag((inc*dw).sum(axis=0))-np.einsum('eij,ej->ij',B,dw)
    h=np.diag(J)
    ensure(np.all(h>0.),'inactive probe')
    norm=J/h
    right=t['to_right']*dw/h
    left=(t['to_left']*dw/h).sum(axis=0)
    # Each row of O is an exit measure for one energy, indexed by original source probe.
    O=np.linalg.solve(norm.T,right.T).T
    z=np.linalg.solve(norm.T,right.sum(axis=0))
    back=np.linalg.solve(norm.T,left)
    check=dict(flux=flux,condition=float(np.linalg.cond(norm)),entry_min=float(O.min()),
               right_min=float(z.min()),right_max=float(z.max()),complement=float(abs(z+back-1).max()),
               aggregated=float(abs(z-O.sum(axis=0)).max()),right_residual=float(abs(O@norm-right).max()),
               backward_residual=float(abs(back@norm-left).max()),
               column_error=float(abs(norm.sum(axis=0)-left-right.sum(axis=0)).max()))
    return dict(O=O,z=z,J=J,check=check)


def spread(x,O,B,direct):
    """Exact first and second moments with no output-energy binning.

    O[j,i] is the contribution to right energy j per unit probe source i.
    B[i,k] is the derivative of that source at input energy k.  In addition
    to the moment calculation, evaluate the second moment by conditioning
    on the probe-source index and using the law of total variance.
    """
    a=O.sum(axis=0)
    b=B.sum(axis=1)
    left=a@B+direct
    right=O@b+direct
    total=float(left.sum())
    ensure(total>0.,'positive response')
    first=float(x@(right-left)/total)
    in_mean=float(x@left/total)
    out_mean=float(x@right/total)
    diag=direct.sum()
    cross=(x@O)@(B@x)+x**2@direct
    second=float((x**2@(left+right)-2.*cross)/total)
    # A directed graph can contain a probe not on a path to the detector.
    nz=(a>0.)&(b>0.)
    l=O[:,nz]/a[nz]
    r=B[nz].T/b[nz]
    mx=x@l
    my=x@r
    vx=np.einsum('ij,ij->j',l,(x[:,None]-mx)**2)
    vy=np.einsum('ij,ij->j',r,(x[:,None]-my)**2)
    direct_second=float((a[nz]*b[nz])@(vx+vy+(mx-my)**2)/total)
    starts=np.searchsorted(x,x-1.,side='left')
    ends=np.searchsorted(x,x+1.,side='right')
    prefix=np.vstack((np.zeros(O.shape[1]),np.cumsum(O,axis=0)))
    outside=prefix[starts]+(prefix[-1]-prefix[ends])
    fraction=float(np.sum(outside*B.T)/total)
    data=dict(response=total,direct=float(diag/total),input_kT=in_mean,output_kT=out_mean,mean_kT=first,
              rms_kT=float(np.sqrt(max(0.,direct_second))),above_kT=fraction,
              moment_error=abs(second-direct_second)/max(1.,direct_second),
              mean_error=abs(out_mean-in_mean-first)/max(1.,abs(first)),
              total_error=abs(float(right.sum())-total)/total)
    return data,left,right


def derivative(e,w,t,p,muL,muR,kt):
    """Response to delta f_L(E)=mask(E) df_L/dmu at fixed transmission tables."""
    e,w=quadrature(e,w,kt,muL,muR,p)
    p=np.asarray(p)
    t,_,_=validate_blocks(t,len(e))
    ensure(muL>=muR and p.shape==(t['between'].shape[1],),'domain')
    x=(e-(muL+muR)/2.)/kt
    q=project(w,t,slope((e[:,None]-p)/kt)/kt)
    pref=w*slope((e-muL)/kt)/kt
    inj=(pref[:,None]*t['from_left']).T
    direct=pref*t['direct']
    data,src,dst=spread(x,q['O'],inj,direct)
    b=inj.sum(axis=1)
    step=np.linalg.solve(q['J'],b)
    dg=direct.sum()+np.sum((w[:,None]*slope((e[:,None]-p)/kt)/kt)*t['to_right']*step)
    check=q['check']
    result=data['response']
    check.update(forward=abs(float(dg)-result)/result,
                 adjoint=abs(float(q['z']@b+direct.sum())-result)/result,
                 step_balance=float(abs(q['J']@step-b).max()/max(np.finfo(float).tiny,np.max(abs(b)))))
    check.update({k:data.pop(k) for k in ('moment_error','mean_error','total_error')})
    ensure(np.isfinite(list(data.values())).all() and np.isfinite(list(check.values())).all(),'numeric support')
    valid=bool(min(check['entry_min'],check['right_min'])>=-1.e-12 and check['right_max']<=1.+1.e-8
               and max(check[k] for k in ('right_residual','backward_residual'))<1.e-10
               and max(check[k] for k in ('column_error','complement','aggregated','forward','adjoint',
                    'step_balance','moment_error','mean_error','total_error'))<1.e-8
               and 0.<=data['direct']<=1.+1.e-10 and -1.e-10<=data['above_kT']<=1.+1.e-10)
    data.update(check=check,valid=valid)
    detail=dict(**q,source=inj,direct=direct,increment=step,incoming=src,outgoing=dst,x=x,pref=pref)
    return data,detail


def elastic(e,t,pref,solver,step=96):
    """Replace integrated balance by per-energy balance at the same fields."""
    ensure(e.shape==pref.shape,'elastic size')
    largest=0.
    q=np.empty(len(e))
    retries=0
    for i in range(0,len(e),step):
        sl=slice(i,i+step)
        v=solver(t['between'][sl],t['from_left'][sl],t['from_right'][sl])
        q[sl]=pref[sl]*(t['direct'][sl]+(v.occupations[:,:,0]*t['to_right'][sl]).sum(axis=1))
        retries+=int(v.positive_solves)
        largest=max(largest,float(v.complement_residual),float(v.current_residual),float(v.occupation_violation))
    ensure(float(q.sum())>0. and np.isfinite(q).all() and q.min()>=-1.e-15,'elastic response')
    return dict(response=float(q.sum()),residual=largest,positive_solves=retries,valid=bool(largest<1.e-10)),q


def check_levels(a,b):
    delta=abs(a['response']/b['response']-1.)
    rms=abs(a['rms_kT']-b['rms_kT'])
    return dict(response=delta,rms_kT=rms,mean_kT=abs(a['mean_kT']-b['mean_kT']),
                elastic=abs(a['elastic']['response']/b['elastic']['response']-1.),
                above_kT=abs(a['above_kT']-b['above_kT']),
                stable=bool(delta<=.002 and rms<=.01))
