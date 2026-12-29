"""Conductance and external energy masks for equilibrium, isothermal voltage probes.

Transmission tables use receiving rows, emitting columns. w*f' are positive
quadrature weights. The two lead occupations are equal at the base point.
Heat is in units of kBT per particle. All calculations here use positive
energy weights, a connected probe network and nonnegative scattering rates.
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit
from .conservation import quadrature, validate_blocks


def require(ok,why):
    if not ok:
        raise ValueError(why)


def masks(u,v,bar,d,scale):
    """Optimize d'm over the square root of the common-contact dissipation.

    L = diag(D) - sym(V inv(bar) U'), with row arrays U,V already weighted.
    L has a constant null direction. Project out sqrt(D) after scaling. Only
    the space spanned by the 2p projected columns can differ from the identity.
    No array of shape (number of energies, number of energies) is formed.
    """
    D=u.sum(axis=1)
    require(min(D)>0. and len(u)>1,'common mask needs active energies')
    a=np.sqrt(D)
    s=a/np.linalg.norm(a)
    def project(x):
        return x-s*(s@x)
    # U contains the lead to probe rates, V the probe to lead rates.
    U=u/a[:,None]
    V=v/a[:,None]
    cols=np.column_stack((U,V))
    cols-=np.outer(s,s@cols)
    q,_=np.linalg.qr(cols,mode='reduced')
    uk=q.T@cols[:,:u.shape[1]]
    vk=q.T@cols[:,u.shape[1]:]
    small=vk@np.linalg.solve(bar,uk.T)
    lap=np.eye(len(small))-(small+small.T)*.5
    eta=np.linalg.eigvalsh(lap)
    require(eta[0]>0.,'additional common null direction')
    b=project(d/a)
    proj=q.T@b
    sol=np.linalg.solve(lap,proj)
    x=project(b+q@(sol-proj))
    # Perform a second, row-scaled solve. Stable weighted norms alone
    # cannot certify m in the tails, where D can span 60 decades. Fix
    # the arbitrary constant by D'm=0 and apply the rank-2p+1 inverse.
    lhs=np.column_stack((v/D[:,None],u/D[:,None],np.ones(len(D))))
    rhs=np.vstack((.5*np.linalg.solve(bar,u.T),.5*np.linalg.solve(bar.T,v.T),-D/D.sum()))
    f=d/D
    y=np.linalg.solve(np.eye(len(rhs))-rhs@lhs,rhs@f)
    m=f+lhs@y
    row=float(abs(m-lhs@(rhs@m)-f).max())
    value=float(d@m)
    mismatch=abs(value-float(b@x))/scale
    def op(y):
        return y-(V@np.linalg.solve(bar,U.T@y)+U@np.linalg.solve(bar.T,V.T@y))*.5
    predicted=op(x)
    residual=max(row,mismatch,np.linalg.norm(predicted-b)/max(np.linalg.norm(b),scale*1.e-12),
                 abs(x@predicted-value)/scale)
    return m,value,float(residual),float(eta[0])


def response(beta,en,t):
    """Evaluate both Schur complements, both directions and two contact bounds."""
    beta,en=map(np.asarray,(beta,en))
    require(beta.ndim==1 and beta.size>1 and beta.shape==en.shape and np.all(beta>0.)
            and np.isfinite([beta,en]).all(), 'finite mask and positive measure')
    t,_,flux=validate_blocks(t,len(beta))
    B=t['between']
    b,c=t['from_left'],t['from_right']
    l,r=t['to_left'],t['to_right']
    tau=t['direct']
    backward=tau+(b-l).sum(axis=1)
    n=b.shape[1]
    J=-B.copy()
    idx=np.arange(n)
    J[:,idx,idx]+=b+c+B.sum(axis=2)
    S=(J+J.transpose(0,2,1))*.5
    sym=max(abs(J-J.transpose(0,2,1)).max(),abs(l-b).max(),abs(r-c).max(),abs(tau-backward).max())
    # Harmonic extensions of unit left potential for fixed energy and after integration.
    bar=np.einsum('e,eij->ij',beta,J)
    symbar=.5*(bar+bar.T)
    src=(b+l)*.5
    phi=np.linalg.solve(J,b[:,:,None])[:,:,0]
    ps=np.linalg.solve(S,src[:,:,None])[:,:,0]
    pbar=np.linalg.solve(bar,beta@b)
    prbar=np.linalg.solve(bar,beta@c)
    adj=np.linalg.solve(bar.T,beta@r)
    rev=np.linalg.solve(bar.T,beta@l)
    sbar=np.linalg.solve(symbar,beta@src)
    def dot(x,y):
        return np.einsum('ei,ei->e',x,y)
    def norm(q):
        return float(np.einsum('e,ei,eij,ej',beta,q,S,q))
    gel=float(beta@(tau+dot(r,phi)))
    gs=float(beta@((tau+backward)*.5+dot(.5*(r+c),ps)))
    gavg=float(beta@((tau+backward)*.5+(.5*(r+c))@sbar))
    x=beta*(tau+b@adj)
    y=beta*(tau+r@pbar)
    xr=beta*(backward+c@rev)
    yr=beta*(backward+l@prbar)
    g=float(y.sum())
    require(min(g,gel,gs)>0.,'nonzero contact path')
    # Energy-filter gain in the symmetrized problem and two directed corrections.
    mix=norm(sbar-ps)
    steady=float((pbar-sbar)@symbar@(pbar-sbar))
    local=norm(phi-ps)
    err=dict(
        balance=max(abs(x.sum()-g),abs(xr.sum()-g),abs(yr.sum()-g))/g,
        complement=max(abs(pbar+prbar-1.).max(),abs(adj+rev-1.).max()),
        maximum=max(0.,-min(z.min() for z in (pbar,prbar,adj,rev,phi,ps)),max(z.max() for z in (phi,ps))-1.),
        mixture=abs(gavg-gs-mix)/g,steady=abs(g-gavg-steady)/g,local=abs(gel-gs-local)/g,
        directed=abs(g-gel-mix-steady+local)/g,
        total=abs(g-gs-norm(pbar-ps))/g)
    # Common change m of both contacts. U feeds the floating probes,
    # V measures escape. Summed over the two leads direct terms cancel.
    u=(b+c)*beta[:,None]
    v=(l+r)*beta[:,None]
    D=u.sum(axis=1)
    common_step=np.linalg.solve(bar,u.T@en)
    H=float(en@(D*en-v@common_step))
    require(H>0.,'active heat response')
    # Left particle current out of L for common heating. Total lead heat
    # current out of L and R for unit left-potential perturbation.
    a=float((beta*en)@l.sum(axis=1)-(beta@l)@common_step)
    h=float(en@(beta*b.sum(axis=1)-v@pbar))
    forward=float(en@(y-x)/g)
    reverse=float(en@(yr-xr)/g)
    # d*m is the symmetric lead response. The direct path cancels.
    d=.5*beta*((b@adj-r@pbar)+(l@prbar-c@rev))
    cross=.5*(a+h)
    err.update(charge=abs(en@(x-xr)-a)/g,heat=abs(en@(yr-y)-h)/g,
               mixed=abs(en@d-cross)/g,shift=abs((reverse-forward)*.5-cross/g),
               gauge=abs(d.sum())/g,thermal=abs(H-norm(en[:,None]-common_step))/g)
    thermal=cross**2/H
    opt,best,eq,lam=masks(u,v,bar,d,g)
    qopt=np.linalg.solve(bar,u.T@opt)
    normopt=norm(opt[:,None]-qopt)
    # Complete the square for a unit left bias, followed by the negative
    # of the optimal mask. Both residual costs are weighted squares.
    budget=norm(pbar-ps+(opt[:,None]-qopt))
    thermal_budget=norm(pbar-ps+(cross/H)*(en[:,None]-common_step))
    err.update(opt_power=abs(normopt-best)/g,opt_linear=abs(opt@d-best)/g,
               opt_budget=abs(g-gs-best-budget)/g,
               thermal_budget=abs(g-gs-thermal-thermal_budget)/g,
               hierarchy=max(0.,thermal-best,best-(g-gs),gs-gel)/g)
    vals=dict(G=g,elastic=gel,symmetric_elastic=gs,symmetric_voltage=gavg,
              direct=float(beta@tau),mix=mix,steady=steady,local=local,
              forward=forward,reverse=reverse,thermal=thermal,optimal=best,
              heat=H,charge_cross=a,heat_cross=h,symmetric_cross=cross,
              opt_cost=budget,thermal_cost=thermal_budget,
              flux=float(flux),asymmetry=float(sym),condition=float(np.linalg.cond(bar)),
              mask_min_eigenvalue=lam,mask_residual=eq,mask_extrema=[float(min(opt)),float(max(opt))])
    diag=dict(errors={k:float(v) for k,v in err.items()},closure=float(max(err.values())))
    diag['valid']=bool(diag['closure']<=1.e-8 and eq<=1.e-8)
    data=dict(input=x,output=y,reverse_input=xr,reverse_output=yr,thermal_load=D*en-v@common_step,
              optimal=opt,common_step=common_step,mask_step=qopt,potential=pbar,sym_potential=sbar)
    return {**vals,**diag},data


def compute(e,w,mu,kt,t):
    e,w=quadrature(e,w,kt,mu)
    y=(e-mu)/kt
    beta=w*expit(y)*expit(-y)/kt
    return response(beta,y,t)


def agreement(a,b):
    ck={k:abs(a[k]/b[k]-1.) for k in ('G','elastic')}
    for k in ('symmetric_elastic','thermal','optimal','local'):
        ck[k]=abs(a[k]/a['G']-b[k]/b['G'])
    return dict(stable=bool(max(ck.values())<=.002),**ck)
