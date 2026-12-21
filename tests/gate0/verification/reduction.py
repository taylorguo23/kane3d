"""Finite-energy exact boundary reduction on a 20-orbital atomistic PbSe control."""
from spectrum import compare
from geometry import *
from scipy.linalg import solve,inv
from numpy.linalg import norm
import time
key='sq4_1.9_1'
m=mask(key)
a,L,xyz,pairs,shifts,_,_=net(m)
sel=np.unique(pairs[np.any(shifts!=0,axis=1)])
B=np.flatnonzero(np.repeat(np.isin(np.arange(len(xyz)),sel),20))
I=np.setdiff1d(np.arange(20*len(xyz)),B)
offset=np.zeros_like(xyz);offset[np.flatnonzero(a)%2==0,0]=.5*m.a_ref_A
q=(xyz-offset)/L
h0,_=compare(key,(0,0,0),raw=True)
R=h0[I][:,B].toarray()
D=h0[I][:,I].toarray()
rng=np.random.default_rng(9233)
b=rng.normal(size=len(B))+1j*rng.normal(size=len(B));b/=norm(b)
f=np.zeros(len(q)*20,complex);f[B]=b
runs=[]
def A(k):
    H,apply=compare(key,k,raw=True)
    u=np.repeat(np.exp(2j*np.pi*(q@k)),20)
    HH=H.multiply(u[:,None]).multiply(u.conj()[None,:]).tocsr()
    assert np.max(np.abs((HH-h0)[I,:].data),initial=0)<1e-12
    return HH[B][:,B].toarray(),lambda x:u*apply(u.conj()*x),HH
corners=np.array([[0,0,0],[.5,0,0],[.5,.5,0],[0,0,0]],float)
path=np.concatenate([np.linspace(p,r,10,endpoint=False) for p,r in zip(corners,corners[1:])]+[corners[-1:]])
models=[A(k) for k in path]
for E in [.825,.90]:
    z=E+.02j
    ti=time.perf_counter()
    U=solve(z*np.eye(len(I))-D,R,check_finite=False)
    T=z*np.eye(len(B))-R.conj().T@U
    print('setup',time.perf_counter()-ti,flush=True)
    for index,(k,(h,apply,HH)) in enumerate(zip(path,models)):
        G=inv(T-h,check_finite=False)
        x=np.zeros_like(f);x[B]=G@b;x[I]=U@x[B]
        res=norm(z*x-apply(x)-f)
        rho=-np.trace(G).imag/np.pi/len(B)
        row=dict(E_eV=E,k=k.tolist(),index=index,N=len(f),B=len(B),I=len(I),LDOS_per_contact_orbital_eV_inv=rho,residual=res)
        if index in [0,10,20,13]:
            full=solve(z*np.eye(len(f))-HH.toarray(),f,check_finite=False)
            row['full_solve_relative_error']=norm(full-x)/norm(full)
        assert res<1e-10 and rho>0
        runs.append(row)
        Path('reduction.json').write_text(json.dumps(runs,indent=2))
        if index in [0,10,20,30]:print(row,flush=True)
