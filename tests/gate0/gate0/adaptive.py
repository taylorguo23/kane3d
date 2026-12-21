"""Experimental k-sweep block shift-and-invert. Counts are independent of basis growth."""
from counts import factor
from rings import *
from scipy.linalg import qr
a,b,sigma=-.60,.92,.16
seed=1789
def run(w):
    H,C,B,I,n=sample(w)
    endpoint=json.loads(Path('counts'+str(w)+'.json').read_text())
    h=H(K[0])
    R=h[I][:,B].toarray()
    t0=time.perf_counter()
    d,inner,rc=factor(h[I][:,I].toarray()-sigma*np.eye(len(I)))
    Z=inner(R);F=R.conj().T@Z
    initial=time.perf_counter()-t0
    out=[]
    for ik,k in enumerate(K):
        h=H(k)
        t=time.perf_counter()
        s,contact,rc2=factor(h[B][:,B].toarray()-sigma*np.eye(len(B))-F)
        assert n==s+d
        expected=[n-endpoint[ik]['below'],endpoint[len(K)+ik]['below']-n]
        def step(x):
            z=np.empty_like(x)
            z[B]=contact(x[B]-Z.conj().T@x[I])
            z[I]=inner(x[I])-Z@z[B]
            return z
        rng=np.random.default_rng(seed); width=8
        q=rng.normal(size=(len(C.indptr)-1,width))+1j*rng.normal(size=(len(C.indptr)-1,width))
        Q=q[:,:0];W=Q;history=[]
        for rep in range(1,53):
            if rep>1:
                for _ in range(2):q=q-Q@(Q.conj().T@q)
            q=qr(q,mode='economic',check_finite=False)[0]
            z=step(q)
            if rep==1:
                inverse_defect=np.linalg.norm(h@z-sigma*z-q)/np.linalg.norm(q)
                assert inverse_defect<1e-9
            Q=np.column_stack((Q,q));W=np.column_stack((W,z))
            q=z
            if rep%4:continue
            G=Q.conj().T@W
            nu,C0=eigh(.5*(G+G.conj().T))
            E=sigma+1/nu
            ii=np.flatnonzero((E>a)&(E<b))
            idx=np.array([np.argmax(np.where(E<sigma,E,-np.inf)),np.argmin(np.where(E>sigma,E,np.inf))])
            sel=np.unique(np.r_[ii,idx]);U=Q@C0[:,sel]
            res=np.linalg.norm(h@U-U*E[sel],axis=0)
            gram=np.linalg.norm(U.conj().T@U-np.eye(len(sel)))
            cnt=[int((E[ii]<sigma).sum()),int((E[ii]>sigma).sum())]
            ok=cnt==expected and res.max()<1e-8 and gram<1e-8
            history.append(dict(m=Q.shape[1],counts=cnt,residual=float(res.max()),gram=gram,passed=bool(ok)))
            if ok:break
        r=dict(w=w,k=k,expected=expected,n_occ=n,inner=d,contact=s,inner_rcond=rc,schur_rcond=rc2,solve_defect=inverse_defect,
               setup_s=initial,run_s=time.perf_counter()-t,history=history,edges=E[idx].tolist(),window=sorted(E[ii].tolist()))
        print(w,k,expected,history[-1],r['run_s'],flush=True)
        out.append(r)
        Path('adaptive'+str(w)+'.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    for w in (.5,1.):run(w)
