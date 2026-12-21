"""Vary only the crossing hopping at fixed geometry. Exact local eigenvectors for leakage."""
from rings import *
def sweep():
    H,C,B,I,n=sample(1.0)
    T=H(K[0])-C
    f=np.load('local1.0.npz'); V=f['V'];e=f['e']
    out=[]
    for lam in [.1,.5,1.]:
        h=C+lam*T
        t=time.perf_counter()
        y,X=eigh(h.toarray(order='F'),subset_by_index=[n-10,n+9],overwrite_a=True,check_finite=False)
        assert y[0]<-.60 and y[-1]>.92
        assert (y<.16).sum()==10
        err=float(np.linalg.norm(h@X-X*y,axis=0).max())
        assert err<1e-8
        o=dict(lam=lam,levels=y.tolist(),edges=y[9:11].tolist(),residual=err,wall=time.perf_counter()-t,trial=[])
        for m in [16,64,128,240]:
            j=128-m//2;z=128+m//2;P=V[:,j:z]
            er=eigh(np.diag(e[j:z])+lam*(P.conj().T@(T@P)),eigvals_only=True)
            leakage=1-(abs(P.conj().T@X[:,8:12])**2).sum(axis=0).reshape(2,2).mean(axis=1)
            o['trial'].append(dict(m=m,edges=er[m//2-1:m//2+1].tolist(),lost_probability=leakage.tolist()))
        out.append(o)
        print(lam,o['edges'],o['trial'][0],err,flush=True)
        Path('coupling.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':sweep()
