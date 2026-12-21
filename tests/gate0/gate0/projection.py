"""Test the frontier-shell hypothesis with no fitted dimer corrections."""
from rings import *
def run(w):
    H,C,B,I,n=sample(w)
    f=np.load('local'+str(w)+'.npz')
    e,V=f['e'],f['V']
    results=[]
    for ik,k in enumerate(K):
        h=H(k);T=h-C
        U=T@V
        p=V.conj().T@U
        for m in (16,32,64,128,192,240):
            lo=128-m//2;hi=128+m//2
            assert min(e[lo]-e[lo-1],e[hi]-e[hi-1])>1e-7
            col=slice(lo,hi)
            y,L=eigh(np.diag(e[col])+p[col,col])
            edges=slice(m//2-1,m//2+1)
            X=V[:,col]@L[:,edges]
            residual=np.linalg.norm(h@X-X*y[edges],axis=0)
            W=X[B]
            results.append(dict(w=w,k=k,m=m,edges=y[edges].tolist(),window=y[(y>-.6)&(y<.92)].tolist(),
                                residual=residual.tolist(),boundary_weight=(abs(W)**2).sum(axis=0).tolist()))
    Path('projection'+str(w)+'.json').write_text(json.dumps(results,indent=2))
    print(w,[(r['m'],r['edges'],len(r['window'])) for r in results[:6]])
if __name__=='__main__':
    for w in (.5,1.):run(w)
