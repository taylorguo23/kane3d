"""No training or spectrum required. Numerically count a Hermitian interval via block inertia."""
from rings import *
from scipy.linalg.lapack import zhetrf,zhetrs,zhecon
def factor(a):
    a=np.asfortranarray(a)
    if np.max(abs(a-a.conj().T))>1e-9:raise ArithmeticError('not Hermitian')
    n=len(a)
    norm=np.linalg.norm(a,1)
    m,ip,info=zhetrf(a,lower=1,overwrite_a=1,lwork=64*n)
    if info:raise ArithmeticError(('singular',info))
    rc,info=zhecon(m,ip,norm,lower=1)
    if info or rc<1e-12:raise ArithmeticError(('unsafe pole',rc))
    j=0;count=0
    while j<n:
        if ip[j]>0:
            count+=int(m[j,j].real<0);j+=1
        else:
            ell=np.linalg.eigvalsh(m[j:j+2,j:j+2],UPLO='L')
            count+=int((ell<0).sum());j+=2
    def apply(b):
        x,info=zhetrs(m,ip,np.asfortranarray(b),lower=1,overwrite_b=0)
        if info:raise ArithmeticError(info)
        return x
    return count,apply,rc
def counts(w):
    H,C,B,I,n=sample(w)
    HH=[H(k) for k in K]
    A=[v[B][:,B].toarray() for v in HH]
    R=HH[0][I][:,B].toarray()
    D=HH[0][I][:,I].toarray()
    for v in HH:
        assert np.max(abs((v-HH[0])[I,:].data),initial=0)<1e-11
    out=[]
    for u in [-.60,.92]:
        t=time.perf_counter()
        d,solve,rc=factor(D-u*np.eye(len(I)))
        Z=solve(R);F=R.conj().T@Z
        setup=time.perf_counter()-t
        for k,h in zip(K,A):
            t=time.perf_counter()
            s,_,rc2=factor(h-u*np.eye(len(B))-F)
            out.append(dict(k=k,E=u,inner=d,boundary=s,below=s+d,setup_s=setup,one_s=time.perf_counter()-t,
                            inner_rcond=rc,schur_rcond=rc2))
        print(w,u,[x['below'] for x in out[-4:]],setup,flush=True)
        Path('counts'+str(w)+'.json').write_text(json.dumps(out,indent=2))
        del solve
if __name__=='__main__':
    for w in [.5,1.]:counts(w)
