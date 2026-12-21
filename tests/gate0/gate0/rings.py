"""PbSe plane, 1.9 nm truncated cubes, 4^3 repeats. Centered boundaries."""
import numpy as np, time, json
from pathlib import Path
from spectrum import compare
from geometry import mask,net
from scipy.sparse import csr_matrix
from scipy.linalg import eigh
K=[[0.,0.,0.],[.5,0.,0.],[.5,.5,0.],[.173,.293,0.]]
def sample(neck):
    key='sq4_1.9_'+str(neck)
    m=mask(key)
    a,L,xyz,pairs,shift,_,comp=net(m)
    x=np.zeros_like(xyz);x[np.flatnonzero(a)%2==0,0]=.5*m.a_ref_A
    q=(xyz-x)/L
    kB=np.unique(pairs[np.any(shift!=0,axis=1)])
    B=np.flatnonzero(np.repeat(np.isin(np.arange(len(xyz)),kB),20))
    I=np.setdiff1d(np.arange(20*len(xyz)),B)
    n=int(8*(a[::2]>0).sum()+2*(a[1::2]>0).sum())
    def H(k):
        h,_=compare(key,k,raw=True)
        u=np.repeat(np.exp(2j*np.pi*(q@k)),20)
        h=h.multiply(u[:,None]).multiply(u.conj()[None,:]).tocsr()
        return h
    h0=H([0,0,0]);s=h0.tocoo()
    # Remove only bonds crossing a cell face. Do not remove the neck atoms.
    cut=(abs(xyz[s.row//20]-xyz[s.col//20])>L*.5).any(axis=1)
    v=csr_matrix((s.data[cut],(s.row[cut],s.col[cut])),shape=s.shape)
    return H,h0-v,B,I,n
def reference(w):
    H,C,B,I,n=sample(w)
    out=[]
    for j,k in enumerate([None]+K):
        h=C if k is None else H(k)
        t=time.perf_counter()
        if k is None:
            e,U=eigh(h.toarray(order='F'),subset_by_index=[n-128,n+127],overwrite_a=True,check_finite=False)
            dt=time.perf_counter()-t
            np.savez('local'+str(w)+'.npz',e=e,V=U)
            y=e[127:129];print('local',w,h.shape,n,y,dt,flush=True)
        else:
            e=eigh(h.toarray(order='F'),eigvals_only=True,overwrite_a=True,check_finite=False)
            dt=time.perf_counter()-t
            y=e[n-1:n+1]
            np.save('ref'+str(w)+'_'+str(j)+'.npy',e)
            print('full',w,k,h.shape,n,y,dt,flush=True)
        out.append(dict(k=k,N=h.shape[0],B=len(B),occupation=n,v=y[0],c=y[1],s=dt))
        Path('ref'+str(w)+'.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    import sys
    reference(float(sys.argv[1]))
