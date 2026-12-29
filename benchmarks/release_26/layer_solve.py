"""Solve a Hermitian cyclic layer system, carrying inertia and arbitrary right sides.

Retain one thin boundary plane. Interior elimination introduces fill only onto
that plane and the next layer. The shifts are in eV. A factorization is reused
for the eigenspace and its response. Failure of a residual check invalidates it.
"""
from __future__ import annotations
import numpy as np
try:
    from scipy.linalg.lapack import zhesv, zhetrs
except ImportError as exc:
    raise ImportError("The optional layer solver needs scipy.linalg.lapack.zhetrs. "
                      "Install the 'response' extra or SciPy >= 1.15.3.") from exc


def inertia(ld,pivot):
    """Count signs of the 1x1 and 2x2 lower Bunch--Kaufman pivots."""
    neg = 0
    count = 0
    smallest = np.inf
    diag=ld.diagonal().real
    i=0
    while i<len(pivot):
        if pivot[i]>0:
            val=diag[i]
            neg+=int(val<0)
            smallest=min(smallest,abs(val))
            i+=1
        else:
            if i+1==len(pivot) or pivot[i]!=pivot[i+1]:
                raise ArithmeticError("Broken pivot pair")
            u=ld[i+1,i]
            eig=np.linalg.eigvalsh([[diag[i],np.conj(u)],[u,diag[i+1]]])
            smallest=min(smallest,float(np.min(abs(eig))))
            neg+=int(np.sum(eig<0))
            count+=1
            i+=2
    if not np.isfinite(smallest) or smallest<=1.e-16:
        raise ArithmeticError("Near singular factor")
    return neg, count, float(smallest)


def solve_factor(ld,piv,y):
    x,info=zhetrs(ld,piv,np.asfortranarray(y,dtype=np.complex128),lower=1,overwrite_b=False)
    if info:
        raise ArithmeticError(("solve",info))
    return x


class LayerFactor:
    """Block LDL* with Bunch--Kaufman pivots inside layers."""

    def __init__(self,h,plane,shift,seed=812076):
        tags,sizes=np.unique(plane,return_counts=True)
        self.n=h.shape[0]
        self.shift=shift
        if self.n!=len(plane) or h.shape!=(self.n,self.n) or len(tags)<3:
            raise ValueError("Shape")
        self.tests=[]
        rng=np.random.default_rng(seed)
        tags=np.roll(tags,-int(np.argmin(sizes)))
        ii=[np.flatnonzero(plane==t) for t in tags]
        pos=np.empty(self.n,int)
        for j,x in enumerate(ii):
            pos[x]=j
        r,c=h.nonzero()
        steps=abs(pos[r]-pos[c])
        if not np.isin(steps,[0,1,len(tags)-1]).all():
            raise ValueError("Nonlocal coupling between planes")
        self.ix=ii
        def get(i,j):
            return h[ii[i]][:,ii[j]].tocsr()
        def diag(i):
            mat=get(i,i).toarray()
            mat[np.diag_indices_from(mat)]-=shift
            return mat
        def factor(a,b,layer):
            n=len(a)
            rel=np.max(abs(a-a.conj().T))/max(1.,np.max(abs(a)))
            probe=rng.normal(size=(n,2))+1j*rng.normal(size=(n,2))
            rhs=np.asfortranarray(np.hstack([b,probe]))
            sym=np.asfortranarray(.5*(a+a.conj().T))
            ld,ipiv,z,info=zhesv(sym,rhs,lower=1,lwork=96*n,overwrite_a=True,overwrite_b=True)
            if info:
                raise ArithmeticError(("factor",info))
            neg,pairs,small=inertia(ld,ipiv)
            res=np.linalg.norm(a@z[:,-2:]-probe)/np.linalg.norm(probe)
            if b.size:
                x=rng.normal(size=(b.shape[1],2))+1j*rng.normal(size=(b.shape[1],2))
                actual=b@x
                res=max(res,np.linalg.norm(a@(z[:,:-2]@x)-actual)/max(1.,np.linalg.norm(actual)))
            if not np.isfinite([rel,res]).all() or rel>1.e-8 or res>1.e-7:
                raise ArithmeticError(("pivot residual",int(layer),rel,res))
            self.tests.append(dict(tag=int(layer),dimension=n,neg=neg,pairs=pairs,smallest=small,
                                   asymmetry=float(rel),error=float(res)))
            return ld,ipiv,z[:,:-2]
        self.layers=[]
        s,cur,F=diag(0),diag(1),get(1,0).toarray()
        d=len(s)
        # The transfer blocks t_i = D_i^{-1}[F_i,B_i] are sufficient
        # for both triangular substitutions. B_i goes to the next layer.
        for i in range(1,len(tags)):
            last=i==len(tags)-1
            link=None if last else get(i,i+1)
            rhs=F if last else np.hstack([F,link.toarray()])
            ld,ipiv,trans=factor(cur,rhs,tags[i])
            self.layers.append((ld,ipiv,trans))
            s-=F.conj().T@trans[:,:d]
            if not last:
                nxt=link.getH().tocsr()
                F=get(i+1,0).toarray()-nxt@trans[:,:d]
                cur=diag(i+1)-nxt@trans[:,d:]
        self.root=factor(s,np.empty((d,0),complex),tags[0])[:2]
        self.count=sum(g["neg"] for g in self.tests)
        self.stats=dict(occupation=self.count,shift_eV=float(shift),n_layers=len(tags),
                        pairs=sum(r["pairs"] for r in self.tests),min_pivot=min(r["smallest"] for r in self.tests),
                        max_pivot_residual=max(r["error"] for r in self.tests),
                        max_asymmetry=max(r["asymmetry"] for r in self.tests),
                        array_bytes=sum(sum(v.nbytes for v in x) for x in self.layers+[self.root]))

    def solve(self,b):
        if b.ndim!=2 or b.shape[0]!=self.n or not np.isfinite(b).all():
            raise ValueError("Right hand sides")
        y=[np.array(b[x],dtype=complex,order="F",copy=True) for x in self.ix]
        d=len(y[0])
        for i,(ld,piv,t) in enumerate(self.layers,1):
            # t^H times the unsolved rhs equals [F,B]^H D^{-1} rhs
            corr=(y[i].conj().T@t).conj().T
            y[0]-=corr[:d]
            if i+1<len(y):
                y[i+1]-=corr[d:]
            y[i]=solve_factor(ld,piv,y[i])
        y[0]=solve_factor(*self.root,y[0])
        for i in range(len(self.layers),0,-1):
            t=self.layers[i-1][-1]
            if i+1<len(y):
                src=np.vstack([y[0],y[i+1]])
            else:
                src=y[0]
            y[i]-=t@src
        out=np.empty_like(b,dtype=complex)
        for x,v in zip(self.ix,y):
            out[x]=v
        if not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite result")
        return out


def test():
    from scipy.sparse import csr_matrix
    worst=0.
    count=0
    piv=0
    rng=np.random.default_rng(18482)
    for shapes in ((2,4,3),(5,7,1,2,5,7,9,3),(15,13,12,11,10,9,8,14,10)):
        plane=np.repeat(np.arange(len(shapes)),shapes)
        rng.shuffle(plane)
        n=len(plane)
        steps=abs(plane[:,None]-plane[None,:])
        a=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        a*=np.isin(steps,[0,1,len(shapes)-1])
        h=a+a.conj().T
        e=np.linalg.eigvalsh(h)
        for shift in (-90.,-3.71,0.,2.49,91.,e[n//2]+3.e-5):
            f=LayerFactor(csr_matrix(h),plane,shift)
            if f.count!=int((e<shift).sum()):
                raise ArithmeticError("Inertia")
            piv+=f.stats["pairs"]
            for cols in (1,11):
                b=rng.normal(size=(n,cols))+1j*rng.normal(size=(n,cols))
                x=f.solve(b)
                m=h-shift*np.eye(n)
                rel=np.linalg.norm(m@x-b)/np.linalg.norm(b)
                ref=np.linalg.solve(m,b)
                diff=np.linalg.norm(ref-x)/np.linalg.norm(ref)
                if max(rel,diff)>3.e-8:
                    raise ArithmeticError((rel,diff))
                count+=1
                worst=max(rel,diff,worst)
    print(count,piv,float(worst))


if __name__=="__main__":
    test()
