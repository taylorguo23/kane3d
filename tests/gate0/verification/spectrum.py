"""Coordinate-pair CSR versus the actual CPU stencil. Shares only the masks and local TB tables."""
from geometry import *
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil,RS_NN_DIRS
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from numpy.linalg import norm
import sys

def compare(key,k,solve=True,raw=False):
    m=mask(key);a,L,xyz,pairs,sh,p,C=net(m)
    c=get_material_card('PbSe')
    assert not c.nnn_sk
    s=MatrixFreeRocksaltStencil.from_2bit_masks(repeat=m.repeat,anion_codes=m.anion_codes,cation_codes=m.cation_codes,params=c.to_gpu_stencil_params(),k_frac=k,a_ref_A=m.a_ref_A,include_nnn=False,passivation_anion_shift_eV=0.,passivation_cation_shift_eV=0.)
    loc=s.local_dim; ids=np.flatnonzero(a);modes=np.repeat(a>0,loc);N=len(ids)*loc
    rng=np.random.default_rng(915)
    def mv(x):
        full=np.zeros(s.dimension,complex);full[modes]=x
        return s.matvec_cpu(full)[modes]
    rows=[];cols=[];vs=[]
    def add(i,j,M):
        r,c=np.nonzero(M);rows.append(i*loc+r);cols.append(j*loc+c);vs.append(M[r,c])
    for i,u in enumerate(ids):
        add(i,i,(s._onsite_cat_tbl if u%2 else s._onsite_an_tbl)[a[u]-1])
    dirs={tuple(map(int,t)):j for j,t in enumerate(RS_NN_DIRS)}
    for (i,j),w in zip(pairs,sh):
        if ids[i]%2:i,j,w=j,i,-w
        assert ids[j]%2 and ids[i]%2==0
        d=np.rint((xyz[j]-xyz[i]+w*L)*2/m.a_ref_A).astype(int)
        phi=np.pi*np.dot(k,(d+[1,0,0])/np.array(m.repeat))
        h=s._hop_nn_spin[a[ids[j]]-1][dirs[tuple(d)]]*np.exp(1j*phi)
        add(i,j,h);add(j,i,h.conj().T)
    H=coo_matrix((np.concatenate(vs),(np.concatenate(rows),np.concatenate(cols))),shape=(N,N)).tocsr()
    if raw:return H,mv
    x=rng.normal(size=N)+1j*rng.normal(size=N);x=x/norm(x)
    parity=norm(mv(x)-H@x)/norm(H@x)
    assert parity<1e-12
    scale=float(np.max(np.asarray(abs(H).sum(axis=1))))*1.01
    old=np.zeros(s.dimension,complex);old[modes]=x;now=s.matvec_cpu(old)/scale
    b=x;cur=H@x/scale;err=[]
    for _ in range(2,33):
        b,cur=cur,(2/scale)*(H@cur)-b
        s.chebyshev_step_cpu(now,old,scale,0)
        old,now=now,old
        err.append(float(norm(now[modes]-cur)/norm(cur)))
    row=dict(key=key,k=k,N=N,atoms=len(ids),nnz=int(H.nnz),rank=C[0][1],matvec_error=parity,max_recursion_error=max(err),scale_eV=scale)
    print('parity',row,flush=True)
    if solve:
        ev,v=eigsh(H,k=12,sigma=.1,which='LM',tol=1e-10,v0=x)
        row.update(eigenvalues_eV=sorted(ev.tolist()),max_stencil_residual_eV=max(norm(mv(t)-e*t) for t,e in zip(v.T,ev)))
        print('solved',row,flush=True)
    return row
if __name__=='__main__':
    result=[]
    for key in sys.argv[1:] or ['sq4_1.9_0','sq4_1.9_1']:
        for k in [(0,0,0),(.5,0,0),(.5,.5,0),(.17,.29,0)]:
            result.append(compare(key,k,k[-2]!=.29))
            Path('control/spectrum.json').write_text(json.dumps(result,indent=2))
