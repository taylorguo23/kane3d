"""Exercise unmodified Kane3D's Schur routine on the entire Gamma cell as one cluster."""
from rings import *
from kane3d.multiscale.wannier_patch import apply_time_reversal as tr,schur_downfold_cluster
import scipy.sparse as sp
from kane3d.multiscale.wannier_patch import trs_error
from scipy.sparse.linalg import splu
def run():
    h=sample(1.)[0](K[0])
    f=np.load('local1.0.npz')
    V=f['V'][:,120:136]
    cols=[]
    for u in V.T:
        if cols:
            S=np.array(cols).T
            u=u-S@(S.conj().T@u)
        if np.linalg.norm(u)>1e-7:
            u=u/np.linalg.norm(u);cols.extend([u,tr(u)])
    P=np.array(cols).T;N,m=P.shape
    assert m==16 and np.linalg.norm(P-V@(V.conj().T@P))<1e-8
    def compute(t):
        # The production call is tested separately. Retain its rejection and tolerance.
        prod={}
        try:
            out=schur_downfold_cluster(h,P,t,check_trs=True)
            y0=eigh(out.H_eff,eigvals_only=True)
            prod=dict(status='returned',raw_trs=out.raw_trs_err,solver=out.solver_path,levels=y0.tolist())
        except ValueError as ex:
            if 'raw TRS error' not in str(ex):raise
            prod=dict(status='rejected',reason=str(ex))
        # Independent bordered solve avoids inversion of the full Green function near its poles.
        A=sp.bmat([[t*sp.eye(N)-h,sp.csc_matrix(P)],[sp.csc_matrix(P.conj().T),None]],format='csc')
        Hpp=P.conj().T@(h@P)
        rhs=np.vstack([h@P-P@Hpp,np.zeros((m,m))])
        X=splu(A,permc_spec='MMD_AT_PLUS_A').solve(rhs)[:N,:]
        J=np.eye(m)+X.conj().T@X
        j,U0=eigh(J)
        Zs=(U0*j**(-.5))@U0.conj().T
        W=(P+X)@Zs
        raw=W.conj().T@(h@W)
        sym=trs_error(raw,parity=1,metric='max')
        assert sym<1e-12 and np.max(abs(raw-raw.conj().T))<1e-12
        y,v=eigh((raw+raw.conj().T)/2)
        if prod['status']=='returned':
            prod['vs_bordered_eV']=float(max(abs(y-y0)))
            assert prod['vs_bordered_eV']<1e-8
        U=W@v
        assert np.linalg.norm(U.conj().T@U-np.eye(m))<1e-7
        res=np.linalg.norm(h@U-U*y,axis=0)
        vi=np.flatnonzero(y<.16)[-1];ci=vi+1
        return dict(anchor=float(t),levels=y.tolist(),edges=y[[vi,ci]].tolist(),edge_residual=res[[vi,ci]].tolist(),
                    window_count=int(np.sum((y>-.6)&(y<.92))),raw_trs=sym,solver='independent_bordered',production=prod)
    common=compute(.16)
    data=dict(center=common)
    print('center',common,flush=True)
    for i,side in enumerate(['v','c']):
        history=[];t=common['edges'][i]
        for step in range(4):
            r=compute(t)
            print(side,step,t,r['edges'][i],r['edge_residual'][i],r['window_count'],r['production']['status'],flush=True)
            history.append(r)
            data[side]=history
            Path('schur_trial.json').write_text(json.dumps(data,indent=2))
            t=r['edges'][i]
            if r['edge_residual'][i]<1e-8:break
        data[side]=history
        Path('schur_trial.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':run()
