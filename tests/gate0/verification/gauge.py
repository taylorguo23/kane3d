"""Probe the Bloch similarity implied by the real-space winding calculation."""
from geometry import *
from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil
from numpy.linalg import norm
def probe(key,card):
    m=mask(key)
    a,L,xyz,pairs,sh,p,components=net(m)
    kw=dict(repeat=m.repeat,anion_codes=m.anion_codes,cation_codes=m.cation_codes,a_ref_A=m.a_ref_A)
    c=get_material_card(card)
    offset=np.zeros_like(xyz)
    if m.lattice=='rocksalt':
        assert not c.nnn_sk
        s=MatrixFreeRocksaltStencil.from_2bit_masks(**kw,params=c.to_gpu_stencil_params(),include_nnn=False,passivation_anion_shift_eV=0,passivation_cation_shift_eV=0)
        offset[np.flatnonzero(a)%2==0,0]=.5*m.a_ref_A
    else:
        s=MatrixFreeZincblendeStencil.from_2bit_masks(**kw,params=c,passivation_anion_shift_eV=-15.,passivation_cation_shift_eV=15.)
        offset[np.flatnonzero(a)%2==1,:]=.25*m.a_ref_A
    rng=np.random.default_rng(311)
    q=(xyz-offset)/L+p
    valid=np.repeat(a>0,s.local_dim)
    def H(x,k):
        s.set_k_frac(k)
        arr=np.zeros(s.dimension,complex);arr[valid]=x
        return s.matvec_cpu(arr)[valid]
    x=rng.normal(size=valid.sum())+1j*rng.normal(size=valid.sum())
    v0=H(x,[0,0,0]);out=[]
    for k in ((.173,0.,0.),(0.,.293,0.),(0.,0.,.413)):
        A=np.repeat(np.exp(2j*np.pi*(q@k)),s.local_dim)
        y=H(x,k)
        out.append([norm(y-v0)/norm(y),norm(y-A.conj()*H(A*x,[0,0,0]))/norm(y)])
    return dict(key=key,material=card,local_dim=s.local_dim,active_atoms=len(xyz),ranks=[d[1] for d in components],raw_vs_gauged_xyz=out)
if __name__=='__main__':
    results=[]
    for key in ['legacy','compact','tiled','sq7_3.1_1.4','sq8_3.6_1.6','sq6_3.1_0','sq6_3.1_1.4','Hg12_3.5','Hg9_0','Hg9_1.5','Hg9_2.5','Hg9_3.5']:
        for c in (['HgTe','HgTe_sp3d5s_star'] if key.startswith('Hg') else ['PbSe']):
            d=probe(key,c);results.append(d)
            print(key,c,d['local_dim'],d['ranks'],np.array(d['raw_vs_gauged_xyz']).T,flush=True)
            Path('gauge.json').write_text(json.dumps(results,indent=2))
