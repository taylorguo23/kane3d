from rings import *
from geometry import check
data={}
for w in (0.5,1.0):
    key='sq4_1.9_'+str(w);a,L,X,p,sh,_,comp=net(mask(key))
    b=np.unique(p[np.any(sh,axis=1)])
    assert len(comp)==1 and comp[0][1]==2 and not np.any(sh[:,2])
    G=check(key)
    G.update(half_cell=float(L[0]/2),crossing_bonds=int(np.any(sh,axis=1).sum()),endpoints=len(b))
    data[str(w)]=G
    print(w,L,G)
    np.savez('sites'+str(w)+'.npz',L=L,X=X,p=p,sh=sh,b=b)
    from spectrum import compare
    G['parity']=[compare(key,k,solve=False) for k in K]
Path('cells.json').write_text(json.dumps(data,indent=2,default=str))
