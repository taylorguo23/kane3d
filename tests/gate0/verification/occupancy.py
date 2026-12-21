from spectrum import compare
from geometry import *
from scipy.linalg import eigvalsh
d=[]
for key in ['sq4_1.9_0','sq4_1.9_1']:
    a=net(mask(key))[0]; an=int((a[::2]>0).sum());cat=int((a[1::2]>0).sum())
    n=8*an+2*cat
    for k in [(0,0,0),(.5,0,0),(.5,.5,0)]:
        H,_=compare(key,k,raw=True)
        e=eigvalsh(H.toarray(order='F'),overwrite_a=True,driver='evr',check_finite=False)
        d.append(dict(key=key,k=k,an=an,cat=cat,n_occ=n,n_below_point1=int(sum(e<.1)),HOMO_eV=e[n-1],LUMO_eV=e[n],gap_eV=e[n]-e[n-1],below_eV=max(e[e<.1]),above_eV=min(e[e>.1])))
        Path('occupancy.json').write_text(json.dumps(d,indent=2))
        print(d[-1],flush=True)
