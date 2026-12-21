from geometry import *
tiles={}
for name in ['Hg12_2.5','Hg9_2.5','sq4_1.9_0','sq4_1.9_1','legacy','tiled']:
    m=mask(name);a,L,xyz,bonds,sh,p,C=net(m)
    tiles[name+'_xyz']=xyz/10
    tiles[name+'_L']=L/10
    tiles[name+'_cut']=np.unique(bonds[np.any(sh!=0,axis=1)])
    tiles[name+'_species']=np.flatnonzero(a)%2
np.savez_compressed('masks.npz',**tiles)
