from rings import *
H,C,B,I,n=sample(0)
h=H([0,0,0])
e=eigh(h.toarray(order='F'),eigvals_only=True,overwrite_a=True,check_finite=False)
np.save('isolated.npy',e)
prior=json.load(open('prior.json'))[0]
for l in (e,np.array(prior['eigenvalues_eV'])):print(l[(l>-.60)&(l<=.92)])
