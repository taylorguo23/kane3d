"""A pre-specified numerical stress case. An external reader must still reserve a blind holdout."""
from rings import *
import counts,adaptive
from scipy.sparse import diags
# Additional generic k, contact shift +0.050 eV, unchanged interior and frozen algorithm.
point=[[.223,.109,0.]]
def changed(w):
    H,C,B,I,n=sample(w)
    diag=np.zeros(C.shape[0]);diag[B]=.05
    return (lambda k:H(k)+diags(diag)),C,B,I,n
def main():
    import os
    folder=Path('challenge')
    folder.mkdir(exist_ok=True)
    os.chdir(folder)
    counts.sample=adaptive.sample=changed
    counts.K=adaptive.K=point
    counts.counts(1.)
    adaptive.run(1.)
    h=changed(1.)[0](point[0])
    vals=eigh(h.toarray(order='F'),eigvals_only=True,overwrite_a=True,check_finite=False)
    np.save('ref1.0_1.npy',vals)
    print('new reference edges',vals[993:995])
if __name__=='__main__':main()
