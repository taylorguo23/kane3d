"""Small spectra with closed answers and random unitary scattering matrices."""
import unittest
import numpy as np
from kane3d.discovery.oracle.contact_bound import response


def table(z):
    r=z.copy()
    ids=np.arange(z.shape[1])
    r[:,ids,ids]=0.
    return dict(direct=r[:,1,0],from_left=r[:,2:,0],from_right=r[:,2:,1],
                to_left=r[:,0,2:],to_right=r[:,1,2:],between=r[:,2:,2:])


def ports(p):
    p=np.array(p,float).T
    return dict(direct=np.zeros(len(p)),from_left=p,to_left=p,from_right=1.-p,to_right=1.-p,
                between=np.zeros((len(p),p.shape[1],p.shape[1])))


def independent(weights,z):
    # Densely eliminate constant potentials for all Fermi-shaped energy
    # perturbations of the two reservoirs at once. Two leads per energy.
    nt=z.shape[1]
    ne=len(weights)
    lap=np.eye(nt)*z.sum(axis=2)[:,:,None]-z
    lp=lap*weights[:,None,None]
    big=np.zeros((2*ne+nt-2,2*ne+nt-2))
    for k,q in enumerate(lp):
        ids=[2*k,2*k+1]+list(range(2*ne,len(big)))
        big[np.ix_(ids,ids)]+=q
    n=2*ne
    resp=big[:n,:n]-big[:n,n:]@np.linalg.inv(big[n:,n:])@big[n:,:n]
    sym=.5*(resp+resp.T)
    v=np.zeros(n)
    v[::2]=1.
    W=np.repeat(np.eye(ne),2,axis=0)
    p=W.T@sym@v
    return v@resp@v,p@np.linalg.pinv(W.T@sym@W,hermitian=True,rcond=1.e-11)@p


class Checks(unittest.TestCase):
    def check(self,t,x):
        a,_=response(np.full(len(x),1./len(x)),np.asarray(x),t)
        self.assertTrue(a['valid'],a)
        return a

    def test_one_probe_two_bins(self):
        # The same weights are realized by a two-channel central reservoir
        # connected by two independently transmitting beam splitters.
        a=self.check(ports([[.2,.8]]),[-1.,1.])
        for k,v in dict(G=.25,elastic=.16,optimal=.09,thermal=.09,forward=-1.2,
                        reverse=1.2,charge_cross=.3,heat_cross=.3,heat=1.).items():
            self.assertAlmostEqual(a[k],v,places=13)

    def test_nonmonotone_filter(self):
        a=self.check(ports([[.2,.8,.2]]),[-1.,0.,1.])
        self.assertLess(a['thermal'],1.e-24)
        self.assertAlmostEqual(a['optimal'],.08,places=13)
        self.assertAlmostEqual(a['G']-a['elastic'],a['optimal'],places=13)

    def test_paired_filters_cancelling_at_contacts(self):
        a=self.check(ports([[.2,.8],[.8,.2]]),[-1.,1.])
        self.assertAlmostEqual(a['G']-a['elastic'],.18,places=13)
        self.assertLess(a['optimal'],1.e-24)

    def test_chiral_counterexample(self):
        # Unitary cyclic permutations. At the two energies the circulation reverses.
        q=np.eye(3)[[1,2,0]]
        a=self.check(table(np.array([q,q.T])),[-1.,1.])
        for k,v in dict(G=.75,elastic=1.,symmetric_elastic=.75,thermal=0.,optimal=0.,local=.25).items():
            self.assertAlmostEqual(a[k],v,places=13)

    def test_unitary(self):
        rng=np.random.default_rng(7061)
        for n,ne in ((3,4),(5,2),(6,43),(12,367)):
            z=rng.normal(size=(ne,n,n))+1j*rng.normal(size=(ne,n,n))
            z=abs(np.linalg.qr(z)[0])**2
            w=rng.random(ne)+.1
            en=rng.normal(size=ne)
            g,opt=independent(w,z)
            a,_=response(w,en,table(z))
            b,_=response(w,1.-en,table(z.transpose(0,2,1)))
            c,_=response(w,en,table(z[:,[1,0]+list(range(2,n))][:,:,[1,0]+list(range(2,n))]))
            self.assertTrue(all(item['valid'] for item in (a,b,c)))
            self.assertAlmostEqual(a['G'],g,places=11)
            self.assertAlmostEqual(a['optimal'],opt,places=11)
            for k in ('thermal','optimal','G','elastic','heat','symmetric_elastic','mix','local','steady'):
                self.assertAlmostEqual(a[k],b[k],places=11)
                self.assertAlmostEqual(a[k],c[k],places=11)
            self.assertAlmostEqual(a['forward'],b['reverse'],places=12)
            self.assertAlmostEqual(a['forward'],c['reverse'],places=12)
            self.assertAlmostEqual(a['heat_cross'],-b['charge_cross'],places=11)

    def test_negligible_mass_retains_mask(self):
        # A node-by-node test. Weighted integrals alone can agree even when
        # an inaccurate divided tail value makes finite perturbations unusable.
        b=np.geomspace(1.e-72,1.,240)
        p=.5+.37*np.sin(np.arange(len(b)))
        a,q=response(b,np.linspace(-40,40,len(b)),ports([p]))
        self.assertTrue(a['valid'],a)
        exact=p-p@b/b.sum()
        self.assertLess(abs(q['optimal']-exact).max(),1.e-12)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            response(np.array([1.,0.]),np.array([1.,2.]),ports([[.1,.2]]))
        t=ports([[.1,.2]])
        t['to_left']=t['to_left']+.05
        with self.assertRaises(ValueError):
            self.check(t,[1.,2.])


if __name__=='__main__':
    unittest.main()
