"""Analytic and directed checks of the fixed-field spectral response."""
import unittest
import numpy as np
from kane3d.discovery.oracle.energy_response import derivative,slope,project,spread


def fixture():
    # L -> first probe -> second probe -> R -> L, plus a balanced
    # reciprocal subnetwork. Each row receives. Each column injects.
    e=np.array([-.021,-.011,.007,.037,.052])
    w=np.array([.007,.008,.013,.008,.012])
    N=len(e)
    M=np.zeros((N,4,4))
    for i in range(4):
        M[:,(i+1)%4,i]=np.linspace(.04,.3,N)
    for (i,j),a in zip([(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)],[.011,.09,.015,.20,.014,.07]):
        M[:,i,j]+=a*(2.+np.sin(e*77+i))
        M[:,j,i]+=a*(2.+np.sin(e*77+i))
    return e,w,M


def as_table(m):
    return dict(between=m[:,2:,2:],from_left=m[:,2:,0],from_right=m[:,2:,1],
                to_left=m[:,0,2:],to_right=m[:,1,2:],direct=m[:,1,0])


class EnergyTest(unittest.TestCase):
    def test_one(self):
        e,w,_=fixture()
        a=np.full(len(e),.25)
        b=np.full(len(e),.5)
        t=dict(between=np.zeros((len(e),1,1)),from_left=a[:,None],to_left=a[:,None],
               from_right=b[:,None],to_right=b[:,None],direct=a*0)
        data,v=derivative(e,w,t,[0.],0.,0.,.01)
        self.assertTrue(data['valid'])
        g=w*slope(e/.01)/.01
        kernel=v['O']@v['source']
        ref=np.outer(g,g)/(6.*sum(g))
        np.testing.assert_allclose(kernel,ref,rtol=1.e-14)
        self.assertAlmostEqual(data['response'],sum(g)/6.)
        self.assertAlmostEqual(data['mean_kT'],0.)
        self.assertAlmostEqual(data['rms_kT']**2,2.*np.average((e/.01-np.average(e/.01,weights=g))**2,weights=g))
        self.assertAlmostEqual(data['direct'],0.)

    def test_directed(self):
        e,w,M=fixture()
        p=[.012,.002]
        h=.0099
        d,v=derivative(e,w,as_table(M),p,.02,-.02,h)
        self.assertTrue(d['valid'])
        # Reference response assembled directly by injecting one energy at
        # a time, using the unreduced directed Laplacian of all contacts.
        lap=-M.copy()
        for i in range(4):
            lap[:,i,i]=M[:,i,:].sum(axis=1)
        x=np.array([.02,-.02]+p)
        deriv=w[:,None]*slope((e[:,None]-x[None,:])/h)/h
        jac=np.einsum('eij,ej->ij',lap,deriv)
        C=[]
        for j in range(len(e)):
            dp=np.linalg.solve(jac[2:,2:],-lap[j,2:,0]*deriv[j,0])
            col=-(lap[:,1,2:]*(dp*deriv[:,2:])).sum(axis=1)
            col[j]-=lap[j,1,0]*deriv[j,0]
            C.append(col)
        C=np.array(C).T
        np.testing.assert_allclose(C,v['O']@v['source']+np.diag(v['direct']),rtol=1.e-13)
        change=(e[:,None]-e)/h
        self.assertAlmostEqual(np.sum(C*change)/C.sum(),d['mean_kT'])
        self.assertAlmostEqual(np.sqrt(np.sum(C*change**2)/C.sum()),d['rms_kT'])
        self.assertAlmostEqual(np.sum(C[abs(change)>1])/C.sum(),d['above_kT'])

    def test_reversal(self):
        # At common potential the transposed scattering table interchanges
        # the two leads under time reversal. The entire energy kernel transposes.
        e,w,M=fixture()
        q=[1,0,2,3]
        compare=[]
        for a in (M,M.transpose(0,2,1)[:,q,:][:,:,q]):
            d,v=derivative(e,w,as_table(a),[.003,.003],.003,.003,.008)
            self.assertTrue(d['valid'])
            compare.append(v['O']@v['source']+np.diag(v['direct']))
        np.testing.assert_allclose(compare[0],compare[1].T,rtol=1.e-13)

    def test_exact_edge(self):
        x=np.arange(3.)
        O=np.array([[.3],[.4],[.3]])
        B=np.array([[.2,.5,.3]])
        direct=np.ones(3)*.25
        u,_,_=spread(x,O,B,direct)
        self.assertAlmostEqual(u['above_kT'],.15/1.75)

    def test_no_shift(self):
        e,w,M=fixture()
        a,v=derivative(e,w,as_table(M),[.012,.002],.02,-.02,.01)
        k=np.eye(len(e))
        d,_,_=spread(v['x'],k,np.diag(v['incoming']),np.zeros(len(e)))
        self.assertAlmostEqual(d['mean_kT'],0.)
        self.assertAlmostEqual(d['rms_kT'],0.)
        self.assertAlmostEqual(d['above_kT'],0.)

    def test_reject(self):
        e,w,M=fixture()
        M[1,3,2]*=.99
        with self.assertRaises(ValueError):
            derivative(e,w,as_table(M),[.012,.002],.02,-.02,.01)


if __name__=='__main__':
    unittest.main()
