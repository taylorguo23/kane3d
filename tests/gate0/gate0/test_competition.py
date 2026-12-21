"""Synthetic branching tests. No performance measurement is encoded in these values."""
from competition import compare
import unittest
def example(name,seconds):
    return dict(id=name,mechanism='fixture',falsifier='fixture',contract_sha256='test',evidence_sha256='fixture',
      cases={'A':dict(count_match=True,domain_pass=True,physics_pass=True,residual_eV=1e-10,
      orthogonality=1e-10,ordered_error_eV=1e-6,reference_s=1.,verified_s=seconds,reference_memory=1.,peak_memory=1.)})
class TestRanking(unittest.TestCase):
    def test_decline(self):
        a,b=example('A',.6),example('B',.7)
        self.assertEqual(compare([a,b],budget=3)['action'],'ROLL_BACK_AND_REPROPOSE')
        self.assertEqual(compare([a,b],budget=2)['action'],'ROLL_BACK_OR_FULL_REFERENCE')
    def test_veto(self):
        a=example('A',.01);a['cases']['A']['count_match']=False
        self.assertEqual(compare([a],budget=3)['action'],'RECOUNT_OR_RESEED')
        a=example('A',None)
        self.assertEqual(compare([a],budget=3)['action'],'HOLD_COST_UNKNOWN')
        b=example('B',.7);b['contract_sha256']='different'
        self.assertEqual(compare([a,b],budget=3)['action'],'HOLD_CHANGED_BENCHMARK')
if __name__=='__main__':unittest.main()
