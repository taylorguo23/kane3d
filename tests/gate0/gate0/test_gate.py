"""Deliberate mutations to ensure evidence loss never promotes the claim."""
import os,json,shutil,tempfile,unittest
from pathlib import Path
from loop import replay,propose
from gate0 import check,verdict
class TestReview(unittest.TestCase):
    def test_saved(self):
        self.assertEqual(replay()['attempts'][-1]['action'],'HOLD_TEST_NEW_FAMILY')
    def test_missing_or_corrupted(self):
        origin=Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            for f in origin.glob('*0.5*.json'):shutil.copy(f,tmp)
            for f in origin.glob('ref0.5*.npy'):shutil.copy(f,tmp)
            try:
                os.chdir(tmp)
                p=Path('adaptive0.5.json');backup=p.read_text()
                for key,val in [('gram',1.),('residual',.2)]:
                    rows=json.loads(backup);rows[0]['history'][-1][key]=val;p.write_text(json.dumps(rows))
                    with self.assertRaises(AssertionError):check(.5)
                rows=json.loads(backup);rows[0]['window'].pop();p.write_text(json.dumps(rows))
                with self.assertRaises(AssertionError):check(.5)
                rows=json.loads(backup);rows[0]['window'][2]+=.01;p.write_text(json.dumps(rows))
                with self.assertRaises(AssertionError):check(.5)
                p.unlink()
                with self.assertRaises(FileNotFoundError):check(.5)
            finally:os.chdir(origin)
    def test_decisions(self):
        self.assertEqual(verdict(False,0,0,0),'RECOUNT_OR_RESEED')
        self.assertEqual(verdict(True,0,.2,0),'GROW_OR_REORTHOGONALIZE')
        self.assertEqual(propose([{}],3),'HOLD_MISSING_EVIDENCE')
        c=dict(route='block',same_problem=True,evidence_complete=True,mechanism=True,numerics=False)
        self.assertEqual(propose([c],0),'FULL_REFERENCE_OR_HOLD')
        self.assertEqual(propose([dict(c,pole_safe=False)],1),'REPARTITION_OR_CHANGE_SHIFT')
        self.assertEqual(propose([dict(c,numerics=True,transfer=True)],1),'HOLD_MATCHED_COMPARATOR')
        self.assertEqual(propose([dict(c,numerics=True,transfer=True,matched_cost=True)],1),'PIVOT_COST_OR_DROP_SPEED_CLAIM')
if __name__=='__main__':unittest.main()
