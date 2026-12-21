"""Read-only transition controller for competing numerical proposals. No model/API calls."""
import json,sys
from gate0 import run,require
def propose(history,remaining):
    """Every measured candidate must keep the same task, budget and tolerances."""
    if not history:return 'DECLARE_OBSERVABLE_AND_FALSIFIER'
    cur=history[-1]
    if not cur.get('evidence_complete',False):return 'HOLD_MISSING_EVIDENCE'
    if not cur.get('mechanism',False):return 'REPROPOSE_MECHANISM'
    if not cur.get('same_problem',False):return 'RESTORE_MODEL_AND_TASK'
    if cur.get('numerics',False):
        if not cur.get('transfer',False):return 'HOLD_TEST_NEW_FAMILY'
        if not cur.get('matched_cost',False):return 'HOLD_MATCHED_COMPARATOR'
        if not cur.get('speed_pass',False):return 'PIVOT_COST_OR_DROP_SPEED_CLAIM'
        return 'INDEPENDENT_REVIEW_ONLY'
    if remaining<=0:return 'FULL_REFERENCE_OR_HOLD'
    if cur['route']=='fixed_shell':return 'ENRICH_WHOLE_SHELL' if len(history)==1 else 'TRY_COUNTED_BLOCK'
    if cur['route']=='single_anchor':return 'SPLIT_AND_RECENTER'
    if cur['route']=='block':
        if not cur.get('pole_safe',True):return 'REPARTITION_OR_CHANGE_SHIFT'
        if not cur.get('count',False):return 'ADD_INDEPENDENT_STARTS_OR_SLICE'
        return 'GROW_OR_REORTHOGONALIZE'
    return 'FULL_REFERENCE_OR_HOLD'
def replay():
    score=run()
    base=dict(evidence_complete=True,mechanism=True,same_problem=True)
    records=[]
    for i in [0,-1]:
        tests=[score[w]['static'][i] for w in ['0.5','1.0']]
        require(all(t['decision']=='REJECT' for t in tests),'review static results')
        records.append(dict(**base,route='fixed_shell',m=tests[0]['m'],numerics=False,
                          worst_edge_meV=max(t['maximum_edge_meV'] for t in tests),count_passes=sum(t['correct_counts'] for t in tests)))
    rows=sum([score[w]['block'] for w in ['0.5','1.0']],[])+score['challenge']
    records.append(dict(**base,route='block',numerics=all(t['action']=='NUMERIC_PASS' for t in rows),
                         cases=len(rows),total_levels=sum(t['roots'] for t in rows),transfer=False,matched_cost=False))
    for i,r in enumerate(records):
        r['action']=propose(records[:i+1],2-i)
    return {'scope':'review replay, no release authority','attempts':records,
            'open':['independent unseen systems','matched cost and peak memory','physical observables','publication review']}
if __name__=='__main__':
    try: print(json.dumps(replay(),indent=2))
    except AssertionError as ex:print('BLOCK',ex,file=sys.stderr);sys.exit(1)
    except (ValueError,KeyError,TypeError,StopIteration,OSError,IndexError,EOFError) as ex:print('UNKNOWN',ex,file=sys.stderr);sys.exit(2)
