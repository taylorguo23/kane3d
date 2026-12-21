"""Rank comparable, evidence-backed candidates in development. No approval authority."""
import math
def compare(runs,*,budget):
    """Return action plus component ratios for models on the same locked held-out cases.
    The caller binds these reports to raw inputs and recomputes metrics before using this function.
    No missing speed, failure or unrelated observable may be averaged into a pass.
    """
    if not runs:return {'action':'REGISTER_PROPOSAL'}
    if budget<1:raise ValueError('budget must be positive')
    def action(msg):
        return {'action':msg}
    records=[]
    for r in runs:
        for k in ('contract_sha256','evidence_sha256','mechanism','falsifier','id','cases'):
            if not r.get(k):return action('HOLD_MISSING_EVIDENCE')
        if r['contract_sha256']!=runs[0]['contract_sha256'] or set(r['cases'])!=set(runs[0]['cases']):
            return action('HOLD_CHANGED_BENCHMARK')
        margins=[];cost=[];memory=[]
        fail=None
        for name,v in r['cases'].items():
            if any(k not in v for k in ['count_match','ordered_error_eV','residual_eV','orthogonality','domain_pass','physics_pass']):
                return action('HOLD_MISSING_EVIDENCE')
            vals=[v[k] for k in ['ordered_error_eV','residual_eV','orthogonality']]
            if not all(math.isfinite(x) and x>=0 for x in vals):return action('HOLD_NONFINITE_OR_INVALID')
            margins.append(max(x/t for x,t in zip(vals,[1e-3,1e-8,1e-8])))
            if not (v['physics_pass'] is True and v['domain_pass'] is True):
                fail='REPROPOSE_PHYSICS_OR_DOMAIN'
            elif v['count_match'] is not True:fail=fail or 'RECOUNT_OR_RESEED'
            elif margins[-1]>=1:fail=fail or 'REVISE_BASIS_OR_SOLVER'
            pair=[v.get(k) for k in ['reference_s','verified_s','reference_memory','peak_memory']]
            if all(isinstance(x,(float,int)) and math.isfinite(x) and x>0 for x in pair):
                cost.append(pair[0]/pair[1]);memory.append(pair[2]/pair[3])
        rec=dict(id=r['id'],worst_error_fraction=max(margins),failure=fail)
        if len(cost)==len(r['cases']):
            rec.update(worst_speed_ratio=min(cost),worst_memory_ratio=min(memory))
        records.append(rec)
    current=records[-1]
    eligible=[x for x in records[:-1] if x['failure'] is None and 'worst_speed_ratio' in x]
    def key(x):return (x['worst_speed_ratio'],x['worst_memory_ratio'],-x['worst_error_fraction'])
    best=max(eligible,key=key) if eligible else None
    route=current['failure']
    if not route:
        if 'worst_speed_ratio' not in current:route='HOLD_COST_UNKNOWN'
        elif best and key(current)<=key(best):route='ROLL_BACK_AND_REPROPOSE'
        elif current['worst_speed_ratio']<=1:route='REPROPOSE_COST_OR_WITHDRAW_SPEED'
        else:route='INDEPENDENT_REVIEW_ONLY'
    if len(runs)>=budget and route not in ['INDEPENDENT_REVIEW_ONLY','HOLD_COST_UNKNOWN']:
        route='ROLL_BACK_OR_FULL_REFERENCE'
    return dict(action=route,incumbent=None if not best else best['id'],diagnostics=records)
