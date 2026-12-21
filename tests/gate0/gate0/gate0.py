"""Independent replay of the evidence in this folder. Numerical controls only."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
a,s,b=-.60,.16,.92
mesh=[[0.,0.,0.],[.5,0.,0.],[.5,.5,0.],[.173,.293,0.]]
def read(f):return json.loads(Path(f+'.json').read_text())
def require(x,why):
    if not x:raise AssertionError(why)
def win(e,low=a,high=b):
    e=np.asarray(e);return e[(e>low)&(e<high)]
def err(x,y):
    x,y=map(np.asarray,(x,y))
    require(x.shape==y.shape,'multiplicity or shape mismatch')
    return float(np.max(np.abs(x-y),initial=0))
def verdict(counts_match,energy,residual,orth):
    if not all(np.isfinite([energy,residual,orth])) or min(energy,residual,orth)<0:raise ValueError('bad metric')
    if not counts_match:return 'RECOUNT_OR_RESEED'
    if residual>=1e-8 or orth>=1e-8:return 'GROW_OR_REORTHOGONALIZE'
    if energy>=1e-3:return 'REVISE_OR_FULL'
    return 'NUMERIC_PASS'
def check(w,challenge=False):
    prefix='challenge/' if challenge else ''
    cases=[[.223,.109,0.]] if challenge else mesh
    dim,occ=(3620,914) if w==.5 else (3940,994)
    suff=str(w)
    counts=read(prefix+'counts'+suff);adaptive=read(prefix+'adaptive'+suff)
    require(len(adaptive)==len(cases) and len(counts)==2*len(cases),'incomplete cases')
    out=[]
    for i,k in enumerate(cases):
        e=np.load(prefix+'ref'+suff+'_'+str(i+1)+'.npy',allow_pickle=False)
        require(e.shape==(dim,) and np.isfinite(e).all() and np.all(np.diff(e)>=-1e-10),'bad reference')
        r=adaptive[i];L=counts[i];U=counts[i+len(cases)]
        require(k==r['k']==L['k']==U['k'] and (a,b)==(L['E'],U['E']) and r['w']==w,'case binding')
        for z in (L,U,r):
            require(z['inner_rcond']>1e-12 and z['schur_rcond']>1e-12,'pole or bad condition')
        require(r['solve_defect']<1e-9,'unreliable shifted solve')
        left,mid,right=[int((e<t).sum()) for t in (a,s,b)]
        margin=min(float(min(abs(e-t))) for t in (a,s,b))
        require(margin>1e-7,'endpoint too close to spectrum')
        require(L['inner']+L['boundary']==L['below']==left and U['inner']+U['boundary']==U['below']==right,'inertia mismatch')
        require(mid==r['contact']+r['inner']==r['n_occ']==occ,'occupancy mismatch')
        t=r['history'][-1]
        pair=[mid-left,right-mid]
        v=win(e);z=np.array(r['window'])
        same=(t['counts']==r['expected']==pair and len(v)==len(z) and np.all(np.diff(z)>=0) and int(sum(z<s))==pair[0])
        require(same,'missing, unsorted or excess roots')
        mismatch=max(err(v,z),err(r['edges'],e[occ-1:occ+1]))
        action=verdict(same,mismatch,t['residual'],t['gram'])
        require(t['passed'] and action=='NUMERIC_PASS','failed '+action)
        out.append(dict(w=w,k=k,expected=pair,m=t['m'],roots=len(v),max_error=mismatch,residual=t['residual'],
                        gram=t['gram'],edge_margin=margin,edges=e[occ-1:occ+1].tolist(),action=action))
    return out
def naive(w,cases):
    P=read('projection'+str(w));out=[]
    require(len(P)==24,'bad trial set')
    for m in [16,32,64,128,192,240]:
        rows=[r for r in P if r['m']==m]
        require([r['k'] for r in rows]==mesh,'projection mesh')
        diffs=[err(r['edges'],c['edges']) for r,c in zip(rows,cases)]
        ok=[len(r['window'])==c['roots'] for r,c in zip(rows,cases)]
        res=max(max(r['residual']) for r in rows)
        require(np.isfinite(diffs).all() and np.isfinite(res),'nonfinite projection')
        out.append(dict(m=m,maximum_edge_meV=max(diffs)*1000,correct_counts=sum(ok),max_edge_residual=res,
                        decision='REJECT' if max(diffs)>=.001 or not all(ok) or res>=1e-8 else 'NEEDS_WINDOW_CHECKS'))
    return out
def archived():
    require(hashlib.sha256(Path('prior.json').read_bytes()).hexdigest()=='3d6a4633b6cb8ecc43d58c2e9c5b2b9d8cf206fab6c19de031af13feb89002e9','unrecognized archive')
    old=read('prior');out=[]
    for key,k,ref,l,h,n in [('sq4_1.9_0',mesh[0],'isolated.npy',a,b,910),('sq4_1.9_1',mesh[2],'ref1.0_3.npy',-.7,.95,994)]:
        e=np.load(ref);r=next(t for t in old if t['key']==key and t['k']==k)
        ev=np.array(r['eigenvalues_eV'])
        require(max(min(abs(ev-u)) for u in e[n-1:n+1])<1e-8,'archived edge drift')
        dense=len(win(e,l,h));found=len(win(ev,l,h))
        require(dense==10 and found<dense,'historical negative control changed')
        out.append(dict(key=key,k=k,interval=[l,h],dense=dense,archived=found,old_residual=r['max_stencil_residual_eV']))
    return out
def run():
    evidence={'negative_controls':archived()}
    for w in [.5,1.]:
        cases=check(w)
        evidence[str(w)]={'static':naive(w,cases),'block':cases}
    test=check(1.,True);evidence['challenge']=test
    Y=read('coupling')
    require([t['lam'] for t in Y]==[.1,.5,1.],'coupling grid')
    for t in Y:
        require(t['residual']<1e-8 and len(t['levels'])==20,'coupling solve')
        require(err(t['edges'],t['levels'][9:11])<1e-8,'coupling edges')
        require([u['m'] for u in t['trial']]==[16,64,128,240],'coupling bases')
    require(err(Y[-1]['edges'],evidence['1.0']['block'][0]['edges'])<1e-8,'independent endpoint')
    cells=read('cells')
    for name,natom,nbond,nend in [('0.5',181,2,4),('1.0',197,18,36)]:
        cell=cells[name]
        require([cell['active'],cell['crossing_bonds'],cell['endpoints']]==[natom,nbond,nend],'wrong contact')
        require(cell['ranks']==[2] and [x['k'] for x in cell['parity']]==mesh,'connectivity or missing mesh')
        require(all(x['matvec_error']<1e-12 and x['max_recursion_error']<1e-10 for x in cell['parity']),'stencil drift')
    S=read('schur_trial');truth=evidence['1.0']['block'][0]['edges']
    require(S['center']['production']['status']=='returned','center call failed')
    require(S['center']['anchor']==s and S['center']['window_count']==12,'changed expansion')
    require(S['v'][0]['window_count']==14 and abs(S['v'][0]['edges'][1]-truth[1])>.14,'lost opposite-edge control')
    rejected=[]
    for i,k in enumerate(['v','c']):
        prev=S['center']
        for j,r in enumerate(S[k]):
            require(abs(prev['edges'][i]-r['anchor'])<1e-10,'wrong recentering')
            require(0<=r['raw_trs']<1e-12,'bordered raw symmetry')
            test=r['production']
            if test['status']=='rejected':
                require('raw TRS error' in test['reason'],'unexpected rejection')
                rejected.append([k,j+1,test['reason']])
            else:require(test['status']=='returned' and err(test['levels'],r['levels'])<1e-8,'production drift')
            prev=r
        require(abs(prev['edges'][i]-truth[i])<1e-8 and prev['edge_residual'][i]<1e-8,'edge recovery')
    evidence['production_symmetry_rejections']=rejected
    evidence['status']='SMALL_NUMERICAL_CONTROLS_ONLY'
    evidence['speed']='UNKNOWN';evidence['transfer']='UNKNOWN';evidence['experiment']='UNKNOWN'
    return evidence
if __name__=='__main__':
    try:
        results=run()
        print(json.dumps(results,indent=2,allow_nan=False))
    except AssertionError as ex:print('BLOCK',ex,file=sys.stderr);sys.exit(1)
    except (ValueError,KeyError,TypeError,StopIteration,OSError,IndexError,EOFError) as ex:print('UNKNOWN',ex,file=sys.stderr);sys.exit(2)
