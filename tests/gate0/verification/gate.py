"""Check the small numerical regressions. Not a release or experimental validator."""
from pathlib import Path
import sys,json,math,hashlib
def load(k):
    return json.loads(Path(k+'.json').read_text())
def need(test,msg):
    if not test: raise AssertionError(msg)
def main():
    a=load('migration')
    need(len(a)==8,'missing migrations')
    for i,v in enumerate(a):
        need(v['legacy_cylinder']['atoms']==v['archive_atoms'],'old geometry differs')
        need(v['legacy_cylinder']['ranks']==([0] if i==0 else [3] if i<4 else [2]),'reference rank')
        need(v['epitaxial_contact']['ranks']==([0,0] if i>=6 else [0]),'revisit changed defaults')
    g=load('gauge')
    need(len(g)==17,'missing gauge control')
    for row in g:
        rank=max(row['ranks'])
        for i,(raw,val) in enumerate(row['raw_vs_gauged_xyz']):
            need(math.isfinite(raw) and math.isfinite(val),'non-finite residual')
            if i>=rank:need(val<1e-11,'gauge similarity in isolated direction')
            else:need(val>1e-6,'no response in this fixed positive control')
    y=load('control/spectrum');occ=load('occupancy')
    need(len(y)==8 and len(occ)==6,'incomplete spectral evidence')
    for rec in y:
        need(rec['matvec_error']<1e-12 and rec['max_recursion_error']<1e-11,'operator mismatch')
        if 'eigenvalues_eV' in rec:
            need(rec['max_stencil_residual_eV']<1e-8,'Ritz residual')
            row=next(e for e in occ if e['key']==rec['key'] and e['k']==rec['k'])
            need(row['n_occ']==row['n_below_point1'],'fill mismatch')
            for which in ['HOMO_eV','LUMO_eV']:
                need(min(abs(e-row[which]) for e in rec['eigenvalues_eV'])<1e-8,'edge disagreement')
    r=load('reduction')
    need(len(r)==62 and len({(v['index'],v['E_eV']) for v in r})==62,'missing contact solves')
    need(sum('full_solve_relative_error' in v for v in r)==8,'missing direct solves')
    for v in r:
        need(v['N']==3940 and v['B']==720 and v['I']==3220,'changed dimensions')
        need(v['residual']<1e-10 and v.get('full_solve_relative_error',0)<1e-10,'bad Schur reconstruction')
        need(math.isfinite(v['LDOS_per_contact_orbital_eV_inv']) and v['LDOS_per_contact_orbital_eV_inv']>0,'nonpositive LDOS')
    print('PASS for the pinned numerical controls only. Historical default failures reproduced.')
if __name__=='__main__':
    try:main()
    except AssertionError as e:print('BLOCK',e);sys.exit(1)
    except (ValueError,KeyError,TypeError,StopIteration,OSError,IndexError) as e:print('UNKNOWN',e);sys.exit(2)
