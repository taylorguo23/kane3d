"""Cross-version geometry fingerprint. Count equality alone never authenticates a historic mask."""
from geometry import *
from kane3d import __file__ as pkg
base=Path(pkg).resolve().parents[2]
data=json.loads((base/'benchmarks/v2_1_outputs/track_a3_multimaterial_qd_and_chebfd.json').read_text())
out=[]
for row in [x for x in data['qdsl_minibands'] if x['material']=='HgTe']+data['qdsl_2d_minibands']:
    lat='rocksalt' if row['material']=='PbSe' else 'zincblende'
    a=6.1 if lat=='rocksalt' else 6.4615
    spec=dict(geometry=row['geometry'],n=row.get('n',row.get('n_repeat')),a_ref_A=a,lattice=lat,core_diameter_nm=row['core_diameter_nm'],neck_diameter_nm=row['neck_diameter_nm'])
    if '2d' in row['geometry']:spec['vacuum_z_nm']=.8
    rec=dict(spec=spec,archive_atoms=row['active_atoms'],archive_width_meV=row['miniband_width_e_meV'])
    for mode in ['legacy_cylinder','epitaxial_contact']:
        m=build_qdsl_mask(**spec,neck_mode=mode)
        a0,L,xyz,pairs,shifts,p,C=net(m)
        rec[mode]=dict(atoms=len(xyz),edges=len(pairs),ranks=[d[1] for d in C],hash=hashlib.sha256(m.anion_codes.tobytes()+m.cation_codes.tobytes()).hexdigest())
    out.append(rec)
    print(row['material'],row['geometry'],row['neck_diameter_nm'],row['active_atoms'],row['miniband_width_e_meV'],[(rec[mode]['atoms'],rec[mode]['ranks']) for mode in ['legacy_cylinder','epitaxial_contact']])
Path('migration.json').write_text(json.dumps(out,indent=2))
