"""Periodic winding tests for the nearest-neighbor cards used here, kane3d 2.2.1."""
import numpy as np
import json, hashlib
from pathlib import Path
from scipy.spatial import cKDTree
from kane3d.gpu_tb.qd_geometries import atom_positions_A,build_2d_qdsl_mask,build_qdsl_mask
from kane3d.gpu_tb.stencil_cuda import unpack_2bit
from kane3d.hamiltonians.materials_library import get_material_card

def mask(key):
    if key.startswith('Hg'):
        n,w=key[2:].split('_')
        return build_qdsl_mask(geometry='sc_necked',n=int(n),core_diameter_nm=5.4,neck_diameter_nm=float(w),
            vacuum_pores=True,a_ref_A=get_material_card('HgTe').a0_A['Hg'],lattice='zincblende')
    if key.startswith('sq'):
        nx,D,w=key[2:].split('_'); n=(int(nx),)*3
        g='square_2d';xy=(1,1)
    else:
        n,xy={'legacy':((12,12,6),(1,1)),'compact':((6,12,6),(1,1)),
              'tiled':((24,42,6),(3,3)),'loose':((18,30,6),(2,2))}[key]
        D,w=2.8,1.2;g='honeycomb_2d'
    return build_2d_qdsl_mask(geometry=g,n=n,n_dots_xy=xy,core_diameter_nm=float(D),neck_diameter_nm=float(w),
        dot_shape='truncated_cube',vacuum_z_nm=.8,vacuum_pores=True,a_ref_A=get_material_card('PbSe').a0_A,lattice='rocksalt')

def net(m):
    active=np.stack([unpack_2bit(x,m.n_prim) for x in [m.anion_codes,m.cation_codes]],axis=-1).flatten()
    box=np.asarray(m.repeat)*m.a_ref_A
    xyz=atom_positions_A(m.repeat,m.a_ref_A,m.lattice).reshape(-1,3)[active>0]%box
    xyz[np.isclose(xyz,box,atol=1e-9,rtol=0)]=0.
    spacing=m.a_ref_A*(.5 if m.lattice=='rocksalt' else np.sqrt(3)/4)
    pairs=cKDTree(xyz,boxsize=box).query_pairs(spacing*1.000001,output_type='ndarray')
    u,v=pairs.T
    shifts=-np.rint((xyz[v]-xyz[u])/box).astype(int)
    if not np.allclose(np.linalg.norm(xyz[v]-xyz[u]+shifts*box,axis=1),spacing):raise ValueError('off lattice')
    graph=[[] for _ in xyz]
    for (i,j),s in zip(pairs,shifts):
        graph[i].append((j,s));graph[j].append((i,-s))
    p=np.zeros((len(xyz),3),int);seen=set();comps=[]
    for r in range(len(xyz)):
        if r in seen:continue
        seen.add(r);todo=[r];cycles=set();size=0
        while todo:
            i=todo.pop();size+=1
            for j,s in graph[i]:
                if j not in seen:
                    p[j]=p[i]+s;seen.add(j);todo.append(j)
                else:cycles.add(tuple(map(int,p[i]+s-p[j])))
        rank=int(np.linalg.matrix_rank(np.array(list(cycles)))) if cycles else 0
        comps.append((size,rank,sorted(cycles)))
    return active,box,xyz,pairs,shifts,p,comps

def check(key):
    m=mask(key);active,box,xyz,pairs,shifts,p,comps=net(m)
    s=m.metadata.get('bridged_neck_segments_A')
    return dict(id=key,repeat=m.repeat,shape=m.metadata.get('dot_shape'),active=len(xyz),
       edges=len(pairs),components=len(comps),ranks=[c[1] for c in comps],
       largest_component=max(comps),mask_sha=hashlib.sha256(m.anion_codes.tobytes()+m.cation_codes.tobytes()).hexdigest(),
       segments=None if s is None else len(s),bridge=m.metadata.get('neck_bridged'))
if __name__=='__main__':
    out=[]
    for key in ['legacy','compact','tiled','loose','sq7_3.1_1.4','sq8_3.6_1.6','sq7_4.27_1.4','sq8_4.88_1.6']+['Hg%d_%s'%(n,w) for n in (12,9,8) for w in (0,1.5,2.5,3.5)]:
        try:
            d=check(key);out.append(d)
            print(key,d['active'],d['segments'],d['edges'],d['mask_sha'][:8],d['components'],d['ranks'][:4],flush=True)
        except Exception as e: print(key,e,flush=True);out.append(dict(id=key,error=str(e)))
    Path('network.json').write_text(json.dumps(out,indent=2,default=str))
