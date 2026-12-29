"""Separate basis, composition-grid, solver and strain changes for the 14 nm cage."""
from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import yaml
from scipy import linalg
from threadpoolctl import threadpool_limits

from kane3d import PlaneWaveKane8, SimulationSpec, generate_composition_field, get_material_pair
from kane3d.discovery.runner.portable import installed_wheel, DeviceUsage, device, sha256_file, atomic_write_json
from kane3d.observables.optics import compute_spatial_localization, project_band_character
from kane3d.solvers.pw_solvers import solve_pw_dense_k
from kane3d.topology.invariants import compute_high_k_spurious_weight

GAMMA=(0.,0.,0.)
DEFAULT_CASES=("4,48,on","4,48,off","3,48,on","4,32,on","4,64,on","4,80,on","5,48,on")


def construct(spec,cutoff,grid,strain):
    comp=generate_composition_field(replace(spec.geometry, grid_n=grid))
    core,wall=get_material_pair(spec.material_preset)
    model=PlaneWaveKane8(comp_field=comp,core_mat=core,wall_mat=wall,M=cutoff,ordering=spec.solver.ordering,
                          include_strain=strain,strain_mode=spec.solver.strain_mode,
                          include_bia=spec.solver.include_bia)
    return model,comp


def edges(energies,sigma):
    lower=energies[energies<sigma].max()
    upper=energies[energies>=sigma].min()
    return dict(valence_eV=float(lower),conduction_eV=float(upper),gap_eV=float(upper-lower))


def characterize(model,comp,energies,states,spec):
    pos=edges(energies,spec.solver.sigma_eV)
    outer,fd=compute_high_k_spurious_weight(states,model.n_vecs,np.asarray(GAMMA),model.a_nm,
                                            layout=model.layout,fd_ref_N=8)
    wave={}
    character=project_band_character(states,model.n_pw,layout=model.layout)
    for side in ("valence","conduction"):
        indices=np.flatnonzero(abs(energies-pos[side+"_eV"])<=1.e-7)
        loc=compute_spatial_localization(states[:,indices],model.n_vecs,comp.field_x,
                                         layout=model.layout,return_density=True)
        # Average a whole degenerate level to avoid an arbitrary eigenvector gauge.
        density=loc.pop("density").mean(axis=0)
        np.testing.assert_allclose(density.sum(),1.,atol=5.e-13,rtol=0.)
        wave[side+"_density"]=density
        pos[side]=dict(indices=indices.tolist(),multiplicity=len(indices),
                  character={k:float(np.mean(v[indices])) for k,v in character.items()},
                  localization={k:float(np.mean(v)) for k,v in loc.items()},
                  high_k_outer=float(np.mean(outer[indices])),high_k_fd8=float(np.mean(fd[indices])))
    return pos,wave,outer,fd


def case(spec,cutoff,grid,strain,out,contract,cp):
    name=f"M{cutoff}_N{grid}"+("_strain" if strain else "_free")
    raw=out/(name+".npz")
    meta=out/(name+".json")
    if meta.exists():
        row=json.loads(meta.read_text(encoding="utf8"))
        if row["contract"]!=contract or row["archive_sha256"]!=sha256_file(raw):
            raise ValueError("Incompatible cage output")
        return row
    t0=time.perf_counter()
    model,comp=construct(spec,cutoff,grid,strain)
    sigma=spec.solver.sigma_eV
    nb=spec.solver.num_bands
    low,high=spec.solver.e_window_eV
    h=model.build_matrix(GAMMA)
    tbuild=time.perf_counter()-t0
    dim=h.shape[0]
    herm=max(float(np.max(abs(h[i:i+64]-h[:,i:i+64].T.conj()))) for i in range(0,dim,64))
    # The reference diagonalization is independent of the mixed-precision
    # evr eigenspace. Verify returned eigenvectors against a second H action.
    with DeviceUsage(cp) as timer:
        if cp is None:
            w,v=linalg.eigh(h,driver="evx",subset_by_value=(low,high),check_finite=False)
            algorithm="scipy-lapack-zheevx"
        else:
            gpu_h=cp.asarray(h)
            with __import__("cupyx").errstate(linalg="raise"):
                val,vec=cp.linalg.eigh(gpu_h)
            w=cp.asnumpy(val)
            take=(w>low)&(w<=high)
            v=cp.asnumpy(vec[:,cp.asarray(take)])
            w=w[take]
            del val,vec,gpu_h
            algorithm="cupy-cusolver-eigh"
    if len(w)<nb or len(w)%2:
        raise ArithmeticError("Reference energy window incomplete")
    select=np.sort(np.argsort(abs(w-sigma))[:nb])
    e=w[select]
    psi=np.ascontiguousarray(v[:,select])
    if (select[-1]+1<len(w) and abs(w[select[-1]+1]-e[-1])<1.e-8 or
            select[0]>0 and abs(e[0]-w[select[0]-1])<1.e-8):
        split_boundary=True
    else:
        split_boundary=False
    res_h=h@psi
    del h
    hpsi=np.column_stack([model.matvec_mffft(GAMMA,psi[:,i]) for i in range(nb)])
    check=float(np.max(np.linalg.norm(res_h-hpsi,axis=0)))
    residual=float(np.max(np.linalg.norm(hpsi-e*psi,axis=0)))
    kramers=float(np.max(abs(w[1::2]-w[::2])))
    orth=float(np.linalg.norm(psi.T.conj()@psi-np.eye(nb),ord=np.inf))
    pos,wave,outer,fd=characterize(model,comp,e,psi,spec)
    high_k=max(float(outer.max()),float(fd.max()))
    mixed=None
    if cp is None and cutoff<=5:
        result=solve_pw_dense_k(model,GAMMA,num_bands=nb,sigma=sigma,e_window=(low,high),precision="c64_ritz128")
        mixed=dict(algorithm="scipy-lapack-cheevr-ritz128",seconds=result.timing_s,
                   max_energy_error_eV=float(np.max(abs(result.energies-e))),
                   residual_eV=float(np.max(result.residuals)),
                   **edges(result.energies,sigma))
    trace=model.strain_field.trace if strain else np.zeros_like(comp.field_x)
    sz=comp.field_x.shape
    save=dict(energies_eV=e,window_eV=w,kramers_error_eV=abs(w[1::2]-w[::2]),
              composition=comp.field_x,strain_trace=trace,miller=model.n_vecs,
              outer_weight=outer,fd_weight=fd,eigenvectors=psi,**wave)
    np.savez_compressed(raw,**save)
    checks=dict(hermiticity=herm<1.e-10,reference=residual<1.e-9,orthogonality=orth<1.e-10,
                fft_agreement=check<1.e-10,kramers=kramers<1.e-9,
                high_k=high_k<spec.solver.max_spurious_weight_gate)
    row=dict(contract=contract,cutoff=cutoff,grid=grid,strain=bool(strain),box_nm=float(model.a_nm),
             n_pw=model.n_pw,dimension=model.dim,calculation=algorithm,comparison=mixed,
             n_window=len(w),state_count=nb,selected_boundary_degenerate=bool(split_boundary),
             composition_mean=float(np.mean(comp.field_x)),max_hermiticity_eV=herm,
             trace_range=[float(trace.min()),float(trace.max())],trace_mean=float(trace.mean()),
             max_kramers_eV=kramers,fft_minus_dense_eV=check,orthogonality=orth,
             max_residual_eV=residual,outer_max=float(outer.max()),fd8_max=float(fd.max()),
             high_k_weight=high_k,checks=checks,energies_eV=e.tolist(),**pos,
             build_s=tbuild,reference_timing=timer.summary(),total_s=time.perf_counter()-t0,
             archive=raw.name,archive_sha256=sha256_file(raw))
    row=json.loads(json.dumps(row,allow_nan=False,default=lambda x:x.tolist()))
    atomic_write_json(meta,row)
    if not all(v for k,v in checks.items() if k!="high_k"):
        raise ArithmeticError("Cage eigensystem verification failed")
    print(name,dim,pos["gap_eV"],residual,high_k,checks["high_k"],round(row["total_s"],2),flush=True)
    return row


def run(wheel,digest,spec_file,out,tier="cpu-ci",cases=DEFAULT_CASES):
    info=installed_wheel(wheel,digest)
    info.pop("package_path")
    cp,hw=device(tier)
    contract=dict(wheel=info,source_sha256=sha256_file(Path(__file__)),spec_sha256=sha256_file(spec_file),
                  device=hw,tier=tier,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
    out.mkdir(exist_ok=True,parents=True)
    spec=SimulationSpec.from_dict(yaml.safe_load(spec_file.read_text(encoding="utf8")))
    index=[]
    for key in cases:
        cutoff,grid,flag=key.split(",")
        if flag not in ("on","off"):
            raise ValueError("Expected strain on/off")
        row=case(spec,int(cutoff),int(grid),flag=="on",out,contract,cp)
        path=out/Path(row["archive"]).with_suffix(".json")
        index.append(dict(file=path.name,sha256=sha256_file(path)))
        gc.collect()
        if cp is not None:
            cp.get_default_memory_pool().free_all_blocks()
    atomic_write_json(out/"done.json",dict(contract=contract,index=index))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("spec_file",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--tier",default="cpu-ci")
    p.add_argument("--cases",nargs="+",default=DEFAULT_CASES)
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
