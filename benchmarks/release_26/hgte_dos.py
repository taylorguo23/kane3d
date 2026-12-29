"""Measured Jackson KPM spectra for explicit spinful HgTe geometries.

Masks, sparse low-order traces and the propagator backend are recorded.
All energies are in eV. The output density integrates to one per active
spin orbital. It is not an optical cross section and its smeared threshold
is not used to estimate the reported eigenvalue gap.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from hgte_reference import assemble, generate
from kane3d.discovery.runner.portable import (
    DeviceUsage, atomic_write_json, device, installed_wheel, sha256_file,
)
from kane3d.gpu_tb.kpm_and_chefsi import compute_kpm_dos, reconstruct_kpm_dos


def exact_trace(h, a, b):
    tr = float(h.diagonal().real.mean())
    tr2 = float(np.sum(np.abs(h.data)**2)/h.shape[0])
    return np.array([1., (tr-b)/a, 2.*(tr2-2.*b*tr+b*b)/(a*a)-1.])


def run(wheel, digest, out, tier, labels, *, moments=4096, probes=8, batches=4,
        dtype="c128", first_seed=2673100):
    if min(moments,probes,batches) < 1 or moments < 64 or batches < 2:
        raise ValueError("Use at least two independent batches and 64 moments")
    wh = installed_wheel(wheel,digest)
    wh.pop("package_path")
    cp, gpu = device(tier)
    out.mkdir(parents=True,exist_ok=True)
    backend = "gpu" if cp else "cpu"
    contract = dict(wheel=wh, source={name:sha256_file(Path(__file__).with_name(name))
        for name in ("hgte_reference.py","hgte_edges.py","hgte_dos.py")},
        hardware=gpu, tier=tier, backend=backend, dtype=dtype,
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        first_seed=first_seed, probes=probes, batches=batches, moments=moments)
    # Use the same affine mapping for all geometries. Lanczos estimates
    # need not be identical across hardware and across random seeds.
    bounds = (-27.,24.)
    grid = np.unique(np.concatenate((np.linspace(*bounds,2401),np.linspace(-1.2,1.2,2401))))
    index = {}
    for label in labels:
        mark, target = out/(label+".json"),out/(label+".npz")
        if mark.exists():
            old = json.loads(mark.read_text(encoding="utf8"))
            if old["contract"]!=contract or old["arrays_sha256"]!=sha256_file(target):
                raise ValueError("Incompatible existing result")
            index[label] = {"sha256":sha256_file(mark),"passed":old["passed"]}
            continue
        q, st = generate(label)
        _, h, arrays, stats = assemble(q, st, (0.,0.,0.))
        kwargs = dict(backend=backend, bounds=bounds, dtype=dtype, e_grid=grid)
        compute_kpm_dos(st,seed=9441,n_moments=64,n_random=1,**kwargs)
        values, densities, records = [], [], []
        for i in range(batches):
            seed = first_seed+i
            with DeviceUsage(cp) as timer:
                result = compute_kpm_dos(st, seed=seed, n_moments=moments,
                                         n_random=probes, **kwargs)
            if result.backend!=backend or result.matvec_count!=(moments//2)*probes:
                raise RuntimeError(("Unexpected backend or matvec count",result.backend,result.matvec_count))
            values.append(result.moments)
            densities.append(result.dos_normalized)
            records.append(dict(batch=i,seed=seed,performance=timer.summary(),count=result.matvec_count,
                                backend=result.backend,dtype=result.dtype))
            print(label,i,result.matvec_count,timer.elapsed,result.moments[:3],flush=True)
        values,densities = np.array(values),np.array(densities)
        a,b = result.a_scale,result.b_shift
        expected = exact_trace(h,a,b)
        avg = values.mean(axis=0)
        error = abs(avg[:3]-expected)
        sem = values[:,:3].std(axis=0, ddof=1)/np.sqrt(batches)
        rho = reconstruct_kpm_dos(avg,grid,a,b,kernel="jackson")
        np.testing.assert_allclose(rho,densities.mean(axis=0),atol=2.e-11,rtol=1.e-10)
        # A cosine quadrature integrates the Jackson-Chebyshev polynomial
        # exactly up to roundoff, without the endpoint singularity.
        angle = np.pi*(np.arange(moments+1)+.5)/(moments+1)
        quadrature = reconstruct_kpm_dos(avg,b+a*np.cos(angle),a,b,kernel="jackson")
        area = float(np.pi*a*np.mean(quadrature*np.sin(angle)))
        tol = 1.e-10 if dtype=="c128" else 2.e-5
        checked = bool(np.isfinite(values).all() and np.isfinite(densities).all()
                       and abs(area-1.)<tol and np.max(abs(values[:,0]-1.))<tol
                       and np.max(abs(values))<=1.+tol and float(rho.min())>-tol
                       and np.max(error[1:])<.005 and np.all(error[1:]<=6.*sem[1:]+.001))
        np.savez_compressed(target,energy_eV=grid,moments=values,dos_batches=densities,
                            dos_per_active_state_eV=rho,**arrays)
        report = dict(label=label, contract=contract, arrays_sha256=sha256_file(target), geometry=stats,
                      repetitions=records, effective_bounds_eV=result.spectral_bounds,
                      scale_eV=a, offset_eV=b, jackson_scale_near_center_eV=float(np.pi*a/moments),
                      reference_moments=expected, stochastic_moments=avg[:3], sem=sem,
                      error=error, area=area, min_dos=float(rho.min()), passed=checked)
        print(label,area,error,checked,flush=True)
        atomic_write_json(mark,json.loads(json.dumps(report,default=lambda x:x.tolist(),allow_nan=False)))
        index[label] = dict(sha256=sha256_file(mark),passed=checked)
        del h,q,st
        if cp:
            cp.get_default_memory_pool().free_all_blocks()
    atomic_write_json(out/"done.json",dict(contract=contract,index=index))
    if not all(x["passed"] for x in index.values()):
        raise SystemExit(2)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("out",type=Path)
    p.add_argument("tier")
    p.add_argument("labels",nargs="+")
    p.add_argument("--moments",type=int,default=4096)
    p.add_argument("--probes",type=int,default=8)
    p.add_argument("--batches",type=int,default=4)
    p.add_argument("--first-seed",type=int,default=2673100)
    p.add_argument("--dtype",choices=("c64","c128"),default="c128")
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
