"""Fixed-work scaling for spinful HgTe spheres with an exact local trace test.

This is weak scaling in the sense of fixed work per active orbital on one
device. The radius changes with box size. Wall time includes stochastic
initialization, recurrence, transfers and spectral reconstruction but
excludes geometry construction, compilation warmup and the trace check.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from kane3d.discovery.runner.portable import (
    DeviceUsage, device, sha256_file, installed_wheel, atomic_write_json,
)
from kane3d.gpu_tb.block_sparse_stencil import BlockSparseZincblendeStencil
from kane3d.gpu_tb.kpm_and_chefsi import compute_kpm_dos, reconstruct_kpm_dos
from kane3d.gpu_tb.qd_geometries import build_single_qd_mask
from kane3d.gpu_tb.stencil_cuda import PRIMITIVE_BOND_OFFSETS
from kane3d.hamiltonians.atomistic_sk import AtomisticSKModel, build_zincblende_supercell
from kane3d.hamiltonians.materials_library import get_material_card

BOUNDS = (-27.,24.)


def build(n):
    card = get_material_card("HgTe")
    a = float(card.a0_A[card.cations[0]])
    diameter = .8*n*a/10.
    mask = build_single_qd_mask(shape="sphere", core_diameter_nm=diameter,
                                n=n, a_ref_A=a, lattice="zincblende")
    st = BlockSparseZincblendeStencil.from_qd_mask(mask, params=card, k_frac=(0.,)*3,
                passivation_anion_shift_eV=-15., passivation_cation_shift_eV=15.)
    return mask, st, diameter


def bulk_blocks(q, p):
    """Use one conventional 2^3 bulk cell to obtain local SK invariants."""
    cell = build_zincblende_supercell("bulk", n=2, a_ref_A=q.a_ref_A, anion="Te",
                                      core_cation="Hg", barrier_cation=p.cations[-1],
                                      bulk_cation="Hg")
    model = AtomisticSKModel(cell, p, spin=True, atomic_soc=True,
                             periodic=(True,)*3, passivation=None)
    h = model.hamiltonian((0.,)*3, sparse=True).toarray()
    h = h.reshape(-1,10,model.n_atoms,10).transpose(0,2,1,3)
    an, cat = (np.flatnonzero(np.asarray(cell.basis_index)//4 == k) for k in range(2))
    bonds = np.linalg.norm(h[an[0],cat], axis=(1,2))**2
    select = bonds[bonds>1.e-20]
    if len(select)!=4 or np.ptp(select)>1.e-10:
        raise ValueError("Expected four symmetry-equivalent bulk bonds")
    return h[an[0],an[0]], h[cat[0],cat[0]], float(select.mean())


def local_trace(q, st):
    """Exact Tr(H) and Tr(H^2), independent of stochastic propagation.

    Each missing neighbour contributes a spin-degenerate projector on
    one of four orthonormal sp3 hybrids. The on-site expectation of the
    hybrid is independent of its tetrahedral orientation after spin trace.
    Each retained bond contributes twice the squared Frobenius norm.
    """
    if q.has_shell or st.local_dim!=10 or st.has_strain:
        raise ValueError("Trace formula here requires pure, unstrained HgTe")
    active = q.region_mask("active")
    an, cat = active[...,0], active[...,1]
    count = [int(an.sum()), int(cat.sum())]
    bonds = sum(int((an & np.roll(cat, tuple(-int(x) for x in r),
                                   axis=(0,1,2))).sum()) for r in PRIMITIVE_BOND_OFFSETS)
    if sum(count)!=st.n_active_atoms or min(count)*4<bonds:
        raise ValueError("Bad neighbour counts")
    a, c, bond2 = bulk_blocks(q, st.params)
    tr, tr2 = 0., 2*bonds*bond2
    orbitals = [st.params.orbitals.index(k) for k in ("s","px","py","pz")]
    v = np.zeros(5)
    v[orbitals] = .5
    projector = np.kron(np.outer(v,v), np.eye(2))
    for n, block, shift in zip(count, (a,c), (-15.,15.)):
        missing = 4*n-bonds
        tr += n*np.trace(block).real + 2*shift*missing
        tr2 += n*np.sum(abs(block)**2)
        tr2 += missing*(2*shift*np.trace(block@projector).real + 2*shift**2)
    dim = st.n_active_dofs
    return dict(anion=count[0], cation=count[1], bonds=bonds,
                missing=4*sum(count)-2*bonds, tr_H_per_state_eV=float(tr/dim),
                tr_H2_per_state_eV2=float(tr2/dim),
                mask_sha256=hashlib.sha256(np.packbits(active)).hexdigest())


def reference_moments(local, a, b):
    h = local["tr_H_per_state_eV"]
    h2 = local["tr_H2_per_state_eV2"]
    return np.array([1., (h-b)/a, 2*(h2-2*b*h+b*b)/a**2-1.])


def solve(st, local, cp, dtype, moments, probes, repeats, first_seed):
    backend = "gpu" if cp else "cpu"
    grid = np.linspace(*BOUNDS, 1201)
    options = dict(e_grid=grid, backend=backend, dtype=dtype, bounds=BOUNDS)
    compute_kpm_dos(st, seed=7794, n_moments=32, n_random=1, **options)
    runs, values = [], []
    for rep in range(repeats):
        seed = first_seed+rep
        with DeviceUsage(cp) as timer:
            r = compute_kpm_dos(st, seed=seed, n_moments=moments, n_random=probes, **options)
        if r.backend!=backend or r.matvec_count!=moments//2*probes:
            raise RuntimeError("Incorrect work count or accelerator backend")
        values.append(r.moments)
        runs.append(dict(seed=seed, matvec_count=r.matvec_count, backend=r.backend, dtype=r.dtype,
                         timing=timer.summary(), recurrence_s=r.elapsed_s,
                         active_orbital_updates_s=st.n_active_dofs*r.matvec_count/timer.elapsed))
        print(rep, dtype, r.matvec_count, round(timer.elapsed,4), r.moments[:3], flush=True)
    values = np.array(values)
    a,b = r.a_scale,r.b_shift
    target = reference_moments(local, a, b)
    avg = values.mean(axis=0)
    error = np.abs(target-avg[:3])
    rho = reconstruct_kpm_dos(avg,grid,a,b,kernel="jackson")
    theta = np.pi*(np.arange(moments+1)+.5)/(moments+1)
    quad = reconstruct_kpm_dos(avg,b+a*np.cos(theta),a,b,kernel="jackson")
    area = float(np.pi*a*np.mean(quad*np.sin(theta)))
    tol = 3.e-5 if dtype=="c64" else 1.e-10
    # Broad sanity bound on a random-phase trace. No gap estimates from this grid.
    tr_tol = max(2.e-4,6./np.sqrt(st.n_active_dofs*repeats*probes))
    checks = dict(finite=bool(np.isfinite(values).all() and np.isfinite(rho).all()),
                  normalization=abs(area-1.)<tol, spectral_bounds=bool(np.max(abs(values))<=1.+tol),
                  trace=bool(max(error[1:])<tr_tol), positivity=bool(np.min(rho)>-tol),
                  seed_norm=bool(np.max(abs(values[:,0]-1.))<tol))
    return dict(repetitions=runs, checks=checks, passed=all(checks.values()),
                mean_error=error, expected=target, trace_tol=float(tr_tol), jackson_area=area,
                scale_eV=a, offset_eV=b, observed=avg[:3], minimum=float(rho.min())), dict(
                    energy_eV=grid, density_per_state=rho, moments=values)


def run(wheel,digest,out,tier,sizes,*,dtypes=("c64","c128"),moments=512,
        probes=2,repeats=3,first_seed=2674400):
    if not sizes or min(sizes)<5 or moments%2 or moments<64 or min(probes,repeats)<1:
        raise ValueError("Expected n>=5, even moment count >=64 and positive sampling counts")
    info = installed_wheel(wheel,digest)
    info.pop("package_path")
    cp, hw = device(tier)
    contract = dict(wheel=info, source=sha256_file(Path(__file__)), tier=tier, device=hw,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                moments=moments, probes=probes, repeats=repeats, seed=first_seed,
                bounds_eV=list(BOUNDS), diameter_fraction=.8, warmup_moments=32)
    out.mkdir(parents=True,exist_ok=True)
    index = {}
    for n in sizes:
        start = time.perf_counter()
        q,st,dia = build(n)
        setup = time.perf_counter()-start
        local = local_trace(q,st)
        print("mask", n, dia, st.n_active_atoms, st.n_atoms, local["bonds"],flush=True)
        for dtype in dtypes:
            key = f"n{n}-{dtype}"
            summary, arrays = out/(key+".json"), out/(key+".npz")
            if summary.exists():
                row = json.loads(summary.read_text(encoding="utf8"))
                if (row["contract"]!=contract or row["trace"]!=local or row["n"]!=n
                    or row["dtype"]!=dtype or row["data_sha256"]!=sha256_file(arrays)):
                    raise ValueError("Incompatible scaling checkpoint")
            else:
                vector_bytes = (8 if dtype=="c64" else 16)*st.dimension
                if cp:
                    cp.get_default_memory_pool().free_all_blocks()
                    if cp.cuda.runtime.memGetInfo()[0]<6*vector_bytes+(1<<29):
                        raise MemoryError(f"Insufficient device headroom for {key}")
                result, data = solve(st,local,cp,dtype,moments,probes,repeats,first_seed)
                np.savez_compressed(arrays,**data)
                row = dict(contract=contract,n=n,diameter_nm=dia,dtype=dtype,vector_bytes=vector_bytes,
                           setup_seconds=setup,active_atoms=st.n_active_atoms,active_orbitals=st.n_active_dofs,
                           reserved_atom_slots=st.n_atoms,reserved_orbitals=st.dimension,
                           trace=local,data_sha256=sha256_file(arrays),**result)
                atomic_write_json(summary,json.loads(json.dumps(row,allow_nan=False,default=lambda x:x.tolist())))
            index[key]=dict(sha256=sha256_file(summary),passed=row["passed"])
            print(key,row["mean_error"],row["checks"],flush=True)
        del q,st
        gc.collect()
        if cp:
            cp.get_default_memory_pool().free_all_blocks()
    atomic_write_json(out/"done.json",dict(contract=contract,index=index))
    if not all(x["passed"] for x in index.values()):
        raise SystemExit(2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("wheel",type=Path)
    parser.add_argument("digest")
    parser.add_argument("out",type=Path)
    parser.add_argument("tier")
    parser.add_argument("sizes",type=int,nargs="+")
    parser.add_argument("--dtypes",nargs="+",choices=["c64","c128"],default=("c64","c128"))
    parser.add_argument("--moments",type=int,default=512)
    parser.add_argument("--probes",type=int,default=2)
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--first-seed",type=int,default=2674400)
    with threadpool_limits(limits=1):
        run(**vars(parser.parse_args()))
