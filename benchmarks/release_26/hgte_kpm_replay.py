"""Separate stochastic-probe differences from GPU recurrence error.

Part I fingerprints the native GPU generator in active CSR order and
checks a prefix of its moments against an explicit matrix. Part II keeps
the same complex four-phase trace vectors across devices. Their source is
the top two bits of PCG64 raw uint64, with one draw per active orbital.
The fused two-vector recurrence is independent of a conventional three-
vector full-matrix reference that does one matrix multiply per order.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from hgte_reference import generate, assemble
from kane3d.discovery.runner.portable import installed_wheel, sha256_file, device, atomic_write_json
from kane3d.gpu_tb import kpm_and_chefsi as kc

BOUNDS=(-27.,24.)
NATIVE_SEED=2673100
FIXED_SEED=2639100000


def checksum(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def fixed_vector(n, seed):
    # One canonical ordering, no device-specific thread geometry.
    codes=np.random.PCG64(seed).random_raw(n)>>np.uint64(62)
    return np.array([1.,1j,-1.,-1j],dtype=np.complex128)[codes]/math.sqrt(n)


def trace_csr(h,v,a,b,moments):
    out=np.empty(moments)
    w0,w1=v,(h@v-b*v)/a
    out[:2]=np.vdot(v,w0).real,np.vdot(v,w1).real
    for j in range(2,moments):
        w0,w1=w1,(2./a)*(h@w1-b*w1)-w0
        out[j]=np.vdot(v,w1).real
    return out


def native_vector(cp, st, model, sample_seed):
    mask=kc._get_stencil_active_atom_mask(st)
    info=kc._combine_site_and_active_mask(None,mask,st.n_atoms,st.local_dim,st.dimension,st.grid_shape)
    x=cp.empty(st.dimension,dtype=cp.complex128)
    kc._gpu_fill_random_phase(cp,x,sample_seed,mask_info=info,local_dim=st.local_dim)
    kc._zero_vacuum_vector_inplace(st,x,is_gpu=True,cp=cp,active_mask=mask)
    actual=st.to_csr_vector(model,cp.asnumpy(x)).ravel()
    np.testing.assert_allclose(np.vdot(actual,actual),1.,atol=2.e-12,rtol=0.)
    return actual


def trace_fused(cp, st, source, a,b, moments):
    """Production fused step with a fixed input, no stochastic initialization."""
    old=cp.asarray(source,dtype=cp.complex128).ravel().copy()
    cur=cp.empty_like(old)
    result=st.matvec_gpu(old,cur)
    if result is not None:
        cur=result.ravel()
    kc._gpu_scale_shift_inplace(cp,cur,old,a,b)
    mask=kc._get_stencil_active_atom_mask(st)
    kc._zero_vacuum_vector_inplace(st,cur,is_gpu=True,cp=cp,active_mask=mask)
    mu=np.empty(moments)
    mu[0]=kc._gpu_norm2_f64(cp,old)
    mu[1]=kc._gpu_vdot_c128(cp,cur,old).real
    norm=cp.empty(1,dtype=cp.float64)
    dot=cp.empty_like(norm)
    for m in range(1,moments//2):
        old,cur,norm2,inner=kc._call_chebyshev_step_fused_gpu(
            st.chebyshev_step_fused_gpu,cur,old,a,b,norm2_dev=norm,dot_dev=dot)
        kc._zero_vacuum_vector_inplace(st,cur,is_gpu=True,cp=cp,active_mask=mask)
        mu[2*m]=2*norm2-mu[0]
        mu[2*m+1]=2*inner-mu[1]
    return mu


def calculate(cp,label,moments,probes,prefix,full_refs):
    q,st=generate(label)
    model,h,geometry,stats=assemble(q,st,(0.,)*3)
    n=h.shape[0]
    # Reproduce the entire first native batch for comparison with hgte_dos.py.
    native=kc.compute_kpm_dos(st,n_moments=moments,n_random=probes,seed=NATIVE_SEED,
            bounds=BOUNDS,backend="gpu",dtype="c128",e_grid=np.linspace(*BOUNDS,257))
    if native.backend!="gpu":
        raise RuntimeError("GPU calculation required")
    a,b=native.a_scale,native.b_shift
    children=np.random.SeedSequence(NATIVE_SEED).spawn(probes)
    natives=[int(z.generate_state(1,dtype=np.uint64)[0]) for z in children]
    ndigest=[]
    nphases=[]
    nref=[]
    for seed in natives:
        v=native_vector(cp,st,model,seed)
        ndigest.append(checksum(v))
        # Coarse phase codes show qualitatively different streams even
        # when hashes also respond to last-bit trigonometric differences.
        codes=np.floor((np.angle(v)%(2*np.pi))*(256/(2*np.pi))).astype(np.uint8)
        nphases.append(codes)
        nref.append(trace_csr(h,v,a,b,prefix))
    nref=np.array(nref)
    native_error=float(np.max(abs(native.moments[:prefix]-nref.mean(axis=0))))
    fixed=[]
    fdigest=[]
    exact=[]
    for j in range(probes):
        v=fixed_vector(n,FIXED_SEED+j)
        fdigest.append(checksum(v))
        w=st.from_csr_vector(model,v)
        np.testing.assert_array_equal(st.to_csr_vector(model,w),v)
        mu=trace_fused(cp,st,w,a,b,moments)
        fixed.append(mu)
        if j<full_refs:
            exact.append(trace_csr(h,v,a,b,moments))
    fixed=np.asarray(fixed)
    exact=np.asarray(exact)
    fixed_error=float(np.max(abs(exact-fixed[:full_refs])))
    checks=dict(native=native_error<1.e-10,controlled=fixed_error<2.e-10,
                bounded=bool(np.max(abs(fixed))<=1.+1.e-10),
                norm=bool(np.max(abs(fixed[:,0]-1.))<1.e-12))
    summary=dict(geometry=stats,scale=a,shift=b, native_vector_sha256=ndigest,
                 fixed_vector_sha256=fdigest, geometry_digest={k:checksum(v) for k,v in geometry.items()},
                 native_prefix_max_error=native_error,fixed_full_max_error=fixed_error,
                 passed=all(checks.values()),checks=checks)
    arrays=dict(native=native.moments,native_codes=np.array(nphases),native_reference=nref,
                fixed=fixed,reference=exact)
    return summary,arrays


def run(wheel,digest,out,tier,labels,*,moments=4096,probes=8,prefix=48,full_refs=1):
    if (not 1<=full_refs<=probes or not 4<=prefix<=moments or moments%2):
        raise ValueError("Invalid moment range or reference sampling")
    info=installed_wheel(wheel,digest)
    info.pop("package_path")
    cp,hw=device(tier)
    if cp is None:
        raise ValueError("Choose a GPU tier")
    out.mkdir(exist_ok=True,parents=True)
    code={key:sha256_file(Path(__file__).with_name(key)) for key in
          ("hgte_kpm_replay.py","hgte_reference.py","hgte_edges.py")}
    contract=dict(wheel=info,device=hw,tier=tier,source=code,numpy=np.__version__,
                  scipy=scipy.__version__,python=platform.python_version(),
                  fixed_seed=FIXED_SEED,native_seed=NATIVE_SEED,moments=moments,
                  probes=probes,prefix=prefix,full_refs=full_refs)
    index={}
    for label in labels:
        mark=out/(label+".json")
        target=out/(label+".npz")
        if mark.exists():
            row=json.loads(mark.read_text(encoding="utf8"))
            if row["contract"]!=contract or row["data_sha256"]!=sha256_file(target):
                raise ValueError("Incompatible replay evidence")
        else:
            r,arrays=calculate(cp,label,moments,probes,prefix,full_refs)
            np.savez_compressed(target,**arrays)
            row=dict(contract=contract,label=label,data_sha256=sha256_file(target),**r)
            row=json.loads(json.dumps(row,allow_nan=False,default=lambda o:o.tolist()))
            atomic_write_json(mark,row)
        index[label]=dict(sha256=sha256_file(mark),passed=row["passed"])
        print(label,row["native_prefix_max_error"],row["fixed_full_max_error"],row["checks"],flush=True)
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    atomic_write_json(out/"done.json",dict(contract=contract,index=index))
    if not all(j["passed"] for j in index.values()):
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("out",type=Path)
    p.add_argument("tier")
    p.add_argument("labels",nargs="+")
    p.add_argument("--moments",type=int,default=4096)
    p.add_argument("--probes",type=int,default=8)
    p.add_argument("--prefix",type=int,default=48)
    p.add_argument("--full-refs",type=int,default=1)
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
