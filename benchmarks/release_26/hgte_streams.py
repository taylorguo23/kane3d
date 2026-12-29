"""Reconstruct KPM trace-vector phase bins with explicit cuRAND state counts.

The test is empirical. It never assumes how a given CuPy version selects
the size of its native random generator. Supplied reference vectors use the
same four phases and active-orbital order on any host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hgte_kpm_replay import NATIVE_SEED, generate, assemble, fixed_vector, checksum
from kane3d.discovery.runner.portable import installed_wheel, device, sha256_file, atomic_write_json


def rng(cp,seed,count):
    if count is None:
        return cp.random.default_rng(seed)
    return cp.random.Generator(cp.random.XORWOW(seed,size=count))


def benchmark(cp):
    dev = cp.cuda.runtime.getDeviceProperties(0)
    n = 131072
    seed = int(np.random.SeedSequence(NATIVE_SEED).spawn(8)[0].generate_state(1,dtype=np.uint64)[0])
    def sample(m):
        return cp.asnumpy(rng(cp,seed,m).random(n,dtype=cp.float64))
    t = sample(None)
    trials = {}
    for m in (8192,16384,24576,32768,36864,40960,49152,61440,65536,81920,98304,131072):
        a = sample(m)
        prefix = int(np.flatnonzero(a!=t)[0]) if np.any(a!=t) else n
        trials[str(m)] = dict(equal=bool(np.array_equal(a,t)),prefix=prefix,sha256=checksum(a))
    return dict(multiprocessors=dev["multiProcessorCount"],threads_per_sm=dev["maxThreadsPerMultiProcessor"],
                samples=n,seed=seed,native_sha256=checksum(t),trials=trials)


def check(cp,ref,counts):
    r = json.loads((ref/"done.json").read_text(encoding="utf8"))
    contract = r["contract"]
    if contract["native_seed"]!=NATIVE_SEED or not r["index"]:
        raise ValueError("Unknown set of stochastic probes")
    seeds = [int(z.generate_state(1,dtype=np.uint64)[0])
        for z in np.random.SeedSequence(NATIVE_SEED).spawn(contract["probes"])]
    found = {}
    for label,v in sorted(r["index"].items()):
        row = ref/(label+".json")
        src = json.loads(row.read_text(encoding="utf8"))
        data = ref/(label+".npz")
        if (v["sha256"]!=sha256_file(row) or src["contract"]!=contract or
            src["data_sha256"]!=sha256_file(data) or not src["passed"]):
            raise ValueError("Invalid reference input")
        with np.load(data,allow_pickle=False) as z:
            bins = z["native_codes"]
        q,st = generate(label)
        model,h,geometry,stats = assemble(q,st,(0.,)*3)
        if ({k:checksum(v) for k,v in geometry.items()}!=src["geometry_digest"]
            or bins.shape!=(len(seeds),h.shape[0])):
            raise ValueError("Geometry or probe count mismatch")
        if st.dimension*16>8*1024**2:
            raise ValueError("This check is limited to vectors generated in one slab")
        # Cast the uniform variates in stencil order to the same 256 phase bins
        # after filtering the vacuum slots and mapping back to the active CSR.
        results = {}
        for count in (None,*counts):
            codes = []
            for seed in seeds:
                u = cp.asnumpy(rng(cp,seed,count).random(st.dimension,dtype=cp.float64))
                active = st.to_csr_vector(model,u.astype(complex)).ravel().real
                codes.append(np.floor(active*256).astype(np.uint8))
            trial = np.array(codes)
            results["native" if count is None else str(count)] = dict(
                checked=int(bins.size),different=int((trial!=bins).sum()),sha256=checksum(trial))
        ref_fixed = [checksum(fixed_vector(h.shape[0],contract["fixed_seed"]+i))
                     for i in range(len(seeds))]
        if ref_fixed!=src["fixed_vector_sha256"]:
            raise ValueError("Fixed stream mismatch")
        found[label] = dict(ref_sha256=sha256_file(data),active=h.shape[0],slots=st.dimension,
              ref_codes_sha256=checksum(bins),fixed_sha256=ref_fixed,comparison=results)
        print(label,h.shape[0],st.dimension,{k:j["different"] for k,j in results.items()},flush=True)
    return dict(device=contract["device"],source=sha256_file(ref/"done.json"),labels=found)


def run(wheel,digest,out,tier,refs,counts):
    info = installed_wheel(wheel,digest)
    cp,hw = device(tier)
    if cp is None:
        raise ValueError("A CuPy runtime is required")
    result = dict(wheel=info["sha256"],device=hw,probes=benchmark(cp),source=sha256_file(__file__))
    result["reference"] = [check(cp,path,counts) for path in refs]
    out.parent.mkdir(parents=True,exist_ok=True)
    atomic_write_json(out,result)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("out",type=Path)
    p.add_argument("tier")
    p.add_argument("refs",nargs="*",type=Path)
    p.add_argument("--counts",type=int,nargs="+",default=[49152,81920])
    run(**vars(p.parse_args()))
