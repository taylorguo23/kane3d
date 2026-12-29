"""Compare complete reduced-screen batches using exactly the same input bytes.

The compact stream file carries all normal values beyond 3.64 standard
deviations and digests for the full arrays. This stores platform-dependent
last-bit variations in normal tails. Regenerate the other values, then
require the complete SHA-256 before using the data. Never accept a rounded
checksum. The script can also select fixed quantiles for a full-model audit.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from kane3d.discovery.runner import portable as p
from kane3d.discovery.runner.checkpoint import canonical_json_sha256, sha256_file, atomic_write_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def frozen_vectors(ref, cfg, key, n):
    z = p.b._deterministic_seed_batch_z(cfg,n)
    k = ("A2_odd" if key=="A2_even" else key)+"_"+str(cfg.lz)
    indices = ref[k+"_indices"]
    tail = ref[k+"_tail"]
    required = ref[k+"_hashes"][0].decode()
    if not np.array_equal(np.flatnonzero(abs(z.ravel())>3.64),indices):
        raise ValueError("Normal-tail positions differ")
    old = z.ravel()[indices].copy()
    z.ravel()[indices] = tail
    if p.array_digest(z) != required:
        raise ValueError("Full binary disorder-vector digest differs")
    info = dict(sha256=required,draws=z.size,tail_positions=len(indices),changed=int((old!=tail).sum()),
                max_abs_delta=float(np.max(abs(old-tail),initial=0.)),
                max_delta_spacing=float(np.max(abs((old-tail)/np.spacing(tail)),initial=0.)))
    return z,info


def rel(x,y):
    x, y = np.asarray(x), np.asarray(y)
    scale = np.maximum(abs(x),abs(y))
    return np.divide(abs(x-y),scale,out=np.zeros_like(scale),where=scale>0)


def load_raw(folder, ref, key, cfg):
    contract = read(folder/"contract.json")
    complete = read(folder/"complete.json")
    assert complete["complete"] and complete["contract_sha256"]==canonical_json_sha256(contract)
    assert contract["cases"][key]==cfg.to_dict()
    chunks = [v for v in complete["batches"] if v["case"]==key]
    z, info = frozen_vectors(ref,cfg,key,contract["n"])
    rows = []
    start = 0
    for meta in sorted(chunks,key=lambda x:x["start"]):
        f=folder/meta["name"]
        doc=read(f)
        data=doc["result"]
        assert meta["sha256"]==sha256_file(f)
        assert doc["result_sha256"]==canonical_json_sha256(data)
        assert doc["id"]["contract_sha256"]==complete["contract_sha256"]
        assert start==meta["start"] and meta["count"]==len(data["G_Q_G0"])==len(data["G_C_G0"])
        sub=z[start:start+meta["count"]]
        assert data["disorder_sha256"]==p.array_digest(sub)
        start+=len(sub)
        rows.append((meta,sub,data))
    assert start==contract["n"]
    return z, info, rows, contract


def compare(opts):
    cp,gpu = p.device(opts.tier)
    out=opts.out
    out.mkdir(parents=True,exist_ok=True)
    wheel = p.installed_wheel(opts.wheel,opts.digest)
    report = dict(wheel=wheel,platform=gpu,scope="binary_replay",streams=sha256_file(opts.streams),
                  source=sha256_file(__file__),groups=[])
    with np.load(opts.streams) as ref, threadpool_limits(limits=1):
        for lz,subdir in ((10,"screen4096"),(20,"screen20")):
            for key,cfg in p.screen_cases(lz).items():
                z, info, rows, contract = load_raw(opts.directory/subdir,ref,key,cfg)
                if contract["wheel_sha256"]!=opts.digest:
                    raise ValueError("Only replay the original wheel")
                reference, replay, metrics=[],[],[]
                for meta,sub,data in rows:
                    other = p.screen_batch(cfg,sub,opts.tier,cp)
                    assert other["disorder_sha256"]==data["disorder_sha256"]
                    keys = ["G_Q_G0","G_C_G0"]
                    reference.append([data[n] for n in keys])
                    replay.append([other[n] for n in keys])
                    metrics.append({k:other[k] for k in [
                        "backend","grid_storage_dtype","flux_error","hermiticity","performance"]})
                x,y=[np.concatenate([np.array(t) for t in a],axis=1) for a in (reference,replay)]
                error=rel(x,y)
                dest=out/f"{key}_{lz}.npz"
                np.savez_compressed(dest,source_q=x[0],source_c=x[1],local_q=y[0],local_c=y[1])
                row = dict(case=key,lz=lz,n=x.shape[1],stream=info,file=dest.name,sha256=sha256_file(dest),
                        source_hardware=contract["hardware"],backend=metrics[0]["backend"],metrics=metrics,
                        absolute_max=np.max(abs(x-y),axis=1).tolist(),
                        relative_max=error.max(axis=1).tolist(),
                        maximum_incident_flux_error=max(max(a["flux_error"] for a in metrics),
                                                        max(t[2]["flux_error"] for t in rows)))
                row["passed"]=bool(np.isfinite(error).all() and error.max() < 1.e-9
                                   and row["maximum_incident_flux_error"] < 1.e-10)
                report["groups"].append(row)
                print(key,lz,info["changed"],row["relative_max"],row["passed"],flush=True)
    report["passed"]=bool(len(report["groups"])==8 and all(v["passed"] for v in report["groups"]))
    atomic_write_json(out/"replay.json",report)
    if not report["passed"]:
        raise RuntimeError("Inspect the recorded differences")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("directory",type=Path)
    ap.add_argument("streams",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("wheel",type=Path)
    ap.add_argument("digest")
    ap.add_argument("tier")
    compare(ap.parse_args())
