"""One manifest, explicit disorder, and atomic results for independent columns."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict,replace
import json
import os
import platform
import re
from pathlib import Path
import time
import traceback
import uuid

import numpy as np
import scipy
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from kane3d.discovery import paired as a
from kane3d.discovery.oracle import comparator as c
from kane3d.discovery.oracle.valleys import ValleyControls
from kane3d.discovery.oracle.thermal import ThermalSettings
from kane3d.discovery.schemas import ColumnDisorderConfig
from kane3d.discovery.runner.checkpoint import atomic_write_json,sha256_file,canonical_json_sha256
from kane3d.discovery.runner.portable import installed_wheel


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def archive_z(cfg):
    """Reproduce the legacy interleaved uniforms and Gaussian draws.

    The inverse CDF is applied only to Bernoulli uniforms. Verify all
    realized physical matrices against the original generation route.
    """
    rng=c.deterministic_realization_rng(cfg)
    n=cfg.nx*cfg.ny*cfg.lz
    v=cfg.nx*cfg.ny*max(cfg.lz-1,1)
    z=np.concatenate([rng.standard_normal(8*n),ndtri(rng.random(4*n)),rng.standard_normal(2*n),
                      ndtri(rng.random(v)),rng.standard_normal(v)])
    policy=c.resolve_oracle_precision_policy("cpu-ci")
    old=c._assemble_matched_column_realization(cfg,policy)
    new=c._assemble_matched_column_realization(cfg,policy,z_disorder_vector=z)
    for k in ("h_slices","v_forward","v_backward","phi_dots_hamiltonian_V","trap_active_mask","surf_active_mask"):
        np.testing.assert_array_equal(np.asarray(old[k]),np.asarray(new[k]))
    return z


def write_panel(folder, *, purpose, wheel, rows, vectors, context=None):
    """Write a new immutable input set including explicit binary normal vectors."""
    keys=[x["id"] for x in rows]
    if len(keys)!=len(set(keys)) or not all(re.fullmatch("[A-Za-z0-9_.-]+",k) for k in keys):
        raise ValueError("Require unique portable case IDs")
    if set(vectors)!={x["vector"] for x in rows}:
        raise ValueError("Missing or unused disorder vector")
    for row in rows:
        z=vectors[row["vector"]]
        cfg=ColumnDisorderConfig(**row["config"])
        if (z.shape!=(c.disorder_vector_dimension(cfg.nx,cfg.ny,cfg.lz),)
                or z.dtype!=np.float64 or not np.isfinite(z).all()):
            raise ValueError("Incorrect disorder vector")
        row.update(disorder_sha256=a.array_digest(z),controls=asdict(ValleyControls(**row.get("controls",{}))))
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/"normals.npz",**vectors)
    manifest=dict(schema="kane3d.column-panel.v1",purpose=purpose,code=sha256_file(__file__),
                  wheel_sha256=sha256_file(wheel),wheel_name=wheel.name,
                  disorder_archive_sha256=sha256_file(folder/"normals.npz"),context=context,
                  settings=[asdict(v) for v in a.PANEL_RULES],grid_rtol=a.GRID_RTOL,grid_atol_G0=a.GRID_ATOL_G0,
                  floor_G0=a.G_FLOOR,cases=rows)
    atomic_write_json(folder/"manifest.json",manifest)
    return sha256_file(folder/"manifest.json")


def pilot(src,folder,wheel):
    historical=read(src)
    vectors,rows={},[]
    for group in historical["groups"]:
        for case in group["rows"]:
            seed=case["seed"]
            cfg=a.get_canonical_discovery_configs(lz=group["lz"],seed=seed)["A2"]
            key=f"arch_L{cfg.lz:02d}_{seed:02d}"
            vectors[key]=archive_z(cfg)
            for parity,label in enumerate(["even","odd"]):
                card=replace(cfg,biplane_step_parity=parity)
                rows.append(dict(id=key+"_"+label,vector=key,config=card.to_dict(),pair=key,
                                 original_screen=case[label],partition="exploratory"))
    print(write_panel(folder,purpose="pilot_replay",wheel=wheel,rows=rows,vectors=vectors,
                      context=dict(original_sha256=sha256_file(src),generator="historical_interleaved_pcg64")))


def solve(job, manifest, z, directory, digest, expected):
    name=job["id"]
    file=directory/(name+".json")
    raw=directory/(name+".npz")
    if file.exists():
        previous=read(file)
        if (previous["manifest_sha256"]!=digest or previous["id"]!=name or
                previous["status"]!="error" and previous["spectrum_sha256"]!=sha256_file(raw)):
            raise ValueError(f"Inconsistent checkpoint {name}")
        return dict(name=name,state=previous["status"],reused=True)
    start=time.perf_counter()
    info=dict(id=name,manifest_sha256=digest,host=expected)
    try:
        if job["disorder_sha256"]!=a.array_digest(z):
            raise ValueError("Vector checksum mismatch")
        cfg=ColumnDisorderConfig(**job["config"])
        with threadpool_limits(limits=1):
            record=a.audit_column(cfg,disorder=z,controls=ValleyControls(**job["controls"]),
                                  rules=[ThermalSettings(**x) for x in manifest["settings"]])
        val=record.summary
        ok=val["accepted"]
        if "original_screen" in job:
            old=job["original_screen"]
            replay={k:abs(val[f]/old[k]-1.) for k,f in [("q","screen_G_Q_G0"),("c","G_C_G0")]}
            info["replay_relative_drift"]=replay
            ok=ok and max(replay.values())<1.e-8
        tmp=directory/(name+"."+uuid.uuid4().hex+".tmp")
        checksum=record.save_spectrum(tmp)
        os.replace(tmp,raw)
        info.update(row=val,spectrum_sha256=checksum,status="passed" if ok else "failed")
        json.dumps(info,allow_nan=False)
    except Exception as e:
        info=dict(id=name,manifest_sha256=digest,host=expected,status="error",
                  reason=type(e).__name__,message=str(e),source=traceback.format_exc().splitlines()[-4:])
    info["elapsed_seconds"]=time.perf_counter()-start
    atomic_write_json(file,info)
    return dict(name=name,state=info["status"],seconds=round(info["elapsed_seconds"],1),
                drift=info.get("row",{}).get("max_final_relative_grid_drift"),
                replay=info.get("replay_relative_drift"),reason=info.get("message"))


def run(folder,out,wheel,workers=1,shard=0,shards=1,subsets=(),max_cases=None):
    src=folder/"manifest.json"
    digest=sha256_file(src)
    manifest=read(src)
    if (manifest["code"]!=sha256_file(__file__) or manifest["disorder_archive_sha256"]!=sha256_file(folder/"normals.npz")
            or manifest["schema"]!="kane3d.column-panel.v1"):
        raise ValueError("Input contract mismatch")
    if not (0<=shard<shards and workers>0):
        raise ValueError("Invalid shard or worker count")
    install=installed_wheel(wheel,manifest["wheel_sha256"])
    out.mkdir(parents=True,exist_ok=True)
    host=dict(os=platform.system(),machine=platform.machine(),python=platform.python_version(),
              numpy=np.__version__,scipy=scipy.__version__,wheel_sha256=install["sha256"],
              package_files_checked=install["verified_files"])
    meta=out/f"host_{shard}_of_{shards}.json"
    marker=dict(manifest_sha256=digest,host=host)
    if meta.exists() and read(meta)!=marker:
        raise ValueError("Run folder contains a different input set or host")
    atomic_write_json(meta,marker)
    jobs=[row for row in manifest["cases"] if not subsets or row["partition"] in subsets]
    jobs=jobs[shard::shards][:max_cases]
    if not jobs:
        raise ValueError("No matching cases")
    print("jobs",len(jobs),"shard",shard,shards,"inputs",digest,host,flush=True)
    with np.load(folder/"normals.npz") as z, ProcessPoolExecutor(max_workers=workers) as pool:
        # Avoid sending the complete panel over the process boundary per solve.
        contract={"settings":manifest["settings"]}
        futures=[pool.submit(solve,row,contract,z[row["vector"]],out,digest,host) for row in jobs]
        summary=[]
        for f in as_completed(futures):
            summary.append(f.result())
            print(summary[-1],flush=True)
    if any(row["state"]!="passed" for row in summary):
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="op",required=True)
    pp=sub.add_parser("pilot")
    pp.add_argument("src",type=Path)
    pr=sub.add_parser("run")
    pr.add_argument("out",type=Path)
    pr.add_argument("--workers",type=int,default=1)
    pr.add_argument("--shard",type=int,default=0)
    pr.add_argument("--shards",type=int,default=1)
    pr.add_argument("--subsets",nargs="+")
    pr.add_argument("--max-cases",type=int)
    for opt in (pp,pr):
        opt.add_argument("folder",type=Path)
        opt.add_argument("wheel",type=Path)
    opts=vars(p.parse_args())
    globals()[opts.pop("op")](**opts)
