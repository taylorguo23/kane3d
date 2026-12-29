"""Refine A1 and A2 on an unchanged 512-row prefix of the T4 panel."""
import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from kane3d.discovery.runner.portable import (
    screen_cases, installed_wheel, device, DeviceUsage, array_digest, b, sha256_file, atomic_write_json,
)


def refine(wheel, digest, out, tier, source):
    out.mkdir(exist_ok=True,parents=True)
    info = installed_wheel(wheel,digest)
    info.pop("package_path")
    cp,gpu = device(tier)
    policy = b.resolve_oracle_precision_policy(tier,requested_grid_dtype="complex64")
    index = []
    for key,length,maximum in [("A1",10,32768), ("A1",20,16384),
                               ("A2_odd",10,8192), ("A2_odd",20,8192)]:
        cfg = screen_cases(length)[key]
        z = b._deterministic_seed_batch_z(cfg,4096)
        initial = source/f"{key}_{length}_01024.json"
        meta = json.loads(initial.read_text(encoding="utf8"))
        if meta["contract"]["normal_sha256"] != array_digest(z) or meta["contract"]["wheel_sha256"]!=digest:
            raise ValueError("Stream or wheel mismatch")
        z=z[:512].copy()
        contract = dict(wheel_sha256=digest,hardware=gpu,config=cfg.to_dict(),normal_sha256=array_digest(z),
                        previous_sha256=sha256_file(initial),source_sha256=sha256_file(Path(__file__)),tier=tier)
        for m in [2**power for power in range(11,16) if 2**power<=maximum]:
            name=f"{key}_{length}_{m:05d}"
            path=out/(name+".npz")
            rec=out/(name+".json")
            if rec.exists():
                old=json.loads(rec.read_text())
                if old["contract"]!=contract or old["sha256"]!=sha256_file(path):
                    raise ValueError("Incompatible refinement checkpoint")
            else:
                blocks=[]
                batch=max(2,131072//m)
                with DeviceUsage(cp) as timer:
                    for i in range(0,512,batch):
                        r=b._evaluate_batched_z_vectors(cfg,z[i:i+batch],policy,n_energies=m,g_floor_G0=1.e-10)
                        if r["backend"]!="cupy-nvrtc-c64-f64":
                            raise RuntimeError("Require CUDA")
                        blocks.append(r)
                q,c=[np.concatenate([r[k] for r in blocks]) for k in ("gq_G0","gc_G0")]
                defect=max(max(r["hermiticity_residual"],r["unitarity_residual"]) for r in blocks)
                if not np.isfinite([q,c]).all() or np.min([q,c])<0 or not 0<=defect<1.e-10:
                    raise ArithmeticError("Physics check")
                np.savez_compressed(path,G_Q_G0=q,G_C_G0=c)
                atomic_write_json(rec,dict(contract=contract,n_energies=r["energy_grid_points"],n=len(q),
                                  backend=r["backend"],max_defect=defect,batch=batch,
                                  storage=r["grid_storage_dtype"],performance=timer.summary(),sha256=sha256_file(path)))
                print(name,r["energy_grid_points"],round(timer.elapsed,2),float(np.median(q)),defect,flush=True)
            index.append(dict(path=rec.name,sha256=sha256_file(rec)))
    atomic_write_json(out/"done.json",dict(wheel=info,scope="reduced_screen_only",index=index))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("out",type=Path)
    p.add_argument("tier")
    p.add_argument("source",type=Path)
    with threadpool_limits(limits=1):
        refine(**vars(p.parse_args()))
