"""Test how GPU screening ranks and estimates change with energy count."""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
from threadpoolctl import threadpool_limits
from kane3d.discovery.runner.portable import (
    screen_cases, installed_wheel, device, DeviceUsage, array_digest, b, sha256_file, atomic_write_json,
)

def compute(wheel, digest, directory, tier, *, n, counts):
    dst = Path(directory)
    dst.mkdir(exist_ok=True,parents=True)
    info = installed_wheel(wheel,digest)
    cp, gpu = device(tier)
    policy = b.resolve_oracle_precision_policy(tier,requested_grid_dtype="complex64")
    index = []
    for length in (10,20):
        for key, cfg in screen_cases(length).items():
            z = b._deterministic_seed_batch_z(cfg, n)
            for m in counts:
                base = f"{key}_{length}_{m:05d}"
                path = dst / (base+".npz")
                meta = dst / (base+".json")
                contract = dict(wheel_sha256=digest, hardware=gpu,config=cfg.to_dict(),
                                n=n,key=key,energies_requested=m,normal_sha256=array_digest(z),
                                source_sha256=sha256_file(Path(__file__)),tier=tier)
                if meta.exists():
                    old=json.loads(meta.read_text())
                    if old["contract"]!=contract or sha256_file(path)!=old["sha256"]:
                        raise ValueError("Incompatible resolution record")
                else:
                    blocks = []
                    batch = max(8,min(512,65536//m)) if cp else max(1,min(128,2048//m))
                    with DeviceUsage(cp) as timing:
                        for start in range(0,n,batch):
                            r = b._evaluate_batched_z_vectors(cfg,z[start:start+batch],policy,
                                                             n_energies=m,g_floor_G0=1.e-10)
                            if cp and r["backend"]!="cupy-nvrtc-c64-f64":
                                raise RuntimeError("Fallback")
                            blocks.append(r)
                    flux=max(x["unitarity_residual"] for x in blocks)
                    herm=max(x["hermiticity_residual"] for x in blocks)
                    if max(flux,herm) >= 1.e-10:
                        raise ArithmeticError("Flux gate")
                    q, c = [np.concatenate([x[name] for x in blocks]) for name in ("gq_G0","gc_G0")]
                    if not np.isfinite([q,c]).all() or np.min([q,c])<0:
                        raise ArithmeticError("Nonfinite or negative")
                    np.savez_compressed(path,G_Q_G0=q,G_C_G0=c)
                    atomic_write_json(meta,dict(contract=contract,n_energies=r["energy_grid_points"],
                            incident_flux_residual=flux,hermiticity=herm,backend=r["backend"],
                            storage=r["grid_storage_dtype"],batch=batch,performance=timing.summary(),
                            sha256=sha256_file(path)))
                    print(base,r["energy_grid_points"],float(np.median(q)),flux,round(timing.elapsed,2),flush=True)
                index.append(dict(path=meta.name,sha256=sha256_file(meta)))
    atomic_write_json(dst/"done.json",dict(wheel=info,scope="reduced_screen_only",index=index))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("directory",type=Path)
    p.add_argument("tier")
    p.add_argument("--n",type=int,default=4096)
    p.add_argument("--counts",type=int,nargs="+",default=[16,32,64,128,256,512,1024])
    with threadpool_limits(limits=1):
        compute(**vars(p.parse_args()))
