"""Compare one fresh process with repeated unchanged 4,096-seed screen calls.

Use the same experiment cache directory in two new processes. A fresh
local cache here does not imply a cold OS, hardware or system driver.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def run(wheel,digest,cache,out):
    start=perf_counter()
    if out.exists():
        raise FileExistsError(out)
    cache.mkdir(parents=True,exist_ok=True)
    def snapshot():
        files=[p for p in cache.rglob("*") if p.is_file()]
        return dict(files=len(files),bytes=sum(p.stat().st_size for p in files))
    before=snapshot()
    for key,sub in (("CUPY_CACHE_DIR","cupy"),("CUDA_CACHE_PATH","cuda")):
        p=cache/sub
        p.mkdir(exist_ok=True)
        os.environ[key]=str(p.resolve())
    os.environ["CUPY_ACCELERATORS"]="cub"
    from kane3d.discovery.runner.portable import installed_wheel,sha256_file
    from kane3d.discovery.oracle import batched_column_tail_screen
    from kane3d.discovery.schemas import ColumnDisorderConfig
    meta=installed_wheel(wheel,digest)
    meta.pop("package_path")
    cfg=ColumnDisorderConfig(material="HgTe",nx=1,ny=1,lz=16,dot_diameter_nm=6.4,
        neck_ratio=.46,sigma_e_eV=.025,p_intact=.98,throat_trap_fraction=.22,
        throat_trap_energy_eV=0.,temperature_K=300.,fermi_energy_eV=0.,bias_V=.04,seed=101)
    report=dict(wheel=meta,script=sha256_file(__file__),prior=before,
                import_and_check=perf_counter()-start,rows=[])
    for repeat in range(3):
        t0=perf_counter()
        r=batched_column_tail_screen(cfg,n_seeds=4096,tier="local-rtx4060-smoke")
        import cupy as cp
        cp.cuda.get_current_stream().synchronize()
        wall=perf_counter()-t0
        if not (r["backend"].startswith("cupy") and r["max_conservation_residual"]<1.e-10
            and 0.2<=r["median_gq_over_gc"]<=2.5 and r["p_tail_gt_10x"]==0.):
            raise ArithmeticError("Backend or numerical contract changed")
        row=dict(repeat=repeat,cache=snapshot(),including_certificate=wall,
                 original_timing_gate=bool(r["elapsed_seconds"]<2.))
        row.update({k:r[k] for k in ("backend","grid_storage_dtype","elapsed_seconds",
            "median_gq_over_gc","p_tail_gt_10x","max_conservation_residual","top_seed_index")})
        report["rows"].append(row)
        print(repeat,row["elapsed_seconds"],wall,row["cache"],row["original_timing_gate"],flush=True)
    with out.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(sha256_file(out))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("wheel","digest","cache","out"):
        parser.add_argument(key,type=str if key=="digest" else Path)
    run(**vars(parser.parse_args()))
