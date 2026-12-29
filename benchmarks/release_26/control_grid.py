"""Diagnose clean PbS control bias dependence with nested uniform meshes."""
from dataclasses import asdict, replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
import hashlib
import os
import time
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from kane3d.discovery.schemas import ColumnDisorderConfig
from kane3d.discovery.oracle import comparator as c, voltage, reciprocal, voltage_spectrum as vs


def point(src, v, destination, size):
    started = time.perf_counter()
    d = json.loads(src.read_text(encoding="utf8"))
    cfg = replace(ColumnDisorderConfig(**d["config_300K"]), bias_V=v)
    key = f"{src.stem}_v{v:+.4f}_n{size}"
    path = destination/(key+".json")
    hashes = {Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest()
              for p in [src, __file__, c.__file__, vs.__file__, voltage.__file__, reciprocal.__file__]}
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf8"))
        if old["hashes"] != hashes or old["config"] != cfg.to_dict():
            raise RuntimeError("Cannot mix results across versions")
        return old
    policy = c.resolve_oracle_precision_policy("cpu-ci")
    r = c._assemble_matched_column_realization(cfg, policy)
    screen_grid = c._build_composite_energy_grid(cfg, r)
    screen = vs.nested_voltage_current(cfg, r, screen_grid)[0]
    kt = cfg.temperature_K * c.KB_EV_PER_K
    radius = 32 * kt + .5 * abs(v)
    e = cfg.fermi_energy_eV + np.linspace(-radius, radius, size+1)
    result = vs.nested_voltage_current(cfg, r, e, strides=(8,4,2,1), max_table_bytes=2**31)
    def compact(row):
        x = asdict(row)
        x["solution"]["potentials_eV"] = row.solution.potentials_eV.tolist()
        x["mesa_A"] = float(d["mesa_area_um2"] * 1.e-8 * row.current_density_A_cm2)
        return x
    data = dict(key=key, config=cfg.to_dict(), hashes=hashes, tier=policy.tier,
                backend="numpy-scipy-cpu", precision=policy.precision_policy,
                radius_eV=radius, tails_kT=32., screen=compact(screen),
                uniform=[compact(row) for row in result],
                seconds=time.perf_counter()-started)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    os.replace(tmp,path)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("controls", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--rounds", type=int, nargs="+", default=list(range(1,20)))
    ap.add_argument("--bias", type=float, nargs="+", default=[.01,.05,.10,.15,.20])
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(point, args.controls/f"r{rid:02d}.json", v, args.destination, args.size)
                for rid in args.rounds for v in args.bias]
        for fut in as_completed(jobs):
            row = fut.result()
            high = row["uniform"][-1]["mesa_A"]
            print(row["key"], all(q["solution"]["converged"] for q in row["uniform"]),
                  "%.7g %.3g %.3g %.1fs" % (high, row["screen"]["mesa_A"]/high-1,
                       row["uniform"][-2]["mesa_A"]/high-1,row["seconds"]),flush=True)


if __name__ == "__main__":
    main()
