"""Uniform energy refinement for the archived voltage-probe model transitions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from kane3d.discovery.oracle import comparator as c, voltage, voltage_spectrum as vs
from kane3d.discovery.schemas import ColumnDisorderConfig


def run(case, output, size):
    start = time.perf_counter()
    key = case["key"]
    cfg = ColumnDisorderConfig(**case["config"])
    path = output / f"{key}_{size}.json"
    files = [__file__, c.__file__, voltage.__file__, vs.__file__]
    inputs = {Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}
    if path.exists():
        d = json.loads(path.read_text(encoding="utf8"))
        if d["inputs"] != inputs or case != d["source"]:
            raise RuntimeError("Incompatible output directory")
        return d
    r = c._assemble_matched_column_realization(cfg, c.resolve_oracle_precision_policy("cpu-ci"))
    old_grid = c._build_composite_energy_grid(cfg, r)
    coarse = vs.nested_general_voltage_current(cfg, r, old_grid)[0]
    radius = abs(cfg.bias_V)/2 + 40*c.KB_EV_PER_K*cfg.temperature_K
    e = np.linspace(cfg.fermi_energy_eV-radius, cfg.fermi_energy_eV+radius, size+1)
    data = vs.nested_general_voltage_current(cfg, r, e, strides=(8,4,2,1),
                                             chunk_size=48, max_table_bytes=2**31)
    def portable(row):
        out = asdict(row)
        out["solution"]["potentials_eV"] = row.solution.potentials_eV.tolist()
        out["secant_G0"] = row.current_A / (cfg.bias_V * c.G0_CONDUCTANCE_SI)
        return out
    d = dict(inputs=inputs, source=case, uniform=[portable(x) for x in data],
             screen=portable(coarse), tails_kT=40., radius_eV=radius, seconds=time.perf_counter()-start)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False)+"\n", encoding="utf8")
    os.replace(tmp,path)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--keys", nargs="+")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = json.loads(args.cases.read_text(encoding="utf8"))
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run, case, args.out, args.size) for case in cases
                if not args.keys or case["key"] in args.keys]
        for job in as_completed(jobs):
            d = job.result()
            h = d["uniform"][-1]["secant_G0"]
            print(d["source"]["key"], all(x["solution"]["converged"] for x in d["uniform"]),
                  "%.6g %.6g %.6g %.1fs" % (h, d["screen"]["secant_G0"]/h-1,
                         d["uniform"][-2]["secant_G0"]/h-1, d["seconds"]), flush=True)


if __name__ == "__main__":
    main()
