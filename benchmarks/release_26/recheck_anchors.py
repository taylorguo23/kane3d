"""Re-evaluate every supplied archived configuration on a single CPU thread per worker."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time

for variable in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[variable] = "1"

import kane3d
from kane3d.discovery.oracle import certify_c64_vs_c128_anchor, comparator
from kane3d.discovery.oracle import anchors, precision_gates, valleys, voltage, probe_balance
from kane3d.discovery.runner.portable import installed_wheel
from kane3d.discovery.schemas import ColumnDisorderConfig


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signature():
    return {Path(p).name: digest(Path(p).read_bytes()) for p in
            [__file__, comparator.__file__, precision_gates.__file__, anchors.__file__, valleys.__file__,
             voltage.__file__, probe_balance.__file__]}


def evaluate(spec, inputs, dest):
    path = dest / (spec["key"] + ".json")
    if path.exists():
        prior = json.loads(path.read_text(encoding="utf8"))
        if prior["inputs"] != inputs or prior["source"] != spec:
            raise RuntimeError(f"{path} belongs to another analysis")
        return prior
    start = time.perf_counter()
    cfg = ColumnDisorderConfig(**spec["config"])
    result = certify_c64_vs_c128_anchor(cfg, tier="cpu-ci")
    out = dict(inputs=inputs, source=spec,
               c64=result.pop("c64_result").to_dict(),
               c128=result.pop("c128_result").to_dict(),
               checks=result, seconds=time.perf_counter()-start)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--wheel", type=Path)
    ap.add_argument("--digest")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = json.loads(args.cases.read_text(encoding="utf8"))
    inputs = {"version": kane3d.__version__, "hashes": signature(),
              "cases_sha256": digest(args.cases.read_bytes())}
    if args.wheel is not None or args.digest is not None:
        if not args.wheel or not args.digest:
            ap.error("Supply both wheel and digest")
        install = installed_wheel(args.wheel, args.digest)
        install.pop("package_path")
        inputs.update(wheel=install)
    accepted, failures, errors = 0, [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(evaluate, case, inputs, args.output): case for case in cases}
        for future in as_completed(futures):
            key = futures[future]["key"]
            try:
                row = future.result()
            except Exception as exc:
                errors[key] = repr(exc)
                print("error", key, repr(exc), flush=True)
                continue
            m = row["checks"]
            if m["passed"]:
                accepted += 1
            else:
                failures.append(key)
            print(key, m["passed"], "%.4g %.4g %.4g %.1fs" % (
                m["energy_drift_meV"], m["max_raw_observable_rel_drift"],
                m["rel_j_anomaly_drift"], row["seconds"]), flush=True)
    summary = dict(inputs=inputs, requested=len(cases), completed=accepted+len(failures),
                   accepted=accepted, check_failures=sorted(failures), errors=errors)
    (args.output / "overview.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print({k:v for k,v in summary.items() if k != "inputs"})
    return int(bool(errors or failures))


if __name__ == "__main__":
    raise SystemExit(main())
