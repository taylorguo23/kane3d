"""Replay the clean PbS I–V controls using archived seeds and the five original biases."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import kane3d
from kane3d.discovery.oracle import evaluate_zone_a0_bulk_pbs_control, batched_tail, comparator, voltage
from kane3d.discovery.runner.checkpoint import canonical_json_sha256


def single(spec, output, inputs):
    rid, cfg = spec["round"], spec["config"]
    if canonical_json_sha256(cfg) != spec["campaign_spec_sha256"]:
        raise ValueError("Historical campaign specification does not match its manifest")
    path = output / f"r{rid:02d}.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf8"))
        if old["source"] != spec or old["inputs"] != inputs:
            raise ValueError("Incompatible previous control")
        return old
    then = time.perf_counter()
    # CPU in every case. Use the same storage policy as the archived control.
    result = evaluate_zone_a0_bulk_pbs_control(tier=cfg["tier"], seed=cfg["master_seed"])
    for key in ("result_150K", "result_300K"):
        result[key] = result[key].to_dict()
    result["control_pass"] = (
        result["ohmic_r2"] >= .9995 and result["j_anomaly_300K"] < 4
        and .7 <= result["conductance_ratio_300K"] <= 1.4
    )
    result["solver_converged"] = all(row["voltage_probe_fallback"] is None for row in result["bias_checks"])
    result.update(source=spec, inputs=inputs, seconds=time.perf_counter()-then)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    os.replace(tmp, path)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = json.loads(args.seeds.read_text(encoding="utf8"))
    inputs = {"version": kane3d.__version__, "hashes": {
        Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in (__file__, args.seeds, batched_tail.__file__, comparator.__file__, voltage.__file__)}}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(single, spec, args.out, inputs) for spec in seeds]
        for future in as_completed(jobs):
            row = future.result()
            print(row["source"]["round"], row["control_pass"], row["solver_converged"],
                  "%.9f %.5f %.5f %.1fs" % (row["ohmic_r2"],row["j_anomaly_300K"],
                        row["conductance_ratio_300K"],row["seconds"]), flush=True)


if __name__ == "__main__":
    main()
