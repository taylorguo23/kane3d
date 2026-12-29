"""Repeat archival configurations with two explicit orbital-phase conventions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from threadpoolctl import threadpool_limits
from kane3d.discovery.runner.portable import atomic_write_json, sha256_file, installed_wheel
from kane3d.discovery.oracle.comparator import compare_quantum_classical
from kane3d.discovery.schemas import ColumnDisorderConfig


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def check(p, dest, contract):
    q = dest/p.name
    old = read(p)
    if old["checks"]["orbital_field"] != "axial_z" or not old["checks"]["passed"]:
        raise ValueError("Require certified axial comparison")
    spec = old["source"]
    cfg = ColumnDisorderConfig(**spec["config"])
    inputs = dict(contract=contract, axial_sha256=sha256_file(p))
    if q.exists():
        row = read(q)
        if row["inputs"] != inputs:
            raise ValueError("Incompatible gauge check")
        return row
    with threadpool_limits(limits=1):
        rows = {"axial_z": old["c128"]}
        for mode in ("symmetric_z", "legacy_v24"):
            rows[mode] = compare_quantum_classical(
                cfg, tier="cpu-ci", force_full_grid_c128=True, orbital_field=mode).to_dict()
    metrics = ("quantum_conductance_G0", "quantum_j_dark_A_cm2", "quantum_fano_factor",
               "classical_conductance_G0", "classical_j_dark_A_cm2", "j_anomaly_score")
    values = {k: {field: v[field] for field in metrics} for k, v in rows.items()}
    a, s, h = (values[k] for k in rows)
    error = {k: abs(s[k]-a[k]) for k in a}
    # Gauge invariance in double precision. Absolute tests accommodate vanishing
    # observables. The current threshold carries units of ampere per cm^2.
    atol = {k: 1.e-10 if k.endswith("_cm2") else 1.e-12 for k in a}
    consistent = all(error[k] <= atol[k]+1.e-7*abs(a[k]) for k in a)
    if cfg.magnetic_field_T == 0.:
        consistent = consistent and all(h[k] == a[k] for k in a)
    drift = {k: abs(h[k]-a[k])/max(1.e-30, abs(h[k])) for k in a}
    row = dict(id=spec["key"], inputs=inputs, field_T=cfg.magnetic_field_T, material=cfg.material,
               values=values, absolute_gauge_difference=error, legacy_relative_difference=drift,
               passed=bool(consistent))
    atomic_write_json(q, row)
    return row


def run(wheel, digest, anchors, out, workers):
    info = installed_wheel(wheel, digest)
    info.pop("package_path")
    out.mkdir(parents=True, exist_ok=True)
    contract = dict(wheel=info, source_sha256=sha256_file(__file__),
                    anchors_sha256=sha256_file(anchors/"overview.json"))
    paths = sorted(anchors.glob("r*_k*.json"))
    if len(paths) != read(anchors/"overview.json")["accepted"]:
        raise ValueError("Number of anchors changed")
    index = {}
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(check, p, out, contract): p.name for p in paths}
        for job in as_completed(futures):
            name = futures[job]
            row = job.result()
            index[name] = dict(sha256=sha256_file(out/name), passed=row["passed"])
            print(name, row["passed"], row["absolute_gauge_difference"]["quantum_conductance_G0"],
                  row["legacy_relative_difference"]["quantum_conductance_G0"], flush=True)
    failures = sorted(k for k in index if not index[k]["passed"])
    atomic_write_json(out/"done.json", dict(index=dict(sorted(index.items())), failures=failures, contract=contract))
    print(len(index), failures)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel", type=Path)
    p.add_argument("digest")
    p.add_argument("anchors", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
