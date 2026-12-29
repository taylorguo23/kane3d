"""Prepare a replay, keeping each original normal, input card, rule and seed.

A replay only tests software reproducibility. The original hypothesis test
and original analysis file are left untouched. No re-estimation takes place.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import shutil

import numpy as np

from column_panel import (read, sha256_file, canonical_json_sha256, atomic_write_json,
                          installed_wheel, a, ColumnDisorderConfig, ValleyControls)
import column_panel


def prepare(inputs, lock, wheel, digest, out):
    package = installed_wheel(wheel, digest)
    if sha256_file(inputs/"manifest.json") != lock:
        raise ValueError("Wrong source manifest")
    manifest = read(inputs/"manifest.json")
    if (manifest["schema"] != "kane3d.column-panel.v1"
            or sha256_file(inputs/"normals.npz") != manifest["disorder_archive_sha256"]
            or sha256_file(column_panel.__file__) != manifest["code"]
            or [asdict(s) for s in a.PANEL_RULES] != manifest["settings"]
            or (a.GRID_RTOL, a.GRID_ATOL_G0, a.G_FLOOR) != (
                manifest["grid_rtol"], manifest["grid_atol_G0"], manifest["floor_G0"])):
        raise ValueError("Protocol drift")
    with np.load(inputs/"normals.npz", allow_pickle=False) as ar:
        for j in manifest["cases"]:
            ColumnDisorderConfig(**j["config"])
            ValleyControls(**j["controls"])
            if (a.array_digest(ar[j["vector"]]) != j["disorder_sha256"]
                    or canonical_json_sha256(j["config"]) != j["config_sha256"]):
                raise ValueError("Corrupt case")
    provenance = dict(parent_manifest=lock, parent_wheel=manifest["wheel_sha256"],
                      parent_purpose=manifest["purpose"], code=sha256_file(__file__))
    manifest.update(purpose="software_replay", context=provenance, wheel_sha256=digest,
                    wheel_name=package["archive"])
    out.mkdir(exist_ok=False, parents=True)
    shutil.copyfile(inputs/"normals.npz", out/"normals.npz")
    if sha256_file(out/"normals.npz") != manifest["disorder_archive_sha256"]:
        raise ValueError("Disorder changed during copy")
    atomic_write_json(out/"manifest.json", manifest)
    print(len(manifest["cases"]), "replay cases", sha256_file(out/"manifest.json"), flush=True)


def check(original, source, inputs, replay, out, lock, digest):
    from panel_results import read_pairs
    old = read(original/"manifest.json")
    plan = read(inputs/"manifest.json")
    if (sha256_file(original/"manifest.json") != lock or plan["purpose"] != "software_replay"
            or plan["context"]["parent_manifest"] != lock or plan["context"]["code"] != sha256_file(__file__)
            or plan["context"]["parent_wheel"] != old["wheel_sha256"]
            or plan["context"]["parent_purpose"] != old["purpose"]
            or any(plan[k] != old[k] for k in old if k not in (
                "wheel_sha256", "wheel_name", "purpose", "context"))):
        raise ValueError("Replay inputs changed")
    _, baseline, log = read_pairs(original, source, require_wheel=old["wheel_sha256"])
    _, reproduced, new_log = read_pairs(inputs, replay, require_wheel=digest)
    if not log["complete"] or not new_log["complete"] or baseline.keys() != reproduced.keys():
        raise ArithmeticError("Missing or failed solver output")
    rows = []
    maxima = {}
    for key, left in baseline.items():
        right = reproduced[key]
        identical = (right["hamiltonian_sha256"] == left["hamiltonian_sha256"])
        fields = ("G_Q_G0", "secant_G0", "G_C_G0", "current_A", "suppression",
                  "absorption_Q", "absorption_C", "prediction_archived")
        delta = {k: float(abs(right[k]-left[k])/max(1.e-30, abs(left[k]))) for k in fields}
        maxima = {k:max(maxima.get(k, 0.), v) for k, v in delta.items()}
        ok = (max(delta.values()) <= .001 and
              all(right[k] == left[k] for k in ("disorder_vector_sha256", "config", "controls",
                  "backend", "model", "current_probe_model", "conductance_definition",
                  "reporting_floor_G0", "below_or_at_floor")))
        rows.append(dict(id=key, same_matrix=identical, relative=delta, passed=ok,
                         original=log["cases"][key]["record_sha256"],
                         replay=new_log["cases"][key]["record_sha256"]))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    passed = all(r["passed"] for r in rows)
    result = dict(original=lock, replay=sha256_file(inputs/"manifest.json"), wheel=digest,
                  source=sha256_file(__file__), rows=rows, maximum_relative=maxima, passed=passed,
                  exact_matrix_matches=sum(r["same_matrix"] for r in rows))
    atomic_write_json(out, result)
    print(sha256_file(out), len(rows), result["exact_matrix_matches"], maxima)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    op = parser.add_subparsers(required=True, dest="mode")
    for name, keys in (("prepare", "inputs lock wheel digest out"),
                       ("check", "original source inputs replay out lock digest")):
        p = op.add_parser(name)
        for k in keys.split():
            p.add_argument(k, type=str if k in ("lock", "digest") else Path)
    args = vars(parser.parse_args())
    globals()[args.pop("mode")](**args)
