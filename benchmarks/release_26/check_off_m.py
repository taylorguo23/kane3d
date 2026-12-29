"""Check the predictions, negative controls and solver agreement from the displacement protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from kane3d.discovery.runner.portable import atomic_write_json


def require(valid, what):
    if not valid:
        raise ValueError(what)


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def design(plan, expected_hash):
    require(digest(plan) == expected_hash, "Wrong plan digest")
    m = read(plan)
    want = {(label, axis, scale) for label in ("neck25", "neck30")
            for axis in "YDITZ" for scale in ((.5, 1., 1.5) if axis in "YD" else (1.,))}
    seen = set()
    for c in m["cases"]:
        item = (c["label"], c["axis"], c["scale"])
        require(item in want and item not in seen, "Unexpected point or duplicate")
        label, axis, scale = item
        seen.add(item)
        require(c["name"] == f"{label}_{axis}_{int(10*scale):02d}", "Wrong identifier")
        require(c["primary"] == (axis in "YDI" and scale == 1), "Changed endpoint")
    require(seen == want, "Incomplete plan")
    return m


def verify_row(c, mode, j, m, expected_hash):
    info = j["contract"]
    require(info["sha256"] == expected_hash and info["method"] == mode
            and info["sources"] == m["sources"] and info["wheel"] == m["wheel"], "Different inputs")
    require(c == j["case"] and j["passed"] and j["checks"] and all(j["checks"].values()), c["name"])
    e = np.array(j["energy"], float)
    require(e.shape == (2,) and np.isfinite(e).all() and e[0] <= e[1], "Invalid pair")
    if mode == "cpu":
        n = c["expected_occupation"]
        low, high = j["lower"], j["upper"]
        require(n == j["geometry"]["occupied"] == high["occupation"]
                and low["occupation"] == n-2, "Incorrect filling")
        require(low["shift_eV"] < e[0] and e[1] < high["shift_eV"], "Outside bracket")
        h = j["history"][-1]
        require(h["eigenvalues_eV"] == e.tolist() and 0 <= h["residual_eV"] < 1.e-10, "CPU residual")
    else:
        require(mode == "gpu" and j["occupied"] == c["expected_occupation"], "GPU filling")
        pair = []
        for block in j["certificates"]:
            require(block["backend"] == "gpu" and block["window_complete"]
                    and block["window_certified"] and block["converged"], "Missing GPU window")
            for energy, err in zip(block["energies_eV"], block["cpu_residuals_eV"], strict=True):
                require(0 <= err <= 1.e-6, "GPU residual")
                if block["side"] in ("both", "valence") and energy <= j["valence"]+1.e-7:
                    pair.append(energy)
        require(sorted(pair)[-2:] == e.tolist(), "GPU energies")
    return e


def score(plan, expected_hash, cpu, gpu=None):
    m = design(plan, expected_hash)
    files = {"cpu": cpu}
    if gpu is not None:
        files["gpu"] = gpu
    wanted = {c["name"] for c in m["cases"]}
    for mode, folder in files.items():
        require({p.stem for p in folder.glob("*.json")} == wanted, f"Incomplete or mixed {mode} folder")
    summary = {}
    rows = {}
    for c in m["cases"]:
        key = c["name"]
        values, hashes = {}, {}
        for mode, folder in files.items():
            f = folder / (key + ".json")
            values[mode] = verify_row(c, mode, read(f), m, expected_hash)
            hashes[mode] = digest(f)
        e = values["cpu"]
        row = rows[key] = dict(primary=c["primary"], cpu_eV=e.tolist(), hashes=hashes,
                               rise_eV=float(e[-1]-c["origin_eV"]), splitting_eV=float(e[1]-e[0]),
                               error_eV=float(e[-1]-c["predicted_eV"][-1]))
        if "gpu" in values:
            row.update(gpu_eV=values["gpu"].tolist(),
                       device_error_eV=float(np.max(np.abs(values["gpu"]-e))))
    for label in ("neck25", "neck30"):
        subset = [v for k, v in rows.items() if k.startswith(label+"_")]
        main = [v for v in subset if v["primary"]]
        max_prediction = max(abs(v["error_eV"]) for v in main)
        y, t, z = [rows[f"{label}_{a}_10"] for a in "YTZ"]
        rev = float(np.max(abs(np.subtract(t["cpu_eV"], y["cpu_eV"]))))
        tol = m["protocol"]["control_tol_eV"]
        result = summary[label] = dict(
            max_prediction_error_eV=max_prediction, reversal_error_eV=rev, z_splitting_eV=z["splitting_eV"],
            prediction=all(r["rise_eV"] > 0 for r in main) and max_prediction <= m["protocol"]["absolute_tolerance_eV"],
            controls=rev <= tol and z["splitting_eV"] < tol,
        )
        if gpu is not None:
            result["max_device_error_eV"] = max(v["device_error_eV"] for v in subset)
            result["agreement"] = result["max_device_error_eV"] <= 1.e-6
    passed = all(j["prediction"] and j["controls"] and j.get("agreement", True) for j in summary.values())
    return dict(plan_sha256=expected_hash, compared_gpu=gpu is not None,
                passed=passed, by_geometry=summary, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("expected_hash")
    p.add_argument("cpu", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--gpu", type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    report = score(a.plan, a.expected_hash, a.cpu, a.gpu)
    atomic_write_json(a.output, report)
    print(json.dumps(report["by_geometry"], indent=2, allow_nan=False))
    raise SystemExit(0 if report["passed"] else 2)
