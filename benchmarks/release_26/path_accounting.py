"""Classify transmitted weights on a previously locked energy grid."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import numpy as np
import scipy
from threadpoolctl import threadpool_limits
from column_panel import (a, c, read, ColumnDisorderConfig, ValleyControls, canonical_json_sha256,
                          sha256_file, installed_wheel, atomic_write_json)
from kane3d.discovery.oracle import ReciprocalColumn, column_probe_paths
from kane3d.discovery.oracle.probe_paths import FAMILIES, PATH_CLASSES
import inspect


def measure(real, cfg, e, w, t, d):
    col = ReciprocalColumn(cfg, real)
    result = column_probe_paths(col, e)
    if not (np.allclose(t, result.transmission, atol=1.e-20, rtol=1.e-8)
            and np.allclose(d, result.weights[:, 0], atol=1.e-24, rtol=1.e-10)):
        err = np.abs(t-result.transmission)
        raise ArithmeticError(f"Saved spectrum mismatch, max {err.max()}")
    kt = c.KB_EV_PER_K * cfg.temperature_K
    bias = cfg.bias_V
    b = .5*bias/kt
    u = np.cosh((e-cfg.fermi_energy_eV)/kt)
    der = w/(2*kt*(1.+u))
    sec = (w*np.sinh(b)/bias/(u+np.cosh(b))) if bias else der
    def totals(weight):
        terms = weight @ result.weights
        visits = weight @ result.visits
        total = float(terms.sum())
        if not np.isfinite([total, *visits, *terms]).all() or total <= 0.:
            raise ArithmeticError("Conditional fractions require positive transmission")
        if np.any(visits+1.e-12*total < terms[1:3]+terms[3]):
            raise ArithmeticError("Fewer mean visits than first arrivals")
        return dict(total=total, parts=terms.tolist(), fractions=(terms/total).tolist(),
                    any_shared=float((terms[2]+terms[3])/total),
                    any_symmetric=float((terms[1]+terms[3])/total),
                    mean_visits=(visits/total).tolist())
    return result, dict(linear=totals(der), secant=totals(sec),
                        max_delta=float(np.max(abs(t-result.transmission))),
                        nodes=len(e), reversal=result.reversal, sum_rule=result.sum_rule,
                        balance=result.balance, reciprocity=result.reciprocity,
                        positive_solves=result.positive_solves, islands=result.excluded_islands)


def one(row, z, data, out, contract, record_hash):
    start = time.perf_counter()
    key = row["id"]
    target = out/(key+".json")
    spec = out/(key+".npz")
    src = data/(key+".json")
    entry = read(src)
    raw = entry["row"]
    spectrum = data/(key+".npz")
    if not (entry["id"] == key and entry["status"] == "passed" and raw["accepted"]
            and sha256_file(src) == record_hash and sha256_file(spectrum) == entry["spectrum_sha256"]
            and entry["manifest_sha256"] == contract["manifest"]
            and raw["config"] == row["config"] and raw["controls"] == row["controls"]
            and raw["disorder_vector_sha256"] == a.array_digest(z) == row["disorder_sha256"]):
        raise ValueError("Unmatched column "+key)
    if target.exists():
        rec = read(target)
        if (rec["contract"] != contract or rec["original"] != record_hash or
                rec["id"] != key or sha256_file(spec) != rec["sha256"]):
            raise ValueError("Cannot resume "+key)
    else:
        cfg = ColumnDisorderConfig(**row["config"])
        with threadpool_limits(limits=1):
            real = c._assemble_matched_column_realization(
                cfg, c.resolve_oracle_precision_policy("cpu-ci"),
                valley_controls=ValleyControls(**row["controls"]), z_disorder_vector=z)
            if a.array_digest(real["h_slices"], real["v_forward"]) != raw["hamiltonian_sha256"]:
                raise ArithmeticError("Hamiltonian changed")
            with np.load(spectrum, allow_pickle=False) as arc:
                if not np.array_equal(z, arc["disorder"]):
                    raise ValueError("Wrong disorder")
                r, m = measure(real, cfg, *(arc[name] for name in
                                            ("energy_eV", "weights_eV", "transmission", "direct")))
        for a0, a1 in [("linear", "G_Q_G0"), ("secant", "secant_G0")]:
            if abs(m[a0]["total"]-raw[a1]) > 1.e-22+1.e-9*raw[a1]:
                raise ArithmeticError("Integrated weights changed")
        np.savez_compressed(spec, weights=r.weights, visits=r.visits)
        rec = dict(id=key, contract=contract, original=record_hash, sha256=sha256_file(spec),
                   parity=cfg.biplane_step_parity, partition=row["partition"],
                   intervalley_fraction=raw["intervalley_fraction"],
                   hamiltonian=raw["hamiltonian_sha256"], seconds=time.perf_counter()-start, **m)
        atomic_write_json(target, rec)
    return dict(id=key, sha256=sha256_file(target), seconds=round(rec["seconds"], 3),
                shared=rec["linear"]["any_shared"], closure=rec["sum_rule"])


def run(inputs, data, report, out, analysis, workers=1, ids=None, wheel=None, digest=None):
    verified = installed_wheel(wheel, digest) if wheel else None
    if verified:
        verified.pop("package_path")
    if sha256_file(report/"analysis.json") != analysis:
        raise ValueError("Unexpected report")
    original = read(report/"analysis.json")
    if (not original["complete"] or sha256_file(report/"ledger.json") != original["ledger_sha256"]
            or sha256_file(inputs/"manifest.json") != original["manifest_sha256"]):
        raise ValueError("Need a verified report")
    m = read(inputs/"manifest.json")
    ledger = read(report/"ledger.json")
    if sha256_file(inputs/"normals.npz") != m["disorder_archive_sha256"]:
        raise ValueError("Disorder changed")
    contract = dict(wheel=verified, analysis=analysis, manifest=original["manifest_sha256"],
                    source=sha256_file(__file__), module=sha256_file(inspect.getfile(column_probe_paths)),
                    classes=list(PATH_CLASSES), families=list(FAMILIES),
                    numpy=np.__version__, scipy=scipy.__version__)
    jobs = [r for r in m["cases"] if not ids or r["id"] in ids]
    if not jobs or (ids and set(ids) != {j["id"] for j in jobs}):
        raise ValueError("Unknown case")
    out.mkdir(exist_ok=True, parents=True)
    if (out/"contract.json").exists() and read(out/"contract.json") != contract:
        raise ValueError("Wrong replay contract")
    atomic_write_json(out/"contract.json", contract)
    rows = []
    with np.load(inputs/"normals.npz", allow_pickle=False) as ar, ProcessPoolExecutor(workers) as pool:
        fs = [pool.submit(one, r, ar[r["vector"]], data, out, contract,
                          ledger["cases"][r["id"]]["record_sha256"]) for r in jobs]
        for f in as_completed(fs):
            rows.append(f.result())
            print(rows[-1], flush=True)
    name = "subset_"+canonical_json_sha256(sorted(ids))[:12] if ids else "done"
    atomic_write_json(out/(name+".json"), dict(contract=contract, rows=sorted(rows, key=lambda r:r["id"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("inputs", "data", "report", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("analysis")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--ids", nargs="+")
    p.add_argument("--wheel", type=Path)
    p.add_argument("--digest")
    run(**vars(p.parse_args()))
