"""Recalculate the locked endpoints from spectra without importing Kane3D.

Pass the trusted input lock and analysis digest separately. Statistical
consistency is a different check from resolving spectral resonances.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as st

import numpy as np

G0 = 2 * 1.602176634e-19**2 / 6.62607015e-34
KB = 8.617333262145e-5
F = 1.e-10
GROUPS = ("PbSe_L20", "PbSe_L10", "PbS_L20", "PbS_L10")
SIDES = ("even", "odd")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, expected=None):
    if expected is not None and sha(path) != expected:
        raise ValueError(f"Digest changed for {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def near(a, b, q=2.e-11):
    require(math.isclose(a, b, rel_tol=q, abs_tol=2.e-30), f"{a} != {b}")


def integrate(row, path, z):
    # Each valley in this model represents a spin-degenerate channel.
    cfg = row["config"]
    kt = cfg["temperature_K"]*KB
    v = cfg["bias_V"]
    a = .5*v/kt
    with np.load(path, allow_pickle=False) as spec:
        e, w, t, d = (spec[n] for n in ("energy_eV", "weights_eV", "transmission", "direct"))
        require((np.array_equal(spec["disorder"], z) and (np.diff(e) > 0).all()
                 and min(w) > 0. and min(t) >= 0. and min(d) >= 0.
                 and np.all(d <= t + 1.e-13) and max(t) <= 8*cfg["nx"]*cfg["ny"]+1.e-10),
                "Unphysical spectrum or unmatched disorder")
    x = np.cosh((e-cfg["fermi_energy_eV"])/kt)
    # Independent hyperbolic form and compensated sums, no saved contributions.
    q = math.fsum(w*t/(2*kt*(x+1.)))
    s = math.fsum(w*t*math.sinh(a)/(v*(x+math.cosh(a))))
    current = v * G0 * s
    area = cfg["nx"]*cfg["ny"] * (row["micro"]["pitch_nm"]*1.e-7)**2
    ref = [row[k] for k in ("G_Q_G0", "secant_G0", "current_A", "signed_J_Q_A_cm2")]
    delta = 0.
    for measured, saved in zip([q, s, current, current/area], ref):
        near(measured, saved)
        delta = max(delta, abs(measured/saved-1))
    return dict(q=q, c=row["G_C_G0"], current=current, n=len(e), max_relative=delta)


def ci(data, indices):
    # A scalar sorting implementation and linearly interpolated order statistics.
    boot = sorted(st.median([data[i] for i in sample]) for sample in indices)
    def percentile(u):
        j, frac = divmod(u*(len(boot)-1), 1.)
        return boot[int(j)]*(1-frac)+boot[int(j)+1]*frac
    return dict(median=st.median(data), low=percentile(.025), high=percentile(.975))


def check_prediction(x, reference):
    obs, pred = zip(*x)
    mean = st.mean(list(map(math.log, obs)))
    r2 = 1.-math.fsum(math.log(y/z)**2 for y, z in x)/math.fsum((math.log(y)-mean)**2 for y in obs)
    mre = st.median([abs(1.-z/y) for y, z in x])
    near(r2, reference["r2"])
    near(mre, reference["median_relative_error"])
    passed = r2 >= .5 and mre <= .5
    require(passed == reference["passed"], "Prediction decision changed")
    return dict(n=len(pred), r2=r2, median_relative_error=mre, passed=passed)


def run(inputs, data, report, lock, analyzed, out):
    manifest = read(inputs/"manifest.json", lock)
    results = read(report/"analysis.json", analyzed)
    book = read(report/"ledger.json", results["ledger_sha256"])
    require(results["manifest_sha256"] == book["manifest_sha256"] == lock and
            results["complete"] and book["complete"] and len(book["cases"]) == 256,
            "Incomplete confirmation")
    require(manifest["context"]["analysis"] == results["protocol"] and
            results["protocol"]["primary"] == GROUPS[0], "Plan changed")
    require(sha(inputs/"normals.npz") == manifest["disorder_archive_sha256"], "Wrong input archive")
    catalog = {r["id"]:r for r in manifest["cases"]}
    require(len(catalog) == len(manifest["cases"]) == 256, "Unexpected case count")
    output = dict(code=sha(Path(__file__)), inputs=lock, analysis=analyzed,
                  numpy=np.__version__, groups={}, predictions={}, rows=[])
    targets = dict(screen_s=[], suppression=[])
    unique = set()
    with np.load(inputs/"normals.npz", allow_pickle=False) as ar:
        for j, label in enumerate(GROUPS):
            estimate = results["groups"][label]["estimate"]
            pairs = []
            for i in range(1, 33):
                sides = []
                for b, side in enumerate(SIDES):
                    key = f"{label}_{i:02d}_{side}"
                    job = catalog.pop(key)
                    entry = book["cases"][key]
                    file = data/(key+".npz")
                    original = read(data/(key+".json"), entry["record_sha256"])
                    row = original["row"]
                    require(original["spectrum_sha256"] == entry["spectrum_sha256"] == sha(file),
                            "Bad source spectrum")
                    cfg = row["config"]
                    require(original["manifest_sha256"] == lock and row["accepted"]
                            and original["host"]["wheel_sha256"] == manifest["wheel_sha256"]
                            and row["controls"] == job["controls"] and cfg == job["config"]
                            and row["disorder_vector_sha256"] == job["disorder_sha256"]
                            and cfg["biplane_step_parity"] == b
                            and f'{cfg["material"]}_L{cfg["lz"]}' == label
                            and entry["state"] == "passed" and original["id"] == key
                            and all(0. <= r < 1.e-10 for r in row["residuals"].values()),
                            "Wrong model or failed diagnostics")
                    z = ar[job["vector"]]
                    rec = integrate(row, file, z)
                    sides.append(rec)
                    output["rows"].append(dict(id=key, **rec))
                    if not b:
                        z0, cfg0, sig = z, cfg, row["matched_inputs_sha256"]
                        seed = hashlib.sha256(z.tobytes()).hexdigest()
                        require(seed not in unique, "Pair reused")
                        unique.add(seed)
                    else:
                        require(np.array_equal(z0, z) and {**cfg0, "biplane_step_parity":1} == cfg
                                and row["matched_inputs_sha256"] == sig
                                and sides[0]["c"] == rec["c"], "Inconsistent pair")
                        pi = row["stiff_pi"]["Pi_dis"]
                        yhat = (8./pi+4.*pi+4.*row["scattering"]["l_phi_over_lz"])/3.
                        for target, gq in (("screen_s", row["screen_G_Q_G0"]), ("suppression", rec["q"])):
                            targets[target].append(((rec["c"]+F)/(gq+F), yhat))
                pairs.append(sides)
            idx = np.random.default_rng(2026122602+j).integers(32, size=(10000,32)).tolist()
            g = dict(odd_lower=sum(o["q"] < e["q"] for e, o in pairs),
                     odd_below=sum(o["q"] <= F for e, o in pairs), intervals={})
            require(g["odd_lower"] == estimate["odd_quantum_lower"] and
                    g["odd_below"] == estimate["columns"]["odd"]["n_at_or_below"]["1.0"],
                    "Direction or threshold summary failed")
            for factor in (0., .1, 1., 10.):
                f = F*factor
                # Matched classical terms cancel exactly.
                logs = [math.log((e["q"]+f)/(o["q"]+f)) for e, o in pairs]
                got = ci(logs, idx)
                g["intervals"][str(factor)] = got
                for k, val in got.items():
                    near(val, estimate["by_floor"][str(factor)]["log"][k])
                    near(math.exp(val), estimate["by_floor"][str(factor)]["ratio"][k])
            output["groups"][label] = g
    for target, pairs in targets.items():
        check = results["prediction"]["odd"][target]
        t = {}
        for method in ("archived", "constant"):
            v = pairs if method == "archived" else [(y, check["training_constant"]) for y, _ in pairs]
            t[method] = check_prediction(v, check["individual"][method])
        output["predictions"][target] = t
    output["max_relative"] = max(r["max_relative"] for r in output["rows"])
    output["nodes"] = sum(r["n"] for r in output["rows"])
    output["matched_columns"] = len(unique)
    require(not catalog and len(unique) == 128, "Incomplete coverage")
    with out.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
    print(sha(out), output["nodes"], output["max_relative"], output["predictions"]["suppression"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("inputs", "data", "report", "lock", "analyzed", "out"):
        p.add_argument(k, type=str if k in ("lock", "analyzed") else Path)
    run(**vars(p.parse_args()))
