"""Check a complementary resonance-directed quadrature against saved columns.

The primary integrals and their statuses stay unchanged. This file checks
distinct nodes, host matrices, spectrum checksums, and both observables.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def require(value, label):
    if not value:
        raise ValueError(label)


def compare(inputs, data, extra, matrices, out, lock, wheel, ids=None, probed=False, strict=False):
    source = Path(__file__)
    manifest = read(inputs/"manifest.json")
    require(sha(inputs/"manifest.json") == lock and
            sha(inputs/"normals.npz") == manifest["disorder_archive_sha256"], "Inputs changed")
    allowed = {j["id"]: j for j in manifest["cases"] if not probed or j["controls"]["probe_scale"] > 0.}
    expect = set(ids) if ids else set(allowed)
    require(expect and expect <= set(allowed), "Unexpected subset")
    index, = list(extra.glob("subset_*.json")) if probed or ids else [extra/"done.json"]
    tab = read(index)
    k = read(extra/"contract.json")
    require(k == tab["contract"] and k["manifest"] == lock and k["wheel"] == wheel and
            k["prior"] == manifest["wheel_sha256"] and k["order"] == ["G_Q_G0", "secant_G0"]
            and k["files"] > 0, "Unexpected solver contract")
    required = ["spectral_quadrature.py", "pole_reference.py", "column_panel.py"]
    require(k["code"] == {name:sha(source.with_name(name)) for name in required}, "Source changed")
    opts = k["settings"]
    rule = (9, 17, 1.e-6, 1.e-25) if strict else (6, 12, 2.e-5, 1.e-24)
    require(tuple(opts[w] for w in ("coarse", "fine", "rtol", "atol")) == rule, "Unexpected quadrature")
    m = read(matrices)
    require(m["inputs"] == lock and m["reference_wheel"] == wheel and
            m["code"] == sha(source.with_name("matrix_portability.py")), "Unmatched matrix audit")
    mach = {r["id"]:r for r in m["rows"]}
    verify = "local" if k["host"]["system"] == m["os"] else "remote"
    require(k["host"]["system"] == (m["os"] if verify == "local" else m["reference_host"]),
            "Unknown integration platform")
    rows = []
    for r in tab["rows"]:
        key = r["id"]
        require(key in expect and re.fullmatch(r"[A-Za-z0-9_]+", key), "Invalid sample")
        expect.remove(key)
        j = allowed[key]
        u = read(extra/(key+".json"))
        record = read(data/(key+".json"))
        v = record["row"]
        h = mach[key]
        require(sha(extra/(key+".json")) == r["sha256"] and k == u["contract"] and
                key == u["id"] == record["id"] and record["manifest_sha256"] == lock
                and h["passed"] and v["config"] == j["config"] and v["controls"] == j["controls"]
                and u["disorder_sha256"] == j["disorder_sha256"] == v["disorder_vector_sha256"]
                and v["hamiltonian_sha256"] in (h["local"], h["remote"])
                and u["hamiltonian_sha256"] == h[verify]
                and sha(data/(key+".npz")) == record["spectrum_sha256"]
                and u["passed"] == r["passed"], "Inconsistent row "+key)
        row = dict(id=key, partition=j["partition"], parity=j["config"]["biplane_step_parity"],
                   reference=r["sha256"], prior=sha(data/(key+".json")), quadrature_ok=u["passed"],
                   original_accepted=v["accepted"], passed=False)
        if "total" in u:
            a = np.array([v["G_Q_G0"], v["secant_G0"]])
            b = np.array(u["total"])
            require(len(b) == 2 and np.isfinite([a, b]).all() and min(b) >= 0. and
                    u["nodes"] == r["nodes"] > 0, "Invalid values")
            d = abs(a-b)
            lim = 1.e-22 + .001*b
            err = np.array(u["absolute_indicator"])
            ok = bool(u["converged"] and u["conserved"] and
                      all(0. <= x < 1.e-10 for x in u["defects"].values()) and
                      np.all(err >= 0.) and np.all(err <= opts["atol"]+opts["rtol"]*b))
            require(ok == u["passed"], "Wrong solver verdict for "+key)
            row.update(mesh=a.tolist(), extra=b.tolist(), absolute=d.tolist(),
                       relative=(d/np.maximum(b, 1.e-22)).tolist(), tolerance_units=float(max(d/lim)),
                       nodes=u["nodes"], passed=bool(ok and np.all(d <= lim)), spectral=u["spectral"],
                       max_defect=max(u["defects"].values()))
        else:
            row["error"] = u["message"]
        rows.append(row)
    require(not expect, "Missing samples")
    failed = [r["id"] for r in rows if not r["passed"]]
    maxima = {name:max(r[name] for r in rows if name in r) for name in ("tolerance_units", "max_defect")
              if any(name in r for r in rows)}
    rel = max((max(r["relative"]) for r in rows if "relative" in r), default=None)
    summary = dict(cases=len(rows), nodes=sum(r.get("nodes",0) for r in rows), failed=failed,
                   max_relative=rel, maxima=maxima)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(dict(source=sha(source), index=sha(index), contract=k, matrices=sha(matrices),
                       summary=summary, rows=rows), f, allow_nan=False, indent=2)
        f.write("\n")
    print(sha(out), summary)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("inputs", "data", "extra", "matrices", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("lock")
    p.add_argument("wheel")
    p.add_argument("--ids", nargs="+")
    p.add_argument("--probed", action="store_true")
    p.add_argument("--strict", action="store_true")
    compare(**vars(p.parse_args()))
