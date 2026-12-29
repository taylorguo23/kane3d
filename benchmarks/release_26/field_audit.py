"""Audit the completed field-gauge table and the underlying precision checks."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

from kane3d.discovery.runner.portable import atomic_write_json, sha256_file


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def audit(source, anchors, gauge, out):
    cases = read(source)
    precision = read(anchors/"overview.json")
    index = read(gauge/"done.json")
    width = len(cases)
    if (width != 190 or width != len(index["index"]) or precision["requested"] != width
            or sha256_file(source) != precision["inputs"]["cases_sha256"]
            or precision["accepted"] != width or index["failures"]
            or precision["inputs"]["wheel"] != index["contract"]["wheel"]
            or index["contract"]["anchors_sha256"] != sha256_file(anchors/"overview.json")):
        raise ValueError("Precision or gauge set incomplete, altered or mixed")
    seen, rows = set(), []
    for case in cases:
        name = case["key"]+".json"
        q, g = read(anchors/name), read(gauge/name)
        c = q["checks"]
        if (name in seen or q["inputs"] != precision["inputs"] or q["source"] != case
                or not c["passed"] or not g["passed"] or not index["index"][name]["passed"]
                or c["orbital_field"]!="axial_z" or (c["sweep_dtype"],c["anchor_dtype"])!=("complex64","complex128")
                or g["inputs"]["axial_sha256"] != sha256_file(anchors/name)
                or g["inputs"]["contract"] != index["contract"]
                or sha256_file(gauge/name) != index["index"][name]["sha256"]):
            raise ValueError("Changed numerical record "+name)
        seen.add(name)
        b = case["config"]["magnetic_field_T"]
        va, vs, vl = [g["values"][k] for k in ("axial_z","symmetric_z","legacy_v24")]
        diff, field, absolute = {}, {}, {}
        for key, a in va.items():
            if q["c128"][key] != a or not np.isfinite([a,vs[key],vl[key]]).all():
                raise ValueError("Reference or value mismatch")
            absolute[key] = abs(a-vs[key])
            diff[key] = absolute[key]/max(1.e-30,abs(a))
            field[key] = abs(a-vl[key])/max(1.e-30,abs(vl[key]))
            if (field[key] and not b) or diff[key]>1.e-7:
                raise ValueError("Unexpected field or gauge shift "+name)
        extra = q["c128"]["extra_observables"]
        checks = extra.get("dephasing_balance") or {}
        rows.append(dict(key=case["key"], field_T=b, material=case["config"]["material"],
                         lz=case["config"]["lz"], seed=case["config"]["seed"],
                         energy_drift_meV=c["energy_drift_meV"], max_drift=c["max_raw_observable_rel_drift"],
                         anomaly_drift=c["rel_j_anomaly_drift"], fano_drift=c["fano_abs_drift"],
                         balanced_energies=checks.get("positive_solves",0),
                         complement=checks.get("complement_residual",0.),
                         probe_balance=extra["buttiker_probe_current_residual"],
                         hermiticity=c["hermiticity_residual"], unitarity=c["unitarity_residual"],
                         kirchhoff=c["kirchhoff_current_residual"], current_model=extra["current_probe_model"],
                         gauge_absolute=absolute, gauge_relative=diff, field_relative=field))
    maxima = {k:max(r[k] for r in rows) for k in ("energy_drift_meV","max_drift","anomaly_drift",
             "fano_drift","complement","probe_balance","hermiticity","unitarity","kirchhoff")}
    field = {}
    for key in rows[0]["gauge_absolute"]:
        field[key] = dict(max_legacy_shift=max(r["field_relative"][key] for r in rows),
                          largest_case=max(rows,key=lambda r:r["field_relative"][key])["key"],
                          n_shift_gt_002=sum(r["field_relative"][key] > .002 for r in rows),
                          max_gauge_abs=max(r["gauge_absolute"][key] for r in rows),
                          max_gauge_rel=max(r["gauge_relative"][key] for r in rows))
    result = dict(source_sha256=sha256_file(__file__), anchor_sha256=sha256_file(anchors/"overview.json"),
                  gauge_sha256=sha256_file(gauge/"done.json"), wheel=index["contract"]["wheel"],
                  n=width, nonzero=sum(r["field_T"] != 0. for r in rows), maxima=maxima, field=field,
                  materials=dict(collections.Counter(r["material"] for r in rows)),
                  current_models=dict(collections.Counter(r["current_model"] for r in rows)),
                  with_positive=sum(r["balanced_energies"]>0 for r in rows), rows=rows)
    atomic_write_json(out,result)
    print(result["n"],result["nonzero"],result["with_positive"],maxima,field["quantum_conductance_G0"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("source","anchors","gauge","out"):
        p.add_argument(key,type=Path)
    audit(**vars(p.parse_args()))
