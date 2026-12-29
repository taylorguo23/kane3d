"""Reintegrate exploratory pairs without silently dropping failed controls."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

from column_panel import sha256_file
from panel_results import read_pairs
from paired_statistics import SIDES, G_FLOOR, group, pack_pair, training
from kane3d.discovery.runner.portable import atomic_write_json, installed_wheel


def compact(pair, case, raw, ledger):
    config = case["config"]
    obs = dict(pair=case["pair"], name=case["partition"], material=config["material"],
               size=[config[k] for k in ("nx","ny","lz")], controls=case["controls"],
               seed=config["seed"], disorder_sha256=case["disorder_sha256"],
               ids=pair["ids"], complete=pair["complete"])
    for side in SIDES:
        key = pair["ids"][side]
        report = dict(state=ledger["cases"][key]["state"])
        if key in raw:
            r = raw[key]
            report.update({k:r[k] for k in ("G_Q_G0","G_C_G0","secant_G0","current_A",
                    "absorption_Q","absorption_C","suppression","prediction_archived",
                    "screen_G_Q_G0","thermal_peak_eV","thermal_fraction_above_screen_window",
                    "direct_G0_at_frozen_probe_couplings","max_final_relative_grid_drift",
                    "matched_inputs_sha256","hamiltonian_sha256","residuals","intervalley_fraction")})
            report.update(checks=dict(grid=r["grid_agreement"], numerical=r["conservation_passed"],
                                      cross_solver=r["cross_solver"]["passed"]),
                          thermal_nodes=r["mesh_records"][-1]["nodes"])
        obs[side] = report
    return obs


def distribution(data):
    if any(x is None for x in data):
        # The thermal peak and fraction are undefined for a blocked spectrum.
        return None
    return dict(zip(("min","p25","median","p75","max"),
                    np.quantile(data,[0.,.25,.5,.75,1.]).tolist()))


def describe(rows):
    """Descriptive control statistics require a complete pre-specified group."""
    result = dict(planned=len(rows), failed=[r["pair"] for r in rows if not r["complete"]])
    if result["failed"]:
        return result
    def vals(key):
        return np.asarray([[r[side][key] for r in rows] for side in SIDES])
    q,c = vals("G_Q_G0"),vals("G_C_G0")
    secant = vals("secant_G0")
    direct = vals("direct_G0_at_frozen_probe_couplings")
    result.update(odd_lower=int(np.sum(q[1]<q[0])), tie=int(np.sum(q[1]==q[0])),
                  max_delta_classical_G0=float(np.max(abs(c[0]-c[1]))),
                  max_delta_optical=float(np.max(abs(np.diff(vals("absorption_Q"),axis=0)))),
                  any_hamiltonian_difference=any(
                      r["even"]["hamiltonian_sha256"]!=r["odd"]["hamiltonian_sha256"] for r in rows),
                  at_or_below_floor=np.sum(q<=G_FLOOR,axis=1).tolist())
    for i,side in enumerate(SIDES):
        result[side] = {k:distribution(vals(k)[i]) for k in (
            "G_Q_G0","G_C_G0","secant_G0","current_A","screen_G_Q_G0","thermal_peak_eV",
            "thermal_fraction_above_screen_window","direct_G0_at_frozen_probe_couplings")}
        result[side]["direct_fraction"] = distribution(direct[i]/q[i]) if np.all(q[i]>0) else None
    for name,x in (("quantum",q),("current",secant),("classical",c)):
        result[name+"_odd_even"] = distribution(x[1]/x[0]) if np.all(x[0]>0.) else None
        result[name+"_parallel_odd_even"] = float(x[1].sum()/x[0].sum()) if x[0].sum()>0 else None
    result["median_log_regularized"]=median(np.log(vals("suppression")[1])-np.log(vals("suppression")[0]))
    return result


def audit(inputs, data, out, *, expected=None):
    m,raw,ledger = read_pairs(inputs,data,require_wheel=expected)
    if m["purpose"] not in ("exploratory_mechanism","pilot_replay"):
        raise ValueError("Confirmation has a separate sealed protocol")
    out.mkdir(parents=True,exist_ok=True)
    atomic_write_json(out/"ledger.json",ledger)
    table={r["id"]:r for r in m["cases"]}
    pairs,groups = [],{}
    for key,pair in ledger["pairs"].items():
        case = table[pair["ids"]["even"]]
        entry = compact(pair,case,raw,ledger)
        pairs.append(entry)
        n,middle,z=entry["size"]
        label=f"{entry['material']}_{n}x{middle}x{z}_{entry['name']}"
        groups.setdefault(label,[]).append(entry)
    summary = dict(purpose=m["purpose"], wheel_sha256=m["wheel_sha256"], source=sha256_file(Path(__file__)),
                   manifest_sha256=ledger["manifest_sha256"], ledger_sha256=sha256_file(out/"ledger.json"),
                   count=len(pairs), complete_pairs=ledger["completed"], complete=ledger["complete"],
                   member_status=dict(Counter(r["state"] for r in ledger["cases"].values())),
                   overview={k:describe(g) for k,g in sorted(groups.items())},rows=pairs)
    if m["purpose"]=="pilot_replay" and ledger["complete"]:
        by_length = {}
        all_rows = []
        for i,key in enumerate(sorted(groups)):
            rows=[pack_pair(*(raw[r["ids"][side]] for side in SIDES)) for r in groups[key]]
            by_length[key]=group(rows,101+i)
            all_rows.extend(rows)
        summary.update(pilot=by_length,training=training(all_rows))
    atomic_write_json(out/"summary.json",summary)
    print(ledger["manifest_sha256"],len(pairs),ledger["completed"],summary["member_status"],flush=True)
    for key,row in summary["overview"].items():
        if row["failed"]:
            print(key,"incomplete",len(row["failed"]))
    if any(e["state"] in ("missing","invalid") for e in ledger["cases"].values()):
        raise SystemExit(2)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("inputs",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--wheel",type=Path)
    p.add_argument("--digest")
    args=p.parse_args()
    if args.wheel:
        installed_wheel(args.wheel,args.digest)
    with threadpool_limits(limits=1):
        audit(args.inputs,args.data,args.out,expected=args.digest)
