"""Verify the five-point PbS traces, archive linkage and polarity checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

from control_iv import POS, VOLT, CUTOFF, SEEDS, origin_fit, summarize, sha256_file, atomic_write_json


def require(b, message):
    if not b:
        raise ValueError(message)


def collect(campaigns, history, specs):
    master = json.loads(Path(history).read_text())["rounds"]
    configs = json.loads(Path(specs).read_text())
    rounds = {}
    for h,x in zip(master,configs,strict=True):
        i = h["round"]
        cfg = x["config"]
        seed = cfg["master_seed"]
        spec = hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        require(i==x["round"] and seed not in rounds and seed==SEEDS[i+1],"Unknown round")
        require(Path(h["tier"]).name==h["tier"], "Unsafe provenance directory")
        d = Path(campaigns)/h["tier"]/f"deep_round_{i:03d}"
        p = d/"neoai_campaign_report.json"
        rec = h["files"][p.name]
        require(sha256_file(p)==rec["sha256"] and rec["matched"],"Campaign report mismatch")
        j = json.loads(p.read_text(encoding="utf8"))
        require(j["campaign_spec_sha256"]==x["campaign_spec_sha256"]==spec,"Seed or specification mismatch")
        ctrl = j["zone_a0_bulk_control"]
        require(tuple(ctrl["biases_V"])==POS and ctrl["material"]=="PbS" and ctrl["lz_dots"]==20,
                "Different historical control")
        archived = dict(round=i,report=rec["sha256"],spec=spec,tier=ctrl["tier"],
                        pass_record=not any("Zone A0" in s for s in h["failures"]))
        for name in ("quantum","classical"):
            current = ctrl[f"i_{name}_mesa_A"]
            fit = origin_fit(POS,current)
            require(abs(fit["r2"]-ctrl[f"ohmic_r2_{name}"])<2e-14
                    and abs(fit["g_S"]-ctrl[f"g_{name}_mesa_S"])<1e-10,"Historical refit failed")
            archived[name] = dict(current_A=current,fit=fit)
        require(archived["pass_record"]==(min(archived[k]["fit"]["r2"]
                for k in ("quantum","classical"))>=CUTOFF),"Archived verdict mismatch")
        rounds[seed] = archived
    require(set(rounds)==set(SEEDS[2:]),"Incomplete campaign archive")
    return rounds


def verify_row(r, src, seed, wheel_digest, old):
    require(r["seed"]==seed and r["contract"]["wheel"]["sha256"]==wheel_digest and
            r["contract"]["script"]==sha256_file(Path(__file__).with_name("control_iv.py")) and
            tuple(r["biases_V"])==VOLT and tuple(b["bias_V"] for b in r["bias_checks"])==VOLT,
            "Control provenance mismatch")
    cfg = r["config_300K"]
    require((cfg["seed"],cfg["material"],cfg["lz"],cfg["nx"],cfg["ny"],
             cfg["temperature_K"],cfg["sigma_e_eV"],cfg["neck_ratio"],cfg["p_intact"],
             cfg["dot_diameter_nm"],cfg["biplane_step_parity"],cfg["throat_trap_fraction"])
            ==(seed,"PbS",20,2,2,300.,.008,.65,1.,4.8425,0,0.),"Incorrect control parameters")
    require(r["pitch_nm"]==5. and r["n_parallel_2x2_columns"]==1e6 and
            r["thickness_um"]==.1 and not r["grid_convergence_checked"],"Unexpected geometry or mesh")
    b = r["bias_checks"]
    require(all(s["grid_storage"]=="complex128" and s["grid_points"]==120 and
            s["current_probe_model"]=="integrated_voltage_probes" and
            s["voltage_probe_fallback"] is None for s in b),"Probe type or fallback mismatch")
    fields = ("unitarity","hermiticity","kirchhoff","monomer","probe_residual_eV","terminal_mismatch_eV")
    require(all(0<=s[f]<1e-10 for s in b for f in fields),"Missing or failed conservation test")
    row = dict(seed=seed,source=src,archive=old,passed=r["positive_gate"],
               gates={f:max(s[f] for s in b) for f in fields},config=cfg,
               t_eV=r["t_c_300K_eV"],pitch_nm=r["pitch_nm"],j_score=r["j_anomaly_300K"])
    for k in ("quantum","classical"):
        y = r[f"i_{k}_mesa_A"]
        v = summarize(VOLT,y)
        require(v==r["refits"][k] and abs(v["fits"]["signed"]["r2"]-r[f"ohmic_r2_{k}"])<1e-13,
                "Recomputed fits differ")
        row[k] = dict(current_A=y,**v)
        if old:
            drift = [abs(a/b-1) for a,b in zip(y[:len(POS)],old[k]["current_A"],strict=True)]
            require(max(drift)<1.e-6,"Positive-bias trace mismatch")
            row[k].update(max_relative_drift=max(drift),
                          r2_drift=v["fits"]["positive"]["r2"]-old[k]["fit"]["r2"])
    require(row["passed"]==(row["quantum"]["pos_pass"] and row["classical"]["pos_pass"]),
            "Recomputed joint gate differs")
    if old:
        require(row["passed"]==old["pass_record"],"Replayed decision differs")
    return row


def run(campaigns, history, specs, packet, expected, wheel_digest, out):
    archives = collect(campaigns,history,specs)
    require(sha256_file(packet)==expected and not out.exists(),"Packet mismatch or output exists")
    rows = []
    with ZipFile(packet) as z:
        require(z.testzip() is None and len(set(z.namelist()))==len(z.namelist()),"Corrupt archive")
        paths = {Path(n).name:n for n in z.namelist() if n.endswith(".json")}
        require(len(paths)==sum(n.endswith(".json") for n in z.namelist())==len(SEEDS),"Case count mismatch")
        for seed in SEEDS:
            raw = z.read(paths[f"seed{seed}.json"])
            rows.append(verify_row(json.loads(raw),hashlib.sha256(raw).hexdigest(),seed,
                                    wheel_digest,archives.get(seed)))
    original = [r for r in rows if r["archive"]]
    summary = dict(n_archive=len(original),n_examples=len(rows)-len(original),
                   max_residuals={k:max(r["gates"][k] for r in rows) for k in rows[0]["gates"]})
    for k in ("quantum","classical"):
        failures = {a:[r["archive"]["round"] for r in original if r[k]["fits"][a]["r2"]<CUTOFF]
                    for a in rows[0][k]["fits"]}
        summary[k] = dict(max_relative_drift=max(r[k]["max_relative_drift"] for r in original),
                          max_r2_drift=max(abs(r[k]["r2_drift"]) for r in original),
                          largest_even_to_odd=max(r[k]["largest_even_to_odd"] for r in original),
                          misses=failures)
    out.parent.mkdir(exist_ok=True,parents=True)
    atomic_write_json(out,dict(packet=expected,history=sha256_file(history),specs=sha256_file(specs),
                      script=sha256_file(__file__),biases_V=list(VOLT),original_biases_V=list(POS),
                      cutoff=CUTOFF,summary=summary,rows=rows))
    print(sha256_file(out),summary)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in "campaigns history specs packet expected wheel_digest out".split():
        p.add_argument(name,type=str if name in ("expected","wheel_digest") else Path)
    run(**vars(p.parse_args()))
