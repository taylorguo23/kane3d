"""Lock the confirmation design before solving. Verify it again during analysis."""
from __future__ import annotations
import argparse
from dataclasses import replace
import datetime as dt
import json
from pathlib import Path

import numpy as np
import scipy

import column_panel as panel
import panel_results as results
import paired_statistics as stats
from kane3d.discovery import dynamics, paired, hunter
from kane3d.discovery.hunter import prediction
from kane3d.discovery.runner.checkpoint import atomic_write_json,sha256_file,canonical_json_sha256
from kane3d.discovery.runner.portable import installed_wheel
from kane3d.discovery.oracle import comparator as c

FIRST_SEED=2602600000
EXCLUSIVE_LIMIT=2602700000


def script_digests():
    return {Path(p).name:sha256_file(p) for p in
            (__file__,panel.__file__,results.__file__,stats.__file__,paired.__file__,c.__file__,
             prediction.__file__,dynamics.__file__)}


def seal(wheel,digest,history,pilot_inputs,pilot_data,folder):
    """Do not consult confirmation outcomes, even on a restarted run."""
    if folder.exists():
        raise FileExistsError("Choose a new independent directory")
    wheel_info=installed_wheel(wheel,digest)
    wheel_info.pop("package_path")
    old=panel.read(history)
    zones=[z for r in old["rounds"] for z in r["zones"].values()]
    if (len(old["rounds"])!=19 or len(zones)!=76 or sum(z["count"] for z in zones)!=145920 or
            any(not z["complete"] or z["reserved_seeds"] or z["seed_max"]>=FIRST_SEED for z in zones)):
        raise ValueError("Archived streams have not been excluded")
    pilot,raw,ledger=results.read_pairs(pilot_inputs,pilot_data)
    if not ledger["complete"] or ledger["completed"]!=48 or len(raw)!=96:
        raise ValueError("Training panel incomplete. Preserve the original membership.")
    training=[]
    for data in ledger["pairs"].values():
        training.append(stats.pack_pair(*(raw[data["ids"][s]] for s in stats.SIDES)))
    if {r["seed"] for r in training}!=set(range(16)):
        raise ValueError("Pilot seed policy changed")
    old_hashes={r["disorder_sha256"] for r in training}
    if len(old_hashes)!=len(training):
        raise ValueError("Repeated pilot draws")
    expr=dynamics.CHAMPION_BARE_MDL_LAWS["A2"]
    table,vectors,cards=[],{},{}
    for j,(material,lz) in enumerate(stats.GROUPS):
        partition=stats.group_name(material,lz)
        for i in range(stats.N):
            seed=FIRST_SEED+j*1000+i
            if not FIRST_SEED<=seed<EXCLUSIVE_LIMIT:
                raise ValueError("Outside the reserved seed range")
            cfg=replace(dynamics.get_canonical_discovery_configs(lz,seed)["A2"],material=material)
            if (cfg.temperature_K,cfg.nx,cfg.ny,cfg.lz,cfg.p_intact)!=(77.,2,2,lz,1.):
                raise ValueError("Preset mismatch")
            key=f"{partition}_{i+1:02d}"
            z=paired.standard_disorder(cfg)
            zhash=paired.array_digest(z)
            if zhash in old_hashes:
                raise ValueError("Disorder stream overlap")
            old_hashes.add(zhash)
            vectors[key]=z
            for parity,side in enumerate(stats.SIDES):
                card=replace(cfg,biplane_step_parity=parity)
                table.append(dict(id=key+"_"+side,vector=key,config=card.to_dict(),pair=key,
                                  config_sha256=canonical_json_sha256(card.to_dict()),partition=partition,
                                  primary=(j==0),position=i))
            # Resolve the parameter card without evaluating any transport outcome.
            if partition not in cards:
                r=c._assemble_matched_column_realization(cfg,c.resolve_oracle_precision_policy("cpu-ci"),
                                                       z_disorder_vector=z)
                inputs=dict(micro=r["micro"],scattering=r["scattering"],gamma_lead_eV=r["gamma_lead_eV"])
                cards[partition]=dict(inputs=inputs,sha256=canonical_json_sha256(inputs))
    if len({r["config_sha256"] for r in table})!=2*stats.N*len(stats.GROUPS):
        raise ValueError("Configuration overlap")
    context=dict(protocol="kane3d.a2.confirmation.v1",wheel=wheel_info,numpy=np.__version__,scipy=scipy.__version__,
                 source=script_digests(),generator="numpy.PCG64(seed), full float64 vectors stored before solving",
                 first_seed=FIRST_SEED,seed_advance_per_group=1000,
                 reserved_end_exclusive=EXCLUSIVE_LIMIT,
                 historical_evaluations=sum(z["count"] for z in zones),
                 archive_audit_sha256=sha256_file(history),pilot_manifest_sha256=ledger["manifest_sha256"],
                 pilot_wheel_sha256=pilot["wheel_sha256"],training_members=training,
                 training_reference=stats.training(training),archived_law=expr,parameters=cards,
                 analysis=stats.plan(),locked_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    signature=panel.write_panel(folder,purpose="fresh_confirmation",wheel=wheel,rows=table,vectors=vectors,
                                context=context)
    (folder/"LOCK.sha256").write_text(signature+"  manifest.json\n",encoding="ascii",newline="\n")
    print(signature,len(table),"paired solves locked at",context["locked_utc"],context["training_reference"])


def check_plan(m):
    if (m["purpose"]!="fresh_confirmation" or m["context"]["analysis"]!=stats.plan() or
            m["context"]["source"]!=script_digests() or m["context"]["archived_law"]!=dynamics.CHAMPION_BARE_MDL_LAWS["A2"] or
            len(m["cases"])!=len(stats.GROUPS)*stats.N*2):
        raise ValueError("Changed protocol, source, or membership")
    for j,(material,lz) in enumerate(stats.GROUPS):
        tag=stats.group_name(material,lz)
        for i in range(stats.N):
            pair=f"{tag}_{i+1:02d}"
            for k,side in enumerate(stats.SIDES):
                r=m["cases"][(j*stats.N+i)*2+k]
                if (r["id"]!=pair+"_"+side or r["pair"]!=pair or r["partition"]!=tag or r["position"]!=i
                        or r["primary"]!=(j==0) or r["vector"]!=pair or r["config"]["seed"]!=FIRST_SEED+1000*j+i
                        or r["config_sha256"]!=canonical_json_sha256(r["config"])
                        or r["config"]["material"]!=material or r["config"]["lz"]!=lz
                        or r["config"]["biplane_step_parity"]!=k):
                    raise ValueError("Changed analysis assignment")


def analyze(inputs,data,out,lock,wheel):
    if sha256_file(inputs/"manifest.json")!=lock or (inputs/"LOCK.sha256").read_text().split()[0]!=lock:
        raise ValueError("Confirmation manifest changed")
    m=panel.read(inputs/"manifest.json")
    installed_wheel(wheel,m["wheel_sha256"])
    check_plan(m)
    m,raw,records=results.read_pairs(inputs,data,require_wheel=sha256_file(wheel))
    out.mkdir(exist_ok=True,parents=True)
    atomic_write_json(out/"ledger.json",records)
    summary=dict(manifest_sha256=lock,ledger_sha256=sha256_file(out/"ledger.json"),source=script_digests(),
                 complete=records["complete"],protocol=m["context"]["analysis"],groups={},
                 prediction=None,decision="needs_separate_physical_controls")
    groups={}
    for j,g in enumerate(stats.GROUPS):
        label=stats.group_name(*g)
        cases=[key for key in records["pairs"] if key.startswith(label+"_")]
        if len(cases)!=stats.N:
            raise ValueError("Unexpected pair count")
        rows=[]
        failures=[]
        for key in cases:
            pair=records["pairs"][key]
            if not pair["complete"]:
                failures.append(key)
                continue
            eo=[raw[pair["ids"][s]] for s in stats.SIDES]
            for row in eo:
                inputs={k:row[k] for k in ("micro","scattering","gamma_lead_eV")}
                if canonical_json_sha256(inputs)!=m["context"]["parameters"][label]["sha256"]:
                    raise ValueError("Material parameters changed")
            rows.append(dict(id=key,**stats.pack_pair(*eo)))
        item=dict(primary=(j==0),planned=stats.N,failed_pairs=failures,rows=rows,
                  complete=not failures,estimate=None)
        if not failures:
            item["estimate"]=stats.group(rows,j)
            groups[label]=rows
            print(label,item["estimate"]["by_floor"]["1.0"],item["estimate"]["odd_quantum_lower"])
        summary["groups"][label]=item
    if records["complete"]:
        summary["prediction"]=stats.evaluate(groups,m["context"]["training_reference"])
        print("Prediction",summary["prediction"]["odd"]["suppression"]["individual"])
    atomic_write_json(out/"analysis.json",summary)
    if not records["complete"]:
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    s=sub.add_parser("seal")
    for name in ("wheel","digest","history","pilot_inputs","pilot_data","folder"):
        s.add_argument(name,type=str if name=="digest" else Path)
    q=sub.add_parser("analyze")
    for name in ("inputs","data","out","lock","wheel"):
        q.add_argument(name,type=str if name=="lock" else Path)
    opts=vars(p.parse_args())
    globals()[opts.pop("command")](**opts)
