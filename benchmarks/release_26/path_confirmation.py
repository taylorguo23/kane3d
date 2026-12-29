"""Disjoint confirmation of the visit versus linewidth response in the A2 model.

The previous six-column intervention and 128-pair path decomposition
motivated this test. Its scope is the conditional simulation distribution.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import datetime as dt
import math
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

import column_panel as p
import panel_results as pr
import path_accounting as paths
from kane3d.discovery import paired as a
from kane3d.discovery.oracle.valleys import ValleyControls
from kane3d.discovery.schemas import ColumnDisorderConfig
from kane3d.discovery.runner.checkpoint import atomic_write_json,canonical_json_sha256,sha256_file
from kane3d.discovery.runner.portable import installed_wheel


N=32
FIRST=2631100000
BOOT=2631190000
MEMBERS=("even","odd")
VARIANTS=("standard","symmetric_only")
MAJORITY=.50
SMALL=.05
THRESHOLD=22


def require(condition,message):
    if not condition:
        raise ValueError(message)


def plan():
    return dict(n=N,seeds=[FIRST,FIRST+N-1],bootstrap=BOOT,resamples=10000,
                primary="odd PbSe 2x2x20, 77 K, 40 mV. Linear-response kernel at frozen profile.",
                previous="motivated by a six-seed intervention and a 128-pair decomposition",
                visit="fraction of transmission via shared-only or both types at standard coupling",
                loss="one minus conductance with mixed linewidth off divided by standard conductance",
                event="visit > 0.50 and absolute loss < 0.05 on both final integration estimates",
                detail=("visit fraction on the final path grid. For loss, use the larger absolute "
                        "change over all four combinations of the two final estimates per intervention."),
                null="Under iid disorder the joint event occurs in at most half of draws.",
                test="at least 22 of 32 joint successes, exact one-sided binomial tail under p=0.5",
                threshold=THRESHOLD,alpha=.05,minimum_visit=MAJORITY,maximum_loss=SMALL,
                descriptive="Both parities, conductance and secant, paired percentile median intervals.",
                controls="conserve classical and optical outputs across parity. H and disorder fixed across intervention.",
                numerical="all 128 records must pass. Verify saved t, direct, total, balance, reciprocity, reversal, sum.",
                exclusions="No replacements. Missing or failed calculations leave the result unresolved.",
                scope="numerical prediction conditional on the model and fixed profile, no floor or device claim")


def codes():
    return {Path(f).name:sha256_file(f) for f in
            (__file__,p.__file__,pr.__file__,paths.__file__,a.__file__,a.c.__file__)}


def layout():
    rows=[]
    vectors={}
    for i in range(N):
        key=f"path_{i+1:02d}"
        cfg=a.get_canonical_discovery_configs(lz=20,seed=FIRST+i)["A2"]
        require((cfg.material,cfg.nx,cfg.ny,cfg.lz,cfg.p_intact,cfg.temperature_K,cfg.bias_V,
                 cfg.fermi_energy_eV,cfg.sigma_e_eV,cfg.dot_diameter_nm,cfg.neck_ratio)
                ==("PbSe",2,2,20,1.,77.,.04,.25,.008,5.8,.55),"Unexpected A2 card")
        z=a.standard_disorder(cfg)
        vectors[key]=z
        for mode in VARIANTS:
            control=ValleyControls(intervalley_fraction=0.) if mode==VARIANTS[1] else ValleyControls()
            for parity,member in enumerate(MEMBERS):
                config=replace(cfg,biplane_step_parity=parity).to_dict()
                pair=key+"_"+mode
                rows.append(dict(id=pair+"_"+member,pair=pair,partition=mode,position=i,vector=key,
                         controls=asdict(control),config=config,config_sha256=canonical_json_sha256(config),
                         disorder_sha256=a.array_digest(z)))
    require(len({a.array_digest(z) for z in vectors.values()})==N,"Duplicate disorder")
    return rows,vectors


def seal(wheel,digest,history,previous,out):
    w=installed_wheel(wheel,digest)
    w.pop("package_path")
    hist=p.read(history)
    zones=[v for r in hist["rounds"] for v in r["zones"].values()]
    require(len(zones)==76 and sum(z["count"] for z in zones)==145920 and
            all(z["complete"] and z["seed_max"]<FIRST for z in zones),"Historical ranges incomplete")
    seeds,draws,known=set(),set(),{}
    for path in sorted(previous.rglob("manifest.json")):
        m=p.read(path)
        if m.get("schema")!="kane3d.column-panel.v1":
            continue
        known[path.relative_to(previous).as_posix()]=sha256_file(path)
        for row in m["cases"]:
            seeds.add(row["config"]["seed"])
            draws.add(row["disorder_sha256"])
    require({"confirmation/manifest.json","pilot_iso/manifest.json","shift/manifest.json",
             "bias/manifest.json","mechanism_iso/diag_long/manifest.json"} <= known.keys(),
            "Incomplete exclusion audit")
    jobs,z=layout()
    require(all(r["config"]["seed"] not in seeds and r["disorder_sha256"] not in draws
                for r in jobs),"Disorder overlap")
    context=dict(plan=plan(),source=codes(),wheel=w,prior=known,history=sha256_file(history),
                 locked=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    lock=p.write_panel(out,purpose="visit_versus_width",wheel=wheel,rows=jobs,vectors=z,context=context)
    (out/"LOCK.sha256").write_text(lock+"  manifest.json\n",encoding="ascii",newline="\n")
    print(lock,len(jobs),len(known),context["locked"],flush=True)


def design(src,lock,digest):
    m=p.read(src/"manifest.json")
    require(sha256_file(src/"manifest.json")==lock and m["wheel_sha256"]==digest and
            m["purpose"]=="visit_versus_width" and m["context"]["plan"]==plan() and
            m["context"]["source"]==codes() and m["disorder_archive_sha256"]==sha256_file(src/"normals.npz"),
            "Changed plan")
    rows,z=layout()
    require(canonical_json_sha256(m["cases"])==canonical_json_sha256(rows),"Changed cases")
    with np.load(src/"normals.npz",allow_pickle=False) as ar:
        require(set(ar.files)==set(z) and all(np.array_equal(v,ar[k]) for k,v in z.items()),
                "Disorder archive mismatch")
    return m,z


def simulate(wheel,digest,src,lock,out,workers):
    design(src,lock,digest)
    p.run(src,out,wheel,workers=workers)


def replay(job,z,data,out,contract,hash_record):
    key=job["id"]
    src=data/(key+".json")
    require(sha256_file(src)==hash_record,"Changed row")
    prior=p.read(src)
    path=out/(key+".json")
    ar=out/(key+".npz")
    if path.exists():
        r=p.read(path)
        require(r["contract"]==contract and r["id"]==key and r["original"]==hash_record
                and r["raw"]==sha256_file(ar),"Incompatible replay")
        return key,sha256_file(path)
    start=time.perf_counter()
    cfg=ColumnDisorderConfig(**job["config"])
    with threadpool_limits(limits=1):
        rr=a.c._assemble_matched_column_realization(
            cfg,a.c.resolve_oracle_precision_policy("cpu-ci"),z_disorder_vector=z,
            valley_controls=ValleyControls(**job["controls"]))
        H=a.array_digest(np.asarray(rr["h_slices"]),np.asarray(rr["v_forward"]))
        require(H==prior["row"]["hamiltonian_sha256"],"Hamiltonian did not reproduce")
        with np.load(data/(key+".npz"),allow_pickle=False) as f:
            np.testing.assert_array_equal(z,f["disorder"])
            result,summary=paths.measure(rr,cfg,*(f[k] for k in
                ("energy_eV","weights_eV","transmission","direct")))
    for kind,field in (("linear","G_Q_G0"),("secant","secant_G0")):
        val=prior["row"][field]
        require(val>0. and abs(summary[kind]["total"]-val)<=1.e-22+1.e-9*val,"Total changed")
    require(all(0.<=summary[k]<1.e-10 for k in ("balance","reversal","reciprocity","sum_rule")),
            "Unresolved network")
    with ar.open("xb") as f:
        np.savez_compressed(f,weights=result.weights,visits=result.visits)
    row=dict(id=key,contract=contract,original=hash_record,raw=sha256_file(ar),
             elapsed=time.perf_counter()-start,retries=[asdict(e) for e in result.scattering_retries],**summary)
    atomic_write_json(path,row)
    return key,sha256_file(path)

def validate(wheel,digest,src,lock,data,out):
    info=installed_wheel(wheel,digest)
    info.pop("package_path")
    m,z=design(src,lock,digest)
    _,rows,ledger=pr.read_pairs(src,data,require_wheel=digest)
    require(ledger["complete"] and len(rows)==4*N,"Missing or failed member")
    for k in z:
        for side in MEMBERS:
            left,right=[rows[k+"_"+mode+"_"+side] for mode in VARIANTS]
            require(left["intervalley_fraction"]>0. and right["intervalley_fraction"]==0. and
                    all(left[j]==right[j] for j in ("config","disorder_vector_sha256","hamiltonian_sha256")),
                    "Mismatched intervention")
        for variant in VARIANTS:
            even,odd=[rows[k+"_"+variant+"_"+side] for side in MEMBERS]
            require(all(abs(even[j]-odd[j])<=1.e-12*max(even[j],odd[j],1.e-30)
                        for j in ("G_C_G0","absorption_C","absorption_Q")),"Unmatched comparator")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"ledger.json").is_file():
        require(canonical_json_sha256(p.read(out/"ledger.json"))==canonical_json_sha256(ledger),
                "Original results changed")
    else:
        atomic_write_json(out/"ledger.json",ledger)
    contract=dict(manifest=lock,ledger=sha256_file(out/"ledger.json"),wheel=info,code=codes())
    return m,z,rows,ledger,contract


def decompose(wheel,digest,src,lock,data,out,workers):
    m,z,rows,ledger,contract=validate(wheel,digest,src,lock,data,out)
    idx={}
    jobs=[j for j in m["cases"] if j["partition"]=="standard"]
    with ProcessPoolExecutor(workers) as pool:
        pending=[pool.submit(replay,j,z[j["vector"]],data,out,contract,
                             ledger["cases"][j["id"]]["record_sha256"]) for j in jobs]
        for f in as_completed(pending):
            key,h=f.result()
            idx[key]=h
            print(key, h, len(idx),flush=True)
    atomic_write_json(out/"done.json",dict(index=idx,contract=contract))


def describe(values,ix):
    x=np.asarray(values)
    q=np.quantile(np.median(x[ix],axis=1),[.025,.975])
    return dict(median=float(np.median(x)),ci=q.tolist(),range=[float(min(x)),float(max(x))])


def tail(number):
    return sum(math.comb(N,k) for k in range(number,N+1))/2**N


def assess(standard,off,diagnostic,kind):
    field="G_Q_G0" if kind=="linear" else "secant_G0"
    std=standard[field]
    val=off[field]
    estimates=[[s[field] for s in row["mesh_records"][-2:]] for row in (standard,off)]
    require(all(len(v)==2 and min(v)>0. for v in estimates),"Two positive estimates required")
    loss=1.-val/std
    changes=[1.-v/u for u in estimates[0] for v in estimates[1]]
    require(min(changes)<=loss<=max(changes),"Inconsistent grid")
    visit=diagnostic[kind]["any_shared"]
    worst=max(map(abs,changes))
    return dict(touch=visit,loss=loss,worst=worst,min_change=min(changes),max_change=max(changes),
                std=std,off=val,visits=diagnostic[kind]["mean_visits"][1],
                event=bool(visit>MAJORITY and worst<SMALL),
                condition_below_floor=std<=standard["reporting_floor_G0"])


def analyze(wheel,digest,src,lock,data,out):
    final=out/"analysis.json"
    require(not final.exists(),"Refuse to replace a recorded analysis")
    m,z,rows,ledger,contract=validate(wheel,digest,src,lock,data,out)
    done=p.read(out/"done.json")
    require(done["contract"]==contract and len(done["index"])==2*N,
            "Unverified decomposition")
    index=done["index"]
    cases=[]
    nodes=0
    for i,key in enumerate(sorted(z)):
        row=dict(seed=FIRST+i,disorder=a.array_digest(z[key]),name=key)
        for side in MEMBERS:
            name=key+"_standard_"+side
            r=p.read(out/(name+".json"))
            require(sha256_file(out/(name+".json"))==index[name] and
                    sha256_file(out/(name+".npz"))==r["raw"] and r["contract"]==contract
                    and r["id"]==name and r["original"]==ledger["cases"][name]["record_sha256"],
                    "Mismatched replay")
            nodes+=r["nodes"]
            row[side]={k:assess(rows[name],rows[key+"_symmetric_only_"+side],r,k)
                       for k in ("linear","secant")}
        cases.append(row)
    mask=[row["odd"]["linear"]["event"] for row in cases]
    events=sum(mask)
    require(tail(THRESHOLD)<=.05<tail(THRESHOLD-1),"Incorrect decision threshold")
    indices=np.random.default_rng(BOOT).integers(N,size=(10000,N))
    summaries={}
    for member in MEMBERS:
        for kind in ("linear","secant"):
            r=[v[member][kind] for v in cases]
            stat={k:describe([q[k] for q in r],indices) for k in
                  ("touch","loss","worst","visits","std","off")}
            stat.update(below_floor=sum(q["condition_below_floor"] for q in r),
                        events=sum(q["event"] for q in r))
            summaries[member+"_"+kind]=stat
    decision=dict(n=N,successes=events,tail=tail(events),threshold=THRESHOLD,
                  size_bound=tail(THRESHOLD),supported=events>=THRESHOLD,
                  scope="new simulated disorder draws, unregularized values, no measurement inference")
    result=dict(contract=contract,plan=plan(),cases=cases,evaluated_path_nodes=nodes,
                description=summaries,decision=decision,done=sha256_file(out/"done.json"),
                utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    atomic_write_json(final,result)
    print(sha256_file(final),decision,summaries["odd_linear"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    modes=parser.add_subparsers(dest="mode",required=True)
    for fn,fields in (("seal",("history","previous","out")),("simulate",("src","lock","out")),
                      ("decompose",("src","lock","data","out")),("analyze",("src","lock","data","out"))):
        opt=modes.add_parser(fn)
        opt.add_argument("wheel",type=Path)
        opt.add_argument("digest")
        for key in fields:
            opt.add_argument(key,type=str if key=="lock" else Path)
        if fn in ("simulate","decompose"):
            opt.add_argument("--workers",type=int,default=1)
    args=vars(parser.parse_args())
    action={"seal":seal,"simulate":simulate,"decompose":decompose,"analyze":analyze}[args.pop("mode")]
    action(**args)
