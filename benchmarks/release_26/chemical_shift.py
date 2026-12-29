"""A separate, prospective test of a fixed-transmission thermal-tail prediction.

For the same eight-mode, intact zero-field column, moving both chemical
potentials does not change its wide-band leads, disorder or scattering.
Use fresh normal vectors and recompute the actual profiles and the full
two-parity integrals at both EF settings. The reweighted spectra are a
cross-check and do not define the response used for the decision.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import datetime as dt
from pathlib import Path

import numpy as np

import column_panel as panel
import panel_results as results
import thermal_response as thermal
from kane3d.discovery import dynamics, paired
from kane3d.discovery.runner.checkpoint import atomic_write_json,sha256_file,canonical_json_sha256
from kane3d.discovery.runner.portable import installed_wheel

FIRST = 2626100000
N = 32
GROUPS = ("PbSe_L20","PbSe_L10","PbS_L20","PbS_L10")
SIDES = ("even","odd")
LEVELS = (.250,.285)
TEMP = 77.
STATES = ("base","up")
BOOT = 2626190000
RESAMPLES = 10000
PRED = np.exp((LEVELS[1]-LEVELS[0])/(paired.c.KB_EV_PER_K*TEMP))
THRESH = np.log(1.01)


def plan():
    return dict(
        n=N,groups=list(GROUPS),primary=GROUPS[0],temperature_K=TEMP,fermi_eV=list(LEVELS),
        initial_seed=FIRST,group_stride=1000,bootstrap_seed=BOOT,resamples=RESAMPLES,
        bootstrap="paired percentile 95%, PCG64(bootstrap_seed + group index)",
        model="fixed potential, matched disorders, eight modes per dot, dephasing",
        prediction="raw thermal G_Q gain exp(delta/kT) in the positive tail, unchanged odd/even ratio",
        predicted_gain=float(PRED),sides=list(SIDES),states=list(STATES),statistic=(
            "per disorder take the maximum of the two absolute log gain errors "
            "and the absolute change in log(odd/even). Estimate its population median."),
        decision="all cases valid in group, reweight agrees and 97.5% paired percentile of median <= log(1.01)",
        log_tolerance=float(THRESH),reweight="abs(delta) <= 1e-22 G0 + 0.001*abs(recomputed)",
        reporting="raw simulation values without floor in the test. Report floor and sensitivity separately.",
        caveat="The raw numerical check does not establish resolved ratios, sensitivity or a gate response.",
        missing="retain and flag, no replacements or analysis on a selected subset")


def fingerprints():
    return {Path(f).name:sha256_file(f) for f in
            (__file__,panel.__file__,results.__file__,thermal.__file__,
             paired.__file__,paired.c.__file__,dynamics.__file__)}


def layout():
    for j,tag in enumerate(GROUPS):
        material,lz = tag.split("_L")
        for i in range(N):
            key = f"shift_{tag}_{i+1:02d}"
            seed = FIRST+j*1000+i
            raw = dynamics.get_canonical_discovery_configs(int(lz),seed)["A2"]
            cfg = replace(raw,material=material)
            if ((cfg.temperature_K,cfg.nx,cfg.ny,cfg.lz,cfg.p_intact,cfg.bias_V,
                 cfg.fermi_energy_eV,cfg.sigma_e_eV,cfg.dot_diameter_nm,cfg.neck_ratio)
                    != (TEMP,2,2,int(lz),1.,.04,LEVELS[0],.008,5.8,.55)):
                raise ValueError("Card drift")
            yield j,i,key,tag,cfg


def seal(wheel,digest,history,previous,out):
    """Use inputs and historical stream audit only. Never access new results."""
    w = installed_wheel(wheel,digest)
    w.pop("package_path")
    hist = panel.read(history)
    zones = [z for r in hist["rounds"] for z in r["zones"].values()]
    if (len(zones)!=76 or sum(z["count"] for z in zones)!=145920 or
            any(not z["complete"] or z["seed_max"]>=FIRST for z in zones)):
        raise ValueError("Archive not excluded")
    old_seeds,old_draws,prior = set(),set(),{}
    for p in sorted(previous.rglob("manifest.json")):
        m = panel.read(p)
        if m.get("schema")!="kane3d.column-panel.v1":
            continue
        for v in m["cases"]:
            old_seeds.add(v["config"]["seed"])
            old_draws.add(v["disorder_sha256"])
        prior[p.relative_to(previous).as_posix()] = sha256_file(p)
    if "confirmation/manifest.json" not in prior or "pilot_iso/manifest.json" not in prior:
        raise ValueError("Previous inputs missing")
    vectors,table,cards = {},[],{}
    for j,i,key,tag,cfg in layout():
        z = paired.standard_disorder(cfg)
        signature = paired.array_digest(z)
        if cfg.seed in old_seeds or signature in old_draws:
            raise ValueError("Disorder stream overlap")
        vectors[key] = z
        old_draws.add(signature)
        old_seeds.add(cfg.seed)
        if tag not in cards:
            r = paired.c._assemble_matched_column_realization(cfg,
                paired.c.resolve_oracle_precision_policy("cpu-ci"),z_disorder_vector=z)
            p = r["micro"]
            edge = max(.04,.5*p["qp_gap_eV"]-2.5*(p["t_c_eV"]+p["t_v_eV"]))
            ceiling = edge-.5*abs(cfg.bias_V)-2.*TEMP*paired.c.KB_EV_PER_K
            if LEVELS[1]>=ceiling:
                raise ValueError("This shift changes the probe model")
            cards[tag] = dict(micro=p,gamma_lead_eV=r["gamma_lead_eV"],
                              scattering=r["scattering"],intrabranch_cutoff_eV=ceiling)
        for state,mu in zip(STATES,LEVELS):
            pair = key+"_"+state
            for parity,side in enumerate(SIDES):
                card = replace(cfg,fermi_energy_eV=mu,biplane_step_parity=parity)
                table.append(dict(id=pair+"_"+side, pair=pair, vector=key, partition=tag,
                    config=card.to_dict(),config_sha256=canonical_json_sha256(card.to_dict()),
                    position=i,level=state,primary=(j==0)))
    context = dict(plan=plan(),source=fingerprints(),wheel=w,predecessors=prior,
        historical_sha256=sha256_file(history),cards=cards,
        locked_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    digest = panel.write_panel(out,purpose="prospective_reservoir_shift",wheel=wheel,
                               rows=table,vectors=vectors,context=context)
    (out/"LOCK.sha256").write_text(digest+"  manifest.json\n",encoding="ascii",newline="\n")
    print(digest,len(table),context["locked_utc"],float(PRED),flush=True)


def verify_design(m,inputs):
    if (m["purpose"]!="prospective_reservoir_shift" or
        m["context"]["source"]!=fingerprints() or m["context"]["plan"]!=plan()
            or m["disorder_archive_sha256"]!=sha256_file(inputs/"normals.npz")):
        raise ValueError("Shift plan or source changed")
    table = m["cases"]
    if len(table)!=len(GROUPS)*N*4:
        raise ValueError("Incomplete design")
    with np.load(inputs/"normals.npz",allow_pickle=False) as z:
        if len(z.files)!=N*len(GROUPS):
            raise ValueError("Invalid archive")
        for j,i,key,tag,cfg in layout():
            np.testing.assert_array_equal(paired.standard_disorder(cfg),z[key])
            for v,(state,mu) in enumerate(zip(STATES,LEVELS)):
                for p,side in enumerate(SIDES):
                    r = table[4*(N*j+i)+2*v+p]
                    card = replace(cfg,fermi_energy_eV=mu,biplane_step_parity=p)
                    if (r["vector"]!=key or r["level"]!=state or r["partition"]!=tag
                        or r["pair"]!=key+"_"+state or r["id"]!=key+"_"+state+"_"+side
                        or r["position"]!=i or r["primary"]!=(j==0)
                        or r["config_sha256"]!=canonical_json_sha256(card.to_dict())
                        or r["config"]!=card.to_dict() or r["disorder_sha256"]!=paired.array_digest(z[key])):
                        raise ValueError("Unmatched configuration")


def one(key,rows,data):
    raw = {}
    old,new = [],[]
    for side in SIDES:
        ids = [key+"_"+state+"_"+side for state in STATES]
        lo,hi = (rows[x] for x in ids)
        if (any(lo[k]!=hi[k] for k in ("controls","micro","scattering","gamma_lead_eV",
                       "hamiltonian_sha256","matched_inputs_sha256","disorder_vector_sha256",
                       "current_probe_model","conductance_definition")) or
            lo["current_probe_model"]!="energy_resolved_dephasing"):
            raise ValueError("Shift changed the effective model")
        gate = thermal.extract(data,ids[0],lo,LEVELS[1]-LEVELS[0])
        a,b = lo["G_Q_G0"],hi["G_Q_G0"]
        if not (a>0. and b>0.):
            raise ArithmeticError("Undefined positive-signal ratio")
        old.append(a)
        new.append(b)
        deviation = abs(b-gate["shifted_G0"])
        raw[side] = dict(base=a,up=b,gain=b/a,normalized_gain=b/a/PRED,shape=gate,
            base_secant=lo["secant_G0"],up_secant=hi["secant_G0"],classical_base=lo["G_C_G0"],
            classical_up=hi["G_C_G0"],reweight_difference=deviation,reweight_relative=deviation/b,
            reweight_agrees=bool(deviation<=paired.GRID_ATOL_G0+paired.GRID_RTOL*b))
    logerr = np.log(np.array(new)/np.array(old)/PRED)
    change = float(logerr[1]-logerr[0])
    return dict(id=key,by_side=raw,contrast_before=old[1]/old[0],contrast_after=new[1]/new[0],
             log_change=change,max_abs_error=max(float(np.max(abs(logerr))),abs(change)),
             verified=all(x["reweight_agrees"] for x in raw.values()))


def summarize(batch,j):
    """All endpoints use the same resampled matched disorder vectors."""
    if len(batch)!=N:
        raise ValueError("Incomplete group")
    rng = np.random.Generator(np.random.PCG64(BOOT+j))
    index = rng.integers(0,N,size=(RESAMPLES,N))
    def ci(x):
        y = np.array(x)
        q = np.quantile(np.median(y[index],axis=1),[.025,.975])
        return dict(median=float(np.median(y)),lo=float(q[0]),hi=float(q[1]),max=float(np.max(y)))
    metrics = {k:ci([d[k] for d in batch]) for k in
                ("contrast_before","contrast_after","log_change","max_abs_error")}
    for side in SIDES:
        metrics[side] = {k:ci([d["by_side"][side][k] for d in batch]) for k in
                          ("base","up","gain","normalized_gain","reweight_relative")}
    counts = {}
    for state in STATES:
        q = np.array([[d["by_side"][s][state] for s in SIDES] for d in batch])
        stats = {}
        for fac in (0.,.1,1.,10.):
            f = fac*paired.G_FLOOR
            stats[str(fac)] = dict(floor_G0=f,at_or_below=(q<=f).sum(axis=0).tolist(),
                median_log_suppression=float(np.median(np.log(q[:,0]+f)-np.log(q[:,1]+f))))
        counts[state] = dict(sensitivity=stats,odd_lower=int(np.sum(q[:,1]<q[:,0])))
    valid = all(d["verified"] for d in batch)
    decision = bool(valid and metrics["max_abs_error"]["hi"]<=THRESH)
    return dict(n=N,metrics=metrics,counts=counts,reweights=valid,passes_numerical_test=decision)


def analyze(wheel,digest,inputs,lock,data,out):
    installed_wheel(wheel,digest)
    if sha256_file(inputs/"manifest.json")!=lock or (inputs/"LOCK.sha256").read_text().split()[0]!=lock:
        raise ValueError("Inconsistent lock")
    m,rows,ledger = results.read_pairs(inputs,data,require_wheel=digest)
    verify_design(m,inputs)
    groups = {}
    for j,tag in enumerate(GROUPS):
        batch,failed = [],{}
        for _,_,key,group,_ in layout():
            if group!=tag:
                continue
            if not all(ledger["pairs"][key+"_"+s]["complete"] for s in STATES):
                failed[key]="Missing or failed pair"
                continue
            try:
                batch.append(one(key,rows,data))
            except (ValueError,ArithmeticError,AssertionError) as e:
                failed[key]=str(e)[:350]
        result = summarize(batch,j) if not failed else None
        groups[tag] = dict(summary=result,errors=failed,observations=batch)
        print(tag,len(batch),len(failed),None if not result else result["passes_numerical_test"],
              None if not result else result["metrics"]["max_abs_error"])
    out.mkdir(exist_ok=False,parents=True)
    atomic_write_json(out/"ledger.json",ledger)
    atomic_write_json(out/"analysis.json",dict(plan=plan(),manifest=lock,source=fingerprints(),
                      ledger_sha256=sha256_file(out/"ledger.json"),groups=groups))
    if any(v["errors"] or not v["summary"]["reweights"] for v in groups.values()):
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(required=True,dest="method")
    s=sub.add_parser("seal")
    a=sub.add_parser("analyze")
    for cmd in (s,a):
        cmd.add_argument("wheel",type=Path)
        cmd.add_argument("digest")
    for k in ("history","previous","out"):
        s.add_argument(k,type=Path)
    a.add_argument("inputs",type=Path)
    a.add_argument("lock")
    a.add_argument("data",type=Path)
    a.add_argument("out",type=Path)
    args=vars(p.parse_args())
    globals()[args.pop("method")](**args)
