"""Reduce locked bias runs. Validate every saved quadrature and fixed-profile control.

Run the fold command on each source machine so the original arrays need not
cross the network for the in-session comparison. Keep both raw archives.
Endpoint at +40 mV comes from the original paired experiment. This
exploratory study cannot change that result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator, PPoly
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

import panel_results as pr
from column_panel import read, sha256_file, canonical_json_sha256, installed_wheel, a

G0 = 2.*1.602176634e-19**2/6.62607015e-34
KB = 1.380649e-23/1.602176634e-19
AUDIT = ("G_Q_G0","secant_G0","current_A","signed_J_Q_A_cm2","max_final_relative_grid_drift",
         "hamiltonian_sha256","matched_inputs_sha256","disorder_vector_sha256")


def require(ok,what):
    if not ok:
        raise ValueError(what)


def archive(out,data):
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf8") as f:
        json.dump(data,f,allow_nan=False,indent=2)
    print(sha256_file(out),out,flush=True)


def check_lock(panel,lock):
    p=panel/"manifest.json"
    m=read(p)
    require(sha256_file(p)==lock and sha256_file(panel/"normals.npz")==m["disorder_archive_sha256"],
            "Corrupt input directory")
    return m


def integrate(e,w,t,cfg,bias):
    kt=KB*cfg["temperature_K"]
    x=(e-cfg["fermi_energy_eV"])/kt
    b=.5*abs(bias)/kt
    u=np.exp(-np.abs(x))
    d=(w*t)@(u/(kt*(1.+u)**2))
    # Stable product of Fermi factors, also used for reverse bias.
    if b:
        kernel=np.exp(-np.logaddexp(0.,x-b)-np.logaddexp(0.,-x-b))*(-np.expm1(-2.*b))/abs(bias)
        q=(w*t)@kernel
    else:
        q=d
    return float(d),float(q),float(G0*bias*q)


def one(path,case,m,lock,z,forward_voltages=()):
    key=case["id"]
    row,receipt=pr.validate_record(path,case,m,lock,z)
    data=dict(id=key,ledger=receipt,path_sha256=sha256_file(path))
    if row is None:
        return data
    cfg=case["config"]
    area=(row["micro"]["pitch_nm"]*1.e-7)**2*cfg["nx"]*cfg["ny"]
    require(canonical_json_sha256(cfg)==case["config_sha256"] and area>0.,key)
    expected=[row[k] for k in AUDIT[:4]]
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as f:
        e,w,t=(f[k] for k in ("energy_eV","weights_eV","transmission"))
    require(np.all(t>=0.) and len(e)>0,key)
    d,q,i=integrate(e,w,t,cfg,cfg["bias_V"])
    calc=np.array([d,q,i,i/area])
    np.testing.assert_allclose(calc,expected,rtol=2.e-9,atol=1.e-28,err_msg=key)
    if cfg["bias_V"]==0.:
        require(row["current_A"]==0. and row["signed_J_Q_A_cm2"]==0.,key)
    frozen={str(mv):integrate(e,w,t,cfg,mv/1000.)[2]/area for mv in forward_voltages}
    check=float(np.max(abs(calc-expected)/(1.e-28+np.abs(expected))))
    data.update({k:row[k] for k in AUDIT},independent_relative=check,area=area,
                nodes=len(e),frozen_density=frozen)
    return data


def fold(wheel,digest,panel,lock,data,which,out):
    meta=check_lock(panel,lock)
    verified=installed_wheel(wheel,digest)
    verified.pop("package_path")
    require(meta["wheel_sha256"]==digest and which in ("fold0","fold1"),"Wrong source wheel")
    cases=[r for r in meta["cases"] if r["partition"]==which]
    require(len(cases)==len({r["id"] for r in cases})==352,"Wrong case count")
    records={}
    with np.load(panel/"normals.npz",allow_pickle=False) as ar:
        for case in cases:
            key=case["id"]
            path=data/(key+".json")
            if not path.is_file():
                records[key]=dict(ledger=dict(state="missing"))
                continue
            records[key]=one(path,case,meta,lock,ar[case["vector"]])
    bad=[k for k,r in records.items() if r["ledger"]["state"]!="passed"]
    info=dict(script=sha256_file(__file__),checker=sha256_file(Path(pr.__file__)),wheel=verified,
              manifest=lock,which=which,records=records,bad=bad)
    archive(out,info)
    print(len(records),len(bad),bad[:8],sum(x.get("nodes",0) for x in records.values()))
    if bad:
        raise SystemExit(2)

def polynomial(coeff,x):
    return PPoly(np.array(coeff,copy=True),np.array(x,copy=True),extrapolate=False)


def contacts(curve,R,fill,vapp=.04):
    """All supported DC solutions. Check roots two ways, including turning points."""
    validate = np.allclose([curve.x[0],curve.x[-1]],[0.,vapp],rtol=0.,atol=1.e-14)
    require(validate and 0.<fill<=1. and R>=0.,"Contact domain")
    load=polynomial(curve.c*R*fill,curve.x)
    load.c[-2]+=1.
    load.c[-1]+=load.x[:-1]-vapp
    # Tangencies can be missed by a pure sign-change test. Split at each
    # real stationary point, keep endpoint roots, and cross-check PPoly.
    def distinct(x):
        values=[]
        for a0 in sorted(x):
            if -1.e-14<=a0<=vapp+1.e-14 and (not values or a0-values[-1]>1.e-10):
                values.append(float(min(vapp,max(0.,a0))))
        return values
    turns=load.derivative().roots(extrapolate=False)
    knots=distinct([0.,*turns,*load.x,vapp])
    roots=[u for u in knots if abs(load(u))<=1.e-13]
    for a0,b0 in zip(knots,knots[1:]):
        if load(a0)*load(b0)<0.:
            roots.append(brentq(load,a0,b0,xtol=1.e-15,rtol=1.e-14))
    roots=distinct(roots)
    second=distinct(load.roots(extrapolate=False))
    # An exact endpoint may round just outside the final interval.
    second=distinct([*second,*(u for u in (0.,vapp) if abs(load(u))<=1.e-13)])
    require(roots and len(second)==len(roots) and
            np.allclose(second,roots,atol=2.e-10,rtol=0.),"Unresolved contact roots")
    result=[]
    for u in roots:
        j=float(fill*curve(u))
        slope=float(load.derivative()(u))
        residual=abs(u+R*j-vapp)
        require(residual<=1.e-11 and j>=0. and np.isfinite([j,slope]).all(),"Unphysical solution")
        result.append(dict(v_internal=u,j=j,residual_V=residual,load_slope=slope,
                           increasing_load=slope>0.))
    return result


def verify_contacts():
    x=np.array([0.,.005,.01,.02,.03,.035,.04])
    for a0 in (.0001,.21,1.8,40.):
        c=PchipInterpolator(x,a0*x,extrapolate=False)
        for r in (0.,.05,.2,1.,5.,10.,50.):
            for fraction in (.55,1.):
                root,=contacts(c,r,fraction)
                np.testing.assert_allclose(root["v_internal"],.04/(1.+a0*r*fraction),rtol=2.e-11)
    # Construct a positive-on-grid response with three DC roots.
    c=PchipInterpolator(x,[0.,.01,.06,.005,.003,.02,.004],extrapolate=False)
    three=contacts(c,1.,1.)
    require(len(three)==3 and [q["increasing_load"] for q in three]==[True,False,True],
            "Incorrect branch selection")
    return dict(linear=56,turning_point_examples=three)


def size_stats(x):
    return dict(zip(("min","median","max"),np.quantile(x,[0.,.5,1.]).tolist()))


def characteristics(data,ctx):
    fitting=ctx["fit_mV"]
    test=ctx["withheld_mV"]
    curve=PchipInterpolator(np.array(fitting,dtype=float)/1000.,
                            [data[m]["signed_J_Q_A_cm2"] for m in fitting],extrapolate=False)
    direct={m:data[m]["signed_J_Q_A_cm2"] for m in sorted(data)}
    require(direct[0]==0. and all(direct[k]*k>0. for k in direct if k),"Sign reversal")
    miss=[]
    for mv in test:
        pred=float(curve(mv/1000.))
        err=abs(pred/direct[mv]-1.)
        miss.append(dict(mV=mv,observed=direct[mv],predicted=pred,relative=err,passed=err<=.10))
    fwd=[m for m in direct if m>=0]
    negative=[[u,v,direct[u],direct[v]] for u,v in zip(fwd,fwd[1:]) if direct[v]<direct[u]]
    frozen=data[40]["frozen_density"]
    return curve,dict(current=direct,held_out=miss,negative_steps=negative,
                      reverse_over_forward=abs(direct[-40]/direct[40]),
                      min_forward_20to40=min(direct[k] for k in fwd if k>=20),
                      max_forward=max(direct[k] for k in fwd),frozen_density=frozen,
                      frozen_over_rebuilt={str(k):frozen[str(k)]/direct[k] for k in direct if k},
                      slope_at_zero=float(curve.derivative()(0.)),
                      analytic_zero=data[0]["G_Q_G0"]*G0/data[0]["area"])


def mix(curves,terms):
    x=curves[0].x
    require(all(np.array_equal(c.x,x) for c in curves) and len(terms)==len(curves)
            and min(terms)>=0 and np.isclose(sum(terms),1.),"Invalid mixture")
    return polynomial(sum(c.c*f for c,f in zip(curves,terms)),x)


def contacts_for_model(curves,ctx):
    even,odd=[mix(part,[1./len(part)]*len(part)) for part in curves]
    circuits=[]
    for alpha in ctx["contamination"]:
        q=mix([even,odd],[alpha,1.-alpha])
        for R in ctx["series_R_ohm_cm2"]:
            for fill in ctx["fill"]:
                x,y=[contacts(c,R,fill) for c in (even,q)]
                ratio=x[0]["j"]/y[0]["j"] if len(x)==len(y)==1 else None
                circuits.append(dict(contamination=alpha,R=R,fill=fill,reference=x,
                                     mixed=y,unique_ratio=ratio))
    return circuits

def combine(parent,parent_lock,original,analysis,analysis_lock,panel,lock,
            fold0,sha0,fold1,sha1,out):
    p=check_lock(parent,parent_lock)
    audit=read(analysis/"analysis.json")
    require(sha256_file(analysis/"analysis.json")==analysis_lock and audit["complete"] and
            audit["manifest_sha256"]==parent_lock and
            sha256_file(analysis/"ledger.json")==audit["ledger_sha256"], "Primary report changed")
    ledger=read(analysis/"ledger.json")["cases"]
    meta=check_lock(panel,lock)
    ctx=meta["context"]
    require(ctx["parent_lock"]==parent_lock and ctx["parent_wheel"]==p["wheel_sha256"]
            and ctx["script"]==sha256_file(Path(__file__).with_name("bias_panel.py")),
            "Parent or bias code changed")
    parents={r["id"]:r for r in p["cases"] if r["primary"]}
    require(len(parents)==64,"Incomplete baseline")
    contents={}
    for name,path,sha in (("fold0",fold0,sha0),("fold1",fold1,sha1)):
        info=read(path)
        keys={j["id"] for j in meta["cases"] if j["partition"]==name}
        require(sha256_file(path)==sha and info["manifest"]==lock and
                info["script"]==sha256_file(__file__) and
                info["checker"]==sha256_file(Path(pr.__file__)) and
                info["wheel"]["sha256"]==meta["wheel_sha256"] and info["which"]==name and
                set(info["records"])==keys and not contents.keys()&keys,"Wrong reduced data")
        contents.update(info["records"])
    data={k:{} for k in parents}
    mvset=sorted(set(ctx["fit_mV"]+ctx["withheld_mV"]+ctx["endpoints_mV"]))
    for j in meta["cases"]:
        k,mv=j["parent"],j["millivolts"]
        z=parents[k]
        require(j["id"]==f"{k}_v{mv:03d}" and j["disorder_sha256"]==z["disorder_sha256"] and
                j["pair"]==z["pair"] and j["config"]==dict(z["config"],bias_V=mv/1000.) and
                j["controls"]==z["controls"] and mv not in data[k] and mv!=40, "Unmatched pair")
        data[k][mv]=contents[j["id"]]
    with np.load(parent/"normals.npz",allow_pickle=False) as ar:
        for k,j in parents.items():
            data[k][40]=one(original/(k+".json"),j,p,parent_lock,ar[j["vector"]],mvset)
            require(ledger[k]["record_sha256"]==data[k][40]["path_sha256"] and
                    sorted(data[k])==mvset,"Incomplete voltage set")
    bad=[(k,v,r["ledger"]["state"]) for k,curve in data.items() for v,r in curve.items()
         if r["ledger"]["state"]!="passed"]
    report=dict(parent=parent_lock,primary=analysis_lock,manifest=lock,folds=[sha0,sha1],
                script=sha256_file(__file__),context=ctx,failed=bad,verified_contacts=verify_contacts(),
                baseline={k:j[40] for k,j in data.items()})
    if bad:
        archive(out,report)
        print("Numerical failures",len(bad),bad[:5])
        raise SystemExit(2)
    checks={}
    curves=[[],[]]
    for k,vals in data.items():
        parity=parents[k]["config"]["biplane_step_parity"]
        require(all(z["area"]==vals[40]["area"] and
                    z["disorder_vector_sha256"]==parents[k]["disorder_sha256"] for z in vals.values()),
                "Changed column footprint or disorder")
        c0,checks[k]=characteristics(vals,ctx)
        curves[parity].append(c0)
    withheld=[dict(parent=k,**e) for k,r in checks.items() for e in r["held_out"]]
    require(len(withheld)==256,"Wrong withheld count")
    violations=[r for r in withheld if not r["passed"]]
    summary=dict(max_rel=max(r["relative"] for r in withheld),violations=len(violations),
                 interpolation_passed=not violations,negative_steps=sum(len(r["negative_steps"])
                 for r in checks.values()), max_node_reintegration=max(x["independent_relative"]
                 for vals in data.values() for x in vals.values()),
                 column_nodes=sum(x["nodes"] for vals in data.values() for x in vals.values()))
    for par in ("even","odd"):
        sub=[r for k,r in checks.items() if k.endswith("_"+par)]
        require(len(sub)==32,"Wrong parity count")
        summary[par]=dict(negative_columns=sum(bool(r["negative_steps"]) for r in sub),
                         min_20_to_40=min(r["min_forward_20to40"] for r in sub),
                         max_0_to_40=max(r["max_forward"] for r in sub),
                         reverse_over_forward=size_stats([r["reverse_over_forward"] for r in sub]),
                         held_out=size_stats([v["relative"] for r in sub for v in r["held_out"]]),
                         mean_curve={str(mv):float(np.mean([r["current"][mv] for r in sub])) for mv in mvset},
                         frozen_over_rebuilt={str(mv):size_stats([r["frozen_over_rebuilt"][str(mv)]
                                              for r in sub]) for mv in mvset if mv})
    summary.update(even_node_bound=summary["even"]["min_20_to_40"]>=.0004/.55,
                   odd_node_bound=summary["odd"]["max_0_to_40"]<=2.3796401594908357e-5)
    circuits=contacts_for_model(curves,ctx)
    summary["multiple_contact_solutions"]=sum(r["unique_ratio"] is None for r in circuits)
    report.update(summary=summary,checks=checks,withheld_violations=violations,circuits=circuits,
                  circuits_status="conditional fit" if not violations else
                  "exploratory interpolation failed the locked accuracy criterion, no validation claim")
    archive(out,report)
    print(len(withheld),len(violations),summary["negative_steps"],summary["max_rel"])
    print(summary["even_node_bound"],summary["odd_node_bound"],summary["multiple_contact_solutions"])
    if violations:
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    modes=p.add_subparsers(dest="task",required=True)
    for op,params in (("fold",("wheel","digest","panel","lock","data","which","out")),
                      ("combine",("parent","parent_lock","original","analysis","analysis_lock",
                                  "panel","lock","fold0","sha0","fold1","sha1","out"))):
        arg=modes.add_parser(op)
        for key in params:
            arg.add_argument(key,type=str if key.endswith("lock") or key in ("digest","which","sha0","sha1")
                             else Path)
    args=vars(p.parse_args())
    fn={"fold":fold,"combine":combine}[args.pop("task")]
    with threadpool_limits(limits=1):
        fn(**args)
