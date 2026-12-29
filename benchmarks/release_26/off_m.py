"""Record the k·p prediction, then test it with integer counts and the GPU stencil.

This is a targeted follow-up to the line scan. "Peak radius" means the
extremum of a quadratic model on a specified ray, not a global fit.
"""
from __future__ import annotations
import argparse
import datetime as dt
import gc
import json
from pathlib import Path
import time
import numpy as np
import scipy
from threadpoolctl import threadpool_limits
from bloch_response import (HERE,installed_wheel,atomic_write_json,sha256_file,
                            generate,assemble,compare,subspace,LayerFactor)
from hgte_bloch import device,stencil

LABELS = ("neck25","neck30")


def require(cond,reason):
    if not cond:
        raise ValueError(reason)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def origin():
    prog=Path("benchmarks/release_26")
    names=[prog/(s+".py") for s in ["hgte_bloch","hgte_edges","hgte_reference"]]
    names.extend([HERE/(s+".py") for s in ["bloch_response","layer_solve","off_m"]])
    return {p.name:sha256_file(p) for p in names}


def predict(label,file):
    d=read(file)
    require(d["label"]==label and d["point"]=="M" and d["band"]=="v" and d["multiplicity"]==2,file)
    a=np.array(d["first_real"])+1j*np.array(d["first_imag"])
    b=np.array(d["second_real"])+1j*np.array(d["second_imag"])
    y=d["summary"]["directions"]["y"]
    star=y["peak_distance"]
    e=d["energy_eV"]
    specs=[("Y",np.array([0.,-1.,0.]),(.5,1.,1.5)),
           ("D",np.array([-1.,-1.,0.])/np.sqrt(2.),(.5,1.,1.5)),
           ("I",np.array([-np.sin(np.pi/8),-np.cos(np.pi/8),0.]),(1.,)),
           ("Z",np.array([0.,0.,1.]),(1.,)),
           ("T",np.array([0.,1.,0.]),(1.,))]
    for axis,direction,radii in specs:
        for scale in radii:
            delta=star*scale*direction
            k=np.array(d["k"])+delta
            lin=np.einsum("i,ijk->jk",delta,a)
            quad=np.einsum("i,j,ijkl->kl",delta,delta,b)
            shifts=np.linalg.eigvalsh(lin+quad)
            yield dict(label=label,axis=axis,scale=scale,name=f"{label}_{axis}_{int(scale*10):02d}",
                       primary=(axis in ("Y","D","I") and scale==1.),radius=star*scale,
                       delta=delta.tolist(),k=k.tolist(),origin_eV=e,
                       predicted_eV=(shifts+e).tolist(),rise_eV=float(shifts[-1]),
                       predicted_splitting_eV=float(np.ptp(shifts)),
                       expected_occupation=d["geometry"]["occupied"])


def lock(plan,inputs,w):
    require(not plan.exists(),"Existing plan")
    files={label:inputs/(label+"_Mv.json") for label in LABELS}
    entries=[r for label,p in files.items() for r in predict(label,p)]
    for label,p in files.items():
        d=read(p)
        require(d["trial"]["wheel"]["sha256"]==w["sha256"],p)
        require(all(origin()[k]==v for k,v in d["trial"]["source"].items()),"Changed response")
    require(len(entries)==18 and len(set(x["name"] for x in entries))==18,"Cases")
    protocol=dict(
        question="Does the M-point doublet split and raise the upper edge at the local predicted displacement?",
        context="Exploratory mechanism after observing a shift on a coarser k line. No search for the global maximum.",
        coordinates="q is in units of the reciprocal conventional supercell side 2 pi / a_SL.",
        expansion="P H_i P, then 0.5 P H_ij P - sym P H_i Q (Q(H-E)Q)^-1 Q H_j P",
        design="Take the positive extremum of the expansion on the -y ray. Use that radius for all other rays.",
        rays="Y along -y, D along (-1,-1,0), I halfway between Y and D. T is time reversed Y modulo a reciprocal vector. Z along +z.",
        primary="Six Y,D,I points at the predicted radius. All upper levels rise, and each rise differs from the prediction by <=5 microelectronvolts.",
        absolute_tolerance_eV=5.e-6,control_tol_eV=1.e-6,
        control="Time reversal at T and Y within 1 microelectronvolt, splitting below 1 microelectronvolt at Z. Record these separately.",
        bracket="Two eigenvalues between two inertia shifts. Count equals Nocc at upper shift, Nocc-2 at lower shift. Maximum residual <1e-10 eV.",
        secondary="Report all paired splittings and offsets at 0.5 and 1.5 radii, including deviations. Higher orders may matter.",
        gpu="Independent GPU ChebFD estimate compared to CPU for both members at <=1 microelectronvolt per level.",
        count_guard_eV=3.e-5,missing="Report incomplete on any missing member. No fitting or replacement.")
    x=dict(protocol=protocol,sources=origin(),wheel=w,
           response={p.name:sha256_file(p) for p in files.values()},cases=entries,
           locked_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    plan.parent.mkdir(exist_ok=True,parents=True)
    atomic_write_json(plan,x)
    print(len(entries),sha256_file(plan),x["locked_utc"])
    for r in entries:
        if r["primary"]:
            print(r["name"],r["k"],r["rise_eV"])


def cpu(row,guard):
    k=row["k"]
    q,st=generate(row["label"],k)
    model,h,arrays,stats=assemble(q,st,k)
    check=compare(model,h,st)
    require(stats["occupied"]==row["expected_occupation"],"Filling")
    eig=row["predicted_eV"]
    def factor(axis,shift):
        planes=np.rint(40.*arrays["xyz_nm"][:,axis]/stats["lattice_A"]).astype(int)
        plane=np.repeat(planes%(4*stats["repeat"][axis]),10)
        return LayerFactor(h,plane,shift)
    a=factor(1,eig[1]+guard)
    energy,u,history=subspace(h,a,2,seed=6148402)
    upper=a.stats
    del a,u
    gc.collect()
    b=factor(2,eig[0]-guard)
    lower=b.stats
    checks=dict(upper=upper["occupation"]==stats["occupied"],lower=lower["occupation"]==stats["occupied"]-2,
                inside=bool(lower["shift_eV"]<min(energy)<=max(energy)<upper["shift_eV"]),
                residual=history[-1]["residual_eV"]<1.e-10)
    return dict(energy=energy.tolist(),geometry=stats,assembly=check,upper=upper,lower=lower,
                history=history,checks=checks,passed=all(checks.values()))


def run(method,wheel,digest,plan,folder,sha=None,tier=None):
    w=installed_wheel(wheel,digest)
    w.pop("package_path")
    if method=="lock":
        return lock(plan,folder,w)
    require(sha256_file(plan)==sha,"Unexpected plan")
    design=read(plan)
    require(design["sources"]==origin() and design["wheel"]["sha256"]==digest,"Code or wheel mismatch")
    info=dict(wheel=w,sha256=sha,method=method,sources=origin(),numpy=np.__version__,scipy=scipy.__version__)
    if method=="gpu":
        cp,hw=device(tier)
        require(cp is not None,"Device required")
        cfg=dict(backend="gpu",dtype="c128",ritz_dtype="c128",subspace_dim=14,max_outer_iters=7,
                 tol=1.e-6,kramers_tol=1.e-5,kpm_moments=512,kpm_random=4,compute_dipoles=True,
                 compute_ipr=True,seed=1729)
        info.update(device=hw,settings=cfg)
    folder.mkdir(parents=True,exist_ok=True)
    tests={}
    for row in sorted(design["cases"],key=lambda r:not r["primary"]):
        file=folder/(row["name"]+".json")
        if file.exists():
            data=read(file)
            require(data["case"]==row and data["contract"]==info,"Incompatible restart")
        else:
            start=time.perf_counter()
            try:
                if method=="gpu":
                    detail=stencil(row["label"],row["k"],cp,cfg)
                    levels=sorted(x for block in detail["certificates"] if block["side"] in ("both","valence")
                                  for x in block["energies_eV"] if x<=detail["valence"]+1.e-7)
                    require(len(levels)>=2,"Incomplete valence pair")
                    detail.update(energy=levels[-2:])
                else:
                    detail=cpu(row,design["protocol"]["count_guard_eV"])
            except (AssertionError,ValueError,ArithmeticError,RuntimeError) as e:
                detail=dict(error=type(e).__name__+": "+str(e)[:900],passed=False)
            data=dict(case=row,contract=info,seconds=time.perf_counter()-start,**detail)
            atomic_write_json(file,data)
            gc.collect()
            if method=="gpu":
                cp.get_default_memory_pool().free_all_blocks()
        tests[row["name"]]=data["passed"]
        print(row["name"],data["passed"],round(data["seconds"],2),
              (round(1.e6*(data["energy"][-1]-row["origin_eV"]),6) if "energy" in data
               else data.get("error","")[:160]),flush=True)
    if not all(tests.values()):
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("method",choices=["lock","cpu","gpu"])
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("plan",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--sha")
    p.add_argument("--tier")
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
