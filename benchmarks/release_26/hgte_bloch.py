"""Off-axis band-edge validation for the HgTe array.

A k-line determines direct gaps along that line. The smallest conduction
energy minus the largest valence energy on a finite grid is an upper bound
on the fundamental gap (assuming correct band indices). Never promote a
sampled extremum to a global one without an independent convergence test.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.sparse import linalg as sla
from threadpoolctl import threadpool_limits

from hgte_edges import (DeviceUsage, atomic_write_json, certificate, device,
    find_qd_band_edges_stoichiometric, installed_wheel, sha256_file)
from hgte_reference import generate,assemble,compare,spectrum


CORNERS = dict(G=(0.,0.,0.),X=(.5,0.,0.),M=(.5,.5,0.),R=(.5,.5,.5))
BONDS = (("G","X"),("X","M"),("M","G"),("G","R"),("R","X"),("M","R"))
EXTRA = ((.37,.21,.08),(-.37,-.21,-.08),(.08,.37,.21),(.21,.08,.37))
LABELS = ("small","dot","shell","array","neck10","neck15","neck20","neck25","neck30")


def grid(kind):
    if kind=="corners":
        return list(CORNERS.values())
    if kind=="ref":
        return list(CORNERS.values())+[(.5,.25,0.),(.5,.5,.25),(.25,.25,.25),(.25,.25,0.),
                         (.5,.25,.25),(.0625,0.,0.),*EXTRA[:2]]
    if kind=="symmetry":
        return list(EXTRA)
    if kind=="anchor":
        return [(0.,0.,0.)]
    if kind=="axis":
        return [(float(u),0.,0.) for u in np.arange(1,16)/32. if u not in (.125,.25,.375)]
    if kind=="wedge":
        return [tuple(u) for u in itertools.combinations_with_replacement(np.arange(4,-1,-1)/8.,3)]
    if kind=="path":
        points = []
        for l,r in BONDS:
            a,b = np.array(CORNERS[l]),np.array(CORNERS[r])
            for s in np.arange(9)/8.:
                k = tuple(float(x) for x in a+s*(b-a))
                if k not in points:
                    points.append(k)
        return points+list(EXTRA)
    raise ValueError("Unknown path")


def trim(k):
    return all(abs(2*x-round(2*x))<1.e-14 for x in k)


def key(label,k):
    return label+"_"+"_".join(f"{x:.7g}" for x in k)


def stencil(label,k,cp,settings):
    q,st = generate(label,k)
    with DeviceUsage(cp) as timer:
        row = find_qd_band_edges_stoichiometric(st,**settings)
    v,h = [row.pop(side+"_result") for side in ("vbm","cbm")]
    cert = [certificate(v,st,"both" if v is h else "valence",settings["backend"])]
    if v is not h:
        cert.append(certificate(h,st,"conduction",settings["backend"]))
    tests = dict(complete=all(row[j] for j in ("converged","interband_verified","window_certified")),
              residual=max(x for j in cert for x in j["cpu_residuals_eV"])<=1.e-6
                       and row["max_residual_eV"]<=1.e-6,
              orthogonality=max(z["orthogonality"] for z in cert)<1.e-7,
              tr=all(bool(r.is_trim_k_point)==trim(k) for r in (v,h)),
              kramers=not trim(k) or row["kramers_eV"]<1.e-5,
              character=row["vbm_character"]["anion_p"]>.5 and row["vbm_character"]["cation_s"]<.25
                     and row["cbm_character"]["cation_s"]>.25)
    return dict(method="stencil",result=row,certificates=cert,cost=timer.summary(),
              active_atoms=st.n_active_atoms,active_dofs=st.n_active_dofs,slots=st.n_atoms,
              occupied=row["n_occ_stoichiometric"],valence=row["vbm_eV"],conduction=row["cbm_eV"],
              gap=row["gap_eV"],checks=tests,passed=all(tests.values()))


def inertia(h,expected,shift=0.):
    """Numerical inertia at E=shift. Fail if symmetric pivot order is lost.

    With no pivot interchange, P(H-shift)P^T=L U and Hermiticity imply
    U=D L^H. By congruence, the negative count equals that of D.
    Report factor and inverse residuals. This is a floating-point diagnostic.
    """
    a = h.tocsc(copy=True)
    if shift:
        a.setdiag(a.diagonal()-shift)
    a.sort_indices()
    fac = sla.splu(a,diag_pivot_thresh=0.,permc_spec="MMD_AT_PLUS_A",
                   options=dict(SymmetricMode=True,Equil=False,IterRefine="NOREFINE"))
    if not np.array_equal(fac.perm_c,fac.perm_r):
        raise ArithmeticError("LU interchanged pivots")
    l,u = fac.L,fac.U
    d = u.diagonal()
    min_pivot = float(np.min(abs(d.real)))
    imag = float(np.max(abs(d.imag)/np.maximum(abs(d.real),1.e-14)))
    neg = int((d.real<0).sum())
    residuals,asym,inv = [],[],[]
    rr = np.random.default_rng(2648500)
    order = np.argsort(fac.perm_r)
    for _ in range(4):
        v = rr.standard_normal(a.shape[0])+1j*rr.standard_normal(a.shape[0])
        lhs = (a@v)[order]
        lu = u@v[order]
        sym = d.real*(l.conjugate().transpose()@v[order])
        residuals.append(float(np.linalg.norm(l@lu-lhs)/np.linalg.norm(lhs)))
        asym.append(float(np.linalg.norm(sym-lu)/np.linalg.norm(lu)))
        inv.append(float(np.linalg.norm(a@fac.solve(v)-v)/np.linalg.norm(v)))
    checks = dict(count=neg==expected,pivots=min_pivot>1.e-9,real=imag<1.e-7,
                  residual=max(residuals)<1.e-8,symmetric=max(asym)<1.e-8,inverse=max(inv)<1.e-8)
    return dict(shift_eV=shift,nneg=neg,expected=expected,min_abs_pivot=min_pivot,max_relative_imag=imag,
              residual=residuals,symmetry=asym,inverse=inv,nnz_l=l.nnz,nnz_u=u.nnz,
              passed=all(checks.values()),checks=checks)


def csr(label,k,mode):
    q,st = generate(label,k)
    model,h,arrays,spec = assemble(q,st,k)
    check = compare(model,h,st)
    count = spec["occupied"]
    tests = dict(action=max(check["action"])<1.e-12,hermitian=check["hermiticity"]<1.e-13)
    data = dict(geometry=spec,operator=check,active_atoms=spec["active_atoms"],
                 active_dofs=h.shape[0],occupied=count,method=mode)
    if mode in ("inertia","both"):
        diag = inertia(h,count)
        tests["inertia"] = diag["passed"]
        data.update(inertia=diag)
    if mode in ("sparse","both"):
        # Place the shift closer to the observed middle of the gap. Keep
        # the sign test at zero consistent with the independent inertia.
        vals,vectors,res = spectrum(h,"shift",-.032 if label=="neck30" else -.010,24)
        n = np.searchsorted(vals,0.)
        if n<2 or len(vals)-n<2:
            raise ArithmeticError("Missing one side of the gap")
        v,h0 = vals[n-1:n+1]
        tests.update(residual=max(res)<1.e-8,
               kramers=not trim(k) or max(v-vals[n-2],vals[n+1]-h0)<1.e-7)
        data.update(spectrum=vals,residuals=res,valence=v,conduction=h0,gap=h0-v,
                    local_occupation=int(n))
    return dict(**data,checks=tests,passed=all(tests.values()))


def run(wheel,digest,out,tier,labels,*,mode="stencil",path="ref",size=14,outer=7):
    w = installed_wheel(wheel,digest)
    w.pop("package_path")
    cp,hw = device(tier)
    if cp and mode!="stencil":
        raise ValueError("CPU-only reference")
    settings = dict(backend="gpu" if cp else "cpu",dtype="c128",ritz_dtype="c128",
                  subspace_dim=size,max_outer_iters=outer,tol=1.e-6,kramers_tol=1.e-5,
                  kpm_moments=512,kpm_random=4,compute_dipoles=True,compute_ipr=True,seed=1729)
    code = {p:sha256_file(Path(__file__).with_name(p)) for p in
             ("hgte_bloch.py","hgte_reference.py","hgte_edges.py")}
    contract = dict(wheel=w,device=hw,tier=tier,settings=settings,source=code,
                 python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,mode=mode)
    out.mkdir(exist_ok=True,parents=True)
    index = {}
    for k in grid(path):
        for label in labels:
            name = key(label,k)
            dst = out/(name+".json")
            if dst.exists():
                row = json.loads(dst.read_text(encoding="utf8"))
                if row["contract"]!=contract or row["k"]!=list(k) or row["label"]!=label:
                    raise ValueError("Incompatible point")
            else:
                t = time.perf_counter()
                try:
                    result = stencil(label,k,cp,settings) if mode=="stencil" else csr(label,k,mode)
                except (ValueError,RuntimeError,ArithmeticError,AssertionError) as exc:
                    result = dict(error=type(exc).__name__,message=str(exc)[:500],passed=False)
                row = dict(contract=contract,k=k,label=label,seconds=time.perf_counter()-t,**result)
                row = json.loads(json.dumps(row,allow_nan=False,default=lambda x:x.tolist()))
                atomic_write_json(dst,row)
            index[name] = dict(passed=row["passed"],sha256=sha256_file(dst))
            print(name,row.get("gap"),row.get("checks",row.get("message")),
                  round(row["seconds"],3),flush=True)
            gc.collect()
            if cp:
                cp.get_default_memory_pool().free_all_blocks()
    atomic_write_json(out/("done_"+path+".json"),dict(contract=contract,index=index))
    if not all(r["passed"] for r in index.values()):
        raise SystemExit(2)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("out",type=Path)
    p.add_argument("tier")
    p.add_argument("labels",nargs="+",choices=LABELS)
    p.add_argument("--mode",choices=["inertia","both","sparse","stencil"],default="stencil")
    p.add_argument("--path",choices=["corners","anchor","symmetry","wedge","axis","path","ref"],default="ref")
    p.add_argument("--size",type=int,default=14)
    p.add_argument("--outer",type=int,default=7)
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
