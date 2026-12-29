"""Independent perturbation theory at time-reversal invariant momenta of HgTe arrays.

Stencil eigenvalues place the shift and check the multiplet energy.
The multiplicity follows the selected point and band. The calculation
constructs an independent subspace and analytic Bloch derivatives.
The response is an expansion in fractional reciprocal lattice units.
"""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import scipy
from threadpoolctl import threadpool_limits
from layer_solve import LayerFactor

HERE=Path(__file__).resolve().parent
if (Path.cwd()/"benchmarks/release_26").is_dir():
    sys.path.insert(0,str(Path.cwd()/"benchmarks/release_26"))
from hgte_reference import generate,assemble,compare
from hgte_bloch import key
from kane3d.discovery.runner.portable import installed_wheel,atomic_write_json,sha256_file


def herm(a):
    return .5*(a+a.conj().T)


def subspace(h,f,columns,seed=12471):
    rng=np.random.default_rng(seed)
    v=rng.normal(size=(h.shape[0],columns))+1j*rng.normal(size=(h.shape[0],columns))
    q=np.linalg.qr(v)[0]
    history=[]
    for j in range(11):
        y=f.solve(q)
        # Two iterative improvements against the original sparse Hamiltonian.
        # The retained Bunch--Kaufman factors have no access to h.
        unrefined=float(np.linalg.norm(h@y-f.shift*y-q)/np.linalg.norm(q))
        for _ in range(2):
            y+=f.solve(q-(h@y-f.shift*y))
        err=float(np.linalg.norm(h@y-f.shift*y-q)/np.linalg.norm(q))
        q=np.linalg.qr(y)[0]
        e,z=np.linalg.eigh(herm(q.conj().T@(h@q)))
        q=q@z
        residual=float(np.max(np.linalg.norm(h@q-q*e[None,:],axis=0)))
        history.append(dict(iteration=j+1,relative_solve=err,unrefined=unrefined,residual_eV=residual,eigenvalues_eV=e.tolist()))
        if residual<=1.e-11:
            break
    if max(r["relative_solve"] for r in history)>1.e-6 or residual>1.e-11:
        raise ArithmeticError(("inverse iteration",history))
    return e,q,history


def response(h,f,u,energy,drive):
    # F=H-sigma. Solve Q(H-E)Q y=Q drive by projected corrections with F^{-1}.
    # The spectral projector commutes with H. Shift removal is verified by
    # substituting in the *unshifted* reduced-resolvent equation.
    def remove(x):
        return x-u@(u.conj().T@x)
    rhs=remove(drive)
    y=np.zeros_like(rhs)
    diff=rhs.copy()
    history=[]
    norm=max(1.e-14,float(np.linalg.norm(rhs)))
    for j in range(12):
        y=remove(y+f.solve(diff))
        diff=remove(rhs-(h@y-energy*y))
        rel=float(np.linalg.norm(diff)/norm)
        history.append(rel)
        if rel<2.e-10:
            break
    if rel>1.e-8 or np.linalg.norm(u.conj().T@y)>1.e-10*max(1.,np.linalg.norm(y)):
        raise ArithmeticError(("response",history))
    return y,history


def derivatives(model,k,u):
    first=np.zeros((3,*u.shape),complex)
    second=np.zeros((3,3,u.shape[1],u.shape[1]),complex)
    for r,hr in model._blocks.items():
        if not any(r):
            continue
        m=2j*np.pi*np.array(r)
        img=(hr@u)*np.exp(m@k)
        first+=m[:,None,None]*img[None,:,:]
        second+=np.outer(m,m)[:,:,None,None]*(u.conj().T@img)[None,None]
    tests=[]
    for direction in (np.array([1.,0.,0.]),np.array([0.,-1.,0.]),np.array([.53,-.31,.28])):
        step=1.e-4
        def act(d):
            return model.hamiltonian(np.array(k)+d*step*direction,sparse=True)@u
        plus,minus,mid=act(1),act(-1),act(0)
        a=(plus-minus)/(2*step)
        b=u.conj().T@(plus-2*mid+minus)/step**2
        l=np.einsum("i,ixy->xy",direction,first)
        q=np.einsum("i,j,ijxy->xy",direction,direction,second)
        tests.append([float(np.linalg.norm(a-l)/max(1.,np.linalg.norm(l))),
                      float(np.linalg.norm(b-q)/max(1.,np.linalg.norm(q)))])
    if np.max(tests)>1.e-6:
        raise ArithmeticError(("Bloch phase",tests))
    return first,second,tests


def tensors(h,f,u,energy,first,second):
    d=u.shape[1]
    linear=np.array([herm(u.conj().T@x) for x in first])
    resp,log=response(h,f,u,energy,np.hstack(list(first)))
    # H_eff = E*I + q_i A_i + q_i q_j B_ij. Sum over ordered pairs.
    flat=np.hstack(list(first)).conj().T@resp
    skew=float(np.max(abs(flat-flat.conj().T)))
    if skew>1.e-8:
        raise ArithmeticError(("reduced resolvent Hermiticity",skew))
    folded=flat.reshape(3,d,3,d).transpose(0,2,1,3)
    quad=.5*second-.5*(folded+folded.swapaxes(0,1))
    quad=.5*(quad+quad.swapaxes(2,3).conj())
    if np.max(abs(quad-quad.swapaxes(0,1)))>1e-12:
        raise ArithmeticError("Mixed derivative mismatch")
    return linear,quad,log,skew


def directional(linear,quad):
    d=len(linear[0])
    tr=np.trace(linear,axis1=1,axis2=2)/d
    avg=np.trace(quad,axis1=2,axis2=3).real/d
    gram=np.einsum("imn,jnm->ij",linear,linear).real/d
    anis=float(np.max(abs(quad-avg[:,:,None,None]*np.eye(d))))
    diag=dict(max_centroid_slope=float(np.max(abs(tr))),
              max_nonscalar_quadratic=anis,centroid_B=avg.tolist(),slope_gram=gram.tolist())
    if diag["max_centroid_slope"]>5.e-8 or (d==2 and anis>5.e-7):
        raise ArithmeticError(("time reversal",diag))
    axes=dict(x=[1,0,0],y=[0,-1,0],z=[0,0,1],xy=[-1,-1,0],xyz=[1,1,1])
    rows={}
    for name,n in axes.items():
        n=np.asarray(n,float)/np.linalg.norm(n)
        a=np.einsum("i,ixy->xy",n,linear)
        b=np.einsum("i,j,ijxy->xy",n,n,quad)
        slopes=np.linalg.eigvalsh(a)
        row=dict(axis=n.tolist(),slopes_eV=slopes.tolist(),
                 quadratic_eV=np.linalg.eigvalsh(b).tolist(),avg_eV=float(np.trace(b).real/d))
        if d==2 and slopes[-1]>1.e-10 and row["avg_eV"]<0.:
            q=-float(slopes[-1])/(2*row["avg_eV"])
            row.update(peak_distance=q,predicted_rise_eV=float(.5*q*slopes[-1]))
        rows[name]=row
    diag["directions"]=rows
    return diag


def one(label,point,band,path,axis,shift_u,trial,seed=12471):
    k={"M":[.5,.5,0.],"G":[0.,0.,0.]}[point]
    anchor=path/(key(label,k)+".json")
    d=json.loads(anchor.read_text(encoding="utf8"))
    if d["label"]!=label or d["k"]!=k or not d["passed"] or d["method"]!="stencil":
        raise ValueError("Wrong anchor")
    contract=d["contract"]
    for filename in ("hgte_reference.py","hgte_edges.py","hgte_bloch.py"):
        if contract["source"][filename] != trial["source"][filename]:
            raise ValueError("Different anchor source")
    if contract["wheel"] != trial["wheel"]:
        raise ValueError("Anchor and response must use the same wheel")
    if not all(d["checks"].values()):
        raise ValueError("Failed anchor diagnostics")
    val=band=="v"
    target=d["valence" if val else "conduction"]
    expected=d["occupied"]
    multiplicity=4 if val and point=="G" else 2
    sig=target+(1 if val else -1)*shift_u*1.e-6
    t=time.perf_counter()
    q,st=generate(label,k)
    model,h,arrays,stats=assemble(q,st,k)
    check=compare(model,h,st)
    plane=np.rint(40.*arrays["xyz_nm"][:,axis]/stats["lattice_A"]).astype(int)
    plane=np.repeat(plane%(4*stats["repeat"][axis]),10)
    if stats["occupied"]!=expected:
        raise ArithmeticError("Filling mismatch")
    print(label,point,band,len(plane),expected,"shift",sig,"factorizing",flush=True)
    f=LayerFactor(h,plane,sig)
    print("factorized",round(time.perf_counter()-t,2),f.stats,flush=True)
    if f.count!=expected:
        raise ArithmeticError(("Wrong count",expected,f.count))
    e,u,history=subspace(h,f,multiplicity,seed=seed)
    if np.ptp(e)>1.e-9 or np.max(abs(e-target))>5.e-7:
        raise ArithmeticError(("Stencil disagreement or wrong multiplet",target,e))
    energy=float(e.mean())
    first,second,tests=derivatives(model,k,u)
    linear,quad,log,skew=tensors(h,f,u,energy,first,second)
    summary=directional(linear,quad)
    data=dict(label=label,point=point,k=k,band=band,axis=axis,nominal_shift_u_eV=shift_u,
              anchor=anchor.name,anchor_sha256=sha256_file(anchor),stencil_eV=target,seed=seed,
              anchor_backend=contract["settings"]["backend"],
              iteration=history,eigenvalues_eV=e.tolist(),energy_eV=energy,multiplicity=multiplicity,
              geometry=stats,assembly=check,factor=f.stats,derivative_test=tests,
              response_history=log,reduced_skew=skew,
              first_real=linear.real.tolist(),first_imag=linear.imag.tolist(),
              second_real=quad.real.tolist(),second_imag=quad.imag.tolist(),summary=summary,
              seconds=float(time.perf_counter()-t),trial=trial)
    print("done",point,band,round(data["seconds"],2),energy,summary["directions"]["y"],flush=True)
    return data


def run(wheel,digest,anchors,out,labels,modes,axis=0,shift=10,seed=12471):
    if not np.isfinite(shift) or shift<=0:
        raise ValueError("A positive finite shift in microelectronvolts is required")
    versions=installed_wheel(wheel,digest)
    versions.pop("package_path")
    src=[Path(__file__),HERE/"layer_solve.py"]+[Path("benchmarks/release_26")/k for k in
                    ("hgte_reference.py","hgte_bloch.py","hgte_edges.py")]
    code={s.name:sha256_file(s) for s in src}
    trial=dict(wheel=versions,source=code,numpy=np.__version__,scipy=scipy.__version__)
    out.mkdir(exist_ok=True,parents=True)
    for mode in modes:
        point,band=mode
        for label in labels:
            dst=out/(label+"_"+mode+".json")
            if dst.exists():
                raise FileExistsError(dst)
            data=one(label,point,band,anchors,axis,shift,trial,seed)
            atomic_write_json(dst,data)
            gc.collect()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("anchors",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("labels",nargs="+",choices=["neck25","neck30"])
    p.add_argument("--modes",nargs="+",choices=["Mv","Gv","Gc"],default=["Mv"])
    p.add_argument("--axis",type=int,choices=range(3),default=0)
    p.add_argument("--shift",type=float,default=10.)
    p.add_argument("--seed",type=int,default=12471)
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
