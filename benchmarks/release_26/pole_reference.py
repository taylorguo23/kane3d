"""Independent thermal integral for intact coherent columns.

For the wide-band two-terminal model without fictitious reservoirs the
retarded operator is affine in energy. Move the integral up in the complex
plane by less than pi kT, adding crossed advanced poles explicitly. This
check does not use real-axis mesh discovery or replace recorded failures.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy import linalg, special
from threadpoolctl import threadpool_limits

from column_panel import (a, c, read, installed_wheel, sha256_file, ColumnDisorderConfig,
                          ValleyControls, canonical_json_sha256)
from kane3d.discovery.oracle.reciprocal import ReciprocalColumn
from kane3d.discovery.runner.portable import atomic_write_json


@dataclass
class Sector:
    poles: np.ndarray
    matrix_elements: np.ndarray
    upper_residues: np.ndarray
    diagonal_areas: np.ndarray
    diagnostics: dict

    def analytic(self,z):
        """Analytic continuation of sum over the squared channel amplitudes."""
        # The absolute square of a resolvent at complex energy would be wrong.
        chunks=[]
        for i in range(0,len(z),192):
            arg=z[i:i+192,None]
            g=(1./(arg-self.poles))@self.matrix_elements
            ga=(1./(arg-self.poles.conj()))@self.matrix_elements.conj()
            chunks.append(np.sum(g*ga,axis=1))
        return np.concatenate(chunks)


def decompose(h,v,lead):
    """Poles and residues for one band, with no dark-mode cancellation by hand."""
    lz,width,_=h.shape
    ham=linalg.block_diag(*h).astype(np.complex128)
    for i,link in enumerate(v):
        s=slice(i*width,(i+1)*width)
        t=slice((i+1)*width,(i+2)*width)
        ham[s,t]=link
        ham[t,s]=link.conj().T
    np.testing.assert_allclose(ham,ham.conj().T,rtol=0,atol=2.e-15)
    n=ham.shape[0]
    idx=np.r_[:width,n-width:n]
    ham[idx,idx]-=.5j*lead
    center=ham.diagonal().real.mean()
    k=ham-center*np.eye(n)
    eig,vec=linalg.eig(k,check_finite=False)
    inv=linalg.inv(vec,check_finite=False)
    vr=vec[-width:].T
    vl=inv[:,:width]
    amp=(lead*vr[:,:,None]*vl[:,None,:]).reshape(n,-1)
    # For a normalized right eigenvector of H-i Gamma/2 the linewidth
    # equals its contact weight. Directly subtracting complex eigenvalues
    # can turn a nearly dark pole into an apparent gain mode.
    norm2=(abs(vec)**2).sum(axis=0)
    half=.5*lead*np.sum(abs(vec[idx])**2,axis=0)/norm2
    keep=half>0
    if np.max(abs(amp[~keep]),initial=0.)>1.e-26:
        raise ArithmeticError("Contact residue at zero linewidth")
    pole=eig.real+center-1j*half
    error=np.linalg.norm(k@vec-vec*(pole-center),axis=0)
    diagnostics=dict(dimension=n,retained=int(np.sum(keep)),
                     max_residual_eV=float(error.max()),
                     inverse_error=float(np.max(abs(inv@vec-np.eye(n)))),
                     max_pole_condition=float(np.sqrt(norm2*np.sum(abs(inv)**2,axis=1)).max()),
                     negative_widths_raw=int(np.sum(eig.imag>0.)),
                     max_width_correction_eV=float(np.max(abs(eig.imag+half))),
                     narrowest_half_eV=float(np.min(half[keep])),
                     below_roundoff=int(np.sum(half<np.finfo(float).eps)))
    pole,amp,half=pole[keep],amp[keep],half[keep]
    overlap=amp.conj()@amp.T
    coeff=(overlap/(pole.conj()[:,None]-pole[None,:])).sum(axis=1)
    areas=np.pi*overlap.diagonal().real/half
    return Sector(pole,amp,coeff,areas,diagnostics)


def sectors_from_column(r):
    if r["valley_controls"].probe_scale!=0. or r["channel_spin_weight"]!=1.:
        raise ValueError("Use only coherent, spin-degenerate PbS and PbSe")
    h,v=[np.array(r[k]) for k in ("h_slices","v_forward")]
    first=np.arange(h.shape[1])%8<4
    for x in (h,v):
        if np.any(x[:,first][:,:,~first]) or np.any(x[:,~first][:,:,first]):
            raise ValueError("Coupled electron-hole blocks")
    return [decompose(h[:,m][:,:,m],v[:,m][:,:,m],r["gamma_lead_eV"]) for m in (first,~first)]


def weights(z,ef,kt,bias):
    x=(z-ef)/kt
    f0=.25/kt/np.cosh(.5*x)**2
    arg=.5*bias/kt
    fv=f0 if not bias else np.sinh(arg)/(bias*(np.cosh(x)+np.cosh(arg)))
    return np.column_stack((f0,fv))


def height(poles,kt,lo,hi):
    levels=-poles.imag/kt
    bounds=np.unique(np.r_[lo,levels[(levels>lo)&(levels<hi)],hi])
    i=np.argmax(np.diff(bounds))
    return kt*(bounds[i]+bounds[i+1])*.5


@lru_cache(None)
def quadrature(n):
    return special.roots_legendre(n)


def integral(sectors, cfg, *, window, order=16, radius=80.):
    """Contour prescription. No thermal pole lies in the shifted strip."""
    ef,bias,kt=cfg.fermi_energy_eV,cfg.bias_V,cfg.temperature_K*c.KB_EV_PER_K
    poles=np.concatenate([s.poles for s in sectors])
    eta=height(poles,kt,*window)
    if not 0.<eta<np.pi*kt:
        raise ValueError("Contour must stay within the first thermal strip")
    x,w=quadrature(order)
    halfwidth=radius+abs(bias)/(2*kt)
    edges=list(np.linspace(-halfwidth,halfwidth,int(np.ceil(2*halfwidth))+1))
    for pole in poles:
        center=(pole.real-ef)/kt
        width=abs(eta+pole.imag)/kt
        if width<.65 and abs(center)<halfwidth+2:
            for delta in (0.,1.,-1.,4.,-4.,12.,-12.):
                bound=center+delta*width
                if abs(bound)<halfwidth:
                    edges.append(bound)
    edges=np.unique(edges)
    intervals=np.diff(edges)*.5
    real=(edges[1:]+edges[:-1])[:,None]*.5+intervals[:,None]*x
    z=ef+kt*real.ravel()+1j*eta
    wq=(kt*intervals[:,None]*w).ravel()
    smooth=np.zeros(2,complex)
    residue=np.zeros(2,complex)
    diag_est=np.zeros(2)
    count=0
    for sect in sectors:
        t=sect.analytic(z)
        smooth+=np.sum((t*wq)[:,None]*weights(z,ef,kt,bias),axis=0)
        take=-sect.poles.imag<eta
        count+=int(take.sum())
        a=sect.poles[take].conj()
        residue+=2j*np.pi*np.sum(sect.upper_residues[take,None]*weights(a,ef,kt,bias),axis=0)
        diag_est+=np.sum(sect.diagonal_areas[take,None]*weights(a.real,ef,kt,bias),axis=0)
    final=smooth+residue
    return dict(eta=eta,order=order,range_kT=radius,points=len(z),n_poles=count,
                contour=smooth.real.tolist(),poles=residue.real.tolist(),
                diagonal_only=diag_est.tolist(),imaginary=final.imag.tolist(),
                total=final.real.tolist())


def one(cfg,z,ctrl):
    r=c._assemble_matched_column_realization(cfg,c.resolve_oracle_precision_policy("cpu-ci"),
                                            z_disorder_vector=z,valley_controls=ctrl)
    spectra=sectors_from_column(r)
    energy=cfg.fermi_energy_eV+cfg.temperature_K*c.KB_EV_PER_K*np.linspace(-20,40,31)
    ref=ReciprocalColumn(cfg,r).spectrum(energy)
    continuation=sum(s.analytic(energy.astype(complex)) for s in spectra)
    delta=abs(ref.transmission-continuation)
    iterations=[integral(spectra,cfg,window=window,order=order,radius=radius)
                for window,order,radius in (((.55,1.35),12,68.),((1.5,2.35),18,80.),
                                            ((.55,1.35),24,88.))]
    answers=np.array([x["total"] for x in iterations])
    imag=abs(np.array([x["imaginary"] for x in iterations]))
    difference=np.ptp(answers,axis=0)
    bounds=1.e-25+1.e-6*abs(answers[-1])
    checks=dict(agreement=np.all(difference<bounds),closure=np.all(imag<bounds),
                range=np.min(answers)>=0.,controls=np.all(delta<=1.e-15+1.e-7*abs(ref.transmission)),
                eigen=max(s.diagnostics["max_residual_eV"] for s in spectra)<1.e-11,
                inverse=max(s.diagnostics["inverse_error"] for s in spectra)<1.e-10)
    return dict(total=answers[-1].tolist(),spread=difference.tolist(),
                diagnostics=[s.diagnostics for s in spectra],
                real_control_abs=float(delta.max()),iterations=iterations,
                checks={k:bool(v) for k,v in checks.items()},passed=all(checks.values()))


def run(wheel,digest,inputs,data,out,*,include=("no_probes","coherent_projector"),ids=()):
    info=installed_wheel(wheel,digest)
    info.pop("package_path")
    src=inputs/"manifest.json"
    m=read(src)
    if m["purpose"]!="exploratory_mechanism" or sha256_file(inputs/"normals.npz")!=m["disorder_archive_sha256"]:
        raise ValueError("Unrecognized diagnostic geometry")
    contract=dict(wheel=info,source=sha256_file(Path(__file__)),manifest=sha256_file(src),
                  prior_wheel=m["wheel_sha256"],order=["G_Q_G0","secant_G0"])
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    with np.load(inputs/"normals.npz",allow_pickle=False) as archive:
        for case in m["cases"]:
            name=case["id"]
            if case["partition"] not in include or (ids and name not in ids):
                continue
            ctrl=ValleyControls(**case["controls"])
            cfg=ColumnDisorderConfig(**case["config"])
            z=archive[case["vector"]]
            if (a.array_digest(z)!=case["disorder_sha256"]
                 or canonical_json_sha256(cfg.to_dict())!=case["config_sha256"]):
                raise ValueError("Input mismatch")
            record=data/(name+".json")
            old=read(record)
            if old["manifest_sha256"]!=contract["manifest"] or old["row"]["controls"]!=case["controls"]:
                raise ValueError("Provenance mismatch")
            f=out/(name+".json")
            if f.exists():
                new=read(f)
                if new["contract"]!=contract or new["disorder_sha256"]!=case["disorder_sha256"] or new["old_sha256"]!=sha256_file(record):
                    raise ValueError("Invalid checkpoint")
            else:
                result=one(cfg,z,ctrl)
                previous=np.array([old["row"][key] for key in contract["order"]])
                delta=np.abs(previous-result["total"])
                threshold=m["grid_atol_G0"]+m["grid_rtol"]*np.abs(result["total"])
                new=dict(id=name,contract=contract,disorder_sha256=case["disorder_sha256"],
                      old_sha256=sha256_file(record),old_status=old["status"],old=previous.tolist(),
                      old_agrees=bool(np.all(delta<=threshold)),delta=delta.tolist(),**result)
                atomic_write_json(f,new)
            rows.append(dict(id=name,sha256=sha256_file(f),passed=new["passed"],prior=new["old_status"],
                             old_agrees=new["old_agrees"]))
            print(name,new["old_status"],new["old"][0],new["total"][0],new["old_agrees"],
                  new["passed"],[k for k,v in new["checks"].items() if not v],flush=True)
    if not rows or (ids and set(ids)!={r["id"] for r in rows}):
        raise ValueError("Requested rows unavailable")
    summary=out/("subset.json" if ids else "done.json")
    atomic_write_json(summary,dict(contract=contract,rows=rows))
    if not all(z["passed"] for z in rows):
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("inputs",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--include",nargs="+",default=("no_probes","coherent_projector"))
    p.add_argument("--ids",nargs="*",default=())
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
