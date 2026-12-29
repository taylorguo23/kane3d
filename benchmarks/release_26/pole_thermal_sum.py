"""Grid-free thermal integrals of rational two-terminal transmissions.

Use the same eigenmodes as pole_reference but evaluate their partial
fractions with digamma functions instead of shifting a contour. This
isolates the quadrature step. It does not independently verify the
eigenbasis. Compare to direct real-axis evaluations and a one-level
analytic benchmark as well.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy import integrate,special
from threadpoolctl import threadpool_limits

import pole_reference as pole
from column_panel import (a,c,installed_wheel,ColumnDisorderConfig,ValleyControls,
                          read,canonical_json_sha256,sha256_file)
from kane3d.discovery.runner.portable import atomic_write_json


def trigamma(z):
    """Shift right, then use Euler-Maclaurin through B12 in the right half-plane."""
    z = np.asarray(z,dtype=complex)
    if np.any(z.real<.5-1.e-14):
        raise ValueError("Wrong half plane")
    tail = sum(1./(z+j)**2 for j in range(28))
    w = 1./(z+28.)
    return tail+w+.5*w*w+w**3*(1./6+w**2*(-1./30+w**2*(1./42+
             w**2*(-1./30+w**2*(5./66-w**2*691./2730)))))


def kernels(poles, mu, kt, bias):
    """Integrals of 1/(E-p) for Im(p)<0 with the two reservoir weights.

    Fourier transform of the thermal derivative is pi*kT*t/sinh(pi*kT*t).
    Split 1/sinh into its convergent exponential series for positive time.
    The secant kernel is the interval mean over chemical potential.
    """
    p = np.atleast_1d(poles)
    if kt<=0 or not np.all(p.imag<0):
        raise ValueError("Require positive temperature and retarded poles")
    z = .5 + 1j*(p-mu)/(2*np.pi*kt)
    s = .5j*bias/(2*np.pi*kt)
    derivative = -1j*trigamma(z)/(2*np.pi*kt)
    if not bias:
        secant = derivative
    elif abs(bias)<.01*kt:
        x,w = special.roots_legendre(12)
        secant = sum(.5*wi*trigamma(z-s*xi) for xi,wi in zip(x,w))*(-1j/(2*np.pi*kt))
    else:
        secant = (special.digamma(z-s)-special.digamma(z+s))/bias
    return np.column_stack((derivative,secant))


def one(sectors,cfg):
    u = np.concatenate([s.upper_residues for s in sectors])
    z = np.concatenate([s.poles for s in sectors])
    f = kernels(z,cfg.fermi_energy_eV,cfg.temperature_K*c.KB_EV_PER_K,cfg.bias_V)
    # The coefficient at a lower pole is the conjugate of the upper one.
    terms = 2.*(u[:,None].conj()*f).real
    return np.array([math.fsum(t) for t in terms.T]),np.abs(terms).sum(axis=0)


def one_level():
    """Independent smooth integral after E=E0+gamma*tan(phi)."""
    kT = c.KB_EV_PER_K*77.
    entries = []
    for x in (-5.,0.,8.):
        for r in (.003,.3,2.):
            for v in (0.,-6.,1.e-4,6.):
                d,g,b = x*kT,r*kT,v*kT
                z = d-1j*g
                exact = -g*kernels([z],0.,kT,b)[0].imag
                def fun(t):
                    e = d + g*np.tan(t)
                    if abs(e)>90*kT:
                        return np.zeros(2)
                    return g*pole.weights(np.array([e]),0.,kT,b)[0]
                ref,err = integrate.quad_vec(fun,-np.pi/2,np.pi/2,epsabs=1.e-16,
                        epsrel=2.e-12,points=np.arctan((np.arange(-12,13)-x)/r))
                delta = np.abs(ref-exact)
                np.testing.assert_allclose(exact,ref,rtol=2.e-10,atol=1.e-16)
                entries.append(dict(x=x,r=r,voltage=v,analytic=exact.tolist(),
                       numerical=ref.tolist(),max_error=float(delta.max()),indicator=float(err)))
    return entries


def run(wheel,digest,inputs,contours,out):
    w = installed_wheel(wheel,digest)
    m = read(inputs/"manifest.json")
    manifest = sha256_file(inputs/"manifest.json")
    if (m["purpose"]!="exploratory_mechanism" or
        sha256_file(inputs/"normals.npz")!=m["disorder_archive_sha256"]):
        raise ValueError("Input panel mismatch")
    index = contours/"done.json"
    if not index.exists():
        index = contours/"subset.json"
    tab = read(index)
    contract = tab["contract"]
    if (contract["wheel"]["sha256"]!=digest or contract["manifest"]!=manifest or
        contract["source"]!=sha256_file(pole.__file__)):
        raise ValueError("Unrecognized contour evidence")
    catalog = {r["id"]:r for r in m["cases"]}
    records = []
    analytic = one_level()
    with np.load(inputs/"normals.npz",allow_pickle=False) as ar:
        for item in tab["rows"]:
            key = item["id"]
            src = contours/(key+".json")
            data = read(src)
            j = catalog[key]
            vec = ar[j["vector"]]
            if (sha256_file(src)!=item["sha256"] or data["id"]!=key or data["contract"]!=contract or
                a.array_digest(vec)!=j["disorder_sha256"] or j["disorder_sha256"]!=data["disorder_sha256"]
                or canonical_json_sha256(j["config"])!=j["config_sha256"]):
                raise ValueError("Invalid case or contour checkpoint")
            cfg = ColumnDisorderConfig(**j["config"])
            ctrl = ValleyControls(**j["controls"])
            real = c._assemble_matched_column_realization(cfg,c.resolve_oracle_precision_policy("cpu-ci"),
                                z_disorder_vector=vec,valley_controls=ctrl)
            values,norm = one(pole.sectors_from_column(real),cfg)
            target = np.array(data["total"])
            delta = np.abs(values-target)
            bound = 1.e-22+1.e-6*abs(target)
            ok = bool(data["passed"] and np.all(delta<bound) and np.all(np.isfinite(values)))
            records.append(dict(id=key,partition=j["partition"],sha256=item["sha256"],
                total=values.tolist(),abs_sum=norm.tolist(),contour=target.tolist(),difference=delta.tolist(),
                discrepancy_units=float(max(delta/bound)),passed=ok,mesh_agrees=data["old_agrees"],
                original_status=data["old_status"]))
    out.parent.mkdir(exist_ok=True,parents=True)
    if not records:
        raise ValueError("No verified cases found")
    atomic_write_json(out,dict(wheel=w["sha256"],source=sha256_file(__file__),
                    contour_index_sha256=sha256_file(index),manifest=manifest,rows=records,one_level=analytic))
    print(len(analytic),"one-level controls",max(t["max_error"] for t in analytic))
    print(len(records),"columns",sum(t["passed"] for t in records),
          "verified, maximum units of joint tolerance",max(t["discrepancy_units"] for t in records))
    if not all(t["passed"] for t in records):
        raise SystemExit(2)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("inputs",type=Path)
    p.add_argument("contours",type=Path)
    p.add_argument("out",type=Path)
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
