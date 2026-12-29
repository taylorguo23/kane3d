"""Thermal diagnostics for fixed reciprocal transmission profiles.

All ratios refer to derivatives of the reservoir weights. The Hamiltonian,
electrostatic profile and scattering kernels are fixed. At finite bias the
thermal average of transmission is not the derivative of the measured I-V
curve. This code is not a gate-electrostatics, rate or noise model.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from column_panel import c, sha256_file
from panel_results import read_pairs
from kane3d.discovery.runner.portable import atomic_write_json


def boundary(x, a):
    """Normalized difference of the two thermal kernels, 0 <= h <= 1."""
    if not 0 < abs(a) < 300.:
        raise ValueError("Requires a nonzero finite voltage in range")
    return 2.*np.sinh(.5*a)**2/(np.cosh(x)+np.cosh(a))


def mass_bounds(radius, a, deficit):
    """Sharp inner mass bounds from ONE expectation of a decreasing function."""
    if radius<=0.:
        raise ValueError("A positive radius in units kT is required")
    h0, hr = boundary(0.,a), boundary(radius,a)
    if hr<=0. or hr>=h0 or not 0.<=deficit<=h0+1.e-14:
        raise ValueError("Kernel expectation outside its range")
    return max(0.,float((deficit-hr)/(h0-hr))),min(1.,float(deficit/hr))


def normalized_kernel(u):
    x = np.exp(-np.abs(u))
    return x/(1.+x)**2


def spectrum(e, w, t, direct, mu, kt, bias, delta):
    """Check a secant bound, two derivatives and the rigid-shift prediction.

    All inputs in eV with the eV equivalent of the voltage. delta is an
    upward change of the reservoir chemical potential, not an applied gate.
    """
    if not (e.ndim==1 and w.shape==t.shape==direct.shape==e.shape and
            np.isfinite([e,w,t,direct]).all() and kt>0. and np.all(w>0.) and
            np.all(t>=0.) and np.all(direct>=0.) and np.all(direct <= t+1.e-14)):
        raise ValueError("Invalid quadrature or transmission")
    x = (e-mu)/kt
    a = .5*abs(bias)/kt
    b = delta/kt
    if np.max(abs(x))>600. or not 0.<=b<100.:
        raise ValueError("Outside supported range")
    q = w*t*normalized_kernel(x)/kt
    g = float(q.sum())
    if not np.isfinite(g) or g<=0.:
        raise ValueError("The normalized measure needs positive conductance")
    p = q/g
    lim = math.sinh(a)/a
    deficit = float(np.dot(p,boundary(x,a)))
    sec = g*lim*(1.-deficit)
    inner = {}
    for r in (3.,5.,8.,10.,12.):
        lower,upper = mass_bounds(r,a,deficit)
        value = float(p[abs(x)<=r].sum())
        if not lower-1.e-12 <= value <= upper+1.e-12:
            raise ArithmeticError("Violation of the thermal mass bound")
        inner[str(int(r))] = dict(lower=lower, measured=value, upper=upper)
    # Exact derivatives at fixed T(E): kT d ln G /d mu, d ln G /d ln T.
    slope = float(p@np.tanh(x*.5))
    excess = float(p@(x*np.tanh(x*.5)))
    def log_in(u,ell):
        return np.log((w*t*normalized_kernel((x-u)*np.exp(-ell))).sum())-ell
    step = 1.e-4
    fd_mu = (log_in(step,0.)-log_in(-step,0.))/(2*step)
    fd_temp = (log_in(0.,step)-log_in(0.,-step))/(2*step)
    fd_err = float(max(abs(fd_mu-slope),abs(fd_temp-(excess-1.))))
    if fd_err>2.e-6:
        raise ArithmeticError("Derivative discrepancy")
    # exp(-b) G(mu+delta)/G(mu) lies in [exp(-2b),1]. This expression is
    # a stable form of [(1+exp(-x))/(1+exp(b-x))]^2.
    ratio = np.exp(2.*(np.logaddexp(0.,-x)-np.logaddexp(0.,b-x)))
    scaled = float(p@ratio)
    shifted = float((w*t*normalized_kernel(x-b)).sum()/kt)
    np.testing.assert_allclose(shifted/g, math.exp(b)*scaled, rtol=1.e-12, atol=0.)
    if not math.exp(-2*b)-1.e-12<=scaled<=1.+1.e-12:
        raise ArithmeticError("Shift bound failure")
    direct_share = float(np.sum(w*direct*normalized_kernel(x))/kt/g)
    if not -1.e-12<=direct_share<=1.+1.e-10:
        raise ArithmeticError("Direct contribution exceeds total")
    return dict(G_Q_G0=g, secant_G0=sec, upper_ratio=lim,
                ratio=sec/g, fractional_deficit=deficit, central_mass=inner,
                negative_energy_share=float(p[x<0.].sum()),
                direct_share=direct_share,weighted_x=float(p@x),
                mu_slope=slope, temperature_slope=excess-1.,
                activation_meV=1000.*kt*excess, derivative_check_error=fd_err,
                shift_eV=delta, maximum_gain=math.exp(b), shifted_G0=shifted,
                normalized_gain=scaled)


def extract(directory,key,row,delta=.035):
    cfg = row["config"]
    if (row["current_probe_model"]!="energy_resolved_dephasing" or
        row["conductance_definition"]!="thermal_derivative_at_fixed_profile" or
        cfg["material"] not in ("PbSe","PbS")):
        raise ValueError("Unsupported transport model")
    with np.load(directory/(key+".npz"),allow_pickle=False) as f:
        result = spectrum(f["energy_eV"],f["weights_eV"],f["transmission"],f["direct"],
                          cfg["fermi_energy_eV"],c.KB_EV_PER_K*cfg["temperature_K"],
                          cfg["bias_V"],delta)
    for k in ("G_Q_G0","secant_G0"):
        np.testing.assert_allclose(result[k],row[k],rtol=2.e-11,atol=0.)
    np.testing.assert_allclose(result["direct_share"]*result["G_Q_G0"],
        row["direct_G0_at_frozen_probe_couplings"],rtol=2.e-11,atol=0.)
    return result


def summary(inputs,data,lock,out):
    if sha256_file(inputs/"manifest.json")!=lock:
        raise ValueError("Wrong input manifest")
    m,rows,ledger = read_pairs(inputs,data)
    if m["purpose"] not in ("fresh_confirmation","pilot_replay"):
        raise ValueError("Wrong experiment")
    values,groups = {},{}
    for key,row in rows.items():
        cfg = row["config"]
        tag = f"{cfg['material']}_L{cfg['lz']:02d}"
        z = extract(data,key,row)
        values[key] = dict(status=ledger["cases"][key]["state"],group=tag,**z)
        groups.setdefault(tag,{}).setdefault(cfg["biplane_step_parity"],[]).append(key)
    result = {}
    for tag,by_side in groups.items():
        sides = {}
        for parity,names in by_side.items():
            rows_for_side = [values[k] for k in names]
            series = {k:[r[k] for r in rows_for_side] for k in rows_for_side[0] if k not in
                      ("group","status","central_mass")}
            series.update({f"mass_{side}_r{rad}":[r["central_mass"][rad][side] for r in rows_for_side]
                    for rad in rows_for_side[0]["central_mass"] for side in ("lower","upper","measured")})
            sides[("even","odd")[parity]] = dict(n=len(names),quantiles={
                k:np.quantile(seq,[0.,.25,.5,.75,1.]).tolist() for k,seq in series.items()})
        result[tag] = sides
    record = dict(source_sha256=sha256_file(__file__),manifest=lock,wheel_sha256=m["wheel_sha256"],
                  n_expected=len(m["cases"]),complete=ledger["complete"],quantiles=[0,.25,.5,.75,1],
                  groups=result,values=values,ledger=ledger)
    out.parent.mkdir(exist_ok=True,parents=True)
    atomic_write_json(out,record)
    for key,grp in result.items():
        for side,res in grp.items():
            print(key,side,res["n"], {k:round(res["quantiles"][k][2],9) for k in
                 ("weighted_x","fractional_deficit","mass_upper_r5","direct_share","normalized_gain")})
    if not ledger["complete"]:
        raise SystemExit(2)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("lock")
    p.add_argument("out",type=Path)
    summary(**vars(p.parse_args()))
