"""Circuit-closure and population-quantile audit, independent of the search score.

Root reference shares thermal coefficients, then independently evaluates the stated
current law all the way to zero drop. Counts are discrete and both reference
mixture tails are below 2e-14. No random mesa measurements enter this test.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import poisson

from column_panel import read, sha256_file, installed_wheel, atomic_write_json
from kane3d.discovery.minimax import dirt_adversary as D
from kane3d.discovery.minimax.protocols import ProtocolB1WeibullMesa


def parity_pair(analysis, digest):
    if sha256_file(analysis) != digest:
        raise ValueError("Unexpected primary analysis")
    rows = read(analysis)["groups"]["PbSe_L20"]["rows"]
    if len(rows) != 32 or len(set(r["seed"] for r in rows)) != 32:
        raise ValueError("Require all 32 primary pairs")
    _, h = D.canonical_zone_hypothesis_pair("A2")
    # This embeds a DC observation only. All other model parameters are
    # held common. Away from the reference this would be an extrapolation.
    return tuple(replace(h, hypothesis_id="DC_only_" + p,
                         j_bulk_ref_A_cm2=abs(float(np.mean(
                             [r[p]["signed_J_Q_A_cm2"] for r in rows]))),
                         t_ref_K=77., v_ref_V=.04, lz=20, dot_diameter_nm=5.8,
                         optical_gap_eV=.7730040534699247, w_quantum=0.,
                         poole_frenkel_alpha=0., nonlinear_tunnel_beta=0.)
                 for p in ("even", "odd"))


def density(v, k, area, sim, d, tc):
    """Independent nonnegative-bias branch in A/cm^2. No clipping of voltage."""
    x = v / tc["v_ref"]
    classical = x * (1 - sim.pf_alpha + sim.pf_alpha * np.sqrt(x))
    tunnel = x * np.exp(sim.h.nonlinear_tunnel_beta * (v - tc["v_ref"]))
    ch = tc["j_ch_prefac"] * ((1-sim.w_quantum)*classical + sim.w_quantum*tunnel)
    srh = tc["srh_prefac"] * np.tanh(v/(.015 + 2*tc["kbt"]))
    ar = tc["auger_rad_prefac"] * np.tanh(v/max(.001, tc["kbt"]))
    pin = k * tc["pin_prefac"] * v * (1 + 1.25*np.sqrt(10*v)) / (area * 1.e-8)
    return (1-d.dead_zone_fraction) * (ch + srh + ar) + pin


def reference(sim, temp, applied, d, area, keys, tc):
    rs = d.r_series_ohm_cm2
    def residual(v, k):
        return v + rs*density(v, k, area, sim, d, tc) - applied
    if keys.size <= 8:
        v = np.array([brentq(residual, 0., applied, args=(k,), xtol=1.e-300,
                             rtol=2.e-15, maxiter=256) for k in keys])
    else:
        lo, hi = np.zeros_like(keys, float), np.full_like(keys, applied, float)
        for i in range(175):
            mid = .5*(lo+hi)
            f = residual(mid, keys)
            if i >= 48 and np.max(np.abs(f)) < applied*5.e-15:
                break
            lo = np.where(f <= 0, mid, lo)
            hi = np.where(f > 0, mid, hi)
        v = .5*(lo+hi)
    j = density(v, keys, area, sim, d, tc)
    if np.max(np.abs(residual(v, keys))) > applied*1.e-12 or np.any(j <= 0.):
        raise ArithmeticError("Reference failed to close")
    return v, j


def poisson_mean(d, area):
    return d.rho_shunt_um2 * area / (1.+.35*d.xi_def_nm*.001/np.sqrt(area))


def quantiles(sim, temp, applied, d, area, tc):
    lam = poisson_mean(d, area)
    klow = int(poisson.ppf(1.e-14, lam))
    khigh = int(poisson.isf(1.e-14, lam))
    keys = np.arange(klow, khigh+1, dtype=float)
    w = poisson.pmf(keys, lam)
    if abs(1.-w.sum()) > 5.e-12:
        raise ArithmeticError("Poisson tail mass")
    w /= w.sum()
    _, j = reference(sim, temp, applied, d, area, keys, tc)
    mu = np.log10(j)
    n = area*1.e6 * (1.-d.dead_zone_fraction) / sim.pitch_nm**2
    sigma = np.hypot(.016, 1.6*d.sigma_r_frac*np.sqrt(sim.h.lz/n)/np.log(10))
    def cdf(x):
        return w @ ndtr((x-mu)/sigma)
    exact = np.array([brentq(lambda x: cdf(x)-q, min(mu)-1., max(mu)+1.,
                             xtol=3.e-14) for q in (.1, .9)])
    trial = np.array(ProtocolB1WeibullMesa()._area_mixture_quantiles_dex(
        sim, temp, applied, d, area, tc))
    return dict(lam=lam, exact=exact.tolist(), proposed=trial.tolist(),
                error_dex=max(abs(trial-exact)),
                cdf_error=max(abs(np.array([cdf(v) for v in trial])-[.1, .9])))


def circuit(sim, temp, applied, d, area, keys, tc):
    v, j = reference(sim, temp, applied, d, area, keys, tc)
    batch = sim.solve_mesa_j_dark_batch_k(temp, applied, d, area, keys, tc=tc)
    scalar = [sim.solve_mesa_j_dark(temp, applied, d, area, k) for k in keys]
    s = np.array([item[0] for item in scalar])
    vs = np.array([item[1] for item in scalar])
    return dict(k=keys.tolist(), v=v.tolist(), j=j.tolist(), batch=batch.tolist(),
                scalar=s.tolist(), scalar_v=vs.tolist(), min_drop=float(min(v)),
                scalar_rel=max(abs(s/j-1)), batch_rel=max(abs(batch/j-1)),
                batch_vs_scalar=max(abs(batch/s-1)),
                scalar_residual=max(abs(vs+s*d.r_series_ohm_cm2-applied))/applied,
                excess_above_limit=max(0., float(max(batch)*d.r_series_ohm_cm2/applied-1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    parser.add_argument("digest")
    parser.add_argument("analysis", type=Path)
    parser.add_argument("sha")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=26261226)
    parser.add_argument("--draws", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    wh = installed_wheel(args.wheel, args.digest)
    codec = D.DirtSpaceCodec(D.resolve_admissible_dirt_bounds())
    units = np.vstack([np.full((1, codec.dim), x) for x in [0., .5, 1.]] +
                      [np.random.default_rng(args.seed).random((args.draws, codec.dim))])
    hypotheses = [h for z in ("A1", "A2", "A3", "A4")
                  for h in D.canonical_zone_hypothesis_pair(z)]
    hypotheses.extend(parity_pair(args.analysis, args.sha))
    rows = []
    dirs = [codec.decode_unit(u)[0] for u in units]
    for h in hypotheses:
        sim = D.DirtyFilmSimulator(h)
        points = [(h.t_ref_K, h.v_ref_V, "reference")]
        if not h.hypothesis_id.startswith("DC_only"):
            points += [(t, .10, "stress") for t in (77., 140., 200., 260.) if t != h.t_ref_K]
        for t, bias, mode in points:
            for i, d in enumerate(dirs):
                tc = sim._thermal_coefficients(t, d)
                areas = (25., 225., 2500., 40000.) if mode == "reference" else (25., 40000.)
                for area in areas:
                    lam = poisson_mean(d, area)
                    keys = np.unique([0., 1., 2., round(lam), float(poisson.ppf(.99999, lam))])
                    r = dict(hyp=h.hypothesis_id, mode=mode, temp=t, bias=bias,
                             area=area, sample=i)
                    r.update(circuit(sim, t, bias, d, area, keys, tc))
                    if mode == "reference":
                        r.update(quantiles(sim, t, bias, d, area, tc))
                    rows.append(r)
        print(h.hypothesis_id, len(rows), flush=True)
    summary = {}
    for phase in ("reference", "stress"):
        pp = [r for r in rows if r["mode"] == phase]
        out = {"vectors": len(pp), "below_1e-8_V": sum(r["min_drop"] < 1.e-8 for r in pp)}
        for k, tol in [("scalar_rel", 1.e-8), ("batch_rel", 1.e-8),
                       ("scalar_residual", 1.e-9), ("excess_above_limit", 1.e-9),
                       ("error_dex", 1.e-6), ("cdf_error", 1.e-6)]:
            if k not in pp[0]:
                continue
            worst = max(pp, key=lambda x: x[k])
            out[k] = dict(worst=float(worst[k]), row=rows.index(worst),
                          exceed=int(sum(r[k] > tol for r in pp)), tolerance=tol)
        print(phase, out, flush=True)
        summary[phase] = out
    atomic_write_json(args.output, dict(verified=wh, sha=args.sha,
        numpy=np.__version__, scipy=scipy.__version__, script_sha256=sha256_file(Path(__file__)),
        seed=args.seed, hypotheses=[asdict(h) for h in hypotheses], dirt=[asdict(d) for d in dirs],
        rows=rows, summary=summary))


if __name__ == "__main__":
    main()
