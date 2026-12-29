"""Conditional current and mesa bounds after the primary analysis.

The observed 32-point empirical distributions are treated as a finite support.
These are deterministic model bounds plus explicitly labeled resampling checks.
They do not supply bounds on a fabricated film or on unobserved disorder.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import binom, norm

from column_panel import read, installed_wheel, sha256_file, atomic_write_json
from mesa_residuals import parity_pair
from kane3d.discovery.minimax import dirt_adversary as D
from kane3d.discovery.minimax.protocols import ProtocolB1WeibullMesa


def nuisance():
    codec = D.DirtSpaceCodec(D.resolve_admissible_dirt_bounds())
    return tuple(codec.decode_unit(np.full(codec.dim, x))[0] for x in (0., 1.))


def extra_branches(h):
    """Conservatively bound both extra branches at the reference temperature."""
    kt = D.KB_EV_PER_K*h.t_ref_K
    # Upper edges of the declared box, using the stated decimal values.
    width = 2*h.confinement_energy_eV*.14
    onset = max(.08, h.optical_gap_eV-2.*width**2)
    urbach = np.hypot(kt, .65*width)
    srh = 1.8e-3*100.*np.exp(max(-60., -onset/(2.*kt)))
    emin = max(.04, onset-4*urbach)
    emax = h.optical_gap_eV+max(18.*kt, .4)
    boltz = 1./np.expm1(np.clip(emin/kt, 1.e-3, 650.))
    prefactor = D.E_CHARGE_C**4 * 1.e-4 / (
        4*np.pi**2*D.HBAR_J_S**3*D.C_LIGHT_M_S**2)
    # The positive trapezoid weights sum to the interval length.
    # Absorptance, filling, both tanh factors and EQE are at most one.
    rad = max(1.e-300, prefactor*emax**2*boltz*(emax-emin))
    ar = rad*(1.+18./max(h.auger_suppression_factor, .05))
    if not (srh+ar < 1.e-22):
        raise ValueError("Check upper envelope for this temperature and gap")
    return dict(min_onset_eV=onset, max_urbach_eV=urbach, min_energy_eV=emin,
                max_energy_eV=emax, srh=srh, ar=ar, total=srh+ar, allowance=1.e-22)


def bound(h, low_even, high_odd, high_even, extra, mode, area=25.):
    """Bound the population q10 and the empirical (linear) q10 of 64 mesas."""
    vb, rs, fill = .04, 50., .55
    q, n = .1, 64
    # A conditional extension without assuming Ohm's law only needs an
    # even bulk lower bound for |V_int| >= 20 mV and an odd upper bound.
    if mode == "linear":
        jmin = fill*low_even*vb/(vb + rs*fill*low_even)
    elif mode == "half_drop":
        jmin = (vb-.020)/rs
    else:
        raise ValueError("Unknown transfer rule")
    jmax = high_odd + extra
    p0 = np.exp(-.02*area)
    assert p0 > q
    nmin = area*1.e6*fill/(h.dot_diameter_nm+.45)**2
    sig_max = np.hypot(.016, 1.6*.14*np.sqrt(h.lz/nmin)/np.log(10))
    sig_min = .016
    upper_z = norm.ppf(q/p0)
    lower_err = norm.ppf(q)*sig_max
    upper_err = upper_z*(sig_max if upper_z >= 0. else sig_min)
    qlo, qhi = np.log10(jmin)+lower_err, np.log10(jmax)+upper_err
    # The type-7 sample q10 is .7 X_(7)+.3 X_(8) at n=64.
    right = int(np.floor((n-1)*q))+1
    assert right == 7
    tol = 3.
    fail_e = binom.sf(right-1, n, norm.cdf(-tol))
    fail_o = binom.cdf(right, n, p0*norm.cdf(tol))
    sample_floor = np.log10(jmin/jmax)-2*tol*sig_max
    # Sufficient guarantee for arbitrary mixtures of the low/high currents.
    # A single shunt-free odd film may contain alpha even tiles.
    upper_for_score3 = jmin * 10.**(lower_err-upper_err-3.*.08)
    alpha = (upper_for_score3-jmax)/(high_even-high_odd)
    return dict(rule=mode, area_um2=area, applied_V=vb, R_max_ohm_cm2=rs,
                min_active=fill, q=q, min_prob_no_hole=p0, sigma_dex_max=sig_max,
                j_even_lower=jmin, j_odd_k0_upper=jmax,
                j_even_required_above_20mV=jmin/fill if mode=="half_drop" else None,
                log10_q10_even_lower=qlo, log10_q10_odd_upper=qhi,
                q10_gap_dex_lower=qlo-qhi, score_component_lower=(qlo-qhi)/.08,
                sufficient_alpha_for_score3=max(0., alpha),
                sample_gap_dex_lower=sample_floor, sample_n=n,
                event_bound_even=fail_e, event_bound_odd=fail_o,
                event_bound_combined=min(1.,fail_e+fail_o))


def aggregates(rows, rng, pitch, n_rep):
    def arrays(name):
        return np.array([[r[k][name] for r in rows] for k in ("even","odd")])
    j = arrays("signed_J_Q_A_cm2")
    current = arrays("current_A")
    g = arrays("G_Q_G0")
    gc = arrays("G_C_G0")
    assert np.array_equal(gc[0], gc[1]) and np.all(j > 0.)
    area = 4.*(pitch*1.e-3)**2
    np.testing.assert_allclose(j, current/(area*1.e-8), rtol=1.e-12, atol=0.)
    mean = j.mean(axis=1)
    ratio = mean[0]/mean[1]
    data = dict(tile_area_um2=area, mean_j=mean.tolist(), min_j=j.min(axis=1).tolist(),
                max_j=j.max(axis=1).tolist(), ratio_current=ratio,
                ratio_g=g[0].sum()/g[1].sum(), current_half_excess_shunt_density=mean[1],
                g_half_excess_shunt_per_tile=g[1].mean(),
                even_fraction_doubles_odd_current=1./(ratio-1.),
                even_fraction_halves_ratio=1./(ratio-1.),
                even_fraction_halves_excess=1./(ratio+1.),
                resampling={}, mixing=[], floor_comparison=[])
    for n in (1,4,16,64,256,round(25./area),round(10000./area)):
        count = rng.multinomial(n, np.ones(len(rows))/len(rows), size=n_rep)
        total = count @ current.T
        dg = count @ g.T
        def summary(x):
            return np.quantile(x,[.025,.5,.975]).tolist()
        data["resampling"][str(n)] = dict(
            ratio_current=summary(total[:,0]/total[:,1]), ratio_fixed_g=summary(dg[:,0]/dg[:,1]),
            below_one=int(np.sum(total[:,0] <= total[:,1])),
            nominal_expected_even_tiles_to_double=n/(ratio-1.))
        if n in (1, 64, round(25./area)):
            ge, go = n*g.mean(axis=1)
            f = 1.e-10
            data["floor_comparison"].append(dict(n=n, per_mesa=(ge+f)/(go+f),
                                            per_tile=(ge+n*f)/(go+n*f), raw=ge/go))
    for alpha in np.r_[0., np.logspace(-7, 0, 141)]:
        jm = (1.-alpha)*mean[1]+alpha*mean[0]
        data["mixing"].append(dict(even_fraction=alpha, mixed_current=jm, ratio=mean[0]/jm))
    return data


def sampling(h_pair, bounds, rng, reps=4096):
    """Independent finite-wafer check at fixed predeclared corners."""
    lo, hi = nuisance()
    protocol = ProtocolB1WeibullMesa(pixel_areas_um2=(25.,), n_mesas_per_area=reps*64)
    # The least even current occurs with high contact loss and low pinhole
    # conductance. The odd upper corner favors conductive pinholes.
    corners = (replace(hi, rho_shunt_um2=lo.rho_shunt_um2, g_pinhole_S=lo.g_pinhole_S),
               replace(hi, xi_def_nm=lo.xi_def_nm, dead_zone_fraction=lo.dead_zone_fraction,
                       r_series_ohm_cm2=lo.r_series_ohm_cm2))
    quantiles = []
    for h, d in zip(h_pair, corners):
        values = protocol.sample_empirical_wafer_mesas(h, d, rng)[25.].reshape(reps,64)
        quantiles.append(np.quantile(values, .1, axis=1))
    differences = quantiles[0]-quantiles[1]
    return dict(reps=reps, assumptions=[asdict(d) for d in corners],
                gap_dex=np.quantile(differences, [0.,.025,.5,.975,1.]).tolist(),
                count_below=int(np.sum(differences < bounds["sample_gap_dex_lower"])))


def run(wheel, digest, analysis, source_digest, raw, out, seed=26122651, reps=10000):
    info = installed_wheel(wheel, digest)
    if out.exists():
        raise FileExistsError(out)
    he, ho = parity_pair(analysis, source_digest)
    expected = {k:v for k,v in asdict(he).items()
                if k not in ("hypothesis_id", "j_bulk_ref_A_cm2")}
    assert all(asdict(ho)[k]==v for k,v in expected.items())
    lo, hi = nuisance()
    assert (hi.xi_def_nm <= 450. and hi.rho_shunt_um2 <= .02 and hi.r_series_ohm_cm2 <= 50.
            and hi.sigma_r_frac <= .14 and hi.dead_zone_fraction <= .45 and hi.n_trap_cm3 <= 1.e18)
    assert he.t_ref_K==77. and he.v_ref_V==.04 and he.lz==20 and he.dot_diameter_nm==5.8
    assert he.resolved_quantum_weight()==he.resolved_poole_frenkel_alpha()==0.
    rng = np.random.default_rng(seed)
    groups = {}
    for key, group in read(analysis)["groups"].items():
        rows = group["rows"]
        r0 = read(raw/(rows[0]["id"]+"_even.json"))["row"]
        pitch = r0["micro"]["pitch_nm"]
        if key == "PbSe_L20":
            assert r0["micro"]["opt_gap_eV"] == he.optical_gap_eV
        groups[key] = aggregates(rows, rng, pitch, reps)
    a = groups["PbSe_L20"]
    extra = extra_branches(he)
    mean = a["mean_j"]
    b = bound(he, mean[0], mean[1], mean[0], extra["allowance"], "linear")
    robust = bound(he, a["min_j"][0], a["max_j"][1], a["max_j"][0],
                   extra["allowance"], "linear")
    half = bound(he, a["min_j"][0], a["max_j"][1], a["max_j"][0],
                 extra["allowance"], "half_drop")
    sample = sampling((he, ho), b, rng)
    results = dict(schema="kane3d.parallel-sensitivity.v1", wheel=info,
                   source=source_digest, script=sha256_file(Path(__file__)),
                   numpy=np.__version__, scipy=scipy.__version__, seed=seed, resamples=reps,
                   assumptions="DC-only current contrast, synthetic device model, no new films",
                   nuisance=[asdict(x) for x in (lo,hi)], models=[asdict(he),asdict(ho)],
                   groups=groups, extra_upper=extra, mean_linear=b, finite_support_linear=robust,
                   conditional_half_drop=half, sampled_mean_corners=sample)
    print("parallel", a["ratio_current"], a["ratio_g"], a["even_fraction_halves_excess"])
    for k in (b,robust,half):
        print(k["rule"], k["q10_gap_dex_lower"], k["score_component_lower"],
              k["sample_gap_dex_lower"], k["event_bound_combined"])
    print(sample["gap_dex"], sample["count_below"])
    atomic_write_json(out, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("wheel", "digest", "analysis", "source_digest", "raw", "out"):
        p.add_argument(key, type=str if "digest" in key else Path)
    run(**vars(p.parse_args()))
