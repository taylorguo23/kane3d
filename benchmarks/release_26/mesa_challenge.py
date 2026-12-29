"""Device challenges at the measured operating point and separate synthetic controls."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import scipy

from column_panel import read, installed_wheel, sha256_file, atomic_write_json
from mesa_residuals import parity_pair, poisson_mean
from mesa_envelope import nuisance
from kane3d.discovery.minimax import protocols as P, dirt_adversary as D


def identify(pair):
    """Explicit indistinguishable observation for the mean-count single-pad model."""
    he, ho = pair
    lo, hi = nuisance()
    d1 = replace(lo, rho_shunt_um2=hi.rho_shunt_um2)
    area = 1.e4
    mean = poisson_mean(d1, area)
    e, o = D.DirtyFilmSimulator(he), D.DirtyFilmSimulator(ho)
    temp, applied = he.t_ref_K, he.v_ref_V
    j, v, pe = e.solve_mesa_j_dark(temp, applied, d1, area, mean)
    missing = (1.-d1.dead_zone_fraction)*(he.j_bulk_ref_A_cm2-ho.j_bulk_ref_A_cm2)*v/applied
    g2 = d1.g_pinhole_S + missing*area*1.e-8/(mean*v*(1.+1.25*np.sqrt(v/.10)))
    if not lo.g_pinhole_S <= g2 <= hi.g_pinhole_S:
        raise ArithmeticError("Constructed shunt outside the nuisance box")
    d2 = replace(d1, g_pinhole_S=float(g2))
    jo, vo, po = o.solve_mesa_j_dark(temp, applied, d2, area, mean)
    dc = P.NaiveSingleMesaDCProtocol(mesa_area_um2=area, temp_K=temp, biases_V=(applied,))
    d = abs(dc.evaluate_observables(he,d1)-dc.evaluate_observables(ho,d2))[0]
    if max(abs(jo/j-1.), abs(vo/v-1.), d) > 1.e-10:
        raise ArithmeticError("The DC confounder did not match")
    return dict(area=area, k_mean=mean, bias=applied, temp=temp,
                currents=[j,jo], drops=[v,vo], terms=[pe,po], dirt=[asdict(d1),asdict(d2)],
                distance_dex=d, score=d/dc.sigma_meas,
                caution="The mean count is fractional. Separate real pads have Poisson counts.")


def inspect(protocol, pair, label, seed):
    cert = P.compute_minimax_separability(protocol, *pair, label, seed=seed)
    item = cert.to_dict()
    h1, h2 = pair
    left, right = P._resolved_law(h1,h2), P._resolved_law(h2,h1)
    d1 = D.DirtParameters.from_mapping(cert.worst_case_dirt_a1)
    d2 = D.DirtParameters.from_mapping(cert.worst_case_dirt_a2)
    a = protocol.evaluate_observables(left, d1)
    b = protocol.evaluate_observables(right, d2)
    np.testing.assert_allclose(np.linalg.norm(a-b), cert.delta_sep, rtol=1.e-12, atol=1.e-14)
    return dict(seed=seed, upper_bound=item, a=a.tolist(), b=b.tolist(),
                law_a=asdict(left), law_b=asdict(right), channels=protocol.describe_channels())


def challenge(wheel, digest, analysis, source_digest, raw, out):
    wh = installed_wheel(wheel, digest)
    if out.exists():
        raise FileExistsError(out)
    env = read(raw)
    if env["source"] != source_digest or env["wheel"]["sha256"] != digest:
        raise ValueError("Inconsistent envelope inputs")
    measured = parity_pair(analysis, source_digest)
    canonical = P.canonical_zone_hypothesis_pair("A2")
    records = []
    witness = identify(measured)
    for seed in (26122701, 26122702, 26122703):
        for pair, label in ((measured, "PbSe_L20_parity_DC_only"),
                            (canonical, "synthetic_A2_parameters")):
            h = pair[0]
            for p in (P.NaiveSingleMesaDCProtocol(temp_K=h.t_ref_K, biases_V=(h.v_ref_V,)),
                      P.ProtocolB1WeibullMesa(temp_K=h.t_ref_K, bias_V=h.v_ref_V)):
                record = inspect(p, pair, label, seed)
                q = record["upper_bound"]
                print(seed, label, q["protocol_id"], q["sep_over_sigma"],
                      q["zero_posthoc_fit_verified"], flush=True)
                if label.startswith("PbSe") and isinstance(p,P.ProtocolB1WeibullMesa):
                    lower = env["mean_linear"]["score_component_lower"]
                    if abs(record["a"][0]-record["b"][0])/p.sigma_meas < lower-1.e-8:
                        raise ArithmeticError("Numerical counterexample to population proof")
                records.append(record)
    # Temperature sweeps and curvature are assumed functions for canonical laws.
    # Do not extrapolate them from one observed quantum current.
    for p in (P.NaiveSingleMesaDCProtocol(), P.ProtocolB2ConjugatePixel(), P.ProtocolB1B2Combined()):
        records.append(inspect(p, canonical, "synthetic_A2_parameters", 26122701))
    atomic_write_json(out, dict(wh=wh, analysis=source_digest, envelope=sha256_file(raw),
                     script=sha256_file(Path(__file__)), numpy=np.__version__, scipy=scipy.__version__,
                     witness=witness, records=records,
                     meaning="Search upper bounds only. The analytical lower bound is separate."))
    print("Witness",witness["distance_dex"],"records",len(records),flush=True)


def synthetic(wheel, digest, out, samples=128):
    wh = installed_wheel(wheel, digest)
    if out.exists():
        raise FileExistsError(out)
    seeds = range(26123001, 26123001+samples)
    results = []
    for noise in (1.,2.,4.):
        by_wafer = {}
        exact = []
        report = None
        for seed in seeds:
            r = P.run_blind_5wafer_benchmark(seed=seed,n_pads_per_area=32,sigma_scale=noise)
            if report is None:
                report = r.to_dict()
            for name, item in r.verdicts_by_true_wafer.items():
                entry = by_wafer.setdefault(name,dict(expected=item.expected_classification,
                                                       matches=0, outcome=Counter()))
                assert item.expected_classification == entry["expected"]
                entry["matches"] += int(item.exact_match)
                entry["outcome"][item.classification] += 1
            exact.append(r.exact_matches)
        tally = dict(noise_scale=noise, by_wafer=by_wafer, exact=exact,
                     five_of_five=exact.count(5), matches=sum(exact), first=report)
        print(noise, tally["five_of_five"],tally["matches"],flush=True)
        results.append(tally)
    atomic_write_json(out, dict(wh=wh, seeds=list(seeds), synthetic=results,
                caution="Synthetic recipes with paired seeds at each noise scale. No parity wafer.",
                script=sha256_file(Path(__file__))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    modes = ap.add_subparsers(dest="mode",required=True)
    for name, keys in (("challenge","wheel digest analysis source_digest raw out"),
                       ("synthetic","wheel digest out")):
        p = modes.add_parser(name)
        for k in keys.split():
            p.add_argument(k,type=str if "digest" in k else Path)
    params = vars(ap.parse_args())
    globals()[params.pop("mode")](**params)
