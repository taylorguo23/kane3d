"""Regression tests for the circuit and the discrete population model."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import poisson

from kane3d.discovery.minimax import dirt_adversary as D
from kane3d.discovery.minimax.protocols import (
    NaiveSingleMesaDCProtocol, ProtocolB1WeibullMesa, ProtocolB2ConjugatePixel,
    _poisson_support, _smooth_gaussian_mixture_quantiles,
)


def nuisance(value=.5):
    codec = D.DirtSpaceCodec(D.resolve_admissible_dirt_bounds())
    return codec.decode_unit(np.full(codec.dim, value))[0]


def simulator(zone, branch=0):
    return D.DirtyFilmSimulator(D.canonical_zone_hypothesis_pair(zone)[branch])


@pytest.mark.parametrize("zone,temp", [("A1", 77.), ("A2", 150.), ("A3", 200.), ("A4", 260.)])
@pytest.mark.parametrize("branch", [0, 1])
def test_mesa_scalar_vector_match_bracketed_contact_law(zone, temp, branch):
    sim = simulator(zone, branch)
    d, bias, area = nuisance(1.), .1, 25.
    k = np.array([6., 0., 2., 1., 6., .5])
    batch = sim.solve_mesa_j_dark_batch_k(temp, bias, d, area, k)
    assert np.array_equal(batch[:1], batch[4:5])
    assert np.all(batch <= bias/d.r_series_ohm_cm2 * (1+2.e-13))
    tc = sim._thermal_coefficients(temp, d)
    for count, actual in zip(k, batch):
        def independent_current(v):
            # Check the circuit solve independently of the Newton derivative.
            ch, srh, ar, ip = sim._eval_j_from_coeffs(v, tc)
            return (1-d.dead_zone_fraction)*(ch+srh+ar)+count*ip/(area*1.e-8)
        v = brentq(lambda u: u+d.r_series_ohm_cm2*independent_current(u)-bias,
                   0., bias, xtol=1.e-25)
        assert actual == pytest.approx(independent_current(v), rel=3.e-12, abs=0.)
        j, drop, parts = sim.solve_mesa_j_dark(temp, -bias, d, area, count)
        assert drop == pytest.approx(v, rel=5.e-12, abs=0.)
        assert j == pytest.approx(actual, rel=3.e-12, abs=0.)
        assert drop+d.r_series_ohm_cm2*j == pytest.approx(bias, rel=1.1e-13)
        assert j == pytest.approx(sum(x for key, x in parts.items() if key.startswith("j_")))
        if zone == "A4" and branch == 0 and count == 6.:
            assert 0. < drop < 1.e-10


def test_mesa_zero_drop_and_single_ohmic_branch():
    sim = simulator("A2")
    tc = sim._thermal_coefficients(77., nuisance())
    assert sim._eval_j_from_coeffs(0., tc) == (0., 0., 0., 0.)
    d = replace(nuisance(), dead_zone_fraction=0., r_series_ohm_cm2=20.)
    pure = D.DirtyFilmSimulator(replace(sim.h, nonlinear_tunnel_beta=0.,
                                      poole_frenkel_alpha=0.))
    tc.update(srh_prefac=0., auger_rad_prefac=0.)
    for y in (1.e-12, .2, 1.e12):
        tc.update(j_ch_prefac=y*tc["v_ref"])
        j = pure.solve_mesa_j_dark_batch_k(77., 1.e-11, d, 25., np.zeros((2, 2)), tc)
        np.testing.assert_allclose(j, 1.e-11*y/(1.+20.*y), rtol=2.e-13, atol=0.)
    assert sim.solve_mesa_j_dark(77., 0., d, 25., 2.)[:2] == (0., 0.)
    with pytest.raises(ValueError, match="positive finite area"):
        sim.solve_mesa_j_dark(77., .1, d, 0., 2.)
    with pytest.raises(ValueError, match="Pinhole counts"):
        sim.solve_mesa_j_dark_batch_k(77., .1, d, 25., np.array([-1.]))


@pytest.mark.parametrize("protocol", [
    NaiveSingleMesaDCProtocol(biases_V=(0.,)),
    ProtocolB1WeibullMesa(bias_V=0.),
    ProtocolB2ConjugatePixel(internal_bias_V=0.),
])
def test_log_protocol_rejects_zero_current(protocol):
    with pytest.raises(ValueError, match="nonzero bias"):
        protocol.evaluate_observables(simulator("A2").h, nuisance())


@pytest.mark.parametrize("lam", [0., .00025, .5, 12.99999, 13.00001, 18., 200., 800.])
def test_discrete_support_closure_and_moments(lam):
    k, w = _poisson_support(lam, 22)
    assert np.all(k == np.floor(k))
    assert poisson.cdf(k.min()-1, lam)+poisson.sf(k.max(), lam) < 5.e-16
    assert w.sum() == pytest.approx(1., abs=1.e-15)
    assert w @ k == pytest.approx(lam, rel=1.e-12, abs=1.e-17)
    assert w @ (k-lam)**2 == pytest.approx(lam, rel=1.e-12, abs=1.e-17)


@pytest.mark.parametrize("lam", [0., .4, 12.9999, 13.0001, 17.881268378926638, 799.])
def test_discrete_quantile_matches_full_poisson_cdf(lam):
    b1 = ProtocolB1WeibullMesa(max_poisson_terms=3)
    sim, d, area = simulator("A4", 1), nuisance(), 40000.
    d = replace(d, rho_shunt_um2=lam*(1.+.35*d.xi_def_nm*.001/np.sqrt(area))/area)
    proposed = b1._area_mixture_quantiles_dex(sim, 77., .10, d, area)
    k = np.arange(1200)
    w = poisson.pmf(k, lam)
    mu = np.log10(sim.solve_mesa_j_dark_batch_k(77., .1, d, area, k))
    n = area*1.e6*(1.-d.dead_zone_fraction)/sim.pitch_nm**2
    s = np.hypot(.016, 1.6*d.sigma_r_frac*np.sqrt(sim.h.lz/n)/np.log(10))
    for q, p in zip(proposed, (.1, .9)):
        assert w @ ndtr((q-mu)/s) == pytest.approx(p, abs=2.e-11)


def test_quantiles_resolve_widely_separated_modes():
    for p in (.099999, .100001, .5):
        w = np.array([p, 1-p])
        mu = np.array([-12., 3.])
        q10, q90 = _smooth_gaussian_mixture_quantiles(w, mu, .016, (.1, .9))
        assert w @ ndtr((q10-mu)/.016) == pytest.approx(.1, abs=1.e-11)
        assert w @ ndtr((q90-mu)/.016) == pytest.approx(.9, abs=1.e-11)
