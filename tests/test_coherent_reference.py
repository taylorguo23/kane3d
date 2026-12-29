"""Independent analytic controls for extremely narrow coherent resonances."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad_vec

from kane3d.discovery import get_canonical_discovery_configs
from kane3d.discovery import paired
from kane3d.discovery.oracle import (ValleyControls, integrate_coherent, integrate_reciprocal,
    resolve_oracle_precision_policy)
from kane3d.discovery.oracle.coherent import _thermal_kernels, audit_coherent
from kane3d.discovery.oracle import comparator as c


@pytest.mark.parametrize("bias", [0., -1.e-6, -.04, .04])
def test_breit_wigner_convolution_by_change_of_variables(bias):
    # For unit-resonant transmission with half width gamma, substitute
    # E = E0 + gamma tan(phi). The Lorentzian cancels the Jacobian.
    kt = 77.*c.KB_EV_PER_K
    for x, half in [(-3., .009), (0., .00002), (8., .000003)]:
        center = kt*x
        def integrand(phi):
            z = (center + half*np.tan(phi))/kt
            if abs(z) > 90.:
                return np.zeros(2)
            f = .25 / (kt*np.cosh(.5*z)**2)
            a = bias/(2*kt)
            return half*np.array([f, f if not bias else np.sinh(a)/(bias*(np.cosh(z)+np.cosh(a)))])
        ref,_ = quad_vec(integrand,-np.pi/2,np.pi/2,epsabs=1.e-16,epsrel=2.e-12,
                         points=np.arctan((np.arange(-12,13)-x)*kt/half))
        pole = np.array([center-1j*half])
        np.testing.assert_allclose(-half*_thermal_kernels(pole,0.,kt,bias)[0].imag,ref,
                                   rtol=1.e-10,atol=1.e-15)


def test_coherent_does_not_remove_probes_from_an_open_model():
    cfg = replace(get_canonical_discovery_configs(4,21)["A2"],nx=1,ny=1)
    real = c._assemble_matched_column_realization(cfg,resolve_oracle_precision_policy("cpu-ci"))
    with pytest.raises(ValueError,match="two-terminal"):
        integrate_coherent(cfg,real)


def test_analytic_and_grid_agree_on_dimer_and_reject_a_changed_integral():
    cfg = replace(get_canonical_discovery_configs(2,20)["A2"],nx=1,ny=1)
    real = c._assemble_matched_column_realization(cfg,resolve_oracle_precision_policy("cpu-ci"))
    q = integrate_reciprocal(cfg,real)
    opt = dict(atol=1.e-22,rtol=.001)
    assert audit_coherent(cfg,real,q,**opt)["passed"]
    altered = SimpleNamespace(conductance_G0=q.conductance_G0,secant_G0=q.secant_G0*.99)
    assert not audit_coherent(cfg,real,altered,**opt)["passed"]


def test_two_real_grids_may_miss_the_same_resonance():
    # First no-leakage odd case in the independent length-10 control panel.
    # Restriction is by Cartesian site rather than by slicing the flattened vector.
    cfg = replace(get_canonical_discovery_configs(10,2610001000)["A2"],biplane_step_parity=1)
    z = paired.standard_disorder(replace(cfg,nx=3,ny=3))
    parts = []
    start = 0
    for j,k in enumerate((1,4,3,1,1,2,2,1,1)):
        n = (cfg.lz - (j>=7))*9*k
        parts.append(z[start:start+n].reshape(-1,3,3,k)[:,:2,:2].ravel())
        start += n
    assert start == len(z)
    data = paired.audit_column(cfg,disorder=np.concatenate(parts),
                              controls=ValleyControls(leakage=0.,probe_scale=0.))
    check = data.summary["coherent_reference"]
    # Reference from two shifted contours with explicit pole crossings.
    assert check["conductance_G0"] == pytest.approx(1.8387221319862387e-18,rel=1.e-4,abs=1.e-22)
    assert not check["agrees_with_mesh"]
    assert not data.summary["accepted"]
    assert data.summary["G_Q_G0"] == data.spectrum.conductance_G0
