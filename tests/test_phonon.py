"""Independent small-matrix checks for the opt-in Fock solver."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.special import expit

from kane3d.discovery import phonon as p


def chain():
    h = np.array([[.003, .02j, .005, 0], [-.02j, .002, 0, .006],
                  [.005, 0, .008, .001], [0, .006, .001, -.005]])
    return p.Column(h, np.array([[.01, .02, 0., 0.], [0., 0., .015, .01]]),
                    0., .011, .027, .0165, 2)


def test_direct_versus_recursive():
    c = chain()
    e = np.arange(-8, 8) * c.lo_eV/3
    rng = np.random.default_rng(811)
    z = (rng.normal(size=(2, 2, len(e), 2, 2)) +
         1j*rng.normal(size=(2, 2, len(e), 2, 2))) * .01
    y = z @ p._adj(z)
    broadening = y.sum(axis=0)
    disp = p._dispersion(broadening, p._pv_kernel(len(e)))
    ret, x = p._green(c.H, c.leads, e, y, disp)
    for j, value in enumerate(e):
        exact = sum(broadening[:, k] / (np.pi*(j-k))
                    for k in range(len(e)) if (j-k) % 2)
        np.testing.assert_allclose(disp[:, j], exact, atol=1.e-17)
        rates = [np.diag(c.leads[i]) + block_diag(*y[i, :, j]) for i in range(2)]
        inv = np.linalg.inv(value*np.eye(4) - c.H - block_diag(*exact) + .5j*sum(rates))
        for k in range(2):
            s = slice(2*k, 2*k+2)
            np.testing.assert_allclose(ret[k, j], inv[s, s], atol=1.e-10)
            for i in range(2):
                direct = inv @ rates[i] @ inv.conj().T
                np.testing.assert_allclose(x[i, k, j], direct[s, s], atol=1.e-10)


def test_shifted_rates_and_bath_trace():
    c = chain()
    m, g = 5, .001
    e = np.arange(-40, 40) * c.lo_eV/m
    f = expit((c.mu[:, None]-e)/c.kT_eV)
    shape = (2, 2, len(e), 2, 2)
    ret, x = p._green(c.H, c.leads, e, np.zeros(shape, complex), 0.)
    bose = p._bose(c)
    y = p._rates(x, f, m, bose, g*g)
    n = np.einsum("ae,adeij->deij", f, x)
    holes = np.einsum("ae,adeij->deij", 1-f, x)
    for b, matrix, first, second in ((f, n, bose+1, bose), (1-f, holes, bose, bose+1)):
        direct = np.zeros_like(n)
        direct[:, :-m] += first * matrix[:, m:]
        direct[:, m:] += second * matrix[:, :-m]
        np.testing.assert_allclose(np.einsum("ae,adeij->deij", b, y), direct*g*g, atol=1.e-16)
    w = np.full_like(e, c.lo_eV/m)
    values = p._summary(c, g, e, w, f, m, [(c.leads, x)])
    emit = (1+bose)*np.einsum("deij,deji->", n[:, m:], holes[:, :-m])
    absorb = bose*np.einsum("deij,deji->", n[:, :-m], holes[:, m:])
    power = (emit-absorb).real*c.lo_eV*g*g*w[0]*c.spin*p.G_SINGLE
    np.testing.assert_allclose(values["P_LO_W"], power, rtol=1.e-11)


def test_zero_landauer():
    c = chain()
    m, half = 11, 12
    sol = p.solve(c, 0., m=m, half_window_LO=half)
    assert sol["converged"] and sol["P_LO_W"] == 0
    e = (np.arange(-m*half, m*half)+.5)*c.lo_eV/m
    inv = np.linalg.inv(e[:, None, None]*np.eye(4) - c.H + .5j*np.diag(c.leads.sum(axis=0)))
    t = np.einsum("i,eij,j->e", c.leads[0], abs(inv)**2, c.leads[1])
    fl, fr = expit((c.mu[:, None]-e)/c.kT_eV)
    np.testing.assert_allclose(sol["I_L_A"], (fl-fr)@t*c.lo_eV/m*c.spin*p.G_SINGLE, rtol=2.e-13)


def test_equilibrium_and_power():
    c = chain()
    eq = p.solve(replace(c, bias_V=0.), .002, m=14, half_window_LO=10)
    assert eq["converged"]
    for name in ("I_L_A", "I_R_A", "P_LO_W", "J_L_W", "J_R_W"):
        assert eq[name] == 0
    ans = p.solve(c, .002, m=14, half_window_LO=10)
    assert ans["converged"] and ans["P_LO_W"] > 0
    assert ans["I_L_A"] > 0 > ans["I_R_A"]
    for k in ("charge_rel", "energy_rel", "heat_rel", "spectral_rel", "causality_rel"):
        assert ans[k] < 1.e-9
    assert not p.solve(c, .002, m=14, half_window_LO=10, max_iter=1)["converged"]


def test_invalid_inputs():
    c = chain()
    with pytest.raises(ValueError):
        replace(c, leads=np.ones((3, 4)))
    with pytest.raises(ValueError):
        replace(c, H=c.H + .0001j*np.eye(4))
    with pytest.raises(ValueError):
        p.solve(c, -.1, m=20, half_window_LO=10)


@pytest.mark.parametrize("pole", [0., .0037])
@pytest.mark.parametrize("g", [0., .002])
def test_decoupled_pole_on_or_off_mesh(pole, g):
    with pytest.raises(ValueError, match="decoupled"):
        c = p.Column(np.diag([.01, pole]), np.array([[.02, 0.], [.02, 0.]]),
                     0., .01, .02, .016, 2)
        p.solve(c, g, m=4, half_window_LO=2, phase=0.)


def test_connected_graph_with_dark_linear_combination():
    # The antisymmetric combination of sites 1 and 2 never reaches site 0.
    h = np.array([[0., .01, .01], [.01, .02, 0.], [.01, 0., .02]])
    leads = np.array([[.01, 0., 0.], [.02, 0., 0.]])
    with pytest.raises(ValueError, match="decoupled"):
        p.Column(h, leads, 0., .01, .02, .016, 3)
    h[2, 2] += .001
    assert p.solve(p.Column(h, leads, 0., .01, .02, .016, 3), 0., m=4, half_window_LO=2)["converged"]

