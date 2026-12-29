"""Local quasienergy diagnostics, checked independently in the time domain."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from kane3d.discovery.periodic_drive import evaluate_grid, local_spectrum


def test_undriven_reference_and_folded_resonances():
    out = evaluate_grid(xp=np, smoke=True)
    points = out["phase_diagram"]
    assert len(points) == out["n_phase_points"] == 25
    assert out["n_drive_off_controls"] == 5
    assert out["driven_topology"] == "not_evaluated"
    assert "n_light_induced_topological_z2_points" not in out
    assert out["static_reference"]["strong_index_nu0"] == 0
    assert out["static_reference"]["occupied_pair_parities"] == [-1] * 8
    assert out["max_sambe_spectrum_error_eV"] < 1e-13
    assert set(map(tuple, out["momenta_in_pi"])) == set(np.ndindex(2, 2, 2))
    for p in points:
        assert "z2_strong_index_nu0" not in p and "quasi_energy_gap_eV" not in p
        assert p["ordinary_time_reversal"] == p["drive_off"] == (p["floquet_A0"] == 0)
        hw = p["drive_photon_eV"]
        assert 0 <= p["sampled_pi_gap_eV"] <= hw
        assert 0 <= p["sampled_zero_gap_eV"] <= hw
        if p["drive_off"]:
            for k, levels in zip(out["momenta_in_pi"], p["quasienergies_eV"], strict=True):
                m = .035 + .112 * sum(k)
                e = abs(m - hw * round(m / hw))
                np.testing.assert_allclose(levels, [-e, -e, e, e], atol=5.e-15)
    # A folded resonance can close either gap with no light at all.
    assert local_spectrum(.147, 0.)["sampled_zero_gap_eV"] < 1.e-14
    assert local_spectrum(.294, 0.)["sampled_pi_gap_eV"] < 1.e-14


def test_drive_axis_breaks_cubic_grouping():
    p = local_spectrum(.201, .83)
    m = np.array(p["mass_eV"]).reshape((2, 2, 2))
    assert m[1, 0, 0] == m[0, 1, 0] < m[0, 0, 1]
    assert m[1, 1, 0] < m[0, 1, 1] == m[1, 0, 1]


@pytest.mark.parametrize("k", [(0, 0, 0), (0, 1, 0), (1, 0, 1), (1, 1, 1)])
def test_rotation_against_one_period_schrodinger_equation(k):
    hw, a = .17, .85
    c = np.cos(np.pi * np.array(k))
    m = .035 + .056 * (3 - (1 - a*a/4 + a**4/64)*(c[0]+c[1]) - c[2])

    def rhs(theta, u):
        # Phase variable theta = w t. Direct propagation in a fixed orbital basis.
        z = .036 * a * np.exp(-1j*theta)
        h = np.array([[m, z, 0, 0], [z.conjugate(), -m, 0, 0],
                      [0, 0, m, -z.conjugate()], [0, 0, -z, -m]])
        return (-1j * h @ u.reshape(4, 4) / hw).ravel()

    sol = solve_ivp(rhs, (0, 2*np.pi), np.eye(4, dtype=complex).ravel(),
                    method="DOP853", rtol=1.e-12, atol=1.e-13)
    assert sol.success
    propagator = sol.y[:, -1].reshape(4, 4)
    np.testing.assert_allclose(propagator.conj().T @ propagator, np.eye(4), atol=1.e-11, rtol=0.)
    levels = np.sort(-hw * np.angle(np.linalg.eigvals(propagator)) / (2*np.pi))
    found = local_spectrum(hw, a)["quasienergies_eV"][np.ravel_multi_index(k, (2, 2, 2))]
    np.testing.assert_allclose(found, levels, atol=1.e-12, rtol=0.)


@pytest.mark.parametrize(("energy", "amplitude"), [(0, .1), (-1., .3), (.2, np.nan), (.2, 1.1)])
def test_invalid_drives(energy, amplitude):
    with pytest.raises(ValueError):
        local_spectrum(energy, amplitude)
