"""Tests against direct real-space solves, including passive and failure limits."""
import numpy as np
import pytest

from kane3d.discovery.dipole_response import evaluate_grid, solve


def _direct(det, j0, w, d, r):
    # Coordinates on an even or odd torus. No FFT or shared kernel routine.
    shape = np.asarray(det.shape)
    u = np.indices(det.shape).reshape(3, -1)
    v = np.abs(u[:, :, None] - u[:, None, :])
    v = np.minimum(v, shape[:, None, None] - v)
    dist = np.linalg.norm(v, axis=0)
    safe = np.maximum(dist, 1.)
    k = np.cos(.045 * dist) * (1. - 3 * (v[2]/safe)**2) / safe**3
    np.fill_diagonal(k, 0.)
    a = np.diag(w - det.ravel() - 1j*d) + j0*k - 1j*r/det.size
    return np.linalg.solve(a, np.ones(det.size)).reshape(det.shape)


@pytest.mark.parametrize("shape", [(2, 3, 4), (5, 3, 3)])
def test_every_site_against_dense_kernel(shape):
    det = np.random.default_rng(63).normal(size=shape) * .011
    j0, d, r = .006, .00175, .0021
    energies = [-.01, .0056, .06]
    p, report = solve(det, j0, energies, d, r)
    for i, w in enumerate(energies):
        direct = _direct(det, j0, w, d, r)
        np.testing.assert_allclose(p[i], direct, rtol=2.e-10, atol=2.e-11)
        assert np.isclose(direct.mean().imag, report["extinction_per_eV"][i], rtol=1.e-11)
    assert report["max_relative_balance_error"] < 1.e-11


def test_local_work_can_change_sign():
    det = np.random.default_rng(0).normal(size=(3, 3, 4)) * .021
    w = np.linspace(-.03, .03, 9)
    p, result = solve(det, .0085, w, .00175, .001)
    assert p.imag.min() < 0.
    nonnegative = np.maximum(p.imag, 0.).mean(axis=(1, 2, 3))
    assert np.any(nonnegative > np.asarray(result["extinction_per_eV"]) + 1.)
    np.testing.assert_allclose(result["extinction_per_eV"],
        np.add(result["homogeneous_loss_per_eV"], result["radiative_loss_per_eV"]), rtol=5.e-10)


def test_uniform_eigenmode_terminates_and_has_unit_spectral_weight():
    w = np.asarray([-.1, .003, .11])
    for shape in [(1, 1, 1), (4, 4, 4)]:
        p, r = solve(np.full(shape, .003), 0., w, .002, .001)
        np.testing.assert_allclose(p.mean(axis=(1, 2, 3)), 1 / (w - .003 - .003j), rtol=2.e-14)
        assert r["lanczos_steps"] == 1


def test_unconverged_response_is_rejected():
    det = .002 * np.arange(24).reshape(2, 3, 4)
    with pytest.raises(ArithmeticError, match="residual or power"):
        solve(det, .008, [.012], .00175, .002, max_steps=1)
    with pytest.raises(ValueError, match="passive"):
        solve(det, .008, [.012], .00175, -.002)


def test_legacy_smoke_realizations_against_independent_solve():
    result = evaluate_grid(xp=np, smoke=True)
    assert result["backend"] == "numpy"
    assert result["max_relative_residual"] <= 5.e-11
    assert len(result["phase_grid"]) == 4
    for row in result["phase_grid"]:
        assert "survives_anderson_disorder" not in row
        det = np.random.default_rng(row["seed"]).normal(0., .034*row["pi_dis"], size=(6, 6, 6))
        dw = np.exp(-.65 * row["pi_pol"])
        direct = _direct(det, .0085*dw, 0., .00175, 1.25e-5*det.size*dw)
        zero = row["detuning_eV"].index(0.)
        np.testing.assert_allclose(direct.mean().imag, row["extinction_per_eV"][zero], rtol=1.e-11)
        isolated = (1 / (-det - 1j*(.00175 + 1.25e-5))).mean().imag
        np.testing.assert_allclose(direct.mean().imag / isolated,
                                   row["extinction_ratio_at_same_energy"][zero], rtol=1.e-11)
