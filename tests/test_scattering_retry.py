"""Flux failures trigger a same-energy independent inversion, never a looser gate."""
from dataclasses import asdict, replace

import numpy as np
import pytest

from kane3d.discovery import get_canonical_discovery_configs
from kane3d.discovery.oracle import (
    ReciprocalColumn, ScatteringRetry, Spectrum, ThermalSettings, ValleyControls,
    column_probe_paths, resolve_oracle_precision_policy,
)
from kane3d.discovery.oracle import comparator as c
from kane3d.discovery.oracle.thermal import _integrate, _initial_edges


def column(nx=1, ny=1, lz=6, parity=1, scale=1.):
    config = replace(get_canonical_discovery_configs(lz=lz, seed=2610002003)["A2"],
                     nx=nx, ny=ny, biplane_step_parity=parity)
    real = c._assemble_matched_column_realization(
        config, resolve_oracle_precision_policy("cpu-ci"),
        valley_controls=ValleyControls(probe_scale=scale),
    )
    return ReciprocalColumn(config, real)


def inject_bad_block(monkeypatch):
    # Deliberately spoil the first node, leaving the other energies unchanged.
    inv = np.linalg.inv
    def inaccurate(a):
        result = inv(a)
        result[0] *= .995
        return result
    monkeypatch.setattr(np.linalg, "inv", inaccurate)


@pytest.mark.parametrize("parity", [0,1])
@pytest.mark.parametrize("nx,ny", [(1,1),(2,1),(2,2)])
@pytest.mark.parametrize("scale", [.25,1.])
def test_pivoted_point_retains_modes_and_path_accounting(monkeypatch, nx, ny, parity, scale):
    col = column(nx, ny, parity=parity, scale=scale)
    energy = np.array([.377, .41, -.35, .23])
    ref = col.spectrum(energy)
    paths0 = column_probe_paths(col, energy)
    assert not ref.scattering_retries
    inject_bad_block(monkeypatch)
    result = col.spectrum(energy, chunk_size=2)
    paths = column_probe_paths(col, energy, chunk_size=2)
    assert result.scattering_retries == paths.scattering_retries
    assert [r.energy_eV for r in result.scattering_retries] == energy[::2].tolist()
    for r in result.scattering_retries:
        assert r.block_unitarity >= c.GATE_TOLERANCE
        assert max(r.pivoted_unitarity,r.pivoted_reciprocity,r.inverse_backward_error) < 1.e-11
    for name in ("transmission", "coherent"):
        np.testing.assert_allclose(getattr(result, name), getattr(ref, name), rtol=1.e-9, atol=1.e-22)
    np.testing.assert_allclose(paths.weights, paths0.weights, rtol=1.e-8, atol=1.e-22)
    np.testing.assert_allclose(paths.transmission, result.transmission, rtol=1.e-8, atol=1.e-22)
    assert result.unitarity < c.GATE_TOLERANCE


def test_irrecoverable_inverse_rejected(monkeypatch):
    import scipy.linalg
    col = column()
    inject_bad_block(monkeypatch)
    monkeypatch.setattr(scipy.linalg, "lu_solve", lambda a, b: np.eye(len(b)))
    with pytest.raises(ArithmeticError, match="pivoted inverse"):
        col.spectrum(np.array([.4]))


def test_thermal_record_includes_all_retried_evaluations():
    settings = ThermalSettings(rtol=1.e-8)
    called = []
    def evaluate(e):
        called.append(float(e[0]))
        rec = ScatteringRetry(float(e[0]), 3.e-10, .0, 1.e-14, 1.e-15, 1.e-16)
        t = np.full_like(e, .5)
        return Spectrum(t, t, 1.e-14, 0., 0., 1.e-15, scattering_retries=(rec,))
    result = _integrate(evaluate, ef=.25, bias=.04, kt=.006, spin=1., area=1., channels=4,
                        edges=_initial_edges(.25,.04,.006,[],settings), settings=settings)
    assert result.converged
    assert [asdict(r)["energy_eV"] for r in result.scattering_retries] == called
    assert result.unitarity == 1.e-14
