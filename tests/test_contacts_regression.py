"""Analytic limits of the 2.6.1 contact, phonon and magnetic-field changes."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from kane3d.discovery import phonon
from kane3d.discovery.oracle import comparator, conservation, contact_filters, energy_response, voltage
from kane3d.discovery.schemas import ColumnDisorderConfig


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_exact_dark_combination_is_rejected_independent_of_storage_precision(dtype):
    # Every middle orbital has a physical connection. Only their combination
    # (-2,1) is dark. Entries are exact dyadic fractions even in float32.
    h = np.zeros((6, 6), dtype=dtype)
    v = np.array([1, 2], dtype=dtype) / 16
    h[2:4, 2:4] = np.eye(2) / 2 + np.outer(v, v)
    h[2:4, 0] = h[2:4, 4] = v
    h[0, 2:4] = h[4, 2:4] = v
    leads = np.zeros((2, 6))
    leads[0, :2] = leads[1, 4:] = 0.05
    state = np.array([0, 0, -2, 1, 0, 0])
    np.testing.assert_array_equal(h @ state, state / 2)
    np.testing.assert_array_equal(leads @ state, np.zeros(2))
    with pytest.raises(ValueError, match="decoupled"):
        phonon.Column(h, leads, 0., 0.025, 0.05, 0.02, orbitals=2)
    # A real detuning couples the formerly dark state to the visible one.
    h[2, 2] += 1 / 1024
    phonon.Column(h, leads, 0., 0.025, 0.05, 0.02, orbitals=2)


def _cycle(scale=1.0):
    # A three-terminal circulation L -> P -> R -> L, plus prompt transmission
    # in both directions. Rows receive, columns inject.
    table = np.array([[0., 0.5, 0.], [0.125, 0., 0.375], [0.375, 0., 0.]])
    return scale * np.repeat(table[None], 3, axis=0)


@pytest.mark.parametrize("scale", [1., 1e-17])
def test_directed_cycle_current_and_differential_response(scale):
    blocks = contact_filters.terminal_blocks(_cycle(scale))
    e, w = np.array([-0.04, 0., 0.02]), np.array([0.01, 0.03, 0.01])
    left, right, kt = 0.01, -0.01, 0.023
    f_left, f_right = expit((left - e) / kt), expit((right - e) / kt)
    sol = voltage.solve_voltage_probes(energies=e, weights=w, mu_left=left, mu_right=right,
                                       kt=kt, initial=np.zeros(1), **blocks)
    assert sol.converged, sol.reason
    np.testing.assert_allclose(sol.potentials_eV, [left], atol=3e-12, rtol=0.)
    expected = 0.5 * scale * (w @ (f_left - f_right))
    np.testing.assert_allclose(sol.current_eV, expected, rtol=1e-9, atol=0.)
    response, _ = energy_response.derivative(e, w, blocks, sol.potentials_eV, left, right, kt)
    assert response["valid"], response["check"]
    derivative = 0.5 * scale * (w @ (f_left * (1 - f_left))) / kt
    np.testing.assert_allclose(response["response"], derivative, rtol=1e-11, atol=0.)


def test_weak_probe_leak_is_not_hidden_by_a_strong_direct_path():
    table = _cycle(1e-12)
    table[:, 0, 1] += 1.
    table[:, 1, 0] += 1.
    table[1, 2, 0] += 1.e-14
    with pytest.raises(ValueError):
        contact_filters.terminal_blocks(table)


def test_balanced_probe_cannot_require_a_negative_reverse_lead_transmission():
    blocks = contact_filters.terminal_blocks(_cycle().transpose(0, 2, 1))
    blocks["direct"][:] = 0.1  # R -> L would have to be 0.1 - 0.375.
    with pytest.raises(ValueError):
        conservation.validate_blocks(blocks, 3)


@pytest.mark.parametrize("what", ["quadrature", "transmission", "table"])
def test_nonreal_physical_inputs_are_rejected_before_casting(what):
    with pytest.raises(ValueError):
        if what == "quadrature":
            conservation.quadrature(np.array([0., 1. + 0.25j]), np.ones(2), 0.02)
        elif what == "transmission":
            blocks = contact_filters.terminal_blocks(_cycle())
            blocks["direct"] = blocks["direct"] + 0.1j
            conservation.validate_blocks(blocks, 3)
        else:
            contact_filters.terminal_blocks(_cycle() * (1. + 0.1j))


@pytest.mark.parametrize("material", ["PbS", "PbSe"])
def test_valley_field_reversal_with_identical_disorder(material):
    cfg = ColumnDisorderConfig(material, 2, 2, 3, 7.2, 0.42, 0.018, 1.)
    rng = np.random.default_rng(231)
    z = rng.normal(size=comparator.disorder_vector_dimension(cfg.nx, cfg.ny, cfg.lz))
    policy = comparator.resolve_oracle_precision_policy("cpu-ci", force_full_grid_c128=True)

    def build(field):
        return comparator._assemble_matched_column_realization(
            replace(cfg, magnetic_field_T=field), policy, z_disorder_vector=z)

    field = 3.
    plus, minus = build(field), build(-field)
    for name in ("h_slices", "v_forward", "v_backward"):
        np.testing.assert_allclose(plus[name], np.conjugate(minus[name]), rtol=0., atol=2e-14)
    # The field-odd part of the conduction block has two inert modes.
    odd = 0.5 * (plus["dot_h_list"][0] - minus["dot_h_list"][0])
    half_split = 0.25 * 18 * comparator.MU_BOHR_EV_PER_T * field
    np.testing.assert_allclose(np.linalg.eigvalsh(odd[:4, :4]),
                               [-half_split, 0., 0., half_split], atol=2e-16, rtol=0.)
    np.testing.assert_allclose(odd[4:, 4:], -odd[:4, :4], atol=2e-16, rtol=0.)
