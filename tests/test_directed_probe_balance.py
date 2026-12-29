"""Directed probes, extreme contact scales, and a finite-field regression."""
import numpy as np
import pytest

from kane3d.discovery.oracle.probe_balance import solve_directed
from kane3d.discovery.oracle import comparator as c
from kane3d.discovery.schemas import ColumnDisorderConfig


def test_directed_cycle_and_singular_batch():
    # The second matrix loses both contact terms in a direct float64
    # Laplacian. A directed cycle needs neither symmetry nor contraction.
    p = np.array([[[0., 1.], [2., 0.]]] * 3)
    q = np.array([1., 1.e-26, 1.e-193])
    l = np.column_stack((3.*q, np.zeros_like(q)))
    r = np.column_stack((np.zeros_like(q), q))
    sol = solve_directed(p, l, r)
    expected = np.stack((3.*(2.+q)/(7.+3.*q), 6./(7.+3.*q)),axis=1)
    np.testing.assert_allclose(sol.occupations[:, :, 0],expected, rtol=3.e-15, atol=0.)
    np.testing.assert_allclose(sol.occupations.sum(axis=-1),1., rtol=3.e-15, atol=0.)
    assert sol.positive_solves == 2
    assert sol.occupation_violation == 0.
    assert sol.current_residual < 1.e-14


def test_directed_islands_and_undetermined_feed():
    p = np.array([[[0.,0.,0.],[0.,0.,.4],[0.,.4,0.]]])
    l = np.array([[.5,0.,0.]])
    ans = solve_directed(p,l,l)
    assert ans.excluded_islands == 2
    np.testing.assert_array_equal(ans.occupations[0],[[.5,.5],[0.,0.],[0.,0.]])
    p[0,0,1] = .1
    with pytest.raises(np.linalg.LinAlgError,match="Floating"):
        solve_directed(p,l,l)
    p[0,0,1] = -.1
    with pytest.raises(ValueError,match="nonnegative"):
        solve_directed(p,l,l)


def test_solve_probabilities_two_directions_with_random_contacts():
    rng = np.random.default_rng(62345)
    p = rng.random((29,12,12))
    p[:, np.arange(12), np.arange(12)] = 0.
    l, r = rng.random((2,29,12))
    ans = solve_directed(p,l,r)
    assert ans.complement_residual < 1.e-12
    assert ans.positive_solves == 0
    a = solve_directed(p,r,l)
    np.testing.assert_allclose(ans.occupations,a.occupations[:,:,::-1],rtol=5.e-15)
    np.testing.assert_allclose(ans.occupations.sum(axis=2),1.,atol=5.e-15,rtol=0.)


def test_weakly_grounded_column_keeps_gauge_invariance():
    # Archived configuration r10_k02. The card hash is part of the random stream key.
    cfg = ColumnDisorderConfig(
        material='PbSe',
        nx=2,
        ny=2,
        lz=19,
        dot_diameter_nm=7.14441,
        neck_ratio=0.5169,
        sigma_e_eV=0.008486,
        p_intact=0.96536,
        throat_trap_fraction=0.09703,
        throat_trap_energy_eV=0.001823,
        unpassivated_surface_fraction=0.00129,
        biplane_step_parity=1,
        temperature_K=62.574,
        fermi_energy_eV=0.332744,
        bias_V=0.11592,
        magnetic_field_T=0.7889,
        fluence_uJ_cm2=7.011,
        polaron_reorg_eV=0.008402,
        collective_boson_rank_m=0,
        seed=1414843537,
        card_sha256="3a1beaa429cb27415da96d5396a376e62fa9dd922be721044b9e588e0558ec67",
    )
    rows = [c.compare_quantum_classical(cfg, orbital_field=style, force_full_grid_c128=True)
            for style in ("axial_z", "symmetric_z")]
    for row in rows:
        checks = row.extra_observables["dephasing_balance"]
        assert checks["positive_solves"] > 0
        assert checks["complement_residual"] <= 1.e-11
        assert checks["occupation_violation"] <= 1.e-13
        assert checks["current_residual"] < 1.e-10
        # Independent reference uses unconditional positive elimination on
        # all 149 grid points with the field-odd valley moment.
        # The earlier diagonal valley shift violated field reversal.
        np.testing.assert_allclose(row.quantum_conductance_G0,7.369053353329197e-12,rtol=5.e-9,atol=0.)
    np.testing.assert_allclose(rows[0].j_anomaly_score,rows[1].j_anomaly_score,rtol=1.e-10,atol=0.)
